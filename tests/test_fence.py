"""The fence without systemd: the 'none' kind runs real (harmless) programs; no graphics card involved."""
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from lodger import fence
from tests.support import machine, write

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEAD = 4194305                  # above any pid_max: no process has it


def zombie_or_gone(pid):
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


class FenceTest(unittest.TestCase):
    def setUp(self):
        fence._mode = None

    def tearDown(self):
        fence._mode = None

    def test_forced_kinds(self):
        with mock.patch.dict(os.environ, {"LODGER_FENCE": "none"}):
            self.assertEqual(fence.mode()[0], "none")
            self.assertIn("NO HARD MEMORY FENCE", fence.mode()[1])
        fence._mode = None
        with mock.patch.dict(os.environ, {"LODGER_FENCE": "bogus"}), self.assertRaises(SystemExit):
            fence.mode()

    def test_no_systemd_and_no_delegation_means_none(self):
        with mock.patch.dict(os.environ, {"LODGER_FENCE": ""}), \
                mock.patch("lodger.fence._systemd_user", return_value=False), \
                mock.patch("lodger.fence.delegated", return_value=(None, "not delegated")):
            self.assertEqual(fence.mode()[0], "none")

    def test_none_kind_runs_and_applies_what_it_can(self):
        with mock.patch.dict(os.environ, {"LODGER_FENCE": "none"}):
            r = fence.run(["sh", "-c", "cat /proc/self/oom_score_adj; ulimit -c; echo $X"], {"X": "hello"},
                          {"MemoryMax": "1000000000", "LimitCORE": "0"})
        self.assertEqual(r.returncode, 0)
        self.assertEqual(r.stdout.split(), ["1000", "0", "hello"])

    def test_none_kind_stops_the_whole_group(self):
        with mock.patch.dict(os.environ, {"LODGER_FENCE": "none"}):
            f = fence.Fenced(["sh", "-c", "sleep 30 & sleep 30"], {}, {"MemoryMax": "1000000000"},
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(0.3)
            self.assertGreaterEqual(len(f.pids()), 2)
            self.assertTrue(set(f.pids()) <= fence.our_pids())
            self.assertFalse(f.over_cap())
            f.stop()
            self.assertEqual(f.pids(), [])
            self.assertNotIn(f, fence._live)

    def test_none_kind_watchdog_cap(self):
        with mock.patch.dict(os.environ, {"LODGER_FENCE": "none"}):
            f = fence.Fenced(["sleep", "30"], {}, {"MemoryMax": "1024"}, stdout=subprocess.DEVNULL)
            time.sleep(0.2)
            self.assertTrue(f.over_cap())                 # any program is over 1 KiB
            f.kill(signal.SIGKILL)
            f.wait()
            f.close()

    def test_runtime_limit(self):
        with mock.patch.dict(os.environ, {"LODGER_FENCE": "none"}):
            f = fence.Fenced(["sleep", "30"], {}, {"RuntimeMaxSec": "0.3"}, stdout=subprocess.DEVNULL)
            t0 = time.time()
            f.wait(timeout=10)
            f.close()
        self.assertLess(time.time() - t0, 5)

    @unittest.skipUnless(fence.delegated()[0] and os.environ.get("LODGER_TEST_CGROUP"),
                         "needs a delegated cgroup v2 (set LODGER_TEST_CGROUP=1 to try)")
    def test_cgroup_kind(self):
        with mock.patch.dict(os.environ, {"LODGER_FENCE": "cgroup"}):
            f = fence.Fenced(["sleep", "30"], {}, {"MemoryMax": str(256 << 20), "MemorySwapMax": "0"},
                             stdout=subprocess.DEVNULL)
            time.sleep(0.3)
            try:
                self.assertTrue(os.path.basename(f.cg).startswith("lodger-"))
                with open(f.cg + "/memory.max") as m:
                    self.assertEqual(int(m.read()), 256 << 20)
                self.assertEqual(len(f.pids()), 1)
                self.assertGreater(f.memory()[0], 0)
            finally:
                f.stop()
            self.assertFalse(os.path.exists(f.cg))


class EnvTest(unittest.TestCase):
    """The engine's environment is the same under every fence (engine.child_env)."""
    LEAKY = {"ROCR_VISIBLE_DEVICES": "1", "CUDA_VISIBLE_DEVICES": "1", "MESA_VK_DEVICE_SELECT": "10de:2684",
             "HSA_OVERRIDE_GFX_VERSION": "11.0.0", "LLAMA_ARG_N_GPU_LAYERS": "5", "LODGER_TEST_KEEP": "yes"}
    SHOW = ("ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "MESA_VK_DEVICE_SELECT", "HSA_OVERRIDE_GFX_VERSION",
            "LLAMA_ARG_N_GPU_LAYERS", "HIP_VISIBLE_DEVICES", "LODGER_TEST_KEEP", "LODGER_FENCE_NAME")

    def setUp(self):
        fence._mode = None

    def tearDown(self):
        fence._mode = None

    def test_none_kind_drops_card_picking_and_keeps_runtime(self):
        code = "import os; print(repr({k: os.environ.get(k) for k in %r}))" % (self.SHOW,)
        with mock.patch.dict(os.environ, dict(self.LEAKY, LODGER_FENCE="none")):
            r = fence.run([sys.executable, "-c", code], {"HIP_VISIBLE_DEVICES": "0"}, {})
        got = eval(r.stdout)
        self.assertIsNone(got["ROCR_VISIBLE_DEVICES"])
        self.assertIsNone(got["CUDA_VISIBLE_DEVICES"])               # HIP reads it too
        self.assertIsNone(got["MESA_VK_DEVICE_SELECT"])
        self.assertIsNone(got["LLAMA_ARG_N_GPU_LAYERS"])
        self.assertEqual(got["HSA_OVERRIDE_GFX_VERSION"], "11.0.0")
        self.assertEqual(got["HIP_VISIBLE_DEVICES"], "0")
        self.assertEqual(got["LODGER_TEST_KEEP"], "yes")              # everything else as before
        self.assertTrue(got["LODGER_FENCE_NAME"].startswith(f"lodger-{os.getpid()}-"))

    def test_systemd_kind_passes_the_same(self):
        with mock.patch.dict(os.environ, self.LEAKY), \
                mock.patch("lodger.fence.mode", return_value=("systemd", "systemd user session")), \
                mock.patch("subprocess.Popen") as popen:
            f = fence.Fenced(["llama-server"], {"HIP_VISIBLE_DEVICES": "0"}, {"MemoryMax": "1000"}, name="lodger-1-1")
            f.close()
        argv = popen.call_args[0][0]
        self.assertIn("--setenv=HSA_OVERRIDE_GFX_VERSION=11.0.0", argv)
        self.assertIn("--setenv=HIP_VISIBLE_DEVICES=0", argv)
        self.assertFalse([a for a in argv if a.startswith(("--setenv=ROCR", "--setenv=LLAMA_ARG", "--setenv=LODGER"))])
        unset = next(a for a in argv if a.startswith("--property=UnsetEnvironment=")).split("=", 2)[2].split()
        for v in ("ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "MESA_VK_DEVICE_SELECT", "LLAMA_ARG_N_GPU_LAYERS"):
            self.assertIn(v, unset)
        self.assertNotIn("HIP_VISIBLE_DEVICES", unset)
        self.assertEqual(argv[-1], "llama-server")


class SystemdCapTest(unittest.TestCase):
    """MemoryMax only works where the user manager has the memory controller: each unit is checked."""

    def fenced(self, cg_files, pids=(123,)):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for k, v in cg_files.items():
            with open(os.path.join(tmp.name, k), "w") as fh:
                fh.write(v)
        with mock.patch("lodger.fence.mode", return_value=("systemd", "systemd user session")), \
                mock.patch("subprocess.Popen"):
            f = fence.Fenced(["x"], {}, {"MemoryMax": str(1 << 30), "MemorySwapMax": "0"}, name="lodger-1-2")
        f.close()
        f.cg = tmp.name
        f.pids = lambda: list(pids)
        return f

    def test_cap_applied(self):
        f = self.fenced({"memory.max": str(1 << 30), "memory.swap.max": "0", "memory.current": str(2 << 30)})
        self.assertTrue(f.hard())
        self.assertFalse(f.over_cap())                     # the kernel enforces it, not the watchdog

    def test_cap_ignored_means_the_watchdog_enforces_it(self):
        f = self.fenced({"memory.max": "max", "memory.current": str(2 << 30),
                         "memory.stat": f"anon {2 << 30}\nfile 0\nshmem 0\n"})
        with mock.patch("lodger.fence.systemd_memory", return_value=(False, "not delegated")):
            self.assertFalse(f.hard())
            self.assertIn("not delegated", f.hard_why)
            self.assertTrue(f.over_cap())

    def test_model_file_pages_dont_count_against_an_unenforced_cap(self):
        # a "slow" plan: weights bigger than the room are read again as needed; the kernel would drop them
        f = self.fenced({"memory.max": "max", "memory.current": str(3 << 30),
                         "memory.stat": f"anon {512 << 20}\nfile {(3 << 30) - (512 << 20)}\nshmem 0\n"})
        with mock.patch("lodger.fence.systemd_memory", return_value=(False, "not delegated")):
            self.assertFalse(f.over_cap())

    def test_no_memory_controller_counts_the_processes(self):
        f = self.fenced({}, pids=(os.getpid(),))
        with mock.patch("lodger.fence.systemd_memory", return_value=(False, "cgroup v1")):
            cur, _ = f.memory()
            self.assertGreater(cur, 0)                     # not 0 from a missing memory.current
            self.assertFalse(f.hard())

    def test_not_judged_before_it_runs(self):
        f = self.fenced({"memory.max": "max"}, pids=())
        self.assertFalse(f.hard())
        self.assertIsNone(f._hard)                         # asked again once the unit has processes

    def test_user_manager_without_memory_controller(self):
        uid = os.getuid()
        with machine("desktop-amd", writable=True) as root:
            write(root, "/sys/fs/cgroup/cgroup.controllers", "cpu io memory pids\n")
            write(root, "/proc/self/cgroup", f"0::/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/x.scope\n")
            mgr = f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/cgroup.controllers"
            write(root, mgr, "cpu memory pids\n")
            self.assertEqual(fence.systemd_memory(), (True, None))
            write(root, mgr, "cpu pids\n")
            self.assertFalse(fence.systemd_memory()[0])
            os.remove(os.path.join(root, "sys/fs/cgroup/cgroup.controllers"))
            self.assertIn("cgroup v1", fence.systemd_memory()[1])


class SystemdKillTest(unittest.TestCase):
    """Stopping a model must not wait on systemd: under memory pressure (when the watchdog acts) starting
    systemctl and the D-Bus round trip can take seconds, or hang."""

    def fenced(self):
        with mock.patch("lodger.fence.mode", return_value=("systemd", "systemd user session")), \
                mock.patch("subprocess.Popen"):
            f = fence.Fenced(["x"], {}, {"MemoryMax": str(1 << 30)}, name="lodger-1-3")
        f.close()
        return f

    @staticmethod
    def hung(cmd, **kw):
        if "timeout" not in kw:
            raise AssertionError(f"{cmd} would wait forever on a hung systemd")
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])

    def test_kill_writes_the_units_cgroup_kill(self):
        f = self.fenced()
        with tempfile.TemporaryDirectory() as cg:
            open(os.path.join(cg, "cgroup.kill"), "w").close()
            f.cg = cg
            with mock.patch("lodger.fence.subprocess.run", side_effect=self.hung) as run:
                f.kill(signal.SIGKILL)
            with open(os.path.join(cg, "cgroup.kill")) as fh:
                self.assertEqual(fh.read(), "1")
        run.assert_not_called()

    def test_a_hung_systemctl_never_hangs_the_watchdog(self):
        f = self.fenced()
        with mock.patch("lodger.fence.subprocess.run", side_effect=self.hung):
            self.assertIsNone(f.cgroup())
            self.assertEqual(f.pids(), [])
            f.kill(signal.SIGKILL)
            f.kill(signal.SIGTERM)

    def test_sigkill_with_no_cgroup_known_asks_systemd_once_at_most(self):
        f = self.fenced()
        calls = []
        with mock.patch.object(fence, "_manager", return_value="/nonexistent"), \
                mock.patch.object(fence, "_systemctl", side_effect=lambda *a: calls.append(a[0])):
            f.kill(signal.SIGKILL)
            f.kill(signal.SIGKILL)                     # a systemd that didn't answer isn't asked every tick
            f.kill(signal.SIGTERM)
        self.assertEqual(calls, ["show"])

    def test_signals_go_to_the_units_processes_not_through_systemd(self):
        f = self.fenced()
        with tempfile.TemporaryDirectory() as cg:
            with open(os.path.join(cg, "cgroup.procs"), "w") as fh:
                fh.write("4001\n4002\n")
            f.cg = cg
            with mock.patch.object(fence, "_systemctl") as ctl, mock.patch("lodger.fence.os.kill") as kill:
                f.kill(signal.SIGTERM)
                f.kill(signal.SIGKILL)                 # no cgroup.kill (a kernel before 5.14): one by one
        ctl.assert_not_called()
        self.assertEqual(kill.call_args_list, [mock.call(4001, signal.SIGTERM), mock.call(4002, signal.SIGTERM),
                                               mock.call(4001, signal.SIGKILL), mock.call(4002, signal.SIGKILL)])

    def test_the_units_cgroup_is_found_without_systemctl(self):
        f = self.fenced()
        with tempfile.TemporaryDirectory() as mgr:
            os.makedirs(os.path.join(mgr, "app.slice", "lodger-1-3.service"))
            with mock.patch.object(fence, "_manager", return_value=mgr), mock.patch.object(fence, "_systemctl") as ctl:
                self.assertEqual(f.cgroup(), os.path.join(mgr, "app.slice", "lodger-1-3.service"))
        ctl.assert_not_called()

    def test_stop_gives_up_on_a_hung_systemctl(self):
        f = self.fenced()
        f.proc.wait.return_value = 0
        with mock.patch("lodger.fence.subprocess.run", side_effect=self.hung):
            f.stop()


class OrphanTest(unittest.TestCase):
    """Models a lodger that is gone left running: found by name and by LODGER_FENCE_NAME, then stopped."""
    UNITS = ("lodger.service loaded active running lodger: local AI that steps aside for your apps\n"
             "lodger-4242-3.service loaded active running model engine\n"
             "lodger-5151.service loaded active running model chat\n"
             "● lodger-4243-1.service loaded failed failed model engine\n")

    def setUp(self):
        self.cg = tempfile.TemporaryDirectory()
        for n in ("lodger-4242-2", "lodger-5151-1", "lodger-77.service", "app-foo.scope"):
            os.mkdir(os.path.join(self.cg.name, n))

    def tearDown(self):
        self.cg.cleanup()

    def found(self, runs=None):
        def run(cmd, **kw):
            if runs is not None:
                runs.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, self.UNITS if "list-units" in cmd else "", "")
        with machine("desktop-amd", writable=True) as root:
            write(root, "/proc/100/environ", "HOME=/x\0LODGER_FENCE_NAME=lodger-4242-1\0")
            write(root, "/proc/300/environ", "LODGER_FENCE_NAME=lodger-5151-2\0")
            write(root, "/proc/400/environ", "X_LODGER_FENCE_NAME=lodger-4242-9\0")      # not the variable
            write(root, "/proc/4242/cmdline", "bash\0")                                   # pid reused by another program
            write(root, "/proc/5151/cmdline", "python3\0/home/u/.local/bin/lodger\0serve\0")
            with mock.patch("lodger.fence.shutil.which", return_value="/usr/bin/systemctl"), \
                    mock.patch("lodger.fence.subprocess.run", side_effect=run), \
                    mock.patch("lodger.fence.delegated", return_value=(self.cg.name, None)), \
                    mock.patch("lodger.fence.os.kill") as kill, \
                    mock.patch("lodger.fence._kill_cgroup") as killcg:
                if runs is None:
                    return fence.find_orphans()
                return fence.reap_orphans(), kill, killcg

    def test_find(self):
        got = {(o["kind"], o["name"]): o for o in self.found()}
        self.assertEqual(set(got), {("systemd", "lodger-4242-3"), ("cgroup", "lodger-4242-2"), ("process", "lodger-4242-1")})
        self.assertEqual(got[("process", "lodger-4242-1")]["where"], [100])

    def test_reap(self):
        runs = []
        done, kill, killcg = self.found(runs)
        self.assertEqual(len(done), 3)
        self.assertIn(["systemctl", "--user", "kill", "-s", "KILL", "lodger-4242-3.service"], runs)
        self.assertIn(["systemctl", "--user", "stop", "lodger-4242-3.service"], runs)
        self.assertFalse([c for c in runs if "lodger.service" in c or "lodger-5151.service" in c])
        killcg.assert_called_once_with(os.path.join(self.cg.name, "lodger-4242-2"))
        kill.assert_called_once_with(100, signal.SIGKILL)

    def test_owner_alive(self):
        self.assertTrue(fence.owner_alive(os.getpid()))
        self.assertFalse(fence.owner_alive(DEAD))

    def test_real_left_behind_program_is_stopped(self):
        p = subprocess.Popen(["sleep", "30"], env=dict(os.environ, LODGER_FENCE_NAME=f"lodger-{DEAD}-1"))
        try:
            time.sleep(0.2)
            with mock.patch("lodger.fence.shutil.which", return_value=None), \
                    mock.patch("lodger.fence.delegated", return_value=(None, "test")):
                self.assertIn(f"lodger-{DEAD}-1", [o["name"] for o in fence.find_orphans()])
                self.assertTrue(fence.reap_orphans())
            self.assertEqual(p.wait(timeout=5), -signal.SIGKILL)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()


class ParentDeathTest(unittest.TestCase):
    def setUp(self):
        fence._mode = None

    def tearDown(self):
        fence._mode = None

    def test_program_outlives_the_thread_that_started_it(self):
        box = {}
        with mock.patch.dict(os.environ, {"LODGER_FENCE": "none"}):
            t = threading.Thread(target=lambda: box.setdefault(
                "f", fence.Fenced(["sleep", "30"], {}, {}, stdout=subprocess.DEVNULL)))
            t.start()
            t.join()
            time.sleep(0.3)
            f = box["f"]
            try:
                self.assertIsNone(f.proc.poll())          # serve starts engines from threads that end
            finally:
                f.stop()

    @unittest.skipUnless(fence.pdeathsig(), "needs util-linux setpriv --pdeathsig")
    def test_program_dies_with_lodger(self):
        code = ("import subprocess, time\n"
                "from lodger import fence\n"
                "f = fence.Fenced(['sleep', '30'], {}, {}, stdout=subprocess.DEVNULL)\n"
                "time.sleep(0.2)\n"
                "print(f.proc.pid, flush=True)\n"
                "time.sleep(30)\n")
        p = subprocess.Popen([sys.executable, "-c", code], cwd=REPO, stdout=subprocess.PIPE, text=True,
                             env=dict(os.environ, LODGER_FENCE="none"))
        child = int(p.stdout.readline())
        p.kill()                                           # lodger is killed: no chance to stop its model
        p.wait()
        p.stdout.close()
        t0 = time.time()
        while time.time() - t0 < 5 and not zombie_or_gone(child):
            time.sleep(0.05)
        gone = zombie_or_gone(child)
        if not gone:
            os.kill(child, signal.SIGKILL)
        self.assertTrue(gone)


class FenceSafetyHardeningTest(unittest.TestCase):
    def setUp(self):
        fence._mode = None

    def tearDown(self):
        fence._mode = None

    def test_stop_survives_double_timeout_expired(self):
        with mock.patch("lodger.fence.mode", return_value=("systemd", "systemd user session")), \
                mock.patch("subprocess.Popen"):
            f = fence.Fenced(["x"], {}, {"MemoryMax": str(1 << 30)}, name="lodger-1-9")
        f.proc.wait.side_effect = [
            subprocess.TimeoutExpired("x", 10),
            subprocess.TimeoutExpired("x", 10),
        ]
        f.proc.poll.return_value = None
        with mock.patch.object(fence, "_systemctl") as ctl:
            f.stop()
        ctl.assert_any_call("stop", "lodger-1-9.service")
        self.assertNotIn(f, fence._live)

    def test_run_returns_partial_output_and_sigkill_on_double_timeout(self):
        with mock.patch("lodger.fence.mode", return_value=("none", "test")), \
                mock.patch("subprocess.Popen") as popen:
            proc = popen.return_value
            proc.args = ["stuck"]
            proc.pid = 999999
            proc.returncode = None
            proc.poll.return_value = None
            proc.stdout = mock.MagicMock()
            proc.stderr = mock.MagicMock()
            proc.communicate.side_effect = [
                subprocess.TimeoutExpired("stuck", 1, output=b"part1\n", stderr=b"err1\n"),
                subprocess.TimeoutExpired("stuck", 10, output=b"part1\npart2\n", stderr=None),
            ]
            proc.wait.side_effect = [
                subprocess.TimeoutExpired("stuck", 10),
                subprocess.TimeoutExpired("stuck", 10),
            ]
            with mock.patch("lodger.fence.os.kill"), mock.patch("lodger.fence._group", return_value=[]):
                r = fence.run(["stuck"], {}, {}, timeout=1)
        self.assertEqual(r.returncode, -signal.SIGKILL)
        self.assertEqual(r.stdout, "part1\npart2\n")
        self.assertEqual(r.stderr, "err1\n")
        proc.stdout.close.assert_called_once()
        proc.stderr.close.assert_called_once()

    def test_systemd_kill_without_cgroup_uses_systemctl_then_falls_back_to_proc_pid(self):
        with mock.patch("lodger.fence.mode", return_value=("systemd", "systemd user session")), \
                mock.patch("subprocess.Popen"):
            f = fence.Fenced(["x"], {}, {"MemoryMax": str(1 << 30)}, name="lodger-1-10")
        f.close()
        f.proc.pid = 42424
        f.proc.poll.return_value = None

        # Responsive systemctl returning empty cgroup on show, then succeeding on kill
        calls = []

        def ctl_ok(*a):
            calls.append(a)
            if a[0] == "show":
                return subprocess.CompletedProcess(a, 0, "", "")
            return subprocess.CompletedProcess(a, 0, "", "")

        with mock.patch.object(fence, "_manager", return_value="/nonexistent"), \
                mock.patch.object(fence, "_systemctl", side_effect=ctl_ok), \
                mock.patch("lodger.fence.os.kill") as okill:
            f.kill(signal.SIGTERM)
        self.assertEqual([c[0] for c in calls], ["show", "kill"])
        self.assertIn("-s", calls[1])
        self.assertIn("TERM", calls[1])
        okill.assert_not_called()

        # When systemctl kill fails (unit not started yet), fall back to signaling proc.pid
        with mock.patch.object(fence, "_manager", return_value="/nonexistent"), \
                mock.patch.object(fence, "_systemctl", return_value=subprocess.CompletedProcess([], 1, "", "")), \
                mock.patch("lodger.fence.os.kill") as okill:
            f.kill(signal.SIGKILL)
        okill.assert_called_once_with(42424, signal.SIGKILL)

    def test_make_cgroup_and_init_clean_up_directory_on_failure(self):
        with tempfile.TemporaryDirectory() as parent:
            with open(os.path.join(parent, "cgroup.subtree_control"), "w") as fh:
                fh.write("memory\n")
            with mock.patch("lodger.fence.mode", return_value=("cgroup", "test")), \
                    mock.patch("lodger.fence.delegated", return_value=(parent, None)), \
                    mock.patch("subprocess.Popen", side_effect=OSError("boom")):
                with self.assertRaises(OSError):
                    fence.Fenced(["x"], {}, {}, name="lodger-cleanup-1")
                self.assertFalse(os.path.exists(os.path.join(parent, "lodger-cleanup-1")))

            # Limit write error inside _make_cgroup also removes directory
            d_bad = os.path.join(parent, "lodger-cleanup-2")
            with mock.patch("lodger.fence.mode", return_value=("cgroup", "test")), \
                    mock.patch("lodger.fence.delegated", return_value=(parent, None)):
                orig_open = open

                def bad_open(p, mode="r", *a, **kw):
                    if p == os.path.join(d_bad, "memory.max") and "w" in mode:
                        raise OSError("einval")
                    return orig_open(p, mode, *a, **kw)

                # Simulate memory.max existing on cgroupfs without placing a real file that blocks tmpfs rmdir
                orig_exists = os.path.exists

                def fake_exists(p):
                    return True if p == os.path.join(d_bad, "memory.max") else orig_exists(p)

                with mock.patch("os.path.exists", side_effect=fake_exists), \
                        mock.patch("builtins.open", side_effect=bad_open):
                    with self.assertRaises(OSError):
                        fence.Fenced(["x"], {}, {"MemoryMax": "1024"}, name="lodger-cleanup-2")
                self.assertFalse(os.path.exists(d_bad))

    def test_none_fence_pids_continues_after_leader_exits_and_latches_done(self):
        with mock.patch.dict(os.environ, {"LODGER_FENCE": "none"}):
            f = fence.Fenced(["sh", "-c", "sleep 30 &"], {}, {}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                t0 = time.monotonic()
                while f.proc.poll() is None and time.monotonic() - t0 < 5:
                    time.sleep(0.05)
                self.assertIsNotNone(f.proc.poll())      # sh leader exited
                surviving = f.pids()
                self.assertTrue(surviving)               # background sleep is still tracked
                f.stop()
                self.assertEqual(f.pids(), [])
                self.assertTrue(f._group_done)
                with mock.patch("lodger.fence._group", return_value=[99999]):
                    self.assertEqual(f.pids(), [])       # latched against PID reuse
            finally:
                if f in fence._live:
                    f.stop()

    def test_pty_interactive_fence_hands_and_restores_foreground_tty(self):
        script = (
            "import os, pty, fcntl, signal, termios, sys\n"
            "from lodger import fence\n"
            "os.setsid()\n"
            "master, slave = pty.openpty()\n"
            "fcntl.ioctl(slave, termios.TIOCSCTTY, 0)\n"
            "os.dup2(slave, 0)\n"
            "os.close(slave)\n"
            "os.environ['LODGER_FENCE'] = 'none'\n"
            "f = fence.Fenced([sys.executable, '-c', "
            "'import sys; open(\"/dev/tty\"); print(sys.stdin.readline().strip(), flush=True)'], "
            "{}, {}, stdin=None, stdout=os.dup(1), pty=True)\n"
            "os.write(master, b'hello-pty\\n')\n"
            "rc = f.wait(timeout=5)\n"
            "f.close()\n"
            "assert rc == 0, rc\n"
            "assert os.tcgetpgrp(0) == os.getpgrp()\n"
            "signal.signal(signal.SIGHUP, signal.SIG_IGN)\n"
            "os.close(master)\n"
        )
        r = subprocess.run([sys.executable, "-c", script], cwd=REPO, capture_output=True, text=True, timeout=10)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("hello-pty", r.stdout)

    def test_group_ignores_zombie_processes(self):
        stats = {
            "/proc/100/stat": "100 (sleep) S 1 100 100 0 0",
            "/proc/101/stat": "101 (sleep) Z 1 100 100 0 0",
            "/proc/102/stat": "102 (sleep) X 1 100 100 0 0",
        }
        with mock.patch("lodger.host.listdir", return_value=["100", "101", "102"]), \
                mock.patch("lodger.host.read", side_effect=lambda p: stats.get(p)):
            self.assertEqual(fence._group(100), [100])


class CgroupTeardownAndCreationTest(unittest.TestCase):
    def setUp(self):
        fence._mode = None

    def tearDown(self):
        fence._mode = None

    def test_real_kill_cgroup_with_cgroup_kill_and_sigkill_fallback(self):
        with tempfile.TemporaryDirectory() as root:
            cg_kill = os.path.join(root, "lodger-1-1")
            os.mkdir(cg_kill)
            procs_kill = os.path.join(cg_kill, "cgroup.procs")
            kill_file = os.path.join(cg_kill, "cgroup.kill")
            with open(procs_kill, "w") as f:
                f.write("4242\n")
            with open(kill_file, "w") as f:
                f.write("")

            real_open = open
            wrote = []

            def fake_open(path, mode="r", *a, **kw):
                fh = real_open(path, mode, *a, **kw)
                if path == kill_file and "w" in mode:
                    orig_write = fh.write

                    def clearing_write(s):
                        wrote.append(s)
                        res = orig_write(s)
                        with real_open(procs_kill, "w") as pf:
                            pf.write("")
                        return res

                    fh.write = clearing_write
                return fh

            with mock.patch("builtins.open", side_effect=fake_open), \
                    mock.patch("lodger.fence.os.rmdir") as rmdir_m, \
                    mock.patch("lodger.fence.time.sleep"):
                fence._kill_cgroup(cg_kill)
            self.assertEqual(wrote, ["1"])
            rmdir_m.assert_called_once_with(cg_kill)

            cg_sig = os.path.join(root, "lodger-1-2")
            os.mkdir(cg_sig)
            procs_sig = os.path.join(cg_sig, "cgroup.procs")
            with open(procs_sig, "w") as f:
                f.write("4242\n4243\n")
            killed = []

            def fake_kill(pid, sig):
                killed.append((pid, sig))
                if len(killed) >= 2:
                    with open(procs_sig, "w") as pf:
                        pf.write("")

            with mock.patch("lodger.fence.os.kill", side_effect=fake_kill), \
                    mock.patch("lodger.fence.os.rmdir") as rmdir_m2, \
                    mock.patch("lodger.fence.time.sleep"):
                fence._kill_cgroup(cg_sig)
            self.assertEqual(killed, [(4242, signal.SIGKILL), (4243, signal.SIGKILL)])
            rmdir_m2.assert_called_once_with(cg_sig)

    def test_make_cgroup_enables_memory_and_cleans_up_on_missing_memory_max(self):
        with tempfile.TemporaryDirectory() as parent:
            with open(os.path.join(parent, "cgroup.subtree_control"), "w") as f:
                f.write("cpu\n")
            f1 = object.__new__(fence.Fenced)
            f1.name, f1.cg, f1.cap = "lodger-mk-1", None, 1 << 30
            f1.props = {"MemoryMax": "1G", "MemorySwapMax": "0", "CPUWeight": "100", "IOWeight": "100"}
            with mock.patch("lodger.fence.delegated", return_value=(parent, None)):
                with self.assertRaises(SystemExit) as cm:
                    f1._make_cgroup()
            self.assertIn("memory controller", str(cm.exception))
            self.assertFalse(os.path.exists(os.path.join(parent, "lodger-mk-1")))
            with open(os.path.join(parent, "cgroup.subtree_control")) as f:
                self.assertEqual(f.read(), "+memory")

            f2 = object.__new__(fence.Fenced)
            f2.name, f2.cg, f2.cap = "lodger-mk-2", None, 1 << 30
            f2.props = {"MemoryMax": "1G", "MemorySwapMax": "0", "CPUWeight": "100", "IOWeight": "100"}
            with open(os.path.join(parent, "cgroup.subtree_control"), "w") as f:
                f.write("memory cpu\n")
            child = os.path.join(parent, "lodger-mk-2")

            orig_mkdir = os.mkdir

            def mkdir_with_files(path, *a, **kw):
                orig_mkdir(path, *a, **kw)
                for fn in ("memory.max", "memory.swap.max", "cpu.weight", "io.weight"):
                    open(os.path.join(path, fn), "w").close()

            with mock.patch("lodger.fence.delegated", return_value=(parent, None)), \
                    mock.patch("lodger.fence.os.mkdir", side_effect=mkdir_with_files):
                made = f2._make_cgroup()
            self.assertEqual(made, child)
            with open(os.path.join(child, "memory.max")) as f:
                self.assertEqual(f.read(), "1G")
            with open(os.path.join(child, "memory.swap.max")) as f:
                self.assertEqual(f.read(), "0")

    def test_stop_and_close_retry_loops_and_tty_pgid_restore(self):
        with tempfile.TemporaryDirectory() as cg:
            f = object.__new__(fence.Fenced)
            f.kind, f.name, f.cg, f.cap = "cgroup", "lodger-retry", cg, 0
            f._timer, f._tty_pgid = None, 777
            f.proc = mock.MagicMock()
            f.proc.wait.return_value = 0
            f.proc.poll.return_value = 0
            pids_seq = [[9001], []]
            rmdir_calls = [0]
            real_rmdir = os.rmdir

            def flaky_rmdir(path):
                rmdir_calls[0] += 1
                if rmdir_calls[0] == 1:
                    raise OSError(16, "busy")
                real_rmdir(path)

            with mock.patch.object(f, "pids", side_effect=lambda: pids_seq.pop(0) if pids_seq else []), \
                    mock.patch.object(f, "kill") as kill_m, \
                    mock.patch("lodger.fence.os.rmdir", side_effect=flaky_rmdir), \
                    mock.patch("lodger.fence.signal.pthread_sigmask", return_value=set()) as mask_m, \
                    mock.patch("lodger.fence.os.tcsetpgrp") as tcset_m, \
                    mock.patch("lodger.fence.time.sleep"):
                f.stop()
            kill_m.assert_any_call(signal.SIGTERM)
            kill_m.assert_any_call(signal.SIGKILL)
            tcset_m.assert_called_once_with(0, 777)
            self.assertEqual(mask_m.call_count, 2)
            self.assertEqual(rmdir_calls[0], 2)


class MemoryHighPsiAndDmemTest(unittest.TestCase):
    def test_set_memory_high_writes_bytes_and_max_and_tracks_state(self):
        with tempfile.TemporaryDirectory() as cg:
            mh = os.path.join(cg, "memory.high")
            with open(mh, "w") as fh:
                fh.write("max\n")
            with mock.patch("lodger.fence.mode", return_value=("systemd", "systemd user session")), \
                    mock.patch("subprocess.Popen"):
                f = fence.Fenced(["x"], {}, {"MemoryMax": str(4 << 30)}, name="lodger-1-50")
            f.close()
            self.assertIsNone(f.memory_high)
            f.cg = cg

            self.assertTrue(f.set_memory_high(2 << 30))
            self.assertEqual(f.memory_high, 2 << 30)
            with open(mh) as fh:
                self.assertEqual(fh.read(), str(2 << 30))

            # Rejects non-positive limits without overwriting memory.high
            self.assertFalse(f.set_memory_high(0))
            self.assertFalse(f.set_memory_high(-4096))
            self.assertEqual(f.memory_high, 2 << 30)
            with open(mh) as fh:
                self.assertEqual(fh.read(), str(2 << 30))

            # None resets back to "max"
            self.assertTrue(f.set_memory_high(None))
            self.assertIsNone(f.memory_high)
            with open(mh) as fh:
                self.assertEqual(fh.read(), "max")

            # Rejects invalid values without raising
            self.assertFalse(f.set_memory_high(True))
            self.assertFalse(f.set_memory_high("not-a-number"))
            self.assertFalse(f.set_memory_high(float("inf")))

    def test_set_memory_high_discovers_systemd_cgroup_and_handles_missing_or_unwritable(self):
        with tempfile.TemporaryDirectory() as mgr:
            unit_cg = os.path.join(mgr, "app.slice", "lodger-1-51.service")
            os.makedirs(unit_cg)
            mh = os.path.join(unit_cg, "memory.high")
            with open(mh, "w") as fh:
                fh.write("max\n")
            with mock.patch("lodger.fence.mode", return_value=("systemd", "systemd user session")), \
                    mock.patch("subprocess.Popen"):
                f = fence.Fenced(["x"], {}, {}, name="lodger-1-51")
            f.close()
            with mock.patch.object(fence, "_manager", return_value=mgr):
                self.assertTrue(f.set_memory_high(1 << 30))
            self.assertEqual(f.memory_high, 1 << 30)
            with open(mh) as fh:
                self.assertEqual(fh.read(), str(1 << 30))

            # Missing memory.high file -> False, does not create file
            os.remove(mh)
            self.assertFalse(f.set_memory_high(512 << 20))
            self.assertFalse(os.path.exists(mh))
            self.assertEqual(f.memory_high, 1 << 30)

        # 'none' fence has no cgroup -> returns False safely
        with mock.patch("lodger.fence.mode", return_value=("none", "test")), \
                mock.patch("subprocess.Popen"):
            f_none = fence.Fenced(["x"], {}, {}, name="lodger-1-52")
        f_none.close()
        self.assertFalse(f_none.set_memory_high(1 << 30))
        self.assertIsNone(f_none.memory_high)

    def test_read_memory_psi_parses_valid_and_rejects_malformed_or_missing(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "memory")
            self.assertIsNone(fence.read_memory_psi(p))

            with open(p, "w") as fh:
                fh.write("some avg10=18.42 avg60=5.10 avg300=1.20 total=123456\n"
                         "full avg10=2.00 avg60=0.50 avg300=0.10 total=999\n")
            self.assertAlmostEqual(fence.read_memory_psi(p), 18.42)

            with open(p, "w") as fh:
                fh.write("some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n")
            self.assertEqual(fence.read_memory_psi(p), 0.0)

            for bad in ("", "full avg10=12.00 avg60=0.00\n", "some avg10=nope\n",
                        "some avg10=nan\n", "some avg10=inf\n", "some avg10=-1.0\n",
                        "some avg10=100.01\n", "some avg10=250.0\n"):
                with open(p, "w") as fh:
                    fh.write(bad)
                self.assertIsNone(fence.read_memory_psi(p), bad)

            with open(p, "w") as fh:
                fh.write("some avg10=100.00 avg60=50.00 avg300=10.00 total=10\n")
            self.assertEqual(fence.read_memory_psi(p), 100.0)

        # Default path respects machine() host.ROOT
        with machine("desktop-amd", writable=True) as root:
            write(root, "/proc/pressure/memory", "some avg10=22.50 avg60=10.00 avg300=4.00 total=42\n")
            self.assertAlmostEqual(fence.read_memory_psi(), 22.50)

    def test_dmem_available_detects_controller_in_explicit_and_user_subtrees(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(fence.dmem_available(d))
            with open(os.path.join(d, "cgroup.controllers"), "w") as fh:
                fh.write("cpu memory pids\n")
            self.assertFalse(fence.dmem_available(d))
            with open(os.path.join(d, "cgroup.controllers"), "w") as fh:
                fh.write("cpu memory pids dmem\n")
            self.assertTrue(fence.dmem_available(d))
            with mock.patch("lodger.fence.mode", return_value=("cgroup", "delegated")), \
                    mock.patch("lodger.fence.delegated", return_value=(d, None)):
                self.assertTrue(fence.dmem_available())
            with mock.patch("lodger.fence.mode", return_value=("none", "no fence")), \
                    mock.patch("lodger.fence.delegated", return_value=(d, None)):
                self.assertFalse(fence.dmem_available())

        uid = os.getuid()
        with machine("desktop-amd", writable=True) as root:
            write(root, "/proc/self/cgroup", f"0::/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/x.scope\n")
            mgr_ctl = f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service/cgroup.controllers"
            write(root, mgr_ctl, "cpu memory pids\n")
            with mock.patch("lodger.fence.mode", return_value=("systemd", "systemd user session")):
                self.assertFalse(fence.dmem_available())
            write(root, mgr_ctl, "cpu memory pids dmem\n")
            with mock.patch("lodger.fence.mode", return_value=("systemd", "systemd user session")):
                self.assertTrue(fence.dmem_available())
            # In cgroup mode, must NOT fall through to _manager()
            with mock.patch("lodger.fence.mode", return_value=("cgroup", "delegated")), \
                    mock.patch("lodger.fence.delegated", return_value=(None, "none")):
                self.assertFalse(fence.dmem_available())
            # Explicit cgroup_root inside fixture uses host.read() before _text()
            write(root, "/sys/fs/cgroup/cgroup.controllers", "cpu memory dmem\n")
            self.assertTrue(fence.dmem_available("/sys/fs/cgroup"))
            write(root, "/sys/fs/cgroup/cgroup.controllers", "cpu memory\n")
            self.assertFalse(fence.dmem_available("/sys/fs/cgroup"))

    def test_own_memory_includes_swap_unevictable_and_status_lck_pin_swap(self):
        with tempfile.TemporaryDirectory() as cg:
            with open(os.path.join(cg, "memory.max"), "w") as fh:
                fh.write("max\n")
            with open(os.path.join(cg, "memory.stat"), "w") as fh:
                fh.write(f"anon {300 << 20}\nshmem {100 << 20}\nunevictable {500 << 20}\nfile {2 << 30}\n")
            with open(os.path.join(cg, "memory.swap.current"), "w") as fh:
                fh.write(f"{400 << 20}\n")
            with mock.patch("lodger.fence.mode", return_value=("systemd", "systemd user session")), \
                    mock.patch("subprocess.Popen"):
                f = fence.Fenced(["x"], {}, {"MemoryMax": str(1 << 30)}, name="lodger-1-60")
            f.close()
            f.cg = cg
            f.pids = lambda: [123]
            with mock.patch("lodger.fence.systemd_memory", return_value=(False, "not delegated")):
                self.assertEqual(f.own_memory(), (300 + 100 + 500 + 400) << 20)
                self.assertTrue(f.over_cap())

        with machine("desktop-amd", writable=True) as root:
            write(root, "/proc/777/status",
                  "RssAnon:\t100 kB\nRssShmem:\t50 kB\nVmSwap:\t200 kB\nVmLck:\t300 kB\nVmPin:\t400 kB\n")
            self.assertEqual(fence._anon(777), (100 + 50 + 200 + 300 + 400) * 1024)

    def test_hard_allows_one_page_upward_rounding(self):
        page = fence._page_size()
        with tempfile.TemporaryDirectory() as cg:
            cap = (1 << 30) - 100
            with open(os.path.join(cg, "memory.max"), "w") as fh:
                fh.write(f"{cap + page}\n")
            with mock.patch("lodger.fence.mode", return_value=("systemd", "systemd user session")), \
                    mock.patch("subprocess.Popen"):
                f = fence.Fenced(["x"], {}, {"MemoryMax": str(cap)}, name="lodger-1-61")
            f.close()
            f.cg = cg
            f.pids = lambda: [123]
            self.assertTrue(f.hard())

            # Exceeding cap + page is still rejected
            with open(os.path.join(cg, "memory.max"), "w") as fh:
                fh.write(f"{cap + page * 2}\n")
            f._hard = None
            with mock.patch("lodger.fence.systemd_memory", return_value=(False, "too high")):
                self.assertFalse(f.hard())

    def test_cgroup_lazy_lookup_is_thread_safe(self):
        with mock.patch("lodger.fence.mode", return_value=("systemd", "systemd user session")), \
                mock.patch("subprocess.Popen"):
            f = fence.Fenced(["x"], {}, {}, name="lodger-1-62")
        f.close()
        calls = [0]
        barrier = threading.Barrier(4)

        def slow_ctl(*a):
            calls[0] += 1
            time.sleep(0.05)
            return subprocess.CompletedProcess(a, 0, "/user.slice/lodger-1-62.service\n", "")

        results = []
        with mock.patch.object(fence, "_manager", return_value="/nonexistent"), \
                mock.patch.object(fence, "_systemctl", side_effect=slow_ctl):
            def worker():
                barrier.wait(5)
                results.append(f.cgroup())

            threads = [threading.Thread(target=worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(5)
        self.assertEqual(calls[0], 1)
        self.assertEqual(results, ["/sys/fs/cgroup/user.slice/lodger-1-62.service"] * 4)

    def test_owner_alive_parses_full_cmdline_and_rejects_unrelated_commands(self):
        with machine("desktop-amd", writable=True) as root:
            cases = [
                (1001, "/usr/bin/lodger\0serve\0", True),
                (1002, "python3\0-u\0-O\0-B\0-X\0utf8\0-m\0lodger\0serve\0", True),
                (1003, "python3\0-u\0-O\0-W\0ignore\0-m\0lodger.cli\0run\0", True),
                (1004, "python3.14\0-m\0lodger.serve\0", True),
                (1005, "/usr/bin/env\0FOO=1\0python3\0-u\0/home/u/.local/bin/lodger\0serve\0", True),
                (1006, "vim\0/home/u/Projects/lodger\0", False),
                (1007, "cat\0/usr/bin/lodger\0", False),
                (1008, "python3\0script.py\0/home/u/Projects/lodger\0", False),
                (1009, "python3\0-c\0print('lodger')\0", False),
                (1010, "bash\0-c\0cd /path/to/lodger\0", False),
            ]
            for pid, cmdline, expected in cases:
                write(root, f"/proc/{pid}/cmdline", cmdline)
                self.assertEqual(fence.owner_alive(pid), expected, cmdline)


if __name__ == "__main__":
    unittest.main()
