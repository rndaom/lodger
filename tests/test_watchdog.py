"""The watchdog's wrong-card check, from the kernel's fdinfo (recorded desktop: pids 100/200 share a client
on the RX 7800 XT at 03:00.0 with ~413 MiB; pid 300 has ~2 MiB on the built-in graphics at 11:00.0)."""
import argparse
import contextlib
import io
import os
import signal
import subprocess
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from lodger import config, gpu, launch
from lodger.gpu import fdinfo, nvidia
from lodger.neighbors import Neighbors
from tests.support import FakeNVML, machine, write

MiB = 1 << 20


class FakeFence:
    def __init__(self, pids, gone=True):
        self._pids, self.signals, self._gone = pids, [], gone
        self.cap = None

    def pids(self):
        return self._pids

    def kill(self, sig):
        self.signals.append(sig)

    def gone(self):
        return self._gone

    def over_cap(self):
        return False

    def memory(self):
        return 0, 0


def wait_for(cond, limit=3.0):
    t0 = time.time()
    while time.time() - t0 < limit and not cond():
        time.sleep(0.01)
    return cond()


class FailClosedTest(unittest.TestCase):
    """The watchdog never leaves a model unwatched: a check it can't make stops the model."""

    def setUp(self):
        config.use(config.load(os.devnull))
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(config.use, None)
        self.quiet = contextlib.redirect_stderr(io.StringIO())
        self.quiet.__enter__()
        self.addCleanup(self.quiet.__exit__, None, None, None)

    def start(self, fence, out=None):
        w = launch.Watchdog(fence, False, out or self.tmp.name)
        w.start()
        self.addCleanup(w.join, 2)
        self.addCleanup(w.stop_flag.set)
        return w

    def test_an_error_in_a_check_stops_the_model_and_keeps_watching(self):
        f = FakeFence([], gone=False)
        with machine("desktop-amd"), mock.patch.object(launch.sysmem, "meminfo", return_value={}):
            w = self.start(f)
            self.assertTrue(wait_for(lambda: w.reason and f.signals.count(signal.SIGKILL) >= 3))
            self.assertIn("couldn't check", w.reason)
            self.assertIn("KeyError", w.reason)
            self.assertTrue(w.is_alive())
            self.assertTrue(w.healthy())

    def test_kill_is_retried_until_the_fence_is_empty(self):
        f = FakeFence([], gone=False)
        with machine("desktop-amd"):
            w = launch.Watchdog(f, False, self.tmp.name)
            w.kill("first")
            w.kill("second")
        self.assertEqual(w.reason, "first")
        self.assertEqual(f.signals, [signal.SIGKILL, signal.SIGKILL])

    def test_a_closed_terminal_never_stops_a_kill(self):
        f = FakeFence([], gone=False)
        closed = io.StringIO()
        closed.close()                                         # lodger's terminal went away
        with machine("desktop-amd"), contextlib.redirect_stderr(closed), contextlib.redirect_stdout(closed):
            w = launch.Watchdog(f, False, self.tmp.name)
            w.kill("only 100 MiB of RAM left")
        self.assertEqual(f.signals, [signal.SIGKILL])
        self.assertEqual(w.reason, "only 100 MiB of RAM left")

    def test_a_closed_terminal_never_ends_the_watching(self):
        f = FakeFence([], gone=False)
        closed = io.StringIO()
        closed.close()
        with machine("desktop-amd"), contextlib.redirect_stderr(closed), \
                mock.patch.object(launch.sysmem, "meminfo", return_value={}):
            w = self.start(f)
            self.assertTrue(wait_for(lambda: f.signals.count(signal.SIGKILL) >= 3))
            self.assertTrue(w.is_alive())

    def test_watching_is_false_once_the_thread_is_gone_with_the_model_alive(self):
        f = FakeFence([], gone=False)
        with machine("desktop-amd"):
            w = launch.Watchdog(f, False, self.tmp.name)
            w.reason = "only 100 MiB of RAM left"              # decided to stop it, then the thread died
            self.assertFalse(w.watching())
            f._gone = True
            self.assertTrue(w.watching())                      # nothing left to watch

    def test_logging_trouble_never_stops_the_watching(self):
        f = FakeFence([1234])
        low = {"MemTotal": 32 << 30, "MemAvailable": 100 * MiB}
        with machine("desktop-amd"), mock.patch.object(f, "memory", side_effect=OSError("disk full")):
            w = self.start(f, out=os.path.join(self.tmp.name, "missing", "folder"))     # watch.tsv can't be made
            time.sleep(0.3)
            self.assertTrue(w.healthy())
            self.assertIsNone(w.reason)
            with mock.patch.object(launch.sysmem, "meminfo", return_value=low):
                self.assertTrue(wait_for(lambda: w.reason))
        self.assertIn("RAM left", w.reason)

    def test_healthy_says_when_nobody_is_watching(self):
        with machine("desktop-amd"):
            w = launch.Watchdog(FakeFence([]), False, self.tmp.name)
            self.assertFalse(w.healthy())                       # not started
            w.start()
            self.assertTrue(w.healthy())
            w.beat -= 60                                        # stuck
            self.assertFalse(w.healthy())
            self.assertTrue(wait_for(w.healthy))                # it comes back once a check finishes
            w.stop_flag.set()
            w.join(2)
            self.assertFalse(w.healthy())

    def test_run_stops_the_model_when_the_watchdog_is_dead(self):
        class Proc(FakeFence):
            def wait(self, timeout=None):
                if signal.SIGKILL in self.signals:
                    return -9
                time.sleep(timeout)
                raise subprocess.TimeoutExpired("llama", timeout)
        f = Proc([])
        with machine("desktop-amd"):
            w = launch.Watchdog(f, False, self.tmp.name)        # never started: as good as dead
            self.assertEqual(launch.wait_watched(f, w, every=0.01), -9)
        self.assertIn("stopped watching", w.reason)


class SettleTest(unittest.TestCase):
    """An app already busy on the card is seen before lodger loads anything."""

    class Clock:
        def __init__(self):
            self.t = 1000.0

        def time(self):
            return self.t

        monotonic = time

        def sleep(self, s):
            self.t += s

    class Card:
        pci = "0000:03:00.0"

        def __init__(self, clock, busy):
            self.clock, self.busy = clock, busy

        def usage(self, pids):
            return {p: {"vram": 300 * MiB, "gtt": 0, "busy_ns": int(self.clock.t * 1e9 * self.busy), "cycles": {}}
                    for p in pids}

        def free(self, meminfo=None):
            return 12 << 30

    def settle(self, busy):
        clock = self.Clock()
        with mock.patch("lodger.launch.time", clock), mock.patch("lodger.neighbors.time", clock), \
                mock.patch.object(launch.sysmem, "pids", return_value=[4242]), \
                mock.patch.object(launch.sysmem, "app_name", return_value="game"), \
                mock.patch.object(launch.fence, "our_pids", return_value=[]):
            return launch.settle(self.Card(clock, busy))

    def test_a_busy_app_is_seen(self):
        self.assertIn("game is keeping the graphics card busy", self.settle(0.6) or "")

    def test_a_calm_card_is_free(self):
        self.assertIsNone(self.settle(0.01))


class AllowGpuTest(unittest.TestCase):
    def test_yes_at_the_question_also_asks_llama_cpp(self):
        a = argparse.Namespace(model="/m.gguf", ctx=None, min_ctx=4096, cpu_only=False, allow_gpu=False, leave_gpu=0,
                               threads=None, pretend_vram_free=None, pretend_ram_avail=None)
        with mock.patch.object(launch.sysmem, "dgpu", return_value=None), \
                mock.patch.object(launch.sys.stdin, "isatty", return_value=True), \
                mock.patch("builtins.input", return_value="y"), \
                mock.patch.object(launch, "gpu_blockers", return_value=None) as blockers, \
                mock.patch.object(launch.planner, "make", return_value={}) as make:
            launch.build_plan(a, True)
        self.assertTrue(blockers.call_args[0][0])
        self.assertTrue(make.call_args.kwargs["device_check"])


class NeighborsOrderTest(unittest.TestCase):
    def test_partial_scans_go_in_pid_order(self):
        seen = []

        class Card:
            pci = "0000:03:00.0"

            def usage(self, pids):
                seen.append(list(pids))
                return {p: fdinfo.empty() for p in pids}
        nb = Neighbors(Card(), ours=lambda: ())
        nb.gpu_pids = {200: "b", 100: "a", 30: "c"}            # found in this order by earlier full scans
        nb.scanned = time.monotonic()
        nb._sample()
        self.assertEqual(seen, [[30, 100, 200]])


class WrongCardTest(unittest.TestCase):
    def setUp(self):
        config.use(config.load(os.devnull))
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        config.use(None)
        self.tmp.cleanup()

    def check(self, pids, on_gpu, log=None):
        f = FakeFence(pids)
        w = launch.Watchdog(f, on_gpu, self.tmp.name, log=log)
        with contextlib.redirect_stderr(io.StringIO()):
            stopped = w.check_device()
        return stopped, w.reason, f.signals

    def test_per_card_counts_a_shared_client_once(self):
        with machine("desktop-amd"):
            card = sum(r["vram"] + r["gtt"] for r in fdinfo.clients("100").values())
            igpu = sum(r["vram"] + r["gtt"] for r in fdinfo.clients("300").values())
            self.assertEqual(fdinfo.per_card(["100", "200", "300"]), {"0000:03:00.0": card, "0000:11:00.0": igpu})
            self.assertGreater(card, 400 * MiB)

    def test_on_the_chosen_card(self):
        with machine("desktop-amd"):
            self.assertEqual(self.check(["100", "300"], True)[:2], (False, None))

    def test_on_another_card(self):
        with machine("desktop-amd"), mock.patch.object(launch, "OTHER_CARD", MiB):
            stopped, why, signals = self.check(["300"], True)
        self.assertTrue(stopped)
        self.assertIn("0000:11:00.0", why)
        self.assertIn("0000:03:00.0", why)
        self.assertTrue(signals)

    def test_processor_only_model_on_a_card(self):
        with machine("desktop-amd"):
            stopped, why, _ = self.check(["100"], False)
        self.assertTrue(stopped)
        self.assertIn("processor only", why)

    def test_log_line_still_counts(self):
        log = os.path.join(self.tmp.name, "engine.log")
        with open(log, "w") as f:
            f.write("llama_model_load: using device Vulkan0 (AMD Radeon 610M (RADV RAPHAEL)) (0000:11:00.0) - 500 MiB free\n")
        with machine("desktop-amd"):
            stopped, why, _ = self.check([], True, log=log)
        self.assertTrue(stopped)
        self.assertIn("0000:11:00.0", why)

    def test_skips_drm_other_devs_and_gates_sleepable_nvidia_on_holders(self):
        GiB = 1 << 30
        # 1. DRM card (sees_every_app=False) in other_devs is skipped because fdinfo.per_card already checked it
        drm_dev = mock.Mock(pci="0000:11:00.0", sees_every_app=False, vendor="AMD")
        drm_dev.asleep.return_value = False
        drm_dev.usage.side_effect = AssertionError("DRM other_dev.usage() should not be called")
        with machine("desktop-amd"):
            f = FakeFence(["100"])
            w = launch.Watchdog(f, True, self.tmp.name, other_devs=[drm_dev])
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertFalse(w.check_device())
        drm_dev.usage.assert_not_called()

        # 2. Awake NVIDIA dGPU with power/control=auto and no lodger /dev/nvidia0 holder -> never opens NVML
        with machine("laptop-nvidia", writable=True) as root:
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/control", "auto\n")
            nv = gpu.Device("0000:01:00.0")
            nv.usage = mock.Mock(side_effect=AssertionError("NVML opened for non-holder"))
            f = FakeFence([500])
            w = launch.Watchdog(f, False, self.tmp.name, other_devs=[nv])
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertFalse(w.check_device())
            self.assertIsNone(w.reason)
            nv.usage.assert_not_called()

            # 3. Once lodger PID 500 holds /dev/nvidia0, NVML IS queried and wrong-card use is killed
            os.symlink("/dev/nvidia0", os.path.join(root, "proc/500/fd/99"))
            nvidia._nvml = FakeNVML(procs={500: 1 * GiB})
            nv2 = gpu.Device("0000:01:00.0")
            f2 = FakeFence([500])
            w2 = launch.Watchdog(f2, False, self.tmp.name, other_devs=[nv2])
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertTrue(w2.check_device())
            self.assertEqual(f2.signals, [signal.SIGKILL])
            self.assertEqual(w2.evict_kind, "emergency_device")

        # 4. If nvidia.minor(dev) is None on a sleepable RTD3 card, skip NVML fallback polling so we don't wake it
        with machine("laptop-nvidia", writable=True) as root:
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/control", "auto\n")
            nv3 = gpu.Device("0000:01:00.0")
            nv3.usage = mock.Mock(side_effect=AssertionError("NVML opened when minor() is None on RTD3 card"))
            f3 = FakeFence([500])
            w3 = launch.Watchdog(f3, False, self.tmp.name, other_devs=[nv3])
            with mock.patch.object(launch.nvidia, "minor", return_value=None), \
                    contextlib.redirect_stderr(io.StringIO()):
                self.assertFalse(w3.check_device())
            self.assertIsNone(w3.reason)
            self.assertEqual(f3.signals, [])
            nv3.usage.assert_not_called()


class LlamaCmdFlagsTest(unittest.TestCase):
    def test_forwards_moe_cache_cpu_share_and_no_mmproj_offload(self):
        base = {"model": "/m.gguf", "ctx": 4096, "threads": 8, "ngl": 20, "n_cpu_moe": 10,
                "moe_cache_mib": 1024, "moe_cache_cpu_share": 0.25, "mmproj_offload": False}

        # Forwards moe_cache_cpu_share to device_args and emits --no-mmproj-offload when auto-shed
        a = SimpleNamespace(think=True, prompt=None, n=8, extra=["--mmproj", "/proj.gguf"])
        with mock.patch("lodger.engine.tool", return_value="/x/llama-cli"), \
                mock.patch("lodger.engine.device_args",
                           return_value=(["--device", "ROCm0", "-ngl", "20", "-ncmoe", "10",
                                          "--moe-cache-mib", "1024", "--moe-cache-cpu-share", "0.25"], {})) as da:
            cmd, _ = launch.llama_cmd(base, a, card=None)
        self.assertEqual(da.call_args.kwargs["moe_cache_cpu_share"], 0.25)
        self.assertIn("--moe-cache-cpu-share", cmd)
        self.assertIn("--no-mmproj-offload", cmd)

        # User already set --moe-cache-cpu-share and --no-mmproj-offload -> no duplicates
        a_dup = SimpleNamespace(think=True, prompt=None, n=8,
                                extra=["--mmproj", "/proj.gguf", "--no-mmproj-offload", "--moe-cache-cpu-share", "0.5"])
        with mock.patch("lodger.engine.tool", return_value="/x/llama-cli"), \
                mock.patch("lodger.engine.device_args", return_value=([], {})) as da_dup:
            cmd_dup, _ = launch.llama_cmd(base, a_dup, card=None)
        self.assertEqual(da_dup.call_args.kwargs["moe_cache_cpu_share"], 0.0)
        self.assertEqual(cmd_dup.count("--no-mmproj-offload"), 1)

        # Explicit --mmproj-offload in extra without planner extra_args override -> does not inject --no-mmproj-offload
        a_on = SimpleNamespace(think=True, prompt=None, n=8, extra=["--mmproj", "/proj.gguf", "--mmproj-offload"])
        with mock.patch("lodger.engine.tool", return_value="/x/llama-cli"), \
                mock.patch("lodger.engine.device_args", return_value=([], {})):
            cmd_on, _ = launch.llama_cmd(base, a_on, card=None)
        self.assertNotIn("--no-mmproj-offload", cmd_on)

        # Planner auto-shed mmproj with resolved extra_args -> strips --mmproj-offload and emits --no-mmproj-offload
        shed_plan = {**base, "extra_args": ["--mmproj", "/proj.gguf", "--no-mmproj-offload"]}
        with mock.patch("lodger.engine.tool", return_value="/x/llama-cli"), \
                mock.patch("lodger.engine.device_args", return_value=([], {})):
            cmd_shed, _ = launch.llama_cmd(shed_plan, a_on, card=None)
        self.assertNotIn("--mmproj-offload", cmd_shed)
        self.assertIn("--no-mmproj-offload", cmd_shed)

        # Plan without moe_cache_cpu_share and with mmproj_offload=True -> default 0.0 and no --no-mmproj-offload
        plain = {"model": "/m.gguf", "ctx": 4096, "threads": 8, "ngl": 20, "n_cpu_moe": 0, "mmproj_offload": True}
        with mock.patch("lodger.engine.tool", return_value="/x/llama-cli"), \
                mock.patch("lodger.engine.device_args", return_value=([], {})) as da_plain:
            cmd_plain, _ = launch.llama_cmd(plain, a, card=None)
        self.assertEqual(da_plain.call_args.kwargs["moe_cache_cpu_share"], 0.0)
        self.assertNotIn("--no-mmproj-offload", cmd_plain)


class FakeCard:
    """A card whose free memory the test sets (None: it can't be read, as during a reset or after unplugging)."""
    pci = "0000:03:00.0"
    integrated = False
    known = True

    def __init__(self, free, crashed=False, hot=None):
        self._free, self.crashed, self.hot = free, crashed, hot

    def free(self, mem=None, meminfo=None):
        return self._free

    def usage(self, pids):
        return {}

    def asleep(self):
        return False

    def crash_report(self):
        return self.crashed

    def too_hot(self, starting=False):
        return self.hot


class StopTest(unittest.TestCase):
    def setUp(self):
        config.use(config.load(os.devnull))
        self.addCleanup(config.use, None)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.quiet = contextlib.redirect_stderr(io.StringIO())
        self.quiet.__enter__()
        self.addCleanup(self.quiet.__exit__, None, None, None)

    def test_the_kernel_stops_the_model_first_when_memory_runs_out(self):
        props = launch.unit_props({"ram_cap": 8 << 30, "ngl": 0})
        self.assertEqual(props["OOMScoreAdjust"], "1000")

    def test_it_watches_the_card_the_model_was_planned_for(self):
        planned = FakeCard(10 << 30)
        with machine("desktop-amd"):                               # sysmem.dgpu() would pick the recorded card
            w = launch.Watchdog(FakeFence([]), True, self.tmp.name, keep=2 << 30, card=planned)
        self.assertIs(w.card, planned)

    def test_card_memory_that_cant_be_read_stops_the_model_in_plain_words(self):
        f = FakeFence([], gone=False)
        with machine("desktop-amd"):
            w = launch.Watchdog(f, True, self.tmp.name, keep=2 << 30, card=FakeCard(None))
            w.check(0.0, False)
        self.assertIn("can't be read", w.reason)
        self.assertNotIn("only 0 MiB", w.reason)

    def test_a_graceful_stop_turns_hard_when_memory_runs_out_meanwhile(self):
        f = FakeFence([], gone=False)                          # the model ignores SIGTERM
        card = FakeCard(10 << 30)
        with machine("desktop-amd"):
            w = launch.Watchdog(f, True, self.tmp.name, keep=2 << 30, card=card)
            card._free = 200 * MiB                             # a game loads fast while the model winds down
            t0 = time.monotonic()
            w.kill("a game needs the card; giving the graphics card back", graceful=True)
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertEqual(f.signals[:2], [signal.SIGTERM, signal.SIGKILL])


class CardTroubleTest(unittest.TestCase):
    """While the model is on the card: the card resets or hangs, the laptop is unplugged, the card overheats."""

    def setUp(self):
        config.use(config.load(os.devnull))
        self.addCleanup(config.use, None)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.quiet = contextlib.redirect_stderr(io.StringIO())
        self.quiet.__enter__()
        self.addCleanup(self.quiet.__exit__, None, None, None)

    def watch(self, card, seconds=1.0, power=("ac", "plugged in")):
        f = FakeFence([], gone=False)
        with machine("desktop-amd"), mock.patch.object(launch.gpu, "power_source", return_value=power), \
                mock.patch.object(launch.Neighbors, "update", return_value=None):
            w = launch.Watchdog(f, True, self.tmp.name, keep=2 << 30, card=card)
            t = 100.0
            while t < 100.0 + seconds and not w.reason:
                w.check(t, False)
                t += 0.25
        return w, f

    def test_a_card_reset_stops_the_model(self):
        w, f = self.watch(FakeCard(10 << 30, crashed=True))
        self.assertIn("reset or hung", w.reason or "")
        self.assertNotIn(signal.SIGTERM, f.signals)             # no waiting for a model on a card in trouble

    def test_going_on_battery_steps_aside(self):
        w, f = self.watch(FakeCard(10 << 30), power=("battery", "on battery (BAT0 discharging)"))
        self.assertIn("on battery", w.reason or "")
        self.assertEqual(f.signals[0], signal.SIGTERM)

    def test_battery_allowed_in_the_settings(self):
        config.get()["gpu_on_battery"] = True
        w, _ = self.watch(FakeCard(10 << 30), power=("battery", "on battery"))
        self.assertIsNone(w.reason)

    def test_built_in_graphics_dont_care_about_the_battery(self):
        card = FakeCard(10 << 30)
        card.integrated = True
        w, _ = self.watch(card, power=("battery", "on battery"))
        self.assertIsNone(w.reason)

    def test_an_overheating_card_steps_aside_after_a_few_seconds(self):
        w, _ = self.watch(FakeCard(10 << 30, hot="junction 111 C (critical 110 C)"), seconds=3)
        self.assertIsNone(w.reason)                             # a moment over the line isn't enough
        w, _ = self.watch(FakeCard(10 << 30, hot="junction 111 C (critical 110 C)"), seconds=8)
        self.assertIn("too hot", w.reason or "")

    def test_no_start_on_a_card_in_trouble(self):
        with mock.patch.object(launch, "settle", side_effect=AssertionError("not needed")):
            self.assertIn("reset or hung", launch.gpu_blockers(True, FakeCard(10 << 30, crashed=True)))
            self.assertIn("too hot", launch.gpu_blockers(True, FakeCard(10 << 30, hot="edge 101 C (critical 100 C)")))
            self.assertIsNone(launch.gpu_blockers(True, FakeCard(10 << 30), settled=True))   # serve watched it already


class RouterActiveTest(unittest.TestCase):
    def setUp(self):
        cfg = config.load(os.devnull)
        cfg["extras"]["llama_router"] = True
        config.use(cfg)
        self.addCleanup(config.use, None)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.quiet = contextlib.redirect_stderr(io.StringIO())
        self.quiet.__enter__()
        self.addCleanup(self.quiet.__exit__, None, None, None)

    def test_router_active_timeout_is_below_stale_and_handles_errors(self):
        timeouts = []

        def fake_run(cmd, timeout=None):
            timeouts.append(timeout)
            raise subprocess.TimeoutExpired(cmd, timeout)

        with mock.patch("lodger.launch.subprocess.run", side_effect=fake_run):
            self.assertTrue(launch.router_active())
            self.assertFalse(launch.router_active(on_timeout=False))
        self.assertTrue(all(t is not None and t < launch.Watchdog.STALE for t in timeouts), timeouts)

        with mock.patch("lodger.launch.subprocess.run", side_effect=FileNotFoundError("no systemctl")):
            self.assertFalse(launch.router_active())

    def test_watchdog_checks_router_at_1hz_not_4hz_and_survives_timeout(self):
        f = FakeFence([], gone=False)
        with machine("desktop-amd"), mock.patch.object(launch.Neighbors, "update", return_value=None):
            w = launch.Watchdog(f, True, self.tmp.name, keep=2 << 30, card=FakeCard(10 << 30))
            self.assertEqual(w.neighbors.keep, 2 << 30)
            w.last_slow = 100.0
            with mock.patch.object(launch, "router_coming", side_effect=AssertionError("called at 4 Hz")):
                w.check(100.25, False)
                w.check(100.50, False)
            with mock.patch.object(launch.gpu, "power_source", return_value=("ac", "plugged in")), \
                    mock.patch.object(launch.subprocess, "run", side_effect=subprocess.TimeoutExpired("systemctl", 0.8)):
                self.assertFalse(w.check_card(101.0))
                self.assertIsNone(w.reason)


class IncrementalDeviceLogTest(unittest.TestCase):
    def setUp(self):
        config.use(config.load(os.devnull))
        self.addCleanup(config.use, None)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.quiet = contextlib.redirect_stderr(io.StringIO())
        self.quiet.__enter__()
        self.addCleanup(self.quiet.__exit__, None, None, None)

    def test_check_device_reads_incrementally_handles_split_past_1mib_and_truncation(self):
        log = os.path.join(self.tmp.name, "engine.log")
        with open(log, "w") as f:
            f.write("srv  log_server_r: request: POST /v1/chat/completions 127.0.0.1 200\n" * 5)
        with machine("desktop-amd"):
            w = launch.Watchdog(FakeFence([]), True, self.tmp.name, log=log, card=FakeCard(10 << 30))
            self.assertFalse(w.check_device())
            pos1 = w._log_pos
            self.assertGreater(pos1, 0)
            self.assertFalse(w.device_seen)
            # Unchanged size does not seek/read again
            self.assertFalse(w.check_device())
            self.assertEqual(w._log_pos, pos1)
            # Split line across two writes
            with open(log, "a") as f:
                f.write("llama_model_load: using device Vulkan0 (AMD Radeon 610M) ")
            self.assertFalse(w.check_device())
            with open(log, "a") as f:
                f.write("(0000:11:00.0) - 500 MiB free\n")
            self.assertTrue(w.check_device())
            self.assertTrue(w.device_seen)
            self.assertIn("0000:11:00.0", w.reason)

            # Past 1 MiB and truncation reset
            w2 = launch.Watchdog(FakeFence([]), True, self.tmp.name, log=log, card=FakeCard(10 << 30))
            with open(log, "w") as f:
                f.write("x\n" * ((1 << 20) // 2 + 100))
                f.write("llama_model_load: using device Vulkan0 (AMD) (0000:11:00.0) - 500 MiB free\n")
            self.assertTrue(w2.check_device())
            self.assertIn("0000:11:00.0", w2.reason)

            w3 = launch.Watchdog(FakeFence([]), True, self.tmp.name, log=log, card=FakeCard(10 << 30))
            self.assertTrue(w3.check_device())
            with open(log, "w") as f:
                f.write("short\n")
            w3.device_seen = False
            self.assertFalse(w3.check_device())
            self.assertEqual(w3._log_pos, len("short\n"))


class CpuWatchdogTest(unittest.TestCase):
    def test_cpu_only_watchdog_never_sets_card_or_polls_gpu_use(self):
        config.use(config.load(os.devnull))
        self.addCleanup(config.use, None)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(launch.sysmem, "dgpu", side_effect=AssertionError("dgpu called")), \
                mock.patch.object(launch.sysmem, "gpu_use", side_effect=AssertionError("gpu_use called")):
            w = launch.Watchdog(FakeFence([1234]), False, tmp, card=FakeCard(10 << 30))
            self.assertIsNone(w.card)
            w.note(None, 0.5, None, 8 << 30)


class DoRunSafetyAndCalibrationTest(unittest.TestCase):
    def setUp(self):
        self.runs = tempfile.mkdtemp(prefix="lodger-runs-")
        self.addCleanup(os.system, f"rm -rf {self.runs}")
        cfg = config.load(os.devnull)
        cfg["runs_dir"] = self.runs
        config.use(cfg)
        self.addCleanup(config.use, None)
        self.quiet = contextlib.redirect_stderr(io.StringIO())
        self.quiet.__enter__()
        self.addCleanup(self.quiet.__exit__, None, None, None)

    def _run_case(self, rc, wd_reason, integrated, vram=1000 * MiB, gtt=400 * MiB, name="m"):
        import json
        order = []
        plan = {
            "model": "/m.gguf", "name": name, "layers": 10, "ngl": 11, "ngl_layers": 10, "n_cpu_moe": 0,
            "moe": False, "ctx": 4096, "threads": 4, "gpu_est": 2000 * MiB, "gpu_bytes": 2200 * MiB,
            "llama_gpu_est": 1800 * MiB, "beside_llama": 250 * MiB, "ram_anon_est": 500 * MiB,
            "ram_cap": 4 << 30, "vram_free": 10 << 30, "keep": 2 << 30, "why": [], "refuse": None,
        }
        card = FakeCard(10 << 30)
        card.integrated = integrated
        fenced = FakeFence([])

        class FakeWD:
            def __init__(self, *a, **kw):
                self.stop_flag = mock.Mock()
                self.reason = wd_reason
                self.peak = {"model_vram": vram, "model_gtt": gtt, "cgroup_ram": 600 * MiB}
                self.low = {"vram_free": 8 << 30, "ram_avail": 16 << 30}

            def start(self):
                pass

            def join(self):
                pass

            def kill(self, why, graceful=False):
                self.reason = why

        fenced.stop = lambda: None
        fenced.close = lambda: None
        a = argparse.Namespace(
            model="/m.gguf", ctx=None, min_ctx=4096, cpu_only=False, allow_gpu=True, leave_gpu=0,
            threads=None, pretend_vram_free=None, pretend_ram_avail=None, prompt="hi", n=8,
            think=False, runtime=None, extra=[],
        )
        with mock.patch.object(launch, "RUNS", self.runs), \
                mock.patch.object(launch.fence, "reap_orphans", side_effect=lambda: (order.append("reap"), [])[1]), \
                mock.patch.object(launch.sysmem, "dgpu", return_value=card), \
                mock.patch.object(launch.sysmem, "vram_free", return_value=10 << 30), \
                mock.patch.object(launch, "build_plan", side_effect=lambda *x, **kw: (order.append("plan"), plan)[1]), \
                mock.patch.object(launch, "llama_cmd", return_value=(["llama-cli"], {})), \
                mock.patch.object(launch, "show"), \
                mock.patch.object(launch.fence, "mode", return_value=("none", "")), \
                mock.patch.object(launch.fence, "hard_cap", return_value=True), \
                mock.patch.object(launch.fence, "Fenced", return_value=fenced), \
                mock.patch.object(launch, "Watchdog", FakeWD), \
                mock.patch.object(launch, "wait_watched", return_value=rc), \
                mock.patch.object(launch, "card_fields", return_value={"pci": card.pci, "backend": "vulkan"}), \
                contextlib.redirect_stdout(io.StringIO()):
            launch.do_run(a)
        with open(os.path.join(self.runs, "calibration.jsonl")) as f:
            row = json.loads(f.read().splitlines()[-1])
        return order, row

    def test_reap_before_plan_early_crash_skips_gpu_real_and_records_beside_and_apu(self):
        order, crash = self._run_case(rc=1, wd_reason=None, integrated=False, name="m-crash")
        self.assertEqual(order, ["reap", "plan"])
        self.assertIsNone(crash["gpu_real"])
        self.assertEqual(crash["beside_llama"], 250 * MiB)

        _, ok_disc = self._run_case(rc=0, wd_reason=None, integrated=False, name="m-disc")
        self.assertEqual(ok_disc["gpu_real"], 1000 * MiB)
        self.assertEqual(ok_disc["beside_llama"], 250 * MiB)

        _, ok_apu = self._run_case(rc=0, wd_reason=None, integrated=True, name="m-apu")
        self.assertEqual(ok_apu["gpu_real"], 1400 * MiB)

    def test_wait_watched_interrupted_and_sigint_restored(self):
        class Proc(FakeFence):
            def wait(self, timeout=None):
                if signal.SIGTERM in self.signals or signal.SIGKILL in self.signals:
                    return -15
                raise subprocess.TimeoutExpired("llama", timeout)

        f = Proc([])
        with machine("desktop-amd"):
            w = launch.Watchdog(f, False, self.runs)
            w.beat = time.monotonic() + 10
            with mock.patch.object(w, "healthy", return_value=True):
                flag = {"hit": True}
                rc = launch.wait_watched(f, w, every=0.01, interrupted=lambda: flag["hit"])
        self.assertEqual(rc, -15)
        self.assertEqual(w.reason, "you pressed Ctrl+C")
        self.assertIn(signal.SIGTERM, f.signals)

        prev = signal.getsignal(signal.SIGINT)
        self._run_case(rc=0, wd_reason=None, integrated=False, name="m-sigint")
        self.assertIs(signal.getsignal(signal.SIGINT), prev)


class CooperativeEvictTest(unittest.TestCase):
    def setUp(self):
        config.use(config.load(os.devnull))
        self.addCleanup(config.use, None)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.quiet = contextlib.redirect_stderr(io.StringIO())
        self.quiet.__enter__()
        self.addCleanup(self.quiet.__exit__, None, None, None)

    def test_soft_evict_notifies_callback_waits_for_deadline_then_gracefully_kills(self):
        f = FakeFence([], gone=False)
        card = FakeCard(10 << 30)
        events = []
        ev = launch.neighbors.Contention(
            kind="memory", app="browser", bytes=700 * MiB, busy=0.05, pids=(42,),
            reason="browser took 700 MiB of graphics memory in 2 s",
        )
        with machine("desktop-amd"), mock.patch.object(launch.gpu, "power_source", return_value=("ac", "plugged in")):
            w = launch.Watchdog(f, True, self.tmp.name, keep=2 << 30, card=card,
                                on_evict=events.append, soft_deadline=3.5)
            calls = []

            def fake_update(free=None, keep=0, kill_vram=0):
                calls.append((free, keep, kill_vram))
                w.neighbors.last_event = ev
                return ev.reason

            w.neighbors.update = fake_update
            w.last_slow = 100.0
            w.check(100.25, False)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["kind"], "memory")
            self.assertEqual(events[0]["app"], "browser")
            self.assertEqual(events[0]["bytes"], 700 * MiB)
            self.assertEqual(events[0]["pids"], (42,))
            self.assertIn("giving the graphics card back", events[0]["reason"])
            self.assertEqual(calls, [(10 << 30, 2 << 30, w.kill_vram)])
            self.assertIsNone(w.reason)
            self.assertEqual(f.signals, [])
            self.assertEqual(w.evict_deadline, 103.75)

            # Before deadline: still no kill
            w.check(103.5, False)
            self.assertIsNone(w.reason)
            self.assertEqual(f.signals, [])

            # At deadline: graceful kill (SIGTERM then SIGKILL)
            f._gone = True
            w.check(103.75, False)
            self.assertEqual(w.reason, events[0]["reason"])
            self.assertEqual(w.evict_kind, "memory")
            self.assertEqual(f.signals[0], signal.SIGTERM)
            self.assertIn(signal.SIGKILL, f.signals)

    def test_soft_evict_emergency_override_kills_immediately_even_while_pending(self):
        # Promise #1: VRAM drop below kill_vram, RAM drop, over_cap, and crash_report must hard SIGKILL
        for mode in ("vram", "ram", "over_cap", "crash"):
            with self.subTest(mode=mode):
                f = FakeFence([], gone=False)
                f.cap = 2 << 30
                card = FakeCard(10 << 30)
                events = []
                with machine("desktop-amd"), \
                        mock.patch.object(launch.gpu, "power_source", return_value=("ac", "plugged in")):
                    w = launch.Watchdog(f, True, self.tmp.name, keep=2 << 30, card=card,
                                        on_evict=events.append, soft_deadline=3.5)
                    w.last_slow = 100.0
                    w.neighbors.update = mock.Mock(return_value="browser took 600 MiB of graphics memory in 2 s")
                    w.neighbors.last_event = launch.neighbors.Contention(
                        kind="memory", app="browser", bytes=600 * MiB, busy=0.0, pids=(10,),
                        reason="browser took 600 MiB of graphics memory in 2 s",
                    )
                    w.check(100.25, False)
                    self.assertIsNotNone(w.evict_pending)
                    self.assertEqual(f.signals, [])

                    if mode == "vram":
                        card._free = 200 * MiB
                        w.check(100.5, False)
                        self.assertEqual(w.evict_kind, "emergency_vram")
                    elif mode == "ram":
                        with mock.patch.object(launch.sysmem, "meminfo",
                                               return_value={"MemTotal": 32 << 30, "MemAvailable": 500 * MiB}):
                            w.check(100.5, False)
                        self.assertEqual(w.evict_kind, "emergency_ram")
                    elif mode == "over_cap":
                        f.over_cap = lambda: True
                        w.check(100.5, False)
                        self.assertEqual(w.evict_kind, "emergency_cap")
                    elif mode == "crash":
                        card.crashed = True
                        w.check(101.5, False)
                        self.assertEqual(w.evict_kind, "emergency_crash")

                self.assertIsNotNone(w.reason)
                self.assertEqual(f.signals, [signal.SIGKILL])      # immediate hard SIGKILL, never SIGTERM

    def test_soft_evict_callback_error_falls_back_to_graceful_kill_and_stop_flag_cancels(self):
        # Callback error -> immediate graceful kill
        f1 = FakeFence([], gone=True)
        card1 = FakeCard(10 << 30)
        with machine("desktop-amd"), mock.patch.object(launch.gpu, "power_source", return_value=("ac", "plugged in")):
            w1 = launch.Watchdog(f1, True, self.tmp.name, keep=2 << 30, card=card1,
                                 on_evict=mock.Mock(side_effect=RuntimeError("boom")), soft_deadline=3.5)
            w1.last_slow = 100.0
            w1.neighbors.update = mock.Mock(return_value="game is keeping the graphics card busy (80%)")
            w1.neighbors.last_event = launch.neighbors.Contention(
                kind="compute", app="game", bytes=0, busy=0.8, pids=(9,),
                reason="game is keeping the graphics card busy (80%)",
            )
            w1.check(100.25, False)
        self.assertIsNotNone(w1.reason)
        self.assertEqual(f1.signals[0], signal.SIGTERM)

        # Clean cooperative stop sets stop_flag before deadline -> no kill
        f2 = FakeFence([], gone=False)
        card2 = FakeCard(10 << 30)
        with machine("desktop-amd"), mock.patch.object(launch.gpu, "power_source", return_value=("battery", "BAT0")):
            w2 = launch.Watchdog(f2, True, self.tmp.name, keep=2 << 30, card=card2,
                                 on_evict=lambda info: w2.stop_flag.set(), soft_deadline=3.5)
            w2.check(100.0, False)
            w2.check(105.0, False)
        self.assertIsNone(w2.reason)
        self.assertEqual(f2.signals, [])

    def test_soft_evict_live_thread_escalates_after_deadline(self):
        f = FakeFence([], gone=True)
        card = FakeCard(10 << 30)
        fired = []
        with machine("desktop-amd"), mock.patch.object(launch.gpu, "power_source", return_value=("battery", "BAT0")):
            w = launch.Watchdog(f, True, self.tmp.name, keep=2 << 30, card=card,
                                on_evict=fired.append, soft_deadline=0.25)
            w.neighbors.update = mock.Mock(return_value=None)
            w.start()
            self.addCleanup(w.join, 2)
            self.addCleanup(w.stop_flag.set)
            self.assertTrue(wait_for(lambda: len(fired) == 1))
            self.assertEqual(fired[0]["kind"], "battery")
            self.assertTrue(wait_for(lambda: w.reason is not None, limit=2.0))
            self.assertEqual(f.signals[0], signal.SIGTERM)


class DynamicMemoryHighTest(unittest.TestCase):
    def setUp(self):
        config.use(config.load(os.devnull))
        self.addCleanup(config.use, None)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _make_fence(self, own_bytes, cur_bytes=None):
        GiB = 1 << 30
        cur_init = (own_bytes + 4 * GiB) if cur_bytes is None else cur_bytes

        class MemFence(FakeFence):
            def __init__(self, own, cur):
                super().__init__([100], gone=False)
                self._own = own
                self._cur = cur
                self.memory_high = None
                self.high_writes = []

            def memory(self):
                return self._cur, self._cur

            def own_memory(self):
                return self._own

            def set_memory_high(self, limit):
                self.high_writes.append(limit)
                self.memory_high = limit
                return True

        return MemFence(own_bytes, cur_init)

    def test_tightens_on_low_ram_skips_redundant_writes_and_relaxes_with_hysteresis(self):
        GiB = 1 << 30
        f = self._make_fence(2 * GiB)
        # 32 GiB total -> ram_tight = max(4 GiB, 4.8 GiB) = 4.8 GiB
        mem_low = {"MemTotal": 32 * GiB, "MemAvailable": 4 * GiB}
        mem_mid = {"MemTotal": 32 * GiB, "MemAvailable": 5 * GiB}       # in [4.8, 5.8) hysteresis band
        mem_ok = {"MemTotal": 32 * GiB, "MemAvailable": 7 * GiB}        # >= 5.8 GiB
        with machine("desktop-amd"), mock.patch.object(launch.fence, "read_memory_psi", return_value=0.0):
            w = launch.Watchdog(f, False, self.tmp.name)
            with mock.patch.object(launch.sysmem, "meminfo", return_value=mem_low):
                w.check(10.0, False)
                self.assertTrue(w.wait_memory_high())
                self.assertEqual(f.high_writes, [2 * GiB + 512 * MiB])
                # Small drift (< 128 MiB) does not rewrite even once 1.0 s has elapsed
                f._own = 2 * GiB + 64 * MiB
                w.check(11.0, False)
                self.assertTrue(w.wait_memory_high())
                self.assertEqual(len(f.high_writes), 1)

            # Hysteresis band holds current memory.high
            with mock.patch.object(launch.sysmem, "meminfo", return_value=mem_mid):
                w.check(12.0, False)
                self.assertTrue(w.wait_memory_high())
                self.assertEqual(len(f.high_writes), 1)
                self.assertIsNotNone(f.memory_high)

            # Plenty of RAM and low PSI relaxes back to None ("max")
            with mock.patch.object(launch.sysmem, "meminfo", return_value=mem_ok):
                w.check(13.0, False)
                self.assertTrue(w.wait_memory_high())
                self.assertEqual(f.high_writes[-1], None)
                self.assertIsNone(f.memory_high)

    def test_tightens_on_psi_and_runs_for_hybrid_cpu_weights_only(self):
        GiB = 1 << 30
        mem_ok = {"MemTotal": 32 * GiB, "MemAvailable": 12 * GiB}

        # Full GPU offload (cpu_weights=0) never touches memory.high
        f_gpu = self._make_fence(1 * GiB)
        with machine("desktop-amd"), \
                mock.patch.object(launch.sysmem, "meminfo", return_value=mem_ok), \
                mock.patch.object(launch.fence, "read_memory_psi", return_value=25.0), \
                mock.patch.object(launch.Neighbors, "update", return_value=None):
            w_gpu = launch.Watchdog(f_gpu, True, self.tmp.name, keep=2 * GiB, card=FakeCard(10 * GiB), cpu_weights=0)
            w_gpu.last_slow = 10.0
            w_gpu.check(10.25, False)
            self.assertTrue(w_gpu.wait_memory_high())
            self.assertEqual(f_gpu.high_writes, [])

        # Hybrid GPU+CPU (cpu_weights > 0) tightens on PSI >= 15.0, then relaxes once ra >= ram_tight + GiB
        # even if PSI stays elevated (preventing self-sustaining cgroup-throttling PSI lock-in), with cooldown.
        f_hyb = self._make_fence(3 * GiB)
        with machine("desktop-amd"), \
                mock.patch.object(launch.sysmem, "meminfo", return_value=mem_ok), \
                mock.patch.object(launch.Neighbors, "update", return_value=None):
            w_hyb = launch.Watchdog(f_hyb, True, self.tmp.name, keep=2 * GiB, card=FakeCard(10 * GiB),
                                    cpu_weights=4 * GiB)
            w_hyb.last_slow = 10.0
            with mock.patch.object(launch.fence, "read_memory_psi", return_value=18.0):
                w_hyb.check(10.25, False)
                self.assertTrue(w_hyb.wait_memory_high())
                self.assertEqual(f_hyb.high_writes, [3 * GiB + 512 * MiB])
            # Even with high PSI=25.0 (self-induced throttle), ample RAM relaxes back to None ("max")
            with mock.patch.object(launch.fence, "read_memory_psi", return_value=25.0):
                w_hyb.check(11.25, False)
                self.assertTrue(w_hyb.wait_memory_high())
                self.assertIsNone(f_hyb.memory_high)
                self.assertEqual(f_hyb.high_writes, [3 * GiB + 512 * MiB, None])
                # During 15s cooldown, decaying PSI does NOT oscillate back into tightening
                w_hyb.check(15.0, False)
                self.assertTrue(w_hyb.wait_memory_high())
                self.assertEqual(len(f_hyb.high_writes), 2)
                # After 15s cooldown expires, genuine new PSI spike can tighten again
                w_hyb.check(27.0, False)
                self.assertTrue(w_hyb.wait_memory_high())
                self.assertEqual(f_hyb.high_writes[-1], 3 * GiB + 512 * MiB)

    def test_memory_high_disables_on_false_grows_in_deadband_and_skips_full_gpu_placement(self):
        GiB = 1 << 30
        mem_low = {"MemTotal": 32 * GiB, "MemAvailable": 4 * GiB}
        mem_mid = {"MemTotal": 32 * GiB, "MemAvailable": 5 * GiB}       # deadband [4.8, 5.8)

        # 1. set_memory_high returning False disables further thread spawns / writes
        f_unsup = self._make_fence(2 * GiB)
        calls = []

        def fail_set(limit):
            calls.append(limit)
            return False

        f_unsup.set_memory_high = fail_set
        with machine("desktop-amd"), \
                mock.patch.object(launch.sysmem, "meminfo", return_value=mem_low), \
                mock.patch.object(launch.fence, "read_memory_psi", return_value=0.0):
            w = launch.Watchdog(f_unsup, False, self.tmp.name)
            w.check(10.0, False)
            self.assertTrue(w.wait_memory_high())
            self.assertEqual(len(calls), 1)
            self.assertTrue(w._mh_disabled)
            with mock.patch.object(w, "_queue_memory_high", side_effect=AssertionError("queued after disabled")):
                w.check(11.0, False)
                w.check(12.0, False)
            self.assertEqual(len(calls), 1)

        # 2. Inside deadband [ram_tight, ram_tight + GiB), growing own_memory raises memory.high (no starvation)
        f_db = self._make_fence(2 * GiB)
        with machine("desktop-amd"), mock.patch.object(launch.fence, "read_memory_psi", return_value=0.0):
            w_db = launch.Watchdog(f_db, False, self.tmp.name)
            with mock.patch.object(launch.sysmem, "meminfo", return_value=mem_low):
                w_db.check(10.0, False)
                self.assertTrue(w_db.wait_memory_high())
                self.assertEqual(f_db.high_writes, [2 * GiB + 512 * MiB])
            with mock.patch.object(launch.sysmem, "meminfo", return_value=mem_mid):
                # Own memory grows by 1 GiB inside deadband -> raises memory.high
                f_db._own = 3 * GiB
                w_db.check(11.0, False)
                self.assertTrue(w_db.wait_memory_high())
                self.assertEqual(f_db.high_writes[-1], 3 * GiB + 512 * MiB)
                # Shrinking own memory inside deadband does NOT lower memory.high
                f_db._own = 1 * GiB
                w_db.check(12.0, False)
                self.assertTrue(w_db.wait_memory_high())
                self.assertEqual(len(f_db.high_writes), 2)

        # 3. Full-GPU placement with non-zero ram_weights (token_embd) does NOT enable memory.high
        f_full = self._make_fence(1 * GiB)
        with machine("desktop-amd"), \
                mock.patch.object(launch.sysmem, "meminfo", return_value=mem_low), \
                mock.patch.object(launch.fence, "read_memory_psi", return_value=25.0), \
                mock.patch.object(launch.Neighbors, "update", return_value=None):
            w_full = launch.Watchdog(
                f_full, True, self.tmp.name, keep=2 * GiB, card=FakeCard(10 * GiB),
                cpu_weights=500 * MiB, ngl=41, ngl_layers=40, n_layer=40, n_cpu_moe=0, n_cpu_ffn=0,
            )
            w_full.last_slow = 10.0
            w_full.check(10.25, False)
            self.assertTrue(w_full.wait_memory_high())
            self.assertEqual(f_full.high_writes, [])
            # Partial layers or n_cpu_ffn > 0 DOES enable memory.high
            w_part = launch.Watchdog(
                f_full, True, self.tmp.name, keep=2 * GiB, card=FakeCard(10 * GiB),
                cpu_weights=500 * MiB, ngl=31, ngl_layers=30, n_layer=40, n_cpu_moe=0, n_cpu_ffn=0,
            )
            w_part.last_slow = 10.0
            w_part.check(10.25, False)
            self.assertTrue(w_part.wait_memory_high())
            self.assertEqual(f_full.high_writes, [1 * GiB + 512 * MiB])

    def test_rate_limits_to_1hz_skips_when_current_near_target_and_still_raises(self):
        GiB = 1 << 30
        mem_low = {"MemTotal": 32 * GiB, "MemAvailable": 4 * GiB}
        # memory.current <= target + 256 MiB -> tightening write skipped
        f = self._make_fence(2 * GiB, cur_bytes=2 * GiB + 700 * MiB)  # target=2.5 GiB, +256 MiB = 2.75 GiB (768 MiB)
        with machine("desktop-amd"), \
                mock.patch.object(launch.sysmem, "meminfo", return_value=mem_low), \
                mock.patch.object(launch.fence, "read_memory_psi", return_value=0.0):
            w = launch.Watchdog(f, False, self.tmp.name)
            w.check(10.0, False)
            self.assertTrue(w.wait_memory_high())
            self.assertEqual(f.high_writes, [])

            # Cache grows past target + 256 MiB, but check within 1.0 s is rate-limited
            f._cur = 6 * GiB
            w.check(10.5, False)
            self.assertTrue(w.wait_memory_high())
            self.assertEqual(f.high_writes, [])

            # At 11.0 s (>= 1.0 s later), tightening write runs
            w.check(11.0, False)
            self.assertTrue(w.wait_memory_high())
            self.assertEqual(f.high_writes, [2 * GiB + 512 * MiB])

            # Raising memory.high when own_memory grows is NOT skipped even if memory.current <= target + 256 MiB
            f._own = 3 * GiB
            f._cur = 3 * GiB + 100 * MiB
            w.check(12.0, False)
            self.assertTrue(w.wait_memory_high())
            self.assertEqual(f.high_writes, [2 * GiB + 512 * MiB, 3 * GiB + 512 * MiB])

    def test_memory_high_write_is_non_blocking_coalesces_and_never_stalls_emergency_kill(self):
        GiB = 1 << 30
        mem_low = {"MemTotal": 32 * GiB, "MemAvailable": 4 * GiB}
        mem_crit = {"MemTotal": 32 * GiB, "MemAvailable": 200 * MiB}
        f = self._make_fence(2 * GiB, cur_bytes=8 * GiB)
        entered = threading.Event()
        release = threading.Event()
        real_set = f.set_memory_high

        def slow_set(limit):
            if not entered.is_set():
                entered.set()
                release.wait(2.0)
            return real_set(limit)

        f.set_memory_high = slow_set
        with machine("desktop-amd"), \
                mock.patch.object(launch.fence, "read_memory_psi", return_value=0.0):
            w = launch.Watchdog(f, False, self.tmp.name)
            with mock.patch.object(launch.sysmem, "meminfo", return_value=mem_low):
                t0 = time.monotonic()
                w.check(10.0, False)
                self.assertLess(time.monotonic() - t0, 0.3)
                self.assertTrue(entered.wait(1.0))

                # Two more updates arrive while first write is stalled -> coalesce to latest
                f._own = 3 * GiB
                w.check(11.0, False)
                f._own = 4 * GiB
                w.check(12.0, False)

            # Emergency RAM kill STILL fires immediately while memory.high write is stalled
            with mock.patch.object(launch.sysmem, "meminfo", return_value=mem_crit), \
                    contextlib.redirect_stderr(io.StringIO()):
                t1 = time.monotonic()
                w.check(12.1, False)
                self.assertLess(time.monotonic() - t1, 0.3)
                self.assertEqual(f.signals, [signal.SIGKILL])
                self.assertEqual(w.evict_kind, "emergency_ram")

            release.set()
            self.assertTrue(w.wait_memory_high())
            self.assertEqual(f.high_writes, [2 * GiB + 512 * MiB, 4 * GiB + 512 * MiB])


class DoRunElasticReplanTest(unittest.TestCase):
    def setUp(self):
        self.runs = tempfile.mkdtemp(prefix="lodger-replan-")
        self.addCleanup(os.system, f"rm -rf {self.runs}")
        cfg = config.load(os.devnull)
        cfg["runs_dir"] = self.runs
        config.use(cfg)
        self.addCleanup(config.use, None)
        self.quiet = contextlib.redirect_stderr(io.StringIO())
        self.quiet.__enter__()
        self.addCleanup(self.quiet.__exit__, None, None, None)

    def _plan(self, ngl, vram_free=10 << 30, refuse=None, name="m"):
        return {
            "model": "/m.gguf", "name": name, "layers": 10, "ngl": ngl, "ngl_layers": min(ngl, 10),
            "n_cpu_moe": 0, "moe": False, "ctx": 4096, "threads": 4,
            "gpu_est": (2000 * MiB) if ngl else 0, "gpu_bytes": (2200 * MiB) if ngl else 0,
            "ram_anon_est": 500 * MiB, "ram_weights": 0 if ngl else (2 << 30),
            "ram_cap": 4 << 30, "vram_free": vram_free, "keep": 2 << 30, "why": [], "refuse": refuse,
        }

    def _run_with_replan(self, make_side_effect, live_vram=8 << 30):
        card = FakeCard(live_vram)
        fenced = FakeFence([])
        fenced.stop = lambda: None
        fenced.close = lambda: None
        wd_args = []

        class FakeWD:
            def __init__(self, *a, **kw):
                wd_args.append((a, kw))
                self.stop_flag = mock.Mock()
                self.reason = None
                self.peak = {"model_vram": 0, "model_gtt": 0, "cgroup_ram": 0}
                self.low = {"vram_free": live_vram, "ram_avail": 16 << 30}

            def start(self):
                pass

            def join(self):
                pass

        a = argparse.Namespace(
            model="/m.gguf", ctx=None, min_ctx=4096, cpu_only=False, allow_gpu=True, leave_gpu=0,
            threads=None, pretend_vram_free=None, pretend_ram_avail=None, prompt="hi", n=8,
            think=False, runtime=None, extra=[],
        )
        initial = self._plan(ngl=11, vram_free=10 << 30)
        make_calls = []

        def fake_make(*args, **kwargs):
            make_calls.append(kwargs)
            return make_side_effect(kwargs)

        with mock.patch.object(launch, "RUNS", self.runs), \
                mock.patch.object(launch.fence, "reap_orphans", return_value=[]), \
                mock.patch.object(launch.sysmem, "dgpu", return_value=card), \
                mock.patch.object(launch.sysmem, "vram_free", return_value=live_vram), \
                mock.patch.object(launch, "build_plan", return_value=initial), \
                mock.patch.object(launch.planner, "make", side_effect=fake_make), \
                mock.patch.object(launch, "llama_cmd", return_value=(["llama-cli"], {})), \
                mock.patch.object(launch, "show"), \
                mock.patch.object(launch.fence, "mode", return_value=("none", "")), \
                mock.patch.object(launch.fence, "hard_cap", return_value=True), \
                mock.patch.object(launch.fence, "Fenced", return_value=fenced), \
                mock.patch.object(launch, "Watchdog", FakeWD), \
                mock.patch.object(launch, "wait_watched", return_value=0), \
                mock.patch.object(launch, "card_fields", return_value={"pci": card.pci, "backend": "vulkan"}), \
                contextlib.redirect_stdout(io.StringIO()):
            rc = launch.do_run(a)
        return rc, a, make_calls, wd_args

    def test_vram_drop_replans_smaller_gpu_instead_of_forcing_cpu(self):
        smaller_gpu = self._plan(ngl=6, vram_free=8 << 30, name="m-gpu")
        rc, a, calls, wd_args = self._run_with_replan(lambda kw: smaller_gpu)
        self.assertEqual(rc, 0)
        self.assertFalse(a.cpu_only)
        self.assertEqual(len(calls), 1)
        self.assertFalse(calls[0]["cpu_only"])
        self.assertTrue(wd_args[0][0][1])                           # Watchdog launched with on_gpu=True

    def test_vram_drop_falls_back_to_cpu_only_when_replan_fails_or_places_zero(self):
        # Case 1: replan places ngl=0 cleanly -> no second call needed
        cpu_plan1 = self._plan(ngl=0, vram_free=2 << 30, name="m-cpu1")
        rc1, a1, calls1, wd1 = self._run_with_replan(lambda kw: cpu_plan1, live_vram=2 << 30)
        self.assertEqual(rc1, 0)
        self.assertEqual(len(calls1), 1)
        self.assertFalse(wd1[0][0][1])                              # on_gpu=False
        self.assertEqual(wd1[0][1]["cpu_weights"], 2 << 30)

        # Case 2: GPU replan raises -> falls back to explicit cpu_only=True replan
        cpu_plan2 = self._plan(ngl=0, vram_free=2 << 30, name="m-cpu2")

        def fail_gpu_then_cpu(kw):
            if not kw["cpu_only"]:
                raise RuntimeError("card probe failed")
            return cpu_plan2

        rc2, a2, calls2, wd2 = self._run_with_replan(fail_gpu_then_cpu, live_vram=2 << 30)
        self.assertEqual(rc2, 0)
        self.assertEqual([c["cpu_only"] for c in calls2], [False, True])
        self.assertFalse(wd2[0][0][1])

        # Case 3: both GPU replan and CPU fallback refuse -> exit 2
        refused = self._plan(ngl=0, vram_free=2 << 30, refuse="not enough RAM", name="m-refuse")
        rc3, _, calls3, wd3 = self._run_with_replan(lambda kw: refused, live_vram=2 << 30)
        self.assertEqual(rc3, 2)
        self.assertEqual([c["cpu_only"] for c in calls3], [False, True])
        self.assertEqual(wd3, [])

    def test_graceful_kill_does_not_race_with_watchdog_run_sigkill(self):
        # While kill(graceful=True) waits in its SIGTERM window, Watchdog.run() must NOT send early SIGKILL
        f = FakeFence([], gone=False)
        with machine("desktop-amd"):
            w = launch.Watchdog(f, False, self.runs)
            w.start()
            self.addCleanup(w.join, 2)
            self.addCleanup(w.stop_flag.set)
            t = threading.Thread(target=w.kill, args=("user stop",), kwargs={"graceful": True})
            t.start()
            # Wait 0.45 s (> 4 ticks of Watchdog.run()): only SIGTERM should have been sent so far
            time.sleep(0.45)
            self.assertIn(signal.SIGTERM, f.signals)
            self.assertNotIn(signal.SIGKILL, f.signals)
            f._gone = True
            t.join(2.0)
            self.assertFalse(t.is_alive())

    def test_blocking_on_evict_callback_does_not_stall_emergency_kill(self):
        f = FakeFence([], gone=False)
        card = FakeCard(10 << 30)
        gate = threading.Event()
        entered = threading.Event()

        def blocking_cb(info):
            entered.set()
            gate.wait(2.0)

        with machine("desktop-amd"), mock.patch.object(launch.gpu, "power_source", return_value=("ac", "plugged in")):
            w = launch.Watchdog(f, True, self.runs, keep=2 << 30, card=card,
                                on_evict=blocking_cb, soft_deadline=3.5)
            w.last_slow = 100.0
            w.neighbors.update = mock.Mock(return_value="game busy")
            t0 = time.monotonic()
            w.check(100.25, False)
            self.assertLess(time.monotonic() - t0, 0.3)
            self.assertTrue(entered.wait(1.0))
            # Emergency VRAM drop fires SIGKILL immediately while on_evict is still blocked!
            card._free = 100 * MiB
            w.check(100.5, False)
            self.assertEqual(f.signals, [signal.SIGKILL])
            self.assertEqual(w.evict_kind, "emergency_vram")
            gate.set()

    def test_do_run_writes_proj_work_est_catches_system_exit_and_clamps_apu_drop(self):
        import json
        # 1. Replan catches SystemExit (e.g. from probe()) and falls back to CPU
        cpu_plan = self._plan(ngl=0, vram_free=2 << 30, name="m-sysexit")

        def sysexit_then_cpu(kw):
            if not kw["cpu_only"]:
                raise SystemExit("probe failed")
            return cpu_plan

        rc, _, calls, wd = self._run_with_replan(sysexit_then_cpu, live_vram=2 << 30)
        self.assertEqual(rc, 0)
        self.assertEqual([c["cpu_only"] for c in calls], [False, True])
        self.assertFalse(wd[0][0][1])

        # 2. Calibration writes proj_work_est and APU shared_memory drop compares against clamped live VRAM
        GiB = 1 << 30
        apu_initial = {
            **self._plan(ngl=11, vram_free=10 * GiB, name="m-apu-drop"),
            "shared_memory": True,
            "proj_work_est": 1024 * MiB,
        }
        apu_replanned = {
            **self._plan(ngl=6, vram_free=8 * GiB, name="m-apu-drop"),
            "shared_memory": True,
            "proj_work_est": 1024 * MiB,
        }
        card = FakeCard(14 * GiB)
        card.integrated = True
        card.carveout = lambda: {"total": 512 * MiB, "used": 0, "free": 512 * MiB}
        fenced = FakeFence([])
        fenced.stop = lambda: None
        fenced.close = lambda: None

        class FakeWD:
            def __init__(self, *a, **kw):
                self.stop_flag = mock.Mock()
                self.reason = None
                self.peak = {"model_vram": 500 * MiB, "model_gtt": 500 * MiB, "cgroup_ram": 600 * MiB}
                self.low = {"vram_free": 8 * GiB, "ram_avail": 12 * GiB}

            def start(self):
                pass

            def join(self):
                pass

        a = argparse.Namespace(
            model="/m.gguf", ctx=None, min_ctx=4096, cpu_only=False, allow_gpu=True, leave_gpu=0,
            threads=None, pretend_vram_free=None, pretend_ram_avail=None, prompt="hi", n=8,
            think=False, runtime=None, extra=[],
        )
        # Unclamped sysmem.vram_free is 14 GiB (> plan 10 GiB!), but MemAvailable dropped to 12.8 GiB
        # on a 32 GiB host (ram_keep = 4.8 GiB -> ram_budget = 8.0 GiB), so clamped live VRAM is 8 GiB -> drop 2 GiB!
        replan_calls = []
        with mock.patch.object(launch, "RUNS", self.runs), \
                mock.patch.object(launch.fence, "reap_orphans", return_value=[]), \
                mock.patch.object(launch.sysmem, "dgpu", return_value=card), \
                mock.patch.object(launch.sysmem, "vram_free", return_value=14 * GiB), \
                mock.patch.object(launch.sysmem, "meminfo",
                                  return_value={"MemTotal": 32 * GiB, "MemAvailable": int(12.8 * GiB)}), \
                mock.patch.object(launch, "build_plan", return_value=apu_initial), \
                mock.patch.object(launch.planner, "make",
                                  side_effect=lambda *x, **kw: (replan_calls.append(kw), apu_replanned)[1]), \
                mock.patch.object(launch, "llama_cmd", return_value=(["llama-cli"], {})), \
                mock.patch.object(launch, "show"), \
                mock.patch.object(launch.fence, "mode", return_value=("none", "")), \
                mock.patch.object(launch.fence, "hard_cap", return_value=True), \
                mock.patch.object(launch.fence, "Fenced", return_value=fenced), \
                mock.patch.object(launch, "Watchdog", FakeWD), \
                mock.patch.object(launch, "wait_watched", return_value=0), \
                mock.patch.object(launch, "card_fields", return_value={"pci": card.pci, "backend": "vulkan"}), \
                contextlib.redirect_stdout(io.StringIO()):
            rc2 = launch.do_run(a)
        self.assertEqual(rc2, 0)
        self.assertEqual(len(replan_calls), 1)
        with open(os.path.join(self.runs, "calibration.jsonl")) as f:
            row = json.loads(f.read().splitlines()[-1])
        self.assertEqual(row["proj_work_est"], 1024 * MiB)


if __name__ == "__main__":
    unittest.main()
