"""The stress test's own helpers (nothing is started on the card)."""
import contextlib
import io
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from lodger import serve, servetest, stress

KLOG = """[drm:amdgpu_job_timedout [amdgpu]] *ERROR* ring gfx_0.0.0 timeout, signaled seq=1, emitted seq=2
NVRM: Xid (PCI:0000:01:00): 79, pid=1234, name=llama-server, GPU has fallen off the bus.
NVRM: loading NVIDIA UNIX Open Kernel Module for x86_64  570.153.02
i915 0000:00:02.0: [drm] GPU HANG: ecode 12:1:85dffffb, in llama-server [1234]
usb 1-2: device descriptor read/64, error -71 timeout
"""


class KernelLogTest(unittest.TestCase):
    def test_per_driver(self):
        self.assertEqual(stress.kernel_trouble(KLOG, "amdgpu"), [KLOG.splitlines()[0]])
        self.assertEqual(stress.kernel_trouble(KLOG, "nvidia"), [KLOG.splitlines()[1]])   # "NVRM: Xid", no driver name
        self.assertEqual(stress.kernel_trouble(KLOG, "i915"), [KLOG.splitlines()[3]])
        self.assertEqual(len(stress.kernel_trouble(KLOG, None)), 3)                         # never the usb line


class CommandTest(unittest.TestCase):
    def test_runs_this_lodger_even_when_installed(self):
        self.assertEqual(stress.LODGER, [sys.executable, "-m", "lodger.cli"])
        env = stress.child_env({"X": "1"})
        self.assertEqual(env["PYTHONPATH"].split(os.pathsep)[0], stress.ROOT)
        r = subprocess.run(stress.LODGER + ["--help"], env=env, capture_output=True, text=True, cwd="/")
        self.assertEqual(r.returncode, 0)
        self.assertIn("lodger doctor", r.stdout)

    def test_end_asks_lodger_to_stop_its_model(self):
        p = subprocess.Popen([sys.executable, "-c", "import signal, time\n"
                              "signal.signal(signal.SIGINT, lambda *a: exit(0))\ntime.sleep(30)"],
                             stdout=subprocess.PIPE, text=True)
        import time
        time.sleep(0.3)
        with mock.patch("lodger.fence.reap_orphans") as reap:
            stress.end(p)
        self.assertEqual(p.returncode, 0)                   # Ctrl+C was enough: no SIGKILL, nothing to reap
        reap.assert_not_called()

    def test_end_kills_only_as_a_last_resort(self):
        p = mock.Mock()
        p.poll.return_value = None
        p.communicate.side_effect = [subprocess.TimeoutExpired("x", 1), subprocess.TimeoutExpired("x", 1), ("", None)]
        with mock.patch("lodger.fence.reap_orphans", return_value=[]) as reap:
            stress.end(p)
        self.assertEqual([c.args[0] for c in p.send_signal.call_args_list], [signal.SIGINT, signal.SIGTERM])
        p.kill.assert_called_once()
        reap.assert_called_once()

    def test_non_uwsm_and_missing_systemd_tools(self):
        with mock.patch("shutil.which", return_value=None), \
                mock.patch("lodger.sysmem.dgpu", return_value=None), \
                mock.patch("lodger.config.extra", return_value=True):
            self.assertEqual(stress.sh(["journalctl", "-k"]), "")
            self.assertFalse(stress.router_running())
            self.assertIsInstance(stress.running("definitely-not-running-xyz"), bool)
            self.assertEqual(stress.health("2026-01-01 00:00:00"), [])
            self.assertEqual(stress.game_procs(), [])
            self.assertEqual(stress.start_steam(), 0)
            self.assertIn("not installed", stress.start_game(440))

        # With steam present but uwsm-app absent, falls back to ["steam", "-silent"]
        with mock.patch("shutil.which", side_effect=lambda c: "/usr/bin/steam" if c == "steam" else None), \
                mock.patch("subprocess.Popen") as popen, \
                mock.patch("time.sleep"), \
                mock.patch("lodger.stress.running", return_value=False):
            stress.STARTED_STEAM.clear()
            stress.start_steam(limit=0)
        self.assertEqual(popen.call_args.args[0], ["steam", "-silent"])
        stress.STARTED_STEAM.clear()

    def test_timeout_expired_in_finish_launch_and_report(self):
        p = mock.Mock()
        p.poll.return_value = None
        p.communicate.side_effect = [
            subprocess.TimeoutExpired("x", 1),
            subprocess.TimeoutExpired("x", 1),
            subprocess.TimeoutExpired("x", 1),
            ("partial", None),
        ]
        with mock.patch("lodger.fence.reap_orphans", return_value=[]) as reap:
            out = stress.finish(p)
        self.assertEqual(out, "partial")
        self.assertEqual([c.args[0] for c in p.send_signal.call_args_list], [signal.SIGINT, signal.SIGTERM])
        p.kill.assert_called_once()
        reap.assert_called_once()

        meas = mock.Mock()
        meas.poll.return_value = None
        meas.stdout = True
        meas.communicate.side_effect = [subprocess.TimeoutExpired("m", 60), ("(saved in /tmp/x)\n", None)]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = stress.report([("1. test", True, "ok", [])], meas)
        self.assertEqual(rc, 0)
        meas.terminate.assert_called_once()
        meas.kill.assert_called_once()
        self.assertIn("Memory log saved in /tmp/x", buf.getvalue())

        with mock.patch("subprocess.run", side_effect=subprocess.TimeoutExpired("c", 960, output=b"hi", stderr=b"")):
            r = stress.launch("m", "p", 10)
        self.assertEqual(r.returncode, 124)
        self.assertEqual(r.stdout, "hi")


if __name__ == "__main__":
    unittest.main()


class ModelFileTest(unittest.TestCase):
    """stress-serve takes a model's file or its name in models.toml; serve itself takes files."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.file, big = (os.path.join(self.tmp.name, n) for n in ("Alpha.gguf", "Big.gguf"))
        for p in (self.file, big):
            with open(p, "wb") as f:
                f.write(b"GGUF")
        self.config = os.path.join(self.tmp.name, "models.toml")
        with open(self.config, "w") as f:
            f.write(f'[models.alpha]\nfile = "{self.file}"\n'
                    f'[models.big]\nfile = "{big}"\nskip = "needs special setup"\n')

    def test_a_file_is_used_as_it_is(self):
        self.assertEqual(servetest.model_file(self.file, self.config), self.file)

    def test_a_name_becomes_its_file(self):
        self.assertEqual(servetest.model_file("alpha", self.config), self.file)

    def test_unknown_or_skipped_names_stop_with_why(self):
        with self.assertRaises(SystemExit) as e:
            servetest.model_file("qwen", self.config)
        self.assertIn("names there: alpha", str(e.exception))
        with self.assertRaises(SystemExit) as e:
            servetest.model_file("big", self.config)
        self.assertIn("needs special setup", str(e.exception))

    def test_serve_says_which_file_is_missing(self):
        with self.assertRaises(SystemExit) as e:
            serve.serve([os.path.join(self.tmp.name, "nope.gguf")])
        self.assertIn("no such file", str(e.exception))
        self.assertIn("--default NAME", str(e.exception))
