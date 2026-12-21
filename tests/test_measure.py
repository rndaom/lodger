"""lodger measure: swap-free meminfo, label safety, HHMMSS uniqueness, Intel iGPU visibility, NVIDIA linger."""
import contextlib
import io
import json
import os
import shutil
import signal
import tempfile
import threading
import time
import unittest
from unittest import mock

from lodger import config, measure
from lodger.gpu import nvidia
from tests.support import FakeNVML, machine, write


class MeasureTest(unittest.TestCase):
    def setUp(self):
        self.runs = tempfile.mkdtemp(prefix="lodger-measure-")
        self.addCleanup(shutil.rmtree, self.runs)
        cfg = config.load(os.devnull)
        cfg["runs_dir"] = self.runs
        config.use(cfg)
        self.addCleanup(lambda: config.use(None))

    def run_measure(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = measure.main(list(args))
        return code, out.getvalue()

    def test_missing_swap_keys_in_meminfo(self):
        with machine("desktop-amd", writable=True) as root:
            write(root, "/proc/meminfo", "MemTotal:       16384000 kB\nMemAvailable:    8192000 kB\n")
            code, text = self.run_measure("--seconds", "0.05", "--interval", "0.02", "--quiet", "--label", "noswap")
        self.assertEqual(code, 0)
        self.assertIn("Swap used, highest: 0 MiB", text)

    def test_label_sanitization_blocks_traversal(self):
        for raw, expected in (
            ("../../etc", "etc"),
            ("../..", "desktop"),
            ("foo bar/baz", "foo-bar-baz"),
            ("", "desktop"),
        ):
            self.assertEqual(measure.sanitize_label(raw), expected)
            out = measure._make_out_dir(self.runs, raw)
            self.assertEqual(os.path.commonpath([self.runs, out]), self.runs)
            self.assertEqual(os.path.dirname(out), self.runs)
            self.assertRegex(os.path.basename(out), rf"^\d{{4}}-\d{{2}}-\d{{2}}-\d{{6}}-measure-{expected}(-\d+)?$")

    def test_timestamp_uses_hhmmss_and_avoids_collisions(self):
        with mock.patch("time.strftime", return_value="2026-12-02-010203"):
            d1 = measure._make_out_dir(self.runs, "run")
            d2 = measure._make_out_dir(self.runs, "run")
        self.assertEqual(os.path.basename(d1), "2026-12-02-010203-measure-run")
        self.assertEqual(os.path.basename(d2), "2026-12-02-010203-measure-run-2")

    def test_intel_igpu_visible_with_sleeping_nvidia(self):
        fake = FakeNVML()
        with machine("laptop-nvidia"):
            nvidia._nvml = fake
            code, text = self.run_measure("--seconds", "0.05", "--interval", "0.02", "--quiet", "--label", "igpu")
        self.assertEqual(code, 0)
        self.assertEqual(fake.calls, 0)
        self.assertNotIn("No graphics card found", text)
        self.assertIn("0000:00:02.0", text)
        self.assertIn("firefox", text)
        dirs = os.listdir(self.runs)
        self.assertEqual(len(dirs), 1)
        with open(os.path.join(self.runs, dirs[0], "samples.jsonl")) as f:
            row = json.loads(f.readline())
        self.assertEqual(row["apps"]["firefox"]["gtt"], 24117248)

    def test_sole_intel_igpu_reports_builtin_without_card_name(self):
        with machine("laptop-nvidia", writable=True) as root:
            shutil.rmtree(os.path.join(root, "sys/bus/pci/devices/0000:01:00.0"))
            code, text = self.run_measure("--seconds", "0.05", "--interval", "0.02", "--quiet", "--label", "sole")
        self.assertEqual(code, 0)
        self.assertIn("Intel (0000:00:02.0), built-in (shares RAM)", text)
        self.assertNotIn("None (", text)

    def test_respects_nvidia_linger_interval_and_caps_sleep_to_seconds(self):
        fake = FakeNVML()
        with machine("laptop-nvidia", writable=True) as root:
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/control", "auto\n")
            nvidia._nvml = fake
            t0 = time.monotonic()
            code, text = self.run_measure("--seconds", "0.15", "--interval", "1")
            dt = time.monotonic() - t0
        self.assertEqual(code, 0)
        self.assertIn("raising --interval to 4s", text)
        self.assertLess(dt, 1.5)

    def test_sigterm_stops_promptly(self):
        t = threading.Timer(0.1, lambda: os.kill(os.getpid(), signal.SIGTERM))
        t.start()
        self.addCleanup(t.cancel)
        with machine("desktop-amd"):
            t0 = time.monotonic()
            code, _ = self.run_measure("--seconds", "60", "--interval", "30", "--quiet")
            dt = time.monotonic() - t0
        self.assertEqual(code, 0)
        self.assertLess(dt, 2.0)

    def test_rejects_non_positive_or_non_finite_seconds_or_interval(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for args in (
                ["--seconds", "0"],
                ["--interval", "-1"],
                ["--seconds", "nan", "--quiet"],
                ["--seconds", "inf", "--quiet"],
                ["--seconds", "-inf", "--quiet"],
                ["--seconds", "1", "--interval", "nan", "--quiet"],
                ["--seconds", "1", "--interval", "inf", "--quiet"],
                ["--seconds", "1", "--interval", "-inf", "--quiet"],
            ):
                with self.assertRaises(SystemExit) as cm:
                    measure.main(args)
                self.assertEqual(cm.exception.code, 2, args)


if __name__ == "__main__":
    unittest.main()
