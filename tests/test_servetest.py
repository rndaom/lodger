"""Unit tests for lodger/servetest.py subprocess guards and cleanup."""
import os
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from lodger import servetest


class ServetestGuardsTest(unittest.TestCase):
    def test_serving_skips_systemctl_when_missing_or_errors(self):
        with mock.patch.object(servetest.shutil, "which", return_value=None), \
                mock.patch.object(servetest.subprocess, "run", side_effect=AssertionError("systemctl called")), \
                mock.patch.object(servetest.http.client, "HTTPConnection", side_effect=OSError("down")):
            self.assertIsNone(servetest.serving())

        for exc in (OSError("no dbus"), subprocess.TimeoutExpired(["systemctl"], 5)):
            with mock.patch.object(servetest.shutil, "which", return_value="/usr/bin/systemctl"), \
                    mock.patch.object(servetest.subprocess, "run", side_effect=exc), \
                    mock.patch.object(servetest.http.client, "HTTPConnection", side_effect=OSError("down")):
                self.assertIsNone(servetest.serving())

    def test_serving_detects_active_systemd_unit(self):
        with mock.patch.object(servetest.shutil, "which", return_value="/usr/bin/systemctl"), \
                mock.patch.object(servetest.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run:
            self.assertEqual(servetest.serving(), "lodger.service")
        self.assertEqual(run.call_args.kwargs.get("timeout"), 5)

    def test_main_steam_shutdown_guarded_and_writes_summary(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            gguf = os.path.join(d1, "m.gguf")
            with open(gguf, "wb") as f:
                f.write(b"GGUF")
            srv = mock.Mock()
            srv.status.return_value = {"events": []}
            srv.wait_where.return_value = None
            with mock.patch.object(servetest, "RUNS", d1), \
                    mock.patch.object(servetest, "router_running", return_value=False), \
                    mock.patch.object(servetest, "serving", return_value=None), \
                    mock.patch.object(servetest, "LowWatch", return_value=SimpleNamespace(start=lambda: None, low=0, go=True)), \
                    mock.patch.object(servetest, "Server", return_value=srv), \
                    mock.patch.object(servetest, "health", return_value=[]), \
                    mock.patch.object(servetest, "STARTED_STEAM", True), \
                    mock.patch.object(servetest.shutil, "which", return_value=None), \
                    mock.patch.object(servetest.subprocess, "run", side_effect=AssertionError("steam called")), \
                    mock.patch.object(servetest.time, "sleep"):
                rc = servetest.main([gguf])
            self.assertEqual(rc, 1)
            run_dirs = [n for n in os.listdir(d1) if n.endswith("-stress-serve")]
            self.assertEqual(len(run_dirs), 1)
            self.assertTrue(os.path.exists(os.path.join(d1, run_dirs[0], "summary.md")))

            with mock.patch.object(servetest, "RUNS", d2), \
                    mock.patch.object(servetest, "router_running", return_value=False), \
                    mock.patch.object(servetest, "serving", return_value=None), \
                    mock.patch.object(servetest, "LowWatch", return_value=SimpleNamespace(start=lambda: None, low=0, go=True)), \
                    mock.patch.object(servetest, "Server", return_value=srv), \
                    mock.patch.object(servetest, "health", return_value=[]), \
                    mock.patch.object(servetest, "STARTED_STEAM", True), \
                    mock.patch.object(servetest.shutil, "which", return_value="/usr/bin/steam"), \
                    mock.patch.object(servetest.subprocess, "run", side_effect=subprocess.TimeoutExpired(["steam"], 15)) as run, \
                    mock.patch.object(servetest.time, "sleep"):
                rc = servetest.main([gguf])
            self.assertEqual(rc, 1)
            run.assert_called_once()
            self.assertEqual(run.call_args.kwargs.get("timeout"), 15)


if __name__ == "__main__":
    unittest.main()
