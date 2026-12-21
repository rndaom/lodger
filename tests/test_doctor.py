"""Targeted unit tests for lodger.doctor: port_health, serving, and broken config/models handling."""
import contextlib
import http.server
import io
import json
import os
import subprocess
import tempfile
import threading
import unittest
from unittest import mock

from lodger import catalog, config, doctor
from tests.support import machine, write


class DoctorAdversarialTest(unittest.TestCase):
    def setUp(self):
        config.use(config.load(os.devnull))

    def tearDown(self):
        config.use(None)

    def test_port_health_live_and_unresponsive(self):
        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                body = b'{"status":"ok"}\n'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        httpd = http.server.HTTPServer(("127.0.0.1", 0), H)
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        port = httpd.server_address[1]
        self.assertEqual(doctor.port_health(port), '200 {"status":"ok"}')

        with http.server.HTTPServer(("127.0.0.1", 0), H) as closed:
            dead_port = closed.server_address[1]
        self.assertIsNone(doctor.port_health(dead_port))

    def test_serving_parses_two_line_systemctl_show_output(self):
        with mock.patch("lodger.doctor.shutil.which", return_value="/usr/bin/systemctl"), \
                mock.patch("lodger.doctor.subprocess.run",
                           return_value=subprocess.CompletedProcess([], 0, "active\nenabled\n", "")), \
                mock.patch("lodger.doctor.port_health", return_value="200 ok"):
            self.assertEqual(doctor.serving(8181), ("active, enabled", "200 ok"))

        with mock.patch("lodger.doctor.shutil.which", return_value="/usr/bin/systemctl"), \
                mock.patch("lodger.doctor.subprocess.run",
                           return_value=subprocess.CompletedProcess([], 0, "active\n", "")), \
                mock.patch("lodger.doctor.port_health", return_value=None):
            self.assertEqual(doctor.serving(8181), (None, None))

    def test_report_handles_broken_config_fallback_and_broken_models(self):
        with tempfile.TemporaryDirectory() as d, machine("desktop-amd"):
            bad_cfg = os.path.join(d, "config.toml")
            with open(bad_cfg, "w") as f:
                f.write("desktop_reserve_mib = 4096\ndesktop_reserve_max_mib = 1024\n")
            bad_models = os.path.join(d, "models.toml")
            with open(bad_models, "w") as f:
                f.write("[models.broken\nfile = 'x'\n")
            out = io.StringIO()
            orig_load = catalog.load
            with mock.patch.object(config, "PATH", bad_cfg), \
                    mock.patch.object(catalog, "CONFIG", bad_models), \
                    mock.patch.object(catalog, "load",
                                      side_effect=lambda paths=None, cfg=None: orig_load(paths, cfg or bad_models)), \
                    mock.patch("lodger.doctor.serving", return_value=(None, None)), \
                    mock.patch("lodger.doctor.missing_libs", return_value={}), \
                    mock.patch("lodger.fence.mode", return_value=("none", "test")), \
                    mock.patch("lodger.fence.find_orphans", return_value=[]), \
                    mock.patch("lodger.engine.root", return_value=(None, "not found")), \
                    contextlib.redirect_stdout(out):
                rc = doctor.main([])
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("problem:", text)
        self.assertIn("Models:   can't read", text)
        self.assertIn("models.toml unreadable", text.rsplit("To look at:", 1)[1])

    def test_ollama_health_summarizes_model_count(self):
        tags = json.dumps({"models": [{"name": "a:latest", "size": 123}, {"name": "b:latest", "size": 456}]}).encode()
        with mock.patch("lodger.doctor.port_health", return_value=f"200 {tags.decode()}"):
            self.assertEqual(doctor.ollama_health(11434), "200 (2 models)")
        with mock.patch("lodger.doctor.port_health", return_value="200 " + "x" * 200):
            summary = doctor.ollama_health(11434)
            self.assertLessEqual(len(summary), 120)
            self.assertTrue(summary.endswith("..."))
        with mock.patch("lodger.doctor.port_health", return_value=None):
            self.assertIsNone(doctor.ollama_health(11434))

    def test_shm_status_and_dmem_status_are_informational_in_report(self):
        with tempfile.TemporaryDirectory() as d:
            fake_vfs = mock.Mock(f_bavail=4 * 1024 * 1024, f_frsize=1024)
            with mock.patch("lodger.doctor._mount_fs_type", return_value="tmpfs"), \
                    mock.patch("lodger.doctor.host.meminfo", return_value={"MemAvailable": 8 * doctor.GiB}), \
                    mock.patch("lodger.doctor.os.statvfs", return_value=fake_vfs):
                ok, msg = doctor.shm_status(d)
            self.assertTrue(ok)
            self.assertIn("tmpfs available", msg)

            low_vfs = mock.Mock(f_bavail=256 * 1024, f_frsize=1024)
            with mock.patch("lodger.doctor._mount_fs_type", return_value="tmpfs"), \
                    mock.patch("lodger.doctor.host.meminfo", return_value={"MemAvailable": 8 * doctor.GiB}), \
                    mock.patch("lodger.doctor.os.statvfs", return_value=low_vfs):
                ok_low, msg_low = doctor.shm_status(d)
            self.assertFalse(ok_low)
            self.assertIn("fall back to disk", msg_low)

            ok_miss, msg_miss = doctor.shm_status(os.path.join(d, "nope"))
            self.assertFalse(ok_miss)
            self.assertIn("not present", msg_miss)

        with mock.patch("lodger.fence.mode", return_value=("systemd", "systemd user session")), \
                mock.patch("lodger.fence.dmem_available", return_value=True):
            ok_d, msg_d = doctor.dmem_status()
            self.assertTrue(ok_d)
            self.assertIn("dmem", msg_d)
        with mock.patch("lodger.fence.mode", return_value=("systemd", "systemd user session")), \
                mock.patch("lodger.fence.dmem_available", return_value=False):
            ok_d2, msg_d2 = doctor.dmem_status()
            self.assertFalse(ok_d2)
            self.assertIn("not available", msg_d2)
        # In 'none' fence mode, dmem is not used even if the kernel exposes it
        with mock.patch("lodger.fence.mode", return_value=("none", "no fence")), \
                mock.patch("lodger.fence.dmem_available", return_value=True):
            ok_d3, msg_d3 = doctor.dmem_status()
            self.assertFalse(ok_d3)
            self.assertIn("not used", msg_d3)

        with tempfile.TemporaryDirectory() as d, machine("desktop-amd"):
            models_toml = os.path.join(d, "models.toml")
            with open(models_toml, "w") as f:
                f.write("folders = []\n")
            out = io.StringIO()
            with mock.patch.object(config, "PATH", os.path.join(d, "missing.toml")), \
                    mock.patch.object(catalog, "CONFIG", models_toml), \
                    mock.patch.object(catalog, "load", return_value=({}, None)), \
                    mock.patch("lodger.doctor.serving", return_value=(None, None)), \
                    mock.patch("lodger.doctor.missing_libs", return_value={}), \
                    mock.patch("lodger.doctor.shm_status", return_value=(False, "/dev/shm unavailable")), \
                    mock.patch("lodger.fence.mode", return_value=("cgroup", "delegated")), \
                    mock.patch("lodger.fence.dmem_available", return_value=False), \
                    mock.patch("lodger.fence.find_orphans", return_value=[]), \
                    mock.patch("lodger.engine.describe", return_value={"root": "/llama", "from": "test",
                                                                       "bin": "/llama", "backends": ["rocm"],
                                                                       "llama-server": True, "llama-fit-params": True}), \
                    mock.patch("lodger.engine.for_device", return_value={"name": "ROCm0", "env": {"HIP_VISIBLE_DEVICES": "0"}}), \
                    contextlib.redirect_stdout(out):
                rc = doctor.main([])
        self.assertEqual(rc, 0)
        text = out.getvalue()
        self.assertIn("Slots:    /dev/shm unavailable", text)
        self.assertIn("dmem: not available", text)
        self.assertIn("All fine.", text)

    def test_shm_status_respects_host_path_mount_type_and_ram_pressure(self):
        fake_vfs = mock.Mock(f_bavail=4 * 1024 * 1024, f_frsize=1024)
        with machine("desktop-amd", writable=True) as root:
            # No /dev/shm inside fixture root -> must NOT read real host /dev/shm
            ok_missing, msg_missing = doctor.shm_status()
            self.assertFalse(ok_missing)
            self.assertIn("not present", msg_missing)

            os.makedirs(os.path.join(root, "dev/shm"), exist_ok=True)
            # Without /proc/self/mountinfo or /proc/mounts, tmpfs cannot be confirmed
            ok_unconf, msg_unconf = doctor.shm_status()
            self.assertFalse(ok_unconf)
            self.assertIn("not confirmed", msg_unconf)

            # /dev/shm mounted on ext4 -> rejected
            write(root, "/proc/self/mountinfo",
                  "20 1 8:1 / / rw - ext4 /dev/sda1 rw\n"
                  "25 20 8:2 / /dev/shm rw - ext4 /dev/sda2 rw\n")
            with mock.patch("lodger.doctor.os.statvfs", return_value=fake_vfs):
                ok_ext4, msg_ext4 = doctor.shm_status()
            self.assertFalse(ok_ext4)
            self.assertIn("ext4", msg_ext4)

            # /dev/shm mounted on tmpfs with plenty of RAM -> available
            write(root, "/proc/self/mountinfo",
                  "20 1 8:1 / / rw - ext4 /dev/sda1 rw\n"
                  "25 20 0:23 / /dev/shm rw,nosuid,nodev - tmpfs tmpfs rw\n")
            with mock.patch("lodger.doctor.os.statvfs", return_value=fake_vfs):
                ok_tmpfs, msg_tmpfs = doctor.shm_status()
            self.assertTrue(ok_tmpfs)
            self.assertIn("tmpfs available", msg_tmpfs)

            # Low MemAvailable (< 3 GiB SLOT_RAM_PRESSURE) -> reports disk fallback even with free tmpfs
            write(root, "/proc/meminfo",
                  f"MemTotal:       {16 * 1024 * 1024} kB\n"
                  f"MemAvailable:   {2 * 1024 * 1024} kB\n")
            with mock.patch("lodger.doctor.os.statvfs", return_value=fake_vfs):
                ok_ram, msg_ram = doctor.shm_status()
            self.assertFalse(ok_ram)
            self.assertIn("RAM available", msg_ram)
            self.assertIn("fall back to disk", msg_ram)

            # /proc/mounts fallback when mountinfo is absent (ramfs also accepted)
            os.remove(os.path.join(root, "proc/self/mountinfo"))
            write(root, "/proc/meminfo",
                  f"MemTotal:       {16 * 1024 * 1024} kB\n"
                  f"MemAvailable:   {8 * 1024 * 1024} kB\n")
            write(root, "/proc/mounts", "ramfs /dev/shm ramfs rw 0 0\n")
            with mock.patch("lodger.doctor.os.statvfs", return_value=fake_vfs):
                ok_ramfs, _ = doctor.shm_status()
            self.assertTrue(ok_ramfs)


if __name__ == "__main__":
    unittest.main()
