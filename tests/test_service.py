import argparse
import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from lodger import config, service

REPO_UNIT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "systemd", "lodger.service")


def settings(text):
    return [l for l in text.splitlines() if l and not l.startswith("#")]


class FakeSystemd:
    """Answers `systemctl --user ...` like a running user manager; records what was asked."""

    def __init__(self, fragment="", dropins=""):
        self.calls = []
        self.fragment, self.dropins = fragment, dropins

    def __call__(self, *args):
        self.calls.append(args)
        if args[0] == "is-system-running":
            return 0, "running"
        if args[:3] == ("show", "-P", "FragmentPath"):
            return 0, self.fragment
        if args[:3] == ("show", "-P", "DropInPaths"):
            return 0, self.dropins
        if args[0] == "is-active":
            return 0, "active"
        return 0, ""


def opts(**kw):
    d = {"gpu": True, "idle": 10, "ollama": False, "force": False, "no_start": False}
    d.update(kw)
    return argparse.Namespace(**d)


class RenderTest(unittest.TestCase):
    def test_default_unit_matches_the_repos_file(self):
        text = service.render(["/home/u/.local/bin/lodger"], home="/home/u", mark=False)
        with open(REPO_UNIT) as f:
            self.assertEqual(settings(text), settings(f.read()))

    def test_options_reach_exec_start(self):
        text = service.render(["/usr/bin/lodger"], gpu=False, idle=2.5, ollama=True, home="/home/u")
        self.assertIn("ExecStart=/usr/bin/lodger serve --idle 2.5 --ollama\n", text)
        self.assertIn(service.MARK, text)
        never = service.render(["/usr/bin/lodger"], idle=0, home="/home/u")
        self.assertIn("ExecStart=/usr/bin/lodger serve --allow-gpu\n", never)
        self.assertNotIn("0 minutes", never)

    def test_exec_line_quotes_and_escapes(self):
        self.assertEqual(service.exec_line(["/home/u/.local/bin/lodger"], home="/home/u/"), "%h/.local/bin/lodger")
        self.assertEqual(service.exec_line(["/home/u/my apps/lodger"], home="/home/u"), '"%h/my apps/lodger"')
        self.assertEqual(service.exec_line(["/opt/50%/lodger"], home="/home/u"), "/opt/50%%/lodger")
        self.assertEqual(service.exec_line(["/home/user2/lodger"], home="/home/u"), "/home/user2/lodger")
        self.assertEqual(service.exec_line(["/usr/bin/python3", "-m", "lodger.cli"], home="/"),
                         "/usr/bin/python3 -m lodger.cli")

    def test_command_prefers_the_running_lodger_script(self):
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        script = os.path.join(d, "lodger")
        open(script, "w").close()
        self.assertEqual(service.command(script, which=lambda n: "/usr/bin/lodger"), [script])
        self.assertEqual(service.command("/x/cli.py", which=lambda n: "/usr/bin/lodger"), ["/usr/bin/lodger"])
        self.assertEqual(service.command("/x/cli.py", which=lambda n: None, exe="/py"), ["/py", "-m", "lodger.cli"])


class InstallTest(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.home)
        env = mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": self.home})
        env.start()
        self.addCleanup(env.stop)
        self.sd = FakeSystemd()
        p = mock.patch.object(service, "systemctl", self.sd)
        p.start()
        self.addCleanup(p.stop)
        c = mock.patch.object(service, "command", lambda: ["/usr/bin/lodger"])
        c.start()
        self.addCleanup(c.stop)
        self.path = os.path.join(self.home, "systemd", "user", "lodger.service")

    def run_quiet(self, fn, a):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            code = fn(a)
        return code, out.getvalue()

    def test_install_writes_enables_and_starts(self):
        code, _ = self.run_quiet(service.install, opts())
        self.assertEqual(code, 0)
        with open(self.path) as f:
            self.assertIn("ExecStart=/usr/bin/lodger serve --allow-gpu --idle 10", f.read())
        self.assertIn(("daemon-reload",), self.sd.calls)
        self.assertIn(("enable", "--now", "lodger.service"), self.sd.calls)

    def test_install_twice_is_quiet_and_no_start_does_not_start(self):
        self.run_quiet(service.install, opts())
        _, out = self.run_quiet(service.install, opts(no_start=True))
        self.assertIn("up to date", out)
        self.assertIn(("enable", "lodger.service"), self.sd.calls)

    def test_a_unit_lodger_did_not_write_is_left_alone(self):
        os.makedirs(os.path.dirname(self.path))
        with open(self.path, "w") as f:
            f.write("[Service]\nExecStart=/my/own serve\n")
        with self.assertRaises(SystemExit) as cm:
            self.run_quiet(service.install, opts())
        self.assertIn("left alone", str(cm.exception))
        with open(self.path) as f:
            self.assertIn("/my/own", f.read())
        self.run_quiet(service.install, opts(force=True))
        with open(self.path) as f:
            self.assertIn(service.MARK, f.read())

    def test_a_linked_unit_is_left_alone(self):
        target = os.path.join(self.home, "elsewhere.service")
        with open(target, "w") as f:
            f.write("[Service]\nExecStart=/x\n")
        os.makedirs(os.path.dirname(self.path))
        os.symlink(target, self.path)
        with self.assertRaises(SystemExit) as cm:
            self.run_quiet(service.install, opts())
        self.assertIn("link", str(cm.exception))
        self.run_quiet(service.install, opts(force=True))
        self.assertFalse(os.path.islink(self.path))
        with open(target) as f:
            self.assertEqual(f.read(), "[Service]\nExecStart=/x\n")     # the link's target is untouched

    def test_a_packaged_unit_is_only_enabled(self):
        self.sd.fragment = "/usr/lib/systemd/user/lodger.service"
        _, out = self.run_quiet(service.install, opts())
        self.assertFalse(os.path.exists(self.path))
        self.assertIn("package", out)
        self.assertIn(("enable", "--now", "lodger.service"), self.sd.calls)

    def test_drop_ins_are_mentioned(self):
        self.sd.dropins = "/home/u/.config/systemd/user/lodger.service.d/x.conf"
        _, out = self.run_quiet(service.install, opts())
        self.assertIn("x.conf", out)

    def test_remove_deletes_only_its_own_unit(self):
        self.run_quiet(service.install, opts())
        self.run_quiet(service.remove, opts())
        self.assertFalse(os.path.exists(self.path))
        self.assertIn(("disable", "--now", "lodger.service"), self.sd.calls)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w") as f:
            f.write("[Service]\nExecStart=/mine\n")
        _, out = self.run_quiet(service.remove, opts())
        self.assertTrue(os.path.exists(self.path))
        self.assertIn("stays", out)

    def test_no_user_manager_is_a_plain_message(self):
        with mock.patch.object(service, "systemctl", lambda *a: (None, "systemctl not found")):
            with self.assertRaises(SystemExit) as cm:
                service.install(opts())
        self.assertIn("autostart", str(cm.exception))

    def test_status_and_remove_work_with_broken_config(self):
        bad = os.path.join(self.home, "bad.toml")
        with open(bad, "w") as f:
            f.write("gpu = \n")
        config.use(None)
        self.addCleanup(lambda: config.use(None))
        with mock.patch.object(config, "PATH", bad), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(service.main(["status"]), 0)
            self.assertEqual(service.main(["remove"]), 0)
            with self.assertRaises(SystemExit) as cm:
                service.main(["install"])
            self.assertIn("isn't valid TOML", str(cm.exception))

    def test_install_force_and_custom_flags_override_package_unit(self):
        self.sd.fragment = "/usr/lib/systemd/user/lodger.service"
        self.run_quiet(service.install, opts(force=True))
        self.assertTrue(os.path.exists(self.path))
        os.remove(self.path)
        self.run_quiet(service.install, opts(port=9000))
        with open(self.path) as f:
            self.assertIn("--port 9000", f.read())

    def test_install_new_serve_flags_and_escaping(self):
        text = service.render(
            ["/usr/bin/lodger"], port=9001, api_key_file="/tmp/my 50% key.txt",
            ollama_port=11435, pause=["steam.service", "my game%1.service"], home="/home/u",
        )
        self.assertIn('--port 9001 --api-key-file "/tmp/my 50%% key.txt" --ollama-port 11435 '
                      '--pause steam.service --pause "my game%%1.service"', text)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                service.main(["install", "--port", "0"])
            with self.assertRaises(SystemExit):
                service.main(["install", "--ollama-port", "70000"])

    def test_checkout_fallback_sets_workdir_and_pythonpath(self):
        text = service.render(["/py", "-m", "lodger.cli"], home="/home/u")
        self.assertIn("WorkingDirectory=", text)
        self.assertIn("Environment=PYTHONPATH=", text)

    def test_checkout_fallback_workdir_escaping_and_non_finite_idle(self):
        with mock.patch("lodger.service._checkout_root", return_value="/tmp/my 100% lodger/checkout"):
            text = service.render([sys.executable, "-m", "lodger.cli"], home="/home/u")
        self.assertIn("WorkingDirectory=/tmp/my 100%% lodger/checkout\n", text)
        self.assertIn('Environment="PYTHONPATH=/tmp/my 100%% lodger/checkout"\n', text)
        if shutil.which("systemd-analyze") and os.path.isdir("/run/systemd"):
            with tempfile.NamedTemporaryFile("w", suffix=".service") as f:
                f.write(text)
                f.flush()
                r = subprocess.run(["systemd-analyze", "verify", f.name], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)
        with contextlib.redirect_stderr(io.StringIO()):
            for bad_idle in ("nan", "inf", "-inf", "-1"):
                with self.assertRaises(SystemExit) as cm:
                    service.main(["install", "--idle", bad_idle])
                self.assertEqual(cm.exception.code, 2, bad_idle)

    def test_install_warns_when_graphical_session_target_inactive(self):
        def sd(*args):
            if args == ("is-active", "graphical-session.target"):
                return 3, "inactive"
            return self.sd(*args)
        with mock.patch.object(service, "systemctl", sd):
            _, out = self.run_quiet(service.install, opts())
        self.assertIn("graphical-session.target is not active", out)

    def test_install_restarts_active_service_only_on_change(self):
        calls = []

        def sd(*args):
            calls.append(args)
            if args == ("is-active", service.UNIT):
                return 0, "active"
            return self.sd(*args)

        with mock.patch.object(service, "systemctl", sd):
            self.run_quiet(service.install, opts())
            self.assertIn(("restart", service.UNIT), calls)
            calls.clear()
            self.run_quiet(service.install, opts())
            self.assertNotIn(("restart", service.UNIT), calls)
            calls.clear()
            self.run_quiet(service.install, opts(idle=5, no_start=True))
            self.assertNotIn(("restart", service.UNIT), calls)

    def test_remove_handles_disable_errors_and_missing_unit(self):
        with mock.patch.object(service, "systemctl", lambda *a: (None, "no bus") if a[0] == "disable" else self.sd(*a)):
            with self.assertRaises(SystemExit) as cm:
                service.remove(opts())
            self.assertIn("disable failed", str(cm.exception))

        self.run_quiet(service.install, opts())
        with mock.patch.object(service, "systemctl", lambda *a: (1, "failed") if a[0] == "disable" else self.sd(*a)):
            with self.assertRaises(SystemExit) as cm:
                service.remove(opts())
            self.assertIn("still active", str(cm.exception))
        self.assertTrue(os.path.exists(self.path))

        os.remove(self.path)
        with mock.patch.object(service, "systemctl",
                               lambda *a: (1, "not loaded") if a[0] == "disable" else
                                          (0, "") if a[:3] == ("show", "-P", "FragmentPath") else self.sd(*a)):
            code, out = self.run_quiet(service.remove, opts())
        self.assertEqual(code, 0)
        self.assertIn("not installed", out)


class SystemctlAndCliEdgeTest(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.home)
        env = mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": self.home})
        env.start()
        self.addCleanup(env.stop)
        self.path = os.path.join(self.home, "systemd", "user", "lodger.service")

    def test_systemctl_missing_timeout_and_oserror(self):
        with mock.patch("lodger.service.shutil.which", return_value=None):
            self.assertEqual(service.systemctl("is-system-running"), (None, "systemctl not found"))
        with mock.patch("lodger.service.shutil.which", return_value="/usr/bin/systemctl"):
            self.assertEqual(
                service.systemctl("status", run=mock.Mock(side_effect=subprocess.TimeoutExpired("systemctl", 30)))[0],
                None,
            )
            self.assertEqual(
                service.systemctl("status", run=mock.Mock(side_effect=OSError("exec failed"))),
                (None, "exec failed"),
            )

    def test_install_missing_key_notice_and_daemon_reload_or_restart_failure(self):
        missing_key = os.path.join(self.home, "does-not-exist.key")
        sd = FakeSystemd()
        with mock.patch.object(service, "systemctl", sd), \
                mock.patch.object(service, "command", lambda: ["/usr/bin/lodger"]), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(service.install(opts(api_key_file=missing_key)), 0)
        self.assertIn("does not exist yet.", out.getvalue())

        def fail_reload(*args):
            if args == ("daemon-reload",):
                return 1, "reload boom"
            return sd(*args)

        with mock.patch.object(service, "systemctl", fail_reload), \
                mock.patch.object(service, "command", lambda: ["/usr/bin/lodger"]), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                service.install(opts(force=True, idle=5))
            self.assertIn("daemon-reload failed", str(cm.exception))

        def fail_restart(*args):
            if args == ("restart", service.UNIT):
                return 1, "restart boom"
            return sd(*args)

        with mock.patch.object(service, "systemctl", fail_restart), \
                mock.patch.object(service, "command", lambda: ["/usr/bin/lodger"]), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as cm:
                service.install(opts(force=True, idle=7))
            self.assertIn("restart failed", str(cm.exception))

    def test_remove_warns_on_inactive_disable_error_and_reload_failure(self):
        sd = FakeSystemd()
        with mock.patch.object(service, "systemctl", sd), \
                mock.patch.object(service, "command", lambda: ["/usr/bin/lodger"]), \
                contextlib.redirect_stdout(io.StringIO()):
            service.install(opts())

        def warn_sd(*args):
            if args == ("disable", "--now", service.UNIT):
                return 1, "unit not loaded"
            if args == ("is-active", service.UNIT):
                return 3, "inactive"
            if args == ("daemon-reload",):
                return 1, "reload warn"
            return sd(*args)

        with mock.patch.object(service, "systemctl", warn_sd), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            code = service.remove(opts())
        self.assertEqual(code, 0)
        self.assertIn("Warning: systemctl --user disable --now returned 1", out.getvalue())
        self.assertIn("Warning: systemctl --user daemon-reload failed: reload warn", out.getvalue())

    def test_status_missing_session_and_execstart_parsing(self):
        with mock.patch.object(service, "user_manager", return_value="no dbus"), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(service.status(opts()), 1)
        self.assertIn("no systemd user session (no dbus)", out.getvalue())

        def sd(*args):
            if args == ("is-system-running",):
                return 0, "running"
            if args == ("is-enabled", service.UNIT):
                return 0, "enabled"
            if args == ("is-active", service.UNIT):
                return 0, "active"
            if args[:3] == ("show", "-P", "FragmentPath"):
                return 0, self.path
            if args[:3] == ("show", "-P", "ExecStart"):
                return 0, "{ path=/usr/bin/lodger ; argv[]=/usr/bin/lodger serve --allow-gpu ; ignore_errors=no }"
            return 0, ""

        with mock.patch.object(service, "systemctl", sd), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(service.status(opts()), 0)
        self.assertIn("runs: /usr/bin/lodger serve --allow-gpu", out.getvalue())

    def test_pause_help_and_new_serve_flags_and_from_config(self):
        # 1) --pause help text describes pausing the other service while lodger uses the card
        help_buf = io.StringIO()
        with contextlib.redirect_stdout(help_buf):
            with self.assertRaises(SystemExit):
                service.main(["install", "--help"])
        self.assertIn("to pause while lodger uses the card", " ".join(help_buf.getvalue().split()))

        # 2) New flags render cleanly into ExecStart and suppress --allow-gpu when --backend cpu
        text = service.render(
            ["/usr/bin/lodger"], backend="vulkan", leave_gpu=512, threads=12,
            default="my model", min_ctx=8192, home="/home/u",
        )
        self.assertIn("--allow-gpu --idle 10 --backend vulkan --leave-gpu 512 --threads 12 "
                      '--default "my model" --min-ctx 8192', text)

        cpu_text = service.render(["/usr/bin/lodger"], gpu=True, backend="cpu", home="/home/u")
        self.assertNotIn("--allow-gpu", cpu_text)
        self.assertIn("--backend cpu", cpu_text)

        # 3) --from-config omits default --allow-gpu and --idle so config.toml controls them
        sd = FakeSystemd()
        with mock.patch.object(service, "systemctl", sd), \
                mock.patch.object(service, "command", lambda: ["/usr/bin/lodger"]), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(service.main(["install", "--from-config"]), 0)
        with open(self.path) as f:
            fc_unit = f.read()
        self.assertIn("ExecStart=/usr/bin/lodger serve\n", fc_unit)
        self.assertNotIn("--allow-gpu", fc_unit)
        self.assertNotIn("--idle", fc_unit)

        # 4) --from-config + explicit flags (e.g. --backend rocm --threads 8 --idle 0) emits only those
        with mock.patch.object(service, "systemctl", sd), \
                mock.patch.object(service, "command", lambda: ["/usr/bin/lodger"]), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(service.main(["install", "--from-config", "--backend", "rocm",
                                           "--threads", "8", "--leave-gpu", "256",
                                           "--default", "qwen3", "--min-ctx", "4096", "--idle", "0"]), 0)
        with open(self.path) as f:
            fc_custom = f.read()
        self.assertIn("ExecStart=/usr/bin/lodger serve --idle 0 --backend rocm --leave-gpu 256 "
                      "--threads 8 --default qwen3 --min-ctx 4096\n", fc_custom)

        # 5) Validation rejects invalid flag values and --allow-gpu + --backend cpu conflict
        with contextlib.redirect_stderr(io.StringIO()):
            for bad in (
                ["install", "--allow-gpu", "--backend", "cpu"],
                ["install", "--leave-gpu", "-1"],
                ["install", "--threads", "0"],
                ["install", "--default", "   "],
                ["install", "--min-ctx", "100"],
            ):
                with self.assertRaises(SystemExit) as cm:
                    service.main(bad)
                self.assertEqual(cm.exception.code, 2, bad)


if __name__ == "__main__":
    unittest.main()
