"""lodger doctor on recorded machines (never waking a sleeping card), and lodger setup's choice of file,
checksum and unpacking (no network)."""
import contextlib
import hashlib
import io
import os
import tarfile
import tempfile
import unittest
from unittest import mock

from lodger import config, doctor, setup
from lodger.gpu import nvidia

from tests.support import FakeNVML, machine, write


def run_doctor(orphans=(), capped=(True, None), describe=None, settings=os.devnull, serving=(None, None), libs=None):
    out = io.StringIO()
    with contextlib.ExitStack() as st:
        st.enter_context(mock.patch("lodger.doctor.serving", return_value=serving))
        st.enter_context(mock.patch("lodger.doctor.missing_libs", return_value=libs or {}))
        st.enter_context(contextlib.redirect_stdout(out))
        st.enter_context(mock.patch("lodger.fence.mode", return_value=("systemd", "systemd user session")))
        st.enter_context(mock.patch("lodger.fence.systemd_memory", return_value=capped))
        st.enter_context(mock.patch("lodger.fence.delegated", return_value=(None, "not delegated")))
        st.enter_context(mock.patch("lodger.fence.find_orphans", return_value=list(orphans)))
        st.enter_context(mock.patch("lodger.catalog.load", return_value=({}, None)))
        st.enter_context(mock.patch.object(config, "PATH", settings))
        st.enter_context(mock.patch("lodger.engine.root", return_value=(None, "not found")))
        if describe:
            st.enter_context(mock.patch("lodger.engine.describe", return_value=describe))
        doctor.main([])
    return out.getvalue()


class DoctorTest(unittest.TestCase):
    def setUp(self):
        config.use(config.load(os.devnull))

    def tearDown(self):
        config.use(None)

    def test_home_folder_is_written_as_tilde(self):
        self.assertEqual(doctor.private("/home/u/x /home/ux /home/u_b /home/u: /home/u", "/home/u"),
                         "~/x /home/ux /home/u_b ~: ~")
        self.assertEqual(doctor.private("/x", "/"), "/x")
        with machine("desktop-amd"), mock.patch.dict(os.environ, {"HOME": "/home/tester"}):
            text = run_doctor(settings="/home/tester/.config/lodger/config.toml")
        self.assertIn("Settings: ~/.config/lodger/config.toml", text)
        self.assertNotIn("/home/tester", text)

    def test_version_and_serving(self):
        from lodger import __version__
        with machine("desktop-amd"):
            text = run_doctor(serving=("active, enabled", '200 {"status": "ok"}'))
        self.assertIn(f"lodger doctor {__version__}", text)
        self.assertIn("lodger.service active, enabled; 127.0.0.1:8181 answers /health: 200", text)
        with machine("desktop-amd"):
            text = run_doctor()
        self.assertIn("no lodger.service; 127.0.0.1:8181 doesn't answer", text)

    def test_missing_libraries_are_found_and_listed(self):
        d = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(d))
        for n in ("llama-server", "llama-fit-params", "libggml-vulkan.so", "libggml-base.so"):
            open(os.path.join(d, n), "w").close()

        def ldd(cmd, **kw):
            gone = "\tlibvulkan.so.1 => not found\n" if cmd[1].endswith("libggml-vulkan.so") else ""
            return mock.Mock(stdout="\tlibc.so.6 => /usr/lib/libc.so.6 (0x1)\n" + gone, returncode=0)
        with mock.patch("shutil.which", return_value="/usr/bin/ldd"), mock.patch("subprocess.run", side_effect=ldd):
            self.assertEqual(doctor.missing_libs(d), {"libvulkan.so.1": ["libggml-vulkan.so"]})
        self.assertEqual(doctor.missing_libs(None), {})
        desc = {"root": d, "from": "test", "bin": d, "backends": ["vulkan"], "cuda": None, "llama-server": True,
                "llama-fit-params": True, "kfd": False}
        with machine("desktop-amd"), mock.patch("lodger.engine.vulkan_layer", return_value="/x.json"):
            text = run_doctor(describe=desc, libs={"libvulkan.so.1": ["libggml-vulkan.so"]})
        self.assertIn("MISSING library libvulkan.so.1 (needed by libggml-vulkan.so)", text)
        self.assertIn("llama.cpp can't load libvulkan.so.1", text)

    def test_reserve_warning_coverage_and_card_trouble(self):
        rep = {"floor": 2 << 30, "measured": 6 << 30, "keep": 4 << 30, "notes": 900, "capped": True,
               "warning": "lodger learned that your desktop needs 6.0 GiB"}
        with machine("desktop-amd"), mock.patch("lodger.reserve.report", return_value=rep), \
                mock.patch("lodger.gpu.Device.crash_report", return_value=True), \
                mock.patch("lodger.gpu.Device.too_hot", return_value="junction 112 °C (critical 110 °C)"):
            text = run_doctor()
        self.assertIn("note: lodger learned that your desktop needs 6.0 GiB; lodger keeps 4.0 GiB at most", text)
        self.assertIn("apps lodger sees on it:", text)
        self.assertIn("reset or hung", text)
        self.assertIn("junction 112", text)
        for p in ("desktop reserve looks too high", "reset or hung recently", "critical temperature"):
            self.assertIn(p, text.rsplit("To look at:", 1)[1])

    def test_desktop(self):
        with machine("desktop-amd"):
            text = run_doctor()
        self.assertIn("0000:03:00.0", text)
        self.assertIn("<- lodger uses this one", text)
        self.assertIn("no llama.cpp", text)

    def test_sleeping_nvidia_is_not_woken(self):
        fake = FakeNVML()
        with machine("laptop-nvidia"):
            nvidia._nvml = fake
            text = run_doctor()
            self.assertEqual(fake.calls, 0)
            self.assertIn("not read (the card is asleep", text)
            # When the sleeping NVIDIA card itself is explicitly chosen, doctor notes lodger leaves it alone
            config.get()["gpu"] = "0000:01:00.0"
            text_nv = run_doctor()
        self.assertEqual(fake.calls, 0)
        self.assertIn("not read (the card is asleep", text_nv)
        self.assertIn("lodger leaves it alone", text_nv)

    def test_left_behind_and_fence_cap(self):
        with machine("desktop-amd"):
            text = run_doctor(orphans=[{"kind": "systemd", "name": "lodger-4242-1", "owner": 4242,
                                        "where": "lodger-4242-1.service"}], capped=(False, "cgroup v1 or hybrid"))
        self.assertIn("LEFT BEHIND: lodger-4242-1", text)
        self.assertIn("NOT applied (cgroup v1 or hybrid)", text)
        self.assertIn("no hard memory fence", text)

    def test_settings_problems_are_listed(self):
        with tempfile.TemporaryDirectory() as tmp, machine("desktop-amd"):
            p = os.path.join(tmp, "config.toml")
            with open(p, "w") as f:
                f.write("gpu = 3\nwake_gpuu = true\n")
            text = run_doctor(settings=p)
        self.assertIn("problem: " + p + ": gpu must be text", text)
        self.assertIn("unknown setting 'wake_gpuu'", text)

    def test_vulkan_layer_and_cuda_driver(self):
        d = {"root": "/x", "from": "test", "bin": "/x", "backends": ["cuda", "vulkan"], "cuda": 13,
             "llama-server": True, "llama-fit-params": True, "kfd": False}
        with machine("laptop-nvidia"), mock.patch("lodger.engine.vulkan_layer", return_value=None), \
                mock.patch("lodger.engine.for_device", return_value={"why": "test"}):
            text = run_doctor(describe=d)
        self.assertIn("device-select layer NOT found", text)
        self.assertIn("CUDA: build for CUDA 13, NVIDIA driver 570.153.2 (TOO OLD", text)

    def test_apu_and_arc(self):
        with machine("laptop-apu"):
            self.assertIn("can borrow", run_doctor())
        with machine("desktop-arc"):
            self.assertIn("can't read free memory on Intel Arc", run_doctor())

    def test_device_permissions_and_starting_temperature(self):
        with machine("desktop-amd", writable=True) as root:
            write(root, "/dev/kfd", "")
            write(root, "/dev/dri/renderD128", "")
            real_access = os.access
            with mock.patch("os.access", side_effect=lambda p, m: False if str(p).endswith(("/dev/kfd", "renderD128")) else real_access(p, m)), \
                    mock.patch("lodger.gpu.Device.too_hot", return_value=None) as hot:
                text = run_doctor()
        hot.assert_called_once_with(starting=True)
        self.assertIn("permission problem: /dev/kfd", text)
        self.assertIn("permission problem: /dev/dri/renderD128", text)
        tail = text.rsplit("To look at:", 1)[1]
        self.assertIn("no read/write permission on /dev/kfd", tail)
        self.assertIn("no read/write permission on /dev/dri/renderD128", tail)

    def test_llama_cli_symlink_target_software_vulkan_and_custom_ports(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "b12909-vulkan")
            os.makedirs(target)
            for n in ("llama-server", "llama-fit-params"):
                open(os.path.join(target, n), "w").close()
            link = os.path.join(tmp, "current")
            os.symlink("b12909-vulkan", link)
            desc = {"root": link, "from": "lodger setup", "bin": target, "backends": ["vulkan"], "cuda": None,
                    "llama-server": True, "llama-fit-params": True, "llama-cli": False, "kfd": False}
            cfg = config.load(os.devnull)
            cfg["ollama"] = True
            cfg["serve"]["port"] = 9191
            cfg["serve"]["ollama_port"] = 11435
            config.use(cfg)
            with machine("desktop-amd", writable=True) as root, \
                    mock.patch("lodger.engine.software_vulkan", return_value=True), \
                    mock.patch("lodger.doctor.port_health", return_value="200 ok") as ph:
                text = run_doctor(describe=desc, serving=("active, enabled", "200 ok"))
        self.assertIn("-> b12909-vulkan (from lodger setup)", text)
        self.assertIn("missing: llama-cli", text)
        self.assertIn("Vulkan warning: software renderer", text)
        self.assertIn("127.0.0.1:9191 answers /health: 200 ok", text)
        self.assertIn("Ollama 127.0.0.1:11435 answers /api/tags: 200 ok", text)
        ph.assert_called_with(11435, "/api/tags")

    def test_apu_battery_stays_usable(self):
        with machine("laptop-apu", writable=True) as root:
            write(root, "/sys/class/power_supply/AC/online", "0\n")
            write(root, "/sys/class/power_supply/BAT0/type", "Battery\n")
            write(root, "/sys/class/power_supply/BAT0/status", "Discharging\n")
            text = run_doctor()
        self.assertIn("built-in graphics stay usable on battery", text)
        self.assertNotIn("keeps work off the card", text)


def release(tag, *names):
    return {"tag_name": tag, "draft": False, "prerelease": True,
            "assets": [{"name": n, "size": 1, "digest": "sha256:00", "browser_download_url": "x"} for n in names]}


class SetupTest(unittest.TestCase):
    RELS = [
        {"tag_name": "v0.8.0", "draft": False, "assets": [{"name": "nightly-tag.txt"}]},
        release("b200", "llama-b200-bin-ubuntu-x64.tar.gz"),
        release("b199", "llama-b199-bin-ubuntu-vulkan-x64.tar.gz", "llama-b199-bin-ubuntu-x64.tar.gz",
                "llama-b199-bin-ubuntu-rocm-7.2-x64.tar.gz", "llama-b199-bin-ubuntu-rocm-10.0-x64.tar.gz",
                "llama-b199-bin-ubuntu-cuda-12.8-x64.tar.gz", "llama-b199-bin-ubuntu-cuda-13.4-x64.tar.gz",
                "cudart-llama-b199-bin-ubuntu-cuda-13.4-x64.tar.gz", "llama-b199-bin-ubuntu-26.04-s390x.tar.gz"),
    ]

    def name(self, *a, **kw):
        r = setup.pick(self.RELS, *a, **kw)
        return r and (r[0]["tag_name"], r[1]["name"], [x["name"] for x in r[2]])

    def test_pick(self):
        self.assertEqual(self.name("cpu", "x64"), ("b200", "llama-b200-bin-ubuntu-x64.tar.gz", []))
        self.assertEqual(self.name("vulkan", "x64")[1], "llama-b199-bin-ubuntu-vulkan-x64.tar.gz")
        self.assertEqual(self.name("rocm", "x64")[1], "llama-b199-bin-ubuntu-rocm-10.0-x64.tar.gz")
        self.assertEqual(self.name("cuda", "x64")[2], ["cudart-llama-b199-bin-ubuntu-cuda-13.4-x64.tar.gz"])
        self.assertEqual(self.name("cpu", "x64", tag="b199")[0], "b199")
        self.assertIsNone(self.name("vulkan", "arm64"))

    def archive(self, folder, data):
        path = os.path.join(folder, "a.tar.gz")
        with tarfile.open(path, "w:gz") as t:
            for n in ("llama-server", "llama-fit-params"):        # in one top folder, like the real archives
                info = tarfile.TarInfo(os.path.join("llama-b1", n))
                info.size, info.mode = len(data), 0o755
                t.addfile(info, io.BytesIO(data))
            link = tarfile.TarInfo("llama-b1/libx.so")
            link.type, link.linkname = tarfile.SYMTYPE, "llama-server"
            t.addfile(link)
        return path

    def test_download_checks_and_unpacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = self.archive(tmp, b"#!/bin/sh\n")
            with open(src, "rb") as f:
                body = f.read()
            good = {"name": "a.tar.gz", "size": len(body), "browser_download_url": "https://example.invalid/a.tar.gz",
                    "digest": "sha256:" + hashlib.sha256(body).hexdigest()}
            dl = os.path.join(tmp, "dl")
            os.makedirs(dl)
            with mock.patch("urllib.request.urlopen", side_effect=lambda *a, **k: io.BytesIO(body)), \
                    contextlib.redirect_stderr(io.StringIO()):
                path = setup.download(good, dl)
                with self.assertRaises(SystemExit):
                    setup.download(dict(good, digest="sha256:" + "0" * 64), dl)
                with self.assertRaises(SystemExit):
                    setup.download(dict(good, digest=None), dl)
            dest = os.path.join(tmp, "b1-cpu")
            setup.unpack(path, dest)
            self.assertTrue(os.access(os.path.join(dest, "llama-server"), os.X_OK))
            self.assertEqual(os.readlink(os.path.join(dest, "libx.so")), "llama-server")

    def test_unpack_refuses_escapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.tar.gz")
            with tarfile.open(path, "w:gz") as t:
                info = tarfile.TarInfo("../escaped")
                t.addfile(info, io.BytesIO(b""))
            with self.assertRaises(tarfile.TarError):
                setup.unpack(path, os.path.join(tmp, "dest"))
            self.assertFalse(os.path.exists(os.path.join(tmp, "escaped")))

    def test_refuses_without_tar_filters(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(tarfile.__dict__):
            del tarfile.__dict__["data_filter"]                  # Python 3.11.0-3.11.3
            with self.assertRaises(SystemExit) as ex:
                setup.unpack(self.archive(tmp, b"x"), os.path.join(tmp, "dest"))
            self.assertIn("3.11.4", str(ex.exception))


CUDA = [release("b300", "llama-b300-bin-ubuntu-cuda-12.8-x64.tar.gz", "cudart-llama-b300-bin-ubuntu-cuda-12.8-x64.tar.gz",
                "llama-b300-bin-ubuntu-cuda-13.4-x64.tar.gz", "cudart-llama-b300-bin-ubuntu-cuda-13.4-x64.tar.gz")]


def tar(folder, name, files, top="llama-b300"):
    path = os.path.join(folder, name)
    with tarfile.open(path, "w:gz") as t:
        for n, data in files.items():
            info = tarfile.TarInfo(os.path.join(top, n))
            info.size, info.mode = len(data), 0o755
            t.addfile(info, io.BytesIO(data))
    with open(path, "rb") as f:
        body = f.read()
    return {"name": name, "size": len(body), "browser_download_url": "file://" + path,
            "digest": "sha256:" + hashlib.sha256(body).hexdigest(), "body": body}


class SetupInstallTest(unittest.TestCase):
    def cuda(self, **kw):
        return setup.pick(CUDA, "cuda", "x64", **kw)[1]["name"]

    def test_cuda_by_driver(self):
        self.assertIn("cuda-12.8", self.cuda(driver=(570, 153, 2)))      # CUDA 13 needs 580+
        self.assertIn("cuda-13.4", self.cuda(driver=(580, 65, 6)))
        self.assertIn("cuda-12.8", self.cuda(driver=None))               # can't tell: the most compatible
        self.assertIn("cuda-13.4", self.cuda(driver=(570, 1, 1), want="13"))
        self.assertIsNone(setup.pick(CUDA, "cuda", "x64", driver=(510, 1, 1)))

    def test_rocm_version(self):
        self.assertIn("rocm-7.2", setup.pick(SetupTest.RELS, "rocm", "x64", want="7.2")[1]["name"])

    def fetch(self, assets):
        bodies = {a["browser_download_url"]: a["body"] for a in assets}
        return mock.patch("urllib.request.urlopen", side_effect=lambda req, **k: io.BytesIO(bodies[req.full_url]))

    def test_two_archives_with_the_same_folder_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            main = tar(tmp, "main.tar.gz", {"llama-server": b"s", "llama-fit-params": b"f", "llama-cli": b"c", "lib/libggml.so": b"g"})
            rt = tar(tmp, "cudart.tar.gz", {"lib/libcudart.so.12": b"r"})
            base = os.path.join(tmp, "base")
            os.makedirs(base)
            with self.fetch([main, rt]), contextlib.redirect_stderr(io.StringIO()):
                dest = setup.install([main, rt], base, "b300-cuda")
            self.assertEqual(sorted(os.listdir(os.path.join(dest, "lib"))), ["libcudart.so.12", "libggml.so"])
            self.assertTrue(setup.complete(dest, [main, rt]))
            self.assertFalse(setup.complete(dest, [main]))              # another set of files isn't this install
            self.assertEqual([n for n in os.listdir(base) if n.startswith(".")], [])

    def test_a_bad_second_file_installs_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            main = tar(tmp, "main.tar.gz", {"llama-server": b"s", "llama-fit-params": b"f", "llama-cli": b"c"})
            rt = dict(tar(tmp, "cudart.tar.gz", {"lib/libcudart.so.12": b"r"}), digest="sha256:" + "0" * 64)
            base = os.path.join(tmp, "base")
            os.makedirs(base)
            with self.fetch([main, rt]), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                setup.install([main, rt], base, "b300-cuda")
            self.assertEqual(os.listdir(base), [])                     # nothing unpacked, nothing to mistake for done

    def test_leftovers_of_a_crash_are_cleaned(self):
        with tempfile.TemporaryDirectory() as base:
            for n in ("b300-cuda.unpack", ".download-abc", ".unpack-xyz"):
                os.makedirs(os.path.join(base, n, "inner"))
            os.makedirs(os.path.join(base, "b299-vulkan"))
            os.symlink("b299-vulkan", os.path.join(base, "current.new"))
            with setup.locked(base):
                setup.clean_stale(base)
                with self.assertRaises(SystemExit):
                    with setup.locked(base):
                        pass
            self.assertEqual(sorted(os.listdir(base)), [".setup.lock", "b299-vulkan"])

    def test_a_folder_without_the_marker_is_not_done(self):
        with tempfile.TemporaryDirectory() as dest:
            for n in setup.NEEDED:
                open(os.path.join(dest, n), "w").close()
            self.assertFalse(setup.complete(dest, [{"name": "a.tar.gz"}]))

    def test_tag_is_asked_for_by_name(self):
        urls = []

        def get(url):
            urls.append(url)
            return release("b199", "llama-b199-bin-ubuntu-x64.tar.gz")
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(config, "DATA", tmp), \
                mock.patch("lodger.setup.get_json", side_effect=get), \
                mock.patch("lodger.setup.install", side_effect=lambda assets, base, name: os.makedirs(os.path.join(base, name))), \
                mock.patch("lodger.setup.smoke_check", return_value=None), \
                contextlib.redirect_stdout(io.StringIO()):
            config.use(config.load(os.devnull))
            try:
                setup.main(["--backend", "cpu", "--tag", "b199"])
            finally:
                config.use(None)
            self.assertEqual(urls, [setup.API + "/tags/b199"])
            self.assertEqual(os.readlink(os.path.join(tmp, "llama.cpp", "current")), "b199-cpu")

    def test_github_errors_are_plain(self):
        import email.message
        import urllib.error
        hdr = email.message.Message()
        hdr["X-RateLimit-Remaining"] = "0"
        limit = urllib.error.HTTPError(setup.API, 403, "rate limit exceeded", hdr, io.BytesIO(b""))
        self.addCleanup(limit.close)
        with mock.patch("urllib.request.urlopen", side_effect=limit), self.assertRaises(SystemExit) as ex:
            setup.get_json(setup.API)
        self.assertIn("GITHUB_TOKEN", str(ex.exception))
        with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("no network")), \
                self.assertRaises(SystemExit) as ex:
            setup.get_json(setup.API)
        self.assertIn("can't reach GitHub", str(ex.exception))

    def test_token_only_for_the_api(self):
        seen = []

        def opener(req, **kw):
            seen.append((req.full_url, req.get_header("Authorization")))
            return io.BytesIO(b"[]")
        with mock.patch.dict(os.environ, {"GITHUB_TOKEN": "t0ken"}), mock.patch("urllib.request.urlopen", side_effect=opener):
            setup.get_json(setup.API)
            setup.get_json("https://example.invalid/x.json")
        self.assertEqual(seen, [(setup.API, "Bearer t0ken"), ("https://example.invalid/x.json", None)])

    def test_cuda_and_rocm_flags_infer_backend_and_reject_conflicts(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            setup.main(["--cuda", "12", "--rocm", "7.2"])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            setup.main(["--backend", "vulkan", "--cuda", "12"])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            setup.main(["--backend", "cuda", "--rocm", "7.2"])

        seen_picks = []

        def fake_pick(rels, backend, arch, tag=None, want=None, **kw):
            seen_picks.append((backend, want))
            return release("b199", "llama-b199-bin-ubuntu-rocm-7.2-x64.tar.gz"), \
                release("b199", "llama-b199-bin-ubuntu-rocm-7.2-x64.tar.gz")["assets"][0], []

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(config, "DATA", tmp), \
                mock.patch("lodger.setup.get_json", return_value=[]), \
                mock.patch("lodger.setup.pick", side_effect=fake_pick), \
                mock.patch("lodger.setup.install", side_effect=lambda assets, base, name: os.makedirs(os.path.join(base, name))), \
                mock.patch("lodger.setup.smoke_check", return_value=None), \
                mock.patch("shutil.which", return_value=None), \
                contextlib.redirect_stdout(io.StringIO()):
            config.use(config.load(os.devnull))
            try:
                setup.main(["--rocm", "7.2"])
            finally:
                config.use(None)
        self.assertEqual(seen_picks, [("rocm", "7.2")])

    def test_cuda13_guard_for_maxwell_pascal_volta(self):
        self.assertIn("cuda-12.8", self.cuda(driver=(580, 65, 6), cuda13_ok=False))
        self.assertIn("cuda-13.4", self.cuda(driver=(580, 65, 6), cuda13_ok=True))
        with machine("laptop-nvidia", writable=True) as root:
            write(root, "/sys/bus/pci/devices/0000:01:00.0/device", "0x1b06\n")  # GTX 1080 Ti (Pascal)
            self.assertIn("cuda-12.8", self.cuda(driver=(580, 65, 6)))
            write(root, "/sys/bus/pci/devices/0000:01:00.0/device", "0x28e0\n")  # RTX 4060 Laptop (Ada)
            self.assertIn("cuda-13.4", self.cuda(driver=(580, 65, 6)))

    def test_nested_bin_directory_and_post_install_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            nested = tar(tmp, "nested.tar.gz", {
                "bin/llama-server": b"s", "bin/llama-fit-params": b"f", "bin/llama-cli": b"c"
            })
            base = os.path.join(tmp, "base")
            os.makedirs(base)
            with self.fetch([nested]), contextlib.redirect_stderr(io.StringIO()):
                dest = setup.install([nested], base, "b300-vulkan")
            self.assertTrue(setup.complete(dest, [nested]))

            rel = {"tag_name": "b300", "draft": False, "assets": [
                {"name": "llama-b300-bin-ubuntu-vulkan-x64.tar.gz", "size": 1,
                 "digest": nested["digest"], "browser_download_url": nested["browser_download_url"]}
            ]}
            out = io.StringIO()
            with mock.patch.object(config, "DATA", tmp), \
                    mock.patch("lodger.setup.get_json", return_value=[rel]), \
                    mock.patch("lodger.setup.install", side_effect=lambda assets, b, n: os.makedirs(os.path.join(b, n), exist_ok=True)), \
                    mock.patch("lodger.setup.smoke_check", return_value=None), \
                    mock.patch("lodger.doctor.missing_libs", return_value={"libvulkan.so.1": ["llama-server"]}), \
                    mock.patch("lodger.engine.vulkan_layer", return_value=None), \
                    mock.patch("shutil.which", side_effect=lambda c: "/usr/bin/systemctl" if c == "systemctl" else None), \
                    mock.patch("subprocess.run", return_value=mock.Mock(returncode=0)), \
                    contextlib.redirect_stdout(out):
                config.use(config.load(os.devnull))
                try:
                    setup.main(["--backend", "vulkan"])
                finally:
                    config.use(None)
            text = out.getvalue()
            self.assertIn("missing shared library libvulkan.so.1", text)
            self.assertIn("device-select layer", text)
            self.assertIn("systemctl --user restart lodger", text)

    def test_nonnumeric_cuda_on_pre_turing_exits_cleanly(self):
        dev = mock.Mock(vendor_id=0x10de, device_id=0x1b01, vendor="NVIDIA", pci="0000:01:00.0")
        dev.name.return_value = "GTX 1080 Ti"
        with mock.patch("lodger.setup._nvidia_device", return_value=dev), \
                mock.patch("lodger.setup.get_json", return_value=CUDA), \
                mock.patch("lodger.gpu.nvidia.driver_version", return_value=(580, 65, 6)), \
                contextlib.redirect_stdout(io.StringIO()):
            config.use(config.load(os.devnull))
            try:
                with self.assertRaises(SystemExit) as cm:
                    setup.main(["--cuda", "abc"])
            finally:
                config.use(None)
        self.assertIn("no llama.cpp release", str(cm.exception))
        bad_match = mock.Mock()
        bad_match.group.return_value = "."
        hits = [({"name": "bad"}, bad_match)]
        self.assertEqual(setup._choose(hits, "cuda", None, (580, 65, 6), cuda13_ok=False), hits)

    def test_list_and_use_switch_installed_builds(self):
        with tempfile.TemporaryDirectory(prefix="lodger-setup-use-") as d:
            base = os.path.join(d, "llama.cpp")
            os.makedirs(base)
            for name in ("b13023-vulkan", "b13141-vulkan", "b13141-rocm"):
                bdir = os.path.join(base, name)
                os.makedirs(bdir)
                for exe in setup.NEEDED:
                    open(os.path.join(bdir, exe), "w").close()
                with open(os.path.join(bdir, setup.MARKER), "w") as f:
                    f.write(f'{{"assets": ["llama-{name}.tar.gz"]}}')
            # Incomplete folder without marker must be ignored
            os.makedirs(os.path.join(base, "b13999-vulkan"))
            os.symlink("b13141-vulkan", os.path.join(base, "current"))

            config.use(config.load(os.devnull))
            try:
                with mock.patch.object(setup.config, "DATA", d), \
                        mock.patch.dict(os.environ, {}, clear=False), \
                        mock.patch.object(setup.doctor, "missing_libs", return_value={}), \
                        mock.patch.object(setup.engine, "vulkan_layer", return_value=True), \
                        mock.patch.object(setup.shutil, "which", return_value=None):
                    os.environ.pop("LODGER_LLAMA_CPP", None)
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        self.assertEqual(setup.main(["--list"]), 0)
                    lines = out.getvalue().splitlines()
                    self.assertIn("* b13141-vulkan (current)", lines)
                    self.assertIn("  b13023-vulkan", lines)
                    self.assertNotIn("  b13999-vulkan", lines)

                    # Unique tag shorthand switches cleanly
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        self.assertEqual(setup.main(["--use", "b13023"]), 0)
                    self.assertEqual(os.readlink(os.path.join(base, "current")), "b13023-vulkan")
                    self.assertIn("Switched llama.cpp to b13023-vulkan", out.getvalue())

                    # Ambiguous tag prefix asks for explicit name
                    with self.assertRaises(SystemExit) as cm:
                        setup.main(["--use", "b13141"])
                    self.assertIn("several builds match b13141", str(cm.exception))

                    # Explicit full name resolves ambiguity
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        self.assertEqual(setup.main(["--use", "b13141-rocm"]), 0)
                    self.assertEqual(os.readlink(os.path.join(base, "current")), "b13141-rocm")

                    # Path traversal / unknown name / conflicting flags rejected
                    with self.assertRaises(SystemExit):
                        setup.main(["--use", "../evil"])
                    with self.assertRaises(SystemExit):
                        setup.main(["--use", "b99999-vulkan"])
                    with self.assertRaises(SystemExit):
                        setup.main(["--list", "--use", "b13023"])
                    with self.assertRaises(SystemExit):
                        setup.main(["--use", "b13023", "--backend", "vulkan"])
            finally:
                config.use(None)

    def test_smoke_check_failure_preserves_current_and_old_builds(self):
        with tempfile.TemporaryDirectory(prefix="lodger-setup-smoke-") as d:
            base = os.path.join(d, "llama.cpp")
            os.makedirs(base)
            # Existing healthy build pointed to by `current`
            old_dir = os.path.join(base, "b100-vulkan")
            os.makedirs(old_dir)
            for exe in setup.NEEDED:
                open(os.path.join(old_dir, exe), "w").close()
            with open(os.path.join(old_dir, setup.MARKER), "w") as f:
                f.write('{"assets": ["old.tar.gz"]}')
            os.symlink("b100-vulkan", os.path.join(base, "current"))

            # New broken build whose llama-server --version exits 127
            bad_tar = tar(d, "llama-b200-bin-ubuntu-vulkan-x64.tar.gz", {
                "llama-server": b"#!/bin/sh\necho 'libfoo.so: cannot open' >&2\nexit 127\n",
                "llama-fit-params": b"#!/bin/sh\nexit 0\n",
                "llama-cli": b"#!/bin/sh\nexit 0\n",
            })
            rel = {"tag_name": "b200", "draft": False, "assets": [bad_tar]}
            config.use(config.load(os.devnull))
            try:
                with mock.patch.object(config, "DATA", d), \
                        mock.patch("lodger.setup.get_json", return_value=[rel]), \
                        self.fetch([bad_tar]), \
                        mock.patch("lodger.doctor.missing_libs", return_value={"libfoo.so": ["llama-server"]}), \
                        contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as cm:
                        setup.main(["--backend", "vulkan", "--keep", "1"])
            finally:
                config.use(None)
            self.assertIn("smoke check failed", str(cm.exception))
            self.assertIn("libfoo.so", str(cm.exception))
            # `current` and old build remain intact, and failed new build is removed
            self.assertEqual(os.readlink(os.path.join(base, "current")), "b100-vulkan")
            self.assertTrue(os.path.isdir(old_dir))
            self.assertFalse(os.path.exists(os.path.join(base, "b200-vulkan")))

    def test_keep_prunes_per_backend_only(self):
        with tempfile.TemporaryDirectory(prefix="lodger-setup-keep-") as d:
            base = os.path.join(d, "llama.cpp")
            os.makedirs(base)
            # Two old rocm builds and two old vulkan builds
            for i, name in enumerate(("b100-rocm", "b101-rocm", "b100-vulkan", "b101-vulkan")):
                p = os.path.join(base, name)
                os.makedirs(p)
                os.utime(p, (1000 + i * 10, 1000 + i * 10))
            good_tar = tar(d, "llama-b102-bin-ubuntu-vulkan-x64.tar.gz", {
                "llama-server": b"#!/bin/sh\nexit 0\n",
                "llama-fit-params": b"#!/bin/sh\nexit 0\n",
                "llama-cli": b"#!/bin/sh\nexit 0\n",
            })
            rel = {"tag_name": "b102", "draft": False, "assets": [good_tar]}
            config.use(config.load(os.devnull))
            try:
                with mock.patch.object(config, "DATA", d), \
                        mock.patch("lodger.setup.get_json", return_value=[rel]), \
                        self.fetch([good_tar]), \
                        mock.patch("lodger.doctor.missing_libs", return_value={}), \
                        mock.patch("lodger.engine.vulkan_layer", return_value="/x.json"), \
                        mock.patch("shutil.which", return_value=None), \
                        contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(setup.main(["--backend", "vulkan", "--keep", "2"]), 0)
            finally:
                config.use(None)
            # Both rocm builds untouched; vulkan kept b102 + b101 and pruned b100-vulkan
            self.assertTrue(os.path.isdir(os.path.join(base, "b100-rocm")))
            self.assertTrue(os.path.isdir(os.path.join(base, "b101-rocm")))
            self.assertTrue(os.path.isdir(os.path.join(base, "b102-vulkan")))
            self.assertTrue(os.path.isdir(os.path.join(base, "b101-vulkan")))
            self.assertFalse(os.path.exists(os.path.join(base, "b100-vulkan")))

    def test_download_guards_size_http_errors_and_sha256_format(self):
        import http.client
        with tempfile.TemporaryDirectory() as tmp:
            body = b"hello world" * 100
            good_digest = "sha256:" + hashlib.sha256(body).hexdigest()
            base_asset = {
                "name": "a.tar.gz", "size": len(body),
                "browser_download_url": "https://example.invalid/a.tar.gz",
                "digest": good_digest,
            }
            # 1) Non-64-hex SHA-256 rejected
            with self.assertRaises(SystemExit) as cm:
                setup.download(dict(base_asset, digest="sha256:short"), tmp)
            self.assertIn("invalid SHA-256", str(cm.exception))
            # 2) Oversized stream rejected and partial file removed
            with mock.patch("urllib.request.urlopen", side_effect=lambda *a, **k: io.BytesIO(body + b"EXTRA")), \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    setup.download(base_asset, tmp)
            self.assertIn("bigger than expected", str(cm.exception))
            self.assertFalse(os.path.exists(os.path.join(tmp, "a.tar.gz")))
            # 3) Truncated stream rejected before hash mismatch and partial file removed
            with mock.patch("urllib.request.urlopen", side_effect=lambda *a, **k: io.BytesIO(body[:-5])), \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    setup.download(base_asset, tmp)
            self.assertIn("ended early", str(cm.exception))
            self.assertFalse(os.path.exists(os.path.join(tmp, "a.tar.gz")))
            # 4) http.client.IncompleteRead caught cleanly
            with mock.patch("urllib.request.urlopen", side_effect=http.client.IncompleteRead(b"part")), \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    setup.download(base_asset, tmp)
            self.assertIn("failed", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
