"""The planner, with no graphics card and no llama.cpp: model sizes and llama.cpp's estimates are made up."""
import os
import subprocess
import tempfile
import unittest
from unittest import mock

from lodger import config, engine, gpu, plan
from lodger.model import Model
from tests.support import machine
from tests.test_model import write_gguf

MiB, GiB = 1 << 20, 1 << 30
_REAL_PROBE = plan.probe


def fake_model(layers=40, dense=100 * MiB, experts=0, embd=500 * MiB, ctx_train=262144, other=0, output=None,
               kinds=None, quant=(), tied=False, kv=None):
    m = object.__new__(Model)
    m.path, m.files = "/models/fake.gguf", ["/models/fake.gguf"]
    m.layers = {i: {"dense": dense, "experts": experts} for i in range(layers)}
    m.token_embd, m.output, m.other = embd, embd if output is None else output, other
    m.n_layer = layers
    m.meta = {"name": "Fake", "arch": "fake", "ctx_train": ctx_train,
              "expert_count": 128 if experts else None, "expert_used": 8 if experts else None}
    if kinds:
        m.kinds = dict(enumerate(kinds))
    m.quant, m.tied, m.kv = list(quant), tied, kv or {}
    return m


def fake_probe(model, ctx, gpu=None, extra=(), dev=None):
    # context: 64 KiB per token plus 100 MiB; scratch 300 MiB
    return {"model": 0, "context": 100 * MiB + ctx * 64 * 1024, "compute": 300 * MiB}


def fake_build(*libs, flags=(b"--load-mode", b"--n-cpu-ffn")):
    """A llama.cpp folder with minimal ELF stubs and the given backend libraries."""
    d = tempfile.mkdtemp(prefix="lodger-build-")
    os.makedirs(os.path.join(d, "build", "bin"))
    stub = (b"\x7fELF\x02\x01\x01" + b"\x00" * 57 + b"\x00" + b"\x00".join(flags) + b"\x00") if flags else b""
    for n in ("llama-server", "llama-fit-params", "llama-cli"):
        with open(os.path.join(d, "build", "bin", n), "wb") as f:
            f.write(stub)
    for n in libs:
        open(os.path.join(d, "build", "bin", n), "w").close()
    return d


class PlanBase(unittest.TestCase):
    def setUp(self):
        self.runs = tempfile.mkdtemp(prefix="lodger-runs-")
        self.build = fake_build("libggml-hip.so")
        cfg = config.load("/nonexistent")
        cfg.update(runs_dir=self.runs, llama_cpp=self.build)
        config.use(cfg)
        self.mem = {"MemTotal": 32 * GiB, "MemAvailable": 20 * GiB}
        p = mock.patch("lodger.plan.probe", side_effect=fake_probe)
        p.start()
        self.addCleanup(p.stop)

    def tearDown(self):
        config.use(None)
        for d in (self.runs, self.build):
            subprocess.run(["rm", "-rf", d])

    def make(self, m, **kw):
        kw.setdefault("mem", self.mem)
        kw.setdefault("threads", 8)
        return plan.make(m, **kw)


class PlanTest(PlanBase):
    def test_small_model_goes_on_the_card_whole(self):
        with machine("desktop-amd"):
            p = self.make(fake_model(), vram_free=15 * GiB)
        self.assertIsNone(p["refuse"])
        self.assertEqual(p["ngl"], 41)                    # every layer + the output layer
        self.assertEqual(p["n_cpu_moe"], 0)
        self.assertTrue(p["output_on_gpu"])
        self.assertLessEqual(p["gpu_bytes"], 15 * GiB - p["keep"])

    def test_big_moe_keeps_some_experts_in_ram(self):
        m = fake_model(dense=60 * MiB, experts=400 * MiB)
        with machine("desktop-amd"):
            p = self.make(m, vram_free=12 * GiB)
        self.assertIsNone(p["refuse"])
        self.assertEqual(p["ngl"], 41)
        self.assertGreater(p["n_cpu_moe"], 0)
        self.assertLess(p["n_cpu_moe"], 40)
        self.assertLessEqual(p["gpu_bytes"], 12 * GiB - p["keep"])

    def test_no_card_runs_on_the_processor_and_says_why(self):
        p = self.make(fake_model(), card=None)
        self.assertEqual(p["ngl"], 0)
        self.assertTrue(any("no graphics card" in w for w in p["why"]), p["why"])

    def test_card_memory_unknown_means_processor(self):
        with machine("desktop-arc"):
            p = self.make(fake_model())
        self.assertEqual(p["ngl"], 0)
        self.assertTrue(any("Arc" in w for w in p["why"]), p["why"])

    def test_engine_that_cant_drive_the_card(self):
        with machine("laptop-nvidia", writable=True) as root:
            from tests.support import FakeNVML, write
            from lodger.gpu import nvidia
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
            nvidia._nvml = FakeNVML()
            config.get()["gpu_on_battery"] = True
            p = self.make(fake_model(), card=gpu.choose())
        self.assertEqual(p["ngl"], 0)
        self.assertTrue(any("can't drive a NVIDIA card" in w for w in p["why"]), p["why"])

    def test_no_card_work_on_battery(self):
        with machine("laptop-nvidia", writable=True) as root:
            from tests.support import FakeNVML, write
            from lodger.gpu import nvidia
            write(root, "/sys/bus/pci/devices/0000:01:00.0/power/runtime_status", "active\n")
            nvidia._nvml = FakeNVML()
            p = self.make(fake_model(), card=gpu.choose())
        self.assertEqual(p["ngl"], 0)
        self.assertTrue(any("on battery" in w for w in p["why"]), p["why"])

    def test_sleeping_card_is_left_asleep(self):
        with machine("desktop-amd", writable=True) as root:
            from tests.support import write
            write(root, "/sys/bus/pci/devices/0000:03:00.0/power/runtime_status", "suspended\n")
            sleeping = gpu.choose("0000:03:00.0")
            p = self.make(fake_model(), card=sleeping)
            self.assertEqual(p["ngl"], 0)
            self.assertTrue(any("asleep" in w for w in p["why"]), p["why"])
            config.get()["wake_gpu"] = True
            self.assertGreater(self.make(fake_model(), card=sleeping)["ngl"], 0)

    def test_built_in_graphics_share_ram(self):
        vk = fake_build("libggml-vulkan.so")
        self.addCleanup(subprocess.run, ["rm", "-rf", vk])
        config.get()["llama_cpp"] = vk
        with machine("laptop-apu"):
            mem = {"MemTotal": 28 * GiB, "MemAvailable": 18 * GiB}
            p = self.make(fake_model(), mem=mem)
        ram_keep = max(plan.RAM_KEEP_FREE_MIN, int(28 * GiB * plan.RAM_KEEP_FREE_FRAC))
        # min(RAM available - kept (13.8 GiB), GTT left (12 GiB))
        self.assertEqual(p["vram_free"], min(18 * GiB - ram_keep, 12 * GiB))
        self.assertTrue(p["shared_memory"])
        self.assertGreater(p["ngl"], 0)
        # what the graphics take is gone from RAM
        self.assertEqual(p["ram_budget"], 18 * GiB - ram_keep - p["gpu_bytes"])
        self.assertLessEqual(p["ram_cap"], p["ram_budget"])

    def test_reserve_follows_the_desktop(self):
        from lodger import reserve
        with machine("desktop-amd"):
            card = gpu.choose()
            base = self.make(fake_model(dense=250 * MiB), vram_free=15 * GiB)
            self.assertEqual(base["keep"], 2 * GiB)              # 1/8 of 16 GiB
            t0 = 1_000_000 * 60
            for i in range(120):                                  # two hours; every 30 min the desktop jumps 3 GiB
                reserve.note(card.pci, GiB + (3 * GiB if i % 30 == 5 else 0), now=t0 + i * 60)
            p = self.make(fake_model(dense=250 * MiB), vram_free=15 * GiB)
        reserve._notes.clear()
        self.assertEqual(p["keep"], 3 * GiB + reserve.HEADROOM)
        self.assertTrue(any("Desktop reserve" in w for w in p["why"]))
        self.assertLess(p["gpu_bytes"], base["gpu_bytes"])

    def test_refuses_without_enough_ram(self):
        p = self.make(fake_model(), card=None, ram_avail=3 * GiB)
        self.assertIsNotNone(p["refuse"])

    def test_llama_cpp_check_uses_the_chosen_device(self):
        seen = []

        def probe(model, ctx, gpu=None, extra=(), dev=None):
            seen.append((gpu, dev))
            return fake_probe(model, ctx)
        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=probe):
            p = self.make(fake_model(), vram_free=15 * GiB, device_check=True)
        self.assertIsNotNone(p.get("llama_gpu_est"))
        self.assertTrue(any(g and d is not None and d.pci == "0000:03:00.0" for g, d in seen))


class ProbeTest(unittest.TestCase):
    """--fit-print lines start with the device's name: whatever build, never a fixed 'ROCm0'."""

    def setUp(self):
        self.runs = tempfile.mkdtemp(prefix="lodger-runs-")

    def tearDown(self):
        config.use(None)
        subprocess.run(["rm", "-rf", self.runs])

    def run_probe(self, libs, gpu_place, out, code=0, err="", took=0):
        build = fake_build(*libs)
        self.addCleanup(subprocess.run, ["rm", "-rf", build])
        cfg = config.load("/nonexistent")
        cfg.update(runs_dir=self.runs, llama_cpp=build)
        config.use(cfg)
        m = fake_model()
        m.files = [os.path.join(build, "build", "bin", "llama-cli")]     # any file: only its size and time are read
        calls = []

        def run(cmd, env, props, timeout=300):
            calls.append((cmd, env, props))
            return subprocess.CompletedProcess(cmd, code, stdout=out, stderr=err)
        with machine("desktop-amd"), mock.patch("lodger.fence.run", side_effect=run), \
                mock.patch("lodger.plan.time.monotonic", side_effect=[0, took]):
            r = plan.probe(m, 4096, gpu_place, dev=gpu.choose() if gpu_place else None)
        return r, calls[0]

    def test_vulkan_build(self):
        r, (cmd, env, props) = self.run_probe(["libggml-vulkan.so"], (41, 0), "Vulkan0 1000 200 300 \nHost 10 0 5 \n")
        self.assertEqual(r["model"], 1000 * MiB)
        self.assertEqual(cmd[cmd.index("--device") + 1], "Vulkan0")
        self.assertEqual(env["GGML_VK_VISIBLE_DEVICES"], "0")
        self.assertEqual(env["DRI_PRIME"], "pci-0000_03_00_0")
        self.assertNotIn("PrivateDevices", props)

    def test_rocm_build(self):
        r, (cmd, env, props) = self.run_probe(["libggml-hip.so"], (41, 3), "ROCm0 900 100 200 \nHost 10 0 5 \n")
        self.assertEqual(r["compute"], 200 * MiB)
        self.assertEqual(env, {"HIP_VISIBLE_DEVICES": "0", "GGML_NO_BACKTRACE": "1"})
        self.assertEqual(cmd[cmd.index("-ncmoe") + 1], "3")

    def test_processor_only_hides_the_cards(self):
        r, (cmd, env, props) = self.run_probe(["libggml-vulkan.so"], None, "Host 10 20 30 \n")
        self.assertEqual(r["context"], 20 * MiB)
        self.assertEqual(props["PrivateDevices"], "yes")
        self.assertEqual(env, {"GGML_VK_VISIBLE_DEVICES": "", "GGML_NO_BACKTRACE": "1"})
        self.assertEqual(cmd[cmd.index("--device") + 1], "none")

    def test_output_with_more_columns_or_on_stderr_is_still_read(self):
        r, _ = self.run_probe([], None, "Host 10 20 30 40\n")
        self.assertEqual((r["model"], r["context"], r["compute"]), (10 * MiB, 20 * MiB, 30 * MiB))
        r, _ = self.run_probe([], None, "", err="llama_fit: ...\nHost 11 21 31\n")
        self.assertEqual(r["model"], 11 * MiB)

    def test_failures_say_what_happened_in_plain_words(self):
        # a SystemExit with why, never a ValueError from a line lodger didn't expect
        for out, code, err, took, want in (
                ("Host 10 20\n", 0, "", 0, "gave no estimate for Host"),
                ("Hostile 1 2 3\n", 0, "", 0, "gave no estimate"),
                ("Host ten 20 30\n", 0, "", 0, "gave no estimate"),
                ("", -11, "", 1, "crashed (SIGSEGV)"),
                ("", -9, "", plan.PROBE_TIMEOUT, f"didn't answer within {plan.PROBE_TIMEOUT} s"),
                ("", 1, "error: unknown argument: --spec-type", 0, "failed (exit 1)")):
            with self.assertRaises(SystemExit) as e:
                self.run_probe([], None, out, code, err, took)
            self.assertIn(want, str(e.exception), out)
            self.assertIn("llama-cli", str(e.exception))      # names the model file (here: any file)
        with self.assertRaises(SystemExit) as e:
            self.run_probe([], None, "", 1, "error: unknown argument: --spec-type", 0)
        self.assertIn("unknown argument", str(e.exception))
        self.assertEqual(os.listdir(os.path.join(self.runs, "probe-cache")), [])          # nothing cached


    def test_a_failure_shows_llama_cpps_own_error_not_a_backtrace(self):
        err = ("0.00.000.670 E ggml_cuda_init: failed to initialize ROCm: no ROCm-capable device is detected\n"
               "0.00.001.751 I llama_fit_params: printing estimated memory\n"
               "0.00.033.678 E gguf_init_from_reader: tensor 'output.weight' has invalid ggml type 142. should be in [0, 43)\n"
               "0.00.037.853 E llama_model_load_from_file_impl: failed to load model\n"
               "terminate called after throwing an instance of 'std::runtime_error'\n  what():  failed to load model\n"
               + "".join(f"#{i} 0x00007fb0958 in frame{i} () from /x/libllama-common.so.0\n" for i in range(60)))
        with self.assertRaises(SystemExit) as e:
            self.run_probe([], None, "", -6, err, 0)
        msg = str(e.exception)
        self.assertIn("invalid ggml type 142", msg)
        self.assertNotIn("frame59", msg)
        self.assertNotIn("ROCm", msg)                                   # the card is hidden from it on purpose
        _, (cmd, env, props) = self.run_probe([], None, "Host 1 2 3\n")
        self.assertEqual(env.get("GGML_NO_BACKTRACE"), "1")            # no debugger attached to a crash

    def test_a_file_this_build_cant_read_is_not_probed_again(self):
        # llama-fit-params aborts on it: each abort is a crash report and a desktop notice
        build = fake_build()
        self.addCleanup(subprocess.run, ["rm", "-rf", build])
        cfg = config.load("/nonexistent")
        cfg.update(runs_dir=self.runs, llama_cpp=build)
        config.use(cfg)
        m = fake_model()
        m.files = [os.path.join(build, "build", "bin", "llama-cli")]
        calls = []
        results = {"bad": (-6, "0.00.03 E gguf_init_from_reader: tensor 'output.weight' has invalid ggml type 142\n"),
                   "slow": (-9, "")}

        def probe(kind, ctx):
            def run(cmd, env, props, timeout=300):
                calls.append(kind)
                code, err = results[kind]
                return subprocess.CompletedProcess(cmd, code, stdout="", stderr=err)
            with machine("desktop-amd"), mock.patch("lodger.fence.run", side_effect=run), \
                    mock.patch("lodger.plan.time.monotonic", side_effect=[0, plan.PROBE_TIMEOUT if kind == "slow" else 0]):
                with self.assertRaises(SystemExit) as e:
                    plan.probe(m, ctx)
            return str(e.exception)

        self.assertIn("invalid ggml type", probe("bad", 4096))
        again = probe("bad", 8192)                                  # any context, any card: the file is the problem
        self.assertEqual(calls, ["bad"])
        self.assertIn("invalid ggml type", again)
        self.assertIn("remembered", again)
        os.utime(m.files[0], (1, 1))                               # the file changed: asked again
        probe("bad", 4096)
        self.assertEqual(calls, ["bad", "bad"])
        for f in os.listdir(plan.cache_dir()):
            os.remove(os.path.join(plan.cache_dir(), f))
        probe("slow", 4096)
        probe("slow", 4096)                                         # a timeout isn't the file's fault
        self.assertEqual(calls[2:], ["slow", "slow"])

class EngineTest(unittest.TestCase):
    def tearDown(self):
        config.use(None)

    def test_build_kinds(self):
        for libs, want in ((("libggml-hip.so",), {"rocm"}), (("libggml-cuda.so.0",), {"cuda"}),
                           (("libggml-vulkan.so",), {"vulkan"}), ((), set())):
            b = fake_build(*libs)
            try:
                self.assertEqual(engine.backends(os.path.join(b, "build", "bin")), want)
            finally:
                subprocess.run(["rm", "-rf", b])

    def test_nvidia_gets_cuda_by_pci_order(self):
        with machine("laptop-nvidia"):
            devs = gpu.devices()
            t = engine.for_device(devs[1], devs, have={"cuda", "vulkan"})
        self.assertEqual(t["name"], "CUDA0")
        self.assertEqual(t["env"], {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "0"})

    def test_vulkan_on_intel_keeps_the_sleeping_nvidia_driver_out(self):
        with machine("laptop-nvidia"):
            devs = gpu.devices()
            t = engine.for_device(devs[0], devs, have={"vulkan"})
        self.assertEqual(t["name"], "Vulkan0")
        self.assertEqual(t["env"]["VK_LOADER_DRIVERS_DISABLE"], "*nvidia*")
        self.assertEqual(t["env"]["MESA_VK_DEVICE_SELECT"], "8086:a7a0!")

    def test_wrong_card_in_the_log(self):
        with machine("desktop-amd"):
            d = gpu.choose()
            ok = "load: using device ROCm0 (AMD Radeon RX 7800 XT) (0000:03:00.0) - 16000 MiB free\n"
            bad = "load: using device Vulkan0 (AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO)) (0000:11:00.0) - 400 MiB free\n"
            self.assertIsNone(engine.check_log(ok, d))
            self.assertIsNone(engine.check_log("still loading", d))
            self.assertIn("0000:11:00.0", engine.check_log(bad, d))

    def test_missing_llama_cpp_says_what_to_do(self):
        cfg = config.load("/nonexistent")
        cfg["llama_cpp"] = "/nonexistent/llama.cpp"
        config.use(cfg)
        with self.assertRaises(SystemExit) as e:
            engine.tool("llama-server")
        self.assertIn("lodger setup", str(e.exception))


class ReserveTest(unittest.TestCase):
    def tearDown(self):
        config.use(None)

    def test_floor_by_card_size(self):
        from lodger import reserve
        config.use(config.load("/nonexistent"))
        self.assertEqual(reserve.floor(16 * GiB), 2 * GiB)
        self.assertEqual(reserve.floor(8 * GiB), GiB)
        self.assertEqual(reserve.floor(12 * GiB), 1536 * MiB)
        self.assertEqual(reserve.floor(4 * GiB), GiB)
        cfg = config.load("/nonexistent")
        cfg["desktop_reserve_mib"] = 3000
        config.use(cfg)
        self.assertEqual(reserve.floor(8 * GiB), 3000 * MiB)

    def test_rise_needs_an_hour(self):
        from lodger import reserve
        self.assertIsNone(reserve.rise({m: [0, 5 * GiB] for m in range(30)}))
        self.assertEqual(reserve.rise({m: [GiB, GiB] for m in range(90)}), 0)

    def test_kill_line_stays_under_the_reserve(self):
        from lodger import reserve
        self.assertEqual(reserve.kill_line(2 * GiB), 1536 * MiB)     # this PC: as before
        with mock.patch.dict(os.environ, {"LODGER_KILL_VRAM_FREE_MIB": "4096"}):
            self.assertEqual(reserve.kill_line(2 * GiB), 4 * GiB)    # tests may raise it

    def test_config_can_raise_the_floor_but_never_lower_it(self):
        from lodger import reserve
        for low in (-4096, 0, 512):
            cfg = config.load("/nonexistent")
            cfg["desktop_reserve_mib"] = low
            config.use(cfg)
            self.assertEqual(reserve.floor(16 * GiB), 2 * GiB, low)
        cfg["desktop_reserve_mib"] = "lots"
        with self.assertRaises(ValueError):
            reserve.floor(16 * GiB)

    def test_strange_notes_file_counts_as_no_notes(self):
        from lodger import reserve
        runs = tempfile.mkdtemp(prefix="lodger-runs-")
        self.addCleanup(subprocess.run, ["rm", "-rf", runs])
        cfg = config.load("/nonexistent")
        cfg["runs_dir"] = runs
        config.use(cfg)
        for i, text in enumerate(['[1, 2]', '{"5": 3}', '{"5": [1]}', '{"x": [1, 2]}', '{"5": ["a", "b"]}', 'not json']):
            pci = f"0000:0{i}:00.0"
            with open(reserve._path(pci), "w") as f:
                f.write(text)
            self.assertEqual(reserve._load(pci), {}, text)
            self.assertEqual(reserve.reserve(pci, 16 * GiB), (2 * GiB, None))
        reserve._notes.clear()

    def test_desktop_reserve_max_mib_caps_learned_reserve(self):
        import json
        from lodger import reserve
        runs = tempfile.mkdtemp(prefix="lodger-runs-")
        self.addCleanup(subprocess.run, ["rm", "-rf", runs])
        reserve._notes.clear()
        self.addCleanup(reserve._notes.clear)
        pci = "0000:03:00.0"
        notes = {str(m): [3 * GiB, 15 * GiB if m % 10 == 0 else 3 * GiB] for m in range(90)}
        with open(os.path.join(runs, f"desktop-{pci}.json"), "w") as f:
            json.dump(notes, f)

        for max_mib, want, want_warn in ((2048, 2 * GiB, False), (3072, 3072 * MiB, False), (512, 2 * GiB, False), (None, 8 * GiB, True)):
            cfg = config.load("/nonexistent")
            cfg["runs_dir"] = runs
            cfg["desktop_reserve_mib"] = 2048
            cfg["desktop_reserve_max_mib"] = max_mib
            config.use(cfg)
            keep, why = reserve.reserve(pci, 32 * GiB)
            self.assertEqual(keep, want, max_mib)
            self.assertEqual(why is None, want == 2 * GiB, max_mib)
            rep = reserve.report(pci, 32 * GiB)
            self.assertEqual(rep["warning"] is not None, want_warn, max_mib)


class LadderTest(unittest.TestCase):
    def test_the_usual_ladder_is_unchanged(self):
        self.assertEqual(plan.ladder(131072, 4096, 262144),
                         [131072, 98304, 65536, 49152, 32768, 24576, 16384, 8192, 4096])
        self.assertEqual(plan.ladder(16384, 16384, 262144), [16384])

    def test_non_power_of_two_targets_keep_power_of_two_steps(self):
        self.assertEqual(plan.ladder(98304, 4096, 262144),
                         [98304, 65536, 49152, 32768, 24576, 16384, 12288, 8192, 6144, 4096])
        self.assertEqual(plan.ladder(81920, 4096, 262144)[:4], [81920, 65536, 49152, 40960])

    def test_the_minimum_is_always_tried(self):
        self.assertEqual(plan.ladder(6000, 4096, None), [6000, 4096])
        self.assertEqual(plan.ladder(131072, 4096, 128000)[-1], 4096)

    def test_never_past_what_the_model_was_trained_for(self):
        self.assertEqual(plan.ladder(131072, 4096, 2048), [2048])
        self.assertEqual(plan.ladder(131072, 4096, 128000)[0], 128000)

    def test_zero_or_tiny_contexts_are_refused(self):
        for target, lo in ((0, 0), (8192, 0), (100, 100)):
            with self.assertRaises(ValueError):
                plan.ladder(target, lo, 262144)


class PlanSafetyTest(PlanBase):
    """Things that must make a plan bigger (or refuse), never smaller."""

    def test_no_layers_is_refused(self):
        p = self.make(fake_model(layers=0), vram_free=15 * GiB, card=None)
        self.assertIn("no layers", p["refuse"])

    def test_a_context_past_the_training_is_capped_and_says_so(self):
        p = self.make(fake_model(ctx_train=32768), card=None, target_ctx=65536)
        self.assertEqual(p["ctx"], 32768)
        self.assertTrue(any("trained for (asked for 65536)" in w for w in p["why"]), p["why"])
        p = self.make(fake_model(ctx_train=None), card=None, target_ctx=8192)
        self.assertTrue(any("doesn't say how long" in w for w in p["why"]), p["why"])

    def test_zero_min_ctx_is_refused_not_looped(self):
        with self.assertRaises(ValueError):
            self.make(fake_model(), card=None, min_ctx=0)

    def test_pieces_outside_the_layers_count_on_the_card(self):
        with machine("desktop-amd"):
            a = self.make(fake_model(), vram_free=15 * GiB, target_ctx=8192)
            b = self.make(fake_model(other=GiB), vram_free=15 * GiB, target_ctx=8192)
            c = self.make(fake_model(dense=60 * MiB, experts=400 * MiB, other=GiB), vram_free=12 * GiB)
        self.assertEqual(b["gpu_est"] - a["gpu_est"], GiB)
        self.assertGreater(c["n_cpu_moe"], 0)
        self.assertLessEqual(c["gpu_bytes"], 12 * GiB - c["keep"])

    def test_negative_leave_gpu_doesnt_add_room(self):
        with machine("desktop-amd"):
            a = self.make(fake_model(), vram_free=15 * GiB)
            b = self.make(fake_model(), vram_free=15 * GiB, leave_gpu=-8 * GiB)
        self.assertEqual(a["vram_budget"], b["vram_budget"])

    def test_context_that_doesnt_grow_is_never_planned_below_llamas_number(self):
        def probe(model, ctx, gpu=None, extra=(), dev=None):
            return {"model": 0, "context": (900 if ctx == 4096 else 500) * MiB, "compute": 0}
        with mock.patch("lodger.plan.probe", side_effect=probe):
            c = plan.Costs(fake_model(), 4096, 65536)
        self.assertGreaterEqual(c.context(65536), 900 * MiB)

    def test_one_length_still_tells_what_grows_from_what_is_fixed(self):
        # serve plans the card for exactly the context it chose: with one probe, all of the context looked
        # fixed, and a hybrid model's 32 checkpoints were planned as 32 copies of its whole cache
        asked = []

        def probe(model, ctx, gpu=None, extra=(), dev=None):
            asked.append(ctx)
            return fake_probe(model, ctx)
        with mock.patch("lodger.plan.probe", side_effect=probe):
            c = plan.Costs(fake_model(), 131072, 131072)
        self.assertEqual(c.per_tok, 64 * 1024)
        self.assertEqual(c.fixed(131072), 100 * MiB)
        self.assertEqual(c.context(131072), 100 * MiB + 131072 * 64 * 1024)
        self.assertEqual(sorted(set(asked)), [65536, 131072])
        with mock.patch("lodger.plan.probe", side_effect=probe):
            self.assertEqual(plan.Costs(fake_model(), 256, 256).per_tok, 64 * 1024)    # the shortest: one longer

    def projector(self, size):
        path = os.path.join(self.runs, "mmproj.gguf")
        with open(path, "wb") as f:
            f.truncate(size)
        return path

    def test_vision_projector_counts_on_the_card(self):
        seen = []

        def probe(model, ctx, gpu=None, extra=(), dev=None):
            seen.append(list(extra))
            return fake_probe(model, ctx)
        proj = self.projector(800 * MiB)
        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=probe):
            a = self.make(fake_model(), vram_free=15 * GiB, target_ctx=8192)
            b = self.make(fake_model(), vram_free=15 * GiB, target_ctx=8192, extra=["--mmproj", proj, "--flash-attn", "on"])
            c = self.make(fake_model(), vram_free=15 * GiB, target_ctx=8192, extra=["--mmproj", proj, "--no-mmproj-offload"])
        self.assertEqual(b["gpu_est"] - a["gpu_est"], 800 * MiB + plan.MMPROJ_SCRATCH)
        self.assertEqual(c["gpu_est"], a["gpu_est"])
        self.assertEqual(c["ram_anon_est"] - a["ram_anon_est"], 800 * MiB + plan.MMPROJ_SCRATCH)
        self.assertTrue(all("--mmproj" not in e and "--no-mmproj-offload" not in e for e in seen), seen)
        self.assertIn(["--flash-attn", "on"], seen)                  # the rest still reaches llama.cpp

    def test_vision_projector_counts_in_ram_on_the_processor(self):
        proj = self.projector(800 * MiB)
        a = self.make(fake_model(), card=None, target_ctx=8192)
        b = self.make(fake_model(), card=None, target_ctx=8192, extra=["--mmproj", proj])
        self.assertEqual(b["ram_anon_est"] - a["ram_anon_est"], 800 * MiB + plan.MMPROJ_SCRATCH)

    def test_weights_held_in_ram_must_fit(self):
        m = fake_model()
        a = self.make(m, card=None, target_ctx=8192)
        for extra in (["--no-mmap"], ["--mlock"], ["--load-mode", "mlock"], ["--load-mode", "none"]):
            b = self.make(m, card=None, target_ctx=8192, extra=extra)
            self.assertEqual(b["ram_anon_est"] - a["ram_anon_est"], m.total, extra)
            self.assertFalse(b["slow"])
        tight = self.make(m, card=None, target_ctx=8192, ram_avail=a["ram_anon_est"] + 6 * GiB, extra=["--no-mmap"])
        self.assertIsNotNone(tight["refuse"])
        self.assertIsNone(self.make(m, card=None, target_ctx=8192, ram_avail=a["ram_anon_est"] + 6 * GiB)["refuse"])
        o = plan.own_costs(["--load-mode", "mmap", "--no-mmap"])
        self.assertEqual((o["fit"], o["proj"], o["proj_card"], o["held"]), (["--load-mode", "mmap"], 0, True, True))
        self.assertFalse(plan.own_costs(["--load-mode", "mmap"])["held"])


class PlacementTest(PlanBase):
    """Where llama.cpp really puts things, and what really takes memory."""

    def test_part_of_the_layers_on_the_card_brings_the_output_layer(self):
        # llama.cpp's -ngl N puts the output layer on the card first, then the last N - 1 layers: a plan that
        # counted N layers and left the output in RAM put a whole output layer (here 1 GiB) on the card unplanned
        m = fake_model(layers=40, dense=300 * MiB, output=GiB)
        with machine("desktop-amd"):
            p = self.make(m, vram_free=8 * GiB, target_ctx=8192)
        self.assertIsNone(p["refuse"])
        self.assertLess(p["ngl_layers"], 40)
        self.assertTrue(p["output_on_gpu"])
        self.assertEqual(p["ngl"], p["ngl_layers"] + 1)
        on_card = range(40 - p["ngl_layers"], 40)
        ctx = fake_probe(m, p["ctx"])["context"] * p["ngl_layers"] / 40
        self.assertEqual(p["gpu_est"], int(m.dense(on_card) + m.output + ctx + 300 * MiB + p["overhead"]))
        self.assertLessEqual(p["gpu_bytes"], p["vram_budget"])
        # and the output layer isn't counted in RAM too
        self.assertEqual(p["ram_weights"], m.token_embd + m.dense(range(40 - p["ngl_layers"])))

    def test_context_of_hybrid_layers_goes_where_it_is_kept(self):
        # 3 recurrent layers to 1 attention layer: the context's growing part is all in the attention layers,
        # the fixed part (recurrent state) in the recurrent ones
        def probe(model, ctx, gpu=None, extra=(), dev=None):
            return {"model": 0, "context": 400 * MiB + ctx * 64 * 1024, "compute": 300 * MiB}
        m = fake_model(layers=40, dense=300 * MiB, kinds=["recr", "recr", "recr", "attn"] * 10)
        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=probe):
            c = plan.Costs(m, 4096, 16384)
            share = plan.layer_ctx(m, c, 16384)
            p = self.make(m, vram_free=8 * GiB, target_ctx=16384, min_ctx=16384)
        self.assertAlmostEqual(share[3], 16384 * 64 * 1024 / 10)
        self.assertAlmostEqual(share[0], 400 * MiB / 30)
        self.assertAlmostEqual(sum(share.values()), c.context(16384), delta=1)   # bytes; 3.11 sums floats less exactly
        self.assertEqual(p["ctx"], 16384)
        n = p["ngl_layers"]
        self.assertLess(n, 40)
        card = sum(share[i] for i in range(40 - n, 40))
        self.assertEqual(p["gpu_est"], int(m.dense(range(40 - n, 40)) + m.output + card + 300 * MiB + p["overhead"]))

    def test_sliding_windows_are_asked_at_their_bend(self):
        # sliding-window layers grow only up to window + ubatch: a straight line between 4096 and 131072 would
        # put 32768 words far below llama.cpp's own number
        def ctx_bytes(c):
            return c * 16 * 1024 + min(c, 8192 + 512) * 64 * 1024
        asked = []

        def probe(model, ctx, gpu=None, extra=(), dev=None):
            asked.append(ctx)
            return {"model": 0, "context": ctx_bytes(ctx), "compute": 300 * MiB}
        m = fake_model(kinds=["swa", "swa", "swa", "attn"] * 10, kv={"fake.attention.sliding_window": 8192})
        with mock.patch("lodger.plan.probe", side_effect=probe):
            bend = plan.window_bend(m, [])
            c = plan.Costs(m, 4096, 131072, [], [bend])
            self.assertEqual(plan.window_bend(m, ["--ubatch-size", "1024"]), 9216)
            self.assertIsNone(plan.window_bend(m, ["--swa-full"]))
        self.assertEqual(bend, 8704)
        self.assertEqual(sorted(asked), [4096, 8704, 131072])
        for ctx in (4096, 8192, 16384, 32768, 65536, 131072):
            self.assertGreaterEqual(c.context(ctx), ctx_bytes(ctx) - 1, ctx)
        self.assertEqual(c.per_tok, 16 * 1024)
        self.assertEqual(c.fixed(65536), 8704 * 64 * 1024)
        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=probe):
            p = self.make(m, card=None, target_ctx=32768)
        self.assertIn(8704, asked[3:])

    def test_weights_repacked_for_the_processor_are_its_own_memory(self):
        # on x86 with AVX2, llama.cpp copies Q4_0 weights the processor runs into its own memory (a faster layout):
        # they can't be dropped like file pages (seen: LFM2.5 2.6B, 1.3 GiB of 1.7 GiB in RssAnon)
        quant = [("dense", i, 2, 4096, 100 * MiB) for i in range(40)] + [("output", -1, 2, 4096, 500 * MiB)]
        m = fake_model(quant=quant)
        with mock.patch("lodger.plan.cpu_repacks", return_value={}):
            a = self.make(m, card=None, target_ctx=8192)
        with mock.patch("lodger.plan.cpu_repacks", return_value={2: 8}):
            b = self.make(m, card=None, target_ctx=8192)
            c = self.make(m, card=None, target_ctx=8192, extra=["--no-repack"])
            with machine("desktop-amd"):
                d = self.make(m, vram_free=6 * GiB, target_ctx=8192)
                e = self.make(m, vram_free=6 * GiB, target_ctx=8192, extra=["--no-host"])
        self.assertEqual(b["ram_copied"], 40 * 100 * MiB + 500 * MiB)
        self.assertEqual(b["ram_anon_est"] - a["ram_anon_est"], b["ram_copied"])
        self.assertEqual(c["ram_anon_est"], a["ram_anon_est"])
        # with a card, the layers left in RAM go to its host buffer, which mmap swaps for the file's own pages
        # (llama-model.cpp make_cpu_buft_list): nothing is repacked, unless --no-host leaves the host buffer out
        self.assertLess(d["ngl_layers"], 40)
        self.assertEqual(d["ram_copied"], 0)
        self.assertEqual(e["ram_copied"], (40 - e["ngl_layers"]) * 100 * MiB)     # only what stays on the processor
        self.assertTrue(any("repack" in w for w in b["why"]), b["why"])
        with mock.patch("lodger.plan.cpu_repacks", return_value={2: 8}):
            rescued = self.make(m, card=None, target_ctx=8192, ram_avail=a["ram_anon_est"] + 6 * GiB)
            tight = self.make(m, card=None, target_ctx=8192, ram_avail=a["ram_anon_est"] + 6 * GiB, extra=["--repack"])
        self.assertIsNone(rescued["refuse"])
        self.assertTrue(rescued.get("no_repack"))
        self.assertEqual(rescued["ram_copied"], 0)
        self.assertEqual(rescued["ctx"], 8192)
        self.assertIn("no-repack = true leaves out the 4.4 GiB", tight["refuse"] or "")

    def test_cpu_features_decide_what_is_repacked(self):
        cases = {"flags\t\t: fpu sse2 avx avx2 fma\n": {2: 8, 12: 8, 20: 8, 39: 8},
                 "flags\t\t: fpu avx2 avx512f\n": {2: 8, 12: 8, 20: 8, 39: 8, 10: 8},
                 "flags\t\t: fpu sse2 avx\n": {},
                 "Features\t: fp asimd asimddp\n": {2: 4, 8: 4, 41: 4, 20: 4, 39: 4, 12: 8, 13: 8, 14: 8},
                 "": {}}
        for text, want in cases.items():
            with mock.patch("lodger.host.read", return_value=text):
                self.assertEqual(plan.cpu_repacks(), want, text)

    def test_tied_output_on_the_processor_is_read_once(self):
        m = fake_model(tied=True, output=500 * MiB)
        with mock.patch("lodger.plan.cpu_repacks", return_value={}):
            p = self.make(m, card=None, target_ctx=8192)
        self.assertEqual(p["ram_copied"], 0)
        self.assertEqual(p["ram_weights"], m.token_embd + m.dense() + m.output)
        self.assertTrue(any("Weights kept in RAM: 4.4 GiB" in w for w in p["why"]), p["why"])   # 40 x 100 + 500 MiB

    def test_context_checkpoints_are_counted_in_ram(self):
        # llama-server keeps up to 32 copies of a hybrid model's recurrent state (or sliding windows) per slot
        def probe(model, ctx, gpu=None, extra=(), dev=None):
            return {"model": 0, "context": 150 * MiB + ctx * 64 * 1024, "compute": 300 * MiB}
        hybrid = fake_model(kinds=["recr", "recr", "recr", "attn"] * 10)
        with mock.patch("lodger.plan.probe", side_effect=probe):
            a = self.make(fake_model(), card=None, target_ctx=8192)
            b = self.make(hybrid, card=None, target_ctx=8192)
            c = self.make(hybrid, card=None, target_ctx=8192, extra=["--ctx-checkpoints", "4"])
        self.assertEqual(b["ram_anon_est"] - a["ram_anon_est"], 32 * 150 * MiB)
        self.assertEqual(c["ram_anon_est"] - a["ram_anon_est"], 4 * 150 * MiB)
        self.assertEqual(a["checkpoint_bytes"], 0)
        self.assertEqual(b["checkpoint_bytes"], 32 * 150 * MiB)
        with mock.patch("lodger.plan.probe", side_effect=probe):
            tight = self.make(hybrid, card=None, target_ctx=8192, ram_avail=b["ram_anon_est"] + 2 * GiB)
            explicit = self.make(hybrid, card=None, target_ctx=8192, ram_avail=b["ram_anon_est"] + 2 * GiB,
                                 extra=["--ctx-checkpoints", "32"])
        self.assertIsNone(tight["refuse"])
        self.assertLess(tight["ctx_checkpoints"], 32)
        self.assertIn("a smaller ctx-checkpoints (now 32)", explicit["refuse"] or "")      # explicit setting respected


def projector_file(d, **vision):
    """A vision projector's header: Qwen3-VL's by default."""
    kv = {"general.architecture": "clip", "clip.has_vision_encoder": True}
    hp = {"embedding_length": 1152, "feed_forward_length": 4304, "attention.head_count": 16, "image_size": 768,
          "patch_size": 16, "spatial_merge_size": 2, **vision}
    kv.update({f"clip.vision.{k}": v for k, v in hp.items() if v is not None})
    return write_gguf(os.path.join(d, "mmproj.gguf"), kv, [("v.blk.0.attn_q.weight", 0, [1152, 1152], 1152 * 1152 * 4)])


def mtp_model(**kw):
    """A model whose last layer only multi-token prediction uses (like Qwen3.5's)."""
    m = fake_model(kinds=["attn"] * 39 + [None], **kw)
    m.mtp = {39: {"dense": 200 * MiB, "experts": kw.get("experts", 0)}}
    m.layers[39] = {"dense": 0, "experts": 0}
    return m


class GapTest(PlanBase):
    """What llama-fit-params doesn't size: multi-token prediction drafting, llama.cpp's expert cache, a vision
    projector's working memory."""

    def test_mtp_drafting_loads_its_layers_and_a_second_context(self):
        seen = []

        def probe(model, ctx, gpu=None, extra=(), dev=None):
            seen.append(list(extra))
            return fake_probe(model, ctx)
        m = mtp_model()
        with mock.patch("lodger.plan.probe", side_effect=probe):
            a = self.make(m, card=None, target_ctx=8192)
            b = self.make(m, card=None, target_ctx=8192, extra=["--spec-type", "draft-mtp"])
        draft = int(8192 * 64 * 1024 / 39)          # one more attention layer's cache, as long as the main one
        draft_comp = max(32 * MiB, int(300 * MiB * 1 / 40))
        self.assertEqual(b["ram_weights"] - a["ram_weights"], 200 * MiB)
        self.assertEqual(b["ram_anon_est"] - a["ram_anon_est"], draft + draft_comp)
        self.assertTrue(all("--spec-type" not in e for e in seen), seen)    # llama-fit-params doesn't take it
        self.assertTrue(any("draft-mtp" in w for w in b["why"]), b["why"])
        with machine("desktop-amd"):
            c = self.make(m, vram_free=15 * GiB, target_ctx=8192)
            d = self.make(m, vram_free=15 * GiB, target_ctx=8192, extra=["--spec-type", "ngram-mod,draft-mtp"])
        self.assertEqual(d["gpu_est"] - c["gpu_est"], 200 * MiB + draft + draft_comp)
        self.assertEqual(d["ngl"], 41)

    def test_mtp_drafting_without_mtp_layers_is_refused(self):
        p = self.make(fake_model(), card=None, target_ctx=8192, extra=["--spec-type", "draft-mtp"])
        self.assertIn("no MTP layers", p["refuse"] or "")
        self.assertIsNone(self.make(fake_model(), card=None, target_ctx=8192, extra=["--spec-type", "ngram-mod"])["refuse"])

    def test_mtp_draft_cache_sits_with_the_mtp_layer(self):
        m = mtp_model().with_mtp()
        costs = plan.Costs(m, 4096, 8192)
        costs.add_draft(m)
        share = plan.layer_ctx(m, costs, 8192)
        self.assertAlmostEqual(sum(share.values()), costs.context(8192), delta=2)
        self.assertAlmostEqual(share[39], 8192 * 64 * 1024 / 39, delta=2)
        self.assertEqual(costs.fixed(8192), 100 * MiB)                       # the draft cache grows with the context

    def test_expert_cache_is_counted_on_the_card_when_experts_stay_in_ram(self):
        m = fake_model(dense=60 * MiB, experts=400 * MiB)
        with machine("desktop-amd"):
            a = self.make(m, vram_free=12 * GiB, target_ctx=8192, extra=["--moe-cache-mib", "0"])
            b = self.make(m, vram_free=12 * GiB, target_ctx=8192, extra=["--moe-cache-mib", "1024"])
            whole = self.make(fake_model(dense=60 * MiB, experts=10 * MiB), vram_free=12 * GiB, target_ctx=8192)
            whole_c = self.make(fake_model(dense=60 * MiB, experts=10 * MiB), vram_free=12 * GiB, target_ctx=8192,
                                extra=["--moe-cache-mib", "1024"])
        self.assertIsNone(b["refuse"])
        self.assertGreater(b["n_cpu_moe"], a["n_cpu_moe"])                   # room for the cache, fewer experts
        self.assertLessEqual(b["gpu_bytes"], b["vram_budget"])
        self.assertTrue(any("Expert cache" in w for w in b["why"]), b["why"])
        self.assertEqual(whole_c["gpu_est"], whole["gpu_est"])              # every expert on the card: no cache made
        # with no cache asked for, the plan says how much room one could have
        self.assertGreaterEqual(a["moe_cache_room_mib"], 0)
        self.assertLess(a["moe_cache_room_mib"] * MiB, 400 * MiB * 1.2)
        self.assertNotIn("moe_cache_room_mib", b)
        self.assertNotIn("moe_cache_mib", a)                                 # 0 in models.toml: no cache of lodger's
        self.assertNotIn("moe_cache_mib", b)                                 # set in models.toml: passed on as it is

    def test_lodger_makes_an_expert_cache_when_experts_stay_in_ram(self):
        m = fake_model(dense=60 * MiB, experts=400 * MiB)
        with machine("desktop-amd"):
            off = self.make(m, vram_free=12 * GiB, target_ctx=8192, extra=["--moe-cache-mib", "0"])
            auto = self.make(m, vram_free=12 * GiB, target_ctx=8192)
            small = self.make(m, vram_free=8 * GiB, target_ctx=8192)
            small_off = self.make(m, vram_free=8 * GiB, target_ctx=8192, extra=["--moe-cache-mib", "0"])
            whole = self.make(fake_model(dense=60 * MiB, experts=10 * MiB), vram_free=12 * GiB, target_ctx=8192)
            cpu = self.make(m, vram_free=12 * GiB, target_ctx=8192, cpu_only=True)
        # in place of some experts on the card, never at the cost of context or whole layers
        self.assertEqual(auto["moe_cache_mib"], plan.AUTO_MOE_CACHE // MiB)
        self.assertEqual((auto["ctx"], auto["ngl"]), (off["ctx"], off["ngl"]))
        self.assertGreater(auto["n_cpu_moe"], off["n_cpu_moe"])
        self.assertLessEqual(auto["gpu_bytes"], auto["vram_budget"])
        self.assertTrue(any("chosen by lodger" in w for w in auto["why"]), auto["why"])
        # a smaller card: half the experts' room there (3 of 40 layers' 400 MiB)
        self.assertEqual(small_off["n_cpu_moe"], 37)
        self.assertEqual(small["moe_cache_mib"], 600)
        for p in (whole, cpu):                                              # nothing in RAM, or no card
            self.assertNotIn("moe_cache_mib", p)
            self.assertIsNone(p["refuse"])
        self.assertEqual(plan.auto_moe_cache(m, {"n_cpu_moe": 40}), 0)     # no experts on the card: no room
        self.assertEqual(plan.auto_moe_cache(m, {"n_cpu_moe": 39}), 200 * MiB)
        many = fake_model(dense=60 * MiB, experts=400 * MiB)
        many.meta["expert_used"] = 100                                     # half a layer is less than llama.cpp takes
        self.assertEqual(plan.auto_moe_cache(many, {"n_cpu_moe": 39}), 0)

    def test_the_cache_lodger_chose_goes_on_the_command_line(self):
        dev = mock.Mock()
        with mock.patch.object(engine, "for_device", return_value={"name": "ROCm0", "env": {}}):
            self.assertEqual(engine.device_args(41, dev, 30, 2048)[0],
                             ["--device", "ROCm0", "-ngl", "41", "-ncmoe", "30", "--moe-cache-mib", "2048"])
            self.assertEqual(engine.device_args(41, dev, 0, 2048)[0], ["--device", "ROCm0", "-ngl", "41"])
        self.assertEqual(engine.device_args(0, None, 0, 2048)[0], ["--device", "none", "-ngl", "0"])

    def test_expert_cache_that_cant_work_is_refused(self):
        moe = fake_model(dense=60 * MiB, experts=400 * MiB)
        p = self.make(moe, card=None, target_ctx=8192, extra=["--moe-cache-mib", "1024"])
        self.assertIn("MoE cache requires a GPU backend", p["refuse"] or "")
        p = self.make(fake_model(), card=None, target_ctx=8192, extra=["--moe-cache-mib", "1024"])
        self.assertIn("mixture-of-experts", p["refuse"] or "")
        # one word uses 8 of 128 experts: llama.cpp needs 9 slots of 400/128 MiB
        self.assertEqual(plan.min_moe_cache(moe), -(-400 * MiB // 128) * 9)
        with machine("desktop-amd"):
            p = self.make(moe, vram_free=12 * GiB, target_ctx=8192, extra=["--moe-cache-mib", "16"])
        self.assertIn("too small", p["refuse"] or "")
        self.assertEqual(plan.own_costs(["--moe-cache-mib", "16"])["fit"], [])

    def test_vision_projector_working_memory_from_its_header(self):
        d = tempfile.mkdtemp(prefix="lodger-proj-")
        self.addCleanup(subprocess.run, ["rm", "-rf", d])
        per_patch = (3 * 1152 + 4304) * 4
        # measured on the processor with Qwen3-VL's projector: 120.06 MiB at 4096 patches, 248.10 MiB at 8464
        self.assertAlmostEqual(4096 * per_patch / MiB, 120.06, delta=120.06 * 0.02)
        self.assertAlmostEqual(8464 * per_patch / MiB, 248.10, delta=248.10 * 0.02)
        p = projector_file(d)
        self.assertEqual(plan.projector_work(p), int(1.5 * 4096 * 4 * per_patch))     # pictures up to 4096 words
        self.assertEqual(plan.projector_work(p, tokens=1024), max(256 * MiB, int(1.5 * 1024 * 4 * per_patch)))
        self.assertEqual(plan.projector_work(p, tokens=1024, flash_attn=False),
                         int(1.5 * (4096 * per_patch + 16 * 4096 * 4096 * 4)))
        p = projector_file(d, image_max_pixels=2048 * 2048)
        self.assertEqual(plan.projector_work(p), int(1.5 * 16384 * per_patch))
        p = projector_file(d, spatial_merge_size=None, image_size=896, patch_size=14)      # every picture at 896 x 896
        self.assertEqual(plan.projector_work(p), 256 * MiB)
        p = projector_file(d, patch_size=None)
        self.assertEqual(plan.projector_work(p), plan.MMPROJ_SCRATCH)        # the file doesn't say enough
        o = plan.own_costs(["--mmproj", projector_file(d), "--image-max-tokens", "2048", "--flash-attn", "off"])
        self.assertEqual(o["fit"], ["--flash-attn", "off"])
        self.assertEqual(o["proj_work"], int(1.5 * (8192 * per_patch + 16 * 8192 * 8192 * 4)))
        a = self.make(fake_model(), card=None, target_ctx=8192)
        b = self.make(fake_model(), card=None, target_ctx=8192, extra=["--mmproj", projector_file(d)])
        self.assertEqual(b["ram_anon_est"] - a["ram_anon_est"], os.path.getsize(projector_file(d)) + plan.projector_work(projector_file(d)))


class LlamaCppDetailTest(PlanBase):
    """Memory llama.cpp takes in ways its own estimate doesn't show (each checked in its source)."""

    def test_any_sliding_window_makes_checkpoints(self):
        # llama-server checkpoints any model with n_swa > 0, whichever layers slide (server-context.cpp)
        m = fake_model(kinds=["attn"] * 40, kv={"fake.attention.sliding_window": 128})
        with mock.patch("lodger.plan.cpu_repacks", return_value={}):
            p = self.make(m, card=None, target_ctx=8192)
        self.assertGreater(p["checkpoint_bytes"], 0)

    def test_a_window_longer_than_the_context_is_copied_whole(self):
        # the probes are all shorter than the window: growth they see is partly the windows', which a checkpoint
        # copies too
        m = fake_model(kinds=["swa", "swa", "swa", "attn"] * 10, kv={"fake.attention.sliding_window": 1 << 20})
        with mock.patch("lodger.plan.cpu_repacks", return_value={}):
            p = self.make(m, card=None, target_ctx=8192, extra=["--ctx-checkpoints", "1"])
        self.assertEqual(p["checkpoint_bytes"], 100 * MiB + int(8192 * 64 * 1024 * 0.75))

    def test_a_card_plan_doesnt_repack(self):
        # an ordinary Q4_K MoE: experts in RAM are the file's pages with a card, so a 16 GB PC can run it
        quant = [("experts", i, 12, 768, 300 * MiB) for i in range(40)]
        m = fake_model(dense=60 * MiB, experts=300 * MiB, quant=quant)
        mem = {"MemTotal": 16 * GiB, "MemAvailable": 10 * GiB}
        with machine("desktop-amd"), mock.patch("lodger.plan.cpu_repacks", return_value={12: 8}):
            b = self.make(m, vram_free=10 * GiB, target_ctx=8192, mem=mem)
        self.assertIsNone(b["refuse"], b["refuse"])
        self.assertEqual(b["ram_copied"], 0)

    def test_mtp_on_a_hybrid_model_keeps_copies_of_its_state(self):
        # common.cpp: n_rs_seq = the draft length (3) for draft-mtp; the recurrent cache gets 1 + n_rs_seq rows
        def probe(model, ctx, gpu=None, extra=(), dev=None):
            return {"model": 0, "context": 150 * MiB + ctx * 64 * 1024, "compute": 300 * MiB}
        m = fake_model(kinds=["recr", "recr", "recr", "attn"] * 9 + ["recr", "recr", "recr", None])
        m.mtp = {39: {"dense": 200 * MiB, "experts": 0}}
        m.layers[39] = {"dense": 0, "experts": 0}
        base = ["--ctx-checkpoints", "0"]
        with mock.patch("lodger.plan.probe", side_effect=probe), mock.patch("lodger.plan.cpu_repacks", return_value={}):
            a = self.make(m, card=None, target_ctx=8192, extra=base)
            b = self.make(m, card=None, target_ctx=8192, extra=base + ["--spec-type", "draft-mtp"])
            c = self.make(m, card=None, target_ctx=8192, extra=base + ["--spec-type", "draft-mtp", "--spec-draft-n-max", "6"])
        draft = int(8192 * 64 * 1024 / 9)
        draft_comp = max(32 * MiB, int(300 * MiB * 1 / 40))
        self.assertEqual(b["ram_anon_est"] - a["ram_anon_est"], draft + 3 * 150 * MiB + draft_comp)
        self.assertEqual(c["ram_anon_est"] - b["ram_anon_est"], 3 * 150 * MiB)

    def test_mtp_on_a_sliding_window_model_keeps_one_more_checkpoint(self):
        m = mtp_model(kv={"fake.attention.sliding_window": 128})
        with mock.patch("lodger.plan.cpu_repacks", return_value={}):
            a = self.make(m, card=None, target_ctx=8192, extra=["--ctx-checkpoints", "2"])
            b = self.make(m, card=None, target_ctx=8192, extra=["--ctx-checkpoints", "2", "--spec-type", "draft-mtp"])
        self.assertGreater(a["checkpoint_bytes"], 0)
        self.assertEqual(b["checkpoint_bytes"] * 2, a["checkpoint_bytes"] * 3)

    def test_llamas_card_estimate_doesnt_drop_what_it_isnt_told(self):
        # llama-fit-params isn't told --spec-type: when its card estimate is higher than lodger's, the MTP layer,
        # its cache and scratch still count on top
        def probe(model, ctx, gpu=None, extra=(), dev=None):
            if gpu is None:
                return fake_probe(model, ctx)
            return {"model": 4500 * MiB, "context": 100 * MiB + ctx * 64 * 1024, "compute": 900 * MiB}
        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=probe), \
                mock.patch("lodger.plan.cpu_repacks", return_value={}):
            a = self.make(mtp_model(), vram_free=15 * GiB, target_ctx=8192, device_check=True)
            b = self.make(mtp_model(), vram_free=15 * GiB, target_ctx=8192, extra=["--spec-type", "draft-mtp"],
                          device_check=True)
        self.assertEqual((a["ngl"], b["ngl"]), (41, 41))
        self.assertEqual(a["llama_gpu_est"], b["llama_gpu_est"])
        draft_comp = max(32 * MiB, int(900 * MiB * 1 / 40))
        self.assertEqual(b["gpu_est"] - a["gpu_est"], 200 * MiB + int(8192 * 64 * 1024 / 39) + draft_comp)

    def test_projectors_with_their_own_picture_limit(self):
        d = tempfile.mkdtemp(prefix="lodger-proj-")
        self.addCleanup(subprocess.run, ["rm", "-rf", d])
        per_patch = (3 * 1152 + 4304) * 4
        kv = {"general.architecture": "clip", "clip.has_vision_encoder": True, "clip.projector_type": "youtuvl"}
        kv.update({f"clip.vision.{k}": v for k, v in {"embedding_length": 1152, "feed_forward_length": 4304,
                   "attention.head_count": 16, "image_size": 768, "patch_size": 16, "spatial_merge_size": 2}.items()})
        p = write_gguf(os.path.join(d, "youtu.gguf"), kv, [("v.blk.0.attn_q.weight", 0, [4, 4], 64)])
        self.assertEqual(plan.projector_work(p), int(1.5 * 62500 * 4 * per_patch))     # 8000 x 8000 pictures
        kv["clip.projector_type"] = "deepseek4v"
        del kv["clip.vision.spatial_merge_size"]
        kv["clip.vision.projector.scale_factor"] = 2
        p = write_gguf(os.path.join(d, "ds4.gguf"), kv, [("v.blk.0.attn_q.weight", 0, [4, 4], 64)])
        self.assertEqual(plan.projector_work(p), 256 * MiB)                            # 384 words: small
        self.assertEqual(plan.projector_work(p, tokens=4096), int(1.5 * 4096 * 4 * per_patch))
        kv["clip.projector_type"] = "qwen3vl_merger"
        kv["clip.vision.spatial_merge_size"] = 2
        del kv["clip.vision.projector.scale_factor"]
        p = write_gguf(os.path.join(d, "qwen3vl.gguf"), kv, [("v.blk.0.attn_q.weight", 0, [4, 4], 64)])
        self.assertEqual(plan.projector_work(p), int(1.5 * 2116 * 4 * per_patch))      # clip.cpp default 46*46
        self.assertEqual(plan.projector_work(p, tokens=4096), int(1.5 * 4096 * 4 * per_patch))
        del kv["clip.projector_type"]
        kv["clip.vision.projector_type"] = "inkling2v"
        p = write_gguf(os.path.join(d, "inkling2v.gguf"), kv, [("v.blk.0.attn_q.weight", 0, [4, 4], 64)])
        self.assertEqual(plan.projector_work(p), max(256 * MiB, int(1.5 * 1024 * 4 * per_patch)))  # clip.cpp 32*32


class ProbeCacheTest(unittest.TestCase):
    def setUp(self):
        self.runs = tempfile.mkdtemp(prefix="lodger-runs-")
        self.build = fake_build("libggml-hip.so", "libllama.so")
        self.addCleanup(subprocess.run, ["rm", "-rf", self.runs, self.build])
        cfg = config.load("/nonexistent")
        cfg.update(runs_dir=self.runs, llama_cpp=self.build)
        config.use(cfg)
        self.addCleanup(config.use, None)
        self.m = fake_model()
        self.m.files = []
        for i in (1, 2):
            p = os.path.join(self.runs, f"part{i}.gguf")
            open(p, "w").close()
            self.m.files.append(p)
        self.calls = []

    def run_probe(self):
        def run(cmd, env, props, timeout=300):
            self.calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="Host 10 20 30 \n", stderr="")
        with machine("desktop-amd"), mock.patch("lodger.fence.run", side_effect=run):
            return plan.probe(self.m, 4096)

    def cached(self):
        return [os.path.join(plan.cache_dir(), n) for n in os.listdir(plan.cache_dir())]

    def test_damaged_cache_file_is_a_miss(self):
        self.assertEqual(self.run_probe()["context"], 20 * MiB)
        (cf,) = self.cached()
        for bad in ('{"model": 1', '[1, 2]', '{"model": 1, "context": 2}', '{"model": "1", "context": 2, "compute": 3}'):
            with open(cf, "w") as f:
                f.write(bad)
            self.assertEqual(self.run_probe(), {"model": 10 * MiB, "context": 20 * MiB, "compute": 30 * MiB}, bad)
        self.assertEqual(len(self.calls), 5)
        self.assertEqual(self.cached(), [cf])                       # rewritten in place, no temp files left
        self.run_probe()
        self.assertEqual(len(self.calls), 5)                        # a good file is used

    def test_any_part_or_library_changing_asks_again(self):
        self.run_probe()
        self.run_probe()
        self.assertEqual(len(self.calls), 1)
        os.utime(self.m.files[1], (1, 1))
        self.run_probe()
        self.assertEqual(len(self.calls), 2)
        os.utime(os.path.join(self.build, "build", "bin", "libllama.so"), (1, 1))
        self.run_probe()
        self.assertEqual(len(self.calls), 3)

    def test_probe_cache_key_pci_env_ttl_and_lib64(self):
        import concurrent.futures
        b = tempfile.mkdtemp(prefix="lodger-lib64-")
        self.addCleanup(subprocess.run, ["rm", "-rf", b])
        os.makedirs(os.path.join(b, "bin"))
        os.makedirs(os.path.join(b, "lib64"))
        for n in ("llama-server", "llama-fit-params", "llama-cli"):
            open(os.path.join(b, "bin", n), "w").close()
        lib64_so = os.path.join(b, "lib64", "libllama.so")
        open(lib64_so, "w").close()
        open(os.path.join(b, "lib64", "libggml-vulkan.so"), "w").close()
        self.assertIn(lib64_so, plan.build_libs(os.path.join(b, "bin", "llama-fit-params")))

        config.get()["llama_cpp"] = b
        mf = fake_model()
        mf.files = [os.path.join(b, "bin", "llama-cli")]
        calls = []

        def run_ok(cmd, env, props, timeout=300):
            calls.append(env)
            return subprocess.CompletedProcess(cmd, 0, stdout="Vulkan0 100 20 30\nHost 10 20 30\n", stderr="")

        with machine("desktop-amd"), mock.patch("lodger.fence.run", side_effect=run_ok):
            devs = gpu.devices()
            plan.probe(mf, 4096, (41, 0), dev=devs[0])
            plan.probe(mf, 4096, (41, 0), dev=devs[0])
            self.assertEqual(len(calls), 1)
            plan.probe(mf, 4096, (41, 0), dev=devs[1])   # different dev.pci misses cache
            self.assertEqual(len(calls), 2)
            with mock.patch.dict(os.environ, {"RADV_PERFTEST": "aco"}):
                plan.probe(mf, 4096, (41, 0), dev=devs[0])
            self.assertEqual(len(calls), 3)

        # Stale cache entry is pruned by TTL
        stale = os.path.join(plan.cache_dir(), "stale.json")
        with open(stale, "w") as f:
            f.write('{"model": 1, "context": 1, "compute": 1}')
        old = 1_000_000.0
        os.utime(stale, (old, old))
        self.assertIsNone(plan.read_cached(stale))
        self.assertFalse(os.path.exists(stale))

        # Thread-safe concurrent probe writes
        with machine("desktop-amd"), mock.patch("lodger.fence.run", side_effect=run_ok):
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda c: plan.probe(mf, c), [4096, 8192, 16384, 32768]))


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.runs = tempfile.mkdtemp(prefix="lodger-runs-")
        self.addCleanup(subprocess.run, ["rm", "-rf", self.runs])
        cfg = config.load("/nonexistent")
        cfg["runs_dir"] = self.runs
        config.use(cfg)
        self.addCleanup(config.use, None)

    def write(self, *lines):
        with open(os.path.join(self.runs, "calibration.jsonl"), "w") as f:
            f.write("\n".join(lines) + "\n")

    def test_bad_lines_are_skipped_one_by_one(self):
        good = '{"llama_gpu_est": %d, "gpu_real": %d}' % (10 * GiB, 10 * GiB + 900 * MiB)
        self.write("{not json", "[1, 2]", '"text"', '{"llama_gpu_est": "big", "gpu_real": 5}',
                   '{"llama_gpu_est": true, "gpu_real": 5}', '{"llama_gpu_est": null, "gpu_real": 5}', good)
        over, src = plan.learned_overhead()
        self.assertEqual(over, 900 * MiB + 128 * MiB)              # the good run still counts
        self.assertIn("1 recent", src)

    def test_runs_on_another_card_or_backend_dont_count(self):
        self.write('{"llama_gpu_est": %d, "gpu_real": %d, "pci": "0000:03:00.0", "backend": "rocm"}' % (GiB, GiB + 300 * MiB),
                   '{"llama_gpu_est": %d, "gpu_real": %d, "pci": "0000:09:00.0", "backend": "rocm"}' % (GiB, GiB + 1200 * MiB),
                   '{"llama_gpu_est": %d, "gpu_real": %d, "pci": "0000:03:00.0", "backend": "vulkan"}' % (GiB, GiB + 1100 * MiB),
                   '{"llama_gpu_est": %d, "gpu_real": %d, "pci": "0000:03:00.0"}' % (GiB, GiB + 800 * MiB),
                   '{"llama_gpu_est": %d, "gpu_real": %d, "backend": "rocm"}' % (GiB, GiB + 800 * MiB),
                   '{"llama_gpu_est": %d, "gpu_real": %d}' % (GiB, GiB + 800 * MiB))
        self.assertEqual(plan.learned_overhead("0000:03:00.0", "rocm")[0], 300 * MiB + 128 * MiB)
        self.assertEqual(plan.learned_overhead()[0], 1200 * MiB + 128 * MiB)

    def test_beside_llama_is_subtracted_and_clamped_and_backend_defaults(self):
        self.assertEqual(plan.learned_overhead("0000:03:00.0", "vulkan")[0], 256 * MiB)
        self.assertEqual(plan.learned_overhead("0000:03:00.0", "rocm")[0], 512 * MiB)
        self.assertEqual(plan.learned_overhead("0000:03:00.0", "cuda")[0], 512 * MiB)
        self.assertEqual(plan.learned_overhead()[0], 512 * MiB)
        # beside_llama (mmproj + moe_cache + mtp) is subtracted so it isn't double-counted as overhead
        self.write(
            '{"llama_gpu_est": %d, "gpu_real": %d, "beside_llama": %d, "pci": "0000:03:00.0", "backend": "vulkan"}'
            % (GiB, GiB + 1500 * MiB, 1300 * MiB)
        )
        self.assertEqual(plan.learned_overhead("0000:03:00.0", "vulkan")[0], 200 * MiB + 128 * MiB)
        # negative delta after subtracting beside_llama clamps at OVERHEAD_FLOOR (256 MiB)
        self.write(
            '{"llama_gpu_est": %d, "gpu_real": %d, "beside_llama": %d, "pci": "0000:03:00.0", "backend": "vulkan"}'
            % (GiB, GiB + 1000 * MiB, 1400 * MiB)
        )
        self.assertEqual(plan.learned_overhead("0000:03:00.0", "vulkan")[0], 256 * MiB)
        # NaN / bool / negative beside_llama is ignored (treated as 0)
        self.write(
            '{"llama_gpu_est": %d, "gpu_real": %d, "beside_llama": -100, "pci": "0000:03:00.0", "backend": "vulkan"}'
            % (GiB, GiB + 300 * MiB)
        )
        self.assertEqual(plan.learned_overhead("0000:03:00.0", "vulkan")[0], 300 * MiB + 128 * MiB)


class Bucket1PlannerFixesTest(PlanBase):
    def test_plan_records_beside_llama_excluding_learned_overhead(self):
        proj = os.path.join(self.runs, "mmproj.gguf")
        with open(proj, "wb") as f:
            f.truncate(800 * MiB)
        m = mtp_model()
        with machine("desktop-amd"):
            p = self.make(m, vram_free=15 * GiB, target_ctx=8192,
                          extra=["--mmproj", proj, "--spec-type", "draft-mtp"])
            base = self.make(m, vram_free=15 * GiB, target_ctx=8192,
                             extra=["--spec-type", "draft-mtp"])
            cpu = self.make(m, vram_free=15 * GiB, target_ctx=8192, cpu_only=True)
        draft = int(8192 * 64 * 1024 / 39)
        draft_comp = max(32 * MiB, int(300 * MiB * 1 / 40))
        # beside_llama includes mmproj (weights + scratch) + MTP; proj_work_est tracks scratch separately
        expected = 800 * MiB + plan.MMPROJ_SCRATCH + 200 * MiB + draft + draft_comp
        self.assertEqual(p["beside_llama"], expected)
        self.assertEqual(p["proj_work_est"], plan.MMPROJ_SCRATCH)
        # gpu_est still reserves proj_work safely for VRAM budgeting (Promise #1)
        self.assertEqual(p["gpu_est"] - base["gpu_est"], 800 * MiB + plan.MMPROJ_SCRATCH)
        self.assertEqual(cpu["beside_llama"], 0)
        self.assertEqual(cpu["proj_work_est"], 0)

    def test_static_weights_and_beside_are_not_padded_by_est_margin(self):
        # 40 * 100 + 500 + 512 (overhead) = 5012 MiB exact; context(8192) + compute = 912 MiB uncertain
        # padded = 5012 + (912 * 1.1 + 256) = 6271 MiB, whereas with_margin(5924) = 6772 MiB
        m = fake_model()
        with machine("desktop-amd"):
            # keep = 2 GiB, so vram_free = 8500 MiB -> vram_budget = 6452 MiB
            p = self.make(m, vram_free=8500 * MiB, target_ctx=8192)
        self.assertIsNone(p["refuse"])
        self.assertEqual(p["ngl"], 41)
        self.assertLessEqual(p["gpu_bytes"], p["vram_budget"])

    def test_device_check_uses_tighter_margin_and_keeps_third_shrink(self):
        # First 3 probes force small shrinks; 4th probe (3rd shrunk plan) fits!
        m = fake_model(layers=40, dense=290 * MiB, output=500 * MiB)
        calls = []

        def probe(model, ctx, gpu=None, extra=(), dev=None):
            if gpu is None:
                return fake_probe(model, ctx)
            calls.append(gpu)
            if len(calls) <= 2:
                return {"model": 12200 * MiB, "context": 600 * MiB, "compute": 300 * MiB}
            if len(calls) == 3:
                return {"model": 11800 * MiB, "context": 600 * MiB, "compute": 300 * MiB}
            # 3rd shrunk plan fits under vram_budget (13 GiB) with CHECK_MARGIN (5% + 128 MiB)
            return {"model": 10 * GiB, "context": 600 * MiB, "compute": 300 * MiB}

        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=probe):
            p = self.make(m, vram_free=15 * GiB, target_ctx=8192, device_check=True,
                          extra=["--flash-attn", "off"])
        self.assertEqual(len(calls), 4)
        self.assertGreater(p["ngl"], 0)
        self.assertIsNotNone(p.get("llama_gpu_est"))
        self.assertLessEqual(p["gpu_bytes"], p["vram_budget"])
        # Verify tighter CHECK_MARGIN: exact = 10 GiB + 512 MiB, uncertain = 900 MiB
        want_bytes = 10 * GiB + 512 * MiB + int(900 * MiB * (1 + plan.CHECK_MARGIN) + plan.CHECK_MARGIN_FIXED)
        self.assertEqual(p["gpu_bytes"], want_bytes)

        # If even the 4th probe fails, fall back to CPU and clear llama_gpu_est / beside_llama
        calls.clear()
        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=lambda *a, **kw: (
            fake_probe(*a[:2]) if kw.get("gpu") is None and (len(a) < 3 or a[2] is None)
            else {"model": 12200 * MiB, "context": 600 * MiB, "compute": 300 * MiB}
        )):
            cpu = self.make(m, vram_free=15 * GiB, target_ctx=8192, device_check=True)
        self.assertEqual(cpu["ngl"], 0)
        self.assertEqual(cpu["beside_llama"], 0)
        self.assertNotIn("llama_gpu_est", cpu)

    def test_cache_ram_mib_uses_free_ram_up_to_8_gib(self):
        m = fake_model(layers=40, dense=100 * MiB, output=500 * MiB)
        # Abundant RAM: cache_ram_mib caps at 8192 MiB and is included in ram_cap
        with machine("desktop-amd"):
            big = self.make(m, vram_free=15 * GiB, target_ctx=8192,
                            mem={"MemTotal": 64 * GiB, "MemAvailable": 50 * GiB})
        self.assertEqual(big["cache_ram_mib"], 8192)
        self.assertEqual(big["ram_cap"], big["ram_anon_est"] + big["ram_weights"] + big["cache_ram_mib"] * MiB)
        # CPU-only with partial RAM: cache_ram_mib is strictly between 0 and 8192
        with mock.patch("lodger.plan.cpu_repacks", return_value={}):
            mid = self.make(m, card=None, target_ctx=8192,
                            mem={"MemTotal": 32 * GiB, "MemAvailable": 14 * GiB})
            tight = self.make(m, card=None, target_ctx=8192,
                              mem={"MemTotal": 32 * GiB, "MemAvailable": 7 * GiB})
        self.assertTrue(0 < mid["cache_ram_mib"] < 8192)
        self.assertLessEqual(mid["ram_cap"], mid["ram_budget"])
        self.assertTrue(tight["slow"])
        self.assertEqual(tight["cache_ram_mib"], 0)
        self.assertEqual(tight["ram_cap"], tight["ram_budget"])

    def test_cpu_only_ctx_selection_includes_margin(self):
        # Context 8192: exact=512 MiB, uncertain=612+300=912 MiB -> need=1424 MiB, need_bytes=1771 MiB
        # Context 4096: exact=512 MiB, uncertain=356+300=656 MiB -> need_bytes=1489 MiB
        # Set ram_budget = 1600 MiB (mem_avail = 4 GiB + 1600 MiB, MemTotal = 16 GiB -> ram_keep = 4 GiB)
        m = fake_model()
        with mock.patch("lodger.plan.cpu_repacks", return_value={}):
            p = self.make(m, card=None, target_ctx=8192,
                          mem={"MemTotal": 16 * GiB, "MemAvailable": 4 * GiB + 1600 * MiB})
        self.assertIsNone(p["refuse"])
        self.assertEqual(p["ctx"], 4096)

    def test_spec_type_draft_mtp_with_spaces_is_detected(self):
        self.assertTrue(plan.own_costs(["--spec-type", "ngram-mod, draft-mtp"])["mtp"])

    def test_built_in_graphics_stay_on_battery(self):
        vk = fake_build("libggml-vulkan.so")
        self.addCleanup(subprocess.run, ["rm", "-rf", vk])
        config.get()["llama_cpp"] = vk
        config.get()["gpu_on_battery"] = False
        with machine("laptop-apu"), mock.patch("lodger.gpu.power_source", return_value=("battery", "BAT0")):
            p = self.make(fake_model(), mem={"MemTotal": 28 * GiB, "MemAvailable": 18 * GiB})
        self.assertGreater(p["ngl"], 0)
        self.assertTrue(p["shared_memory"])


class M3PlannerTest(PlanBase):
    def test_auto_cap_ctx_checkpoints_gpu_and_cpu_only(self):
        def probe(model, ctx, gpu=None, extra=(), dev=None):
            return {"model": 0, "context": 300 * MiB + ctx * 1024, "compute": 64 * MiB}

        hybrid = fake_model(layers=4, dense=50 * MiB, embd=100 * MiB, kinds=["recr", "recr", "recr", "attn"])
        with mock.patch("lodger.plan.probe", side_effect=probe), \
                mock.patch("lodger.plan.cpu_repacks", return_value={}):
            # CPU-only: ram_keep=4GiB, avail=6GiB -> ram_budget=2GiB -> auto-caps below 32
            cpu = self.make(hybrid, card=None, target_ctx=4096,
                            mem={"MemTotal": 16 * GiB, "MemAvailable": 6 * GiB})
            self.assertIsNone(cpu["refuse"])
            self.assertGreater(cpu["ctx_checkpoints"], 0)
            self.assertLess(cpu["ctx_checkpoints"], 32)
            # Even 0 checkpoints doesn't fit when RAM is < PROC_OVERHEAD + context + compute
            refused = self.make(hybrid, card=None, target_ctx=4096,
                                mem={"MemTotal": 16 * GiB, "MemAvailable": 4 * GiB + 600 * MiB})
            self.assertIsNotNone(refused["refuse"])
            # GPU path with tight RAM also auto-caps checkpoints
            with machine("desktop-amd"):
                on_gpu = self.make(hybrid, vram_free=10 * GiB, target_ctx=4096,
                                   mem={"MemTotal": 16 * GiB, "MemAvailable": 5 * GiB})
            self.assertIsNone(on_gpu["refuse"])
            self.assertGreater(on_gpu["ngl"], 0)
            self.assertLess(on_gpu["ctx_checkpoints"], 32)

    def test_q8_0_kv_fallback_behavior(self):
        def probe(model, ctx, gpu=None, extra=(), dev=None):
            if "--cache-type-k" in extra and "q8_0" in extra:
                return {"model": 0, "context": 200 * MiB + ctx * 32 * 1024, "compute": 128 * MiB}
            return {"model": 0, "context": 100 * MiB + ctx * 256 * 1024, "compute": 128 * MiB}

        m = fake_model(layers=8, dense=200 * MiB, output=200 * MiB)
        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=probe):
            # flash-attn=on and unset (auto) trigger q8_0 fallback when f16 overflows VRAM
            on = self.make(m, vram_free=7 * GiB, target_ctx=16384, min_ctx=16384,
                           extra=["--flash-attn", "on"])
            unset = self.make(m, vram_free=7 * GiB, target_ctx=16384, min_ctx=16384)
            # explicit flash-attn=off (-fa off) and explicit cache-type-k do NOT fallback
            off = self.make(m, vram_free=7 * GiB, target_ctx=16384, min_ctx=16384,
                            extra=["--flash-attn", "off"])
            short_off = self.make(m, vram_free=7 * GiB, target_ctx=16384, min_ctx=16384,
                                  extra=["-fa", "off"])
            explicit = self.make(m, vram_free=7 * GiB, target_ctx=16384, min_ctx=16384,
                                 extra=["--flash-attn", "on", "--cache-type-k", "f16"])
        self.assertEqual(on["ngl_layers"], 8)
        self.assertEqual(on["cache_type_k"], "q8_0")
        self.assertEqual(on["cache_type_v"], "q8_0")
        self.assertEqual(unset["ngl_layers"], 8)
        self.assertEqual(unset["cache_type_k"], "q8_0")
        self.assertEqual(unset["cache_type_v"], "q8_0")
        self.assertEqual(off["cache_type_k"], "f16")
        self.assertEqual(off["cache_type_v"], "f16")
        self.assertEqual(short_off["cache_type_k"], "f16")
        self.assertEqual(explicit["cache_type_k"], "f16")
        self.assertEqual(explicit["cache_type_v"], "f16")

        # Post-device_check fallback when f16 probe fails on card
        def dc_probe(model, ctx, gpu=None, extra=(), dev=None):
            if gpu is None:
                if "--cache-type-k" in extra and "q8_0" in extra:
                    return {"model": 0, "context": 100 * MiB + ctx * 32 * 1024, "compute": 128 * MiB}
                return {"model": 0, "context": 100 * MiB + ctx * 64 * 1024, "compute": 128 * MiB}
            if "--cache-type-k" in extra and "q8_0" in extra:
                return {"model": 2000 * MiB, "context": 300 * MiB, "compute": 128 * MiB}
            return {"model": 3500 * MiB, "context": 3000 * MiB, "compute": 200 * MiB}

        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=dc_probe):
            dc = self.make(m, vram_free=6 * GiB, target_ctx=8192, min_ctx=8192,
                           extra=["--flash-attn", "on"], device_check=True)
        self.assertEqual(dc["ngl_layers"], 8)
        self.assertEqual(dc.get("cache_type_k"), "q8_0")

    def test_n_cpu_ffn_placement_repack_and_device_check(self):
        m = fake_model(layers=8, dense=300 * MiB, output=200 * MiB)
        for i in range(8):
            m.layers[i]["ffn"] = 200 * MiB
            m.quant.append(("ffn", i, 2, 4096, 200 * MiB))
            m.quant.append(("dense", i, 2, 4096, 100 * MiB))
        seen = []

        def dc_probe(model, ctx, gpu=None, extra=(), dev=None):
            if gpu is not None:
                seen.append(gpu)
            return {"model": 1500 * MiB if gpu else 0, "context": 100 * MiB + ctx * 64 * 1024, "compute": 200 * MiB}

        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=dc_probe), \
                mock.patch("lodger.plan.cpu_repacks", return_value={2: 8}):
            # budget = 5 GiB - 2 GiB = 3 GiB = 3072 MiB; whole model > 3072 MiB, attention-only + some FFN fits!
            p = self.make(m, vram_free=5 * GiB, target_ctx=4096, device_check=True, extra=["--no-host"])
            # When even attention alone doesn't fit, falls back to partial -ngl (n_cpu_ffn=0)
            partial = self.make(m, vram_free=3500 * MiB, target_ctx=4096)
        self.assertEqual(p["ngl_layers"], 8)
        self.assertEqual(p["ngl"], 9)
        self.assertGreater(p["n_cpu_ffn"], 0)
        self.assertLess(p["n_cpu_ffn"], 8)
        self.assertEqual(p["ram_weights"], m.token_embd + p["n_cpu_ffn"] * 200 * MiB)
        self.assertEqual(p["ram_copied"], p["n_cpu_ffn"] * 200 * MiB)
        self.assertTrue(any(len(g) == 3 and g[2] == p["n_cpu_ffn"] for g in seen))
        self.assertEqual(partial["n_cpu_ffn"], 0)
        self.assertLess(partial["ngl_layers"], 8)

    def test_auto_moe_cache_leftover_and_device_check_reeval(self):
        m = fake_model(layers=8, dense=50 * MiB, experts=1024 * MiB, output=100 * MiB)
        # n_cpu_moe == 8 (all experts in RAM), leftover room = 600 MiB >= min_moe_cache (~24 MiB)
        self.assertEqual(plan.auto_moe_cache(m, {"n_cpu_moe": 8}, room=600 * MiB), 600 * MiB)
        with machine("desktop-amd"):
            p_all = self.make(m, vram_free=4300 * MiB, target_ctx=4096)
        self.assertEqual(p_all["n_cpu_moe"], 8)
        self.assertGreater(p_all.get("moe_cache_mib", 0), 0)

        # device_check overflows only because of auto_moe_cache -> trims/drops cache without losing layers
        m2 = fake_model(layers=8, dense=100 * MiB, experts=400 * MiB, output=200 * MiB)

        def probe_dc(model, ctx, gpu=None, extra=(), dev=None):
            if gpu is None:
                return fake_probe(model, ctx)
            return {"model": 3300 * MiB, "context": 300 * MiB, "compute": 200 * MiB}

        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=probe_dc):
            # vram_budget = 4608 MiB; probe(3300 + 300 + 200 + 512 overhead + margin) ~ 4464 MiB <= 4608 without cache!
            p_dc = self.make(m2, vram_free=4608 * MiB + 2 * GiB, target_ctx=4096, device_check=True)
        self.assertEqual(p_dc["ngl_layers"], 8)
        self.assertEqual(p_dc["ctx"], 4096)
        self.assertLessEqual(p_dc["gpu_bytes"], p_dc["vram_budget"])

    def test_gemma4_looped_and_external_draft_lora_planning(self):
        # Looped model weights looped layers by loop.count in layer_ctx
        looped = fake_model(layers=6, dense=100 * MiB, kinds=["attn"] * 6,
                            kv={"fake.loop.start": 1, "fake.loop.end": 4, "fake.loop.count": 3})
        looped.meta["arch"] = "fake"
        costs = plan.Costs(looped, 4096, 8192)
        share = plan.layer_ctx(looped, costs, 8192)
        self.assertAlmostEqual(share[1], 3 * share[0], delta=2)
        self.assertAlmostEqual(sum(share.values()), costs.context(8192), delta=2)

        # Gemma4 shared KV layers get 0 KV share; per_layer_embd stays in RAM
        g4 = fake_model(layers=4, dense=100 * MiB, kinds=["swa", "attn", None, None],
                        kv={"fake.attention.sliding_window": 1 << 20, "fake.attention.key_length": 512,
                            "fake.attention.value_length": 512, "fake.attention.key_length_swa": 256,
                            "fake.attention.value_length_swa": 256})
        g4.per_layer_embd = 4 * GiB
        with machine("desktop-amd"):
            pg4 = self.make(g4, vram_free=5 * GiB, target_ctx=4096)
        self.assertEqual(pg4["ngl_layers"], 4)
        self.assertEqual(pg4["ram_weights"], g4.token_embd + 4 * GiB)
        share_g4 = plan.layer_ctx(g4, plan.Costs(g4, 4096, 8192), 8192)
        self.assertEqual(share_g4[2], 0.0)
        self.assertEqual(share_g4[3], 0.0)

        # External draft + LoRA sizing (draft falls back to CPU draft_ngl=0 when VRAM tight)
        lora = os.path.join(self.runs, "adapter.gguf")
        with open(lora, "wb") as f:
            f.truncate(128 * MiB)
        draft_path = write_gguf(os.path.join(self.runs, "draft.gguf"),
                                {"general.architecture": "llama", "general.name": "Draft",
                                 "llama.block_count": 2, "llama.context_length": 8192},
                                [("token_embd.weight", 2, [256, 256], 256 * 256 // 32 * 18),
                                 ("blk.0.attn_q.weight", 2, [256, 256], 500 * MiB),
                                 ("blk.1.attn_q.weight", 2, [256, 256], 500 * MiB),
                                 ("output.weight", 2, [256, 256], 100 * MiB)])
        main_m = fake_model(layers=4, dense=400 * MiB, output=200 * MiB)
        with machine("desktop-amd"):
            p_fit = self.make(main_m, vram_free=8 * GiB, target_ctx=4096,
                              extra=["--model-draft", draft_path, "--lora-scaled", f"{lora}:0.5"])
            p_cpu_draft = self.make(main_m, vram_free=5500 * MiB, target_ctx=4096,
                                    extra=["--model-draft", draft_path])
        self.assertGreater(p_fit["beside_llama"], 1100 * MiB + 128 * MiB)
        self.assertNotIn("draft_ngl", p_fit)
        self.assertEqual(p_cpu_draft["ngl_layers"], 4)
        self.assertEqual(p_cpu_draft.get("draft_ngl"), 0)

    def test_parallel_costs_init(self):
        asked = []
        m = fake_model(kinds=["swa", "swa", "swa", "attn"] * 10, kv={"fake.attention.sliding_window": 8192})

        def p_fn(model, ctx, gpu=None, extra=(), dev=None):
            asked.append(ctx)
            return fake_probe(model, ctx)

        with mock.patch("lodger.plan.probe", side_effect=p_fn):
            plan.Costs(m, 4096, 131072, [], [8704])
        self.assertEqual(sorted(asked), [4096, 8704, 131072])

    def test_draft_cpu_fallback_after_device_check_shrink_and_ram_guard(self):
        draft_path = write_gguf(os.path.join(self.runs, "draft_dc.gguf"),
                                {"general.architecture": "llama", "general.name": "Draft",
                                 "llama.block_count": 2, "llama.context_length": 8192},
                                [("token_embd.weight", 2, [256, 256], 256 * 256 // 32 * 18),
                                 ("blk.0.attn_q.weight", 2, [256, 256], 800 * MiB),
                                 ("blk.1.attn_q.weight", 2, [256, 256], 800 * MiB),
                                 ("output.weight", 2, [256, 256], 200 * MiB)])
        # Main model est ~ 8100 MiB (16*450 + 500 + overhead); with draft (~1900 MiB) fits 11.5 GiB initially.
        # device_check reports higher VRAM for main (~9200 MiB) so main+draft overflows 11.5 GiB and drops layers,
        # while moving draft to CPU (draft_ngl=0) fits all 16 main layers on GPU and passes device_check.
        m_main = fake_model(layers=16, dense=450 * MiB, embd=100 * MiB, output=500 * MiB)

        def dc_probe(model, ctx, gpu=None, extra=(), dev=None):
            if gpu is None:
                return {"model": 0, "context": 300 * MiB, "compute": 150 * MiB}
            return {"model": (8400 if gpu[0] >= 17 else 7500) * MiB, "context": 350 * MiB, "compute": 150 * MiB}

        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=dc_probe):
            p = self.make(m_main, vram_free=11500 * MiB + 2 * GiB, target_ctx=4096,
                          device_check=True, extra=["--model-draft", draft_path])
            # Explicit --spec-draft-ngl all is respected and not overridden to 0
            p_exp = self.make(m_main, vram_free=11500 * MiB + 2 * GiB, target_ctx=4096,
                              device_check=True, extra=["--model-draft", draft_path, "--spec-draft-ngl", "all"])
        self.assertIsNone(p["refuse"])
        self.assertEqual(p["ngl_layers"], 16)
        self.assertEqual(p.get("draft_ngl"), 0)
        self.assertTrue(any("Draft model placed on the processor (spec-draft-ngl 0)" in w for w in p["why"]))
        self.assertLess(p_exp["ngl_layers"], 16)
        self.assertNotIn("draft_ngl", p_exp)

        # If moving draft to CPU would fail RAM, keep the valid GPU-draft partial placement
        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=dc_probe):
            p_ram = self.make(m_main, vram_free=11500 * MiB + 2 * GiB, target_ctx=4096,
                              device_check=True, extra=["--model-draft", draft_path, "--no-mmap"],
                              mem={"MemTotal": 16 * GiB, "MemAvailable": 5600 * MiB})
        self.assertIsNone(p_ram["refuse"])
        self.assertLess(p_ram["ngl_layers"], 16)
        self.assertNotIn("draft_ngl", p_ram)

    def test_apply_auto_cache_preserves_shrink_and_draft_why_notes(self):
        # 1) device_check shrink + apply_auto_cache keeps the shrink explanation in plan["why"]
        m_moe = fake_model(layers=8, dense=50 * MiB, experts=200 * MiB, output=100 * MiB)
        calls = []

        def probe_shrink(model, ctx, gpu=None, extra=(), dev=None):
            if gpu is None:
                return {"model": 0, "context": 200 * MiB, "compute": 100 * MiB}
            calls.append(gpu)
            if len(calls) == 1:
                return {"model": 1650 * MiB, "context": 200 * MiB, "compute": 100 * MiB}
            return {"model": 1200 * MiB, "context": 200 * MiB, "compute": 100 * MiB}

        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=probe_shrink):
            p = self.make(m_moe, vram_free=2400 * MiB + 2 * GiB, target_ctx=4096, device_check=True,
                          extra=["--flash-attn", "off"])
        self.assertGreater(p.get("moe_cache_mib", 0), 0)
        self.assertTrue(any("higher than ours; planned smaller." in w for w in p["why"]))

        # 2) draft_ngl=0 fallback + apply_auto_cache keeps the draft CPU placement explanation in plan["why"]
        draft_path = write_gguf(os.path.join(self.runs, "draft_moe.gguf"),
                                {"general.architecture": "llama", "general.name": "Draft",
                                 "llama.block_count": 2, "llama.context_length": 8192},
                                [("token_embd.weight", 2, [256, 256], 256 * 256 // 32 * 18),
                                 ("blk.0.attn_q.weight", 2, [256, 256], 800 * MiB),
                                 ("blk.1.attn_q.weight", 2, [256, 256], 800 * MiB),
                                 ("output.weight", 2, [256, 256], 200 * MiB)])
        with machine("desktop-amd"):
            pm = self.make(m_moe, vram_free=2200 * MiB + 2 * GiB, target_ctx=4096,
                           extra=["--model-draft", draft_path])
        self.assertEqual(pm["ngl_layers"], 8)
        self.assertEqual(pm.get("draft_ngl"), 0)
        self.assertGreater(pm.get("moe_cache_mib", 0), 0)
        self.assertTrue(any("Draft model placed on the processor (spec-draft-ngl 0)" in w for w in pm["why"]))

    def test_dflash_draft_uses_analytical_costs_without_probing_draft(self):
        swa_draft = write_gguf(
            os.path.join(self.runs, "dflash_swa.gguf"),
            {"general.architecture": "dflash", "general.name": "DFlash-SWA",
             "dflash.block_count": 5, "dflash.context_length": 1048576,
             "dflash.embedding_length": 6656, "dflash.attention.head_count": 32,
             "dflash.attention.head_count_kv": 8, "dflash.attention.key_length": 128,
             "dflash.attention.value_length": 128, "dflash.attention.sliding_window": 2048,
             "dflash.attention.sliding_window_pattern": [True, True, True, True, True]},
            [(f"blk.{i}.attn_q.weight", 2, [256, 256], 200 * MiB) for i in range(5)],
        )
        mixed_draft = write_gguf(
            os.path.join(self.runs, "dflash_mixed.gguf"),
            {"general.architecture": "dflash", "general.name": "DFlash-Mixed",
             "dflash.block_count": 2, "dflash.context_length": 1048576,
             "dflash.embedding_length": 1024, "dflash.attention.head_count": 8,
             "dflash.attention.head_count_kv": 2, "dflash.attention.key_length": 128,
             "dflash.attention.value_length": 128, "dflash.attention.sliding_window": 2048,
             "dflash.attention.sliding_window_pattern": [True, False]},
            [("blk.0.attn_q.weight", 2, [256, 256], 200 * MiB),
             ("blk.1.attn_q.weight", 2, [256, 256], 200 * MiB)],
        )
        m_main = fake_model(layers=8, dense=500 * MiB, output=200 * MiB)
        probed = []

        def fake_probe(model, ctx, gpu=None, extra=(), dev=None):
            probed.append(os.path.basename(model.path))
            return {"model": 4200 * MiB, "context": 300 * MiB, "compute": 200 * MiB}

        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=fake_probe):
            p_swa = self.make(m_main, vram_free=16 * GiB, target_ctx=131072,
                              extra=["--model-draft", swa_draft, "--spec-type", "draft-dflash2"])
            p_swa_hi = self.make(m_main, vram_free=16 * GiB, target_ctx=524288,
                                 extra=["--model-draft", swa_draft, "--spec-type", "draft-dflash2"])
            p_mix_lo = self.make(m_main, vram_free=16 * GiB, target_ctx=32768,
                                 extra=["--model-draft", mixed_draft, "--spec-type", "draft-dflash2"])
            p_mix_hi = self.make(m_main, vram_free=16 * GiB, target_ctx=131072,
                                 extra=["--model-draft", mixed_draft, "--spec-type", "draft-dflash2"])

        self.assertIsNone(p_swa["refuse"])
        self.assertNotIn("dflash_swa.gguf", probed)
        self.assertNotIn("dflash_mixed.gguf", probed)
        self.assertNotEqual(p_swa.get("draft_ngl"), 0)
        # SWA-only draft caps KV at window (identical beside_llama at 128K vs 512K)
        self.assertEqual(p_swa["beside_llama"], p_swa_hi["beside_llama"])
        # Draft weights (1000 MiB) + SWA KV + compute (max(256 MiB, 15%)) are counted on GPU
        self.assertGreater(p_swa["beside_llama"], 1000 * MiB + 256 * MiB)
        # Global-layer draft scales KV with context
        self.assertGreater(p_mix_hi["beside_llama"], p_mix_lo["beside_llama"])

    def test_n_cpu_ffn_ignores_empty_mtp_tail_layer(self):
        # Dense model with 4 trunk layers + empty MTP layer 4 (ffn == 0).
        # VRAM fits attention+output+context+compute (no trunk FFN), so Step 2b must fall through to Tier 3.
        m = fake_model(layers=5, dense=500 * MiB, output=200 * MiB)
        for i in range(4):
            m.layers[i]["ffn"] = 400 * MiB
        m.layers[4] = {"dense": 0, "experts": 0, "ffn": 0}
        with machine("desktop-amd"):
            # non_ffn_dense = 400 MiB, output = 200 MiB, overhead = 512 MiB, ctx(4096) + compute ~ 656 MiB
            # total with margin ~ 1958 MiB; 1 trunk FFN = 400 MiB -> ~2358 MiB. Give 2100 MiB budget.
            p = self.make(m, vram_free=2100 * MiB + 2 * GiB, target_ctx=4096)
        self.assertEqual(p["n_cpu_ffn"], 0)
        self.assertLess(p["ngl_layers"], 5)
        self.assertTrue(p["degraded"])

    def test_q8_0_kv_fallback_refuse_precedence_and_rescue(self):
        # 1) Working f16 CPU plan must NOT be replaced by a RAM-refused q8_0 GPU plan.
        m_swa = fake_model(layers=8, dense=450 * MiB, embd=100 * MiB, output=100 * MiB,
                           kinds=["swa"] * 6 + ["attn"] * 2)
        m_swa.meta["window"] = 1024
        mem16 = {"MemTotal": 16 * GiB, "MemAvailable": 14 * GiB}

        def probe_cpu_vs_refused_gpu(model, ctx, gpu=None, extra=(), dev=None):
            if "--cache-type-k" in extra and "q8_0" in extra:
                return {"model": 3700 * MiB, "context": 350 * MiB + (ctx // 1024) * 10 * MiB, "compute": 128 * MiB}
            return {"model": 3700 * MiB, "context": (ctx // 1024) * 1000 * MiB, "compute": 128 * MiB}

        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=probe_cpu_vs_refused_gpu):
            p_fa = self.make(m_swa, target_ctx=16384, min_ctx=4096, vram_free=4700 * MiB, keep=500 * MiB,
                             ram_avail=14 * GiB, mem=mem16,
                             extra=["--flash-attn", "on", "--ctx-checkpoints", "32"])
        self.assertIsNone(p_fa["refuse"])
        self.assertEqual(p_fa["ngl"], 0)
        self.assertEqual(p_fa["ctx"], 8192)
        self.assertEqual(p_fa["cache_type_k"], "f16")
        self.assertEqual(p_fa["cache_type_v"], "f16")

        # 2) When f16 is RAM-refused (e.g. checkpoints exceed RAM), q8_0 rescues it cleanly.
        def probe_rescue(model, ctx, gpu=None, extra=(), dev=None):
            if "--cache-type-k" in extra and "q8_0" in extra:
                return {"model": 0, "context": 120 * MiB + (ctx // 1024) * 128 * MiB, "compute": 128 * MiB}
            return {"model": 0, "context": 380 * MiB + (ctx // 1024) * 256 * MiB, "compute": 128 * MiB}

        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=probe_rescue):
            p_rescue = self.make(m_swa, target_ctx=8192, min_ctx=8192, vram_free=12 * GiB, keep=500 * MiB,
                                 ram_avail=14 * GiB, mem=mem16,
                                 extra=["--flash-attn", "on", "--ctx-checkpoints", "32"])
        self.assertIsNone(p_rescue["refuse"])
        self.assertEqual(p_rescue["ngl_layers"], 8)
        self.assertEqual(p_rescue.get("cache_type_k"), "q8_0")
        self.assertEqual(p_rescue.get("cache_type_v"), "q8_0")

    def test_q8_0_kv_fallback_outranks_slow_f16_when_gpu_disabled_false(self):
        m = fake_model(layers=32, dense=35 * MiB, embd=100 * MiB, output=100 * MiB)
        mem = {"MemTotal": 32 * GiB, "MemAvailable": 8800 * MiB}

        def probe(model, ctx, gpu=None, extra=(), dev=None):
            per_tok = 200 * 1024 if ("--cache-type-k" in extra and "q8_0" in extra) else 400 * 1024
            return {"model": 0, "context": ctx * per_tok, "compute": 1200 * MiB}

        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=probe):
            p = self.make(m, target_ctx=None, min_ctx=2048, vram_free=512 * MiB, keep=0,
                          ram_avail=mem["MemAvailable"], mem=mem, extra=["--flash-attn", "on"])
        self.assertIsNone(p["refuse"])
        self.assertEqual(p["ngl"], 0)
        self.assertFalse(p["slow"])
        self.assertEqual(p.get("cache_type_k"), "q8_0")
        self.assertEqual(p.get("cache_type_v"), "q8_0")

    def test_auto_no_repack_fallback_and_q8_0_precedence(self):
        quant = [("dense", i, 2, 4096, 150 * MiB) for i in range(32)]
        m = fake_model(layers=32, dense=150 * MiB, embd=100 * MiB, output=100 * MiB, quant=quant)

        def probe(model, ctx, gpu=None, extra=(), dev=None):
            per_tok = 16 * 1024 if ("--cache-type-k" in extra and "q8_0" in extra) else 32 * 1024
            return {"model": 0, "context": ctx * per_tok, "compute": 512 * MiB}

        with mock.patch("lodger.plan.probe", side_effect=probe), \
                mock.patch("lodger.plan.cpu_repacks", return_value={2: 8}):
            # 1) Tight RAM where repack (4.8 GiB) collapses to 4K, while --no-repack rescues full 131K.
            ram_tight = {"MemTotal": 32 * GiB, "MemAvailable": 11 * GiB}
            p_rescued = self.make(m, card=None, target_ctx=131072, min_ctx=4096,
                                  ram_avail=ram_tight["MemAvailable"], mem=ram_tight)
            self.assertIsNone(p_rescued["refuse"])
            self.assertEqual(p_rescued["ctx"], 131072)
            self.assertTrue(p_rescued.get("no_repack"))
            self.assertEqual(p_rescued["ram_copied"], 0)
            self.assertTrue(any("--no-repack" in w for w in p_rescued["why"]), p_rescued["why"])

            # 2) Explicit --repack respects user override and does not turn off repacking.
            p_forced = self.make(m, card=None, target_ctx=131072, min_ctx=4096,
                                 ram_avail=ram_tight["MemAvailable"], mem=ram_tight, extra=["--repack"])
            self.assertIsNone(p_forced["refuse"])
            self.assertFalse(p_forced.get("no_repack"))
            self.assertGreater(p_forced["ram_copied"], 0)
            self.assertLess(p_forced["ctx"], 131072)

            # 3) Plenty of RAM keeps repack ON at full context.
            ram_plenty = {"MemTotal": 32 * GiB, "MemAvailable": 16 * GiB}
            p_plenty = self.make(m, card=None, target_ctx=131072, min_ctx=4096,
                                 ram_avail=ram_plenty["MemAvailable"], mem=ram_plenty)
            self.assertIsNone(p_plenty["refuse"])
            self.assertEqual(p_plenty["ctx"], 131072)
            self.assertFalse(p_plenty.get("no_repack"))
            self.assertGreater(p_plenty["ram_copied"], 0)

            # 4) q8_0 KV + repack (smaller KV fits 131K) beats f16 + no_repack at equal 131K context.
            ram_kv_wins = {"MemTotal": 32 * GiB, "MemAvailable": 13 * GiB}
            p_q8 = self.make(m, card=None, target_ctx=131072, min_ctx=4096,
                             ram_avail=ram_kv_wins["MemAvailable"], mem=ram_kv_wins,
                             extra=["--flash-attn", "on"])
            self.assertIsNone(p_q8["refuse"])
            self.assertEqual(p_q8["ctx"], 131072)
            self.assertEqual(p_q8.get("cache_type_k"), "q8_0")
            self.assertFalse(p_q8.get("no_repack"))

            # 5) Combined rescue: when neither q8_0 nor no_repack alone reaches 131K, both together rescue.
            ram_both = {"MemTotal": 32 * GiB, "MemAvailable": 10 * GiB}
            p_both = self.make(m, card=None, target_ctx=131072, min_ctx=4096,
                               ram_avail=ram_both["MemAvailable"], mem=ram_both,
                               extra=["--flash-attn", "on"])
            self.assertIsNone(p_both["refuse"])
            self.assertEqual(p_both["ctx"], 131072)
            self.assertEqual(p_both.get("cache_type_k"), "q8_0")
            self.assertTrue(p_both.get("no_repack"))

    def test_lazy_mode_on_exempts_per_layer_embd_and_unlocks_load_mode_none_and_cache_ram(self):
        m = fake_model(layers=40, dense=60 * MiB, experts=400 * MiB, embd=300 * MiB, output=400 * MiB)
        m.per_layer_embd = 20 * GiB
        mem32 = {"MemTotal": 32 * GiB, "MemAvailable": 18 * GiB}
        with machine("desktop-amd"), mock.patch("lodger.plan.cpu_repacks", return_value={}):
            # Without --lazy-mode on, --load-mode none is refused and mmap sets slow + cache_ram_mib 0
            refused = self.make(m, vram_free=28 * GiB, target_ctx=8192, mem=mem32, extra=["--load-mode", "none"])
            self.assertIsNotNone(refused["refuse"])
            mmap_no_lazy = self.make(m, vram_free=28 * GiB, target_ctx=8192, mem=mem32, extra=["--load-mode", "mmap"])
            self.assertIsNone(mmap_no_lazy["refuse"])
            self.assertTrue(mmap_no_lazy["slow"])
            self.assertEqual(mmap_no_lazy["cache_ram_mib"], 0)

            # With --lazy-mode on + --load-mode none on GPU: fits easily, unlocks cache-ram
            lazy_none = self.make(m, vram_free=28 * GiB, target_ctx=8192, mem=mem32,
                                  extra=["--load-mode", "none", "--lazy-mode", "on"])
            self.assertIsNone(lazy_none["refuse"])
            self.assertEqual(lazy_none["lazy_weights"], 20 * GiB)
            self.assertEqual(lazy_none["ram_copied"], m.token_embd)
            self.assertFalse(lazy_none["slow"])
            self.assertEqual(lazy_none["cache_ram_mib"], 8192)
            self.assertNotIn("load_mode", lazy_none)

            # With --lazy-mode on + --load-mode mlock: still counts full 20 GiB and refuses
            lazy_mlock = self.make(m, vram_free=28 * GiB, target_ctx=8192, mem=mem32,
                                   extra=["--load-mode", "mlock", "--lazy-mode", "on"])
            self.assertIsNotNone(lazy_mlock["refuse"])

            # With --lazy-mode on and no explicit --load-mode: auto-picks load_mode=none on GPU, stays mmap on CPU
            auto_gpu = self.make(m, vram_free=28 * GiB, target_ctx=8192, mem=mem32, extra=["--lazy-mode", "on"])
            self.assertIsNone(auto_gpu["refuse"])
            self.assertEqual(auto_gpu.get("load_mode"), "none")
            self.assertEqual(auto_gpu["ram_copied"], m.token_embd)
            self.assertFalse(auto_gpu["slow"])
            self.assertEqual(auto_gpu["cache_ram_mib"], 8192)

            auto_cpu = self.make(m, card=None, target_ctx=8192, mem=mem32, extra=["--lazy-mode", "on"])
            self.assertIsNone(auto_cpu["refuse"])
            self.assertNotIn("load_mode", auto_cpu)
            self.assertTrue(auto_cpu["slow"])

    def test_device_check_promotes_to_full_gpu_when_confirmed_within_check_margin(self):
        m = fake_model(layers=10, dense=100 * MiB, experts=400 * MiB, output=200 * MiB)
        # Full GPU weights = 5200 MiB + 512 overhead = 5712 MiB; fake_probe(ctx=8192) = 612 context + 300 compute = 912 MiB.
        # Under EST_MARGIN (+10% + 256 MiB): 5712 + 912*1.1 + 256 = 6971 MiB -> misses vram_budget=6850 MiB!
        # Under CHECK_MARGIN (+5% + 128 MiB): 5712 + 912*1.05 + 128 = 6798 MiB <= 6850 MiB -> fits full GPU!
        seen = []

        def dc_probe(model, ctx, gpu=None, extra=(), dev=None):
            if gpu is None:
                return fake_probe(model, ctx)
            seen.append(gpu)
            return {"model": 5200 * MiB, "context": 612 * MiB, "compute": 300 * MiB}

        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=dc_probe):
            no_dc = self.make(m, vram_free=6850 * MiB + 2 * GiB, target_ctx=8192, min_ctx=8192, device_check=False)
            with_dc = self.make(m, vram_free=6850 * MiB + 2 * GiB, target_ctx=8192, min_ctx=8192, device_check=True)
        self.assertGreater(no_dc["n_cpu_moe"], 0)
        self.assertEqual(with_dc["n_cpu_moe"], 0)
        self.assertEqual(with_dc["ngl_layers"], 10)
        self.assertNotIn("moe_cache_mib", with_dc)
        self.assertLessEqual(with_dc["gpu_bytes"], with_dc["vram_budget"])
        self.assertIn((11, 0), seen)
        self.assertTrue(any("confirmed by llama.cpp" in w for w in with_dc["why"]))

    def test_auto_moe_cache_does_not_evict_gpu_layers_for_small_spill(self):
        m = fake_model(layers=40, dense=60 * MiB, experts=400 * MiB, output=200 * MiB)
        # Barely spills 1 layer (400 MiB) onto CPU: must not evict 4+ GPU layers to make a 2 GiB cache
        self.assertEqual(plan.auto_moe_cache(m, {"n_cpu_moe": 1}, room=0), 0)
        self.assertEqual(plan.auto_moe_cache(m, {"n_cpu_moe": 1}, room=250 * MiB), 250 * MiB)
        self.assertEqual(plan.auto_moe_cache(m, {"n_cpu_moe": 2}, room=300 * MiB), 300 * MiB)
        # Full GPU needs: 2400 dense + 16000 experts + 200 output + 512 overhead + padded(912) = 20371 MiB
        # Give budget = 20250 MiB -> spills 1 layer (room ~279 MiB), keeps n_cpu_moe == 1 and caches in leftover room
        with machine("desktop-amd"):
            p = self.make(m, vram_free=20250 * MiB + 2 * GiB, target_ctx=8192, min_ctx=8192)
        self.assertEqual(p["n_cpu_moe"], 1)
        self.assertGreater(p.get("moe_cache_mib", 0), 0)
        self.assertLessEqual(p["moe_cache_mib"], 400)


class CachePruneCoreAndDraftRefusalTest(unittest.TestCase):
    def test_prune_cache_removes_old_tmp_expired_and_excess_entries(self):
        import time
        with tempfile.TemporaryDirectory() as cache:
            now = time.time()
            old_tmp = os.path.join(cache, "old.tmp")
            new_tmp = os.path.join(cache, "new.tmp")
            exp_json = os.path.join(cache, "expired.json")
            exp_bad = os.path.join(cache, "expired.unreadable")
            for p, age in ((old_tmp, 3700), (new_tmp, 10),
                           (exp_json, plan.PROBE_CACHE_TTL + 100),
                           (exp_bad, plan.PROBE_CACHE_TTL + 100)):
                open(p, "w").close()
                os.utime(p, (now - age, now - age))
            kept = []
            for i in range(6):
                p = os.path.join(cache, f"k{i}.json")
                open(p, "w").close()
                ts = now - (100 - i)
                os.utime(p, (ts, ts))
                kept.append(p)
            with mock.patch.object(plan, "PROBE_CACHE_MAX", 3):
                plan._prune_cache(cache)
            self.assertFalse(os.path.exists(old_tmp))
            self.assertTrue(os.path.exists(new_tmp))
            self.assertFalse(os.path.exists(exp_json))
            self.assertFalse(os.path.exists(exp_bad))
            for p in kept[:3]:
                self.assertFalse(os.path.exists(p))
            for p in kept[3:]:
                self.assertTrue(os.path.exists(p))

    def test_expired_unreadable_cache_is_removed_and_reprobed(self):
        import hashlib
        import time
        with tempfile.TemporaryDirectory() as d:
            cfg = config.load(os.devnull)
            cfg["runs_dir"] = d
            config.use(cfg)
            self.addCleanup(config.use, None)
            cache = plan.cache_dir()
            os.makedirs(cache, exist_ok=True)
            build = fake_build("libggml-hip.so")
            self.addCleanup(lambda: __import__("shutil").rmtree(build, ignore_errors=True))
            fit = os.path.join(build, "build", "bin", "llama-fit-params")
            m = fake_model(layers=2, dense=10 * MiB)
            gguf = os.path.join(d, "m.gguf")
            open(gguf, "wb").close()
            m.path, m.files = gguf, [gguf]
            libs = [fit] + plan.build_libs(fit)
            bad = os.path.join(cache, hashlib.sha1(
                f"{m.path}:{plan.stamp(m.files)}:{fit}:{plan.stamp(libs)}".encode()).hexdigest()[:16] + ".unreadable")
            with open(bad, "w") as f:
                f.write("stale error")
            old = time.time() - plan.PROBE_CACHE_TTL - 60
            os.utime(bad, (old, old))
            with mock.patch("lodger.engine.tool", return_value=fit), \
                    mock.patch("lodger.plan._prune_cache"), \
                    mock.patch("lodger.fence.run",
                               return_value=subprocess.CompletedProcess([], 0, "Host  0 100 50\n", "")) as run_m:
                res = plan.probe(m, 4096, gpu=None)
            self.assertEqual(res, {"model": 0, "context": 100 * MiB, "compute": 50 * MiB})
            run_m.assert_called_once()
            self.assertFalse(os.path.exists(bad))

    def test_physical_cores_fallback_when_topology_unreadable(self):
        with mock.patch("lodger.plan.os.listdir", return_value=["cpu0", "cpu1"]), \
                mock.patch("builtins.open", side_effect=OSError("no sysfs")), \
                mock.patch("lodger.plan.os.cpu_count", return_value=6):
            self.assertEqual(plan.physical_cores(), 6)

    def test_make_refuses_unreadable_and_zero_layer_draft_model(self):
        m = fake_model(layers=4, dense=100 * MiB)
        with tempfile.TemporaryDirectory() as d:
            cfg = config.load(os.devnull)
            cfg["runs_dir"] = d
            config.use(cfg)
            self.addCleanup(config.use, None)
            draft = os.path.join(d, "draft.gguf")
            open(draft, "wb").close()
            p1 = plan.make(m, extra=["--model-draft", os.path.join(d, "missing.gguf")],
                           card=None, mem={"MemTotal": 32 * GiB, "MemAvailable": 20 * GiB}, threads=8)
            self.assertIn("draft model (model-draft) can't be read", p1["refuse"])
            zero = fake_model(layers=0)
            with mock.patch("lodger.model.load", return_value=zero):
                p2 = plan.make(m, extra=["--model-draft", draft],
                               card=None, mem={"MemTotal": 32 * GiB, "MemAvailable": 20 * GiB}, threads=8)
            self.assertIn("draft model (model-draft) has no layers it knows", p2["refuse"])


class ElasticPlannerTest(PlanBase):
    """Elastic VRAM shedding, pinning, RAM credit, context cliff, modern engine flags, and guaranteed fields."""

    def projector(self, size):
        path = os.path.join(self.runs, "mmproj-elastic.gguf")
        with open(path, "wb") as f:
            f.truncate(size)
        return path

    def test_guaranteed_plan_fields_across_all_modes(self):
        pure = fake_model(kinds=["attn"] * 40)
        hybrid = fake_model(kinds=["recr", "recr", "recr", "attn"] * 10)
        with machine("desktop-amd"):
            p_gpu = self.make(pure, vram_free=15 * GiB, target_ctx=8192)
            p_cpu = self.make(hybrid, card=None, target_ctx=8192)
            p_ref = self.make(fake_model(layers=0), card=None)
        for p in (p_gpu, p_cpu, p_ref):
            for key in ("cache_type_k", "cache_type_v", "mmproj_offload", "proj_work_est", "cache_reuse", "degraded"):
                self.assertIn(key, p, (key, p))
        self.assertEqual((p_gpu["cache_type_k"], p_gpu["cache_type_v"]), ("f16", "f16"))
        self.assertTrue(p_gpu["mmproj_offload"])
        self.assertEqual(p_gpu["proj_work_est"], 0)
        self.assertEqual(p_gpu["cache_reuse"], 256)
        self.assertFalse(p_gpu["degraded"])
        self.assertEqual(p_cpu["cache_reuse"], 0)
        self.assertFalse(p_cpu["degraded"])
        self.assertFalse(p_ref["degraded"])

    def test_supports_cache_reuse_and_user_override(self):
        pure = fake_model(kinds=["attn"] * 16)
        pure_mtp = mtp_model()
        recr = fake_model(kinds=["recr", "attn"] * 8)
        swa = fake_model(kinds=["swa", "attn"] * 8)
        win = fake_model(kinds=["attn"] * 8, kv={"fake.attention.sliding_window": 4096})
        unknown = fake_model()  # empty kinds
        self.assertTrue(plan.supports_cache_reuse(pure))
        self.assertTrue(plan.supports_cache_reuse(pure_mtp))
        self.assertFalse(plan.supports_cache_reuse(recr))
        self.assertFalse(plan.supports_cache_reuse(swa))
        self.assertFalse(plan.supports_cache_reuse(win))
        self.assertFalse(plan.supports_cache_reuse(unknown))

        seen = []

        def probe(model, ctx, gpu=None, extra=(), dev=None):
            seen.append(list(extra))
            return fake_probe(model, ctx)

        with mock.patch("lodger.plan.probe", side_effect=probe):
            p_def = self.make(pure, card=None, target_ctx=4096)
            p_off = self.make(pure, card=None, target_ctx=4096, extra=["--cache-reuse", "0"])
            p_cust = self.make(recr, card=None, target_ctx=4096, extra=["--cache-reuse", "512"])
        self.assertEqual(p_def["cache_reuse"], 256)
        self.assertEqual(p_off["cache_reuse"], 0)
        self.assertEqual(p_cust["cache_reuse"], 512)
        self.assertTrue(all("--cache-reuse" not in e for e in seen), seen)

    def test_pin_kv_injects_flags_and_disables_auto_kv_changes(self):
        seen = []

        def probe(model, ctx, gpu=None, extra=(), dev=None):
            seen.append(list(extra))
            if "--cache-type-k" in extra and "q8_0" in extra:
                return {"model": 0, "context": 200 * MiB + ctx * 32 * 1024, "compute": 128 * MiB}
            return {"model": 0, "context": 100 * MiB + ctx * 256 * 1024, "compute": 128 * MiB}

        m = fake_model(layers=8, dense=200 * MiB, output=200 * MiB)
        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=probe):
            # Pinning f16 prevents auto q8_0 even when f16 overflows VRAM
            p_f16 = self.make(m, vram_free=7 * GiB, target_ctx=16384, min_ctx=16384, pin_kv=("f16", "f16"))
            # Pinning q8_0 injects -ctk/-ctv into probe & extra_args and succeeds on both GPU and CPU
            seen.clear()
            p_q8 = self.make(m, vram_free=7 * GiB, target_ctx=16384, min_ctx=16384, pin_kv=("q8_0", "q8_0"))
            p_cpu = self.make(m, card=None, target_ctx=16384, min_ctx=16384, pin_kv=("q8_0", "q8_0"))
            # User-set -ctk is not duplicated when pin_kv is passed
            p_user = self.make(m, card=None, target_ctx=8192, extra=["--cache-type-k", "q4_0"],
                               pin_kv=("q8_0", "q8_0"))
        self.assertEqual((p_f16["cache_type_k"], p_f16["cache_type_v"]), ("f16", "f16"))
        self.assertEqual((p_q8["cache_type_k"], p_q8["cache_type_v"]), ("q8_0", "q8_0"))
        self.assertEqual(p_q8["ngl_layers"], 8)
        self.assertIn("--cache-type-k", p_q8["extra_args"])
        self.assertIn("--cache-type-v", p_q8["extra_args"])
        self.assertTrue(any("--cache-type-k" in e and "q8_0" in e for e in seen), seen)
        self.assertEqual((p_cpu["cache_type_k"], p_cpu["cache_type_v"]), ("q8_0", "q8_0"))
        self.assertEqual((p_user["cache_type_k"], p_user["cache_type_v"]), ("q4_0", "q8_0"))
        self.assertEqual(p_user["extra_args"].count("--cache-type-k"), 1)

    def test_ram_credit_unblocks_tight_desktop_and_apu_grow_back(self):
        m = fake_model(layers=40, dense=100 * MiB, output=500 * MiB)
        # Tight desktop: MemTotal=16 GiB (keep=4 GiB), MemAvailable=4.5 GiB -> budget=0.5 GiB < PROC_OVERHEAD+embd
        mem16 = {"MemTotal": 16 * GiB, "MemAvailable": 4608 * MiB}
        with machine("desktop-amd"):
            without = self.make(m, vram_free=15 * GiB, target_ctx=8192, mem=mem16, extra=["--no-mmap"])
            # Credit 10 GiB from running CPU model -> ram_avail=14.5 GiB, budget=10.5 GiB -> fits!
            with_cr = self.make(m, vram_free=15 * GiB, target_ctx=8192, mem=mem16, extra=["--no-mmap"],
                                ram_credit=10 * GiB)
            # Clamped at MemTotal (16 GiB) and negative credit ignored
            clamped = self.make(m, vram_free=15 * GiB, target_ctx=8192, mem=mem16, ram_credit=100 * GiB)
            neg = self.make(m, vram_free=15 * GiB, target_ctx=8192, mem=mem16, ram_credit=-4 * GiB)
        self.assertIsNotNone(without["refuse"])
        self.assertIsNone(with_cr["refuse"])
        self.assertEqual(with_cr["ram_avail"], 4608 * MiB + 10 * GiB)
        self.assertEqual(clamped["ram_avail"], 16 * GiB)
        self.assertEqual(neg["ram_avail"], 4608 * MiB)

        # APU shared memory: ram_credit also unblocks shared iGPU vram_free
        vk = fake_build("libggml-vulkan.so")
        self.addCleanup(subprocess.run, ["rm", "-rf", vk])
        config.get()["llama_cpp"] = vk
        with machine("laptop-apu"):
            apu_mem = {"MemTotal": 28 * GiB, "MemAvailable": 8 * GiB}
            apu_no = self.make(m, mem=apu_mem, target_ctx=8192)
            apu_yes = self.make(m, mem=apu_mem, target_ctx=8192, ram_credit=12 * GiB)
        self.assertEqual(apu_no["ngl"], 0)
        self.assertGreater(apu_yes["ngl"], 0)
        self.assertTrue(apu_yes["shared_memory"])

    def test_auto_mmproj_shedding_improves_context_on_dense_vlm(self):
        proj = self.projector(1200 * MiB)  # 1.2 GiB + 1 GiB scratch = 2.2 GiB
        # Dense model (no ffn breakdown): 40*100 + 500 + 512 = 5012 MiB exact.
        # At 32K ctx: padded(5012, 2448) = 7960 MiB. At 8K ctx: padded(5012, 912) = 6271 MiB.
        # Budget = 8800 MiB: WITH mmproj (+2224 = 7236 exact), 8K needs 8495 MiB (fits 8K!), 32K needs 10184 (no).
        # Shedding mmproj unlocks full-GPU 32K (>= 2x and reaches >= 32768)!
        m = fake_model(layers=40, dense=100 * MiB, output=500 * MiB)
        with machine("desktop-amd"):
            p = self.make(m, vram_free=8800 * MiB + 2 * GiB, target_ctx=32768, min_ctx=4096,
                          extra=["--mmproj", proj, "--flash-attn", "off"])
        self.assertIsNone(p["refuse"])
        self.assertEqual(p["ngl_layers"], 40)
        self.assertEqual(p["ctx"], 32768)
        self.assertFalse(p["mmproj_offload"])
        self.assertTrue(p["degraded"])
        self.assertIn("--no-mmproj-offload", p["extra_args"])

    def test_auto_mmproj_offload_shedding_and_ram_guard(self):
        proj = self.projector(1200 * MiB)  # 1.2 GiB weights + 1 GiB MMPROJ_SCRATCH = 2.2 GiB
        # MoE model: 10 layers * (100 dense + 300 experts) = 4000 MiB + 500 output + 512 overhead = 5012 MiB
        # At 32K ctx: fake_probe(32768) = 2148 ctx + 300 compute = 2448 MiB -> padded ~ 2948 MiB -> total ~ 7960 MiB
        # Give vram_budget = 8500 MiB (vram_free = 10548 MiB): fits full GPU at 32K WITHOUT mmproj (7960 <= 8500),
        # but WITH mmproj (+2224 MiB = 10184 MiB > 8500) it spills experts to CPU!
        self.assertFalse(plan.own_costs(["--mmproj", proj])["proj_card_set"])
        self.assertTrue(plan.own_costs(["--mmproj", proj, "--mmproj-offload"])["proj_card_set"])
        self.assertTrue(plan.own_costs(["--mmproj", proj, "--no-mmproj-offload"])["proj_card_set"])
        m = fake_model(layers=10, dense=100 * MiB, experts=300 * MiB, output=500 * MiB)
        with machine("desktop-amd"):
            p = self.make(m, vram_free=10548 * MiB, target_ctx=32768, min_ctx=4096,
                          extra=["--mmproj", proj, "--flash-attn", "off"])
            # Explicit --mmproj-offload is NEVER auto-shed or overcommitted
            explicit_on = self.make(m, vram_free=10548 * MiB, target_ctx=32768, min_ctx=4096,
                                    extra=["--mmproj", proj, "--mmproj-offload", "--flash-attn", "off"])
            # When RAM cannot hold mmproj + proj_work, shedding is skipped and working GPU plan stays
            tight_ram = self.make(m, vram_free=10548 * MiB, target_ctx=32768, min_ctx=4096,
                                  extra=["--mmproj", proj, "--flash-attn", "off"],
                                  mem={"MemTotal": 16 * GiB, "MemAvailable": 5500 * MiB})
            # When full GPU fits WITH mmproj on card, does not shed
            plenty = self.make(m, vram_free=14 * GiB, target_ctx=32768, min_ctx=4096,
                               extra=["--mmproj", proj, "--mmproj-offload", "--flash-attn", "off"])
        self.assertIsNone(p["refuse"])
        self.assertEqual(p["ngl_layers"], 10)
        self.assertEqual(p["n_cpu_moe"], 0)
        self.assertEqual(p["ctx"], 32768)
        self.assertFalse(p["mmproj_offload"])
        self.assertTrue(p["degraded"])
        self.assertEqual(p["proj_work_est"], 0)
        self.assertIn("--no-mmproj-offload", p["extra_args"])
        self.assertNotIn("--mmproj-offload", p["extra_args"])
        self.assertTrue(any("vision projector kept in RAM to fit on the card" in w for w in p["why"]), p["why"])
        # Explicit --mmproj-offload respected (spills experts safely within VRAM budget)
        self.assertIsNone(explicit_on["refuse"])
        self.assertTrue(explicit_on["mmproj_offload"])
        self.assertGreater(explicit_on["n_cpu_moe"], 0)
        self.assertEqual(explicit_on["proj_work_est"], plan.MMPROJ_SCRATCH)
        self.assertLessEqual(explicit_on["gpu_bytes"], explicit_on["vram_budget"])
        self.assertIn("--mmproj-offload", explicit_on["extra_args"])
        self.assertNotIn("--no-mmproj-offload", explicit_on["extra_args"])
        # RAM guard prevented unsafe shed
        self.assertIsNone(tight_ram["refuse"])
        self.assertTrue(tight_ram["mmproj_offload"])
        self.assertGreater(tight_ram["n_cpu_moe"], 0)
        # Plenty VRAM kept mmproj on card
        self.assertTrue(plenty["mmproj_offload"])
        self.assertFalse(plenty["degraded"])
        self.assertEqual(plenty["proj_work_est"], plan.MMPROJ_SCRATCH)

    def test_auto_q8_0_system_exit_falls_back_to_f16(self):
        def probe(model, ctx, gpu=None, extra=(), dev=None):
            if "q8_0" in extra:
                raise SystemExit("llama-fit-params failed (exit 1): V cache quantization requires flash_attn")
            return {"model": 0, "context": 100 * MiB + ctx * 256 * 1024, "compute": 128 * MiB}

        m = fake_model(layers=8, dense=200 * MiB, output=200 * MiB)
        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=probe):
            # f16 overflows VRAM at 16K -> tries auto q8_0 -> probe exits non-zero -> falls back to valid f16 plan
            p = self.make(m, vram_free=7 * GiB, target_ctx=16384, min_ctx=16384)
            # When f16 is refused (too little RAM) and auto q8_0 raises SystemExit, refusal dict is returned cleanly
            ref = self.make(m, card=None, target_ctx=16384, min_ctx=16384, ram_avail=3 * GiB)
        self.assertIsNone(p["refuse"])
        self.assertEqual((p["cache_type_k"], p["cache_type_v"]), ("f16", "f16"))
        self.assertNotIn("--cache-type-k", p["extra_args"])
        self.assertNotIn("--cache-type-v", p["extra_args"])
        self.assertIsNotNone(ref["refuse"])
        self.assertEqual((ref["cache_type_k"], ref["cache_type_v"]), ("f16", "f16"))

    def test_pin_kv_ignored_when_flash_attn_off_and_quantized(self):
        seen = []

        def probe(model, ctx, gpu=None, extra=(), dev=None):
            seen.append(list(extra))
            return fake_probe(model, ctx)

        m = fake_model(layers=8, dense=200 * MiB, output=200 * MiB)
        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=probe):
            # Quantized K+V with --flash-attn off: pin_kv ignored
            p_both = self.make(m, vram_free=12 * GiB, target_ctx=8192,
                               extra=["--flash-attn", "off"], pin_kv=("q8_0", "q8_0"))
            # Single quantized side (mixed case) with -fa 0: pin_kv ignored
            p_one = self.make(m, vram_free=12 * GiB, target_ctx=8192,
                              extra=["-fa", "0"], pin_kv=("f16", "Q4_0"))
            # Unquantized types (case-insensitive) with --flash-attn off: pin_kv honored
            p_unq = self.make(m, vram_free=12 * GiB, target_ctx=8192,
                              extra=["--flash-attn", "off"], pin_kv=("BF16", "F32"))
            p_f16 = self.make(m, vram_free=12 * GiB, target_ctx=8192,
                              extra=["--flash-attn", "off"], pin_kv=("f16", "f16"))
        for p in (p_both, p_one):
            self.assertIsNone(p["refuse"])
            self.assertEqual((p["cache_type_k"], p["cache_type_v"]), ("f16", "f16"))
            self.assertNotIn("--cache-type-k", p["extra_args"])
            self.assertNotIn("--cache-type-v", p["extra_args"])
        self.assertFalse(any("q8_0" in e or "Q4_0" in e for e in seen), seen)
        self.assertEqual((p_unq["cache_type_k"], p_unq["cache_type_v"]), ("BF16", "F32"))
        self.assertIn("--cache-type-k", p_unq["extra_args"])
        self.assertIn("--cache-type-v", p_unq["extra_args"])
        self.assertEqual((p_f16["cache_type_k"], p_f16["cache_type_v"]), ("f16", "f16"))
        self.assertIn("--cache-type-k", p_f16["extra_args"])
        self.assertIn("--cache-type-v", p_f16["extra_args"])

    def test_tier1_to_4k_context_cliff_avoided_for_moe_and_dense_ffn(self):
        # MoE model missing 32K full-GPU by ~200 MiB:
        # With auto context (target_ctx=None), Tier 2a trades auto-picked context down toward 32K to keep
        # almost all expert layers on the card (n_cpu_moe == 1). With explicit target_ctx > 32K, lodger
        # must NOT silently truncate down to 32K when a longer context fits.
        def light_kv_probe(model, ctx, gpu=None, extra=(), dev=None):
            return {"model": 0, "context": 100 * MiB + ctx * 32 * 1024, "compute": 300 * MiB}

        moe = fake_model(layers=16, dense=100 * MiB, experts=300 * MiB, output=500 * MiB)
        # dense=1600, experts=4800, output=500, overhead=512 -> exact=7412 MiB
        # ctx(32768)+compute = 1124+300 = 1424 -> padded(7412, 1424) = 7412 + 1566 + 256 = 9234 MiB
        # With budget = 9050 MiB (misses 32K full-GPU by ~184 MiB; fair(9050) includes 65536 & 32768):
        # Auto Tier 2a at 32K drops 1 expert layer (-300 MiB) -> 8934 MiB <= 9050 MiB!
        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=light_kv_probe):
            p_moe = self.make(moe, vram_free=9050 * MiB + 2 * GiB, target_ctx=None, min_ctx=4096,
                              extra=["--flash-attn", "off"])
            # Explicit target_ctx=131072 must NOT truncate down to 32K when a longer context fits
            p_explicit = self.make(moe, vram_free=9050 * MiB + 2 * GiB, target_ctx=131072, min_ctx=4096,
                                   extra=["--flash-attn", "off"])
            # When full-GPU DOES fit at >= 32K (budget = 9400 MiB), takes full-GPU with n_cpu_moe == 0
            p_full = self.make(moe, vram_free=9400 * MiB + 2 * GiB, target_ctx=None, min_ctx=4096,
                               extra=["--flash-attn", "off"])
        self.assertIsNone(p_moe["refuse"])
        self.assertEqual(p_moe["ctx"], 32768)
        self.assertEqual(p_moe["ngl_layers"], 16)
        self.assertEqual(p_moe["n_cpu_moe"], 1)
        self.assertTrue(p_moe["degraded"])
        self.assertIsNone(p_explicit["refuse"])
        self.assertGreater(p_explicit["ctx"], 32768)
        self.assertEqual(p_explicit["ctx"], 131072)
        self.assertEqual(p_full["n_cpu_moe"], 0)
        self.assertGreaterEqual(p_full["ctx"], 32768)
        self.assertFalse(p_full["degraded"])

        # Dense model with FFN weights prefers fast 100% GPU at shorter context over slow per-layer CPU-FFN spilling
        dense = fake_model(layers=16, dense=400 * MiB, output=500 * MiB)
        for i in range(16):
            dense.layers[i]["ffn"] = 300 * MiB
        with machine("desktop-amd"):
            p_dense = self.make(dense, vram_free=10160 * MiB + 2 * GiB, target_ctx=131072, min_ctx=4096,
                                extra=["--flash-attn", "off"])
        self.assertIsNone(p_dense["refuse"])
        self.assertEqual(p_dense["ctx"], 24576)
        self.assertEqual(p_dense["ngl_layers"], 16)
        self.assertEqual(p_dense["n_cpu_ffn"], 0)
        self.assertFalse(p_dense["degraded"])

    def test_dense_n_cpu_ffn_allows_all_layers_ffn_on_cpu(self):
        # 1) When Tier 3 fits >= L // 4 whole layers, Tier 3 beats k == 0 (all FFN on CPU).
        m_small = fake_model(layers=8, dense=500 * MiB, output=200 * MiB)
        for i in range(8):
            m_small.layers[i]["ffn"] = 400 * MiB
        with machine("desktop-amd"):
            p_tier3 = self.make(m_small, vram_free=2650 * MiB + 2 * GiB, target_ctx=4096,
                                extra=["--flash-attn", "off"])
        self.assertIsNone(p_tier3["refuse"])
        self.assertEqual(p_tier3["ngl_layers"], 2)
        self.assertEqual(p_tier3["n_cpu_ffn"], 0)

        # 2) Giant dense model where Tier 3 fits < L // 4 whole layers: last-resort k == 0 rescues onto GPU!
        # 16 dense layers: 100 MiB attention + 900 MiB FFN each.
        # non_ffn_dense = 1600, output = 200, overhead = 512 -> exact = 2312; ctx(4096)+compute = 656 -> padded = 3289.
        # Budget = 3400 MiB: Tier 3 fits only 2 of 16 layers (< 4 = L//4), so k == 0 rescues with n_cpu_ffn == 16!
        m = fake_model(layers=16, dense=1000 * MiB, output=200 * MiB)
        for i in range(16):
            m.layers[i]["ffn"] = 900 * MiB
        with machine("desktop-amd"):
            p = self.make(m, vram_free=3400 * MiB + 2 * GiB, target_ctx=4096, extra=["--flash-attn", "off"])
            card = gpu.choose()
            dargs, _ = engine.device_args(p["ngl"], card, p["n_cpu_moe"], n_cpu_ffn=p["n_cpu_ffn"])
        self.assertIsNone(p["refuse"])
        self.assertEqual(p["ngl_layers"], 16)
        self.assertEqual(p["n_cpu_ffn"], 16)
        self.assertTrue(p["degraded"])
        self.assertEqual(dargs[dargs.index("--n-cpu-ffn") + 1], "16")

    def test_draft_fallback_to_cpu_when_main_spills_moe_or_ffn(self):
        draft_path = write_gguf(os.path.join(self.runs, "draft_big.gguf"),
                                {"general.architecture": "llama", "general.name": "Draft",
                                 "llama.block_count": 2, "llama.context_length": 8192},
                                [("token_embd.weight", 2, [256, 256], 256 * 256 // 32 * 18),
                                 ("blk.0.attn_q.weight", 2, [256, 256], 900 * MiB),
                                 ("blk.1.attn_q.weight", 2, [256, 256], 900 * MiB),
                                 ("output.weight", 2, [256, 256], 200 * MiB)])
        # MoE fits full GPU alone (~4800 MiB), but draft (~2700 MiB) forces n_cpu_moe > 0 while ngl_layers == L
        moe = fake_model(layers=8, dense=100 * MiB, experts=300 * MiB, output=200 * MiB)
        with machine("desktop-amd"):
            p_moe = self.make(moe, vram_free=6 * GiB + 2 * GiB, target_ctx=4096,
                              extra=["--model-draft", draft_path, "--flash-attn", "off"])
        self.assertEqual(p_moe["ngl_layers"], 8)
        self.assertEqual(p_moe["n_cpu_moe"], 0)
        self.assertEqual(p_moe.get("draft_ngl"), 0)

        # Dense FFN model fits full GPU alone, but draft forces n_cpu_ffn > 0 -> draft moves to CPU
        dense = fake_model(layers=8, dense=400 * MiB, output=200 * MiB)
        for i in range(8):
            dense.layers[i]["ffn"] = 300 * MiB
        with machine("desktop-amd"):
            p_dense = self.make(dense, vram_free=6 * GiB + 2 * GiB, target_ctx=4096,
                                extra=["--model-draft", draft_path, "--flash-attn", "off"])
        self.assertEqual(p_dense["ngl_layers"], 8)
        self.assertEqual(p_dense["n_cpu_ffn"], 0)
        self.assertEqual(p_dense.get("draft_ngl"), 0)

    def test_scaled_auto_moe_cache_and_moe_cache_cpu_share(self):
        m = fake_model(layers=40, dense=60 * MiB, experts=500 * MiB, output=200 * MiB)
        # 16 GB card (budget 12 GiB): capped at 2 GiB
        self.assertEqual(plan.auto_moe_cache(m, {"n_cpu_moe": 20}, vram_budget=12 * GiB), 2 * GiB)
        # 24 GB card (budget 21 GiB): scales smoothly to 21/6 = 3.5 GiB
        self.assertEqual(plan.auto_moe_cache(m, {"n_cpu_moe": 20}, vram_budget=21 * GiB), 3584 * MiB)
        # 32 GB+ card (budget 28 GiB): capped at 4 GiB
        self.assertEqual(plan.auto_moe_cache(m, {"n_cpu_moe": 20}, vram_budget=28 * GiB), 4 * GiB)

        with machine("desktop-amd"), mock.patch("lodger.engine.supports_flag", return_value=True):
            p_on = self.make(m, vram_free=16 * GiB, target_ctx=8192, threads=8, extra=["--flash-attn", "off"])
            p_few = self.make(m, vram_free=16 * GiB, target_ctx=8192, threads=4, extra=["--flash-attn", "off"])
            p_usr = self.make(m, vram_free=16 * GiB, target_ctx=8192, threads=8,
                              extra=["--flash-attn", "off", "--moe-cache-cpu-share", "0.5"])
        with machine("desktop-amd"), mock.patch("lodger.engine.supports_flag", return_value=False):
            p_old = self.make(m, vram_free=16 * GiB, target_ctx=8192, threads=8, extra=["--flash-attn", "off"])
        self.assertEqual(p_on.get("moe_cache_cpu_share"), 0.25)
        self.assertEqual(p_few.get("moe_cache_cpu_share"), 0.0)
        self.assertNotIn("moe_cache_cpu_share", p_usr)
        self.assertEqual(p_old.get("moe_cache_cpu_share"), 0.0)

    def test_full_gpu_sets_load_mode_none_when_file_exceeds_ram_cap(self):
        # 20 GiB full-GPU model on 32 GB card + 32 GB RAM (ram_cap ~ 9.5 GiB < 20 GiB file)
        big_gpu = fake_model(layers=40, dense=500 * MiB, embd=300 * MiB, output=500 * MiB)
        mem32 = {"MemTotal": 32 * GiB, "MemAvailable": 18 * GiB}
        with machine("desktop-amd"):
            p = self.make(big_gpu, vram_free=28 * GiB, target_ctx=8192, mem=mem32)
            # Explicit --load-mode mmap is respected
            p_mmap = self.make(big_gpu, vram_free=28 * GiB, target_ctx=8192, mem=mem32,
                               extra=["--load-mode", "mmap"])
            # Small model (file <= ram_cap) stays mmap
            p_small = self.make(fake_model(), vram_free=15 * GiB, target_ctx=8192, mem=mem32)
        self.assertIsNone(p["refuse"])
        self.assertEqual(p["ngl_layers"], 40)
        self.assertEqual(p.get("load_mode"), "none")
        self.assertFalse(p["slow"])
        self.assertNotIn("load_mode", p_mmap)
        self.assertNotIn("load_mode", p_small)

    def test_proj_work_excluded_from_beside_llama_prevents_calibration_poisoning(self):
        import json
        proj = self.projector(800 * MiB)
        m = fake_model()
        with machine("desktop-amd"):
            p = self.make(m, vram_free=15 * GiB, target_ctx=8192, extra=["--mmproj", proj])
        self.assertEqual(p["beside_llama"], 800 * MiB + plan.MMPROJ_SCRATCH)
        self.assertEqual(p["proj_work_est"], plan.MMPROJ_SCRATCH)
        # Simulate a text-only VLM run: real VRAM = llama_gpu_est + 800 MiB resident mmproj + 400 MiB runtime overhead.
        # learned_overhead() subtracts proj_work_est from beside_llama so driver overhead is not clamped to 0.
        llama_est = 4 * GiB
        cal_file = os.path.join(self.runs, "calibration.jsonl")
        with open(cal_file, "w") as f:
            f.write(json.dumps({
                "llama_gpu_est": llama_est,
                "gpu_real": llama_est + 800 * MiB + 400 * MiB,
                "beside_llama": p["beside_llama"],
                "proj_work_est": p["proj_work_est"],
                "pci": "0000:03:00.0",
                "backend": "rocm",
            }) + "\n")
        over, _ = plan.learned_overhead("0000:03:00.0", "rocm")
        self.assertEqual(over, 400 * MiB + 128 * MiB)
        # Negative proj_work_est is ignored; proj_work_est > beside_llama clamps beside_resident at 0.
        with open(cal_file, "w") as f:
            f.write(json.dumps({
                "llama_gpu_est": llama_est,
                "gpu_real": llama_est + 300 * MiB,
                "beside_llama": 100 * MiB,
                "proj_work_est": 500 * MiB,
                "pci": "0000:03:00.0",
                "backend": "rocm",
            }) + "\n")
        self.assertEqual(plan.learned_overhead("0000:03:00.0", "rocm")[0], 300 * MiB + 128 * MiB)

    def test_q8_0_skipped_when_kv_tiny_or_savings_below_threshold(self):
        m = fake_model(layers=8, dense=300 * MiB, output=200 * MiB)
        calls = []

        # 1) Tiny f16 KV (< 128 MiB): zero q8_0 Host or GPU probes
        def tiny_kv_probe(model, ctx, gpu=None, extra=(), dev=None):
            calls.append((gpu, list(extra)))
            if gpu is None:
                return {"model": 0, "context": 64 * MiB, "compute": 64 * MiB}
            return {"model": 5000 * MiB, "context": 64 * MiB, "compute": 64 * MiB}

        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=tiny_kv_probe):
            self.make(m, vram_free=4 * GiB, target_ctx=4096, device_check=True)
        self.assertFalse(any("q8_0" in e for _, e in calls), calls)

        # 2) Large f16 KV (>= 128 MiB) but q8_0 Host probe saves < 64 MiB: zero q8_0 GPU probes
        calls.clear()

        def no_save_probe(model, ctx, gpu=None, extra=(), dev=None):
            calls.append((gpu, list(extra)))
            if gpu is None:
                kv = 580 * MiB if "q8_0" in extra else 612 * MiB
                return {"model": 0, "context": kv, "compute": 128 * MiB}
            return {"model": 5000 * MiB, "context": 612 * MiB, "compute": 128 * MiB}

        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=no_save_probe):
            self.make(m, vram_free=4 * GiB, target_ctx=8192, device_check=True)
        self.assertTrue(any(g is None and "q8_0" in e for g, e in calls), calls)
        self.assertFalse(any(g is not None and "q8_0" in e for g, e in calls), calls)

    def test_qual_prioritizes_usable_context_over_fewer_offloaded_layers(self):
        # Dense model with FFN where f16 collapses to ctx=4096 with fewer offloaded FFNs,
        # while q8_0 reaches usable ctx=32768 with one more offloaded FFN -> q8_0 must win.
        m = fake_model(layers=8, dense=300 * MiB, output=100 * MiB)
        for i in range(8):
            m.layers[i]["ffn"] = 100 * MiB

        def probe(model, ctx, gpu=None, extra=(), dev=None):
            if "--cache-type-k" in extra and "q8_0" in extra:
                return {"model": 0, "context": 350 * MiB, "compute": 150 * MiB}
            return {"model": 0, "context": 2100 * MiB if ctx >= 32768 else 300 * MiB, "compute": 150 * MiB}

        # non_ffn=1600, output=100, overhead=512 -> exact_base=2212.
        # At ctx=4096 (f16, unc=450): padded=2963; 2 FFN -> 3163 (n_cpu_ffn=6).
        # At ctx=32768 (q8_0, unc=500): padded=3018; 1 FFN -> 3118 (n_cpu_ffn=7).
        # Give budget = 3200 MiB: f16 gets ctx=4096, n_cpu_ffn=6; q8_0 gets ctx=32768, n_cpu_ffn=7!
        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=probe):
            p = self.make(m, vram_free=3200 * MiB + 2 * GiB, target_ctx=32768, min_ctx=4096)
        self.assertIsNone(p["refuse"])
        self.assertEqual(p["ctx"], 32768)
        self.assertEqual(p["cache_type_k"], "q8_0")
        self.assertEqual(p["cache_type_v"], "q8_0")

    def test_device_check_duplicate_placement_key_breaks_cleanly(self):
        m = fake_model(layers=8, dense=200 * MiB, output=200 * MiB)
        gpu_calls = []

        def dc_probe(model, ctx, gpu=None, extra=(), dev=None):
            if gpu is None:
                return {"model": 0, "context": 64 * MiB, "compute": 64 * MiB}
            gpu_calls.append((ctx, gpu))
            return {"model": 9000 * MiB, "context": 64 * MiB, "compute": 64 * MiB}

        fixed = plan.gpu_plan(m, 8, 0, 4096, 2000 * MiB, True, 2500 * MiB)
        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=dc_probe), \
                mock.patch("lodger.plan.place_on_gpu", return_value=dict(fixed)):
            p = self.make(m, vram_free=6 * GiB, target_ctx=4096, device_check=True)
        self.assertEqual(len(gpu_calls), 1)
        self.assertEqual(p["ngl"], 0)
        self.assertTrue(any("Couldn't get our plan and llama.cpp's estimate to agree" in w for w in p["why"]))

    def test_backend_override_passed_to_engine_and_calibration(self):
        import json
        dual = fake_build("libggml-hip.so", "libggml-vulkan.so")
        self.addCleanup(subprocess.run, ["rm", "-rf", dual])
        config.get()["llama_cpp"] = dual
        cal = os.path.join(self.runs, "calibration.jsonl")
        with open(cal, "w") as f:
            f.write(json.dumps({
                "llama_gpu_est": 4 * GiB, "gpu_real": 4 * GiB + 900 * MiB,
                "beside_llama": 0, "pci": "0000:03:00.0", "backend": "vulkan",
            }) + "\n")
        seen_backends = []

        def probe_with_backend(model, ctx, gpu=None, extra=(), dev=None, backend=None):
            seen_backends.append(backend)
            return fake_probe(model, ctx)

        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=probe_with_backend):
            p = self.make(fake_model(layers=8, dense=200 * MiB), vram_free=12 * GiB,
                          target_ctx=4096, backend="vulkan", device_check=True)
            p_bad = self.make(fake_model(layers=8, dense=200 * MiB), vram_free=12 * GiB,
                              target_ctx=4096, backend="cuda")
        self.assertGreater(p["ngl"], 0)
        self.assertIn("vulkan", seen_backends)
        self.assertEqual(p["overhead"], 900 * MiB + 128 * MiB)
        self.assertEqual(p_bad["ngl"], 0)

    def test_auto_moe_cache_applies_after_best_offload_shifts_context(self):
        # MoE with auto=True where best_offload shifts context from 65536 down to 32768 and leaves room for cache.
        def light_kv_probe(model, ctx, gpu=None, extra=(), dev=None):
            return {"model": 0, "context": 64 * MiB + ctx * 24 * 1024, "compute": 200 * MiB}

        moe = fake_model(layers=20, dense=60 * MiB, experts=400 * MiB, output=300 * MiB)
        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=light_kv_probe):
            p = self.make(moe, vram_free=9 * GiB, target_ctx=None, min_ctx=4096, extra=["--flash-attn", "off"])
        self.assertIsNone(p["refuse"])
        self.assertEqual(p["ctx"], 32768)
        self.assertGreater(p["n_cpu_moe"], 0)
        self.assertGreater(p.get("moe_cache_mib", 0), 0)
        self.assertTrue(any("Context shortened from" in w for w in p["why"]), p["why"])

    def test_vlm_imaged_run_never_inflates_learned_overhead(self):
        import json
        cal = os.path.join(self.runs, "calibration.jsonl")
        llama_est = 4 * GiB
        proj = 800 * MiB
        proj_work = plan.MMPROJ_SCRATCH
        beside = proj + proj_work
        # 1) Explicit vision_used=True: gpu_real includes proj_work + 300 MiB runtime overhead
        with open(cal, "w") as f:
            f.write(json.dumps({
                "llama_gpu_est": llama_est,
                "gpu_real": llama_est + beside + 300 * MiB,
                "beside_llama": beside,
                "proj_work_est": proj_work,
                "vision_used": True,
                "pci": "0000:03:00.0",
                "backend": "rocm",
            }) + "\n")
        over, _ = plan.learned_overhead("0000:03:00.0", "rocm")
        self.assertEqual(over, 300 * MiB + 128 * MiB)

        # 2) Legacy record (no vision_used) where image WAS processed (gpu_real == llama + beside):
        # must NOT subtract proj_work and inflate learned_overhead by 1536 MiB!
        with open(cal, "w") as f:
            f.write(json.dumps({
                "llama_gpu_est": llama_est,
                "gpu_real": llama_est + beside,
                "beside_llama": beside,
                "proj_work_est": proj_work,
                "pci": "0000:03:00.0",
                "backend": "rocm",
            }) + "\n")
        over2, _ = plan.learned_overhead("0000:03:00.0", "rocm")
        self.assertEqual(over2, plan.HIP_OVERHEAD)

        # 3) Legacy record where gpu_real > llama + beside (imaged + 200 MiB real overhead):
        with open(cal, "w") as f:
            f.write(json.dumps({
                "llama_gpu_est": llama_est,
                "gpu_real": llama_est + beside + 200 * MiB,
                "beside_llama": beside,
                "proj_work_est": proj_work,
                "pci": "0000:03:00.0",
                "backend": "rocm",
            }) + "\n")
        over3, _ = plan.learned_overhead("0000:03:00.0", "rocm")
        self.assertEqual(over3, 200 * MiB + 128 * MiB)

    def test_flag_gating_for_load_mode_and_n_cpu_ffn(self):
        old_build = fake_build("libggml-hip.so", flags=())
        self.addCleanup(subprocess.run, ["rm", "-rf", old_build])
        config.get()["llama_cpp"] = old_build
        # 1) Giant dense model that would use --n-cpu-ffn on newer builds skips it cleanly on older builds
        m = fake_model(layers=16, dense=1000 * MiB, output=200 * MiB)
        for i in range(16):
            m.layers[i]["ffn"] = 900 * MiB
        with machine("desktop-amd"):
            p = self.make(m, vram_free=3400 * MiB + 2 * GiB, target_ctx=4096, extra=["--flash-attn", "off"])
        self.assertEqual(p["n_cpu_ffn"], 0)
        self.assertEqual(p["ngl"], 0)
        # 2) Full-GPU model exceeding RAM cap does not emit load_mode="none" when --load-mode is unsupported
        big = fake_model(layers=10, dense=800 * MiB, output=500 * MiB, embd=500 * MiB)
        with machine("desktop-amd"):
            p2 = self.make(big, vram_free=14 * GiB, target_ctx=4096,
                           mem={"MemTotal": 16 * GiB, "MemAvailable": 5 * GiB})
        self.assertIsNone(p2.get("load_mode"))

    def test_qual_ranks_partial_layers_ahead_of_all_cpu_ffn_and_mmproj_shed_guards_slow(self):
        # 1) qual: Tier 3 partial whole layers (ngl_layers=2, n_cpu_ffn=0) must beat Tier 4 (ngl_layers=8, n_cpu_ffn=8)
        m = fake_model(layers=8, dense=500 * MiB, output=200 * MiB)
        for i in range(8):
            m.layers[i]["ffn"] = 400 * MiB

        def probe_tier3_vs_4(model, ctx, gpu=None, extra=(), dev=None):
            if "q8_0" in extra:
                return {"model": 0, "context": 40 * MiB, "compute": 50 * MiB}
            return {"model": 0, "context": 200 * MiB, "compute": 50 * MiB}

        # With budget 2060 MiB (comp=50, f16 kv=200, q8 kv=40):
        #   f16: Tier 2 (2443) NO -> Tier 3 (2078) NO -> Tier 4 (2043 <= 2060) YES (ngl_layers=8, n_cpu_ffn=8)!
        #   q8_0: Tier 2 (2267) NO -> Tier 3 (2034 <= 2060) YES (ngl_layers=2, n_cpu_ffn=0)!
        # With the fixed qual, q8_0 (Tier 3 partial whole layers) MUST beat f16 (Tier 4 all-CPU FFN)!
        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=probe_tier3_vs_4):
            p = self.make(m, vram_free=2060 * MiB + 2 * GiB, target_ctx=4096)
        self.assertIsNone(p["refuse"])
        self.assertEqual(p["cache_type_k"], "q8_0")
        self.assertEqual(p["n_cpu_ffn"], 0)
        self.assertEqual(p["ngl_layers"], 2)

        # 2) _mmproj_shed_worthwhile must NOT shed mmproj if it turns slow=False into slow=True
        with tempfile.NamedTemporaryFile(suffix=".gguf") as mm:
            mm.write(b"\x00" * (1200 * MiB // 1024))
            mm.flush()
            m2 = fake_model(layers=10, dense=300 * MiB, output=300 * MiB)
            with machine("desktop-amd"), mock.patch("lodger.plan.os.path.getsize", return_value=1200 * MiB):
                # Tight RAM so moving mmproj (1.2 GiB + 1.5 GiB work) to RAM pushes RAM into slow=True
                p2 = self.make(m2, vram_free=10 * GiB, target_ctx=4096,
                               extra=["--mmproj", mm.name, "--flash-attn", "off"],
                               mem={"MemTotal": 16 * GiB, "MemAvailable": 5 * GiB})
            self.assertFalse(p2["slow"])

    def test_explicit_no_mmproj_offload_is_not_degraded(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf") as mm:
            mm.write(b"\x00" * 1024)
            mm.flush()
            m = fake_model(layers=8, dense=200 * MiB, output=200 * MiB)
            with machine("desktop-amd"), mock.patch("lodger.plan.os.path.getsize", return_value=600 * MiB):
                p = self.make(m, vram_free=12 * GiB, target_ctx=4096,
                              extra=["--mmproj", mm.name, "--no-mmproj-offload"])
        self.assertFalse(p["mmproj_offload"])
        self.assertFalse(p["degraded"])

    def test_apu_carveout_preserved_and_ram_credit_applied_before_free(self):
        vk = fake_build("libggml-vulkan.so")
        self.addCleanup(subprocess.run, ["rm", "-rf", vk])
        config.get()["llama_cpp"] = vk
        with machine("laptop-apu", writable=True) as root:
            from tests.support import write
            # Modern kernel (6.7+) identifies APU via absence of board_info even with a 4 GiB UMA carve-out
            write(root, "/proc/sys/kernel/osrelease", "6.12.0\n")
            # Give the APU a 4 GiB dedicated BIOS carve-out (3.5 GiB free) + 12 GiB free GTT
            write(root, "/sys/bus/pci/devices/0000:c4:00.0/mem_info_vram_total", f"{4 * GiB}\n")
            write(root, "/sys/bus/pci/devices/0000:c4:00.0/mem_info_vram_used", f"{512 * MiB}\n")
            mem = {"MemTotal": 32 * GiB, "MemAvailable": 8 * GiB}
            mem_orig = dict(mem)
            # With ram_credit=4 GiB: eff MemAvailable = 12 GiB, ram_keep = 4.8 GiB -> ram_budget = 7.2 GiB.
            # Dedicated carve-out = 3.5 GiB free; GTT free = min(12 GiB, 12 GiB) = 12 GiB.
            # vram_free = 3.5 GiB + min(12 GiB, 7.2 GiB) = 10.7 GiB (carve-out NOT clamped to ram_budget!).
            m = fake_model(layers=10, dense=400 * MiB, output=500 * MiB)
            p = self.make(m, mem=mem, ram_credit=4 * GiB, target_ctx=4096)
        self.assertEqual(mem, mem_orig)  # caller's dict not mutated
        self.assertTrue(p["shared_memory"])
        ram_keep = max(plan.RAM_KEEP_FREE_MIN, int(32 * GiB * plan.RAM_KEEP_FREE_FRAC))
        eff_ram_budget = 8 * GiB + 4 * GiB - ram_keep
        carve = 4 * GiB - 512 * MiB
        self.assertEqual(p["vram_free"], carve + eff_ram_budget)
        # Only GTT portion (gpu_bytes - carve) is subtracted from ram_budget
        self.assertEqual(p["ram_budget"], eff_ram_budget - max(0, p["gpu_bytes"] - carve))

    def test_costs_compute_at_interpolates_by_context(self):
        def var_compute_probe(model, ctx, gpu=None, extra=(), dev=None):
            return {
                "model": 0,
                "context": 64 * MiB + ctx * 32 * 1024,
                "compute": 200 * MiB if ctx <= 4096 else 2200 * MiB,
            }

        m = fake_model(layers=10, dense=300 * MiB, output=300 * MiB, ctx_train=65536)
        with mock.patch("lodger.plan.probe", side_effect=var_compute_probe):
            costs = plan.Costs(m, 4096, 65536)
        self.assertEqual(costs.compute, 2200 * MiB)  # backward-compat max
        self.assertEqual(costs.compute_at(4096), 200 * MiB)
        self.assertEqual(costs.compute_at(65536), 2200 * MiB)
        mid = costs.compute_at(34816)
        self.assertGreater(mid, 1000 * MiB)
        self.assertLess(mid, 1400 * MiB)
        # A 4K plan should fit in a budget that accommodates 200 MiB compute but NOT 2200 MiB compute
        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=var_compute_probe):
            p = self.make(m, vram_free=4600 * MiB + 2 * GiB, target_ctx=4096, extra=["--flash-attn", "off"])
        self.assertEqual(p["ngl_layers"], 10)

    def test_window_bend_ubatch_flags_and_swa_layer_ctx_distribution(self):
        m = fake_model(layers=8, dense=100 * MiB, kinds=["swa", "swa", "swa", "attn"] * 2,
                       kv={"fake.attention.sliding_window": 4096})
        self.assertEqual(plan.window_bend(m, ["-ub", "1024"]), 5120)
        self.assertEqual(plan.window_bend(m, ["--ubatch-size=2048"]), 6144)
        self.assertEqual(plan.window_bend(m, ["-ub=1024"]), 5120)
        # When probed context <= bend, SWA layers grow linearly alongside attn layers and must get positive share
        def lin_probe(model, ctx, gpu=None, extra=(), dev=None):
            return {"model": 0, "context": ctx * 100 * 1024, "compute": 100 * MiB}

        with mock.patch("lodger.plan.probe", side_effect=lin_probe):
            costs = plan.Costs(m, 2048, 4096, points=[4608])
        shares = plan.layer_ctx(m, costs, 4096)
        self.assertEqual(len(shares), 8)
        self.assertTrue(all(s > 0 for s in shares.values()), shares)
        self.assertAlmostEqual(sum(shares.values()), costs.context(4096), delta=8)

    def test_device_check_early_break_budget_no_double_subtract_and_system_exit(self):
        # 1) Early break when llama_gpu_est is close to estimate MUST still verify check_bytes <= vram_budget
        m = fake_model(layers=16, dense=200 * MiB, output=200 * MiB)
        calls = []

        def slightly_over_probe(model, ctx, gpu=None, extra=(), dev=None):
            if gpu is None:
                return {"model": 0, "context": 64 * MiB + ctx * 32 * 1024, "compute": 200 * MiB}
            calls.append((ctx, gpu))
            # Report model slightly higher than weights so check_bytes > vram_budget on first attempt
            ngl = gpu[0]
            return {"model": ngl * 220 * MiB, "context": 64 * MiB + ctx * 32 * 1024, "compute": 200 * MiB}

        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=slightly_over_probe):
            p = self.make(m, vram_free=4000 * MiB + 2 * GiB, target_ctx=4096, device_check=True)
        self.assertGreaterEqual(len(calls), 2)
        if p["ngl"] > 0:
            self.assertLessEqual(p["gpu_bytes"], 4000 * MiB)

        # 2) SystemExit from device_check probe is caught cleanly (falls back to CPU instead of crashing)
        def failing_gpu_probe(model, ctx, gpu=None, extra=(), dev=None):
            if gpu is None:
                return fake_probe(model, ctx)
            raise SystemExit("llama-fit-params failed")

        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=failing_gpu_probe):
            p2 = self.make(m, vram_free=10 * GiB, target_ctx=4096, device_check=True)
        self.assertIsNone(p2["refuse"])
        self.assertEqual(p2["ngl"], 0)
        self.assertTrue(any("couldn't check the card placement" in w for w in p2["why"]), p2["why"])

    def test_supports_cache_reuse_rejects_incompatible_architectures(self):
        plain = fake_model(layers=8, kinds=["attn"] * 8)
        self.assertTrue(plan.supports_cache_reuse(plain))
        shared = fake_model(layers=8, kinds=["attn"] * 8, kv={"fake.attention.shared_kv_layers": 4})
        self.assertFalse(plan.supports_cache_reuse(shared))
        mla = fake_model(layers=8, kinds=["attn"] * 8, kv={"fake.attention.kv_lora_rank": 512})
        self.assertFalse(plan.supports_cache_reuse(mla))
        looped = fake_model(layers=8, kinds=["attn"] * 8, kv={"fake.loop.count": 2})
        self.assertFalse(plan.supports_cache_reuse(looped))
        swa = fake_model(layers=8, kinds=["swa", "attn"] * 4, kv={"fake.attention.sliding_window": 4096})
        self.assertFalse(plan.supports_cache_reuse(swa))

    def test_tiny_kv_probe_skip_accounts_for_checkpoints(self):
        # Hybrid model with tiny single-ctx KV (80 MiB < 128 MiB), but 32 checkpoints make f16_eff > 2.5 GiB!
        m = fake_model(layers=8, dense=300 * MiB, output=200 * MiB,
                       kinds=["recr", "recr", "recr", "attn"] * 2)
        calls = []

        def ckpt_probe(model, ctx, gpu=None, extra=(), dev=None):
            calls.append((gpu, list(extra)))
            if "q8_0" in extra:
                return {"model": 0, "context": 40 * MiB, "compute": 64 * MiB}
            return {"model": 0, "context": 80 * MiB, "compute": 64 * MiB}

        # With explicit --ctx-checkpoints 32 and 3 GiB RAM budget (MemAvail=7 GiB, keep=4 GiB):
        # f16 needs 32*80=2560 MiB (+margin+proc > 3 GiB -> refused), while q8_0 needs 32*40=1280 MiB (fits!).
        with machine("desktop-amd"), mock.patch("lodger.plan.probe", side_effect=ckpt_probe):
            p = self.make(m, vram_free=6 * GiB, target_ctx=8192, extra=["--ctx-checkpoints", "32"],
                          mem={"MemTotal": 16 * GiB, "MemAvailable": 7 * GiB})
        self.assertTrue(any("q8_0" in e for _, e in calls), calls)
        self.assertIsNone(p["refuse"])
        self.assertEqual(p["cache_type_k"], "q8_0")

    def test_build_libs_filters_unrelated_and_prune_only_on_write(self):
        with tempfile.TemporaryDirectory() as d:
            bin_d = os.path.join(d, "bin")
            os.makedirs(bin_d)
            tool = os.path.join(bin_d, "llama-fit-params")
            open(tool, "w").close()
            for name in ("libggml-hip.so", "libllama.so", "libmtmd.so", "libfoo.so", "libc.so.6"):
                open(os.path.join(bin_d, name), "w").close()
            found = {os.path.basename(p) for p in plan.build_libs(tool)}
        self.assertEqual(found, {"libggml-hip.so", "libllama.so", "libmtmd.so"})

        # Probe cache hit must not call _prune_cache
        m = fake_model(layers=4)
        with tempfile.NamedTemporaryFile(suffix=".gguf") as f:
            f.write(b"GGUF" + b"\x00" * 64)
            f.flush()
            m.path, m.files = f.name, [f.name]
            with mock.patch("lodger.plan.fence.run") as run_mock, \
                    mock.patch("lodger.plan._prune_cache") as prune_mock:
                run_mock.return_value = subprocess.CompletedProcess(
                    [], 0, stdout="Host 0 50 50\n", stderr=""
                )
                # 1st call: miss -> writes cache -> prunes once
                r1 = _REAL_PROBE(m, 4096)
                self.assertEqual(prune_mock.call_count, 1)
                # 2nd call: hit -> must NOT call _prune_cache
                r2 = _REAL_PROBE(m, 4096)
                self.assertEqual(r1, r2)
                self.assertEqual(prune_mock.call_count, 1)


if __name__ == "__main__":
    unittest.main()
