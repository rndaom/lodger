import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from lodger import launch


class ModelArgTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.addCleanup(self.d.cleanup)
        self.file = os.path.join(self.d.name, "m.gguf")
        open(self.file, "w").close()
        entry = SimpleNamespace(path=self.file, skip=None, planning_args=lambda: ["--cache-type-k", "q8_0"])
        skipped = SimpleNamespace(path=self.file, skip="unreadable", planning_args=lambda: [])
        p = mock.patch("lodger.catalog.load", return_value=({"m": entry, "bad": skipped}, "m"))
        p.start()
        self.addCleanup(p.stop)
        pa = mock.patch("lodger.catalog.load_aliases", return_value={})
        pa.start()
        self.addCleanup(pa.stop)

    def test_a_file_is_taken_as_it_is(self):
        self.assertEqual(launch.model_arg(self.file), (self.file, []))

    def test_a_name_brings_its_memory_settings(self):
        self.assertEqual(launch.model_arg("m"), (self.file, ["--cache-type-k", "q8_0"]))

    def test_unknown_and_skipped_names_are_plain_errors(self):
        with self.assertRaises(SystemExit) as cm:
            launch.model_arg("nope")
        self.assertIn("names there: bad, m", str(cm.exception))
        with self.assertRaises(SystemExit) as cm:
            launch.model_arg("bad")
        self.assertIn("not served: unreadable", str(cm.exception))

    def test_the_command_uses_what_was_planned(self):
        a = SimpleNamespace(think=False, prompt=None, n=8, extra=["--cache-type-k", "q8_0"])
        p = {"model": self.file, "ctx": 4096, "threads": 2, "ngl": 0, "n_cpu_moe": 0}
        with mock.patch("lodger.engine.tool", return_value="/x/llama-cli"), \
                mock.patch("lodger.engine.device_args", return_value=([], {})):
            cmd, _ = launch.llama_cmd(p, a, card=None)
        self.assertEqual(cmd[-2:], ["--cache-type-k", "q8_0"])

    def test_llama_cmd_forwards_m3_plan_flags_without_duplicating_extra(self):
        a = SimpleNamespace(think=True, prompt=None, n=8, extra=["--cache-type-k", "q4_0"])
        p = {"model": self.file, "ctx": 4096, "threads": 2, "ngl": 9, "n_cpu_moe": 0, "n_cpu_ffn": 3,
             "ctx_checkpoints": 4, "cache_type_k": "q8_0", "cache_type_v": "q8_0", "draft_ngl": 0,
             "layers": 8, "moe": False, "ngl_layers": 8, "gpu_est": 1 << 30, "gpu_bytes": 1 << 30,
             "ram_cap": 8 << 30, "why": [], "refuse": None}
        with mock.patch("lodger.engine.tool", return_value="/x/llama-cli"), \
                mock.patch("lodger.engine.device_args", return_value=(["--device", "Vulkan0", "-ngl", "9", "--n-cpu-ffn", "3"], {})) as da:
            cmd, _ = launch.llama_cmd(p, a, card=None)
        self.assertEqual(da.call_args.kwargs["n_cpu_ffn"], 3)
        self.assertIn("--n-cpu-ffn", cmd)
        self.assertEqual(cmd[cmd.index("--ctx-checkpoints") + 1], "4")
        self.assertEqual(cmd.count("--cache-type-k"), 1)
        self.assertEqual(cmd[cmd.index("--cache-type-k") + 1], "q4_0")
        self.assertEqual(cmd[cmd.index("--cache-type-v") + 1], "q8_0")
        self.assertEqual(cmd[cmd.index("--spec-draft-ngl") + 1], "0")

        import io
        with mock.patch("sys.stdout", new=io.StringIO()) as out:
            launch.show(p, cmd, {})
        self.assertIn("FFN of 5 layers", out.getvalue())

    def test_llama_cmd_forwards_no_repack_without_duplicating_or_overriding(self):
        a_plain = SimpleNamespace(think=True, prompt=None, n=8, extra=[])
        a_explicit = SimpleNamespace(think=True, prompt=None, n=8, extra=["--repack"])
        a_already = SimpleNamespace(think=True, prompt=None, n=8, extra=["--no-repack"])
        p = {"model": self.file, "ctx": 4096, "threads": 2, "ngl": 0, "n_cpu_moe": 0, "no_repack": True}
        with mock.patch("lodger.engine.tool", return_value="/x/llama-cli"), \
                mock.patch("lodger.engine.device_args", return_value=([], {})):
            cmd_plain, _ = launch.llama_cmd(p, a_plain, card=None)
            cmd_explicit, _ = launch.llama_cmd(p, a_explicit, card=None)
            cmd_already, _ = launch.llama_cmd(p, a_already, card=None)
        self.assertIn("--no-repack", cmd_plain)
        self.assertNotIn("--no-repack", cmd_explicit)
        self.assertEqual(cmd_already.count("--no-repack"), 1)

    def test_llama_cmd_forwards_load_mode_without_duplicating_or_overriding(self):
        a_plain = SimpleNamespace(think=True, prompt=None, n=8, extra=[])
        a_explicit = SimpleNamespace(think=True, prompt=None, n=8, extra=["--load-mode", "mmap"])
        a_nommap = SimpleNamespace(think=True, prompt=None, n=8, extra=["--no-mmap"])
        p = {"model": self.file, "ctx": 4096, "threads": 2, "ngl": 10, "n_cpu_moe": 0, "load_mode": "none"}
        with mock.patch("lodger.engine.tool", return_value="/x/llama-cli"), \
                mock.patch("lodger.engine.device_args", return_value=([], {})):
            cmd_plain, _ = launch.llama_cmd(p, a_plain, card=None)
            cmd_explicit, _ = launch.llama_cmd(p, a_explicit, card=None)
            cmd_nommap, _ = launch.llama_cmd(p, a_nommap, card=None)
        self.assertEqual(cmd_plain[cmd_plain.index("--load-mode") + 1], "none")
        self.assertEqual(cmd_explicit.count("--load-mode"), 1)
        self.assertEqual(cmd_explicit[cmd_explicit.index("--load-mode") + 1], "mmap")
        self.assertNotIn("--load-mode", cmd_nommap)

    def test_llama_cmd_handles_guaranteed_plan_fields_cleanly(self):
        a = SimpleNamespace(think=True, prompt=None, n=8, extra=[])
        p = {"model": self.file, "ctx": 32768, "threads": 8, "ngl": 41, "n_cpu_moe": 0, "n_cpu_ffn": 0,
             "cache_type_k": "f16", "cache_type_v": "f16", "mmproj_offload": True,
             "proj_work_est": 0, "cache_reuse": 256, "degraded": False}
        with mock.patch("lodger.engine.tool", return_value="/x/llama-cli"), \
                mock.patch("lodger.engine.device_args", return_value=(["--device", "ROCm0", "-ngl", "41"], {})):
            cmd, _ = launch.llama_cmd(p, a, card=None)
        self.assertEqual(cmd[cmd.index("--cache-type-k") + 1], "f16")
        self.assertEqual(cmd[cmd.index("--cache-type-v") + 1], "f16")

    def test_model_spec_returns_ctx_and_honors_it_in_plan(self):
        with_ctx = SimpleNamespace(path=self.file, skip=None, ctx=32768, planning_args=lambda: ["--flash-attn", "on"])
        no_ctx = SimpleNamespace(path=self.file, skip=None, planning_args=lambda: [])
        with mock.patch("lodger.catalog.load", return_value=({"m": with_ctx, "legacy": no_ctx}, "m")):
            self.assertEqual(launch.model_spec("m"), (self.file, ["--flash-attn", "on"], 32768))
            self.assertEqual(launch.model_spec("legacy"), (self.file, [], None))
            self.assertEqual(launch.model_spec(self.file), (self.file, [], None))
            fake_plan = {"why": [], "refuse": None, "ngl": 0, "ctx": 32768, "ram_cap": 8 << 30}
            with mock.patch.object(launch.planner, "make", return_value=fake_plan) as make, \
                    mock.patch.object(launch, "show"), \
                    mock.patch.object(launch, "llama_cmd", return_value=(["llama-cli"], {})):
                self.assertEqual(launch.main(["plan", "m"]), 0)
                self.assertEqual(make.call_args.kwargs["target_ctx"], 32768)
                self.assertEqual(launch.main(["plan", "m", "--ctx", "8192"]), 0)
                self.assertEqual(make.call_args.kwargs["target_ctx"], 8192)
                self.assertEqual(launch.main(["plan", "legacy"]), 0)
                self.assertIsNone(make.call_args.kwargs["target_ctx"])
                self.assertEqual(launch.main(["plan", self.file]), 0)
                self.assertIsNone(make.call_args.kwargs["target_ctx"])

    def test_llama_cmd_strips_server_only_flags_like_cache_reuse(self):
        a = SimpleNamespace(
            think=True, prompt=None, n=8,
            extra=["--cache-reuse", "256", "--flash-attn", "on", "--cache-reuse=512", "--cache-type-k", "q8_0"],
        )
        p = {"model": self.file, "ctx": 4096, "threads": 4, "ngl": 0, "n_cpu_moe": 0}
        with mock.patch("lodger.engine.tool", return_value="/x/llama-cli"), \
                mock.patch("lodger.engine.device_args", return_value=([], {})):
            cmd, _ = launch.llama_cmd(p, a, card=None)
        self.assertNotIn("--cache-reuse", cmd)
        self.assertFalse(any(str(x).startswith("--cache-reuse") for x in cmd), cmd)
        self.assertNotIn("256", cmd)
        self.assertIn("--flash-attn", cmd)
        self.assertIn("q8_0", cmd)

    def test_model_spec_resolves_aliases(self):
        entry = SimpleNamespace(path=self.file, skip=None, ctx=16384, planning_args=lambda: ["--flash-attn", "on"])
        with mock.patch("lodger.catalog.load", return_value=({"qwen3-32b": entry}, "qwen3-32b")), \
                mock.patch("lodger.catalog.load_aliases", return_value={"gpt-4o": "qwen3-32b", "*": "other"}):
            self.assertEqual(launch.model_spec("GPT-4O"), (self.file, ["--flash-attn", "on"], 16384))


if __name__ == "__main__":
    unittest.main()
