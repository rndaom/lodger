"""Settings: wrong kinds and broken files stop lodger with a plain message; unknown names warn."""
import contextlib
import io
import os
import tempfile
import unittest

from lodger import config


class ConfigTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "config.toml")
        config._warned.clear()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, text):
        with open(self.path, "w") as f:
            f.write(text)

    def test_defaults_and_good_file(self):
        self.assertEqual(config.load(os.devnull), config.DEFAULTS)
        self.write('gpu = "0000:03:00.0"\ndesktop_reserve_mib = 2048\ndesktop_reserve_max_mib = 3072\nwake_gpu = true\n[extras]\npi = true\n')
        c = config.load(self.path)
        self.assertEqual((c["gpu"], c["desktop_reserve_mib"], c["desktop_reserve_max_mib"], c["wake_gpu"], c["extras"]["pi"]),
                         ("0000:03:00.0", 2048, 3072, True, True))
        self.assertFalse(c["extras"]["llama_router"])

    def test_wrong_kinds_stop_with_a_plain_message(self):
        for text, word in (("gpu = 3\n", "gpu must be text"), ("extras = true\n", "extras must be a [table]"),
                           ("wake_gpu = \"yes\"\n", "wake_gpu must be true or false"),
                           ("desktop_reserve_mib = true\n", "desktop_reserve_mib must be a whole number"),
                           ("desktop_reserve_max_mib = true\n", "desktop_reserve_max_mib must be a whole number"),
                           ("desktop_reserve_max_mib = -1\n", "desktop_reserve_max_mib can't be negative"),
                           ("[extras]\npi = 1\n", "extras.pi must be true or false"),
                           ('gpu = "atuo"\n', "gpu must be \"auto\"")):
            self.write(text)
            with self.assertRaises(SystemExit) as ex:
                config.load(self.path)
            self.assertIn(word, str(ex.exception))
            self.assertIn(self.path, str(ex.exception))

    def test_broken_toml(self):
        self.write("gpu = \n")
        with self.assertRaises(SystemExit) as ex:
            config.load(self.path)
        self.assertIn("isn't valid TOML", str(ex.exception))

    def test_unknown_names_warn_once(self):
        self.write("gpu_on_batery = true\n[extras]\nrouter = true\n")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            c = config.load(self.path)
            config.load(self.path)
        self.assertFalse(c["gpu_on_battery"])
        self.assertNotIn("gpu_on_batery", c)
        self.assertEqual(err.getvalue().count("gpu_on_batery"), 1)
        self.assertIn("unknown extra 'router'", err.getvalue())

    def test_check_lists_without_stopping(self):
        self.write("gpu = 3\nwake_gpu = true\n")
        c, errors, warnings = config.check(self.path)
        self.assertEqual(c["gpu"], "auto")                  # the broken one keeps its default
        self.assertTrue(c["wake_gpu"])
        self.assertEqual(len(errors), 1)

    def test_paths_must_be_full(self):
        self.write('runs_dir = "runs"\nllama_cpp = "~/llama.cpp"\n')
        c, errors, _ = config.check(self.path)
        self.assertEqual(len(errors), 1)
        self.assertIn("runs_dir must be a full path", errors[0])
        self.assertIsNone(c["runs_dir"])
        self.assertEqual(c["llama_cpp"], "~/llama.cpp")

    def test_gpu_is_normalized(self):
        self.write('gpu = " 03:00.0 "\n')
        self.assertEqual(config.load(self.path)["gpu"], "0000:03:00.0")
        self.write('gpu = " AUTO "\n')
        self.assertEqual(config.load(self.path)["gpu"], "auto")
        self.write('gpu = " NONE "\n')
        self.assertEqual(config.load(self.path)["gpu"], "none")
        self.write('gpu = ""\n')
        with self.assertRaises(SystemExit):
            config.load(self.path)

    def test_desktop_reserve_min_cannot_exceed_max(self):
        self.write("desktop_reserve_mib = 4096\ndesktop_reserve_max_mib = 2048\n")
        c, errors, _ = config.check(self.path)
        self.assertEqual(len(errors), 1)
        self.assertIn("desktop_reserve_mib", errors[0])
        self.assertIsNone(c["desktop_reserve_max_mib"])
        with self.assertRaises(SystemExit):
            config.load(self.path)
        self.write("desktop_reserve_mib = 2048\ndesktop_reserve_max_mib = 2048\n")
        c = config.load(self.path)
        self.assertEqual((c["desktop_reserve_mib"], c["desktop_reserve_max_mib"]), (2048, 2048))

    def test_serve_table_defaults_overrides_and_copy(self):
        c1 = config.load(os.devnull)
        c1["serve"]["pause"].append("steam")
        self.assertEqual(config.DEFAULTS["serve"]["pause"], [])
        self.write(
            '[serve]\nport = 9090\nollama_port = 11435\nidle = 2.5\nallow_gpu = true\n'
            'api_key_file = "~/key.txt"\ndefault = " qwen "\nthreads = 8\nleave_gpu = 1024\n'
            'pause = [" foo ", "bar"]\nbackend = " Vulkan "\n'
        )
        c = config.load(self.path)
        self.assertEqual(c["serve"], {
            "port": 9090, "ollama_port": 11435, "idle": 2.5, "allow_gpu": True,
            "api_key_file": "~/key.txt", "default": "qwen", "threads": 8, "leave_gpu": 1024,
            "pause": ["foo", "bar"], "backend": "vulkan",
        })
        self.write('[serve]\nbackend = "auto"\nunknown_key = 1\n')
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            c2 = config.load(self.path)
        self.assertIsNone(c2["serve"]["backend"])
        self.assertIn("unknown serve setting 'unknown_key'", err.getvalue())

    def test_serve_validation_errors(self):
        bad = (
            ("serve = true\n", "serve must be a [table]"),
            ("[serve]\nport = 0\n", "serve.port must be between 1 and 65535"),
            ("[serve]\nport = 65536\n", "serve.port must be between 1 and 65535"),
            ("[serve]\nollama_port = -1\n", "serve.ollama_port must be between 1 and 65535"),
            ("[serve]\nidle = -0.5\n", "serve.idle"),
            ("[serve]\nidle = true\n", "serve.idle must be a number"),
            ('[serve]\nallow_gpu = "yes"\n', "serve.allow_gpu must be true or false"),
            ('[serve]\napi_key_file = "rel.txt"\n', "serve.api_key_file must be a full path"),
            ('[serve]\ndefault = "  "\n', "serve.default can't be empty"),
            ("[serve]\nthreads = 0\n", "serve.threads must be at least 1"),
            ("[serve]\nleave_gpu = -1\n", "serve.leave_gpu can't be negative"),
            ('[serve]\npause = "x"\n', "serve.pause must be a list"),
            ("[serve]\npause = [1]\n", "serve.pause must be a list of non-empty"),
            ('[serve]\npause = [""]\n', "serve.pause must be a list of non-empty"),
            ('[serve]\nbackend = "metal"\n', "serve.backend must be one of"),
        )
        for text, word in bad:
            self.write(text)
            with self.assertRaises(SystemExit, msg=text) as ex:
                config.load(self.path)
            self.assertIn(word, str(ex.exception))


if __name__ == "__main__":
    unittest.main()
