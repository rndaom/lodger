"""Tier 1 opaque-box E2E feature tests: CLI ops, Config, Serve compat, & Hardware/Tooling.

Covers Features #7, #11, #15-#20, #32 across Areas A13-A14 (58 tests total):
- Feature #7  (A13, 5 tests):  write_pi_config vision & models.json/settings.json schema
- Feature #32 (A13, 12 tests): CLI ops (status/move/reload/unload/ask/pi), enriched status,
                               /v1/models/{id}, --slot-save-path, refused(), IPv6, CORS, SIGHUP
- Feature #11 (A14, 5 tests):  CPU-only note (no NVML wake), APU model_gtt, APU battery parity
- Feature #15 (A14, 6 tests):  NVIDIA NVML memory, dual-context dedup, util_error, hidepid, thermal, Xid
- Feature #16 (A14, 5 tests):  AMD APU UMA carve-out + GTT, kfd_index & HIP_VISIBLE_DEVICES
- Feature #17 (A14, 5 tests):  Intel Arc xe recognition, VFIO bridge exclusion, iGPU, xe residency
- Feature #18 (A14, 5 tests):  Power source discharging precedence, gpu_on_battery, scope=Device
- Feature #19 (A14, 10 tests): setup, doctor, service, measure, stress portability
- Feature #20 (A14, 5 tests):  config.toml serve defaults, gpu normalization, reserve validation,
                               Vulkan ICD disambiguation (RADV vs AMDVLK), static build detection
"""
from __future__ import annotations

import contextlib
import hashlib
import http.server
import io
import json
import os
import shlex
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tarfile
import threading
import time
import unittest
from pathlib import Path

from tests.e2e.harness import (
    BIN_LODGER,
    REPO_ROOT,
    IsolatedEnv,
    ServeProcess,
    allocate_port,
    http_json,
    http_raw,
    run_cli,
)

GiB = 1 << 30
MiB = 1 << 20


def _write_static_elf64(path: Path, payload: bytes) -> None:
    """Write a minimal valid ELF64 binary with an empty SHT_DYNAMIC and static marker payload."""
    strtab = b"\x00"
    dyn = struct.pack("<QQ", 0, 0)  # DT_NULL
    ehdr_sz, sh_sz = 64, 64
    str_off = ehdr_sz
    dyn_off = str_off + len(strtab)
    pay_off = dyn_off + len(dyn)
    shoff = pay_off + len(payload)
    ehdr = bytearray(ehdr_sz)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4], ehdr[5], ehdr[6] = 2, 1, 1  # ELFCLASS64, ELFDATA2LSB, EV_CURRENT
    struct.pack_into("<HHI", ehdr, 16, 2, 62, 1)  # ET_EXEC, EM_X86_64, EV_CURRENT
    struct.pack_into("<Q", ehdr, 40, shoff)
    struct.pack_into("<HHHHHH", ehdr, 52, ehdr_sz, 0, 0, sh_sz, 3, 0)
    sh0 = b"\x00" * sh_sz
    sh1 = bytearray(sh_sz)
    struct.pack_into("<IIQQQQIIQQ", sh1, 0, 0, 3, 0, 0, str_off, len(strtab), 0, 0, 1, 0)
    sh2 = bytearray(sh_sz)
    struct.pack_into("<IIQQQQIIQQ", sh2, 0, 0, 6, 0, 0, dyn_off, len(dyn), 1, 0, 8, 16)
    path.write_bytes(bytes(ehdr) + strtab + dyn + payload + sh0 + bytes(sh1) + bytes(sh2))
    os.chmod(path, 0o755)


def _make_tar_gz(files: dict[str, bytes]) -> tuple[bytes, str]:
    """Create an in-memory .tar.gz archive and return (bytes, sha256_hex)."""
    bio = io.BytesIO()
    with tarfile.open(fileobj=bio, mode="w:gz") as tf:
        for rel_path, content in files.items():
            info = tarfile.TarInfo(name=rel_path)
            info.size = len(content)
            info.mode = 0o755 if "/bin/" in rel_path or not rel_path.endswith(".so") else 0o644
            tf.addfile(info, io.BytesIO(content))
    raw = bio.getvalue()
    return raw, hashlib.sha256(raw).hexdigest()


@contextlib.contextmanager
def _local_asset_server(routes: dict[str, tuple[int, str, bytes]]):
    """Serve static JSON/binary routes on an ephemeral 127.0.0.1 HTTP port."""

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            hit = routes.get(self.path)
            if hit is None:
                body = b'{"error": "not found"}'
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            status, ctype, body = hit
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        srv.shutdown()
        srv.server_close()


def _wait_for_status(srv: ServeProcess, pred, *, timeout: float = 8.0) -> dict:
    deadline = time.monotonic() + timeout
    last: dict = {}
    while time.monotonic() < deadline:
        last = srv.status()
        if pred(last):
            return last
        time.sleep(0.15)
    return last


class TestFeature07WritePiConfigVision(unittest.TestCase):
    """Area A13 / Feature #7: write_pi_config() vision input and pi config schema."""

    def test_pi_vision_model_writes_text_and_image_input(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("vis.gguf", name="vis-model", layers=4)
            mm = env.write_mmproj("vis-mmproj.gguf")
            env.write_models(f'[models.vis]\nfile = "{gguf}"\nmmproj = "{mm}"\nctx = 8192\n')

            with ServeProcess(env) as srv:
                res = run_cli(env, ["pi", "--port", str(srv.port)])
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                models_json = env.pi_dir / "models.json"
                self.assertTrue(models_json.exists(), msg="pi/models.json was not created")
                data = json.loads(models_json.read_text(encoding="utf-8"))
                prov = data["providers"]["lodger"]
                self.assertEqual(prov["baseUrl"], f"{srv.base_url}/v1")
                by_id = {m["id"]: m for m in prov["models"]}
                self.assertIn("vis", by_id)
                self.assertEqual(by_id["vis"]["input"], ["text", "image"])

    def test_pi_text_only_model_writes_text_input_only(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("txt.gguf", name="txt-model", layers=4)
            env.write_models(f'[models.txt]\nfile = "{gguf}"\nctx = 8192\n')

            with ServeProcess(env) as srv:
                res = run_cli(env, ["pi", "--port", str(srv.port)])
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                data = json.loads((env.pi_dir / "models.json").read_text(encoding="utf-8"))
                prov = data["providers"]["lodger"]
                self.assertEqual(prov["baseUrl"], f"{srv.base_url}/v1")
                by_id = {m["id"]: m for m in prov["models"]}
                self.assertIn("txt", by_id)
                self.assertEqual(by_id["txt"]["input"], ["text"])

    def test_pi_mixed_vision_and_text_models(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            v_gguf = env.write_gguf("v.gguf", name="v", layers=4)
            t_gguf = env.write_gguf("t.gguf", name="t", layers=4)
            mm = env.write_mmproj("mm.gguf")
            env.write_models(
                f'[models.vis]\nfile = "{v_gguf}"\nmmproj = "{mm}"\nctx = 8192\n'
                f'[models.txt]\nfile = "{t_gguf}"\nctx = 8192\n'
            )

            with ServeProcess(env) as srv:
                res = run_cli(env, ["pi", "--port", str(srv.port)])
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                data = json.loads((env.pi_dir / "models.json").read_text(encoding="utf-8"))
                prov = data["providers"]["lodger"]
                self.assertEqual(prov["baseUrl"], f"{srv.base_url}/v1")
                by_id = {m["id"]: m for m in prov["models"]}
                self.assertEqual(by_id["vis"]["input"], ["text", "image"])
                self.assertEqual(by_id["txt"]["input"], ["text"])

    def test_pi_models_json_permissions_0600_and_settings_created(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("vis.gguf", name="vis", layers=4)
            mm = env.write_mmproj("mm.gguf")
            env.write_models(f'[models.vis]\nfile = "{gguf}"\nmmproj = "{mm}"\nctx = 8192\n')

            with ServeProcess(env) as srv:
                res = run_cli(env, ["pi", "--port", str(srv.port)])
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                models_json = env.pi_dir / "models.json"
                settings_json = env.pi_dir / "settings.json"
                self.assertTrue(models_json.exists())
                self.assertEqual(stat.S_IMODE(models_json.stat().st_mode), 0o600)
                data = json.loads(models_json.read_text(encoding="utf-8"))
                self.assertEqual(data["providers"]["lodger"]["baseUrl"], f"{srv.base_url}/v1")
                self.assertTrue(settings_json.exists(), msg="pi/settings.json was not created")
                settings = json.loads(settings_json.read_text(encoding="utf-8"))
                self.assertEqual(settings.get("defaultProvider"), "lodger")
                self.assertEqual(settings.get("defaultModel"), "vis")

    def test_pi_provider_schema_fields(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("vis.gguf", name="vis", layers=4)
            mm = env.write_mmproj("mm.gguf")
            env.write_models(f'[models.vis]\nfile = "{gguf}"\nmmproj = "{mm}"\nctx = 16384\n')

            with ServeProcess(env) as srv:
                res = run_cli(env, ["pi", "--port", str(srv.port)])
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                data = json.loads((env.pi_dir / "models.json").read_text(encoding="utf-8"))
                prov = data["providers"]["lodger"]
                self.assertEqual(prov["baseUrl"], f"{srv.base_url}/v1")
                self.assertEqual(prov["api"], "openai-completions")
                by_id = {m["id"]: m for m in prov["models"]}
                self.assertIn("vis", by_id)
                entry = by_id["vis"]
                self.assertIsInstance(entry["reasoning"], bool)
                self.assertEqual(entry["contextWindow"], 16384)
                self.assertEqual(entry["maxTokens"], 4096)
                self.assertEqual(entry["cost"], {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0})
                self.assertEqual(entry["compat"], {"supportsDeveloperRole": False})


class TestFeature32CliConfigServeCompat(unittest.TestCase):
    """Area A13 / Feature #32: CLI ops, ask/pi flags, enriched status, /v1/models/{id}, slot-save, HTTP compat."""

    def test_cli_status_live_server(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m1.gguf", name="m1", layers=4)
            env.write_models(f'[models.alpha]\nfile = "{gguf}"\nctx = 4096\n')
            with ServeProcess(env) as srv:
                res = run_cli(env, ["status", "--port", str(srv.port)])
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                self.assertIn("alpha", res.stdout)

    def test_cli_move_live_server(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m1.gguf", name="m1", layers=4)
            env.write_models(f'[models.alpha]\nfile = "{gguf}"\nctx = 4096\n')
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual(srv.status()["where"], "card")
                res = run_cli(env, ["move", "--port", str(srv.port)])
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                st = _wait_for_status(srv, lambda s: s.get("where") == "processor" and s.get("ready"))
                self.assertEqual(st.get("where"), "processor")

    def test_cli_reload_live_server(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            m2 = env.write_gguf("m2.gguf", name="m2", layers=4)
            env.write_models(f'[models.first]\nfile = "{m1}"\nctx = 4096\n')
            with ServeProcess(env) as srv:
                env.write_models(f'[models.first]\nfile = "{m1}"\nctx = 4096\n[models.second]\nfile = "{m2}"\nctx = 4096\n')
                res = run_cli(env, ["reload", "--port", str(srv.port)])
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                code, _, body = http_json(srv.base_url, "/v1/models")
                self.assertEqual(code, 200)
                self.assertEqual([m["id"] for m in body["data"]], ["first", "second"])

    def test_cli_unload_and_post_lodger_unload(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            env.write_models(f'[models.alpha]\nfile = "{m1}"\nctx = 4096\n')
            with ServeProcess(env) as srv:
                self.assertTrue(srv.status()["ready"])
                res = run_cli(env, ["unload", "--port", str(srv.port)])
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                st = _wait_for_status(srv, lambda s: s.get("where") == "asleep")
                self.assertEqual(st.get("where"), "asleep")

                code, _, _ = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "alpha", "stream": False, "messages": [{"role": "user", "content": "wake"}]},
                )
                self.assertEqual(code, 200)
                self.assertTrue(srv.status()["ready"])

                ucode, _, _ = http_json(srv.base_url, "/lodger/unload", method="POST", body={})
                self.assertEqual(ucode, 200)
                st2 = _wait_for_status(srv, lambda s: s.get("where") == "asleep")
                self.assertEqual(st2.get("where"), "asleep")

    def test_ask_positional_stdin_system_and_no_think(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            env.write_models(f'[models.alpha]\nfile = "{m1}"\nctx = 4096\n')
            env.set_llama_server_scenarios([{"responses": [{"text": "pos-ok"}, {"text": "stdin-ok"}]}])

            with ServeProcess(env) as srv:
                r1 = run_cli(env, ["ask", "--port", str(srv.port), "positional hello"])
                self.assertEqual(r1.returncode, 0, msg=r1.stderr)
                self.assertIn("pos-ok", r1.stdout)

                r2 = run_cli(
                    env,
                    ["ask", "--port", str(srv.port), "--system", "Be concise", "--no-think"],
                    stdin="stdin question\n",
                )
                self.assertEqual(r2.returncode, 0, msg=r2.stderr)
                self.assertIn("stdin-ok", r2.stdout)

                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/chat/completions"]
                self.assertEqual(len(reqs), 2)
                b2 = reqs[1]["body"]
                self.assertEqual(b2["messages"][0], {"role": "system", "content": "Be concise"})
                self.assertIn("stdin question", b2["messages"][1]["content"])
                no_think = (
                    b2.get("reasoning_budget") == 0
                    or (b2.get("chat_template_kwargs") or {}).get("enable_thinking") is False
                )
                self.assertTrue(no_think, msg=f"Expected --no-think in request body, got {b2!r}")

    def test_ask_connection_refused_friendly_error(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            unused = allocate_port()
            res = run_cli(env, ["ask", "--port", str(unused), "hello"])
            self.assertNotEqual(res.returncode, 0)
            self.assertNotIn("Traceback (most recent call last)", res.stderr)
            self.assertTrue(res.stderr.strip(), msg="Expected friendly error message on stderr")

    def test_pi_port_api_key_file_and_preserves_cat_apikey(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            env.write_models(f'[models.alpha]\nfile = "{m1}"\nctx = 4096\n')
            kf = env.root / "api.key"
            kf.write_text("top-secret-key\n", encoding="utf-8")

            with ServeProcess(
                env,
                ["--api-key-file", str(kf)],
                headers={"Authorization": "Bearer top-secret-key"},
            ) as srv:
                (env.pi_dir / "models.json").write_text(
                    json.dumps({"providers": {"lodger": {"apiKey": "!cat /custom/secret/key"}}}),
                    encoding="utf-8",
                )
                r1 = run_cli(
                    env,
                    ["pi", "--port", str(srv.port)],
                    extra_env={"LODGER_API_KEY": "top-secret-key"},
                )
                self.assertEqual(r1.returncode, 0, msg=r1.stderr)
                d1 = json.loads((env.pi_dir / "models.json").read_text(encoding="utf-8"))
                self.assertEqual(d1["providers"]["lodger"]["baseUrl"], f"{srv.base_url}/v1")
                self.assertEqual(d1["providers"]["lodger"]["apiKey"], "!cat /custom/secret/key")

                r2 = run_cli(env, ["pi", "--port", str(srv.port), "--api-key-file", str(kf), "--model", "alpha"])
                self.assertEqual(r2.returncode, 0, msg=r2.stderr)
                d2 = json.loads((env.pi_dir / "models.json").read_text(encoding="utf-8"))
                self.assertEqual(d2["providers"]["lodger"]["apiKey"], f"!cat {shlex.quote(str(kf.resolve()))}")
                pi_calls = env.shim_calls("pi")
                self.assertEqual(pi_calls[-1]["argv"], ["--model", "alpha"])

    def test_enriched_lodger_status_vram_idle_and_counters(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            env.write_models(f'[models.alpha]\nfile = "{m1}"\nctx = 4096\n')
            with ServeProcess(env, ["--allow-gpu", "--idle", "5"]) as srv:
                code, _, _ = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "alpha", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                st = srv.status()
                self.assertIsInstance(st.get("idle_in_s"), (int, float))
                self.assertGreater(st["idle_in_s"], 0)
                self.assertLessEqual(st["idle_in_s"], 300)
                eng = st.get("engine") or {}
                has_vram_stats = (
                    ("now" in eng and "peak" in eng)
                    or ("vram_now" in eng and "vram_peak" in eng)
                    or ("now" in st and "peak" in st)
                )
                self.assertTrue(has_vram_stats, msg=f"Missing VRAM now/peak in status: {st!r}")
                has_counters = (
                    any(k in st for k in ("requests", "counters", "stats"))
                    or any(k in eng for k in ("requests", "continuations", "moves"))
                )
                self.assertTrue(has_counters, msg=f"Missing request/continuation/move counters in status: {st!r}")

    def test_get_v1_models_id_and_model_info_created_vision(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("v.gguf", name="v", layers=4)
            m2 = env.write_gguf("t.gguf", name="t", layers=4)
            mm = env.write_mmproj("mm.gguf")
            env.write_models(
                f'[models.vis]\nfile = "{m1}"\nmmproj = "{mm}"\nctx = 4096\n'
                f'[models.txt]\nfile = "{m2}"\nctx = 4096\n'
            )
            with ServeProcess(env) as srv:
                c1, _, b1 = http_json(srv.base_url, "/v1/models/vis")
                self.assertEqual(c1, 200)
                self.assertEqual(b1["id"], "vis")
                self.assertTrue(b1["vision"])
                self.assertIs(type(b1.get("created")), int)
                self.assertIn("created_at", b1)

                c2, _, b2 = http_json(srv.base_url, "/v1/models/txt")
                self.assertEqual(c2, 200)
                self.assertFalse(b2["vision"])
                self.assertIs(type(b2.get("created")), int)

                c404, _, _ = http_json(srv.base_url, "/v1/models/no-such-model")
                self.assertEqual(c404, 404)

    def test_slot_save_path_and_slots_save_restore_on_move(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            env.write_models(f'[models.alpha]\nfile = "{m1}"\nctx = 4096\n')
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                calls = env.llama_server_calls()
                self.assertTrue(calls)
                slot_path = calls[0]["parsed"].get("--slot-save-path")
                self.assertTrue(slot_path, msg=f"Expected --slot-save-path in llama-server argv: {calls[0]['argv']}")

                code, _, mres = http_json(srv.base_url, "/lodger/move", method="POST", body={})
                self.assertEqual(code, 200)
                self.assertTrue(mres.get("moving"))
                st = _wait_for_status(srv, lambda s: s.get("where") == "processor" and s.get("ready"))
                self.assertEqual(st.get("where"), "processor")

                reqs = env.llama_server_requests()
                saved = [r for r in reqs if r["path"].startswith("/slots/") and "action=save" in r.get("query", "")]
                restored = [r for r in reqs if r["path"].startswith("/slots/") and "action=restore" in r.get("query", "")]
                self.assertTrue(saved, msg=f"Expected /slots/0?action=save call, got {reqs!r}")
                self.assertTrue(restored, msg=f"Expected /slots/0?action=restore call, got {reqs!r}")

    def test_refused_error_shape_and_extension_cors_headers(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            env.write_models(f'[models.alpha]\nfile = "{m1}"\nctx = 4096\n')
            kf = env.root / "api.key"
            kf.write_text("secret-123\n", encoding="utf-8")

            with ServeProcess(
                env,
                ["--api-key-file", str(kf)],
                headers={"Authorization": "Bearer secret-123"},
            ) as srv:
                c401, _, b401 = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "alpha", "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(c401, 401)
                self.assertIn("message", b401["error"])
                self.assertIn("type", b401["error"])
                self.assertEqual(b401["error"].get("code"), 401)

                c403, _, b403 = http_json(
                    srv.base_url,
                    "/v1/models",
                    headers={"Host": "evil.example:8181"},
                )
                self.assertEqual(c403, 403)
                self.assertEqual(b403["error"].get("code"), 403)

                for origin in ("chrome-extension://abcdefghijklmnop", "moz-extension://1234-5678"):
                    with self.subTest(origin=origin):
                        oc, oh, _ = http_json(
                            srv.base_url,
                            "/v1/chat/completions",
                            method="OPTIONS",
                            headers={"Origin": origin},
                        )
                        self.assertEqual(oc, 204)
                        self.assertEqual(oh.get("access-control-allow-origin"), origin)
                        allow_hdrs = (oh.get("access-control-allow-headers") or "").lower()
                        for required in ("x-stainless-os", "openai-beta", "x-title", "http-referer"):
                            self.assertIn(required, allow_hdrs)

    def test_ipv6_binding_and_sighup_reloads_config(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            m1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            env.write_models(f'[models.alpha]\nfile = "{m1}"\nctx = 4096\n')
            env.set_power_state("0000:03:00.0", "suspended")
            env.write_config({"wake_gpu": False})

            with ServeProcess(env, ["--allow-gpu", "--idle", "5"]) as srv:
                req = f"GET /health HTTP/1.1\r\nHost: [::1]:{srv.port}\r\nConnection: close\r\n\r\n".encode("ascii")
                try:
                    raw = http_raw("::1", srv.port, req, ipv6=True, timeout=5.0)
                except OSError as ex:
                    self.fail(f"IPv6 [::1]:{srv.port} connection failed: {ex}")
                self.assertIn(b"200 OK", raw)
                self.assertIn(b'"ok"', raw)

                env.write_config({"wake_gpu": True})
                srv.sighup()
                time.sleep(1.5)
                code, _, _ = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "alpha", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                st = srv.status()
                self.assertEqual(st.get("where"), "card", msg=f"Expected SIGHUP to reload config.toml (wake_gpu=true): {st!r}")


class TestFeature11CpuOnlyApuGttBattery(unittest.TestCase):
    """Area A14 / Feature #11: CPU-only no NVML wake, APU model_gtt calibration, APU gpu_on_battery parity."""

    def test_cpu_only_run_does_not_wake_suspended_nvidia(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            gguf = env.write_gguf("cpu.gguf", name="cpu-nv", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_nvml_state(init_error=999)
            env.set_llama_cli_script({"sleep_s": 0.4, "stdout": "\n> cpu reply\n\n[ 10.0 t/s ]\n"})

            res = run_cli(env, ["run", "m", "--cpu-only", "--prompt", "hi"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            pwr = (env.sysroot / "sys" / "bus" / "pci" / "devices" / "0000:01:00.0" / "power" / "runtime_status").read_text(encoding="utf-8").strip()
            self.assertEqual(pwr, "suspended")
            run_dirs = sorted(env.runs_dir().glob("*-run-*"))
            self.assertEqual(len(run_dirs), 1)
            plan = json.loads((run_dirs[0] / "plan.json").read_text(encoding="utf-8"))
            self.assertEqual(plan["ngl"], 0)
            watch_lines = (run_dirs[0] / "watch.tsv").read_text(encoding="utf-8").splitlines()
            self.assertGreaterEqual(len(watch_lines), 2)
            self.assertEqual(watch_lines[1].split("\t")[3], "0")

    def test_cpu_only_plan_uses_processor_and_device_none(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("cpu.gguf", name="cpu-only", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            res = run_cli(env, ["plan", "m", "--cpu-only"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Plan: processor only", res.stdout)
            self.assertIn("--device none -ngl 0", res.stdout)

    def test_laptop_apu_run_records_model_gtt_in_watch_and_calibration(self) -> None:
        with IsolatedEnv(profile="laptop-apu", backends=("vulkan",)) as env:
            gguf = env.write_gguf("apu.gguf", name="apu-m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_cli_script({"sleep_s": 1.0, "stdout": "\n> apu reply\n\n[ 25.0 t/s ]\n"})

            proc = subprocess.Popen(
                [sys.executable, str(BIN_LODGER), "run", "m", "--allow-gpu", "--prompt", "hi"],
                env=env.env,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                deadline = time.monotonic() + 10.0
                calls = []
                while time.monotonic() < deadline:
                    calls = env.llama_cli_calls()
                    if calls:
                        break
                    time.sleep(0.05)
                self.assertTrue(calls, msg="llama-cli did not start")
                child_pid = int(calls[-1]["pid"])
                env.add_proc_fdinfo(
                    child_pid,
                    7,
                    "renderD128",
                    {
                        "drm-driver": "amdgpu",
                        "drm-pdev": "0000:c4:00.0",
                        "drm-client-id": "1",
                        "drm-resident-vram": "0 KiB",
                        "drm-resident-gtt": "524288 KiB",
                        "drm-engine-gfx": "100 ns",
                    },
                )
                stdout, stderr = proc.communicate(timeout=20.0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5.0)

            self.assertEqual(proc.returncode, 0, msg=stderr + stdout)
            run_dirs = sorted(env.runs_dir().glob("*-run-*"))
            self.assertEqual(len(run_dirs), 1)
            watch_lines = (run_dirs[0] / "watch.tsv").read_text(encoding="utf-8").splitlines()
            self.assertIn("model_gtt_MiB", watch_lines[0])
            gtt_cols = [int(line.split("\t")[4]) for line in watch_lines[1:] if len(line.split("\t")) >= 5]
            self.assertTrue(any(v == 512 for v in gtt_cols), msg=f"Expected 512 MiB model_gtt in watch.tsv: {watch_lines}")
            cal = env.read_calibration()
            self.assertTrue(cal)
            self.assertEqual(cal[-1]["pci"], "0000:c4:00.0")
            self.assertEqual(cal[-1]["gpu_real"], 512 * MiB)

    def test_laptop_apu_plan_respects_gpu_on_battery_false(self) -> None:
        with IsolatedEnv(profile="laptop-apu", backends=("vulkan",)) as env:
            gguf = env.write_gguf("apu.gguf", name="apu-bat", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_power_source(0, "Discharging")
            env.write_config({"gpu_on_battery": False})

            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            self.assertIn("built-in graphics stay usable on battery", doc.stdout)
            self.assertNotIn("keeps work off the card", doc.stdout)

            res = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Plan: graphics card:", res.stdout)
            self.assertIn("--device Vulkan0", res.stdout)

    def test_laptop_apu_run_respects_gpu_on_battery_true_vs_false(self) -> None:
        with IsolatedEnv(profile="laptop-apu", backends=("vulkan",)) as env:
            gguf = env.write_gguf("apu.gguf", name="apu-bat-run", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_power_source(0, "Discharging")

            env.write_config({"gpu_on_battery": True})
            r_true = run_cli(env, ["run", "m", "--allow-gpu", "--prompt", "hi"])
            self.assertEqual(r_true.returncode, 0, msg=r_true.stderr + r_true.stdout)
            d_true = sorted(env.runs_dir().glob("*-run-*"))[-1]
            p_true = json.loads((d_true / "plan.json").read_text(encoding="utf-8"))
            self.assertGreater(p_true["ngl"], 0)

            env.write_config({"gpu_on_battery": False})
            r_false = run_cli(env, ["run", "m", "--allow-gpu", "--prompt", "hi"])
            self.assertEqual(r_false.returncode, 0, msg=r_false.stderr + r_false.stdout)
            d_false = sorted(env.runs_dir().glob("*-run-*"))[-1]
            p_false = json.loads((d_false / "plan.json").read_text(encoding="utf-8"))
            self.assertGreater(p_false["ngl"], 0)
            self.assertEqual(p_false["ngl"], p_true["ngl"])


class TestFeature15NvidiaHardening(unittest.TestCase):
    """Area A14 / Feature #15: NVIDIA NVML memory, dual-context dedup, util_error, hidepid, thermal, Xid."""

    def test_nvidia_active_nvml_memory_in_doctor_and_plan(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            gguf = env.write_gguf("nv.gguf", name="nv-m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging")
            env.set_nvml_state(pci="0000:01:00.0", total=8 * GiB, used=2 * GiB)

            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            self.assertIn("8.0 GiB, 2.0 GiB used, 6.0 GiB free", doc.stdout)
            self.assertIn("CUDA0", doc.stdout)

            plan = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            self.assertIn("--device CUDA0", plan.stdout)

    def test_nvidia_dual_context_no_double_counting_vram(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging")
            pdir = env.sysroot / "proc" / "77777"
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / "comm").write_text("dualctx\n", encoding="utf-8")
            (pdir / "cgroup").write_text(f"0::/user.slice/user-{os.getuid()}.slice/session-1.scope/app-dualctx-1234.scope\n", encoding="utf-8")
            env.set_nvml_state(
                pci="0000:01:00.0",
                total=8 * GiB,
                used=2 * GiB,
                compute_procs={77777: 1 * GiB},
                graphics_procs={77777: 1 * GiB},
            )

            res = run_cli(env, ["measure", "--seconds", "0.3", "--interval", "0.2", "--label", "nvdual", "--quiet"])
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            sample_files = list(env.runs_dir().glob("*-measure-*/samples.jsonl"))
            self.assertTrue(sample_files)
            row = json.loads(sample_files[0].read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("dualctx", row["apps"], msg=f"Missing dualctx in {row['apps']!r}")
            self.assertEqual(row["apps"]["dualctx"]["vram"], 1 * GiB)

    def test_nvidia_util_error_retains_procs_vram(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging")
            pdir = env.sysroot / "proc" / "77778"
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / "comm").write_text("renderapp\n", encoding="utf-8")
            (pdir / "cgroup").write_text(f"0::/user.slice/user-{os.getuid()}.slice/session-1.scope/app-renderapp-1234.scope\n", encoding="utf-8")
            env.set_nvml_state(
                pci="0000:01:00.0",
                total=8 * GiB,
                used=1 * GiB,
                compute_procs={77778: 512 * MiB},
                util_error=3,
            )

            res = run_cli(env, ["measure", "--seconds", "0.3", "--interval", "0.2", "--label", "nvutil", "--quiet"])
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            sample_files = list(env.runs_dir().glob("*-measure-*/samples.jsonl"))
            self.assertTrue(sample_files)
            row = json.loads(sample_files[0].read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("renderapp", row["apps"], msg=f"Missing renderapp in {row['apps']!r}")
            self.assertEqual(row["apps"]["renderapp"]["vram"], 512 * MiB)

    def test_nvidia_hidepid_missing_proc_pid_visible_via_nvml(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging")
            env.set_nvml_state(
                pci="0000:01:00.0",
                total=8 * GiB,
                used=1 * GiB,
                compute_procs={88888: 768 * MiB},
            )

            res = run_cli(env, ["measure", "--seconds", "0.3", "--interval", "0.2", "--label", "nvhide", "--quiet"])
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            sample_files = list(env.runs_dir().glob("*-measure-*/samples.jsonl"))
            self.assertTrue(sample_files)
            row = json.loads(sample_files[0].read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("system", row["apps"])
            self.assertGreaterEqual(row["apps"]["system"]["vram"], 768 * MiB)

    def test_nvidia_thermal_critical_reported_and_blocks_gpu_plan(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            gguf = env.write_gguf("nv.gguf", name="nv-heat", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging")
            env.set_nvml_state(pci="0000:01:00.0", total=8 * GiB, used=1 * GiB, temp_c=95, temp_crit_c=90)

            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            self.assertIn("critical temperature", doc.stdout)

            plan = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            self.assertIn("Plan: processor only", plan.stdout)

    def test_nvidia_xid_error_reported_in_doctor_and_evicts_serve(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            gguf = env.write_gguf("nv.gguf", name="nv-xid", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging")
            env.set_nvml_state(pci="0000:01:00.0", total=8 * GiB, used=1 * GiB, xid_error=79)

            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            self.assertIn("reset or hung", doc.stdout)

            env.set_nvml_state(pci="0000:01:00.0", total=8 * GiB, used=1 * GiB, xid_error=None)
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual(srv.status()["where"], "card")
                env.set_nvml_state(pci="0000:01:00.0", total=8 * GiB, used=1 * GiB, xid_error=79)
                st = _wait_for_status(srv, lambda s: s.get("where") == "processor" and s.get("ready"), timeout=8.0)
                self.assertEqual(st.get("where"), "processor")


class TestFeature16AmdApuAndKfd(unittest.TestCase):
    """Area A14 / Feature #16: AMD APU UMA carve-out + GTT accounting and kfd_index."""

    def test_apu_doctor_reports_shared_ram_and_gtt(self) -> None:
        with IsolatedEnv(profile="laptop-apu", backends=("vulkan",)) as env:
            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            self.assertIn("0000:c4:00.0", doc.stdout)
            self.assertIn("built-in (shares RAM)", doc.stdout)
            self.assertIn("can borrow 12.0 GiB of RAM now", doc.stdout)

    def test_apu_large_uma_carveout_adds_to_free_vram_in_plan(self) -> None:
        with IsolatedEnv(profile="laptop-apu", backends=("vulkan",)) as env:
            gguf = env.write_gguf("apu.gguf", name="apu-uma", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            dev_dir = env.sysroot / "sys" / "bus" / "pci" / "devices" / "0000:c4:00.0"
            (dev_dir / "mem_info_vram_total").write_text(f"{4 * GiB}\n", encoding="utf-8")
            (dev_dir / "mem_info_vram_used").write_text(f"{512 * MiB}\n", encoding="utf-8")
            (dev_dir / "mem_info_gtt_total").write_text(f"{8 * GiB}\n", encoding="utf-8")
            (dev_dir / "mem_info_gtt_used").write_text(f"{1 * GiB}\n", encoding="utf-8")
            env.set_meminfo(32 * GiB, 20 * GiB, 0)

            plan = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            # 7.0 GiB free GTT + 3.5 GiB free UMA carve-out = 10.5 GiB
            self.assertIn("10.5 GiB", plan.stdout)

    def test_apu_sub_1gib_carveout_not_counted_as_dedicated_uma(self) -> None:
        with IsolatedEnv(profile="laptop-apu", backends=("vulkan",)) as env:
            gguf = env.write_gguf("apu.gguf", name="apu-small", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            self.assertIn("12.0 GiB of RAM now", doc.stdout)

    def test_kfd_index_skips_zero_simd_nodes_and_sets_hip_visible_devices(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("rocm",)) as env:
            gguf = env.write_gguf("rocm.gguf", name="rocm-m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.write_config({"gpu": "0000:11:00.0"})
            # Insert a non-compute GPU node (gpu_id != 0, simd_count = 0) ahead of node 2 (0000:11:00.0)
            node1_props = env.sysroot / "sys" / "class" / "kfd" / "kfd" / "topology" / "nodes" / "1" / "properties"
            txt = node1_props.read_text(encoding="utf-8")
            node1_props.write_text(txt.replace("simd_count 120", "simd_count 0"), encoding="utf-8")

            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            self.assertIn("HIP_VISIBLE_DEVICES=0", doc.stdout)

            plan = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            self.assertIn("HIP_VISIBLE_DEVICES=0", plan.stdout)
            calls = env.fit_params_calls()
            self.assertTrue(calls)
            self.assertEqual(calls[-1]["env"].get("HIP_VISIBLE_DEVICES"), "0")

    def test_kfd_missing_node_disables_rocm_gracefully(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("rocm",)) as env:
            gguf = env.write_gguf("rocm.gguf", name="rocm-no-kfd", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            nodes_dir = env.sysroot / "sys" / "class" / "kfd" / "kfd" / "topology" / "nodes"
            shutil.rmtree(nodes_dir / "1")
            shutil.rmtree(nodes_dir / "2")

            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            self.assertIn("no matching KFD node", doc.stdout)

            plan = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            self.assertIn("Plan: processor only", plan.stdout)


class TestFeature17IntelArcVfioXe(unittest.TestCase):
    """Area A14 / Feature #17: Intel Arc unknown VRAM, VFIO bridge exclusion, iGPU, xe residency."""

    def test_desktop_arc_doctor_explains_unknown_vram(self) -> None:
        with IsolatedEnv(profile="desktop-arc", backends=("vulkan",)) as env:
            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            self.assertIn("0000:03:00.0", doc.stdout)
            self.assertIn("driver xe", doc.stdout)
            self.assertIn("can't read free memory on Intel Arc cards yet", doc.stdout)
            self.assertIn("processor only", doc.stdout)

    def test_desktop_arc_plan_and_run_fall_back_to_cpu_safely(self) -> None:
        with IsolatedEnv(profile="desktop-arc", backends=("vulkan",)) as env:
            gguf = env.write_gguf("arc.gguf", name="arc-m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            plan = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            self.assertIn("Plan: processor only", plan.stdout)

            run_res = run_cli(env, ["run", "m", "--allow-gpu", "--prompt", "hi"])
            self.assertEqual(run_res.returncode, 0, msg=run_res.stderr + run_res.stdout)
            run_dirs = sorted(env.runs_dir().glob("*-run-*"))
            self.assertEqual(len(run_dirs), 1)
            pjson = json.loads((run_dirs[0] / "plan.json").read_text(encoding="utf-8"))
            self.assertEqual(pjson["ngl"], 0)

    def test_vfio_bound_ancestor_pcie_bridge_excluded(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            bridge = env.sysroot / "sys" / "devices" / "pci0000:00" / "0000:00:01.0"
            gpu_real = bridge / "0000:03:00.0"
            bridge.mkdir(parents=True, exist_ok=True)
            vfio_drv = env.sysroot / "sys" / "bus" / "pci" / "drivers" / "vfio-pci"
            vfio_drv.mkdir(parents=True, exist_ok=True)
            (bridge / "driver").symlink_to("../../../../bus/pci/drivers/vfio-pci")
            old_pci = env.sysroot / "sys" / "bus" / "pci" / "devices" / "0000:03:00.0"
            shutil.move(str(old_pci), str(gpu_real))
            old_pci.symlink_to("../../../devices/pci0000:00/0000:00:01.0/0000:03:00.0")

            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            self.assertNotIn("0000:03:00.0", doc.stdout)

    def test_intel_igpu_00_02_0_visible_in_doctor_and_plan(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("vulkan",)) as env:
            gguf = env.write_gguf("igpu.gguf", name="igpu-m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.write_config({"gpu": "0000:00:02.0"})

            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            self.assertIn("0000:00:02.0", doc.stdout)
            self.assertIn("built-in (shares RAM)", doc.stdout)
            self.assertIn("<- lodger uses this one", doc.stdout)

            plan = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            self.assertIn("graphics card:", plan.stdout)

    def test_xe_idle_residency_ms_busy_detection(self) -> None:
        with IsolatedEnv(profile="desktop-arc", backends=("vulkan",)) as env:
            gguf = env.write_gguf("xe.gguf", name="xe-igpu", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            igpu = env.sysroot / "sys" / "bus" / "pci" / "devices" / "0000:00:02.0"
            igpu.mkdir(parents=True, exist_ok=True)
            (igpu / "vendor").write_text("0x8086\n", encoding="utf-8")
            (igpu / "device").write_text("0xa780\n", encoding="utf-8")
            (igpu / "class").write_text("0x030000\n", encoding="utf-8")
            (igpu / "boot_vga").write_text("1\n", encoding="utf-8")
            (igpu / "driver").symlink_to("../../../../bus/pci/drivers/xe")
            (igpu / "power").mkdir(exist_ok=True)
            (igpu / "power" / "runtime_status").write_text("active\n", encoding="utf-8")
            gtidle = igpu / "tile0" / "gt0" / "gtidle"
            gtidle.mkdir(parents=True, exist_ok=True)
            # Constant idle_residency_ms => 0 idle delta => 100% GT busy
            (gtidle / "idle_residency_ms").write_text("1000\n", encoding="utf-8")
            env.set_vulkan_icd(layers={"VkLayer_MESA_device_select.json": "{}"})
            env.write_config({"gpu": "0000:00:02.0"})
            env.set_llama_server_scenarios([
                {"device_line": "load_backend: using device Vulkan0 (Intel Iris Xe) (0000:00:02.0) - 14000 MiB free"},
                {},
            ])

            with ServeProcess(env, ["--allow-gpu"]) as srv:
                st = srv.status()
                self.assertEqual(st.get("where"), "processor")
                self.assertIn("keeping the graphics card busy", st.get("off_card") or "")
                self.assertIn("100%", st.get("off_card") or "")


class TestFeature18PowerSourceAndBattery(unittest.TestCase):
    """Area A14 / Feature #18: Power source discharging precedence, gpu_on_battery, scope=Device."""

    def test_discharging_battery_wins_over_usbc_ac_online_in_doctor(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Discharging")
            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            self.assertIn("on battery", doc.stdout)
            self.assertIn("discharging", doc.stdout.lower())
            self.assertIn("on battery: lodger keeps work off the card", doc.stdout)

    def test_gpu_on_battery_false_blocks_discrete_gpu_plan(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            gguf = env.write_gguf("nv.gguf", name="nv-bat", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Discharging")
            env.write_config({"gpu_on_battery": False})

            plan = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            self.assertIn("Plan: processor only", plan.stdout)

    def test_gpu_on_battery_true_allows_discrete_gpu_plan(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            gguf = env.write_gguf("nv.gguf", name="nv-bat-ok", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Discharging")
            env.write_config({"gpu_on_battery": True})

            plan = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            self.assertIn("graphics card:", plan.stdout)
            self.assertIn("--device CUDA0", plan.stdout)

    def test_device_scope_battery_is_ignored(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            gguf = env.write_gguf("amd.gguf", name="amd-devbat", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            mouse = env.sysroot / "sys" / "class" / "power_supply" / "hidpp_battery_0"
            mouse.mkdir(parents=True, exist_ok=True)
            (mouse / "type").write_text("Battery\n", encoding="utf-8")
            (mouse / "scope").write_text("Device\n", encoding="utf-8")
            (mouse / "status").write_text("Discharging\n", encoding="utf-8")

            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            self.assertIn("Power:    no battery", doc.stdout)

            plan = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            self.assertIn("graphics card:", plan.stdout)

    def test_charging_battery_with_ac_online_uses_gpu(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            gguf = env.write_gguf("nv.gguf", name="nv-chg", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging")
            env.write_config({"gpu_on_battery": False})

            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            self.assertIn("plugged in", doc.stdout)

            plan = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            self.assertIn("--device CUDA0", plan.stdout)


class TestFeature19CliToolsPortability(unittest.TestCase):
    """Area A14 / Feature #19: setup, doctor, service, stress, measure portability."""

    def test_setup_downloads_verifies_sha256_nested_bin_and_sets_current(self) -> None:
        with IsolatedEnv(profile="desktop-amd", install_llama=False) as env:
            tgz, sha = _make_tar_gz({
                "llama-b12345/bin/llama-server": b"#!/bin/sh\nexit 0\n",
                "llama-b12345/bin/llama-fit-params": b"#!/bin/sh\nexit 0\n",
                "llama-b12345/bin/llama-cli": b"#!/bin/sh\nexit 0\n",
                "llama-b12345/lib/libggml-vulkan.so": b"",
            })
            asset_name = "llama-b12345-bin-ubuntu-vulkan-x64.tar.gz"
            routes: dict[str, tuple[int, str, bytes]] = {}
            with _local_asset_server(routes) as base_url:
                rel_json = json.dumps({
                    "tag_name": "b12345",
                    "draft": False,
                    "assets": [{
                        "name": asset_name,
                        "size": len(tgz),
                        "digest": f"sha256:{sha}",
                        "browser_download_url": f"{base_url}/dl/{asset_name}",
                    }],
                }).encode("utf-8")
                routes["/repos/ggml-org/llama.cpp/releases/tags/b12345"] = (200, "application/json", rel_json)
                routes[f"/dl/{asset_name}"] = (200, "application/octet-stream", tgz)

                http_map = json.dumps({
                    "https://api.github.com": base_url,
                    "https://github.com": base_url,
                })
                res = run_cli(
                    env,
                    ["setup", "--backend", "vulkan", "--tag", "b12345"],
                    extra_env={"LODGER_E2E_HTTP_MAP": http_map, "LODGER_LLAMA_CPP": ""},
                )
                self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
                cur = env.data_home / "lodger" / "llama.cpp" / "current"
                self.assertTrue(cur.is_symlink())
                self.assertEqual(os.readlink(cur), "b12345-vulkan")
                self.assertTrue((cur / "bin" / "llama-server").exists() or (cur / "llama-server").exists())

    def test_setup_rocm_flag_implies_rocm_backend(self) -> None:
        with IsolatedEnv(profile="desktop-amd", install_llama=False) as env:
            tgz, sha = _make_tar_gz({
                "llama-b12345/llama-server": b"#!/bin/sh\nexit 0\n",
                "llama-b12345/llama-fit-params": b"#!/bin/sh\nexit 0\n",
                "llama-b12345/llama-cli": b"#!/bin/sh\nexit 0\n",
                "llama-b12345/libggml-hip.so": b"",
            })
            asset_name = "llama-b12345-bin-ubuntu-rocm-7.2-x64.tar.gz"
            routes: dict[str, tuple[int, str, bytes]] = {}
            with _local_asset_server(routes) as base_url:
                rel_json = json.dumps({
                    "tag_name": "b12345",
                    "draft": False,
                    "assets": [{
                        "name": asset_name,
                        "size": len(tgz),
                        "digest": f"sha256:{sha}",
                        "browser_download_url": f"{base_url}/dl/{asset_name}",
                    }],
                }).encode("utf-8")
                routes["/repos/ggml-org/llama.cpp/releases/tags/b12345"] = (200, "application/json", rel_json)
                routes[f"/dl/{asset_name}"] = (200, "application/octet-stream", tgz)

                http_map = json.dumps({
                    "https://api.github.com": base_url,
                    "https://github.com": base_url,
                })
                res = run_cli(
                    env,
                    ["setup", "--rocm", "7.2", "--tag", "b12345"],
                    extra_env={"LODGER_E2E_HTTP_MAP": http_map, "LODGER_LLAMA_CPP": ""},
                )
                self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
                cur = env.data_home / "lodger" / "llama.cpp" / "current"
                self.assertTrue(cur.is_symlink())
                self.assertEqual(os.readlink(cur), "b12345-rocm")

    def test_setup_rejects_sha256_mismatch(self) -> None:
        with IsolatedEnv(profile="desktop-amd", install_llama=False) as env:
            tgz, _ = _make_tar_gz({
                "llama-b12345/llama-server": b"#!/bin/sh\nexit 0\n",
                "llama-b12345/llama-fit-params": b"#!/bin/sh\nexit 0\n",
                "llama-b12345/llama-cli": b"#!/bin/sh\nexit 0\n",
            })
            asset_name = "llama-b12345-bin-ubuntu-x64.tar.gz"
            routes: dict[str, tuple[int, str, bytes]] = {}
            with _local_asset_server(routes) as base_url:
                rel_json = json.dumps({
                    "tag_name": "b12345",
                    "draft": False,
                    "assets": [{
                        "name": asset_name,
                        "size": len(tgz),
                        "digest": "sha256:" + ("0" * 64),
                        "browser_download_url": f"{base_url}/dl/{asset_name}",
                    }],
                }).encode("utf-8")
                routes["/repos/ggml-org/llama.cpp/releases/tags/b12345"] = (200, "application/json", rel_json)
                routes[f"/dl/{asset_name}"] = (200, "application/octet-stream", tgz)

                http_map = json.dumps({
                    "https://api.github.com": base_url,
                    "https://github.com": base_url,
                })
                res = run_cli(
                    env,
                    ["setup", "--backend", "cpu", "--tag", "b12345"],
                    extra_env={"LODGER_E2E_HTTP_MAP": http_map, "LODGER_LLAMA_CPP": ""},
                )
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("SHA-256", res.stderr)
                self.assertFalse((env.data_home / "lodger" / "llama.cpp" / "current").exists())

    def test_doctor_checks_kfd_render_perms_starting_temp_cli_current_and_sw_vulkan(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            kfd = env.sysroot / "dev" / "kfd"
            render = env.sysroot / "dev" / "dri" / "renderD128"
            os.chmod(kfd, 0o000)
            os.chmod(render, 0o000)
            try:
                # 85 C >= crit(90) - COOL_UNDER(10) => triggers too_hot(starting=True) only
                env.set_temp("0000:03:00.0", 85000, 90000)
                env.set_vulkan_icd(icds={"lvp_icd.x86_64.json": "{}"})
                env.configure_shim("ldd", missing_libs={"llama-server": ["libmissing.so.1"]})
                (env.llama_bin / "llama-cli").unlink()

                # Install symlinked current setup tag
                llama_base = env.data_home / "lodger" / "llama.cpp"
                tag_dir = llama_base / "b12345-vulkan"
                shutil.copytree(env.llama_cpp / "build", tag_dir)
                (llama_base / "current").symlink_to("b12345-vulkan")

                doc = run_cli(env, ["doctor"], extra_env={"LODGER_LLAMA_CPP": ""})
                self.assertEqual(doc.returncode, 0, msg=doc.stderr)
                out = doc.stdout
                self.assertIn("MISSING library libmissing.so.1", out)
                self.assertIn("b12345-vulkan", out)
                self.assertIn("llama-cli", out)
                self.assertIn("critical temperature", out)
                self.assertTrue("renderD128" in out or "/dev/kfd" in out, msg=f"Expected /dev/kfd or renderD128 perm warning:\n{out}")
                self.assertTrue(
                    "lavapipe" in out.lower() or "software" in out.lower() or "lvp" in out.lower(),
                    msg=f"Expected software_vulkan warning in doctor:\n{out}",
                )
            finally:
                os.chmod(kfd, 0o660)
                os.chmod(render, 0o660)

    def test_service_install_writes_unit_with_flags_and_calls_systemctl(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            kf = env.root / "srv.key"
            kf.write_text("k\n", encoding="utf-8")
            env.configure_shim(
                "systemctl",
                rules=[
                    {"contains": "is-system-running", "stdout": "running\n", "returncode": 0},
                    {"contains": "FragmentPath", "stdout": "", "returncode": 0},
                    {"contains": "DropInPaths", "stdout": "", "returncode": 0},
                    {"contains": "is-active", "stdout": "active\n", "returncode": 0},
                ],
            )
            res = run_cli(
                env,
                [
                    "service", "install",
                    "--no-gpu", "--idle", "5", "--ollama",
                    "--port", "9090", "--ollama-port", "11435",
                    "--api-key-file", str(kf), "--pause", "llama-router",
                ],
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            unit = env.config_home / "systemd" / "user" / "lodger.service"
            self.assertTrue(unit.exists())
            txt = unit.read_text(encoding="utf-8")
            self.assertIn("PartOf=graphical-session.target", txt)
            for flag in ("--idle 5", "--ollama", "--port 9090", "--ollama-port 11435", "--pause llama-router"):
                self.assertIn(flag, txt)
            sc = env.shim_calls("systemctl")
            self.assertTrue(any("daemon-reload" in c["argv"] for c in sc))
            self.assertTrue(any("enable" in c["argv"] and "lodger.service" in c["argv"] for c in sc))

    def test_service_status_and_remove_not_blocked_by_broken_config(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.configure_shim(
                "systemctl",
                rules=[
                    {"contains": "is-system-running", "stdout": "running\n", "returncode": 0},
                    {"contains": "is-active", "stdout": "active\n", "returncode": 0},
                    {"contains": "is-enabled", "stdout": "enabled\n", "returncode": 0},
                ],
            )
            r_inst = run_cli(env, ["service", "install", "--no-start"])
            self.assertEqual(r_inst.returncode, 0, msg=r_inst.stderr + r_inst.stdout)
            unit = env.config_home / "systemd" / "user" / "lodger.service"
            self.assertTrue(unit.exists())

            env.write_config("= broken toml =\n")
            r_stat = run_cli(env, ["service", "status"])
            self.assertEqual(r_stat.returncode, 0, msg=r_stat.stderr + r_stat.stdout)
            r_rem = run_cli(env, ["service", "remove"])
            self.assertEqual(r_rem.returncode, 0, msg=r_rem.stderr + r_rem.stdout)
            self.assertFalse(unit.exists())

    def test_service_install_restarts_when_flags_change(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.configure_shim(
                "systemctl",
                rules=[
                    {"contains": "is-system-running", "stdout": "running\n", "returncode": 0},
                    {"contains": "FragmentPath", "stdout": "", "returncode": 0},
                    {"contains": "DropInPaths", "stdout": "", "returncode": 0},
                    {"contains": "is-active", "stdout": "active\n", "returncode": 0},
                ],
            )
            r1 = run_cli(env, ["service", "install", "--idle", "5"])
            self.assertEqual(r1.returncode, 0, msg=r1.stderr + r1.stdout)
            before = len(env.shim_calls("systemctl"))
            r2 = run_cli(env, ["service", "install", "--idle", "15"])
            self.assertEqual(r2.returncode, 0, msg=r2.stderr + r2.stdout)
            after_calls = env.shim_calls("systemctl")[before:]
            self.assertTrue(
                any("restart" in c["argv"] and "lodger.service" in c["argv"] for c in after_calls),
                msg=f"Expected systemctl restart when unit flags changed: {after_calls!r}",
            )

    def test_measure_missing_swaptotal_and_label_sanitization(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            (env.sysroot / "proc" / "meminfo").write_text(
                f"MemTotal:       {(32 * GiB) // 1024} kB\n"
                f"MemFree:        {(16 * GiB) // 1024} kB\n"
                f"MemAvailable:   {(24 * GiB) // 1024} kB\n",
                encoding="utf-8",
            )
            res = run_cli(env, ["measure", "--seconds", "0.5", "--interval", "0.2", "--label", "../../evil/label", "--quiet"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            mdirs = list(env.runs_dir().glob("*-measure-*"))
            self.assertEqual(len(mdirs), 1)
            self.assertTrue(mdirs[0].resolve().is_relative_to(env.runs_dir().resolve()))
            self.assertRegex(mdirs[0].name, r"^\d{4}-\d{2}-\d{2}-\d{6}-measure-")
            self.assertTrue((mdirs[0] / "samples.jsonl").exists())
            self.assertTrue((mdirs[0] / "summary.md").exists())

    def test_measure_does_not_wake_suspended_nvidia_card(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.set_nvml_state(init_error=999)
            res = run_cli(env, ["measure", "--seconds", "0.4", "--interval", "0.2", "--label", "nvwake", "--quiet"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            pwr = (env.sysroot / "sys" / "bus" / "pci" / "devices" / "0000:01:00.0" / "power" / "runtime_status").read_text(encoding="utf-8").strip()
            self.assertEqual(pwr, "suspended")
            self.assertTrue(list(env.runs_dir().glob("*-measure-*/samples.jsonl")))

    def test_stress_runs_without_uwsm_app_or_coredumpctl_on_path(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            shutil.rmtree(env.sysroot / "sys" / "class" / "kfd", ignore_errors=True)
            gguf = env.write_gguf("stress.gguf", name="stress-m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_cli_script({"sleep_s": 0.2, "stdout": "\n> stress ok\n\n[ 30.0 t/s ]\n"})
            for tool in ("uwsm-app", "coredumpctl"):
                p = env.shim_bin / tool
                if p.exists():
                    p.unlink()
            for bin_name, real_target in (
                ("python3", sys.executable),
                ("sh", shutil.which("sh")),
                ("env", shutil.which("env")),
                ("nice", shutil.which("nice")),
            ):
                link = env.shim_bin / bin_name
                if real_target and not link.exists():
                    link.symlink_to(real_target)

            res = run_cli(
                env,
                ["stress", "m", "--allow-gpu"],
                extra_env={"PATH": str(env.shim_bin), "XDG_CURRENT_DESKTOP": ""},
                timeout=30.0,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("PASS", res.stdout)


class TestFeature20ConfigAndEngine(unittest.TestCase):
    """Area A14 / Feature #20: config.toml serve defaults, gpu norm, reserve validation, Vulkan ICD & static build."""

    def test_config_serve_defaults_applied_to_serve(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("srv.gguf", name="srv-m", layers=4)
            env.write_models(f'[models.alpha]\nfile = "{gguf}"\nctx = 4096\n')
            port = allocate_port()
            env.write_config({"serve": {"port": port, "allow_gpu": True, "idle": 5}})

            proc = subprocess.Popen(
                [sys.executable, str(BIN_LODGER), "serve"],
                env=env.env,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            try:
                base_url = f"http://127.0.0.1:{port}"
                deadline = time.monotonic() + 6.0
                st = None
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        break
                    with contextlib.suppress(OSError):
                        code, _, body = http_json(base_url, "/lodger/status", timeout=1.0)
                        if code == 200 and isinstance(body, dict) and (body.get("ready") or body.get("where") == "asleep"):
                            st = body
                            break
                    time.sleep(0.15)
                if st is None:
                    self.fail(f"lodger serve did not honor [serve] port={port} from config.toml (rc={proc.poll()})")
                self.assertEqual(st.get("where"), "asleep")
                ccode, _, _ = http_json(
                    base_url,
                    "/v1/chat/completions",
                    body={"model": "alpha", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(ccode, 200)
                st2 = http_json(base_url, "/lodger/status")[2]
                self.assertEqual(st2.get("where"), "card")
            finally:
                if proc.poll() is None:
                    with contextlib.suppress(OSError):
                        proc.send_signal(signal.SIGTERM)
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        with contextlib.suppress(OSError):
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        proc.wait(timeout=3.0)
                if proc.stdout:
                    proc.stdout.close()

    def test_config_gpu_normalization_short_uppercase(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.write_config({"gpu": "  03:00.0  "})
            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            self.assertIn('setting: gpu = "0000:03:00.0"', doc.stdout)
            self.assertIn("0000:03:00.0", doc.stdout)
            self.assertIn("<- lodger uses this one", doc.stdout)

    def test_config_validates_desktop_reserve_mib_le_max(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.write_config({"desktop_reserve_mib": 4096, "desktop_reserve_max_mib": 2048})

            plan = run_cli(env, ["plan", "m"])
            self.assertNotEqual(plan.returncode, 0)
            self.assertIn("desktop_reserve", plan.stderr)

    def test_engine_vulkan_icd_disambiguation_radv_vs_amdvlk(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            gguf = env.write_gguf("radv.gguf", name="radv-m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_vulkan_icd(
                icds={
                    "radeon_icd.x86_64.json": {"file_format_version": "1.0.0", "ICD": {"library_path": "/usr/lib/libvulkan_radeon.so"}},
                    "amd_icd64.json": {"file_format_version": "1.0.0", "ICD": {"library_path": "/usr/lib/amdvlk64.so"}},
                }
            )

            plan = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            calls = env.fit_params_calls()
            self.assertTrue(calls)
            cenv = calls[-1]["env"]
            radv_selected = (
                "radeon_icd" in (cenv.get("VK_ICD_FILENAMES") or "")
                or "radeon_icd" in (cenv.get("VK_DRIVER_FILES") or "")
                or "amdvlk" in (cenv.get("VK_LOADER_DRIVERS_DISABLE") or "").lower()
                or "radv" in (cenv.get("VK_LOADER_DRIVERS_SELECT") or "").lower()
            )
            self.assertTrue(radv_selected, msg=f"Expected Vulkan ICD disambiguation preferring RADV over AMDVLK: {cenv!r}")

    def test_engine_static_build_detection(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            env.install_llama_build(backends=("vulkan",), static_build=True)
            _write_static_elf64(env.llama_bin / "llama-server", b"ggml_backend_vk_reg\x00")
            gguf = env.write_gguf("stat.gguf", name="stat-m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')

            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            self.assertNotIn("this llama.cpp build has no graphics backend", doc.stdout)
            self.assertIn("graphics backends: vulkan", doc.stdout)

            plan = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            self.assertIn("graphics card:", plan.stdout)


if __name__ == "__main__":
    unittest.main()
