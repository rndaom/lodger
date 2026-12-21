"""Tier 3 opaque-box cross-feature pairwise E2E tests for lodger (28 tests)."""
from __future__ import annotations

import base64
import contextlib
import datetime
import hashlib
import http.server
import io
import json
import os
import platform
import shlex
import shutil
import socket
import struct
import tarfile
import threading
import time
import unittest
from typing import Any, Callable

from tests.e2e.harness import (
    IsolatedEnv,
    ServeProcess,
    allocate_port,
    http_json,
    http_ndjson,
    http_raw,
    http_sse,
    run_cli,
)

MIB = 1 << 20
GIB = 1 << 30


def _wait_until(pred: Callable[[], Any], *, timeout: float = 10.0, interval: float = 0.15) -> Any:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = pred()
        if last:
            return last
        time.sleep(interval)
    return last


def _parse_http_raw(raw: bytes) -> tuple[int, dict[str, str], bytes]:
    head, _, body = raw.partition(b"\r\n\r\n")
    lines = head.decode("utf-8", errors="replace").split("\r\n")
    status = int(lines[0].split(" ", 2)[1]) if lines and len(lines[0].split(" ")) >= 2 else 0
    hdrs: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            hdrs[k.strip().lower()] = v.strip()
    return status, hdrs, body


def _make_tgz_bytes(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for arcname, data in files.items():
            info = tarfile.TarInfo(name=arcname)
            info.size = len(data)
            info.mode = 0o755 if "/bin/" in arcname or arcname.endswith(("llama-server", "llama-fit-params", "llama-cli")) else 0o644
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _minimal_gguf_bytes(*, name: str = "pick-model", layers: int = 4, ctx_train: int = 131072) -> bytes:
    def kv_str(k: str, v: str) -> bytes:
        kb = k.encode("utf-8")
        vb = v.encode("utf-8")
        return struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb

    def kv_u32(k: str, v: int) -> bytes:
        kb = k.encode("utf-8")
        return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, v)

    kv_pairs = [
        kv_u32("general.alignment", 32),
        kv_str("general.architecture", "llama"),
        kv_str("general.name", name),
        kv_u32("general.file_type", 2),
        kv_u32("llama.block_count", layers),
        kv_u32("llama.context_length", ctx_train),
    ]
    tensors: list[tuple[str, tuple[int, ...], int, int]] = [("token_embd.weight", (256, 256), 2, 0)]
    offset = 0
    t_names = ["token_embd.weight"]
    for i in range(layers):
        for suffix in ("attn_q.weight", "attn_k.weight", "attn_v.weight", "ffn_gate.weight"):
            t_names.append(f"blk.{i}.{suffix}")
    t_names.append("output.weight")
    tensors = []
    for tname in t_names:
        tensors.append((tname, (256, 256), 2, offset))
        offset += (256 * 256 // 32) * 18

    buf = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv_pairs)))
    for item in kv_pairs:
        buf += item
    for tname, dims, kind, off in tensors:
        nb = tname.encode("utf-8")
        buf += struct.pack("<Q", len(nb)) + nb
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", kind, off)
    pad = (32 - (len(buf) % 32)) % 32
    buf += b"\x00" * pad
    buf += b"\x00" * 1024
    return bytes(buf)


class _MockHTTPServer:
    def __init__(self, handler_cls: type[http.server.BaseHTTPRequestHandler]) -> None:
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.port = int(self.httpd.server_address[1])
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> _MockHTTPServer:
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=3.0)


def _sse_json_events(events: list[tuple[str | None, str]]) -> list[tuple[str | None, dict[str, Any]]]:
    out: list[tuple[str | None, dict[str, Any]]] = []
    for ev_name, data in events:
        if ev_name == ":" or data == "[DONE]":
            continue
        with contextlib.suppress(ValueError):
            obj = json.loads(data)
            if isinstance(obj, dict):
                out.append((ev_name, obj))
    return out


class Tier3PairwiseTests(unittest.TestCase):
    # =========================================================================
    # Planning, Catalog, Reserve, Fence, Hardware & Tooling (14 Tests)
    # =========================================================================

    def test_group01_ectx_q8_kv_fallback_beside_llama_cache_ram(self) -> None:
        """Group 1: e.ctx + q8_0 KV fallback + beside_llama calibration + cache_ram_mib."""
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            env.set_vram_used("0000:03:00.0", 11 * GIB)  # 5 GiB free; floor=2 GiB -> 3 GiB budget
            env.set_meminfo(16 * GIB, 12 * GIB)  # ram_keep=4 GiB -> 8 GiB budget
            env.write_config({"desktop_reserve_mib": 1024})

            gguf = env.write_gguf("dense_q8.gguf", arch="llama", name="dense-q8", layers=8, cols=8192, rows=16384, quant_type=2)
            mmproj = env.write_mmproj("mmproj.gguf", width=1152, ffn=4304, heads=16, image_size=768, patch_size=16, spatial_merge_size=2)

            cal_path = env.runs_dir() / "calibration.jsonl"
            cal_path.parent.mkdir(parents=True, exist_ok=True)
            cal_rows = [
                {
                    "llama_gpu_est": 3000 * MIB,
                    "beside_llama": 600 * MIB,
                    "gpu_real": 3800 * MIB,
                    "pci": "0000:03:00.0",
                    "backend": "vulkan",
                }
                for _ in range(2)
            ]
            cal_path.write_text("\n".join(json.dumps(r) for r in cal_rows) + "\n", encoding="utf-8")

            env.set_fit_params_script([
                {"device": "Vulkan0", "ctx": 32768, "contains": "--cache-type-k q8_0", "model_mib": 1200, "context_mib": 350, "compute_mib": 128},
                {"device": "Vulkan0", "ctx": 32768, "model_mib": 2300, "context_mib": 2100, "compute_mib": 200},
                {"device": "Host", "ctx": 32768, "contains": "--cache-type-k q8_0", "model_mib": 0, "context_mib": 350, "compute_mib": 150},
                {"device": "Host", "ctx": 32768, "model_mib": 0, "context_mib": 2100, "compute_mib": 150},
                {"device": "Host", "model_mib": 0, "context_mib": 300, "compute_mib": 150},
            ])
            env.write_models(f'[models.m1]\nfile = "{gguf}"\nmmproj = "{mmproj}"\nctx = 32768\nflash-attn = "on"\n')
            env.set_llama_server_scenarios([{"responses": [{"text": "ok"}]}])

            plan_res = run_cli(env, ["plan", "m1", "--allow-gpu"])
            self.assertEqual(plan_res.returncode, 0, msg=plan_res.stderr + plan_res.stdout)
            self.assertIn("328 MiB", plan_res.stdout)
            self.assertIn("context 32768 words", plan_res.stdout)
            self.assertNotIn("Graphics card not used", plan_res.stdout)

            fit_calls = env.fit_params_calls()
            self.assertTrue(
                any(c["ctx"] == 32768 and "--cache-type-k" in c["argv"] and "q8_0" in c["argv"] for c in fit_calls),
                msg=f"Expected q8_0 KV fallback probe at ctx=32768; calls={fit_calls}",
            )

            run_res = run_cli(env, ["run", "m1", "--allow-gpu", "--prompt", "hello"])
            self.assertEqual(run_res.returncode, 0, msg=run_res.stderr + run_res.stdout)
            cal_last = env.read_calibration()[-1]
            self.assertEqual(cal_last["ctx"], 32768)
            self.assertGreater(cal_last["beside_llama"], 0)
            self.assertEqual(cal_last["pci"], "0000:03:00.0")
            self.assertEqual(cal_last["backend"], "vulkan")
            self.assertGreater(cal_last["ram_cap"], cal_last["ram_anon_est"])

            with ServeProcess(env, ["--allow-gpu"]) as srv:
                code, _, resp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m1", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(resp["choices"][0]["message"]["content"], "ok")
                parsed = env.llama_server_calls()[0]["parsed"]
                self.assertEqual(parsed.get("-c"), "32768")
                self.assertEqual(parsed.get("--cache-type-k"), "q8_0")
                self.assertGreater(int(parsed.get("--cache-ram", "0")), 1024)

    def test_group02_auto_moe_cache_post_device_check_and_n_cpu_moe_all(self) -> None:
        """Group 2: auto_moe_cache post-device_check re-evaluation + n_cpu_moe == L leftover VRAM + calibration."""
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            env.set_vram_used("0000:03:00.0", 8 * GIB)  # 8 GiB free; floor=2 GiB -> 6 GiB budget
            moe = env.write_gguf("moe.gguf", arch="qwen3moe", name="moe-pair", layers=8, experts=8, expert_used=2, cols=8192, rows=16384, quant_type=2)
            env.write_models(f'[models.moe]\nfile = "{moe}"\nctx = 8192\n')

            env.set_fit_params_script([
                {"device": "Vulkan0", "ngl": "9", "contains": "-ncmoe 2", "model_mib": 5900, "context_mib": 512, "compute_mib": 256},
                {"device": "Vulkan0", "ngl": "9", "contains": "-ncmoe 3", "model_mib": 5900, "context_mib": 512, "compute_mib": 256},
                {"device": "Vulkan0", "ngl": "9", "contains": "-ncmoe 4", "model_mib": 5900, "context_mib": 512, "compute_mib": 256},
                {"device": "Vulkan0", "ngl": "9", "contains": "-ncmoe 5", "model_mib": 5900, "context_mib": 512, "compute_mib": 256},
                {"device": "Vulkan0", "ngl": "9", "contains": "-ncmoe 6", "model_mib": 5900, "context_mib": 512, "compute_mib": 256},
                {"device": "Vulkan0", "ngl": "9", "contains": "-ncmoe 8", "model_mib": 1800, "context_mib": 300, "compute_mib": 200},
                {"device": "Vulkan0", "model_mib": 2900, "context_mib": 300, "compute_mib": 200},
                {"device": "Host", "model_mib": 0, "context_mib": 300, "compute_mib": 128},
            ])

            plan_mid = run_cli(env, ["plan", "moe", "--allow-gpu"])
            self.assertEqual(plan_mid.returncode, 0, msg=plan_mid.stderr + plan_mid.stdout)
            self.assertIn("8 of 8 layers", plan_mid.stdout)
            self.assertIn("8192", plan_mid.stdout)
            self.assertIn("--moe-cache-mib", plan_mid.stdout)
            vk_calls = [c for c in env.fit_params_calls() if c["device"] == "Vulkan0"]
            self.assertGreaterEqual(len(vk_calls), 2, msg="Expected device_check re-probe after shrink")

            run_res = run_cli(env, ["run", "moe", "--allow-gpu", "--prompt", "hi"])
            self.assertEqual(run_res.returncode, 0, msg=run_res.stderr + run_res.stdout)
            cli_argv = env.llama_cli_calls()[-1]["argv"]
            self.assertIn("--moe-cache-mib", cli_argv)
            self.assertIn("-ncmoe", cli_argv)
            cache_mib = int(cli_argv[cli_argv.index("--moe-cache-mib") + 1])
            self.assertGreaterEqual(env.read_calibration()[-1]["beside_llama"], cache_mib * MIB)

            # Tighten VRAM so n_cpu_moe == L (all 8 layers' experts in RAM) with ~274 MiB leftover VRAM (>= 216 MiB min_moe_cache)
            env.set_vram_used("0000:03:00.0", 11200 * MIB)
            plan_all_cpu = run_cli(env, ["plan", "moe", "--allow-gpu"])
            self.assertEqual(plan_all_cpu.returncode, 0, msg=plan_all_cpu.stderr + plan_all_cpu.stdout)
            self.assertIn("-ncmoe 8", plan_all_cpu.stdout)
            self.assertIn("experts of 0 of 8 layers", plan_all_cpu.stdout)
            self.assertIn("experts of 0 layers", plan_all_cpu.stdout)
            self.assertIn("other 8 layers stay in RAM", plan_all_cpu.stdout)
            self.assertIn("--moe-cache-mib", plan_all_cpu.stdout)

    def test_group03a_inkling2_loop_partial_ngl_n_cpu_ffn_and_ctx_checkpoints(self) -> None:
        """Group 3a: inkling2_loop logical -ngl + --n-cpu-ffn dense offload + --ctx-checkpoints tight-RAM cap."""
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            env.set_vram_used("0000:03:00.0", 11 * GIB)  # 5 GiB free -> 3 GiB vram_budget
            env.set_meminfo(8 * GIB, 5600 * MIB)  # ram_keep=4 GiB -> 1600 MiB ram_budget
            looped = env.write_gguf(
                "loop.gguf",
                arch="inkling2_loop",
                name="inkling-loop",
                layers=8,
                loop_start=2,
                loop_end=6,
                loop_count=3,
                swa_window=1024,
                swa_pattern=2,
                cols=4096,
                rows=8192,
                quant_type=2,
            )
            dense = env.write_gguf("dense_ffn.gguf", arch="llama", name="dense-ffn", layers=8, cols=8192, rows=16384, quant_type=2)
            env.set_fit_params_script([
                {"device": "Host", "context_mib": 400, "compute_mib": 128},
                {"device": "Vulkan0", "model_mib": 1800, "context_mib": 300, "compute_mib": 128},
            ])
            env.write_models(f'[models.looped]\nfile = "{looped}"\nctx = 8192\n[models.dense]\nfile = "{dense}"\nctx = 8192\n')
            env.set_llama_server_scenarios([{"responses": [{"text": "loop ok"}]}, {"responses": [{"text": "dense ok"}]}])

            p_loop = run_cli(env, ["plan", "looped", "--allow-gpu"])
            self.assertEqual(p_loop.returncode, 0, msg=p_loop.stderr + p_loop.stdout)
            p_dense = run_cli(env, ["plan", "dense", "--allow-gpu"])
            self.assertEqual(p_dense.returncode, 0, msg=p_dense.stderr + p_dense.stdout)

            with ServeProcess(env, ["--allow-gpu"]) as srv:
                c1, _, r1 = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "looped", "stream": False, "messages": [{"role": "user", "content": "1"}]},
                )
                self.assertEqual(c1, 200)
                self.assertEqual(r1["choices"][0]["message"]["content"], "loop ok")

                c2, _, r2 = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "dense", "stream": False, "messages": [{"role": "user", "content": "2"}]},
                )
                self.assertEqual(c2, 200)
                self.assertEqual(r2["choices"][0]["message"]["content"], "dense ok")

            calls = env.llama_server_calls()
            self.assertEqual(len(calls), 2)
            loop_parsed = calls[0]["parsed"]
            self.assertGreater(int(loop_parsed.get("-ngl", "0")), 9)  # logical looped layers > physical 8 + output
            ckpt_val = int(loop_parsed.get("--ctx-checkpoints", "32"))
            self.assertGreater(ckpt_val, 0)
            self.assertLess(ckpt_val, 32)

            dense_parsed = calls[1]["parsed"]
            self.assertEqual(dense_parsed.get("-ngl"), "9")
            n_cpu_ffn = int(dense_parsed.get("--n-cpu-ffn") or dense_parsed.get("-ncffn") or "0")
            self.assertGreater(n_cpu_ffn, 0)

    def test_group03b_gemma4_shared_kv_per_layer_embd_and_nextn_mtp(self) -> None:
        """Group 3b: gemma4 shared/asymmetric KV + per_layer_token_embd CPU placement + nextn MTP."""
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            env.set_vram_used("0000:03:00.0", 11 * GIB)  # 5 GiB free -> 3 GiB budget
            env.set_meminfo(32 * GIB, 24 * GIB)

            gemma4 = env.write_gguf(
                "gemma4.gguf",
                arch="gemma4",
                name="gemma4-test",
                layers=8,
                swa_window=1024,
                swa_pattern=4,
                shared_kv_layers=4,
                key_length=512,
                key_length_swa=256,
                value_length=512,
                value_length_swa=256,
                per_layer_token_embd=True,
                cols=4096,
                rows=8192,
                extra_tensors=[("per_layer_token_embd.weight", [32768, 65536], 2)],  # ~1.125 GiB
            )
            nextn = env.write_gguf("nextn.gguf", arch="deepseek2", name="nextn-test", layers=8, nextn_predict_layers=1, cols=8192, rows=16384, quant_type=2)
            env.set_fit_params_script([
                {"device": "Host", "contains": "gemma4.gguf", "ctx": 8192, "model_mib": 0, "context_mib": 1600, "compute_mib": 100},
                {"device": "Host", "contains": "gemma4.gguf", "ctx": 4096, "model_mib": 0, "context_mib": 900, "compute_mib": 100},
                {"device": "Host", "contains": "gemma4.gguf", "ctx": 1792, "model_mib": 0, "context_mib": 500, "compute_mib": 100},
                {"device": "Host", "contains": "gemma4.gguf", "model_mib": 0, "context_mib": 300, "compute_mib": 100},
                {"device": "Vulkan0", "contains": "gemma4.gguf", "ngl": "9", "model_mib": 600, "context_mib": 1600, "compute_mib": 100},
                {"device": "Vulkan0", "contains": "gemma4.gguf", "ngl": "5", "model_mib": 320, "context_mib": 0, "compute_mib": 100},
                {"device": "Host", "context_mib": 256, "compute_mib": 128},
                {"device": "Vulkan0", "model_mib": 900, "context_mib": 256, "compute_mib": 128},
            ])
            env.write_models(f'[models.gemma4]\nfile = "{gemma4}"\nctx = 8192\n[models.nextn]\nfile = "{nextn}"\nctx = 8192\nspec-type = " draft-mtp "\n')

            p_gemma = run_cli(env, ["plan", "gemma4", "--allow-gpu"])
            self.assertEqual(p_gemma.returncode, 0, msg=p_gemma.stderr + p_gemma.stdout)
            self.assertIn("Everything fits on the graphics card", p_gemma.stdout)

            # Under 1 GiB VRAM budget, shared_kv_layers=4 gives layers 4..7 zero KV cost so 4 of 8 layers fit
            env.set_vram_used("0000:03:00.0", 13 * GIB)
            p_gemma_tight = run_cli(env, ["plan", "gemma4", "--allow-gpu"])
            self.assertEqual(p_gemma_tight.returncode, 0, msg=p_gemma_tight.stderr + p_gemma_tight.stdout)
            self.assertIn("4 of 8 layers", p_gemma_tight.stdout)
            self.assertIn("-ngl 5", p_gemma_tight.stdout)

            env.set_vram_used("0000:03:00.0", 12 * GIB)
            p_nextn = run_cli(env, ["plan", "nextn", "--allow-gpu"])
            self.assertEqual(p_nextn.returncode, 0, msg=p_nextn.stderr + p_nextn.stdout)
            self.assertIn("Multi-token prediction drafting", p_nextn.stdout)
            self.assertIn("of 8 layers", p_nextn.stdout)
            self.assertNotIn("processor only", p_nextn.stdout)

            r_nextn = run_cli(env, ["run", "nextn", "--allow-gpu", "--prompt", "hi"])
            self.assertEqual(r_nextn.returncode, 0, msg=r_nextn.stderr + r_nextn.stdout)
            cli_argv = env.llama_cli_calls()[-1]["argv"]
            self.assertIn("--spec-type", cli_argv)
            self.assertGreater(env.read_calibration()[-1]["beside_llama"], 0)

    def test_group04_catalog_symlinks_opposing_bools_ignore_lora_mmproj_pi(self) -> None:
        """Group 4: catalog symlinks/dedup + opposing bools + basename ignore + LoRA filter + mmproj + lodger pi."""
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            real_dir = env.models / "real_dir"
            scan_dir = env.models / "scan_dir"
            real_dir.mkdir(parents=True, exist_ok=True)
            scan_dir.mkdir(parents=True, exist_ok=True)

            vis = env.write_gguf("real_dir/vis.gguf", name="vis-model", layers=4)
            mmproj = env.write_mmproj("real_dir/mmproj.gguf")
            env.write_gguf("scan_dir/sub/skipme.gguf", name="skipme", layers=4)
            env.write_lora("scan_dir/adapter.gguf", layers=4)
            (env.models / "link_dir").symlink_to(real_dir)
            (scan_dir / "nested_link").symlink_to(real_dir)

            env.write_config({"extras": {"pi": True}})
            env.write_models(
                "\n".join([
                    f'folders = ["{scan_dir}", "{env.models / "link_dir"}"]',
                    'ignore = ["skipme.gguf"]',
                    "",
                    "[defaults]",
                    "no-repack = true",
                    "no-mmap = true",
                    "mmproj-offload = true",
                    "",
                    "[models.vis]",
                    f'file = "{vis}"',
                    f'mmproj = "{mmproj}"',
                    "repack = true",
                    "mmap = true",
                    "no-mmproj-offload = true",
                    "ctx = 4096",
                ])
                + "\n"
            )
            env.set_llama_server_scenarios([{"responses": [{"text": "vision ok"}]}])

            with ServeProcess(env) as srv:
                code, _, models_body = http_json(srv.base_url, "/v1/models")
                self.assertEqual(code, 200)
                ids = [m["id"] for m in models_body["data"]]
                self.assertEqual(ids, ["vis"])
                self.assertIs(models_body["data"][0]["vision"], True)

                argv = env.llama_server_calls()[0]["argv"]
                self.assertIn("--repack", argv)
                self.assertIn("--mmap", argv)
                self.assertIn("--no-mmproj-offload", argv)
                self.assertNotIn("--no-repack", argv)
                self.assertNotIn("--no-mmap", argv)
                self.assertNotIn("--mmproj-offload", argv)

                pi_res = run_cli(env, ["pi", "--port", str(srv.port), "--version"])
                self.assertEqual(pi_res.returncode, 0, msg=pi_res.stderr + pi_res.stdout)
                pi_models = json.loads((env.pi_dir / "models.json").read_text(encoding="utf-8"))
                self.assertEqual(pi_models["providers"]["lodger"]["baseUrl"], f"http://127.0.0.1:{srv.port}/v1")
                self.assertEqual(pi_models["providers"]["lodger"]["models"][0]["id"], "vis")
                self.assertEqual(pi_models["providers"]["lodger"]["models"][0]["input"], ["text", "image"])
                self.assertEqual(env.shim_calls("pi")[-1]["argv"], ["--version"])

    def test_group09_config_serve_defaults_sighup_reload_doctor_service_cli(self) -> None:
        """Group 9: config.toml serve defaults + SIGHUP reload + doctor + service + status/reload/unload CLI."""
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            port = allocate_port()
            ollama_port = allocate_port()
            m1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            m2 = env.write_gguf("m2.gguf", name="m2", layers=4)
            m3 = env.write_gguf("m3.gguf", name="m3", layers=4)
            env.write_models(f'[models.m2]\nfile = "{m2}"\nctx = 4096\n[models.m1]\nfile = "{m1}"\nctx = 4096\n')
            env.write_config({
                "ollama": True,
                "serve": {
                    "port": port,
                    "ollama_port": ollama_port,
                    "idle": 5,
                    "allow_gpu": False,
                    "threads": 3,
                    "leave_gpu": 256,
                    "default": "m1",
                },
            })
            env.configure_shim(
                "systemctl",
                system_running="running",
                unit_show="active\nenabled",
                is_active_rc=0,
                is_enabled="enabled",
                is_enabled_rc=0,
                rules=[{"contains": "is-active", "stdout": "active\n", "returncode": 0}],
            )
            env.set_llama_server_scenarios([{"responses": [{"text": "ok", "repeat": True}]}])

            svc_res = run_cli(env, ["service", "install", "--port", str(port), "--ollama", "--ollama-port", str(ollama_port), "--no-start"])
            self.assertEqual(svc_res.returncode, 0, msg=svc_res.stderr + svc_res.stdout)
            unit_file = env.config_home / "systemd" / "user" / "lodger.service"
            self.assertTrue(unit_file.exists())
            unit_txt = unit_file.read_text(encoding="utf-8")
            self.assertIn(f"--port {port}", unit_txt)
            self.assertIn("--ollama", unit_txt)
            self.assertIn(f"--ollama-port {ollama_port}", unit_txt)
            self.assertIn("PartOf=graphical-session.target", unit_txt)

            with ServeProcess(env, port=port, ollama=False) as srv:
                st = srv.status()
                self.assertEqual(st["where"], "asleep")
                self.assertEqual(st["default"], "m1")

                ocode, _, _ = http_json(f"http://127.0.0.1:{ollama_port}", "/api/tags")
                self.assertEqual(ocode, 200)

                doc_res = run_cli(env, ["doctor"])
                self.assertEqual(doc_res.returncode, 0, msg=doc_res.stderr)
                self.assertIn(f"127.0.0.1:{port}", doc_res.stdout)
                self.assertIn(f"127.0.0.1:{ollama_port}", doc_res.stdout)

                c1, _, _ = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m1", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(c1, 200)
                self.assertEqual(env.llama_server_calls()[0]["parsed"].get("-t"), "3")

                env.write_config({
                    "ollama": True,
                    "serve": {
                        "port": port,
                        "ollama_port": ollama_port,
                        "idle": 5,
                        "allow_gpu": False,
                        "threads": 4,
                        "leave_gpu": 256,
                        "default": "m2",
                    },
                })
                env.write_models(f'[models.m2]\nfile = "{m2}"\nctx = 4096\n[models.m1]\nfile = "{m1}"\nctx = 4096\n[models.m3]\nfile = "{m3}"\nctx = 4096\n')
                srv.sighup()
                seen_m3 = _wait_until(
                    lambda: "m3" in [m["id"] for m in http_json(srv.base_url, "/v1/models")[2]["data"]],
                    timeout=8.0,
                )
                self.assertTrue(seen_m3, msg="SIGHUP did not reload models.toml")
                self.assertEqual(srv.status()["default"], "m2")

                st_cli = run_cli(env, ["status", "--port", str(port)])
                self.assertEqual(st_cli.returncode, 0, msg=st_cli.stderr + st_cli.stdout)
                rel_cli = run_cli(env, ["reload", "--port", str(port)])
                self.assertEqual(rel_cli.returncode, 0, msg=rel_cli.stderr + rel_cli.stdout)
                unl_cli = run_cli(env, ["unload", "--port", str(port)])
                self.assertEqual(unl_cli.returncode, 0, msg=unl_cli.stderr + unl_cli.stdout)
                self.assertEqual(srv.status()["where"], "asleep")

    def test_group10_apu_carveout_model_gtt_battery_and_reserve(self) -> None:
        """Group 10: APU UMA carve-out + model_gtt calibration + discharging battery precedence + reserve."""
        with IsolatedEnv(profile="laptop-apu", backends=("vulkan",)) as env:
            pci = "0000:c4:00.0"
            dev_dir = env.sysroot / "sys" / "bus" / "pci" / "devices" / pci
            (dev_dir / "mem_info_vram_total").write_text(f"{4 * GIB}\n", encoding="utf-8")
            (dev_dir / "mem_info_vram_used").write_text(f"{512 * MIB}\n", encoding="utf-8")
            (dev_dir / "mem_info_gtt_total").write_text(f"{16 * GIB}\n", encoding="utf-8")
            (dev_dir / "mem_info_gtt_used").write_text(f"{3 * GIB}\n", encoding="utf-8")
            env.set_meminfo(32 * GIB, 20 * GIB)
            env.set_power_source(1, "Discharging", ac_name="ACAD", bat_name="BAT1")
            env.write_config({"gpu_on_battery": False})

            now_min = int(time.time() // 60)
            notes = {str(now_min - 80 + i): [500 * MIB, 500 * MIB] for i in range(70)}
            for i in range(10, 20):
                notes[str(now_min - 80 + i)] = [500 * MIB, 2548 * MIB]
            notes_path = env.runs_dir() / f"desktop-{pci}.json"
            notes_path.parent.mkdir(parents=True, exist_ok=True)
            notes_path.write_text(json.dumps(notes), encoding="utf-8")

            apu_m = env.write_gguf("apu.gguf", name="apu-m", layers=4)
            env.write_models(f'[models.apu]\nfile = "{apu_m}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {
                    "fdinfo": {
                        "fd": 900,
                        "dri_node": "/dev/dri/renderD128",
                        "kv": {
                            "drm-driver": "amdgpu",
                            "drm-pdev": pci,
                            "drm-client-id": "77",
                            "drm-resident-vram": "512 MiB",
                            "drm-resident-gtt": "2048 MiB",
                            "drm-engine-gfx": "100 ns",
                        },
                    },
                    "responses": [{"text": "apu ok"}],
                }
            ])

            doc_res = run_cli(env, ["doctor"])
            self.assertEqual(doc_res.returncode, 0, msg=doc_res.stderr)
            low_doc = doc_res.stdout.lower()
            self.assertIn("on battery", low_doc)
            self.assertIn("acad online", low_doc)
            self.assertIn("can borrow 16.5 gib", low_doc)
            self.assertIn("left free for your desktop: 2.0 gib", low_doc)

            plan_res = run_cli(env, ["plan", "apu", "--allow-gpu"])
            self.assertEqual(plan_res.returncode, 0, msg=plan_res.stderr + plan_res.stdout)
            self.assertIn("4 of 4 layers", plan_res.stdout)
            self.assertIn("shared by the processor and its built-in graphics", plan_res.stdout)

            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual(srv.status()["where"], "card")
                desktop_notes = _wait_until(
                    lambda: (env.read_desktop_reserve(pci) if str(int(time.time() // 60)) in env.read_desktop_reserve(pci) else None),
                    timeout=5.0,
                )
                self.assertTrue(desktop_notes, msg="monitor() did not record desktop reserve note")
                latest_key = str(max(int(k) for k in desktop_notes))
                self.assertEqual(desktop_notes[latest_key][0], 1 * GIB)

            run_res = run_cli(env, ["run", "apu", "--allow-gpu", "--prompt", "hi"])
            self.assertEqual(run_res.returncode, 0, msg=run_res.stderr + run_res.stdout)
            cal_last = env.read_calibration()[-1]
            self.assertEqual(cal_last["pci"], pci)
            self.assertEqual(cal_last["backend"], "vulkan")

    def test_group11_nvidia_nvml_dual_context_hidepid_runtime_status_card_settled(self) -> None:
        """Group 11: NVIDIA NVML dual-context without double-count + hidepid + runtime_status + card_settled."""
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            pci = "0000:01:00.0"
            env.write_config({"wake_gpu": False, "gpu_on_battery": True})
            nv = env.write_gguf("nv.gguf", name="nv-m", layers=4)
            env.write_models(f'[models.nv]\nfile = "{nv}"\nctx = 4096\n')
            env.set_fit_params_script([
                {"device": "CUDA0", "model_mib": 512, "context_mib": 128, "compute_mib": 64},
                {"device": "Host", "model_mib": 0, "context_mib": 128, "compute_mib": 64},
            ])
            env.set_llama_server_scenarios([{"responses": [{"text": "nv-ok", "repeat": True}]}])

            doc_sleep = run_cli(env, ["doctor"])
            self.assertEqual(doc_sleep.returncode, 0, msg=doc_sleep.stderr)
            self.assertIn("not read (the card is asleep", doc_sleep.stdout)

            plan_sleep = run_cli(env, ["plan", "nv", "--allow-gpu"])
            self.assertEqual(plan_sleep.returncode, 0, msg=plan_sleep.stderr + plan_sleep.stdout)
            self.assertIn("asleep", plan_sleep.stdout)
            self.assertIn("processor only", plan_sleep.stdout)

            env.set_power_state(pci, "active", control="auto")
            env.set_power_source(1, "Charging")
            env.set_nvml_state(
                pci=pci,
                total=8 * GIB,
                used=2 * GIB,
                compute_procs={88001: 400 * MIB},
                graphics_procs={88001: 400 * MIB},
            )

            meas_res = run_cli(env, ["measure", "--seconds", "0.8", "--interval", "0.3", "--quiet"])
            self.assertEqual(meas_res.returncode, 0, msg=meas_res.stderr + meas_res.stdout)
            meas_dirs = [p for p in env.runs_dir().iterdir() if p.is_dir() and "measure" in p.name]
            self.assertTrue(meas_dirs)
            samples = [json.loads(line) for line in (meas_dirs[-1] / "samples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertTrue(samples)
            app_vrams = [ap["vram"] for s in samples for ap in s["apps"].values()]
            self.assertIn(400 * MIB, app_vrams)
            self.assertNotIn(800 * MIB, app_vrams)

            with ServeProcess(env, ["--allow-gpu", "--idle", "10"]) as srv:
                time.sleep(6.5)  # allow decide_ctx() + monitor() initial 1s sleep + SETTLE_SECONDS (4.5s)
                t0 = time.monotonic()
                code, _, resp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "nv", "stream": False, "messages": [{"role": "user", "content": "wake"}]},
                )
                t_wake = time.monotonic() - t0
                self.assertEqual(code, 200)
                self.assertEqual(resp["choices"][0]["message"]["content"], "nv-ok")
                self.assertEqual(srv.status()["where"], "card")
                self.assertEqual(env.llama_server_calls()[0]["parsed"].get("--device"), "CUDA0")
                self.assertLess(t_wake, 4.0, msg=f"card_settled() did not skip settle() wait on NVIDIA (t_wake={t_wake:.2f}s)")

                env.set_nvml_state(
                    pci=pci,
                    total=8 * GIB,
                    used=3 * GIB,
                    compute_procs={88001: 1100 * MIB},
                    graphics_procs={88001: 1100 * MIB},
                )
                moved = _wait_until(lambda: srv.status()["where"] == "processor", timeout=8.0, interval=0.2)
                self.assertTrue(moved, msg=f"Dual-context hidepid growth did not trigger offload; status={srv.status()}")
                off_msg = srv.status().get("off_card") or ""
                self.assertIn("700 MiB", off_msg)
                self.assertNotIn("1400 MiB", off_msg)

    def test_group12_intel_arc_xe_fdinfo_per_engine_neighbors_pruning_active_file(self) -> None:
        """Group 12: Intel Arc/xe + fdinfo per-engine deltas + Neighbors pruning on exit + cgroup active_file exclusion."""
        with IsolatedEnv(profile="desktop-arc", backends=("vulkan",)) as env:
            env.set_meminfo(16 * GIB, 14 * GIB)
            proc_self_cg = env.sysroot / "proc" / "self" / "cgroup"
            proc_self_cg.parent.mkdir(parents=True, exist_ok=True)
            proc_self_cg.write_text("0::/user.slice/user-1000.slice/session-1.scope\n", encoding="utf-8")

            cg_dir = env.sysroot / "sys" / "fs" / "cgroup" / "user.slice" / "user-1000.slice"
            cg_dir.mkdir(parents=True, exist_ok=True)
            (cg_dir / "memory.max").write_text(f"{16 * GIB}\n", encoding="utf-8")
            (cg_dir / "memory.current").write_text(f"{12 * GIB}\n", encoding="utf-8")
            (cg_dir / "memory.stat").write_text(
                f"inactive_file {4 * GIB}\nfile_dirty {1 * GIB}\nactive_file {3 * GIB}\n",
                encoding="utf-8",
            )

            igpu = env.sysroot / "sys" / "bus" / "pci" / "devices" / "0000:00:02.0"
            (igpu / "power").mkdir(parents=True, exist_ok=True)
            (igpu / "drm" / "card1").mkdir(parents=True, exist_ok=True)
            (igpu / "vendor").write_text("0x8086\n", encoding="utf-8")
            (igpu / "device").write_text("0xa780\n", encoding="utf-8")
            (igpu / "class").write_text("0x030000\n", encoding="utf-8")
            (igpu / "boot_vga").write_text("1\n", encoding="utf-8")
            (igpu / "power" / "runtime_status").write_text("active\n", encoding="utf-8")
            (igpu / "driver").symlink_to("../../../../bus/pci/drivers/xe")

            drm_cls = env.sysroot / "sys" / "class" / "drm"
            for node in ("renderD129", "card1"):
                nd = drm_cls / node
                nd.mkdir(parents=True, exist_ok=True)
                (nd / "device").symlink_to("../../../bus/pci/devices/0000:00:02.0")
                dev_n = env.sysroot / "dev" / "dri" / node
                dev_n.parent.mkdir(parents=True, exist_ok=True)
                dev_n.touch()

            arc_gt = env.sysroot / "sys" / "bus" / "pci" / "devices" / "0000:03:00.0" / "tile0" / "gt0" / "gtidle"
            arc_gt.mkdir(parents=True, exist_ok=True)
            (arc_gt / "idle_residency_ms").write_text("1000\n", encoding="utf-8")

            env.set_vulkan_icd(
                icds={"intel_icd.json": {"ICD": {"library_path": "libvulkan_intel.so"}}},
                layers={"VkLayer_MESA_device_select.json": {"layer": {"name": "VK_LAYER_MESA_device_select"}}},
                clear=True,
            )

            arc_m = env.write_gguf("arc.gguf", name="arc-m", layers=4)
            env.write_models(f'[models.arc]\nfile = "{arc_m}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {
                    "device_line": "load_backend: using device Vulkan0 (Intel Graphics) (0000:00:02.0) - 8192 MiB free",
                    "responses": [{"text": "xe ok"}],
                }
            ])

            doc_res = run_cli(env, ["doctor"])
            self.assertEqual(doc_res.returncode, 0, msg=doc_res.stderr)
            # left = 16 - 12 + (4 - 1) = 7.0 GiB (clean inactive_file only; active_file excluded, file_dirty subtracted)
            self.assertIn("cap it at 16.0 GiB (7.0 GiB of that free)", doc_res.stdout)
            self.assertIn("can't read free memory on Intel Arc", doc_res.stdout)

            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual(srv.status()["where"], "card")

                # PID 701 runs ccs at 60% for < BUSY_SECONDS (3.0s), then exits
                ccs, tot = 0, 1000
                env.add_proc_fdinfo(
                    701,
                    10,
                    "renderD129",
                    {
                        "drm-driver": "xe",
                        "drm-pdev": "0000:00:02.0",
                        "drm-client-id": "701",
                        "drm-cycles-rcs": "0",
                        "drm-total-cycles-rcs": "1000",
                        "drm-cycles-ccs": str(ccs),
                        "drm-total-cycles-ccs": str(tot),
                    },
                    comm="xe-app",
                )
                for _ in range(4):
                    time.sleep(0.5)
                    ccs += 600
                    tot += 1000
                    env.add_proc_fdinfo(
                        701,
                        10,
                        "renderD129",
                        {
                            "drm-driver": "xe",
                            "drm-pdev": "0000:00:02.0",
                            "drm-client-id": "701",
                            "drm-cycles-rcs": "0",
                            "drm-total-cycles-rcs": str(tot),
                            "drm-cycles-ccs": str(ccs),
                            "drm-total-cycles-ccs": str(tot),
                        },
                        comm="xe-app",
                    )
                shutil.rmtree(env.sysroot / "proc" / "701")
                time.sleep(1.2)
                self.assertEqual(srv.status()["where"], "card")

                # PID 702 (same comm="xe-app") must NOT inherit stale busy_since; stays on card for 1.5s then evicts >=3s
                ccs2, tot2 = 0, 1000
                env.add_proc_fdinfo(
                    702,
                    10,
                    "renderD129",
                    {
                        "drm-driver": "xe",
                        "drm-pdev": "0000:00:02.0",
                        "drm-client-id": "702",
                        "drm-cycles-rcs": "0",
                        "drm-total-cycles-rcs": "1000",
                        "drm-cycles-ccs": str(ccs2),
                        "drm-total-cycles-ccs": str(tot2),
                    },
                    comm="xe-app",
                )
                for _ in range(3):
                    time.sleep(0.5)
                    ccs2 += 600
                    tot2 += 1000
                    env.add_proc_fdinfo(
                        702,
                        10,
                        "renderD129",
                        {
                            "drm-driver": "xe",
                            "drm-pdev": "0000:00:02.0",
                            "drm-client-id": "702",
                            "drm-cycles-rcs": "0",
                            "drm-total-cycles-rcs": str(tot2),
                            "drm-cycles-ccs": str(ccs2),
                            "drm-total-cycles-ccs": str(tot2),
                        },
                        comm="xe-app",
                    )
                self.assertEqual(srv.status()["where"], "card")

                for _ in range(14):
                    if srv.status()["where"] == "processor":
                        break
                    time.sleep(0.5)
                    ccs2 += 600
                    tot2 += 1000
                    env.add_proc_fdinfo(
                        702,
                        10,
                        "renderD129",
                        {
                            "drm-driver": "xe",
                            "drm-pdev": "0000:00:02.0",
                            "drm-client-id": "702",
                            "drm-cycles-rcs": "0",
                            "drm-total-cycles-rcs": str(tot2),
                            "drm-cycles-ccs": str(ccs2),
                            "drm-total-cycles-ccs": str(tot2),
                        },
                        comm="xe-app",
                    )
                self.assertEqual(srv.status()["where"], "processor")

    def test_group15_reserve_disjoint_windows_calibration_filtering_vulkan_icd(self) -> None:
        """Group 15: reserve.py disjoint windows + calibration.jsonl pci/backend filter + RADV vs AMDVLK ICD."""
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            pci = "0000:03:00.0"
            env.set_vram_used(pci, 2 * GIB)
            env.set_vulkan_icd(
                icds={
                    "radeon_icd.x86_64.json": {"ICD": {"library_path": "libvulkan_radeon.so"}},
                    "amd_icd64.json": {"ICD": {"library_path": "amdvlk64.so"}},
                },
                layers={"VkLayer_MESA_device_select.json": {"layer": {"name": "VK_LAYER_MESA_device_select"}}},
                clear=True,
            )

            now_min = int(time.time() // 60)
            notes = {str(now_min - 90 + i): [500 * MIB, 500 * MIB] for i in range(80)}
            for i in range(20, 30):
                notes[str(now_min - 90 + i)] = [500 * MIB, 4500 * MIB]
            notes_path = env.runs_dir() / f"desktop-{pci}.json"
            notes_path.parent.mkdir(parents=True, exist_ok=True)
            notes_path.write_text(json.dumps(notes), encoding="utf-8")

            cal_path = env.runs_dir() / "calibration.jsonl"
            cal_rows = [
                {"llama_gpu_est": 2000 * MIB, "gpu_real": 12000 * MIB},  # legacy missing pci/backend
                {"llama_gpu_est": 2000 * MIB, "gpu_real": 12000 * MIB, "pci": "0000:11:00.0", "backend": "vulkan"},
                {"llama_gpu_est": 2000 * MIB, "gpu_real": 12000 * MIB, "pci": pci, "backend": "rocm"},
                {"llama_gpu_est": 3000 * MIB, "beside_llama": 200 * MIB, "gpu_real": 3400 * MIB, "pci": pci, "backend": "vulkan"},
            ]
            cal_path.write_text("\n".join(json.dumps(r) for r in cal_rows) + "\n", encoding="utf-8")

            m = env.write_gguf("m.gguf", name="radv-m", layers=4)
            env.write_models(f'[models.m]\nfile = "{m}"\nctx = 4096\n')

            plan_res = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(plan_res.returncode, 0, msg=plan_res.stderr + plan_res.stdout)
            self.assertIn("Kept back: 2.0 GiB", plan_res.stdout)
            self.assertIn("plus 328 MiB for the card's runtime", plan_res.stdout)

            fit_env = env.fit_params_calls()[-1]["env"]
            vk_vals = " ".join(str(v) for k, v in fit_env.items() if k.startswith(("VK_", "MESA_")))
            self.assertTrue(
                ("radeon" in vk_vals.lower() or "radv" in vk_vals.lower() or "amdvlk" in vk_vals.lower()) and "amd_icd64" not in vk_vals,
                msg=f"Expected RADV ICD selection over AMDVLK; env={fit_env}",
            )

            run_res = run_cli(env, ["run", "m", "--allow-gpu", "--prompt", "hi"])
            self.assertEqual(run_res.returncode, 0, msg=run_res.stderr + run_res.stdout)

            notes_path.unlink()
            doc_res = run_cli(env, ["doctor"])
            self.assertEqual(doc_res.returncode, 0, msg=doc_res.stderr)
            self.assertIn("left free for your desktop: 2.0 GiB", doc_res.stdout)
            self.assertFalse(notes_path.exists())

    def test_group16_external_draft_lora_parallel_probe_cache_pci_env_lib64(self) -> None:
        """Group 16: external draft + LoRA + spec-draft-sampling/type-k/v + --no-ui + probe cache dev.pci/env + lib64."""
        with IsolatedEnv(profile="desktop-amd", install_llama=False) as env:
            env.install_llama_build(backends=("vulkan",), use_lib64=True)
            main_m = env.write_gguf("main.gguf", name="main", layers=6)
            draft_m = env.write_gguf("draft.gguf", name="draft", layers=2, cols=128, rows=128)
            lora_m = env.write_lora("adapter.gguf", layers=6)
            env.write_models(
                "\n".join([
                    "[models.spec]",
                    f'file = "{main_m}"',
                    f'model-draft = "{draft_m}"',
                    f'lora = "{lora_m}"',
                    "spec-draft-sampling = true",
                    'spec-draft-type-k = "q8_0"',
                    'spec-draft-type-v = "q8_0"',
                    "ctx = 8192",
                ])
                + "\n"
            )
            env.set_fit_params_script([
                {"device": "Vulkan0", "sleep_s": 0.15, "model_mib": 600, "context_mib": 128, "compute_mib": 64},
                {"device": "Host", "sleep_s": 0.15, "model_mib": 0, "context_mib": 128, "compute_mib": 64},
            ])
            env.set_llama_server_scenarios([{"responses": [{"text": "draft+lora ok"}]}])

            # Pre-check plan BEFORE ServeProcess so pre-M3 skip fails cleanly as AssertionError
            p1 = run_cli(env, ["plan", "spec", "--allow-gpu"])
            self.assertEqual(p1.returncode, 0, msg=p1.stderr + p1.stdout)
            before_switch = len(env.fit_params_calls())

            env.write_config({"gpu": "0000:11:00.0"})
            p2 = run_cli(env, ["plan", "spec", "--allow-gpu"])
            self.assertEqual(p2.returncode, 0, msg=p2.stderr + p2.stdout)
            after_switch = env.fit_params_calls()[before_switch:]
            self.assertTrue(
                any(c["device"] == "Vulkan0" and c["env"].get("MESA_VK_DEVICE_SELECT") == "1002:13c0!" for c in after_switch),
                msg=f"Expected new Vulkan0 probe for 0000:11:00.0 (probe cache keyed by dev.pci); calls={after_switch}",
            )

            lib_vk = env.llama_cpp / "build" / "lib64" / "libggml-vulkan.so"
            lib_vk.write_text("updated-vulkan-lib-v2", encoding="utf-8")
            before_lib = len(env.fit_params_calls())
            p3 = run_cli(env, ["plan", "spec", "--allow-gpu"])
            self.assertEqual(p3.returncode, 0, msg=p3.stderr + p3.stdout)
            self.assertGreater(len(env.fit_params_calls()), before_lib, msg="build/lib64 change did not invalidate probe cache")

            env.write_config({})
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                code, _, resp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "spec", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(resp["choices"][0]["message"]["content"], "draft+lora ok")
                call0 = env.llama_server_calls()[0]
                argv = call0["argv"]
                parsed = call0["parsed"]
                self.assertIn("--model-draft", argv)
                self.assertIn("--lora", argv)
                self.assertIn("--spec-draft-sampling", argv)
                self.assertIn("--spec-draft-type-k", argv)
                self.assertEqual(parsed.get("--spec-draft-type-k"), "q8_0")
                self.assertIn("--spec-draft-type-v", argv)
                self.assertEqual(parsed.get("--spec-draft-type-v"), "q8_0")
                self.assertIn("--no-ui", argv)
                self.assertNotIn("--no-webui", argv)

    def test_additional_ectx_picker_cpu_margin_device_check_3rd_iter_rc_nonzero(self) -> None:
        """Additional 1: e.ctx in picker + CPU-only with_margin + device_check 3rd-iter + rc!=0 calibration skip."""
        gguf_hdr = _minimal_gguf_bytes(name="granite-4.2-3b", layers=4, ctx_train=131072)

        class _HFHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    spec = rng[len("bytes="):]
                    start_s, _, end_s = spec.partition("-")
                    start = int(start_s or 0)
                    end = min(len(gguf_hdr) - 1, int(end_s)) if end_s else len(gguf_hdr) - 1
                    chunk = gguf_hdr[start:end + 1]
                    self.send_response(206)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Range", f"bytes {start}-{start + len(chunk) - 1}/2244011552")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(gguf_hdr)))
                    self.end_headers()
                    self.wfile.write(gguf_hdr)

        with _MockHTTPServer(_HFHandler) as hf_srv, IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            local_m = env.write_gguf("local.gguf", name="local-m", layers=6, cols=16384, rows=16384, quant_type=2)
            env.write_models(f'[defaults]\nctx = 8192\n\n[models.local]\nfile = "{local_m}"\nno-repack = true\n')
            env.set_meminfo(16 * GIB, 5696 * MIB)  # ram_keep=4 GiB -> 1600 MiB ram_budget
            env.set_vram_used("0000:03:00.0", 9 * GIB)  # 7 GiB free -> 5120 MiB vram_budget
            env.set_fit_params_script([
                {"device": "Host", "ctx": 8192, "model_mib": 0, "context_mib": 612, "compute_mib": 300},
                {"device": "Host", "ctx": 4096, "model_mib": 0, "context_mib": 356, "compute_mib": 300},
                {"device": "Host", "ctx": 2048, "model_mib": 0, "context_mib": 200, "compute_mib": 300},
                {"device": "Vulkan0", "ngl": "7", "model_mib": 3950, "context_mib": 612, "compute_mib": 300},
                {"device": "Vulkan0", "ngl": "6", "model_mib": 3950, "context_mib": 612, "compute_mib": 300},
                {"device": "Vulkan0", "ngl": "5", "model_mib": 3950, "context_mib": 612, "compute_mib": 300},
                {"device": "Vulkan0", "model_mib": 3500, "context_mib": 300, "compute_mib": 300},
            ])
            env.set_llama_cli_script({"returncode": 1, "stderr": "simulated crash"})

            pick_res = run_cli(
                env,
                ["models"],
                extra_env={"LODGER_E2E_HTTP_MAP": json.dumps({"https://huggingface.co": f"http://127.0.0.1:{hf_srv.port}"})},
            )
            self.assertEqual(pick_res.returncode, 0, msg=pick_res.stderr + pick_res.stdout)
            granite_line = next((ln for ln in pick_res.stdout.splitlines() if "granite-4.2-3b" in ln), "")
            self.assertIn("8K context", granite_line)

            cpu_res = run_cli(env, ["plan", "local", "--cpu-only"])
            self.assertEqual(cpu_res.returncode, 0, msg=cpu_res.stderr + cpu_res.stdout)
            self.assertIn("context 4096 words", cpu_res.stdout)

            gpu_res = run_cli(env, ["plan", "local", "--allow-gpu"])
            self.assertEqual(gpu_res.returncode, 0, msg=gpu_res.stderr + gpu_res.stdout)
            self.assertIn("2 of 6 layers", gpu_res.stdout)
            self.assertIn("-ngl 3", gpu_res.stdout)
            self.assertEqual(len([c for c in env.fit_params_calls() if c["device"] == "Vulkan0"]), 4)

            run_fail = run_cli(env, ["run", "local", "--allow-gpu", "--prompt", "hi"])
            self.assertEqual(run_fail.returncode, 1)
            cal_last = env.read_calibration()[-1]
            self.assertEqual(cal_last["exit"], 1)
            self.assertIsNone(cal_last["gpu_real"])

    def test_additional_setup_cuda13_pascal_guard_doctor_sw_vulkan_service_broken_cfg(self) -> None:
        """Additional 2: setup CUDA 13 Pascal guard + nested bin + doctor software_vulkan + service broken config."""
        arch = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}[platform.machine().lower()]
        fake_server = b"#!/bin/sh\necho fake-server\n"
        fake_fit = b"#!/bin/sh\necho fake-fit\n"
        fake_cli = b"#!/bin/sh\necho fake-cli\n"
        cuda12_bin = _make_tgz_bytes({
            "llama-b12999/bin/llama-server": fake_server,
            "llama-b12999/bin/llama-fit-params": fake_fit,
            "llama-b12999/bin/llama-cli": fake_cli,
            "llama-b12999/bin/libllama.so": b"",
            "llama-b12999/bin/libggml-cuda.so": b"",
        })
        cudart12 = _make_tgz_bytes({"llama-b12999/bin/libcudart.so.12": b""})
        cuda13_bin = _make_tgz_bytes({
            "llama-b12999/bin/llama-server": fake_server,
            "llama-b12999/bin/llama-fit-params": fake_fit,
            "llama-b12999/bin/llama-cli": fake_cli,
            "llama-b12999/bin/libllama.so": b"",
            "llama-b12999/bin/libggml-cuda.so": b"",
        })
        cudart13 = _make_tgz_bytes({"llama-b12999/bin/libcudart.so.13": b""})

        assets_blobs = {
            f"/dl/llama-b12999-bin-ubuntu-cuda-12.8-{arch}.tar.gz": cuda12_bin,
            f"/dl/cudart-llama-b12999-bin-ubuntu-cuda-12.8-{arch}.tar.gz": cudart12,
            f"/dl/llama-b12999-bin-ubuntu-cuda-13.0-{arch}.tar.gz": cuda13_bin,
            f"/dl/cudart-llama-b12999-bin-ubuntu-cuda-13.0-{arch}.tar.gz": cudart13,
        }

        class _GHHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in ("/repos/ggml-org/llama.cpp/releases", "/repos/ggml-org/llama.cpp/releases/tags/b12999"):
                    base = f"https://api.github.com/dl"
                    rel = {
                        "tag_name": "b12999",
                        "draft": False,
                        "assets": [
                            {
                                "name": os.path.basename(k),
                                "size": len(v),
                                "digest": "sha256:" + hashlib.sha256(v).hexdigest(),
                                "browser_download_url": base + "/" + os.path.basename(k),
                            }
                            for k, v in assets_blobs.items()
                        ],
                    }
                    payload = json.dumps(rel if path.endswith("/b12999") else [rel]).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if path in assets_blobs:
                    blob = assets_blobs[path]
                    self.send_response(200)
                    self.send_header("Content-Type", "application/gzip")
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)
                    return
                self.send_response(404)
                self.end_headers()

        with _MockHTTPServer(_GHHandler) as gh_srv, IsolatedEnv(profile="laptop-nvidia", install_llama=False) as env:
            pci = "0000:01:00.0"
            (env.sysroot / "sys" / "bus" / "pci" / "devices" / pci / "device").write_text("0x1b80\n", encoding="utf-8")
            (env.sysroot / "proc" / "driver" / "nvidia" / "version").write_text(
                "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  580.65.06  Release Build\n",
                encoding="utf-8",
            )
            env.set_vulkan_icd(icds={"lvp_icd.x86_64.json": {"ICD": {"library_path": "libvulkan_lvp.so"}}}, clear=True)
            env.configure_shim(
                "systemctl",
                system_running="running",
                unit_show="active\nenabled",
                is_active_rc=0,
                is_enabled="enabled",
                is_enabled_rc=0,
                rules=[{"contains": "is-active", "stdout": "active\n", "returncode": 0}],
            )
            unit_path = env.config_home / "systemd" / "user" / "lodger.service"
            unit_path.parent.mkdir(parents=True, exist_ok=True)
            unit_path.write_text("# Written by `lodger service install`\n[Unit]\n", encoding="utf-8")

            http_map = json.dumps({"https://api.github.com": f"http://127.0.0.1:{gh_srv.port}"})
            setup_res = run_cli(env, ["setup", "--cuda", "12"], extra_env={"LODGER_E2E_HTTP_MAP": http_map})
            self.assertEqual(setup_res.returncode, 0, msg=setup_res.stderr + setup_res.stdout)

            setup_guard = run_cli(env, ["setup", "--backend", "cuda"], extra_env={"LODGER_E2E_HTTP_MAP": http_map})
            self.assertEqual(setup_guard.returncode, 0, msg=setup_guard.stderr + setup_guard.stdout)
            self.assertIn("CUDA 12.8", setup_guard.stdout)
            self.assertNotIn("CUDA 13.0", setup_guard.stdout)
            cur = env.data_home / "lodger" / "llama.cpp" / "current"
            self.assertTrue(cur.is_symlink())
            self.assertEqual(os.path.basename(os.path.realpath(cur)), "b12999-cuda")
            cli_bin = cur / "bin" / "llama-cli"
            self.assertTrue(cli_bin.exists())

            doc_cuda = run_cli(env, ["doctor"], extra_env={"LODGER_LLAMA_CPP": ""})
            self.assertEqual(doc_cuda.returncode, 0, msg=doc_cuda.stderr + doc_cuda.stdout)
            self.assertIn("b12999-cuda", doc_cuda.stdout)
            self.assertNotIn("missing:", doc_cuda.stdout)

            cli_bin.unlink()
            doc_missing_cli = run_cli(env, ["doctor"], extra_env={"LODGER_LLAMA_CPP": ""})
            self.assertEqual(doc_missing_cli.returncode, 0, msg=doc_missing_cli.stderr + doc_missing_cli.stdout)
            self.assertIn("b12999-cuda", doc_missing_cli.stdout)
            self.assertIn("missing: llama-cli", doc_missing_cli.stdout)

            env.install_llama_build(backends=("vulkan",))
            (env.llama_bin / "llama-cli").unlink()
            doc_vk = run_cli(env, ["doctor"])
            self.assertEqual(doc_vk.returncode, 0, msg=doc_vk.stderr + doc_vk.stdout)
            self.assertIn("missing: llama-cli", doc_vk.stdout)
            low_vk = doc_vk.stdout.lower()
            self.assertTrue("software renderer" in low_vk and ("lavapipe" in low_vk or "lvp" in low_vk), msg=doc_vk.stdout)

            env.write_config("gpu = 12345\n")
            svc_st = run_cli(env, ["service", "status"])
            self.assertEqual(svc_st.returncode, 0, msg=svc_st.stderr + svc_st.stdout)
            svc_rm = run_cli(env, ["service", "remove"])
            self.assertEqual(svc_rm.returncode, 0, msg=svc_rm.stderr + svc_rm.stdout)
            self.assertFalse(unit_path.exists())

    def test_additional_measure_label_stress_without_uwsm_coredumpctl_sleeping_nvidia(self) -> None:
        """Additional 3: measure --label sanitization/%H%M%S/no SwapTotal/sleeping NVIDIA + stress without uwsm/coredumpctl."""
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            pci = "0000:01:00.0"
            env.set_power_state(pci, "suspended")
            env.set_nvml_state(pci=pci, total=8 * GIB, used=1 * GIB, init_error=99)
            (env.sysroot / "proc" / "meminfo").write_text(
                "MemTotal:       16777216 kB\nMemFree:        8388608 kB\nMemAvailable:   12582912 kB\n",
                encoding="utf-8",
            )

            meas_res = run_cli(env, ["measure", "--seconds", "0.5", "--interval", "0.2", "--label", "../bad/label!@#", "--quiet"])
            self.assertEqual(meas_res.returncode, 0, msg=meas_res.stderr + meas_res.stdout)
            meas_dirs = [p for p in env.runs_dir().iterdir() if p.is_dir() and "-measure-" in p.name]
            self.assertEqual(len(meas_dirs), 1)
            self.assertRegex(meas_dirs[0].name, r"^\d{4}-\d{2}-\d{2}-\d{6}-measure-[A-Za-z0-9._-]+$")
            self.assertTrue((meas_dirs[0] / "samples.jsonl").exists())
            self.assertTrue((meas_dirs[0] / "summary.md").exists())

            filtered_bin = env.root / "filtered_bin"
            filtered_bin.mkdir(parents=True, exist_ok=True)
            for item in env.shim_bin.iterdir():
                if item.name not in ("uwsm-app", "coredumpctl"):
                    (filtered_bin / item.name).symlink_to(item)
            for host_cmd in ("sh", "python3", "nice", "ionice", "env"):
                found = shutil.which(host_cmd)
                if found:
                    (filtered_bin / host_cmd).symlink_to(found)

            env.set_power_state(pci, "active")
            env.set_power_source(1, "Charging")
            env.set_nvml_state(pci=pci, total=8 * GIB, used=1 * GIB)
            m = env.write_gguf("stress.gguf", name="stress-m", layers=4)
            env.write_models(f'[models.stress]\nfile = "{m}"\nctx = 4096\n')
            env.set_llama_cli_script({"returncode": 0, "stdout": "\n> ok answer\n\n[ 42.0 t/s ]\n"})

            stress_res = run_cli(
                env,
                ["stress", "stress", "--allow-gpu"],
                extra_env={"PATH": str(filtered_bin), "XDG_CURRENT_DESKTOP": ""},
            )
            combined = stress_res.stdout + stress_res.stderr
            self.assertNotIn("FileNotFoundError", combined)
            self.assertEqual(stress_res.returncode, 0, msg=combined)

    # =========================================================================
    # APIs, Streaming, Serve Control, CLI & Compatibility (14 Tests)
    # =========================================================================

    def test_group05_streaming_move_openai_responses_sequence_and_done(self) -> None:
        """Group 5: mid-answer move + OpenAI /v1/responses finished fix, sequence_number & finishing() *.done."""
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("resp.gguf", name="resp-model", layers=4)
            env.write_models(f'[models.resp]\nfile = "{m1}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {"responses": [{"reasoning": ["think-1 "], "chunks": ["msg-A ", "msg-B"], "drop_after_chunks": 2, "drop_mode": "exit"}]},
                {
                    "responses": [
                        {"chunks": ["msg-B", " msg-C"]},
                        {"reasoning": ["r-cut-1 ", "r-cut-2"], "chunks": ["after-r"], "drop_after_chunks": 1, "drop_mode": "exit"},
                    ]
                },
                {"responses": [{"chunks": ["after-r-done"]}]},
            ])

            with ServeProcess(env) as srv:
                code1, _, ev1 = http_sse(
                    srv.base_url,
                    "/v1/responses",
                    body={"model": "resp", "stream": True, "input": "reason then answer"},
                )
                self.assertEqual(code1, 200)
                parsed1 = _sse_json_events(ev1)
                names1 = [n for n, _ in parsed1]
                self.assertEqual(names1.count("response.created"), 1)
                self.assertEqual(names1.count("response.in_progress"), 1)
                self.assertEqual(names1.count("response.completed"), 1)
                text1 = "".join(d.get("delta", "") for n, d in parsed1 if n == "response.output_text.delta")
                self.assertEqual(text1, "msg-A msg-B msg-C")
                seqs1 = [d.get("sequence_number") for _, d in parsed1]
                self.assertTrue(all(isinstance(s, int) for s in seqs1), msg=f"Missing sequence_number in {parsed1}")
                self.assertEqual(seqs1, sorted(seqs1))
                self.assertEqual(len(set(seqs1)), len(seqs1))

                code2, _, ev2 = http_sse(
                    srv.base_url,
                    "/v1/responses",
                    body={"model": "resp", "stream": True, "input": "cut during reasoning"},
                )
                self.assertEqual(code2, 200)
                parsed2 = _sse_json_events(ev2)
                r_done = [d for n, d in parsed2 if n == "response.reasoning_text.done"]
                self.assertTrue(r_done and r_done[0].get("text") == "r-cut-1 ")
                seqs2 = [d.get("sequence_number") for _, d in parsed2]
                self.assertTrue(all(isinstance(s, int) for s in seqs2))
                self.assertEqual(seqs2, sorted(seqs2))
                self.assertEqual(len(set(seqs2)), len(seqs2))

                self.assertEqual(len(env.llama_server_calls()), 3)
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/responses"]
                self.assertIn("r-cut-1 ", json.dumps(reqs[-1]["body"]["input"]))

    def test_group06_streaming_move_anthropic_messages_attempt_signature_stop(self) -> None:
        """Group 6: mid-answer move + Anthropic /v1/messages attempt>=1 signature_delta & content_block_stop."""
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("anth.gguf", name="anth-model", layers=4)
            env.write_models(f'[models.anth]\nfile = "{m1}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {"responses": [{"reasoning": ["think-A ", "think-B"], "chunks": ["unused"], "drop_after_chunks": 1, "drop_mode": "exit"}]},
                {"responses": [{"reasoning": ["think-B"], "chunks": ["hello ", "anthropic"], "usage": {"input_tokens": 10, "output_tokens": 4}}]},
            ])

            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/messages",
                    body={"model": "anth", "stream": True, "max_tokens": 256, "messages": [{"role": "user", "content": "think and reply"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(len(env.llama_server_calls()), 2)
                parsed = _sse_json_events(events)
                names = [n for n, _ in parsed]
                self.assertEqual(names.count("message_start"), 1)
                self.assertEqual(names.count("message_stop"), 1)

                think_txt = "".join(
                    d["delta"].get("thinking", "")
                    for n, d in parsed
                    if n == "content_block_delta" and d.get("delta", {}).get("type") == "thinking_delta"
                )
                body_txt = "".join(
                    d["delta"].get("text", "")
                    for n, d in parsed
                    if n == "content_block_delta" and d.get("delta", {}).get("type") == "text_delta"
                )
                self.assertEqual(think_txt, "think-A think-B")
                self.assertEqual(body_txt, "hello anthropic")

                idx_sig0 = next(
                    i
                    for i, (n, d) in enumerate(parsed)
                    if n == "content_block_delta" and d.get("index") == 0 and d.get("delta", {}).get("type") == "signature_delta"
                )
                idx_stop0 = next(i for i, (n, d) in enumerate(parsed) if n == "content_block_stop" and d.get("index") == 0)
                idx_start1 = next(i for i, (n, d) in enumerate(parsed) if n == "content_block_start" and d.get("index") == 1)
                idx_stop1 = next(i for i, (n, d) in enumerate(parsed) if n == "content_block_stop" and d.get("index") == 1)
                idx_mdelta = next(i for i, (n, _) in enumerate(parsed) if n == "message_delta")
                self.assertTrue(idx_sig0 < idx_stop0 < idx_start1 < idx_stop1 < idx_mdelta, msg=f"Bad block order: {parsed}")
                self.assertGreaterEqual(parsed[idx_mdelta][1]["usage"]["output_tokens"], 2)

                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/messages"]
                self.assertEqual(len(reqs), 2)
                self.assertIn("think-A ", json.dumps(reqs[1]["body"]["messages"]))

    def test_group07_streaming_move_ollama_chat_think_false_tools_stream_options(self) -> None:
        """Group 7: mid-answer move + Ollama /api/chat think:false + tools + stream_options + : suppression."""
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("olchat.gguf", name="olchat-model", layers=4)
            env.write_models(f'[models.olchat]\nfile = "{m1}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {"responses": [{"chunks": ["ol-1 ", "ol-2 ", "ol-3"], "drop_after_chunks": 2, "drop_mode": "exit"}]},
                {
                    "responses": [
                        {
                            "chunks": ["ol-3"],
                            "tool_calls": [{"id": "call_ol_1", "name": "lookup", "arguments": '{"k":"v"}'}],
                            "usage": {"prompt_tokens": 14, "completion_tokens": 5, "total_tokens": 19},
                        }
                    ]
                },
            ])
            tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {"k": {"type": "string"}}}}}]

            with ServeProcess(env, ollama=True) as srv:
                code, _, items = http_ndjson(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "olchat:latest", "stream": True, "think": False, "tools": tools, "messages": [{"role": "user", "content": "use lookup"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(len(env.llama_server_calls()), 2)
                empty_chunks = [
                    it
                    for it in items
                    if not it.get("done")
                    and it.get("message", {}).get("content", "") == ""
                    and not it.get("message", {}).get("thinking")
                    and not it.get("message", {}).get("tool_calls")
                ]
                self.assertFalse(empty_chunks, msg=f"Unexpected empty NDJSON chunk from : comment: {empty_chunks}")
                self.assertEqual("".join(it.get("message", {}).get("content", "") for it in items), "ol-1 ol-2 ol-3")

                tcalls = [tc for it in items for tc in (it.get("message", {}).get("tool_calls") or [])]
                self.assertTrue(tcalls)
                self.assertEqual(tcalls[0]["function"]["name"], "lookup")
                self.assertEqual(tcalls[0]["function"]["arguments"], {"k": "v"})
                self.assertEqual(tcalls[0].get("id"), "call_ol_1")
                self.assertIn("index", tcalls[0])

                final = items[-1]
                self.assertTrue(final["done"])
                self.assertEqual(final.get("done_reason"), "stop")
                self.assertGreater(final.get("prompt_eval_count", 0), 0)
                self.assertGreaterEqual(final.get("eval_count", 0), 3)

                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/chat/completions"]
                self.assertEqual(len(reqs), 2)
                for r in reqs:
                    self.assertEqual(r["body"].get("chat_template_kwargs"), {"enable_thinking": False})
                    self.assertEqual(r["body"].get("reasoning_budget"), 0)
                    self.assertEqual(r["body"].get("stream_options"), {"include_usage": True})
                    self.assertEqual(r["body"].get("tools"), tools)
                self.assertEqual(reqs[1]["body"]["messages"][-1], {"role": "assistant", "content": "ol-1 ol-2 "})

    def test_group08_reload_sighup_move_slot_save_path_and_force_off_card(self) -> None:
        """Group 8: POST /lodger/reload + SIGHUP + POST /lodger/move force_off_card + --slot-save-path."""
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("alpha.gguf", name="alpha", layers=4)
            m2 = env.write_gguf("beta.gguf", name="beta", layers=4)
            m3 = env.write_gguf("gamma.gguf", name="gamma", layers=4)
            env.write_models(f'[models.alpha]\nfile = "{m1}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {"responses": [{"text": "card-ok", "repeat": True}]},
                {"responses": [{"text": "cpu-ok", "repeat": True}]},
            ])

            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual(srv.status()["where"], "card")
                c1, _, _ = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "alpha", "stream": False, "messages": [{"role": "user", "content": "1"}]},
                )
                self.assertEqual(c1, 200)

                env.write_models(f'[models.alpha]\nfile = "{m1}"\nctx = 4096\n[models.beta]\nfile = "{m2}"\nctx = 4096\n')
                rc, _, rb = http_json(srv.base_url, "/lodger/reload", method="POST", body={})
                self.assertEqual(rc, 200)
                self.assertIs(rb["reloaded"], True)
                self.assertIn("beta", rb["models"])

                env.write_models(
                    f'[models.alpha]\nfile = "{m1}"\nctx = 4096\n'
                    f'[models.beta]\nfile = "{m2}"\nctx = 4096\n'
                    f'[models.gamma]\nfile = "{m3}"\nctx = 4096\n'
                )
                srv.sighup()
                has_gamma = _wait_until(lambda: "gamma" in srv.status()["models"], timeout=8.0)
                self.assertTrue(has_gamma)

                mc1, _, _ = http_json(srv.base_url, "/lodger/move", method="POST", body={})
                self.assertEqual(mc1, 200)
                time.sleep(0.05)
                mc2, _, _ = http_json(srv.base_url, "/lodger/move", method="POST", body={})
                self.assertEqual(mc2, 200)

                moved = _wait_until(lambda: srv.status()["where"] == "processor" and srv.status()["ready"], timeout=12.0)
                self.assertTrue(moved, msg=f"Move did not complete cleanly; status={srv.status()}")

                c2, _, r2 = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "alpha", "stream": False, "messages": [{"role": "user", "content": "2"}]},
                )
                self.assertEqual(c2, 200)
                self.assertEqual(r2["choices"][0]["message"]["content"], "cpu-ok")

                calls = env.llama_server_calls()
                self.assertEqual(len(calls), 2)
                for call in calls:
                    self.assertIn("--slot-save-path", call["parsed"])
                reqs = env.llama_server_requests()
                self.assertTrue(any(r["path"].startswith("/slots/") and "action=save" in r["query"] for r in reqs))
                self.assertTrue(any(r["path"].startswith("/slots/") and "action=restore" in r["query"] for r in reqs))

    def test_group13_slow_prompt_keepalive_client_disconnect_and_relay_retry(self) -> None:
        """Group 13: slow-prompt SSE : keepalive + non-stream client disconnect in select() + relay() pre-first-byte retry."""
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("slow.gguf", name="slow-model", layers=4)
            env.write_models(f'[models.slow]\nfile = "{m1}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {
                    "responses": [
                        {"post_header_delay_s": 17.0, "chunks": ["slow-sse-ok"]},
                        {"first_token_delay_s": 10.0, "text": "aborted-client"},
                        {"first_token_delay_s": 4.0, "chunks": ["relayed-ok"]},
                    ]
                },
                {"responses": [{"chunks": ["relayed-ok"]}]},
            ])

            with ServeProcess(env, ["--allow-gpu"]) as srv:
                code_a, _, ev_a = http_sse(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "slow", "stream": True, "messages": [{"role": "user", "content": "long"}]},
                    timeout=35.0,
                )
                self.assertEqual(code_a, 200)
                self.assertIn((":", ":"), ev_a)
                self.assertEqual(ev_a[-1], (None, "[DONE]"))

                payload_b = json.dumps({"model": "slow", "stream": False, "messages": [{"role": "user", "content": "wait"}]}).encode("utf-8")
                req_b = (
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{srv.port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(payload_b)}\r\n\r\n"
                ).encode("utf-8") + payload_b
                with socket.create_connection(("127.0.0.1", srv.port), timeout=5.0) as sock:
                    sock.sendall(req_b)
                    time.sleep(0.4)
                    self.assertEqual(srv.status()["answers_in_progress"], 1)
                aborted = _wait_until(lambda: srv.status()["answers_in_progress"] == 0, timeout=4.0, interval=0.15)
                self.assertTrue(aborted, msg="upstream() select did not detect non-stream client disconnect")

                result_c: dict[str, Any] = {}

                def _run_relay() -> None:
                    result_c["out"] = http_sse(
                        srv.base_url,
                        "/v1/completions",
                        body={"model": "slow", "stream": True, "prompt": "complete"},
                        timeout=20.0,
                    )

                t = threading.Thread(target=_run_relay, daemon=True)
                t.start()
                time.sleep(0.4)
                http_json(srv.base_url, "/lodger/move", method="POST", body={})
                t.join(timeout=20.0)
                code_c, _, ev_c = result_c["out"]
                self.assertEqual(code_c, 200)
                self.assertIn("relayed-ok", json.dumps(ev_c))
                self.assertEqual(ev_c[-1], (None, "[DONE]"))
                self.assertEqual(len(env.llama_server_calls()), 2)
                self.assertEqual(srv.status()["where"], "processor")

    def test_group14_api_key_file_ipv6_chrome_extension_cors_model_id_counters(self) -> None:
        """Group 14: --api-key-file + IPv6 [::1] + chrome-extension:// CORS + GET /v1/models/{id} + status counters."""
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("v6.gguf", name="v6-model", layers=4)
            mm = env.write_mmproj("v6-mmproj.gguf")
            key_file = env.root / "api.key"
            key_file.write_text("# header comment\n\ntest-secret-token\n", encoding="utf-8")
            env.write_models(f'[models.v6]\nfile = "{m1}"\nmmproj = "{mm}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {"responses": [{"chunks": ["p1 ", "p2"], "drop_after_chunks": 1, "drop_mode": "exit"}]},
                {"responses": [{"chunks": ["p2"]}]},
            ])

            hdrs = {"Authorization": "Bearer test-secret-token"}
            with ServeProcess(env, ["--api-key-file", str(key_file)], headers=hdrs) as srv:
                try:
                    raw_opt = http_raw(
                        "::1",
                        srv.port,
                        (
                            f"OPTIONS /v1/models/v6 HTTP/1.1\r\n"
                            f"Host: [::1]:{srv.port}\r\n"
                            f"Origin: chrome-extension://abcdef123456\r\n"
                            f"Connection: close\r\n\r\n"
                        ).encode("utf-8"),
                        ipv6=True,
                        timeout=5.0,
                    )
                    st_opt, h_opt, _ = _parse_http_raw(raw_opt)
                    self.assertEqual(st_opt, 204)
                    self.assertEqual(h_opt.get("access-control-allow-origin"), "chrome-extension://abcdef123456")
                    self.assertEqual(h_opt.get("vary"), "Origin")

                    c_unauth, h_unauth, _ = http_json(("::1", srv.port), "/v1/models/v6")
                    self.assertEqual(c_unauth, 401)
                    self.assertIn("Bearer", h_unauth.get("www-authenticate", ""))

                    c_mod, _, b_mod = http_json(
                        ("::1", srv.port),
                        "/v1/models/v6",
                        headers={**hdrs, "Origin": "chrome-extension://abcdef123456"},
                    )
                    self.assertEqual(c_mod, 200)
                    self.assertEqual(b_mod["id"], "v6")
                    self.assertIs(b_mod["vision"], True)
                    self.assertIs(type(b_mod["created"]), int)

                    c_chat, _, ev_chat = http_sse(
                        ("::1", srv.port),
                        "/v1/chat/completions",
                        headers=hdrs,
                        body={"model": "v6", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(c_chat, 200)
                    chat_txt = "".join(
                        (d["choices"][0]["delta"].get("content") or "")
                        for _, d in _sse_json_events(ev_chat)
                        if "choices" in d
                    )
                    self.assertEqual(chat_txt, "p1 p2")

                    c_st, _, st = http_json(("::1", srv.port), "/lodger/status", headers=hdrs)
                    self.assertEqual(c_st, 200)
                    serialized = json.dumps(st)
                    self.assertTrue("counters" in st or "requests" in serialized)
                    self.assertTrue("continuations" in serialized and "moves" in serialized)
                except OSError as ex:
                    self.fail(f"IPv6 [::1] listener unavailable (M4 F3.9): {ex}")

    def test_extra_cli_status_move_unload_and_ollama_ps_wall_clock_expires(self) -> None:
        """Extra 1: lodger status/move/unload CLI + POST /lodger/unload + Ollama /api/ps wall-clock expires_at + idle_in_s."""
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("ops.gguf", name="ops-model", layers=4)
            env.write_models(f'[models.ops]\nfile = "{m1}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {"responses": [{"text": "awake-on-card", "repeat": True}]},
                {"responses": [{"text": "moved-to-cpu", "repeat": True}]},
            ])

            with ServeProcess(env, ["--allow-gpu", "--idle", "5"], ollama=True) as srv:
                st0 = run_cli(env, ["status", "--port", str(srv.port)])
                self.assertEqual(st0.returncode, 0, msg=st0.stderr + st0.stdout)
                self.assertIn("asleep", st0.stdout.lower())

                c_wake, _, _ = http_json(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "ops", "stream": False, "messages": [{"role": "user", "content": "wake"}]},
                )
                self.assertEqual(c_wake, 200)

                ps_code, _, ps_body = http_json(srv.ollama_url, "/api/ps")
                self.assertEqual(ps_code, 200)
                self.assertEqual(len(ps_body["models"]), 1)
                exp_dt = datetime.datetime.fromisoformat(ps_body["models"][0]["expires_at"])
                now_utc = datetime.datetime.now(datetime.timezone.utc)
                delta_s = (exp_dt - now_utc).total_seconds()
                self.assertGreaterEqual(delta_s, 240.0)
                self.assertLessEqual(delta_s, 360.0)

                st_awake = srv.status()
                self.assertIn("idle_in_s", st_awake)
                self.assertGreater(st_awake["idle_in_s"], 0)
                self.assertLessEqual(st_awake["idle_in_s"], 305)

                mv = run_cli(env, ["move", "--port", str(srv.port)])
                self.assertEqual(mv.returncode, 0, msg=mv.stderr + mv.stdout)
                self.assertTrue(_wait_until(lambda: srv.status()["where"] == "processor", timeout=8.0))

                ul = run_cli(env, ["unload", "--port", str(srv.port)])
                self.assertEqual(ul.returncode, 0, msg=ul.stderr + ul.stdout)
                self.assertTrue(_wait_until(lambda: srv.status()["where"] == "asleep", timeout=8.0))

                ucode, _, _ = http_json(srv.base_url, "/lodger/unload", method="POST", body={})
                self.assertEqual(ucode, 200)
                _, _, ps_empty = http_json(srv.ollama_url, "/api/ps")
                self.assertEqual(ps_empty, {"models": []})

    def test_extra_chat_max_tokens_null_list_prefill_and_slow_stream_error(self) -> None:
        """Extra 2: max_tokens: null + max_completion_tokens + Chat list-content prefill + slow stream_error status/type."""
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("edge.gguf", name="edge-model", layers=4)
            env.write_models(f'[models.edge]\nfile = "{m1}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {"responses": [{"chunks": ["mid-1 ", "mid-2 ", "mid-3"], "drop_after_chunks": 2, "drop_mode": "exit"}]},
                {
                    "responses": [
                        {"chunks": ["mid-3"]},
                        {
                            "first_token_delay_s": 16.0,
                            "http_status": 400,
                            "error_body": {"error": {"message": "context exceeded", "type": "invalid_request_error", "code": 400}},
                        },
                    ]
                },
            ])

            with ServeProcess(env) as srv:
                code1, _, ev1 = http_sse(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={
                        "model": "edge",
                        "stream": True,
                        "max_tokens": None,
                        "max_completion_tokens": 3,
                        "messages": [
                            {"role": "user", "content": "continue"},
                            {"role": "assistant", "content": [{"type": "text", "text": "Pre: "}]},
                        ],
                    },
                )
                self.assertEqual(code1, 200)
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/chat/completions"]
                self.assertEqual(len(reqs), 2)
                self.assertEqual(reqs[1]["body"].get("max_completion_tokens") or reqs[1]["body"].get("max_tokens"), 1)
                self.assertEqual(reqs[1]["body"]["messages"][-1], {"role": "assistant", "content": "Pre: mid-1 mid-2 "})

                code2, _, ev2 = http_sse(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "edge", "stream": True, "messages": [{"role": "user", "content": "too long"}]},
                    timeout=30.0,
                )
                self.assertEqual(code2, 400)
                self.assertFalse(any(ev == ":" for ev, _ in ev2), msg=ev2)
                self.assertEqual(len(ev2), 1, msg=ev2)
                raw_body2 = ev2[0][1]
                self.assertFalse(raw_body2.lstrip().startswith(":"), msg=raw_body2)
                err_obj = json.loads(raw_body2).get("error") or {}
                self.assertEqual(err_obj.get("code"), 400, msg=err_obj)
                self.assertEqual(err_obj.get("type"), "invalid_request_error", msg=err_obj)
                self.assertIn("context exceeded", err_obj.get("message", ""), msg=err_obj)

    def test_extra_ollama_embed_dims_raw_images_mime_sniff_and_tool_eval_duration(self) -> None:
        """Extra 3: Ollama /api/embed dimensions+truncate + /api/generate raw+images + MIME sniffing + tool eval_duration."""
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("olmm.gguf", name="olmm-model", layers=4)
            mm = env.write_mmproj("olmm-mm.gguf")
            env.write_models(f'[models.olmm]\nfile = "{m1}"\nmmproj = "{mm}"\nctx = 4096\n')
            jpeg_b64 = base64.b64encode(b"\xff\xd8\xff\xe0\x00\x10JFIF").decode("ascii")
            webp_b64 = base64.b64encode(b"RIFF\x00\x00\x00\x00WEBP").decode("ascii")
            env.set_llama_server_scenarios([
                {
                    "responses": [
                        {"embeddings": [0.1, 0.2, 0.3, 0.4]},
                        {"chunks": ["raw-img-ok"]},
                        {"chunks": ["sniff-ok"]},
                        {"post_header_delay_s": 0.15, "tool_calls": [{"id": "tc1", "name": "ping", "arguments": "{}"}]},
                    ]
                }
            ])

            with ServeProcess(env, ollama=True) as srv:
                c1, _, b1 = http_json(srv.ollama_url, "/api/embed", body={"model": "olmm", "input": ["a", "b"], "dimensions": 2, "truncate": False})
                self.assertEqual(c1, 200)
                self.assertEqual(len(b1["embeddings"]), 2)
                self.assertEqual(len(b1["embeddings"][0]), 2)

                c2, _, _ = http_json(
                    srv.ollama_url,
                    "/api/generate",
                    body={"model": "olmm", "prompt": "<s>[INST]describe", "raw": True, "images": [jpeg_b64], "stream": False},
                )
                self.assertEqual(c2, 200)

                c3, _, _ = http_json(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "olmm", "stream": False, "messages": [{"role": "user", "content": "see", "images": [jpeg_b64, webp_b64]}]},
                )
                self.assertEqual(c3, 200)

                c4, _, items4 = http_ndjson(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "olmm", "stream": True, "messages": [{"role": "user", "content": "call tool"}]},
                )
                self.assertEqual(c4, 200)
                self.assertGreater(items4[-1].get("eval_duration", 0), 0)

                reqs = env.llama_server_requests()
                emb_req = next(r for r in reqs if r["path"] == "/v1/embeddings")
                self.assertEqual(emb_req["body"].get("dimensions"), 2)
                self.assertIs(emb_req["body"].get("truncate"), False)

                raw_req = next(r for r in reqs if r["path"] in ("/v1/completions", "/completion"))
                self.assertIn(jpeg_b64, json.dumps(raw_req["body"]))

                chat_reqs = [r for r in reqs if r["path"] == "/v1/chat/completions"]
                chat_dump = json.dumps(chat_reqs[0]["body"])
                self.assertIn(f"data:image/jpeg;base64,{jpeg_b64}", chat_dump)
                self.assertIn(f"data:image/webp;base64,{webp_b64}", chat_dump)

    def test_extra_asleep_fifo_switch_to_disconnect_reload_and_grow_wait_contention(self) -> None:
        """Extra 4: asleep FIFO wake + switch_to disconnect cleanup + concurrent reload + GROW_WAIT contention."""
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("f1.gguf", name="m1", layers=4)
            m2 = env.write_gguf("f2.gguf", name="m2", layers=4)
            m3 = env.write_gguf("f3.gguf", name="m3", layers=4)
            env.write_models(f'[models.m1]\nfile = "{m1}"\nctx = 4096\n[models.m2]\nfile = "{m2}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {"health_delay_s": 0.8, "responses": [{"text": "from-m2"}]},
                {"responses": [{"text": "from-m1-fifo"}, {"post_header_delay_s": 2.5, "chunks": ["slow-m1"]}]},
                {"responses": [{"post_header_delay_s": 7.0, "chunks": ["proc-during-grow"]}]},
                {"health_delay_s": 2.0, "responses": [{"text": "card-grow"}]},
            ])

            with ServeProcess(env, ["--idle", "5", "--allow-gpu"]) as srv:
                res_a: dict[str, Any] = {}

                def _call_chat(store: dict[str, Any], key: str, model_name: str, msg: str, stream: bool = False) -> None:
                    try:
                        if stream:
                            store[key] = http_sse(
                                srv.base_url,
                                "/v1/chat/completions",
                                body={"model": model_name, "stream": True, "messages": [{"role": "user", "content": msg}]},
                                timeout=30.0,
                            )
                        else:
                            store[key] = http_json(
                                srv.base_url,
                                "/v1/chat/completions",
                                body={"model": model_name, "stream": False, "messages": [{"role": "user", "content": msg}]},
                                timeout=30.0,
                            )
                    except BaseException as exc:
                        store[f"{key}_err"] = exc

                t1 = threading.Thread(target=_call_chat, args=(res_a, "r1", "m2", "a"), daemon=True)
                t2 = threading.Thread(target=_call_chat, args=(res_a, "r2", "m1", "b"), daemon=True)
                t1.start()
                time.sleep(0.15)
                t2.start()
                t1.join(timeout=35.0)
                t2.join(timeout=35.0)
                self.assertNotIn("r1_err", res_a, msg=f"t1 failed: {res_a.get('r1_err')}")
                self.assertNotIn("r2_err", res_a, msg=f"t2 failed: {res_a.get('r2_err')}")
                self.assertIn("r1", res_a)
                self.assertIn("r2", res_a)
                self.assertEqual(res_a["r1"][0], 200)
                self.assertEqual(res_a["r2"][0], 200)
                self.assertEqual(env.llama_server_calls()[0]["parsed"].get("-a"), "m2")

                res_b: dict[str, Any] = {}
                t3 = threading.Thread(target=_call_chat, args=(res_b, "sse", "m1", "hold", True), daemon=True)
                t3.start()
                time.sleep(0.3)
                sw_body = json.dumps({"model": "m2", "stream": False, "messages": [{"role": "user", "content": "switch"}]}).encode("utf-8")
                sw_req = (
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{srv.port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(sw_body)}\r\n\r\n"
                ).encode("utf-8") + sw_body
                with socket.create_connection(("127.0.0.1", srv.port), timeout=5.0) as sw_sock:
                    sw_sock.sendall(sw_req)
                    time.sleep(0.3)

                env.write_models(f'[models.m1]\nfile = "{m1}"\nctx = 4096\n[models.m2]\nfile = "{m2}"\nctx = 4096\n[models.m3]\nfile = "{m3}"\nctx = 4096\n')
                rc_rel, _, rb_rel = http_json(srv.base_url, "/lodger/reload", method="POST", body={})
                t3.join(timeout=35.0)
                self.assertNotIn("sse_err", res_b, msg=f"t3 failed: {res_b.get('sse_err')}")
                self.assertEqual(rc_rel, 200)
                self.assertIn("m3", rb_rel["models"])
                st = srv.status()
                self.assertEqual(st["model"], "m1")
                self.assertIsNone(st.get("switching_to"))
                stay_end = time.monotonic() + 1.3
                while time.monotonic() < stay_end:
                    time.sleep(0.25)
                    st = srv.status()
                    self.assertIsNone(st.get("switching_to"))
                    self.assertEqual(st["model"], "m1")

                http_json(srv.base_url, "/lodger/move", method="POST", body={})
                self.assertTrue(_wait_until(lambda: srv.status()["where"] == "processor" and srv.status()["ready"], timeout=10.0))

                launched_new = _wait_until(lambda: len(env.llama_server_calls()) >= 4, timeout=75.0, interval=0.15)
                self.assertTrue(launched_new)

                res_c: dict[str, Any] = {}
                t5 = threading.Thread(target=_call_chat, args=(res_c, "sse", "m1", "grow", True), daemon=True)
                t5.start()
                in_grow_wait = _wait_until(lambda: srv.status()["where"] == "card", timeout=8.0, interval=0.1)
                self.assertTrue(in_grow_wait, msg=f"new card engine did not enter GROW_WAIT; status={srv.status()}")
                env.add_proc_fdinfo(
                    9999,
                    10,
                    "renderD128",
                    {
                        "drm-driver": "amdgpu",
                        "drm-pdev": "0000:03:00.0",
                        "drm-client-id": "99",
                        "drm-resident-vram": "1048576 KiB",
                    },
                    comm="game",
                )
                env.set_vram_used("0000:03:00.0", 4 * GIB)
                t5.join(timeout=35.0)
                self.assertNotIn("sse_err", res_c, msg=f"t5 failed: {res_c.get('sse_err')}")
                self.assertEqual(res_c["sse"][0], 200)
                self.assertIn("proc-during-grow", json.dumps(res_c["sse"][2]))
                self.assertEqual(srv.status()["where"], "processor")
                self.assertEqual(len(env.llama_server_calls()), 4)

    def test_extra_ask_system_no_think_stdin_pi_port_keyfile_and_config_defaults(self) -> None:
        """Extra 5: config.toml serve defaults + lodger ask (--system, --no-think, stdin) + lodger pi (--port, --api-key-file, !cat)."""
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("one.gguf", name="one-model", layers=4)
            m2 = env.write_gguf("two.gguf", name="two-model", layers=4)
            mm = env.write_mmproj("two-mm.gguf")
            key_file = env.root / "serve.key"
            key_file.write_text("pi-ask-secret\n", encoding="utf-8")
            env.write_models(f'[models.one]\nfile = "{m1}"\nctx = 4096\n[models.two]\nfile = "{m2}"\nmmproj = "{mm}"\nctx = 4096\n')
            env.write_config({
                "serve": {
                    "allow_gpu": True,
                    "default": "two",
                    "api_key_file": str(key_file),
                    "threads": 2,
                },
                "extras": {"pi": True},
            })
            env.configure_shim("pi", stdout="pi-ok\n", returncode=0)
            env.set_llama_server_scenarios([{"responses": [{"chunks": ["ask-answer"]}]}])

            hdrs = {"Authorization": "Bearer pi-ask-secret"}
            with ServeProcess(env, [], headers=hdrs) as srv:
                st = srv.status(headers=hdrs)
                self.assertEqual(st["default"], "two")
                self.assertEqual(st["model"], "two")
                self.assertEqual(st["where"], "card")

                unauth_code, _, _ = http_json(srv.base_url, "/v1/models")
                self.assertEqual(unauth_code, 401)
                self.assertEqual(env.llama_server_calls()[0]["parsed"].get("-t"), "2")

                ask_res = run_cli(
                    env,
                    ["ask", "--port", str(srv.port), "--api-key-file", str(key_file), "--system", "Be brief", "--no-think"],
                    stdin="question via stdin\n",
                )
                self.assertEqual(ask_res.returncode, 0, msg=ask_res.stderr + ask_res.stdout)
                self.assertIn("ask-answer", ask_res.stdout)

                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/chat/completions"]
                self.assertEqual(reqs[0]["body"]["messages"][0], {"role": "system", "content": "Be brief"})
                self.assertEqual(reqs[0]["body"]["messages"][1]["content"].strip(), "question via stdin")
                self.assertTrue(
                    reqs[0]["body"].get("chat_template_kwargs") == {"enable_thinking": False}
                    or reqs[0]["body"].get("reasoning_budget") == 0,
                    msg=f"--no-think not forwarded: {reqs[0]['body']}",
                )

                pi_res = run_cli(env, ["pi", "--port", str(srv.port), "--api-key-file", str(key_file), "--version"])
                self.assertEqual(pi_res.returncode, 0, msg=pi_res.stderr + pi_res.stdout)
                self.assertIn("pi-ok", pi_res.stdout)
                self.assertEqual(env.shim_calls("pi")[-1]["argv"], ["--version"])

                pi_models = json.loads((env.pi_dir / "models.json").read_text(encoding="utf-8"))
                prov = pi_models["providers"]["lodger"]
                self.assertEqual(prov["baseUrl"], f"http://127.0.0.1:{srv.port}/v1")
                self.assertEqual(prov["apiKey"], f"!cat {shlex.quote(str(key_file.resolve()))}")
                two_entry = next(m for m in prov["models"] if m["id"] == "two")
                self.assertEqual(two_entry["input"], ["text", "image"])

    def test_extra_fdinfo_contention_eviction_and_grow_back_slot_restore(self) -> None:
        """Extra 6: Neighbors fdinfo contention eviction during Chat SSE + quiet-card grow-back with --slot-save-path."""
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("gb.gguf", name="gb-model", layers=4)
            env.write_models(f'[models.gb]\nfile = "{m1}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {"responses": [{"post_header_delay_s": 10.0, "chunks": ["never-sent"]}]},
                {"responses": [{"chunks": ["cpu-continued ", "ok"]}]},
                {"responses": [{"text": "back-on-card"}]},
            ])

            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual(srv.status()["where"], "card")
                out1: dict[str, Any] = {}
                t1 = threading.Thread(
                    target=lambda: out1.__setitem__(
                        "sse",
                        http_sse(
                            srv.base_url,
                            "/v1/chat/completions",
                            body={"model": "gb", "stream": True, "messages": [{"role": "user", "content": "share gpu"}]},
                            timeout=25.0,
                        ),
                    ),
                    daemon=True,
                )
                t1.start()
                time.sleep(0.4)
                env.add_proc_fdinfo(
                    9999,
                    10,
                    "renderD128",
                    {
                        "drm-driver": "amdgpu",
                        "drm-pdev": "0000:03:00.0",
                        "drm-client-id": "99",
                        "drm-engine-gfx": "0 ns",
                        "drm-resident-vram": f"{1024 * 1024} KiB",
                    },
                    comm="game",
                )
                env.set_vram_used("0000:03:00.0", 4 * GIB)
                t1.join(timeout=25.0)
                c1, _, ev1 = out1["sse"]
                self.assertEqual(c1, 200)
                txt1 = "".join(
                    (d["choices"][0]["delta"].get("content") or "")
                    for _, d in _sse_json_events(ev1)
                    if "choices" in d
                )
                self.assertEqual(txt1, "cpu-continued ok")
                self.assertEqual(srv.status()["where"], "processor")

                shutil.rmtree(env.sysroot / "proc" / "9999")
                env.set_vram_used("0000:03:00.0", 512 * MIB)

                grew = _wait_until(lambda: srv.status()["where"] == "card" and srv.status()["ready"], timeout=135.0, interval=0.5)
                self.assertTrue(grew, msg=f"Did not grow back within 135s; status={srv.status()}")

                c2, _, r2 = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "gb", "stream": False, "messages": [{"role": "user", "content": "card"}]},
                )
                self.assertEqual(c2, 200)
                self.assertEqual(r2["choices"][0]["message"]["content"], "back-on-card")

                calls = env.llama_server_calls()
                self.assertEqual(len(calls), 3)
                for call in calls:
                    self.assertIn("--slot-save-path", call["parsed"])
                reqs = env.llama_server_requests()
                self.assertTrue(any(r["path"].startswith("/slots/") and "action=save" in r["query"] for r in reqs))
                self.assertTrue(any(r["path"].startswith("/slots/") and "action=restore" in r["query"] for r in reqs))

    def test_extra_invalid_models_422_preservation_and_config_sighup_reload(self) -> None:
        """Extra 7: POST /lodger/reload 422 preserving active engine + SIGHUP reloading config.toml serve defaults."""
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("cfg1.gguf", name="cfg1", layers=4)
            m2 = env.write_gguf("cfg2.gguf", name="cfg2", layers=4)
            env.write_models(f'[models.cfg1]\nfile = "{m1}"\nctx = 4096\n')
            env.write_config({"serve": {"threads": 2}})
            env.set_llama_server_scenarios([
                {"responses": [{"text": "still-alive", "repeat": True}]},
                {"responses": [{"text": "cfg2-ok", "repeat": True}]},
            ])

            with ServeProcess(env, []) as srv:
                self.assertEqual(srv.status()["model"], "cfg1")
                env.write_models("[models.bad\nfile = 'unclosed")
                code_err, _, body_err = http_json(srv.base_url, "/lodger/reload", method="POST", body={})
                self.assertEqual(code_err, 422)
                self.assertIs(body_err["reloaded"], False)
                self.assertTrue(body_err["error"])
                self.assertEqual(body_err["models"], ["cfg1"])

                c_alive, _, r_alive = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "cfg1", "stream": False, "messages": [{"role": "user", "content": "alive"}]},
                )
                self.assertEqual(c_alive, 200)
                self.assertEqual(r_alive["choices"][0]["message"]["content"], "still-alive")
                self.assertEqual(len(env.llama_server_calls()), 1)

                env.write_models(f'[models.cfg1]\nfile = "{m1}"\nctx = 4096\n[models.cfg2]\nfile = "{m2}"\nctx = 4096\n')
                env.write_config({"serve": {"threads": 4, "default": "cfg2"}})
                srv.sighup()
                reloaded = _wait_until(
                    lambda: "cfg2" in srv.status()["models"] and srv.status()["models_file"]["error"] is None,
                    timeout=8.0,
                )
                self.assertTrue(reloaded)
                self.assertEqual(srv.status()["default"], "cfg2")

                c2, _, r2 = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "cfg2", "stream": False, "messages": [{"role": "user", "content": "new"}]},
                )
                self.assertEqual(c2, 200)
                self.assertEqual(r2["choices"][0]["message"]["content"], "cfg2-ok")
                self.assertEqual(env.llama_server_calls()[1]["parsed"].get("-t"), "4")

    def test_extra_model_by_id_refused_error_shape_moz_ext_and_sdk_cors_headers(self) -> None:
        """Extra 8: GET /v1/models/{id} (created int, 404) + refused() error shape + moz-extension:// + SDK CORS headers."""
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("vis.gguf", name="vis-model", layers=4)
            mm = env.write_mmproj("vis-mm.gguf")
            key_file = env.root / "k.txt"
            key_file.write_text("ext-key\n", encoding="utf-8")
            env.write_models(f'[models.vis]\nfile = "{m1}"\nmmproj = "{mm}"\nctx = 4096\n')

            hdrs = {"Authorization": "Bearer ext-key"}
            with ServeProcess(env, ["--api-key-file", str(key_file)], headers=hdrs) as srv:
                raw_opt = http_raw(
                    "127.0.0.1",
                    srv.port,
                    (
                        f"OPTIONS /v1/models/vis HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{srv.port}\r\n"
                        f"Origin: moz-extension://addon-123\r\n"
                        f"Access-Control-Request-Headers: Authorization, Content-Type, X-Stainless-OS, X-Stainless-Arch, OpenAI-Beta, X-Title, HTTP-Referer\r\n"
                        f"Connection: close\r\n\r\n"
                    ).encode("utf-8"),
                )
                st_opt, h_opt, _ = _parse_http_raw(raw_opt)
                self.assertEqual(st_opt, 204)
                self.assertEqual(h_opt.get("access-control-allow-origin"), "moz-extension://addon-123")
                self.assertEqual(h_opt.get("vary"), "Origin")
                allow_hdrs = h_opt.get("access-control-allow-headers", "").lower()
                for needed in ("x-stainless-", "openai-beta", "x-title", "http-referer"):
                    self.assertIn(needed, allow_hdrs)

                c_vis, h_vis, b_vis = http_json(srv.base_url, "/v1/models/vis", headers={**hdrs, "Origin": "moz-extension://addon-123"})
                self.assertEqual(c_vis, 200)
                self.assertEqual(h_vis.get("access-control-allow-origin"), "moz-extension://addon-123")
                self.assertEqual(b_vis["id"], "vis")
                self.assertEqual(b_vis["object"], "model")
                self.assertIs(type(b_vis["created"]), int)
                self.assertIs(b_vis["vision"], True)

                c_404, _, b_404 = http_json(srv.base_url, "/v1/models/unknown", headers=hdrs)
                self.assertEqual(c_404, 404)
                self.assertEqual(b_404["error"]["type"], "not_found_error")
                self.assertEqual(b_404["error"]["code"], 404)

                c_403, _, b_403 = http_json(srv.base_url, "/v1/models", headers={"Host": f"evil.example:{srv.port}"})
                self.assertEqual(c_403, 403)
                self.assertEqual(b_403["error"]["type"], "permission_error")
                self.assertEqual(b_403["error"]["code"], 403)

                c_401, h_401, b_401 = http_json(srv.base_url, "/v1/models", headers={"Authorization": "Bearer wrong"})
                self.assertEqual(c_401, 401)
                self.assertEqual(h_401.get("www-authenticate"), 'Bearer realm="lodger"')
                self.assertEqual(b_401["error"]["type"], "authentication_error")
                self.assertEqual(b_401["error"]["code"], 401)


if __name__ == "__main__":
    unittest.main()
