"""Tier 2 opaque-box boundary and corner-case E2E tests for planning, catalog, HW, and CLI tools."""
from __future__ import annotations

import hashlib
import http.server
import io
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tarfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from tests.e2e.harness import (
    IsolatedEnv,
    ServeProcess,
    http_json,
    run_cli,
    write_gguf_file,
)

KiB = 1024
MiB = 1 << 20
GiB = 1 << 30

_GRANITE_PICK_NAME = "granite-4.2-3b"
_GRANITE_PICK_SIZE = 2244011552
_GRANITE_PICK_SHA12 = "e04066639658"

_QWEN4B_PICK_NAME = "qwen3.5-4b"
_QWEN4B_PICK_SIZE = 2740937888
_QWEN4B_PICK_SHA12 = "00fe7986ff5f"

_OFFLINE_HF_ENV = {"LODGER_E2E_HTTP_MAP": json.dumps({"https://huggingface.co": "http://127.0.0.1:1"})}


def _disable_cgroup_cap(env: IsolatedEnv) -> None:
    cg = env.sysroot / "proc" / "self" / "cgroup"
    cg.parent.mkdir(parents=True, exist_ok=True)
    cg.write_text("0::/\n", encoding="utf-8")


def _write_desktop_notes(env: IsolatedEnv, pci: str, notes: dict[int, list[int]]) -> Path:
    path = env.runs_dir() / f"desktop-{pci}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({str(k): v for k, v in notes.items()}), encoding="utf-8")
    return path


def _seed_picker_header(env: IsolatedEnv, name: str, sha12: str, size: int) -> Path:
    hdir = env.cache_home / "lodger" / "headers"
    hdir.mkdir(parents=True, exist_ok=True)
    dest = hdir / f"{name}-{sha12}.gguf"
    kv = {
        "general.alignment": 32,
        "general.architecture": "llama",
        "general.name": name,
        "general.file_type": 2,
        "llama.block_count": 4,
        "llama.context_length": 131072,
    }
    tensors: list[tuple[str, list[int], int]] = [
        ("token_embd.weight", [256, 256], 2),
        ("output.weight", [256, 256], 2),
    ]
    for i in range(4):
        tensors.extend([
            (f"blk.{i}.attn_q.weight", [256, 256], 2),
            (f"blk.{i}.attn_k.weight", [256, 256], 2),
            (f"blk.{i}.attn_v.weight", [256, 256], 2),
            (f"blk.{i}.ffn_gate.weight", [256, 256], 2),
        ])
    write_gguf_file(dest, kv, tensors)
    with open(dest, "r+b") as f:
        f.truncate(size)
    return dest


def _extract_command_line(stdout: str) -> str:
    for line in stdout.splitlines():
        if line.startswith("Command: "):
            return line[len("Command: "):]
    return ""


def _make_tar_gz_bytes(files: dict[str, bytes]) -> tuple[bytes, str]:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel, content in files.items():
            ti = tarfile.TarInfo(name=rel)
            ti.size = len(content)
            ti.mode = 0o755
            tf.addfile(ti, io.BytesIO(content))
    raw = buf.getvalue()
    return raw, "sha256:" + hashlib.sha256(raw).hexdigest()


def _start_fake_github_server(releases: list[dict[str, Any]], assets: dict[str, bytes]) -> tuple[http.server.ThreadingHTTPServer, threading.Thread, int]:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/repos/ggml-org/llama.cpp/releases":
                raw = json.dumps(releases).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path.startswith("/repos/ggml-org/llama.cpp/releases/tags/"):
                tag = path.rsplit("/", 1)[-1]
                hit = next((r for r in releases if r.get("tag_name") == tag), None)
                if hit is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                raw = json.dumps(hit).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path in assets:
                raw = assets[path]
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(404)
            self.end_headers()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, t, int(srv.server_address[1])


def _cleanup_session_processes(session_id: str) -> None:
    uid = os.getuid()
    tag = f"LODGER_E2E_SESSION={session_id}".encode("utf-8")
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == os.getpid():
            continue
        try:
            if os.stat(f"/proc/{name}").st_uid != uid:
                continue
            with open(f"/proc/{name}/environ", "rb") as f:
                data = f.read()
        except OSError:
            continue
        if tag in data.split(b"\x00"):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass


# ==============================================================================
# Area A1 — Feature #1: Calibration & beside_llama (7 tests)
# ==============================================================================


class Tier2CalibrationTests(unittest.TestCase):
    def test_t2_f01_legacy_calibration_missing_pci_backend_ignored(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            cal = env.runs_dir() / "calibration.jsonl"
            cal.parent.mkdir(parents=True, exist_ok=True)
            cal.write_text(
                json.dumps({"time": "2026-10-01 00:00:00", "model": "old", "llama_gpu_est": 2 * GiB, "gpu_real": 3 * GiB}) + "\n",
                encoding="utf-8",
            )
            res = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("plus 256 MiB for the card's runtime (no runs measured yet)", res.stdout)

    def test_t2_f01_calibration_cross_pci_and_backend_isolation(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            cal = env.runs_dir() / "calibration.jsonl"
            cal.parent.mkdir(parents=True, exist_ok=True)
            rows = [
                {"pci": "0000:11:00.0", "backend": "vulkan", "llama_gpu_est": 2 * GiB, "gpu_real": 2 * GiB + 1400 * MiB},
                {"pci": "0000:03:00.0", "backend": "rocm", "llama_gpu_est": 2 * GiB, "gpu_real": 2 * GiB + 1400 * MiB},
            ]
            cal.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            res = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("plus 256 MiB for the card's runtime (no runs measured yet)", res.stdout)

    def test_t2_f01_calibration_damaged_and_nonfinite_lines_skipped(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            cal = env.runs_dir() / "calibration.jsonl"
            cal.parent.mkdir(parents=True, exist_ok=True)
            lines = [
                "{bad json",
                json.dumps({"pci": "0000:03:00.0", "backend": "vulkan", "llama_gpu_est": True, "gpu_real": 100}),
                json.dumps({"pci": "0000:03:00.0", "backend": "vulkan", "llama_gpu_est": 1000, "gpu_real": None}),
                json.dumps({"pci": "0000:03:00.0", "backend": "vulkan", "llama_gpu_est": 1 * GiB, "gpu_real": 1 * GiB + 256 * MiB, "beside_llama": -50}),
            ]
            cal.write_text("\n".join(lines) + "\n", encoding="utf-8")
            res = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("plus 384 MiB for the card's runtime (learned from 1 recent runs)", res.stdout)

    def test_t2_f01_beside_llama_subtracted_no_double_count_mmproj(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            mm = env.write_mmproj("mm.gguf")
            env.write_models(f'[models.m]\nfile = "{gguf}"\nmmproj = "{mm}"\n')
            cal = env.runs_dir() / "calibration.jsonl"
            cal.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "pci": "0000:03:00.0",
                "backend": "vulkan",
                "llama_gpu_est": 2 * GiB,
                "beside_llama": 1500 * MiB,
                "gpu_real": 2 * GiB + 1500 * MiB + 256 * MiB,
            }
            cal.write_text(json.dumps(row) + "\n", encoding="utf-8")
            res = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("plus 384 MiB for the card's runtime (learned from 1 recent runs)", res.stdout)

    def test_t2_f01_overhead_clamping_floor_cap_and_last_5_window(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            cal = env.runs_dir() / "calibration.jsonl"
            cal.parent.mkdir(parents=True, exist_ok=True)

            cases = [
                (
                    [{"pci": "0000:03:00.0", "backend": "vulkan", "llama_gpu_est": 2 * GiB, "gpu_real": 2 * GiB}],
                    "plus 256 MiB for the card's runtime (learned from 1 recent runs)",
                ),
                (
                    [{"pci": "0000:03:00.0", "backend": "vulkan", "llama_gpu_est": 2 * GiB, "gpu_real": 6 * GiB}],
                    "plus 1536 MiB for the card's runtime (learned from 1 recent runs)",
                ),
                (
                    [{"pci": "0000:03:00.0", "backend": "vulkan", "llama_gpu_est": 2 * GiB, "gpu_real": 6 * GiB}]
                    + [{"pci": "0000:03:00.0", "backend": "vulkan", "llama_gpu_est": 2 * GiB, "gpu_real": 2 * GiB + 64 * MiB} for _ in range(5)],
                    "plus 256 MiB for the card's runtime (learned from 5 recent runs)",
                ),
            ]
            for idx, (rows, expected) in enumerate(cases):
                with self.subTest(case=idx):
                    cal.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                    res = run_cli(env, ["plan", "m", "--allow-gpu"])
                    self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
                    self.assertIn(expected, res.stdout)

    def test_t2_f01_backend_default_overhead_rocm_vs_vulkan(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("rocm",)) as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            res = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("plus 512 MiB for the card's runtime (no runs measured yet)", res.stdout)

    def test_t2_f01_early_crash_rc_nonzero_does_not_pollute_calibration(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            env.set_llama_cli_script({"returncode": 1, "stdout": "", "stderr": "boom"})
            run_res = run_cli(env, ["run", "m", "--allow-gpu", "--prompt", "hi"])
            self.assertEqual(run_res.returncode, 1, msg=run_res.stderr + run_res.stdout)
            rows = env.read_calibration()
            self.assertTrue(rows)
            self.assertEqual(rows[-1]["exit"], 1)
            self.assertIsNone(rows[-1]["gpu_real"])
            plan_res = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(plan_res.returncode, 0, msg=plan_res.stderr + plan_res.stdout)
            self.assertIn("plus 256 MiB for the card's runtime (no runs measured yet)", plan_res.stdout)


# ==============================================================================
# Area A2 — Features #2 & #9: with_margin(), device_check, Quick Bugs (12 tests)
# ==============================================================================


class Tier2MarginAndQuickBugsTests(unittest.TestCase):
    def test_t2_f02_exact_weights_not_inflated_by_est_margin(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="m", layers=8, cols=8192, rows=8192, quant_type=1)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            env.set_fit_params_script([{"device": "Host", "model_mib": 4352, "context_mib": 64, "compute_mib": 64}])
            res = run_cli(env, ["plan", "m", "--allow-gpu", "--pretend-vram-free", "7048"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Everything fits on the graphics card", res.stdout)
            self.assertIn("8 of 8 layers", res.stdout)

    def test_t2_f02_overhead_and_moe_cache_not_padded_by_10pct(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            cal = env.runs_dir() / "calibration.jsonl"
            cal.parent.mkdir(parents=True, exist_ok=True)
            # worst = 896 MiB -> learned overhead = 1024 MiB
            cal.write_text(
                json.dumps({"pci": "0000:03:00.0", "backend": "vulkan", "llama_gpu_est": 2 * GiB, "gpu_real": 2 * GiB + 896 * MiB}) + "\n",
                encoding="utf-8",
            )
            # 4 layers: dense 96 MiB/layer (384 total) + output 32 MiB = 416 MiB; experts 2048 MiB/layer -> n_cpu_moe=4
            gguf = env.write_gguf("moe.gguf", arch="qwen3moe", name="moe", layers=4, cols=4096, rows=4096, experts=64, expert_used=2, quant_type=1)
            env.write_models(f'[models.moe]\nfile = "{gguf}"\nmoe-cache-mib = 2048\n')
            env.set_fit_params_script([{"device": "Host", "model_mib": 500, "context_mib": 100, "compute_mib": 100}])
            # exact = 416 + 1024 + 2048 = 3488 MiB; padded(3488, 200) = 3964 MiB <= 4052 MiB budget
            # (whereas old with_margin(3488 + 200) = 4312.8 MiB would overflow 4052 MiB)
            res = run_cli(env, ["plan", "moe", "--allow-gpu", "--pretend-vram-free", "6100"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Plan: graphics card: 4 of 4 layers", res.stdout)
            self.assertIn("--moe-cache-mib 2048", _extract_command_line(res.stdout))

    def test_t2_f02_proj_work_already_padded_not_double_margined(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="m", layers=4, cols=4096, rows=4096, quant_type=1)
            mm = env.write_mmproj("mm.gguf", has_audio=True)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nmmproj = "{mm}"\n')
            env.set_fit_params_script([{"device": "Host", "model_mib": 600, "context_mib": 100, "compute_mib": 100}])
            # weights=576 MiB, overhead=256 MiB, proj_work=1024 MiB -> exact~1856, padded~2332 MiB <= 2372 budget
            # (double-margining proj_work as uncertain would need ~2435 MiB > 2372 MiB)
            res = run_cli(env, ["plan", "m", "--allow-gpu", "--pretend-vram-free", "4420"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Everything fits on the graphics card", res.stdout)
            self.assertIn("4 of 4 layers", res.stdout)

    def test_t2_f02_device_check_tighter_5pct_128m_cushion(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 17163091968 - 10240 * MiB)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            env.set_fit_params_script([
                {"device": "Host", "model_mib": 10, "context_mib": 64, "compute_mib": 64},
                {"device": "Vulkan0", "model_mib": 7350, "context_mib": 200, "compute_mib": 200},
            ])
            res = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Plan: graphics card:", res.stdout)
            vk_calls = [c for c in env.fit_params_calls() if c.get("device") == "Vulkan0"]
            self.assertEqual(len(vk_calls), 1)

    def test_t2_f02_device_check_3rd_shrunk_plan_not_discarded(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 17163091968 - 6144 * MiB)
            gguf = env.write_gguf("m.gguf", name="m", layers=16, cols=4096, rows=6144, quant_type=1)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            env.set_fit_params_script([
                {"device": "Host", "model_mib": 3120, "context_mib": 100, "compute_mib": 100},
                {"device": "Vulkan0", "ngl": "17", "model_mib": 3550, "context_mib": 100, "compute_mib": 100},
                {"device": "Vulkan0", "ngl": "16", "model_mib": 3550, "context_mib": 100, "compute_mib": 100},
                {"device": "Vulkan0", "ngl": "14", "model_mib": 3550, "context_mib": 100, "compute_mib": 100},
                {"device": "Vulkan0", "model_mib": 1800, "context_mib": 100, "compute_mib": 100},
            ])
            res = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Plan: graphics card:", res.stdout)
            self.assertIn("of 16 layers", res.stdout)
            self.assertNotIn("Graphics card not used:", res.stdout)
            vk_calls = [c for c in env.fit_params_calls() if c.get("device") == "Vulkan0"]
            self.assertEqual(len(vk_calls), 4)

    def test_t2_f02_device_check_exhausted_4_attempts_falls_back_to_cpu(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 17163091968 - 6144 * MiB)
            gguf = env.write_gguf("m.gguf", name="m", layers=16, cols=4096, rows=6144, quant_type=1)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            env.set_fit_params_script([
                {"device": "Host", "model_mib": 3120, "context_mib": 100, "compute_mib": 100},
                {"device": "Vulkan0", "model_mib": 3550, "context_mib": 100, "compute_mib": 100},
            ])
            res = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Couldn't get our plan and llama.cpp's estimate to agree; not using the graphics card", res.stdout)
            self.assertIn("Plan: processor only;", res.stdout)

    def test_t2_f09_cpu_only_ctx_selection_applies_with_margin(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _disable_cgroup_cap(env)
            env.set_meminfo(16 << 30, 5000 * MiB)
            gguf = env.write_gguf("m.gguf", name="m", layers=4, quant_type=1)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            env.set_fit_params_script([{"device": "Host", "model_mib": 10, "context_mib": 200, "compute_mib": 100}])
            res = run_cli(env, ["plan", "m", "--cpu-only", "--ctx", "4096"])
            self.assertEqual(res.returncode, 2, msg=res.stderr + res.stdout)
            self.assertIn("REFUSED: Not enough RAM even on the processor", res.stdout)
            self.assertIn("(with margin)", res.stdout)

    def test_t2_f09_missing_fit_params_binary_error(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.install_llama_build(no_fit_params=True)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            res = run_cli(env, ["plan", "m"])
            self.assertEqual(res.returncode, 1, msg=res.stderr + res.stdout)
            self.assertIn("can't find llama.cpp's llama-fit-params", res.stderr)
            self.assertIn("lodger setup", res.stderr)

    def test_t2_f09_fit_params_unreadable_model_cached(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            env.set_fit_params_script([{"returncode": 1, "stderr": "gguf_init_from_file: invalid ggml type"}])
            res1 = run_cli(env, ["plan", "m"])
            after_first = len(env.fit_params_calls())
            self.assertGreaterEqual(after_first, 1)
            res2 = run_cli(env, ["plan", "m"])
            self.assertEqual(res1.returncode, 1)
            self.assertEqual(res2.returncode, 1)
            self.assertIn("failed (exit 1)", res1.stderr)
            self.assertIn("invalid ggml type", res1.stderr)
            self.assertIn("invalid ggml type", res2.stderr)
            self.assertIn("(remembered:", res2.stderr)
            self.assertEqual(len(env.fit_params_calls()), after_first)

    def test_t2_f09_fit_params_missing_row_on_rc0(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            env.set_fit_params_script([{"returncode": 0, "omit_row": True, "stdout": "unrelated output"}])
            res = run_cli(env, ["plan", "m"])
            self.assertEqual(res.returncode, 1, msg=res.stderr + res.stdout)
            self.assertIn("gave no estimate for Host", res.stderr)

    def test_t2_f09_fit_params_crashed_signal(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            env.set_fit_params_script([{"returncode": 139, "stderr": "1.0 E llama_model_load: segfault detail"}])
            res = run_cli(env, ["plan", "m"])
            self.assertEqual(res.returncode, 1, msg=res.stderr + res.stdout)
            self.assertIn("llama-fit-params failed (exit 139)", res.stderr)
            self.assertIn("llama_model_load: segfault detail", res.stderr)

    def test_t2_f09_flash_attn_bool_refused_and_draft_mtp_strip(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            dense = env.write_gguf("dense.gguf", name="dense", layers=4)
            dense2 = env.write_gguf("dense2.gguf", name="dense2", layers=4)
            nextn = env.write_gguf("nextn.gguf", arch="deepseek2", name="nextn", layers=6, nextn_predict_layers=1)
            env.write_models(
                "\n".join([
                    "[models.badfa]",
                    f'file = "{dense}"',
                    "flash-attn = true",
                    "[models.badfa2]",
                    f'file = "{dense2}"',
                    "fa = true",
                    "[models.mtp]",
                    f'file = "{nextn}"',
                    'spec-type = " draft-mtp , ngram-simple "',
                ])
                + "\n"
            )
            r1 = run_cli(env, ["plan", "badfa"])
            r2 = run_cli(env, ["plan", "badfa2"])
            r3 = run_cli(env, ["plan", "mtp", "--allow-gpu"])
            self.assertEqual(r1.returncode, 1, msg=r1.stderr + r1.stdout)
            self.assertIn("flash-attn needs a value, not true", r1.stderr)
            self.assertEqual(r2.returncode, 1, msg=r2.stderr + r2.stdout)
            self.assertIn("flash-attn needs a value, not true", r2.stderr)
            self.assertEqual(r3.returncode, 0, msg=r3.stderr + r3.stdout)
            self.assertIn("Multi-token prediction drafting", r3.stdout)


# ==============================================================================
# Area A3 — Feature #3: Prompt-Cache cache_ram_mib & ram_cap (6 tests)
# ==============================================================================


class Tier2PromptCacheTests(unittest.TestCase):
    def test_t2_f03_cache_ram_zero_when_ram_tight(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _disable_cgroup_cap(env)
            env.set_meminfo(16 << 30, 5197 * MiB)
            gguf = env.write_gguf("m.gguf", name="m", layers=4, cols=256, rows=256, quant_type=1)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_fit_params_script([{"device": "Host", "model_mib": 10, "context_mib": 150, "compute_mib": 150}])
            with ServeProcess(env) as srv:
                self.assertTrue(srv.status()["ready"])
                calls = env.llama_server_calls()
                self.assertTrue(calls)
                self.assertEqual(calls[0]["parsed"].get("--cache-ram"), "0")

    def test_t2_f03_cache_ram_clamped_zero_on_negative_room_slow_plan(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _disable_cgroup_cap(env)
            env.set_meminfo(16 << 30, 5600 * MiB)
            gguf = env.write_gguf("m.gguf", name="m", layers=8, cols=4096, rows=4096, quant_type=1)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_fit_params_script([{"device": "Host", "model_mib": 1088, "context_mib": 64, "compute_mib": 64}])
            plan_res = run_cli(env, ["plan", "m", "--cpu-only"])
            self.assertEqual(plan_res.returncode, 0, msg=plan_res.stderr + plan_res.stdout)
            self.assertIn("Weights kept in RAM:", plan_res.stdout)
            self.assertIn("read from the SSD again", plan_res.stdout)
            with ServeProcess(env) as srv:
                self.assertTrue(srv.status()["ready"])
                self.assertEqual(env.llama_server_calls()[0]["parsed"].get("--cache-ram"), "0")

    def test_t2_f03_cache_ram_midrange_proportional(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _disable_cgroup_cap(env)
            env.set_meminfo(16 << 30, 8192 * MiB)
            gguf = env.write_gguf("m.gguf", name="m", layers=4, cols=256, rows=256, quant_type=1)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_fit_params_script([{"device": "Host", "model_mib": 10, "context_mib": 256, "compute_mib": 256}])
            with ServeProcess(env) as srv:
                self.assertTrue(srv.status()["ready"])
                cram = int(env.llama_server_calls()[0]["parsed"].get("--cache-ram", "-1"))
                self.assertGreater(cram, 0)
                self.assertLess(cram, 8192)
                self.assertGreater(cram, 2500)
                self.assertLess(cram, 3000)

    def test_t2_f03_cache_ram_upper_clamp_8192_huge_ram(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _disable_cgroup_cap(env)
            env.set_meminfo(128 << 30, 96 << 30)
            gguf = env.write_gguf("m.gguf", name="m", layers=4, cols=256, rows=256, quant_type=1)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            with ServeProcess(env) as srv:
                self.assertTrue(srv.status()["ready"])
                self.assertEqual(env.llama_server_calls()[0]["parsed"].get("--cache-ram"), "8192")

    def test_t2_f03_cache_ram_sub_mib_floors_to_zero(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _disable_cgroup_cap(env)
            # cached = 18 * 128 KiB = 2304 KiB; anon_bytes = (512 + 220 + 256) MiB = 988 MiB
            avail = 4096 * MiB + 988 * MiB + 2304 * KiB + 512 * KiB
            env.set_meminfo(16 << 30, avail)
            gguf = env.write_gguf("m.gguf", name="m", layers=4, cols=256, rows=256, quant_type=1)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_fit_params_script([{"device": "Host", "model_mib": 10, "context_mib": 100, "compute_mib": 100}])
            with ServeProcess(env) as srv:
                self.assertTrue(srv.status()["ready"])
                self.assertEqual(env.llama_server_calls()[0]["parsed"].get("--cache-ram"), "0")

    def test_t2_f03_apu_shared_memory_subtracts_gpu_bytes_before_cache_ram(self) -> None:
        with IsolatedEnv(profile="laptop-apu") as env:
            _disable_cgroup_cap(env)
            env.set_meminfo(16 << 30, 9 << 30)
            gguf = env.write_gguf("m.gguf", name="m", layers=4, cols=8192, rows=8192, quant_type=1)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_fit_params_script([
                {"device": "Host", "model_mib": 2304, "context_mib": 64, "compute_mib": 64},
                {"device": "Vulkan0", "model_mib": 2304, "context_mib": 64, "compute_mib": 64},
            ])
            with ServeProcess(env) as srv_cpu:
                self.assertTrue(srv_cpu.status()["ready"])
            with ServeProcess(env, ["--allow-gpu"]) as srv_gpu:
                self.assertTrue(srv_gpu.status()["ready"])
            calls = env.llama_server_calls()
            self.assertEqual(len(calls), 2)
            cram_cpu = int(calls[0]["parsed"].get("--cache-ram", "-1"))
            cram_gpu = int(calls[1]["parsed"].get("--cache-ram", "-1"))
            self.assertGreater(cram_cpu, cram_gpu)


# ==============================================================================
# Area A4 — Feature #8: Honor e.ctx in plan / run / picker (6 tests)
# ==============================================================================


class Tier2HonorCtxTests(unittest.TestCase):
    def test_t2_f08_plan_honors_model_toml_ctx(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 16384\n')
            res = run_cli(env, ["plan", "m"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("context 16384 words", res.stdout)
            ctxs = {c["ctx"] for c in env.fit_params_calls()}
            self.assertNotIn(131072, ctxs)
            self.assertIn(16384, ctxs)

    def test_t2_f08_run_honors_model_toml_ctx(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 8192\n')
            res = run_cli(env, ["run", "m", "--cpu-only", "--prompt", "hi"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            calls = env.llama_cli_calls()
            self.assertTrue(calls)
            argv = calls[-1]["argv"]
            idx = argv.index("-c")
            self.assertEqual(argv[idx + 1], "8192")

    def test_t2_f08_cli_ctx_overrides_model_toml_ctx(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 32768\n')
            plan_res = run_cli(env, ["plan", "m", "--ctx", "4096"])
            self.assertEqual(plan_res.returncode, 0, msg=plan_res.stderr + plan_res.stdout)
            self.assertIn("context 4096 words", plan_res.stdout)
            run_res = run_cli(env, ["run", "m", "--cpu-only", "--ctx", "4096", "--prompt", "hi"])
            self.assertEqual(run_res.returncode, 0, msg=run_res.stderr + run_res.stdout)
            argv = env.llama_cli_calls()[-1]["argv"]
            idx = argv.index("-c")
            self.assertEqual(argv[idx + 1], "4096")

    def test_t2_f08_ctx_exceeds_ctx_train_clamped(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="m", layers=4, ctx_train=16384)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 65536\n')
            res = run_cli(env, ["plan", "m"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Context at most 16384 words, what this model was trained for (asked for 65536)", res.stdout)
            self.assertIn("context 16384 words", res.stdout)

    def test_t2_f08_invalid_e_ctx_rejected_and_cli_min_bound(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            ggufs = {name: env.write_gguf(f"{name}.gguf", name=name, layers=4) for name in ("c255", "c0", "cneg", "cbool", "cstr", "cfloat")}
            env.write_models(
                "\n".join([
                    "[models.c255]",
                    f'file = "{ggufs["c255"]}"',
                    "ctx = 255",
                    "[models.c0]",
                    f'file = "{ggufs["c0"]}"',
                    "ctx = 0",
                    "[models.cneg]",
                    f'file = "{ggufs["cneg"]}"',
                    "ctx = -1",
                    "[models.cbool]",
                    f'file = "{ggufs["cbool"]}"',
                    "ctx = true",
                    "[models.cstr]",
                    f'file = "{ggufs["cstr"]}"',
                    'ctx = "8192"',
                    "[models.cfloat]",
                    f'file = "{ggufs["cfloat"]}"',
                    "ctx = 4096.5",
                ])
                + "\n"
            )
            for name in ("c255", "c0", "cneg", "cbool", "cstr", "cfloat"):
                with self.subTest(name=name):
                    res = run_cli(env, ["plan", name])
                    self.assertEqual(res.returncode, 1, msg=res.stderr + res.stdout)
                    self.assertIn("ctx must be a whole number of words, at least 256", res.stderr)
            cli_res = run_cli(env, ["plan", str(ggufs["c255"]), "--ctx", "255"])
            self.assertEqual(cli_res.returncode, 2, msg=cli_res.stderr + cli_res.stdout)
            self.assertIn("--ctx must be at least 256 words", cli_res.stderr)

    def test_t2_f08_picker_models_honors_defaults_ctx(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _seed_picker_header(env, _GRANITE_PICK_NAME, _GRANITE_PICK_SHA12, _GRANITE_PICK_SIZE)
            env.write_models("[defaults]\nctx = 8192\n")
            res = run_cli(env, ["models"], extra_env=_OFFLINE_HF_ENV)
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            calls = [c for c in env.fit_params_calls() if _GRANITE_PICK_NAME in " ".join(c["argv"])]
            self.assertTrue(calls)
            ctxs = {c["ctx"] for c in calls}
            self.assertIn(8192, ctxs)
            self.assertNotIn(131072, ctxs)


# ==============================================================================
# Area A5 — Features #21 & #22: Smart Memory/Speed & auto_moe_cache (13 tests)
# ==============================================================================


class Tier2SmartMemoryAndMoeCacheTests(unittest.TestCase):
    def test_t2_f21_tight_ram_auto_caps_ctx_checkpoints(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _disable_cgroup_cap(env)
            # SWA model with swa_window=5120 -> bend=5632 > 4096 so ckpt(8192)=152 MiB
            gguf = env.write_gguf("swa.gguf", arch="gemma2", name="swa", layers=4, swa_window=5120, swa_pattern=2, quant_type=1)
            env.write_models(f'[models.swa]\nfile = "{gguf}"\n')
            env.set_fit_params_script([
                {"device": "Host", "ctx": 4096, "model_mib": 10, "context_mib": 128, "compute_mib": 32},
                {"device": "Host", "ctx": 5632, "model_mib": 10, "context_mib": 176, "compute_mib": 32},
                {"device": "Host", "ctx": 8192, "model_mib": 10, "context_mib": 216, "compute_mib": 32},
            ])
            # ram_keep=4096 MiB; avail=6000 MiB -> ram_budget=1904 MiB (fits ~5 ckpts of 152 MiB, not 32)
            env.set_meminfo(16 << 30, 6000 * MiB)
            res = run_cli(env, ["plan", "swa", "--cpu-only", "--ctx", "8192"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            cmd = _extract_command_line(res.stdout)
            m = re.search(r"--ctx-checkpoints\s+(\d+)", cmd)
            self.assertIsNotNone(m, msg=res.stdout)
            n_ckpt = int(m.group(1))
            self.assertGreater(n_ckpt, 0)
            self.assertLess(n_ckpt, 32)

    def test_t2_f21_extremely_tight_ram_refuses_even_min_checkpoints(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _disable_cgroup_cap(env)
            env.set_meminfo(8 << 30, 4200 * MiB)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            res = run_cli(env, ["plan", "m", "--cpu-only"])
            self.assertEqual(res.returncode, 2, msg=res.stderr + res.stdout)
            self.assertIn("REFUSED: Not enough RAM", res.stdout)

    def test_t2_f21_intermediate_context_ladder_96k_48k_24k(self) -> None:
        # CTX_SHARE = 0.25 of 8192 MiB = 2048 MiB -> max context ~ 1629 MiB before margin
        for target, ctx_mib_at_128k in ((98304, 2100), (49152, 4200), (24576, 8400)):
            with self.subTest(expected_ctx=target):
                with IsolatedEnv(profile="desktop-amd") as env:
                    env.set_vram_used("0000:03:00.0", 17163091968 - 10240 * MiB)
                    gguf = env.write_gguf("m.gguf", name="m", layers=4, ctx_train=131072, quant_type=1)
                    env.write_models(f'[models.m]\nfile = "{gguf}"\n')
                    env.set_fit_params_script([
                        {"device": "Host", "ctx": 4096, "model_mib": 100, "context_mib": ctx_mib_at_128k // 32, "compute_mib": 64},
                        {"device": "Host", "ctx": 131072, "model_mib": 100, "context_mib": ctx_mib_at_128k, "compute_mib": 64},
                    ])
                    res = run_cli(env, ["plan", "m", "--allow-gpu"])
                    self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
                    self.assertIn(f"context {target} words", res.stdout)

    def test_t2_f21_q8_0_kv_fallback_with_flash_attn_on(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 17163091968 - 6144 * MiB)
            gguf = env.write_gguf("m.gguf", name="m", layers=4, quant_type=1)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nflash-attn = "on"\n')
            env.set_fit_params_script([
                {"device": "Host", "contains": "--cache-type-k q8_0", "model_mib": 500, "context_mib": 1500, "compute_mib": 128},
                {"device": "Vulkan0", "contains": "--cache-type-k q8_0", "model_mib": 500, "context_mib": 1500, "compute_mib": 128},
                {"device": "Host", "model_mib": 500, "context_mib": 5000, "compute_mib": 128},
                {"device": "Vulkan0", "model_mib": 500, "context_mib": 5000, "compute_mib": 128},
            ])
            res = run_cli(env, ["plan", "m", "--allow-gpu", "--ctx", "32768"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            cmd = _extract_command_line(res.stdout)
            self.assertIn("--cache-type-k q8_0", cmd)

    def test_t2_f21_no_q8_0_kv_fallback_when_flash_attn_off(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 17163091968 - 6144 * MiB)
            gguf = env.write_gguf("m.gguf", name="m", layers=4, quant_type=1)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nflash-attn = "off"\n')
            env.set_fit_params_script([
                {"device": "Host", "model_mib": 500, "context_mib": 5000, "compute_mib": 128},
                {"device": "Vulkan0", "model_mib": 500, "context_mib": 5000, "compute_mib": 128},
            ])
            res = run_cli(env, ["plan", "m", "--allow-gpu"])
            cmd = _extract_command_line(res.stdout)
            self.assertNotIn("--cache-type-k q8_0", cmd)

    def test_t2_f21_n_cpu_ffn_used_when_dense_barely_misses_vram(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 17163091968 - 6144 * MiB)
            # 8 layers, each layer ~512 MiB dense -> 4096 MiB + 128 output + 256 overhead > 4096 budget by ~400 MiB
            gguf = env.write_gguf("dense.gguf", name="dense", layers=8, cols=8192, rows=8192, quant_type=1)
            env.write_models(f'[models.dense]\nfile = "{gguf}"\n')
            env.set_fit_params_script([
                {"device": "Host", "model_mib": 4352, "context_mib": 64, "compute_mib": 64},
                {"device": "Vulkan0", "model_mib": 3200, "context_mib": 64, "compute_mib": 64},
            ])
            res = run_cli(env, ["plan", "dense", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            cmd = _extract_command_line(res.stdout)
            self.assertRegex(cmd, r"(?:--n-cpu-ffn|-ncffn)\s+\d+")

    def test_t2_f21_n_cpu_ffn_in_models_toml_still_owned_refused(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            for key in ("n-cpu-ffn", "ncffn"):
                with self.subTest(key=key):
                    env.write_models(f'[models.m]\nfile = "{gguf}"\n{key} = 2\n')
                    res = run_cli(env, ["plan", "m"])
                    self.assertEqual(res.returncode, 1, msg=res.stderr + res.stdout)
                    self.assertIn("n-cpu-ffn, which lodger sets itself", res.stderr)

    def test_t2_f22_auto_moe_cache_when_n_cpu_moe_equals_layers(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            # vram_budget = 4096 - 2048 = 2048 MiB
            env.set_vram_used("0000:03:00.0", 17163091968 - 4096 * MiB)
            # 4 layers: dense 128 MiB/layer (512 total), experts 1024 MiB/layer -> n_cpu_moe=4, ~848 MiB leftover VRAM
            gguf = env.write_gguf("moe.gguf", arch="qwen3moe", name="moe", layers=4, cols=4096, rows=4096, experts=32, expert_used=2, quant_type=1)
            env.write_models(f'[models.moe]\nfile = "{gguf}"\n')
            env.set_fit_params_script([
                {"device": "Host", "model_mib": 600, "context_mib": 64, "compute_mib": 64},
                {"device": "Vulkan0", "model_mib": 600, "context_mib": 64, "compute_mib": 64},
            ])
            res = run_cli(env, ["plan", "moe", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            cmd = _extract_command_line(res.stdout)
            m = re.search(r"--moe-cache-mib\s+(\d+)", cmd)
            self.assertIsNotNone(m, msg=res.stdout)
            self.assertGreater(int(m.group(1)), 0)

    def test_t2_f22_auto_moe_cache_reevaluated_after_device_check_shrink(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            # vram_budget = 8192 - 2048 = 6144 MiB
            env.set_vram_used("0000:03:00.0", 17163091968 - 8192 * MiB)
            # 4 layers, experts=48 (1536 MiB/layer experts, 96 MiB/layer dense); initial auto_moe_cache=2048 puts n_cpu_moe=3
            gguf = env.write_gguf("moe.gguf", arch="qwen3moe", name="moe", layers=4, cols=4096, rows=4096, experts=48, expert_used=2, quant_type=1)
            env.write_models(f'[models.moe]\nfile = "{gguf}"\n')
            env.set_fit_params_script([
                {"device": "Host", "model_mib": 1500, "context_mib": 64, "compute_mib": 64},
                {"device": "Vulkan0", "contains": "-ncmoe 3", "model_mib": 5800, "context_mib": 256, "compute_mib": 256},
                {"device": "Vulkan0", "model_mib": 1000, "context_mib": 64, "compute_mib": 64},
            ])
            res = run_cli(env, ["plan", "moe", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            cmd = _extract_command_line(res.stdout)
            self.assertIn("Plan: graphics card: 4 of 4 layers", res.stdout)
            self.assertIn("context 131072 words", res.stdout)
            m = re.search(r"--moe-cache-mib\s+(\d+)", cmd)
            self.assertIsNotNone(m, msg=res.stdout)
            self.assertGreater(int(m.group(1)), 0)
            self.assertLess(int(m.group(1)), 2048)

    def test_t2_f22_moe_cache_mib_0_disables_auto_moe_cache(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 17163091968 - 6144 * MiB)
            gguf = env.write_gguf("moe.gguf", arch="qwen3moe", name="moe", layers=4, cols=4096, rows=4096, experts=16, expert_used=2, quant_type=1)
            env.write_models(f'[models.moe]\nfile = "{gguf}"\nmoe-cache-mib = 0\n')
            env.set_fit_params_script([
                {"device": "Host", "model_mib": 1000, "context_mib": 64, "compute_mib": 64},
                {"device": "Vulkan0", "model_mib": 1000, "context_mib": 64, "compute_mib": 64},
            ])
            res = run_cli(env, ["plan", "moe", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertNotIn("chosen by lodger", res.stdout)
            m = re.search(r"--moe-cache-mib\s+(\d+)", _extract_command_line(res.stdout))
            if m:
                self.assertEqual(int(m.group(1)), 0)

    def test_t2_f22_moe_cache_mib_below_min_refused(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            gguf = env.write_gguf("moe.gguf", arch="qwen3moe", name="moe", layers=4, cols=4096, rows=4096, experts=8, expert_used=2)
            env.write_models(f'[models.moe]\nfile = "{gguf}"\nmoe-cache-mib = 1\n')
            res = run_cli(env, ["plan", "moe", "--allow-gpu"])
            self.assertEqual(res.returncode, 2, msg=res.stderr + res.stdout)
            self.assertIn("REFUSED: its expert cache (moe-cache-mib 1) is too small", res.stdout)

    def test_t2_f22_moe_cache_mib_on_dense_model_refused(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            gguf = env.write_gguf("dense.gguf", arch="llama", name="dense", layers=4)
            env.write_models(f'[models.dense]\nfile = "{gguf}"\nmoe-cache-mib = 512\n')
            res = run_cli(env, ["plan", "dense", "--allow-gpu"])
            self.assertEqual(res.returncode, 2, msg=res.stderr + res.stdout)
            self.assertIn("REFUSED:", res.stdout)
            self.assertIn("isn't a mixture-of-experts model", res.stdout)

    def test_t2_f22_moe_cache_mib_with_cpu_only_refused(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("moe.gguf", arch="qwen3moe", name="moe", layers=4, experts=8, expert_used=2)
            env.write_models(f'[models.moe]\nfile = "{gguf}"\nmoe-cache-mib = 512\n')
            res = run_cli(env, ["plan", "moe", "--cpu-only"])
            self.assertEqual(res.returncode, 2, msg=res.stderr + res.stdout)
            self.assertIn("REFUSED:", res.stdout)
            self.assertIn("MoE cache requires a GPU backend", res.stdout)


# ==============================================================================
# Area A6 — Features #23 & #24: Newer Archs, Catalog, Probe Cache (16 tests)
# ==============================================================================


class Tier2ArchCatalogProbeCacheTests(unittest.TestCase):
    def test_t2_f23_broken_models_toml_plan_and_doctor(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.write_models("[models.bad\nfile = 123\n")
            plan_res = run_cli(env, ["plan", "bad"])
            self.assertEqual(plan_res.returncode, 1, msg=plan_res.stderr + plan_res.stdout)
            self.assertIn("can't be read", plan_res.stderr)
            doc_res = run_cli(env, ["doctor"])
            self.assertEqual(doc_res.returncode, 0, msg=doc_res.stderr + doc_res.stdout)
            self.assertIn("Models:   can't read", doc_res.stdout)
            self.assertIn("models.toml unreadable", doc_res.stdout)

    def test_t2_f23_models_toml_schema_missing_file_and_bad_folders(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.write_models("[models.x]\ntemp = 0.5\n")
            r1 = run_cli(env, ["plan", "x"])
            self.assertEqual(r1.returncode, 1, msg=r1.stderr + r1.stdout)
            self.assertIn("needs file =", r1.stderr)
            env.write_models("folders = 5\n")
            r2 = run_cli(env, ["plan", "x"])
            self.assertEqual(r2.returncode, 1, msg=r2.stderr + r2.stdout)
            self.assertIn("folders in models.toml must be a list of strings", r2.stderr)

    def test_t2_f23_opposing_bool_flags_defaults_vs_model(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[defaults]\nno-mmap = true\n[models.m]\nfile = "{gguf}"\nmmap = true\n')
            with ServeProcess(env) as srv:
                self.assertTrue(srv.status()["ready"])
                argv = env.llama_server_calls()[0]["argv"]
                self.assertIn("--mmap", argv)
                self.assertNotIn("--no-mmap", argv)

    def test_t2_f23_symlink_loop_and_realpath_dedup(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            sub = env.models / "sub"
            sub.mkdir(parents=True, exist_ok=True)
            env.write_gguf("sub/m.gguf", name="m", layers=4)
            (sub / "loop").symlink_to(env.models)
            (env.models / "alias").symlink_to(sub)
            env.write_models(f'folders = ["{env.models}"]\n')
            with ServeProcess(env, ["--idle", "10"]) as srv:
                code, _, body = http_json(srv.base_url, "/v1/models")
                self.assertEqual(code, 200)
                ids = [m["id"] for m in body["data"]]
                self.assertEqual(ids, ["m"])

    def test_t2_f23_lora_adapter_filtered_from_auto_discovery(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.write_gguf("base.gguf", name="base", layers=4)
            env.write_lora("my-lora.gguf")
            env.write_models(f'folders = ["{env.models}"]\n')
            with ServeProcess(env, ["--idle", "10"]) as srv:
                code, _, body = http_json(srv.base_url, "/v1/models")
                self.assertEqual(code, 200)
                ids = [m["id"] for m in body["data"]]
                self.assertEqual(ids, ["base"])

    def test_t2_f23_ignore_matches_basename_not_parent_dir(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.write_gguf("other/keep.gguf", name="keep", layers=4)
            env.write_gguf("drafts/real.gguf", name="real", layers=4)
            env.write_gguf("drafts/model-draft.gguf", name="model-draft", layers=4)
            env.write_models(f'folders = ["{env.models / "other"}", "{env.models / "drafts"}"]\nignore = ["*draft*"]\n')
            with ServeProcess(env, ["--idle", "10"]) as srv:
                code, _, body = http_json(srv.base_url, "/v1/models")
                self.assertEqual(code, 200)
                ids = [m["id"] for m in body["data"]]
                self.assertEqual(ids, ["keep", "real"])

    def test_t2_f23_spec_draft_sampling_and_kv_types_allowed(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            nextn = env.write_gguf("nextn.gguf", arch="deepseek2", name="nextn", layers=6, nextn_predict_layers=1)
            env.write_models(
                "\n".join([
                    "[models.nextn]",
                    f'file = "{nextn}"',
                    'spec-type = "draft-mtp"',
                    "spec-draft-backend-sampling = true",
                    'spec-draft-type-k = "q8_0"',
                    'spec-draft-type-v = "q8_0"',
                ])
                + "\n"
            )
            res = run_cli(env, ["plan", "nextn", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            cmd = _extract_command_line(res.stdout)
            self.assertIn("--spec-draft-type-k q8_0", cmd)
            self.assertIn("--spec-draft-type-v q8_0", cmd)

    def test_t2_f23_inkling2_loop_logical_ngl_partial_offload(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            looped = env.write_gguf("loop.gguf", arch="inkling2_loop", name="loop", layers=6, loop_start=1, loop_end=4, loop_count=3)
            env.write_models(f'[models.m]\nfile = "{looped}"\n')
            res = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            cmd = _extract_command_line(res.stdout)
            self.assertIn("-ngl 13", cmd)

    def test_t2_f23_gemma4_shared_asym_kv_and_per_layer_token_embd_cpu(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            # vram_budget = 4096 - 2048 = 2048 MiB
            env.set_vram_used("0000:03:00.0", 17163091968 - 4096 * MiB)
            # per_layer_token_embd is [8192, 8192] F16 = 128 MiB -> or larger [16384, 32768] F16 = 1 GiB
            # while layers + output fit easily on GPU (~512 MiB); if per_layer_token_embd were counted in VRAM (other)
            # instead of CPU RAM, 1.5 GiB + 256 overhead + margin would fail or spill layers!
            g4 = env.write_gguf(
                "gemma4.gguf",
                arch="gemma4",
                name="gemma4",
                layers=8,
                cols=2048,
                rows=2048,
                swa_window=1024,
                swa_pattern=4,
                shared_kv_layers=2,
                key_length=256,
                key_length_swa=128,
                value_length=256,
                value_length_swa=128,
                per_layer_token_embd=False,
                quant_type=1,
                extra_tensors=[("per_layer_token_embd.weight", [32768, 32768], 1)],
            )
            env.write_models(f'[models.gemma4]\nfile = "{g4}"\n')
            env.set_fit_params_script([
                {"device": "Host", "model_mib": 2300, "context_mib": 64, "compute_mib": 64},
                {"device": "Vulkan0", "model_mib": 300, "context_mib": 64, "compute_mib": 64},
            ])
            res = run_cli(env, ["plan", "gemma4", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Everything fits on the graphics card", res.stdout)

    def test_t2_f23_nextn_mtp_tensor_verification(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            # extra_kv sets nextn_predict_layers=1, while nextn_predict_layers=0 emits NO blk.N.nextn.* tensors
            fake_mtp = env.write_gguf(
                "fake_mtp.gguf",
                arch="deepseek2",
                name="fake-mtp",
                layers=6,
                nextn_predict_layers=0,
                extra_kv={"deepseek2.nextn_predict_layers": 1},
            )
            env.write_models(f'[models.fake_mtp]\nfile = "{fake_mtp}"\nspec-type = "draft-mtp"\n')
            res = run_cli(env, ["plan", "fake_mtp"])
            self.assertEqual(res.returncode, 2, msg=res.stderr + res.stdout)
            self.assertIn("REFUSED:", res.stdout)
            self.assertIn("has no MTP layers", res.stdout)

    def test_t2_f23_serve_uses_no_ui_instead_of_no_webui(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            with ServeProcess(env) as srv:
                self.assertTrue(srv.status()["ready"])
                argv = env.llama_server_calls()[0]["argv"]
                self.assertIn("--no-ui", argv)
                self.assertNotIn("--no-webui", argv)

    def test_t2_f24_probe_cache_key_separates_pci_and_backend_env(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.write_config({"gpu": "0000:03:00.0"})
            r1 = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(r1.returncode, 0, msg=r1.stderr + r1.stdout)
            calls_1 = len([c for c in env.fit_params_calls() if c.get("device") == "Vulkan0"])
            self.assertGreaterEqual(calls_1, 1)

            # Switch to second GPU (0000:11:00.0) and verify cache misses for Vulkan0 probe
            env.write_config({"gpu": "0000:11:00.0"})
            r2 = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(r2.returncode, 0, msg=r2.stderr + r2.stdout)
            calls_2 = len([c for c in env.fit_params_calls() if c.get("device") == "Vulkan0"])
            self.assertGreater(calls_2, calls_1)

    def test_t2_f24_probe_cache_ttl_and_pruning(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            cdir = env.runs_dir() / "probe-cache"
            cdir.mkdir(parents=True, exist_ok=True)
            stale = cdir / "0000000000000000.json"
            stale.write_text('{"model": 1, "context": 1, "compute": 1}', encoding="utf-8")
            old_ts = time.time() - (60 * 86400)
            os.utime(stale, (old_ts, old_ts))
            res = run_cli(env, ["plan", "m"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertFalse(stale.exists())

    def test_t2_f24_build_libs_includes_lib64_invalidation(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.install_llama_build(backends=("vulkan",), use_lib64=True)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            r1 = run_cli(env, ["plan", "m"])
            self.assertEqual(r1.returncode, 0, msg=r1.stderr + r1.stdout)
            before = len(env.fit_params_calls())
            vk_lib = env.llama_lib / "libggml-vulkan.so"
            vk_lib.write_text("modified-lib64-so", encoding="utf-8")
            r2 = run_cli(env, ["plan", "m"])
            self.assertEqual(r2.returncode, 0, msg=r2.stderr + r2.stdout)
            after = len(env.fit_params_calls())
            self.assertGreater(after, before)

    def test_t2_f24_corrupted_probe_cache_json_reprobes(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            r1 = run_cli(env, ["plan", "m"])
            self.assertEqual(r1.returncode, 0, msg=r1.stderr + r1.stdout)
            before = len(env.fit_params_calls())
            cdir = env.runs_dir() / "probe-cache"
            jsons = sorted(cdir.glob("*.json"))
            self.assertTrue(jsons)
            for idx, p in enumerate(jsons):
                p.write_text("{bad" if idx % 2 == 0 else json.dumps({"model": -1, "context": 0, "compute": 0}), encoding="utf-8")
            r2 = run_cli(env, ["plan", "m"])
            self.assertEqual(r2.returncode, 0, msg=r2.stderr + r2.stdout)
            self.assertGreater(len(env.fit_params_calls()), before)

    def test_t2_f24_picker_partial_failure_still_renders_table(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _seed_picker_header(env, _GRANITE_PICK_NAME, _GRANITE_PICK_SHA12, _GRANITE_PICK_SIZE)
            _seed_picker_header(env, _QWEN4B_PICK_NAME, _QWEN4B_PICK_SHA12, _QWEN4B_PICK_SIZE)
            env.write_models("[defaults]\nctx = 4096\n")
            env.set_fit_params_script([
                {"contains": _QWEN4B_PICK_NAME, "returncode": 1, "stderr": "unsupported arch"},
                {"device": "Host", "model_mib": 512, "context_mib": 64, "compute_mib": 64},
                {"device": "Vulkan0", "model_mib": 512, "context_mib": 64, "compute_mib": 64},
            ])
            res = run_cli(env, ["models"], extra_env=_OFFLINE_HF_ENV)
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn(_GRANITE_PICK_NAME, res.stdout)
            self.assertIn("yes:", res.stdout)
            self.assertIn(_QWEN4B_PICK_NAME, res.stdout)
            self.assertIn("(rough guess)", res.stdout)


# ==============================================================================
# Area A7 — Feature #6: reserve.py Boundary Cases (6 tests)
# ==============================================================================


class Tier2ReserveBoundaryTests(unittest.TestCase):
    def test_t2_f06_deleted_desktop_json_resets_doctor_and_plan(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            notes = {i: [1 * GiB, 1 * GiB] for i in range(120)}
            notes[25] = [1 * GiB, 4 * GiB]
            notes[55] = [1 * GiB, 4 * GiB]
            notes[85] = [1 * GiB, 4 * GiB]
            path = _write_desktop_notes(env, "0000:03:00.0", notes)
            d1 = run_cli(env, ["doctor"])
            self.assertEqual(d1.returncode, 0, msg=d1.stderr + d1.stdout)
            self.assertIn("left free for your desktop: 3.2 GiB", d1.stdout)
            path.unlink()
            d2 = run_cli(env, ["doctor"])
            self.assertEqual(d2.returncode, 0, msg=d2.stderr + d2.stdout)
            self.assertIn("left free for your desktop: 2.0 GiB", d2.stdout)

    def test_t2_f06_nan_infinity_damaged_desktop_json_ignored(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            path = env.runs_dir() / "desktop-0000:03:00.0.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            for payload in (
                '{"1": [0, Infinity], "2": [0, 1000]}',
                "{not json",
                json.dumps({"1": [-1, 5]}),
            ):
                with self.subTest(payload=payload):
                    path.write_text(payload, encoding="utf-8")
                    res = run_cli(env, ["doctor"])
                    self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
                    self.assertIn("left free for your desktop: 2.0 GiB", res.stdout)

    def test_t2_f06_transient_single_window_spike_does_not_hijack_reserve(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            notes = {i: [1 * GiB, 1 * GiB] for i in range(120)}
            notes[25] = [1 * GiB, 9 * GiB]
            notes[26] = [1 * GiB, 9 * GiB]
            _write_desktop_notes(env, "0000:03:00.0", notes)
            d = run_cli(env, ["doctor"])
            p = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            self.assertIn("left free for your desktop: 2.0 GiB", d.stdout)
            self.assertNotIn("the learned desktop reserve looks too high", d.stdout)
            self.assertEqual(p.returncode, 0, msg=p.stderr + p.stdout)
            self.assertIn("Kept back: 2.0 GiB", p.stdout)

    def test_t2_f06_two_disjoint_window_spikes_raise_and_cap_reserve(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            notes = {i: [1 * GiB, 1 * GiB] for i in range(120)}
            notes[25] = [1 * GiB, 12 * GiB]
            notes[55] = [1 * GiB, 12 * GiB]
            _write_desktop_notes(env, "0000:03:00.0", notes)
            d = run_cli(env, ["doctor"])
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            self.assertIn("left free for your desktop: 4.0 GiB", d.stdout)
            self.assertIn("the learned desktop reserve looks too high", d.stdout)

    def test_t2_f06_zero_or_missing_total_vram_safe_floor_and_cap(self) -> None:
        with IsolatedEnv(profile="laptop-apu") as env:
            pci = env._sys_dev("0000:c4:00.0")
            (pci / "mem_info_vram_total").write_text("0\n", encoding="utf-8")
            (pci / "mem_info_gtt_total").write_text("0\n", encoding="utf-8")
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            d = run_cli(env, ["doctor"])
            p = run_cli(env, ["plan", "m"])
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            self.assertEqual(p.returncode, 0, msg=p.stderr + p.stdout)
            self.assertIn("Plan: processor only;", p.stdout)

        with IsolatedEnv(profile="desktop-arc") as env:
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            d = run_cli(env, ["doctor"])
            p = run_cli(env, ["plan", "m"])
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            self.assertEqual(p.returncode, 0, msg=p.stderr + p.stdout)
            self.assertIn("Kept back: 1.0 GiB", p.stdout)
            self.assertIn("Plan: processor only;", p.stdout)

    def test_t2_f06_desktop_reserve_mib_zero_and_negative_config(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            env.write_config({"desktop_reserve_mib": 0})
            p0 = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(p0.returncode, 0, msg=p0.stderr + p0.stdout)
            self.assertIn("Kept back: 2.0 GiB", p0.stdout)

            env.write_config({"desktop_reserve_mib": -1})
            pneg = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(pneg.returncode, 1, msg=pneg.stderr + pneg.stdout)
            self.assertIn("desktop_reserve_mib can't be negative", pneg.stderr)


# ==============================================================================
# Area A13/A14 — Feature #20: config.toml & Vulkan ICD / Static Builds (6 tests)
# ==============================================================================


class Tier2ConfigAndEngineTests(unittest.TestCase):
    def test_t2_f20_config_desktop_reserve_mib_gt_max_mib_rejected(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            env.write_config({"desktop_reserve_mib": 4096, "desktop_reserve_max_mib": 2048})
            p = run_cli(env, ["plan", "m"])
            d = run_cli(env, ["doctor"])
            self.assertEqual(p.returncode, 1, msg=p.stderr + p.stdout)
            self.assertIn("desktop_reserve", p.stderr)
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            self.assertIn("problem:", d.stdout)
            self.assertIn("desktop_reserve", d.stdout)

    def test_t2_f20_config_gpu_short_pci_and_case_normalized(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            env.write_config({"gpu": " 03:00.0 "})
            d = run_cli(env, ["doctor"])
            p = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            self.assertIn('setting: gpu = "0000:03:00.0"', d.stdout)
            self.assertEqual(p.returncode, 0, msg=p.stderr + p.stdout)
            self.assertIn("Plan: graphics card:", p.stdout)

    def test_t2_f20_config_serve_defaults_applied_and_cli_overridden(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            from tests.e2e.harness import allocate_port

            port = allocate_port()
            env.write_config({"serve": {"port": port, "idle": 5, "allow_gpu": True, "threads": 2}})
            proc = subprocess.Popen(
                [sys.executable, str(Path(env.env["PYTHONPATH"].split(":")[-1]) / "bin" / "lodger"), "serve"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env.env,
                start_new_session=True,
            )
            try:
                base_url = f"http://127.0.0.1:{port}"
                deadline = time.monotonic() + 8.0
                st: Any = None
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        break
                    try:
                        code, _, data = http_json(base_url, "/lodger/status", timeout=1.5)
                        if code == 200 and isinstance(data, dict):
                            st = data
                            break
                    except OSError:
                        pass
                    time.sleep(0.15)
                self.assertIsInstance(st, dict, msg="serve did not listen on config.toml [serve].port")
                self.assertEqual(st.get("where"), "asleep")
                code, _, _ = http_json(
                    base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                st_warm = http_json(base_url, "/lodger/status")[2]
                self.assertEqual(st_warm.get("where"), "card")
                self.assertIsNotNone(st_warm.get("idle_in_s"))
                self.assertEqual(env.llama_server_calls()[-1]["parsed"].get("-t"), "2")
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
                if proc.stdout is not None:
                    proc.stdout.close()

            # CLI flags must override [serve] defaults (different port, --idle 0, --threads 4)
            port2 = allocate_port()
            with ServeProcess(env, ["--port", str(port2), "--idle", "0", "--threads", "4"], port=port2) as srv2:
                code2, _, _ = http_json(
                    srv2.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code2, 200)
                self.assertEqual(env.llama_server_calls()[-1]["parsed"].get("-t"), "4")
                self.assertIsNone(srv2.status().get("idle_in_s"))

    def test_t2_f20_broken_config_toml_plan_fails_doctor_reports(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            env.write_config("gpu = 3\nwake_gpuu = true\n")
            p = run_cli(env, ["plan", "m"])
            d = run_cli(env, ["doctor"])
            self.assertEqual(p.returncode, 1, msg=p.stderr + p.stdout)
            self.assertIn("gpu must be text", p.stderr)
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            self.assertIn("problem:", d.stdout)
            self.assertIn("warning:", d.stdout)

    def test_t2_f20_vulkan_icd_radv_vs_amdvlk_disambiguation(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            env.set_vulkan_icd(
                icds={
                    "radeon_icd.x86_64.json": {"ICD": {"library_path": "libvulkan_radeon.so"}},
                    "amd_icd64.json": {"ICD": {"library_path": "amdvlk64.so"}},
                }
            )
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            res = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            vk_calls = [c for c in env.fit_params_calls() if c.get("device") == "Vulkan0"]
            self.assertTrue(vk_calls)
            vk_env = vk_calls[0]["env"]
            selected = vk_env.get("VK_DRIVER_FILES") or vk_env.get("VK_ICD_FILENAMES") or ""
            self.assertIn("radeon_icd", selected)
            self.assertNotIn("amd_icd64", selected)

    def test_t2_f20_static_build_detection_no_shared_libs(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.install_llama_build(static_build=True)
            env.set_vram_used("0000:03:00.0", 1 << 30)
            # Minimal valid ELF64 header (e_phnum=0, e_shnum=0) + static ggml_vulkan marker on llama-server
            elf64_hdr = (
                b"\x7fELF"
                + bytes([2, 1, 1, 0])
                + b"\x00" * 8
                + struct.pack("<HHIQQQIHHHHHH", 2, 62, 1, 0, 0, 0, 0, 64, 56, 0, 64, 0, 0)
            )
            srv_bin = env.llama_bin / "llama-server"
            srv_bin.write_bytes(elf64_hdr + b"\x00ggml_vulkan\x00")
            os.chmod(srv_bin, 0o755)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            d = run_cli(env, ["doctor"])
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            self.assertIn("graphics backends: vulkan", d.stdout)
            self.assertNotIn("this llama.cpp build has no graphics backend", d.stdout)


# ==============================================================================
# Area A14 — Feature #15: NVIDIA Backend Hardening (7 tests)
# ==============================================================================


class Tier2NvidiaHardeningTests(unittest.TestCase):
    def test_t2_f15_nvml_init_error_degrades_gracefully(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging")
            env.set_nvml_state(init_error=1)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            d = run_cli(env, ["doctor"])
            p = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            self.assertIn("NVML isn't available", d.stdout)
            self.assertEqual(p.returncode, 0, msg=p.stderr + p.stdout)
            self.assertIn("Plan: processor only;", p.stdout)

    def test_t2_f15_nvml_procs_error_non_fatal_in_serve(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging")
            env.set_nvml_state(procs_error=3)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios([{"responses": [{"text": "nv-ok"}]}])
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                code, _, resp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(resp["choices"][0]["message"]["content"], "nv-ok")

    def test_t2_f15_nvml_util_error_preserves_procs_vram_eviction(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging")
            env.set_nvml_state(pci="0000:01:00.0", total=8 << 30, used=2 << 30, procs={}, util_error=3)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                st0 = srv.status()
                self.assertEqual(st0["where"], "card")
                env.set_nvml_state(pci="0000:01:00.0", total=8 << 30, used=3 << 30, procs={900: 1 << 30}, util_error=3)
                deadline = time.monotonic() + 10.0
                where = st0["where"]
                while time.monotonic() < deadline:
                    where = srv.status().get("where")
                    if where == "processor":
                        break
                    time.sleep(0.25)
                self.assertEqual(where, "processor")

    def test_t2_f15_nvml_temp_error_does_not_trip_thermal(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging")
            env.set_nvml_state(pci="0000:01:00.0", temp_error=3)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            d = run_cli(env, ["doctor"])
            p = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            self.assertNotIn("critical temperature", d.stdout)
            self.assertEqual(p.returncode, 0, msg=p.stderr + p.stdout)
            self.assertIn("Plan: graphics card:", p.stdout)

    def test_t2_f15_nvml_xid_event_and_gpu_lost_block_gpu(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging")
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')

            env.set_nvml_state(pci="0000:01:00.0", xid_error=79)
            d1 = run_cli(env, ["doctor"])
            p1 = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(d1.returncode, 0, msg=d1.stderr + d1.stdout)
            self.assertIn("reset or hung", d1.stdout)
            self.assertEqual(p1.returncode, 0, msg=p1.stderr + p1.stdout)
            self.assertIn("Plan: processor only;", p1.stdout)

            env.write_config({"gpu": "0000:01:00.0"})
            env.set_nvml_state(pci="0000:01:00.0", memory_error=15)
            d2 = run_cli(env, ["doctor"])
            p2 = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(d2.returncode, 0, msg=d2.stderr + d2.stdout)
            self.assertIn("reset or hung", d2.stdout)
            self.assertEqual(p2.returncode, 0, msg=p2.stderr + p2.stdout)
            self.assertIn("Plan: processor only;", p2.stdout)

    def test_t2_f15_nvml_dual_context_pid_and_hidepid(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging")
            # PID 900 has no /proc/900 (simulating hidepid) and appears in both compute and graphics contexts with 3 GiB
            env.set_nvml_state(
                pci="0000:01:00.0",
                total=8 << 30,
                used=3 << 30,
                compute_procs={"900": 3 << 30},
                graphics_procs={"900": 3 << 30},
                samples=[(900, int(time.time() * 1e6), 80)],
            )
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            m_res = run_cli(env, ["measure", "--seconds", "0.2", "--interval", "0.1", "--quiet"])
            self.assertEqual(m_res.returncode, 0, msg=m_res.stderr + m_res.stdout)
            self.assertIn("Apps' own VRAM adds up to at most 3072 MiB", m_res.stdout)

            # In ServeProcess, hidden PID 900 busy on card triggers eviction to processor
            env.set_nvml_state(pci="0000:01:00.0", total=8 << 30, used=1 << 30, procs={}, samples=[])
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual(srv.status()["where"], "card")
                env.set_nvml_state(
                    pci="0000:01:00.0",
                    total=8 << 30,
                    used=4 << 30,
                    compute_procs={"900": 3 << 30},
                    graphics_procs={"900": 3 << 30},
                    samples=[(900, int(time.time() * 1e6), 85)],
                )
                deadline = time.monotonic() + 10.0
                where = "graphics card"
                while time.monotonic() < deadline:
                    where = srv.status().get("where")
                    if where == "processor":
                        break
                    time.sleep(0.25)
                self.assertEqual(where, "processor")

    def test_t2_f15_sleeping_nvidia_not_woken_and_cuda13_old_driver(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            # Sleeping card (suspended) with missing NVML: CPU-only queries must never load NVML
            env.set_nvml_state(missing=True)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            d = run_cli(env, ["doctor"])
            p = run_cli(env, ["plan", "m", "--cpu-only"])
            r = run_cli(env, ["run", "m", "--cpu-only", "--prompt", "hi"])
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            self.assertIn("not read (the card is asleep", d.stdout)
            self.assertEqual(p.returncode, 0, msg=p.stderr + p.stdout)
            self.assertEqual(r.returncode, 0, msg=r.stderr + r.stdout)
            with ServeProcess(env) as srv:
                self.assertEqual(srv.status()["where"], "processor")

            # Awake + CUDA 13 build vs driver 570.153.02 (< 580)
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging")
            env.set_nvml_state(pci="0000:01:00.0", total=8 << 30, used=1 << 30)
            env.install_llama_build(backends=("cuda",), cuda_major=13)
            d2 = run_cli(env, ["doctor"])
            p2 = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(d2.returncode, 0, msg=d2.stderr + d2.stdout)
            self.assertIn("TOO OLD for this build", d2.stdout)
            self.assertEqual(p2.returncode, 0, msg=p2.stderr + p2.stdout)
            self.assertIn("needs NVIDIA's driver 580 or newer", p2.stdout)
            self.assertIn("Plan: processor only;", p2.stdout)


# ==============================================================================
# Area A14 — Features #16, #17, #18, #11: AMD APU, Intel Arc, Power (19 tests)
# ==============================================================================


class Tier2AmdIntelPowerTests(unittest.TestCase):
    def test_t2_f16_amd_apu_zero_vram_and_large_uma_carveout(self) -> None:
        with IsolatedEnv(profile="laptop-apu") as env:
            pci = env._sys_dev("0000:c4:00.0")
            (pci / "mem_info_vram_total").write_text("0\n", encoding="utf-8")
            (pci / "mem_info_vram_used").write_text("0\n", encoding="utf-8")
            d0 = run_cli(env, ["doctor"])
            self.assertEqual(d0.returncode, 0, msg=d0.stderr + d0.stdout)
            self.assertIn("built-in (shares RAM)", d0.stdout)
            self.assertIn("can borrow", d0.stdout)

            (pci / "mem_info_vram_total").write_text(f"{8 << 30}\n", encoding="utf-8")
            (pci / "mem_info_vram_used").write_text(f"{1 << 30}\n", encoding="utf-8")
            (pci / "mem_info_gtt_total").write_text(f"{16 << 30}\n", encoding="utf-8")
            (pci / "mem_info_gtt_used").write_text(f"{1 << 30}\n", encoding="utf-8")
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            d1 = run_cli(env, ["doctor"])
            p1 = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(d1.returncode, 0, msg=d1.stderr + d1.stdout)
            self.assertIn("can borrow 22.0 GiB", d1.stdout)
            self.assertEqual(p1.returncode, 0, msg=p1.stderr + p1.stdout)
            self.assertIn("Free right now:", p1.stdout)

    def test_t2_f16_f11_amd_apu_model_gtt_calibration(self) -> None:
        with IsolatedEnv(profile="laptop-apu") as env:
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {
                    "fdinfo": {
                        "dri_node": "/dev/dri/renderD128",
                        "kv": {
                            "drm-driver": "amdgpu",
                            "drm-pdev": "0000:c4:00.0",
                            "drm-client-id": "1",
                            "drm-memory-vram": "262144 KiB",
                            "drm-memory-gtt": "524288 KiB",
                        },
                    }
                }
            ])
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual(srv.status()["where"], "card")
                time.sleep(10.5)
                code, _, _ = http_json(srv.base_url, "/lodger/unload", method="POST", body={})
                if code == 404:
                    srv.sigterm()
                else:
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline and not env.read_calibration():
                        time.sleep(0.15)
            rows = env.read_calibration()
            self.assertTrue(rows)
            self.assertGreaterEqual(rows[-1]["gpu_real"] or 0, 768 * MiB)

    def test_t2_f16_amd_kfd_index_mismatch_and_missing_node(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("rocm",)) as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')

            # Add malformed node 99 and simd_count=0 GPU-like node 0; node 1 (0000:03:00.0) must remain index 0
            nodes = env.sysroot / "sys" / "class" / "kfd" / "kfd" / "topology" / "nodes"
            (nodes / "0" / "gpu_id").write_text("999\n", encoding="utf-8")
            n99 = nodes / "99"
            n99.mkdir(parents=True, exist_ok=True)
            (n99 / "gpu_id").write_text("888\n", encoding="utf-8")
            (n99 / "properties").write_text("simd_count 64\n", encoding="utf-8")

            p1 = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(p1.returncode, 0, msg=p1.stderr + p1.stdout)
            rocm_calls = [c for c in env.fit_params_calls() if c.get("device") == "ROCm0"]
            self.assertTrue(rocm_calls)
            self.assertEqual(rocm_calls[0]["env"].get("HIP_VISIBLE_DEVICES"), "0")

            # Remove node 1 -> ROCm doesn't list 0000:03:00.0
            shutil.rmtree(nodes / "1")
            p2 = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(p2.returncode, 0, msg=p2.stderr + p2.stdout)
            self.assertIn("ROCm doesn't list this card (no matching KFD node)", p2.stdout)

    def test_t2_f17_intel_arc_vfio_direct_and_pcie_bridge(self) -> None:
        with IsolatedEnv(profile="desktop-arc") as env:
            drv_link = env._sys_dev("0000:03:00.0") / "driver"
            drv_link.unlink()
            drv_link.symlink_to("../../../../bus/pci/drivers/vfio-pci")
            d1 = run_cli(env, ["doctor"])
            self.assertEqual(d1.returncode, 0, msg=d1.stderr + d1.stdout)
            self.assertIn("Graphics:\n  none found", d1.stdout)

        with IsolatedEnv(profile="desktop-arc") as env:
            pci_bus = env.sysroot / "sys" / "bus" / "pci" / "devices" / "0000:03:00.0"
            bridge = env.sysroot / "sys" / "devices" / "pci0000:00" / "0000:00:01.0"
            real_dev = bridge / "0000:03:00.0"
            bridge.mkdir(parents=True, exist_ok=True)
            (bridge / "driver").symlink_to("../../../bus/pci/drivers/vfio-pci")
            shutil.move(str(pci_bus), str(real_dev))
            (real_dev / "driver").unlink()
            (real_dev / "driver").symlink_to("../../../../bus/pci/drivers/xe")
            pci_bus.symlink_to("../../../devices/pci0000:00/0000:00:01.0/0000:03:00.0")
            d2 = run_cli(env, ["doctor"])
            self.assertEqual(d2.returncode, 0, msg=d2.stderr + d2.stdout)
            self.assertIn("Graphics:\n  none found", d2.stdout)

    def test_t2_f17_intel_arc_xe_idle_residency_and_sleep_guard(self) -> None:
        with IsolatedEnv(profile="desktop-arc") as env:
            gtidle = env._sys_dev("0000:03:00.0") / "tile0" / "gt0" / "gtidle"
            gtidle.mkdir(parents=True, exist_ok=True)
            (gtidle / "idle_residency_ms").write_text("1000\n", encoding="utf-8")
            env.set_power_state("0000:03:00.0", "suspended")
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            d = run_cli(env, ["doctor"])
            p = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            self.assertIn("driver xe", d.stdout)
            self.assertIn("not read (the card is asleep", d.stdout)
            self.assertEqual(p.returncode, 0, msg=p.stderr + p.stdout)
            self.assertIn("Plan: processor only;", p.stdout)

    def test_t2_f17_intel_igpu_00_02_0_budgets_from_ram(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia") as env:
            shutil.rmtree(env._sys_dev("0000:01:00.0"))
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            d = run_cli(env, ["doctor"])
            p = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            self.assertIn("0000:00:02.0", d.stdout)
            self.assertIn("built-in (shares RAM)", d.stdout)
            self.assertIn("can borrow", d.stdout)
            self.assertEqual(p.returncode, 0, msg=p.stderr + p.stdout)
            self.assertIn("shared by the processor and its built-in graphics", p.stdout)

    def test_t2_f18_power_discharging_battery_beats_usbc_online(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Discharging", ac_name="ACAD", bat_name="BAT0")
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            d = run_cli(env, ["doctor"])
            p = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            self.assertIn("Power:    on battery (BAT0 discharging; AC online)", d.stdout)
            self.assertIn("on battery: lodger keeps work off the card", d.stdout)
            self.assertEqual(p.returncode, 0, msg=p.stderr + p.stdout)
            self.assertIn("the PC is on battery", p.stdout)
            self.assertIn("Plan: processor only;", p.stdout)

    def test_t2_f18_power_device_scope_battery_ignored(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging")
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            d = run_cli(env, ["doctor"])
            p = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            self.assertIn("Power:    plugged in", d.stdout)
            self.assertEqual(p.returncode, 0, msg=p.stderr + p.stdout)
            self.assertIn("Plan: graphics card:", p.stdout)

    def test_t2_f18_f11_apu_gpu_on_battery_parity(self) -> None:
        with IsolatedEnv(profile="laptop-apu") as env:
            env.set_power_source(0, "Discharging")
            env.write_config({"gpu_on_battery": False})
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            d = run_cli(env, ["doctor"])
            p = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            self.assertIn("on battery: built-in graphics stay usable on battery", d.stdout)
            self.assertEqual(p.returncode, 0, msg=p.stderr + p.stdout)
            self.assertIn("Plan: graphics card: 4 of 4 layers", p.stdout)
            self.assertNotIn("the PC is on battery", p.stdout)

    def test_t2_f11_cpu_only_run_does_not_wake_or_poll_suspended_nvidia(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.set_power_state("0000:01:00.0", "suspended")
            env.set_nvml_state(init_error=1)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_cli_script({"sleep_s": 0.7, "stdout": "\n> cpu ok\n\n[ 20.0 t/s ]\n"})
            res = run_cli(env, ["run", "m", "--cpu-only", "--prompt", "hi"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("cpu ok", res.stdout)
            self.assertNotIn("STOPPED", res.stderr + res.stdout)
            rows = env.read_calibration()
            self.assertTrue(rows)
            self.assertEqual(rows[-1]["ngl"], 0)
            self.assertIsNone(rows[-1]["gpu_real"])

    def test_t2_f11_apu_short_run_skips_bogus_calibration_on_crash(self) -> None:
        with IsolatedEnv(profile="laptop-apu") as env:
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_cli_script({"returncode": 1, "stderr": "apu startup abort", "stdout": ""})
            res = run_cli(env, ["run", "m", "--allow-gpu", "--prompt", "hi"])
            self.assertEqual(res.returncode, 1, msg=res.stderr + res.stdout)
            rows = env.read_calibration()
            self.assertTrue(rows)
            self.assertEqual(rows[-1]["exit"], 1)
            self.assertEqual(rows[-1]["pci"], "0000:c4:00.0")
            self.assertIsNone(rows[-1]["gpu_real"])

    def test_t2_f11_apu_run_stays_on_card_when_on_battery(self) -> None:
        with IsolatedEnv(profile="laptop-apu") as env:
            env.set_power_source(0, "Discharging")
            env.write_config({"gpu_on_battery": False})
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            # Sleep > 1.0 s so Watchdog.check_card(now) executes while discharging
            env.set_llama_cli_script({"sleep_s": 1.2, "stdout": "\n> apu battery ok\n\n[ 30.0 t/s ]\n"})
            res = run_cli(env, ["run", "m", "--allow-gpu", "--prompt", "hi"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("apu battery ok", res.stdout)
            self.assertNotIn("STOPPED", res.stderr + res.stdout)
            cli_calls = env.llama_cli_calls()
            self.assertTrue(cli_calls)
            self.assertIn("Vulkan0", cli_calls[-1]["argv"])
            rows = env.read_calibration()
            self.assertTrue(rows)
            self.assertGreater(rows[-1]["ngl"], 0)
            self.assertEqual(rows[-1]["pci"], "0000:c4:00.0")

    def test_t2_f16_apu_corrupt_or_missing_gtt_sysfs_falls_back_safely(self) -> None:
        for mode in ("corrupt_gtt_total", "missing_gtt_used"):
            with self.subTest(mode=mode):
                with IsolatedEnv(profile="laptop-apu") as env:
                    pci = env._sys_dev("0000:c4:00.0")
                    if mode == "corrupt_gtt_total":
                        (pci / "mem_info_gtt_total").write_text("bad\n", encoding="utf-8")
                    else:
                        (pci / "mem_info_gtt_used").unlink()
                    gguf = env.write_gguf("m.gguf", name="m", layers=4)
                    env.write_models(f'[models.m]\nfile = "{gguf}"\n')
                    d = run_cli(env, ["doctor"])
                    p = run_cli(env, ["plan", "m", "--allow-gpu"])
                    self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
                    self.assertIn("memory: unknown", d.stdout)
                    self.assertIn("mem_info_*", d.stdout)
                    self.assertEqual(p.returncode, 0, msg=p.stderr + p.stdout)
                    self.assertIn("Plan: processor only;", p.stdout)

    def test_t2_f16_apu_gtt_used_exceeds_gtt_total_clamped_zero_free(self) -> None:
        with IsolatedEnv(profile="laptop-apu") as env:
            pci = env._sys_dev("0000:c4:00.0")
            # Sub-1GiB carveout (< CARVEOUT_MIN) + gtt_used > gtt_total -> free clamped to 0.0 GiB
            (pci / "mem_info_vram_total").write_text(f"{512 * MiB}\n", encoding="utf-8")
            (pci / "mem_info_vram_used").write_text(f"{128 * MiB}\n", encoding="utf-8")
            (pci / "mem_info_gtt_total").write_text(f"{4 * GiB}\n", encoding="utf-8")
            (pci / "mem_info_gtt_used").write_text(f"{5 * GiB}\n", encoding="utf-8")
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            d0 = run_cli(env, ["doctor"])
            p0 = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(d0.returncode, 0, msg=d0.stderr + d0.stdout)
            self.assertIn("can borrow 0.0 GiB of RAM now", d0.stdout)
            self.assertEqual(p0.returncode, 0, msg=p0.stderr + p0.stdout)
            self.assertIn("Plan: processor only;", p0.stdout)

            # Exactly 1 GiB carveout (>= CARVEOUT_MIN) contributes free carveout even when GTT is saturated
            (pci / "mem_info_vram_total").write_text(f"{1024 * MiB}\n", encoding="utf-8")
            (pci / "mem_info_vram_used").write_text(f"{256 * MiB}\n", encoding="utf-8")
            d1 = run_cli(env, ["doctor"])
            self.assertEqual(d1.returncode, 0, msg=d1.stderr + d1.stdout)
            self.assertIn("can borrow 0.8 GiB of RAM now", d1.stdout)

    def test_t2_f17_arc_active_missing_telemetry_reports_why_unknown(self) -> None:
        with IsolatedEnv(profile="desktop-arc") as env:
            env.set_power_state("0000:03:00.0", "active")
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            d = run_cli(env, ["doctor"])
            p = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            self.assertIn("can't read free memory on Intel Arc cards yet", d.stdout)
            self.assertEqual(p.returncode, 0, msg=p.stderr + p.stdout)
            self.assertIn("Graphics card not used:", p.stdout)
            self.assertIn("Intel Arc", p.stdout)
            self.assertIn("Plan: processor only;", p.stdout)

    def test_t2_f17_xe_idle_residency_corrupt_or_missing_handled_safely(self) -> None:
        with IsolatedEnv(profile="desktop-arc") as env:
            env.set_power_state("0000:03:00.0", "active")
            gtidle = env._sys_dev("0000:03:00.0") / "tile0" / "gt0" / "gtidle"
            gtidle.mkdir(parents=True, exist_ok=True)
            (gtidle / "idle_residency_ms").write_text("not_an_int\n", encoding="utf-8")
            d = run_cli(env, ["doctor"])
            m = run_cli(env, ["measure", "--seconds", "0.3", "--interval", "0.1", "--quiet"])
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            self.assertEqual(m.returncode, 0, msg=m.stderr + m.stdout)
            self.assertNotIn("Traceback", m.stderr)

    def test_t2_f17_multi_gpu_arc_vs_i915_igpu_auto_ranking(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia") as env:
            shutil.rmtree(env._sys_dev("0000:01:00.0"))
            arc = env._sys_dev("0000:03:00.0")
            arc.mkdir(parents=True, exist_ok=True)
            (arc / "vendor").write_text("0x8086\n", encoding="utf-8")
            (arc / "device").write_text("0xe20b\n", encoding="utf-8")
            (arc / "class").write_text("0x030000\n", encoding="utf-8")
            (arc / "boot_vga").write_text("0\n", encoding="utf-8")
            (arc / "driver").symlink_to("../../../../bus/pci/drivers/xe")
            env.set_power_state("0000:03:00.0", "active")
            env.set_vulkan_icd(layers={"VkLayer_MESA_device_select.json": {"layer": {"name": "VK_LAYER_MESA_device_select"}}})
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            d = run_cli(env, ["doctor"])
            p = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            igpu_line = next((l for l in d.stdout.splitlines() if "0000:00:02.0" in l), "")
            self.assertIn("<- lodger uses this one", igpu_line)
            self.assertEqual(p.returncode, 0, msg=p.stderr + p.stdout)
            self.assertIn("shared by the processor and its built-in graphics", p.stdout)

    def test_t2_f18_multi_battery_one_discharging_one_full_blocks_discrete_gpu(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.set_power_state("0000:01:00.0", "active")
            ps = env.sysroot / "sys" / "class" / "power_supply"
            shutil.rmtree(ps)
            for name, pairs in (
                ("ACAD", {"type": "Mains", "online": "1"}),
                ("BAT0", {"type": "Battery", "scope": "System", "status": "Full"}),
                ("BAT1", {"type": "Battery", "scope": "System", "status": "Discharging"}),
            ):
                d_ps = ps / name
                d_ps.mkdir(parents=True, exist_ok=True)
                for k, v in pairs.items():
                    (d_ps / k).write_text(v + "\n", encoding="utf-8")
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            d = run_cli(env, ["doctor"])
            p = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            self.assertIn("Power:    on battery (BAT0 full, BAT1 discharging; ACAD online)", d.stdout)
            self.assertIn("on battery: lodger keeps work off the card", d.stdout)
            self.assertEqual(p.returncode, 0, msg=p.stderr + p.stdout)
            self.assertIn("the PC is on battery", p.stdout)
            self.assertIn("Plan: processor only;", p.stdout)

    def test_t2_f18_missing_power_supply_dir_defaults_plugged_in(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.set_power_state("0000:01:00.0", "active")
            shutil.rmtree(env.sysroot / "sys" / "class" / "power_supply")
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            d = run_cli(env, ["doctor"])
            p = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(d.returncode, 0, msg=d.stderr + d.stdout)
            self.assertIn("Power:    no battery", d.stdout)
            self.assertEqual(p.returncode, 0, msg=p.stderr + p.stdout)
            self.assertIn("Plan: graphics card:", p.stdout)


# ==============================================================================
# Area A14 — Feature #19: CLI Tools Portability (9 tests)
# ==============================================================================


class Tier2CliToolingPortabilityTests(unittest.TestCase):
    def test_t2_f19_doctor_kfd_and_render_node_permissions(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            os.chmod(env.sysroot / "dev" / "kfd", 0o000)
            os.chmod(env.sysroot / "dev" / "dri" / "renderD128", 0o000)
            try:
                res = run_cli(env, ["doctor"])
                self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
                self.assertIn("/dev/kfd", res.stdout)
                self.assertIn("/dev/dri/renderD128", res.stdout)
                self.assertIn("To look at:", res.stdout)
            finally:
                os.chmod(env.sysroot / "dev" / "kfd", 0o660)
                os.chmod(env.sysroot / "dev" / "dri" / "renderD128", 0o660)

    def test_t2_f19_doctor_llama_cli_current_tag_port_sw_vulkan_hot_starting(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            os.remove(env.llama_bin / "llama-cli")
            env.set_vulkan_icd({"lvp_icd.json": {"ICD": {"library_path": "libvulkan_lvp.so"}}}, clear=True)
            env.set_temp("0000:03:00.0", 102000, 110000)
            env.write_config({"serve": {"port": 9191}})
            res = run_cli(env, ["doctor"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("llama-cli", res.stdout)
            self.assertIn("9191", res.stdout)
            self.assertIn("critical temperature", res.stdout)

    def test_t2_f19_service_status_and_remove_succeed_with_broken_config(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.write_config("gpu = 3\n")
            st = run_cli(env, ["service", "status"])
            rm = run_cli(env, ["service", "remove"])
            self.assertIn(st.returncode, (0, 3), msg=st.stderr + st.stdout)
            self.assertNotIn("problem in the settings", st.stderr)
            self.assertEqual(rm.returncode, 0, msg=rm.stderr + rm.stdout)
            self.assertNotIn("problem in the settings", rm.stderr)

    def test_t2_f19_service_install_force_packaged_flags_restart_and_ports(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.configure_shim(
                "systemctl",
                unit_show="active\nenabled",
                rules=[
                    {"contains": "FragmentPath", "stdout": "/usr/lib/systemd/user/lodger.service\n"},
                    {"contains": "is-system-running", "stdout": "running\n"},
                    {"contains": "is-active", "returncode": 0, "stdout": "active\n"},
                    {"contains": "is-enabled", "stdout": "enabled\n"},
                ],
            )
            res = run_cli(
                env,
                ["service", "install", "--force", "--port", "9000", "--ollama", "--ollama-port", "11435", "--pause", "other"],
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            unit_file = env.config_home / "systemd" / "user" / "lodger.service"
            self.assertTrue(unit_file.exists())
            unit_txt = unit_file.read_text(encoding="utf-8")
            self.assertIn("--port 9000", unit_txt)
            self.assertIn("--ollama-port 11435", unit_txt)
            self.assertIn("--pause other", unit_txt)
            sc_calls = env.shim_calls("systemctl")
            self.assertTrue(any("restart" in c["argv"] for c in sc_calls))

    def test_t2_f19_setup_cuda_rocm_flags_imply_backend(self) -> None:
        with IsolatedEnv(profile="desktop-amd", install_llama=False) as env:
            files = {
                "llama-b500/llama-server": b"#!/bin/sh\nexit 0\n",
                "llama-b500/llama-fit-params": b"#!/bin/sh\nexit 0\n",
                "llama-b500/llama-cli": b"#!/bin/sh\nexit 0\n",
            }
            tb_bytes, tb_dig = _make_tar_gz_bytes(files)
            rt_bytes, rt_dig = _make_tar_gz_bytes({"llama-b500/libcudart.so.12": b""})
            cuda_name = "llama-b500-bin-ubuntu-cuda-12.4-x64.tar.gz"
            rocm_name = "llama-b500-bin-ubuntu-rocm-7.2-x64.tar.gz"
            releases = [
                {
                    "tag_name": "b500",
                    "draft": False,
                    "assets": [
                        {
                            "name": cuda_name,
                            "size": len(tb_bytes),
                            "digest": tb_dig,
                            "browser_download_url": f"https://github.com/dl/{cuda_name}",
                        },
                        {
                            "name": f"cudart-{cuda_name}",
                            "size": len(rt_bytes),
                            "digest": rt_dig,
                            "browser_download_url": f"https://github.com/dl/cudart-{cuda_name}",
                        },
                        {
                            "name": rocm_name,
                            "size": len(tb_bytes),
                            "digest": tb_dig,
                            "browser_download_url": f"https://github.com/dl/{rocm_name}",
                        },
                    ],
                }
            ]
            assets = {
                f"/dl/{cuda_name}": tb_bytes,
                f"/dl/cudart-{cuda_name}": rt_bytes,
                f"/dl/{rocm_name}": tb_bytes,
            }
            srv, t, port = _start_fake_github_server(releases, assets)
            try:
                http_map = {
                    "LODGER_E2E_HTTP_MAP": json.dumps({
                        "https://api.github.com": f"http://127.0.0.1:{port}",
                        "https://github.com": f"http://127.0.0.1:{port}",
                    })
                }
                r_cuda = run_cli(env, ["setup", "--cuda", "12"], extra_env=http_map)
                self.assertEqual(r_cuda.returncode, 0, msg=r_cuda.stderr + r_cuda.stdout)
                self.assertTrue((env.data_home / "lodger" / "llama.cpp" / "b500-cuda").is_dir())
                r_rocm = run_cli(env, ["setup", "--rocm", "7.2"], extra_env=http_map)
                self.assertEqual(r_rocm.returncode, 0, msg=r_rocm.stderr + r_rocm.stdout)
                self.assertTrue((env.data_home / "lodger" / "llama.cpp" / "b500-rocm").is_dir())
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2.0)

    def test_t2_f19_setup_cuda13_old_driver_and_maxwell_pascal_guard(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", install_llama=False) as env:
            files = {
                "llama-b501/llama-server": b"#!/bin/sh\nexit 0\n",
                "llama-b501/llama-fit-params": b"#!/bin/sh\nexit 0\n",
                "llama-b501/llama-cli": b"#!/bin/sh\nexit 0\n",
            }
            tb_bytes, tb_dig = _make_tar_gz_bytes(files)
            rt_bytes, rt_dig = _make_tar_gz_bytes({"llama-b501/libcudart.so.13": b""})
            c13_name = "llama-b501-bin-ubuntu-cuda-13.4-x64.tar.gz"
            releases = [
                {
                    "tag_name": "b501",
                    "draft": False,
                    "assets": [
                        {
                            "name": c13_name,
                            "size": len(tb_bytes),
                            "digest": tb_dig,
                            "browser_download_url": f"https://github.com/dl/{c13_name}",
                        },
                        {
                            "name": f"cudart-{c13_name}",
                            "size": len(rt_bytes),
                            "digest": rt_dig,
                            "browser_download_url": f"https://github.com/dl/cudart-{c13_name}",
                        },
                    ],
                }
            ]
            assets = {f"/dl/{c13_name}": tb_bytes, f"/dl/cudart-{c13_name}": rt_bytes}
            srv, t, port = _start_fake_github_server(releases, assets)
            try:
                http_map = {
                    "LODGER_E2E_HTTP_MAP": json.dumps({
                        "https://api.github.com": f"http://127.0.0.1:{port}",
                        "https://github.com": f"http://127.0.0.1:{port}",
                    })
                }
                res = run_cli(env, ["setup", "--backend", "cuda"], extra_env=http_map)
                self.assertNotEqual(res.returncode, 0)
                combined = res.stdout + res.stderr
                self.assertIn("570.153.2", combined)

                # Driver 580.65.06 supports CUDA 13, but Pascal PCI ID 0x1b80 (< 0x1e00) triggers pre-Turing guard
                (env._sys_dev("0000:01:00.0") / "device").write_text("0x1b80\n", encoding="utf-8")
                (env.sysroot / "proc" / "driver" / "nvidia" / "version").write_text(
                    "NVRM version: NVIDIA UNIX x86_64 Kernel Module  580.65.06  Tue Jul 22 00:00:00 UTC 2025\n",
                    encoding="utf-8",
                )
                res_pascal = run_cli(env, ["setup", "--backend", "cuda"], extra_env=http_map)
                self.assertNotEqual(res_pascal.returncode, 0)
                combined_p = res_pascal.stdout + res_pascal.stderr
                self.assertIn("Maxwell/Pascal/Volta", combined_p)
                self.assertIn("CUDA 13 requires Turing or newer", combined_p)
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2.0)

    def test_t2_f19_setup_nested_bin_and_vulkan_missing_libs_hint(self) -> None:
        with IsolatedEnv(profile="desktop-amd", install_llama=False) as env:
            files = {
                "llama-b502/build/bin/llama-server": b"#!/bin/sh\nexit 0\n",
                "llama-b502/build/bin/llama-fit-params": b"#!/bin/sh\nexit 0\n",
                "llama-b502/build/bin/llama-cli": b"#!/bin/sh\nexit 0\n",
                "llama-b502/build/lib/libggml-vulkan.so": b"",
            }
            tb_bytes, tb_dig = _make_tar_gz_bytes(files)
            vk_name = "llama-b502-bin-ubuntu-vulkan-x64.tar.gz"
            releases = [
                {
                    "tag_name": "b502",
                    "draft": False,
                    "assets": [
                        {
                            "name": vk_name,
                            "size": len(tb_bytes),
                            "digest": tb_dig,
                            "browser_download_url": f"https://github.com/dl/{vk_name}",
                        }
                    ],
                }
            ]
            env.configure_shim("ldd", missing_libs={"libggml-vulkan.so": ["libvulkan.so.1"]})
            env.configure_shim("systemctl", is_active_rc=0, unit_show="active\nenabled")
            srv, t, port = _start_fake_github_server(releases, {f"/dl/{vk_name}": tb_bytes})
            try:
                http_map = {
                    "LODGER_LLAMA_CPP": "",
                    "LODGER_E2E_HTTP_MAP": json.dumps({
                        "https://api.github.com": f"http://127.0.0.1:{port}",
                        "https://github.com": f"http://127.0.0.1:{port}",
                    }),
                }
                res = run_cli(env, ["setup", "--backend", "vulkan"], extra_env=http_map)
                self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
                combined = res.stdout + res.stderr
                self.assertIn("libvulkan.so.1", combined)
                self.assertIn("restart", combined.lower())
            finally:
                srv.shutdown()
                srv.server_close()
                t.join(timeout=2.0)

    def test_t2_f19_stress_missing_uwsm_app_coredumpctl_no_crash(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 1 << 30)
            gguf = env.write_gguf("m.gguf", name="m", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\n')
            env.configure_shim(
                "pgrep",
                rules=[
                    {"contains": "steam", "returncode": 0},
                    {"contains": "reaper", "returncode": 1},
                ],
            )
            restricted = env.root / "restricted_bin"
            restricted.mkdir(parents=True, exist_ok=True)
            (restricted / "python3").symlink_to(sys.executable)
            for name in ("systemctl", "systemd-run", "setpriv", "pgrep", "journalctl"):
                src = env.shim_bin / name
                if src.exists():
                    (restricted / name).symlink_to(src)
            try:
                res = run_cli(
                    env,
                    ["stress", "m", "--allow-gpu", "--only-game", "--game-appid", "440"],
                    extra_env={"PATH": str(restricted), "XDG_CURRENT_DESKTOP": ""},
                    timeout=25.0,
                )
            finally:
                _cleanup_session_processes(env.session_id)
            self.assertNotIn("FileNotFoundError", res.stderr)
            self.assertNotIn("Traceback", res.stderr)
            self.assertIn("=== summary ===", res.stdout)

    def test_t2_f19_measure_no_swaptotal_label_sanitize_unique_sec_sleeping_nv(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia") as env:
            env.set_nvml_state(missing=True)
            meminfo_p = env.sysroot / "proc" / "meminfo"
            meminfo_p.write_text("MemTotal:       8388608 kB\nMemAvailable:   6291456 kB\n", encoding="utf-8")
            r1 = run_cli(env, ["measure", "--seconds", "0.2", "--interval", "0.1", "--label", "../../evil", "--quiet"])
            self.assertEqual(r1.returncode, 0, msg=r1.stderr + r1.stdout)
            time.sleep(1.1)
            r2 = run_cli(env, ["measure", "--seconds", "0.2", "--interval", "0.1", "--label", "../../evil", "--quiet"])
            self.assertEqual(r2.returncode, 0, msg=r2.stderr + r2.stdout)
            self.assertFalse((env.runs_dir().parent / "evil").exists())
            measure_dirs = [d for d in env.runs_dir().iterdir() if d.is_dir() and "-measure-" in d.name]
            self.assertEqual(len(measure_dirs), 2)
            for md in measure_dirs:
                self.assertTrue(md.resolve().is_relative_to(env.runs_dir().resolve()))
                self.assertRegex(md.name, r"^\d{4}-\d{2}-\d{2}-\d{6}-measure-")


if __name__ == "__main__":
    unittest.main()
