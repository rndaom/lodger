"""Tier 1 opaque-box E2E feature coverage for planning, models, catalog, reserve, fence, watchdog, fdinfo, and neighbors."""
from __future__ import annotations

import errno
import http.server
import json
import os
import pty
import re
import select
import shutil
import signal
import subprocess
import sys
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
)

MiB = 1 << 20
GiB = 1 << 30


def _parse_plan_gib(stdout: str, pattern: str) -> float | None:
    m = re.search(pattern, stdout)
    return float(m.group(1)) if m else None


def _latest_run_dir(env: IsolatedEnv, suffix: str = "") -> Path:
    plans = [
        p
        for p in env.runs_dir().rglob("plan.json")
        if not suffix or suffix in str(p)
    ]
    if not plans:
        raise AssertionError(f"No plan.json found under {env.runs_dir()}")
    return sorted(plans, key=lambda p: (p.stat().st_mtime_ns, str(p)))[-1].parent


def _latest_serve_dir(env: IsolatedEnv) -> Path:
    dirs = [p for p in env.runs_dir().iterdir() if p.is_dir() and p.name.endswith("-serve")]
    if not dirs:
        raise AssertionError(f"No *-serve directories found in {env.runs_dir()}")
    return sorted(dirs, key=lambda p: (p.stat().st_mtime_ns, p.name))[-1]


def _seed_calibration(env: IsolatedEnv, rows: list[dict[str, Any]]) -> Path:
    path = env.runs_dir() / "calibration.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _seed_desktop_notes(env: IsolatedEnv, pci: str, notes: dict[int, list[int]]) -> Path:
    path = env.runs_dir() / f"desktop-{pci}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({str(k): v for k, v in notes.items()}), encoding="utf-8")
    return path


def _poll_until(predicate: Any, timeout: float = 10.0, interval: float = 0.2) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


# ---------------------------------------------------------------------------
# A1: Calibration overhead & beside_llama (Feature #1)
# ---------------------------------------------------------------------------


class TestA1CalibrationOverhead(unittest.TestCase):
    def test_f01_beside_llama_subtracted_from_learned_overhead(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("m.gguf", name="cal-sub", layers=4)
            env.write_models(f'[models.cal]\nfile = "{gguf}"\n')
            _seed_calibration(
                env,
                [
                    {
                        "pci": "0000:03:00.0",
                        "backend": "vulkan",
                        "llama_gpu_est": 4096 * MiB,
                        "beside_llama": 1024 * MiB,
                        "gpu_real": 5376 * MiB,
                    }
                ],
            )
            res = run_cli(env, ["plan", "cal", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            # excess = 5376 - 4096 - 1024 = 256 MiB; + 128 MiB = 384 MiB
            self.assertIn("plus 384 MiB for the card's runtime (learned from 1 recent runs)", res.stdout)

    def test_f01_legacy_calibration_lines_missing_pci_or_backend_ignored(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("m.gguf", name="cal-legacy", layers=4)
            env.write_models(f'[models.cal]\nfile = "{gguf}"\n')
            _seed_calibration(
                env,
                [
                    {"llama_gpu_est": 2048 * MiB, "gpu_real": 3400 * MiB},
                    {"pci": "0000:03:00.0", "llama_gpu_est": 2048 * MiB, "gpu_real": 3400 * MiB},
                    {"pci": "0000:03:00.0", "backend": "rocm", "llama_gpu_est": 2048 * MiB, "gpu_real": 3400 * MiB},
                    {"pci": "0000:99:00.0", "backend": "vulkan", "llama_gpu_est": 2048 * MiB, "gpu_real": 3400 * MiB},
                    "not-json-line",
                ],
            )
            res = run_cli(env, ["plan", "cal", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("plus 256 MiB for the card's runtime (no runs measured yet)", res.stdout)

    def test_f01_backend_default_overhead_vulkan_vs_cuda_and_rocm(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env_vk:
            env_vk.set_vram_used("0000:03:00.0", 512 * MiB)
            g1 = env_vk.write_gguf("m.gguf", name="vk", layers=4)
            r_vk = run_cli(env_vk, ["plan", str(g1), "--allow-gpu"])
            self.assertEqual(r_vk.returncode, 0, msg=r_vk.stderr + r_vk.stdout)
            self.assertIn("plus 256 MiB for the card's runtime (no runs measured yet)", r_vk.stdout)

        with IsolatedEnv(profile="desktop-amd", backends=("rocm",)) as env_rocm:
            env_rocm.set_vram_used("0000:03:00.0", 512 * MiB)
            g2 = env_rocm.write_gguf("m.gguf", name="rocm", layers=4)
            r_rocm = run_cli(env_rocm, ["plan", str(g2), "--allow-gpu"])
            self.assertEqual(r_rocm.returncode, 0, msg=r_rocm.stderr + r_rocm.stdout)
            self.assertIn("plus 512 MiB for the card's runtime (no runs measured yet)", r_rocm.stdout)

        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env_nv:
            env_nv.set_power_state("0000:01:00.0", "active")
            env_nv.set_power_source(1, "Charging")
            g3 = env_nv.write_gguf("m.gguf", name="nv", layers=4)
            r_nv = run_cli(env_nv, ["plan", str(g3), "--allow-gpu"])
            self.assertEqual(r_nv.returncode, 0, msg=r_nv.stderr + r_nv.stdout)
            self.assertIn("plus 512 MiB for the card's runtime (no runs measured yet)", r_nv.stdout)

    def test_f01_run_records_beside_llama_pci_and_backend_with_mmproj(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("vlm.gguf", name="vlm-run", layers=4)
            mmproj = env.write_mmproj("mmproj.gguf", width=1152, ffn=4304)
            env.write_models(f'[models.vlm]\nfile = "{gguf}"\nmmproj = "{mmproj}"\nctx = 4096\n')
            res = run_cli(env, ["run", "vlm", "--allow-gpu", "--prompt", "hi"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            cal = env.read_calibration()
            self.assertEqual(len(cal), 1)
            row = cal[0]
            self.assertEqual(row.get("pci"), "0000:03:00.0")
            self.assertEqual(row.get("backend"), "vulkan")
            self.assertGreater(row.get("llama_gpu_est", 0), 0)
            self.assertGreater(row.get("beside_llama", 0), 256 * MiB)

    def test_f01_serve_records_calibration_with_beside_llama_and_gpu_real(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("srv.gguf", name="srv-cal", layers=4)
            mmproj = env.write_mmproj("mmproj.gguf", width=1152, ffn=4304)
            env.write_models(f'[models.srv]\nfile = "{gguf}"\nmmproj = "{mmproj}"\nctx = 4096\n')
            env.set_llama_server_scenarios(
                [
                    {
                        "fdinfo": {
                            "dri_node": "/dev/dri/renderD128",
                            "kv": {
                                "drm-driver": "amdgpu",
                                "drm-pdev": "0000:03:00.0",
                                "drm-client-id": "41",
                                "drm-resident-vram": "2048 MiB",
                            },
                        }
                    }
                ]
            )
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual(srv.status()["where"], "card")
                time.sleep(10.6)
                srv.sigterm()
                assert srv.proc is not None
                srv.proc.wait(timeout=8.0)

            cal = env.read_calibration()
            self.assertEqual(len(cal), 1, msg=f"calibration={cal!r}")
            row = cal[0]
            self.assertEqual(row.get("via"), "serve")
            self.assertEqual(row.get("pci"), "0000:03:00.0")
            self.assertEqual(row.get("backend"), "vulkan")
            self.assertEqual(row.get("gpu_real"), 2048 * MiB)
            self.assertGreater(row.get("beside_llama", 0), 256 * MiB)

    def test_f01_learned_overhead_clamped_and_uses_last_five(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("m.gguf", name="cal-clamp", layers=4)
            # 6 entries: oldest has huge overhead, last 5 have 0 excess -> floor 256 MiB
            _seed_calibration(
                env,
                [
                    {"pci": "0000:03:00.0", "backend": "vulkan", "llama_gpu_est": 2000 * MiB, "beside_llama": 0, "gpu_real": 3400 * MiB},
                    *[
                        {"pci": "0000:03:00.0", "backend": "vulkan", "llama_gpu_est": 2000 * MiB, "beside_llama": 0, "gpu_real": 2000 * MiB}
                        for _ in range(5)
                    ],
                ],
            )
            r1 = run_cli(env, ["plan", str(gguf), "--allow-gpu"])
            self.assertEqual(r1.returncode, 0, msg=r1.stderr + r1.stdout)
            self.assertIn("plus 256 MiB for the card's runtime (learned from 5 recent runs)", r1.stdout)

            # Excess 2000 MiB -> clamped at OVERHEAD_CAP (1536 MiB)
            _seed_calibration(
                env,
                [
                    {"pci": "0000:03:00.0", "backend": "vulkan", "llama_gpu_est": 2000 * MiB, "beside_llama": 0, "gpu_real": 4000 * MiB},
                ],
            )
            r2 = run_cli(env, ["plan", str(gguf), "--allow-gpu"])
            self.assertEqual(r2.returncode, 0, msg=r2.stderr + r2.stdout)
            self.assertIn("plus 1536 MiB for the card's runtime (learned from 1 recent runs)", r2.stdout)


# ---------------------------------------------------------------------------
# A2: with_margin() & device_check (Feature #2) + Quick bugs (Feature #9)
# ---------------------------------------------------------------------------


class TestA2MarginDeviceCheckAndQuickFixes(unittest.TestCase):
    def test_f02_static_weights_not_inflated_by_ten_percent_margin(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            # 4 layers * 4 tensors * (2048*131072 * 18/32 = ~144 MiB each) -> ~2.25 GiB total weights
            gguf = env.write_gguf("big.gguf", name="big-static", layers=4, cols=2048, rows=262144, quant_type=2)
            env.set_fit_params_script({"model_mib": 2300, "context_mib": 100, "compute_mib": 100})
            # Weights ~ 4.0+ GiB -> compute exact size from file_bytes (~sparse tensor sum)
            file_mib = gguf.stat().st_size // MiB
            # With reserve 2048 MiB + overhead 256 MiB + context/compute margin ~ (200*1.1+256)=476 MiB:
            # Unpadded weights fit at file_mib + 2048 + 256 + 476 + 80; padded weights (+10%) would need +file_mib//10 more!
            pretend_free = file_mib + 2048 + 256 + 480 + 80
            res = run_cli(env, ["plan", str(gguf), "--ctx", "4096", "--pretend-vram-free", str(pretend_free)])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Everything fits on the graphics card", res.stdout)
            planned_gib = _parse_plan_gib(res.stdout, r"planned with margin ([0-9.]+) GiB")
            self.assertIsNotNone(planned_gib, msg=res.stdout)
            assert planned_gib is not None
            self.assertLess(planned_gib * 1024, file_mib * 1.05 + 256 + 500)

    def test_f02_moe_cache_and_proj_work_not_padded_by_margin(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            moe = env.write_gguf(
                "moe.gguf",
                arch="qwen3moe",
                name="moe-unpadded",
                layers=4,
                cols=2048,
                rows=65536,
                experts=8,
                expert_used=2,
                quant_type=2,
            )
            mmproj = env.write_mmproj("mmproj.gguf", width=1152, ffn=4304)
            env.write_models(
                f'[models.m]\nfile = "{moe}"\nmmproj = "{mmproj}"\nmoe-cache-mib = 1024\nctx = 4096\n'
            )
            env.set_fit_params_script({"model_mib": 512, "context_mib": 64, "compute_mib": 128})
            res = run_cli(env, ["plan", "m", "--pretend-vram-free", "10000"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            m = re.search(r"~([0-9.]+) GiB \(planned with margin ([0-9.]+) GiB\)", res.stdout)
            self.assertIsNotNone(m, msg=res.stdout)
            assert m is not None
            est_gib, margin_gib = float(m.group(1)), float(m.group(2))
            # Only context+compute (~192 MiB) gets +10% + 256 MiB (~0.27 GiB diff), NOT the 1024 MiB moe-cache or proj_work!
            self.assertLess(margin_gib - est_gib, 0.45, msg=res.stdout)

    def test_f02_device_check_uses_tighter_five_percent_margin(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            # Total VRAM = 16368 MiB, reserve = 2048 MiB. Set used = 6368 MiB -> free = 10000 MiB -> vram_budget = 7952 MiB.
            env.set_vram_used("0000:03:00.0", 6368 * MiB)
            gguf = env.write_gguf("m.gguf", name="tight-check", layers=4)
            # Host probe small so initial gpu_est < gpu probe; GPU probe: model=6000, context=800, compute=800
            # overhead = 256. exact_llama = 6256, uncertain_llama = 1600.
            # With 5% + 128 MiB: 6256 + 1600*1.05 + 128 = 8064 (if free=10200 -> budget=8152 -> fits!)
            # With 10% + 256 MiB: 6256 + 1600*1.10 + 256 = 8272 > 8152 (would NOT fit!)
            env.set_vram_used("0000:03:00.0", 6168 * MiB)  # free = 10200 MiB, vram_budget ~ 8152 MiB
            env.set_fit_params_script([
                {"device": "Host", "model_mib": 100, "context_mib": 16, "compute_mib": 16},
                {"device": "Vulkan0", "model_mib": 6000, "context_mib": 800, "compute_mib": 800},
            ])
            res = run_cli(env, ["plan", str(gguf), "--ctx", "4096", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Plan: graphics card: 4 of 4 layers", res.stdout)
            self.assertIn("llama.cpp says 7.4 GiB", res.stdout)

    def test_f02_device_check_4_iterations_keeps_valid_third_attempt(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            # 8 layers * 1152 MiB/layer + 576 MiB emb/output = 9792 MiB.
            # Set vram_free = 12648 MiB -> vram_budget = 10600 MiB; generous RAM for fallback safety.
            env.set_meminfo(64 * GiB, 48 * GiB)
            env.set_vram_used("0000:03:00.0", (16368 - 12648) * MiB)
            gguf = env.write_gguf("m.gguf", name="retry-3rd", layers=8, cols=1024, rows=524288, quant_type=2)
            env.set_fit_params_script([
                {"device": "Host", "model_mib": 100, "context_mib": 64, "compute_mib": 64},
                {"device": "Vulkan0", "ngl": "9", "model_mib": 10100, "context_mib": 64, "compute_mib": 64},
                {"device": "Vulkan0", "ngl": "8", "model_mib": 10100, "context_mib": 64, "compute_mib": 64},
                {"device": "Vulkan0", "ngl": "7", "model_mib": 5500, "context_mib": 64, "compute_mib": 64},
                {"device": "Vulkan0", "ngl": "5", "model_mib": 5500, "context_mib": 64, "compute_mib": 64},
            ])
            res = run_cli(env, ["plan", str(gguf), "--ctx", "4096", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Plan: graphics card: 6 of 8 layers", res.stdout)
            gpu_calls = [c for c in env.fit_params_calls() if c["device"] != "none"]
            self.assertEqual(len(gpu_calls), 4)

    def test_f02_device_check_refuses_gpu_when_fourth_attempt_exceeds_budget(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_meminfo(64 * GiB, 48 * GiB)
            env.set_vram_used("0000:03:00.0", (16368 - 12648) * MiB)
            gguf = env.write_gguf("m.gguf", name="retry-fail", layers=8, cols=1024, rows=524288, quant_type=2)
            env.set_fit_params_script([
                {"device": "Host", "model_mib": 100, "context_mib": 64, "compute_mib": 64},
                {"device": "Vulkan0", "ngl": "9", "model_mib": 10100, "context_mib": 64, "compute_mib": 64},
                {"device": "Vulkan0", "ngl": "8", "model_mib": 10100, "context_mib": 64, "compute_mib": 64},
                {"device": "Vulkan0", "ngl": "7", "model_mib": 10100, "context_mib": 64, "compute_mib": 64},
                {"device": "Vulkan0", "ngl": "5", "model_mib": 10100, "context_mib": 64, "compute_mib": 64},
            ])
            res = run_cli(env, ["plan", str(gguf), "--ctx", "4096", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Couldn't get our plan and llama.cpp's estimate to agree", res.stdout)
            self.assertIn("Plan: processor only", res.stdout)
            gpu_calls = [c for c in env.fit_params_calls() if c["device"] != "none"]
            self.assertEqual(len(gpu_calls), 4)

    def test_f09_cpu_only_ctx_selection_includes_margin(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            # MemTotal=32 GiB -> ram_keep=4.8 GiB (~4915 MiB).
            # Set MemAvailable = 8000 MiB -> ram_budget ~ 3085 MiB.
            env.set_meminfo(32 * GiB, 8000 * MiB)
            gguf = env.write_gguf("m.gguf", name="cpu-margin", layers=4)
            # At ctx=8192: PROC_OVERHEAD (512 MiB) + context (2400) + compute (100) = 3012 MiB <= 3085 MiB RAW,
            # but WITH +10%+256 MiB margin: 512 + 2500*1.1 + 256 = 3518 MiB > 3085 MiB!
            # At ctx=4096: context=1000 -> 512 + 1100*1.1 + 256 = 1978 MiB <= 3085 MiB.
            env.set_fit_params_script([
                {"device": "Host", "ctx": 4096, "model_mib": 100, "context_mib": 1000, "compute_mib": 100},
                {"device": "Host", "ctx": 8192, "model_mib": 100, "context_mib": 2400, "compute_mib": 100},
            ])
            res = run_cli(env, ["plan", str(gguf), "--cpu-only", "--ctx", "8192"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Plan: processor only; context 4096 words", res.stdout)

    def test_f09_catalog_flash_attn_bool_rejected_and_string_accepted(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="fa-check", layers=4)
            env.write_models(
                f'[models.badfa]\nfile = "{gguf}"\nflash-attn = true\n'
                f'[models.goodfa]\nfile = "{gguf}"\nflash-attn = "on"\nctx = 4096\n'
            )
            bad = run_cli(env, ["plan", "badfa"])
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("flash-attn needs a value, not true", bad.stderr + bad.stdout)

            # goodfa uses same file so second [models.goodfa] is marked duplicate if sharing file; test separately
            env.write_models(f'[models.goodfa]\nfile = "{gguf}"\nflash-attn = "on"\nctx = 4096\n')
            good = run_cli(env, ["plan", "goodfa"])
            self.assertEqual(good.returncode, 0, msg=good.stderr + good.stdout)
            self.assertIn("--flash-attn on", good.stdout)

    def test_f09_spec_type_draft_mtp_with_whitespace_handled(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("mtp.gguf", arch="deepseek2", name="mtp-ws", layers=6, nextn_predict_layers=1)
            env.write_models(f'[models.mtp]\nfile = "{gguf}"\nspec-type = " draft-mtp "\nctx = 4096\n')
            res = run_cli(env, ["plan", "mtp", "--pretend-vram-free", "12000"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Multi-token prediction drafting (spec-type draft-mtp)", res.stdout)
            self.assertIn("--spec-type", res.stdout)

    def test_f09_device_check_runs_only_with_allow_gpu(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("m.gguf", name="dc-flag", layers=4)
            r_no = run_cli(env, ["plan", str(gguf), "--ctx", "4096"])
            self.assertEqual(r_no.returncode, 0, msg=r_no.stderr + r_no.stdout)
            self.assertIn("llama.cpp asked only for real runs", r_no.stdout)
            self.assertTrue(all(c["device"] == "none" for c in env.fit_params_calls()))

            r_yes = run_cli(env, ["plan", str(gguf), "--ctx", "4096", "--allow-gpu"])
            self.assertEqual(r_yes.returncode, 0, msg=r_yes.stderr + r_yes.stdout)
            self.assertIn("llama.cpp says", r_yes.stdout)
            self.assertTrue(any(c["device"] != "none" for c in env.fit_params_calls()))

    def test_f09_early_startup_crash_rc_nonzero_skips_gpu_real_calibration(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("m.gguf", name="crash-cal", layers=4)
            env.set_llama_cli_script({"returncode": 1, "stderr": "fatal: failed to load model"})
            res = run_cli(env, ["run", str(gguf), "--ctx", "4096", "--allow-gpu", "--prompt", "hi"])
            self.assertEqual(res.returncode, 1, msg=res.stderr + res.stdout)
            cal = env.read_calibration()
            self.assertEqual(len(cal), 1)
            self.assertEqual(cal[0]["exit"], 1)
            self.assertIsNone(cal[0]["gpu_real"])

            # Verify learned_overhead ignores the crashed run
            plan_res = run_cli(env, ["plan", str(gguf), "--ctx", "4096", "--allow-gpu"])
            self.assertEqual(plan_res.returncode, 0)
            self.assertIn("no runs measured yet", plan_res.stdout)


# ---------------------------------------------------------------------------
# A3: Prompt-cache cache_ram_mib / ram_cap (Feature #3)
# ---------------------------------------------------------------------------


class TestA3PromptCacheRamCap(unittest.TestCase):
    def test_f03_abundant_ram_caps_cache_ram_at_8192_and_passes_to_llama_server(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_meminfo(64 * GiB, 48 * GiB)
            gguf = env.write_gguf("m.gguf", name="abundant", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            with ServeProcess(env) as srv:
                self.assertEqual(srv.status()["where"], "processor")
                calls = env.llama_server_calls()
                self.assertEqual(calls[0]["parsed"].get("--cache-ram"), "8192")
                plan_data = json.loads((_latest_run_dir(env) / "plan.json").read_text(encoding="utf-8"))
                self.assertEqual(plan_data["cache_ram_mib"], 8192)
                self.assertLessEqual(plan_data["ram_cap"], plan_data["ram_budget"])

    def test_f03_tight_ram_reduces_cache_ram_below_8192_to_headroom(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            # MemTotal=32 GiB -> ram_keep=4.8 GiB. MemAvailable=9 GiB -> ram_budget ~ 4.2 GiB (~4300 MiB).
            env.set_meminfo(32 * GiB, 9 * GiB)
            gguf = env.write_gguf("m.gguf", name="tight", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            with ServeProcess(env) as srv:
                self.assertEqual(srv.status()["where"], "processor")
                plan_data = json.loads((_latest_run_dir(env) / "plan.json").read_text(encoding="utf-8"))
                cram = plan_data["cache_ram_mib"]
                self.assertGreater(cram, 0)
                self.assertLess(cram, 8192)
                self.assertEqual(env.llama_server_calls()[0]["parsed"].get("--cache-ram"), str(cram))
                self.assertLessEqual(plan_data["ram_cap"], plan_data["ram_budget"])

    def test_f03_very_tight_ram_slow_plan_clamps_cache_ram_to_zero(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            # MemTotal=16 GiB -> ram_keep=4 GiB. MemAvailable=5.5 GiB -> ram_budget=1.5 GiB.
            # Model ~2.2 GiB cached weights (> ram_budget) -> slow=True, cache_ram_mib=0.
            env.set_meminfo(16 * GiB, 5632 * MiB)
            gguf = env.write_gguf("slow.gguf", name="slow-ram", layers=4, cols=2048, rows=131072, quant_type=2)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nno-repack = true\nctx = 4096\n')
            with ServeProcess(env) as srv:
                self.assertEqual(srv.status()["where"], "processor")
                plan_data = json.loads((_latest_run_dir(env) / "plan.json").read_text(encoding="utf-8"))
                self.assertTrue(plan_data["slow"])
                self.assertEqual(plan_data["cache_ram_mib"], 0)
                self.assertEqual(env.llama_server_calls()[0]["parsed"].get("--cache-ram"), "0")

    def test_f03_ram_cap_invariant_in_run_plan_json(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_meminfo(32 * GiB, 10 * GiB)
            gguf = env.write_gguf("m.gguf", name="cap-inv", layers=4)
            res = run_cli(env, ["run", str(gguf), "--cpu-only", "--ctx", "4096", "--prompt", "hi"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            plan_data = json.loads((_latest_run_dir(env) / "plan.json").read_text(encoding="utf-8"))
            cram_bytes = plan_data["cache_ram_mib"] * MiB
            self.assertGreaterEqual(plan_data["ram_cap"], cram_bytes)
            self.assertLessEqual(plan_data["ram_cap"], plan_data["ram_budget"])
            self.assertIn(f"RAM fence {plan_data['ram_cap'] / GiB:.1f} GiB", res.stdout)

    def test_f03_gpu_offload_leaves_more_cache_ram_than_cpu_only(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            env.set_meminfo(32 * GiB, 8 * GiB)  # ram_budget ~ 3.2 GiB
            # ~2.2 GiB weights: on CPU, cached ~ 2.2 GiB -> cache_ram_mib small/0; on GPU, cached ~ 0 -> larger cache_ram_mib
            gguf = env.write_gguf("m.gguf", name="gpu-vs-cpu-cram", layers=4, cols=2048, rows=131072, quant_type=2)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nno-repack = true\nctx = 4096\n')
            with ServeProcess(env) as srv_cpu:
                self.assertEqual(srv_cpu.status()["where"], "processor")
                cpu_cram = json.loads((_latest_run_dir(env) / "plan.json").read_text(encoding="utf-8"))["cache_ram_mib"]
            with ServeProcess(env, ["--allow-gpu"]) as srv_gpu:
                self.assertEqual(srv_gpu.status()["where"], "card")
                gpu_cram = json.loads((_latest_run_dir(env) / "plan.json").read_text(encoding="utf-8"))["cache_ram_mib"]
            self.assertGreater(gpu_cram, cpu_cram)


# ---------------------------------------------------------------------------
# A4: Honor e.ctx in plan / run / picker (Feature #8)
# ---------------------------------------------------------------------------


class TestA4HonorEntryCtx(unittest.TestCase):
    def test_f08_plan_honors_model_toml_ctx(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="ctx-plan", layers=4, ctx_train=131072)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 32768\n')
            res = run_cli(env, ["plan", "m"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("context 32768 words", res.stdout)
            self.assertIn("-c 32768", res.stdout)
            self.assertNotIn("Context chosen automatically", res.stdout)

    def test_f08_run_honors_model_toml_ctx_in_plan_json_and_llama_cli(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="ctx-run", layers=4, ctx_train=131072)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 16384\n')
            res = run_cli(env, ["run", "m", "--cpu-only", "--prompt", "hi"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            plan_data = json.loads((_latest_run_dir(env) / "plan.json").read_text(encoding="utf-8"))
            self.assertEqual(plan_data["ctx"], 16384)
            cli_argv = env.llama_cli_calls()[0]["argv"]
            self.assertEqual(cli_argv[cli_argv.index("-c") + 1], "16384")

    def test_f08_cli_ctx_overrides_model_toml_ctx(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="ctx-override", layers=4, ctx_train=131072)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 32768\n')
            p_res = run_cli(env, ["plan", "m", "--ctx", "8192"])
            self.assertEqual(p_res.returncode, 0, msg=p_res.stderr + p_res.stdout)
            self.assertIn("context 8192 words", p_res.stdout)

            r_res = run_cli(env, ["run", "m", "--cpu-only", "--ctx", "8192", "--prompt", "hi"])
            self.assertEqual(r_res.returncode, 0, msg=r_res.stderr + r_res.stdout)
            plan_data = json.loads((_latest_run_dir(env) / "plan.json").read_text(encoding="utf-8"))
            self.assertEqual(plan_data["ctx"], 8192)

    def test_f08_serve_honors_model_toml_ctx_on_llama_server(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="ctx-serve", layers=4, ctx_train=131072)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 24576\n')
            with ServeProcess(env) as srv:
                self.assertTrue(srv.status()["ready"])
                self.assertEqual(env.llama_server_calls()[0]["parsed"].get("-c"), "24576")
                plan_data = json.loads((_latest_run_dir(env) / "plan.json").read_text(encoding="utf-8"))
                self.assertEqual(plan_data["ctx"], 24576)

    def test_f08_picker_models_list_honors_defaults_ctx(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            env.set_meminfo(64 * GiB, 48 * GiB)
            stub_path = env.write_gguf("stub_src.gguf", name="picker-stub", layers=4, ctx_train=131072)
            stub_bytes = stub_path.read_bytes()

            class _HFHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args: object) -> None:
                    pass

                def do_GET(self) -> None:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(stub_bytes)))
                    self.end_headers()
                    self.wfile.write(stub_bytes)

            httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HFHandler)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                env.write_models("[defaults]\nctx = 16384\n")
                res = run_cli(
                    env,
                    ["models"],
                    extra_env={"LODGER_E2E_HTTP_MAP": json.dumps({"https://huggingface.co": f"http://127.0.0.1:{port}"})},
                )
                self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
                self.assertIn("16K context", res.stdout)
                self.assertNotIn("128K context", res.stdout)
                self.assertTrue(any(c["ctx"] == 16384 for c in env.fit_params_calls()))
            finally:
                httpd.shutdown()
                httpd.server_close()


# ---------------------------------------------------------------------------
# A5: Smart memory/speed planning (Feature #21) & auto_moe_cache (Feature #22)
# ---------------------------------------------------------------------------


class TestA5SmartPlanningAndAutoMoeCache(unittest.TestCase):
    def test_f21_auto_cap_ctx_checkpoints_when_ram_tight(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            # Recurrent model -> checkpoints apply (default 32).
            # MemTotal=16 GiB -> ram_keep=4 GiB. MemAvailable=6144 MiB -> ram_budget=2048 MiB.
            # With fixed recurrent state = 300 MiB: 32 checkpoints = 9600 MiB (refused!),
            # auto-capping checkpoints keeps checkpoint RAM within ram_budget so plan succeeds!
            env.set_meminfo(16 * GiB, 6144 * MiB)
            gguf = env.write_gguf("recr.gguf", arch="qwen35", name="recr-ckpt", layers=4, recurrent=True)
            env.set_fit_params_script({"model_mib": 100, "context_mib": 350, "compute_mib": 50})
            res = run_cli(env, ["plan", str(gguf), "--ctx", "4096"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            m = re.search(r"keeps up to (\d+) copies", res.stdout)
            self.assertTrue(
                (m is not None and int(m.group(1)) < 32) or "--ctx-checkpoints 0" in res.stdout,
                msg=res.stdout,
            )

    def test_f21_intermediate_ladder_step_48k_when_64k_does_not_fit(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="ladder-48k", layers=4, ctx_train=131072)
            # Linear 150 * (ctx / 4096): probes (4096, 131072) -> context(65536)=2400, context(49152)=1800.
            # vram_free=11200 MiB, reserve=2048 -> vram_budget=9152 MiB, CTX_SHARE=0.25 -> ctx budget = 2288 MiB.
            # At 64K (65536): with_margin(2400) = 2896 > 2288 (fails fair())
            # At 48K (49152): with_margin(1800) = 2236 <= 2288 (passes fair() and fits in VRAM)
            # Without 48K step in ladder(), planner drops all the way to 32768 (32K).
            env.set_fit_params_script([
                {"ctx": 131072, "model_mib": 512, "context_mib": 4800, "compute_mib": 64},
                {"ctx": 98304, "model_mib": 512, "context_mib": 3600, "compute_mib": 64},
                {"ctx": 65536, "model_mib": 512, "context_mib": 2400, "compute_mib": 64},
                {"ctx": 49152, "model_mib": 512, "context_mib": 1800, "compute_mib": 64},
                {"ctx": 32768, "model_mib": 512, "context_mib": 1200, "compute_mib": 64},
                {"ctx": 24576, "model_mib": 512, "context_mib": 900, "compute_mib": 64},
                {"ctx": 16384, "model_mib": 512, "context_mib": 600, "compute_mib": 64},
                {"ctx": 8192, "model_mib": 512, "context_mib": 300, "compute_mib": 64},
                {"ctx": 4096, "model_mib": 512, "context_mib": 150, "compute_mib": 64},
            ])
            res = run_cli(env, ["plan", str(gguf), "--pretend-vram-free", "11200"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("context 49152 words", res.stdout)

    def test_f21_intermediate_ladder_step_24k_when_32k_does_not_fit(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="ladder-24k", layers=4, ctx_train=131072)
            # Linear 300 * (ctx / 4096): probes (4096, 32768) -> context(32768)=2400, context(24576)=1800.
            # vram_free=5000 MiB, reserve=2048 -> vram_budget=2952 MiB.
            # With overhead=256 and compute=128 (model ~1 MiB):
            # At 32K (32768): ~257 + with_margin(2400 + 128) = ~3294 > 2952 (doesn't fit!)
            # At 24K (24576): ~257 + with_margin(1800 + 128) = ~2634 <= 2952 (fits!)
            env.set_fit_params_script([
                {"ctx": 32768, "model_mib": 512, "context_mib": 2400, "compute_mib": 128},
                {"ctx": 24576, "model_mib": 512, "context_mib": 1800, "compute_mib": 128},
                {"ctx": 16384, "model_mib": 512, "context_mib": 1200, "compute_mib": 128},
                {"ctx": 8192, "model_mib": 512, "context_mib": 600, "compute_mib": 128},
                {"ctx": 4096, "model_mib": 512, "context_mib": 300, "compute_mib": 128},
            ])
            res = run_cli(env, ["plan", str(gguf), "--ctx", "32768", "--pretend-vram-free", "5000"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("context 24576 words", res.stdout)

    def test_f21_q8_0_kv_fallback_when_flash_attn_on_and_f16_does_not_fit(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="q8-fallback", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nflash-attn = "on"\n')
            # With f16 (no --cache-type-k q8_0), context is 12000 MiB -> doesn't fit on 5000 MiB VRAM.
            # With --cache-type-k q8_0, context drops to 1000 MiB -> fits!
            env.set_fit_params_script([
                {"contains": "q8_0", "model_mib": 512, "context_mib": 1000, "compute_mib": 128},
                {"model_mib": 512, "context_mib": 12000, "compute_mib": 128},
            ])
            res = run_cli(env, ["plan", "m", "--ctx", "4096", "--min-ctx", "4096", "--pretend-vram-free", "5000"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("--cache-type-k q8_0", res.stdout)

    def test_f21_n_cpu_ffn_support_for_dense_model_barely_missing_vram(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            extra_tensors = []
            for i in range(8):
                extra_tensors.append((f"blk.{i}.ffn_up.weight", [2048, 32768], 2))
                extra_tensors.append((f"blk.{i}.ffn_down.weight", [2048, 32768], 2))
            gguf = env.write_gguf(
                "dense_ffn.gguf",
                name="dense-ffn",
                layers=8,
                cols=256,
                rows=256,
                quant_type=2,
                extra_tensors=extra_tensors,
            )
            env.set_fit_params_script({"model_mib": 512, "context_mib": 32, "compute_mib": 64})
            total_mib = gguf.stat().st_size // MiB
            # Full model needs total_mib + overhead (256) + margin(32+64=361) -> barely misses by ~50 MiB!
            pretend_free = total_mib + 2048 + 256 + 361 - 50
            res = run_cli(env, ["plan", str(gguf), "--ctx", "4096", "--pretend-vram-free", str(pretend_free)])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("--n-cpu-ffn", res.stdout)

    def test_f22_auto_moe_cache_enabled_on_partial_moe_offload(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            moe = env.write_gguf(
                "moe.gguf",
                arch="qwen3moe",
                name="auto-mc",
                layers=8,
                cols=2048,
                rows=32768,
                experts=8,
                expert_used=2,
                quant_type=2,
            )
            env.set_fit_params_script({"model_mib": 512, "context_mib": 64, "compute_mib": 128})
            # Let ~4 layers of experts fit on card and leave room for auto_moe_cache
            total_mib = moe.stat().st_size // MiB
            pretend_free = (total_mib * 2) // 3 + 2048 + 512
            res = run_cli(env, ["plan", str(moe), "--ctx", "4096", "--pretend-vram-free", str(pretend_free)])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("--moe-cache-mib", res.stdout)
            self.assertIn("chosen by lodger", res.stdout)

    def test_f22_auto_moe_cache_disabled_when_moe_cache_mib_zero(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            moe = env.write_gguf(
                "moe.gguf",
                arch="qwen3moe",
                name="no-auto-mc",
                layers=8,
                cols=2048,
                rows=32768,
                experts=8,
                expert_used=2,
                quant_type=2,
            )
            env.write_models(f'[models.m]\nfile = "{moe}"\nmoe-cache-mib = 0\nctx = 4096\n')
            env.set_fit_params_script({"model_mib": 512, "context_mib": 64, "compute_mib": 128})
            total_mib = moe.stat().st_size // MiB
            pretend_free = (total_mib * 2) // 3 + 2048 + 512
            res = run_cli(env, ["plan", "m", "--pretend-vram-free", str(pretend_free)])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIsNone(re.search(r"--moe-cache-mib [1-9]", res.stdout), msg=res.stdout)
            self.assertNotIn("chosen by lodger", res.stdout)

    def test_f22_auto_moe_cache_reevaluated_after_device_check_shrink(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            moe = env.write_gguf(
                "moe.gguf",
                arch="qwen3moe",
                name="mc-recheck",
                layers=8,
                cols=2048,
                rows=32768,
                experts=8,
                expert_used=2,
                quant_type=2,
            )
            total_mib = moe.stat().st_size // MiB
            free_mib = (total_mib * 2) // 3 + 2048 + 512  # budget ~ 2645 MiB
            env.set_vram_used("0000:03:00.0", max(512 * MiB, 16368 * MiB - free_mib * MiB))
            # GPU probe returns model_mib=1800: with 1024 MiB auto_moe_cache + 256 overhead + margin > 2645 (overflows!),
            # whereas re-evaluating/dropping auto_moe_cache fits 1800 + 256 + margin <= 2645 with all 8 dense layers!
            env.set_fit_params_script([
                {"device": "Host", "model_mib": 100, "context_mib": 64, "compute_mib": 128},
                {"device": "Vulkan0", "model_mib": 1800, "context_mib": 64, "compute_mib": 128},
            ])
            res = run_cli(env, ["plan", str(moe), "--ctx", "4096", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Plan: graphics card: 8 of 8 layers", res.stdout)

    def test_f22_auto_moe_cache_uses_leftover_vram_when_n_cpu_moe_equals_layers(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            # MoE model: 4 layers, huge experts (each layer experts ~ 1.5 GiB, total ~6 GiB), tiny dense (~40 MiB).
            # Set vram_free = 2048 (reserve) + 256 (overhead) + 40 (dense) + 350 (margin) + 1024 (leftover!) = ~3718 MiB.
            # Not a single full layer of experts (1.5 GiB) fits -> n_cpu_moe == 4 (== L)!
            # Leftover VRAM is ~1024 MiB >= min_moe_cache (~400 MiB) -> M3 should still enable --moe-cache-mib!
            moe = env.write_gguf(
                "moe_allcpu.gguf",
                arch="qwen3moe",
                name="mc-allcpu",
                layers=4,
                cols=2048,
                rows=65536,
                experts=8,
                expert_used=2,
                quant_type=2,
            )
            env.set_fit_params_script({"model_mib": 64, "context_mib": 32, "compute_mib": 64})
            res = run_cli(env, ["plan", str(moe), "--ctx", "4096", "--pretend-vram-free", "3900"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("8 of 4 layers" if False else "4 of 4 layers", res.stdout)
            self.assertIn("experts of 0 layers", res.stdout)
            self.assertIn("--moe-cache-mib", res.stdout)

    def test_f22_auto_moe_cache_forwarded_to_llama_server_in_serve(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            moe = env.write_gguf(
                "moe.gguf",
                arch="qwen3moe",
                name="srv-mc",
                layers=8,
                cols=2048,
                rows=32768,
                experts=8,
                expert_used=2,
                quant_type=2,
            )
            total_mib = moe.stat().st_size // MiB
            free_mib = (total_mib * 2) // 3 + 2048 + 512
            env.set_vram_used("0000:03:00.0", max(512 * MiB, 16368 * MiB - free_mib * MiB))
            env.set_fit_params_script({"model_mib": 512, "context_mib": 64, "compute_mib": 128})
            env.write_models(f'[models.m]\nfile = "{moe}"\nctx = 4096\n')
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual(srv.status()["where"], "card")
                plan_data = json.loads((_latest_run_dir(env) / "plan.json").read_text(encoding="utf-8"))
                mc = plan_data.get("moe_cache_mib", 0)
                self.assertGreater(mc, 0)
                self.assertEqual(env.llama_server_calls()[0]["parsed"].get("--moe-cache-mib"), str(mc))


# ---------------------------------------------------------------------------
# A6: Newer archs & catalog (Feature #23) + Parallel probes & cache (Feature #24)
# ---------------------------------------------------------------------------


class TestA6NewerArchsCatalogAndParallelProbes(unittest.TestCase):
    def test_f23_inkling2_loop_partial_offload_logical_ngl_and_kv_weighting(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            looped = env.write_gguf(
                "loop.gguf",
                arch="inkling2_loop",
                name="inkling-loop",
                layers=6,
                cols=2048,
                rows=65536,
                loop_start=1,
                loop_end=4,
                loop_count=3,
                quant_type=2,
            )
            env.set_fit_params_script({"model_mib": 512, "context_mib": 128, "compute_mib": 64})
            # Partial offload: ~half the model fits (3 of 6 physical layers -> layers 3,4,5 + output -> logical ngl = 3+1+1+1 = 6)
            total_mib = looped.stat().st_size // MiB
            pretend_free = total_mib // 2 + 2048 + 256 + 400
            res = run_cli(env, ["plan", str(looped), "--ctx", "4096", "--pretend-vram-free", str(pretend_free)])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            m_layers = re.search(r"graphics card: (\d+) of 6 layers", res.stdout)
            self.assertIsNotNone(m_layers, msg=res.stdout)
            assert m_layers is not None
            n_phys = int(m_layers.group(1))
            self.assertLess(n_phys, 6)
            expected_logical = sum(3 if 1 <= i < 4 else 1 for i in range(6 - n_phys, 6)) + 1
            self.assertIn(f"-ngl {expected_logical}", res.stdout)

    def test_f23_gemma4_shared_asymmetric_kv_and_per_layer_token_embd_cpu(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            # Make per_layer_token_embd.weight huge (~2.0 GiB), while layers + token_embd + output are small (~300 MiB).
            gemma4 = env.write_gguf(
                "gemma4.gguf",
                arch="gemma4",
                name="gemma4-ple",
                layers=6,
                cols=256,
                rows=256,
                swa_window=1024,
                swa_pattern=4,
                shared_kv_layers=2,
                key_length=256,
                key_length_swa=128,
                value_length=256,
                value_length_swa=128,
                per_layer_token_embd=False,
                extra_tensors=[("per_layer_token_embd.weight", [2048, 2097152], 2)],
            )
            env.set_fit_params_script({"model_mib": 256, "context_mib": 128, "compute_mib": 64})
            # 3500 MiB pretend free -> budget ~1452 MiB: plenty for layers+overhead, NOT enough for 2.3 GiB per_layer_token_embd!
            res = run_cli(env, ["plan", str(gemma4), "--ctx", "4096", "--pretend-vram-free", "3500"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Everything fits on the graphics card", res.stdout)
            self.assertIn("6 of 6 layers", res.stdout)

    def test_f23_nextn_mtp_verifies_nextn_tensors_present(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            valid = env.write_gguf("nextn_ok.gguf", arch="deepseek2", name="nextn-ok", layers=6, nextn_predict_layers=1)
            bogus = env.write_gguf(
                "nextn_bad.gguf",
                arch="deepseek2",
                name="nextn-bad",
                layers=6,
                nextn_predict_layers=0,
                extra_kv={"deepseek2.nextn_predict_layers": 1},
            )
            env.write_models(f'[models.ok]\nfile = "{valid}"\nspec-type = "draft-mtp"\nctx = 4096\n')
            r_ok = run_cli(env, ["plan", "ok", "--pretend-vram-free", "10000"])
            self.assertEqual(r_ok.returncode, 0, msg=r_ok.stderr + r_ok.stdout)
            self.assertIn("Multi-token prediction drafting", r_ok.stdout)

            env.write_models(f'[models.bad]\nfile = "{bogus}"\nspec-type = "draft-mtp"\nctx = 4096\n')
            r_bad = run_cli(env, ["plan", "bad", "--pretend-vram-free", "10000"])
            self.assertNotEqual(r_bad.returncode, 0, msg=r_bad.stdout)
            self.assertIn("MTP", r_bad.stderr + r_bad.stdout)

    def test_f23_catalog_spec_draft_type_k_and_opposing_bool_flags(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="cat-flags", layers=4)
            env.write_models(
                "\n".join([
                    "[defaults]",
                    "no-repack = true",
                    "[models.m]",
                    f'file = "{gguf}"',
                    "repack = true",
                    'spec-type = "ngram-simple"',
                    'spec-draft-type-k = "q8_0"',
                    'spec-draft-type-v = "q8_0"',
                    "ctx = 4096",
                ]) + "\n"
            )
            res = run_cli(env, ["plan", "m"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("--repack", res.stdout)
            self.assertNotIn("--no-repack", res.stdout)
            self.assertIn("--spec-draft-type-k q8_0", res.stdout)

    def test_f23_catalog_symlink_followlinks_dedup_and_basename_ignore(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            ext = env.root / "external_models"
            ext.mkdir()
            real_gguf = env.write_gguf(ext / "real-model.gguf", name="real-model", layers=4, ctx_train=32768)
            (env.models / "linked_dir").symlink_to(ext)
            (env.models / "z_dups").mkdir()
            (env.models / "z_dups" / "dup-link.gguf").symlink_to(real_gguf)
            env.write_gguf("sub/ignored-model.gguf", name="ignored-model", layers=4)
            env.write_models(f'folders = ["{env.models}"]\nignore = ["ignored-model.gguf"]\n')
            with ServeProcess(env) as srv:
                code, _, body = http_json(srv.base_url, "/v1/models")
                self.assertEqual(code, 200)
                ids = [m["id"] for m in body["data"]]
                self.assertIn("real-model", ids)
                self.assertNotIn("dup-link", ids)
                self.assertEqual(len([i for i in ids if i in {"real-model", "dup-link"}]), 1, msg=ids)
                self.assertNotIn("ignored-model", ids)

    def test_f23_catalog_filters_lora_adapter_gguf_from_autodiscovery(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.write_gguf("base-chat.gguf", name="base-chat", layers=4)
            env.write_lora("my-adapter.gguf", alpha=16.0, layers=4)
            env.write_models(f'folders = ["{env.models}"]\n')
            with ServeProcess(env) as srv:
                code, _, body = http_json(srv.base_url, "/v1/models")
                self.assertEqual(code, 200)
                ids = [m["id"] for m in body["data"]]
                self.assertIn("base-chat", ids)
                self.assertNotIn("my-adapter", ids)

    def test_f23_catalog_external_lora_planning(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("base.gguf", name="with-lora", layers=4)
            lora = env.write_lora("adapter.gguf", alpha=16.0, layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nlora = "{lora}"\nctx = 4096\n')
            res = run_cli(env, ["plan", "m"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn(f"--lora {lora}", res.stdout)

    def test_f23_launch_no_ui_and_no_deprecated_no_webui(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="noui", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            with ServeProcess(env) as srv:
                self.assertTrue(srv.status()["ready"])
                argv = env.llama_server_calls()[0]["argv"]
                self.assertIn("--no-ui", argv)
                self.assertNotIn("--no-webui", argv)

    def test_f24_probe_cache_key_includes_dev_pci_and_backend_env(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("m.gguf", name="pc-key", layers=4)
            cache_dir = env.runs_dir() / "probe-cache"
            env.set_fit_params_script({"model_mib": 400, "context_mib": 64, "compute_mib": 64})
            r1 = run_cli(env, ["plan", str(gguf), "--ctx", "4096", "--allow-gpu"])
            self.assertEqual(r1.returncode, 0, msg=r1.stderr + r1.stdout)
            files_1 = set(cache_dir.glob("*.json"))
            calls_1 = len(env.fit_params_calls())

            # Change backend runtime env (e.g. RADV_PERFTEST) -> must miss cache and re-probe with new key
            env.set_fit_params_script({"model_mib": 600, "context_mib": 64, "compute_mib": 64})
            r2 = run_cli(
                env,
                ["plan", str(gguf), "--ctx", "4096", "--allow-gpu"],
                extra_env={"RADV_PERFTEST": "aco"},
            )
            self.assertEqual(r2.returncode, 0, msg=r2.stderr + r2.stdout)
            files_2 = set(cache_dir.glob("*.json"))
            self.assertGreater(len(env.fit_params_calls()), calls_1)
            self.assertGreater(len(files_2), len(files_1))

    def test_f24_probe_cache_ttl_and_pruning(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            cache_dir = env.runs_dir() / "probe-cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            stale = cache_dir / "0000000000000000.json"
            stale.write_text(json.dumps({"model": 100, "context": 100, "compute": 100}), encoding="utf-8")
            old_ts = time.time() - 90 * 86400
            os.utime(stale, (old_ts, old_ts))

            gguf = env.write_gguf("m.gguf", name="pc-ttl", layers=4)
            res = run_cli(env, ["plan", str(gguf), "--ctx", "4096"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertFalse(stale.exists(), msg="stale probe-cache entry was not pruned by TTL")

    def test_f24_probe_build_libs_includes_lib64(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.install_llama_build(backends=("vulkan",), use_lib64=True)
            gguf = env.write_gguf("m.gguf", name="lib64-probe", layers=4)
            env.set_fit_params_script({"model_mib": 200, "context_mib": 64, "compute_mib": 64})
            r1 = run_cli(env, ["plan", str(gguf), "--ctx", "4096"])
            self.assertEqual(r1.returncode, 0, msg=r1.stderr + r1.stdout)
            calls_1 = len(env.fit_params_calls())

            # Mutate lib64 shared library -> must invalidate probe cache and re-probe
            lib_so = env.llama_lib / "libllama.so"
            lib_so.write_bytes(b"changed-lib64-content")
            r2 = run_cli(env, ["plan", str(gguf), "--ctx", "4096"])
            self.assertEqual(r2.returncode, 0, msg=r2.stderr + r2.stdout)
            self.assertGreater(len(env.fit_params_calls()), calls_1)

    def test_f24_costs_init_probes_parallelized(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            # SWA model with swa_window=8192 -> bend=8704 (between 4096 and 131072), giving 3 probe lengths.
            # With 0.6s sleep per probe, sequential takes >= 1.8s; parallel takes < 1.35s.
            swa = env.write_gguf("swa.gguf", arch="gemma2", name="swa-par", layers=4, swa_window=8192)
            env.set_fit_params_script({"sleep_s": 0.6, "model_mib": 256, "context_mib": 64, "compute_mib": 64})
            t0 = time.monotonic()
            res = run_cli(env, ["plan", str(swa)])
            elapsed = time.monotonic() - t0
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertGreaterEqual(len(env.fit_params_calls()), 3)
            self.assertLess(elapsed, 1.35, msg=f"Costs.__init__ took {elapsed:.2f}s (expected parallel)")

    def test_f24_picker_judge_parallelized_and_deterministic(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            env.set_meminfo(64 * GiB, 48 * GiB)
            stub_path = env.write_gguf("stub_par.gguf", name="picker-par", layers=4, ctx_train=131072)
            stub_bytes = stub_path.read_bytes()

            class _HFHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args: object) -> None:
                    pass

                def do_GET(self) -> None:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(stub_bytes)))
                    self.end_headers()
                    self.wfile.write(stub_bytes)

            httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HFHandler)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                # 10 picks * 2 probes * 0.25s = 5.0s+ sequentially; parallel finishes well under 3.0s
                env.set_fit_params_script({"sleep_s": 0.25, "model_mib": 256, "context_mib": 64, "compute_mib": 64})
                t0 = time.monotonic()
                res = run_cli(
                    env,
                    ["models"],
                    extra_env={"LODGER_E2E_HTTP_MAP": json.dumps({"https://huggingface.co": f"http://127.0.0.1:{port}"})},
                )
                elapsed = time.monotonic() - t0
                self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
                self.assertLess(elapsed, 3.2, msg=f"picker.judge took {elapsed:.2f}s (expected parallel)")
                idx_first = res.stdout.find("granite-4.2-3b")
                idx_last = res.stdout.find("qwen3.8-27b")
                self.assertGreater(idx_first, -1, msg=res.stdout)
                self.assertGreater(idx_last, idx_first, msg=res.stdout)
            finally:
                httpd.shutdown()
                httpd.server_close()


# ---------------------------------------------------------------------------
# A7: Watchdog router_active (#4), check_device (#5), reserve (#6), reap/SIGINT (#10)
# ---------------------------------------------------------------------------


class TestA7ReserveWatchdogAndLaunch(unittest.TestCase):
    def test_f04_router_active_blocks_gpu_when_active(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            env.write_config({"extras": {"llama_router": True}})
            env.configure_shim("systemctl", is_active_rc=0)
            gguf = env.write_gguf("m.gguf", name="r-block", layers=4)
            res = run_cli(env, ["plan", str(gguf), "--ctx", "4096", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Plan: processor only", res.stdout)
            self.assertIn("llama-router is running", res.stdout)
            self.assertTrue(any("llama-router" in c["argv"] for c in env.shim_calls("systemctl")))

    def test_f04_router_active_ignored_when_extra_disabled(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            env.write_config({"extras": {"llama_router": False}})
            env.configure_shim("systemctl", is_active_rc=0)
            gguf = env.write_gguf("m.gguf", name="r-off", layers=4)
            res = run_cli(env, ["plan", str(gguf), "--ctx", "4096", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Plan: graphics card:", res.stdout)

    def test_f04_router_active_slow_systemctl_times_out_at_start_without_hanging(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            env.write_config({"extras": {"llama_router": True}})
            env.configure_shim("systemctl", sleep_s=1.2, is_active_rc=3)
            gguf = env.write_gguf("m.gguf", name="r-slow", layers=4)
            t0 = time.monotonic()
            res = run_cli(env, ["plan", str(gguf), "--ctx", "4096", "--allow-gpu"])
            elapsed = time.monotonic() - t0
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Plan: processor only", res.stdout)
            self.assertLess(elapsed, 7.5)

    def test_f04_router_active_slow_systemctl_during_serve_does_not_kill_engine(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            env.write_config({"extras": {"llama_router": True}})
            env.configure_shim("systemctl", is_active_rc=3)
            gguf = env.write_gguf("m.gguf", name="r-run", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual(srv.status()["where"], "card")
                env.configure_shim("systemctl", sleep_s=1.2, is_active_rc=3)
                time.sleep(2.4)
                st = srv.status()
                self.assertTrue(st["ready"])
                self.assertEqual(st["where"], "card")

    def test_f04_router_active_missing_systemctl_oserror_handled(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            env.write_config({"extras": {"llama_router": True}})
            # Replace systemctl shim with non-executable file to trigger OSError
            sc = env.shim_bin / "systemctl"
            sc.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(sc, 0o444)
            gguf = env.write_gguf("m.gguf", name="r-oserr", layers=4)
            res = run_cli(env, ["plan", str(gguf), "--ctx", "4096", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Plan: graphics card:", res.stdout)

    def test_f05_check_device_accepts_matching_pci_in_log(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("m.gguf", name="dev-ok", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios(
                [{"device_line": "load_backend: using device Vulkan0 (AMD RX 7800 XT) (0000:03:00.0) - 15000 MiB free"}]
            )
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                time.sleep(0.6)
                st = srv.status()
                self.assertTrue(st["ready"])
                self.assertEqual(st["where"], "card")

    def test_f05_check_device_kills_engine_on_wrong_pci_in_log(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("m.gguf", name="dev-badlog", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios(
                [
                    {"device_line": "load_backend: using device Vulkan0 (Wrong GPU) (0000:11:00.0) - 8000 MiB free"},
                    {"device_line": ""},
                ]
            )
            with ServeProcess(env, ["--allow-gpu"], wait_ready=False) as srv:
                ok = _poll_until(
                    lambda: "STOPPING THE MODEL" in srv.log_text() and "0000:11:00.0" in srv.log_text(),
                    timeout=10.0,
                )
                self.assertTrue(ok, msg=srv.log_text())
                self.assertNotEqual(srv.status()["where"], "card")

    def test_f05_check_device_kills_engine_on_wrong_pci_via_fdinfo(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("m.gguf", name="dev-fd", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios(
                [
                    {
                        "device_line": "",
                        "fdinfo": {
                            "dri_node": "/dev/dri/renderD129",
                            "kv": {
                                "drm-driver": "amdgpu",
                                "drm-pdev": "0000:11:00.0",
                                "drm-client-id": "77",
                                "drm-resident-vram": "512 MiB",
                            },
                        },
                    },
                    {"device_line": ""},
                ]
            )
            with ServeProcess(env, ["--allow-gpu"], wait_ready=False) as srv:
                ok = _poll_until(
                    lambda: "STOPPING THE MODEL" in srv.log_text() and "0000:11:00.0" in srv.log_text(),
                    timeout=10.0,
                )
                self.assertTrue(ok, msg=srv.log_text())
                self.assertNotEqual(srv.status()["where"], "card")

    def test_f05_check_device_kills_cpu_only_engine_using_gpu_fdinfo(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="dev-cpu-bad", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios(
                [
                    {
                        "fdinfo": {
                            "dri_node": "/dev/dri/renderD128",
                            "kv": {
                                "drm-driver": "amdgpu",
                                "drm-pdev": "0000:03:00.0",
                                "drm-client-id": "78",
                                "drm-resident-vram": "512 MiB",
                            },
                        }
                    },
                    {},
                ]
            )
            with ServeProcess(env, wait_ready=False) as srv:
                ok = _poll_until(
                    lambda: "meant to run on the processor only" in srv.log_text(),
                    timeout=10.0,
                )
                self.assertTrue(ok, msg=srv.log_text())

    def test_f05_check_device_incremental_read_handles_large_log_cleanly(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("m.gguf", name="dev-biglog", layers=4)
            big_stderr = ("info: loading model weights...\n" * 45000)
            env.set_llama_cli_script({"stderr": big_stderr, "sleep_s": 0.4})
            res = run_cli(env, ["run", str(gguf), "--ctx", "4096", "--allow-gpu", "--prompt", "hi"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)

    def test_f06_disjoint_windows_resist_single_minute_vram_spike(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            base_min = int(time.time() // 60) - 105
            notes = {base_min + i: [500 * MiB, 500 * MiB] for i in range(100)}
            # Single-minute spike of +3000 MiB in only 1 of 10 disjoint 10-min windows
            notes[base_min + 25] = [500 * MiB, 3500 * MiB]
            _seed_desktop_notes(env, "0000:03:00.0", notes)
            gguf = env.write_gguf("m.gguf", name="res-spike", layers=4)
            res = run_cli(env, ["plan", str(gguf), "--ctx", "4096"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertNotIn("Desktop reserve:", res.stdout)
            self.assertIn("Kept back: 2.0 GiB of graphics memory for the desktop", res.stdout)

    def test_f06_sustained_rises_across_windows_increase_reserve(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            base_min = int(time.time() // 60) - 105
            notes = {base_min + i: [500 * MiB, 3100 * MiB] for i in range(100)}
            _seed_desktop_notes(env, "0000:03:00.0", notes)
            gguf = env.write_gguf("m.gguf", name="res-sustained", layers=4)
            res = run_cli(env, ["plan", str(gguf), "--ctx", "4096"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("Desktop reserve:", res.stdout)
            keep_gib = _parse_plan_gib(res.stdout, r"Kept back: ([0-9.]+) GiB of graphics memory for the desktop")
            self.assertIsNotNone(keep_gib, msg=res.stdout)
            assert keep_gib is not None
            self.assertGreater(keep_gib, 2.2)

    def test_f06_deleted_desktop_json_invalidates_cache_in_live_serve(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            base_min = int(time.time() // 60) - 105
            notes = {base_min + i: [500 * MiB, 3100 * MiB] for i in range(100)}
            notes_path = _seed_desktop_notes(env, "0000:03:00.0", notes)
            gguf = env.write_gguf("m.gguf", name="res-del", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                p1 = json.loads((_latest_run_dir(env) / "plan.json").read_text(encoding="utf-8"))
                self.assertGreater(p1["keep"], 2 * GiB)
                notes_path.unlink()
                code, _, _ = http_json(srv.base_url, "/lodger/move", body={})
                self.assertEqual(code, 200)
                ok = _poll_until(lambda: srv.status()["where"] == "processor" and srv.status()["ready"], timeout=10.0)
                self.assertTrue(ok, msg=srv.log_text())
                p2 = json.loads((_latest_run_dir(env) / "plan.json").read_text(encoding="utf-8"))
                self.assertEqual(p2["keep"], 2 * GiB)

    def test_f06_reserve_handles_zero_vram_total_cleanly(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            vtot = env.sysroot / "sys" / "bus" / "pci" / "devices" / "0000:03:00.0" / "mem_info_vram_total"
            vtot.write_text("0\n", encoding="utf-8")
            gguf = env.write_gguf("m.gguf", name="res-zero", layers=4)
            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr + doc.stdout)
            res = run_cli(env, ["plan", str(gguf), "--cpu-only", "--ctx", "4096"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)

    def test_f06_serve_writes_desktop_json_without_stray_tmp_files(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 700 * MiB)
            gguf = env.write_gguf("m.gguf", name="res-note", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual(srv.status()["where"], "card")
                ok = _poll_until(lambda: bool(env.read_desktop_reserve("0000:03:00.0")), timeout=12.5, interval=0.3)
                self.assertTrue(ok, msg=srv.log_text())
            data = env.read_desktop_reserve("0000:03:00.0")
            self.assertTrue(data)
            for k, v in data.items():
                self.assertTrue(str(k).isdigit())
                self.assertIn(len(v), (2, 3))
                self.assertLessEqual(v[0], v[1])
                if len(v) == 3:
                    self.assertGreaterEqual(v[2], 0)
            self.assertEqual(list(env.runs_dir().glob("desktop-*.tmp")), [])

    def test_f10_run_reaps_orphan_none_fence_process_before_planning(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="reap-none", layers=4)
            orphan_env = dict(env.env)
            orphan_env["LODGER_FENCE_NAME"] = "lodger-999999-1"
            orphan = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                env=orphan_env,
                start_new_session=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                res = run_cli(env, ["run", str(gguf), "--cpu-only", "--ctx", "4096", "--prompt", "hi"])
                self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
                self.assertIn("cleaned up: stopped a model lodger 999999 left running (process lodger-999999-1)", res.stdout)
                rc = orphan.wait(timeout=3.0)
                self.assertNotEqual(rc, 0)
            finally:
                if orphan.poll() is None:
                    orphan.kill()
                    orphan.wait(timeout=3.0)

    def test_f10_run_reaps_orphan_systemd_unit_via_systemctl_shim(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="reap-sd", layers=4)
            env.configure_shim(
                "systemctl",
                rules=[
                    {
                        "contains": "list-units",
                        "stdout": "lodger-999999-1.service loaded active running fake orphan\n",
                        "returncode": 0,
                    }
                ],
            )
            res = run_cli(env, ["run", str(gguf), "--cpu-only", "--ctx", "4096", "--prompt", "hi"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("cleaned up: stopped a model lodger 999999 left running (systemd lodger-999999-1)", res.stdout)
            sc_calls = env.shim_calls("systemctl")
            self.assertTrue(any(c["argv"][-3:] == ["kill", "-s", "KILL"] or "lodger-999999-1.service" in c["argv"] for c in sc_calls))
            self.assertTrue(any("stop" in c["argv"] and "lodger-999999-1.service" in c["argv"] for c in sc_calls))

    def test_f10_run_does_not_reap_live_serve_process(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="reap-live", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            with ServeProcess(env) as srv:
                st1 = srv.status()
                self.assertTrue(st1["ready"])
                res = run_cli(env, ["run", str(gguf), "--cpu-only", "--ctx", "4096", "--prompt", "hi"])
                self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
                self.assertNotIn("cleaned up:", res.stdout)
                st2 = srv.status()
                self.assertTrue(st2["ready"])

    def test_f10_run_sigint_clean_exit_and_stops_child(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="sigint-run", layers=4)
            env.set_llama_cli_script({"sleep_s": 20.0})
            proc = subprocess.Popen(
                [sys.executable, str(Path(env.env["PYTHONPATH"].split(":")[1]) / "bin" / "lodger"),
                 "run", str(gguf), "--cpu-only", "--ctx", "4096", "--prompt", "hi"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env.env,
            )
            try:
                self.assertTrue(_poll_until(lambda: bool(env.llama_cli_calls()), timeout=6.0, interval=0.1))
                cli_pid = int(env.llama_cli_calls()[0]["pid"])
                proc.send_signal(signal.SIGINT)
                out, err = proc.communicate(timeout=6.0)
                self.assertEqual(proc.returncode, 1, msg=err + out)
                self.assertNotIn("Traceback", err)
                res_json = json.loads((_latest_run_dir(env) / "result.json").read_text(encoding="utf-8"))
                self.assertEqual(res_json["stopped_by_watchdog"], "you pressed Ctrl+C")
                with self.assertRaises(OSError) as ctx:
                    os.kill(cli_pid, 0)
                self.assertEqual(ctx.exception.errno, errno.ESRCH)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate(timeout=3.0)

    def test_f10_run_sigint_interactive_pty_clean_exit(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            gguf = env.write_gguf("m.gguf", name="sigint-pty", layers=4)
            env.set_llama_cli_script({"sleep_s": 20.0})
            master_fd, slave_fd = pty.openpty()
            proc = subprocess.Popen(
                [sys.executable, str(Path(env.env["PYTHONPATH"].split(":")[1]) / "bin" / "lodger"),
                 "run", str(gguf), "--cpu-only", "--ctx", "4096"],
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                env=env.env,
                start_new_session=True,
            )
            os.close(slave_fd)
            try:
                self.assertTrue(_poll_until(lambda: bool(env.llama_cli_calls()), timeout=6.0, interval=0.1))
                cli_pid = int(env.llama_cli_calls()[0]["pid"])
                proc.send_signal(signal.SIGINT)
                rc = proc.wait(timeout=6.0)
                self.assertEqual(rc, 1)
                res_json = json.loads((_latest_run_dir(env) / "result.json").read_text(encoding="utf-8"))
                self.assertEqual(res_json["stopped_by_watchdog"], "you pressed Ctrl+C")
                with self.assertRaises(OSError) as ctx:
                    os.kill(cli_pid, 0)
                self.assertEqual(ctx.exception.errno, errno.ESRCH)
            finally:
                with os.fdopen(master_fd, "rb", closefd=True) as mf:
                    try:
                        while select.select([mf], [], [], 0.05)[0]:
                            if not os.read(mf.fileno(), 4096):
                                break
                    except OSError:
                        pass
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=3.0)


# ---------------------------------------------------------------------------
# A8: fdinfo (#12), Neighbors (#13), Fence & active_file (#14)
# ---------------------------------------------------------------------------


class TestA8FdinfoNeighborsAndFence(unittest.TestCase):
    def test_f12_fdinfo_gfx_engine_busy_triggers_neighbor_eviction(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("m.gguf", name="fd-gfx", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            with ServeProcess(env, ["--allow-gpu"], extra_env={"LODGER_BUSY_FRAC": "0.25"}) as srv:
                self.assertEqual(srv.status()["where"], "card")
                ns = 0
                env.add_proc_fdinfo(
                    88001,
                    7,
                    "renderD128",
                    {"drm-driver": "amdgpu", "drm-pdev": "0000:03:00.0", "drm-client-id": "501", "drm-engine-gfx": "0 ns"},
                    comm="game",
                )
                deadline = time.monotonic() + 10.0
                evicted = False
                while time.monotonic() < deadline:
                    time.sleep(0.35)
                    ns += 280_000_000
                    env.add_proc_fdinfo(
                        88001,
                        7,
                        "renderD128",
                        {"drm-driver": "amdgpu", "drm-pdev": "0000:03:00.0", "drm-client-id": "501", "drm-engine-gfx": f"{ns} ns"},
                        comm="game",
                    )
                    if srv.status()["where"] != "card":
                        evicted = True
                        break
                self.assertTrue(evicted, msg=srv.log_text())
                self.assertIn("game", srv.log_text())

    def test_f12_fdinfo_compute_engine_busy_when_gfx_idle_triggers_eviction(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("m.gguf", name="fd-comp", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            with ServeProcess(env, ["--allow-gpu"], extra_env={"LODGER_BUSY_FRAC": "0.25"}) as srv:
                self.assertEqual(srv.status()["where"], "card")
                ns = 0
                kv = {
                    "drm-driver": "amdgpu",
                    "drm-pdev": "0000:03:00.0",
                    "drm-client-id": "502",
                    "drm-engine-gfx": "0 ns",
                    "drm-engine-compute": "0 ns",
                }
                env.add_proc_fdinfo(88002, 7, "renderD128", kv, comm="blender")
                deadline = time.monotonic() + 10.0
                evicted = False
                while time.monotonic() < deadline:
                    time.sleep(0.35)
                    ns += 280_000_000
                    kv["drm-engine-compute"] = f"{ns} ns"
                    env.add_proc_fdinfo(88002, 7, "renderD128", kv, comm="blender")
                    if srv.status()["where"] != "card":
                        evicted = True
                        break
                self.assertTrue(evicted, msg=srv.log_text())
                self.assertIn("blender", srv.log_text())

    def test_f12_fdinfo_ignores_drm_engine_capacity_lines(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("m.gguf", name="fd-cap", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            with ServeProcess(env, ["--allow-gpu"], extra_env={"LODGER_BUSY_FRAC": "0.25"}) as srv:
                self.assertEqual(srv.status()["where"], "card")
                cap = 1_000_000_000
                for _ in range(10):
                    cap += 500_000_000
                    env.add_proc_fdinfo(
                        88003,
                        7,
                        "renderD128",
                        {
                            "drm-driver": "amdgpu",
                            "drm-pdev": "0000:03:00.0",
                            "drm-client-id": "503",
                            "drm-engine-gfx": "0 ns",
                            "drm-engine-capacity-gfx": str(cap),
                            "drm-engine-capacity-compute": str(cap),
                        },
                        comm="capapp",
                    )
                    time.sleep(0.35)
                self.assertEqual(srv.status()["where"], "card", msg=srv.log_text())

    def test_f12_fdinfo_ignores_video_copy_engines_when_3d_compute_idle(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("m.gguf", name="fd-vid", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            with ServeProcess(env, ["--allow-gpu"], extra_env={"LODGER_BUSY_FRAC": "0.25"}) as srv:
                self.assertEqual(srv.status()["where"], "card")
                ns = 0
                for _ in range(10):
                    ns += 300_000_000
                    env.add_proc_fdinfo(
                        88004,
                        7,
                        "renderD128",
                        {
                            "drm-driver": "amdgpu",
                            "drm-pdev": "0000:03:00.0",
                            "drm-client-id": "504",
                            "drm-engine-gfx": "0 ns",
                            "drm-engine-compute": "0 ns",
                            "drm-engine-dec": f"{ns} ns",
                            "drm-engine-enc": f"{ns} ns",
                            "drm-engine-sdma_0": f"{ns} ns",
                        },
                        comm="videoplayer",
                    )
                    time.sleep(0.35)
                self.assertEqual(srv.status()["where"], "card", msg=srv.log_text())

    def test_f12_fdinfo_xe_cycles_per_engine_triggers_eviction(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("m.gguf", name="fd-xe", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            with ServeProcess(env, ["--allow-gpu"], extra_env={"LODGER_BUSY_FRAC": "0.25"}) as srv:
                self.assertEqual(srv.status()["where"], "card")
                busy_cyc = 0
                tot_cyc = 1000
                env.add_proc_fdinfo(
                    88005,
                    7,
                    "renderD128",
                    {
                        "drm-driver": "xe",
                        "drm-pdev": "0000:03:00.0",
                        "drm-client-id": "505",
                        "drm-cycles-rcs": str(busy_cyc),
                        "drm-total-cycles-rcs": str(tot_cyc),
                        "drm-engine-capacity-vcs": "2",
                    },
                    comm="xegame",
                )
                deadline = time.monotonic() + 10.0
                evicted = False
                while time.monotonic() < deadline:
                    time.sleep(0.35)
                    busy_cyc += 800
                    tot_cyc += 1000
                    env.add_proc_fdinfo(
                        88005,
                        7,
                        "renderD128",
                        {
                            "drm-driver": "xe",
                            "drm-pdev": "0000:03:00.0",
                            "drm-client-id": "505",
                            "drm-cycles-rcs": str(busy_cyc),
                            "drm-total-cycles-rcs": str(tot_cyc),
                            "drm-engine-capacity-vcs": "2",
                        },
                        comm="xegame",
                    )
                    if srv.status()["where"] != "card":
                        evicted = True
                        break
                self.assertTrue(evicted, msg=srv.log_text())
                self.assertIn("xegame", srv.log_text())

    def test_f13_neighbors_prunes_exited_app_from_busy_since(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("m.gguf", name="nb-prune", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            with ServeProcess(env, ["--allow-gpu"], extra_env={"LODGER_BUSY_FRAC": "0.25"}) as srv:
                self.assertEqual(srv.status()["where"], "card")
                ns = 0
                for _ in range(5):
                    ns += 300_000_000
                    env.add_proc_fdinfo(
                        88101,
                        7,
                        "renderD128",
                        {"drm-driver": "amdgpu", "drm-pdev": "0000:03:00.0", "drm-client-id": "601", "drm-engine-gfx": f"{ns} ns"},
                        comm="briefapp",
                    )
                    time.sleep(0.35)
                self.assertEqual(srv.status()["where"], "card")
                # Remove exited PID so busy_since["briefapp"] is pruned, wait past BUSY_SECONDS, then respawn idle
                shutil.rmtree(env.sysroot / "proc" / "88101")
                time.sleep(2.2)
                env.add_proc_fdinfo(
                    88102,
                    7,
                    "renderD128",
                    {"drm-driver": "amdgpu", "drm-pdev": "0000:03:00.0", "drm-client-id": "602", "drm-engine-gfx": "0 ns"},
                    comm="briefapp",
                )
                time.sleep(1.2)
                self.assertEqual(srv.status()["where"], "card", msg=srv.log_text())

    def test_f13_neighbors_handles_multi_pid_exit_negative_deltas(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("m.gguf", name="nb-neg", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            with ServeProcess(env, ["--allow-gpu"], extra_env={"LODGER_BUSY_FRAC": "0.25"}) as srv:
                self.assertEqual(srv.status()["where"], "card")
                cg = "0::/user.slice/user-1000.slice/app-multi.scope"
                env.add_proc_fdinfo(
                    88201,
                    7,
                    "renderD128",
                    {"drm-driver": "amdgpu", "drm-pdev": "0000:03:00.0", "drm-client-id": "610", "drm-engine-gfx": "5000000000 ns"},
                    comm="worker1",
                    cgroup=cg,
                )
                env.add_proc_fdinfo(
                    88202,
                    7,
                    "renderD128",
                    {"drm-driver": "amdgpu", "drm-pdev": "0000:03:00.0", "drm-client-id": "611", "drm-engine-gfx": "1000000000 ns"},
                    comm="worker2",
                    cgroup=cg,
                )
                time.sleep(1.6)
                # PID 88201 exits -> app's cumulative busy_ns drops from 6e9 to 1e9 (negative delta)
                shutil.rmtree(env.sysroot / "proc" / "88201")
                time.sleep(1.8)
                self.assertEqual(srv.status()["where"], "card", msg=srv.log_text())
                self.assertFalse((_latest_serve_dir(env) / "monitor-errors.log").exists())

    def test_f13_neighbors_unseen_gpu_busy_percent_triggers_eviction(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("m.gguf", name="nb-unseen-busy", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios(
                [
                    {
                        "fdinfo": {
                            "dri_node": "/dev/dri/renderD128",
                            "kv": {
                                "drm-driver": "amdgpu",
                                "drm-pdev": "0000:03:00.0",
                                "drm-client-id": "1",
                                "drm-engine-gfx": "0 ns",
                                "drm-resident-vram": "512 MiB",
                            },
                        }
                    },
                    {},
                ]
            )
            with ServeProcess(env, ["--allow-gpu"], extra_env={"LODGER_BUSY_FRAC": "0.25"}) as srv:
                self.assertEqual(srv.status()["where"], "card")
                env.set_gpu_busy("0000:03:00.0", 85)
                ok = _poll_until(lambda: srv.status()["where"] == "processor", timeout=10.0)
                self.assertTrue(ok, msg=srv.log_text())
                self.assertIn("app lodger can't look into", srv.log_text())

    def test_f13_neighbors_unseen_clears_when_our_model_is_busy(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 512 * MiB)
            gguf = env.write_gguf("m.gguf", name="nb-ours-busy", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios(
                [
                    {
                        "fdinfo": {
                            "dri_node": "/dev/dri/renderD128",
                            "kv": {
                                "drm-driver": "amdgpu",
                                "drm-pdev": "0000:03:00.0",
                                "drm-client-id": "1",
                                "drm-engine-gfx": "0 ns",
                                "drm-resident-vram": "512 MiB",
                            },
                        }
                    }
                ]
            )
            with ServeProcess(env, ["--allow-gpu"], extra_env={"LODGER_BUSY_FRAC": "0.25"}) as srv:
                self.assertEqual(srv.status()["where"], "card")
                srv_pid = int(env.llama_server_calls()[0]["pid"])
                fdinfo_p = env.sysroot / "proc" / str(srv_pid) / "fdinfo" / "900"
                env.set_gpu_busy("0000:03:00.0", 80)
                ns = 0
                for _ in range(14):
                    time.sleep(0.3)
                    ns += 240_000_000  # 80% busy on our own engine -> ours >= OURS_QUIET (0.10)
                    fdinfo_p.write_text(
                        f"drm-driver:\tamdgpu\ndrm-pdev:\t0000:03:00.0\ndrm-client-id:\t1\n"
                        f"drm-engine-gfx:\t{ns} ns\ndrm-resident-vram:\t512 MiB\n",
                        encoding="utf-8",
                    )
                self.assertEqual(srv.status()["where"], "card", msg=srv.log_text())

    def test_f13_neighbors_unseen_vram_growth_triggers_eviction(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.set_vram_used("0000:03:00.0", 1500 * MiB)
            gguf = env.write_gguf("m.gguf", name="nb-unseen-mem", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios(
                [
                    {
                        "fdinfo": {
                            "dri_node": "/dev/dri/renderD128",
                            "kv": {
                                "drm-driver": "amdgpu",
                                "drm-pdev": "0000:03:00.0",
                                "drm-client-id": "1",
                                "drm-engine-gfx": "0 ns",
                                "drm-resident-vram": "512 MiB",
                            },
                        }
                    },
                    {},
                ]
            )
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual(srv.status()["where"], "card")
                time.sleep(2.5)
                env.set_vram_used("0000:03:00.0", 3200 * MiB)
                ok = _poll_until(lambda: srv.status()["where"] == "processor", timeout=10.0)
                self.assertTrue(ok, msg=srv.log_text())
                self.assertIn("app lodger can't look into", srv.log_text())

    def test_f14_none_fence_uses_setpriv_and_sets_oom_nice_props(self) -> None:
        with IsolatedEnv(profile="desktop-amd", fence_mode="none") as env:
            gguf = env.write_gguf("m.gguf", name="fence-none", layers=4)
            res = run_cli(env, ["run", str(gguf), "--cpu-only", "--ctx", "4096", "--prompt", "hi"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertIn("NO HARD MEMORY FENCE", res.stdout)
            plan_data = json.loads((_latest_run_dir(env) / "plan.json").read_text(encoding="utf-8"))
            self.assertEqual(plan_data["fence"], "none")
            self.assertEqual(plan_data["cgroup"]["OOMScoreAdjust"], "1000")
            self.assertEqual(plan_data["cgroup"]["Nice"], "10")
            self.assertEqual(plan_data["cgroup"]["LimitCORE"], "0")
            sp_calls = env.shim_calls("setpriv")
            self.assertTrue(any("--pdeathsig" in c["argv"] for c in sp_calls))

    def test_f14_none_fence_pids_tracks_grandchild_after_leader_exits(self) -> None:
        with IsolatedEnv(profile="desktop-amd", fence_mode="none") as env:
            gguf = env.write_gguf("m.gguf", name="fence-group", layers=4)
            pid_file = env.fake_state / "grandchild.pid"
            # Replace fake llama-cli in this isolated env to fork a background grandchild in same pgid and exit 0.
            cli_path = env.llama_bin / "llama-cli"
            cli_path.write_text(
                "#!/usr/bin/env python3\n"
                "import os, subprocess, sys\n"
                f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=False)\n"
                f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
                "print('\\n> ok\\n[ 10.0 t/s ]')\n"
                "sys.exit(0)\n",
                encoding="utf-8",
            )
            os.chmod(cli_path, 0o755)
            res = run_cli(env, ["run", str(gguf), "--cpu-only", "--ctx", "4096", "--prompt", "hi"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertTrue(pid_file.exists())
            gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
            try:
                os.kill(gc_pid, 0)
            except OSError as ex:
                self.assertEqual(ex.errno, errno.ESRCH)
            else:
                try:
                    stat = Path(f"/proc/{gc_pid}/stat").read_text(encoding="utf-8")
                    state = stat.rsplit(")", 1)[1].split()[0]
                except (OSError, IndexError):
                    state = "X"
                if state not in ("Z", "X"):
                    os.kill(gc_pid, signal.SIGKILL)
                    self.fail(f"grandchild {gc_pid} leaked after leader exited under none fence")

    def test_f14_none_fence_interactive_pty_runs_and_cleans_up(self) -> None:
        with IsolatedEnv(profile="desktop-amd", fence_mode="none") as env:
            gguf = env.write_gguf("m.gguf", name="fence-pty", layers=4)
            master_fd, slave_fd = pty.openpty()
            proc = subprocess.Popen(
                [sys.executable, str(Path(env.env["PYTHONPATH"].split(":")[1]) / "bin" / "lodger"),
                 "run", str(gguf), "--cpu-only", "--ctx", "4096"],
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                env=env.env,
                start_new_session=True,
            )
            os.close(slave_fd)
            try:
                rc = proc.wait(timeout=10.0)
                self.assertEqual(rc, 0)
                self.assertTrue((_latest_run_dir(env) / "result.json").exists())
            finally:
                with os.fdopen(master_fd, "rb", closefd=True) as mf:
                    try:
                        while select.select([mf], [], [], 0.05)[0]:
                            if not os.read(mf.fileno(), 4096):
                                break
                    except OSError:
                        pass
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=3.0)

    def test_f14_systemd_fence_invokes_systemd_run_with_props(self) -> None:
        with IsolatedEnv(profile="desktop-amd", fence_mode="systemd") as env:
            env.configure_shim("systemd-run", exec_cmd=True)
            env.configure_shim("systemctl", system_running="running", returncode=0)
            gguf = env.write_gguf("m.gguf", name="fence-sd", layers=4)
            res = run_cli(env, ["run", str(gguf), "--cpu-only", "--ctx", "4096", "--prompt", "hi"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            plan_data = json.loads((_latest_run_dir(env) / "plan.json").read_text(encoding="utf-8"))
            self.assertEqual(plan_data["fence"], "systemd")
            sr_calls = env.shim_calls("systemd-run")
            self.assertTrue(sr_calls)
            joined = " ".join(sr_calls[-1]["argv"])
            self.assertIn("--user", joined)
            self.assertIn("--property=MemoryMax=", joined)
            self.assertIn("--property=PrivateDevices=yes", joined)

    def test_f14_host_cgroup_limit_counts_clean_inactive_file_in_meminfo(self) -> None:
        with IsolatedEnv(profile="desktop-amd", fence_mode="none") as env:
            env.set_meminfo(32 * GiB, 24 * GiB)
            (env.sysroot / "proc" / "self").mkdir(parents=True, exist_ok=True)
            (env.sysroot / "proc" / "self" / "cgroup").write_text(
                "0::/user.slice/user-1000.slice/session-1.scope\n",
                encoding="utf-8",
            )
            cg_dir = env.sysroot / "sys" / "fs" / "cgroup"
            cg_dir.mkdir(parents=True, exist_ok=True)
            (cg_dir / "cgroup.controllers").write_text("memory cpu io\n", encoding="utf-8")
            user_slice = cg_dir / "user.slice"
            user_slice.mkdir(parents=True, exist_ok=True)
            (user_slice / "memory.max").write_text(f"{8 * GiB}\n", encoding="utf-8")
            (user_slice / "memory.current").write_text(f"{6 * GiB}\n", encoding="utf-8")
            (user_slice / "memory.stat").write_text(
                f"inactive_file {3584 * MiB}\nfile_dirty {512 * MiB}\nactive_file {2 * GiB}\n",
                encoding="utf-8",
            )
            gguf = env.write_gguf("m.gguf", name="cg-active", layers=4)
            res = run_cli(env, ["plan", str(gguf), "--cpu-only", "--ctx", "4096"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            # left = 8 - 6 + (3.5 - 0.5) = 5.0 GiB (excludes active_file and subtracts file_dirty)
            ram_gib = _parse_plan_gib(res.stdout, r"([0-9.]+) GiB RAM\.")
            self.assertIsNotNone(ram_gib, msg=res.stdout)
            assert ram_gib is not None
            self.assertAlmostEqual(ram_gib, 5.0, delta=0.1)

            # With only active_file (3.5 GiB) and little inactive_file (0.5 GiB), left = 2.5 GiB -> refused
            (user_slice / "memory.stat").write_text(
                f"inactive_file {512 * MiB}\nactive_file {3584 * MiB}\n",
                encoding="utf-8",
            )
            res_refused = run_cli(env, ["plan", str(gguf), "--cpu-only", "--ctx", "4096"])
            self.assertNotEqual(res_refused.returncode, 0, msg=res_refused.stdout)
            ram_refused = _parse_plan_gib(res_refused.stdout, r"([0-9.]+) GiB RAM\.")
            self.assertIsNotNone(ram_refused, msg=res_refused.stdout)
            assert ram_refused is not None
            self.assertAlmostEqual(ram_refused, 2.5, delta=0.1)


if __name__ == "__main__":
    unittest.main()
