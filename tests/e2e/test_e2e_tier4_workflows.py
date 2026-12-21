"""Tier 4 opaque-box E2E tests: 32 real-world multi-step workflows across all hardware profiles."""
from __future__ import annotations

import contextlib
import hashlib
import http.server
import io
import json
import os
import re
import shlex
import shutil
import socket
import sys
import tarfile
import threading
import time
import unittest
from datetime import datetime
from pathlib import Path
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

KiB = 1024
MiB = 1 << 20
GiB = 1 << 30


def _poll_until(pred: Callable[[], Any], *, timeout: float = 15.0, interval: float = 0.2, msg: str = "") -> Any:
    deadline = time.monotonic() + timeout
    last_val: Any = None
    while time.monotonic() < deadline:
        last_val = pred()
        if last_val:
            return last_val
        time.sleep(interval)
    raise AssertionError(f"Timed out after {timeout}s waiting for condition" + (f" ({msg})" if msg else "") + f"; last={last_val!r}")


def _collect_sse_text(events: list[tuple[str | None, str]]) -> str:
    parts: list[str] = []
    for ev_name, data in events:
        if ev_name is None and data != "[DONE]" and "choices" in data:
            with contextlib.suppress(ValueError):
                obj = json.loads(data)
                delta = (obj.get("choices") or [{}])[0].get("delta") or {}
                if delta.get("content"):
                    parts.append(delta["content"])
    return "".join(parts)


def _allocate_dual_stack_port() -> int:
    for _ in range(30):
        port = allocate_port(ipv6=True)
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s4:
                s4.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s4.bind(("127.0.0.1", port))
            return port
        except OSError:
            continue
    return allocate_port(ipv6=False)


def _install_stateful_systemctl(env: IsolatedEnv, initial_units: dict[str, dict[str, Any]] | None = None) -> Path:
    units_path = env.fake_state / "systemd_units.json"
    units_path.write_text(json.dumps(initial_units or {}), encoding="utf-8")
    script = env.shim_bin / "systemctl"
    code = f"""#!/usr/bin/env python3
import fcntl
import json
import os
import sys
import time

STATE_DIR = os.environ.get("LODGER_FAKE_LLAMA_DIR", "")
UNITS_PATH = {str(units_path)!r}

def _log(argv):
    if not STATE_DIR:
        return
    p = os.path.join(STATE_DIR, "shims.jsonl")
    with open(p, "a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.write(json.dumps({{"name": "systemctl", "argv": argv, "ts": time.time(), "pid": os.getpid()}}) + "\\n")
        f.flush()
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)

def _load():
    try:
        with open(UNITS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {{}}

def _save(data):
    with open(UNITS_PATH, "w", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        json.dump(data, f)
        f.flush()
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)

def main():
    argv = sys.argv[1:]
    _log(argv)
    units = _load()
    unit = next((a for a in reversed(argv) if not a.startswith("-") and a not in (
        "is-system-running", "daemon-reload", "is-active", "is-enabled", "show", "stop", "start", "restart", "enable", "disable"
    )), "lodger.service")
    u = units.setdefault(unit, {{"active": False, "enabled": False, "cgroup": ""}})
    if "is-system-running" in argv:
        print("running")
        return 0
    if "daemon-reload" in argv:
        return 0
    if "stop" in argv:
        u["active"] = False
        _save(units)
        return 0
    if "start" in argv or "restart" in argv:
        u["active"] = True
        _save(units)
        return 0
    if "enable" in argv:
        u["enabled"] = True
        if "--now" in argv:
            u["active"] = True
        _save(units)
        return 0
    if "disable" in argv:
        u["enabled"] = False
        if "--now" in argv:
            u["active"] = False
        _save(units)
        return 0
    if "is-active" in argv:
        active = bool(u.get("active"))
        if "-q" not in argv and "--quiet" not in argv:
            print("active" if active else "inactive")
        return 0 if active else 3
    if "is-enabled" in argv:
        en = bool(u.get("enabled"))
        print("enabled" if en else "disabled")
        return 0 if en else 1
    if "show" in argv:
        prop = argv[argv.index("-P") + 1] if "-P" in argv and argv.index("-P") + 1 < len(argv) else ""
        if prop == "ControlGroup":
            print(u.get("cgroup", ""))
        elif prop == "ActiveState,UnitFileState":
            print(("active" if u.get("active") else "inactive") + "\\n" + ("enabled" if u.get("enabled") else "disabled"))
        elif prop == "FragmentPath":
            print(u.get("fragment", ""))
        elif prop == "ExecStart":
            print(u.get("exec_start", ""))
        else:
            print("")
        return 0
    return 0

if __name__ == "__main__":
    sys.exit(main())
"""
    script.write_text(code, encoding="utf-8")
    os.chmod(script, 0o755)
    return units_path


def _add_fake_proc(env: IsolatedEnv, pid: int, *, comm: str, cgroup: str) -> Path:
    proc_p = env.sysroot / "proc" / str(pid)
    proc_p.mkdir(parents=True, exist_ok=True)
    (proc_p / "comm").write_text(f"{comm}\n", encoding="utf-8")
    (proc_p / "cgroup").write_text(f"{cgroup}\n", encoding="utf-8")
    (proc_p / "status").write_text(f"Name:\t{comm}\nUid:\t{os.getuid()}\t{os.getuid()}\t{os.getuid()}\t{os.getuid()}\n", encoding="utf-8")
    (proc_p / "stat").write_text(f"{pid} ({comm}) S 1 {pid} {pid} 0 -1 0 0 0 0 0 0 0 0 20 0 1 0 1 0 0\n", encoding="utf-8")
    return proc_p


class Tier4RealWorldWorkflowTests(unittest.TestCase):
    # ---- Workflows #1-#12: Desktop-AMD & Core Operations ----

    def test_wf01_desktop_amd_vulkan_daily_workflow(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            env.set_vram_used("0000:03:00.0", 1 * GiB)
            env.set_gpu_busy("0000:03:00.0", 0)
            gguf = env.write_gguf("qwen3.8.gguf", arch="qwen3", name="qwen3.8", layers=8, cols=1024, rows=1024, quant_type=2)
            mmproj = env.write_mmproj("qwen3.8-mmproj.gguf")
            env.write_models(
                '[models."qwen3.8"]\n'
                f'file = "{gguf}"\n'
                f'mmproj = "{mmproj}"\n'
                "ctx = 32768\n"
            )
            env.set_llama_server_scenarios([
                {
                    "fdinfo": {
                        "fd": 900,
                        "dri_node": "/dev/dri/renderD128",
                        "kv": {
                            "drm-driver": "amdgpu",
                            "drm-pdev": "0000:03:00.0",
                            "drm-client-id": "77",
                            "drm-resident-vram": str(1 * GiB),
                            "drm-resident-gtt": "0",
                            "drm-engine-gfx": "1000000",
                        },
                    },
                    "responses": [{"chunks": ["Vision ", "ok"]}],
                }
            ])

            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            for snippet in ("0000:03:00.0", "driver amdgpu", "Vulkan0", "VkLayer_MESA_device_select"):
                self.assertIn(snippet, doc.stdout)

            plan = run_cli(env, ["plan", "qwen3.8", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            self.assertIn("8 of 8 layers", plan.stdout)
            self.assertIn("context 32768 words", plan.stdout)
            self.assertIn("Vision projector:", plan.stdout)
            fp_calls = env.fit_params_calls()
            self.assertTrue(fp_calls)
            self.assertEqual(fp_calls[-1]["device"], "Vulkan0")

            detail_code = None
            detail_body: Any = None
            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv:
                self.assertEqual(srv.status()["where"], "card")
                code, _, mlist = http_json(srv.base_url, "/v1/models")
                self.assertEqual(code, 200)
                self.assertTrue(mlist["data"][0]["vision"])

                detail_code, _, detail_body = http_json(srv.base_url, "/v1/models/qwen3.8")

                scode, _, events = http_sse(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "qwen3.8", "stream": True, "messages": [{"role": "user", "content": "describe"}]},
                )
                self.assertEqual(scode, 200)
                self.assertEqual(_collect_sse_text(events), "Vision ok")
                self.assertEqual(events[-1], (None, "[DONE]"))

                _poll_until(
                    lambda: (srv.status().get("engine") or {}).get("up_s", 0) >= 11,
                    timeout=16.0,
                    interval=0.5,
                    msg="engine up_s >= 11 for calibration",
                )
                srv.sigterm()

            cal = env.read_calibration()
            self.assertTrue(cal, "expected calibration.jsonl entry after >10s serve run")
            last = cal[-1]
            self.assertEqual(last["via"], "serve")
            self.assertEqual(last["pci"], "0000:03:00.0")
            self.assertEqual(last["backend"], "vulkan")
            self.assertEqual(last["gpu_real"], 1 * GiB)
            self.assertGreater(last["beside_llama"], 0)

            self.assertEqual(detail_code, 200, msg=f"GET /v1/models/qwen3.8 returned {detail_code}: {detail_body!r}")
            self.assertTrue(isinstance(detail_body, dict) and detail_body.get("vision") is True, msg=repr(detail_body))

    def test_wf02_desktop_amd_moe_cache_and_device_check(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            env.set_meminfo(64 * GiB, 48 * GiB)
            env.set_vram_used("0000:03:00.0", 11 * GiB)
            env.set_gpu_busy("0000:03:00.0", 0)
            moe = env.write_gguf(
                "moe.gguf",
                arch="qwen3moe",
                name="moe-test",
                layers=8,
                cols=8192,
                rows=8192,
                experts=12,
                expert_used=2,
                quant_type=2,
            )
            moe2 = env.write_gguf(
                "moe2.gguf",
                arch="qwen3moe",
                name="moe-test-2",
                layers=8,
                cols=8192,
                rows=8192,
                experts=12,
                expert_used=2,
                quant_type=2,
            )
            env.write_models(
                "[models.moe-auto]\n"
                f'file = "{moe}"\n'
                "ctx = 8192\n"
                "\n[models.moe-explicit]\n"
                f'file = "{moe2}"\n'
                "ctx = 8192\n"
                "moe-cache-mib = 256\n"
            )
            env.set_fit_params_script([
                {"device": "Vulkan0", "contains": "-ncmoe 7", "model_mib": 2000, "context_mib": 512, "compute_mib": 256},
                {"device": "Vulkan0", "model_mib": 1600, "context_mib": 64, "compute_mib": 128},
            ])
            env.set_llama_server_scenarios([{"responses": [{"text": "auto-ok"}]}, {"responses": [{"text": "explicit-ok"}]}])

            plan = run_cli(env, ["plan", "moe-auto", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            self.assertIn("experts of", plan.stdout)
            self.assertIn("Expert cache (moe-cache-mib):", plan.stdout)
            self.assertGreaterEqual(len(env.fit_params_calls()), 2)
            vulkan_fp = [c for c in env.fit_params_calls() if c["device"] == "Vulkan0"]
            self.assertGreaterEqual(len(vulkan_fp), 2, msg=f"Expected device_check shrink iteration: {vulkan_fp!r}")

            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv:
                calls = env.llama_server_calls()
                self.assertEqual(len(calls), 1)
                parsed1 = calls[0]["parsed"]
                self.assertGreater(int(parsed1.get("-ncmoe", 0)), 0)
                self.assertGreater(int(parsed1.get("--moe-cache-mib", 0)), 0)

                code, _, resp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "moe-explicit", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(resp["choices"][0]["message"]["content"], "explicit-ok")
                calls2 = env.llama_server_calls()
                self.assertEqual(len(calls2), 2)
                self.assertEqual(calls2[1]["parsed"].get("--moe-cache-mib"), "256")

    def test_wf03_desktop_amd_gaming_contention_eviction(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            env.set_vram_used("0000:03:00.0", 1 * GiB)
            env.set_gpu_busy("0000:03:00.0", 0)
            gguf = env.write_gguf("chat.gguf", layers=4)
            env.write_models(f'[models.chat]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {"responses": [{"chunks": ["part-A ", "part-B ", "part-C"], "drop_after_chunks": 2, "drop_mode": "socket"}]},
                {"responses": [{"chunks": ["part-C", " done"]}]},
            ])

            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv:
                self.assertEqual(srv.status()["where"], "card")
                result: dict[str, Any] = {}

                def _stream() -> None:
                    try:
                        code, hdrs, evs = http_sse(
                            srv.base_url,
                            "/v1/chat/completions",
                            body={"model": "chat", "stream": True, "messages": [{"role": "user", "content": "play"}]},
                            timeout=30.0,
                        )
                        result["res"] = (code, hdrs, evs)
                    except BaseException as exc:
                        result["err"] = exc

                th = threading.Thread(target=_stream, daemon=True)
                th.start()

                _poll_until(
                    lambda: any(r["path"] == "/v1/chat/completions" for r in env.llama_server_requests()),
                    timeout=6.0,
                    interval=0.1,
                    msg="Engine 1 chat request",
                )
                time.sleep(0.15)
                busy_ns = 1_000_000_000
                env.set_vram_used("0000:03:00.0", 1 * GiB + 100 * MiB)
                env.set_gpu_busy("0000:03:00.0", 85)
                env.add_proc_fdinfo(
                    55555,
                    9,
                    "renderD128",
                    {
                        "drm-driver": "amdgpu",
                        "drm-pdev": "0000:03:00.0",
                        "drm-client-id": "999",
                        "drm-resident-vram": f"{100 * 1024} KiB",
                        "drm-engine-gfx": f"{busy_ns} ns",
                    },
                    comm="steam-game",
                    cgroup="0::/user.slice/user-1000.slice/session-1.scope/app-steam_app_1234.scope",
                )
                for step in range(10):
                    time.sleep(0.35)
                    busy_ns += 350_000_000
                    vram_mib = 800 if step >= 6 else 100
                    env.set_vram_used("0000:03:00.0", 1 * GiB + vram_mib * MiB)
                    env.add_proc_fdinfo(
                        55555,
                        9,
                        "renderD128",
                        {
                            "drm-driver": "amdgpu",
                            "drm-pdev": "0000:03:00.0",
                            "drm-client-id": "999",
                            "drm-resident-vram": f"{vram_mib * 1024} KiB",
                            "drm-engine-gfx": f"{busy_ns} ns",
                        },
                        comm="steam-game",
                        cgroup="0::/user.slice/user-1000.slice/session-1.scope/app-steam_app_1234.scope",
                    )

                th.join(timeout=20.0)
                self.assertFalse(th.is_alive(), "SSE stream thread timed out")
                self.assertIsNone(result.get("err"), msg=repr(result.get("err")))
                code, _, events = result["res"]
                self.assertEqual(code, 200)
                self.assertEqual(_collect_sse_text(events), "part-A part-B part-C done")
                self.assertEqual(events[-1], (None, "[DONE]"))
                self.assertTrue(any(ev == ":" and "continuing" in data for ev, data in events))

                calls = env.llama_server_calls()
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[0]["parsed"].get("--device"), "Vulkan0")
                self.assertEqual(calls[1]["parsed"].get("--device"), "none")
                st = srv.status()
                self.assertEqual(st["where"], "processor")
                self.assertIn("stepped aside", st.get("off_card") or "")

    def test_wf04_desktop_amd_grow_back_and_slot_save_restore(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            env.set_vram_used("0000:03:00.0", 1 * GiB)
            env.set_gpu_busy("0000:03:00.0", 80)
            env.add_proc_fdinfo(
                55555,
                9,
                "renderD128",
                {
                    "drm-driver": "amdgpu",
                    "drm-pdev": "0000:03:00.0",
                    "drm-client-id": "999",
                    "drm-resident-vram": f"{700 * 1024} KiB",
                    "drm-engine-gfx": "1000000000 ns",
                },
                comm="steam-game",
                cgroup="0::/user.slice/user-1000.slice/session-1.scope/app-steam_app_1234.scope",
            )
            gguf = env.write_gguf("grow.gguf", layers=4)
            env.write_models(f'[models.grow]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios([{"responses": [{"text": "cpu-phase"}]}, {"responses": [{"text": "gpu-phase"}]}])

            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv:
                st0 = srv.status()
                self.assertEqual(st0["where"], "processor")
                self.assertEqual(st0["quiet_needed_s"], 60)

                code, _, resp1 = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "grow", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(resp1["choices"][0]["message"]["content"], "cpu-phase")

                # Remove game and let card settle for 60s grow-back.
                shutil.rmtree(env.sysroot / "proc" / "55555", ignore_errors=True)
                env.set_gpu_busy("0000:03:00.0", 0)

                _poll_until(
                    lambda: (lambda s: s if s.get("where") == "card" and s.get("ready") else None)(srv.status()),
                    timeout=80.0,
                    interval=1.0,
                    msg="grow-back onto card",
                )

                calls = env.llama_server_calls()
                self.assertEqual(len(calls), 2)
                self.assertIn("--slot-save-path", calls[0]["parsed"], msg="M4 F3.2 --slot-save-path missing on Engine 1")
                self.assertIn("--slot-save-path", calls[1]["parsed"], msg="M4 F3.2 --slot-save-path missing on Engine 2")
                reqs = env.llama_server_requests()
                p1, p2 = calls[0]["pid"], calls[1]["pid"]
                self.assertTrue(
                    any(r["pid"] == p1 and r["path"].startswith("/slots/") and "action=save" in r["query"] for r in reqs),
                    msg="Expected slot save on Engine 1 during grow-back",
                )
                self.assertTrue(
                    any(r["pid"] == p2 and r["path"].startswith("/slots/") and "action=restore" in r["query"] for r in reqs),
                    msg="Expected slot restore on Engine 2 during grow-back",
                )

    def test_wf05_desktop_amd_move_unload_and_wake(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            env.set_vram_used("0000:03:00.0", 1 * GiB)
            env.set_gpu_busy("0000:03:00.0", 0)
            gguf = env.write_gguf("wake.gguf", layers=4)
            env.write_models(f'[models.wake]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {"responses": [{"text": "on-gpu"}]},
                {"responses": [{"text": "on-cpu"}]},
                {"responses": [{"text": "woken-up"}]},
            ])

            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv:
                self.assertEqual(srv.status()["where"], "card")
                c1, _, r1 = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "wake", "stream": False, "messages": [{"role": "user", "content": "1"}]},
                )
                self.assertEqual(c1, 200)
                self.assertEqual(r1["choices"][0]["message"]["content"], "on-gpu")

                mc, _, mb = http_json(srv.base_url, "/lodger/move", body={})
                self.assertEqual(mc, 200)
                self.assertTrue(mb.get("moving"))
                _poll_until(lambda: srv.status()["where"] == "processor" and srv.status()["ready"], timeout=15.0, msg="move to processor")

                c2, _, r2 = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "wake", "stream": False, "messages": [{"role": "user", "content": "2"}]},
                )
                self.assertEqual(c2, 200)
                self.assertEqual(r2["choices"][0]["message"]["content"], "on-cpu")

                uc, _, ub = http_json(srv.base_url, "/lodger/unload", body={})
                self.assertEqual(uc, 200, msg=f"POST /lodger/unload returned {uc}: {ub!r}")
                _poll_until(lambda: srv.status()["where"] == "asleep" and not srv.status()["ready"], timeout=10.0, msg="unload to asleep")

                c3, _, r3 = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "wake", "stream": False, "messages": [{"role": "user", "content": "3"}]},
                )
                self.assertEqual(c3, 200)
                self.assertEqual(r3["choices"][0]["message"]["content"], "woken-up")
                st_end = srv.status()
                self.assertTrue(st_end["ready"])
                self.assertNotEqual(st_end["where"], "asleep")

    def test_wf06_desktop_amd_responses_api_continuation(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            env.set_vram_used("0000:03:00.0", 1 * GiB)
            env.set_gpu_busy("0000:03:00.0", 0)
            gguf = env.write_gguf("resp.gguf", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {"responses": [{"reasoning": ["think-1 ", "think-2 "], "chunks": ["ans-1 ", "ans-2"], "drop_after_chunks": 3, "drop_mode": "socket"}]},
                {"responses": [{"chunks": ["ans-2"], "tool_calls": [{"id": "call_r_1", "name": "lookup", "arguments": "{\"k\":\"v\"}"}]}]},
            ])

            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv:
                result: dict[str, Any] = {}

                def _run() -> None:
                    try:
                        result["res"] = http_sse(
                            srv.base_url,
                            "/v1/responses",
                            body={"model": "m", "stream": True, "input": "reason and call"},
                            timeout=30.0,
                        )
                    except BaseException as exc:
                        result["err"] = exc

                th = threading.Thread(target=_run, daemon=True)
                th.start()
                _poll_until(
                    lambda: any(r["path"] == "/v1/responses" for r in env.llama_server_requests()),
                    timeout=6.0,
                    interval=0.1,
                    msg="Engine 1 /v1/responses",
                )
                time.sleep(0.15)
                mc, _, _ = http_json(srv.base_url, "/lodger/move", body={})
                self.assertEqual(mc, 200)
                th.join(timeout=20.0)
                self.assertFalse(th.is_alive())
                self.assertIsNone(result.get("err"), msg=repr(result.get("err")))

                code, _, events = result["res"]
                self.assertEqual(code, 200)
                parsed_events: list[tuple[str | None, dict[str, Any]]] = []
                for ev_name, data in events:
                    if ev_name != ":" and data.startswith("{"):
                        parsed_events.append((ev_name, json.loads(data)))

                self.assertTrue(parsed_events)
                self.assertTrue(
                    all("sequence_number" in d for _, d in parsed_events),
                    f"missing sequence_number in events: {parsed_events}",
                )
                seqs = [d["sequence_number"] for _, d in parsed_events]
                self.assertEqual(seqs, sorted(seqs))
                self.assertEqual(len(seqs), len(set(seqs)), msg=f"Duplicate sequence_number across move: {seqs}")

                names = [n for n, _ in parsed_events]
                for required in (
                    "response.reasoning_text.done",
                    "response.output_text.done",
                    "response.content_part.done",
                    "response.function_call_arguments.done",
                    "response.completed",
                ):
                    self.assertIn(required, names, msg=f"Missing {required} in {names}")

                completed = [d for n, d in parsed_events if n == "response.completed"][-1]
                out_items = completed["response"]["output"]
                types = [o["type"] for o in out_items]
                self.assertIn("reasoning", types)
                self.assertIn("message", types)
                self.assertIn("function_call", types)
                r_item = next(o for o in out_items if o["type"] == "reasoning")
                m_item = next(o for o in out_items if o["type"] == "message")
                f_item = next(o for o in out_items if o["type"] == "function_call")
                self.assertEqual(r_item["content"][0]["text"], "think-1 think-2 ")
                self.assertEqual(m_item["content"][0]["text"], "ans-1 ans-2")
                self.assertEqual(f_item["name"], "lookup")
                self.assertEqual(f_item["arguments"], "{\"k\":\"v\"}")

    def test_wf07_desktop_amd_messages_api_continuation(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            env.set_vram_used("0000:03:00.0", 1 * GiB)
            env.set_gpu_busy("0000:03:00.0", 0)
            gguf = env.write_gguf("msg.gguf", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {"responses": [{"reasoning": ["step-1 ", "step-2 "], "chunks": ["hello world"], "drop_after_chunks": 1, "drop_mode": "socket"}]},
                {"responses": [{"reasoning": ["step-2 "], "chunks": ["hello world"]}]},
            ])

            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv:
                result: dict[str, Any] = {}

                def _run() -> None:
                    try:
                        result["res"] = http_sse(
                            srv.base_url,
                            "/v1/messages",
                            body={"model": "m", "stream": True, "max_tokens": 128, "messages": [{"role": "user", "content": "think"}]},
                            timeout=30.0,
                        )
                    except BaseException as exc:
                        result["err"] = exc

                th = threading.Thread(target=_run, daemon=True)
                th.start()
                _poll_until(
                    lambda: any(r["path"] == "/v1/messages" for r in env.llama_server_requests()),
                    timeout=6.0,
                    interval=0.1,
                    msg="Engine 1 /v1/messages",
                )
                time.sleep(0.15)
                mc, _, _ = http_json(srv.base_url, "/lodger/move", body={})
                self.assertEqual(mc, 200)
                th.join(timeout=20.0)
                self.assertFalse(th.is_alive())
                self.assertIsNone(result.get("err"), msg=repr(result.get("err")))

                code, _, events = result["res"]
                self.assertEqual(code, 200)
                parsed_events = [(n, json.loads(d)) for n, d in events if n != ":" and d.startswith("{")]
                started_indices = {d["index"] for n, d in parsed_events if n == "content_block_start"}
                stopped_indices = {d["index"] for n, d in parsed_events if n == "content_block_stop"}
                self.assertEqual(started_indices, {0, 1})
                self.assertEqual(stopped_indices, {0, 1})

                sig_deltas = [
                    d for n, d in parsed_events
                    if n == "content_block_delta" and (d.get("delta") or {}).get("type") == "signature_delta"
                ]
                self.assertTrue(
                    any((d.get("delta") or {}).get("signature") == "sig1" for d in sig_deltas),
                    msg=f"signature_delta swallowed on continuation: {sig_deltas!r}",
                )
                msg_deltas = [d for n, d in parsed_events if n == "message_delta"]
                self.assertTrue(msg_deltas)
                self.assertGreaterEqual(msg_deltas[-1]["usage"]["output_tokens"], 3)
                self.assertEqual(parsed_events[-1][0], "message_stop")

    def test_wf08_desktop_amd_ollama_app_workflow(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            chat_gguf = env.write_gguf("chat.gguf", name="chat", layers=4)
            mmproj = env.write_mmproj("chat-mmproj.gguf")
            embed_gguf = env.write_gguf("embed.gguf", name="embed", layers=4)
            env.write_models(
                "[models.chat]\n"
                f'file = "{chat_gguf}"\n'
                f'mmproj = "{mmproj}"\n'
                "ctx = 4096\n"
                "\n[models.embed]\n"
                f'file = "{embed_gguf}"\n'
                "ctx = 2048\n"
                "embedding = true\n"
            )
            env.set_llama_server_scenarios([
                {"responses": [{"chunks": ["concise ", "answer"]}]},
                {"responses": [{"embeddings": [0.1, 0.2, 0.3, 0.4]}]},
            ])

            with ServeProcess(env, ["--idle", "5"], ollama=True, timeout=20.0) as srv:
                assert srv.ollama_url is not None
                code, _, tags = http_json(srv.ollama_url, "/api/tags")
                self.assertEqual(code, 200)
                self.assertEqual({m["name"] for m in tags["models"]}, {"chat:latest", "embed:latest"})

                code, _, shown = http_json(srv.ollama_url, "/api/show", body={"name": "chat"})
                self.assertEqual(code, 200)
                self.assertIn("vision", shown["capabilities"])

                code, _, lines = http_ndjson(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "chat", "stream": True, "think": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual("".join(obj.get("message", {}).get("content", "") for obj in lines), "concise answer")
                self.assertTrue(lines[-1]["done"])
                chat_req = [r for r in env.llama_server_requests() if r["path"] == "/v1/chat/completions"][-1]
                self.assertEqual(chat_req["body"].get("chat_template_kwargs", {}).get("enable_thinking"), False)
                self.assertEqual(chat_req["body"].get("reasoning_budget"), 0, msg="M4 F2.5 reasoning_budget=0 missing")

                code, _, ps = http_json(srv.ollama_url, "/api/ps")
                self.assertEqual(code, 200)
                self.assertEqual(len(ps["models"]), 1)
                self.assertEqual(ps["models"][0]["name"], "chat:latest")
                expires_at = ps["models"][0]["expires_at"]
                exp_ts = datetime.fromisoformat(expires_at.replace("Z", "+00:00")).timestamp()
                self.assertLess(abs(exp_ts - (time.time() + 300)), 60.0, msg=f"Non-wall-clock expires_at={expires_at!r}")

                code, _, emb = http_json(srv.ollama_url, "/api/embed", body={"model": "embed", "input": ["a", "b"], "dimensions": 2})
                self.assertEqual(code, 200)
                self.assertEqual(len(emb["embeddings"][0]), 2, msg=f"M4 F2.5 dimensions not forwarded: {emb!r}")

    def test_wf09_desktop_amd_sighup_and_reload_live_catalog(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            m1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            m2 = env.write_gguf("m2.gguf", name="m2", layers=4)
            m3 = env.write_gguf("m3.gguf", name="m3", layers=4)
            m4 = env.write_gguf("m4.gguf", name="m4", layers=4)
            env.write_models(
                f'[models.m1]\nfile = "{m1}"\nctx = 4096\n'
                f'[models.m2]\nfile = "{m2}"\nctx = 4096\n'
            )
            env.set_llama_server_scenarios([
                {"responses": [{"chunks": ["m1-", "ok"], "post_header_delay_s": 1.5}]},
                {"responses": [{"text": "m3-ok"}]},
            ])

            with ServeProcess(env, timeout=20.0) as srv:
                res_holder: dict[str, Any] = {}

                def _ask_m1() -> None:
                    try:
                        res_holder["res"] = http_sse(
                            srv.base_url,
                            "/v1/chat/completions",
                            body={"model": "m1", "stream": True, "messages": [{"role": "user", "content": "go"}]},
                            timeout=20.0,
                        )
                    except BaseException as exc:
                        res_holder["err"] = exc

                th = threading.Thread(target=_ask_m1, daemon=True)
                th.start()
                _poll_until(
                    lambda: any(r["path"] == "/v1/chat/completions" for r in env.llama_server_requests()),
                    timeout=5.0,
                    interval=0.1,
                    msg="m1 request started",
                )

                env.write_models(
                    f'[models.m2]\nfile = "{m2}"\nctx = 8192\n'
                    f'[models.m3]\nfile = "{m3}"\nctx = 4096\n'
                )
                rc, _, rb = http_json(srv.base_url, "/lodger/reload", body={})
                self.assertEqual(rc, 200)
                self.assertTrue(rb["reloaded"])
                self.assertEqual(rb["models"], ["m2", "m3"])

                th.join(timeout=15.0)
                self.assertFalse(th.is_alive())
                self.assertIsNone(res_holder.get("err"))
                scode, _, sevs = res_holder["res"]
                self.assertEqual(scode, 200)
                self.assertEqual(_collect_sse_text(sevs), "m1-ok")

                _poll_until(lambda: srv.status()["where"] == "asleep", timeout=10.0, msg="removed m1 unloaded")

                c_m2, _, b_m2 = http_json(srv.base_url, "/v1/models/m2")
                self.assertEqual(c_m2, 200, msg=f"GET /v1/models/m2 failed: {c_m2} {b_m2!r}")
                self.assertEqual(b_m2["context_window"], 8192)
                c_m1, _, _ = http_json(srv.base_url, "/v1/models/m1")
                self.assertEqual(c_m1, 404)

                env.write_models(
                    f'[models.m2]\nfile = "{m2}"\nctx = 8192\n'
                    f'[models.m3]\nfile = "{m3}"\nctx = 4096\n'
                    f'[models.m4]\nfile = "{m4}"\nctx = 4096\n'
                )
                srv.sighup()
                _poll_until(
                    lambda: "m4" in [m["id"] for m in http_json(srv.base_url, "/v1/models")[2].get("data", [])],
                    timeout=8.0,
                    msg="SIGHUP reloaded m4",
                )
                c3, _, b3 = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m3", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(c3, 200)
                self.assertEqual(b3["choices"][0]["message"]["content"], "m3-ok")

    def test_wf10_desktop_amd_cli_operator_flow(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            env.set_vram_used("0000:03:00.0", 1 * GiB)
            env.set_gpu_busy("0000:03:00.0", 0)
            m1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            m2 = env.write_gguf("m2.gguf", name="m2", layers=4)
            env.write_models(f'[models.m1]\nfile = "{m1}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {"responses": [{"chunks": ["first ", "answer"]}]},
                {"responses": [{"chunks": ["moved-cpu"]}]},
                {"responses": [{"chunks": ["second ", "answer"]}]},
            ])

            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv:
                ask1 = run_cli(env, ["ask", "--port", str(srv.port), "hi"])
                self.assertEqual(ask1.returncode, 0, msg=ask1.stderr + ask1.stdout)
                self.assertIn("first answer", ask1.stdout)

                st = run_cli(env, ["status", "--port", str(srv.port)])
                self.assertEqual(st.returncode, 0, msg=st.stderr + st.stdout)
                self.assertIn("card", st.stdout)
                self.assertIn("m1", st.stdout)

                mv = run_cli(env, ["move", "--port", str(srv.port)])
                self.assertEqual(mv.returncode, 0, msg=mv.stderr + mv.stdout)
                _poll_until(lambda: srv.status()["where"] == "processor", timeout=10.0, msg="lodger move -> processor")

                env.write_models(f'[models.m1]\nfile = "{m1}"\nctx = 4096\n[models.m2]\nfile = "{m2}"\nctx = 4096\n')
                rl = run_cli(env, ["reload", "--port", str(srv.port)])
                self.assertEqual(rl.returncode, 0, msg=rl.stderr + rl.stdout)
                _, _, models_body = http_json(srv.base_url, "/v1/models")
                self.assertIn("m2", [m["id"] for m in models_body["data"]])

                ul = run_cli(env, ["unload", "--port", str(srv.port)])
                self.assertEqual(ul.returncode, 0, msg=ul.stderr + ul.stdout)
                _poll_until(lambda: srv.status()["where"] == "asleep", timeout=10.0, msg="lodger unload -> asleep")

                ask2 = run_cli(env, ["ask", "--port", str(srv.port), "wake"])
                self.assertEqual(ask2.returncode, 0, msg=ask2.stderr + ask2.stdout)
                self.assertIn("second answer", ask2.stdout)

    def test_wf11_desktop_amd_pi_integration(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            key_file = env.root / "api.key"
            key_file.write_text("e2e-secret-key\n", encoding="utf-8")
            gguf = env.write_gguf("pi-model.gguf", name="pi-model", layers=4)
            mmproj = env.write_mmproj("pi-mmproj.gguf")
            env.write_config({"extras": {"pi": True}})
            env.write_models(f'[models.pim]\nfile = "{gguf}"\nmmproj = "{mmproj}"\nctx = 8192\n')
            env.configure_shim("pi", stdout="pi-ok\n", returncode=0)

            with ServeProcess(
                env,
                ["--api-key-file", str(key_file)],
                headers={"Authorization": "Bearer e2e-secret-key"},
                timeout=20.0,
            ) as srv:
                r1 = run_cli(env, ["pi", "--port", str(srv.port), "--api-key-file", str(key_file), "--help"])
                self.assertEqual(r1.returncode, 0, msg=r1.stderr + r1.stdout)
                models_json = json.loads((env.pi_dir / "models.json").read_text(encoding="utf-8"))
                lodger_prov = models_json["providers"]["lodger"]
                self.assertEqual(lodger_prov["baseUrl"], f"http://127.0.0.1:{srv.port}/v1")
                self.assertEqual(lodger_prov["apiKey"], f"!cat {shlex.quote(str(key_file))}")
                self.assertEqual(lodger_prov["models"][0]["input"], ["text", "image"])
                self.assertTrue(any(c["argv"] == ["--help"] for c in env.shim_calls("pi")))

                r2 = run_cli(env, ["pi", "--port", str(srv.port)], extra_env={"LODGER_API_KEY": "e2e-secret-key"})
                self.assertEqual(r2.returncode, 0, msg=r2.stderr + r2.stdout)
                models_json2 = json.loads((env.pi_dir / "models.json").read_text(encoding="utf-8"))
                self.assertTrue(models_json2["providers"]["lodger"]["apiKey"].startswith("!cat "))

    def test_wf12_desktop_amd_llama_router_and_pause_unit(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            env.set_vram_used("0000:03:00.0", 1 * GiB)
            env.set_gpu_busy("0000:03:00.0", 0)
            env.write_config({"extras": {"llama_router": True}})
            gguf = env.write_gguf("router.gguf", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            _install_stateful_systemctl(env, {"llama-router": {"active": True, "enabled": True, "cgroup": ""}})

            with ServeProcess(env, ["--allow-gpu", "--pause", "llama-router"], timeout=25.0) as srv:
                self.assertEqual(srv.status()["where"], "card")
                paused_note = env.runtime_dir / "lodger.paused-llama-router"
                self.assertTrue(paused_note.exists())
                self.assertTrue(any(c["argv"] == ["--user", "stop", "llama-router"] for c in env.shim_calls("systemctl")))

                mc, _, _ = http_json(srv.base_url, "/lodger/move", body={})
                self.assertEqual(mc, 200)
                _poll_until(lambda: srv.status()["where"] == "processor", timeout=10.0, msg="move off card resumes llama-router")
                self.assertTrue(any(c["argv"] == ["--user", "start", "llama-router"] for c in env.shim_calls("systemctl")))
                self.assertFalse(paused_note.exists())

            svc = run_cli(env, ["service", "install", "--pause", "llama-router", "--no-start"])
            self.assertEqual(svc.returncode, 0, msg=svc.stderr + svc.stdout)
            unit_file = env.config_home / "systemd" / "user" / "lodger.service"
            self.assertTrue(unit_file.is_file())
            self.assertIn("--pause llama-router", unit_file.read_text(encoding="utf-8"))

    # ---- Workflows #13-#17: Laptop-NVIDIA ----

    def test_wf13_laptop_nvidia_awake_ac_cuda(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.install_llama_build(backends=("cuda",), cuda_major=12)
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging", ac_name="AC", bat_name="BAT0")
            env.set_nvml_state(pci="0000:01:00.0", total=8 * GiB, used=1 * GiB)
            gguf = env.write_gguf("nv.gguf", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios([{"responses": [{"text": "cuda-nonstream"}, {"chunks": ["cuda ", "stream"]}]}])

            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            for snippet in ("0000:01:00.0", "driver nvidia", "8.0 GiB", "CUDA0"):
                self.assertIn(snippet, doc.stdout)

            plan = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            self.assertIn("4 of 4 layers", plan.stdout)
            self.assertEqual(env.fit_params_calls()[-1]["device"], "CUDA0")

            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv:
                self.assertEqual(srv.status()["where"], "card")
                call = env.llama_server_calls()[-1]
                self.assertEqual(call["parsed"].get("--device"), "CUDA0")
                self.assertEqual(call["env"].get("CUDA_VISIBLE_DEVICES"), "0")
                self.assertEqual(call["env"].get("CUDA_DEVICE_ORDER"), "PCI_BUS_ID")

                env.set_nvml_state(pci="0000:01:00.0", total=8 * GiB, used=3 * GiB, procs={int(call["pid"]): 2 * GiB})
                time.sleep(1.0)

                c1, _, b1 = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "1"}]},
                )
                self.assertEqual(c1, 200)
                self.assertEqual(b1["choices"][0]["message"]["content"], "cuda-nonstream")

                c2, _, ev2 = http_sse(srv.base_url, "/v1/chat/completions", body={"model": "m", "stream": True, "messages": [{"role": "user", "content": "2"}]})
                self.assertEqual(c2, 200)
                self.assertEqual(_collect_sse_text(ev2), "cuda stream")

    def test_wf14_laptop_nvidia_sleeping_card(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.install_llama_build(backends=("cuda",), cuda_major=12)
            env.set_power_state("0000:01:00.0", "suspended")
            env.set_power_source(1, "Charging", ac_name="AC", bat_name="BAT0")
            env.set_nvml_state(init_error=99)
            gguf = env.write_gguf("sleep.gguf", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios([{"responses": [{"text": "cpu-ok"}]}, {"responses": [{"text": "awake-ok"}]}])

            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            self.assertIn("power suspended", doc.stdout)
            self.assertIn("not read (the card is asleep", doc.stdout)
            self.assertNotIn("NVML isn't available", doc.stdout)

            plan_sleep = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(plan_sleep.returncode, 0, msg=plan_sleep.stderr + plan_sleep.stdout)
            self.assertIn("the graphics card is asleep", plan_sleep.stdout)
            self.assertIn("--device none -ngl 0", plan_sleep.stdout)

            with ServeProcess(env, ["--allow-gpu"], timeout=20.0) as srv:
                st = srv.status()
                self.assertEqual(st["where"], "processor")
                self.assertEqual(env.llama_server_calls()[-1]["parsed"].get("--device"), "none")
                c1, _, b1 = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(c1, 200)
                self.assertEqual(b1["choices"][0]["message"]["content"], "cpu-ok")
                time.sleep(2.0)
                self.assertNotIn("nvml", srv.log_text().lower())

            env.write_config({"wake_gpu": True})
            env.set_nvml_state(pci="0000:01:00.0", total=8 * GiB, used=1 * GiB)
            env.set_power_state("0000:01:00.0", "active")

            plan = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            self.assertIn("4 of 4 layers", plan.stdout)

            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv2:
                self.assertEqual(srv2.status()["where"], "card")

    def test_wf15_laptop_nvidia_battery_unplug_eviction(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.install_llama_build(backends=("cuda",), cuda_major=12)
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging", ac_name="AC", bat_name="BAT0")
            env.set_nvml_state(pci="0000:01:00.0", total=8 * GiB, used=1 * GiB)
            gguf = env.write_gguf("bat.gguf", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios([{"responses": [{"text": "on-cuda"}]}, {"responses": [{"text": "on-battery-cpu"}]}])

            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv:
                self.assertEqual(srv.status()["where"], "card")
                c1, _, b1 = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "1"}]},
                )
                self.assertEqual(c1, 200)
                self.assertEqual(b1["choices"][0]["message"]["content"], "on-cuda")

                env.set_power_source(1, "Discharging", ac_name="AC", bat_name="BAT0")
                st = _poll_until(
                    lambda: (lambda s: s if s.get("where") == "processor" and s.get("ready") else None)(srv.status()),
                    timeout=10.0,
                    msg="battery unplug eviction",
                )
                self.assertIn("battery", st.get("off_card") or "")
                c2, _, b2 = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "2"}]},
                )
                self.assertEqual(c2, 200)
                self.assertEqual(b2["choices"][0]["message"]["content"], "on-battery-cpu")

            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            self.assertIn("on battery (BAT0 discharging; AC online)", doc.stdout)

    def test_wf16_laptop_nvidia_dual_context_nvml_contention(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.install_llama_build(backends=("cuda",), cuda_major=12)
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging", ac_name="AC", bat_name="BAT0")
            env.set_nvml_state(pci="0000:01:00.0", total=8 * GiB, used=1 * GiB)
            _add_fake_proc(
                env,
                88888,
                comm="blender",
                cgroup="0::/user.slice/user-1000.slice/session-1.scope/app-blender.scope",
            )
            gguf = env.write_gguf("nvcont.gguf", layers=4)
            env.write_models(f'[models.m]\nfile = "{gguf}"\nctx = 4096\n')

            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv:
                self.assertEqual(srv.status()["where"], "card")
                env.set_nvml_state(
                    pci="0000:01:00.0",
                    total=8 * GiB,
                    used=2 * GiB,
                    compute_procs={88888: 384 * MiB},
                    graphics_procs={88888: 384 * MiB},
                )
                time.sleep(2.5)
                self.assertEqual(srv.status()["where"], "card", "Dual-context VRAM was double-counted and falsely evicted")

                env.set_nvml_state(
                    pci="0000:01:00.0",
                    total=8 * GiB,
                    used=2 * GiB,
                    compute_procs={88888: 600 * MiB},
                    graphics_procs={88888: 600 * MiB},
                    samples=[[88888, int(time.time() * 1e6), 80, 50, 0, 0]],
                )
                st = _poll_until(
                    lambda: (lambda s: s if s.get("where") == "processor" and s.get("ready") else None)(srv.status()),
                    timeout=10.0,
                    msg="NVML contention eviction",
                )
                off_card = st.get("off_card") or ""
                self.assertIn("blender", off_card)
                self.assertIn("600 MiB", off_card)
                self.assertNotIn("1200 MiB", off_card)

    def test_wf17_laptop_nvidia_cuda_compatibility_guard(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            env.install_llama_build(backends=("cuda",), cuda_major=13)
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging", ac_name="AC", bat_name="BAT0")
            gguf = env.write_gguf("nv13.gguf", layers=4)
            env.write_models(f'[models.nv]\nfile = "{gguf}"\nctx = 4096\n')

            doc1 = run_cli(env, ["doctor"])
            self.assertEqual(doc1.returncode, 0, msg=doc1.stderr)
            for snippet in ("CUDA 13", "570", "TOO OLD", "580", "lodger setup --backend cuda"):
                self.assertIn(snippet, doc1.stdout)

            plan1 = run_cli(env, ["plan", "nv", "--allow-gpu"])
            self.assertEqual(plan1.returncode, 0, msg=plan1.stderr + plan1.stdout)
            self.assertIn("Graphics card not used", plan1.stdout)
            self.assertIn("CUDA 13", plan1.stdout)
            self.assertIn("--device none -ngl 0", plan1.stdout)

            env.set_vulkan_icd(
                layers={"VkLayer_MESA_device_select.json": {"file_format_version": "1.0.0", "layer": {"name": "VK_LAYER_MESA_device_select"}}}
            )
            env.install_llama_build(backends=("cuda", "vulkan"), cuda_major=13)

            doc2 = run_cli(env, ["doctor"])
            self.assertEqual(doc2.returncode, 0, msg=doc2.stderr)
            self.assertIn("TOO OLD", doc2.stdout)
            self.assertIn("reaches the chosen card as Vulkan0", doc2.stdout)

            plan2 = run_cli(env, ["plan", "nv", "--allow-gpu"])
            self.assertEqual(plan2.returncode, 0, msg=plan2.stderr + plan2.stdout)
            self.assertIn("--device Vulkan0", plan2.stdout)
            self.assertIn("-ngl 5", plan2.stdout)
            self.assertEqual(env.fit_params_calls()[-1]["device"], "Vulkan0")

    # ---- Workflows #18-#20: Laptop-APU & Desktop-Arc ----

    def test_wf18_laptop_apu_uma_carveout_and_gtt(self) -> None:
        with IsolatedEnv(profile="laptop-apu", backends=("vulkan",)) as env:
            dev_dir = env.sysroot / "sys" / "bus" / "pci" / "devices" / "0000:c4:00.0"
            (dev_dir / "mem_info_vram_total").write_text(f"{4 * GiB}\n", encoding="utf-8")
            (dev_dir / "mem_info_vram_used").write_text(f"{256 * MiB}\n", encoding="utf-8")
            gguf = env.write_gguf("apu.gguf", arch="llama", name="apu-m", layers=4, cols=1024, rows=1024)
            env.write_models(f'[models.apu]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {
                    "fdinfo": {
                        "fd": 900,
                        "dri_node": "/dev/dri/renderD128",
                        "kv": {
                            "drm-driver": "amdgpu",
                            "drm-pdev": "0000:c4:00.0",
                            "drm-client-id": "42",
                            "drm-memory-vram": "256 MiB",
                            "drm-memory-gtt": "1024 MiB",
                        },
                    },
                    "responses": [{"text": "apu-ac-ok"}, {"text": "apu-bat-ok"}],
                }
            ])

            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            for snippet in ("0000:c4:00.0", "built-in (shares RAM)", "can borrow"):
                self.assertIn(snippet, doc.stdout)
            m_borrow = re.search(r"can borrow (\d+\.\d+) GiB of RAM", doc.stdout)
            self.assertIsNotNone(m_borrow, msg=doc.stdout)
            self.assertGreater(float(m_borrow.group(1)), 14.0)

            plan = run_cli(env, ["plan", "apu", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            self.assertIn("shared by the processor and its built-in graphics", plan.stdout)
            self.assertIn("Everything fits", plan.stdout)
            self.assertIn("--device Vulkan0 -ngl 5", plan.stdout)

            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv:
                self.assertEqual(srv.status()["where"], "card")
                c1, _, b1 = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "apu", "stream": False, "messages": [{"role": "user", "content": "ac"}]},
                )
                self.assertEqual(c1, 200)
                self.assertEqual(b1["choices"][0]["message"]["content"], "apu-ac-ok")

                env.set_power_source(0, "Discharging", ac_name="ACAD", bat_name="BAT1")
                time.sleep(1.5)
                doc_bat = run_cli(env, ["doctor"])
                self.assertEqual(doc_bat.returncode, 0)
                self.assertNotIn("keeps work off the card", doc_bat.stdout)
                plan_bat = run_cli(env, ["plan", "apu", "--allow-gpu"])
                self.assertEqual(plan_bat.returncode, 0)
                self.assertIn("-ngl 5", plan_bat.stdout)
                self.assertEqual(srv.status()["where"], "card")

                c2, _, b2 = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "apu", "stream": False, "messages": [{"role": "user", "content": "bat"}]},
                )
                self.assertEqual(c2, 200)
                self.assertEqual(b2["choices"][0]["message"]["content"], "apu-bat-ok")

                _poll_until(
                    lambda: (srv.status().get("engine") or {}).get("up_s", 0) >= 11,
                    timeout=16.0,
                    interval=0.5,
                    msg="APU engine up_s >= 11 for calibration",
                )
                srv.sigterm()

            cal = env.read_calibration()
            self.assertTrue(cal)
            last = cal[-1]
            self.assertEqual(last["pci"], "0000:c4:00.0")
            self.assertEqual(last["backend"], "vulkan")
            self.assertEqual(last["gpu_real"], (256 + 1024) * MiB)

    def test_wf19_laptop_apu_tight_ram_ladder_checkpoints_q8_fallback(self) -> None:
        with IsolatedEnv(profile="laptop-apu", backends=("vulkan",)) as env:
            env.set_meminfo(total_bytes=12 * GiB, avail_bytes=9 * GiB, swap_total_bytes=0)
            gguf = env.write_gguf(
                "tight.gguf",
                arch="gemma3",
                name="tight-swa",
                layers=8,
                cols=4096,
                rows=4096,
                swa_window=8192,
                swa_pattern=4,
                ctx_train=131072,
            )
            env.write_models(f'[models.tight]\nfile = "{gguf}"\nflash-attn = "on"\n')
            env.set_fit_params_script([
                {"contains": "--cache-type-k q8_0", "ctx": 4096, "model_mib": 300, "context_mib": 200, "compute_mib": 128},
                {"contains": "--cache-type-k q8_0", "ctx": 8704, "model_mib": 300, "context_mib": 275, "compute_mib": 128},
                {"contains": "--cache-type-k q8_0", "ctx": 12288, "model_mib": 300, "context_mib": 317, "compute_mib": 128},
                {"contains": "--cache-type-k q8_0", "ctx": 24576, "model_mib": 300, "context_mib": 459, "compute_mib": 128},
                {"contains": "--cache-type-k q8_0", "ctx": 49152, "model_mib": 300, "context_mib": 745, "compute_mib": 128},
                {"contains": "--cache-type-k q8_0", "ctx": 131072, "model_mib": 300, "context_mib": 1700, "compute_mib": 128},
                {"contains": "--cache-type-k q8_0", "model_mib": 300, "context_mib": 459, "compute_mib": 128},
                {"ctx": 4096, "model_mib": 300, "context_mib": 4200, "compute_mib": 256},
                {"ctx": 8704, "model_mib": 300, "context_mib": 5000, "compute_mib": 256},
                {"ctx": 12288, "model_mib": 300, "context_mib": 5322, "compute_mib": 256},
                {"ctx": 24576, "model_mib": 300, "context_mib": 6437, "compute_mib": 256},
                {"ctx": 49152, "model_mib": 300, "context_mib": 8667, "compute_mib": 256},
                {"ctx": 131072, "model_mib": 300, "context_mib": 16000, "compute_mib": 256},
                {"model_mib": 300, "context_mib": 6437, "compute_mib": 256},
            ])

            plan = run_cli(env, ["plan", "tight", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            m_ctx = re.search(r"context (\d+) words", plan.stdout)
            self.assertIsNotNone(m_ctx, msg=plan.stdout)
            ctx_val = int(m_ctx.group(1))
            self.assertIn(ctx_val, (24576, 49152), msg=f"Expected intermediate ladder 24K/48K, got {ctx_val}:\n{plan.stdout}")
            self.assertIn("--cache-type-k q8_0", plan.stdout)
            m_ckpt = re.search(r"--ctx-checkpoints (\d+)", plan.stdout)
            self.assertIsNotNone(m_ckpt, msg=f"Expected --ctx-checkpoints cap in Command:\n{plan.stdout}")
            self.assertLess(int(m_ckpt.group(1)), 32)

            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv:
                self.assertTrue(srv.status()["ready"])
                parsed = env.llama_server_calls()[-1]["parsed"]
                self.assertIn(parsed.get("-c"), ("24576", "49152"))
                self.assertEqual(parsed.get("--cache-type-k"), "q8_0")
                self.assertLess(int(parsed.get("--ctx-checkpoints", "32")), 32)

    def test_wf20_desktop_arc_intel_xe_workflow(self) -> None:
        with IsolatedEnv(profile="desktop-arc", backends=("vulkan",)) as env:
            gguf = env.write_gguf("arc.gguf", layers=4)
            env.write_models(f'[models.arc]\nfile = "{gguf}"\nctx = 4096\n')

            doc = run_cli(env, ["doctor"])
            self.assertEqual(doc.returncode, 0, msg=doc.stderr)
            for snippet in ("0000:03:00.0", "driver xe", "lodger can't read free memory on Intel Arc cards yet"):
                self.assertIn(snippet, doc.stdout)

            plan = run_cli(env, ["plan", "arc", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            self.assertIn("Graphics card not used", plan.stdout)
            self.assertIn("lodger can't read free memory on Intel Arc cards yet", plan.stdout)
            self.assertIn("--device none -ngl 0", plan.stdout)

            with ServeProcess(env, timeout=20.0) as srv:
                self.assertEqual(srv.status()["where"], "processor")
                c1, _, _ = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "arc", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(c1, 200)

            meas = run_cli(env, ["measure", "--seconds", "1", "--interval", "1", "--label", "arc", "--quiet"])
            self.assertEqual(meas.returncode, 0, msg=meas.stderr + meas.stdout)
            mdirs = sorted(env.runs_dir().glob("*-measure-arc"))
            self.assertTrue(mdirs, msg=f"No measure dir created under {env.runs_dir()}")
            samples = [json.loads(line) for line in (mdirs[-1] / "samples.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertTrue(samples)
            app_rec = samples[0]["apps"].get("game.exe") or samples[0]["apps"].get("system") or {}
            self.assertEqual(app_rec.get("vram", 0) + app_rec.get("vram_igpu", 0), 524288 * KiB)

        # Part 2: integrated Intel xe cycle-based fdinfo neighbor eviction
        with IsolatedEnv(profile="desktop-arc", backends=("vulkan",)) as env:
            igpu = env.sysroot / "sys" / "bus" / "pci" / "devices" / "0000:00:02.0"
            igpu.mkdir(parents=True, exist_ok=True)
            (igpu / "class").write_text("0x030000\n", encoding="utf-8")
            (igpu / "vendor").write_text("0x8086\n", encoding="utf-8")
            (igpu / "device").write_text("0xa7a0\n", encoding="utf-8")
            (igpu / "boot_vga").write_text("0\n", encoding="utf-8")
            (igpu / "driver").symlink_to("../../../bus/pci/drivers/xe")
            (igpu / "power").mkdir(parents=True, exist_ok=True)
            (igpu / "power" / "runtime_status").write_text("active\n", encoding="utf-8")
            drm_cls = env.sysroot / "sys" / "class" / "drm"
            for sub in ("card1", "renderD129"):
                sub_dir = drm_cls / sub
                sub_dir.mkdir(parents=True, exist_ok=True)
                dev_link = sub_dir / "device"
                if dev_link.is_symlink() or dev_link.exists():
                    dev_link.unlink()
                dev_link.symlink_to("../../../bus/pci/devices/0000:00:02.0")
            dri_node = env.sysroot / "dev" / "dri" / "renderD129"
            dri_node.touch()
            os.chmod(dri_node, 0o660)
            env.set_vulkan_icd(
                layers={"VkLayer_MESA_device_select.json": {"file_format_version": "1.0.0", "layer": {"name": "VK_LAYER_MESA_device_select"}}}
            )
            env.write_config({"gpu": "0000:00:02.0"})
            gguf = env.write_gguf("xe.gguf", layers=4)
            env.write_models(f'[models.xe]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {"device_line": "load_backend: using device Vulkan0 (Intel Iris Xe) (0000:00:02.0) - 8000 MiB free"},
                {"responses": [{"text": "xe-cpu-ok"}]},
            ])

            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv:
                self.assertEqual(srv.status()["where"], "card")
                cyc, tot = 0, 1_000_000_000
                for _ in range(18):
                    env.add_proc_fdinfo(
                        701,
                        5,
                        "renderD129",
                        {
                            "drm-driver": "xe",
                            "drm-pdev": "0000:00:02.0",
                            "drm-cycles-rcs": str(cyc),
                            "drm-total-cycles-rcs": str(tot),
                        },
                        comm="xe-game",
                    )
                    cyc += 400_000_000
                    tot += 500_000_000
                    time.sleep(0.5)
                    if srv.status().get("where") == "processor":
                        break
                st = _poll_until(
                    lambda: (lambda s: s if s.get("where") == "processor" else None)(srv.status()),
                    timeout=8.0,
                    msg="xe cycle-based neighbor eviction",
                )
                self.assertIn("xe-game", st.get("off_card") or "")
                self.assertIn("keeping the graphics card busy", st.get("off_card") or "")

    # ---- Workflows #21-#23: Newer Architectures & Catalog ----

    def test_wf21_looped_arch_inkling2_partial_offload(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            env.set_vram_used("0000:03:00.0", 9 * GiB)
            env.set_gpu_busy("0000:03:00.0", 0)
            gguf = env.write_gguf(
                "looped.gguf",
                arch="inkling2_loop",
                name="inkling-loop",
                layers=8,
                cols=16384,
                rows=16384,
                quant_type=8,
                loop_start=1,
                loop_end=7,
                loop_count=3,
            )
            env.write_models(f'[models.looped]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios([{"responses": [{"text": "looped-reply-ok"}]}])

            plan = run_cli(env, ["plan", "looped", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            m = re.search(r"(\d+) of 8 layers", plan.stdout)
            self.assertIsNotNone(m, msg=plan.stdout)
            n_phys = int(m.group(1))
            self.assertGreaterEqual(n_phys, 1)
            self.assertLess(n_phys, 8)
            expected_ngl = sum(3 if 1 <= i < 7 else 1 for i in range(8 - n_phys, 8)) + 1
            self.assertGreater(expected_ngl, n_phys + 1)
            self.assertIn(f"-ngl {expected_ngl}", plan.stdout)

            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv:
                self.assertEqual(srv.status()["where"], "card")
                self.assertEqual(env.llama_server_calls()[-1]["parsed"].get("-ngl"), str(expected_ngl))
                code, _, resp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "looped", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(resp["choices"][0]["message"]["content"], "looped-reply-ok")

    def test_wf22_gemma4_shared_kv_and_per_layer_token_embd(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            env.set_vram_used("0000:03:00.0", 12 * GiB)
            env.set_gpu_busy("0000:03:00.0", 0)
            gguf = env.write_gguf(
                "gemma4.gguf",
                arch="gemma4",
                name="gemma4-26b-test",
                layers=6,
                cols=4096,
                rows=4096,
                quant_type=2,
                swa_window=1024,
                swa_pattern=4,
                shared_kv_layers=2,
                key_length=256,
                key_length_swa=128,
                value_length=256,
                value_length_swa=128,
                per_layer_token_embd=False,
                extra_tensors=[("per_layer_token_embd.weight", [65536, 65536], 8)],
            )
            env.write_models(f'[models.gemma4]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios([{"responses": [{"text": "gemma4-ok"}]}])

            plan = run_cli(env, ["plan", "gemma4", "--allow-gpu"])
            self.assertEqual(plan.returncode, 0, msg=plan.stderr + plan.stdout)
            self.assertIn("6 of 6 layers", plan.stdout)
            self.assertIn("--device Vulkan0 -ngl 7", plan.stdout)
            m_ram = re.search(r"Weights kept in RAM:\s*(\d+\.\d+) GiB", plan.stdout)
            self.assertIsNotNone(m_ram, msg=plan.stdout)
            self.assertGreaterEqual(float(m_ram.group(1)), 4.0)

            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv:
                self.assertEqual(srv.status()["where"], "card")
                self.assertEqual(env.llama_server_calls()[-1]["parsed"].get("-ngl"), "7")
                code, _, resp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "gemma4", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(resp["choices"][0]["message"]["content"], "gemma4-ok")

            env.set_fit_params_script([
                {"ctx": 16384, "model_mib": 300, "context_mib": 1800, "compute_mib": 256},
                {"ctx": 32768, "model_mib": 300, "context_mib": 3000, "compute_mib": 256},
            ])
            env.write_models(f'[models.gemma4]\nfile = "{gguf}"\nctx = 32768\n')
            plan_shared = run_cli(
                env,
                [
                    "plan", "gemma4", "--allow-gpu",
                    "--min-ctx", "32768",
                    "--pretend-vram-free", "3072",
                    "--pretend-ram-avail", "49152",
                ],
            )
            self.assertEqual(plan_shared.returncode, 0, msg=plan_shared.stderr + plan_shared.stdout)
            self.assertIn("2 of 6 layers", plan_shared.stdout)
            self.assertIn("-ngl 3", plan_shared.stdout)

    def test_wf23_nextn_mtp_and_external_lora_and_draft(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            env.set_vram_used("0000:03:00.0", 1 * GiB)
            env.set_gpu_busy("0000:03:00.0", 0)
            nextn = env.write_gguf("nextn.gguf", arch="deepseek2", name="nextn-mtp", layers=6, nextn_predict_layers=1)
            base = env.write_gguf("base.gguf", arch="llama", name="base-llama", layers=4)
            base2 = env.write_gguf("base2.gguf", arch="llama", name="base-llama-draft", layers=4)
            draft = env.write_gguf("draft.gguf", arch="llama", name="tiny-draft", layers=2)
            lora = env.write_lora("adapter.gguf", alpha=16.0, layers=4)
            env.write_models(
                f'folders = ["{env.models}"]\n\n'
                "[models.mtp]\n"
                f'file = "{nextn}"\n'
                'spec-type = "draft-mtp"\n'
                "spec-draft-n-max = 4\n"
                "spec-draft-n-min = 1\n"
                "spec-draft-p-min = 0.5\n"
                "\n[models.with_lora]\n"
                f'file = "{base}"\n'
                f'lora = "{lora}"\n'
                "ctx = 4096\n"
                "\n[models.with_draft]\n"
                f'file = "{base2}"\n'
                f'model-draft = "{draft}"\n'
                "ctx = 4096\n"
            )
            env.set_llama_server_scenarios([{"responses": [{"text": "mtp-ok", "repeat": True}]}])

            plan_mtp = run_cli(env, ["plan", "mtp", "--allow-gpu"])
            self.assertEqual(plan_mtp.returncode, 0, msg=plan_mtp.stderr + plan_mtp.stdout)
            for snippet in (
                "Multi-token prediction drafting (spec-type draft-mtp)",
                "--spec-type draft-mtp",
                "--spec-draft-n-max 4",
            ):
                self.assertIn(snippet, plan_mtp.stdout)

            plan_lora = run_cli(env, ["plan", "with_lora", "--allow-gpu"])
            self.assertEqual(plan_lora.returncode, 0, msg=plan_lora.stderr + plan_lora.stdout)
            self.assertIn("--lora", plan_lora.stdout)

            plan_draft = run_cli(env, ["plan", "with_draft", "--allow-gpu"])
            self.assertEqual(plan_draft.returncode, 0, msg=plan_draft.stderr + plan_draft.stdout)
            self.assertIn("--model-draft", plan_draft.stdout)

            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv:
                code, _, mlist = http_json(srv.base_url, "/v1/models")
                self.assertEqual(code, 200)
                ids = [m["id"] for m in mlist["data"]]
                self.assertNotIn("adapter", ids)
                for expected in ("mtp", "with_lora", "with_draft"):
                    self.assertIn(expected, ids)

                c_mtp, _, r_mtp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "mtp", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(c_mtp, 200)
                self.assertEqual(r_mtp["choices"][0]["message"]["content"], "mtp-ok")
                mtp_call = env.llama_server_calls()[-1]["parsed"]
                self.assertEqual(mtp_call.get("--spec-type"), "draft-mtp")
                self.assertEqual(mtp_call.get("--spec-draft-n-min"), "1")
                self.assertEqual(mtp_call.get("--spec-draft-p-min"), "0.5")

    # ---- Workflows #24-#29: Streaming, Concurrency, Auth, Thermal, Reserve, Reload ----

    def test_wf24_long_prompt_streaming_keepalive_and_disconnect_abort(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            gguf = env.write_gguf("slow.gguf", layers=4)
            env.write_models(f'[models.slow]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios([
                {
                    "responses": [
                        {"post_header_delay_s": 16.5, "chunks": ["delayed ", "ok"]},
                        {"first_token_delay_s": 10.0, "chunks": ["should-abort"]},
                    ]
                }
            ])

            with ServeProcess(env, timeout=20.0) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "slow", "stream": True, "messages": [{"role": "user", "content": "long prompt"}]},
                    timeout=30.0,
                )
                self.assertEqual(code, 200)
                self.assertTrue(any(ev == ":" for ev, _ in events), msg=f"Expected SSE keep-alive comment: {events!r}")
                self.assertEqual(_collect_sse_text(events), "delayed ok")
                self.assertEqual(events[-1], (None, "[DONE]"))

                before_reqs = len([r for r in env.llama_server_requests() if r["path"] == "/v1/chat/completions"])
                payload = json.dumps({"model": "slow", "stream": True, "messages": [{"role": "user", "content": "abort"}]}).encode("utf-8")
                req = (
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{srv.port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(payload)}\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode("ascii") + payload
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                try:
                    sock.settimeout(5.0)
                    sock.connect(("127.0.0.1", srv.port))
                    sock.sendall(req)
                    _poll_until(
                        lambda: len([r for r in env.llama_server_requests() if r["path"] == "/v1/chat/completions"]) > before_reqs,
                        timeout=3.0,
                        interval=0.05,
                        msg="2nd chat request hit FakeLlamaServer",
                    )
                finally:
                    sock.close()

                t_close = time.monotonic()
                aborted = False
                while time.monotonic() - t_close < 4.5:
                    st = srv.status()
                    if st["answers_in_progress"] == 0 and st["answers_being_written"] == 0:
                        aborted = True
                        break
                    time.sleep(0.15)
                elapsed = time.monotonic() - t_close
                self.assertTrue(aborted, f"Client disconnect during first_token_delay_s not aborted promptly ({elapsed:.2f}s)")
                self.assertLess(elapsed, 3.0)

    def test_wf25_multi_protocol_concurrent_queueing(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            m1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            m2 = env.write_gguf("m2.gguf", name="m2", layers=4)
            env.write_models(
                'default = "m1"\n'
                f'[models.m1]\nfile = "{m1}"\nctx = 4096\n'
                f'[models.m2]\nfile = "{m2}"\nctx = 4096\n'
            )
            env.set_llama_server_scenarios([
                {"responses": [{"text": "A-from-m1", "post_header_delay_s": 2.5}]},
                {"responses": [{"text": "B-from-m2", "post_header_delay_s": 0.2}]},
                {"responses": [{"text": "C-from-m1", "post_header_delay_s": 0.2}]},
            ])

            with ServeProcess(env, timeout=20.0) as srv:
                self.assertEqual(srv.status()["model"], "m1")
                res: dict[str, Any] = {}

                def _client(key: str, path: str, body: dict[str, Any]) -> None:
                    try:
                        code, _, evs = http_sse(srv.base_url, path, body=body, timeout=25.0)
                        res[key] = (code, evs, time.monotonic())
                    except BaseException as exc:
                        res[f"{key}_err"] = exc

                t_a = threading.Thread(
                    target=_client,
                    args=("A", "/v1/chat/completions", {"model": "m1", "stream": True, "messages": [{"role": "user", "content": "A"}]}),
                    daemon=True,
                )
                t_a.start()
                _poll_until(lambda: srv.status()["answers_being_written"] == 1, timeout=4.0, interval=0.1, msg="Client A writing")

                t_b = threading.Thread(
                    target=_client,
                    args=("B", "/v1/messages", {"model": "m2", "stream": True, "max_tokens": 64, "messages": [{"role": "user", "content": "B"}]}),
                    daemon=True,
                )
                t_b.start()
                _poll_until(lambda: srv.status().get("switching_to") == "m2", timeout=4.0, interval=0.1, msg="Client B holds switch ticket")

                t_c = threading.Thread(
                    target=_client,
                    args=("C", "/v1/responses", {"model": "m1", "stream": True, "input": "C"}),
                    daemon=True,
                )
                t_c.start()

                for th in (t_a, t_b, t_c):
                    th.join(timeout=20.0)
                    self.assertFalse(th.is_alive())
                for k in ("A_err", "B_err", "C_err"):
                    self.assertIsNone(res.get(k), msg=repr(res.get(k)))

                c_a, ev_a, done_a = res["A"]
                c_b, ev_b, done_b = res["B"]
                c_c, ev_c, done_c = res["C"]
                self.assertEqual((c_a, c_b, c_c), (200, 200, 200))
                self.assertEqual(_collect_sse_text(ev_a), "A-from-m1")

                msg_text = "".join(
                    (json.loads(d).get("delta") or {}).get("text", "")
                    for n, d in ev_b
                    if n == "content_block_delta" and (json.loads(d).get("delta") or {}).get("type") == "text_delta"
                )
                self.assertEqual(msg_text, "B-from-m2")

                resp_text = "".join(
                    json.loads(d).get("delta", "")
                    for n, d in ev_c
                    if n == "response.output_text.delta"
                )
                self.assertEqual(resp_text, "C-from-m1")

                self.assertLess(done_a, done_b)
                self.assertLess(done_b, done_c)
                self.assertEqual([c["parsed"].get("-a") for c in env.llama_server_calls()], ["m1", "m2", "m1"])

    def test_wf26_api_key_auth_ipv6_and_browser_extension_cors(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            gguf = env.write_gguf("auth.gguf", layers=4)
            env.write_models(f'[models.mymodel]\nfile = "{gguf}"\nctx = 4096\n')
            key_file = env.root / "api.key"
            key_file.write_text("# comment\ne2e-secret-token\n", encoding="utf-8")
            port = _allocate_dual_stack_port()

            with ServeProcess(
                env,
                ["--api-key-file", str(key_file)],
                port=port,
                headers={"Authorization": "Bearer e2e-secret-token"},
                timeout=20.0,
            ) as srv:
                opt_code, opt_hdrs, _ = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    method="OPTIONS",
                    headers={
                        "Origin": "chrome-extension://abcdef123456",
                        "Access-Control-Request-Headers": "Authorization, Content-Type, X-Stainless-OS",
                    },
                )
                self.assertEqual(opt_code, 204)
                self.assertEqual(opt_hdrs.get("access-control-allow-origin"), "chrome-extension://abcdef123456")
                allow_hdrs = opt_hdrs.get("access-control-allow-headers", "").lower()
                self.assertTrue("x-stainless-" in allow_hdrs or "x-stainless-os" in allow_hdrs, msg=allow_hdrs)

                ipv6_url = f"http://[::1]:{port}"
                try:
                    u_code, u_hdrs, u_body = http_json(ipv6_url, "/v1/models/mymodel")
                except OSError as ex:
                    self.fail(f"IPv6 [::1] listener failed: {ex}")
                self.assertEqual(u_code, 401)
                self.assertIn("www-authenticate", u_hdrs)
                self.assertEqual(u_body["error"]["code"], 401)
                self.assertTrue(u_body["error"].get("type"))

                try:
                    a_code, a_hdrs, a_body = http_json(
                        ipv6_url,
                        "/v1/models/mymodel",
                        headers={
                            "Authorization": "Bearer e2e-secret-token",
                            "Origin": "chrome-extension://abcdef123456",
                        },
                    )
                    m_code, _, _ = http_json(
                        ipv6_url,
                        "/v1/models/missing",
                        headers={"Authorization": "Bearer e2e-secret-token"},
                    )
                    raw_v6 = http_raw("::1", port, b"GET /health HTTP/1.1\r\nHost: [::1]\r\nConnection: close\r\n\r\n", ipv6=True)
                except OSError as ex:
                    self.fail(f"IPv6 [::1] request failed: {ex}")
                self.assertEqual(a_code, 200)
                self.assertEqual(a_body["id"], "mymodel")
                self.assertIsInstance(a_body.get("created"), int)
                self.assertEqual(a_hdrs.get("access-control-allow-origin"), "chrome-extension://abcdef123456")
                self.assertEqual(m_code, 404)
                self.assertIn(b"200 OK", raw_v6)

    def test_wf27_thermal_throttling_and_devcoredump_recovery(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            env.set_vram_used("0000:03:00.0", 1 * GiB)
            env.set_gpu_busy("0000:03:00.0", 0)
            env.set_temp("0000:03:00.0", 80_000, 100_000)
            gguf = env.write_gguf("therm.gguf", layers=4)
            env.write_models(f'[models.therm]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_server_scenarios([{"responses": [{"chunks": ["t1-", "t2"], "post_header_delay_s": 0.5, "repeat": True}]}])

            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv:
                self.assertEqual(srv.status()["where"], "card")
                env.set_temp("0000:03:00.0", 104_000, 100_000)
                st = _poll_until(
                    lambda: (lambda s: s if s.get("where") == "processor" and s.get("ready") else None)(srv.status()),
                    timeout=12.0,
                    msg="thermal throttling offload",
                )
                self.assertIn("too hot", st.get("off_card") or "")
                c_ok, _, _ = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "therm", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(c_ok, 200)

            env.set_temp("0000:03:00.0", 60_000, 100_000)
            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv2:
                self.assertEqual(srv2.status()["where"], "card")
                env.set_devcoredump("0000:03:00.0", True)
                st2 = _poll_until(
                    lambda: (lambda s: s if s.get("where") == "processor" and s.get("ready") else None)(srv2.status()),
                    timeout=8.0,
                    msg="devcoredump immediate kill and processor fallback",
                )
                self.assertIn("crash report", st2.get("off_card") or "")

            doc_cd = run_cli(env, ["doctor"])
            self.assertEqual(doc_cd.returncode, 0)
            self.assertIn("crash report", doc_cd.stdout)
            env.set_devcoredump("0000:03:00.0", False)
            doc_clear = run_cli(env, ["doctor"])
            self.assertEqual(doc_clear.returncode, 0)
            self.assertNotIn("crash report", doc_clear.stdout)

    def test_wf28_learned_desktop_reserve_contamination_resistance(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            pci = "0000:03:00.0"
            reserve_file = env.runs_dir() / f"desktop-{pci}.json"
            reserve_file.parent.mkdir(parents=True, exist_ok=True)
            gguf = env.write_gguf("res.gguf", layers=4)
            env.write_models(f'[models.res]\nfile = "{gguf}"\nctx = 4096\n')

            now_min = int(time.time() // 60)
            # 1. Single-window spike in 1 of 20 disjoint 10-min windows -> ignored at 95th percentile.
            notes1: dict[str, list[int]] = {}
            for off in range(200):
                m = now_min - 210 + off
                val = 3500 * MiB if 100 <= off < 110 and off == 105 else 500 * MiB
                notes1[str(m)] = [500 * MiB, val]
            reserve_file.write_text(json.dumps(notes1), encoding="utf-8")

            doc1 = run_cli(env, ["doctor"])
            self.assertEqual(doc1.returncode, 0)
            self.assertIn("left free for your desktop: 2.0 GiB", doc1.stdout)
            self.assertNotIn("note: lodger learned", doc1.stdout)
            plan1 = run_cli(env, ["plan", "res", "--allow-gpu"])
            self.assertEqual(plan1.returncode, 0)
            self.assertIn("Kept back: 2.0 GiB", plan1.stdout)

            # 2. Multi-window 4.2 GiB rise -> elevated capped reserve + warning, then live unlink resets cleanly.
            notes2: dict[str, list[int]] = {}
            for off in range(100):
                m = now_min - 110 + off
                win = off // 10
                hi = 4700 * MiB if win < 5 and (off % 10) == 5 else 500 * MiB
                notes2[str(m)] = [500 * MiB, hi]
            reserve_file.write_text(json.dumps(notes2), encoding="utf-8")

            doc2 = run_cli(env, ["doctor"])
            self.assertEqual(doc2.returncode, 0)
            self.assertIn("note: lodger learned", doc2.stdout)
            m_keep = re.search(r"left free for your desktop: (\d+\.\d+) GiB", doc2.stdout)
            self.assertIsNotNone(m_keep, msg=doc2.stdout)
            self.assertGreater(float(m_keep.group(1)), 2.0)

            with ServeProcess(env, ["--allow-gpu"], timeout=25.0) as srv:
                self.assertEqual(srv.status()["where"], "card")
                time.sleep(1.5)
                reserve_file.unlink()
                _poll_until(lambda: reserve_file.exists(), timeout=14.0, interval=0.5, msg="reserve note rewritten after delete")
                reloaded = json.loads(reserve_file.read_text(encoding="utf-8"))
                self.assertLessEqual(len(reloaded), 2, msg=f"In-memory reserve notes resurrected deleted history: {len(reloaded)}")

            doc3 = run_cli(env, ["doctor"])
            self.assertEqual(doc3.returncode, 0)
            self.assertIn("left free for your desktop: 2.0 GiB", doc3.stdout)
            self.assertNotIn("note: lodger learned", doc3.stdout)

    def test_wf29_corrupt_models_toml_and_sighup_recovery(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            m1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            m2 = env.write_gguf("m2.gguf", name="m2", layers=4)
            env.write_models(f'[models.m1]\nfile = "{m1}"\nctx = 4096\n')
            env.set_llama_server_scenarios([{"responses": [{"text": "still-alive", "repeat": True}]}])

            with ServeProcess(env, timeout=20.0) as srv:
                self.assertTrue(srv.status()["ready"])
                self.assertEqual(len(env.llama_server_calls()), 1)

                env.write_models('[models.bad\nfile = ')
                c_bad, _, b_bad = http_json(srv.base_url, "/lodger/reload", body={})
                self.assertEqual(c_bad, 422)
                self.assertFalse(b_bad["reloaded"])
                self.assertTrue(b_bad["error"])
                self.assertEqual(b_bad["models"], ["m1"])

                srv.sighup()
                time.sleep(1.5)
                st = srv.status()
                self.assertTrue(st["ready"])
                self.assertEqual(st["engine"]["model"], "m1")
                self.assertTrue(st["models_file"]["error"])
                self.assertEqual(len(env.llama_server_calls()), 1)

                c_chat, _, b_chat = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m1", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(c_chat, 200)
                self.assertEqual(b_chat["choices"][0]["message"]["content"], "still-alive")

                env.write_models(
                    f'[models.m1]\nfile = "{m1}"\nctx = 4096\n'
                    f'[models.m2]\nfile = "{m2}"\nctx = 4096\n'
                )
                c_ok, _, b_ok = http_json(srv.base_url, "/lodger/reload", body={})
                self.assertEqual(c_ok, 200)
                self.assertTrue(b_ok["reloaded"])
                self.assertIsNone(b_ok["error"])
                self.assertEqual(set(b_ok["models"]), {"m1", "m2"})

                _, _, mlist = http_json(srv.base_url, "/v1/models")
                self.assertEqual({m["id"] for m in mlist["data"]}, {"m1", "m2"})
                self.assertIsNone(srv.status()["models_file"]["error"])
                self.assertEqual(len(env.llama_server_calls()), 1)

    # ---- Workflows #30-#32: Setup/Models, Service, Measure/Stress ----

    def test_wf30_offline_setup_and_models_workflow(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tf:
                for rel, content, mode in (
                    ("llama-b12909/bin/llama-server", b"#!/bin/sh\nexit 0\n", 0o755),
                    ("llama-b12909/bin/llama-fit-params", b"#!/bin/sh\nexit 0\n", 0o755),
                    ("llama-b12909/bin/llama-cli", b"#!/bin/sh\nexit 0\n", 0o755),
                    ("llama-b12909/lib/libllama.so", b"", 0o644),
                    ("llama-b12909/lib/libggml-vulkan.so", b"", 0o644),
                ):
                    ti = tarfile.TarInfo(rel)
                    ti.size = len(content)
                    ti.mode = mode
                    tf.addfile(ti, io.BytesIO(content))
            tar_bytes = buf.getvalue()
            tar_sha = hashlib.sha256(tar_bytes).hexdigest()

            stub_gguf = env.write_gguf(env.root / "stub.gguf", arch="llama", name="granite-stub", layers=4)
            gguf_bytes = stub_gguf.read_bytes()
            observed_ranges: list[str] = []

            release_obj = {
                "tag_name": "b12909",
                "draft": False,
                "assets": [
                    {
                        "name": "llama-b12909-bin-ubuntu-vulkan-x64.tar.gz",
                        "digest": f"sha256:{tar_sha}",
                        "size": len(tar_bytes),
                        "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b12909/llama-b12909-bin-ubuntu-vulkan-x64.tar.gz",
                    }
                ],
            }

            class _Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args: object) -> None:
                    pass

                def do_GET(self) -> None:
                    if self.path.startswith("/repos/ggml-org/llama.cpp/releases/tags/b12909"):
                        raw = json.dumps(release_obj).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)
                        return
                    if self.path.startswith("/repos/ggml-org/llama.cpp/releases"):
                        raw = json.dumps([release_obj]).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)
                        return
                    if self.path.startswith("/ggml-org/llama.cpp/releases/download/"):
                        self.send_response(200)
                        self.send_header("Content-Type", "application/gzip")
                        self.send_header("Content-Length", str(len(tar_bytes)))
                        self.end_headers()
                        self.wfile.write(tar_bytes)
                        return
                    if "/resolve/" in self.path:
                        rng = self.headers.get("Range", "")
                        observed_ranges.append(rng)
                        m_hdr = re.match(r"bytes=0-(\d+)$", rng)
                        if m_hdr:
                            end = int(m_hdr.group(1))
                            chunk = gguf_bytes[: end + 1]
                            self.send_response(206)
                            self.send_header("Content-Range", f"bytes 0-{len(chunk) - 1}/{2244011552}")
                            self.send_header("Content-Length", str(len(chunk)))
                            self.end_headers()
                            self.wfile.write(chunk)
                            return
                        m_res = re.match(r"bytes=(\d+)-$", rng)
                        start = int(m_res.group(1)) if m_res else 0
                        part = b"X" * 4096
                        self.send_response(206 if m_res else 200)
                        if m_res:
                            self.send_header("Content-Range", f"bytes {start}-{start + len(part) - 1}/{2244011552}")
                        self.send_header("Content-Length", str(len(part)))
                        self.end_headers()
                        self.wfile.write(part)
                        return
                    self.send_response(404)
                    self.end_headers()

            httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                http_map = json.dumps({
                    "https://api.github.com": f"http://127.0.0.1:{port}",
                    "https://github.com": f"http://127.0.0.1:{port}",
                    "https://huggingface.co": f"http://127.0.0.1:{port}",
                })

                setup_res = run_cli(
                    env,
                    ["setup", "--backend", "vulkan", "--tag", "b12909"],
                    extra_env={"LODGER_E2E_HTTP_MAP": http_map},
                )
                self.assertEqual(setup_res.returncode, 0, msg=setup_res.stderr + setup_res.stdout)
                cur = env.data_home / "lodger" / "llama.cpp" / "current"
                self.assertEqual(cur.resolve(), (env.data_home / "lodger" / "llama.cpp" / "b12909-vulkan").resolve())
                doc = run_cli(env, ["doctor"], extra_env={"LODGER_LLAMA_CPP": ""})
                self.assertEqual(doc.returncode, 0)
                self.assertIn("b12909-vulkan", doc.stdout)

                models_res = run_cli(env, ["models"], extra_env={"LODGER_E2E_HTTP_MAP": http_map})
                self.assertEqual(models_res.returncode, 0, msg=models_res.stderr + models_res.stdout)
                self.assertIn("granite-4.2-3b", models_res.stdout)
                self.assertIn("yes:", models_res.stdout)
                self.assertTrue(list((env.cache_home / "lodger" / "headers").glob("granite-4.2-3b-*.gguf")))

                get1 = run_cli(env, ["models", "get", "granite-4.2-3b"], extra_env={"LODGER_E2E_HTTP_MAP": http_map})
                self.assertNotEqual(get1.returncode, 0)
                self.assertIn("ended early", get1.stderr + get1.stdout)
                part_file = env.data_home / "lodger" / "models" / "granite-4.2-3b.gguf.part"
                self.assertEqual(part_file.stat().st_size, 4096)

                get2 = run_cli(env, ["models", "get", "granite-4.2-3b"], extra_env={"LODGER_E2E_HTTP_MAP": http_map})
                self.assertNotEqual(get2.returncode, 0)
                self.assertIn("bytes=4096-", observed_ranges)
                self.assertEqual(part_file.stat().st_size, 8192)
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_wf31_systemd_service_lifecycle(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            unit_file = env.config_home / "systemd" / "user" / "lodger.service"

            r1 = run_cli(env, ["service", "install", "--idle", "10"])
            self.assertEqual(r1.returncode, 0, msg=r1.stderr + r1.stdout)
            self.assertTrue(unit_file.is_file())
            self.assertIn("--idle 10", unit_file.read_text(encoding="utf-8"))
            calls1 = env.shim_calls("systemctl")
            self.assertTrue(any("daemon-reload" in c["argv"] for c in calls1))
            self.assertTrue(any("enable" in c["argv"] and "--now" in c["argv"] and "lodger.service" in c["argv"] for c in calls1))

            env.configure_shim(
                "systemctl",
                rules=[
                    {"contains": "is-active", "stdout": "active\n", "returncode": 0},
                    {"contains": "is-enabled", "stdout": "enabled\n", "returncode": 0},
                    {"contains": "FragmentPath", "stdout": f"{unit_file}\n", "returncode": 0},
                    {"contains": "ExecStart", "stdout": "argv[]=/bin/lodger serve --allow-gpu --idle 10\n", "returncode": 0},
                ],
            )
            r2 = run_cli(env, ["service", "install", "--idle", "5", "--ollama"])
            self.assertEqual(r2.returncode, 0, msg=r2.stderr + r2.stdout)
            txt2 = unit_file.read_text(encoding="utf-8")
            self.assertIn("--idle 5", txt2)
            self.assertIn("--ollama", txt2)
            self.assertTrue(
                any("restart" in c["argv"] for c in env.shim_calls("systemctl")),
                msg="M2 F4.5: service install did not restart active unit on flag change",
            )

            env.write_config("gpu = 123\n")
            st = run_cli(env, ["service", "status"])
            self.assertEqual(st.returncode, 0, msg=st.stderr + st.stdout)
            self.assertIn("lodger.service", st.stdout)

            rm = run_cli(env, ["service", "remove"])
            self.assertEqual(rm.returncode, 0, msg=rm.stderr + rm.stdout)
            self.assertFalse(unit_file.exists())
            self.assertTrue(any("disable" in c["argv"] for c in env.shim_calls("systemctl")))

    def test_wf32_diagnostic_measure_and_stress_workflow(self) -> None:
        with IsolatedEnv(profile="desktop-amd", backends=("vulkan",)) as env:
            env.set_vram_used("0000:03:00.0", 1 * GiB)
            env.set_gpu_busy("0000:03:00.0", 0)
            shutil.rmtree(env.sysroot / "sys" / "class" / "kfd", ignore_errors=True)
            gguf = env.write_gguf("stress.gguf", layers=4)
            env.write_models(f'[models.stressm]\nfile = "{gguf}"\nctx = 4096\n')
            env.set_llama_cli_script({"stdout": "\n> fake llama-cli answer\n\n[ 42.5 t/s ]\n", "returncode": 0})

            # Build a restricted PATH containing shims + python3/sh/nice, excluding coredumpctl and uwsm-app.
            for tool in ("coredumpctl", "uwsm-app"):
                p = env.shim_bin / tool
                if p.exists():
                    p.unlink()
            for bin_name, real_target in (("python3", sys.executable), ("sh", shutil.which("sh")), ("nice", shutil.which("nice"))):
                link = env.shim_bin / bin_name
                if real_target and not link.exists():
                    link.symlink_to(real_target)
            restricted_path = str(env.shim_bin)

            meas = run_cli(env, ["measure", "--seconds", "2", "--interval", "1", "--label", "test/run", "--quiet"])
            self.assertEqual(meas.returncode, 0, msg=meas.stderr + meas.stdout)
            dirs = list(env.runs_dir().glob("*-measure-*"))
            self.assertEqual(len(dirs), 1, msg=f"Expected 1 measure dir, got {dirs!r}")
            self.assertNotIn("/", dirs[0].name)
            self.assertRegex(
                dirs[0].name,
                r"^\d{4}-\d{2}-\d{2}-\d{6}-measure-test[-_]run$",
                msg=f"Unexpected measure dir name {dirs[0].name!r}",
            )
            self.assertTrue((dirs[0] / "samples.jsonl").is_file())
            self.assertTrue((dirs[0] / "summary.md").is_file())

            st_res = run_cli(env, ["stress", "stressm", "--allow-gpu"], extra_env={"PATH": restricted_path})
            self.assertEqual(st_res.returncode, 0, msg=st_res.stderr + st_res.stdout)
            self.assertIn("PASS  1. answer with your apps open", st_res.stdout)
            self.assertIn("Memory log saved in", st_res.stdout)


if __name__ == "__main__":
    unittest.main()
