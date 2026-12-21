"""Tier 2 opaque-box boundary, corner-case, negative, and safety E2E tests for lodger.

Covers Features #4-#5, #7, #10, #12-#14, #25-#32 across Feature Areas A7-A13:
- A7: Watchdog & Launch Safety (#4, #5, #10)
- A8: fdinfo, Neighbors, Fence & Host Safety (#12, #13, #14)
- A9: OpenAI Chat & Responses APIs (#25, #29, #32)
- A10: Anthropic Messages API (#26)
- A11: Ollama API (#28, #29)
- A12: Streaming, Keepalives, Errors, Retries, Races & Slot/HW Safety (#27, #30, #31, #32)
- A13: CLI, Config, PI, Status, CORS & IPv6 (#7, #29, #32)
"""
from __future__ import annotations

import base64
import contextlib
import datetime
import json
import os
import pty
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from tests.e2e.harness import (
    BIN_LODGER,
    IsolatedEnv,
    REPO_ROOT,
    ServeProcess,
    allocate_port,
    http_json,
    http_ndjson,
    http_raw,
    http_sse,
    run_cli,
)

TINY_PNG_B64 = base64.b64encode(
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15c4"
).decode("ascii")
TINY_JPEG_B64 = base64.b64encode(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9").decode("ascii")
TINY_WEBP_B64 = base64.b64encode(b"RIFF\x18\x00\x00\x00WEBPVP8 \x0c\x00\x00\x00\x00\x00\x00\x00").decode("ascii")


def _write_basic_model(env: IsolatedEnv, name: str = "m", *, ctx: int = 4096, mmproj: Path | None = None, extra: str = "") -> Path:
    gguf = env.write_gguf(f"{name}.gguf", name=name, layers=4)
    lines = [f"[models.{name}]", f'file = "{gguf}"', f"ctx = {ctx}"]
    if mmproj is not None:
        lines.append(f'mmproj = "{mmproj}"')
    if extra:
        lines.append(extra.rstrip())
    env.write_models("\n".join(lines) + "\n")
    return gguf


def _wait_until(pred: Any, timeout: float = 8.0, interval: float = 0.15) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return bool(pred())


def _sse_json_events(events: list[tuple[str | None, str]]) -> list[tuple[str | None, dict[str, Any]]]:
    out: list[tuple[str | None, dict[str, Any]]] = []
    for ev_name, data in events:
        if ev_name == ":" or not data or data == "[DONE]":
            continue
        try:
            obj = json.loads(data)
        except ValueError:
            continue
        if isinstance(obj, dict):
            out.append((ev_name, obj))
    return out


def _chat_sse_text(events: list[tuple[str | None, str]]) -> str:
    parts: list[str] = []
    for _, obj in _sse_json_events(events):
        choices = obj.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            delta = choices[0].get("delta")
            if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                parts.append(delta["content"])
    return "".join(parts)


def _responses_sse_text(events: list[tuple[str | None, str]]) -> str:
    parts: list[str] = []
    for ev_name, obj in _sse_json_events(events):
        kind = ev_name or obj.get("type")
        if kind == "response.output_text.delta" and isinstance(obj.get("delta"), str):
            parts.append(obj["delta"])
    return "".join(parts)


def _messages_sse_text(events: list[tuple[str | None, str]]) -> str:
    parts: list[str] = []
    for ev_name, obj in _sse_json_events(events):
        kind = ev_name or obj.get("type")
        if kind == "content_block_delta":
            delta = obj.get("delta")
            if isinstance(delta, dict) and delta.get("type") == "text_delta" and isinstance(delta.get("text"), str):
                parts.append(delta["text"])
    return "".join(parts)


def _kill_proc(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        with contextlib.suppress(OSError):
            proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            proc.wait(timeout=3.0)


def _run_cli_expect_fast_exit(
    testcase: unittest.TestCase,
    env: IsolatedEnv,
    args: list[str],
    *,
    timeout: float = 3.0,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.Popen(
        [sys.executable, str(BIN_LODGER), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env.env,
        cwd=str(REPO_ROOT),
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
        return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError):
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            proc.communicate(timeout=2.0)
        env.cleanup_pids()
        testcase.fail(f"lodger {' '.join(args)} did not exit within {timeout}s")
    raise AssertionError("unreachable")


# =============================================================================
# Area A7: Watchdog & Launch Safety (Features #4, #5, #10 — 15 tests)
# =============================================================================


class AreaA7WatchdogLaunchSafetyTests(unittest.TestCase):
    # ---- Feature #4: Watchdog router_active timeout / OSError ----

    def test_f04_router_active_timeout_does_not_kill_running_serve_model(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.write_config({"extras": {"llama_router": True}})
            env.configure_shim("systemctl", rules=[{"contains": "is-active", "returncode": 1}])
            env.set_llama_server_scenarios([{"responses": [{"text": "ok-after-stall"}]}])

            with ServeProcess(env, ["--allow-gpu"]) as srv:
                st0 = srv.status()
                self.assertEqual((st0.get("engine") or {}).get("where"), "card")
                before_calls = len([c for c in env.shim_calls("systemctl") if "is-active" in c.get("argv", [])])

                env.configure_shim("systemctl", sleep_s=1.2, is_active_rc=0)
                time.sleep(2.5)

                st1 = srv.status()
                self.assertEqual((st1.get("engine") or {}).get("where"), "card", msg=st1)
                code, _, resp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(resp["choices"][0]["message"]["content"], "ok-after-stall")

                after_calls = [c for c in env.shim_calls("systemctl") if "is-active" in c.get("argv", [])]
                delta_calls = len(after_calls) - before_calls
                self.assertLessEqual(delta_calls, 8, msg=f"router_active polled too frequently: {delta_calls}")

    def test_f04_router_active_timeout_at_start_keeps_off_card(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.write_config({"extras": {"llama_router": True}})
            env.configure_shim("systemctl", sleep_s=1.5, returncode=0)

            res = run_cli(env, ["plan", "m", "--allow-gpu"])
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertIn("llama-router", res.stdout)
            calls = env.fit_params_calls()
            self.assertTrue(calls)
            self.assertTrue(all(c.get("device") == "none" for c in calls), msg=calls)

    def test_f04_router_active_missing_systemctl_oseerror_does_not_crash_or_kill(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.write_config({"extras": {"llama_router": True}})
            no_sc_bin = env.root / "no_sc_bin"
            no_sc_bin.mkdir(parents=True, exist_ok=True)
            for item in env.shim_bin.iterdir():
                if item.name != "systemctl":
                    os.symlink(item, no_sc_bin / item.name)
            for tool in ("sh", "env", "nice", "ionice", "cat", "rm", "mkdir"):
                target = Path("/usr/bin") / tool
                if target.exists() and not (no_sc_bin / tool).exists():
                    os.symlink(target, no_sc_bin / tool)
            if not (no_sc_bin / "python3").exists():
                os.symlink(sys.executable, no_sc_bin / "python3")
            env.set_llama_server_scenarios([{"responses": [{"text": "ok-no-systemctl"}]}])

            with ServeProcess(env, ["--allow-gpu"], extra_env={"PATH": str(no_sc_bin)}) as srv:
                time.sleep(1.5)
                st = srv.status()
                self.assertEqual((st.get("engine") or {}).get("where"), "card", msg=st)
                code, _, resp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(resp["choices"][0]["message"]["content"], "ok-no-systemctl")

    def test_f04_router_coming_activates_mid_run_steps_aside_gracefully(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.write_config({"extras": {"llama_router": True}})
            env.configure_shim("systemctl", is_active_rc=3)

            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual((srv.status().get("engine") or {}).get("where"), "card")
                env.configure_shim("systemctl", is_active_rc=0)
                moved = _wait_until(
                    lambda: (srv.status().get("engine") or {}).get("where") == "processor",
                    timeout=8.0,
                )
                self.assertTrue(moved, msg=srv.status())
                st = srv.status()
                self.assertIn("llama-router", (st.get("off_card") or "") + json.dumps(st.get("events", [])))

    def test_f04_game_guard_flag_blocks_gpu_start_and_evicts(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.write_config({"extras": {"llama_router": True}})
            (env.runtime_dir / "llama-game-guard.router-stopped").write_text("1\n", encoding="utf-8")

            res = run_cli(env, ["run", "m", "--allow-gpu", "--prompt", "hi"])
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertIn("llama-game-guard", res.stdout)
            cli_calls = env.llama_cli_calls()
            self.assertTrue(cli_calls)
            argv = cli_calls[-1]["argv"]
            self.assertIn("--device", argv)
            self.assertEqual(argv[argv.index("--device") + 1], "none")
            self.assertIn("-ngl", argv)
            self.assertEqual(argv[argv.index("-ngl") + 1], "0")

    # ---- Feature #5: Watchdog check_device incremental log & verbosity=3 ----

    def test_f05_missing_device_line_at_verbosity3_does_not_kill_or_stall(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([{"device_line": "", "responses": [{"text": "r1"}, {"text": "r2"}]}])

            with ServeProcess(env, ["--allow-gpu"]) as srv:
                time.sleep(2.0)
                st = srv.status()
                self.assertEqual((st.get("engine") or {}).get("where"), "card", msg=st)
                self.assertTrue((st.get("engine") or {}).get("answering"))
                for expected in ("r1", "r2"):
                    code, _, resp = http_json(
                        srv.base_url,
                        "/v1/chat/completions",
                        body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(code, 200)
                    self.assertEqual(resp["choices"][0]["message"]["content"], expected)

    def test_f05_wrong_pci_in_device_line_late_in_log_triggers_kill(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {"device_line": "load_backend: using device Vulkan0 (Wrong Card) (0000:11:00.0) - 500 MiB free"},
                {"responses": [{"text": "fallback-cpu"}]},
            ])

            with ServeProcess(env, ["--allow-gpu"], wait_ready=False) as srv:
                killed = _wait_until(
                    lambda: "0000:11:00.0" in srv.log_text() and srv.status().get("engine") is None,
                    timeout=10.0,
                )
                self.assertTrue(killed, msg=srv.log_text())
                st = srv.status()
                combined = (st.get("last_fail") or "") + json.dumps(st.get("events", [])) + srv.log_text()
                self.assertIn("0000:11:00.0", combined)

    def test_f05_wrong_card_via_fdinfo_on_second_gpu_kills_engine(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {
                    "device_line": "",
                    "fdinfo": {
                        "fd": 900,
                        "dri_node": "/dev/dri/renderD129",
                        "kv": {
                            "drm-driver": "amdgpu",
                            "drm-pdev": "0000:11:00.0",
                            "drm-client-id": "77",
                            "drm-resident-vram": "512 MiB",
                        },
                    },
                },
                {"responses": [{"text": "cpu-ok"}]},
            ])

            with ServeProcess(env, ["--allow-gpu"], wait_ready=False) as srv:
                killed = _wait_until(
                    lambda: "0000:11:00.0" in srv.log_text() and srv.status().get("engine") is None,
                    timeout=10.0,
                )
                self.assertTrue(killed, msg=srv.log_text())
                combined = (srv.status().get("last_fail") or "") + json.dumps(srv.status().get("events", [])) + srv.log_text()
                self.assertIn("0000:11:00.0", combined)

    def test_f05_cpu_only_model_allocating_vram_in_fdinfo_is_killed(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {
                    "device_line": "",
                    "fdinfo": {
                        "fd": 900,
                        "dri_node": "/dev/dri/renderD128",
                        "kv": {
                            "drm-driver": "amdgpu",
                            "drm-pdev": "0000:03:00.0",
                            "drm-client-id": "78",
                            "drm-resident-vram": "300 MiB",
                        },
                    },
                },
            ])

            with ServeProcess(env, [], wait_ready=False) as srv:
                seen_kill = _wait_until(lambda: "processor only" in srv.log_text(), timeout=10.0)
                self.assertTrue(seen_kill, msg=srv.log_text())

    def test_f05_huge_1mib_log_before_wrong_device_line_still_detected(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            big_prefix = ("x" * 1200 + "\n") * 1000
            env.set_llama_server_scenarios([
                {"device_line": big_prefix + "load_backend: using device Vulkan0 (Bad) (0000:11:00.0) - 500 MiB free"},
                {"responses": [{"text": "cpu-ok"}]},
            ])

            with ServeProcess(env, ["--allow-gpu"], wait_ready=False) as srv:
                killed = _wait_until(
                    lambda: "0000:11:00.0" in srv.log_text() and srv.status().get("engine") is None,
                    timeout=10.0,
                )
                self.assertTrue(killed, msg=srv.log_text())
                self.assertIn("0000:11:00.0", srv.log_text())

    # ---- Feature #10: reap_orphans & non-blocking SIGINT ----

    def test_f10_do_run_reaps_process_orphan_before_planning(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            orphan_env = dict(env.env)
            orphan_env["LODGER_FENCE_NAME"] = "lodger-4194305-1"
            orphan = subprocess.Popen(["sleep", "30"], env=orphan_env)
            try:
                res = run_cli(env, ["run", "m", "--cpu-only", "--prompt", "hi"])
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                self.assertIn("cleaned up:", res.stdout)
                rc = orphan.wait(timeout=3.0)
                self.assertEqual(rc, -signal.SIGKILL)
            finally:
                _kill_proc(orphan)

    def test_f10_do_run_reaps_recycled_pid_orphan_when_cmdline_not_lodger(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            reused = subprocess.Popen(["sleep", "30"], env=env.env)
            orphan = None
            try:
                orphan_env = dict(env.env)
                orphan_env["LODGER_FENCE_NAME"] = f"lodger-{reused.pid}-1"
                orphan = subprocess.Popen(["sleep", "30"], env=orphan_env)
                res = run_cli(env, ["run", "m", "--cpu-only", "--prompt", "hi"])
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                self.assertIn("cleaned up:", res.stdout)
                rc = orphan.wait(timeout=3.0)
                self.assertEqual(rc, -signal.SIGKILL)
                self.assertIsNone(reused.poll())
            finally:
                _kill_proc(orphan)
                _kill_proc(reused)

    def test_f10_serve_reaps_systemd_orphan_unit_on_startup(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.configure_shim(
                "systemctl",
                rules=[{"contains": "list-units", "stdout": "lodger-4194305-2.service loaded active running model\n"}],
            )
            with ServeProcess(env) as srv:
                self.assertTrue(srv.status().get("ready"))
            calls = env.shim_calls("systemctl")
            argvs = [c.get("argv", []) for c in calls]
            self.assertIn(["--user", "kill", "-s", "KILL", "lodger-4194305-2.service"], argvs)
            self.assertIn(["--user", "stop", "lodger-4194305-2.service"], argvs)
            self.assertFalse(any("lodger.service" in " ".join(a) for a in argvs if "kill" in a or "stop" in a))

    def test_f10_do_run_does_not_reap_live_lodger_process_orphan(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            dummy = None
            with ServeProcess(env, ["--idle", "5"]) as srv:
                assert srv.proc is not None
                dummy_env = dict(env.env)
                dummy_env["LODGER_FENCE_NAME"] = f"lodger-{srv.proc.pid}-99"
                dummy = subprocess.Popen(["sleep", "30"], env=dummy_env)
                try:
                    res = run_cli(env, ["run", "m", "--cpu-only", "--prompt", "hi"])
                    self.assertEqual(res.returncode, 0, msg=res.stderr)
                    self.assertNotIn(f"lodger-{srv.proc.pid}-99", res.stdout)
                    self.assertIsNone(dummy.poll())
                finally:
                    _kill_proc(dummy)

    def test_f10_do_run_sigint_stops_child_cleanly_without_hanging(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_cli_script({"sleep_s": 20.0})
            proc = subprocess.Popen(
                [sys.executable, str(BIN_LODGER), "run", "m", "--cpu-only", "--prompt", "hi"],
                env=env.env,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                started = _wait_until(lambda: len(env.llama_cli_calls()) >= 1, timeout=8.0, interval=0.05)
                self.assertTrue(started, msg="llama-cli did not start")
                child_pid = int(env.llama_cli_calls()[-1]["pid"])
                time.sleep(0.35)
                proc.send_signal(signal.SIGINT)
                out, err = proc.communicate(timeout=8.0)
                self.assertEqual(proc.returncode, 1, msg=f"out={out!r}\nerr={err!r}")
                self.assertIn("you pressed Ctrl+C", out + err)
                dead = _wait_until(lambda: not _pid_alive(child_pid), timeout=3.0, interval=0.05)
                self.assertTrue(dead, msg=f"child llama-cli {child_pid} leaked")
            finally:
                _kill_proc(proc)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        return stat.rsplit(")", 1)[1].split()[0] not in ("Z", "X")
    except (OSError, IndexError):
        return False


# =============================================================================
# Area A8: fdinfo, Neighbors, Fence & Host Safety (Features #12, #13, #14 — 18 tests)
# =============================================================================


class AreaA8FdinfoNeighborsFenceTests(unittest.TestCase):
    # ---- Feature #12: fdinfo per-engine counters & capacity dilution ----

    def test_f12_amdgpu_compute_engine_busy_evicts_even_with_static_gfx(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env, ["--allow-gpu"], extra_env={"LODGER_BUSY_FRAC": "0.25"}) as srv:
                self.assertEqual((srv.status().get("engine") or {}).get("where"), "card")
                compute_ns = 0
                env.add_proc_fdinfo(
                    99101,
                    7,
                    "renderD128",
                    {
                        "drm-driver": "amdgpu",
                        "drm-pdev": "0000:03:00.0",
                        "drm-client-id": "50",
                        "drm-engine-gfx": "500000000000 ns",
                        "drm-engine-compute": f"{compute_ns} ns",
                    },
                    comm="blender",
                )
                deadline = time.monotonic() + 6.0
                while time.monotonic() < deadline:
                    time.sleep(0.4)
                    compute_ns += 260_000_000
                    env.add_proc_fdinfo(
                        99101,
                        7,
                        "renderD128",
                        {
                            "drm-driver": "amdgpu",
                            "drm-pdev": "0000:03:00.0",
                            "drm-client-id": "50",
                            "drm-engine-gfx": "500000000000 ns",
                            "drm-engine-compute": f"{compute_ns} ns",
                        },
                        comm="blender",
                    )
                    if (srv.status().get("engine") or {}).get("where") == "processor":
                        break
                st = srv.status()
                self.assertEqual((st.get("engine") or {}).get("where"), "processor", msg=st)
                self.assertIn("blender", (st.get("off_card") or "") + json.dumps(st.get("events", [])))

    def test_f12_xe_engine_capacity_4_does_not_dilute_busy_delta(self) -> None:
        """Exercise fdinfo.py's universal drm-engine-capacity-* skip with amdgpu + drm-engine-capacity-compute: 4
        during GPU serving (desktop-amd), complementing planning_hw's desktop-arc xe tests."""
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env, ["--allow-gpu"], extra_env={"LODGER_BUSY_FRAC": "0.25"}) as srv:
                self.assertEqual((srv.status().get("engine") or {}).get("where"), "card")
                compute_ns = 0
                for _ in range(25):
                    compute_ns += 160_000_000
                    env.add_proc_fdinfo(
                        99102,
                        7,
                        "renderD128",
                        {
                            "drm-driver": "amdgpu",
                            "drm-pdev": "0000:03:00.0",
                            "drm-client-id": "51",
                            "drm-engine-compute": f"{compute_ns} ns",
                            "drm-engine-capacity-compute": "4",
                        },
                        comm="compute-app",
                    )
                    time.sleep(0.4)
                    if (srv.status().get("engine") or {}).get("where") == "processor":
                        break
                st = srv.status()
                self.assertEqual((st.get("engine") or {}).get("where"), "processor", msg=st)

    def test_f12_fdinfo_space_before_tab_and_resident_over_total_vram_evicts(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual((srv.status().get("engine") or {}).get("where"), "card")
                fdinfo_p = env.add_proc_fdinfo(99103, 7, "renderD128", {"drm-driver": "amdgpu"}, comm="vram-hog")
                fdinfo_p.write_text(
                    "drm-driver: \tamdgpu\n"
                    "drm-pdev: \t0000:03:00.0\n"
                    "drm-client-id: \t70\n"
                    "drm-resident-vram: \t100 MiB\n"
                    "drm-total-vram: \t100 MiB\n",
                    encoding="utf-8",
                )
                time.sleep(1.5)
                fdinfo_p.write_text(
                    "drm-driver: \tamdgpu\n"
                    "drm-pdev: \t0000:03:00.0\n"
                    "drm-client-id: \t70\n"
                    "drm-resident-vram: \t1200 MiB\n"
                    "drm-total-vram: \t100 MiB\n",
                    encoding="utf-8",
                )
                evicted = _wait_until(
                    lambda: (srv.status().get("engine") or {}).get("where") == "processor",
                    timeout=8.0,
                )
                self.assertTrue(evicted, msg=srv.status())

    def test_f12_duplicate_client_id_across_two_pids_not_double_counted_for_growth(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual((srv.status().get("engine") or {}).get("where"), "card")
                kv = {
                    "drm-driver": "amdgpu",
                    "drm-pdev": "0000:03:00.0",
                    "drm-client-id": "88",
                    "drm-resident-vram": "700 MiB",
                }
                env.add_proc_fdinfo(99104, 7, "renderD128", kv, comm="shared-1")
                time.sleep(1.5)
                env.add_proc_fdinfo(99105, 7, "renderD128", kv, comm="shared-2")
                time.sleep(3.0)
                st = srv.status()
                self.assertEqual((st.get("engine") or {}).get("where"), "card", msg=st)

    def test_f12_video_and_dma_engines_alone_do_not_trigger_busy_eviction(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env, ["--allow-gpu"], extra_env={"LODGER_BUSY_FRAC": "0.25"}) as srv:
                self.assertEqual((srv.status().get("engine") or {}).get("where"), "card")
                ns = 0
                for _ in range(11):
                    ns += 360_000_000
                    env.add_proc_fdinfo(
                        99106,
                        7,
                        "renderD128",
                        {
                            "drm-driver": "amdgpu",
                            "drm-pdev": "0000:03:00.0",
                            "drm-client-id": "52",
                            "drm-engine-gfx": "0 ns",
                            "drm-engine-compute": "0 ns",
                            "drm-engine-dec": f"{ns} ns",
                            "drm-engine-vcn": f"{ns} ns",
                            "drm-engine-dma": f"{ns} ns",
                        },
                        comm="video-player",
                    )
                    time.sleep(0.4)
                st = srv.status()
                self.assertEqual((st.get("engine") or {}).get("where"), "card", msg=st)

    # ---- Feature #13: Neighbors pruning, negative deltas, _unseen ----

    def test_f13_exited_busy_app_pruned_from_busy_since_relaunch_needs_full_window(self) -> None:
        import shutil

        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env, ["--allow-gpu"], extra_env={"LODGER_BUSY_FRAC": "0.25"}) as srv:
                self.assertEqual((srv.status().get("engine") or {}).get("where"), "card")
                for pid in (99110, 99111):
                    ns = 0
                    for _ in range(4):
                        ns += 240_000_000
                        env.add_proc_fdinfo(
                            pid,
                            7,
                            "renderD128",
                            {
                                "drm-driver": "amdgpu",
                                "drm-pdev": "0000:03:00.0",
                                "drm-client-id": str(pid),
                                "drm-engine-gfx": f"{ns} ns",
                            },
                            comm="short-game",
                        )
                        time.sleep(0.3)
                    shutil.rmtree(env.sysroot / "proc" / str(pid), ignore_errors=True)
                    time.sleep(2.2)
                st = srv.status()
                self.assertEqual((st.get("engine") or {}).get("where"), "card", msg=st)

    def test_f13_multi_pid_exit_negative_delta_does_not_suppress_unseen_busy(self) -> None:
        import shutil

        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env, ["--allow-gpu"], extra_env={"LODGER_BUSY_FRAC": "0.25"}) as srv:
                self.assertEqual((srv.status().get("engine") or {}).get("where"), "card")
                for pid, cid in ((99112, "61"), (99113, "62")):
                    env.add_proc_fdinfo(
                        pid,
                        7,
                        "renderD128",
                        {
                            "drm-driver": "amdgpu",
                            "drm-pdev": "0000:03:00.0",
                            "drm-client-id": cid,
                            "drm-engine-gfx": "5000000000 ns",
                        },
                        comm="multi-app",
                    )
                env.set_gpu_busy("0000:03:00.0", 80)
                time.sleep(1.5)
                shutil.rmtree(env.sysroot / "proc" / "99113", ignore_errors=True)
                evicted = _wait_until(
                    lambda: (srv.status().get("engine") or {}).get("where") == "processor",
                    timeout=8.0,
                )
                self.assertTrue(evicted, msg=srv.status())

    def test_f13_unseen_rocm_app_via_whole_card_gpu_busy_evicts(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env, ["--allow-gpu"], extra_env={"LODGER_BUSY_FRAC": "0.25"}) as srv:
                self.assertEqual((srv.status().get("engine") or {}).get("where"), "card")
                env.set_gpu_busy("0000:03:00.0", 75)
                evicted = _wait_until(
                    lambda: (srv.status().get("engine") or {}).get("where") == "processor",
                    timeout=8.0,
                )
                self.assertTrue(evicted, msg=srv.status())
                st = srv.status()
                self.assertIn("look into", (st.get("off_card") or "") + json.dumps(st.get("events", [])))

    def test_f13_unseen_vram_growth_evicts_while_transient_freed_lag_does_not(self) -> None:
        import shutil

        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.add_proc_fdinfo(
                99114,
                7,
                "renderD128",
                {
                    "drm-driver": "amdgpu",
                    "drm-pdev": "0000:03:00.0",
                    "drm-client-id": "63",
                    "drm-resident-vram": "2 GiB",
                },
                comm="seen-app",
            )
            env.set_vram_used("0000:03:00.0", 3 << 30)
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual((srv.status().get("engine") or {}).get("where"), "card")
                shutil.rmtree(env.sysroot / "proc" / "99114", ignore_errors=True)
                time.sleep(0.5)
                env.set_vram_used("0000:03:00.0", 1 << 30)
                time.sleep(2.5)
                self.assertEqual((srv.status().get("engine") or {}).get("where"), "card")

                env.set_vram_used("0000:03:00.0", (2 << 30) + (200 << 20))
                evicted = _wait_until(
                    lambda: (srv.status().get("engine") or {}).get("where") == "processor",
                    timeout=9.0,
                )
                self.assertTrue(evicted, msg=srv.status())

    def test_f13_unseen_rocm_lodger_model_with_kfd_not_misattributed_as_stranger(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env, ["--allow-gpu"], extra_env={"LODGER_BUSY_FRAC": "0.25"}) as srv:
                self.assertEqual((srv.status().get("engine") or {}).get("where"), "card")
                calls = env.llama_server_calls()
                self.assertTrue(calls)
                pid = int(calls[-1]["pid"])
                fd_dir = env.sysroot / "proc" / str(pid) / "fd"
                fd_dir.mkdir(parents=True, exist_ok=True)
                kfd_link = fd_dir / "901"
                if not kfd_link.is_symlink():
                    kfd_link.symlink_to("/dev/kfd")
                env.set_gpu_busy("0000:03:00.0", 85)
                time.sleep(4.5)
                st = srv.status()
                self.assertEqual((st.get("engine") or {}).get("where"), "card", msg=st)

    def test_f13_gpu_busy_percent_out_of_range_ignored_safely(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([{"responses": [{"text": "still-ok"}]}])
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                (env.sysroot / "sys" / "bus" / "pci" / "devices" / "0000:03:00.0" / "gpu_busy_percent").write_text(
                    "255\n", encoding="utf-8"
                )
                time.sleep(4.0)
                self.assertEqual((srv.status().get("engine") or {}).get("where"), "card")
                code, _, resp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(resp["choices"][0]["message"]["content"], "still-ok")

    # ---- Feature #14: Fence timeouts, cgroup cleanup, none pids, pty=True, active_file ----

    def test_f14_systemd_fence_hung_systemctl_does_not_hang_watchdog_or_stop(self) -> None:
        with IsolatedEnv(profile="desktop-amd", fence_mode="systemd") as env:
            _write_basic_model(env)
            env.configure_shim("systemd-run", exec_cmd=True)
            sc_path = env.shim_bin / "systemctl"
            sc_path.write_text(
                "#!/usr/bin/env python3\n"
                "import sys, time\n"
                "argv = sys.argv[1:]\n"
                "if 'is-system-running' in argv:\n"
                "    print('running')\n"
                "    sys.exit(0)\n"
                "if 'list-units' in argv:\n"
                "    sys.exit(0)\n"
                "time.sleep(6.0)\n"
                "sys.exit(1)\n",
                encoding="utf-8",
            )
            os.chmod(sc_path, 0o755)
            env.set_llama_cli_script({"sleep_s": 0.6})
            t0 = time.monotonic()
            res = run_cli(env, ["run", "m", "--cpu-only", "--prompt", "hi"], timeout=20.0)
            elapsed = time.monotonic() - t0
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertLess(elapsed, 14.0)

    def test_f14_none_fence_leader_exits_background_child_still_reaped_on_stop(self) -> None:
        with IsolatedEnv(profile="desktop-amd", fence_mode="none") as env:
            _write_basic_model(env)
            pid_file = env.fake_state / "bg_pid.txt"
            cli_path = env.llama_bin / "llama-cli"
            cli_path.write_text(
                "#!/usr/bin/env python3\n"
                "import pathlib, subprocess\n"
                "p = subprocess.Popen(['sleep', '30'])\n"
                f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8')\n"
                "print('\\n> done\\n[ 10.0 t/s ]')\n",
                encoding="utf-8",
            )
            os.chmod(cli_path, 0o755)

            bg_pid = None
            try:
                res = run_cli(env, ["run", "m", "--cpu-only", "--prompt", "hi"])
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                self.assertTrue(pid_file.exists())
                bg_pid = int(pid_file.read_text(encoding="utf-8").strip())
                dead = _wait_until(lambda: not _pid_alive(bg_pid), timeout=3.0, interval=0.05)
                self.assertTrue(dead, msg=f"background child {bg_pid} survived fenced.stop()")
            finally:
                if bg_pid is not None:
                    with contextlib.suppress(OSError):
                        os.kill(bg_pid, signal.SIGKILL)

    def test_f14_fence_run_timeout_returns_clean_error_and_kills_child(self) -> None:
        with IsolatedEnv(profile="desktop-amd", fence_mode="none") as env:
            _write_basic_model(env)
            env.set_llama_cli_script({"sleep_s": 20.0})
            t0 = time.monotonic()
            res = run_cli(env, ["run", "m", "--cpu-only", "--prompt", "hi", "--runtime", "1"], timeout=12.0)
            elapsed = time.monotonic() - t0
            self.assertEqual(res.returncode, 1, msg=res.stdout + res.stderr)
            self.assertLess(elapsed, 8.0)
            calls = env.llama_cli_calls()
            self.assertTrue(calls)
            child_pid = int(calls[-1]["pid"])
            self.assertFalse(_pid_alive(child_pid), msg=f"timed-out child {child_pid} still alive")

    def test_f14_pty_interactive_run_hands_and_restores_tty(self) -> None:
        with IsolatedEnv(profile="desktop-amd", fence_mode="none") as env:
            _write_basic_model(env)
            cli_path = env.llama_bin / "llama-cli"
            cli_path.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "line = sys.stdin.readline().strip()\n"
                "print(f'pty-echo:{line}', flush=True)\n",
                encoding="utf-8",
            )
            os.chmod(cli_path, 0o755)

            master_fd, slave_fd = pty.openpty()
            proc = None
            chunks: list[bytes] = []
            try:
                proc = subprocess.Popen(
                    [sys.executable, str(BIN_LODGER), "run", "m", "--cpu-only"],
                    stdin=slave_fd,
                    stdout=slave_fd,
                    stderr=slave_fd,
                    env=env.env,
                    cwd=str(REPO_ROOT),
                    start_new_session=True,
                )
                os.close(slave_fd)
                slave_fd = -1

                def _reader() -> None:
                    while True:
                        try:
                            data = os.read(master_fd, 4096)
                        except OSError:
                            break
                        if not data:
                            break
                        chunks.append(data)

                t = threading.Thread(target=_reader, daemon=True)
                t.start()
                time.sleep(0.5)
                os.write(master_fd, b"hello-pty\n")
                rc = proc.wait(timeout=10.0)
                os.close(master_fd)
                master_fd = -1
                t.join(timeout=2.0)
                output = b"".join(chunks).decode("utf-8", errors="replace")
                self.assertEqual(rc, 0, msg=output)
                self.assertIn("pty-echo:hello-pty", output)
            finally:
                if slave_fd >= 0:
                    with contextlib.suppress(OSError):
                        os.close(slave_fd)
                if master_fd >= 0:
                    with contextlib.suppress(OSError):
                        os.close(master_fd)
                _kill_proc(proc)

    def test_f14_cgroup_limit_inactive_file_prevents_false_low_ram_refusal(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_meminfo(32 << 30, 24 << 30)
            (env.sysroot / "proc" / "self").mkdir(parents=True, exist_ok=True)
            (env.sysroot / "proc" / "self" / "cgroup").write_text("0::/user.slice/user-1000.slice/session-1.scope\n", encoding="utf-8")
            cg = env.sysroot / "sys" / "fs" / "cgroup" / "user.slice" / "user-1000.slice"
            cg.mkdir(parents=True, exist_ok=True)
            (cg / "memory.max").write_text(f"{8 << 30}\n", encoding="utf-8")
            (cg / "memory.current").write_text(f"{(6 << 30) + (512 << 20)}\n", encoding="utf-8")
            # Reclaimable clean inactive_file (3.5 GiB - 512 MiB dirty = 3.0 GiB) keeps 4.5 GiB available,
            # while hot active_file is conservatively excluded.
            (cg / "memory.stat").write_text(
                f"inactive_file {(3 << 30) + (512 << 20)}\nfile_dirty {512 << 20}\nactive_file {1 << 30}\n",
                encoding="utf-8",
            )

            res = run_cli(env, ["plan", "m"])
            self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
            self.assertNotIn("REFUSED", res.stdout)

    def test_f14_cgroup_limit_exceeded_without_reclaimable_file_triggers_watchdog_kill(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_meminfo(32 << 30, 24 << 30)
            (env.sysroot / "proc" / "self").mkdir(parents=True, exist_ok=True)
            (env.sysroot / "proc" / "self" / "cgroup").write_text("0::/user.slice/user-1000.slice/session-1.scope\n", encoding="utf-8")
            cg = env.sysroot / "sys" / "fs" / "cgroup" / "user.slice" / "user-1000.slice"
            cg.mkdir(parents=True, exist_ok=True)
            (cg / "memory.max").write_text(f"{8 << 30}\n", encoding="utf-8")
            (cg / "memory.current").write_text(f"{(7 << 30) + (512 << 20)}\n", encoding="utf-8")
            (cg / "memory.stat").write_text("inactive_file 0\nactive_file 0\n", encoding="utf-8")

            with ServeProcess(env, [], wait_ready=False) as srv:
                seen = _wait_until(
                    lambda: any(w in srv.log_text().lower() for w in ("ram", "memory", "enough")),
                    timeout=6.0,
                )
                self.assertTrue(seen, msg=srv.log_text())

    def test_f14_invalid_lodger_fence_env_exits_with_clear_error(self) -> None:
        with IsolatedEnv(profile="desktop-amd", fence_mode="invalid_kind") as env:
            _write_basic_model(env)
            res = run_cli(env, ["run", "m", "--cpu-only", "--prompt", "hi"])
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("LODGER_FENCE must be one of", res.stderr)


# =============================================================================
# Area A9: OpenAI Chat & Responses APIs (Features #25, #29, #32 — 15 tests)
# =============================================================================


class AreaA9OpenAIResponsesTests(unittest.TestCase):
    # ---- Feature #25: OpenAI Responses API ----

    def test_f25_responses_midstream_reasoning_done_does_not_set_finished_prematurely(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {"responses": [{"reasoning": ["think1"], "chunks": ["partA ", "partB "], "drop_after_chunks": 2, "drop_mode": "exit"}]},
                {"responses": [{"chunks": ["partB", " done"]}]},
            ])
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/responses",
                    body={"model": "m", "stream": True, "input": "hi"},
                )
                self.assertEqual(code, 200)
                self.assertEqual(_responses_sse_text(events), "partA partB done")
                parsed = _sse_json_events(events)
                completed = [obj for name, obj in parsed if (name or obj.get("type")) == "response.completed"]
                self.assertEqual(len(completed), 1, msg=parsed)

    def test_f25_responses_midstream_output_text_done_before_tool_call_does_not_finish(self) -> None:
        with self.subTest("uncommitted_tool_call_recovers"):
            with IsolatedEnv(profile="desktop-amd") as env:
                _write_basic_model(env)
                env.set_llama_server_scenarios([
                    {
                        "responses": [
                            {
                                "chunks": ["checking "],
                                "tool_calls": [{"id": "c_cut", "name": "fn", "arguments_chunks": ['{"k":', "1}"]}],
                                "drop_after_chunks": 2,
                                "drop_mode": "exit",
                            }
                        ]
                    },
                    {
                        "responses": [
                            {
                                "tool_calls": [{"id": "c_ok", "name": "fn", "arguments": '{"k":1}'}],
                            }
                        ]
                    },
                ])
                with ServeProcess(env) as srv:
                    code, _, events = http_sse(
                        srv.base_url,
                        "/v1/responses",
                        body={"model": "m", "stream": True, "input": "hi"},
                    )
                    self.assertEqual(code, 200)
                    parsed = _sse_json_events(events)
                    failed = [obj for name, obj in parsed if (name or obj.get("type")) == "response.failed"]
                    self.assertEqual(failed, [], msg=parsed)
                    self.assertEqual(_responses_sse_text(events), "checking ")
                    seqs = [obj.get("sequence_number") for _, obj in parsed]
                    self.assertEqual(seqs, list(range(len(seqs))), msg=seqs)
                    fc_added = [
                        (obj.get("item") or {}).get("call_id")
                        for name, obj in parsed
                        if (name or obj.get("type")) == "response.output_item.added"
                        and (obj.get("item") or {}).get("type") == "function_call"
                    ]
                    self.assertEqual(fc_added, ["c_ok"], msg=parsed)
                    completed = [obj for name, obj in parsed if (name or obj.get("type")) == "response.completed"]
                    self.assertEqual(len(completed), 1, msg=parsed)
                    output = (completed[0].get("response") or {}).get("output") or []
                    self.assertEqual([o.get("type") for o in output], ["message", "function_call"], msg=output)
                    self.assertEqual(output[1].get("call_id"), "c_ok")
                    self.assertEqual(output[1].get("arguments"), '{"k":1}')
                    reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/responses"]
                    self.assertEqual(len(reqs), 2)

        with self.subTest("committed_tool_call_then_second_cut_fails"):
            with IsolatedEnv(profile="desktop-amd") as env:
                _write_basic_model(env)
                env.set_llama_server_scenarios([
                    {
                        "responses": [
                            {
                                "chunks": ["checking "],
                                "tool_calls": [
                                    {"id": "c1", "name": "fn1", "arguments": "{}"},
                                    {"id": "c2", "name": "fn2", "arguments_chunks": ['{"x":', "1}"]},
                                ],
                                "drop_after_chunks": 3,
                                "drop_mode": "exit",
                            }
                        ]
                    },
                    {"responses": [{"text": "unused"}]},
                ])
                with ServeProcess(env) as srv:
                    code, _, events = http_sse(
                        srv.base_url,
                        "/v1/responses",
                        body={"model": "m", "stream": True, "input": "hi"},
                    )
                    self.assertEqual(code, 200)
                    parsed = _sse_json_events(events)
                    fc_added = [
                        (obj.get("item") or {}).get("call_id")
                        for name, obj in parsed
                        if (name or obj.get("type")) == "response.output_item.added"
                        and (obj.get("item") or {}).get("type") == "function_call"
                    ]
                    self.assertEqual(fc_added, ["c1"], msg=parsed)
                    seqs = [obj.get("sequence_number") for _, obj in parsed]
                    self.assertEqual(seqs, list(range(len(seqs))), msg=seqs)
                    failed = [obj for name, obj in parsed if (name or obj.get("type")) == "response.failed"]
                    self.assertTrue(failed, msg=f"Expected response.failed on committed+cut tool_call, got {[n for n, _ in parsed]}")
                    resp_obj = failed[0].get("response") or {}
                    self.assertEqual(resp_obj.get("status"), "failed")
                    err_msg = ((resp_obj.get("error") or {}).get("message") or "").lower()
                    self.assertIn("tool call", err_msg)

    def test_f25_responses_sequence_number_strictly_monotonic_across_move(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {"responses": [{"reasoning": ["r1"], "chunks": ["one ", "two "], "drop_after_chunks": 2, "drop_mode": "exit"}]},
                {"responses": [{"chunks": ["three"]}]},
            ])
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/responses",
                    body={"model": "m", "stream": True, "input": "hi"},
                )
                self.assertEqual(code, 200)
                parsed = _sse_json_events(events)
                self.assertGreater(len(parsed), 5)
                seqs: list[int] = []
                for name, obj in parsed:
                    self.assertIn("sequence_number", obj, msg=f"missing sequence_number in {name}: {obj}")
                    self.assertIsInstance(obj["sequence_number"], int)
                    seqs.append(obj["sequence_number"])
                self.assertEqual(seqs, list(range(len(seqs))), msg=seqs)

    def test_f25_responses_finishing_emits_missing_reasoning_done_and_function_call_done(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {"responses": [{"reasoning": ["r1", "r2"], "drop_after_chunks": 1, "drop_mode": "exit"}]},
                {
                    "responses": [
                        {
                            "reasoning": ["r2"],
                            "chunks": ["ok"],
                            "tool_calls": [{"id": "c1", "name": "fn", "arguments": "{\"k\":1}"}],
                        }
                    ]
                },
            ])
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/responses",
                    body={"model": "m", "stream": True, "input": "hi"},
                )
                self.assertEqual(code, 200)
                parsed = _sse_json_events(events)
                kinds = [name or obj.get("type") for name, obj in parsed]
                self.assertIn("response.reasoning_text.done", kinds, msg=kinds)
                self.assertIn("response.output_text.done", kinds, msg=kinds)
                self.assertIn("response.content_part.done", kinds, msg=kinds)
                self.assertIn("response.function_call_arguments.done", kinds, msg=kinds)
                self.assertIn("response.completed", kinds, msg=kinds)
                item_dones = [obj for name, obj in parsed if (name or obj.get("type")) == "response.output_item.done"]
                self.assertGreaterEqual(len(item_dones), 3, msg=item_dones)

    def test_f25_responses_limit_reached_close_emits_missing_done_and_incomplete(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {"responses": [{"chunks": ["a ", "b ", "c "], "drop_after_chunks": 2, "drop_mode": "exit"}]},
                {"responses": [{"chunks": ["never"]}]},
            ])
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/responses",
                    body={"model": "m", "stream": True, "input": "hi", "max_output_tokens": 2},
                )
                self.assertEqual(code, 200)
                reqs = [r for r in env.llama_server_requests() if r.get("path") == "/v1/responses"]
                self.assertEqual(len(reqs), 1, msg="Engine 2 should not receive a continuation request when max_output_tokens=2 reached")
                self.assertNotIn("never", _responses_sse_text(events))
                parsed = _sse_json_events(events)
                kinds = [name or obj.get("type") for name, obj in parsed]
                self.assertIn("response.output_text.done", kinds)
                self.assertIn("response.content_part.done", kinds)
                self.assertIn("response.output_item.done", kinds)
                incomplete = [obj for name, obj in parsed if (name or obj.get("type")) == "response.incomplete"]
                self.assertEqual(len(incomplete), 1, msg=kinds)
                resp_obj = incomplete[0].get("response") or {}
                self.assertEqual(resp_obj.get("status"), "incomplete")
                self.assertEqual((resp_obj.get("incomplete_details") or {}).get("reason"), "max_output_tokens")

    def test_f25_responses_nonstream_continuation_with_input_list_and_prefill(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {"responses": [{"chunks": ["lo", "x"], "drop_after_chunks": 1, "drop_mode": "exit"}]},
                {"responses": [{"chunks": [" world"]}]},
            ])
            with ServeProcess(env) as srv:
                code, _, payload = http_json(
                    srv.base_url,
                    "/v1/responses",
                    body={
                        "model": "m",
                        "stream": False,
                        "input": [
                            {"role": "user", "content": "hi"},
                            {"role": "assistant", "content": [{"type": "output_text", "text": "Hel"}]},
                        ],
                    },
                )
                self.assertEqual(code, 200, msg=payload)
                self.assertIsInstance(payload, dict)
                output = payload.get("output") or []
                self.assertTrue(output, msg=payload)
                content = output[0].get("content") or []
                self.assertTrue(content, msg=payload)
                self.assertEqual(content[0].get("text"), "lo world")
                self.assertIn("completed_at", payload)
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/responses"]
                self.assertEqual(len(reqs), 2)
                last_inp = reqs[-1]["body"].get("input") or []
                self.assertEqual(last_inp[-1]["content"][0]["text"], "Hello")

    def test_f25_responses_structured_output_cut_fails_stream_and_retries_nonstream(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {
                    "responses": [
                        {"chunks": ['{"a":', "1}"], "drop_after_chunks": 1, "drop_mode": "exit"},
                        {"chunks": ['{"a":', "1}"], "drop_after_chunks": 1, "drop_mode": "exit"},
                    ]
                },
                {"responses": [{"chunks": ['{"a": 1}']}]},
            ])
            with ServeProcess(env) as srv:
                code1, _, events = http_sse(
                    srv.base_url,
                    "/v1/responses",
                    body={"model": "m", "stream": True, "input": "hi", "text": {"format": {"type": "json_object"}}},
                )
                self.assertEqual(code1, 200)
                parsed = _sse_json_events(events)
                failed = [obj for name, obj in parsed if (name or obj.get("type")) == "response.failed"]
                self.assertTrue(failed, msg=parsed)
                err_msg = (((failed[0].get("response") or {}).get("error") or {}).get("message") or "").lower()
                self.assertIn("structured", err_msg)

                code2, _, payload = http_json(
                    srv.base_url,
                    "/v1/responses",
                    body={"model": "m", "stream": False, "input": "hi", "text": {"format": {"type": "json_object"}}},
                )
                self.assertEqual(code2, 200, msg=payload)
                self.assertIsInstance(payload, dict)
                output = payload.get("output") or []
                self.assertTrue(output, msg=payload)
                self.assertEqual(output[0]["content"][0]["text"], '{"a": 1}')

    def test_f25_responses_invalid_input_type_returns_400_openai_error(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env) as srv:
                code, _, payload = http_json(
                    srv.base_url,
                    "/v1/responses",
                    body={"model": "m", "input": 12345},
                )
                self.assertEqual(code, 400, msg=payload)
                self.assertIsInstance(payload, dict)
                err = payload.get("error") or {}
                self.assertEqual(err.get("type"), "invalid_request_error")
                self.assertIn("input", (err.get("message") or "").lower())

    # ---- Feature #29 & #32: OpenAI Chat, Limits, Models, Refused ----

    def test_f29_chat_max_tokens_null_falls_back_to_max_completion_tokens(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {"responses": [{"chunks": ["a ", "b ", "c "], "drop_after_chunks": 2, "drop_mode": "exit"}]},
                {"responses": [{"chunks": ["should-not-run"]}]},
            ])
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={
                        "model": "m",
                        "stream": True,
                        "max_tokens": None,
                        "max_completion_tokens": 2,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                self.assertEqual(code, 200)
                reqs = [r for r in env.llama_server_requests() if r.get("path") == "/v1/chat/completions"]
                self.assertEqual(len(reqs), 1, msg="Engine 2 should not receive a continuation request when max_completion_tokens=2 reached")
                text = _chat_sse_text(events)
                self.assertEqual(text, "a b ")
                self.assertNotIn("should-not-run", text)

    def test_f29_positive_int_rejects_boolean_true_in_max_tokens_and_n(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {"responses": [{"chunks": ["one ", "two ", "three"], "drop_after_chunks": 2, "drop_mode": "exit"}]},
                {"responses": [{"chunks": ["three"]}]},
            ])
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={
                        "model": "m",
                        "stream": True,
                        "max_tokens": True,
                        "max_completion_tokens": True,
                        "n": True,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                self.assertEqual(code, 200)
                self.assertEqual(_chat_sse_text(events), "one two three")

    def test_f29_chat_list_prefill_preserved_on_midstream_continuation(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {"responses": [{"chunks": ["lo", "x"], "drop_after_chunks": 1, "drop_mode": "exit"}]},
                {"responses": [{"chunks": [" world"]}]},
            ])
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={
                        "model": "m",
                        "stream": True,
                        "messages": [
                            {"role": "user", "content": "hi"},
                            {"role": "assistant", "content": [{"type": "text", "text": "Hel"}]},
                        ],
                    },
                )
                self.assertEqual(code, 200)
                self.assertEqual(_chat_sse_text(events), "lo world")
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/chat/completions"]
                self.assertEqual(len(reqs), 2)
                msgs2 = reqs[-1]["body"].get("messages") or []
                self.assertEqual(msgs2[-1]["role"], "assistant")
                self.assertEqual(msgs2[-1]["content"], "Hello")

    def test_f29_chat_n2_or_logprobs_midstream_cut_returns_stream_error(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {
                    "responses": [
                        {"chunks": ["x", "y"], "drop_after_chunks": 1, "drop_mode": "exit"},
                    ]
                },
                {"responses": [{"text": "logprobs-ok"}]},
            ])
            with ServeProcess(env) as srv:
                code1, _, events = http_sse(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": True, "n": 2, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code1, 200)
                parsed = _sse_json_events(events)
                errs = [obj for _, obj in parsed if "error" in obj]
                self.assertTrue(errs, msg=parsed)
                self.assertIn("several answers", ((errs[0].get("error") or {}).get("message") or "").lower())

                code2, _, resp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": False, "logprobs": True, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code2, 200, msg=resp)
                self.assertEqual(resp["choices"][0]["message"]["content"], "logprobs-ok")

    def test_f32_get_v1_models_by_id_found_and_unknown_404(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            mmproj = env.write_mmproj("mm.gguf")
            _write_basic_model(env, name="vision_m", mmproj=mmproj)
            with ServeProcess(env) as srv:
                code_ok, _, body_ok = http_json(srv.base_url, "/v1/models/vision_m")
                self.assertEqual(code_ok, 200, msg=body_ok)
                self.assertIsInstance(body_ok, dict)
                self.assertEqual(body_ok.get("id"), "vision_m")
                self.assertIsInstance(body_ok.get("created"), int)
                self.assertTrue(body_ok.get("vision"))

                code_404, _, body_404 = http_json(srv.base_url, "/v1/models/unknown")
                self.assertEqual(code_404, 404, msg=body_404)
                self.assertIsInstance(body_404, dict)
                err = body_404.get("error") or {}
                self.assertEqual(err.get("type"), "not_found_error")
                self.assertEqual(err.get("code"), 404)

    def test_f32_refused_bad_host_and_missing_key_use_standard_openai_error_shape(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            key_file = env.config_home / "lodger_api_key"
            key_file.write_text("secret123\n", encoding="utf-8")
            with ServeProcess(env, ["--api-key-file", str(key_file)], headers={"Authorization": "Bearer secret123"}) as srv:
                code_403, _, body_403 = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    headers={"Host": "evil.example", "Authorization": "Bearer secret123"},
                    body={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code_403, 403, msg=body_403)
                self.assertIsInstance(body_403, dict)
                err_403 = body_403.get("error") or {}
                self.assertEqual(err_403.get("type"), "permission_error")
                self.assertEqual(err_403.get("code"), 403)

                code_401, hdrs_401, body_401 = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code_401, 401, msg=body_401)
                self.assertIn("bearer", hdrs_401.get("www-authenticate", "").lower())
                self.assertIsInstance(body_401, dict)
                err_401 = body_401.get("error") or {}
                self.assertEqual(err_401.get("type"), "authentication_error")
                self.assertEqual(err_401.get("code"), 401)

    def test_f29_chat_bad_content_length_and_oversized_body_and_non_object_json(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env) as srv:
                raw_neg = http_raw(
                    "127.0.0.1",
                    srv.port,
                    b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: -5\r\nConnection: close\r\n\r\n",
                ).decode("utf-8", errors="replace")
                self.assertIn("400", raw_neg.splitlines()[0])

                raw_big = http_raw(
                    "127.0.0.1",
                    srv.port,
                    b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 99999999\r\nConnection: close\r\n\r\n",
                ).decode("utf-8", errors="replace")
                self.assertIn("413", raw_big.splitlines()[0])

                c1, _, b1 = http_json(srv.base_url, "/v1/chat/completions", method="POST", body="[1,2]")
                self.assertEqual(c1, 400, msg=b1)
                self.assertEqual((b1.get("error") or {}).get("type"), "invalid_request_error")

                c2, _, b2 = http_json(srv.base_url, "/v1/chat/completions", method="POST", body="{bad")
                self.assertEqual(c2, 400, msg=b2)
                self.assertEqual((b2.get("error") or {}).get("type"), "invalid_request_error")


# =============================================================================
# Area A10: Anthropic Messages API (Feature #26 — 8 tests)
# =============================================================================


class AreaA10AnthropicMessagesTests(unittest.TestCase):
    def test_f26_attempt1_signature_delta_and_block_stop_not_swallowed(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {"responses": [{"reasoning": ["part1 ", "part2"], "drop_after_chunks": 1, "drop_mode": "exit"}]},
                {"responses": [{"reasoning": ["part2"], "chunks": ["final answer"]}]},
            ])
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/messages",
                    body={"model": "m", "max_tokens": 100, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                parsed = _sse_json_events(events)
                starts = [obj for name, obj in parsed if (name or obj.get("type")) == "content_block_start"]
                self.assertEqual([s.get("index") for s in starts], [0, 1], msg=starts)

                pos_text_start = next(
                    i for i, (n, o) in enumerate(parsed) if (n or o.get("type")) == "content_block_start" and o.get("index") == 1
                )
                sig_indices = [
                    i
                    for i, (n, o) in enumerate(parsed)
                    if (n or o.get("type")) == "content_block_delta"
                    and o.get("index") == 0
                    and (o.get("delta") or {}).get("type") == "signature_delta"
                ]
                stop0_indices = [
                    i for i, (n, o) in enumerate(parsed) if (n or o.get("type")) == "content_block_stop" and o.get("index") == 0
                ]
                self.assertEqual(len(sig_indices), 1, msg=parsed)
                self.assertEqual(len(stop0_indices), 1, msg=parsed)
                self.assertLess(sig_indices[0], pos_text_start, msg="signature_delta for thinking block must precede text block_start")
                self.assertLess(stop0_indices[0], pos_text_start, msg="content_block_stop(0) must precede text block_start")
                self.assertLess(sig_indices[0], stop0_indices[0])

    def test_f26_attempt0_signature_delta_does_not_close_block_before_block_stop(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {
                    "responses": [
                        {
                            "reasoning": ["t1"],
                            "chunks": ["hello"],
                            "tool_calls": [{"id": "toolu_0", "name": "ls", "arguments": "{}"}],
                        }
                    ]
                }
            ])
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/messages",
                    body={"model": "m", "max_tokens": 100, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                parsed = _sse_json_events(events)
                stops = [obj.get("index") for name, obj in parsed if (name or obj.get("type")) == "content_block_stop"]
                self.assertEqual(stops, [0, 1, 2], msg=parsed)
                sigs = [
                    obj
                    for name, obj in parsed
                    if (name or obj.get("type")) == "content_block_delta"
                    and (obj.get("delta") or {}).get("type") == "signature_delta"
                ]
                self.assertEqual(len(sigs), 1)
                self.assertEqual(sigs[0].get("index"), 0)

    def test_f26_messages_thinking_text_tool_use_continuation_fails_on_tool_cut(self) -> None:
        with self.subTest("uncommitted_tool_use_recovers"):
            with IsolatedEnv(profile="desktop-amd") as env:
                _write_basic_model(env)
                env.set_llama_server_scenarios([
                    {
                        "responses": [
                            {
                                "reasoning": ["think"],
                                "chunks": ["say "],
                                "tool_calls": [{"id": "toolu_cut", "name": "ls", "arguments_chunks": ['{"path":', '"."}']}],
                                "drop_after_chunks": 3,
                                "drop_mode": "exit",
                            }
                        ]
                    },
                    {
                        "responses": [
                            {
                                "tool_calls": [{"id": "toolu_ok", "name": "ls", "arguments": '{"path":"."}'}],
                            }
                        ]
                    },
                ])
                with ServeProcess(env) as srv:
                    code, _, events = http_sse(
                        srv.base_url,
                        "/v1/messages",
                        body={"model": "m", "max_tokens": 100, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(code, 200)
                    parsed = _sse_json_events(events)
                    errs = [obj for name, obj in parsed if (name or obj.get("type")) == "error"]
                    self.assertEqual(errs, [], msg=parsed)
                    self.assertEqual(_messages_sse_text(events), "say ")
                    starts = [
                        (obj.get("index"), (obj.get("content_block") or {}).get("type"), (obj.get("content_block") or {}).get("id"))
                        for name, obj in parsed
                        if (name or obj.get("type")) == "content_block_start"
                    ]
                    self.assertEqual(starts, [(0, "thinking", None), (1, "text", None), (2, "tool_use", "toolu_ok")], msg=parsed)
                    tool_json = "".join(
                        (obj.get("delta") or {}).get("partial_json", "")
                        for name, obj in parsed
                        if (name or obj.get("type")) == "content_block_delta" and obj.get("index") == 2
                    )
                    self.assertEqual(json.loads(tool_json), {"path": "."})
                    stops = [obj.get("index") for name, obj in parsed if (name or obj.get("type")) == "content_block_stop"]
                    self.assertEqual(stops, [0, 1, 2], msg=parsed)
                    msg_deltas = [obj for name, obj in parsed if (name or obj.get("type")) == "message_delta"]
                    self.assertEqual(len(msg_deltas), 1, msg=parsed)
                    self.assertEqual((msg_deltas[0].get("delta") or {}).get("stop_reason"), "tool_use")
                    reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/messages"]
                    self.assertEqual(len(reqs), 2)

        with self.subTest("committed_tool_use_then_second_cut_fails"):
            with IsolatedEnv(profile="desktop-amd") as env:
                _write_basic_model(env)
                env.set_llama_server_scenarios([
                    {
                        "responses": [
                            {
                                "reasoning": ["think"],
                                "chunks": ["say "],
                                "tool_calls": [
                                    {"id": "toolu_1", "name": "ls", "arguments": "{}"},
                                    {"id": "toolu_2", "name": "cat", "arguments_chunks": ['{"p":', '"a"}']},
                                ],
                                "drop_after_chunks": 4,
                                "drop_mode": "exit",
                            }
                        ]
                    },
                    {"responses": [{"text": "unused"}]},
                ])
                with ServeProcess(env) as srv:
                    code, _, events = http_sse(
                        srv.base_url,
                        "/v1/messages",
                        body={"model": "m", "max_tokens": 100, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(code, 200)
                    parsed = _sse_json_events(events)
                    tool_starts = [
                        (obj.get("content_block") or {}).get("id")
                        for name, obj in parsed
                        if (name or obj.get("type")) == "content_block_start"
                        and (obj.get("content_block") or {}).get("type") == "tool_use"
                    ]
                    self.assertEqual(tool_starts, ["toolu_1"], msg=parsed)
                    errs = [obj for name, obj in parsed if (name or obj.get("type")) == "error"]
                    self.assertTrue(errs, msg=parsed)
                    err_inner = errs[0].get("error") or {}
                    self.assertEqual(err_inner.get("type"), "overloaded_error")
                    self.assertIn("tool call", (err_inner.get("message") or "").lower())

    def test_f26_messages_nonstream_tool_use_cut_retries_cleanly_from_start(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {
                    "responses": [
                        {
                            "chunks": ["let me check "],
                            "tool_calls": [
                                {"id": "t0", "name": "lookup0", "arguments": "{}"},
                                {"id": "t1", "name": "lookup", "arguments_chunks": ['{"q":', '"x"}']},
                            ],
                            "drop_after_chunks": 3,
                            "drop_mode": "exit",
                        }
                    ]
                },
                {
                    "responses": [
                        {
                            "chunks": ["let me check "],
                            "tool_calls": [{"id": "t1", "name": "lookup", "arguments": '{"q":"x"}'}],
                        }
                    ]
                },
            ])
            with ServeProcess(env) as srv:
                code, _, payload = http_json(
                    srv.base_url,
                    "/v1/messages",
                    body={"model": "m", "max_tokens": 100, "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200, msg=payload)
                self.assertEqual(payload.get("stop_reason"), "tool_use")
                content = payload.get("content") or []
                tool_blocks = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
                self.assertTrue(tool_blocks, msg=content)
                self.assertEqual(tool_blocks[0].get("input"), {"q": "x"})
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/messages"]
                self.assertEqual(len(reqs), 2)
                self.assertEqual(reqs[1]["body"]["messages"], [{"role": "user", "content": "hi"}])

    def test_f26_messages_prefill_with_thinking_and_text_continues_across_move(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {"responses": [{"chunks": ["lo", "x"], "drop_after_chunks": 1, "drop_mode": "exit"}]},
                {"responses": [{"chunks": [" world"]}]},
            ])
            with ServeProcess(env) as srv:
                code, _, payload = http_json(
                    srv.base_url,
                    "/v1/messages",
                    body={
                        "model": "m",
                        "max_tokens": 100,
                        "stream": False,
                        "messages": [
                            {"role": "user", "content": "hi"},
                            {
                                "role": "assistant",
                                "content": [
                                    {"type": "thinking", "thinking": "preT"},
                                    {"type": "text", "text": "Hel"},
                                ],
                            },
                        ],
                    },
                )
                self.assertEqual(code, 200, msg=payload)
                content = payload.get("content") or []
                text_blocks = [b for b in content if isinstance(b, dict) and b.get("type") == "text"]
                self.assertTrue(text_blocks, msg=content)
                self.assertEqual(text_blocks[-1].get("text"), "lo world")
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/messages"]
                self.assertEqual(len(reqs), 2)
                last_assistant = reqs[-1]["body"]["messages"][-1]["content"]
                self.assertEqual(last_assistant[0]["thinking"], "preT")
                self.assertEqual(last_assistant[1]["text"], "Hello")

    def test_f26_messages_prefill_with_tool_use_block_cut_fails_gracefully(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {"responses": [{"chunks": ["a", "b"], "drop_after_chunks": 1, "drop_mode": "exit"}]},
                {"responses": [{"text": "unused"}]},
            ])
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/messages",
                    body={
                        "model": "m",
                        "max_tokens": 100,
                        "stream": True,
                        "messages": [
                            {"role": "user", "content": "hi"},
                            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "f", "input": {}}]},
                        ],
                    },
                )
                self.assertEqual(code, 200)
                parsed = _sse_json_events(events)
                errs = [obj for name, obj in parsed if (name or obj.get("type")) == "error"]
                self.assertTrue(errs, msg=parsed)
                msg = ((errs[0].get("error") or {}).get("message") or "").lower()
                self.assertIn("tool call of the app's own", msg)

    def test_f26_messages_max_tokens_boolean_true_not_treated_as_1(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {"responses": [{"chunks": ["one ", "two ", "three"], "drop_after_chunks": 2, "drop_mode": "exit"}]},
                {"responses": [{"chunks": ["three"]}]},
            ])
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/messages",
                    body={"model": "m", "max_tokens": True, "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(_messages_sse_text(events), "one two three")

    def test_f26_messages_errors_use_anthropic_error_schema(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            key_file = env.config_home / "key"
            key_file.write_text("k1\n", encoding="utf-8")
            with ServeProcess(env, ["--api-key-file", str(key_file)], headers={"Authorization": "Bearer k1"}) as srv:
                c404, _, b404 = http_json(
                    srv.base_url,
                    "/v1/messages",
                    headers={"X-Api-Key": "k1"},
                    body={"model": "nope", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(c404, 404)
                self.assertEqual(b404.get("type"), "error")
                self.assertEqual((b404.get("error") or {}).get("type"), "not_found_error")

                c400, _, b400 = http_json(
                    srv.base_url,
                    "/v1/messages",
                    headers={"X-Api-Key": "k1"},
                    body={"model": "m", "messages": "bad"},
                )
                self.assertEqual(c400, 400)
                self.assertEqual(b400.get("type"), "error")
                self.assertEqual((b400.get("error") or {}).get("type"), "invalid_request_error")

                c401, _, b401 = http_json(
                    srv.base_url,
                    "/v1/messages",
                    headers={"X-Api-Key": "wrong"},
                    body={"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(c401, 401)
                self.assertEqual(b401.get("type"), "error")
                self.assertEqual((b401.get("error") or {}).get("type"), "authentication_error")

                c403, _, b403 = http_json(
                    srv.base_url,
                    "/v1/messages",
                    headers={"X-Api-Key": "k1", "Origin": "https://evil.example"},
                    body={"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(c403, 403)
                self.assertEqual(b403.get("type"), "error")
                self.assertEqual((b403.get("error") or {}).get("type"), "permission_error")


# =============================================================================
# Area A11: Ollama API (Features #28, #29 — 16 tests)
# =============================================================================


class AreaA11OllamaApiTests(unittest.TestCase):
    # ---- Feature #28: /api/ps expires_at & --idle boundaries ----

    def test_f28_api_ps_with_positive_idle_returns_wall_clock_expires_at(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env, ["--idle", "5"], ollama=True) as srv:
                assert srv.ollama_url is not None
                code_w, _, _ = http_json(srv.ollama_url, "/api/generate", body={"model": "m"})
                self.assertEqual(code_w, 200)
                now = time.time()
                code, _, ps = http_json(srv.ollama_url, "/api/ps")
                self.assertEqual(code, 200)
                models = ps.get("models") or []
                self.assertEqual(len(models), 1, msg=ps)
                exp_str = models[0].get("expires_at")
                self.assertIsInstance(exp_str, str)
                exp_ts = datetime.datetime.fromisoformat(exp_str.replace("Z", "+00:00")).timestamp()
                self.assertGreaterEqual(exp_ts, now + 200.0, msg=f"expires_at={exp_str}")
                self.assertLessEqual(exp_ts, now + 400.0, msg=f"expires_at={exp_str}")

    def test_f28_api_ps_with_idle_zero_returns_forever_timestamp(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env, ollama=True) as srv:
                assert srv.ollama_url is not None
                code, _, ps = http_json(srv.ollama_url, "/api/ps")
                self.assertEqual(code, 200)
                models = ps.get("models") or []
                self.assertEqual(len(models), 1, msg=ps)
                self.assertEqual(models[0].get("expires_at"), "2318-01-01T00:00:00Z")

    def test_f28_api_ps_while_asleep_returns_empty_list(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env, ["--idle", "5"], ollama=True) as srv:
                assert srv.ollama_url is not None
                code, _, ps = http_json(srv.ollama_url, "/api/ps")
                self.assertEqual(code, 200)
                self.assertEqual(ps, {"models": []})

    def test_f28_api_chat_keep_alive_zero_returns_unloaded_marker_without_waking(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env, ["--idle", "5"], ollama=True) as srv:
                assert srv.ollama_url is not None
                code, _, body = http_json(srv.ollama_url, "/api/chat", body={"model": "m", "messages": [], "keep_alive": 0})
                self.assertEqual(code, 200, msg=body)
                self.assertTrue(body.get("done"))
                self.assertNotIn("done_reason", body)
                _, _, ps = http_json(srv.ollama_url, "/api/ps")
                self.assertEqual(ps, {"models": []})

    def test_f28_api_ps_after_idle_unload_returns_empty(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env, ["--idle", "0.02"], ollama=True) as srv:
                assert srv.ollama_url is not None
                code_w, _, _ = http_json(srv.ollama_url, "/api/generate", body={"model": "m"})
                self.assertEqual(code_w, 200)
                unloaded = _wait_until(lambda: srv.status().get("where") == "asleep", timeout=6.0)
                self.assertTrue(unloaded, msg=srv.status())
                code, _, ps = http_json(srv.ollama_url, "/api/ps")
                self.assertEqual(code, 200)
                self.assertEqual(ps, {"models": []})

    # ---- Feature #29: Ollama translation & streaming fixes ----

    def test_f29_ollama_stream_sets_include_usage_for_prompt_and_eval_counts(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {"responses": [{"chunks": ["hi ", "there"], "usage": {"prompt_tokens": 17, "completion_tokens": 2, "total_tokens": 19}}]}
            ])
            with ServeProcess(env, ollama=True) as srv:
                assert srv.ollama_url is not None
                code, _, items = http_ndjson(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/chat/completions"]
                self.assertTrue(reqs)
                self.assertEqual(reqs[-1]["body"].get("stream_options"), {"include_usage": True})
                final = items[-1]
                self.assertEqual(final.get("prompt_eval_count"), 17)
                self.assertEqual(final.get("eval_count"), 2)

    def test_f29_ollama_tool_call_only_stream_has_nonzero_eval_duration(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {
                    "responses": [
                        {
                            "chunks": [
                                {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "c1",
                                            "type": "function",
                                            "function": {"name": "ping", "arguments": '{"x":1}'},
                                        }
                                    ]
                                }
                            ],
                            "post_header_delay_s": 0.05,
                        }
                    ]
                }
            ])
            with ServeProcess(env, ollama=True) as srv:
                assert srv.ollama_url is not None
                code, _, items = http_ndjson(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "m", "messages": [{"role": "user", "content": "go"}]},
                )
                self.assertEqual(code, 200)
                self.assertTrue(items and items[-1].get("done"), msg=items)
                self.assertGreater(items[-1].get("eval_duration", 0), 0, msg=items[-1])

    def test_f29_ollama_outgoing_tool_calls_preserve_id_and_index(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            tc_spec = [{"id": "call_abc", "name": "weather", "arguments": '{"city":"NYC"}'}]
            env.set_llama_server_scenarios([
                {"responses": [{"tool_calls": tc_spec}, {"tool_calls": tc_spec}]}
            ])
            with ServeProcess(env, ollama=True) as srv:
                assert srv.ollama_url is not None
                code1, _, items = http_ndjson(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "m", "stream": True, "messages": [{"role": "user", "content": "w"}]},
                )
                self.assertEqual(code1, 200)
                stream_calls = [
                    tc
                    for it in items
                    for tc in ((it.get("message") or {}).get("tool_calls") or [])
                ]
                self.assertTrue(stream_calls, msg=items)
                self.assertEqual(stream_calls[0].get("id"), "call_abc", msg=stream_calls[0])
                idx_s = stream_calls[0].get("index", (stream_calls[0].get("function") or {}).get("index"))
                self.assertEqual(idx_s, 0, msg=stream_calls[0])

                code2, _, whole = http_json(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "w"}]},
                )
                self.assertEqual(code2, 200)
                whole_calls = (whole.get("message") or {}).get("tool_calls") or []
                self.assertTrue(whole_calls, msg=whole)
                self.assertEqual(whole_calls[0].get("id"), "call_abc", msg=whole_calls[0])
                idx_w = whole_calls[0].get("index", (whole_calls[0].get("function") or {}).get("index"))
                self.assertEqual(idx_w, 0, msg=whole_calls[0])

    def test_f29_ollama_incoming_tool_result_matches_by_tool_name_and_explicit_id(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([{"responses": [{"text": "done"}]}])
            with ServeProcess(env, ollama=True) as srv:
                assert srv.ollama_url is not None
                code, _, _ = http_json(
                    srv.ollama_url,
                    "/api/chat",
                    body={
                        "model": "m",
                        "stream": False,
                        "messages": [
                            {"role": "user", "content": "check"},
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"function": {"name": "weather", "arguments": {"city": "NYC"}}},
                                    {"function": {"name": "time", "arguments": {"tz": "UTC"}}},
                                ],
                            },
                            {"role": "tool", "tool_name": "time", "content": "12:00"},
                            {"role": "tool", "tool_name": "weather", "content": "sunny"},
                        ],
                    },
                )
                self.assertEqual(code, 200)
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/chat/completions"]
                msgs = reqs[-1]["body"]["messages"]
                asst_calls = msgs[1]["tool_calls"]
                by_name = {c["function"]["name"]: c["id"] for c in asst_calls}
                self.assertEqual(msgs[2].get("name"), "time")
                self.assertEqual(msgs[2].get("tool_call_id"), by_name["time"], msg=msgs)
                self.assertEqual(msgs[3].get("name"), "weather")
                self.assertEqual(msgs[3].get("tool_call_id"), by_name["weather"], msg=msgs)

    def test_f29_ollama_streaming_tool_name_chunked_not_overwritten(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {
                    "responses": [
                        {
                            "chunks": [
                                {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "get_", "arguments": ""}}]},
                                {"tool_calls": [{"index": 0, "function": {"name": "weather", "arguments": '{"c":"a"}'}}]},
                            ]
                        }
                    ]
                }
            ])
            with ServeProcess(env, ollama=True) as srv:
                assert srv.ollama_url is not None
                code, _, items = http_ndjson(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "m", "messages": [{"role": "user", "content": "w"}]},
                )
                self.assertEqual(code, 200)
                calls = [tc for it in items for tc in ((it.get("message") or {}).get("tool_calls") or [])]
                self.assertTrue(calls, msg=items)
                self.assertEqual((calls[0].get("function") or {}).get("name"), "get_weather", msg=calls)

    def test_f29_ollama_image_mime_sniffing_jpeg_webp_and_invalid_bytes(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([{"responses": [{"text": "img1"}, {"text": "img2"}]}])
            with ServeProcess(env, ollama=True) as srv:
                assert srv.ollama_url is not None
                c1, _, _ = http_json(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "j", "images": [TINY_JPEG_B64]}]},
                )
                self.assertEqual(c1, 200)
                c2, _, _ = http_json(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "w", "images": [TINY_WEBP_B64]}]},
                )
                self.assertEqual(c2, 200)
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/chat/completions"]
                url1 = reqs[0]["body"]["messages"][0]["content"][1]["image_url"]["url"]
                url2 = reqs[1]["body"]["messages"][0]["content"][1]["image_url"]["url"]
                self.assertTrue(url1.startswith("data:image/jpeg;base64,"), msg=url1)
                self.assertTrue(url2.startswith("data:image/webp;base64,"), msg=url2)

                c_bad1, _, b_bad1 = http_json(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "x", "images": ["not-valid-b64!!!"]}]},
                )
                self.assertEqual(c_bad1, 400, msg=b_bad1)
                plain_b64 = base64.b64encode(b"plain text").decode("ascii")
                c_bad2, _, b_bad2 = http_json(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "x", "images": [plain_b64]}]},
                )
                self.assertEqual(c_bad2, 400, msg=b_bad2)

    def test_f29_ollama_think_false_sets_reasoning_budget_zero(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([{"responses": [{"text": "ok"}]}])
            with ServeProcess(env, ollama=True) as srv:
                assert srv.ollama_url is not None
                code, _, _ = http_json(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "m", "stream": False, "think": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/chat/completions"]
                body = reqs[-1]["body"]
                self.assertEqual(body.get("chat_template_kwargs"), {"enable_thinking": False})
                self.assertEqual(body.get("reasoning_budget"), 0, msg=body)

    def test_f29_ollama_embed_forwards_dimensions_and_truncate(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([{"responses": [{"embeddings": [0.1, 0.2, 0.3, 0.4]}]}])
            with ServeProcess(env, ollama=True) as srv:
                assert srv.ollama_url is not None
                code, _, body = http_json(
                    srv.ollama_url,
                    "/api/embed",
                    body={"model": "m", "input": "hello", "dimensions": 2, "truncate": False},
                )
                self.assertEqual(code, 200, msg=body)
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/embeddings"]
                self.assertTrue(reqs)
                self.assertEqual(reqs[-1]["body"].get("dimensions"), 2)
                self.assertIs(reqs[-1]["body"].get("truncate"), False)
                embs = body.get("embeddings") or []
                self.assertTrue(embs and len(embs[0]) == 2, msg=body)

                c_bad, _, b_bad = http_json(
                    srv.ollama_url,
                    "/api/embed",
                    body={"model": "m", "input": "hello", "dimensions": -1},
                )
                self.assertEqual(c_bad, 400, msg=b_bad)

    def test_f29_ollama_generate_raw_true_preserves_images(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([{"responses": [{"text": "raw-img-ok"}]}])
            with ServeProcess(env, ollama=True) as srv:
                assert srv.ollama_url is not None
                code, _, _ = http_json(
                    srv.ollama_url,
                    "/api/generate",
                    body={"model": "m", "prompt": "Describe:", "stream": False, "raw": True, "images": [TINY_PNG_B64]},
                )
                self.assertEqual(code, 200)
                reqs = [r for r in env.llama_server_requests() if r["path"] in ("/v1/completions", "/completion")]
                self.assertTrue(reqs)
                req_body = reqs[-1]["body"]
                self.assertTrue(any(k in req_body for k in ("images", "image_data")), msg=req_body)

    def test_f29_ollama_unsupported_endpoints_return_501_and_unknown_404(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env, ollama=True) as srv:
                assert srv.ollama_url is not None
                for path in ("/api/pull", "/api/create", "/api/delete", "/api/blobs/sha256:0"):
                    code, _, body = http_json(srv.ollama_url, path, body={"name": "m"})
                    self.assertEqual(code, 501, msg=f"{path}: {body}")
                    self.assertIn("error", body)
                code404, _, b404 = http_json(srv.ollama_url, "/api/unknown", body={})
                self.assertEqual(code404, 404, msg=b404)
                self.assertIn("error", b404)
                code400, _, b400 = http_json(srv.ollama_url, "/api/chat", body={"model": "m", "stream": "yes", "messages": []})
                self.assertEqual(code400, 400, msg=b400)
                self.assertIn("error", b400)

    def test_f29_ollama_keepalive_ping_suppresses_empty_ndjson_chunk(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([{"responses": [{"header_delay_s": 16.5, "chunks": ["real-text"]}]}])
            with ServeProcess(env, ollama=True) as srv:
                assert srv.ollama_url is not None
                code, _, items = http_ndjson(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "m", "messages": [{"role": "user", "content": "slow"}]},
                    timeout=30.0,
                )
                self.assertEqual(code, 200)
                empty_chunks = [
                    it
                    for it in items
                    if not it.get("done")
                    and not (it.get("message") or {}).get("content")
                    and not (it.get("message") or {}).get("thinking")
                    and not (it.get("message") or {}).get("tool_calls")
                ]
                self.assertEqual(empty_chunks, [], msg=f"Unexpected empty keepalive chunks: {items}")


# =============================================================================
# Area A12: Streaming, Keepalives, Errors, Retries, Races & Safety
# (Features #27, #30, #31, #32 server-side — 25 tests)
# =============================================================================


class AreaA12StreamingRacesSafetyTests(unittest.TestCase):
    # ---- Feature #27: Long-prompt disconnects, keepalives, stream errors, relay() ----

    def test_f27_long_prompt_client_disconnect_during_select_aborts_promptly(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([{"responses": [{"header_delay_s": 10.0, "chunks": ["late"]}, {"chunks": ["fast-ok"]}]}])
            with ServeProcess(env) as srv:
                payload = json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8")
                req = (
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{srv.port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(payload)}\r\n\r\n"
                ).encode("utf-8") + payload
                with socket.create_connection(("127.0.0.1", srv.port), timeout=5.0) as sock:
                    sock.sendall(req)
                    time.sleep(0.4)
                aborted = _wait_until(lambda: srv.status().get("answers_in_progress") == 0, timeout=3.5, interval=0.1)
                self.assertTrue(aborted, msg=f"upstream() did not abort within 3.5s on client disconnect: {srv.status()}")

    def test_f27_post_header_delay_emits_keepalive_and_detects_client_gone(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([{"responses": [{"post_header_delay_s": 16.5, "chunks": ["after-pause"]}]}])
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                    timeout=30.0,
                )
                self.assertEqual(code, 200)
                self.assertTrue(any(ev == ":" for ev, _ in events), msg=f"Expected SSE keepalive comment during post_header_delay_s: {events}")
                self.assertEqual(_chat_sse_text(events), "after-pause")

    def test_f27_stream_error_after_slow_load_pings_preserves_http_status_and_type(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {
                    "responses": [
                        {
                            "header_delay_s": 16.5,
                            "http_status": 400,
                            "error_body": {"error": {"message": "context exceeded", "type": "exceed_context_size_error", "code": 400}},
                        }
                    ]
                }
            ])
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                    timeout=30.0,
                )
                self.assertEqual(code, 400)
                self.assertFalse(any(ev == ":" for ev, _ in events), msg=events)
                self.assertEqual(len(events), 1, msg=events)
                raw_body = events[0][1]
                self.assertFalse(raw_body.lstrip().startswith(":"), msg=raw_body)
                err = (json.loads(raw_body)).get("error") or {}
                self.assertEqual(err.get("code"), 400, msg=err)
                self.assertIn(err.get("type"), ("exceed_context_size_error", "invalid_request_error"), msg=err)
                self.assertIn("context exceeded", err.get("message", ""), msg=err)

    def test_f27_ollama_stream_error_after_slow_load_ping_has_no_empty_chunk_before_error(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {
                    "responses": [
                        {
                            "header_delay_s": 16.5,
                            "http_status": 400,
                            "error_body": {"error": {"message": "too long", "code": 400}},
                        }
                    ]
                }
            ])
            with ServeProcess(env, ollama=True) as srv:
                assert srv.ollama_url is not None
                code, _, items = http_ndjson(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                    timeout=30.0,
                )
                self.assertEqual(code, 400)
                self.assertEqual(items, [{"error": "too long"}], msg=items)

    def test_f27_relay_retries_pre_first_byte_move_but_not_post_first_byte(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {"responses": [{"header_delay_s": 3.0, "chunks": ["late"]}]},
                {
                    "responses": [
                        {"chunks": ["recovered-relay"]},
                        {"chunks": ["first-byte ", "second"], "drop_after_chunks": 1, "drop_mode": "exit"},
                    ]
                },
                {"responses": [{"chunks": ["unused"]}]},
            ])
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                def _trigger_move() -> None:
                    time.sleep(0.5)
                    http_json(srv.base_url, "/lodger/move", method="POST")

                t = threading.Thread(target=_trigger_move, daemon=True)
                t.start()
                code1, _, ev1 = http_sse(
                    srv.base_url,
                    "/v1/completions",
                    body={"model": "m", "stream": True, "prompt": "hi"},
                    timeout=15.0,
                )
                t.join(timeout=5.0)
                self.assertEqual(code1, 200, msg=ev1)
                self.assertTrue(any("recovered-relay" in d for _, d in ev1), msg=ev1)

                code2, _, ev2 = http_sse(
                    srv.base_url,
                    "/v1/completions",
                    body={"model": "m", "stream": True, "prompt": "hi"},
                    timeout=15.0,
                )
                self.assertEqual(code2, 200)
                self.assertTrue(any("first-byte" in d for _, d in ev2), msg=ev2)
                self.assertTrue(any("moved" in d.lower() for _, d in ev2), msg=ev2)
                self.assertFalse(any("unused" in d or "recovered-relay" in d for _, d in ev2), msg=ev2)

    def test_f27_nonstream_client_disconnect_aborts_long_prompt_wait(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([{"responses": [{"header_delay_s": 10.0, "text": "late"}]}])
            with ServeProcess(env) as srv:
                payload = json.dumps({"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8")
                req = (
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{srv.port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(payload)}\r\n\r\n"
                ).encode("utf-8") + payload
                with socket.create_connection(("127.0.0.1", srv.port), timeout=5.0) as sock:
                    sock.sendall(req)
                    time.sleep(0.4)
                aborted = _wait_until(lambda: srv.status().get("answers_in_progress") == 0, timeout=3.5, interval=0.1)
                self.assertTrue(aborted, msg=srv.status())

    # ---- Feature #30: Reload, switch_to, FIFO, /lodger/move, GROW_WAIT, Engine.finish() ----

    def test_f30_post_reload_invalid_toml_returns_422_and_keeps_running_engine(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env, name="m1")
            env.set_llama_server_scenarios([{"responses": [{"text": "still-serving"}]}])
            with ServeProcess(env) as srv:
                pid_before = int(env.llama_server_calls()[-1]["pid"])
                env.write_models("[models.broken\nfile = ")
                code, _, body = http_json(srv.base_url, "/lodger/reload", method="POST")
                self.assertEqual(code, 422, msg=body)
                self.assertIs(body.get("reloaded"), False)
                self.assertTrue(body.get("error"))
                self.assertEqual(body.get("models"), ["m1"])
                self.assertEqual(int(env.llama_server_calls()[-1]["pid"]), pid_before)
                c2, _, resp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m1", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(c2, 200)
                self.assertEqual(resp["choices"][0]["message"]["content"], "still-serving")

    def test_f30_post_reload_empty_catalog_returns_422_and_keeps_models(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env, name="m1")
            with ServeProcess(env) as srv:
                env.write_models("folders = []\n")
                code, _, body = http_json(srv.base_url, "/lodger/reload", method="POST")
                self.assertEqual(code, 422, msg=body)
                self.assertIs(body.get("reloaded"), False)
                self.assertEqual(body.get("models"), ["m1"])

    def test_f30_post_reload_removes_loaded_model_unloads_cleanly_without_stranding(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            g1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            g2 = env.write_gguf("m2.gguf", name="m2", layers=4)
            env.write_models(f'[models.m1]\nfile = "{g1}"\n[models.m2]\nfile = "{g2}"\n')
            env.set_llama_server_scenarios([{"responses": []}, {"responses": [{"text": "m2-ok"}]}])
            with ServeProcess(env) as srv:
                self.assertEqual(srv.status().get("model"), "m1")
                env.write_models(f'[models.m2]\nfile = "{g2}"\n')
                code, _, body = http_json(srv.base_url, "/lodger/reload", method="POST")
                self.assertEqual(code, 200, msg=body)
                self.assertEqual(body.get("models"), ["m2"])
                slept = _wait_until(lambda: srv.status().get("where") == "asleep", timeout=6.0)
                self.assertTrue(slept, msg=srv.status())
                self.assertEqual(srv.status().get("default"), "m2")
                c2, _, resp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m2", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(c2, 200, msg=resp)
                self.assertEqual(resp["choices"][0]["message"]["content"], "m2-ok")

    def test_f30_concurrent_reload_and_slow_model_load_serialized_safely(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            g1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            g2 = env.write_gguf("m2.gguf", name="m2", layers=4)
            g3 = env.write_gguf("m3.gguf", name="m3", layers=4)
            env.write_models(f'[models.m1]\nfile = "{g1}"\n[models.m2]\nfile = "{g2}"\n')
            env.set_llama_server_scenarios([{"health_delay_s": 1.5}])

            with ServeProcess(env, wait_ready=False) as srv:
                time.sleep(0.3)
                env.write_models(f'[models.m1]\nfile = "{g1}"\n[models.m2]\nfile = "{g2}"\n[models.m3]\nfile = "{g3}"\n')
                results: list[tuple[int, Any]] = []
                lock = threading.Lock()

                def _worker(idx: int) -> None:
                    if idx == 0:
                        c, _, b = http_json(srv.base_url, "/lodger/reload", method="POST", timeout=15.0)
                    else:
                        c, _, b = http_json(srv.base_url, "/lodger/status", timeout=15.0)
                    with lock:
                        results.append((c, b))

                threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=16.0)
                self.assertEqual(len(results), 4)
                for c, b in results:
                    self.assertEqual(c, 200, msg=b)
                ready = _wait_until(lambda: bool(srv.status().get("ready")), timeout=10.0)
                self.assertTrue(ready, msg=srv.status())
                self.assertIsNone(srv.status().get("monitor_error"))
                _, _, models_b = http_json(srv.base_url, "/v1/models")
                self.assertIn("m3", [m["id"] for m in models_b.get("data", [])])

    def test_f30_switch_to_cleared_when_switcher_client_disconnects(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            g1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            g2 = env.write_gguf("m2.gguf", name="m2", layers=4)
            env.write_models(f'[models.m1]\nfile = "{g1}"\n[models.m2]\nfile = "{g2}"\n')
            env.set_llama_server_scenarios([{"responses": [{"header_delay_s": 2.0, "text": "m1-ok"}]}])

            with ServeProcess(env) as srv:
                r1: list[int] = []

                def _req1() -> None:
                    c, _, _ = http_json(
                        srv.base_url,
                        "/v1/chat/completions",
                        body={"model": "m1", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                        timeout=10.0,
                    )
                    r1.append(c)

                t1 = threading.Thread(target=_req1, daemon=True)
                t1.start()
                time.sleep(0.25)

                payload2 = json.dumps({"model": "m2", "stream": False, "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8")
                req2 = (
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{srv.port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(payload2)}\r\n\r\n"
                ).encode("utf-8") + payload2
                with socket.create_connection(("127.0.0.1", srv.port), timeout=5.0) as sock:
                    sock.sendall(req2)
                    time.sleep(0.35)
                t1.join(timeout=8.0)
                self.assertEqual(r1, [200])
                time.sleep(2.0)
                st = srv.status()
                self.assertEqual(st.get("model"), "m1", msg=st)
                self.assertIsNone(st.get("switching_to"), msg=st)
                self.assertTrue(all(c["parsed"].get("-a") == "m1" for c in env.llama_server_calls()), msg=env.llama_server_calls())

    def test_f30_fifo_order_preserved_across_multiple_queued_models_while_asleep(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            g1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            g2 = env.write_gguf("m2.gguf", name="m2", layers=4)
            g3 = env.write_gguf("m3.gguf", name="m3", layers=4)
            env.write_models(f'[models.m1]\nfile = "{g1}"\n[models.m2]\nfile = "{g2}"\n[models.m3]\nfile = "{g3}"\n')
            env.set_llama_server_scenarios([
                {"health_delay_s": 1.2, "responses": [{"text": "A"}, {"text": "C"}]},
                {"responses": [{"text": "B"}]},
                {"responses": [{"text": "C2"}]},
            ])
            with ServeProcess(env, ["--idle", "5"]) as srv:
                order: list[tuple[str, int]] = []
                lock = threading.Lock()

                def _ask(tag: str, model: str) -> None:
                    c, _, _ = http_json(
                        srv.base_url,
                        "/v1/chat/completions",
                        body={"model": model, "stream": False, "messages": [{"role": "user", "content": tag}]},
                        timeout=15.0,
                    )
                    with lock:
                        order.append((tag, c))

                t_a = threading.Thread(target=_ask, args=("A", "m2"))
                t_b = threading.Thread(target=_ask, args=("B", "m3"))
                t_c = threading.Thread(target=_ask, args=("C", "m2"))
                t_a.start()
                time.sleep(0.2)
                t_b.start()
                time.sleep(0.2)
                t_c.start()
                for t in (t_a, t_b, t_c):
                    t.join(timeout=16.0)
                self.assertEqual(len(order), 3, msg=order)
                self.assertTrue(all(c == 200 for _, c in order), msg=order)
                tags = [tag for tag, _ in order]
                self.assertLess(tags.index("A"), tags.index("B"), msg=order)
                self.assertLess(tags.index("B"), tags.index("C"), msg=order)

    def test_f30_post_move_twice_does_not_clobber_pending_force_off_card(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                c1, _, b1 = http_json(srv.base_url, "/lodger/move", method="POST")
                self.assertEqual(c1, 200, msg=b1)
                self.assertIs(b1.get("moving"), True, msg=b1)
                c2, _, b2 = http_json(srv.base_url, "/lodger/move", method="POST")
                self.assertEqual(c2, 200, msg=b2)
                moved = _wait_until(
                    lambda: (srv.status().get("engine") or {}).get("where") == "processor",
                    timeout=8.0,
                )
                self.assertTrue(moved, msg=srv.status())

    def test_f30_post_move_when_already_on_processor_or_asleep_is_noop(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env) as srv_cpu:
                c1, _, b1 = http_json(srv_cpu.base_url, "/lodger/move", method="POST")
                self.assertEqual(c1, 200)
                self.assertEqual(b1, {"moving": False, "where": "processor"})
            with ServeProcess(env, ["--idle", "5"]) as srv_asleep:
                c2, _, b2 = http_json(srv_asleep.base_url, "/lodger/move", method="POST")
                self.assertEqual(c2, 200)
                self.assertIs(b2.get("moving"), False)
                self.assertIn(b2.get("where"), (None, "asleep"))

    def test_f30_grow_back_aborted_on_new_contention_during_grow_wait(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {},
                {"responses": [{"header_delay_s": 3.0, "text": "cpu-finished-ok"}]},
                {"health_delay_s": 0.5},
            ])
            with ServeProcess(env, ["--allow-gpu"], extra_env={"LODGER_BUSY_FRAC": "0.25"}) as srv:
                c, _, _ = http_json(srv.base_url, "/lodger/move", method="POST")
                self.assertEqual(c, 200)
                self.assertTrue(_wait_until(lambda: (srv.status().get("engine") or {}).get("where") == "processor", timeout=8.0))

                # Wait near the 60s QUIET_SECONDS window, then start an active CPU request to force GROW_WAIT.
                self.assertTrue(
                    _wait_until(lambda: srv.status().get("card_quiet_for_s", 0) >= 58, timeout=64.0, interval=0.5),
                    msg=srv.status(),
                )
                ans_box: list[tuple[int, Any]] = []

                def _slow_cpu_req() -> None:
                    rc_code, _, rc_body = http_json(
                        srv.base_url,
                        "/v1/chat/completions",
                        body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                        timeout=15.0,
                    )
                    ans_box.append((rc_code, rc_body))

                t = threading.Thread(target=_slow_cpu_req, daemon=True)
                t.start()

                # Wait until grow-back launches a 3rd llama-server (on card) while CPU request is still active in GROW_WAIT.
                launched_grow = _wait_until(lambda: len(env.llama_server_calls()) >= 3, timeout=12.0, interval=0.1)
                self.assertTrue(launched_grow, msg=srv.log_text())
                env.set_gpu_busy("0000:03:00.0", 80)
                t.join(timeout=15.0)
                self.assertEqual(len(ans_box), 1)
                self.assertEqual(ans_box[0][0], 200, msg=ans_box[0])
                self.assertEqual(ans_box[0][1]["choices"][0]["message"]["content"], "cpu-finished-ok")

                stayed_cpu = _wait_until(lambda: (srv.status().get("engine") or {}).get("where") == "processor", timeout=10.0)
                self.assertTrue(stayed_cpu, msg=srv.status())

    # ---- Feature #31: Engine.watched, card_settled, APU parity ----

    def test_f31_engine_watched_stops_unhealthy_engine_promptly(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {"health_delay_s": 30.0},
                {"responses": [{"text": "fallback-cpu"}]},
            ])
            with ServeProcess(env, ["--allow-gpu"], wait_ready=False) as srv:
                self.assertTrue(_wait_until(lambda: bool(env.llama_server_calls()), timeout=10.0), msg=srv.log_text())
                env.set_vram_used("0000:03:00.0", 17_000_000_000)
                fell_back = _wait_until(
                    lambda: (srv.status().get("engine") or {}).get("where") == "processor" and srv.status().get("ready"),
                    timeout=18.0,
                )
                self.assertTrue(fell_back, msg=srv.log_text())

    def test_f31_card_settled_on_laptop_nvidia_allows_gpu_launch_and_grow_back(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            _write_basic_model(env)
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging")
            env.set_nvml_state(pci="0000:01:00.0", total=8 << 30, used=1 << 30)
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                st = srv.status()
                self.assertEqual((st.get("engine") or {}).get("where"), "card", msg=st)
                c, _, b = http_json(srv.base_url, "/lodger/unload", method="POST")
                self.assertEqual(c, 200, msg=b)
                time.sleep(0.5)
                c2, _, resp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(c2, 200)
                self.assertEqual((srv.status().get("engine") or {}).get("where"), "card")

    def test_f31_card_settled_on_laptop_apu_allows_gpu_launch(self) -> None:
        with IsolatedEnv(profile="laptop-apu", backends=("vulkan",)) as env:
            _write_basic_model(env)
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                st = srv.status()
                self.assertEqual((st.get("engine") or {}).get("where"), "card", msg=st)
                calls = env.llama_server_calls()
                self.assertTrue(calls)
                self.assertEqual(calls[-1]["parsed"].get("--device"), "Vulkan0")

    def test_f31_apu_gpu_on_battery_behavior_and_loaded_gtt_vram(self) -> None:
        with IsolatedEnv(profile="laptop-apu", backends=("vulkan",)) as env:
            _write_basic_model(env)
            env.set_power_source(0, "Discharging")
            env.write_config({"gpu_on_battery": False})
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
            with ServeProcess(env, ["--allow-gpu"], ollama=True) as srv:
                assert srv.ollama_url is not None
                st = srv.status()
                self.assertEqual((st.get("engine") or {}).get("where"), "card", msg=st)
                ps_body: dict[str, Any] = {}

                def _has_loaded_gtt() -> bool:
                    nonlocal ps_body
                    c_ps, _, body = http_json(srv.ollama_url, "/api/ps")
                    if c_ps != 200 or not isinstance(body, dict):
                        return False
                    ps_body = body
                    models = body.get("models") or []
                    return bool(models and (models[0].get("size_vram") or 0) >= 768 * 1024 * 1024)

                _wait_until(_has_loaded_gtt, timeout=2.0, interval=0.2)
                c_ps, _, ps_body = http_json(srv.ollama_url, "/api/ps")
                self.assertEqual(c_ps, 200, msg=ps_body)
                models = ps_body.get("models") or []
                self.assertTrue(models, msg=ps_body)
                self.assertGreaterEqual(models[0].get("size_vram", 0), 768 * 1024 * 1024, msg=ps_body)

    def test_f31_laptop_nvidia_unplug_evicts_and_usbc_discharging_takes_precedence(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            _write_basic_model(env)
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging")
            env.set_nvml_state(pci="0000:01:00.0", total=8 << 30, used=1 << 30)
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual((srv.status().get("engine") or {}).get("where"), "card")
                env.set_power_source(1, "Discharging")
                evicted = _wait_until(
                    lambda: (srv.status().get("engine") or {}).get("where") == "processor",
                    timeout=14.0,
                )
                self.assertTrue(evicted, msg=srv.status())
                st = srv.status()
                self.assertIn("battery", (st.get("off_card") or "").lower(), msg=st)
                self.assertEqual(st.get("quiet_needed_s"), 60)

    # ---- Feature #32: --slot-save-path & POST /lodger/unload ----

    def test_f32_slot_save_path_passed_to_llama_server_and_saved_on_move(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                calls1 = env.llama_server_calls()
                self.assertTrue(calls1)
                self.assertIn("--slot-save-path", calls1[-1]["argv"], msg=calls1[-1]["argv"])

                c, _, _ = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(c, 200)
                c_mv, _, _ = http_json(srv.base_url, "/lodger/move", method="POST")
                self.assertEqual(c_mv, 200)
                moved = _wait_until(
                    lambda: (srv.status().get("engine") or {}).get("where") == "processor" and srv.status().get("ready"),
                    timeout=8.0,
                )
                self.assertTrue(moved, msg=srv.status())
                reqs = env.llama_server_requests()
                slot_paths = [(r["path"], r.get("query", "")) for r in reqs if r["path"].startswith("/slots/")]
                self.assertTrue(any("action=save" in q for _, q in slot_paths), msg=slot_paths)
                self.assertTrue(any("action=restore" in q for _, q in slot_paths), msg=slot_paths)

    def test_f32_slot_save_failure_does_not_abort_move_to_processor(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {"slot_save_fail": True, "responses": [{"text": "card-ok"}]},
                {"responses": [{"text": "cpu-ok"}]},
            ])
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                c1, _, _ = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(c1, 200)
                c_mv, _, _ = http_json(srv.base_url, "/lodger/move", method="POST")
                self.assertEqual(c_mv, 200)
                moved = _wait_until(
                    lambda: (srv.status().get("engine") or {}).get("where") == "processor" and srv.status().get("ready"),
                    timeout=8.0,
                )
                self.assertTrue(moved, msg=srv.status())
                c2, _, resp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(c2, 200)
                self.assertEqual(resp["choices"][0]["message"]["content"], "cpu-ok")

    def test_f32_post_unload_unloads_running_model_and_sets_asleep(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([{"responses": []}, {"responses": [{"text": "woke-ok"}]}])
            with ServeProcess(env) as srv:
                pid_before = int(env.llama_server_calls()[-1]["pid"])
                code, _, body = http_json(srv.base_url, "/lodger/unload", method="POST")
                self.assertEqual(code, 200, msg=body)
                slept = _wait_until(lambda: srv.status().get("where") == "asleep", timeout=6.0)
                self.assertTrue(slept, msg=srv.status())
                self.assertFalse(_pid_alive(pid_before))
                c2, _, resp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(c2, 200)
                self.assertEqual(resp["choices"][0]["message"]["content"], "woke-ok")

    def test_f32_post_unload_when_already_asleep_returns_200_idempotently(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env, ["--idle", "5"]) as srv:
                code, _, body = http_json(srv.base_url, "/lodger/unload", method="POST")
                self.assertEqual(code, 200, msg=body)
                self.assertEqual(srv.status().get("where"), "asleep")

    def test_f32_post_unload_waits_for_active_answer_before_stopping_engine(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([{"responses": [{"header_delay_s": 1.5, "text": "finished"}]}])
            with ServeProcess(env) as srv:
                ans_box: list[tuple[int, Any]] = []

                def _req() -> None:
                    c, _, b = http_json(
                        srv.base_url,
                        "/v1/chat/completions",
                        body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                        timeout=10.0,
                    )
                    ans_box.append((c, b))

                t = threading.Thread(target=_req, daemon=True)
                t.start()
                time.sleep(0.3)
                c_un, _, b_un = http_json(srv.base_url, "/lodger/unload", method="POST")
                self.assertEqual(c_un, 200, msg=b_un)
                t.join(timeout=10.0)
                self.assertEqual(len(ans_box), 1)
                self.assertEqual(ans_box[0][0], 200, msg=ans_box[0])
                self.assertEqual(ans_box[0][1]["choices"][0]["message"]["content"], "finished")
                slept = _wait_until(lambda: srv.status().get("where") == "asleep", timeout=6.0)
                self.assertTrue(slept, msg=srv.status())


# =============================================================================
# Area A13: CLI, Config, PI, Status, CORS & IPv6 (Features #7, #29 CLI, #32 — 20 tests)
# =============================================================================


class AreaA13CliConfigPiCorsIpv6Tests(unittest.TestCase):
    # ---- Feature #7: write_pi_config & lodger pi ----

    def test_f07_pi_config_vision_mmproj_sets_image_and_text_inputs(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            mmproj = env.write_mmproj("mm.gguf")
            g1 = env.write_gguf("v.gguf", name="m_vision", layers=4)
            g2 = env.write_gguf("t.gguf", name="m_text", layers=4)
            env.write_models(f'[models.m_vision]\nfile = "{g1}"\nmmproj = "{mmproj}"\n[models.m_text]\nfile = "{g2}"\n')
            env.configure_shim("pi", stdout="pi-ok\n", returncode=0)

            with ServeProcess(env) as srv:
                res = run_cli(env, ["pi", "--port", str(srv.port), "--", "--version"])
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                models_json = env.pi_dir / "models.json"
                self.assertTrue(models_json.exists(), msg="pi/models.json was not written")
                cfg = json.loads(models_json.read_text(encoding="utf-8"))
                prov = (cfg.get("providers") or {}).get("lodger") or {}
                self.assertEqual(prov.get("baseUrl"), f"http://127.0.0.1:{srv.port}/v1")
                by_id = {m["id"]: m for m in (prov.get("models") or [])}
                self.assertIn("m_vision", by_id, msg=prov)
                self.assertIn("m_text", by_id, msg=prov)
                self.assertEqual(by_id["m_vision"].get("input"), ["text", "image"])
                self.assertEqual(by_id["m_text"].get("input"), ["text"])

    def test_f07_lodger_pi_preserves_cat_api_key_file_reference(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            key_file = env.config_home / "secret_key"
            key_file.write_text("secret123\n", encoding="utf-8")
            env.configure_shim("pi", stdout="pi-ok\n", returncode=0)

            with ServeProcess(env, ["--api-key-file", str(key_file)], headers={"Authorization": "Bearer secret123"}) as srv:
                res = run_cli(env, ["pi", "--port", str(srv.port), "--api-key-file", str(key_file)])
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                models_json = env.pi_dir / "models.json"
                self.assertTrue(models_json.exists(), msg="pi/models.json was not written")
                cfg = json.loads(models_json.read_text(encoding="utf-8"))
                prov = (cfg.get("providers") or {}).get("lodger") or {}
                expected_cat = f"!cat {shlex.quote(os.path.abspath(str(key_file)))}"
                self.assertEqual(prov.get("apiKey"), expected_cat)
                self.assertEqual(models_json.stat().st_mode & 0o777, 0o600)
                self.assertTrue(env.shim_calls("pi"))

    def test_f07_lodger_pi_corrupted_models_json_left_untouched(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            models_json = env.pi_dir / "models.json"
            models_json.write_text("{broken json", encoding="utf-8")
            env.configure_shim("pi", stdout="pi-ok\n", returncode=0)

            with ServeProcess(env) as srv:
                res = run_cli(env, ["pi", "--port", str(srv.port)])
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                self.assertEqual(models_json.read_text(encoding="utf-8"), "{broken json")
                self.assertIn("models.json", res.stderr)

    def test_f07_lodger_pi_when_serve_not_running_exits_1_friendly(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            unused_port = allocate_port()
            res = run_cli(env, ["pi", "--port", str(unused_port)])
            self.assertEqual(res.returncode, 1, msg=res.stdout + res.stderr)
            self.assertNotIn("Traceback", res.stderr)
            self.assertIn("not running", res.stderr.lower().replace("isn't running", "not running"))

    def test_f07_lodger_pi_wrong_api_key_warns_and_runs_pi(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            key_file = env.config_home / "secret_key"
            key_file.write_text("secret123\n", encoding="utf-8")
            env.configure_shim("pi", stdout="pi-ok\n", returncode=0)

            with ServeProcess(env, ["--api-key-file", str(key_file)], headers={"Authorization": "Bearer secret123"}) as srv:
                res = run_cli(env, ["pi", "--port", str(srv.port)])
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                self.assertIn("api key", res.stderr.lower())
                self.assertTrue(env.shim_calls("pi"))

    # ---- Feature #29: CLI validation ----

    def test_f29_serve_unknown_default_exits_nonzero(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            res = _run_cli_expect_fast_exit(self, env, ["serve", "--default", "no_such_model", "--port", str(allocate_port())])
            self.assertNotEqual(res.returncode, 0)
            self.assertNotIn("Traceback", res.stderr)
            self.assertIn("no_such_model", res.stderr)

    def test_f29_serve_negative_idle_exits_nonzero(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            res = _run_cli_expect_fast_exit(self, env, ["serve", "--idle", "-1", "--port", str(allocate_port())])
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("idle", res.stderr.lower())

    def test_f29_serve_port_in_use_prints_friendly_error_no_traceback(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", 0))
                sock.listen(1)
                port = int(sock.getsockname()[1])
                res = _run_cli_expect_fast_exit(self, env, ["serve", "--port", str(port)], timeout=5.0)
            self.assertNotEqual(res.returncode, 0)
            self.assertNotIn("Traceback", res.stderr)
            self.assertIn(str(port), res.stderr)

    def test_f29_serve_invalid_ctx_min_ctx_and_negative_leave_gpu_rejected(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            cases = (
                (["serve", "--min-ctx", "100", "--port", str(allocate_port())], 2),
                (["serve", "--leave-gpu", "-5", "--port", str(allocate_port())], None),
                (["serve", "--threads", "0", "--port", str(allocate_port())], None),
            )
            for args, exact_rc in cases:
                with self.subTest(args=args):
                    res = _run_cli_expect_fast_exit(self, env, args)
                    if exact_rc is not None:
                        self.assertEqual(res.returncode, exact_rc, msg=res.stderr)
                    else:
                        self.assertNotEqual(res.returncode, 0, msg=res.stderr)
                        self.assertTrue(res.stderr.strip(), msg=f"expected stderr rejection for {args}")
                        self.assertNotIn("Traceback", res.stderr)

    def test_f29_serve_missing_gguf_file_arg_exits_with_hint(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            res = _run_cli_expect_fast_exit(self, env, ["serve", "--port", str(allocate_port()), str(env.models / "nonexistent.gguf")])
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("no such file", res.stderr)
            self.assertIn("--default", res.stderr)

    def test_f29_serve_empty_catalog_exits_with_hint(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            env.write_models("folders = []\n")
            res = _run_cli_expect_fast_exit(self, env, ["serve", "--port", str(allocate_port())])
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("no models found", res.stderr)

    # ---- Feature #32: CLI ops, /lodger/status, config.toml, CORS, IPv6 ----

    def test_f32_cli_status_move_reload_unload_happy_and_error_paths(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            unused_port = allocate_port()
            for subcmd in ("status", "move", "reload", "unload"):
                with self.subTest(unused=subcmd):
                    r_bad = run_cli(env, [subcmd, "--port", str(unused_port)])
                    self.assertNotEqual(r_bad.returncode, 0, msg=r_bad.stdout + r_bad.stderr)
                    self.assertNotIn("Traceback", r_bad.stderr)

            with ServeProcess(env, ["--allow-gpu"]) as srv:
                r_st = run_cli(env, ["status", "--port", str(srv.port)])
                self.assertEqual(r_st.returncode, 0, msg=r_st.stderr)
                self.assertIn("m", r_st.stdout)

                r_rl = run_cli(env, ["reload", "--port", str(srv.port)])
                self.assertEqual(r_rl.returncode, 0, msg=r_rl.stderr)

                env.write_models("[models.bad\nfile = ")
                r_rl_bad = run_cli(env, ["reload", "--port", str(srv.port)])
                self.assertNotEqual(r_rl_bad.returncode, 0, msg=r_rl_bad.stdout + r_rl_bad.stderr)
                _write_basic_model(env)

                r_mv = run_cli(env, ["move", "--port", str(srv.port)])
                self.assertEqual(r_mv.returncode, 0, msg=r_mv.stderr)

                r_ul = run_cli(env, ["unload", "--port", str(srv.port)])
                self.assertEqual(r_ul.returncode, 0, msg=r_ul.stderr)

    def test_f32_cli_ask_system_no_think_stdin_and_connection_refused(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            r_err = run_cli(env, ["ask", "--port", str(allocate_port()), "hello"])
            self.assertNotEqual(r_err.returncode, 0)
            self.assertNotIn("Traceback", r_err.stderr)

            env.set_llama_server_scenarios([{"responses": [{"chunks": ["4"]}]}])
            with ServeProcess(env) as srv:
                res = run_cli(
                    env,
                    ["ask", "--port", str(srv.port), "--system", "Be terse", "--no-think", "-"],
                    stdin="What is 2+2?\n",
                )
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                self.assertIn("4", res.stdout)
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/chat/completions"]
                self.assertTrue(reqs)
                msgs = reqs[-1]["body"].get("messages") or []
                self.assertEqual(msgs[0], {"role": "system", "content": "Be terse"})
                self.assertEqual(msgs[1]["content"].strip(), "What is 2+2?")
                self.assertEqual(reqs[-1]["body"].get("chat_template_kwargs"), {"enable_thinking": False})

    def test_f32_status_enriched_with_vram_idle_in_s_and_counters(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([
                {"responses": [{"chunks": ["a ", "b "], "drop_after_chunks": 1, "drop_mode": "exit"}]},
                {"responses": [{"chunks": ["c"]}]},
            ])
            with ServeProcess(env, ["--allow-gpu", "--idle", "5"]) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(_chat_sse_text(events), "a c")

                c_st, _, st = http_json(srv.base_url, "/lodger/status")
                self.assertEqual(c_st, 200)
                self.assertIsInstance(st, dict)
                self.assertIn("idle_in_s", st, msg=st)
                self.assertIsInstance(st["idle_in_s"], (int, float))
                self.assertLessEqual(st["idle_in_s"], 300)
                eng = st.get("engine") or {}
                has_nested_vram = (
                    isinstance(eng.get("now"), dict)
                    and isinstance(eng.get("peak"), dict)
                    and "vram" in eng["now"]
                    and "model_vram" in eng["peak"]
                )
                has_flat_vram = any("vram" in k for k in eng)
                self.assertTrue(has_nested_vram or has_flat_vram, msg=f"missing live/peak VRAM keys in engine: {eng}")
                if has_nested_vram:
                    self.assertIsInstance(eng["now"]["vram"], int)
                    self.assertIsInstance(eng["peak"]["model_vram"], int)
                has_counters = any(k in st for k in ("requests", "continuations", "moves", "stats", "counters"))
                self.assertTrue(has_counters, msg=f"missing request/continuation/move counters in status: {list(st)}")

    def test_f32_config_toml_serve_defaults_and_sighup_config_reload(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.write_config({"serve": {"idle": 5, "allow_gpu": False, "threads": 2}})
            env.set_llama_server_scenarios([{"responses": [{"text": "cfg-ok"}]}])

            with ServeProcess(env) as srv:
                st0 = srv.status()
                self.assertEqual(st0.get("where"), "asleep", msg=st0)
                c, _, resp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(c, 200)
                self.assertEqual(resp["choices"][0]["message"]["content"], "cfg-ok")
                calls = env.llama_server_calls()
                self.assertTrue(calls)
                self.assertEqual(calls[-1]["parsed"].get("-t"), "2", msg=calls[-1]["argv"])

                env.write_config({"gpu_on_battery": True, "serve": {"idle": 5, "allow_gpu": False, "threads": 2}})
                srv.sighup()
                reloaded = _wait_until(
                    lambda: any("read the model list again" in str(ev) for ev in srv.status().get("events", [])),
                    timeout=6.0,
                )
                self.assertTrue(reloaded, msg=srv.status())

    def test_f32_cors_rejects_evil_origins_and_allows_browser_extensions(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([{"responses": [{"repeat": True, "text": "cors-ok"}]}])
            with ServeProcess(env) as srv:
                for bad_origin in (
                    "https://evil.example",
                    "http://localhost.evil.example",
                    "http://127.0.0.1.nip.io",
                    "null",
                    "ftp://localhost",
                ):
                    with self.subTest(bad_origin=bad_origin):
                        c, hdrs, _ = http_json(
                            srv.base_url,
                            "/v1/chat/completions",
                            method="OPTIONS",
                            headers={"Origin": bad_origin},
                        )
                        self.assertEqual(c, 403, msg=bad_origin)
                        self.assertNotIn("access-control-allow-origin", hdrs)

                for good_origin in (
                    "chrome-extension://abcdef",
                    "moz-extension://1234-5678",
                    "http://localhost:3000",
                    "http://[::1]:5173",
                ):
                    with self.subTest(good_origin=good_origin):
                        c_opt, h_opt, _ = http_json(
                            srv.base_url,
                            "/v1/chat/completions",
                            method="OPTIONS",
                            headers={"Origin": good_origin},
                        )
                        self.assertEqual(c_opt, 204, msg=good_origin)
                        self.assertEqual(h_opt.get("access-control-allow-origin"), good_origin)
                        self.assertEqual(h_opt.get("vary"), "Origin")

                        c_post, h_post, _ = http_json(
                            srv.base_url,
                            "/v1/chat/completions",
                            headers={"Origin": good_origin},
                            body={"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                        )
                        self.assertEqual(c_post, 200, msg=good_origin)
                        self.assertEqual(h_post.get("access-control-allow-origin"), good_origin)

    def test_f32_cors_preflight_allows_sdk_headers(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env) as srv:
                code, hdrs, _ = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    method="OPTIONS",
                    headers={
                        "Origin": "http://localhost:3000",
                        "Access-Control-Request-Headers": "Authorization, Content-Type, X-Stainless-OS, OpenAI-Beta, X-Title, HTTP-Referer",
                    },
                )
                self.assertEqual(code, 204)
                allow_hdrs = hdrs.get("access-control-allow-headers", "").lower()
                for expected in ("x-stainless-os", "openai-beta", "x-title", "http-referer"):
                    self.assertIn(expected, allow_hdrs, msg=hdrs)

    def test_f32_ipv6_loopback_serves_openai_anthropic_and_control_routes(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            env.set_llama_server_scenarios([{"responses": [{"text": "v6-ok"}]}])
            with ServeProcess(env) as srv:
                try:
                    raw_health = http_raw(
                        "::1",
                        srv.port,
                        f"GET /health HTTP/1.1\r\nHost: [::1]:{srv.port}\r\nConnection: close\r\n\r\n".encode("utf-8"),
                        ipv6=True,
                    ).decode("utf-8", errors="replace")
                except OSError as ex:
                    self.fail(f"IPv6 [::1]:{srv.port} connection failed: {ex}")
                self.assertTrue(raw_health.startswith("HTTP/1.1 200"), msg=raw_health)

                payload = json.dumps({"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8")
                try:
                    raw_chat = http_raw(
                        "::1",
                        srv.port,
                        (
                            f"POST /v1/chat/completions HTTP/1.1\r\n"
                            f"Host: [::1]:{srv.port}\r\n"
                            f"Origin: http://[::1]:5173\r\n"
                            f"Content-Type: application/json\r\n"
                            f"Content-Length: {len(payload)}\r\n"
                            f"Connection: close\r\n\r\n"
                        ).encode("utf-8")
                        + payload,
                        ipv6=True,
                    ).decode("utf-8", errors="replace")
                except OSError as ex:
                    self.fail(f"IPv6 [::1]:{srv.port} POST failed: {ex}")
                self.assertTrue(raw_chat.startswith("HTTP/1.1 200"), msg=raw_chat)
                self.assertIn("access-control-allow-origin: http://[::1]:5173", raw_chat.lower())
                self.assertIn("v6-ok", raw_chat)

    def test_f32_ipv6_host_spoof_rejected_403(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env) as srv:
                try:
                    raw = http_raw(
                        "::1",
                        srv.port,
                        b"GET /health HTTP/1.1\r\nHost: [::2]:8181\r\nConnection: close\r\n\r\n",
                        ipv6=True,
                    ).decode("utf-8", errors="replace")
                except OSError as ex:
                    self.fail(f"IPv6 [::1]:{srv.port} connection failed: {ex}")
                self.assertTrue(raw.startswith("HTTP/1.1 403"), msg=raw)
                self.assertIn("permission_error", raw)

    def test_f32_unknown_http_routes_and_expect_100_refusal(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _write_basic_model(env)
            with ServeProcess(env) as srv:
                c_get, _, b_get = http_json(srv.base_url, "/nonexistent")
                self.assertEqual(c_get, 404, msg=b_get)
                c_post, _, b_post = http_json(srv.base_url, "/nonexistent", method="POST", body={})
                self.assertEqual(c_post, 404, msg=b_post)

                raw = http_raw(
                    "127.0.0.1",
                    srv.port,
                    b"POST /v1/chat/completions HTTP/1.1\r\n"
                    b"Host: evil.example\r\n"
                    b"Expect: 100-continue\r\n"
                    b"Content-Length: 100\r\n"
                    b"Connection: close\r\n\r\n",
                ).decode("utf-8", errors="replace")
                self.assertNotIn("100 Continue", raw)
                self.assertTrue(raw.startswith("HTTP/1.1 403"), msg=raw)


if __name__ == "__main__":
    unittest.main()
