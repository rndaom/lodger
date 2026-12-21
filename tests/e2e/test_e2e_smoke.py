"""Smoke tests verifying the opaque-box E2E harness against bin/lodger."""
from __future__ import annotations

import errno
import http.server
import json
import os
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

from tests.e2e.harness import (
    PROFILES,
    IsolatedEnv,
    ServeProcess,
    allocate_port,
    http_json,
    http_sse,
    run_cli,
)


class E2EHarnessSmokeTests(unittest.TestCase):
    def test_env_isolation_and_cleanup(self) -> None:
        real_cfg = Path.home() / ".config" / "lodger" / "config.toml"
        real_cfg_mtime = real_cfg.stat().st_mtime_ns if real_cfg.exists() else None
        real_state = Path.home() / ".local" / "state" / "lodger"
        real_cal = real_state / "calibration.jsonl"
        real_cal_size = real_cal.stat().st_size if real_cal.exists() else None

        with IsolatedEnv(profile="desktop-amd") as env:
            temp_root = env.root
            self.assertTrue(temp_root.exists())
            for var in ("HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME", "XDG_RUNTIME_DIR"):
                self.assertTrue(Path(env.env[var]).is_relative_to(temp_root), f"{var} not inside {temp_root}")

            gguf = env.write_gguf("tiny.gguf", name="tiny-smoke", layers=4)
            env.write_models(f'[models.tiny]\nfile = "{gguf}"\n')
            res = run_cli(env, ["doctor"])
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertIn(str(env.models_file), res.stdout)
            self.assertTrue(env.shim_calls("systemctl"))

        self.assertFalse(temp_root.exists())
        if real_cfg_mtime is not None:
            self.assertEqual(real_cfg.stat().st_mtime_ns, real_cfg_mtime)
        if real_cal_size is not None:
            self.assertEqual(real_cal.stat().st_size, real_cal_size)

    def test_multi_hardware_profiles_doctor_and_plan(self) -> None:
        expected_snippets = {
            "desktop-amd": ("0000:03:00.0", "amdgpu"),
            "laptop-nvidia": ("0000:01:00.0", "nvidia"),
            "laptop-apu": ("0000:c4:00.0", "amdgpu"),
            "desktop-arc": ("0000:03:00.0", "xe"),
        }
        for profile in PROFILES:
            with self.subTest(profile=profile):
                backends = ("cuda",) if profile == "laptop-nvidia" else ("vulkan",)
                with IsolatedEnv(profile=profile, backends=backends) as env:
                    gguf = env.write_gguf("model.gguf", name=f"model-{profile}", layers=4)
                    env.write_models(f'[models.smoke]\nfile = "{gguf}"\nctx = 8192\n')

                    doc = run_cli(env, ["doctor"])
                    self.assertEqual(doc.returncode, 0, msg=doc.stderr)
                    pci, drv = expected_snippets[profile]
                    self.assertIn(pci, doc.stdout)
                    self.assertIn(f"driver {drv}", doc.stdout)
                    if profile == "laptop-nvidia":
                        self.assertIn("power suspended", doc.stdout)
                        self.assertIn("on battery", doc.stdout)
                        env.set_power_state(pci, "active")
                        env.set_power_source(1, "Charging")
                        doc_awake = run_cli(env, ["doctor"])
                        self.assertEqual(doc_awake.returncode, 0, msg=doc_awake.stderr)
                        self.assertIn("8.0 GiB", doc_awake.stdout)

                    plan_res = run_cli(env, ["plan", "smoke", "--allow-gpu"])
                    self.assertEqual(plan_res.returncode, 0, msg=plan_res.stderr + plan_res.stdout)
                    self.assertTrue(env.fit_params_calls())

    def test_gguf_variants_and_fit_params_recording(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            dense = env.write_gguf("dense.gguf", arch="llama", name="dense-smoke", layers=4)
            moe = env.write_gguf("moe.gguf", arch="qwen3moe", name="moe-smoke", layers=4, experts=8, expert_used=2)
            mmproj = env.write_mmproj("mmproj.gguf", projector_type="mlp", width=1152, ffn=4304)
            looped = env.write_gguf("loop.gguf", arch="inkling2_loop", name="loop-smoke", layers=6, loop_start=1, loop_end=4, loop_count=3)
            nextn = env.write_gguf("nextn.gguf", arch="deepseek2", name="nextn-smoke", layers=6, nextn_predict_layers=1)
            gemma4 = env.write_gguf(
                "gemma4.gguf",
                arch="gemma4",
                name="gemma4-smoke",
                layers=6,
                swa_window=1024,
                swa_pattern=4,
                shared_kv_layers=2,
                key_length=256,
                key_length_swa=128,
                value_length=256,
                value_length_swa=128,
                per_layer_token_embd=True,
            )
            env.write_lora("adapter.gguf", alpha=16.0, layers=4)
            shards = env.write_split_gguf("split-model", shards=2, layers=4)
            self.assertEqual(len(shards), 2)

            env.write_models(
                "\n".join([
                    "[models.dense]",
                    f'file = "{dense}"',
                    f'mmproj = "{mmproj}"',
                    "[models.moe]",
                    f'file = "{moe}"',
                    "[models.looped]",
                    f'file = "{looped}"',
                    "[models.nextn]",
                    f'file = "{nextn}"',
                    'spec-type = "draft-mtp"',
                    "[models.gemma4]",
                    f'file = "{gemma4}"',
                    "[models.split]",
                    f'file = "{shards[0]}"',
                ])
                + "\n"
            )

            for name in ("dense", "moe", "looped", "nextn", "gemma4", "split"):
                with self.subTest(model=name):
                    before = len(env.fit_params_calls())
                    res = run_cli(env, ["plan", name])
                    self.assertEqual(res.returncode, 0, msg=res.stderr + res.stdout)
                    calls = env.fit_params_calls()
                    self.assertGreater(len(calls), before)
                    self.assertIn("--fit-print", calls[-1]["argv"])

    def test_serve_idle_and_sighup_reload(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            m2 = env.write_gguf("m2.gguf", name="m2", layers=4)
            env.write_models(f'[models.first]\nfile = "{m1}"\n')

            with ServeProcess(env, ["--idle", "10"]) as srv:
                code, _, health = http_json(srv.base_url, "/health")
                self.assertEqual(code, 200)
                self.assertEqual(health, {"status": "ok", "asleep": True})

                code, _, models_body = http_json(srv.base_url, "/v1/models")
                self.assertEqual(code, 200)
                self.assertEqual([m["id"] for m in models_body["data"]], ["first"])

                st = srv.status()
                self.assertEqual(st["where"], "asleep")
                self.assertEqual(st["model"], "first")

                env.write_models(f'[models.first]\nfile = "{m1}"\n[models.second]\nfile = "{m2}"\n')
                srv.sighup()
                deadline = time.monotonic() + 8.0
                ids: list[str] = []
                while time.monotonic() < deadline:
                    _, _, body = http_json(srv.base_url, "/v1/models")
                    ids = [m["id"] for m in body["data"]]
                    if "second" in ids:
                        break
                    time.sleep(0.2)
                self.assertEqual(ids, ["first", "second"])

    def test_serve_active_chat_sse_and_midstream_drop_continuation(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("chat.gguf", name="chat-smoke", layers=4)
            env.write_models(f'[models.chat]\nfile = "{m1}"\nctx = 4096\n')

            env.set_llama_server_scenarios(
                [
                    {
                        "responses": [
                            {"text": "whole reply ok"},
                            {"chunks": ["stream ", "one"]},
                            {"chunks": ["part-A ", "part-B ", "part-C"], "drop_after_chunks": 2, "drop_mode": "exit"},
                        ]
                    },
                    {
                        "responses": [
                            {"chunks": ["part-C", " done"]},
                        ]
                    },
                ]
            )

            child_pids: list[int] = []
            with ServeProcess(env) as srv:
                code, _, health = http_json(srv.base_url, "/health")
                self.assertEqual(code, 200)
                self.assertEqual(health["status"], "ok")

                st = srv.status()
                self.assertTrue(st["ready"])
                self.assertEqual(st["where"], "processor")

                # 1. Non-streaming chat completion
                code, _, resp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "chat", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(resp["choices"][0]["message"]["content"], "whole reply ok")

                # 2. Normal SSE chat completion
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "chat", "stream": True, "messages": [{"role": "user", "content": "stream"}]},
                )
                self.assertEqual(code, 200)
                sse_text = "".join(
                    (json.loads(data)["choices"][0]["delta"].get("content") or "")
                    for ev_name, data in events
                    if ev_name is None and data != "[DONE]" and "choices" in data
                )
                self.assertEqual(sse_text, "stream one")
                self.assertEqual(events[-1], (None, "[DONE]"))

                # 3. Mid-stream drop continuation across 2 FakeLlamaServer instances
                code, _, cont_events = http_sse(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "chat", "stream": True, "messages": [{"role": "user", "content": "continue please"}]},
                )
                self.assertEqual(code, 200)
                cont_text = "".join(
                    (json.loads(data)["choices"][0]["delta"].get("content") or "")
                    for ev_name, data in cont_events
                    if ev_name is None and data != "[DONE]" and "choices" in data
                )
                self.assertEqual(cont_text, "part-A part-B part-C done")
                self.assertTrue(any(ev == ":" and "continuing" in data for ev, data in cont_events))
                self.assertEqual(cont_events[-1], (None, "[DONE]"))

                calls = env.llama_server_calls()
                self.assertEqual(len(calls), 2)
                child_pids = [int(c["pid"]) for c in calls]

                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/chat/completions"]
                self.assertEqual(len(reqs), 4)
                # Verify the 4th request (2nd engine) carried the partial assistant continuation.
                last_msgs = reqs[-1]["body"]["messages"]
                self.assertEqual(last_msgs[-1]["role"], "assistant")
                self.assertEqual(last_msgs[-1]["content"], "part-A part-B ")

                srv.sigterm()

            # Verify zero leaked FakeLlamaServer child processes after ServeProcess exit.
            for pid in child_pids:
                with self.assertRaises(OSError) as ctx:
                    os.kill(pid, 0)
                self.assertEqual(ctx.exception.errno, errno.ESRCH)

    def test_http_map_rewrites_urlopen_without_sitecustomize_stderr(self) -> None:
        class _LocalHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                pass

            def do_GET(self) -> None:
                body = json.dumps({"ok": True, "path": self.path}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.HTTPServer(("127.0.0.1", 0), _LocalHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with IsolatedEnv(profile="desktop-amd") as env:
                proc_env = dict(env.env)
                proc_env["LODGER_E2E_HTTP_MAP"] = json.dumps({"https://api.example.test": f"http://127.0.0.1:{port}"})
                code = (
                    "import json, urllib.request\n"
                    "with urllib.request.urlopen('https://api.example.test/releases/latest', timeout=5.0) as r:\n"
                    "    print(json.dumps(json.loads(r.read().decode('utf-8'))))\n"
                )
                res = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True, env=proc_env, timeout=10.0)
                self.assertEqual(res.returncode, 0, msg=res.stderr)
                self.assertEqual(res.stderr, "")
                self.assertEqual(json.loads(res.stdout), {"ok": True, "path": "/releases/latest"})
        finally:
            srv.shutdown()
            srv.server_close()

    def test_bytes_scandir_dev_nvidia_and_nvml_xid_thresholds(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia") as env:
            env.add_proc_fdinfo(99999, 7, "renderD128", {"drm-engine-gfx": "100 ns"})
            env.set_power_state("0000:01:00.0", "active")
            env.set_nvml_state(
                pci="0000:01:00.0",
                total=8 << 30,
                used=2 << 30,
                temp_c=82,
                temp_crit_c=90,
                temp_emergency_c=102,
                xid_error=79,
            )
            probe = (
                "import ctypes, json, os\n"
                "drm = list(os.scandir(b'/sys/class/drm'))\n"
                "proc = list(os.scandir(b'/proc'))\n"
                "fdinfo = list(os.scandir(b'/proc/99999/fdinfo'))\n"
                "assert drm and all(isinstance(e.name, bytes) and isinstance(e.path, bytes) for e in drm)\n"
                "assert any(e.name == b'99999' for e in proc)\n"
                "assert any(e.name == b'7' and e.is_file() for e in fdinfo)\n"
                "st_nv = os.stat('/dev/nvidia0')\n"
                "lib1 = ctypes.CDLL('libnvidia-ml.so.1')\n"
                "lib2 = ctypes.cdll.LoadLibrary('libnvidia-ml.so.1')\n"
                "assert lib1.nvmlInit_v2() == 0 and lib2.nvmlInit_v2() == 0\n"
                "h = ctypes.c_void_p()\n"
                "assert lib2.nvmlDeviceGetHandleByPciBusId_v2(b'0000:01:00.0', ctypes.byref(h)) == 0\n"
                "slow = ctypes.c_uint()\n"
                "shut = ctypes.c_uint()\n"
                "assert lib2.nvmlDeviceGetTemperatureThreshold(h, 1, ctypes.byref(slow)) == 0\n"
                "assert lib2.nvmlDeviceGetTemperatureThreshold(h, 0, ctypes.byref(shut)) == 0\n"
                "es = ctypes.c_void_p()\n"
                "assert lib2.nvmlEventSetCreate(ctypes.byref(es)) == 0\n"
                "assert lib2.nvmlDeviceRegisterEvents(h, ctypes.c_ulonglong(0x8), es) == 0\n"
                "class Ev(ctypes.Structure):\n"
                "    _fields_ = [('device', ctypes.c_void_p), ('eventType', ctypes.c_ulonglong),\n"
                "                ('eventData', ctypes.c_ulonglong), ('gpuInstanceId', ctypes.c_uint),\n"
                "                ('computeInstanceId', ctypes.c_uint)]\n"
                "ev = Ev()\n"
                "rc_ev1 = lib2.nvmlEventSetWait_v2(es, ctypes.byref(ev), 0)\n"
                "rc_ev2 = lib2.nvmlEventSetWait_v2(es, ctypes.byref(ev), 0)\n"
                "assert lib2.nvmlEventSetFree(es) == 0\n"
                "assert lib2.nvmlShutdown() == 0\n"
                "class Mem(ctypes.Structure):\n"
                "    _fields_ = [('t', ctypes.c_ulonglong), ('f', ctypes.c_ulonglong), ('u', ctypes.c_ulonglong)]\n"
                "rc_post = lib2.nvmlDeviceGetMemoryInfo(h, ctypes.byref(Mem()))\n"
                "print(json.dumps({'nv_size': st_nv.st_size, 'slow': slow.value, 'shut': shut.value,\n"
                "                  'rc_ev1': rc_ev1, 'et': ev.eventType, 'ed': ev.eventData,\n"
                "                  'rc_ev2': rc_ev2, 'rc_post': rc_post}))\n"
            )
            res = subprocess.run([sys.executable, "-c", probe], text=True, capture_output=True, env=env.env, timeout=10.0)
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertEqual(res.stderr, "")
            out = json.loads(res.stdout)
            self.assertEqual(out["slow"], 90)
            self.assertEqual(out["shut"], 102)
            self.assertEqual(out["rc_ev1"], 0)
            self.assertEqual(out["et"], 0x8)
            self.assertEqual(out["ed"], 79)
            self.assertEqual(out["rc_ev2"], 10)
            self.assertEqual(out["rc_post"], 1)

    def test_tokenize_non_consuming_and_responses_chat_tool_calls(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            m1 = env.write_gguf("tools.gguf", name="tools-smoke", layers=4)
            env.write_models(f'[models.tools]\nfile = "{m1}"\nctx = 4096\n')

            # 1. Direct FakeLlamaServer check: /tokenize and utility routes must not consume queued chat responses.
            direct_port = allocate_port()
            env.set_llama_server_scenarios([{"responses": [{"text": "queued-chat-preserved"}]}])
            srv_proc = subprocess.Popen(
                [str(env.llama_bin / "llama-server"), "--host", "127.0.0.1", "--port", str(direct_port)],
                env=env.env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                base = f"http://127.0.0.1:{direct_port}"
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    try:
                        code, _, _ = http_json(base, "/health", timeout=1.0)
                        if code == 200:
                            break
                    except OSError:
                        time.sleep(0.05)
                for util_path, body in (
                    ("/tokenize", {"content": "hi"}),
                    ("/detokenize", {"tokens": [1, 2]}),
                    ("/apply-template", {"messages": [{"role": "user", "content": "hi"}]}),
                    ("/v1/rerank", {"query": "q", "documents": ["d1"]}),
                    ("/v1/responses/input_tokens", {"input": "hi"}),
                    ("/responses/input_tokens", {"input": "hi"}),
                    ("/v1/messages/count_tokens", {"messages": []}),
                    ("/v1/chat/completions/input_tokens", {"messages": []}),
                    ("/chat/completions/input_tokens", {"messages": []}),
                ):
                    ucode, _, _ = http_json(base, util_path, body=body)
                    self.assertEqual(ucode, 200, msg=util_path)
                ccode, _, cresp = http_json(base, "/v1/chat/completions", body={"stream": False, "messages": [{"role": "user", "content": "hi"}]})
                self.assertEqual(ccode, 200)
                self.assertEqual(cresp["choices"][0]["message"]["content"], "queued-chat-preserved")
            finally:
                srv_proc.terminate()
                srv_proc.wait(timeout=5.0)

            # 2. Through ServeProcess: non-stream chat tool_calls & /v1/responses function_call SSE.
            env.set_llama_server_scenarios([
                {
                    "responses": [
                        {"tool_calls": [{"id": "call_chat_1", "name": "get_weather", "arguments": "{\"city\":\"NYC\"}"}]},
                        {"tool_calls": [{"id": "call_resp_1", "name": "search_docs", "arguments": "{\"q\":\"lodger\"}"}]},
                    ]
                }
            ])
            with ServeProcess(env) as srv:
                code, _, chat_resp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "tools", "stream": False, "messages": [{"role": "user", "content": "weather"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(chat_resp["choices"][0]["finish_reason"], "tool_calls")
                self.assertEqual(chat_resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather")

                code, _, resp_events = http_sse(
                    srv.base_url,
                    "/v1/responses",
                    body={"model": "tools", "stream": True, "input": "search"},
                )
                self.assertEqual(code, 200)
                ev_names = [name for name, _ in resp_events]
                self.assertIn("response.function_call_arguments.delta", ev_names)
                self.assertIn("response.function_call_arguments.done", ev_names)
                added = [json.loads(data) for name, data in resp_events if name == "response.output_item.added"]
                self.assertTrue(any(ev["item"].get("type") == "function_call" and ev["item"].get("name") == "search_docs" for ev in added))
                completed = [json.loads(data) for name, data in resp_events if name == "response.completed"]
                self.assertEqual(len(completed), 1)
                self.assertEqual(completed[0]["response"]["output"][0]["type"], "function_call")
                self.assertEqual(completed[0]["response"]["output"][0]["arguments"], "{\"q\":\"lodger\"}")


if __name__ == "__main__":
    unittest.main()
