"""Tier 1 Happy-Path Feature Coverage: APIs, Continuation, Ollama & Serve Safety (Features #25-#31, Areas A9-A12)."""
from __future__ import annotations

import datetime
import json
import socket
import subprocess
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from tests.e2e.harness import (
    IsolatedEnv,
    ServeProcess,
    allocate_port,
    http_json,
    http_ndjson,
    http_sse,
    run_cli,
)


def _setup_single_model(env: IsolatedEnv, name: str = "chat", *, ctx: int = 4096, extra_toml: str = "") -> Path:
    gguf = env.write_gguf(f"{name}.gguf", name=name, layers=4)
    body = f'[models.{name}]\nfile = "{gguf}"\nctx = {ctx}\n{extra_toml}'
    env.write_models(body)
    return gguf


def _open_raw_request(host: str, port: int, method: str, path: str, body: dict[str, Any]) -> socket.socket:
    payload = json.dumps(body).encode("utf-8")
    req = (
        f"{method} {path} HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        f"Connection: close\r\n"
        f"\r\n"
    ).encode("utf-8") + payload
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(5.0)
    sock.connect((host, port))
    sock.sendall(req)
    return sock


def _wait_until(predicate: Any, timeout: float = 10.0, interval: float = 0.1) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


# ---------------------------------------------------------------------------
# Feature #25 (Area A9): OpenAI Responses API continuation & sequence_number
# ---------------------------------------------------------------------------


class TestFeature25ResponsesAPI(unittest.TestCase):
    def test_responses_non_streaming_happy_path(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "resp")
            env.set_llama_server_scenarios([{"responses": [{"text": "responses nonstream ok"}]}])
            with ServeProcess(env) as srv:
                code, _, body = http_json(
                    srv.base_url,
                    "/v1/responses",
                    body={"model": "resp", "stream": False, "input": "hello"},
                )
                self.assertEqual(code, 200)
                self.assertEqual(body["object"], "response")
                self.assertEqual(body["status"], "completed")
                self.assertEqual(body["output"][0]["type"], "message")
                self.assertEqual(body["output"][0]["content"][0]["text"], "responses nonstream ok")
                self.assertGreaterEqual(body["usage"]["output_tokens"], 1)

    def test_responses_alias_path_streaming_happy_path(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "resp")
            env.set_llama_server_scenarios([{"responses": [{"chunks": ["alias ", "stream ", "ok"]}]}])
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/responses",
                    body={"model": "resp", "stream": True, "input": "hi"},
                )
                self.assertEqual(code, 200)
                names = [name for name, _ in events]
                for expected in (
                    "response.created",
                    "response.in_progress",
                    "response.output_item.added",
                    "response.content_part.added",
                    "response.output_text.delta",
                    "response.output_text.done",
                    "response.content_part.done",
                    "response.output_item.done",
                    "response.completed",
                ):
                    self.assertIn(expected, names)
                deltas = [json.loads(d)["delta"] for n, d in events if n == "response.output_text.delta"]
                self.assertEqual("".join(deltas), "alias stream ok")
                seqs = [json.loads(d)["sequence_number"] for n, d in events if n and n.startswith("response.")]
                self.assertEqual(seqs, list(range(len(seqs))))

    def test_responses_multi_item_move_after_reasoning_done_continues_message(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "resp")
            env.set_llama_server_scenarios(
                [
                    {
                        "responses": [
                            {
                                "reasoning": ["step-one"],
                                "chunks": ["msg-A ", "msg-B"],
                                "drop_after_chunks": 2,
                                "drop_mode": "exit",
                            }
                        ]
                    },
                    {"responses": [{"chunks": ["msg-B"]}]},
                ]
            )
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/responses",
                    body={"model": "resp", "stream": True, "input": "reason then answer"},
                )
                self.assertEqual(code, 200)
                self.assertEqual(len(env.llama_server_calls()), 2)
                r_deltas = [json.loads(d)["delta"] for n, d in events if n == "response.reasoning_text.delta"]
                m_deltas = [json.loads(d)["delta"] for n, d in events if n == "response.output_text.delta"]
                self.assertEqual("".join(r_deltas), "step-one")
                self.assertEqual("".join(m_deltas), "msg-A msg-B")
                completed = [json.loads(d) for n, d in events if n == "response.completed"]
                self.assertEqual(len(completed), 1)
                output = completed[0]["response"]["output"]
                self.assertEqual([o["type"] for o in output], ["reasoning", "message"])
                self.assertEqual(output[1]["content"][0]["text"], "msg-A msg-B")

    def test_responses_monotonic_sequence_number_across_continuation_move(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "resp")
            env.set_llama_server_scenarios(
                [
                    {"responses": [{"chunks": ["alpha ", "beta"], "drop_after_chunks": 1, "drop_mode": "exit"}]},
                    {"responses": [{"chunks": ["beta ", "gamma"]}]},
                ]
            )
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/responses",
                    body={"model": "resp", "stream": True, "input": "continue"},
                )
                self.assertEqual(code, 200)
                names = [n for n, _ in events]
                self.assertEqual(names.count("response.created"), 1)
                self.assertEqual(names.count("response.in_progress"), 1)
                resp_events = [(n, json.loads(d)) for n, d in events if n and n.startswith("response.")]
                self.assertTrue(all("sequence_number" in payload for _, payload in resp_events))
                seqs = [payload["sequence_number"] for _, payload in resp_events]
                self.assertTrue(all(isinstance(s, int) for s in seqs))
                self.assertTrue(all(b > a for a, b in zip(seqs, seqs[1:])), f"Non-monotonic sequence_number: {seqs}")

    def test_responses_finishing_emits_missing_reasoning_and_function_call_done(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "resp")
            env.set_llama_server_scenarios(
                [
                    {"responses": [{"reasoning": ["think1 ", "think2"], "drop_after_chunks": 1, "drop_mode": "exit"}]},
                    {
                        "responses": [
                            {
                                "reasoning": ["think2"],
                                "tool_calls": [{"id": "call_r1", "name": "lookup", "arguments": '{"k":1}'}],
                            }
                        ]
                    },
                ]
            )
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/responses",
                    body={"model": "resp", "stream": True, "input": "think and call"},
                )
                self.assertEqual(code, 200)
                r_done = [json.loads(d) for n, d in events if n == "response.reasoning_text.done"]
                fc_done = [json.loads(d) for n, d in events if n == "response.function_call_arguments.done"]
                self.assertEqual(len(r_done), 1, f"Missing response.reasoning_text.done in {[n for n, _ in events]}")
                self.assertEqual(r_done[0]["text"], "think1 think2")
                self.assertEqual(len(fc_done), 1, f"Missing response.function_call_arguments.done in {[n for n, _ in events]}")
                self.assertEqual(fc_done[0]["arguments"], '{"k":1}')
                item_done = [json.loads(d) for n, d in events if n == "response.output_item.done"]
                self.assertEqual([i["item"]["type"] for i in item_done], ["reasoning", "function_call"])

    def test_responses_finishing_emits_output_text_done_on_continued_message(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "resp")
            env.set_llama_server_scenarios(
                [
                    {"responses": [{"chunks": ["first ", "second"], "drop_after_chunks": 1, "drop_mode": "exit"}]},
                    {"responses": [{"chunks": ["second ", "third"]}]},
                ]
            )
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/responses",
                    body={"model": "resp", "stream": True, "input": "finish message"},
                )
                self.assertEqual(code, 200)
                t_done = [json.loads(d) for n, d in events if n == "response.output_text.done"]
                p_done = [json.loads(d) for n, d in events if n == "response.content_part.done"]
                i_done = [json.loads(d) for n, d in events if n == "response.output_item.done"]
                self.assertEqual(len(t_done), 1)
                self.assertEqual(t_done[0]["text"], "first second third")
                self.assertEqual(len(p_done), 1)
                self.assertEqual(len(i_done), 1)

    def test_responses_function_call_streaming_and_usage_accumulation_across_moves(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "resp")
            env.set_llama_server_scenarios(
                [
                    {"responses": [{"chunks": ["Checking ", "now"], "drop_after_chunks": 1, "drop_mode": "exit"}]},
                    {
                        "responses": [
                            {
                                "chunks": ["now."],
                                "tool_calls": [
                                    {"id": "call_fn_1", "name": "get_info", "arguments_chunks": ['{"x":', "42}"]},
                                ],
                            }
                        ]
                    },
                ]
            )
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/responses",
                    body={"model": "resp", "stream": True, "input": "check info"},
                )
                self.assertEqual(code, 200)
                fc_deltas = [json.loads(d)["delta"] for n, d in events if n == "response.function_call_arguments.delta"]
                self.assertEqual("".join(fc_deltas), '{"x":42}')
                completed = [json.loads(d) for n, d in events if n == "response.completed"]
                self.assertEqual(len(completed), 1)
                resp = completed[0]["response"]
                self.assertEqual([o["type"] for o in resp["output"]], ["message", "function_call"])
                self.assertEqual(resp["output"][1]["name"], "get_info")
                self.assertEqual(resp["output"][1]["arguments"], '{"x":42}')
                # 1 piece before move + 3 emitted chunks in 2nd engine (1 text + 2 arg chunks) = 4 output tokens
                self.assertEqual(resp["usage"]["output_tokens"], 4)
                self.assertEqual(resp["usage"]["input_tokens"], 9)


# ---------------------------------------------------------------------------
# Feature #26 (Area A10): Anthropic Messages API continuation
# ---------------------------------------------------------------------------


class TestFeature26MessagesAPI(unittest.TestCase):
    def test_messages_streaming_with_api_key_thinking_text_tool_use(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "msg")
            key_file = env.root / "api.key"
            key_file.write_text("anthropic-secret-key\n", encoding="utf-8")
            env.set_llama_server_scenarios(
                [
                    {
                        "responses": [
                            {
                                "reasoning": ["plan1"],
                                "chunks": ["hello"],
                                "tool_calls": [{"id": "toolu_1", "name": "calc", "arguments": '{"n":1}'}],
                            }
                        ]
                    }
                ]
            )
            with ServeProcess(env, ["--api-key-file", str(key_file)], headers={"X-Api-Key": "anthropic-secret-key"}) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/messages",
                    headers={"X-Api-Key": "anthropic-secret-key"},
                    body={
                        "model": "msg",
                        "max_tokens": 128,
                        "stream": True,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                self.assertEqual(code, 200)
                names = [n for n, _ in events]
                self.assertEqual(names[0], "message_start")
                self.assertEqual(names[-2:], ["message_delta", "message_stop"])
                starts = [json.loads(d)["content_block"]["type"] for n, d in events if n == "content_block_start"]
                self.assertEqual(starts, ["thinking", "text", "tool_use"])
                deltas = [json.loads(d)["delta"]["type"] for n, d in events if n == "content_block_delta"]
                self.assertEqual(deltas, ["thinking_delta", "signature_delta", "text_delta", "input_json_delta"])
                stops = [json.loads(d)["index"] for n, d in events if n == "content_block_stop"]
                self.assertEqual(stops, [0, 1, 2])
                msg_delta = [json.loads(d) for n, d in events if n == "message_delta"][0]
                self.assertEqual(msg_delta["delta"]["stop_reason"], "tool_use")

    def test_messages_non_streaming_happy_path(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "msg")
            env.set_llama_server_scenarios([{"responses": [{"reasoning": ["plan"], "chunks": ["final answer"]}]}])
            with ServeProcess(env) as srv:
                code, _, body = http_json(
                    srv.base_url,
                    "/v1/messages",
                    body={
                        "model": "msg",
                        "max_tokens": 64,
                        "stream": False,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                self.assertEqual(code, 200)
                self.assertEqual(body["type"], "message")
                self.assertEqual(body["role"], "assistant")
                self.assertEqual(body["content"][0]["type"], "thinking")
                self.assertEqual(body["content"][0]["thinking"], "plan")
                self.assertEqual(body["content"][1]["type"], "text")
                self.assertEqual(body["content"][1]["text"], "final answer")
                self.assertEqual(body["stop_reason"], "end_turn")
                self.assertGreaterEqual(body["usage"]["output_tokens"], 2)

    def test_messages_continuation_attempt1_new_block_preserves_signature_and_stop(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "msg")
            env.set_llama_server_scenarios(
                [
                    {"responses": [{"reasoning": ["r1 ", "r2"], "drop_after_chunks": 1, "drop_mode": "exit"}]},
                    {"responses": [{"reasoning": ["r2"], "chunks": ["answer"]}]},
                ]
            )
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/messages",
                    body={
                        "model": "msg",
                        "max_tokens": 128,
                        "stream": True,
                        "messages": [{"role": "user", "content": "think and reply"}],
                    },
                )
                self.assertEqual(code, 200)
                parsed = [(n, json.loads(d)) for n, d in events if n and n != ":" and d != "[DONE]"]
                sigs = [
                    (p["index"], p["delta"].get("signature"))
                    for n, p in parsed
                    if n == "content_block_delta" and p["delta"].get("type") == "signature_delta"
                ]
                self.assertEqual(sigs, [(0, "sig1")])
                stops = [p["index"] for n, p in parsed if n == "content_block_stop"]
                self.assertEqual(stops, [0, 1])
                stop0_pos = next(i for i, (n, p) in enumerate(parsed) if n == "content_block_stop" and p["index"] == 0)
                start1_pos = next(i for i, (n, p) in enumerate(parsed) if n == "content_block_start" and p["index"] == 1)
                self.assertLess(stop0_pos, start1_pos)

    def test_messages_signature_delta_and_block_stop_across_moves_not_lost(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "msg")
            env.set_llama_server_scenarios(
                [
                    {"responses": [{"reasoning": ["r1 ", "r2"], "drop_after_chunks": 1, "drop_mode": "exit"}]},
                    {"responses": [{"reasoning": ["r2"], "chunks": ["t1 ", "t2"], "drop_after_chunks": 2, "drop_mode": "exit"}]},
                    {"responses": [{"chunks": ["t2"]}]},
                ]
            )
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/messages",
                    body={
                        "model": "msg",
                        "max_tokens": 128,
                        "stream": True,
                        "messages": [{"role": "user", "content": "multi move"}],
                    },
                )
                self.assertEqual(code, 200)
                self.assertEqual(len(env.llama_server_calls()), 3)
                parsed = [(n, json.loads(d)) for n, d in events if n and n != ":" and d != "[DONE]"]
                sigs = [
                    p["delta"].get("signature")
                    for n, p in parsed
                    if n == "content_block_delta" and p["delta"].get("type") == "signature_delta"
                ]
                self.assertEqual(sigs, ["sig1"])
                stops = [p["index"] for n, p in parsed if n == "content_block_stop"]
                self.assertEqual(stops, [0, 1])
                text = "".join(
                    p["delta"].get("text", "")
                    for n, p in parsed
                    if n == "content_block_delta" and p["delta"].get("type") == "text_delta"
                )
                self.assertEqual(text, "t1 t2")

    def test_messages_continuation_single_message_start_and_output_tokens_sum(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "msg")
            env.set_llama_server_scenarios(
                [
                    {"responses": [{"chunks": ["one ", "two ", "three"], "drop_after_chunks": 2, "drop_mode": "exit"}]},
                    {"responses": [{"chunks": ["three ", "four"]}]},
                ]
            )
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/messages",
                    body={
                        "model": "msg",
                        "max_tokens": 128,
                        "stream": True,
                        "messages": [{"role": "user", "content": "count"}],
                    },
                )
                self.assertEqual(code, 200)
                names = [n for n, _ in events]
                self.assertEqual(names.count("message_start"), 1)
                self.assertEqual(names.count("message_stop"), 1)
                text = "".join(
                    json.loads(d)["delta"].get("text", "")
                    for n, d in events
                    if n == "content_block_delta"
                )
                self.assertEqual(text, "one two three four")
                msg_delta = [json.loads(d) for n, d in events if n == "message_delta"][0]
                self.assertEqual(msg_delta["usage"]["output_tokens"], 4)

    def test_messages_continuation_thinking_only_omits_empty_text_block(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "msg")
            env.set_llama_server_scenarios(
                [
                    {"responses": [{"reasoning": ["step-a ", "step-b"], "drop_after_chunks": 1, "drop_mode": "exit"}]},
                    {"responses": [{"reasoning": ["step-b"], "chunks": ["ok"]}]},
                ]
            )
            with ServeProcess(env) as srv:
                code, _, body = http_json(
                    srv.base_url,
                    "/v1/messages",
                    body={
                        "model": "msg",
                        "max_tokens": 128,
                        "stream": False,
                        "messages": [{"role": "user", "content": "think"}],
                    },
                )
                self.assertEqual(code, 200)
                self.assertEqual(body["content"][0]["thinking"], "step-a step-b")
                self.assertEqual(body["content"][1]["text"], "ok")
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/messages"]
                self.assertEqual(len(reqs), 2)
                last_msg = reqs[1]["body"]["messages"][-1]
                self.assertEqual(last_msg["role"], "assistant")
                self.assertEqual(last_msg["content"], [{"type": "thinking", "thinking": "step-a ", "signature": ""}])


# ---------------------------------------------------------------------------
# Feature #27 (Area A12): Long-prompt streaming keepalives & check_gone
# ---------------------------------------------------------------------------


class TestFeature27KeepalivesAndDisconnect(unittest.TestCase):
    def test_pre_header_multiple_keepalive_pings_followed_by_completion(self) -> None:
        """Multiple post-header pre-first-token SSE keepalive pings followed by completion."""
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "slow")
            env.set_llama_server_scenarios([{"responses": [{"post_header_delay_s": 31.5, "chunks": ["slow ", "done"]}]}])
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "slow", "stream": True, "messages": [{"role": "user", "content": "long prompt"}]},
                    timeout=45.0,
                )
                self.assertEqual(code, 200)
                pings = [data for ev, data in events if ev == ":"]
                self.assertGreaterEqual(len(pings), 2, f"Expected >=2 keepalive pings, got {events}")
                text = "".join(
                    (json.loads(d)["choices"][0]["delta"].get("content") or "")
                    for ev, d in events
                    if ev is None and d != "[DONE]"
                )
                self.assertEqual(text, "slow done")
                self.assertEqual(events[-1], (None, "[DONE]"))

    def test_post_header_slow_first_token_emits_sse_keepalive_comment(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "slow")
            env.set_llama_server_scenarios([{"responses": [{"post_header_delay_s": 16.5, "chunks": ["after ", "header"]}]}])
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "slow", "stream": True, "messages": [{"role": "user", "content": "wait"}]},
                    timeout=30.0,
                )
                self.assertEqual(code, 200)
                pings = [data for ev, data in events if ev == ":"]
                self.assertGreaterEqual(len(pings), 1, f"Expected post-header keepalive ping, got {events}")
                text = "".join(
                    (json.loads(d)["choices"][0]["delta"].get("content") or "")
                    for ev, d in events
                    if ev is None and d != "[DONE]"
                )
                self.assertEqual(text, "after header")

    def test_ollama_slow_prompt_suppresses_empty_keepalive_chunk(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "slow")
            env.set_llama_server_scenarios([{"responses": [{"first_token_delay_s": 16.5, "chunks": ["ollama ", "ok"]}]}])
            with ServeProcess(env, ollama=True) as srv:
                code, _, items = http_ndjson(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "slow", "stream": True, "messages": [{"role": "user", "content": "long"}]},
                    timeout=30.0,
                )
                self.assertEqual(code, 200)
                empty_chunks = [
                    it for it in items
                    if not it.get("done")
                    and not (it.get("message") or {}).get("content")
                    and not (it.get("message") or {}).get("thinking")
                    and not (it.get("message") or {}).get("tool_calls")
                ]
                self.assertEqual(empty_chunks, [], f"Empty keepalive chunk leaked into Ollama NDJSON: {items}")
                text = "".join((it.get("message") or {}).get("content", "") for it in items)
                self.assertEqual(text, "ollama ok")
                self.assertTrue(items[-1]["done"])

    def test_streaming_client_disconnect_during_slow_prompt_aborts_promptly(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "slow")
            env.set_llama_server_scenarios([{"responses": [{"first_token_delay_s": 22.0, "text": "never"}]}])
            with ServeProcess(env) as srv:
                sock = _open_raw_request(
                    "127.0.0.1",
                    srv.port,
                    "POST",
                    "/v1/chat/completions",
                    {"model": "slow", "stream": True, "messages": [{"role": "user", "content": "abort"}]},
                )
                try:
                    self.assertTrue(_wait_until(lambda: srv.status()["answers_in_progress"] == 1, timeout=4.0))
                finally:
                    sock.close()
                aborted = _wait_until(lambda: srv.status()["answers_in_progress"] == 0, timeout=5.0)
                self.assertTrue(aborted, "Streaming client disconnect was not detected promptly during slow prompt")

    def test_nonstreaming_client_disconnect_during_slow_prompt_aborts_promptly(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "slow")
            env.set_llama_server_scenarios([{"responses": [{"first_token_delay_s": 22.0, "text": "never"}]}])
            with ServeProcess(env) as srv:
                sock = _open_raw_request(
                    "127.0.0.1",
                    srv.port,
                    "POST",
                    "/v1/chat/completions",
                    {"model": "slow", "stream": False, "messages": [{"role": "user", "content": "abort"}]},
                )
                try:
                    self.assertTrue(_wait_until(lambda: srv.status()["answers_in_progress"] == 1, timeout=4.0))
                finally:
                    sock.close()
                aborted = _wait_until(lambda: srv.status()["answers_in_progress"] == 0, timeout=5.0)
                self.assertTrue(aborted, "Non-streaming client disconnect was not detected promptly during slow prompt")


# ---------------------------------------------------------------------------
# Feature #28 (Area A11): Ollama /api/ps wall-clock expires_at & discovery
# ---------------------------------------------------------------------------


class TestFeature28OllamaPsAndDiscovery(unittest.TestCase):
    def test_ollama_ps_idle_via_generate_returns_future_wall_clock_expires_at(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "oll")
            with ServeProcess(env, ["--idle", "5"], ollama=True) as srv:
                before = datetime.datetime.now(datetime.timezone.utc)
                code, _, load_resp = http_json(srv.ollama_url, "/api/generate", body={"model": "oll"})
                self.assertEqual(code, 200)
                self.assertTrue(load_resp["done"])
                self.assertEqual(load_resp["done_reason"], "load")

                ps_code, _, ps_body = http_json(srv.ollama_url, "/api/ps")
                self.assertEqual(ps_code, 200)
                self.assertEqual(len(ps_body["models"]), 1)
                exp_str = ps_body["models"][0]["expires_at"]
                self.assertTrue(exp_str.endswith("Z"))
                exp_dt = datetime.datetime.fromisoformat(exp_str.replace("Z", "+00:00"))
                self.assertGreaterEqual(exp_dt.year, before.year)
                self.assertGreater(exp_dt, before + datetime.timedelta(seconds=240))
                self.assertLess(exp_dt, before + datetime.timedelta(seconds=360))

    def test_ollama_ps_idle_via_chat_returns_future_wall_clock_expires_at(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "oll")
            with ServeProcess(env, ["--idle", "3"], ollama=True) as srv:
                before = datetime.datetime.now(datetime.timezone.utc)
                code, _, load_resp = http_json(srv.ollama_url, "/api/chat", body={"model": "oll", "messages": []})
                self.assertEqual(code, 200)
                self.assertEqual(load_resp["done_reason"], "load")

                ps_code, _, ps_body = http_json(srv.ollama_url, "/api/ps")
                self.assertEqual(ps_code, 200)
                entry = ps_body["models"][0]
                exp_dt = datetime.datetime.fromisoformat(entry["expires_at"].replace("Z", "+00:00"))
                self.assertGreater(exp_dt, before + datetime.timedelta(seconds=120))
                self.assertLess(exp_dt, before + datetime.timedelta(seconds=240))
                self.assertEqual(entry["context_length"], 4096)
                self.assertEqual(entry["size_vram"], 0)

    def test_ollama_ps_no_idle_returns_forever_expires_at(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "oll")
            with ServeProcess(env, ollama=True) as srv:
                code, _, ps_body = http_json(srv.ollama_url, "/api/ps")
                self.assertEqual(code, 200)
                self.assertEqual(len(ps_body["models"]), 1)
                self.assertEqual(ps_body["models"][0]["expires_at"], "2318-01-01T00:00:00Z")

    def test_ollama_tags_and_show_endpoints(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            mmproj = env.write_mmproj("mmproj.gguf")
            _setup_single_model(env, "vision", ctx=8192, extra_toml=f'mmproj = "{mmproj}"\n')
            with ServeProcess(env, ollama=True) as srv:
                tcode, _, tags = http_json(srv.ollama_url, "/api/tags")
                self.assertEqual(tcode, 200)
                self.assertEqual(len(tags["models"]), 1)
                item = tags["models"][0]
                self.assertEqual(item["name"], "vision:latest")
                self.assertEqual(item["model"], "vision:latest")
                self.assertEqual(len(item["digest"]), 64)
                self.assertGreater(item["size"], 0)
                self.assertEqual(item["details"]["format"], "gguf")

                scode, _, show = http_json(srv.ollama_url, "/api/show", body={"model": "vision:latest"})
                self.assertEqual(scode, 200)
                self.assertEqual(show["parameters"], "num_ctx 8192")
                self.assertIn("completion", show["capabilities"])
                self.assertIn("tools", show["capabilities"])
                self.assertIn("vision", show["capabilities"])

    def test_ollama_version_and_root_endpoint(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "oll")
            with ServeProcess(env, ollama=True) as srv:
                rcode, rhdrs, rbody = http_json(srv.ollama_url, "/")
                self.assertEqual(rcode, 200)
                self.assertIn("text/plain", rhdrs.get("content-type", ""))
                self.assertEqual(rbody, "Ollama is running")

                vcode, _, vbody = http_json(srv.ollama_url, "/api/version")
                self.assertEqual(vcode, 200)
                self.assertTrue(isinstance(vbody.get("version"), str) and len(vbody["version"]) > 0)


# ---------------------------------------------------------------------------
# Feature #29a (Areas A9/A12): OpenAI/Serve API fixes & serve CLI validation
# ---------------------------------------------------------------------------


class TestFeature29aServeAndOpenAIFixes(unittest.TestCase):
    def test_chat_max_tokens_null_falls_back_to_max_completion_tokens(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "chat")
            env.set_llama_server_scenarios(
                [
                    {"responses": [{"chunks": ["a ", "b ", "c"], "drop_after_chunks": 2, "drop_mode": "exit"}]},
                    {"responses": [{"chunks": ["c"]}]},
                ]
            )
            with ServeProcess(env) as srv:
                code, _, body = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={
                        "model": "chat",
                        "stream": False,
                        "max_tokens": None,
                        "max_completion_tokens": 16,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                self.assertEqual(code, 200)
                self.assertEqual(body["choices"][0]["message"]["content"], "a b c")
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/chat/completions"]
                self.assertEqual(len(reqs), 2)
                self.assertEqual(reqs[1]["body"].get("max_completion_tokens"), 14)

    def test_chat_positive_int_bool_not_treated_as_one(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "chat")
            env.set_llama_server_scenarios(
                [
                    {"responses": [{"chunks": ["one ", "two"], "drop_after_chunks": 1, "drop_mode": "exit"}]},
                    {"responses": [{"chunks": ["two"]}]},
                ]
            )
            with ServeProcess(env) as srv:
                code, _, body = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={
                        "model": "chat",
                        "stream": False,
                        "max_tokens": True,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                self.assertEqual(code, 200)
                self.assertEqual(body["choices"][0]["message"]["content"], "one two")
                self.assertEqual(len(env.llama_server_calls()), 2)

    def test_chat_assistant_prefill_list_content_preserved_across_continuation(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "chat")
            env.set_llama_server_scenarios(
                [
                    {"responses": [{"chunks": ["mid ", "end"], "drop_after_chunks": 1, "drop_mode": "exit"}]},
                    {"responses": [{"chunks": ["end"]}]},
                ]
            )
            with ServeProcess(env) as srv:
                code, _, body = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={
                        "model": "chat",
                        "stream": False,
                        "messages": [
                            {"role": "user", "content": "finish"},
                            {"role": "assistant", "content": [{"type": "text", "text": "Prefix: "}]},
                        ],
                    },
                )
                self.assertEqual(code, 200)
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/chat/completions"]
                self.assertEqual(len(reqs), 2)
                last_msgs = reqs[1]["body"]["messages"]
                self.assertEqual(len(last_msgs), 2)
                self.assertEqual(last_msgs[-1]["role"], "assistant")
                self.assertEqual(last_msgs[-1]["content"], "Prefix: mid ")

    def test_stream_error_after_slow_load_pings_preserves_http_status_and_type(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "chat")
            env.set_llama_server_scenarios(
                [
                    {
                        "responses": [
                            {
                                "first_token_delay_s": 16.5,
                                "http_status": 400,
                                "error_body": {
                                    "error": {
                                        "message": "context exceeded",
                                        "type": "invalid_request_error",
                                        "code": 400,
                                    }
                                },
                            }
                        ]
                    }
                ]
            )
            with ServeProcess(env) as srv:
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "chat", "stream": True, "messages": [{"role": "user", "content": "too big"}]},
                    timeout=30.0,
                )
                self.assertEqual(code, 400)
                self.assertFalse(any(ev == ":" for ev, _ in events), msg=events)
                self.assertEqual(len(events), 1, msg=events)
                raw_body = events[0][1]
                self.assertFalse(raw_body.lstrip().startswith(":"), msg=raw_body)
                err_payload = json.loads(raw_body)
                self.assertEqual(err_payload["error"]["code"], 400)
                self.assertEqual(err_payload["error"]["type"], "invalid_request_error")
                self.assertIn("context exceeded", err_payload["error"]["message"])

    def test_completions_relay_retries_pre_first_byte_engine_move(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "comp")
            env.set_llama_server_scenarios(
                [
                    {"responses": [{"first_token_delay_s": 2.0, "chunks": ["card-should-not-send"]}]},
                    {"responses": [{"chunks": ["cpu ", "relay ", "ok"]}]},
                ]
            )
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual(srv.status()["where"], "card")

                def trigger_move() -> None:
                    time.sleep(0.4)
                    http_json(srv.base_url, "/lodger/move", body={})

                mover = threading.Thread(target=trigger_move, daemon=True)
                mover.start()
                code, _, events = http_sse(
                    srv.base_url,
                    "/v1/completions",
                    body={"model": "comp", "stream": True, "prompt": "hello"},
                    timeout=20.0,
                )
                mover.join(timeout=5.0)
                self.assertEqual(code, 200, f"Unexpected status {code}: {events}")
                text = "".join(
                    json.loads(d)["choices"][0]["text"]
                    for ev, d in events
                    if ev is None and d != "[DONE]" and "choices" in d
                )
                self.assertEqual(text, "cpu relay ok")
                self.assertEqual(events[-1], (None, "[DONE]"))

    def test_serve_cli_rejects_invalid_default_and_negative_idle(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "chat")
            bad_default = run_cli(env, ["serve", "--port", str(allocate_port()), "--default", "nonexistent"], timeout=8.0)
            self.assertNotEqual(bad_default.returncode, 0)
            self.assertIn("nonexistent", bad_default.stderr + bad_default.stdout)

            try:
                bad_idle = run_cli(env, ["serve", "--port", str(allocate_port()), "--idle", "-1"], timeout=5.0)
            except subprocess.TimeoutExpired:
                self.fail("lodger serve accepted --idle -1 and started serving instead of exiting non-zero")
            self.assertNotEqual(bad_idle.returncode, 0)
            self.assertNotIn("Traceback", bad_idle.stderr + bad_idle.stdout)

    def test_serve_cli_port_in_use_exits_with_friendly_error(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "chat")
            port = allocate_port()
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", port))
                sock.listen(1)
                res = run_cli(env, ["serve", "--port", str(port)], timeout=10.0)
            self.assertNotEqual(res.returncode, 0)
            combined = res.stderr + res.stdout
            self.assertNotIn("Traceback", combined)
            self.assertRegex(combined.lower(), r"(port|address|in use|already|taken)")


# ---------------------------------------------------------------------------
# Feature #29b (Area A11): Ollama API fixes
# ---------------------------------------------------------------------------


class TestFeature29bOllamaFixes(unittest.TestCase):
    def test_ollama_chat_stream_sets_include_usage_stream_options(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "oll")
            env.set_llama_server_scenarios([{"responses": [{"chunks": ["hi"]}]}])
            with ServeProcess(env, ollama=True) as srv:
                code, _, items = http_ndjson(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "oll", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(code, 200)
                self.assertTrue(items[-1]["done"])
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/chat/completions"]
                self.assertEqual(len(reqs), 1)
                self.assertEqual(reqs[0]["body"].get("stream_options"), {"include_usage": True})

    def test_ollama_chat_tool_call_only_stream_reports_nonzero_eval_duration(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "oll")
            env.set_llama_server_scenarios(
                [{"responses": [{"tool_calls": [{"id": "call_only_1", "name": "ping", "arguments": '{"x":1}'}]}]}]
            )
            with ServeProcess(env, ollama=True) as srv:
                code, _, items = http_ndjson(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "oll", "stream": True, "messages": [{"role": "user", "content": "ping"}]},
                )
                self.assertEqual(code, 200)
                final = items[-1]
                self.assertTrue(final["done"])
                self.assertGreater(final["eval_duration"], 0)

    def test_ollama_outgoing_tool_calls_preserve_id_and_index(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "oll")
            env.set_llama_server_scenarios(
                [
                    {
                        "responses": [
                            {"tool_calls": [{"id": "call_stream_42", "name": "search", "arguments": '{"q":"hi"}'}]},
                            {"tool_calls": [{"id": "call_whole_99", "name": "search", "arguments": '{"q":"bye"}'}]},
                        ]
                    }
                ]
            )
            with ServeProcess(env, ollama=True) as srv:
                scode, _, sitems = http_ndjson(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "oll", "stream": True, "messages": [{"role": "user", "content": "s"}]},
                )
                self.assertEqual(scode, 200)
                s_calls = [it["message"]["tool_calls"] for it in sitems if it.get("message", {}).get("tool_calls")][0]
                self.assertEqual(s_calls[0].get("id"), "call_stream_42")
                self.assertEqual(s_calls[0].get("index", s_calls[0]["function"].get("index")), 0)

                wcode, _, wbody = http_json(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "oll", "stream": False, "messages": [{"role": "user", "content": "w"}]},
                )
                self.assertEqual(wcode, 200)
                w_calls = wbody["message"]["tool_calls"]
                self.assertEqual(w_calls[0].get("id"), "call_whole_99")
                self.assertEqual(w_calls[0].get("index", w_calls[0]["function"].get("index")), 0)

    def test_ollama_incoming_tool_results_matched_by_tool_name(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "oll")
            env.set_llama_server_scenarios([{"responses": [{"text": "done"}]}])
            with ServeProcess(env, ollama=True) as srv:
                code, _, _ = http_json(
                    srv.ollama_url,
                    "/api/chat",
                    body={
                        "model": "oll",
                        "stream": False,
                        "messages": [
                            {"role": "user", "content": "weather and time"},
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"function": {"name": "weather", "arguments": {"city": "NYC"}}},
                                    {"function": {"name": "time", "arguments": {}}},
                                ],
                            },
                            {"role": "tool", "content": "12:00", "tool_name": "time"},
                            {"role": "tool", "content": "sunny", "tool_name": "weather"},
                        ],
                    },
                )
                self.assertEqual(code, 200)
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/chat/completions"]
                msgs = reqs[0]["body"]["messages"]
                asst_calls = {c["function"]["name"]: c["id"] for c in msgs[1]["tool_calls"]}
                self.assertEqual(msgs[2]["name"], "time")
                self.assertEqual(msgs[2]["tool_call_id"], asst_calls["time"])
                self.assertEqual(msgs[3]["name"], "weather")
                self.assertEqual(msgs[3]["tool_call_id"], asst_calls["weather"])

    def test_ollama_streaming_tool_name_and_index_handled_cleanly(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "oll")
            env.set_llama_server_scenarios(
                [
                    {
                        "responses": [
                            {
                                "tool_calls": [
                                    {"id": "call_0", "name": "alpha", "arguments": '{"a":1}'},
                                    {"id": "call_1", "name": "beta", "arguments": '{"b":2}'},
                                ]
                            }
                        ]
                    }
                ]
            )
            with ServeProcess(env, ollama=True) as srv:
                code, _, items = http_ndjson(
                    srv.ollama_url,
                    "/api/chat",
                    body={"model": "oll", "stream": True, "messages": [{"role": "user", "content": "two tools"}]},
                )
                self.assertEqual(code, 200)
                calls = [it["message"]["tool_calls"] for it in items if it.get("message", {}).get("tool_calls")][0]
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[0]["function"]["name"], "alpha")
                self.assertEqual(calls[0]["function"]["arguments"], {"a": 1})
                self.assertEqual(calls[1]["function"]["name"], "beta")
                self.assertEqual(calls[1]["function"]["arguments"], {"b": 2})

    def test_ollama_image_mime_sniffing_jpeg_gif_webp_png(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "oll")
            env.set_llama_server_scenarios([{"responses": [{"text": "saw images"}]}])
            with ServeProcess(env, ollama=True) as srv:
                code, _, _ = http_json(
                    srv.ollama_url,
                    "/api/chat",
                    body={
                        "model": "oll",
                        "stream": False,
                        "messages": [
                            {
                                "role": "user",
                                "content": "describe",
                                "images": [
                                    "/9j/4AAQSkZJRg==",
                                    "R0lGODlhAQABAAAAACw=",
                                    "UklGRh4AAABXRUJQVlA4",
                                    "iVBORw0KGgo=",
                                ],
                            }
                        ],
                    },
                )
                self.assertEqual(code, 200)
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/chat/completions"]
                urls = [part["image_url"]["url"] for part in reqs[0]["body"]["messages"][0]["content"][1:]]
                self.assertTrue(urls[0].startswith("data:image/jpeg;base64,"))
                self.assertTrue(urls[1].startswith("data:image/gif;base64,"))
                self.assertTrue(urls[2].startswith("data:image/webp;base64,"))
                self.assertTrue(urls[3].startswith("data:image/png;base64,"))

    def test_ollama_think_false_forwards_reasoning_budget_zero_and_enable_thinking(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "oll")
            env.set_llama_server_scenarios([{"responses": [{"chunks": ["direct"]}]}])
            with ServeProcess(env, ollama=True) as srv:
                code, _, items = http_ndjson(
                    srv.ollama_url,
                    "/api/chat",
                    body={
                        "model": "oll",
                        "stream": True,
                        "think": False,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                self.assertEqual(code, 200)
                self.assertTrue(items[-1]["done"])
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/chat/completions"]
                body = reqs[0]["body"]
                self.assertEqual(body.get("chat_template_kwargs"), {"enable_thinking": False})
                self.assertEqual(body.get("reasoning_budget"), 0)

    def test_ollama_embed_forwards_dimensions_and_truncate(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "emb")
            env.set_llama_server_scenarios([{"responses": [{"embeddings": [0.1, 0.2, 0.3, 0.4]}]}])
            with ServeProcess(env, ollama=True) as srv:
                code, _, body = http_json(
                    srv.ollama_url,
                    "/api/embed",
                    body={"model": "emb", "input": ["a", "b"], "dimensions": 2, "truncate": False},
                )
                self.assertEqual(code, 200)
                self.assertEqual(body["embeddings"], [[0.1, 0.2], [0.1, 0.2]])
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/embeddings"]
                self.assertEqual(reqs[0]["body"].get("dimensions"), 2)
                self.assertIs(reqs[0]["body"].get("truncate"), False)

    def test_ollama_generate_raw_true_preserves_images(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "oll")
            env.set_llama_server_scenarios([{"responses": [{"text": "raw ok"}]}])
            with ServeProcess(env, ollama=True) as srv:
                code, _, body = http_json(
                    srv.ollama_url,
                    "/api/generate",
                    body={"model": "oll", "prompt": "Describe", "raw": True, "images": ["iVBORw0KGgo="], "stream": False},
                )
                self.assertEqual(code, 200)
                self.assertEqual(body["response"], "raw ok")
                reqs = [r for r in env.llama_server_requests() if r["path"] == "/v1/completions"]
                self.assertEqual(len(reqs), 1)
                self.assertEqual(reqs[0]["body"].get("images"), ["iVBORw0KGgo="])


# ---------------------------------------------------------------------------
# Feature #30 (Area A12): Reload & model-switch races, GROW_WAIT, Engine.finish
# ---------------------------------------------------------------------------


class TestFeature30ReloadSwitchAndFinish(unittest.TestCase):
    def test_reload_valid_and_invalid_models_toml_preserves_running_engine(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            g1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            g2 = env.write_gguf("m2.gguf", name="m2", layers=4)
            env.write_models(f'[models.m1]\nfile = "{g1}"\nctx = 4096\n')
            env.set_llama_server_scenarios([{"responses": [{"text": "still-serving"}]}])
            with ServeProcess(env) as srv:
                env.write_models(f'[models.m1]\nfile = "{g1}"\nctx = 4096\n[models.m2]\nfile = "{g2}"\nctx = 4096\n')
                code_ok, _, rel_ok = http_json(srv.base_url, "/lodger/reload", body={})
                self.assertEqual(code_ok, 200)
                self.assertTrue(rel_ok["reloaded"])
                self.assertEqual(rel_ok["models"], ["m1", "m2"])

                env.write_models("[[invalid-toml\n")
                code_bad, _, rel_bad = http_json(srv.base_url, "/lodger/reload", body={})
                self.assertEqual(code_bad, 422)
                self.assertFalse(rel_bad["reloaded"])
                self.assertTrue(rel_bad["error"])
                self.assertTrue(srv.status()["ready"])

                c_code, _, c_resp = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m1", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(c_code, 200)
                self.assertEqual(c_resp["choices"][0]["message"]["content"], "still-serving")

    def test_reload_during_active_request_does_not_strand_removed_or_changed_model(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            g1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            g2 = env.write_gguf("m2.gguf", name="m2", layers=4)
            env.write_models(f'[models.m1]\nfile = "{g1}"\nctx = 4096\n[models.m2]\nfile = "{g2}"\nctx = 4096\n')
            env.set_llama_server_scenarios(
                [
                    {"responses": [{"first_token_delay_s": 2.0, "chunks": ["in-", "flight"]}]},
                    {"responses": [{"text": "m2-ok"}]},
                ]
            )
            with ServeProcess(env) as srv:
                res_box: dict[str, Any] = {}

                def run_in_flight() -> None:
                    res_box["resp"] = http_json(
                        srv.base_url,
                        "/v1/chat/completions",
                        body={"model": "m1", "stream": False, "messages": [{"role": "user", "content": "go"}]},
                        timeout=15.0,
                    )

                t = threading.Thread(target=run_in_flight, daemon=True)
                t.start()
                self.assertTrue(_wait_until(lambda: srv.status()["answers_in_progress"] == 1, timeout=4.0))
                env.write_models(f'[models.m2]\nfile = "{g2}"\nctx = 4096\n')
                rcode, _, rbody = http_json(srv.base_url, "/lodger/reload", body={})
                self.assertEqual(rcode, 200)
                self.assertEqual(rbody["models"], ["m2"])
                t.join(timeout=10.0)
                c_code, _, c_body = res_box["resp"]
                self.assertEqual(c_code, 200)
                self.assertEqual(c_body["choices"][0]["message"]["content"], "in-flight")

                # Removed model must not strand; switching to m2 works cleanly
                m2_code, _, m2_body = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "m2", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                    timeout=15.0,
                )
                self.assertEqual(m2_code, 200)
                self.assertEqual(m2_body["choices"][0]["message"]["content"], "m2-ok")

    def test_two_model_concurrent_fifo_queue_order(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            g1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            g2 = env.write_gguf("m2.gguf", name="m2", layers=4)
            env.write_models(f'[models.m1]\nfile = "{g1}"\nctx = 4096\n[models.m2]\nfile = "{g2}"\nctx = 4096\n')
            env.set_llama_server_scenarios(
                [
                    {"responses": [{"first_token_delay_s": 1.5, "text": "resp-A-m1"}]},
                    {"responses": [{"text": "resp-B-m2"}]},
                    {"responses": [{"text": "resp-C-m1"}]},
                ]
            )
            with ServeProcess(env) as srv:
                results: dict[str, tuple[int, Any]] = {}

                def call(key: str, model: str) -> None:
                    code, _, body = http_json(
                        srv.base_url,
                        "/v1/chat/completions",
                        body={"model": model, "stream": False, "messages": [{"role": "user", "content": key}]},
                        timeout=20.0,
                    )
                    results[key] = (code, body)

                t_a = threading.Thread(target=call, args=("A", "m1"), daemon=True)
                t_b = threading.Thread(target=call, args=("B", "m2"), daemon=True)
                t_c = threading.Thread(target=call, args=("C", "m1"), daemon=True)
                t_a.start()
                self.assertTrue(_wait_until(lambda: srv.status()["answers_in_progress"] == 1, timeout=4.0))
                t_b.start()
                self.assertTrue(_wait_until(lambda: srv.status()["switching_to"] == "m2", timeout=4.0))
                t_c.start()
                for t in (t_a, t_b, t_c):
                    t.join(timeout=20.0)
                self.assertEqual(results["A"][0], 200)
                self.assertEqual(results["B"][0], 200)
                self.assertEqual(results["C"][0], 200)
                self.assertEqual(results["A"][1]["choices"][0]["message"]["content"], "resp-A-m1")
                self.assertEqual(results["B"][1]["choices"][0]["message"]["content"], "resp-B-m2")
                self.assertEqual(results["C"][1]["choices"][0]["message"]["content"], "resp-C-m1")
                aliases = [c["parsed"].get("-a") for c in env.llama_server_calls()]
                self.assertEqual(aliases, ["m1", "m2", "m1"])

    def test_switch_ticket_cleared_when_switcher_disconnects(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            g1 = env.write_gguf("m1.gguf", name="m1", layers=4)
            g2 = env.write_gguf("m2.gguf", name="m2", layers=4)
            env.write_models(f'[models.m1]\nfile = "{g1}"\nctx = 4096\n[models.m2]\nfile = "{g2}"\nctx = 4096\n')
            env.set_llama_server_scenarios(
                [
                    {"responses": [{"first_token_delay_s": 2.0, "text": "a1"}, {"text": "a2"}]},
                    {"responses": [{"text": "should-not-switch"}]},
                ]
            )
            with ServeProcess(env) as srv:
                res_box: dict[str, Any] = {}

                def run_a() -> None:
                    res_box["a"] = http_json(
                        srv.base_url,
                        "/v1/chat/completions",
                        body={"model": "m1", "stream": False, "messages": [{"role": "user", "content": "a"}]},
                        timeout=15.0,
                    )

                t_a = threading.Thread(target=run_a, daemon=True)
                t_a.start()
                self.assertTrue(_wait_until(lambda: srv.status()["answers_in_progress"] == 1, timeout=4.0))

                sock_b = _open_raw_request(
                    "127.0.0.1",
                    srv.port,
                    "POST",
                    "/v1/chat/completions",
                    {"model": "m2", "stream": False, "messages": [{"role": "user", "content": "b"}]},
                )
                try:
                    self.assertTrue(_wait_until(lambda: srv.status()["switching_to"] == "m2", timeout=4.0))
                finally:
                    sock_b.close()

                t_a.join(timeout=10.0)
                self.assertTrue(_wait_until(lambda: srv.status()["switching_to"] is None, timeout=5.0))
                time.sleep(1.5)
                self.assertEqual(srv.status()["model"], "m1")
                self.assertEqual(len(env.llama_server_calls()), 1)

    def test_post_lodger_move_moves_off_card_and_serves_on_processor(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "chat")
            env.set_llama_server_scenarios([{"responses": []}, {"responses": [{"text": "on-processor"}]}])
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual(srv.status()["where"], "card")
                mcode, _, mbody = http_json(srv.base_url, "/lodger/move", body={})
                self.assertEqual(mcode, 200)
                self.assertTrue(mbody["moving"])
                self.assertEqual(mbody["where"], "card")
                moved = _wait_until(
                    lambda: srv.status()["ready"] and srv.status()["where"] == "processor",
                    timeout=15.0,
                )
                self.assertTrue(moved)
                ccode, _, cbody = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "chat", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                )
                self.assertEqual(ccode, 200)
                self.assertEqual(cbody["choices"][0]["message"]["content"], "on-processor")

    def test_engine_finish_records_calibration_after_ten_seconds_and_clean_shutdown(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "cal")
            env.set_llama_server_scenarios(
                [
                    {
                        "fdinfo": {
                            "dri_node": "/dev/dri/renderD128",
                            "kv": {
                                "drm-driver": "amdgpu",
                                "drm-pdev": "0000:03:00.0",
                                "drm-client-id": "1",
                                "drm-memory-vram": "512 MiB",
                                "drm-memory-gtt": "64 MiB",
                            },
                        }
                    }
                ]
            )
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual(srv.status()["where"], "card")
                time.sleep(11.0)
                srv.sigterm()
                assert srv.proc is not None
                srv.proc.wait(timeout=10.0)
            rows = env.read_calibration()
            serve_rows = [r for r in rows if r.get("via") == "serve"]
            self.assertEqual(len(serve_rows), 1)
            self.assertEqual(serve_rows[0]["model"], "cal")
            self.assertGreater(serve_rows[0]["ngl"], 0)
            self.assertEqual(serve_rows[0]["gpu_real"], 512 * 1024 * 1024)


# ---------------------------------------------------------------------------
# Feature #31 (Areas A12/A14): Engine.watched, card_settled, APU model_gtt, battery parity
# ---------------------------------------------------------------------------


class TestFeature31ServeSafetyAndHardwareParity(unittest.TestCase):
    def test_apu_serve_records_model_vram_plus_model_gtt_calibration(self) -> None:
        with IsolatedEnv(profile="laptop-apu", backends=("vulkan",)) as env:
            _setup_single_model(env, "apu")
            env.set_llama_server_scenarios(
                [
                    {
                        "fdinfo": {
                            "dri_node": "/dev/dri/renderD128",
                            "kv": {
                                "drm-driver": "amdgpu",
                                "drm-pdev": "0000:c4:00.0",
                                "drm-client-id": "1",
                                "drm-memory-vram": "300 MiB",
                                "drm-memory-gtt": "700 MiB",
                            },
                        }
                    }
                ]
            )
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual(srv.status()["where"], "card")
                time.sleep(11.0)
                srv.sigterm()
                assert srv.proc is not None
                srv.proc.wait(timeout=10.0)
            serve_rows = [r for r in env.read_calibration() if r.get("via") == "serve"]
            self.assertEqual(len(serve_rows), 1)
            self.assertEqual(serve_rows[0]["gpu_real"], (300 + 700) * 1024 * 1024)

    def test_apu_gpu_on_battery_parity_and_nvidia_battery_block(self) -> None:
        # 1. APU on battery: serve matches plan parity (both allow card or both block card consistently)
        with IsolatedEnv(profile="laptop-apu", backends=("vulkan",)) as env:
            _setup_single_model(env, "apu")
            env.set_power_source(0, "Discharging")
            env.write_config({"gpu_on_battery": False})
            plan_res = run_cli(env, ["plan", "apu", "--allow-gpu"])
            self.assertEqual(plan_res.returncode, 0, msg=plan_res.stderr)
            plan_on_card = "graphics card:" in plan_res.stdout
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                serve_on_card = srv.status()["where"] == "card"
                self.assertEqual(serve_on_card, plan_on_card)

        # 2. Discrete NVIDIA laptop on battery: gpu_on_battery=False -> processor; gpu_on_battery=True -> card
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            _setup_single_model(env, "nv")
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(0, "Discharging")
            env.write_config({"gpu_on_battery": False})
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual(srv.status()["where"], "processor")
            env.write_config({"gpu_on_battery": True})
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                self.assertEqual(srv.status()["where"], "card")

    def test_card_settled_settles_on_laptop_nvidia(self) -> None:
        with IsolatedEnv(profile="laptop-nvidia", backends=("cuda",)) as env:
            _setup_single_model(env, "nv")
            env.set_power_state("0000:01:00.0", "active")
            env.set_power_source(1, "Charging")
            env.set_llama_server_scenarios([{"responses": [{"text": "nv-settled"}]}])
            with ServeProcess(env, ["--allow-gpu", "--idle", "5"]) as srv:
                self.assertEqual(srv.status()["where"], "asleep")
                # Let monitor tick > SETTLE_SECONDS (4.5s) while asleep so card_settled() has full quiet history
                time.sleep(6.0)
                t0 = time.monotonic()
                code, _, body = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "nv", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                    timeout=15.0,
                )
                elapsed = time.monotonic() - t0
                self.assertEqual(code, 200)
                self.assertEqual(body["choices"][0]["message"]["content"], "nv-settled")
                self.assertEqual(srv.status()["where"], "card")
                # When card_settled() works on NVIDIA, launch skips the 4.5s settle() sleep
                self.assertLess(elapsed, 3.0, f"Expected card_settled() to skip 4.5s settle wait; took {elapsed:.2f}s")

    def test_card_settled_settles_on_laptop_apu(self) -> None:
        with IsolatedEnv(profile="laptop-apu", backends=("vulkan",)) as env:
            _setup_single_model(env, "apu")
            env.set_llama_server_scenarios([{"responses": [{"text": "apu-settled"}]}])
            with ServeProcess(env, ["--allow-gpu", "--idle", "5"]) as srv:
                self.assertEqual(srv.status()["where"], "asleep")
                time.sleep(6.0)
                t0 = time.monotonic()
                code, _, body = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "apu", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
                    timeout=15.0,
                )
                elapsed = time.monotonic() - t0
                self.assertEqual(code, 200)
                self.assertEqual(body["choices"][0]["message"]["content"], "apu-settled")
                self.assertEqual(srv.status()["where"], "card")
                self.assertLess(elapsed, 3.0, f"Expected card_settled() to skip 4.5s settle wait; took {elapsed:.2f}s")

    def test_engine_watched_consistency_during_active_serving(self) -> None:
        with IsolatedEnv(profile="desktop-amd") as env:
            _setup_single_model(env, "chat")
            env.set_llama_server_scenarios([{"responses": [{"chunks": ["w1 ", "w2"]}]}])
            with ServeProcess(env, ["--allow-gpu"]) as srv:
                st = srv.status()
                self.assertTrue(st["ready"])
                self.assertEqual(st["where"], "card")
                self.assertTrue(st["engine"]["answering"])
                self.assertIsNone(st["engine"]["stopping"])
                code, _, body = http_json(
                    srv.base_url,
                    "/v1/chat/completions",
                    body={"model": "chat", "stream": False, "messages": [{"role": "user", "content": "ping"}]},
                )
                self.assertEqual(code, 200)
                self.assertEqual(body["choices"][0]["message"]["content"], "w1 w2")
                events_text = " ".join(msg for _, msg in srv.status()["events"])
                self.assertNotIn("watchdog stopped working", events_text)


if __name__ == "__main__":
    unittest.main()
