"""Answers that continue after a move, in each API's shape (lodger/answers.py through serve.py's handler): OpenAI chat
(streamed and whole), Anthropic Messages and OpenAI Responses; token counts over the whole answer; errors in each
API's own shape. The engines are fakes that stream what llama-server would."""
import json
import unittest

from lodger import answers
from tests.test_serve_front import ASK, Engine, FrontCase


def chunk(text=None, think=None, finish=None, tool=None, cid="chatcmpl-1", role=False, **extra):
    delta = {"role": "assistant"} if role else {}
    if text is not None:
        delta["content"] = text
    if think is not None:
        delta["reasoning_content"] = think
    if tool is not None:
        delta["tool_calls"] = [tool]
    return {"id": cid, "object": "chat.completion.chunk", "created": 7, "model": "m", "system_fingerprint": "b1",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}


def ev(name, d):
    return f"event: {name}\ndata: {json.dumps(d)}\n\n"


def sse(data):
    """(event name or None, data object) for each event of a streamed reply."""
    out = []
    for block in data.decode().split("\n\n"):
        name, lines = None, []
        for line in block.split("\n"):
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                lines.append(line[6:])
        if lines and lines != ["[DONE]"]:
            out.append((name, json.loads("\n".join(lines))))
    return out


USAGE = {"completion_tokens": 1, "prompt_tokens": 12, "total_tokens": 13, "prompt_tokens_details": {"cached_tokens": 0}}
TIMINGS = {"prompt_n": 12, "prompt_ms": 10.0, "predicted_n": 1, "predicted_ms": 5.0}


class ChatTest(FrontCase):
    def test_whole_answer_continues_after_a_move(self):
        a = Engine(events=[chunk(role=True, cid="first"), chunk("one ", cid="first"), chunk("two ", cid="first")], cut=True)
        b = Engine(events=[chunk(role=True, cid="second"), chunk("three", cid="second"), chunk(finish="stop", cid="second"),
                           {"id": "second", "object": "chat.completion.chunk", "created": 9, "model": "m", "choices": [],
                            "usage": USAGE, "timings": TIMINGS}])
        status, _, data = self.front(a, b).post("/v1/chat/completions", dict(ASK, max_tokens=10))
        self.assertEqual(status, 200)
        out = json.loads(data)
        self.assertEqual(out["object"], "chat.completion")
        self.assertEqual(out["id"], "first")
        self.assertEqual(out["choices"][0]["message"], {"role": "assistant", "content": "one two three"})
        self.assertEqual(out["choices"][0]["finish_reason"], "stop")
        self.assertEqual(out["usage"]["completion_tokens"], 3)              # the whole answer, not only the end
        self.assertEqual(out["usage"]["prompt_tokens"], 10)
        self.assertEqual(out["usage"]["total_tokens"], 13)
        self.assertEqual(out["timings"]["predicted_n"], 3)
        self.assertTrue(a.calls[0][1]["stream"])                            # streamed inside lodger
        self.assertEqual(a.calls[0][1]["stream_options"], {"include_usage": True})
        self.assertEqual(b.calls[0][1]["messages"][-1], {"role": "assistant", "content": "one two "})
        self.assertEqual(b.calls[0][1]["max_tokens"], 8)

    def test_whole_tool_call_cut_starts_over(self):
        call = {"index": 0, "id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"a\""}}
        a = Engine(events=[chunk(tool=call)], cut=True)
        b = Engine(events=[chunk(tool=call), chunk(tool={"index": 0, "function": {"arguments": ": 1}"}}),
                           chunk(finish="tool_calls")])
        status, _, data = self.front(a, b).post("/v1/chat/completions", ASK)
        self.assertEqual(status, 200)
        msg = json.loads(data)["choices"][0]["message"]
        self.assertEqual(msg["tool_calls"], [{"type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"},
                                              "id": "c1"}])
        self.assertEqual(b.calls[0][1]["messages"], ASK["messages"])        # asked again from the start

    def test_stream_usage_counts_the_whole_answer(self):
        a = Engine(events=[chunk("a"), chunk("b")], cut=True)
        b = Engine(events=[chunk("c"), chunk(finish="stop"),
                           {"id": "x", "object": "chat.completion.chunk", "created": 9, "model": "m", "choices": [],
                            "usage": USAGE, "timings": TIMINGS}])
        status, _, data = self.front(a, b).post("/v1/chat/completions",
                                                dict(ASK, stream=True, stream_options={"include_usage": True}))
        last = sse(data)[-1][1]
        self.assertEqual(last["usage"]["completion_tokens"], 3)
        self.assertEqual(last["timings"]["predicted_n"], 3)
        self.assertEqual(last["id"], "chatcmpl-1")

    def test_engine_error_before_the_answer_keeps_its_status(self):
        err = {"error": {"code": 400, "message": "the request exceeds the available context size",
                         "type": "exceed_context_size_error"}}
        for stream in (False, True):
            status, headers, data = self.front(Engine(whole=err, status=400)).post(
                "/v1/chat/completions", dict(ASK, stream=stream))
            self.assertEqual(status, 400, stream)
            self.assertEqual(json.loads(data), err)

    def test_several_answers(self):
        whole = {"choices": [{"index": 0}, {"index": 1}]}
        e = Engine(whole=whole)
        status, _, data = self.front(e).post("/v1/chat/completions", dict(ASK, n=2))
        self.assertEqual(json.loads(data), whole)                           # passed on as it is
        self.assertNotIn("stream", e.calls[0][1])
        a = Engine(events=[chunk("x")], cut=True)
        status, _, data = self.front(a, Engine(events=[chunk("y")])).post("/v1/chat/completions",
                                                                         dict(ASK, n=2, stream=True))
        self.assertIn("several answers", sse(data)[-1][1]["error"]["message"])

    def test_logprobs_answer_passed_on_whole(self):
        e = Engine(whole={"choices": [{"logprobs": {"content": []}}]})
        status, _, data = self.front(e).post("/v1/chat/completions", dict(ASK, logprobs=True))
        self.assertIn("logprobs", json.loads(data)["choices"][0])

    def test_unavailable_model(self):
        status, _, data = self.front().post("/v1/chat/completions", dict(ASK, stream=True))
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(data)["error"]["type"], "unavailable_error")

    def test_positive_int_rejects_bool_and_limit_keys_skip_null(self):
        self.assertIsNone(answers.positive_int(True))
        self.assertIsNone(answers.positive_int(False))
        self.assertIsNone(answers.positive_int(float("inf")))
        self.assertIsNone(answers.positive_int(float("-inf")))
        self.assertIsNone(answers.positive_int(float("nan")))
        self.assertEqual(answers.positive_int(7), 7)
        self.assertFalse(answers.Chat.wanted_plain(dict(ASK, n=True)))
        a = Engine(events=[chunk("one "), chunk("two ")], cut=True)
        b = Engine(events=[chunk("three"), chunk(finish="stop")])
        status, _, data = self.front(a, b).post(
            "/v1/chat/completions", dict(ASK, max_tokens=None, max_completion_tokens=4))
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], "one two three")
        resent = b.calls[0][1]
        self.assertIsNone(resent["max_tokens"])
        self.assertEqual(resent["max_completion_tokens"], 2)

        c = Engine(events=[chunk("a"), chunk("b")], cut=True)
        d = Engine(events=[chunk("unused")])
        status, _, data = self.front(c, d).post(
            "/v1/chat/completions", dict(ASK, max_tokens=False, max_completion_tokens=2))
        self.assertEqual(status, 200)
        self.assertEqual(d.calls, [])
        self.assertEqual(json.loads(data)["choices"][0]["finish_reason"], "length")

    def test_list_content_prefill_continues_without_duplicate_assistant(self):
        a = Engine(events=[chunk("lo")], cut=True)
        b = Engine(events=[chunk(" world"), chunk(finish="stop")])
        body = {"model": "m", "stream": True, "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": [{"type": "text", "text": "Hel"}]}]}
        status, _, data = self.front(a, b).post("/v1/chat/completions", body)
        self.assertEqual(status, 200)
        text = "".join((d["choices"][0]["delta"].get("content") or "")
                       for _, d in sse(data) if d.get("choices"))
        self.assertEqual(text, "lo world")
        msgs = b.calls[0][1]["messages"]
        self.assertEqual(len(msgs), 2)
        self.assertEqual(msgs[-1], {"role": "assistant", "content": "Hello"})

    def test_stream_error_preserves_status_and_kind(self):
        ans = answers.Chat(ASK, True)
        err_default = json.loads(ans.stream_error("busy")[0][6:])["error"]
        self.assertEqual((err_default["code"], err_default["type"]), (503, "unavailable_error"))
        err_custom = json.loads(ans.stream_error("too big", status=400, kind="exceed_context_size_error")[0][6:])["error"]
        self.assertEqual(err_custom, {"message": "too big", "type": "exceed_context_size_error", "code": 400})
        self.assertEqual(answers.error_type(b'{"error": {"type": "exceed_context_size_error", "message": "x"}}'),
                         "exceed_context_size_error")

    def test_error_event_detects_all_api_shapes_and_ignores_normal_chunks(self):
        ev_cls = answers.Event
        self.assertEqual(
            answers.error_event(ev_cls(None, '{"error":{"code":500,"message":"server is shutting down","type":"server_error"}}')),
            "server is shutting down",
        )
        self.assertEqual(
            answers.error_event(ev_cls("error", '{"type":"error","error":{"type":"overloaded_error","message":"server is shutting down"}}')),
            "server is shutting down",
        )
        self.assertEqual(
            answers.error_event(ev_cls(
                "response.failed",
                '{"type":"response.failed","response":{"status":"failed",'
                '"error":{"code":"server_error","message":"server is shutting down"}}}',
            )),
            "server is shutting down",
        )
        self.assertEqual(answers.error_event(ev_cls("error", "server is shutting down")), "server is shutting down")
        self.assertIsNone(answers.error_event(ev_cls(":", ": ping")))
        self.assertIsNone(answers.error_event(ev_cls(None, "[DONE]")))
        self.assertIsNone(answers.error_event(ev_cls(None, '{"choices":[{"delta":{"content":"an error or response.failed"}}]}')))
        self.assertIsNone(answers.error_event(ev_cls("response.completed", '{"type":"response.completed","response":{"status":"completed","error":null}}')))

    def test_mid_tool_call_move_recovers_seamlessly(self):
        cut_call = {"index": 0, "id": "c_cut", "type": "function",
                    "function": {"name": "write_file", "arguments": '{"path": "/tmp/'}}
        ok_call1 = {"index": 0, "id": "c_ok", "type": "function",
                    "function": {"name": "write_file", "arguments": '{"path": '}}
        ok_call2 = {"index": 0, "function": {"arguments": '"/tmp/a.py"}'}}
        a = Engine(events=[chunk(role=True, cid="first"), chunk(think="need write", cid="first"),
                           chunk("Writing.", cid="first"), chunk(tool=cut_call, cid="first")], cut=True)
        b = Engine(events=[chunk(role=True, cid="second"), chunk(tool=ok_call1, cid="second"),
                           chunk(tool=ok_call2, cid="second"), chunk(finish="tool_calls", cid="second"),
                           {"id": "second", "object": "chat.completion.chunk", "created": 9, "model": "m",
                            "choices": [], "usage": USAGE, "timings": TIMINGS}])
        status, _, data = self.front(a, b).post("/v1/chat/completions", dict(ASK, stream=True))
        self.assertEqual(status, 200)
        events = [d for _, d in sse(data)]
        self.assertTrue(all("error" not in d for d in events))
        tool_deltas = [tc for d in events for ch in d.get("choices") or []
                       for tc in (ch.get("delta") or {}).get("tool_calls") or []]
        self.assertEqual([tc.get("id") for tc in tool_deltas if tc.get("id")], ["c_ok"])
        self.assertEqual("".join((tc.get("function") or {}).get("arguments", "") for tc in tool_deltas),
                         '{"path": "/tmp/a.py"}')
        self.assertEqual([d["id"] for d in events], ["first"] * len(events))
        self.assertEqual(b.calls[0][1]["messages"][-1], {
            "role": "assistant", "content": "Writing.", "reasoning_content": "need write",
        })

    def test_mid_tool_call_move_before_any_content_recovers_cleanly(self):
        cut_call = {"index": 0, "id": "c_cut", "type": "function",
                    "function": {"name": "ls", "arguments": '{"dir":'}}
        ok_call = {"index": 0, "id": "c_ok", "type": "function",
                   "function": {"name": "ls", "arguments": '{"dir": "."}'}}
        a = Engine(events=[chunk(tool=cut_call, cid="first")], cut=True)
        b = Engine(events=[chunk(role=True, cid="second"), chunk(tool=ok_call, cid="second"),
                           chunk(finish="tool_calls", cid="second")])
        status, _, data = self.front(a, b).post("/v1/chat/completions", dict(ASK, stream=True))
        self.assertEqual(status, 200)
        events = [d for _, d in sse(data)]
        self.assertTrue(all("error" not in d for d in events))
        self.assertEqual(events[0]["choices"][0]["delta"].get("role"), "assistant")
        tool_deltas = [tc for d in events for ch in d.get("choices") or []
                       for tc in (ch.get("delta") or {}).get("tool_calls") or []]
        self.assertEqual(len(tool_deltas), 1)
        self.assertEqual(tool_deltas[0]["id"], "c_ok")
        self.assertEqual(b.calls[0][1]["messages"], ASK["messages"])

    def test_chat_continue_from_during_thinking_sends_null_content(self):
        a = Engine(events=[chunk(role=True, cid="first"), chunk(think="step 1 ", cid="first")], cut=True)
        b = Engine(events=[chunk(think="step 2", cid="second"), chunk("answer", cid="second"),
                           chunk(finish="stop", cid="second")])
        status, _, data = self.front(a, b).post("/v1/chat/completions", dict(ASK, stream=True))
        self.assertEqual(status, 200)
        resent_last = b.calls[0][1]["messages"][-1]
        self.assertEqual(resent_last, {"role": "assistant", "content": None, "reasoning_content": "step 1 "})
        self.assertIn("content", resent_last)
        self.assertIsNone(resent_last["content"])

    def test_structured_move_during_thinking_succeeds_vs_after_content_fails(self):
        ask_stream = dict(ASK, stream=True, response_format={"type": "json_object"})
        # Streaming cut during <think> (reasoning_pieces > 0, content_pieces == 0) continues seamlessly
        a = Engine(events=[chunk(think="plan ", cid="first")], cut=True)
        b = Engine(events=[chunk(think="done", cid="second"), chunk('{"ok":true}', cid="second"),
                           chunk(finish="stop", cid="second")])
        status, _, data = self.front(a, b).post("/v1/chat/completions", ask_stream)
        self.assertEqual(status, 200)
        events = [d for _, d in sse(data)]
        self.assertTrue(all("error" not in d for d in events))
        text = "".join((ch["delta"].get("content") or "") for d in events for ch in d.get("choices") or [])
        self.assertEqual(json.loads(text), {"ok": True})
        self.assertEqual(b.calls[0][1]["messages"][-1], {"role": "assistant", "content": None, "reasoning_content": "plan "})

        # Streaming cut after first JSON content byte fails cleanly
        c = Engine(events=[chunk(think="plan", cid="first"), chunk('{"ok":', cid="first")], cut=True)
        d_eng = Engine(events=[chunk("true}", cid="second"), chunk(finish="stop", cid="second")])
        status, _, data = self.front(c, d_eng).post("/v1/chat/completions", ask_stream)
        self.assertIn("structured", sse(data)[-1][1]["error"]["message"])
        self.assertEqual(d_eng.calls, [])

        # Non-streaming structured cut during thinking preserves reasoning without full reset
        ask_whole = dict(ASK, response_format={"type": "json_object"})
        e1 = Engine(events=[chunk(think="plan ", cid="first")], cut=True)
        e2 = Engine(events=[chunk('{"ok":true}', cid="second"), chunk(finish="stop", cid="second")])
        status, _, data = self.front(e1, e2).post("/v1/chat/completions", ask_whole)
        self.assertEqual(status, 200)
        msg = json.loads(data)["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "plan ")
        self.assertEqual(json.loads(msg["content"]), {"ok": True})
        self.assertEqual(e2.calls[0][1]["messages"][-1], {"role": "assistant", "content": None, "reasoning_content": "plan "})

        # Non-streaming structured cut after partial JSON resets and retries cleanly from scratch
        f1 = Engine(events=[chunk(think="plan", cid="first"), chunk('{"ok":', cid="first")], cut=True)
        f2 = Engine(events=[chunk('{"ok":true}', cid="second"), chunk(finish="stop", cid="second")])
        status, _, data = self.front(f1, f2).post("/v1/chat/completions", ask_whole)
        self.assertEqual(status, 200)
        self.assertEqual(f2.calls[0][1]["messages"], ASK["messages"])
        self.assertEqual(json.loads(json.loads(data)["choices"][0]["message"]["content"]), {"ok": True})

    def test_whole_tool_call_cut_after_reasoning_preserves_reasoning(self):
        cut_call = {"index": 0, "id": "c_cut", "type": "function", "function": {"name": "ls", "arguments": '{"a"'}}
        ok_call = {"index": 0, "id": "c_ok", "type": "function", "function": {"name": "ls", "arguments": '{"a": 1}'}}
        a = Engine(events=[chunk(think="checking dir"), chunk(tool=cut_call)], cut=True)
        b = Engine(events=[chunk(tool=ok_call), chunk(finish="tool_calls")])
        status, _, data = self.front(a, b).post("/v1/chat/completions", ASK)
        self.assertEqual(status, 200)
        msg = json.loads(data)["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "checking dir")
        self.assertEqual(msg["tool_calls"], [{"type": "function", "id": "c_ok",
                                              "function": {"name": "ls", "arguments": '{"a": 1}'}}])
        self.assertEqual(b.calls[0][1]["messages"][-1], {"role": "assistant", "content": None, "reasoning_content": "checking dir"})

    def test_mixed_content_and_tool_calls_chunk_cut_does_not_lose_text(self):
        cut_call = {"index": 0, "id": "c_cut", "type": "function",
                    "function": {"name": "ls", "arguments": '{"dir":'}}
        ok_call = {"index": 0, "id": "c_ok", "type": "function",
                   "function": {"name": "ls", "arguments": '{"dir": "."}'}}

        # Streaming: prior emitted text + thinking kept; buffered mixed chunk rolled back so Engine 2 replays it
        a = Engine(events=[
            chunk(role=True, cid="first"),
            chunk(think="r1 ", cid="first"),
            chunk("Step 1. ", cid="first"),
            chunk("Checking.", think="r2", tool=cut_call, cid="first"),
        ], cut=True)
        b = Engine(events=[
            chunk(role=True, cid="second"),
            chunk("Checking.", think="r2", tool=ok_call, cid="second"),
            chunk(finish="tool_calls", cid="second"),
        ])
        status, _, data = self.front(a, b).post("/v1/chat/completions", dict(ASK, stream=True, max_tokens=10))
        self.assertEqual(status, 200)
        events = [d for _, d in sse(data)]
        self.assertTrue(all("error" not in d for d in events))
        text = "".join((ch["delta"].get("content") or "") for d in events for ch in d.get("choices") or [])
        think = "".join((ch["delta"].get("reasoning_content") or "") for d in events for ch in d.get("choices") or [])
        tool_deltas = [tc for d in events for ch in d.get("choices") or []
                       for tc in (ch.get("delta") or {}).get("tool_calls") or []]
        self.assertEqual(text, "Step 1. Checking.")
        self.assertEqual(think, "r1 r2")
        self.assertEqual([tc.get("id") for tc in tool_deltas if tc.get("id")], ["c_ok"])
        self.assertEqual(b.calls[0][1]["messages"][-1], {
            "role": "assistant", "content": "Step 1. ", "reasoning_content": "r1 ",
        })
        self.assertEqual(b.calls[0][1]["max_tokens"], 8)  # 2 committed pieces (r1, Step 1.); mixed chunk rolled back

        # Streaming: mixed chunk as very first chunk rolls back cleanly (including first header state)
        c1 = Engine(events=[chunk("Opening.", tool=cut_call, cid="first")], cut=True)
        c2 = Engine(events=[
            chunk(role=True, cid="second"),
            chunk("Opening.", tool=ok_call, cid="second"),
            chunk(finish="tool_calls", cid="second"),
        ])
        status, _, data = self.front(c1, c2).post("/v1/chat/completions", dict(ASK, stream=True))
        self.assertEqual(status, 200)
        events = [d for _, d in sse(data)]
        self.assertEqual(events[0]["choices"][0]["delta"].get("role"), "assistant")
        text = "".join((ch["delta"].get("content") or "") for d in events for ch in d.get("choices") or [])
        self.assertEqual(text, "Opening.")
        self.assertEqual(c2.calls[0][1]["messages"], ASK["messages"])

        # Non-streaming: mixed chunk after reasoning rolls back cleanly without losing or duplicating text
        w1 = Engine(events=[chunk(think="plan "), chunk("Checking.", tool=cut_call)], cut=True)
        w2 = Engine(events=[chunk("Checking.", tool=ok_call), chunk(finish="tool_calls")])
        status, _, data = self.front(w1, w2).post("/v1/chat/completions", ASK)
        self.assertEqual(status, 200)
        msg = json.loads(data)["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "plan ")
        self.assertEqual(msg["content"], "Checking.")
        self.assertEqual(msg["tool_calls"], [{"type": "function", "id": "c_ok",
                                              "function": {"name": "ls", "arguments": '{"dir": "."}'}}])
        self.assertEqual(w2.calls[0][1]["messages"][-1], {
            "role": "assistant", "content": None, "reasoning_content": "plan ",
        })

        # Flushing mixed chunk on finish clears pending rollback state so later discard_pending_tool is a no-op
        ans = answers.Chat(ASK, True)
        self.assertEqual(ans.feed(answers.Event(None, json.dumps(chunk("Keep.", think="ok", tool=ok_call)))), [])
        flushed = ans.feed(answers.Event(None, json.dumps(chunk(finish="tool_calls"))))
        self.assertEqual(len(flushed), 2)
        ans.discard_pending_tool()
        self.assertEqual(ans.content, "Keep.")
        self.assertEqual(ans.reasoning, "ok")
        self.assertEqual(ans.pieces, 2)

    def test_ping_bytes_all_protocols(self):
        self.assertEqual(answers.Chat(ASK, True).ping_bytes(), b":\n\n")
        self.assertEqual(answers.Responses(RESP, True).ping_bytes(), b":\n\n")
        self.assertEqual(answers.Messages(MSG, True).ping_bytes(), b'event: ping\ndata: {"type":"ping"}\n\n')

    def test_missing_index_and_id_tool_call_delta_appends_to_latest_call(self):
        ans = answers.Chat(ASK, False)
        for payload in (
            chunk(tool={"id": "c1", "function": {"name": "get_", "arguments": ""}}),
            chunk(tool={"function": {"name": "weather", "arguments": ""}}),
            chunk(tool={"function": {"arguments": '{"city":'}}),
            chunk(tool={"function": {"arguments": '"Boston"}'}}),
            chunk(tool={"id": "c2", "function": {"name": "get_time", "arguments": "{}"}}),
            chunk(finish="tool_calls"),
        ):
            self.assertEqual(ans.feed(answers.Event(None, json.dumps(payload))), [])
        tcs = ans.whole("m")["choices"][0]["message"]["tool_calls"]
        self.assertEqual(tcs, [
            {"type": "function", "id": "c1", "function": {"name": "get_weather", "arguments": '{"city":"Boston"}'}},
            {"type": "function", "id": "c2", "function": {"name": "get_time", "arguments": "{}"}},
        ])

        # First chunk also omitting both index and id lands at index 0, follow-up appends to 0
        ans2 = answers.Chat(ASK, False)
        for payload in (
            chunk(tool={"function": {"name": "ping", "arguments": '{"a":'}}),
            chunk(tool={"function": {"arguments": '1}'}}),
            chunk(finish="tool_calls"),
        ):
            ans2.feed(answers.Event(None, json.dumps(payload)))
        self.assertEqual(ans2.whole("m")["choices"][0]["message"]["tool_calls"], [
            {"type": "function", "function": {"name": "ping", "arguments": '{"a":1}'}},
        ])

    def test_error_null_ignored_in_chat_feed(self):
        ans = answers.Chat(ASK, True)
        out = ans.feed(answers.Event(None, json.dumps(chunk("ok", finish="stop", error=None))))
        self.assertFalse(ans.done)
        self.assertTrue(ans.finished)
        self.assertEqual(len(out), 1)
        self.assertEqual(ans.whole("m")["choices"][0]["message"]["content"], "ok")
        self.assertIsNone(ans.failure)


def msg_start(mid="msg_1", input_tokens=20):
    return ev("message_start", {"type": "message_start", "message": {
        "id": mid, "type": "message", "role": "assistant", "content": [], "model": "m", "stop_reason": None,
        "stop_sequence": None, "usage": {"cache_read_input_tokens": 0, "input_tokens": input_tokens, "output_tokens": 0}}})


def block_start(i, kind, **extra):
    return ev("content_block_start", {"type": "content_block_start", "index": i,
                                      "content_block": {"type": kind, kind if kind != "tool_use" else "id": "", **extra}})


def block_delta(i, kind, text):
    field = {"text_delta": "text", "thinking_delta": "thinking", "input_json_delta": "partial_json",
             "signature_delta": "signature"}[kind]
    return ev("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {"type": kind, field: text}})


def block_stop(i):
    return ev("content_block_stop", {"type": "content_block_stop", "index": i})


def msg_end(n, reason="end_turn"):
    return [ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": None},
                                 "usage": {"output_tokens": n}}),
            ev("message_stop", {"type": "message_stop"})]


MSG = {"model": "m", "max_tokens": 100, "messages": [{"role": "user", "content": "count"}]}


class MessagesTest(FrontCase):
    def test_stream_without_a_move_is_passed_on_as_it_is(self):
        events = [msg_start(), block_start(0, "text"), block_delta(0, "text_delta", "hi"), block_stop(0), *msg_end(1)]
        status, headers, data = self.front(Engine(events=events, done=False)).post("/v1/messages", dict(MSG, stream=True))
        self.assertEqual(status, 200)
        self.assertEqual(data.decode(), "".join(events))

    def test_stream_continues_after_a_move(self):
        a = Engine(events=[msg_start(), block_start(0, "thinking"), block_delta(0, "thinking_delta", "hmm"),
                           block_start(1, "text"), block_delta(1, "text_delta", "one "),
                           block_delta(1, "text_delta", "two ")], cut=True)
        b = Engine(events=[msg_start("msg_2", 30), block_start(0, "text"), block_delta(0, "text_delta", "three"),
                           block_stop(0), *msg_end(1)], done=False)
        status, _, data = self.front(a, b).post("/v1/messages", dict(MSG, stream=True))
        out = sse(data)
        kinds = [n for n, _ in out]
        self.assertEqual(kinds.count("message_start"), 1)
        self.assertEqual(out[0][1]["message"]["id"], "msg_1")
        self.assertEqual(kinds.count("content_block_start"), 2)
        text = "".join(d["delta"].get("text", "") for n, d in out if n == "content_block_delta" and d["index"] == 1)
        self.assertEqual(text, "one two three")
        stops = [d["index"] for n, d in out if n == "content_block_stop"]
        self.assertEqual(sorted(stops), [0, 1])                             # each block closed once
        sig = [d for n, d in out if n == "content_block_delta" and d["delta"]["type"] == "signature_delta"]
        self.assertEqual([d["index"] for d in sig], [0])
        self.assertEqual(kinds[-2:], ["message_delta", "message_stop"])
        self.assertEqual(out[-2][1]["usage"]["output_tokens"], 4)           # 3 pieces before the move + 1
        resent = b.calls[0][1]
        self.assertEqual(resent["messages"][-1], {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "hmm", "signature": ""}, {"type": "text", "text": "one two "}]})
        self.assertEqual(resent["max_tokens"], 97)

    def test_whole_answer_continues_after_a_move(self):
        a = Engine(events=[msg_start(), block_start(0, "text"), block_delta(0, "text_delta", "Hel")], cut=True)
        b = Engine(events=[msg_start("msg_2"), block_start(0, "text"), block_delta(0, "text_delta", "lo"),
                           block_stop(0), *msg_end(1)], done=False)
        ask = dict(MSG, messages=MSG["messages"] + [{"role": "assistant", "content": "Say: "}])
        status, _, data = self.front(a, b).post("/v1/messages", ask)
        self.assertEqual(status, 200)
        out = json.loads(data)
        self.assertEqual(out["id"], "msg_1")
        self.assertEqual(out["content"], [{"type": "text", "text": "Hello"}])
        self.assertEqual(out["stop_reason"], "end_turn")
        self.assertEqual(out["usage"]["output_tokens"], 2)
        self.assertEqual(out["usage"]["input_tokens"], 20)
        self.assertEqual(b.calls[0][1]["messages"][-1], {"role": "assistant", "content": "Say: Hel"})
        self.assertEqual(len(b.calls[0][1]["messages"]), 2)                 # the app's own start, continued

    def test_cut_while_thinking_continues_the_thinking(self):
        """llama-server continues the thinking only when the assistant message it is given has no text part, even an
        empty one; with one it writes the rest of the thinking as text, with a literal </think> in it."""
        a = Engine(events=[msg_start(), block_start(0, "thinking"), block_delta(0, "thinking_delta", "hmm")], cut=True)
        b = Engine(events=[msg_start("msg_2"), block_start(0, "thinking"), block_delta(0, "thinking_delta", " more"),
                           block_stop(0), block_start(1, "text"), block_delta(1, "text_delta", "ok"), block_stop(1),
                           *msg_end(2)], done=False)
        status, _, data = self.front(a, b).post("/v1/messages", MSG)
        self.assertEqual(status, 200)
        self.assertEqual(b.calls[0][1]["messages"][-1], {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "hmm", "signature": ""}]})
        self.assertEqual(json.loads(data)["content"], [{"type": "thinking", "thinking": "hmm more", "signature": ""},
                                                       {"type": "text", "text": "ok"}])

    def after_thinking(self):
        """A cut in the answer after its thinking; llama-server numbers the next engine's closing events counting the
        thinking it was given (thinking 0, text 1), not the text block it streamed as 0."""
        a = Engine(events=[msg_start(), block_start(0, "thinking"), block_delta(0, "thinking_delta", "hmm"),
                           block_delta(0, "signature_delta", ""), block_stop(0), block_start(1, "text"),
                           block_delta(1, "text_delta", "one ")], cut=True)
        b = Engine(events=[msg_start("msg_2"), block_start(0, "text"), block_delta(0, "text_delta", "two"),
                           block_delta(0, "signature_delta", ""), block_stop(0), block_stop(1), *msg_end(1)],
                   done=False)
        return a, b

    def test_closing_numbers_after_a_move_dont_matter_whole(self):
        status, _, data = self.front(*self.after_thinking()).post("/v1/messages", MSG)
        self.assertEqual(status, 200)
        out = json.loads(data)
        self.assertEqual(out["content"], [{"type": "thinking", "thinking": "hmm", "signature": ""},
                                          {"type": "text", "text": "one two"}])
        self.assertEqual(out["usage"]["output_tokens"], 3)

    def test_closing_numbers_after_a_move_dont_matter_stream(self):
        status, _, data = self.front(*self.after_thinking()).post("/v1/messages", dict(MSG, stream=True))
        out = sse(data)
        self.assertEqual([n for n, _ in out if n == "error"], [])
        stops = [d["index"] for n, d in out if n == "content_block_stop"]
        self.assertEqual(stops, [0, 1])
        sig = [d["index"] for n, d in out if n == "content_block_delta" and d["delta"]["type"] == "signature_delta"]
        self.assertEqual(sig, [0])
        text = "".join(d["delta"].get("text", "") for n, d in out if n == "content_block_delta" and d["index"] == 1)
        self.assertEqual(text, "one two")
        self.assertEqual([n for n, _ in out][-2:], ["message_delta", "message_stop"])

    def test_usage_when_the_engine_never_started_the_message(self):
        a = Engine(events=[], cut=True)
        b = Engine(events=[msg_start("msg_2", 30)], cut=True,
                   paths={"/v1/messages/count_tokens": {"input_tokens": 9}})
        c = Engine(events=[], paths={"/v1/messages/count_tokens": {"input_tokens": 9}})
        msgs = [block_start(0, "text"), *[block_delta(0, "text_delta", f"{i} ") for i in range(100)]]
        b.events += msgs
        status, _, data = self.front(a, b, c).post("/v1/messages", MSG)
        out = json.loads(data)
        self.assertEqual(out["stop_reason"], "max_tokens")
        self.assertEqual(out["usage"]["input_tokens"], 30)
        self.assertEqual(out["usage"]["output_tokens"], 100)

    def test_tool_call_cut_ends_with_an_anthropic_error(self):
        # Once tool call #1 is committed (block_stop flushed to client), a cut during tool call #2 must fail cleanly.
        a = Engine(events=[msg_start(),
                           block_start(0, "tool_use", id="tu_1", name="ls"),
                           block_delta(0, "input_json_delta", "{}"),
                           block_stop(0),
                           block_start(1, "tool_use", id="tu_2", name="cat"),
                           block_delta(1, "input_json_delta", '{"p')], cut=True)
        status, _, data = self.front(a, Engine(events=[])).post("/v1/messages", dict(MSG, stream=True))
        out = sse(data)
        # Tool call #2 was buffered and never leaked before the error
        starts = [d["content_block"]["id"] for n, d in out if n == "content_block_start"]
        self.assertEqual(starts, ["tu_1"])
        name, d = out[-1]
        self.assertEqual(name, "error")
        self.assertEqual(d["type"], "error")
        self.assertIn("tool call", d["error"]["message"])

    def test_mid_tool_call_move_recovers_seamlessly(self):
        a = Engine(events=[msg_start(),
                           block_start(0, "thinking"), block_delta(0, "thinking_delta", "plan"),
                           block_delta(0, "signature_delta", ""), block_stop(0),
                           block_start(1, "text"), block_delta(1, "text_delta", "Checking."), block_stop(1),
                           block_start(2, "tool_use", id="tu_cut", name="read_file"),
                           block_delta(2, "input_json_delta", '{"path": "/a')], cut=True)
        b = Engine(events=[msg_start("msg_2"),
                           block_start(0, "tool_use", id="tu_ok", name="read_file"),
                           block_delta(0, "input_json_delta", '{"path": '),
                           block_delta(0, "input_json_delta", '"/a.py"}'),
                           block_stop(0), *msg_end(3, "tool_use")], done=False)
        status, _, data = self.front(a, b).post("/v1/messages", dict(MSG, stream=True))
        self.assertEqual(status, 200)
        out = sse(data)
        self.assertEqual([n for n, _ in out if n == "error"], [])
        starts = [(d["index"], d["content_block"]["type"], d["content_block"].get("id"))
                  for n, d in out if n == "content_block_start"]
        self.assertEqual(starts, [(0, "thinking", None), (1, "text", None), (2, "tool_use", "tu_ok")])
        tool_json = "".join(d["delta"].get("partial_json", "")
                            for n, d in out if n == "content_block_delta" and d["index"] == 2)
        self.assertEqual(json.loads(tool_json), {"path": "/a.py"})
        self.assertEqual([d["index"] for n, d in out if n == "content_block_stop"], [0, 1, 2])
        self.assertEqual(out[-2][1]["delta"]["stop_reason"], "tool_use")

    def test_structured_move_during_thinking_vs_after_text(self):
        ask = dict(MSG, stream=True, output_format={"type": "json_schema", "schema": {}})
        a = Engine(events=[msg_start(), block_start(0, "thinking"), block_delta(0, "thinking_delta", "plan")], cut=True)
        b = Engine(events=[msg_start("msg_2"), block_start(0, "thinking"), block_delta(0, "thinking_delta", " ok"),
                           block_stop(0), block_start(1, "text"), block_delta(1, "text_delta", '{"a":1}'),
                           block_stop(1), *msg_end(2)], done=False)
        status, _, data = self.front(a, b).post("/v1/messages", ask)
        self.assertEqual(status, 200)
        out = sse(data)
        self.assertEqual([n for n, _ in out if n == "error"], [])
        text = "".join(d["delta"].get("text", "") for n, d in out
                       if n == "content_block_delta" and d["delta"]["type"] == "text_delta")
        self.assertEqual(text, '{"a":1}')

        c = Engine(events=[msg_start(), block_start(0, "thinking"), block_delta(0, "thinking_delta", "plan"),
                           block_stop(0), block_start(1, "text"), block_delta(1, "text_delta", '{"a":')], cut=True)
        d_eng = Engine(events=[msg_start("msg_2")], done=False)
        status, _, data = self.front(c, d_eng).post("/v1/messages", ask)
        name, d = sse(data)[-1]
        self.assertEqual(name, "error")
        self.assertIn("structured", d["error"]["message"])
        self.assertEqual(d_eng.calls, [])

    def test_cache_tokens_reconciled_across_continuations(self):
        def start_cached(mid, inp, cr, cc):
            return ev("message_start", {"type": "message_start", "message": {
                "id": mid, "type": "message", "role": "assistant", "content": [], "model": "m",
                "stop_reason": None, "stop_sequence": None,
                "usage": {"input_tokens": inp, "cache_read_input_tokens": cr,
                          "cache_creation_input_tokens": cc, "output_tokens": 0}}})

        def end_cached(n, cr=None, cc=None):
            u = {"output_tokens": n}
            if cr is not None:
                u["cache_read_input_tokens"] = cr
            if cc is not None:
                u["cache_creation_input_tokens"] = cc
            return [ev("message_delta", {"type": "message_delta",
                                         "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": u}),
                    ev("message_stop", {"type": "message_stop"})]

        # Streamed continuation: keep first attempt's cache usage rather than double-counting prefix reads across moves
        a = Engine(events=[start_cached("msg_1", 20, 100, 50), block_start(0, "text"),
                           block_delta(0, "text_delta", "one "), block_delta(0, "text_delta", "two ")], cut=True)
        b = Engine(events=[start_cached("msg_2", 22, 120, 10), block_start(0, "text"),
                           block_delta(0, "text_delta", "three"), block_stop(0), *end_cached(1, cr=120, cc=10)],
                   done=False)
        status, _, data = self.front(a, b).post("/v1/messages", dict(MSG, stream=True))
        self.assertEqual(status, 200)
        usage = sse(data)[-2][1]["usage"]
        self.assertEqual(usage["output_tokens"], 3)
        self.assertEqual(usage["cache_read_input_tokens"], 100)
        self.assertEqual(usage["cache_creation_input_tokens"], 50)

        # Whole answer continuation: message_delta omits cache fields, first attempt's cache usage preserved
        a2 = Engine(events=[start_cached("msg_1", 20, 100, 50), block_start(0, "text"),
                            block_delta(0, "text_delta", "one ")], cut=True)
        b2 = Engine(events=[start_cached("msg_2", 21, 120, 15), block_start(0, "text"),
                            block_delta(0, "text_delta", "two"), block_stop(0), *end_cached(1)], done=False)
        status, _, data = self.front(a2, b2).post("/v1/messages", MSG)
        self.assertEqual(status, 200)
        usage2 = json.loads(data)["usage"]
        self.assertEqual(usage2["output_tokens"], 2)
        self.assertEqual(usage2["cache_read_input_tokens"], 100)
        self.assertEqual(usage2["cache_creation_input_tokens"], 50)

        # First attempt dies before message_start: second attempt establishes cache usage, third does not add to it
        a3 = Engine(events=[], cut=True)
        b3 = Engine(events=[start_cached("msg_2", 20, 80, 20), block_start(0, "text"),
                            block_delta(0, "text_delta", "hi ")], cut=True)
        c3 = Engine(events=[start_cached("msg_3", 21, 81, 0), block_start(0, "text"),
                            block_delta(0, "text_delta", "there"), block_stop(0), *end_cached(1, cr=81, cc=0)],
                    done=False)
        status, _, data = self.front(a3, b3, c3).post("/v1/messages", dict(MSG, stream=True))
        self.assertEqual(status, 200)
        usage3 = sse(data)[-2][1]["usage"]
        self.assertEqual(usage3["output_tokens"], 2)
        self.assertEqual(usage3["cache_read_input_tokens"], 80)
        self.assertEqual(usage3["cache_creation_input_tokens"], 20)

        # Continuation engine's cache_read does not leak into an uncached attempt 0
        no_cache_start = ev("message_start", {"type": "message_start", "message": {
            "id": "msg_nc", "type": "message", "role": "assistant", "content": [], "model": "m",
            "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 20, "output_tokens": 0}}})
        a4 = Engine(events=[no_cache_start, block_start(0, "text"), block_delta(0, "text_delta", "a")], cut=True)
        b4 = Engine(events=[start_cached("msg_nc2", 1, 21, 0), block_start(0, "text"),
                            block_delta(0, "text_delta", "b"), block_stop(0), *end_cached(1, cr=21, cc=0)],
                    done=False)
        status, _, data = self.front(a4, b4).post("/v1/messages", dict(MSG, stream=True))
        self.assertEqual(status, 200)
        usage4 = sse(data)[-2][1]["usage"]
        self.assertEqual(usage4["output_tokens"], 2)
        self.assertNotIn("cache_read_input_tokens", usage4)
        self.assertNotIn("cache_creation_input_tokens", usage4)

    def test_errors_in_anthropic_shape(self):
        f = self.front()
        status, _, data = f.post("/v1/messages", dict(MSG, model="claude-sonnet-4-5"))
        self.assertEqual(status, 404)
        d = json.loads(data)
        self.assertEqual(d["type"], "error")
        self.assertEqual(d["error"]["type"], "not_found_error")
        self.assertIn("claude-sonnet-4-5", d["error"]["message"])
        status, _, data = f.post("/v1/messages", MSG)
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(data)["error"]["type"], "overloaded_error")
        status, _, data = self.front(Engine(whole={"error": {"code": 400, "message": "too long"}}, status=400)).post(
            "/v1/messages/count_tokens", MSG)
        self.assertEqual((status, json.loads(data)), (400, {"type": "error", "error": {
            "type": "invalid_request_error", "message": "too long"}}))

    def test_count_tokens_passed_on(self):
        e = Engine(whole={"input_tokens": 9})
        status, _, data = self.front(e).post("/v1/messages/count_tokens", MSG)
        self.assertEqual((status, json.loads(data)), (200, {"input_tokens": 9}))
        self.assertEqual(e.calls[0][0], "/v1/messages/count_tokens")

    def test_signature_delta_does_not_close_before_block_stop(self):
        ans = answers.Messages(MSG, True)
        for s in (msg_start(), block_start(0, "thinking"), block_delta(0, "thinking_delta", "hmm"),
                  block_delta(0, "signature_delta", "sig1")):
            for line in s.strip().split("\n\n"):
                name, data = line.split("\n", 1)
                ans.feed(answers.Event(name[7:], data[6:]))
        self.assertTrue(ans.blocks[0]["open"])
        closed = ans.close("m")
        kinds = [n for n, _ in sse(("\n\n".join(closed) + "\n\n").encode())]
        self.assertEqual(kinds, ["content_block_stop", "message_delta", "message_stop"])
        self.assertEqual(ans.whole("m")["content"][0]["signature"], "sig1")

    def test_attempt1_preserves_signature_delta_and_block_stop_before_next_block(self):
        a = Engine(events=[msg_start(), block_start(0, "thinking"), block_delta(0, "thinking_delta", "r1 ")], cut=True)
        b = Engine(events=[msg_start("msg_2"), block_start(0, "thinking"), block_delta(0, "thinking_delta", "r2"),
                           block_delta(0, "signature_delta", "sig1"), block_stop(0),
                           block_start(1, "text"), block_delta(1, "text_delta", "ok"), block_stop(1),
                           *msg_end(2)], done=False)
        status, _, data = self.front(a, b).post("/v1/messages", dict(MSG, stream=True))
        self.assertEqual(status, 200)
        out = sse(data)
        sigs = [(d["index"], d["delta"]["signature"]) for n, d in out
                if n == "content_block_delta" and d["delta"]["type"] == "signature_delta"]
        self.assertEqual(sigs, [(0, "sig1")])
        stops = [d["index"] for n, d in out if n == "content_block_stop"]
        self.assertEqual(stops, [0, 1])
        pos_sig = next(i for i, (n, d) in enumerate(out)
                       if n == "content_block_delta" and d["delta"].get("type") == "signature_delta")
        pos_stop0 = next(i for i, (n, d) in enumerate(out) if n == "content_block_stop" and d["index"] == 0)
        pos_start1 = next(i for i, (n, d) in enumerate(out) if n == "content_block_start" and d["index"] == 1)
        self.assertLess(pos_sig, pos_stop0)
        self.assertLess(pos_stop0, pos_start1)

    def test_multi_move_reindexes_block_stop_and_preserves_signature(self):
        a = Engine(events=[msg_start(), block_start(0, "thinking"), block_delta(0, "thinking_delta", "r1 ")], cut=True)
        b = Engine(events=[msg_start("msg_2"), block_start(0, "thinking"), block_delta(0, "thinking_delta", "r2"),
                           block_delta(0, "signature_delta", "sig1"), block_stop(0),
                           block_start(1, "text"), block_delta(1, "text_delta", "one ")], cut=True)
        c = Engine(events=[msg_start("msg_3"), block_start(0, "text"), block_delta(0, "text_delta", "two"),
                           block_stop(0), *msg_end(1)], done=False)
        status, _, data = self.front(a, b, c).post("/v1/messages", dict(MSG, stream=True))
        self.assertEqual(status, 200)
        out = sse(data)
        self.assertEqual([d["delta"]["signature"] for n, d in out
                          if n == "content_block_delta" and d["delta"]["type"] == "signature_delta"], ["sig1"])
        self.assertEqual([d["index"] for n, d in out if n == "content_block_stop"], [0, 1])
        text = "".join(d["delta"].get("text", "") for n, d in out
                       if n == "content_block_delta" and d["delta"]["type"] == "text_delta")
        self.assertEqual(text, "one two")

    def test_messages_stream_error_preserves_status_and_kind(self):
        ans = answers.Messages(MSG, True)
        err_default = sse((ans.stream_error("busy")[0] + "\n\n").encode())[0][1]["error"]
        self.assertEqual(err_default["type"], "overloaded_error")
        err_custom = sse((ans.stream_error("ctx", status=400, kind="exceed_context_size_error")[0] + "\n\n").encode())[0][1]["error"]
        self.assertEqual(err_custom, {"type": "exceed_context_size_error", "message": "ctx"})


def rev(name, **d):
    return ev(name, {"type": name, **d})


def resp_start(rid="resp_1"):
    r = {"id": rid, "object": "response", "status": "in_progress"}
    return [rev("response.created", response=r), rev("response.in_progress", response=r)]


def msg_added(i, mid):
    return [rev("response.output_item.added", output_index=i, item={
                "content": [], "id": mid, "role": "assistant", "status": "in_progress", "type": "message"}),
            rev("response.content_part.added", item_id=mid, output_index=i, content_index=0,
                part={"type": "output_text", "text": ""})]


def text_delta(i, mid, t):
    return rev("response.output_text.delta", item_id=mid, output_index=i, content_index=0, delta=t)


def resp_end(i, mid, text, rid, n):
    part = {"type": "output_text", "annotations": [], "logprobs": [], "text": text}
    item = {"type": "message", "status": "completed", "id": mid, "content": [part], "role": "assistant"}
    return [rev("response.output_text.done", item_id=mid, output_index=i, content_index=0, text=text),
            rev("response.content_part.done", item_id=mid, output_index=i, content_index=0, part=part),
            rev("response.output_item.done", output_index=i, item=item),
            rev("response.completed", response={"id": rid, "object": "response", "created_at": 5, "status": "completed",
                                                "model": "m", "output": [item], "usage": {
                                                    "input_tokens": 30, "output_tokens": n, "total_tokens": 30 + n}})]


RESP = {"model": "m", "input": "count", "max_output_tokens": 50}


class ResponsesTest(FrontCase):
    def test_stream_continues_after_a_move(self):
        a = Engine(events=[*resp_start(), *msg_added(0, "msg_a"), text_delta(0, "msg_a", "one "),
                           text_delta(0, "msg_a", "two ")], cut=True)
        b = Engine(events=[*resp_start("resp_2"), *msg_added(0, "msg_b"), text_delta(0, "msg_b", "three"),
                           *resp_end(0, "msg_b", "three", "resp_2", 1)], done=False)
        status, _, data = self.front(a, b).post("/v1/responses", dict(RESP, stream=True))
        out = sse(data)
        kinds = [n for n, _ in out]
        self.assertEqual(kinds.count("response.created"), 1)
        self.assertEqual(kinds.count("response.output_item.added"), 1)
        self.assertEqual({d.get("item_id") for n, d in out if "item_id" in d}, {"msg_a"})
        done = dict(out)["response.output_text.done"]
        self.assertEqual(done["text"], "one two three")
        completed = out[-1][1]["response"]
        self.assertEqual(completed["id"], "resp_1")
        self.assertEqual(completed["output"][0]["content"][0]["text"], "one two three")
        self.assertEqual(completed["output"][0]["id"], "msg_a")
        self.assertEqual(completed["usage"], {"input_tokens": 28, "output_tokens": 3, "total_tokens": 31})
        resent = b.calls[0][1]
        self.assertEqual(resent["input"], [{"type": "message", "role": "user", "content": "count"},
                                           {"type": "message", "role": "assistant",
                                            "content": [{"type": "output_text", "text": "one two "}]}])
        self.assertEqual(resent["max_output_tokens"], 48)

    def test_whole_answer(self):
        a = Engine(events=[*resp_start(), *msg_added(0, "msg_a"), text_delta(0, "msg_a", "Hel")], cut=True)
        b = Engine(events=[*resp_start("resp_2"), *msg_added(0, "msg_b"), text_delta(0, "msg_b", "lo"),
                           *resp_end(0, "msg_b", "lo", "resp_2", 1)], done=False)
        status, _, data = self.front(a, b).post("/v1/responses", RESP)
        out = json.loads(data)
        self.assertEqual(out["id"], "resp_1")
        self.assertEqual(out["object"], "response")
        self.assertEqual(out["output"][0]["content"][0]["text"], "Hello")
        self.assertIn("completed_at", out)

    def test_without_a_move_events_are_as_they_were(self):
        events = [*resp_start(), *msg_added(0, "msg_a"), text_delta(0, "msg_a", "hi"), *resp_end(0, "msg_a", "hi", "resp_1", 1)]
        status, _, data = self.front(Engine(events=events, done=False)).post("/v1/responses", dict(RESP, stream=True))
        self.assertEqual(data.decode(), "".join(events))

    def test_cut_while_reasoning_continues_the_reasoning(self):
        r_item = {"id": "rs_a", "type": "reasoning", "summary": [], "content": [], "status": "in_progress"}
        a = Engine(events=[*resp_start(), rev("response.output_item.added", output_index=0, item=r_item),
                           rev("response.reasoning_text.delta", item_id="rs_a", output_index=0, content_index=0,
                               delta="hmm")], cut=True)
        b = Engine(events=[*resp_start("resp_2"), *msg_added(0, "msg_b"), text_delta(0, "msg_b", "ok"),
                           *resp_end(0, "msg_b", "ok", "resp_2", 1)], done=False)
        self.front(a, b).post("/v1/responses", RESP)
        self.assertEqual(b.calls[0][1]["input"][-1], {"type": "reasoning", "summary": [], "content": [
            {"type": "reasoning_text", "text": "hmm"}]})                    # no empty message after it

    def after_reasoning(self):
        """A cut in the answer after its reasoning; the next engine's closing events number the reasoning it was
        given as item 0 and its message as item 1, though it streamed the message as item 0."""
        r_item = {"id": "rs_a", "type": "reasoning", "summary": [], "content": [], "status": "in_progress"}
        a = Engine(events=[*resp_start(), rev("response.output_item.added", output_index=0, item=r_item),
                           rev("response.reasoning_text.delta", item_id="rs_a", output_index=0, content_index=0,
                               delta="hmm"),
                           *msg_added(1, "msg_a"), text_delta(1, "msg_a", "one ")], cut=True)
        r_b = {"id": "rs_b", "type": "reasoning", "summary": [], "status": "completed",
               "content": [{"type": "reasoning_text", "text": "hmm"}]}
        end = resp_end(1, "msg_b", "two", "resp_2", 1)
        b = Engine(events=[*resp_start("resp_2"), *msg_added(0, "msg_b"), text_delta(0, "msg_b", "two"),
                           rev("response.output_item.done", output_index=0, item=r_b), *end], done=False)
        return a, b

    def test_closing_numbers_after_a_move_dont_matter_whole(self):
        status, _, data = self.front(*self.after_reasoning()).post("/v1/responses", RESP)
        self.assertEqual(status, 200)
        out = json.loads(data)
        self.assertEqual([o["type"] for o in out["output"]], ["reasoning", "message"])
        self.assertEqual(out["output"][1]["content"][0]["text"], "one two")
        self.assertEqual(out["usage"], {"input_tokens": 28, "output_tokens": 3, "total_tokens": 31})

    def test_closing_numbers_after_a_move_dont_matter_stream(self):
        status, _, data = self.front(*self.after_reasoning()).post("/v1/responses", dict(RESP, stream=True))
        out = sse(data)
        kinds = [n for n, _ in out]
        self.assertNotIn("response.failed", kinds)
        done = [(d["output_index"], d["item"]["id"]) for n, d in out if n == "response.output_item.done"]
        self.assertEqual(done, [(0, "rs_a"), (1, "msg_a")])                 # each item finished once
        self.assertEqual([d["text"] for n, d in out if n == "response.output_text.done"], ["one two"])
        completed = out[-1][1]["response"]
        self.assertEqual(completed["usage"]["output_tokens"], 3)
        self.assertEqual(completed["output"][1]["content"][0]["text"], "one two")

    def test_move_before_the_first_event_still_creates_the_response(self):
        a = Engine(events=[], cut=True)
        b = Engine(events=[*resp_start("resp_2"), *msg_added(0, "msg_b"), text_delta(0, "msg_b", "hi"),
                           *resp_end(0, "msg_b", "hi", "resp_2", 1)], done=False)
        status, _, data = self.front(a, b).post("/v1/responses", dict(RESP, stream=True))
        kinds = [n for n, _ in sse(data)]
        self.assertEqual(kinds[:2], ["response.created", "response.in_progress"])
        self.assertEqual(kinds.count("response.created"), 1)

    def test_structured_answer_is_not_continued(self):
        ask = dict(RESP, stream=True, text={"format": {"type": "json_schema", "name": "n", "schema": {}}})
        a = Engine(events=[*resp_start(), *msg_added(0, "msg_a"), text_delta(0, "msg_a", '{"a": ')], cut=True)
        b = Engine(events=[*resp_start("resp_2"), *msg_added(0, "msg_b"), text_delta(0, "msg_b", "1}"),
                           *resp_end(0, "msg_b", "1}", "resp_2", 1)], done=False)
        status, _, data = self.front(a, b).post("/v1/responses", ask)
        name, d = sse(data)[-1]
        self.assertEqual(name, "response.failed")
        self.assertIn("structured", d["response"]["error"]["message"])
        self.assertEqual(b.calls, [])

    def test_usage_of_an_answer_ended_at_its_limit_after_a_move(self):
        a = Engine(events=[*resp_start(), *msg_added(0, "msg_a"), *[text_delta(0, "msg_a", f"{i} ") for i in range(50)]],
                   cut=True)
        b = Engine(events=[], paths={"/v1/responses/input_tokens": {"object": "response.input_tokens", "input_tokens": 12}})
        status, _, data = self.front(a, b).post("/v1/responses", RESP)
        out = json.loads(data)
        self.assertEqual(out["status"], "incomplete")
        self.assertEqual(out["usage"], {"input_tokens": 12, "output_tokens": 50, "total_tokens": 62})

    def test_tool_call_cut_fails_the_response(self):
        # Once function_call #1 is committed (output_item.done flushed), a cut during #2 fails cleanly with monotonic seq.
        fc1 = {"id": "fc_1", "arguments": "", "call_id": "call_1", "name": "ls", "type": "function_call",
               "status": "in_progress"}
        fc1_done = {**fc1, "arguments": "{}", "status": "completed"}
        fc2 = {"id": "fc_2", "arguments": "", "call_id": "call_2", "name": "cat", "type": "function_call",
               "status": "in_progress"}
        a = Engine(events=[
            rev("response.created", sequence_number=0, response={"id": "resp_1", "object": "response", "status": "in_progress"}),
            rev("response.in_progress", sequence_number=1, response={"id": "resp_1", "object": "response", "status": "in_progress"}),
            rev("response.output_item.added", sequence_number=2, output_index=0, item=fc1),
            rev("response.function_call_arguments.delta", sequence_number=3, delta="{}", item_id="fc_1", output_index=0),
            rev("response.function_call_arguments.done", sequence_number=4, arguments="{}", item_id="fc_1", output_index=0),
            rev("response.output_item.done", sequence_number=5, output_index=0, item=fc1_done),
            rev("response.output_item.added", sequence_number=6, output_index=1, item=fc2),
            rev("response.function_call_arguments.delta", sequence_number=7, delta="{", item_id="fc_2", output_index=1),
        ], cut=True)
        status, _, data = self.front(a, Engine(events=[])).post("/v1/responses", dict(RESP, stream=True))
        out = sse(data)
        self.assertEqual([d["item"]["id"] for n, d in out if n == "response.output_item.added"], ["fc_1"])
        self.assertEqual([d["sequence_number"] for _, d in out], list(range(len(out))))
        name, d = out[-1]
        self.assertEqual(name, "response.failed")
        self.assertEqual(d["response"]["status"], "failed")
        self.assertIn("tool call", d["response"]["error"]["message"])

    def test_mid_tool_call_move_recovers_seamlessly_with_monotonic_seq(self):
        r_item = {"id": "rs_a", "type": "reasoning", "summary": [], "content": [], "status": "in_progress"}
        fc_cut = {"id": "fc_cut", "arguments": "", "call_id": "call_cut", "name": "edit", "type": "function_call",
                  "status": "in_progress"}
        fc_ok = {"id": "fc_ok", "arguments": "", "call_id": "call_ok", "name": "edit", "type": "function_call",
                 "status": "in_progress"}
        fc_ok_done = {**fc_ok, "arguments": '{"file":"a.py"}', "status": "completed"}
        a = Engine(events=[
            rev("response.created", sequence_number=0, response={"id": "resp_1", "object": "response", "status": "in_progress"}),
            rev("response.in_progress", sequence_number=1, response={"id": "resp_1", "object": "response", "status": "in_progress"}),
            rev("response.output_item.added", sequence_number=2, output_index=0, item=r_item),
            rev("response.reasoning_text.delta", sequence_number=3, item_id="rs_a", output_index=0, content_index=0, delta="plan"),
            rev("response.output_item.added", sequence_number=4, output_index=1, item=fc_cut),
            rev("response.function_call_arguments.delta", sequence_number=5, item_id="fc_cut", output_index=1, delta='{"fi'),
        ], cut=True)
        b = Engine(events=[
            rev("response.created", sequence_number=0, response={"id": "resp_2", "object": "response", "status": "in_progress"}),
            rev("response.in_progress", sequence_number=1, response={"id": "resp_2", "object": "response", "status": "in_progress"}),
            rev("response.output_item.added", sequence_number=2, output_index=0, item=fc_ok),
            rev("response.function_call_arguments.delta", sequence_number=3, item_id="fc_ok", output_index=0, delta='{"file":"a.py"}'),
            rev("response.function_call_arguments.done", sequence_number=4, item_id="fc_ok", output_index=0, arguments='{"file":"a.py"}'),
            rev("response.output_item.done", sequence_number=5, output_index=0, item=fc_ok_done),
            rev("response.completed", sequence_number=6, response={"id": "resp_2", "object": "response", "created_at": 5,
                                                                 "status": "completed", "model": "m", "output": [fc_ok_done]}),
        ], done=False)
        status, _, data = self.front(a, b).post("/v1/responses", dict(RESP, stream=True))
        self.assertEqual(status, 200)
        out = sse(data)
        self.assertNotIn("response.failed", [n for n, _ in out])
        self.assertEqual([d["sequence_number"] for _, d in out], list(range(len(out))))
        added = [(d["output_index"], d["item"]["id"]) for n, d in out if n == "response.output_item.added"]
        self.assertEqual(added, [(0, "rs_a"), (1, "fc_ok")])
        completed = out[-1][1]["response"]
        self.assertEqual([o["type"] for o in completed["output"]], ["reasoning", "function_call"])
        self.assertEqual(completed["output"][1]["arguments"], '{"file":"a.py"}')

    def test_structured_move_during_reasoning_succeeds(self):
        ask = dict(RESP, stream=True, text={"format": {"type": "json_schema", "name": "n", "schema": {}}})
        r_item = {"id": "rs_a", "type": "reasoning", "summary": [], "content": [], "status": "in_progress"}
        a = Engine(events=[*resp_start(),
                           rev("response.output_item.added", output_index=0, item=r_item),
                           rev("response.reasoning_text.delta", item_id="rs_a", output_index=0, content_index=0, delta="plan")],
                   cut=True)
        b = Engine(events=[*resp_start("resp_2"), *msg_added(0, "msg_b"), text_delta(0, "msg_b", '{"a":1}'),
                           *resp_end(0, "msg_b", '{"a":1}', "resp_2", 1)], done=False)
        status, _, data = self.front(a, b).post("/v1/responses", ask)
        self.assertEqual(status, 200)
        out = sse(data)
        self.assertEqual([n for n, _ in out][-1], "response.completed")
        self.assertEqual(out[-1][1]["response"]["output"][1]["content"][0]["text"], '{"a":1}')

    def test_midstream_reasoning_done_and_cut_before_message_continue(self):
        r_item = {"id": "rs_a", "type": "reasoning", "summary": [], "content": [], "status": "in_progress"}
        r_done = {"id": "rs_a", "type": "reasoning", "summary": [], "status": "completed",
                  "content": [{"type": "reasoning_text", "text": "think"}]}
        r_evs = [*resp_start(),
                 rev("response.output_item.added", output_index=0, item=r_item),
                 rev("response.reasoning_text.delta", item_id="rs_a", output_index=0, content_index=0, delta="think"),
                 rev("response.reasoning_text.done", item_id="rs_a", output_index=0, content_index=0, text="think"),
                 rev("response.output_item.done", output_index=0, item=r_done)]
        a = Engine(events=r_evs, cut=True)
        b = Engine(events=[*resp_start("resp_2"), *msg_added(0, "msg_b"), text_delta(0, "msg_b", "final"),
                           *resp_end(0, "msg_b", "final", "resp_2", 1)], done=False)
        status, _, data = self.front(a, b).post("/v1/responses", dict(RESP, stream=True))
        self.assertEqual(status, 200)
        out = sse(data)
        self.assertEqual([d["delta"] for n, d in out if n == "response.output_text.delta"], ["final"])
        self.assertEqual([n for n, _ in out][-1], "response.completed")

    def test_message_done_then_tool_call_cut_resets_finished_and_continues(self):
        part = {"type": "output_text", "annotations": [], "logprobs": [], "text": "ok "}
        item = {"type": "message", "status": "completed", "id": "msg_a", "content": [part], "role": "assistant"}
        fc_cut = {"id": "fc_1", "arguments": "", "call_id": "call_1", "name": "ls",
                  "type": "function_call", "status": "in_progress"}
        fc_ok = {"id": "fc_2", "arguments": "", "call_id": "call_2", "name": "ls",
                 "type": "function_call", "status": "in_progress"}
        fc_ok_done = {**fc_ok, "arguments": '{"p":"."}', "status": "completed"}
        a = Engine(events=[*resp_start(), *msg_added(0, "msg_a"), text_delta(0, "msg_a", "ok "),
                           rev("response.output_text.done", item_id="msg_a", output_index=0, content_index=0, text="ok "),
                           rev("response.content_part.done", item_id="msg_a", output_index=0, content_index=0, part=part),
                           rev("response.output_item.done", output_index=0, item=item),
                           rev("response.output_item.added", output_index=1, item=fc_cut),
                           rev("response.function_call_arguments.delta", delta="{", item_id="fc_1", output_index=1)],
                   cut=True)
        b = Engine(events=[*resp_start("resp_2"),
                           rev("response.output_item.added", output_index=0, item=fc_ok),
                           rev("response.function_call_arguments.delta", delta='{"p":"."}', item_id="fc_2", output_index=0),
                           rev("response.function_call_arguments.done", arguments='{"p":"."}', item_id="fc_2", output_index=0),
                           rev("response.output_item.done", output_index=0, item=fc_ok_done),
                           rev("response.completed", response={"id": "resp_2", "object": "response", "created_at": 5,
                                                               "status": "completed", "model": "m", "output": [fc_ok_done]})],
                   done=False)
        status, _, data = self.front(a, b).post("/v1/responses", dict(RESP, stream=True))
        self.assertEqual(status, 200)
        out = sse(data)
        self.assertNotIn("response.failed", [n for n, _ in out])
        self.assertEqual(len(b.calls), 1)
        completed = out[-1][1]["response"]
        self.assertEqual([o["type"] for o in completed["output"]], ["message", "function_call"])
        self.assertEqual(completed["output"][1]["id"], "fc_2")
        self.assertEqual(completed["output"][1]["arguments"], '{"p":"."}')

    def test_sequence_numbers_monotonic_and_finishing_emits_all_done_events(self):
        r_item = {"id": "rs_a", "type": "reasoning", "summary": [], "content": [], "status": "in_progress"}
        fc_item = {"id": "fc_1", "arguments": "", "call_id": "call_1", "name": "fn", "type": "function_call",
                   "status": "in_progress"}
        a = Engine(events=[
            rev("response.created", sequence_number=0, response={"id": "resp_1", "object": "response", "status": "in_progress"}),
            rev("response.in_progress", sequence_number=1, response={"id": "resp_1", "object": "response", "status": "in_progress"}),
            rev("response.output_item.added", sequence_number=2, output_index=0, item=r_item),
            rev("response.reasoning_text.delta", sequence_number=3, item_id="rs_a", output_index=0, content_index=0, delta="r1"),
        ], cut=True)
        b = Engine(events=[
            rev("response.created", sequence_number=0, response={"id": "resp_2", "object": "response", "status": "in_progress"}),
            rev("response.in_progress", sequence_number=1, response={"id": "resp_2", "object": "response", "status": "in_progress"}),
            rev("response.output_item.added", sequence_number=2, output_index=0, item={
                "content": [], "id": "msg_b", "role": "assistant", "status": "in_progress", "type": "message"}),
            rev("response.content_part.added", sequence_number=3, item_id="msg_b", output_index=0, content_index=0,
                part={"type": "output_text", "text": ""}),
            rev("response.output_text.delta", sequence_number=4, item_id="msg_b", output_index=0, content_index=0, delta="ok"),
            rev("response.output_text.done", sequence_number=5, item_id="msg_b", output_index=0, content_index=0, text="ok"),
            rev("response.output_item.added", sequence_number=6, output_index=1, item=fc_item),
            rev("response.function_call_arguments.delta", sequence_number=7, item_id="fc_1", output_index=1, delta='{"k":1}'),
            rev("response.completed", sequence_number=8, response={"id": "resp_2", "object": "response", "created_at": 5,
                                                                 "status": "completed", "model": "m", "output": []}),
        ], done=False)
        status, _, data = self.front(a, b).post("/v1/responses", dict(RESP, stream=True))
        self.assertEqual(status, 200)
        out = sse(data)
        seqs = [d["sequence_number"] for _, d in out]
        self.assertEqual(seqs, list(range(len(seqs))))
        kinds = [n for n, _ in out]
        self.assertIn("response.reasoning_text.done", kinds)
        self.assertIn("response.output_text.done", kinds)
        self.assertIn("response.content_part.done", kinds)
        self.assertIn("response.function_call_arguments.done", kinds)
        first_add = kinds.index("response.output_item.added")
        self.assertLess(kinds.index("response.reasoning_text.done"),
                        kinds.index("response.output_item.added", first_add + 1))

    def test_partial_attempt0_cut_close_does_not_duplicate_done_events(self):
        ans = answers.Responses(RESP, True)
        raw_evs = [
            *resp_start(), *msg_added(0, "msg_a"), text_delta(0, "msg_a", "hi"),
            rev("response.output_text.done", item_id="msg_a", output_index=0, content_index=0, text="hi"),
        ]
        emitted = []
        for s in raw_evs:
            for block in s.strip().split("\n\n"):
                name, data = block.split("\n", 1)
                emitted += ans.feed(answers.Event(name[7:], data[6:]))
        self.assertFalse(ans.finished)
        emitted += ans.close("m")
        out = sse(("\n\n".join(emitted) + "\n\n").encode())
        kinds = [n for n, _ in out]
        self.assertEqual(kinds.count("response.output_text.done"), 1)
        self.assertEqual(kinds.count("response.content_part.done"), 1)
        self.assertEqual(kinds.count("response.output_item.done"), 1)
        self.assertEqual(kinds[-1], "response.completed")
        err = sse((ans.stream_error("bad", status=400, kind="exceed_context_size_error")[0] + "\n\n").encode())[0][1]
        self.assertEqual(err["response"]["error"], {"code": "exceed_context_size_error", "message": "bad"})
        self.assertIsInstance(err["sequence_number"], int)

    def test_attempt1_content_part_added_on_continued_reasoning_no_unmatched_done(self):
        r_a = {"id": "rs_a", "type": "reasoning", "summary": [], "content": [], "status": "in_progress"}
        r_b = {"id": "rs_b", "type": "reasoning", "summary": [], "content": [], "status": "in_progress"}
        a = Engine(events=[
            *resp_start(),
            rev("response.output_item.added", output_index=0, item=r_a),
            rev("response.reasoning_text.delta", item_id="rs_a", output_index=0, content_index=0, delta="r1 "),
        ], cut=True)
        b = Engine(events=[
            *resp_start("resp_2"),
            rev("response.output_item.added", output_index=0, item=r_b),
            rev("response.content_part.added", item_id="rs_b", output_index=0, content_index=0,
                part={"type": "reasoning_text", "text": ""}),
            rev("response.reasoning_text.delta", item_id="rs_b", output_index=0, content_index=0, delta="r2"),
            rev("response.reasoning_text.done", item_id="rs_b", output_index=0, content_index=0, text="r1 r2"),
            rev("response.output_item.done", output_index=0,
                item={"id": "rs_b", "type": "reasoning", "summary": [], "status": "completed",
                      "content": [{"type": "reasoning_text", "text": "r1 r2"}]}),
            *msg_added(1, "msg_b"),
            text_delta(1, "msg_b", "ok"),
            *resp_end(1, "msg_b", "ok", "resp_2", 1),
        ], done=False)
        status, _, data = self.front(a, b).post("/v1/responses", dict(RESP, stream=True))
        self.assertEqual(status, 200)
        out = sse(data)
        part_added = [(n, d["output_index"]) for n, d in out if n == "response.content_part.added"]
        part_done = [(n, d["output_index"]) for n, d in out if n == "response.content_part.done"]
        self.assertEqual(len(part_added), len(part_done))
        self.assertEqual([idx for _, idx in part_added], [1])
        self.assertEqual([idx for _, idx in part_done], [1])

    def test_attempt1_reasoning_item_done_without_type_stays_unfinished(self):
        ans = answers.Responses(RESP, True)
        r_a = {"id": "rs_a", "type": "reasoning", "summary": [], "content": [], "status": "in_progress"}
        r_b = {"id": "rs_b", "type": "reasoning", "summary": [], "content": [], "status": "in_progress"}

        def feed_raw(raw_list):
            for s in raw_list:
                for block in s.strip().split("\n\n"):
                    name, data = block.split("\n", 1)
                    ans.feed(answers.Event(name[7:], data[6:]))

        feed_raw([
            *resp_start(),
            rev("response.output_item.added", output_index=0, item=r_a),
            rev("response.reasoning_text.delta", item_id="rs_a", output_index=0, content_index=0, delta="r1 "),
        ])
        self.assertFalse(ans.finished)
        ans.request(1)
        feed_raw([
            *resp_start("resp_2"),
            rev("response.output_item.added", output_index=0, item=r_b),
            rev("response.reasoning_text.delta", item_id="rs_b", output_index=0, content_index=0, delta="r2"),
            rev("response.reasoning_text.done", item_id="rs_b", output_index=0, content_index=0, text="r2"),
            rev("response.output_item.done", output_index=0, item={"id": "rs_b", "status": "completed"}),
        ])
        self.assertFalse(ans.finished)

    def test_attempt1_content_part_added_on_continued_message_cut_before_part(self):
        ans = answers.Responses(RESP, True)
        emitted = []

        def feed_raw(raw_list):
            for s in raw_list:
                for block in s.strip().split("\n\n"):
                    name, data = block.split("\n", 1)
                    emitted.extend(ans.feed(answers.Event(name[7:], data[6:])))

        ans.request(0)
        feed_raw([
            rev("response.created", sequence_number=0, response={"id": "r1", "object": "response", "status": "in_progress"}),
            rev("response.output_item.added", sequence_number=1, output_index=0,
                item={"id": "m0", "type": "message", "role": "assistant", "status": "in_progress", "content": []}),
        ])
        ans.request(1)
        feed_raw([
            rev("response.output_item.added", sequence_number=0, output_index=0,
                item={"id": "m1", "type": "message", "role": "assistant", "status": "in_progress", "content": []}),
            rev("response.content_part.added", sequence_number=1, output_index=0, item_id="m1", content_index=0,
                part={"type": "output_text", "text": ""}),
            rev("response.output_text.delta", sequence_number=2, output_index=0, item_id="m1", content_index=0, delta="hi"),
            rev("response.completed", sequence_number=3, response={"id": "r2", "object": "response", "status": "completed"}),
        ])
        out = sse(("\n\n".join(emitted) + "\n\n").encode())
        kinds = [n for n, _ in out]
        self.assertEqual(kinds.count("response.content_part.added"), 1)
        self.assertEqual(kinds.count("response.content_part.done"), 1)
        added_part = next(d for n, d in out if n == "response.content_part.added")
        self.assertEqual((added_part["output_index"], added_part["item_id"]), (0, "m0"))
        self.assertEqual([d["sequence_number"] for _, d in out], list(range(len(out))))
        self.assertEqual(out[-1][1]["response"]["output"][0]["content"][0]["text"], "hi")

    def test_close_after_message_cut_before_content_part_added_omits_unpaired_done(self):
        ans = answers.Responses(RESP, True)
        emitted = []

        def feed_raw(raw_list):
            for s in raw_list:
                for block in s.strip().split("\n\n"):
                    name, data = block.split("\n", 1)
                    emitted.extend(ans.feed(answers.Event(name[7:], data[6:])))

        ans.request(0)
        feed_raw([
            rev("response.created", sequence_number=0, response={"id": "r1", "object": "response", "status": "in_progress"}),
            rev("response.output_item.added", sequence_number=1, output_index=0,
                item={"id": "m0", "type": "message", "role": "assistant", "status": "in_progress", "content": []}),
        ])
        ans.request(1)
        feed_raw([
            rev("response.output_item.added", sequence_number=0, output_index=0,
                item={"id": "m1", "type": "message", "role": "assistant", "status": "in_progress", "content": []}),
        ])
        emitted.extend(ans.close("m"))
        out = sse(("\n\n".join(emitted) + "\n\n").encode())
        kinds = [n for n, _ in out]
        self.assertEqual(kinds.count("response.content_part.added"), 0)
        self.assertEqual(kinds.count("response.content_part.done"), 0)
        self.assertEqual(kinds.count("response.output_item.done"), 1)
        self.assertEqual(kinds[-1], "response.completed")
        self.assertEqual([d["sequence_number"] for _, d in out], list(range(len(out))))

    def test_per_item_done_does_not_mark_finished_only_terminal_events_do(self):
        for terminal in ("response.completed", "response.incomplete", "response.failed"):
            ans = answers.Responses(RESP, True)
            part = {"type": "output_text", "annotations": [], "logprobs": [], "text": "hi"}
            item = {"type": "message", "status": "completed", "id": "msg_a", "content": [part], "role": "assistant"}
            fc = {"id": "fc_1", "arguments": "", "call_id": "call_1", "name": "ls",
                  "type": "function_call", "status": "in_progress"}
            fc_done = {**fc, "arguments": "{}", "status": "completed"}
            for raw in (
                *resp_start(), *msg_added(0, "msg_a"), text_delta(0, "msg_a", "hi"),
                rev("response.output_text.done", item_id="msg_a", output_index=0, content_index=0, text="hi"),
                rev("response.content_part.done", item_id="msg_a", output_index=0, content_index=0, part=part),
                rev("response.output_item.done", output_index=0, item=item),
                rev("response.output_item.added", output_index=1, item=fc),
                rev("response.function_call_arguments.delta", delta="{}", item_id="fc_1", output_index=1),
                rev("response.function_call_arguments.done", arguments="{}", item_id="fc_1", output_index=1),
                rev("response.output_item.done", output_index=1, item=fc_done),
            ):
                for block in raw.strip().split("\n\n"):
                    name, data = block.split("\n", 1)
                    ans.feed(answers.Event(name[7:], data[6:]))
                self.assertFalse(ans.finished, f"{terminal}: prematurely finished on {raw}")
            payload = {"id": "resp_1", "object": "response", "status": terminal.split(".")[1]}
            if terminal == "response.failed":
                payload["error"] = {"code": "server_error", "message": "boom"}
            ans.feed(answers.Event(terminal, json.dumps({"type": terminal, "response": payload})))
            self.assertTrue(ans.finished)
            self.assertTrue(ans.done)

        # Non-streaming response.failed sets failure cleanly
        ans_w = answers.Responses(RESP, False)
        ans_w.feed(answers.Event("response.failed", json.dumps({
            "type": "response.failed",
            "response": {"id": "resp_1", "status": "failed", "error": {"code": "server_error", "message": "boom"}},
        })))
        self.assertTrue(ans_w.finished)
        self.assertTrue(ans_w.done)
        self.assertEqual(ans_w.failure[0], 500)
        self.assertEqual(ans_w.failure[1]["error"]["message"], "boom")

    def test_move_between_function_call_args_done_and_item_done_recovers_parallel_calls(self):
        fc_cut = {"id": "fc_cut", "arguments": "", "call_id": "call_cut", "name": "ls",
                  "type": "function_call", "status": "in_progress"}
        fc1 = {"id": "fc_1", "arguments": "", "call_id": "call_1", "name": "ls",
               "type": "function_call", "status": "in_progress"}
        fc1_done = {**fc1, "arguments": '{"p":"a"}', "status": "completed"}
        fc2 = {"id": "fc_2", "arguments": "", "call_id": "call_2", "name": "cat",
               "type": "function_call", "status": "in_progress"}
        fc2_done = {**fc2, "arguments": '{"p":"b"}', "status": "completed"}
        a = Engine(events=[
            rev("response.created", sequence_number=0, response={"id": "resp_1", "object": "response", "status": "in_progress"}),
            rev("response.in_progress", sequence_number=1, response={"id": "resp_1", "object": "response", "status": "in_progress"}),
            rev("response.output_item.added", sequence_number=2, output_index=0, item=fc_cut),
            rev("response.function_call_arguments.delta", sequence_number=3, delta='{"p":"a"}', item_id="fc_cut", output_index=0),
            rev("response.function_call_arguments.done", sequence_number=4, arguments='{"p":"a"}', item_id="fc_cut", output_index=0),
        ], cut=True)
        b = Engine(events=[
            rev("response.created", sequence_number=0, response={"id": "resp_2", "object": "response", "status": "in_progress"}),
            rev("response.in_progress", sequence_number=1, response={"id": "resp_2", "object": "response", "status": "in_progress"}),
            rev("response.output_item.added", sequence_number=2, output_index=0, item=fc1),
            rev("response.function_call_arguments.delta", sequence_number=3, delta='{"p":"a"}', item_id="fc_1", output_index=0),
            rev("response.function_call_arguments.done", sequence_number=4, arguments='{"p":"a"}', item_id="fc_1", output_index=0),
            rev("response.output_item.done", sequence_number=5, output_index=0, item=fc1_done),
            rev("response.output_item.added", sequence_number=6, output_index=1, item=fc2),
            rev("response.function_call_arguments.delta", sequence_number=7, delta='{"p":"b"}', item_id="fc_2", output_index=1),
            rev("response.function_call_arguments.done", sequence_number=8, arguments='{"p":"b"}', item_id="fc_2", output_index=1),
            rev("response.output_item.done", sequence_number=9, output_index=1, item=fc2_done),
            rev("response.completed", sequence_number=10, response={
                "id": "resp_2", "object": "response", "created_at": 5, "status": "completed",
                "model": "m", "output": [fc1_done, fc2_done]}),
        ], done=False)
        status, _, data = self.front(a, b).post("/v1/responses", dict(RESP, stream=True))
        self.assertEqual(status, 200)
        self.assertEqual(len(b.calls), 1)
        out = sse(data)
        self.assertEqual([d["sequence_number"] for _, d in out], list(range(len(out))))
        self.assertEqual([o["id"] for o in out[-1][1]["response"]["output"]], ["fc_1", "fc_2"])

    def test_move_after_message_item_done_continues_into_next_item(self):
        part = {"type": "output_text", "annotations": [], "logprobs": [], "text": "Checking."}
        item = {"type": "message", "status": "completed", "id": "msg_a", "content": [part], "role": "assistant"}
        fc = {"id": "fc_b", "arguments": "", "call_id": "call_b", "name": "ls",
              "type": "function_call", "status": "in_progress"}
        fc_done = {**fc, "arguments": '{"p":"."}', "status": "completed"}
        a = Engine(events=[
            *resp_start(), *msg_added(0, "msg_a"), text_delta(0, "msg_a", "Checking."),
            rev("response.output_text.done", item_id="msg_a", output_index=0, content_index=0, text="Checking."),
            rev("response.content_part.done", item_id="msg_a", output_index=0, content_index=0, part=part),
            rev("response.output_item.done", output_index=0, item=item),
        ], cut=True)
        b = Engine(events=[
            *resp_start("resp_2"),
            rev("response.output_item.added", output_index=0, item=fc),
            rev("response.function_call_arguments.delta", delta='{"p":"."}', item_id="fc_b", output_index=0),
            rev("response.function_call_arguments.done", arguments='{"p":"."}', item_id="fc_b", output_index=0),
            rev("response.output_item.done", output_index=0, item=fc_done),
            rev("response.completed", response={"id": "resp_2", "object": "response", "created_at": 5,
                                                "status": "completed", "model": "m", "output": [fc_done]}),
        ], done=False)
        status, _, data = self.front(a, b).post("/v1/responses", dict(RESP, stream=True))
        self.assertEqual(status, 200)
        self.assertEqual(len(b.calls), 1)
        out = sse(data)
        self.assertEqual([o["id"] for o in out[-1][1]["response"]["output"]], ["msg_a", "fc_b"])

    def test_close_length_emits_response_incomplete(self):
        a = Engine(events=[*resp_start(), *msg_added(0, "msg_a"), *[text_delta(0, "msg_a", f"{i} ") for i in range(50)]],
                   cut=True)
        b = Engine(events=[], paths={"/v1/responses/input_tokens": {"object": "response.input_tokens", "input_tokens": 12}})
        status, _, data = self.front(a, b).post("/v1/responses", dict(RESP, stream=True))
        self.assertEqual(status, 200)
        name, d = sse(data)[-1]
        self.assertEqual(name, "response.incomplete")
        self.assertEqual(d["type"], "response.incomplete")
        self.assertEqual(d["response"]["status"], "incomplete")
        self.assertEqual(d["response"]["incomplete_details"], {"reason": "max_output_tokens"})

    def test_error_null_ignored_in_responses_feed(self):
        ans = answers.Responses(RESP, True)
        payload = {"type": "response.created", "sequence_number": 0, "error": None,
                   "response": {"id": "resp_1", "object": "response", "status": "in_progress"}}
        out = ans.feed(answers.Event(None, json.dumps(payload)))
        self.assertFalse(ans.done)
        self.assertEqual(len(out), 1)
        self.assertEqual(ans.resp["id"], "resp_1")


class PassTest(FrontCase):
    def test_rerank_and_input_tokens(self):
        for path in ("/v1/rerank", "/rerank", "/v1/responses/input_tokens"):
            e = Engine(whole={"results": []})
            status, _, data = self.front(e).post(path, {"model": "m", "query": "q", "documents": ["a"]})
            self.assertEqual((status, e.calls[0][0]), (200, path))


class AdversarialEdgeTest(FrontCase):
    def test_chat_tool_calls_null_index_does_not_crash_whole(self):
        ans = answers.Chat(ASK, False)
        c1 = {"index": 0, "id": "c1", "function": {"name": "a", "arguments": "{}"}}
        c2 = {"index": None, "id": "c2", "function": {"name": "b", "arguments": "{}"}}
        for payload in (chunk(tool=c1), chunk(tool=c2), chunk(finish="tool_calls")):
            self.assertEqual(ans.feed(answers.Event(None, json.dumps(payload))), [])
        whole = ans.whole("m")
        tcs = whole["choices"][0]["message"]["tool_calls"]
        self.assertEqual([(tc["id"], tc["function"]["name"]) for tc in tcs], [("c1", "a"), ("c2", "b")])

    def test_messages_whole_malformed_and_nondict_tool_json_returns_empty_input(self):
        ans = answers.Messages(MSG, False)
        for s in (
            msg_start(),
            block_start(0, "tool_use", id="tu1", name="f1"),
            block_delta(0, "input_json_delta", "{not json"),
            block_stop(0),
            block_start(1, "tool_use", id="tu2", name="f2"),
            block_delta(1, "input_json_delta", "[1, 2]"),
            block_stop(1),
            *msg_end(2, "tool_use"),
        ):
            for block in s.strip().split("\n\n"):
                name, data = block.split("\n", 1)
                ans.feed(answers.Event(name[7:], data[6:]))
        self.assertEqual(
            ans.whole("m")["content"],
            [
                {"type": "tool_use", "id": "tu1", "name": "f1", "input": {}},
                {"type": "tool_use", "id": "tu2", "name": "f2", "input": {}},
            ],
        )

    def test_messages_non_streaming_sse_error_sets_failure(self):
        ans = answers.Messages(MSG, False)
        err = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
        self.assertEqual(ans.feed(answers.Event("error", json.dumps(err))), [])
        self.assertTrue(ans.done)
        self.assertEqual(ans.failure, (500, err))

        ans2 = answers.Messages(MSG, False)
        self.assertEqual(ans2.feed(answers.Event("error", json.dumps({"message": "oops"}))), [])
        self.assertTrue(ans2.done)
        self.assertEqual(ans2.failure[0], 500)
        self.assertEqual(ans2.failure[1]["error"]["message"], "oops")

    def test_responses_assistant_prefill_stripping_and_multi_item_continuation(self):
        body = {
            "model": "m",
            "input": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "type": "message",
                    "content": [
                        {"type": "input_text", "text": "Pre1 "},
                        {"type": "output_text", "text": "Pre2 "},
                    ],
                },
            ],
        }
        ans = answers.Responses(body, False)
        self.assertEqual(ans.pre_text, "Pre1 Pre2 ")
        self.assertEqual(len(ans.items), 1)
        for raw in (
            *resp_start(),
            rev("response.output_item.added", output_index=0,
                item={"id": "rs_1", "type": "reasoning", "summary": [], "content": [], "status": "in_progress"}),
            rev("response.reasoning_text.delta", item_id="rs_1", output_index=0, content_index=0, delta="think"),
            *msg_added(1, "msg_1"),
            text_delta(1, "msg_1", "body"),
        ):
            for block in raw.strip().split("\n\n"):
                name, data = block.split("\n", 1)
                ans.feed(answers.Event(name[7:], data[6:]))
        req = ans.request(1)
        self.assertEqual(
            req["input"][1:],
            [
                {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "think"}]},
                {"type": "message", "role": "assistant",
                 "content": [{"type": "output_text", "text": "Pre1 Pre2 body"}]},
            ],
        )


if __name__ == "__main__":
    unittest.main()
