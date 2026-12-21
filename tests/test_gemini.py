"""Google Gemini REST API in front of lodger (/v1beta/models/...): request/response translation, streaming
(SSE and JSON array), mid-answer move continuations, tools, vision, thinking, countTokens, embedContent, and auth."""
import base64
import http.client
import json
import struct
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

from lodger import gemini, serve

KEY = "gem-secret"


def chunk(text=None, think=None, finish=None, tool=None, cid="chatcmpl-1", **extra):
    delta = {}
    if text is not None:
        delta["content"] = text
    if think is not None:
        delta["reasoning_content"] = think
    if tool is not None:
        delta["tool_calls"] = [tool]
    return {"id": cid, "object": "chat.completion.chunk", "created": 1, "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}


class Engine:
    """Fake llama-server for Gemini tests."""

    def __init__(self, lines=(), cut=False, done=True, whole=None, status=200, where="processor"):
        self.lines, self.cut, self.done, self.whole, self.status = list(lines), cut, done, whole, status
        self.where, self.dead, self.calls = where, False, []
        self.stopping, self.wd = False, SimpleNamespace(reason=None)
        eng = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                eng.calls.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                if eng.whole is not None:
                    body = json.dumps(eng.whole).encode()
                    self.send_response(eng.status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    return self.wfile.write(body)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for c in eng.lines:
                    self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
                    self.wfile.flush()
                if eng.cut:
                    eng.dead = True
                elif eng.done:
                    self.wfile.write(b"data: [DONE]\n\n")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def auth(self):
        return {}

    def alive(self):
        return not self.dead

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class Front:
    """lodger's handler in front of fake engines."""

    def __init__(self, engines, key=None, entry=None):
        self.engines, self.engine, self.waits = list(engines), None, 0
        self.entry = entry or SimpleNamespace(name="m", path="/nowhere/m.gguf", skip=None, ctx=8192,
                                              reasoning=True, settings={})
        self.asleep, self.ready, self.active, self.last_used, self.why = False, True, 0, 0, "ready"
        self.cv, self.force_off_card = threading.Condition(), False
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(self, key, ollama_api=True))
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def available(self):
        return [self.entry]

    def status(self):
        return {"ready": True}

    def find(self, name):
        return self.entry if name in (None, "", "m", "models/m") else None

    def cooling(self, entry):
        return None

    def loaded(self):
        return (self.entry, 0, None) if self.engine else None

    def wait_engine(self, entry, limit=None, ping=None, turn=None):
        self.waits += 1
        self.engine = self.engines.pop(0) if self.engines else None
        return self.engine

    def using(self, e):
        class Ctx:
            def __enter__(self_c):
                return e

            def __exit__(self_c, *args):
                pass
        return Ctx()

    def release(self, e):
        pass

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def call(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    hdrs = {"Host": f"127.0.0.1:{port}", **(headers or {})}
    raw = json.dumps(body).encode() if body is not None else None
    if raw is not None:
        hdrs["Content-Type"] = "application/json"
    c.request(method, path, raw, hdrs)
    r = c.getresponse()
    data = r.read()
    ct = r.getheader("Content-Type")
    c.close()
    return r.status, ct, data


def png_b64():
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    chunk_bytes = struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + b"\x00\x00\x00\x00"
    return base64.b64encode(sig + chunk_bytes).decode()


class GeminiApiTest(unittest.TestCase):
    def test_list_and_get_models(self):
        front = Front([])
        self.addCleanup(front.close)
        code, _, raw = call(front.port, "GET", "/v1beta/models")
        self.assertEqual(code, 200)
        models = json.loads(raw)["models"]
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]["name"], "models/m")
        self.assertEqual(models[0]["inputTokenLimit"], 8192)
        self.assertIn("generateContent", models[0]["supportedGenerationMethods"])

        code, _, raw = call(front.port, "GET", "/v1beta/models/m")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["baseModelId"], "m")

        code, _, raw = call(front.port, "GET", "/v1beta/models/nope")
        self.assertEqual(code, 404)
        err = json.loads(raw)["error"]
        self.assertEqual(err["status"], "NOT_FOUND")

    def test_generate_content_whole_and_continuation(self):
        e1 = Engine([chunk(think="plan "), chunk("One "), chunk("two ")], cut=True)
        e2 = Engine([chunk("three"), chunk(finish="stop", usage={"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13})])
        self.addCleanup(e1.close)
        self.addCleanup(e2.close)
        front = Front([e1, e2])
        self.addCleanup(front.close)

        body = {
            "systemInstruction": {"parts": [{"text": "Be concise."}]},
            "contents": [{"role": "user", "parts": [{"text": "Count to three"}]}],
            "generationConfig": {"temperature": 0.2, "maxOutputTokens": 64, "stopSequences": ["END"]},
        }
        code, _, raw = call(front.port, "POST", "/v1beta/models/m:generateContent", body)
        self.assertEqual(code, 200)
        d = json.loads(raw)
        cand = d["candidates"][0]
        self.assertEqual(cand["finishReason"], "STOP")
        self.assertEqual(cand["content"]["parts"], [
            {"text": "plan ", "thought": True},
            {"text": "One two three"},
        ])
        self.assertEqual(d["usageMetadata"]["promptTokenCount"], 9)
        self.assertEqual(d["usageMetadata"]["candidatesTokenCount"], 4)
        self.assertEqual(e1.calls[0][1]["messages"][0], {"role": "system", "content": "Be concise."})
        self.assertEqual(e1.calls[0][1]["max_tokens"], 64)
        self.assertEqual(e1.calls[0][1]["stop"], ["END"])

    def test_stream_sse_and_move_continuation(self):
        e1 = Engine([chunk("Hello "), chunk("world")], cut=True)
        e2 = Engine([chunk("!"), chunk(finish="stop", usage={"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11})])
        self.addCleanup(e1.close)
        self.addCleanup(e2.close)
        front = Front([e1, e2])
        self.addCleanup(front.close)

        code, ct, raw = call(front.port, "POST", "/v1beta/models/m:streamGenerateContent?alt=sse",
                            {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]})
        self.assertEqual(code, 200)
        self.assertTrue(ct.startswith("text/event-stream"))
        events = [json.loads(line[6:]) for line in raw.decode().splitlines() if line.startswith("data: ")]
        texts = "".join(p["text"] for ev in events for p in ev["candidates"][0]["content"]["parts"] if "text" in p)
        self.assertEqual(texts, "Hello world!")
        self.assertEqual(events[-1]["candidates"][0]["finishReason"], "STOP")
        self.assertEqual(events[-1]["usageMetadata"]["candidatesTokenCount"], 3)

    def test_stream_json_array_mode(self):
        e1 = Engine([chunk("Hi"), chunk("!") , chunk(finish="stop", usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5})])
        self.addCleanup(e1.close)
        front = Front([e1])
        self.addCleanup(front.close)

        code, ct, raw = call(front.port, "POST", "/v1beta/models/m:streamGenerateContent",
                            {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]})
        self.assertEqual(code, 200)
        self.assertEqual(ct, "application/json")
        arr = json.loads(raw)
        self.assertIsInstance(arr, list)
        self.assertEqual("".join(p["text"] for x in arr for p in x["candidates"][0]["content"]["parts"]), "Hi!")
        self.assertEqual(arr[-1]["candidates"][0]["finishReason"], "STOP")

    def test_tools_schema_normalization_and_round_trip(self):
        e1 = Engine([
            chunk(tool={"index": 0, "id": "call_1", "function": {"name": "get_weather", "arguments": '{"city":'}}),
            chunk(tool={"index": 0, "function": {"arguments": '"Boston"}'}}),
            chunk(finish="tool_calls", usage={"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}),
        ])
        self.addCleanup(e1.close)
        front = Front([e1])
        self.addCleanup(front.close)

        req = {
            "contents": [
                {"role": "user", "parts": [{"text": "Weather?"}]},
                {"role": "model", "parts": [{"functionCall": {"name": "ping", "args": {"ok": True}}}]},
                {"role": "user", "parts": [{"functionResponse": {"name": "ping", "response": {"pong": 1}}}]},
            ],
            "tools": [{"functionDeclarations": [{
                "name": "get_weather",
                "description": "Get city weather",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"city": {"type": "STRING", "nullable": False}},
                    "required": ["city"],
                },
            }]}],
            "toolConfig": {"functionCallingConfig": {"mode": "ANY"}},
        }
        code, _, raw = call(front.port, "POST", "/v1beta/models/m:generateContent", req)
        self.assertEqual(code, 200)
        d = json.loads(raw)
        self.assertEqual(d["candidates"][0]["content"]["parts"], [
            {"functionCall": {"name": "get_weather", "args": {"city": "Boston"}, "id": "call_1"}},
        ])
        sent = e1.calls[0][1]
        self.assertEqual(sent["tools"][0]["function"]["parameters"], {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        })
        self.assertEqual(sent["tool_choice"], "required")
        self.assertEqual(sent["messages"][2]["role"], "tool")
        self.assertEqual(sent["messages"][2]["tool_call_id"], sent["messages"][1]["tool_calls"][0]["id"])

    def test_vision_structured_and_thinking_config(self):
        e1 = Engine([chunk(think="secret", finish="stop"), chunk('{"a":1}', finish="stop")])
        self.addCleanup(e1.close)
        front = Front([e1])
        self.addCleanup(front.close)

        req = {
            "contents": [{"role": "user", "parts": [
                {"text": "Read"},
                {"inlineData": {"mimeType": "image/png", "data": png_b64()}},
            ]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": {"type": "OBJECT", "properties": {"a": {"type": "INTEGER"}}},
                "thinkingConfig": {"includeThoughts": False, "thinkingBudget": 0},
            },
        }
        code, _, raw = call(front.port, "POST", "/v1beta/models/m:generateContent", req)
        self.assertEqual(code, 200)
        d = json.loads(raw)
        # includeThoughts=False omits thought parts
        self.assertEqual(d["candidates"][0]["content"]["parts"], [{"text": '{"a":1}'}])
        sent = e1.calls[0][1]
        self.assertEqual(sent["messages"][0]["content"][1]["type"], "image_url")
        self.assertEqual(sent["response_format"]["json_schema"]["schema"], {
            "type": "object", "properties": {"a": {"type": "integer"}},
        })
        self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(sent["reasoning_budget"], 0)

        code, _, raw = call(front.port, "POST", "/v1beta/models/m:generateContent",
                            {"contents": [{"role": "user", "parts": [{"inlineData": {"mimeType": "image/png", "data": "!!!"}}]}]})
        self.assertEqual(code, 400)
        self.assertEqual(json.loads(raw)["error"]["status"], "INVALID_ARGUMENT")

    def test_count_tokens_and_embeddings(self):
        e_tok = Engine(whole={"tokens": [1, 2, 3, 4, 5]})
        e_emb = Engine(whole={"data": [{"index": 0, "embedding": [0.1, 0.2]}, {"index": 1, "embedding": [0.3, 0.4]}]})
        self.addCleanup(e_tok.close)
        self.addCleanup(e_emb.close)
        front = Front([e_tok, e_emb, e_emb])
        self.addCleanup(front.close)

        code, _, raw = call(front.port, "POST", "/v1beta/models/m:countTokens", {
            "generateContentRequest": {
                "systemInstruction": {"parts": [{"text": "sys"}]},
                "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
            },
        })
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw), {"totalTokens": 5})
        self.assertIn("/tokenize", [p for p, _ in e_tok.calls])

        code, _, raw = call(front.port, "POST", "/v1beta/models/m:embedContent", {
            "content": {"parts": [{"text": "hello"}]}, "outputDimensionality": 2,
        })
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw), {"embedding": {"values": [0.1, 0.2]}})

        code, _, raw = call(front.port, "POST", "/v1beta/models/m:batchEmbedContents", {
            "requests": [{"content": {"parts": [{"text": "a"}]}}, {"content": {"parts": [{"text": "b"}]}}],
        })
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw), {"embeddings": [{"values": [0.1, 0.2]}, {"values": [0.3, 0.4]}]})

    def test_mid_answer_tool_call_move_recovers_and_missing_engine_errors(self):
        # Mid-tool-call move with a follow-up engine recovers seamlessly (buffered partial call discarded)
        e1 = Engine([chunk("hi "), chunk(tool={"index": 0, "id": "c_cut",
                                               "function": {"name": "ping", "arguments": '{"a":'}})], cut=True)
        e2 = Engine([chunk(tool={"index": 0, "id": "c_ok",
                                 "function": {"name": "ping", "arguments": '{"a": 1}'}}),
                     chunk(finish="tool_calls", usage={"prompt_tokens": 6, "completion_tokens": 2, "total_tokens": 8})])
        self.addCleanup(e1.close)
        self.addCleanup(e2.close)
        front = Front([e1, e2])
        self.addCleanup(front.close)

        code, _, raw = call(front.port, "POST", "/v1beta/models/m:streamGenerateContent?alt=sse",
                            {"contents": [{"role": "user", "parts": [{"text": "call"}]}]})
        self.assertEqual(code, 200)
        events = [json.loads(line[6:]) for line in raw.decode().splitlines() if line.startswith("data: ")]
        self.assertTrue(all("error" not in ev for ev in events))
        parts = [p for ev in events for p in ev["candidates"][0]["content"]["parts"]]
        self.assertEqual(parts, [{"text": "hi "}, {"functionCall": {"name": "ping", "args": {"a": 1}, "id": "c_ok"}}])

        # Move after stream started with no replacement engine returns Gemini SSE UNAVAILABLE error
        e_only = Engine([chunk("hi "), chunk(tool={"index": 0, "id": "c1",
                                                   "function": {"name": "ping", "arguments": '{"a":'}})], cut=True)
        self.addCleanup(e_only.close)
        front_only = Front([e_only])
        self.addCleanup(front_only.close)
        code, _, raw = call(front_only.port, "POST", "/v1beta/models/m:streamGenerateContent?alt=sse",
                            {"contents": [{"role": "user", "parts": [{"text": "call"}]}]})
        self.assertEqual(code, 200)
        events = [json.loads(line[6:]) for line in raw.decode().splitlines() if line.startswith("data: ")]
        self.assertEqual(events[-1]["error"]["status"], "UNAVAILABLE")

        # Move before any output with no replacement engine returns HTTP 503 UNAVAILABLE
        e3 = Engine([chunk(tool={"index": 0, "id": "c1", "function": {"name": "ping", "arguments": '{"a":'}})], cut=True)
        self.addCleanup(e3.close)
        front2 = Front([e3])
        self.addCleanup(front2.close)
        code, _, raw = call(front2.port, "POST", "/v1beta/models/m:streamGenerateContent?alt=sse",
                            {"contents": [{"role": "user", "parts": [{"text": "call"}]}]})
        self.assertEqual(code, 503)
        self.assertEqual(json.loads(raw)["error"]["status"], "UNAVAILABLE")

    def test_ping_bytes_sse_vs_json_array(self):
        self.assertEqual(gemini.Answer("stream", "m", wire="sse").ping_bytes(), b":\n\n")
        self.assertEqual(gemini.Answer("stream", "m", wire="json_array").ping_bytes(), b"")
        self.assertEqual(gemini.Answer("generate", "m", wire="json").ping_bytes(), b"")

    def test_usage_metadata_thoughts_and_cached_tokens(self):
        usage = {
            "prompt_tokens": 100,
            "completion_tokens": 40,
            "total_tokens": 140,
            "completion_tokens_details": {"reasoning_tokens": 17},
            "prompt_tokens_details": {"cached_tokens": 64},
        }
        e1 = Engine([chunk(think="plan "), chunk("ok"), chunk(finish="stop", usage=usage)])
        e2 = Engine([chunk(think="plan "), chunk("ok"), chunk(finish="stop", usage=usage)])
        self.addCleanup(e1.close)
        self.addCleanup(e2.close)
        front = Front([e1, e2])
        self.addCleanup(front.close)

        code, _, raw = call(front.port, "POST", "/v1beta/models/m:generateContent",
                            {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]})
        self.assertEqual(code, 200)
        um = json.loads(raw)["usageMetadata"]
        self.assertEqual(um["thoughtsTokenCount"], 17)
        self.assertEqual(um["cachedContentTokenCount"], 64)

        code, _, raw = call(front.port, "POST", "/v1beta/models/m:streamGenerateContent?alt=sse",
                            {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]})
        self.assertEqual(code, 200)
        events = [json.loads(line[6:]) for line in raw.decode().splitlines() if line.startswith("data: ")]
        um_s = events[-1]["usageMetadata"]
        self.assertEqual(um_s["thoughtsTokenCount"], 17)
        self.assertEqual(um_s["cachedContentTokenCount"], 64)

        # Zero counts are omitted
        meta_zero = gemini._usage_metadata({
            "prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12,
            "completion_tokens_details": {"reasoning_tokens": 0},
            "prompt_tokens_details": {"cached_tokens": 0},
        })
        self.assertNotIn("thoughtsTokenCount", meta_zero)
        self.assertNotIn("cachedContentTokenCount", meta_zero)

    def test_allowed_function_names_filtering(self):
        decls = [
            {"name": "alpha", "description": "A"},
            {"name": "beta", "description": "B"},
            {"name": "gamma", "description": "C"},
        ]
        base = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                "tools": [{"functionDeclarations": decls}]}

        _, req_any, _ = gemini.request("generateContent", {
            **base,
            "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["beta"]}},
        }, "m")
        self.assertEqual(req_any["tool_choice"], "required")
        self.assertEqual([t["function"]["name"] for t in req_any["tools"]], ["beta"])

        _, req_auto, _ = gemini.request("generateContent", {
            **base,
            "toolConfig": {"functionCallingConfig": {"mode": "AUTO", "allowedFunctionNames": ["alpha", "gamma"]}},
        }, "m")
        self.assertEqual(req_auto["tool_choice"], "auto")
        self.assertEqual([t["function"]["name"] for t in req_auto["tools"]], ["alpha", "gamma"])

        _, req_none, _ = gemini.request("generateContent", {
            **base,
            "toolConfig": {"functionCallingConfig": {"mode": "NONE", "allowedFunctionNames": ["alpha"]}},
        }, "m")
        self.assertEqual(req_none["tool_choice"], "none")
        self.assertEqual([t["function"]["name"] for t in req_none["tools"]], ["alpha", "beta", "gamma"])

        with self.assertRaises(ValueError):
            gemini.request("generateContent", {
                **base,
                "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": "beta"}},
            }, "m")

    def test_inline_data_mime_validation(self):
        front = Front([])
        self.addCleanup(front.close)
        pdf_b64 = base64.b64encode(b"%PDF-1.4\n").decode()
        wav_b64 = base64.b64encode(b"RIFF\x00\x00\x00\x00WAVE").decode()
        for bad_mime, payload in (("application/pdf", pdf_b64), ("audio/wav", wav_b64),
                                  ("video/mp4", pdf_b64), ("image/", png_b64())):
            code, _, raw = call(front.port, "POST", "/v1beta/models/m:generateContent", {
                "contents": [{"role": "user", "parts": [{"inlineData": {"mimeType": bad_mime, "data": payload}}]}],
            })
            self.assertEqual(code, 400, bad_mime)
            self.assertEqual(json.loads(raw)["error"]["status"], "INVALID_ARGUMENT")

        _, req, _ = gemini.request("generateContent", {
            "contents": [{"role": "user", "parts": [{"inlineData": {"mimeType": "image/jpeg", "data": png_b64()}}]}],
        }, "m")
        self.assertTrue(req["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_count_tokens_messages_and_helpers(self):
        body = {
            "generateContentRequest": {
                "systemInstruction": {"parts": [{"text": "Be concise."}]},
                "contents": [{"role": "user", "parts": [{"text": "Check weather"}]}],
                "tools": [{"functionDeclarations": [
                    {"name": "weather", "description": "Get weather",
                     "parameters": {"type": "OBJECT", "properties": {"city": {"type": "STRING"}}}},
                    {"name": "unused", "description": "Unused"},
                ]}],
                "toolConfig": {"functionCallingConfig": {"mode": "AUTO", "allowedFunctionNames": ["weather"]}},
            },
        }
        payload = gemini.count_tokens_messages(body)
        self.assertEqual(payload["messages"], [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Check weather"},
        ])
        self.assertEqual([t["function"]["name"] for t in payload["tools"]], ["weather"])
        self.assertEqual(payload["tools"][0]["function"]["parameters"],
                         {"type": "object", "properties": {"city": {"type": "string"}}})
        self.assertNotIn("tool_choice", payload)
        self.assertIsNone(gemini.count_tokens_messages({"contents": []}))
        self.assertEqual(gemini.count_tokens_text(body), "Be concise.\nCheck weather")
        self.assertEqual(gemini.count_tokens_response(7), {"totalTokens": 7})
        self.assertEqual(gemini.count_tokens_response({"tokens": [1, 2, 3]}), {"totalTokens": 3})

    def test_auth_headers_query_key_and_gemini_error_shape(self):
        e1 = Engine([chunk("ok", finish="stop")])
        self.addCleanup(e1.close)
        front = Front([e1, e1], key=KEY)
        self.addCleanup(front.close)

        code, _, raw = call(front.port, "GET", "/v1beta/models")
        self.assertEqual(code, 401)
        self.assertEqual(json.loads(raw)["error"]["status"], "UNAUTHENTICATED")

        code, _, _ = call(front.port, "GET", "/v1beta/models", headers={"X-Goog-Api-Key": KEY})
        self.assertEqual(code, 200)

        code, _, _ = call(front.port, "POST", f"/v1beta/models/m:generateContent?key={KEY}",
                          {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]})
        self.assertEqual(code, 200)

        code, _, raw = call(front.port, "GET", "/v1beta/models",
                            headers={"X-Goog-Api-Key": KEY, "Origin": "https://evil.example"})
        self.assertEqual(code, 403)
        self.assertEqual(json.loads(raw)["error"]["status"], "PERMISSION_DENIED")

    def test_normalize_schema_nullable_and_type_unspecified(self):
        schema = {
            "type": "OBJECT",
            "properties": {
                "nullable": {"type": "BOOLEAN"},
                "label": {"type": "STRING", "nullable": True},
                "strict": {"type": "INTEGER", "nullable": False},
                "multi": {"type": ["STRING", "INTEGER"], "nullable": True},
                "already_null": {"type": ["STRING", "NULL"], "nullable": True},
                "any_val": {"type": "TYPE_UNSPECIFIED", "description": "anything"},
                "union": {"anyOf": [{"type": "STRING"}, {"type": "INTEGER"}], "nullable": True},
                "ref_opt": {"$ref": "#/$defs/nullable", "nullable": True},
                "with_default": {"type": "OBJECT", "default": {"nullable": True, "type": "STRING"}},
            },
            "$defs": {
                "nullable": {"type": "STRING"},
            },
            "required": ["nullable"],
        }
        got = gemini.normalize_schema(schema)
        self.assertEqual(got, {
            "type": "object",
            "properties": {
                "nullable": {"type": "boolean"},
                "label": {"type": ["string", "null"]},
                "strict": {"type": "integer"},
                "multi": {"type": ["string", "integer", "null"]},
                "already_null": {"type": ["string", "null"]},
                "any_val": {"description": "anything"},
                "union": {"anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "null"}]},
                "ref_opt": {"anyOf": [{"$ref": "#/$defs/nullable"}, {"type": "null"}]},
                "with_default": {"type": "object", "default": {"nullable": True, "type": "STRING"}},
            },
            "$defs": {
                "nullable": {"type": "string"},
            },
            "required": ["nullable"],
        })
        self.assertEqual(gemini.normalize_schema({"type": "TYPE_UNSPECIFIED"}), {})
        self.assertEqual(gemini.normalize_schema({"type": ["TYPE_UNSPECIFIED"]}), {})

    def test_contents_to_messages_resets_tool_ids_per_model_turn(self):
        contents = [
            {"role": "user", "parts": [{"text": "call both"}]},
            {"role": "model", "parts": [
                {"functionCall": {"name": "foo", "args": {}}},
                {"functionCall": {"name": "bar", "args": {}}},
            ]},
            {"role": "user", "parts": [
                {"functionResponse": {"name": "foo", "response": {"ok": 1}}},
            ]},
            {"role": "model", "parts": [
                {"functionCall": {"name": "bar", "args": {"x": 2}}},
            ]},
            {"role": "user", "parts": [
                {"functionResponse": {"name": "bar", "response": {"ok": 2}}},
            ]},
        ]
        _, req, _ = gemini.request("generateContent", {"contents": contents}, "m")
        msgs = req["messages"]
        turn1_bar_id = msgs[1]["tool_calls"][1]["id"]
        turn2_bar_id = msgs[3]["tool_calls"][0]["id"]
        self.assertNotEqual(turn1_bar_id, turn2_bar_id)
        self.assertEqual(msgs[4]["tool_call_id"], turn2_bar_id)

        # Plain text model turn clears earlier unmatched tool calls too
        contents2 = [
            {"role": "user", "parts": [{"text": "hi"}]},
            {"role": "model", "parts": [{"functionCall": {"name": "stale", "args": {}}}]},
            {"role": "model", "parts": [{"text": "never mind"}]},
            {"role": "user", "parts": [{"functionResponse": {"name": "stale", "response": {}}}]},
        ]
        _, req2, _ = gemini.request("generateContent", {"contents": contents2}, "m")
        self.assertNotIn("tool_call_id", req2["messages"][-1])

    def test_answer_hardening_error_null_and_discard_pending_tool(self):
        ans = gemini.Answer("stream", "m", wire="sse")
        for bad in (
            'data: [1]',
            'data: "str"',
            'data: {"choices": ["x"]}',
            'data: {"choices": "bad"}',
            'data: {"choices": [{"delta": "bad"}]}',
            'data: {"choices": [{"delta": {"tool_calls": ["x"]}}]}',
            'data: {"usage": "bad"}',
        ):
            self.assertEqual(ans.feed(bad), [], bad)
        ok = ans.feed('data: {"choices":[{"delta":{"content":"hi"}}],"error":null}')
        self.assertFalse(ans.ended)
        self.assertEqual(ok[0]["candidates"][0]["content"]["parts"], [{"text": "hi"}])

        # discard_pending_tool clears unemitted buffered tool calls and becomes a no-op once committed
        self.assertEqual(ans.feed('data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c_cut",'
                                  '"function":{"name":"ping","arguments":"{\\"a"}}]}}]}'), [])
        self.assertTrue(ans.calls)
        ans.discard_pending_tool()
        self.assertEqual(ans.calls, {})
        self.assertEqual(ans.feed('data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c_ok",'
                                  '"function":{"name":"ping","arguments":"{\\"a\\":1}"}}]}}]}'), [])
        done_chunks = ans.feed("data: [DONE]")
        self.assertEqual(done_chunks[0]["candidates"][0]["content"]["parts"], [
            {"functionCall": {"name": "ping", "args": {"a": 1}, "id": "c_ok"}},
        ])
        self.assertTrue(ans.tool_committed)
        ans.discard_pending_tool()
        self.assertTrue(ans.calls)

        # whole() handles non-dict/malformed JSON with 502 and ignores "error": null
        w = gemini.Answer("generate", "m")
        for bad_body in (b'[1]', b'"x"', b'null', b'{"choices":["x"]}', b'{"choices":"bad"}',
                         b'{"choices":[{"message":"bad"}]}', b'{"choices":[{"message":{"tool_calls":["x"]}}]}'):
            code, err = w.whole(200, bad_body)
            self.assertEqual(code, 502, bad_body)
            self.assertIn("error", err)
        code, err = gemini.Answer("embed", "m").whole(200, b'{"data":["x"]}')
        self.assertEqual(code, 502)
        self.assertIn("error", err)

        code, resp = w.whole(200, b'{"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"error":null}')
        self.assertEqual(code, 200)
        self.assertEqual(resp["candidates"][0]["content"]["parts"], [{"text": "ok"}])


if __name__ == "__main__":
    unittest.main()
