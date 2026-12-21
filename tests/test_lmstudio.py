"""LM Studio REST API (/api/v0/*) in front of lodger."""
import http.client
import json
import os
import struct
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

from lodger import serve


def make_gguf(path, arch="qwen3", endian="<"):
    def s(v):
        b = v.encode()
        return struct.pack(endian + "Q", len(b)) + b

    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack(endian + "IQQ", 3, 0, 1))
        f.write(s("general.architecture") + struct.pack(endian + "I", 8) + s(arch))


def chunk(text=None, finish=None, **extra):
    delta = {"content": text} if text is not None else {}
    return {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}


class Engine:
    def __init__(self, lines=(), cut=False, whole=None):
        self.lines, self.cut, self.whole = list(lines), cut, whole
        self.where, self.dead, self.calls = "card", False, []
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
                    self.send_response(200)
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
                else:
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
    def __init__(self, entries, engines):
        self.entries, self.engines, self.engine = entries, list(engines), None
        self.asleep, self.ready, self.active, self.last_used, self.why = False, True, 0, 0, "ready"
        self.cv, self.force_off_card = threading.Condition(), False
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(self, ollama_api=True))
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def available(self):
        return self.entries

    def find(self, name):
        return next((e for e in self.entries if e.name == name), self.entries[0] if not name else None)

    def cooling(self, entry):
        return None

    def loaded(self):
        return (self.entries[0], 1024, None) if self.engine else None

    def wait_engine(self, entry, limit=None, ping=None, turn=None):
        self.engine = self.engines.pop(0) if self.engines else None
        return self.engine

    def using(self, e):
        class Ctx:
            def __enter__(self_c):
                return e

            def __exit__(self_c, *args):
                pass
        return Ctx()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def call(port, method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    hdrs = {"Host": f"127.0.0.1:{port}"}
    raw = json.dumps(body).encode() if body is not None else None
    if raw is not None:
        hdrs["Content-Type"] = "application/json"
    c.request(method, path, raw, hdrs)
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


class LmStudioApiTest(unittest.TestCase):
    def test_models_list_and_get_and_ollama_non_collision(self):
        with tempfile.TemporaryDirectory() as d:
            p1 = os.path.join(d, "Demo-UD-Q4_K_XL.gguf")
            p2 = os.path.join(d, "Embed-Q8_0.gguf")
            make_gguf(p1, "qwen4exp")
            make_gguf(p2, "nomic-bert")
            entries = [
                SimpleNamespace(name="demo", path=p1, skip=None, ctx=65536, reasoning=True, settings={"mmproj": "/x.gguf"}),
                SimpleNamespace(name="embed", path=p2, skip=None, ctx=8192, reasoning=False, settings={"embeddings": True}),
            ]
            eng = Engine([chunk("ok", finish="stop")])
            self.addCleanup(eng.close)
            front = Front(entries, [eng])
            self.addCleanup(front.close)

            # Before load: not-loaded
            code, raw = call(front.port, "GET", "/api/v0/models")
            self.assertEqual(code, 200)
            data = json.loads(raw)["data"]
            self.assertEqual(data[0]["type"], "vlm")
            self.assertEqual(data[0]["quantization"], "Q4_K_XL")
            self.assertEqual(data[0]["state"], "not-loaded")
            self.assertEqual(data[1]["type"], "embeddings")
            self.assertEqual(data[1]["quantization"], "Q8_0")

            # Loaded model reports state=loaded and loaded_context_length
            front.engine = eng
            code, raw = call(front.port, "GET", "/api/v0/models/demo")
            self.assertEqual(code, 200)
            info = json.loads(raw)
            self.assertEqual(info["state"], "loaded")
            self.assertEqual(info["loaded_context_length"], 65536)

            code, _ = call(front.port, "GET", "/api/v0/models/missing")
            self.assertEqual(code, 404)

    def test_chat_move_continuation_completions_and_embeddings(self):
        e1 = Engine([chunk("Part 1 ")], cut=True)
        e2 = Engine([chunk("Part 2"), chunk(finish="stop")])
        e3 = Engine(whole={"id": "cmpl-1", "choices": [{"text": "done"}]})
        e4 = Engine(whole={"object": "list", "data": [{"embedding": [0.5, 0.5], "index": 0}]})
        for e in (e1, e2, e3, e4):
            self.addCleanup(e.close)
        entries = [SimpleNamespace(name="demo", path="/nowhere/demo.gguf", skip=None, ctx=4096, reasoning=False, settings={})]
        front = Front(entries, [e1, e2, e3, e4])
        self.addCleanup(front.close)

        code, raw = call(front.port, "POST", "/api/v0/chat/completions", {
            "model": "demo", "stream": False, "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(raw)["choices"][0]["message"]["content"], "Part 1 Part 2")

        code, raw = call(front.port, "POST", "/api/v0/completions", {"model": "demo", "prompt": "hi", "stream": False})
        self.assertEqual(code, 200)
        self.assertEqual(e3.calls[0][0], "/v1/completions")
        self.assertEqual(json.loads(raw)["choices"][0]["text"], "done")

        code, raw = call(front.port, "POST", "/api/v0/embeddings", {"model": "demo", "input": "hi"})
        self.assertEqual(code, 200)
        self.assertEqual(e4.calls[0][0], "/v1/embeddings")
        self.assertEqual(json.loads(raw)["data"][0]["embedding"], [0.5, 0.5])


if __name__ == "__main__":
    unittest.main()
