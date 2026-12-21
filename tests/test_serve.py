"""lodger serve's behaviour without a graphics card, llama-server or systemd: request framing, answers that
continue after a move, waiting for a model, switching, failed starts, pi's files, paused services."""
import contextlib
import errno
import http.client
import io
import json
import os
import shutil
import socket
import stat
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest import mock

from lodger import config, serve


def chunk(text=None, finish=None, tool=False, role=False, cid="chatcmpl-1"):
    delta = {"role": "assistant"} if role else {}
    if text is not None:
        delta["content"] = text
    if tool:
        delta["tool_calls"] = [{"index": 0, "function": {"name": "f", "arguments": "{"}}]
    return {"id": cid, "object": "chat.completion.chunk", "created": 1, "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


class StreamEngine:
    """Stands in for llama-server: streams `chunks`; then [DONE], or with cut=True the connection just closes
    and the engine counts as gone (as if lodger had moved it)."""

    def __init__(self, chunks, cut=False, where="card"):
        self.chunks, self.cut, self.where, self.dead, self.bodies = chunks, cut, where, False, []
        self.stopping, self.wd = False, SimpleNamespace(reason=None)
        eng = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                eng.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for c in eng.chunks:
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
    """lodger's real request handler in front of a list of engines, handed out one per wait_engine()."""

    def __init__(self, engines):
        self.engines, self.engine = list(engines), None
        self.entry = SimpleNamespace(name="m", skip=None, ctx=4096, reasoning=False)
        self.asleep, self.ready, self.active, self.last_used, self.why = False, True, 0, 0, "ready"
        self.cv, self.force_off_card = threading.Condition(), False
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(self))
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def available(self):
        return [self.entry]

    def status(self):
        return {"ready": True}

    def find(self, name):
        return self.entry

    def cooling(self, entry):
        return None

    def wait_engine(self, entry, limit=None, ping=None, turn=None):
        self.engine = self.engines.pop(0) if self.engines else None
        return self.engine

    def using(self, e):
        return serve.contextlib.nullcontext()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        for e in self.engines:
            e.close()

    def raw(self, data):
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
            s.sendall(data)
            out = b""
            while True:
                b = s.recv(65536)
                if not b:
                    return out
                out += b
                if b"\r\n\r\n" in out and b"Content-Length: " in out:
                    head, _, rest = out.partition(b"\r\n\r\n")
                    n = int(head.split(b"Content-Length: ")[1].split(b"\r\n")[0])
                    if len(rest) >= n:
                        return out

    def chat(self, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        events = [l.decode().rstrip("\n") for l in r if l.strip()]
        c.close()
        return events


def data(events):
    return [json.loads(e[6:]) for e in events if e.startswith("data: {")]


def text(events):
    return "".join((d.get("choices") or [{}])[0].get("delta", {}).get("content") or "" for d in data(events))


class StreamTest(unittest.TestCase):
    def setUp(self):
        self.fronts = []

    def tearDown(self):
        for f in self.fronts:
            f.close()

    def front(self, *engines):
        f = Front(engines)
        self.fronts.append(f)
        return f

    ASK = {"model": "m", "stream": True, "messages": [{"role": "user", "content": "count"}]}

    def test_answer_continues_after_a_move(self):
        a = StreamEngine([chunk("one ", role=True, cid="first"), chunk("two ", cid="first")], cut=True)
        b = StreamEngine([chunk(None, role=True, cid="second"), chunk("three", cid="second"),
                          chunk(None, finish="stop", cid="second")])
        ev = self.front(a, b).chat(dict(self.ASK, max_tokens=10))
        self.assertEqual(text(ev), "one two three")
        self.assertEqual(ev[-1], "data: [DONE]")
        self.assertTrue(any(e.startswith(": lodger restarted") for e in ev))
        self.assertEqual({d["id"] for d in data(ev)}, {"first"})          # one answer, as far as the app can tell
        self.assertEqual(sum(1 for d in data(ev) if d["choices"][0]["delta"].get("role")), 1)
        resent = b.bodies[0]
        self.assertEqual(resent["messages"][-1], {"role": "assistant", "content": "one two "})
        self.assertEqual(resent["max_tokens"], 8)

    def test_app_prefill_is_continued_not_repeated(self):
        a = StreamEngine([chunk("lo", cid="x")], cut=True)
        b = StreamEngine([chunk(" world", cid="y"), chunk(None, finish="stop", cid="y")])
        ask = dict(self.ASK, messages=self.ASK["messages"] + [{"role": "assistant", "content": "Hel"}])
        self.front(a, b).chat(ask)
        msgs = b.bodies[0]["messages"]
        self.assertEqual(msgs[-1]["content"], "Hello")
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])

    def test_limit_reached_ends_without_a_new_engine(self):
        a = StreamEngine([chunk("a"), chunk("b")], cut=True)
        b = StreamEngine([chunk("never")])
        ev = self.front(a, b).chat(dict(self.ASK, max_tokens=2))
        self.assertEqual(text(ev), "ab")
        self.assertEqual(data(ev)[-1]["choices"][0]["finish_reason"], "length")
        self.assertEqual(ev[-1], "data: [DONE]")
        self.assertEqual(b.bodies, [])

    def test_finished_answer_is_not_continued(self):
        a = StreamEngine([chunk("done"), chunk(None, finish="stop")], cut=True)
        b = StreamEngine([chunk("extra")])
        ev = self.front(a, b).chat(self.ASK)
        self.assertEqual(text(ev), "done")
        self.assertEqual(ev[-1], "data: [DONE]")
        self.assertEqual(b.bodies, [])

    def test_tool_call_cut_discards_uncommitted_and_continues(self):
        a = StreamEngine([chunk(None, tool=True)], cut=True)
        b = StreamEngine([chunk("x"), chunk(None, finish="stop")])
        ev = self.front(a, b).chat(self.ASK)
        self.assertEqual(text(ev), "x")
        self.assertEqual(ev[-1], "data: [DONE]")
        self.assertEqual(len(b.bodies), 1)
        # Once a tool call is committed to the client, a cut asks for a retry
        ans = serve.answers.Chat(self.ASK, True)
        ans.tooling = True
        ans.tool_committed = True
        self.assertIn("tool call", ans.cut())

    def test_structured_answer_cut_asks_for_a_retry(self):
        a = StreamEngine([chunk('{"a": ')], cut=True)
        ask = dict(self.ASK, response_format={"type": "json_object"})
        ev = self.front(a, StreamEngine([chunk("1}")])).chat(ask)
        self.assertIn("structured", data(ev)[-1]["error"]["message"])

    def test_broken_line_is_not_passed_on(self):
        a = StreamEngine([chunk("ok ")], cut=True)
        orig = a.httpd.RequestHandlerClass.do_POST

        def do_POST(h):
            orig(h)
            h.wfile.write(b'data: {"choi')        # cut in the middle of a line
        a.httpd.RequestHandlerClass.do_POST = do_POST
        b = StreamEngine([chunk("fine"), chunk(None, finish="stop")])
        ev = self.front(a, b).chat(self.ASK)
        self.assertFalse(any('"choi' in e and not e.startswith("data: {\"id") for e in ev))
        self.assertEqual(text(ev), "ok fine")


class FramingTest(unittest.TestCase):
    def setUp(self):
        self.f = Front([])

    def tearDown(self):
        self.f.close()

    def test_chunked_body_is_read(self):
        body = json.dumps({"model": ["x"]}).encode()
        req = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n"
               + f"{len(body):x}\r\n".encode() + body + b"\r\n0\r\n\r\n")
        out = self.f.raw(req)
        self.assertIn(b" 400 ", out.split(b"\r\n")[0])
        self.assertIn(b"'model' must be a string", out)

    def test_bad_lengths(self):
        for n, code in (("-1", b" 400 "), ("abc", b" 400 "), (str(serve.MAX_BODY + 1), b" 413 ")):
            out = self.f.raw(f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {n}\r\n\r\n".encode())
            self.assertIn(code, out.split(b"\r\n")[0], n)

    def test_bad_bodies(self):
        for body, why in ((b"[]", b"JSON object"), (b'{"messages": {}}', b"must be a list"), (b"{", b"not JSON")):
            out = self.f.raw(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: "
                             + str(len(body)).encode() + b"\r\n\r\n" + body)
            self.assertIn(b" 400 ", out.split(b"\r\n")[0], body)
            self.assertIn(why, out)

    def test_query_string_and_head(self):
        out = self.f.raw(b"GET /v1/models?x=1 HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        self.assertIn(b" 200 ", out.split(b"\r\n")[0])
        out = self.f.raw(b"HEAD /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        self.assertIn(b" 200 ", out.split(b"\r\n")[0])
        self.assertTrue(out.endswith(b"\r\n\r\n"))         # headers only


def lodger(**kw):
    a = SimpleNamespace(allow_gpu=False, idle=0, pause=[], threads=None, leave_gpu=0, min_ctx=4096, port=9999,
                        api_key=None, api_key_file=None, files=[], default=None)
    vars(a).update(kw)
    models = {n: SimpleNamespace(name=n, skip=None, ctx=4096, path=f"/{n}.gguf", reasoning=False,
                                 planning_args=lambda: [], args=lambda: []) for n in ("a", "b")}
    with mock.patch.object(serve, "RUNS", tempfile.mkdtemp()):
        l = serve.Lodger(a, models, "a")
    l.models_file = l.models_file + ".not-in-tests"      # the monitor's look at models.toml finds nothing to read
    l.models_seen = None
    return l


class FakeEng:
    def __init__(self, entry, where="processor"):
        self.entry, self.where, self.stopping, self.ready_at, self.out = entry, where, False, 1, "/run"
        self.stopped, self._alive = False, True
        self.wd = SimpleNamespace(reason=None, is_alive=lambda: True, stop_flag=threading.Event(),
                                  now={"vram": 0, "gtt": 0})
        self.plan = {"ngl": 0, "n_cpu_moe": 0, "ctx": 4096, "gpu_est": 0}

    def alive(self):
        return self._alive and not self.stopped

    def watched(self):
        return True

    def stop(self):
        self.stopped = True

    def finish(self):
        pass


class LodgerTest(unittest.TestCase):
    def setUp(self):
        self.l = lodger()
        self.l.note = lambda text: None

    def test_busy_engine_is_not_switched_away(self):
        l = self.l
        e = FakeEng(l.models["a"])
        l.install(e)
        got = l.wait_engine(l.models["a"], limit=1)
        self.assertIs(got, e)
        self.assertEqual(l.busy[e], 1)
        threading.Thread(target=l.wait_engine, args=(l.models["b"], 2), daemon=True).start()
        time.sleep(0.2)
        self.assertIs(l.switch_to, l.models["b"])
        with mock.patch.object(l, "start_or_give_up") as start:
            l.switch()                                     # an answer is being written: not now
            start.assert_not_called()
            self.assertIs(l.engine, e)
            l.release(e)
            l.switch()
            start.assert_called_once()
        self.assertTrue(e.stopped)
        self.assertIs(l.cur, l.models["b"])

    def test_requests_for_the_current_model_queue_behind_a_switch(self):
        l = self.l
        l.install(FakeEng(l.models["a"]))
        l.switch_to = l.models["b"]
        self.assertIsNone(l.wait_engine(l.models["a"], limit=0.3))

    def test_failed_start_cools_down_instead_of_disabling(self):
        l = self.l
        l.cur = l.models["b"]
        with mock.patch.object(l, "launch", return_value=None):
            l.last_fail = "no room"
            self.assertFalse(l.start_or_give_up())
        self.assertIsNone(l.models["b"].skip)               # not left out for good
        self.assertIn("no room", l.cooling(l.models["b"]))
        self.assertIs(l.cur, l.models["a"])
        t0 = time.time()
        self.assertIsNone(l.wait_engine(l.models["b"], limit=5))
        self.assertLess(time.time() - t0, 1)                # says so at once
        self.assertTrue(l.status()["models"]["b"].startswith("didn't start"))
        l.failed["b"] = (time.monotonic() - 1, "old")
        self.assertIsNone(l.cooling(l.models["b"]))         # tried again after the cool-down
        self.assertEqual(l.status()["models"]["b"], "ok")

    def test_engine_the_watchdog_is_stopping_is_not_handed_out(self):
        l = self.l
        e = FakeEng(l.models["a"])
        l.install(e)
        e.wd.reason = "a game needs the card"                # still alive for a moment while it's stopped
        self.assertIsNone(l.wait_engine(l.models["a"], limit=0.3))
        self.assertEqual(l.busy, {})

    def test_default_request_skips_a_skipped_model(self):
        l = self.l
        l.models["a"].skip = "can't be read"
        self.assertIs(l.find(None), l.models["b"])
        self.assertIs(l.find("B"), l.models["b"])
        self.assertIsNone(l.find("a"))

    def test_idle_unload_waits_for_answers(self):
        l = lodger(idle=0.0001)
        l.note = lambda text: None
        l.asleep = False
        e = FakeEng(l.models["a"])
        l.install(e)
        l.last_used = 0
        nb = SimpleNamespace(update=lambda: None)
        with mock.patch.object(l, "others_coming", return_value=None), mock.patch.object(l, "note_desktop"):
            got = l.wait_engine(l.models["a"], limit=1)
            l.last_used = 0
            l.tick(nb)
            self.assertFalse(e.stopped)                     # being written: stays loaded
            l.release(got)
            l.tick(nb)
        self.assertTrue(e.stopped)
        self.assertTrue(l.asleep)

    def test_engine_lost_and_processor_refused_retries_later(self):
        l = self.l
        e = FakeEng(l.models["a"])
        l.install(e)
        e._alive = False
        nb = SimpleNamespace(update=lambda: None)
        with mock.patch.object(l, "others_coming", return_value=None), mock.patch.object(l, "note_desktop"), \
                mock.patch.object(l, "launch", return_value=None) as launch, mock.patch.object(serve.time, "sleep"):
            l.last_fail = "not enough memory"
            l.tick(nb)
            self.assertIsNone(l.engine)
            self.assertGreater(l.retry_at, time.monotonic())
            l.tick(nb)                                      # too soon: no new try
            self.assertEqual(launch.call_count, 1)
            l.retry_at = 0
            l.tick(nb)
            self.assertEqual(launch.call_count, 2)
        self.assertIsNone(l.wait_engine(l.models["a"], limit=5))   # it keeps failing: no 10-minute wait

    def test_monitor_survives_an_error(self):
        l = self.l
        calls = []

        def tick(nb):
            calls.append(1)
            if len(calls) == 1:
                raise OSError("sysfs went away")
            l.closing = True
        with mock.patch.object(l, "tick", side_effect=tick), mock.patch.object(serve, "Neighbors"), \
                mock.patch.object(serve.time, "sleep"):
            l.monitor()
        self.assertEqual(len(calls), 2)
        with open(os.path.join(l.out, "monitor-errors.log")) as f:
            self.assertIn("sysfs went away", f.read())

    def test_dead_watchdog_stops_the_model(self):
        l = self.l
        e = FakeEng(l.models["a"], where="card")
        e.watched = lambda: False
        e.fence = mock.Mock(stop=lambda: setattr(e, "_alive", False))
        l.install(e)
        nb = SimpleNamespace(update=lambda: None)
        with mock.patch.object(l, "others_coming", return_value=None), mock.patch.object(l, "note_desktop"), \
                mock.patch.object(l, "bring_up", return_value=True), mock.patch.object(l, "unpause"):
            l.tick(nb)
        self.assertFalse(e.alive())
        self.assertIn("watchdog", e.wd.reason)

    def test_asked_move_does_not_double_the_quiet_wait(self):
        l = self.l
        e = FakeEng(l.models["a"], where="card")
        l.install(e)
        l.force_off_card = True
        nb = SimpleNamespace(update=lambda: None)
        with mock.patch.object(l, "others_coming", return_value=None), mock.patch.object(l, "note_desktop"), \
                mock.patch.object(l, "bring_up", return_value=True), mock.patch.object(l, "unpause"):
            l.tick(nb)
        self.assertTrue(e.stopped)
        self.assertEqual(l.quiet_needed, serve.QUIET_SECONDS)
        self.assertGreater(l.last_aside, 0)


class PiConfigTest(unittest.TestCase):
    MODELS = [{"id": "m", "context_window": 8192}]

    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.p = mock.patch.object(serve, "PI_DIR", self.d)
        self.p.start()

    def tearDown(self):
        self.p.stop()

    def path(self, name):
        return os.path.join(self.d, name)

    def test_unreadable_models_file_is_left_alone(self):
        with open(self.path("models.json"), "w") as f:
            f.write('{"providers": {"other": {"apiKey": "k"},}}')     # a trailing comma: half-edited
        with mock.patch("sys.stderr"):
            self.assertFalse(serve.write_pi_config(8181, self.MODELS, "m"))
        with open(self.path("models.json")) as f:
            self.assertIn('"other"', f.read())

    def test_other_providers_kept_and_links_followed(self):
        real = self.path("real-models.json")
        with open(real, "w") as f:
            json.dump({"providers": {"other": {"apiKey": "k"}}}, f)
        os.symlink(real, self.path("models.json"))
        self.assertTrue(serve.write_pi_config(8181, self.MODELS, "m"))
        self.assertTrue(os.path.islink(self.path("models.json")))
        with open(real) as f:
            cfg = json.load(f)
        self.assertEqual(set(cfg["providers"]), {"other", "lodger"})
        self.assertEqual(stat.S_IMODE(os.stat(real).st_mode), 0o600)
        self.assertEqual([n for n in os.listdir(self.d) if n.endswith(".tmp")], [])

    def test_settings(self):
        with open(self.path("settings.json"), "w") as f:
            json.dump({"defaultProvider": "lodger", "defaultModel": "m2", "theme": "dark"}, f)
        serve.write_pi_config(8181, self.MODELS + [{"id": "m2", "context_window": 8192}], "m")
        with open(self.path("settings.json")) as f:
            self.assertEqual(json.load(f)["defaultModel"], "m2")      # your pick among lodger's models stays
        with open(self.path("settings.json"), "w") as f:
            json.dump({"defaultProvider": "other", "defaultModel": "x"}, f)
        serve.write_pi_config(8181, self.MODELS, "m")
        with open(self.path("settings.json")) as f:
            self.assertEqual(json.load(f)["defaultProvider"], "other")
        with open(self.path("settings.json"), "w") as f:
            f.write("{oops")
        with mock.patch("sys.stderr"):
            serve.write_pi_config(8181, self.MODELS, "m")
        with open(self.path("settings.json")) as f:
            self.assertEqual(f.read(), "{oops")

    def test_vision_models_advertise_image_input(self):
        models = [
            {"id": "text-only", "context_window": 8192},
            {"id": "vl-vision", "context_window": 8192, "vision": True},
            {"id": "vl-mmproj", "context_window": 8192, "mmproj": "/m/mmproj.gguf"},
            {"id": "vl-input", "context_window": 8192, "input": ["text", "image"]},
        ]
        self.assertTrue(serve.write_pi_config(8181, models, "text-only"))
        with open(self.path("models.json")) as f:
            got = {m["id"]: m["input"] for m in json.load(f)["providers"]["lodger"]["models"]}
        self.assertEqual(got, {
            "text-only": ["text"],
            "vl-vision": ["text", "image"],
            "vl-mmproj": ["text", "image"],
            "vl-input": ["text", "image"],
        })

    def test_model_info_sets_vision_when_mmproj_present(self):
        text_e = SimpleNamespace(name="t", ctx=8192, reasoning=True, settings={"temp": 0.7})
        vis_e = SimpleNamespace(name="v", ctx=8192, reasoning=False, settings={"mmproj": "/m/mmproj.gguf"})
        bare_e = SimpleNamespace(name="b", ctx=4096, reasoning=True)
        self.assertFalse(serve.model_info(text_e)["vision"])
        self.assertTrue(serve.model_info(vis_e)["vision"])
        self.assertFalse(serve.model_info(bare_e)["vision"])

    def test_write_pi_config_sets_thinking_level_map_from_reasoning_efforts(self):
        models = [
            {"id": "qwen4", "context_window": 65536, "reasoning": True, "reasoning_efforts": ["low", "high", "xhigh"]},
            {"id": "inkling", "context_window": 98304, "reasoning": True,
             "reasoning_efforts": ["minimal", "low", "medium", "high", "xhigh", "max"]},
            {"id": "gemma4", "context_window": 131072, "reasoning": True},
        ]
        self.assertTrue(serve.write_pi_config(8181, models, "inkling"))
        with open(self.path("models.json")) as f:
            by_id = {m["id"]: m for m in json.load(f)["providers"]["lodger"]["models"]}
        self.assertEqual(by_id["qwen4"]["thinkingLevelMap"],
                         {"off": "none", "minimal": None, "medium": None, "xhigh": "xhigh"})
        self.assertEqual(by_id["inkling"]["thinkingLevelMap"],
                         {"off": "none", "xhigh": "xhigh", "max": "max"})
        self.assertNotIn("thinkingLevelMap", by_id["gemma4"])

    def test_normalize_reasoning_effort_clamps_without_mutating(self):
        entry = SimpleNamespace(name="qwen4", reasoning=True, reasoning_efforts=("low", "high", "xhigh"))
        chat_body = {"model": "qwen4", "reasoning_effort": "medium", "messages": []}
        fixed_chat = serve._normalize_reasoning_effort(chat_body, entry, "/v1/chat/completions")
        self.assertEqual(fixed_chat["reasoning_effort"], "high")
        self.assertEqual(chat_body["reasoning_effort"], "medium")
        resp_body = {"model": "qwen4", "reasoning": {"effort": "minimal"}, "input": "hi"}
        fixed_resp = serve._normalize_reasoning_effort(resp_body, entry, "/v1/responses")
        self.assertEqual(fixed_resp["reasoning"]["effort"], "low")
        self.assertEqual(resp_body["reasoning"]["effort"], "minimal")
        off_body = {"model": "qwen4", "reasoning_effort": "none", "messages": []}
        self.assertIs(serve._normalize_reasoning_effort(off_body, entry, "/v1/chat/completions"), off_body)


class EngineCalibrationTest(unittest.TestCase):
    def test_finish_records_beside_llama_and_apu_gtt(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(serve, "RUNS", d):
            for name, integrated, shared, vram, gtt, want in (
                ("discrete", False, False, 1000, 500, 1000),
                ("apu-card", True, False, 200, 800, 1000),
                ("apu-plan", False, True, 0, 900, 900),
            ):
                logp = os.path.join(d, f"{name}.log")
                logf = open(logp, "w")
                eng = object.__new__(serve.Engine)
                eng.keyfile = os.path.join(d, f"{name}.key")
                eng.logf = logf
                eng.out = os.path.join(d, f"out-{name}")
                eng.entry = SimpleNamespace(name=name)
                eng.plan = {"ngl": 41, "n_cpu_moe": 0, "ctx": 8192, "gpu_est": 2000,
                            "llama_gpu_est": 1500, "beside_llama": 321, "shared_memory": shared}
                eng.ready_at = time.monotonic() - 20
                eng.card = {"pci": "0000:03:00.0", "backend": "vulkan"}
                eng.fence = SimpleNamespace(pids=lambda: [], close=lambda: None)
                eng.wd = SimpleNamespace(
                    stop_flag=threading.Event(),
                    join=lambda timeout=None: None,
                    peak={"model_vram": vram, "model_gtt": gtt},
                    reason=None,
                    card=SimpleNamespace(integrated=integrated),
                )
                eng.finish()
            with open(os.path.join(d, "calibration.jsonl")) as f:
                rows = [json.loads(line) for line in f]
            self.assertEqual([(r["model"], r["beside_llama"], r["gpu_real"]) for r in rows], [
                ("discrete", 321, 1000),
                ("apu-card", 321, 1000),
                ("apu-plan", 321, 900),
            ])


class PauseTest(unittest.TestCase):
    def test_only_a_gone_owners_services_are_started(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(serve, "RUNTIME_DIR", d), \
                mock.patch.object(serve.subprocess, "run") as run, mock.patch.object(serve, "log"):
            with open(os.path.join(d, "lodger.paused-mine"), "w") as f:
                f.write(f"{os.getpid()}\n")
            with open(os.path.join(d, "lodger.paused-gone"), "w") as f:
                f.write("999999999\n")
            open(os.path.join(d, "lodger.paused-old"), "w").close()
            live = 1
            with mock.patch.object(serve, "lodger_alive", side_effect=lambda pid: pid == live):
                with open(os.path.join(d, "lodger.paused-theirs"), "w") as f:
                    f.write(f"{live}\n")
                serve.unpause_all()
            started = sorted(c.args[0][-1] for c in run.call_args_list)
            self.assertEqual(started, ["gone", "mine", "old"])
            self.assertEqual(os.listdir(d), ["lodger.paused-theirs"])


class PortTest(unittest.TestCase):
    def test_port_owned(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen()
            port = s.getsockname()[1]
            self.assertTrue(serve.port_owned(port, [os.getpid()]))
            self.assertFalse(serve.port_owned(port, [1]))
            self.assertFalse(serve.port_owned(port, []))


class EngineFlagsAndSafetyTest(unittest.TestCase):
    def test_engine_uses_no_ui_slot_dir_and_m3_plan_flags_without_duplicates(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(serve, "RUNTIME_DIR", d), \
                mock.patch.object(serve.fence, "Fenced") as fenced, \
                mock.patch.object(serve.fence, "mode", return_value=("none", "")), \
                mock.patch.object(serve.engine, "tool", side_effect=lambda name: "/llama.cpp/bin/" + name), \
                mock.patch.object(serve.engine, "device_args", return_value=(["--device", "Vulkan0", "-ngl", "99"], {})) as dargs, \
                mock.patch.object(serve.sysmem, "dgpu", return_value=None), \
                mock.patch.object(serve, "Watchdog"):
            plan = {"model": "/m.gguf", "ctx": 8192, "threads": 4, "ngl": 99, "n_cpu_moe": 0,
                    "n_cpu_ffn": 3, "ctx_checkpoints": 4, "cache_type_k": "q8_0", "cache_type_v": "q8_0",
                    "draft_ngl": 0, "ram_cap": 1 << 30, "keep": 1 << 30}
            entry = SimpleNamespace(name="m", args=lambda: ["--cache-type-k", "f16"])
            slot_dir = os.path.join(d, "slots")
            e = serve.Engine(plan, entry, d, slot_dir=slot_dir)
            try:
                cmd = fenced.call_args[0][0]
                self.assertIn("--no-ui", cmd)
                self.assertNotIn("--no-webui", cmd)
                self.assertEqual(cmd[cmd.index("--slot-save-path") + 1], slot_dir)
                self.assertEqual(cmd[cmd.index("--ctx-checkpoints") + 1], "4")
                self.assertEqual(cmd[cmd.index("--cache-type-v") + 1], "q8_0")
                self.assertEqual(cmd[cmd.index("--spec-draft-ngl") + 1], "0")
                self.assertEqual(cmd.count("--cache-type-k"), 1)
                self.assertEqual(cmd[cmd.index("--cache-type-k") + 1], "f16")
                self.assertEqual(dargs.call_args.kwargs.get("n_cpu_ffn"), 3)
            finally:
                e.finish()

    def test_engine_forwards_no_repack_without_duplicating_or_overriding(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(serve, "RUNTIME_DIR", d), \
                mock.patch.object(serve.fence, "Fenced") as fenced, \
                mock.patch.object(serve.fence, "mode", return_value=("none", "")), \
                mock.patch.object(serve.engine, "tool", side_effect=lambda name: "/llama.cpp/bin/" + name), \
                mock.patch.object(serve.engine, "device_args", return_value=([], {})), \
                mock.patch.object(serve.sysmem, "dgpu", return_value=None), \
                mock.patch.object(serve, "Watchdog"):
            plan = {"model": "/m.gguf", "ctx": 131072, "threads": 4, "ngl": 0, "n_cpu_moe": 0,
                    "no_repack": True, "ram_cap": 1 << 30, "keep": 1 << 30}
            for extra, want_count, disallow_repack in [
                ([], 1, True),
                (["--no-repack"], 1, True),
                (["--repack"], 0, False),
            ]:
                e = serve.Engine(plan, SimpleNamespace(name="m", args=lambda ex=extra: ex), d)
                try:
                    cmd = fenced.call_args[0][0]
                    self.assertEqual(cmd.count("--no-repack"), want_count)
                    if not disallow_repack:
                        self.assertIn("--repack", cmd)
                finally:
                    e.finish()

    def test_engine_watched_matches_watchdog_watching(self):
        eng = object.__new__(serve.Engine)
        eng.fence = SimpleNamespace(gone=lambda: False)
        eng.wd = SimpleNamespace(healthy=lambda stale=10: False, reason="stopped",
                                 stop_flag=threading.Event())
        eng.wd.stop_flag.set()
        self.assertFalse(eng.watched())
        eng.fence = SimpleNamespace(gone=lambda: True)
        self.assertTrue(eng.watched())
        eng.wd = SimpleNamespace(watching=lambda stale=10: False)
        self.assertFalse(eng.watched())

    def test_engine_finish_is_idempotent_under_concurrent_calls(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(serve, "RUNS", d):
            eng = object.__new__(serve.Engine)
            eng.keyfile = os.path.join(d, "k.key")
            eng.logf = open(os.path.join(d, "e.log"), "w")
            eng.out = os.path.join(d, "out")
            eng.entry = SimpleNamespace(name="m")
            eng.plan = {"ngl": 10, "n_cpu_moe": 0, "ctx": 4096, "gpu_est": 100, "llama_gpu_est": 90}
            eng.ready_at = time.monotonic() - 20
            eng.card = {"pci": "0000:03:00.0", "backend": "vulkan"}
            eng.fence = SimpleNamespace(pids=lambda: [], close=lambda: None)
            eng.wd = SimpleNamespace(stop_flag=threading.Event(), join=lambda timeout=None: None,
                                     peak={"model_vram": 100, "model_gtt": 0}, reason=None,
                                     card=SimpleNamespace(integrated=False))
            t1 = threading.Thread(target=eng.finish)
            t2 = threading.Thread(target=eng.finish)
            t1.start()
            t2.start()
            t1.join()
            t2.join()
            with open(os.path.join(d, "calibration.jsonl")) as f:
                self.assertEqual(len(f.readlines()), 1)

    def test_lodger_make_plan_q8_0_kv_fallback_passes_cache_flags_to_engine(self):
        from lodger import model as model_mod
        from tests.support import machine
        from tests.test_plan import fake_build, fake_model

        def probe(model, ctx, gpu=None, extra=(), dev=None):
            if "--cache-type-k" in extra and "q8_0" in extra:
                return {"model": 2000 * serve.MiB if gpu else 0, "context": 200 * serve.MiB + ctx * 32 * 1024,
                        "compute": 128 * serve.MiB}
            return {"model": 3500 * serve.MiB if gpu else 0,
                    "context": (3000 * serve.MiB if gpu else 100 * serve.MiB) + ctx * 256 * 1024,
                    "compute": 128 * serve.MiB}

        m = fake_model(layers=8, dense=200 * serve.MiB, output=200 * serve.MiB)
        build = fake_build("libggml-hip.so")
        self.addCleanup(lambda: shutil.rmtree(build, ignore_errors=True))
        with tempfile.TemporaryDirectory() as d:
            cfg = config.load(os.devnull)
            cfg.update(runs_dir=d, llama_cpp=build)
            config.use(cfg)
            self.addCleanup(config.use, None)
            a = SimpleNamespace(allow_gpu=True, idle=0, pause=[], threads=4, leave_gpu=0,
                                min_ctx=8192, port=9999, api_key=None, api_key_file=None,
                                files=[], default=None)
            entry = SimpleNamespace(name="m", skip=None, ctx=8192, path="/m.gguf", reasoning=False,
                                    planning_args=lambda: ["--flash-attn", "on"],
                                    args=lambda: ["--flash-attn", "on"])
            entry_override = SimpleNamespace(
                name="m", skip=None, ctx=8192, path="/m.gguf", reasoning=False,
                planning_args=lambda: ["--flash-attn", "on"],
                args=lambda: ["--flash-attn", "on", "--cache-type-k", "f16"],
            )
            with machine("desktop-amd"), \
                    mock.patch.object(serve, "RUNS", d), \
                    mock.patch.object(serve, "RUNTIME_DIR", d), \
                    mock.patch.object(model_mod, "load", return_value=m), \
                    mock.patch.object(serve.planner, "probe", side_effect=probe):
                card = serve.sysmem.dgpu()
                with mock.patch.object(serve.sysmem, "dgpu", return_value=card), \
                        mock.patch.object(card, "free", return_value=6 * serve.GiB):
                    l = serve.Lodger(a, {"m": entry}, "m")
                    p = l.make_plan(on_card=True, card=card)
                    self.assertIsNone(p["refuse"])
                    self.assertEqual(p.get("cache_type_k"), "q8_0")
                    self.assertEqual(p.get("cache_type_v"), "q8_0")
                    with mock.patch.object(serve.fence, "Fenced") as fenced, \
                            mock.patch.object(serve.fence, "mode", return_value=("none", "")), \
                            mock.patch.object(serve, "Watchdog"):
                        e1 = serve.Engine(p, entry, d, card=card)
                        try:
                            cmd1 = fenced.call_args[0][0]
                            self.assertEqual(cmd1[cmd1.index("--cache-type-k") + 1], "q8_0")
                            self.assertEqual(cmd1[cmd1.index("--cache-type-v") + 1], "q8_0")
                        finally:
                            e1.finish()
                        e2 = serve.Engine(p, entry_override, d, card=card)
                        try:
                            cmd2 = fenced.call_args[0][0]
                            self.assertEqual(cmd2.count("--cache-type-k"), 1)
                            self.assertEqual(cmd2[cmd2.index("--cache-type-k") + 1], "f16")
                        finally:
                            e2.finish()


class ServeValidationAndConfigTest(unittest.TestCase):
    def tearDown(self):
        config.use(None)

    def test_cli_validation_rejects_bad_flags_and_default_and_port_in_use(self):
        with tempfile.TemporaryDirectory() as d:
            g1 = os.path.join(d, "a.gguf")
            g2 = os.path.join(d, "skip.gguf")
            with open(g1, "wb") as f:
                f.write(b"GGUF")
            with open(g2, "wb") as f:
                f.write(b"GGUF")
            mcfg = os.path.join(d, "models.toml")
            with open(mcfg, "w") as f:
                f.write(f'[models.a]\nfile = "{g1}"\n[models.sk]\nfile = "{g2}"\nskip = "broken"\n')
            config.use(config.load(os.devnull))
            for bad in (["--idle", "-1"], ["--idle", "nan"], ["--leave-gpu", "-5"],
                        ["--threads", "0"], ["--port", "0"], ["--ollama-port", "70000"],
                        ["--allow-gpu", "--backend", "cpu"]):
                with mock.patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit) as ex:
                    serve.serve(bad)
                self.assertNotEqual(ex.exception.code, 0, bad)

            orig_load = serve.catalog.load
            with mock.patch.object(serve.catalog, "CONFIG", mcfg), \
                    mock.patch.object(serve.catalog, "load",
                                      side_effect=lambda files=None, cfg=None: orig_load(files, cfg or mcfg)):
                with self.assertRaises(SystemExit) as ex:
                    serve.serve(["--default", "nonexistent"])
                self.assertIn("nonexistent", str(ex.exception))
                with self.assertRaises(SystemExit) as ex:
                    serve.serve(["--default", "sk"])
                self.assertIn("broken", str(ex.exception))

                with socket.socket() as s:
                    s.bind(("127.0.0.1", 0))
                    s.listen()
                    taken = s.getsockname()[1]
                    with mock.patch.object(serve.fence, "reap_orphans", return_value=[]), \
                            mock.patch.object(serve, "unpause_all"), \
                            mock.patch.object(serve, "RUNS", d), \
                            self.assertRaises(SystemExit) as ex:
                        serve.serve(["--port", str(taken), "--no-ollama"])
                    self.assertIn(str(taken), str(ex.exception))

    def test_serve_reads_config_defaults_and_no_gpu_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            g1 = os.path.join(d, "a.gguf")
            with open(g1, "wb") as f:
                f.write(b"GGUF")
            mcfg = os.path.join(d, "models.toml")
            with open(mcfg, "w") as f:
                f.write(f'[models.a]\nfile = "{g1}"\n')
            cfg = config.load(os.devnull)
            cfg["serve"].update(port=serve.free_port(), allow_gpu=True, idle=5, threads=3, default="a")
            config.use(cfg)
            seen = {}

            def capture_lodger(a, models, default):
                seen["a"] = a
                seen["default"] = default
                return SimpleNamespace(out=d, cur=models[default], asleep=bool(a.idle),
                                       decide_ctx=lambda *_: None, bring_up=lambda **_: True,
                                       prepare=lambda: None, monitor=lambda: None,
                                       _clear_slots=lambda: None, unpause=lambda: None,
                                       cv=threading.Condition(), closing=False, why="")

            orig_load = serve.catalog.load
            with mock.patch.object(serve.catalog, "CONFIG", mcfg), \
                    mock.patch.object(serve.catalog, "load",
                                      side_effect=lambda files=None, cfg=None: orig_load(files, cfg or mcfg)), \
                    mock.patch.object(serve, "Lodger", side_effect=capture_lodger), \
                    mock.patch.object(serve.fence, "reap_orphans", return_value=[]), \
                    mock.patch.object(serve, "unpause_all"), \
                    mock.patch.object(serve, "log"), \
                    mock.patch.object(serve.time, "sleep", side_effect=KeyboardInterrupt):
                rc = serve.serve(["--no-gpu", "--no-ollama"])
            self.assertEqual(rc, 0)
            self.assertFalse(seen["a"].allow_gpu)
            self.assertEqual(seen["a"].threads, 3)
            self.assertEqual(seen["a"].idle, 5)
            self.assertIn("allow_gpu", seen["a"].cli_set)


class ClientCommandsTest(unittest.TestCase):
    def tearDown(self):
        config.use(None)

    def _start_api(self, handler_cls):
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        return httpd.server_address[1]

    def test_status_move_reload_unload_and_errors(self):
        seen = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                seen.append(("GET", self.path))
                body = json.dumps({"model": "a", "default": "a", "where": "card", "ready": True,
                                   "why": "ready", "context": 4096, "requests": 2, "continuations": 1,
                                   "moves": 1, "idle_in_s": 50,
                                   "engine": {"where": "card", "up_s": 10,
                                              "now": {"vram": 1024 * serve.MiB},
                                              "peak": {"model_vram": 2048 * serve.MiB}},
                                   "models": {"a": "ok"}}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                seen.append(("POST", self.path))
                if self.path == "/lodger/move":
                    code, obj = 200, {"moving": True, "where": "card"}
                elif self.path == "/lodger/reload":
                    code, obj = 422, {"reloaded": False, "error": "bad models.toml", "models": ["a"]}
                elif self.path == "/lodger/unload":
                    code, obj = 200, {"unloaded": True, "unloading": False, "where": "asleep"}
                else:
                    code, obj = 404, {"error": "not found"}
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        port = self._start_api(H)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(serve.status(["--port", str(port)]), 0)
            self.assertEqual(serve.move(["--port", str(port)]), 0)
            self.assertEqual(serve.unload(["--port", str(port)]), 0)
        self.assertIn("requests=2", out.getvalue())
        self.assertIn("moving off", out.getvalue())
        self.assertIn("unloaded", out.getvalue())

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(serve.reload(["--port", str(port)]), 1)
        self.assertIn("bad models.toml", err.getvalue())

        dead = serve.free_port()
        err2 = io.StringIO()
        with contextlib.redirect_stderr(err2):
            self.assertEqual(serve.status(["--port", str(dead)]), 1)
        self.assertIn("can't reach lodger serve", err2.getvalue())

    def test_ask_supports_stdin_system_no_think_and_friendly_errors(self):
        bodies = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                ev = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(ev)))
                self.end_headers()
                self.wfile.write(ev)

        port = self._start_api(H)
        fake_stdin = io.StringIO("from pipe")
        fake_stdin.isatty = lambda: False
        out = io.StringIO()
        with mock.patch.object(serve.sys, "stdin", fake_stdin), contextlib.redirect_stdout(out):
            rc = serve.ask(["--port", str(port), "--system", "be terse", "--no-think", "-"])
        self.assertEqual(rc, 0)
        self.assertEqual(out.getvalue().strip(), "ok")
        self.assertEqual(bodies[0]["messages"], [
            {"role": "system", "content": "be terse"},
            {"role": "user", "content": "from pipe"},
        ])
        self.assertEqual(bodies[0]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(bodies[0]["reasoning_budget"], 0)

        tty_stdin = io.StringIO("")
        tty_stdin.isatty = lambda: True
        err = io.StringIO()
        with mock.patch.object(serve.sys, "stdin", tty_stdin), contextlib.redirect_stderr(err):
            self.assertEqual(serve.ask(["--port", str(serve.free_port()), "hi"]), 1)
        self.assertIn("can't reach lodger serve", err.getvalue())

    def test_pi_preserves_cat_key_and_passes_unknown_flags(self):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                obj = ({"data": [{"id": "m", "context_window": 4096, "vision": True}]}
                       if self.path == "/v1/models" else {"default": "m"})
                body = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        port = self._start_api(H)
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(serve, "PI_DIR", d), \
                mock.patch.dict(os.environ, {"LODGER_API_KEY": "env-secret"}), \
                mock.patch.object(serve.os, "execvp", side_effect=FileNotFoundError) as execvp, \
                mock.patch("sys.stderr", io.StringIO()):
            with open(os.path.join(d, "models.json"), "w") as f:
                json.dump({"providers": {"lodger": {"apiKey": "!cat /secret/key"}}}, f)
            rc = serve.pi(["--port", str(port), "--version", "--model", "m"])
            self.assertEqual(rc, 1)
            execvp.assert_called_once_with("pi", ["pi", "--version", "--model", "m"])
            with open(os.path.join(d, "models.json")) as f:
                lod = json.load(f)["providers"]["lodger"]
            self.assertEqual(lod["apiKey"], "!cat /secret/key")
            self.assertEqual(lod["baseUrl"], f"http://127.0.0.1:{port}/v1")
            self.assertEqual(lod["models"][0]["input"], ["text", "image"])

    def test_pi_uses_config_serve_api_key_file_over_cat_and_preserves_when_unset(self):
        class H(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/v1/models":
                    obj = {"data": [{"id": "m", "context_window": 4096, "vision": False}]}
                else:
                    obj = {"default": "m"}
                body = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        port = self._start_api(H)
        clean_env = dict(os.environ)
        clean_env.pop("LODGER_API_KEY", None)
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(serve, "PI_DIR", d), \
                mock.patch.dict(os.environ, clean_env, clear=True), \
                mock.patch.object(serve.os, "execvp", side_effect=FileNotFoundError), \
                mock.patch("sys.stderr", io.StringIO()):
            key_path = os.path.join(d, "cfg.key")
            with open(key_path, "w") as f:
                f.write("cfg-secret\n")
            models_json = os.path.join(d, "models.json")
            with open(models_json, "w") as f:
                json.dump({"providers": {"lodger": {"apiKey": "!cat /old/key"}}}, f)

            cfg = config.load(os.devnull)
            cfg["serve"]["api_key_file"] = key_path
            config.use(cfg)
            self.assertEqual(serve.pi(["--port", str(port)]), 1)
            with open(models_json) as f:
                self.assertEqual(json.load(f)["providers"]["lodger"]["apiKey"], f"!cat {key_path}")

            cfg["serve"]["api_key_file"] = None
            with open(models_json, "w") as f:
                json.dump({"providers": {"lodger": {"apiKey": "!cat /manual/key"}}}, f)
            self.assertEqual(serve.pi(["--port", str(port)]), 1)
            with open(models_json) as f:
                self.assertEqual(json.load(f)["providers"]["lodger"]["apiKey"], "!cat /manual/key")


class AdversarialConcurrencyAndFramingTest(unittest.TestCase):
    def tearDown(self):
        config.use(None)

    def test_unload_orders_stopped_before_wake_up_and_blocks_premature_status_or_second_unload(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as rt:
            g1 = os.path.join(d, "m.gguf")
            open(g1, "wb").close()
            a = SimpleNamespace(allow_gpu=True, idle=0, pause=["llama-router"], threads=4, leave_gpu=0,
                                min_ctx=4096, port=9999, api_key=None, api_key_file=None,
                                files=[], default=None)
            entry = SimpleNamespace(name="m", skip=None, ctx=4096, path=g1, reasoning=False,
                                    planning_args=lambda: [], args=lambda: [])
            stop_entered = threading.Event()
            allow_stop_finish = threading.Event()
            woke_ctx = []
            systemctl_calls = []

            class SlowEng(FakeEng):
                def stop(self):
                    stop_entered.set()
                    allow_stop_finish.wait(5)
                    super().stop()

            def fake_subproc_run(cmd, **kw):
                systemctl_calls.append(list(cmd))
                return mock.Mock(returncode=0, stdout="", stderr="")

            with mock.patch.object(serve, "RUNS", d), \
                    mock.patch.object(serve, "RUNTIME_DIR", rt), \
                    mock.patch.object(serve, "unit_active", return_value=True), \
                    mock.patch.object(serve.subprocess, "run", side_effect=fake_subproc_run):
                l = serve.Lodger(a, {"m": entry}, "m")
                systemctl_calls.clear()
                l.note = lambda *_: None
                l.models_file = os.path.join(d, "nonexistent.toml")
                l.models_seen = None
                old_eng = SlowEng(entry, where="card")
                l.install(old_eng)
                l.next_ctx["m"] = 8192
                with open(serve.pause_flag("llama-router"), "w") as f:
                    f.write(f"{os.getpid()}\n")

                unload_res = []
                t_unload = threading.Thread(target=lambda: unload_res.append(l.unload()), daemon=True)
                t_unload.start()
                self.assertTrue(stop_entered.wait(2))

                # While stopping, status and concurrent second unload must NOT report premature "asleep"
                self.assertEqual(l.status()["where"], "card")
                second_res = l.unload()
                self.assertEqual(second_res, {"unloaded": False, "unloading": True, "where": "card"})

                # Monitor tick while stopping must not call wake_up prematurely
                with l.cv:
                    l.wake = True
                nb = SimpleNamespace(update=lambda: None, hist=[])
                with mock.patch.object(l, "wake_up") as wake_m, \
                        mock.patch.object(l, "others_coming", return_value=None), \
                        mock.patch.object(l, "note_desktop"):
                    l.tick(nb)
                    wake_m.assert_not_called()

                new_eng = FakeEng(entry, where="card")

                def fake_start():
                    woke_ctx.append(l.cur.ctx)
                    l.pause_others()
                    l.install(new_eng)
                    return True

                with mock.patch.object(l, "start_or_give_up", side_effect=fake_start):
                    t_wake = threading.Thread(target=l.wake_up, daemon=True)
                    t_wake.start()
                    time.sleep(0.05)
                    # wake_up must still be waiting until unload completes stopped(old_eng)
                    self.assertEqual(woke_ctx, [])
                    self.assertEqual(systemctl_calls, [])

                    allow_stop_finish.set()
                    t_unload.join(3)
                    t_wake.join(3)

                self.assertEqual(unload_res, [{"unloaded": True, "unloading": False, "where": "asleep"}])
                self.assertEqual(woke_ctx, [8192])
                self.assertTrue(os.path.exists(serve.pause_flag("llama-router")))
                self.assertEqual(systemctl_calls, [
                    ["systemctl", "--user", "start", "llama-router"],
                    ["systemctl", "--user", "stop", "llama-router"],
                ])
                self.assertIs(l.engine, new_eng)
                self.assertIsNone(l._unloading)

    def test_make_plan_concurrent_reload_avoids_none_min_ctx_and_mixed_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            g1 = os.path.join(d, "g1.gguf")
            g2 = os.path.join(d, "g2.gguf")
            open(g1, "wb").close()
            open(g2, "wb").close()
            mcfg = os.path.join(d, "models.toml")
            no_cfg = os.path.join(d, "no-config.toml")
            with open(mcfg, "w") as f:
                f.write(f'folders = []\n[models.auto_m]\nfile = "{g1}"\n')

            a = SimpleNamespace(allow_gpu=True, idle=0, pause=[], threads=4, leave_gpu=0,
                                min_ctx=4096, port=9999, api_key=None, api_key_file=None,
                                files=[], default=None)
            config.use(config.load(os.devnull))

            # Case A: auto-ctx model reloaded during decide_ctx without setting ctx -> must retry, never min_ctx=None
            d_a = os.path.join(d, "runs_a")
            d_b = os.path.join(d, "runs_b")
            os.makedirs(d_a)
            os.makedirs(d_b)
            models_a, dflt_a = serve.catalog.load(None, mcfg)
            with mock.patch.object(serve, "RUNS", d_a), mock.patch.object(serve, "RUNTIME_DIR", d):
                l_a = serve.Lodger(a, models_a, dflt_a or "auto_m")
            l_a.models_file = mcfg
            l_a.note = lambda *_: None
            calls_a = []

            def fake_make_a(path, **kwargs):
                calls_a.append((path, kwargs))
                if len(calls_a) == 1:
                    with open(mcfg, "w") as f:
                        f.write(f'folders = []\n[models.auto_m]\nfile = "{g1}"\nflash-attn = "on"\n')
                    with mock.patch.object(serve.config, "PATH", no_cfg), mock.patch.object(l_a, "prepare"):
                        l_a.reload("SIGHUP")
                return {"refuse": None, "ctx": 16384, "ngl": 0}

            with mock.patch.object(serve.planner, "make", side_effect=fake_make_a):
                plan_a = l_a.make_plan(on_card=True, card=None)
            self.assertIsNone(plan_a["refuse"])
            self.assertEqual(plan_a["ctx"], 16384)
            final_kw = calls_a[-1][1]
            self.assertEqual(final_kw["min_ctx"], 16384)
            self.assertIn("--flash-attn", final_kw["extra"])
            self.assertEqual(final_kw["extra"][final_kw["extra"].index("--flash-attn") + 1], "on")

            # Case B: reload changes path, ctx, and flash-attn during decide_ctx -> never mix g1 + flash-attn off + 8192
            with open(mcfg, "w") as f:
                f.write(f'folders = []\n[models.m]\nfile = "{g1}"\nctx = 4096\nflash-attn = "off"\n')
            models_b, _ = serve.catalog.load(None, mcfg)
            with mock.patch.object(serve, "RUNS", d_b), mock.patch.object(serve, "RUNTIME_DIR", d):
                l_b = serve.Lodger(a, models_b, "m")
            l_b.models_file = mcfg
            l_b.note = lambda *_: None
            seen_b = []
            reloaded_b = False

            def reload_during_decide(entry, again=False):
                nonlocal reloaded_b
                if reloaded_b:
                    return
                reloaded_b = True
                with open(mcfg, "w") as f:
                    f.write(f'folders = []\n[models.m]\nfile = "{g2}"\nctx = 8192\nflash-attn = "on"\n')
                with mock.patch.object(serve.config, "PATH", no_cfg), mock.patch.object(l_b, "prepare"):
                    l_b.reload("asked to")

            def spy_make_b(path, **kwargs):
                seen_b.append((path, kwargs["target_ctx"], kwargs["min_ctx"], list(kwargs["extra"])))
                return {"refuse": None, "ctx": kwargs["target_ctx"], "ngl": 0}

            with mock.patch.object(l_b, "decide_ctx", side_effect=reload_during_decide), \
                    mock.patch.object(serve.planner, "make", side_effect=spy_make_b):
                plan_b = l_b.make_plan(on_card=True, card=None)
            self.assertIsNone(plan_b["refuse"])
            self.assertEqual(seen_b, [(g2, 8192, 8192, ["--flash-attn", "on"])])

    def test_default_model_fallback_skips_skipped_first_entry(self):
        with tempfile.TemporaryDirectory() as d:
            g1 = os.path.join(d, "broken.gguf")
            g2 = os.path.join(d, "old.gguf")
            g3 = os.path.join(d, "good.gguf")
            for p in (g1, g2, g3):
                open(p, "wb").close()
            mcfg = os.path.join(d, "models.toml")
            no_cfg = os.path.join(d, "no-config.toml")
            with open(mcfg, "w") as f:
                f.write(
                    f'folders = []\n[models.broken]\nfile = "{g1}"\nskip = "bad model"\n'
                    f'[models.old]\nfile = "{g2}"\n'
                )
            models, dflt = serve.catalog.load(None, mcfg)
            a = SimpleNamespace(allow_gpu=False, idle=0, pause=[], threads=4, leave_gpu=0,
                                min_ctx=4096, port=9999, api_key=None, api_key_file=None,
                                files=[], default=None)
            with mock.patch.object(serve, "RUNS", d), mock.patch.object(serve, "RUNTIME_DIR", d):
                l = serve.Lodger(a, models, "old")
            l.models_file = mcfg
            l.note = lambda *_: None
            with open(mcfg, "w") as f:
                f.write(
                    f'folders = []\n[models.broken]\nfile = "{g1}"\nskip = "bad model"\n'
                    f'[models.good]\nfile = "{g3}"\n'
                )
            with mock.patch.object(serve.config, "PATH", no_cfg), mock.patch.object(l, "prepare"):
                self.assertTrue(l.reload("asked to"))
            self.assertEqual(l.default, "good")
            self.assertEqual(l.cur.name, "good")
            self.assertIsNone(l.cur.skip)

            # Startup serve() default selection also skips skipped first entry
            captured = {}
            config.use(config.load(os.devnull))

            def capture_lodger(args, mods, default):
                captured["default"] = default
                return SimpleNamespace(out=d, cur=mods[default], asleep=False,
                                       decide_ctx=lambda *_: None, bring_up=lambda **_: True,
                                       prepare=lambda: None, monitor=lambda: None,
                                       _clear_slots=lambda: None, unpause=lambda: None,
                                       cv=threading.Condition(), closing=False, why="")

            orig_load = serve.catalog.load
            with mock.patch.object(serve.catalog, "CONFIG", mcfg), \
                    mock.patch.object(serve.catalog, "load",
                                      side_effect=lambda files=None, cfg=None: orig_load(files, cfg or mcfg)), \
                    mock.patch.object(serve, "Lodger", side_effect=capture_lodger), \
                    mock.patch.object(serve.fence, "reap_orphans", return_value=[]), \
                    mock.patch.object(serve, "unpause_all"), \
                    mock.patch.object(serve, "log"), \
                    mock.patch.object(serve.time, "sleep", side_effect=KeyboardInterrupt):
                rc = serve.serve(["--port", str(serve.free_port()), "--no-ollama"])
            self.assertEqual(rc, 0)
            self.assertEqual(captured["default"], "good")

            # All-skipped fallback returns first model key
            all_skip = {"broken": SimpleNamespace(skip="bad"), "other": SimpleNamespace(skip="worse")}
            self.assertEqual(serve._pick_default(all_skip), "broken")

    def test_h_body_chunked_501_413_400_and_bind_local_unexpected_v6_error(self):
        f = Front([])
        self.addCleanup(f.close)
        r501 = f.raw(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: gzip\r\n\r\n")
        self.assertIn(b" 501 ", r501.split(b"\r\n")[0])

        r400 = f.raw(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n-1\r\n\r\n"
        )
        self.assertIn(b" 400 ", r400.split(b"\r\n")[0])

        too_big = f"{serve.MAX_BODY + 1:x}\r\n".encode()
        r413 = f.raw(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n" + too_big
        )
        self.assertIn(b" 413 ", r413.split(b"\r\n")[0])

        v4_inst = mock.MagicMock()
        with mock.patch.object(serve, "_Server", return_value=v4_inst), \
                mock.patch.object(serve, "_Server6", side_effect=OSError(errno.EACCES, "denied")):
            with self.assertRaises(OSError) as cm:
                serve._bind_local(9999, mock.MagicMock())
            self.assertEqual(cm.exception.errno, errno.EACCES)
            v4_inst.server_close.assert_called_once()

    def test_ensure_ctx_retries_when_prepare_gen_changes_inside_todo_loop(self):
        with tempfile.TemporaryDirectory() as d:
            g1 = os.path.join(d, "a.gguf")
            g2 = os.path.join(d, "b.gguf")
            open(g1, "wb").close()
            open(g2, "wb").close()
            a = SimpleNamespace(allow_gpu=False, idle=0, pause=[], threads=4, leave_gpu=0,
                                min_ctx=4096, port=9999, api_key=None, api_key_file=None,
                                files=[], default=None)
            e1 = SimpleNamespace(name="a", skip=None, ctx=None, path=g1, reasoning=False,
                                 planning_args=lambda: [], args=lambda: [])
            e2 = SimpleNamespace(name="b", skip=None, ctx=None, path=g2, reasoning=False,
                                 planning_args=lambda: [], args=lambda: [])
            with mock.patch.object(serve, "RUNS", d), mock.patch.object(serve, "RUNTIME_DIR", d):
                l = serve.Lodger(a, {"a": e1, "b": e2}, "a")
            calls = []

            def dec(entry, again=False):
                calls.append(entry.name)
                if len(calls) == 1:
                    with l.cv:
                        l.prepare_gen += 1
                    return
                entry.ctx = 4096

            with mock.patch.object(l, "decide_ctx", side_effect=dec):
                snap = l.ensure_ctx()
            self.assertEqual(len(snap), 2)
            self.assertEqual(e1.ctx, 4096)
            self.assertEqual(e2.ctx, 4096)
            self.assertEqual(calls, ["a", "a", "b"])

    def test_tick_idle_and_unload_wanted_race_with_unload_stop_only_once(self):
        for mode in ("idle", "unload_wanted"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as rt:
                g1 = os.path.join(d, "m.gguf")
                open(g1, "wb").close()
                a = SimpleNamespace(allow_gpu=True, idle=1 if mode == "idle" else 0, pause=[], threads=4,
                                    leave_gpu=0, min_ctx=4096, port=9999, api_key=None, api_key_file=None,
                                    files=[], default=None)
                entry = SimpleNamespace(name="m", skip=None, ctx=4096, path=g1, reasoning=False,
                                        planning_args=lambda: [], args=lambda: [])
                stop_entered = threading.Event()
                allow_stop_finish = threading.Event()
                stop_calls = []
                unload_res = []
                triggered = False
                t_unload = None

                class SlowEng(FakeEng):
                    def stop(self):
                        stop_calls.append(threading.current_thread().name)
                        stop_entered.set()
                        allow_stop_finish.wait(5)
                        super().stop()

                    def alive(self):
                        nonlocal triggered, t_unload
                        if mode == "idle" and not triggered and threading.current_thread().name == "monitor-tick":
                            triggered = True
                            t_unload = threading.Thread(target=lambda: unload_res.append(l.unload()),
                                                        name="http-unload", daemon=True)
                            t_unload.start()
                            stop_entered.wait(2)
                        return super().alive()

                def hook_others():
                    nonlocal triggered, t_unload
                    if mode == "unload_wanted" and not triggered:
                        triggered = True
                        t_unload = threading.Thread(target=lambda: unload_res.append(l.unload()),
                                                    name="http-unload", daemon=True)
                        t_unload.start()
                        stop_entered.wait(2)
                    return None

                with mock.patch.object(serve, "RUNS", d), mock.patch.object(serve, "RUNTIME_DIR", rt):
                    l = serve.Lodger(a, {"m": entry}, "m")
                    l.note = lambda *_: None
                    l.models_file = os.path.join(d, "nonexistent.toml")
                    l.models_seen = None
                    l.asleep = False
                    eng = SlowEng(entry, where="card")
                    l.install(eng)
                    l.last_used = time.monotonic() - 120
                    if mode == "unload_wanted":
                        l.unload_wanted = "m: model file changed"
                    nb = SimpleNamespace(update=lambda: None, hist=[])
                    t_tick = threading.Thread(target=l.tick, args=(nb,), name="monitor-tick", daemon=True)
                    with mock.patch.object(l, "others_coming", side_effect=hook_others), \
                            mock.patch.object(l, "note_desktop"):
                        t_tick.start()
                        t_tick.join(3)
                        self.assertFalse(t_tick.is_alive())
                        self.assertIs(l._unloading, eng)
                        self.assertEqual(len(stop_calls), 1)
                        allow_stop_finish.set()
                        t_unload.join(3)
                    self.assertIn("asked to unload", l.why)
                    if mode == "unload_wanted":
                        with mock.patch.object(l, "others_coming", return_value=None), \
                                mock.patch.object(l, "note_desktop"):
                            l.tick(nb)
                        self.assertIsNone(l.unload_wanted)
                        self.assertTrue(l.why.startswith("asleep:"))
                self.assertEqual(stop_calls, ["http-unload"])
                self.assertEqual(unload_res, [{"unloaded": True, "unloading": False, "where": "asleep"}])
                self.assertIsNone(l._unloading)
                self.assertTrue(l.asleep)
                self.assertEqual(l.failures, 0)

    def test_tick_dead_engine_and_force_off_race_with_unload_do_not_corrupt_why_or_failures(self):
        for mode in ("dead", "force_off_early", "force_off_unplugged"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as rt:
                g1 = os.path.join(d, "m.gguf")
                open(g1, "wb").close()
                a = SimpleNamespace(allow_gpu=True, idle=0, pause=[], threads=4,
                                    leave_gpu=0, min_ctx=4096, port=9999, api_key=None, api_key_file=None,
                                    files=[], default=None)
                entry = SimpleNamespace(name="m", skip=None, ctx=4096, path=g1, reasoning=False,
                                        planning_args=lambda: [], args=lambda: [])
                stop_entered = threading.Event()
                allow_stop_finish = threading.Event()
                stop_calls = []
                finish_calls = []
                unload_res = []
                triggered = False
                t_unload = None

                class SlowEng(FakeEng):
                    def stop(self):
                        stop_calls.append(threading.current_thread().name)
                        stop_entered.set()
                        allow_stop_finish.wait(5)
                        super().stop()

                    def finish(self):
                        finish_calls.append(threading.current_thread().name)
                        super().finish()

                    def alive(self):
                        nonlocal triggered, t_unload
                        if mode == "dead" and not triggered and threading.current_thread().name == "monitor-tick":
                            triggered = True
                            t_unload = threading.Thread(target=lambda: unload_res.append(l.unload()),
                                                        name="http-unload", daemon=True)
                            t_unload.start()
                            stop_entered.wait(2)
                        return False if mode == "dead" else super().alive()

                def trigger_unload():
                    nonlocal triggered, t_unload
                    if not triggered:
                        triggered = True
                        t_unload = threading.Thread(target=lambda: unload_res.append(l.unload()),
                                                    name="http-unload", daemon=True)
                        t_unload.start()
                        stop_entered.wait(2)

                def hook_others():
                    if mode == "force_off_early":
                        trigger_unload()
                    return None

                def hook_unplugged():
                    if mode == "force_off_unplugged":
                        trigger_unload()
                        return "on battery"
                    return None

                with mock.patch.object(serve, "RUNS", d), mock.patch.object(serve, "RUNTIME_DIR", rt):
                    l = serve.Lodger(a, {"m": entry}, "m")
                    l.note = lambda *_: None
                    l.models_file = os.path.join(d, "nonexistent.toml")
                    l.models_seen = None
                    eng = SlowEng(entry, where="card")
                    l.install(eng)
                    if mode == "force_off_early":
                        l.force_off_card = True
                    nb = SimpleNamespace(update=lambda: None, hist=[])
                    t_tick = threading.Thread(target=l.tick, args=(nb,), name="monitor-tick", daemon=True)
                    with mock.patch.object(l, "others_coming", side_effect=hook_others), \
                            mock.patch.object(l, "unplugged", side_effect=hook_unplugged), \
                            mock.patch.object(l, "note_desktop"), \
                            mock.patch.object(l, "bring_up", side_effect=AssertionError("must not bring_up")), \
                            mock.patch.object(l, "retry_later", side_effect=AssertionError("must not retry_later")):
                        t_tick.start()
                        t_tick.join(3)
                        self.assertFalse(t_tick.is_alive())
                        self.assertIs(l._unloading, eng)
                        self.assertEqual(len(stop_calls), 1)
                        allow_stop_finish.set()
                        t_unload.join(3)
                self.assertEqual(stop_calls, ["http-unload"])
                self.assertEqual(finish_calls, [])
                self.assertEqual(unload_res, [{"unloaded": True, "unloading": False, "where": "asleep"}])
                self.assertIsNone(l._unloading)
                self.assertFalse(l.force_off_card)
                self.assertTrue(l.asleep)
                self.assertEqual(l.failures, 0)
                self.assertIn("asked to unload", l.why)

    def test_wake_up_start_or_give_up_race_with_unload_avoids_pause_and_fail_cooldown(self):
        for phase in ("decide_ctx", "before_pause"):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as rt:
                g1 = os.path.join(d, "m.gguf")
                open(g1, "wb").close()
                a = SimpleNamespace(allow_gpu=True, idle=1, pause=["llama-router"], threads=4,
                                    leave_gpu=0, min_ctx=4096, port=9999, api_key=None, api_key_file=None,
                                    files=[], default=None)
                entry = SimpleNamespace(name="m", skip=None, ctx=4096, path=g1, reasoning=False,
                                        planning_args=lambda: [], args=lambda: [])
                pause_calls = []
                unpause_calls = []
                make_plan_calls = []
                unload_res = []

                with mock.patch.object(serve, "RUNS", d), mock.patch.object(serve, "RUNTIME_DIR", rt):
                    l = serve.Lodger(a, {"m": entry}, "m")
                    l.note = lambda *_: None
                    l.asleep = True
                    l.wake = True

                    def run_unload():
                        t = threading.Thread(target=lambda: unload_res.append(l.unload()), daemon=True)
                        t.start()
                        t.join(2)

                    def fake_decide(ent, again=False):
                        if phase == "decide_ctx":
                            run_unload()

                    def fake_dgpu():
                        if phase == "before_pause":
                            run_unload()
                        return None

                    with mock.patch.object(l, "decide_ctx", side_effect=fake_decide), \
                            mock.patch.object(l, "pause_others", side_effect=lambda: pause_calls.append(1)), \
                            mock.patch.object(l, "unpause", side_effect=lambda: unpause_calls.append(1)), \
                            mock.patch.object(l, "make_plan", side_effect=lambda *_, **__: make_plan_calls.append(1)), \
                            mock.patch.object(serve.sysmem, "dgpu", side_effect=fake_dgpu):
                        l.wake_up()

                self.assertEqual(len(unload_res), 1)
                self.assertEqual(pause_calls, [])
                self.assertEqual(unpause_calls, [])
                self.assertEqual(make_plan_calls, [])
                self.assertEqual(l.failed, {})
                self.assertEqual(l.failures, 0)
                self.assertTrue(l.asleep)
                self.assertIsNone(l.unload_wanted)
                self.assertIsNone(l.launching)
                self.assertIn("asked to unload", l.why)

    def test_grow_wait_contention_rollback_vs_unload_stops_old_and_stays_asleep(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as rt:
            g1 = os.path.join(d, "m.gguf")
            open(g1, "wb").close()
            a = SimpleNamespace(allow_gpu=True, idle=0, pause=[], threads=4,
                                leave_gpu=0, min_ctx=4096, port=9999, api_key=None, api_key_file=None,
                                files=[], default=None)
            entry = SimpleNamespace(name="m", skip=None, ctx=4096, path=g1, reasoning=False,
                                    planning_args=lambda: [], args=lambda: [])

            class CountEng(FakeEng):
                def __init__(self, ent, where="processor"):
                    super().__init__(ent, where=where)
                    self.stop_calls = 0

                def stop(self):
                    self.stop_calls += 1
                    super().stop()

            with mock.patch.object(serve, "RUNS", d), mock.patch.object(serve, "RUNTIME_DIR", rt):
                l = serve.Lodger(a, {"m": entry}, "m")
                l.note = lambda *_: None
                l.models_file = os.path.join(d, "nonexistent.toml")
                l.models_seen = None
                l.asleep = False
                l.quiet_since = time.monotonic() - serve.QUIET_SECONDS - 10
                l.last_aside = 0.0
                old = CountEng(entry, where="processor")
                new = CountEng(entry, where="card")
                l.install(old)

                unload_res = []
                nb_calls = 0

                def fake_nb_update():
                    nonlocal nb_calls
                    nb_calls += 1
                    if nb_calls == 2:
                        t = threading.Thread(target=lambda: unload_res.append(l.unload()), daemon=True)
                        t.start()
                        t.join(2)
                        return "game busy"
                    return None

                def fake_launch(want_card, card_only=False):
                    with l.cv:
                        l.busy[old] = 1
                    return new

                nb = SimpleNamespace(update=fake_nb_update, hist=[])
                with mock.patch.object(l, "others_coming", return_value=None), \
                        mock.patch.object(l, "note_desktop"), \
                        mock.patch.object(l, "unplugged", return_value=None), \
                        mock.patch.object(l, "make_plan", return_value={"refuse": None, "ngl": 10, "ctx": 4096}), \
                        mock.patch.object(l, "launch", side_effect=fake_launch):
                    l.tick(nb)

            self.assertEqual(unload_res, [{"unloaded": True, "unloading": False, "where": "asleep"}])
            self.assertFalse(old.alive())
            self.assertEqual(old.stop_calls, 1)
            self.assertFalse(new.alive())
            self.assertEqual(new.stop_calls, 1)
            self.assertTrue(l.asleep)
            self.assertIsNone(l.engine)
            self.assertIsNone(l.why_off_card)
            self.assertIn("asked to unload", l.why)

    def test_grow_install_immediate_unload_stops_displaced_old_engine(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as rt:
            g1 = os.path.join(d, "m.gguf")
            open(g1, "wb").close()
            a = SimpleNamespace(allow_gpu=True, idle=0, pause=[], threads=4,
                                leave_gpu=0, min_ctx=4096, port=9999, api_key=None, api_key_file=None,
                                files=[], default=None)
            entry = SimpleNamespace(name="m", skip=None, ctx=4096, path=g1, reasoning=False,
                                    planning_args=lambda: [], args=lambda: [])

            class CountEng(FakeEng):
                def __init__(self, ent, where="processor"):
                    super().__init__(ent, where=where)
                    self.stop_calls = 0

                def stop(self):
                    self.stop_calls += 1
                    super().stop()

            with mock.patch.object(serve, "RUNS", d), mock.patch.object(serve, "RUNTIME_DIR", rt):
                l = serve.Lodger(a, {"m": entry}, "m")
                l.note = lambda *_: None
                l.models_file = os.path.join(d, "nonexistent.toml")
                l.models_seen = None
                l.asleep = False
                l.quiet_since = time.monotonic() - serve.QUIET_SECONDS - 10
                l.last_aside = 0.0
                old = CountEng(entry, where="processor")
                new = CountEng(entry, where="card")
                l.install(old)

                unload_res = []
                orig_install = l.install

                def wrap_install(eng):
                    res = orig_install(eng)
                    if eng is new:
                        t = threading.Thread(target=lambda: unload_res.append(l.unload()), daemon=True)
                        t.start()
                        t.join(2)
                    return res

                nb = SimpleNamespace(update=lambda: None, hist=[])
                with mock.patch.object(l, "others_coming", return_value=None), \
                        mock.patch.object(l, "note_desktop"), \
                        mock.patch.object(l, "make_plan", return_value={"refuse": None, "ngl": 10, "ctx": 4096}), \
                        mock.patch.object(l, "launch", return_value=new), \
                        mock.patch.object(l, "install", side_effect=wrap_install):
                    l.tick(nb)

            self.assertEqual(unload_res, [{"unloaded": True, "unloading": False, "where": "asleep"}])
            self.assertFalse(old.alive())
            self.assertEqual(old.stop_calls, 1)
            self.assertFalse(new.alive())
            self.assertEqual(new.stop_calls, 1)
            self.assertTrue(l.asleep)
            self.assertIsNone(l.engine)

    def test_grow_wait_unloaded_during_grow_preserves_next_ctx_while_new_runs(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as rt:
            g1 = os.path.join(d, "m.gguf")
            open(g1, "wb").close()
            a = SimpleNamespace(allow_gpu=True, idle=0, pause=[], threads=4,
                                leave_gpu=0, min_ctx=4096, port=9999, api_key=None, api_key_file=None,
                                files=[], default=None)
            entry = SimpleNamespace(name="m", skip=None, ctx=4096, path=g1, reasoning=False,
                                    planning_args=lambda: [], args=lambda: [])

            class CountEng(FakeEng):
                def __init__(self, ent, where="processor"):
                    super().__init__(ent, where=where)
                    self.stop_calls = 0

                def stop(self):
                    self.stop_calls += 1
                    super().stop()

            with mock.patch.object(serve, "RUNS", d), mock.patch.object(serve, "RUNTIME_DIR", rt):
                l = serve.Lodger(a, {"m": entry}, "m")
                l.note = lambda *_: None
                l.models_file = os.path.join(d, "nonexistent.toml")
                l.models_seen = None
                l.asleep = False
                l.quiet_since = time.monotonic() - serve.QUIET_SECONDS - 10
                l.last_aside = 0.0
                old = CountEng(entry, where="processor")
                new = CountEng(entry, where="card")
                l.install(old)
                l.next_ctx[entry.name] = 8192

                nb_calls = 0

                def fake_nb_update():
                    nonlocal nb_calls
                    nb_calls += 1
                    if nb_calls == 2:
                        with l.cv:
                            del l.busy[old]
                            l.cv.notify_all()
                    return None

                def fake_launch(want_card, card_only=False):
                    with l.cv:
                        l.busy[old] = 1
                    return new

                orig_install = l.install

                def wrap_install(eng):
                    res = orig_install(eng)
                    if eng is new:
                        with l.cv:
                            l.busy[new] = 1
                            l.unload_wanted = "asked to unload"
                    return res

                nb = SimpleNamespace(update=fake_nb_update, hist=[])
                with mock.patch.object(l, "others_coming", return_value=None), \
                        mock.patch.object(l, "note_desktop"), \
                        mock.patch.object(l, "unplugged", return_value=None), \
                        mock.patch.object(l, "make_plan", return_value={"refuse": None, "ngl": 10, "ctx": 4096}), \
                        mock.patch.object(l, "launch", side_effect=fake_launch), \
                        mock.patch.object(l, "install", side_effect=wrap_install):
                    l.tick(nb)

                self.assertIs(l.engine, new)
                self.assertFalse(old.alive())
                self.assertEqual(old.stop_calls, 1)
                self.assertTrue(new.alive())
                self.assertEqual(entry.ctx, 4096)
                self.assertEqual(l.next_ctx, {"m": 8192})

                l.release(new)
                with mock.patch.object(l, "others_coming", return_value=None), \
                        mock.patch.object(l, "note_desktop"):
                    l.tick(nb)
                self.assertIsNone(l.engine)
                self.assertTrue(l.asleep)
                self.assertFalse(new.alive())
                self.assertEqual(new.stop_calls, 1)
                self.assertEqual(entry.ctx, 8192)
                self.assertEqual(l.next_ctx, {})

    def test_bring_up_card_rejected_by_unload_or_reload_unpauses_and_holds_launching(self):
        for mode in ("unload", "reload_remove", "reload_path"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as rt:
                g1 = os.path.join(d, "m1.gguf")
                g2 = os.path.join(d, "m2.gguf")
                open(g1, "wb").close()
                open(g2, "wb").close()
                mcfg = os.path.join(d, "models.toml")
                with open(mcfg, "w") as f:
                    f.write(f'folders = []\n[models.m]\nfile = "{g1}"\nctx = 4096\n')
                a = SimpleNamespace(allow_gpu=True, idle=0, pause=["llama-router"], threads=4,
                                    leave_gpu=0, min_ctx=4096, port=9999, api_key=None, api_key_file=None,
                                    files=[], default=None)
                models, default = serve.catalog.load(None, mcfg)
                default = serve._pick_default(models, fallback=default)
                systemctl_calls = []

                def fake_subproc_run(cmd, **kw):
                    systemctl_calls.append(list(cmd))
                    return mock.Mock(returncode=0, stdout="", stderr="")

                class ReadyCardEng(FakeEng):
                    def __init__(self, entry, where="card"):
                        super().__init__(entry, where=where)
                        self.started = time.monotonic()

                    def wait_ready(self, abort=None):
                        return True

                with mock.patch.object(serve, "RUNS", d), \
                        mock.patch.object(serve, "RUNTIME_DIR", rt), \
                        mock.patch.object(serve.config, "PATH", os.path.join(d, "no-config.toml")), \
                        mock.patch.object(serve, "unit_active", return_value=True), \
                        mock.patch.object(serve.subprocess, "run", side_effect=fake_subproc_run), \
                        mock.patch.object(serve.sysmem, "dgpu", return_value=None), \
                        mock.patch.object(serve, "gpu_blockers", return_value=None):
                    l = serve.Lodger(a, models, default)
                    systemctl_calls.clear()
                    l.note = lambda *_: None
                    l.models_file = mcfg
                    l.models_seen = l.models_stat()
                    l.asleep = False
                    eng = ReadyCardEng(l.cur, where="card")
                    unload_obs = []
                    orig_install = l.install

                    def wrap_install(arg):
                        if mode == "unload":
                            t = threading.Thread(
                                target=lambda: unload_obs.append((l.unload(), eng.alive())),
                                daemon=True,
                            )
                            t.start()
                            t.join(2)
                        elif mode == "reload_remove":
                            with open(mcfg, "w") as f:
                                f.write(f'folders = []\n[models.other]\nfile = "{g2}"\nctx = 4096\n')
                            self.assertTrue(l.reload("removed cur"))
                        else:
                            with open(mcfg, "w") as f:
                                f.write(f'folders = []\n[models.m]\nfile = "{g2}"\nctx = 4096\n')
                            self.assertTrue(l.reload("changed path"))
                        return orig_install(arg)

                    with mock.patch.object(l, "card_settled", return_value=False), \
                            mock.patch.object(l, "pausable_busy", return_value=None), \
                            mock.patch.object(l, "make_plan", return_value={"refuse": None, "ngl": 10, "ctx": 4096}), \
                            mock.patch.object(l, "_make_engine", return_value=eng), \
                            mock.patch.object(l, "install", side_effect=wrap_install):
                        ok = l.bring_up(want_card=True)

                self.assertFalse(ok)
                self.assertFalse(eng.alive())
                self.assertIsNone(l.engine)
                self.assertIsNone(l.launching)
                self.assertIsNone(l.unload_wanted)
                self.assertFalse(os.path.exists(serve.pause_flag("llama-router")))
                self.assertEqual(systemctl_calls, [
                    ["systemctl", "--user", "stop", "llama-router"],
                    ["systemctl", "--user", "start", "llama-router"],
                ])
                if mode == "unload":
                    self.assertEqual(unload_obs, [({"unloaded": False, "unloading": True, "where": None}, True)])
                    self.assertTrue(l.asleep)
                elif mode == "reload_remove":
                    self.assertTrue(l.asleep)
                    self.assertEqual(l.cur.name, "other")
                else:
                    self.assertFalse(l.asleep)

    def test_grow_unload_between_launch_and_install_stops_both_and_sleeps(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as rt:
            g1 = os.path.join(d, "m.gguf")
            open(g1, "wb").close()
            a = SimpleNamespace(allow_gpu=True, idle=0, pause=["llama-router"], threads=4,
                                leave_gpu=0, min_ctx=4096, port=9999, api_key=None, api_key_file=None,
                                files=[], default=None)
            entry = SimpleNamespace(name="m", skip=None, ctx=4096, path=g1, reasoning=False,
                                    planning_args=lambda: [], args=lambda: [])
            systemctl_calls = []

            def fake_subproc_run(cmd, **kw):
                systemctl_calls.append(list(cmd))
                return mock.Mock(returncode=0, stdout="", stderr="")

            class ReadyCardEng(FakeEng):
                def __init__(self, ent, where="card"):
                    super().__init__(ent, where=where)
                    self.started = time.monotonic()

                def wait_ready(self, abort=None):
                    return True

            with mock.patch.object(serve, "RUNS", d), \
                    mock.patch.object(serve, "RUNTIME_DIR", rt), \
                    mock.patch.object(serve, "unit_active", return_value=True), \
                    mock.patch.object(serve.subprocess, "run", side_effect=fake_subproc_run), \
                    mock.patch.object(serve.sysmem, "dgpu", return_value=None), \
                    mock.patch.object(serve, "gpu_blockers", return_value=None):
                l = serve.Lodger(a, {"m": entry}, "m")
                systemctl_calls.clear()
                l.note = lambda *_: None
                l.models_file = os.path.join(d, "nonexistent.toml")
                l.models_seen = None
                l.asleep = False
                l.quiet_since = time.monotonic() - serve.QUIET_SECONDS - 10
                l.last_aside = 0.0
                old = FakeEng(entry, where="processor")
                new = ReadyCardEng(entry, where="card")
                l.install(old)

                unload_obs = []
                orig_install = l.install

                def wrap_install(eng):
                    if eng is new:
                        t = threading.Thread(
                            target=lambda: unload_obs.append((l.unload(), new.alive(), old.alive())),
                            daemon=True,
                        )
                        t.start()
                        t.join(2)
                    return orig_install(eng)

                nb = SimpleNamespace(update=lambda: None, hist=[])
                with mock.patch.object(l, "others_coming", return_value=None), \
                        mock.patch.object(l, "note_desktop"), \
                        mock.patch.object(l, "card_settled", return_value=False), \
                        mock.patch.object(l, "pausable_busy", return_value=None), \
                        mock.patch.object(l, "make_plan", return_value={"refuse": None, "ngl": 10, "ctx": 4096}), \
                        mock.patch.object(l, "_make_engine", return_value=new), \
                        mock.patch.object(l, "install", side_effect=wrap_install):
                    l.tick(nb)

            self.assertEqual(unload_obs, [({"unloaded": False, "unloading": True, "where": "processor"}, True, True)])
            self.assertTrue(l.asleep)
            self.assertIsNone(l.engine)
            self.assertIsNone(l.launching)
            self.assertIsNone(l.unload_wanted)
            self.assertFalse(new.alive())
            self.assertFalse(old.alive())
            self.assertFalse(os.path.exists(serve.pause_flag("llama-router")))
            self.assertEqual(systemctl_calls, [
                ["systemctl", "--user", "stop", "llama-router"],
                ["systemctl", "--user", "start", "llama-router"],
            ])

    def test_decide_ctx_again_does_not_grow_full_gpu_into_partial_offload_and_syncs_pi(self):
        with tempfile.TemporaryDirectory() as d:
            g1 = os.path.join(d, "qwen4.gguf")
            open(g1, "wb").close()
            mcfg = os.path.join(d, "models.toml")
            with open(mcfg, "w") as f:
                f.write(f'folders = []\n[models.qwen4]\nfile = "{g1}"\n')
            models, dflt = serve.catalog.load(None, mcfg)
            a = SimpleNamespace(allow_gpu=True, idle=0, pause=[], threads=4, leave_gpu=0,
                                min_ctx=4096, port=8181, api_key=None, api_key_file=None,
                                files=[], default=None)
            with mock.patch.object(serve, "RUNS", d), mock.patch.object(serve, "RUNTIME_DIR", d):
                l = serve.Lodger(a, models, dflt or "qwen4")
            l.note = lambda *_: None
            entry = l.models["qwen4"]
            fake_card = SimpleNamespace(free=lambda: 28 * serve.GiB, integrated=False)
            gpu_plan_res = {"refuse": None, "ctx": 49152, "ngl": 42, "layers": 41, "ngl_layers": 41, "n_cpu_moe": 0}

            def fake_make(path, **kw):
                if kw.get("cpu_only"):
                    return {"refuse": None, "ctx": 131072, "ngl": 0}
                return dict(gpu_plan_res)

            pi_calls = []
            with mock.patch.object(serve.sysmem, "dgpu", return_value=fake_card), \
                    mock.patch.object(serve.planner, "make", side_effect=fake_make), \
                    mock.patch.object(serve.config, "extra", return_value=True), \
                    mock.patch.object(serve, "write_pi_config", side_effect=lambda *args: pi_calls.append(args)):
                # Initial decision fits full GPU at 49152
                l.decide_ctx(entry, again=False)
                self.assertEqual(entry.ctx, 49152)
                self.assertIn("qwen4", l.auto_ctx_full)
                self.assertEqual(pi_calls, [])

                # VRAM drops -> partial offload (n_cpu_moe=11) wants 131072 -> MUST NOT grow out of full-GPU 49152
                gpu_plan_res.update(ctx=131072, n_cpu_moe=11)
                l.decide_ctx(entry, again=True)
                self.assertEqual(entry.ctx, 49152)
                self.assertEqual(pi_calls, [])

                # More VRAM frees up -> full GPU fits 65536 -> grows and syncs pi config
                gpu_plan_res.update(ctx=65536, n_cpu_moe=0)
                l.decide_ctx(entry, again=True)
                self.assertEqual(entry.ctx, 65536)
                self.assertEqual(len(pi_calls), 1)
                self.assertEqual(pi_calls[0][1][0]["context_window"], 65536)

                # Saved slot present -> never shrink auto_ctx even if full-GPU ctx drops
                l.saved_slots["qwen4"] = ("slot.bin", entry.path, 65536)
                gpu_plan_res.update(ctx=49152, n_cpu_moe=0)
                l.decide_ctx(entry, again=True)
                self.assertEqual(entry.ctx, 65536)
                self.assertEqual(len(pi_calls), 1)

                # No saved slot -> steps down to full-GPU ctx to avoid spilling experts to CPU, then grows back later
                l.saved_slots.clear()
                l.decide_ctx(entry, again=True)
                self.assertEqual(entry.ctx, 49152)
                self.assertEqual(len(pi_calls), 2)
                self.assertEqual(pi_calls[1][1][0]["context_window"], 49152)

                gpu_plan_res.update(ctx=131072, n_cpu_moe=0)
                l.decide_ctx(entry, again=True)
                self.assertEqual(entry.ctx, 131072)
                self.assertEqual(len(pi_calls), 3)

    def test_server_silences_benign_client_disconnects(self):
        srv = serve._Server.__new__(serve._Server)
        for exc_cls in (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                try:
                    raise exc_cls("client went away")
                except exc_cls:
                    srv.handle_error(None, ("127.0.0.1", 12345))
            self.assertEqual(err.getvalue(), "")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            try:
                raise RuntimeError("real server bug")
            except RuntimeError:
                srv.handle_error(None, ("127.0.0.1", 12345))
        self.assertIn("real server bug", err.getvalue())


class ElasticResidencyAndSlotTeleportTest(unittest.TestCase):
    def tearDown(self):
        config.use(None)

    def test_engine_stop_disarms_watchdog_before_fence_stop_and_aborts_conns(self):
        order = []
        eng = object.__new__(serve.Engine)
        eng.stopping = False
        eng._conn_lock = threading.Lock()
        eng._conns = set()

        class FakeFlag:
            def set(self):
                order.append("wd.stop_flag.set")

        class FakeConn:
            def __init__(self):
                self.closed = False
                self.sock = mock.Mock()

            def close(self):
                self.closed = True
                order.append("conn.close")

        c = FakeConn()
        eng.register_conn(c)
        eng.wd = SimpleNamespace(stop_flag=FakeFlag())
        eng.fence = SimpleNamespace(stop=lambda: order.append("fence.stop"))
        eng.finish = lambda: order.append("finish")
        eng.stop()
        self.assertTrue(eng.stopping)
        self.assertTrue(c.closed)
        self.assertEqual(order, ["wd.stop_flag.set", "conn.close", "fence.stop", "finish"])
        # unregister_conn on already-cleared set is safe
        eng.unregister_conn(c)

    def test_engine_passes_cache_reuse_mmproj_offload_and_records_proj_work_est(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(serve, "RUNTIME_DIR", d), \
                mock.patch.object(serve, "RUNS", d), \
                mock.patch.object(serve.fence, "Fenced") as fenced, \
                mock.patch.object(serve.fence, "mode", return_value=("none", "")), \
                mock.patch.object(serve.engine, "tool", side_effect=lambda name: "/llama/bin/" + name), \
                mock.patch.object(serve.engine, "device_args", return_value=(["-ngl", "99"], {})), \
                mock.patch.object(serve.engine, "supports_flag", side_effect=lambda ldir, flag: flag == "--cache-reuse"), \
                mock.patch.object(serve.sysmem, "dgpu", return_value=None), \
                mock.patch.object(serve, "Watchdog") as wd_cls:
            wd_inst = mock.Mock(
                stop_flag=threading.Event(),
                peak={"model_vram": 4000, "model_gtt": 0},
                reason=None,
                card=SimpleNamespace(integrated=False),
            )
            wd_cls.return_value = wd_inst
            fenced.return_value = mock.Mock(pids=lambda: [], close=lambda: None, stop=lambda: None)
            plan = {
                "model": "/m.gguf", "ctx": 8192, "threads": 4, "ngl": 99, "n_cpu_moe": 0,
                "gpu_est": 3000, "llama_gpu_est": 2500, "beside_llama": 200, "proj_work_est": 512,
                "mmproj_offload": False, "cache_reuse": 256, "ram_cap": 1 << 30, "keep": 1 << 30,
                "ram_weights": 1024,
            }
            entry = SimpleNamespace(name="vlm", args=lambda: [])
            def cb(info):
                return None
            e = serve.Engine(plan, entry, d, on_evict=cb)
            cmd = fenced.call_args[0][0]
            self.assertIn("--no-mmproj-offload", cmd)
            self.assertEqual(cmd[cmd.index("--cache-reuse") + 1], "256")
            self.assertIs(wd_cls.call_args.kwargs.get("on_evict"), cb)
            self.assertEqual(wd_cls.call_args.kwargs.get("cpu_weights"), 1024)
            e.ready_at = time.monotonic() - 20
            e.finish()
            with open(os.path.join(d, "calibration.jsonl")) as f:
                row = json.loads(f.readline())
            self.assertEqual(row["beside_llama"], 200)
            self.assertEqual(row["proj_work_est"], 512)

    def test_tmpfs_two_tier_slot_cache_quota_demote_promote_and_close_cleanup(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as fake_shm:
            fake_vfs = mock.Mock(f_bavail=4 * 1024 * 1024, f_frsize=1024)
            with mock.patch.object(serve, "RUNS", d), \
                    mock.patch.object(serve, "SHM_DIR", fake_shm), \
                    mock.patch.object(serve.os, "statvfs", return_value=fake_vfs), \
                    mock.patch.object(serve.doctor, "_mount_fs_type", return_value="tmpfs"):
                a = SimpleNamespace(allow_gpu=False, idle=0, pause=[], threads=4, leave_gpu=0,
                                    min_ctx=4096, port=9999, api_key=None, api_key_file=None,
                                    files=[], default=None)
                models = {"a": SimpleNamespace(name="a", skip=None, ctx=4096, path="/a.gguf",
                                               reasoning=False, planning_args=lambda: [], args=lambda: [])}
                l = serve.Lodger(a, models, "a")
                self.assertTrue(l._slot_dir_is_tmpfs)
                self.assertTrue(l.slot_dir.startswith(fake_shm))
                shm_root = l._shm_root
                self.assertTrue(os.path.isdir(l.slot_dir))
                self.assertEqual(stat.S_IMODE(os.stat(l.slot_dir).st_mode), 0o700)

                # Write two hot slot files and verify LRU quota trims the older one
                f1 = os.path.join(l.slot_dir, "old.bin")
                f2 = os.path.join(l.slot_dir, "new.bin")
                with open(f1, "wb") as fp:
                    fp.write(b"x" * 1000)
                os.utime(f1, (100, 100))
                with open(f2, "wb") as fp:
                    fp.write(b"y" * 1000)
                os.utime(f2, (200, 200))
                l.saved_slots["old"] = ("old.bin", "/old.gguf", 4096, "f16", "f16")
                l.saved_slots["a"] = ("new.bin", "/a.gguf", 4096, "q8_0", "q8_0")
                l.max_slot_bytes = 1200
                l._enforce_slot_quota(keep_files=("new.bin",))
                self.assertFalse(os.path.exists(f1))
                self.assertNotIn("old", l.saved_slots)
                self.assertTrue(os.path.exists(f2))

                # Demote to warm disk tier (sleep / RAM pressure), then promote back on restore
                self.assertTrue(l._demote_slot_file("new.bin"))
                self.assertFalse(os.path.exists(f2))
                warm_f2 = os.path.join(l.warm_slot_dir, "new.bin")
                self.assertTrue(os.path.exists(warm_f2))
                self.assertTrue(l._promote_slot_file("new.bin"))
                self.assertTrue(os.path.exists(f2))

                # close() cleans up /dev/shm directory completely
                l.close()
                self.assertFalse(os.path.exists(shm_root))

    def test_slot_helpers_dynamic_timeout_wait_idle_and_kv_pinning(self):
        # Spin up a tiny HTTP server implementing /slots and /slots/0?action=...
        state = {"is_processing": True, "next_token": [{"n_decoded": 12}], "calls": 0}

        class SlotH(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                state["calls"] += 1
                if state["calls"] >= 2:
                    state["is_processing"] = False
                body = json.dumps([{"id": 0, "is_processing": state["is_processing"],
                                    "next_token": state["next_token"]}]).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = b"{}"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), SlotH)
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))

        l = lodger()
        self.addCleanup(l.close)
        l.note = lambda *_: None
        e = FakeEng(l.models["a"], where="card")
        e.port = httpd.server_address[1]
        e.auth = lambda: {}
        e.plan = {"model": "/a.gguf", "ctx": 65536, "ngl": 40, "cache_type_k": "q8_0", "cache_type_v": "q8_0"}

        # Dynamic timeout scales with ctx
        self.assertEqual(l._slot_timeout(e), 32.0)
        self.assertTrue(l._wait_slot_idle(e, timeout=1.0))
        self.assertTrue(l._slot_has_tokens(e))
        self.assertTrue(l._save_slot(e, "move.bin", record=True))
        self.assertEqual(l.slot_saves, 1)
        self.assertEqual(l.saved_slots["a"], ("move.bin", "/a.gguf", 65536, "q8_0", "q8_0"))

        # Empty slot returns False from _slot_has_tokens and skips saving
        state["next_token"] = []
        self.assertFalse(l._slot_has_tokens(e))
        self.assertFalse(l._save_slot(e, "empty.bin", record=False))

        # make_plan pins KV types from saved_slots
        seen_kw = {}

        def capture_make(path, **kw):
            seen_kw.update(kw)
            return {"refuse": None, "ngl": 0, "ctx": 65536, "cache_type_k": "q8_0", "cache_type_v": "q8_0"}

        with mock.patch.object(serve.planner, "make", side_effect=capture_make):
            l.make_plan(on_card=False, card=None)
        self.assertEqual(seen_kw.get("pin_kv"), ("q8_0", "q8_0"))

        # Mismatched KV type on restore skips restore and cleans up slot file
        l.models["a"].ctx = 65536
        l.saved_slots["a"] = ("move.bin", "/a.gguf", 65536, "q8_0", "q8_0")
        plan_f16 = {"refuse": None, "ngl": 0, "ctx": 65536, "threads": 4, "n_cpu_moe": 0,
                    "keep": 0, "model": "/a.gguf", "cache_type_k": "f16", "cache_type_v": "f16"}
        restore_calls = []

        def fake_ready(p, snap, out, card):
            eng = FakeEng(l.models["a"], where="processor")
            eng.started = time.monotonic()
            eng.wait_ready = lambda abort=None: True
            return eng

        with mock.patch.object(l, "make_plan", return_value=plan_f16), \
                mock.patch.object(l, "_make_engine", side_effect=fake_ready), \
                mock.patch.object(l, "_restore_slot", side_effect=lambda *a: restore_calls.append(a) or True), \
                mock.patch.object(l, "watched", return_value=True):
            eng = l.launch(want_card=False)
        self.assertIsNotNone(eng)
        self.assertEqual(restore_calls, [])

    def test_cooperative_soft_evict_memory_elastic_shrink_and_cpu_fallback(self):
        l = lodger(allow_gpu=True)
        self.addCleanup(l.close)
        l.note = lambda *_: None
        e = FakeEng(l.models["a"], where="card")
        e.port = 12345
        e.auth = lambda: {}
        e.plan = {"model": "/a.gguf", "ctx": 4096, "ngl": 40, "n_cpu_moe": 0, "gpu_est": 8 * serve.GiB}
        aborted = []
        e.abort_active_conns = lambda: aborted.append(1)
        l.install(e)
        l.card_since = time.monotonic() - 10

        shrunk_e = FakeEng(l.models["a"], where="card")
        shrunk_e.plan = {"model": "/a.gguf", "ctx": 4096, "ngl": 32, "n_cpu_moe": 4, "degraded": True,
                         "gpu_est": 5 * serve.GiB}
        bring_calls = []

        def fake_bring_up(want_card, card_only=False, extra_leave=None, skip_settle=False):
            bring_calls.append((want_card, card_only, extra_leave, skip_settle))
            if want_card:
                l.install(shrunk_e)
                return True
            return False

        nb = SimpleNamespace(update=lambda: None, blocker_alive=lambda pids: True)
        l._on_evict(e, {"kind": "memory", "reason": "blender took 1 GiB", "app": "blender",
                        "bytes": 1 * serve.GiB, "pids": (4242,)})
        with mock.patch.object(l, "_slot_action", return_value=True), \
                mock.patch.object(l, "make_plan", return_value=dict(shrunk_e.plan, refuse=None)), \
                mock.patch.object(l, "bring_up", side_effect=fake_bring_up), \
                mock.patch.object(l, "others_coming", return_value=None), \
                mock.patch.object(l, "note_desktop"), \
                mock.patch.object(serve.sysmem, "dgpu", return_value=SimpleNamespace(
                    total=lambda: 16 * serve.GiB, asleep=lambda: False, integrated=False, memory=lambda: None)):
            l.tick(nb)

        self.assertEqual(aborted, [1])
        self.assertTrue(e.stopped)
        self.assertEqual(l.shrinks, 1)
        self.assertEqual(l.extra_leave_gpu, 2 * serve.GiB)
        self.assertEqual(l.quiet_needed, serve.QUIET_SECONDS)   # no 30-min CPU-exile backoff on shrink
        self.assertEqual(l.blocker_pids, (4242,))
        self.assertIs(l.engine, shrunk_e)
        self.assertEqual(l.status()["residency"]["gear"], "shrunk_gpu")
        self.assertEqual(bring_calls[0][2], 2 * serve.GiB)
        self.assertTrue(bring_calls[0][3])

        # Compute soft-evict steps aside straight to CPU and records blocker pids
        cpu_e = FakeEng(l.models["a"], where="processor")
        l._on_evict(shrunk_e, {"kind": "compute", "reason": "game busy 95%", "app": "game",
                               "bytes": 0, "pids": (9999,)})
        with mock.patch.object(l, "_slot_action", return_value=True), \
                mock.patch.object(l, "unpause"), \
                mock.patch.object(l, "unplugged", return_value=None), \
                mock.patch.object(l, "bring_up", side_effect=lambda want_card, **kw: (l.install(cpu_e), True)[1]):
            l.tick(nb)
        self.assertTrue(shrunk_e.stopped)
        self.assertEqual(l.extra_leave_gpu, 0)
        self.assertEqual(l.blocker_pids, (9999,))
        self.assertIs(l.engine, cpu_e)
        self.assertEqual(l.status()["residency"]["gear"], "cpu")

    def test_blocker_exit_fast_recovery_clamps_quiet_needed(self):
        l = lodger(allow_gpu=True)
        self.addCleanup(l.close)
        l.note = lambda *_: None
        l.install(FakeEng(l.models["a"], where="processor"))
        l.quiet_needed = 1800
        l.blocker_pids = (5555,)
        l.blocker_app = "cyberpunk"
        nb = SimpleNamespace(update=lambda: None, blocker_alive=lambda pids: False)
        with mock.patch.object(l, "others_coming", return_value=None), mock.patch.object(l, "note_desktop"):
            l.tick(nb)
        self.assertEqual(l.blocker_pids, ())
        self.assertEqual(l.quiet_needed, serve.BLOCKER_EXIT_QUIET)

    def test_grow_back_transfers_slot_before_install_and_supports_ram_credit_atomic(self):
        # Part 1: Overlapped grow_back saves old -> restores into new BEFORE install(new)
        l = lodger(allow_gpu=True)
        self.addCleanup(l.close)
        l.note = lambda *_: None
        old = FakeEng(l.models["a"], where="processor")
        old.port = 10001
        old.auth = lambda: {}
        new = FakeEng(l.models["a"], where="card")
        new.port = 10002
        new.auth = lambda: {}
        l.install(old)
        l.quiet_since = l.last_aside = 0
        seq = []
        orig_install = l.install

        def track_slot(eng, action, fname, timeout=None):
            seq.append((action, eng.where, fname))
            if action == "save":
                with open(os.path.join(l.slot_dir, fname), "wb") as fp:
                    fp.write(b"kv")
            return True

        def track_install(eng):
            seq.append(("install", eng.where))
            return orig_install(eng)

        nb = SimpleNamespace(update=lambda: None)
        with mock.patch.object(l, "others_coming", return_value=None), \
                mock.patch.object(l, "note_desktop"), \
                mock.patch.object(l, "unplugged", return_value=None), \
                mock.patch.object(l, "make_plan", return_value={"refuse": None, "ngl": 40, "ctx": 4096}), \
                mock.patch.object(l, "launch", return_value=new), \
                mock.patch.object(l, "_slot_action", side_effect=track_slot), \
                mock.patch.object(l, "install", side_effect=track_install):
            l.tick(nb)
        grow_fn = serve._slot_filename("grow", "a")
        self.assertEqual(seq, [("save", "processor", grow_fn), ("restore", "card", grow_fn), ("install", "card")])
        self.assertIs(l.engine, new)
        self.assertTrue(old.stopped)

        # Part 2: RAM-credit atomic grow-back when overlapped make_plan fails but ram_credit succeeds
        l2 = lodger(allow_gpu=True)
        self.addCleanup(l2.close)
        l2.note = lambda *_: None
        cpu = FakeEng(l2.models["a"], where="processor")
        cpu.port = 10003
        cpu.auth = lambda: {}
        cpu.fence = SimpleNamespace(own_memory=lambda: 6 * serve.GiB)
        gpu_eng = FakeEng(l2.models["a"], where="card")
        l2.install(cpu)
        l2.quiet_since = l2.last_aside = 0
        credit_seen = []
        order2 = []

        def fake_mp(on_card, card=serve.planner.AUTO, extra_leave=None, ram_credit=0, vram_free=None):
            credit_seen.append(ram_credit)
            if ram_credit >= 6 * serve.GiB:
                return {"refuse": None, "ngl": 40, "ctx": 4096}
            return {"refuse": "not enough RAM", "ngl": 0}

        orig_stop = cpu.stop

        def track_stop():
            order2.append("stop_cpu")
            orig_stop()

        cpu.stop = track_stop

        def track_bring(want_card, card_only=False, **kw):
            order2.append(("bring_up", want_card, card_only))
            l2.install(gpu_eng)
            return True

        with mock.patch.object(l2, "others_coming", return_value=None), \
                mock.patch.object(l2, "note_desktop"), \
                mock.patch.object(l2, "unplugged", return_value=None), \
                mock.patch.object(l2, "make_plan", side_effect=fake_mp), \
                mock.patch.object(l2, "_slot_action", side_effect=lambda *a, **kw: order2.append("save_slot") or True), \
                mock.patch.object(l2, "bring_up", side_effect=track_bring):
            l2.tick(nb)
        self.assertEqual(credit_seen, [0, 6 * serve.GiB])
        self.assertEqual(order2, ["save_slot", "stop_cpu", ("bring_up", True, True)])
        self.assertIs(l2.engine, gpu_eng)

    def test_gpu_to_gpu_grow_full_requires_hysteresis_and_expands(self):
        l = lodger(allow_gpu=True)
        self.addCleanup(l.close)
        l.note = lambda *_: None
        shrunk = FakeEng(l.models["a"], where="card")
        shrunk.plan = {"model": "/a.gguf", "ngl": 40, "layers": 40, "ngl_layers": 40,
                       "n_cpu_moe": 6, "n_cpu_ffn": 0, "ctx": 4096, "gpu_bytes": 10 * serve.GiB,
                       "gpu_est": 10 * serve.GiB, "degraded": True}
        shrunk.wd.peak = {"model_vram": 10 * serve.GiB, "model_gtt": 0}
        l.extra_leave_gpu = 2 * serve.GiB
        l.install(shrunk)
        l.quiet_since = l.last_aside = 0

        full_plan = {"refuse": None, "ngl": 40, "layers": 40, "ngl_layers": 40,
                     "n_cpu_moe": 0, "n_cpu_ffn": 0, "ctx": 4096, "gpu_bytes": 12 * serve.GiB,
                     "gpu_est": 12 * serve.GiB, "degraded": False}
        full_eng = FakeEng(l.models["a"], where="card")
        full_eng.plan = dict(full_plan)
        nb = SimpleNamespace(update=lambda: None)

        # Free VRAM = 2.5 GiB, delta = 2.0 GiB -> only 0.5 GiB margin (< 1 GiB hysteresis) -> stays shrunk!
        tight_card = SimpleNamespace(free=lambda: int(2.5 * serve.GiB), asleep=lambda: False,
                                     integrated=False, memory=lambda: {"used": 13 * serve.GiB})
        with mock.patch.object(serve.sysmem, "dgpu", return_value=tight_card), \
                mock.patch.object(l, "others_coming", return_value=None), \
                mock.patch.object(l, "note_desktop"), \
                mock.patch.object(l, "unplugged", return_value=None), \
                mock.patch.object(l, "make_plan", return_value=full_plan), \
                mock.patch.object(l, "bring_up") as up:
            l.tick(nb)
        up.assert_not_called()
        self.assertIs(l.engine, shrunk)

        # Free VRAM = 4.0 GiB, delta = 2.0 GiB -> 2.0 GiB margin (>= 1 GiB hysteresis) -> expands to full GPU!
        l.quiet_since = l.last_aside = 0
        roomy_card = SimpleNamespace(free=lambda: 4 * serve.GiB, asleep=lambda: False,
                                     integrated=False, memory=lambda: {"used": 12 * serve.GiB})
        with mock.patch.object(serve.sysmem, "dgpu", return_value=roomy_card), \
                mock.patch.object(l, "others_coming", return_value=None), \
                mock.patch.object(l, "note_desktop"), \
                mock.patch.object(l, "unplugged", return_value=None), \
                mock.patch.object(l, "_wait_vram_release"), \
                mock.patch.object(l, "make_plan", return_value=full_plan), \
                mock.patch.object(l, "bring_up", side_effect=lambda *a, **kw: (l.install(full_eng), True)[1]):
            l.tick(nb)
        self.assertTrue(shrunk.stopped)
        self.assertEqual(l.extra_leave_gpu, 0)
        self.assertIs(l.engine, full_eng)
        self.assertEqual(l.status()["residency"]["gear"], "full_gpu")

    def test_decide_ctx_decouples_gpu_context_from_tight_cpu_ram(self):
        l = lodger(allow_gpu=True)
        self.addCleanup(l.close)
        l.note = lambda *_: None
        entry = l.models["a"]
        entry.ctx = None
        fake_card = SimpleNamespace(free=lambda: 16 * serve.GiB, integrated=False)

        def fake_make(path, **kw):
            if kw.get("cpu_only"):
                return {"refuse": None, "ctx": 8192, "ngl": 0}
            return {"refuse": None, "ctx": 65536, "ngl": 40, "layers": 40, "ngl_layers": 40, "n_cpu_moe": 0}

        with mock.patch.object(serve.sysmem, "dgpu", return_value=fake_card), \
                mock.patch.object(serve.planner, "make", side_effect=fake_make):
            l.decide_ctx(entry)
        self.assertEqual(entry.ctx, 65536)

    def test_planned_busy_move_and_idle_unload_save_slots(self):
        l = lodger(allow_gpu=True, idle=0.0001)
        self.addCleanup(l.close)
        l.asleep = False
        l.note = lambda *_: None
        e = FakeEng(l.models["a"], where="card")
        e.port = 11111
        e.auth = lambda: {}
        aborted = []
        e.abort_active_conns = lambda: aborted.append(1)
        l.install(e)
        l.busy[e] = 1
        l.force_off_card = True
        nb = SimpleNamespace(update=lambda: None)
        saved = []
        with mock.patch.object(l, "others_coming", return_value=None), \
                mock.patch.object(l, "note_desktop"), \
                mock.patch.object(l, "unpause"), \
                mock.patch.object(l, "_slot_action", side_effect=lambda eng, act, fn, timeout=None: saved.append((act, fn)) or True), \
                mock.patch.object(l, "bring_up", return_value=True):
            l.tick(nb)
        self.assertEqual(aborted, [1])
        self.assertEqual(saved, [("save", serve._slot_filename("move", "a"))])

        # Idle sleep saves per-model idle slot filename
        e2 = FakeEng(l.models["a"], where="processor")
        e2.port = 11112
        e2.auth = lambda: {}
        l.install(e2)
        l.last_used = 0
        saved2 = []
        with mock.patch.object(l, "others_coming", return_value=None), \
                mock.patch.object(l, "note_desktop"), \
                mock.patch.object(l, "unpause"), \
                mock.patch.object(l, "_slot_action", side_effect=lambda eng, act, fn, timeout=None: saved2.append((act, fn)) or True):
            l.tick(nb)
        self.assertEqual(saved2, [("save", serve._slot_filename("idle", "a"))])
        self.assertTrue(l.asleep)

    def test_cli_status_events_watch_grow_yield_load(self):
        seen = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                seen.append(("GET", self.path))
                if self.path == "/lodger/events":
                    ev = json.dumps({"id": 1, "ts": "2026-12-11T12:00:01", "kind": "grow", "msg": "grew back"})
                    body = f": connected\n\nid: 1\nevent: grow\ndata: {ev}\n\n".encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                body = json.dumps({
                    "model": "a", "default": "a", "where": "card", "ready": True, "why": "a on the card",
                    "context": 8192, "requests": 3, "continuations": 0, "moves": 1,
                    "residency": {"gear": "shrunk_gpu", "extra_leave_gpu_mib": 1024, "yield_remaining_s": 0, "blocker_pids": []},
                    "hardware": {"vram_used_mib": 8000, "vram_total_mib": 16000, "vram_free_mib": 8000,
                                 "temp_c": 62.5, "ram_avail_mib": 12000, "reserve_mib": 1536, "kill_vram_mib": 768},
                    "neighbors": [{"app": "blender", "vram_mib": 1200, "busy_pct": 10}],
                    "telemetry": {"shrinks": 1, "slot_saves": 2, "slot_restores": 1,
                                  "slot_restore_ms_last": 42.5, "slot_tier": "tmpfs"},
                    "models": {"a": "ok"},
                    "events": [["12:00:00", "shrunk a on the graphics card"]],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                body_in = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                seen.append(("POST", self.path, body_in))
                if self.path == "/lodger/grow":
                    obj = {"growing": True, "where": "processor"}
                elif self.path == "/lodger/yield":
                    secs = body_in.get("seconds", 3600)
                    obj = {"yielding": secs > 0, "yield_remaining_s": int(secs), "where": "processor"}
                elif self.path == "/lodger/load":
                    obj = {"loading": True, "loaded": False, "model": body_in["model"], "where": "asleep"}
                else:
                    obj = {}
                body = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        port = httpd.server_address[1]

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(serve.status(["--port", str(port)]), 0)
            self.assertEqual(serve.status(["--port", str(port), "--watch"]), 0)
            self.assertEqual(serve.grow(["--port", str(port)]), 0)
            self.assertEqual(serve.yield_cmd(["--port", str(port), "--for", "120"]), 0)
            self.assertEqual(serve.yield_cmd(["--port", str(port), "--resume"]), 0)
            self.assertEqual(serve.load(["--port", str(port), "b"]), 0)
        text_out = out.getvalue()
        self.assertIn("gear:    shrunk_gpu", text_out)
        self.assertIn("VRAM 8000/16000 MiB", text_out)
        self.assertIn("blender (1200 MiB", text_out)
        self.assertIn("tier=tmpfs saves=2 restores=1, last restore 42.5 ms", text_out)
        self.assertIn("shrunk a on the graphics card", text_out)
        self.assertIn("[grow] grew back", text_out)
        self.assertIn("growing back onto the graphics card", text_out)
        self.assertIn("yielding the graphics card for 120s", text_out)
        self.assertIn("resumed automatic graphics card use", text_out)
        self.assertIn("loading b", text_out)


class AuditFixRegressionTest(unittest.TestCase):
    def tearDown(self):
        config.use(None)

    def test_abort_active_conns_shuts_down_real_socket_without_cross_thread_close(self):
        s_srv, s_cli = socket.socketpair()
        self.addCleanup(s_srv.close)
        self.addCleanup(s_cli.close)
        close_called = []

        class RealSockConn(http.client.HTTPConnection):
            def __init__(self, sock):
                super().__init__("127.0.0.1", 1)
                self.sock = sock

            def close(self):
                close_called.append(1)
                super().close()

        eng = object.__new__(serve.Engine)
        eng._conn_lock = threading.Lock()
        eng._conns = set()
        eng._aborted = False
        conn = RealSockConn(s_cli)
        eng.register_conn(conn)
        eng.abort_active_conns()

        self.assertTrue(eng._aborted)
        self.assertEqual(close_called, [])
        self.assertIs(conn.sock, s_cli)
        # Peer sees EOF immediately from SHUT_RDWR
        s_srv.settimeout(1.0)
        self.assertEqual(s_srv.recv(16), b"")
        # Also works when c.sock was cleared by http.client and only _lodger_sock remains
        s_srv2, s_cli2 = socket.socketpair()
        self.addCleanup(s_srv2.close)
        self.addCleanup(s_cli2.close)
        eng2 = object.__new__(serve.Engine)
        eng2._conn_lock = threading.Lock()
        eng2._conns = set()
        eng2._aborted = False
        conn2 = RealSockConn(None)
        conn2._lodger_sock = s_cli2
        eng2.register_conn(conn2)
        eng2.abort_active_conns()
        self.assertEqual(close_called, [])
        s_srv2.settimeout(1.0)
        self.assertEqual(s_srv2.recv(16), b"")
        # New registrations after abort are ignored
        eng2.register_conn(conn2)
        self.assertEqual(eng2._conns, set())

    def test_tmpfs_save_slot_guards_partial_cleanup_oversized_demote_and_untracked_sweep(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as fake_shm:
            vfs_ok = mock.Mock(f_bavail=4 * 1024 * 1024, f_frsize=1024)
            vfs_tight = mock.Mock(f_bavail=64 * 1024, f_frsize=1024)
            with mock.patch.object(serve, "RUNS", d), \
                    mock.patch.object(serve, "SHM_DIR", fake_shm), \
                    mock.patch.object(serve.os, "statvfs", return_value=vfs_ok), \
                    mock.patch.object(serve.doctor, "_mount_fs_type", return_value="tmpfs"):
                a = SimpleNamespace(allow_gpu=False, idle=0, pause=[], threads=4, leave_gpu=0,
                                    min_ctx=4096, port=9999, api_key=None, api_key_file=None,
                                    files=[], default=None)
                models = {"a": SimpleNamespace(name="a", skip=None, ctx=4096, path="/a.gguf",
                                               reasoning=False, planning_args=lambda: [], args=lambda: [])}
                l = serve.Lodger(a, models, "a")
                self.addCleanup(l.close)
                l.note = lambda *_: None
                e = FakeEng(l.models["a"], where="card")
                e.port = 12345
                e.auth = lambda: {}

                # 1) Pre-write RAM pressure skips hot save without calling _slot_action
                with mock.patch.object(l, "_get_slot0", return_value={"id": 0, "n_past": 10}), \
                        mock.patch.object(serve.sysmem, "meminfo", return_value={"MemAvailable": serve.SLOT_RAM_PRESSURE - 1}), \
                        mock.patch.object(l, "_slot_action") as act:
                    self.assertFalse(l._save_slot(e, "ram_tight.bin", record=True))
                    act.assert_not_called()

                # 2) Pre-write /dev/shm tight skips hot save after attempting demotion
                with mock.patch.object(l, "_get_slot0", return_value={"id": 0, "n_past": 10}), \
                        mock.patch.object(serve.sysmem, "meminfo", return_value={"MemAvailable": 16 * serve.GiB}), \
                        mock.patch.object(serve.os, "statvfs", return_value=vfs_tight), \
                        mock.patch.object(l, "_slot_action") as act:
                    self.assertFalse(l._save_slot(e, "shm_tight.bin", record=True))
                    act.assert_not_called()

                # 3) Failed _slot_action cleans up any partial file
                partial = os.path.join(l.slot_dir, "partial.bin")

                def fail_after_partial(eng, action, fname, timeout=None):
                    with open(partial, "wb") as fp:
                        fp.write(b"partial")
                    return False

                with mock.patch.object(l, "_get_slot0", return_value={"id": 0, "n_past": 10}), \
                        mock.patch.object(serve.sysmem, "meminfo", return_value={"MemAvailable": 16 * serve.GiB}), \
                        mock.patch.object(l, "_slot_action", side_effect=fail_after_partial):
                    self.assertFalse(l._save_slot(e, "partial.bin", record=True))
                self.assertFalse(os.path.exists(partial))

                # 4) Single oversized tmpfs file gets demoted to warm_slot_dir
                l.max_slot_bytes = 500
                big = os.path.join(l.slot_dir, "big.bin")

                def write_big(eng, action, fname, timeout=None):
                    with open(big, "wb") as fp:
                        fp.write(b"z" * 1000)
                    return True

                with mock.patch.object(l, "_get_slot0", return_value={"id": 0, "n_past": 10}), \
                        mock.patch.object(serve.sysmem, "meminfo", return_value={"MemAvailable": 16 * serve.GiB}), \
                        mock.patch.object(l, "_slot_action", side_effect=write_big):
                    self.assertTrue(l._save_slot(e, "big.bin", record=True))
                self.assertFalse(os.path.exists(big))
                self.assertTrue(os.path.exists(os.path.join(l.warm_slot_dir, "big.bin")))

                # 5) Oversized tmpfs file whose demotion fails is deleted and forgotten
                big2 = os.path.join(l.slot_dir, "big2.bin")

                def write_big2(eng, action, fname, timeout=None):
                    with open(big2, "wb") as fp:
                        fp.write(b"z" * 1000)
                    return True

                with mock.patch.object(l, "_get_slot0", return_value={"id": 0, "n_past": 10}), \
                        mock.patch.object(serve.sysmem, "meminfo", return_value={"MemAvailable": 16 * serve.GiB}), \
                        mock.patch.object(l, "_slot_action", side_effect=write_big2), \
                        mock.patch.object(l, "_demote_slot_file_locked", return_value=False):
                    self.assertFalse(l._save_slot(e, "big2.bin", record=True))
                self.assertFalse(os.path.exists(big2))
                self.assertNotIn("a", l.saved_slots)

                # 6) tick() RAM-pressure cleanup sweeps untracked tmpfs files even when saved_slots is empty
                l.saved_slots.clear()
                untracked = os.path.join(l.slot_dir, "orphan.bin")
                with open(untracked, "wb") as fp:
                    fp.write(b"u" * 64)
                l.install(FakeEng(l.models["a"], where="processor"))
                nb = SimpleNamespace(update=lambda: None)
                with mock.patch.object(serve.sysmem, "meminfo", return_value={"MemAvailable": serve.SLOT_RAM_PRESSURE - 1}), \
                        mock.patch.object(l, "others_coming", return_value=None), \
                        mock.patch.object(l, "note_desktop"):
                    l.tick(nb)
                self.assertFalse(os.path.exists(untracked))
                self.assertTrue(os.path.exists(os.path.join(l.warm_slot_dir, "orphan.bin")))

    def test_reap_orphan_shm_removes_only_dead_lodger_dirs(self):
        with tempfile.TemporaryDirectory() as fake_shm, tempfile.TemporaryDirectory() as outside:
            uid = os.getuid()
            dead_dir = os.path.join(fake_shm, f"lodger-{uid}-999999-1")
            live_dir = os.path.join(fake_shm, f"lodger-{uid}-{os.getpid()}-1")
            other_live = os.path.join(fake_shm, f"lodger-{uid}-424242-2")
            sym_dir = os.path.join(fake_shm, f"lodger-{uid}-888888-1")
            os.makedirs(os.path.join(dead_dir, "slots"))
            os.makedirs(os.path.join(live_dir, "slots"))
            os.makedirs(os.path.join(other_live, "slots"))
            os.symlink(outside, sym_dir)
            with mock.patch.object(serve, "SHM_DIR", fake_shm), \
                    mock.patch.object(serve, "lodger_alive", side_effect=lambda pid: pid in (os.getpid(), 424242)):
                removed = serve.reap_orphan_shm()
            self.assertEqual(removed, [dead_dir])
            self.assertFalse(os.path.exists(dead_dir))
            self.assertTrue(os.path.isdir(live_dir))
            self.assertTrue(os.path.isdir(other_live))
            self.assertTrue(os.path.isdir(outside))

    def test_request_grow_preserves_backoff_and_avoids_1s_spin(self):
        l = lodger(allow_gpu=True)
        self.addCleanup(l.close)
        l.note = lambda *_: None
        cpu = FakeEng(l.models["a"], where="processor")
        l.install(cpu)
        l.quiet_needed = 1800

        res = l.request_grow()
        self.assertTrue(res["growing"])
        self.assertEqual(l.quiet_needed, serve.QUIET_SECONDS)
        self.assertTrue(l.grow_wanted)

        # First tick tries GPU once (fails), resets quiet_since and clears grow_wanted; second tick must NOT retry!
        nb = SimpleNamespace(update=lambda: None)
        with mock.patch.object(l, "others_coming", return_value=None), \
                mock.patch.object(l, "note_desktop"), \
                mock.patch.object(l, "unplugged", return_value=None), \
                mock.patch.object(l, "make_plan", return_value={"refuse": "busy", "ngl": 0}) as mp:
            l.tick(nb)
            self.assertEqual(mp.call_count, 1)
            self.assertFalse(l.grow_wanted)
            self.assertFalse(l.card_quiet())
            l.tick(nb)
            self.assertEqual(mp.call_count, 1)

        # stepped_aside() always doubles from at least QUIET_SECONDS (even if quiet_needed was clamped lower)
        l.card_since = time.monotonic() - 5
        l.quiet_needed = serve.BLOCKER_EXIT_QUIET
        l.stepped_aside()
        self.assertEqual(l.quiet_needed, serve.QUIET_SECONDS * 2)

        l.card_since = time.monotonic() - 5
        l.quiet_needed = 0
        l.stepped_aside()
        self.assertEqual(l.quiet_needed, serve.QUIET_SECONDS * 2)

    def test_make_plan_retries_without_pin_kv_on_refuse_or_system_exit(self):
        l = lodger(allow_gpu=False)
        self.addCleanup(l.close)
        l.saved_slots["a"] = ("move.bin", "/a.gguf", 4096, "q8_0", "q8_0")

        calls_exit = []

        def fail_pinned_exit(path, **kw):
            calls_exit.append(kw.get("pin_kv"))
            if kw.get("pin_kv") is not None:
                raise SystemExit("unsupported pinned KV")
            return {"refuse": None, "ngl": 0, "ctx": 4096}

        with mock.patch.object(serve.planner, "make", side_effect=fail_pinned_exit):
            p1 = l.make_plan(on_card=False, card=None)
        self.assertIsNone(p1["refuse"])
        self.assertEqual(calls_exit, [("q8_0", "q8_0"), None])

        calls_refuse = []

        def fail_pinned_refuse(path, **kw):
            calls_refuse.append(kw.get("pin_kv"))
            if kw.get("pin_kv") is not None:
                return {"refuse": "pinned kv does not fit", "ngl": 0}
            return {"refuse": None, "ngl": 0, "ctx": 4096}

        with mock.patch.object(serve.planner, "make", side_effect=fail_pinned_refuse):
            p2 = l.make_plan(on_card=False, card=None)
        self.assertIsNone(p2["refuse"])
        self.assertEqual(calls_refuse, [("q8_0", "q8_0"), None])

    def test_evict_req_engine_binding_stale_rejection_and_grow_pre_install_recheck(self):
        # 1) _make_engine binds real Engine BEFORE Watchdog.start() (no box[0]=None race)
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(serve, "RUNS", d), \
                mock.patch.object(serve, "RUNTIME_DIR", d), \
                mock.patch.object(serve.fence, "Fenced", return_value=mock.Mock(proc=mock.Mock(), pids=lambda: [], close=lambda: None, stop=lambda: None)), \
                mock.patch.object(serve.fence, "mode", return_value=("none", "")), \
                mock.patch.object(serve.engine, "tool", side_effect=lambda name: "/llama/bin/" + name), \
                mock.patch.object(serve.engine, "device_args", return_value=([], {})), \
                mock.patch.object(serve.sysmem, "dgpu", return_value=None):
            l = lodger(allow_gpu=True)
            self.addCleanup(l.close)
            l.note = lambda *_: None

            class ImmediateEvictWD:
                def __init__(self, fenced, on_gpu, out, **kw):
                    self.on_evict = kw.get("on_evict")
                    self.stop_flag = threading.Event()
                    self.reason = None
                    self.evict_pending = None
                    self.peak = {"model_vram": 0, "model_gtt": 0}
                    self.now = {"vram": 0, "gtt": 0}
                    self.card = None

                def start(self):
                    self.on_evict({"kind": "compute", "reason": "immediate game", "app": "game", "pids": ()})

                def join(self, timeout=None):
                    pass

            plan = {"model": "/a.gguf", "ctx": 4096, "threads": 4, "ngl": 20, "n_cpu_moe": 0,
                    "ram_cap": 1 << 30, "keep": 1 << 30}
            with mock.patch.object(serve, "Watchdog", ImmediateEvictWD):
                eng = l._make_engine(plan, l.models["a"], d, None)
            try:
                self.assertIsNotNone(l.evict_req)
                self.assertIs(l.evict_req["_engine"], eng)
            finally:
                eng.finish()

        # 2) _on_evict ignores None / stopping / _unloading, overwrites stale req, and _handle_evict rejects None
        l2 = lodger(allow_gpu=True)
        self.addCleanup(l2.close)
        l2.note = lambda *_: None
        old_e = FakeEng(l2.models["a"], where="card")
        cur_e = FakeEng(l2.models["a"], where="card")
        l2.install(cur_e)

        l2.evict_req = {"kind": "compute", "reason": "wildcard", "_engine": None}
        self.assertFalse(l2._handle_evict(SimpleNamespace(update=lambda: None)))
        self.assertIs(l2.engine, cur_e)

        l2._on_evict(None, {"kind": "compute", "reason": "none"})
        self.assertIsNone(l2.evict_req)

        cur_e.stopping = True
        l2._on_evict(cur_e, {"kind": "compute", "reason": "stopping"})
        self.assertIsNone(l2.evict_req)
        cur_e.stopping = False

        l2._unloading = cur_e
        l2._on_evict(cur_e, {"kind": "compute", "reason": "unloading"})
        self.assertIsNone(l2.evict_req)
        l2._unloading = None

        # Stale evict_req from old_e is overwritten by cur_e's evict
        l2.evict_req = {"kind": "compute", "reason": "stale", "_engine": old_e}
        l2._on_evict(cur_e, {"kind": "compute", "reason": "real"})
        self.assertIs(l2.evict_req["_engine"], cur_e)
        self.assertEqual(l2.evict_req["reason"], "real")

        # install(new_e) clears evict_req from old engine, keeps evict_req for new_e
        next_e = FakeEng(l2.models["a"], where="card")
        l2.install(next_e)
        self.assertIsNone(l2.evict_req)
        l2._on_evict(next_e, {"kind": "compute", "reason": "for next"})
        l2.install(next_e)
        self.assertIs(l2.evict_req["_engine"], next_e)

        # 3) _launch abort_wait aborts immediately on evict_pending
        l3 = lodger(allow_gpu=True)
        self.addCleanup(l3.close)
        l3.note = lambda *_: None
        loading_e = FakeEng(l3.models["a"], where="card")
        loading_e.started = time.monotonic()
        loading_e.wd.evict_pending = {"kind": "compute", "reason": "game arrived mid-load"}

        def wait_ready(abort=None):
            return not abort()

        loading_e.wait_ready = wait_ready
        with mock.patch.object(l3, "make_plan", return_value={"refuse": None, "ngl": 20, "ctx": 4096}), \
                mock.patch.object(l3, "_make_engine", return_value=loading_e), \
                mock.patch.object(serve, "gpu_blockers", return_value=None), \
                mock.patch.object(l3, "pausable_busy", return_value=None), \
                mock.patch.object(l3, "card_settled", return_value=True):
            self.assertIsNone(l3.launch(want_card=True))
        self.assertTrue(loading_e.stopped)
        self.assertEqual(l3.last_fail, "game arrived mid-load")

        # 4) _grow_cpu_to_gpu ignores stale evict_req, and aborts + restores old.ready if new evicted during restore
        l4 = lodger(allow_gpu=True)
        self.addCleanup(l4.close)
        l4.note = lambda *_: None
        cpu_old = FakeEng(l4.models["a"], where="processor")
        gpu_new = FakeEng(l4.models["a"], where="card")
        stale_other = FakeEng(l4.models["a"], where="card")
        l4.install(cpu_old)
        l4.evict_req = {"kind": "compute", "reason": "stale", "_engine": stale_other}
        l4.quiet_since = l4.last_aside = 0

        def evict_during_restore(eng, fname):
            gpu_new.wd.evict_pending = {"kind": "compute", "reason": "game during restore"}
            return True

        nb = SimpleNamespace(update=lambda: None)
        with mock.patch.object(l4, "others_coming", return_value=None), \
                mock.patch.object(l4, "note_desktop"), \
                mock.patch.object(l4, "unplugged", return_value=None), \
                mock.patch.object(l4, "unpause"), \
                mock.patch.object(l4, "make_plan", return_value={"refuse": None, "ngl": 20, "ctx": 4096}), \
                mock.patch.object(l4, "launch", return_value=gpu_new), \
                mock.patch.object(l4, "_save_slot", return_value=True), \
                mock.patch.object(l4, "_restore_slot", side_effect=evict_during_restore):
            l4.tick(nb)
        self.assertIs(l4.engine, cpu_old)
        self.assertTrue(l4.ready)
        self.assertFalse(cpu_old.stopped)
        self.assertTrue(gpu_new.stopped)
        self.assertIn("game during restore", l4.why_off_card)

    def test_grow_gpu_full_hysteresis_includes_keep_and_leave_gpu(self):
        l = lodger(allow_gpu=True, leave_gpu=512)
        self.addCleanup(l.close)
        l.note = lambda *_: None
        shrunk = FakeEng(l.models["a"], where="card")
        shrunk.plan = {"model": "/a.gguf", "ngl": 40, "layers": 40, "ngl_layers": 40,
                       "n_cpu_moe": 6, "n_cpu_ffn": 0, "ctx": 4096, "gpu_bytes": 10 * serve.GiB,
                       "gpu_est": 10 * serve.GiB, "keep": int(1.5 * serve.GiB), "degraded": True}
        shrunk.wd.peak = {"model_vram": 10 * serve.GiB, "model_gtt": 0}
        l.extra_leave_gpu = 2 * serve.GiB
        l.install(shrunk)
        l.quiet_since = l.last_aside = 0

        full_plan = {"refuse": None, "ngl": 40, "layers": 40, "ngl_layers": 40,
                     "n_cpu_moe": 0, "n_cpu_ffn": 0, "ctx": 4096, "gpu_bytes": 12 * serve.GiB,
                     "gpu_est": 12 * serve.GiB, "keep": int(1.5 * serve.GiB), "degraded": False}
        full_eng = FakeEng(l.models["a"], where="card")
        full_eng.plan = dict(full_plan)
        nb = SimpleNamespace(update=lambda: None)

        # Needed free = keep(1.5) + leave(0.5) + delta(2.0) + hysteresis(1.0) = 5.0 GiB.
        # At 4.5 GiB (which would have passed old delta+1 GiB check), must stay shrunk!
        mid_card = SimpleNamespace(free=lambda: int(4.5 * serve.GiB), asleep=lambda: False,
                                   integrated=False, memory=lambda: {"used": 11 * serve.GiB})
        with mock.patch.object(serve.sysmem, "dgpu", return_value=mid_card), \
                mock.patch.object(l, "others_coming", return_value=None), \
                mock.patch.object(l, "note_desktop"), \
                mock.patch.object(l, "unplugged", return_value=None), \
                mock.patch.object(l, "make_plan", return_value=full_plan), \
                mock.patch.object(l, "bring_up") as up:
            l.tick(nb)
        up.assert_not_called()
        self.assertIs(l.engine, shrunk)

        # At 5.5 GiB >= 5.0 GiB -> expands!
        l.quiet_since = l.last_aside = 0
        big_card = SimpleNamespace(free=lambda: int(5.5 * serve.GiB), asleep=lambda: False,
                                   integrated=False, memory=lambda: {"used": 10 * serve.GiB})
        with mock.patch.object(serve.sysmem, "dgpu", return_value=big_card), \
                mock.patch.object(l, "others_coming", return_value=None), \
                mock.patch.object(l, "note_desktop"), \
                mock.patch.object(l, "unplugged", return_value=None), \
                mock.patch.object(l, "_wait_vram_release"), \
                mock.patch.object(l, "make_plan", return_value=full_plan), \
                mock.patch.object(l, "bring_up", side_effect=lambda *a, **kw: (l.install(full_eng), True)[1]):
            l.tick(nb)
        self.assertIs(l.engine, full_eng)

    def test_tick_calls_nb_update_before_blocker_alive_and_resets_scanned(self):
        l = lodger(allow_gpu=True)
        self.addCleanup(l.close)
        l.note = lambda *_: None
        order = []

        class SpyNB:
            def __init__(self):
                self.scanned = 123.0

            def update(self):
                order.append("update")
                return None

            def blocker_alive(self, pids):
                order.append(("blocker_alive", pids))
                return False

        nb = SpyNB()
        l.nb = nb
        e = FakeEng(l.models["a"], where="card")
        l.install(e)
        l._on_evict(e, {"kind": "compute", "reason": "game", "app": "game", "pids": (7777,)})
        cpu_e = FakeEng(l.models["a"], where="processor")
        with mock.patch.object(l, "_slot_action", return_value=True), \
                mock.patch.object(l, "unpause"), \
                mock.patch.object(l, "unplugged", return_value=None), \
                mock.patch.object(l, "bring_up", side_effect=lambda *a, **kw: (l.install(cpu_e), True)[1]):
            l.tick(nb)
        self.assertEqual(l.blocker_pids, (7777,))
        self.assertEqual(nb.scanned, 0)

        with mock.patch.object(l, "others_coming", return_value=None), mock.patch.object(l, "note_desktop"):
            l.tick(nb)
        self.assertEqual(order, ["update", ("blocker_alive", (7777,))])
        self.assertEqual(l.blocker_pids, ())

    def test_extra_leave_gpu_resets_and_request_load_waiting_and_mandatory_unload(self):
        l = lodger(allow_gpu=True)
        self.addCleanup(l.close)
        l.note = lambda *_: None

        # extra_leave_gpu resets on stopped(), unload(), _finish_pending_unload(), wake_up(), unexpected card death
        e1 = FakeEng(l.models["a"], where="card")
        l.extra_leave_gpu = 2 * serve.GiB
        l.stopped(e1)
        self.assertEqual(l.extra_leave_gpu, 0)

        l.extra_leave_gpu = 2 * serve.GiB
        l.unload()
        self.assertEqual(l.extra_leave_gpu, 0)

        l.asleep = False
        l.unload_wanted = "a: model file changed"
        l.extra_leave_gpu = 2 * serve.GiB
        with l.cv:
            self.assertTrue(l._finish_pending_unload())
        self.assertEqual(l.extra_leave_gpu, 0)

        l.extra_leave_gpu = 2 * serve.GiB
        with mock.patch.object(l, "start_or_give_up", return_value=True):
            l.wake_up()
        self.assertEqual(l.extra_leave_gpu, 0)

        # Unexpected card engine exit (reason=None) resets extra_leave_gpu
        e_crash = FakeEng(l.models["a"], where="card")
        e_crash._alive = False
        l.install(e_crash)
        l.extra_leave_gpu = 2 * serve.GiB
        nb = SimpleNamespace(update=lambda: None)
        with mock.patch.object(l, "others_coming", return_value=None), \
                mock.patch.object(l, "note_desktop"), \
                mock.patch.object(l, "unpause"), \
                mock.patch.object(serve.time, "sleep"), \
                mock.patch.object(l, "bring_up", return_value=True):
            l.tick(nb)
        self.assertEqual(l.extra_leave_gpu, 0)

        # _grow_gpu_full CPU fallback resets extra_leave_gpu
        shrunk = FakeEng(l.models["a"], where="card")
        shrunk.plan = {"model": "/a.gguf", "ngl": 40, "layers": 40, "ngl_layers": 40,
                       "n_cpu_moe": 6, "n_cpu_ffn": 0, "ctx": 4096, "gpu_bytes": 10 * serve.GiB,
                       "gpu_est": 10 * serve.GiB, "degraded": True}
        shrunk.wd.peak = {"model_vram": 10 * serve.GiB, "model_gtt": 0}
        l.install(shrunk)
        l.extra_leave_gpu = 2 * serve.GiB
        full_plan = {"refuse": None, "ngl": 40, "layers": 40, "ngl_layers": 40,
                     "n_cpu_moe": 0, "n_cpu_ffn": 0, "ctx": 4096, "gpu_bytes": 11 * serve.GiB,
                     "gpu_est": 11 * serve.GiB, "degraded": False}
        roomy_card = SimpleNamespace(free=lambda: 5 * serve.GiB, asleep=lambda: False,
                                     integrated=False, memory=lambda: {"used": 10 * serve.GiB})
        with mock.patch.object(serve.sysmem, "dgpu", return_value=roomy_card), \
                mock.patch.object(l, "_wait_vram_release"), \
                mock.patch.object(l, "make_plan", return_value=full_plan), \
                mock.patch.object(l, "bring_up", side_effect=[False, False, True]):
            l._grow_gpu_full(shrunk, time.monotonic())
        self.assertEqual(l.extra_leave_gpu, 0)

        # request_load sets grow_wanted when waiting_for_card on cur
        l.engine = None
        l.ready = False
        l.asleep = False
        l.waiting_for_card = True
        l.grow_wanted = False
        l.request_load(l.models["a"])
        self.assertTrue(l.grow_wanted)

        # request_load does NOT clear mandatory model-file-changed unload_wanted on loaded model
        e_loaded = FakeEng(l.models["a"], where="processor")
        l.waiting_for_card = False
        l.install(e_loaded)
        l.unload_wanted = "a: model file changed"
        res = l.request_load(l.models["a"])
        self.assertTrue(res["loading"])
        self.assertEqual(l.unload_wanted, "a: model file changed")
        self.assertIs(l.switch_to, l.models["a"])

    def test_slot_has_tokens_fails_open_on_404(self):
        saved_posts = []

        class Slot404H(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                body = b'{"error":"not found"}'
                self.send_response(404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                saved_posts.append((self.path, raw))
                body = b"{}"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Slot404H)
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))

        l = lodger()
        self.addCleanup(l.close)
        l.note = lambda *_: None
        e = FakeEng(l.models["a"], where="card")
        e.port = httpd.server_address[1]
        e.auth = lambda: {}
        e.plan = {"model": "/a.gguf", "ctx": 4096, "ngl": 5}

        self.assertIsNone(l._get_slot0(e))
        self.assertTrue(l._slot_has_tokens(e))
        self.assertTrue(l._save_slot(e, "move.bin", record=True))
        self.assertEqual(len(saved_posts), 1)
        self.assertIn("action=save", saved_posts[0][0])

        e._alive = False
        self.assertFalse(l._slot_has_tokens(e))

    def test_elastic_shrink_skips_noop_and_unseen_and_rechecks_post_launch(self):
        # _plan_shrunk unit cases
        base = {"refuse": None, "ngl": 5, "ngl_layers": 4, "n_cpu_moe": 0, "n_cpu_ffn": 0,
                "mmproj_offload": True, "ctx": 4096, "gpu_est": 1 * serve.GiB}
        self.assertFalse(serve._plan_shrunk(base, dict(base)))
        self.assertFalse(serve._plan_shrunk(base, dict(base, refuse="no room")))
        self.assertFalse(serve._plan_shrunk(base, dict(base, ngl=0, ngl_layers=0)))
        self.assertTrue(serve._plan_shrunk(base, dict(base, gpu_est=base["gpu_est"] - 256 * serve.MiB)))
        self.assertTrue(serve._plan_shrunk(base, dict(base, n_cpu_moe=1)))
        self.assertTrue(serve._plan_shrunk(base, dict(base, n_cpu_ffn=1)))
        self.assertTrue(serve._plan_shrunk(base, dict(base, ngl_layers=3)))
        self.assertTrue(serve._plan_shrunk(base, dict(base, mmproj_offload=False)))
        self.assertTrue(serve._plan_shrunk(base, dict(base, ctx=2048)))

        card = SimpleNamespace(total=lambda: 16 * serve.GiB, asleep=lambda: False,
                               integrated=False, memory=lambda: None)
        nb = SimpleNamespace(update=lambda: None, blocker_alive=lambda pids: True)

        # 1) No-op shrink (identical gpu_est/offload) steps aside directly to CPU
        l1 = lodger(allow_gpu=True)
        self.addCleanup(l1.close)
        l1.note = lambda *_: None
        e1 = FakeEng(l1.models["a"], where="card")
        e1.plan = dict(base)
        l1.install(e1)
        cpu1 = FakeEng(l1.models["a"], where="processor")
        calls1 = []

        def bring1(want_card, **kw):
            calls1.append((want_card, kw))
            if not want_card:
                l1.install(cpu1)
                return True
            return False

        l1._on_evict(e1, {"kind": "memory", "reason": "vram-hog took 1.1 GiB", "app": "vram-hog",
                          "bytes": 1100 * serve.MiB, "pids": (99103,)})
        with mock.patch.object(l1, "_slot_action", return_value=True), \
                mock.patch.object(l1, "make_plan", return_value=dict(base)), \
                mock.patch.object(l1, "bring_up", side_effect=bring1), \
                mock.patch.object(l1, "unpause"), \
                mock.patch.object(l1, "unplugged", return_value=None), \
                mock.patch.object(serve.sysmem, "dgpu", return_value=card):
            l1.tick(nb)
        self.assertEqual([c[0] for c in calls1], [False])
        self.assertIs(l1.engine, cpu1)
        self.assertEqual(l1.shrinks, 0)
        self.assertEqual(l1.extra_leave_gpu, 0)

        # 2) neighbors.UNSEEN memory growth steps aside directly to CPU without even dry-running shrink
        l2 = lodger(allow_gpu=True)
        self.addCleanup(l2.close)
        l2.note = lambda *_: None
        e2 = FakeEng(l2.models["a"], where="card")
        e2.plan = {"model": "/a.gguf", "ctx": 4096, "ngl": 40, "n_cpu_moe": 0, "gpu_est": 8 * serve.GiB}
        l2.install(e2)
        cpu2 = FakeEng(l2.models["a"], where="processor")
        calls2 = []

        def bring2(want_card, **kw):
            calls2.append((want_card, kw))
            if not want_card:
                l2.install(cpu2)
                return True
            return False

        l2._on_evict(e2, {"kind": "memory", "reason": f"{serve.neighbors.UNSEEN} took 1.2 GiB",
                          "app": serve.neighbors.UNSEEN, "bytes": 1200 * serve.MiB, "pids": ()})
        with mock.patch.object(l2, "_slot_action", return_value=True), \
                mock.patch.object(l2, "make_plan", side_effect=AssertionError("must not try shrink for UNSEEN")), \
                mock.patch.object(l2, "bring_up", side_effect=bring2), \
                mock.patch.object(l2, "unpause"), \
                mock.patch.object(l2, "unplugged", return_value=None), \
                mock.patch.object(serve.sysmem, "dgpu", return_value=card):
            l2.tick(nb)
        self.assertEqual([c[0] for c in calls2], [False])
        self.assertIs(l2.engine, cpu2)
        self.assertEqual(l2.shrinks, 0)
        self.assertEqual(l2.extra_leave_gpu, 0)

        # 3) Post-launch re-check stops an un-shrunk GPU engine cleanly before CPU fallback
        l3 = lodger(allow_gpu=True)
        self.addCleanup(l3.close)
        l3.note = lambda *_: None
        e3 = FakeEng(l3.models["a"], where="card")
        e3.plan = dict(base, gpu_est=8 * serve.GiB)
        l3.install(e3)
        unshrunk_gpu = FakeEng(l3.models["a"], where="card")
        unshrunk_gpu.plan = dict(base, gpu_est=8 * serve.GiB)
        cpu3 = FakeEng(l3.models["a"], where="processor")
        calls3 = []

        def bring3(want_card, **kw):
            calls3.append(want_card)
            if want_card:
                l3.install(unshrunk_gpu)
                return True
            l3.install(cpu3)
            return True

        l3._on_evict(e3, {"kind": "memory", "reason": "blender took 1 GiB", "app": "blender",
                          "bytes": 1 * serve.GiB, "pids": (5555,)})
        with mock.patch.object(l3, "_slot_action", return_value=True), \
                mock.patch.object(l3, "make_plan", return_value=dict(base, gpu_est=5 * serve.GiB)), \
                mock.patch.object(l3, "bring_up", side_effect=bring3), \
                mock.patch.object(l3, "unpause"), \
                mock.patch.object(l3, "unplugged", return_value=None), \
                mock.patch.object(serve.sysmem, "dgpu", return_value=card):
            l3.tick(nb)
        self.assertEqual(calls3, [True, False])
        self.assertTrue(unshrunk_gpu.stopped)
        self.assertIs(l3.engine, cpu3)
        self.assertEqual(l3.shrinks, 0)
        self.assertEqual(l3.extra_leave_gpu, 0)

    def test_lodger_alive_fallback_when_proc_cmdline_unavailable(self):
        self.assertFalse(serve.lodger_alive(0))
        self.assertFalse(serve.lodger_alive(-1))
        with mock.patch("builtins.open", side_effect=FileNotFoundError), \
                mock.patch.object(serve.os, "kill", return_value=None):
            self.assertTrue(serve.lodger_alive(424242))
        with mock.patch("builtins.open", side_effect=FileNotFoundError), \
                mock.patch.object(serve.os, "kill", side_effect=ProcessLookupError):
            self.assertFalse(serve.lodger_alive(424242))
        with mock.patch("builtins.open", side_effect=FileNotFoundError), \
                mock.patch.object(serve.os, "kill", side_effect=PermissionError):
            self.assertFalse(serve.lodger_alive(1))

    def test_grow_wait_installs_card_while_old_busy_and_rolls_back_on_contention(self):
        l = lodger(allow_gpu=True)
        self.addCleanup(l.close)
        l.note = lambda *_: None
        old = FakeEng(l.models["a"], where="processor")
        new = FakeEng(l.models["a"], where="card")
        l.install(old)
        l.quiet_since = l.last_aside = 0
        got = l.wait_engine(l.models["a"], limit=1)
        self.assertIs(got, old)

        seen_where = []
        contention_box = [None]

        class ContendNB:
            def update(self):
                seen_where.append(l.status()["where"])
                return contention_box[0]

        def trigger_contention():
            time.sleep(0.15)
            contention_box[0] = "game took 1 GiB on the graphics card"
            l._on_evict(new, {"kind": "memory", "reason": contention_box[0], "app": "game"})

        threading.Thread(target=trigger_contention, daemon=True).start()
        try:
            with mock.patch.object(l, "others_coming", return_value=None), \
                    mock.patch.object(l, "note_desktop"), \
                    mock.patch.object(l, "unplugged", return_value=None), \
                    mock.patch.object(l, "unpause"), \
                    mock.patch.object(l, "make_plan", return_value={"refuse": None, "ngl": 20, "ctx": 4096}), \
                    mock.patch.object(l, "launch", return_value=new), \
                    mock.patch.object(serve, "GROW_WAIT", 5):
                l.tick(ContendNB())
        finally:
            l.release(old)
        self.assertIn("card", seen_where)
        self.assertIs(l.engine, old)
        self.assertTrue(l.ready)
        self.assertFalse(old.stopped)
        self.assertTrue(new.stopped)
        self.assertIsNone(l.evict_req)
        self.assertIn("game took 1 GiB", l.why_off_card)


class TrackDBugfixAndWiringTest(unittest.TestCase):
    def tearDown(self):
        config.use(None)

    def test_request_load_awake_no_busy_spin(self):
        l = lodger(allow_gpu=True)
        self.addCleanup(l.close)
        l.note = lambda *_: None
        l.asleep = False
        l.engine = None
        l.ready = False
        l.waiting_for_card = True

        res = l.request_load(l.models["a"])
        self.assertTrue(res["loading"])
        self.assertFalse(l.wake)
        self.assertTrue(l._tick_now)
        self.assertTrue(l.grow_wanted)

        # Monitor must run one tick and then sleep on cv.wait rather than spinning at 100% CPU
        ticks = []
        waits = []
        orig_wait = l.cv.wait

        def spy_wait(timeout=None):
            waits.append(timeout)
            l.closing = True
            return orig_wait(0.01)

        def spy_tick(nb):
            ticks.append(1)

        with mock.patch.object(l, "tick", side_effect=spy_tick), \
                mock.patch.object(l.cv, "wait", side_effect=spy_wait), \
                mock.patch.object(serve, "Neighbors", return_value=SimpleNamespace(update=lambda: None)):
            l.monitor()
        self.assertEqual(len(ticks), 1)
        self.assertEqual(len(waits), 1)

        # Even if wake is manually latched while awake, tick() clears it
        l.closing = False
        l.wake = True
        nb = SimpleNamespace(update=lambda: None)
        with mock.patch.object(l, "others_coming", return_value="busy"), mock.patch.object(l, "note_desktop"):
            l.tick(nb)
        self.assertFalse(l.wake)

    def test_soft_evict_urgent_bounded_budget_and_defers_disk_demotion(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as fake_shm:
            vfs_ok = mock.Mock(f_bavail=4 * 1024 * 1024, f_frsize=1024)
            with mock.patch.object(serve, "RUNS", d), \
                    mock.patch.object(serve, "SHM_DIR", fake_shm), \
                    mock.patch.object(serve.doctor, "_mount_fs_type", return_value="tmpfs"), \
                    mock.patch.object(serve.os, "statvfs", return_value=vfs_ok):
                a = SimpleNamespace(allow_gpu=True, idle=0, pause=[], threads=4, leave_gpu=0,
                                    min_ctx=4096, port=9999, api_key=None, api_key_file=None,
                                    files=[], default=None)
                models = {"a": SimpleNamespace(name="a", skip=None, ctx=4096, path="/a.gguf",
                                               reasoning=False, planning_args=lambda: [], args=lambda: [])}
                l = serve.Lodger(a, models, "a")
                self.addCleanup(l.close)
                l.note = lambda *_: None
                l.max_slot_bytes = 200

                e = FakeEng(l.models["a"], where="card")
                e.port = 12345
                e.auth = lambda: {}
                l.install(e)

                import shutil
                order = []
                orig_stop = e.stop
                orig_move = shutil.move

                def spy_slot_action(eng, act, fname, timeout=None):
                    order.append(("save", timeout))
                    with open(os.path.join(l.slot_dir, fname), "wb") as fp:
                        fp.write(b"x" * 600)  # oversized (> 200 bytes)
                    return True

                def spy_stop():
                    order.append(("stop",))
                    orig_stop()

                def spy_move(src, dst):
                    order.append(("shutil_move", os.path.basename(src)))
                    return orig_move(src, dst)

                e.stop = spy_stop
                l._on_evict(e, {"kind": "compute", "reason": "game started", "app": "game", "pids": ()})
                nb = SimpleNamespace(update=lambda: None, blocker_alive=lambda pids: True)
                with mock.patch.object(l, "_get_slot0", return_value={"id": 0, "is_processing": False, "n_past": 10}), \
                        mock.patch.object(l, "_slot_action", side_effect=spy_slot_action), \
                        mock.patch("shutil.move", side_effect=spy_move), \
                        mock.patch.object(serve.sysmem, "meminfo", return_value={"MemAvailable": 16 * serve.GiB}), \
                        mock.patch.object(l, "unpause"), \
                        mock.patch.object(l, "unplugged", return_value=None), \
                        mock.patch.object(l, "bring_up", return_value=True):
                    l.tick(nb)

                # Order MUST be: save (with bounded timeout <= 2.2s) -> stop -> deferred shutil_move!
                self.assertEqual([op[0] for op in order], ["save", "stop", "shutil_move"])
                self.assertLessEqual(order[0][1], 2.2)
                fname = serve._slot_filename("move", "a")
                self.assertTrue(os.path.exists(os.path.join(l.warm_slot_dir, fname)))
                self.assertFalse(os.path.exists(os.path.join(l.slot_dir, fname)))

                # Under urgent RAM pressure, _save_slot returns False immediately without touching disk
                e2 = FakeEng(l.models["a"], where="card")
                e2.port = 12346
                e2.auth = lambda: {}
                with mock.patch.object(l, "_get_slot0", return_value={"id": 0, "is_processing": False, "n_past": 10}), \
                        mock.patch.object(serve.sysmem, "meminfo", return_value={"MemAvailable": serve.SLOT_RAM_PRESSURE - 1}), \
                        mock.patch.object(l, "_enforce_slot_quota") as eq, \
                        mock.patch.object(l, "_slot_action") as act:
                    self.assertFalse(l._save_slot(e2, "urgent.bin", record=True, urgent=True))
                eq.assert_not_called()
                act.assert_not_called()

    def test_init_slot_dir_tmpfs_verification_mkdtemp_and_reaper_regex(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2, tempfile.TemporaryDirectory() as fake_shm:
            a = SimpleNamespace(allow_gpu=False, idle=0, pause=[], threads=4, leave_gpu=0,
                                min_ctx=4096, port=9999, api_key=None, api_key_file=None,
                                files=[], default=None)
            models = {"a": SimpleNamespace(name="a", skip=None, ctx=4096, path="/a.gguf",
                                           reasoning=False, planning_args=lambda: [], args=lambda: [])}
            vfs_ok = mock.Mock(f_bavail=4 * 1024 * 1024, f_frsize=1024)

            # Non-tmpfs mount (e.g. ext4) falls back to disk warm_slot_dir
            with mock.patch.object(serve, "RUNS", d1), \
                    mock.patch.object(serve, "SHM_DIR", fake_shm), \
                    mock.patch.object(serve.doctor, "_mount_fs_type", return_value="ext4"), \
                    mock.patch.object(serve.os, "statvfs", return_value=vfs_ok):
                l_disk = serve.Lodger(a, models, "a")
                self.addCleanup(l_disk.close)
                self.assertFalse(l_disk._slot_dir_is_tmpfs)
                self.assertEqual(l_disk.slot_dir, l_disk.warm_slot_dir)

            # Verified tmpfs uses mkdtemp (random suffix, 0o700)
            with mock.patch.object(serve, "RUNS", d2), \
                    mock.patch.object(serve, "SHM_DIR", fake_shm), \
                    mock.patch.object(serve.doctor, "_mount_fs_type", return_value="tmpfs"), \
                    mock.patch.object(serve.os, "statvfs", return_value=vfs_ok):
                l_shm = serve.Lodger(a, models, "a")
                self.addCleanup(l_shm.close)
                self.assertTrue(l_shm._slot_dir_is_tmpfs)
                base = os.path.basename(l_shm._shm_root)
                self.assertRegex(base, rf"^lodger-{os.getuid()}-{os.getpid()}-[A-Za-z0-9_-]{{6,}}$")
                self.assertEqual(stat.S_IMODE(os.stat(l_shm._shm_root).st_mode), 0o700)
                self.assertEqual(stat.S_IMODE(os.stat(l_shm.slot_dir).st_mode), 0o700)

            # Reaper removes both legacy numeric-seq and new random-suffix dead dirs
            uid = os.getuid()
            dead_seq = os.path.join(fake_shm, f"lodger-{uid}-999991-1")
            dead_rand = os.path.join(fake_shm, f"lodger-{uid}-999992-aB3_xY9z")
            live_rand = os.path.join(fake_shm, f"lodger-{uid}-424242-kL9_mN2p")
            os.makedirs(dead_seq)
            os.makedirs(dead_rand)
            os.makedirs(live_rand)
            with mock.patch.object(serve, "SHM_DIR", fake_shm), \
                    mock.patch.object(serve, "lodger_alive", side_effect=lambda pid: pid in (os.getpid(), 424242)):
                removed = serve.reap_orphan_shm()
            self.assertEqual(sorted(removed), sorted([dead_seq, dead_rand]))
            self.assertFalse(os.path.exists(dead_seq))
            self.assertFalse(os.path.exists(dead_rand))
            self.assertTrue(os.path.isdir(live_rand))

    def test_slot_unique_tags_overwrite_cleanup_warm_quota_promote_and_has_tokens(self):
        # 1) Unique tags prevent collisions for models sharing a 60-char prefix
        p60 = "a" * 60
        m1, m2 = p60 + "-v1", p60 + "-v2"
        for kind in ("move", "switch", "idle", "grow"):
            self.assertNotEqual(serve._slot_filename(kind, m1), serve._slot_filename(kind, m2))

        # 2) _slot_dict_has_tokens handles modern llama-server empty next_token list
        self.assertFalse(serve.Lodger._slot_dict_has_tokens({
            "id": 0, "is_processing": False, "id_task": -1, "state": 0,
            "next_token": [{"n_decoded": 0, "n_remain": -1, "has_next_token": True}],
        }))
        self.assertTrue(serve.Lodger._slot_dict_has_tokens({
            "id": 0, "is_processing": False, "next_token": [{"n_decoded": 3}],
        }))
        self.assertTrue(serve.Lodger._slot_dict_has_tokens({
            "id": 0, "is_processing": False, "next_token": [{"n_past": 10, "n_decoded": 0}],
        }))
        self.assertTrue(serve.Lodger._slot_dict_has_tokens({
            "id": 0, "is_processing": False, "next_token": [{"tokens_cached": 4}],
        }))

        # 3) Overwrite cleanup, warm quota LRU, and _promote_slot_file_locked guards
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as fake_shm:
            vfs_ok = mock.Mock(f_bavail=4 * 1024 * 1024, f_frsize=1024)
            with mock.patch.object(serve, "RUNS", d), \
                    mock.patch.object(serve, "SHM_DIR", fake_shm), \
                    mock.patch.object(serve.doctor, "_mount_fs_type", return_value="tmpfs"), \
                    mock.patch.object(serve.os, "statvfs", return_value=vfs_ok):
                a = SimpleNamespace(allow_gpu=False, idle=0, pause=[], threads=4, leave_gpu=0,
                                    min_ctx=4096, port=9999, api_key=None, api_key_file=None,
                                    files=[], default=None)
                models = {"a": SimpleNamespace(name="a", skip=None, ctx=4096, path="/a.gguf",
                                               reasoning=False, planning_args=lambda: [], args=lambda: [])}
                l = serve.Lodger(a, models, "a")
                self.addCleanup(l.close)
                l.note = lambda *_: None
                e = FakeEng(l.models["a"], where="processor")
                e.port = 12345
                e.auth = lambda: {}

                def write_slot(eng, act, fn, timeout=None):
                    with open(os.path.join(l.slot_dir, fn), "wb") as fp:
                        fp.write(b"v" * 100)
                    return True

                with mock.patch.object(l, "_get_slot0", return_value={"id": 0, "n_past": 5}), \
                        mock.patch.object(serve.sysmem, "meminfo", return_value={"MemAvailable": 16 * serve.GiB}), \
                        mock.patch.object(l, "_slot_action", side_effect=write_slot):
                    self.assertTrue(l._save_slot(e, "old-a.bin", record=True))
                    os.makedirs(l.warm_slot_dir, exist_ok=True)
                    with open(os.path.join(l.warm_slot_dir, "old-a.bin"), "wb") as fp:
                        fp.write(b"w" * 50)
                    # Overwrite with a new filename -> old-a.bin removed from BOTH hot and warm
                    self.assertTrue(l._save_slot(e, "new-a.bin", record=True))
                self.assertFalse(os.path.exists(os.path.join(l.slot_dir, "old-a.bin")))
                self.assertFalse(os.path.exists(os.path.join(l.warm_slot_dir, "old-a.bin")))
                self.assertTrue(os.path.exists(os.path.join(l.slot_dir, "new-a.bin")))

                # Warm quota evicts oldest warm file
                l.max_warm_slot_bytes = 250
                w1 = os.path.join(l.warm_slot_dir, "w1.bin")
                w2 = os.path.join(l.warm_slot_dir, "w2.bin")
                with open(w1, "wb") as fp:
                    fp.write(b"1" * 200)
                os.utime(w1, (100, 100))
                with open(w2, "wb") as fp:
                    fp.write(b"2" * 200)
                os.utime(w2, (200, 200))
                l._enforce_slot_quota()
                self.assertFalse(os.path.exists(w1))
                self.assertTrue(os.path.exists(w2))

                # _promote_slot_file returns False when missing, under RAM pressure, or > max_slot_bytes
                self.assertFalse(l._promote_slot_file("nonexistent.bin"))
                with mock.patch.object(serve.sysmem, "meminfo", return_value={"MemAvailable": serve.SLOT_RAM_PRESSURE - 1}):
                    self.assertFalse(l._promote_slot_file("w2.bin"))
                l.max_slot_bytes = 100
                with mock.patch.object(serve.sysmem, "meminfo", return_value={"MemAvailable": 16 * serve.GiB}):
                    self.assertFalse(l._promote_slot_file("w2.bin"))
                self.assertFalse(os.path.exists(os.path.join(l.slot_dir, "w2.bin")))

    def test_overlapped_grow_checks_kv_compat_and_recovers_on_handover_exception(self):
        # 1) Mismatched cache_type_k skips grow slot transfer
        l = lodger(allow_gpu=True)
        self.addCleanup(l.close)
        l.note = lambda *_: None
        old = FakeEng(l.models["a"], where="processor")
        old.plan = {"model": "/a.gguf", "ctx": 4096, "ngl": 0, "cache_type_k": "f16", "cache_type_v": "f16"}
        new = FakeEng(l.models["a"], where="card")
        new.plan = {"model": "/a.gguf", "ctx": 4096, "ngl": 40, "cache_type_k": "q8_0", "cache_type_v": "q8_0"}
        l.install(old)
        l.quiet_since = l.last_aside = 0
        nb = SimpleNamespace(update=lambda: None)
        with mock.patch.object(l, "others_coming", return_value=None), \
                mock.patch.object(l, "note_desktop"), \
                mock.patch.object(l, "unplugged", return_value=None), \
                mock.patch.object(l, "make_plan", return_value=dict(new.plan, refuse=None)), \
                mock.patch.object(l, "launch", return_value=new), \
                mock.patch.object(l, "_save_slot") as save_m:
            l.tick(nb)
        save_m.assert_not_called()
        self.assertIs(l.engine, new)
        self.assertTrue(old.stopped)

        # 2) Unexpected exception during slot restore restores old.ready=True and stops new
        l2 = lodger(allow_gpu=True)
        self.addCleanup(l2.close)
        l2.note = lambda *_: None
        old2 = FakeEng(l2.models["a"], where="processor")
        old2.plan = {"model": "/a.gguf", "ctx": 4096, "ngl": 0, "cache_type_k": "f16", "cache_type_v": "f16"}
        new2 = FakeEng(l2.models["a"], where="card")
        new2.plan = {"model": "/a.gguf", "ctx": 4096, "ngl": 40, "cache_type_k": "f16", "cache_type_v": "f16"}
        l2.install(old2)
        l2.quiet_since = l2.last_aside = 0
        with mock.patch.object(l2, "others_coming", return_value=None), \
                mock.patch.object(l2, "note_desktop"), \
                mock.patch.object(l2, "unplugged", return_value=None), \
                mock.patch.object(l2, "unpause") as unp, \
                mock.patch.object(l2, "make_plan", return_value=dict(new2.plan, refuse=None)), \
                mock.patch.object(l2, "launch", return_value=new2), \
                mock.patch.object(l2, "_save_slot", return_value=True), \
                mock.patch.object(l2, "_restore_slot", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                l2.tick(nb)
        self.assertIs(l2.engine, old2)
        self.assertTrue(l2.ready)
        self.assertFalse(old2.stopped)
        self.assertTrue(new2.stopped)
        unp.assert_called_once()

    def test_launch_post_restore_evict_recheck_shrink_precheck_and_cpu_fallback_backoff(self):
        # 1) _launch re-checks evict_pending / force_off_card AFTER _restore_slot and preserves saved slot
        l = lodger(allow_gpu=True)
        self.addCleanup(l.close)
        l.note = lambda *_: None
        l.saved_slots["a"] = ("saved-a.bin", l.models["a"].path, 4096, "f16", "f16")
        with open(os.path.join(l.slot_dir, "saved-a.bin"), "wb") as fp:
            fp.write(b"kv")
        gpu_e = FakeEng(l.models["a"], where="card")
        gpu_e.started = time.monotonic()
        gpu_e.wait_ready = lambda abort=None: True

        def evict_in_restore(eng, fn):
            eng.wd.evict_pending = {"kind": "compute", "reason": "game arrived during restore"}
            return True

        plan_gpu = {"refuse": None, "ngl": 20, "ctx": 4096, "model": l.models["a"].path,
                    "cache_type_k": "f16", "cache_type_v": "f16"}
        with mock.patch.object(l, "make_plan", return_value=plan_gpu), \
                mock.patch.object(l, "_make_engine", return_value=gpu_e), \
                mock.patch.object(l, "_restore_slot", side_effect=evict_in_restore), \
                mock.patch.object(serve, "gpu_blockers", return_value=None), \
                mock.patch.object(l, "pausable_busy", return_value=None), \
                mock.patch.object(l, "card_settled", return_value=True):
            self.assertIsNone(l.launch(want_card=True))
        self.assertTrue(gpu_e.stopped)
        self.assertIn("a", l.saved_slots)  # preserved for CPU fallback!
        self.assertTrue(os.path.exists(os.path.join(l.slot_dir, "saved-a.bin")))

        # 2) _handle_evict validates _plan_shrunk BEFORE launching/installing & does not increment failures
        l2 = lodger(allow_gpu=True)
        self.addCleanup(l2.close)
        l2.note = lambda *_: None
        base_plan = {"refuse": None, "ngl": 40, "layers": 40, "ngl_layers": 40, "n_cpu_moe": 0,
                     "n_cpu_ffn": 0, "ctx": 4096, "gpu_est": 8 * serve.GiB, "model": "/a.gguf"}
        e2 = FakeEng(l2.models["a"], where="card")
        e2.plan = dict(base_plan)
        l2.install(e2)
        l2._on_evict(e2, {"kind": "memory", "reason": "app took 1 GiB", "app": "blender",
                          "bytes": 1 * serve.GiB, "pids": (12345,)})
        cpu2 = FakeEng(l2.models["a"], where="processor")
        cpu2.started = time.monotonic()
        cpu2.wait_ready = lambda abort=None: True
        mp_seq = iter([
            dict(base_plan, gpu_est=6 * serve.GiB),  # dry-run looks shrunk
            dict(base_plan, gpu_est=8 * serve.GiB),  # real make_plan inside _launch is NOT shrunk
            {"refuse": None, "ngl": 0, "ctx": 4096, "model": "/a.gguf"},  # CPU fallback
        ])
        made_plans = []

        def fake_make_eng(p, snap, out, card):
            made_plans.append(p)
            return cpu2

        card = SimpleNamespace(total=lambda: 16 * serve.GiB, asleep=lambda: False,
                               integrated=False, memory=lambda: None)
        nb = SimpleNamespace(update=lambda: None, blocker_alive=lambda pids: True)
        with mock.patch.object(l2, "_slot_action", return_value=True), \
                mock.patch.object(l2, "make_plan", side_effect=lambda *a, **kw: next(mp_seq)), \
                mock.patch.object(l2, "_make_engine", side_effect=fake_make_eng), \
                mock.patch.object(serve, "gpu_blockers", return_value=None), \
                mock.patch.object(l2, "pausable_busy", return_value=None), \
                mock.patch.object(l2, "unpause"), \
                mock.patch.object(l2, "unplugged", return_value=None), \
                mock.patch.object(serve.sysmem, "dgpu", return_value=card):
            l2.tick(nb)
        # Only the CPU engine was ever spawned — unshrunk GPU plan was rejected pre-launch!
        self.assertEqual(len(made_plans), 1)
        self.assertEqual(made_plans[0]["ngl"], 0)
        self.assertIs(l2.engine, cpu2)
        self.assertEqual(l2.failures, 0)

        # 3) start_or_give_up records backoff when GPU fails and CPU fallback succeeds
        l3 = lodger(allow_gpu=True)
        self.addCleanup(l3.close)
        l3.note = lambda *_: None
        l3.asleep = False
        l3.last_aside = 0.0
        l3.quiet_needed = serve.QUIET_SECONDS
        with mock.patch.object(l3, "decide_ctx"), \
                mock.patch.object(l3, "bring_up", side_effect=[False, True]):
            self.assertTrue(l3.start_or_give_up())
        self.assertGreater(l3.last_aside, 0.0)
        self.assertEqual(l3.quiet_needed, serve.QUIET_SECONDS * 2)

    def test_grow_wanted_honest_quiet_since_pending_allow_gpu_reload_and_rollback_guard(self):
        l = lodger(allow_gpu=True)
        self.addCleanup(l.close)
        l.note = lambda *_: None
        cpu = FakeEng(l.models["a"], where="processor")
        l.install(cpu)
        orig_qs = l.quiet_since

        # request_grow preserves quiet_since (card_quiet_for_s stays small, not monotonic uptime)
        res = l.request_grow()
        self.assertTrue(res["growing"])
        self.assertEqual(l.quiet_since, orig_qs)
        self.assertLess(l.status()["card_quiet_for_s"], 10)

        # tick() keeps grow_wanted pending when active > 0 or others_coming() is momentarily true
        nb = SimpleNamespace(update=lambda: None)
        l.active = 1
        with mock.patch.object(l, "others_coming", return_value=None), mock.patch.object(l, "note_desktop"):
            l.tick(nb)
        self.assertTrue(l.grow_wanted)

        l.active = 0
        with mock.patch.object(l, "others_coming", return_value="router busy"), mock.patch.object(l, "note_desktop"):
            l.tick(nb)
        self.assertTrue(l.grow_wanted)

        # Once active == 0 and others_coming clears, grow runs!
        with mock.patch.object(l, "others_coming", return_value=None), \
                mock.patch.object(l, "note_desktop"), \
                mock.patch.object(l, "unplugged", return_value=None), \
                mock.patch.object(l, "_grow_cpu_to_gpu") as grow_fn:
            l.tick(nb)
        grow_fn.assert_called_once()

        # _grow_gpu_full rollback skips retry_later() when asleep/unload_wanted turned True
        shrunk = FakeEng(l.models["a"], where="card")
        shrunk.plan = {"model": "/a.gguf", "ngl": 40, "layers": 40, "ngl_layers": 40,
                       "n_cpu_moe": 6, "n_cpu_ffn": 0, "ctx": 4096, "gpu_bytes": 10 * serve.GiB,
                       "gpu_est": 10 * serve.GiB, "degraded": True}
        shrunk.wd.peak = {"model_vram": 10 * serve.GiB, "model_gtt": 0}
        l.install(shrunk)
        full_plan = {"refuse": None, "ngl": 40, "layers": 40, "ngl_layers": 40,
                     "n_cpu_moe": 0, "n_cpu_ffn": 0, "ctx": 4096, "gpu_bytes": 11 * serve.GiB,
                     "gpu_est": 11 * serve.GiB, "degraded": False}
        roomy_card = SimpleNamespace(free=lambda: 5 * serve.GiB, asleep=lambda: False,
                                     integrated=False, memory=lambda: {"used": 10 * serve.GiB})

        def fail_and_unload(*a, **kw):
            l.unload_wanted = "asked to unload"
            return False

        with mock.patch.object(serve.sysmem, "dgpu", return_value=roomy_card), \
                mock.patch.object(l, "_wait_vram_release"), \
                mock.patch.object(l, "make_plan", return_value=full_plan), \
                mock.patch.object(l, "bring_up", side_effect=fail_and_unload), \
                mock.patch.object(l, "retry_later") as rl:
            l._grow_gpu_full(shrunk, time.monotonic())
        rl.assert_not_called()

        # Hot-reloading allow_gpu = false forces active card engine off the card
        l.unload_wanted = None
        l.asleep = False
        card_e = FakeEng(l.models["a"], where="card")
        l.install(card_e)
        l.a.cli_set = set()
        l.force_off_card = False
        l._apply_serve_config({"serve": {"allow_gpu": False}})
        self.assertFalse(l.a.allow_gpu)
        self.assertTrue(bool(l.force_off_card))
        self.assertTrue(l._tick_now)

    def test_shutdown_dualserver_no_deadlock_and_monitor_starts_before_bring_up(self):
        self.assertFalse(serve._Server.block_on_close)

        # _DualServer.shutdown() before serve_forever() does not deadlock
        fake_s = mock.Mock()
        ds = serve._DualServer([fake_s])
        ds.shutdown()
        ds.serve_forever()
        fake_s.serve_forever.assert_not_called()
        fake_s.shutdown.assert_not_called()

        # serve() starts monitor BEFORE initial bring_up and calls stop_all() BEFORE server_close()
        with tempfile.TemporaryDirectory() as d:
            g1 = os.path.join(d, "a.gguf")
            with open(g1, "wb") as f:
                f.write(b"GGUF")
            mcfg = os.path.join(d, "models.toml")
            with open(mcfg, "w") as f:
                f.write(f'[models.a]\nfile = "{g1}"\n')
            config.use(config.load(os.devnull))
            events = []
            mon_started = threading.Event()

            def fake_lodger(a, models, default):
                obj = SimpleNamespace(
                    out=d, cur=models[default], asleep=False, waiting_for_card=False,
                    decide_ctx=lambda *_: None,
                    bring_up=lambda **_: (mon_started.wait(1.0), events.append("bring_up")) and True,
                    prepare=lambda: None,
                    monitor=lambda: (events.append("monitor"), mon_started.set()),
                    _clear_slots=lambda: None, unpause=lambda: None,
                    cv=threading.Condition(), closing=False, why="",
                )
                return obj

            orig_load = serve.catalog.load
            fake_httpd = mock.Mock()
            fake_httpd.server_close.side_effect = lambda: events.append("server_close")
            with mock.patch.object(serve.catalog, "CONFIG", mcfg), \
                    mock.patch.object(serve.catalog, "load",
                                      side_effect=lambda files=None, cfg=None: orig_load(files, cfg or mcfg)), \
                    mock.patch.object(serve, "Lodger", side_effect=fake_lodger), \
                    mock.patch.object(serve, "_bind_local", return_value=fake_httpd), \
                    mock.patch.object(serve, "stop_all", side_effect=lambda: events.append("stop_all")), \
                    mock.patch.object(serve.fence, "reap_orphans", return_value=[]), \
                    mock.patch.object(serve, "unpause_all"), \
                    mock.patch.object(serve, "log"), \
                    mock.patch.object(serve.time, "sleep", side_effect=KeyboardInterrupt):
                rc = serve.serve(["--no-gpu", "--no-ollama", "--port", str(serve.free_port())])
            self.assertEqual(rc, 0)
            self.assertLess(events.index("monitor"), events.index("bring_up"))
            self.assertLess(events.index("stop_all"), events.index("server_close"))

    def test_track_b_wiring_backend_aliases_watchdog_placement_degraded_and_vision_cal(self):
        # 1) _placement_score ranks partial whole layers ahead of all-CPU FFN
        partial_layers = {"ngl": 31, "layers": 40, "ngl_layers": 30, "n_cpu_moe": 0, "n_cpu_ffn": 0}
        all_cpu_ffn = {"ngl": 41, "layers": 40, "ngl_layers": 40, "n_cpu_moe": 0, "n_cpu_ffn": 40}
        self.assertGreater(serve._placement_score(partial_layers), serve._placement_score(all_cpu_ffn))
        self.assertTrue(serve._is_better_gpu_plan(partial_layers, all_cpu_ffn))
        self.assertFalse(serve._is_better_gpu_plan(all_cpu_ffn, partial_layers))

        # 2) _is_degraded_gpu trusts p["degraded"] (explicit no-mmproj-offload is full_gpu, not shrunk_gpu)
        l = lodger(allow_gpu=True)
        self.addCleanup(l.close)
        explicit_no_mm = FakeEng(l.models["a"], where="card")
        explicit_no_mm.plan = {"ngl": 40, "layers": 40, "ngl_layers": 40, "n_cpu_moe": 0, "n_cpu_ffn": 0,
                               "mmproj_offload": False, "degraded": False}
        l.install(explicit_no_mm)
        self.assertFalse(l._is_degraded_gpu(explicit_no_mm))
        self.assertEqual(l.status()["residency"]["gear"], "full_gpu")

        auto_shed_mm = FakeEng(l.models["a"], where="card")
        auto_shed_mm.plan = dict(explicit_no_mm.plan, degraded=True)
        self.assertTrue(l._is_degraded_gpu(auto_shed_mm))

        # 3) catalog.resolve_alias receives models=self.models (chained alias stops at known model)
        l.aliases = {"fast": "a", "a": "b"}
        self.assertIs(l.find("fast"), l.models["a"])

        # 4) backend passed to planner.make, engine.device_args, launch.card_fields, and Watchdog receives placement args
        l.a.backend = "rocm"
        seen_pm = {}
        with mock.patch.object(serve.planner, "make", side_effect=lambda path, **kw: (seen_pm.update(kw), {"refuse": None, "ngl": 0, "ctx": 4096})[1]):
            l.make_plan(on_card=True, card=None)
        self.assertEqual(seen_pm.get("backend"), "rocm")

        with tempfile.TemporaryDirectory() as d:
            plan = {"model": "/a.gguf", "ctx": 4096, "threads": 4, "ngl": 35, "layers": 40, "ngl_layers": 34,
                    "n_cpu_moe": 2, "n_cpu_ffn": 0, "ram_cap": 1 << 30, "keep": 1 << 30,
                    "gpu_est": 1000, "llama_gpu_est": 900, "proj_work_est": 512}
            entry = SimpleNamespace(name="vlm", args=lambda: [])
            fake_fenced = mock.Mock(proc=mock.Mock(), pids=lambda: [], close=lambda: None, stop=lambda: None)
            with mock.patch.object(serve, "RUNS", d), \
                    mock.patch.object(serve, "RUNTIME_DIR", d), \
                    mock.patch.object(serve.fence, "Fenced", return_value=fake_fenced), \
                    mock.patch.object(serve.fence, "mode", return_value=("none", "")), \
                    mock.patch.object(serve.engine, "tool", side_effect=lambda name: "/llama/" + name), \
                    mock.patch.object(serve.engine, "device_args", return_value=([], {})) as dargs, \
                    mock.patch.object(serve, "card_fields", return_value={"pci": "0000:01:00.0", "backend": "rocm"}) as cf, \
                    mock.patch.object(serve, "Watchdog") as wd_cls:
                wd_inst = wd_cls.return_value
                wd_inst.peak = {"model_vram": 1500, "model_gtt": 0}
                wd_inst.reason = None
                wd_inst.card = None
                eng = serve.Engine(plan, entry, d, card=None, backend="rocm")
                self.assertEqual(dargs.call_args.kwargs.get("backend"), "rocm")
                self.assertEqual(cf.call_args.kwargs.get("backend"), "rocm")
                self.assertEqual(wd_cls.call_args.kwargs.get("ngl"), 35)
                self.assertEqual(wd_cls.call_args.kwargs.get("ngl_layers"), 34)
                self.assertEqual(wd_cls.call_args.kwargs.get("n_layer"), 40)
                self.assertEqual(wd_cls.call_args.kwargs.get("n_cpu_moe"), 2)
                self.assertEqual(wd_cls.call_args.kwargs.get("n_cpu_ffn"), 0)
                self.assertFalse(eng.vision_used)
                eng.vision_used = True
                eng.ready_at = time.monotonic() - 20
                eng.finish()
            with open(os.path.join(d, "calibration.jsonl")) as f:
                row = json.loads(f.readline())
            self.assertTrue(row["vision_used"])

    def test_status_watch_sends_last_event_id_from_initial_snapshot(self):
        seen_headers = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path == "/lodger/events":
                    seen_headers.append(self.headers.get("Last-Event-ID"))
                    body = b": connected\n\n"
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                body = json.dumps({
                    "model": "a", "default": "a", "where": "card", "ready": True, "why": "ok",
                    "context": 4096, "models": {"a": "ok"}, "events": [],
                    "event_log": [{"id": 41, "kind": "info", "msg": "old"}, {"id": 42, "kind": "grow", "msg": "latest"}],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = serve.status(["--port", str(httpd.server_address[1]), "--watch"])
        self.assertEqual(rc, 0)
        self.assertEqual(seen_headers, ["42"])


if __name__ == "__main__":
    unittest.main()
