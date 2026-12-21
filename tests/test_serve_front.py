"""lodger serve's front door, found in the 2026-11-03 audit: request checks, fair waiting between two models, the PC
sleeping, growing back while a card engine fails. No graphics card or llama-server: the engines are small fakes."""
import contextlib
import http.client
import json
import os
import select
import signal
import socket
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest import mock

from lodger import serve
from lodger.sysmem import GiB, MiB
from tests.test_serve import FakeEng, lodger


class Engine:
    """Stands in for llama-server: answers every POST with `whole` (JSON, `status`), or streams `events` (strings
    sent as they are, dicts as `data:` lines) and then closes; cut=True: the engine counts as gone after that."""

    def __init__(self, whole=None, events=None, status=200, cut=False, where="processor", done=True, paths=None):
        self.whole, self.events, self.status, self.cut, self.done = whole, list(events or []), status, cut, done
        self.paths = paths or {}        # path -> JSON answered there instead (token counts)
        self.where, self.dead, self.calls = where, False, []
        self.stopping, self.wd = False, SimpleNamespace(reason=None)
        eng = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                eng.calls.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                if self.path in eng.paths:
                    body = json.dumps(eng.paths[self.path]).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    return self.wfile.write(body)
                if eng.events is None or eng.whole is not None or eng.status != 200:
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
                for ev in eng.events:
                    self.wfile.write(ev.encode() if isinstance(ev, str) else b"data: " + json.dumps(ev).encode() + b"\n\n")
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
    """lodger's real handler (main port, or Ollama's with ollama_api) in front of engines handed out one per
    wait_engine()."""

    def __init__(self, engines, key=None, ollama_api=False):
        self.engines, self.engine, self.waits = list(engines), None, []
        self.entry = SimpleNamespace(name="m", path="/nowhere/m.gguf", skip=None, ctx=4096, reasoning=False, settings={})
        self.asleep, self.ready, self.active, self.last_used, self.why = False, True, 0, 0, "ready"
        self.cv, self.force_off_card = threading.Condition(), False
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(self, key, ollama_api))
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def available(self):
        return [self.entry]

    def status(self):
        return {"ready": True}

    def find(self, name):
        return self.entry if name in (None, "", "m") else None

    def cooling(self, entry):
        return None

    def loaded(self):
        return None

    def wait_engine(self, entry, limit=None, ping=None, turn=None):
        self.waits.append(ping)
        self.engine = self.engines.pop(0) if self.engines else None
        return self.engine

    def release(self, e):
        pass

    def using(self, e):
        return serve.contextlib.nullcontext()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        for e in self.engines:
            e.close()

    def raw(self, data, until=b"\r\n\r\n"):
        """Send bytes, return what came back once `until` has arrived (or the connection closed)."""
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
            s.sendall(data)
            out = b""
            while until not in out:
                b = s.recv(65536)
                if not b:
                    break
                out += b
            return out

    def post(self, path, body, headers=None):
        """(status, headers, body bytes)."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request("POST", path, body if isinstance(body, (bytes, str)) else json.dumps(body),
                  {"Content-Type": "application/json", **(headers or {})})
        r = c.getresponse()
        out = r.status, dict(r.getheaders()), r.read()
        c.close()
        return out


class FrontCase(unittest.TestCase):
    def setUp(self):
        self.fronts = []

    def tearDown(self):
        for f in self.fronts:
            f.close()

    def front(self, *engines, **kw):
        f = Front(engines, **kw)
        self.fronts.append(f)
        return f


ASK = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


class RequestTest(FrontCase):
    def test_stream_must_be_true_or_false(self):
        e = Engine(whole={"choices": []})
        status, _, data = self.front(e).post("/v1/chat/completions", dict(ASK, stream="false"))
        self.assertEqual(status, 400)
        self.assertIn(b"'stream' must be true or false", data)
        self.assertEqual(e.calls, [])
        status, _, _ = self.front(Engine(whole={"choices": []})).post("/v1/chat/completions", dict(ASK, stream=None))
        self.assertEqual(status, 200)

    def test_only_streaming_answers_are_streamed(self):
        e = Engine(whole={"tokens": [1, 2]})
        status, headers, data = self.front(e).post("/tokenize", {"content": "hi", "stream": True})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(data), {"tokens": [1, 2]})       # not an event stream of a JSON answer
        self.assertNotEqual(headers.get("Content-Type"), "text/event-stream")

    def test_refused_request_gets_no_go_ahead(self):
        f = self.front()
        out = f.raw(b"POST /v1/chat/completions HTTP/1.1\r\nHost: evil.example\r\nContent-Length: 10\r\n"
                    b"Expect: 100-continue\r\n\r\n")
        self.assertTrue(out.startswith(b"HTTP/1.1 403"), out[:40])
        out = f.raw(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n"
                    b"Expect: 100-continue\r\n\r\n")
        self.assertTrue(out.startswith(b"HTTP/1.1 100"), out[:40])


class Waiter(threading.Thread):
    """A request waiting for a model's engine (wait_engine) in its own thread; it releases the engine at once."""

    def __init__(self, l, name, **kw):
        super().__init__(daemon=True)
        self.l, self.entry, self.kw, self.got = l, l.models[name], kw, None
        self.start()

    def run(self):
        self.got = self.l.wait_engine(self.entry, **{"limit": 5, **self.kw})
        if self.got:
            self.l.release(self.got)


class FairnessTest(unittest.TestCase):
    def setUp(self):
        self.l = lodger()
        self.l.note = lambda text: None

    def loads(self, delay=0.3):
        """start_or_give_up() that installs a fake engine for the model being switched to, after `delay`."""
        def start():
            time.sleep(delay)
            self.l.install(FakeEng(self.l.cur))
            return True
        return mock.patch.object(self.l, "start_or_give_up", side_effect=start)

    def test_requests_for_two_models_are_both_served(self):
        l = self.l
        l.install(FakeEng(l.models["a"]))
        wb = Waiter(l, "b")
        time.sleep(0.1)
        self.assertIs(l.switch_to, l.models["b"])
        with self.loads():
            threading.Timer(0.1, lambda: setattr(self, "wa", Waiter(l, "a"))).start()
            l.switch()                                # loads b; meanwhile a request for a comes in
            wb.join(2)
            self.assertIs(wb.got and wb.got.entry, l.models["b"])   # the request that asked for b gets b first
            self.assertIs(l.switch_to, l.models["a"])
            l.switch()                                # then a, for the request that waited for it
            self.wa.join(2)
        self.assertIs(self.wa.got and self.wa.got.entry, l.models["a"])

    def test_switch_waits_for_requests_that_came_first(self):
        l = self.l
        l.install(FakeEng(l.models["a"]))
        with l.cv:                                # a request for a, not yet served when b is asked for
            l.ticket += 1
            l.waiting[object()] = (l.models["a"], l.ticket)
            l.switch_to, l.switch_ticket = l.models["b"], l.ticket + 1
        with mock.patch.object(l, "start_or_give_up") as start:
            l.switch()
            start.assert_not_called()

    def test_an_answer_continued_after_a_move_keeps_its_place(self):
        l = self.l
        a = l.models["a"]
        e = FakeEng(a)
        l.install(e)
        turn = {}
        got = l.wait_engine(a, limit=1, turn=turn)          # an answer starts on a
        self.assertIs(got, e)
        wb = Waiter(l, "b", limit=0.5)                      # then b is asked for
        time.sleep(0.1)
        self.assertIs(l.switch_to, l.models["b"])
        l.release(e)
        l.drop(e)                                           # a moves (stepped aside) mid-answer
        wa = Waiter(l, "a", limit=2, turn=turn)             # the rest of the answer waits for a again
        time.sleep(0.1)
        with l.cv:
            self.assertFalse(l.may_switch())                # it came before b: no switch away from a
        l.install(FakeEng(a))
        wa.join(2)
        self.assertIs(wa.got and wa.got.entry, a)
        wb.join(2)

    def test_pings_keep_the_place_in_line(self):
        l = self.l
        pings = []
        with mock.patch.object(serve, "PING", 0.2):
            w = Waiter(l, "b", limit=1, ping=lambda: pings.append(1))
            w.join(2)
        self.assertGreaterEqual(len(pings), 3)
        self.assertEqual(l.waiting, {})

    def test_app_gone_ends_the_wait(self):
        l = self.l

        def gone():
            raise OSError("the app went away")
        with mock.patch.object(serve, "PING", 0.1):
            with self.assertRaises(OSError):
                l.wait_engine(l.models["b"], limit=2, ping=gone)
        self.assertEqual(l.waiting, {})


QUIET = SimpleNamespace(update=lambda: None)


class MonitorCase(unittest.TestCase):
    def setUp(self):
        self.l = lodger()
        self.notes = []
        self.l.note = self.notes.append
        self.quiet = [mock.patch.object(self.l, "others_coming", return_value=None),
                      mock.patch.object(self.l, "note_desktop"), mock.patch.object(self.l, "unpause")]
        for p in self.quiet:
            p.start()

    def tearDown(self):
        for p in self.quiet:
            p.stop()


class SleepTest(MonitorCase):
    def test_wake_from_sleep_does_not_stop_a_healthy_model(self):
        l = self.l
        e = FakeEng(l.models["a"], where="card")
        beat = time.time()
        e.watched = lambda: time.time() - beat < 10      # the watchdog's heartbeat runs on wall time
        e.fence = mock.Mock()
        l.install(e)
        l.clock_off -= 3600                             # as after an hour of sleep: the wall clock moved, monotonic didn't
        beat -= 3600
        l.quiet_since = 0
        with mock.patch.object(l, "bring_up", return_value=True):
            l.tick(QUIET)
        e.fence.stop.assert_not_called()
        self.assertIsNone(e.wd.reason)
        self.assertTrue(any("slept" in n for n in self.notes), self.notes)
        self.assertGreater(l.quiet_since, time.monotonic() - 5)     # the card wasn't watched meanwhile: no grow-back yet

    def test_clock_set_forward_does_not_unload_a_model_in_use(self):
        l = self.l
        e = FakeEng(l.models["a"])
        l.install(e)
        l.a.idle = 10
        l.last_used = time.monotonic()                      # used just now
        wall = time.time() + 3600                           # the clock is set an hour ahead (NTP, a time zone fix)
        with mock.patch.object(serve.time, "time", return_value=wall):
            l.tick(QUIET)
        self.assertFalse(e.stopped)

    def test_a_dead_watchdog_still_stops_the_model(self):
        l = self.l
        e = FakeEng(l.models["a"], where="card")
        e.watched = lambda: False
        e.fence = mock.Mock(stop=lambda: setattr(e, "_alive", False))
        l.install(e)
        l.clock_off -= 3600
        with mock.patch.object(l, "bring_up", return_value=True):
            l.tick(QUIET)                               # grace after waking ...
            self.assertTrue(e.alive())
            l.grace_until = 0                           # ... but not longer than that
            l.tick(QUIET)
        self.assertFalse(e.alive())


class ContextTest(MonitorCase):
    """An automatic context decided while something else held memory (a game) may grow at the model's next start
    from unloaded, never shrink: apps were told the longer one. A context from models.toml is never changed."""

    def unload_and_wake(self, entry):
        l = self.l
        l.install(FakeEng(entry))
        l.a.idle, l.last_used = 1, 0
        l.tick(QUIET)                                           # unloaded when unused
        self.assertIsNone(l.engine)
        with mock.patch.object(l, "bring_up", return_value=True):
            l.wake_up()

    def test_automatic_context_grows_at_the_next_start_and_never_shrinks(self):
        l, a = self.l, self.l.models["a"]
        a.ctx = None
        ctxs = iter([8192, 32768, 4096])
        with mock.patch.object(serve.planner, "make", side_effect=lambda *x, **k: {"refuse": None, "ctx": next(ctxs)}):
            l.decide_ctx(a)                                     # while a game held the memory
            self.assertEqual(a.ctx, 8192)
            self.unload_and_wake(a)                             # the game has ended
            self.assertEqual(a.ctx, 32768)
            self.unload_and_wake(a)                             # a game again: the longer context stays
            self.assertEqual(a.ctx, 32768)

    def test_a_context_from_the_model_list_is_kept(self):
        l, a = self.l, self.l.models["a"]
        with mock.patch.object(serve.planner, "make") as make:
            l.decide_ctx(a)
            self.unload_and_wake(a)
        make.assert_not_called()
        self.assertEqual(a.ctx, 4096)

    def test_an_unreadable_model_says_why_in_one_line(self):
        l, b = self.l, self.l.models["b"]
        b.ctx = None
        err = SystemExit("llama-fit-params failed (exit 1) for b.gguf:\n0.00.032.853 E gguf_init_from_reader: tensor "
                         "'output.weight' has invalid ggml type 142\nwhat():  failed to load model")
        with mock.patch.object(serve.planner, "make", side_effect=err):
            l.decide_ctx(b)
        self.assertEqual(b.skip, "can't be read by this llama.cpp build (gguf_init_from_reader: tensor 'output.weight' "
                                 "has invalid ggml type 142)")

    def test_a_failed_plan_later_keeps_the_model(self):
        l, a = self.l, self.l.models["a"]
        a.ctx = None
        with mock.patch.object(serve.planner, "make", return_value={"refuse": None, "ctx": 8192}):
            l.decide_ctx(a)
        with mock.patch.object(serve.planner, "make", side_effect=SystemExit("llama-fit-params crashed")):
            self.unload_and_wake(a)
        self.assertEqual((a.ctx, a.skip), (8192, None))

class GrowBackTest(MonitorCase):
    def test_card_engine_stopped_during_the_hand_over_keeps_the_processor(self):
        l = self.l
        l.a.allow_gpu = True
        old = FakeEng(l.models["a"])
        l.install(old)
        l.quiet_since = l.last_aside = 0
        new = FakeEng(l.models["a"], where="card")
        got = l.wait_engine(l.models["a"], limit=1)     # an answer is being written on the processor
        self.assertIs(got, old)

        def game_starts():
            new.wd.reason = "an app needs the graphics card"
            new._alive = False
            time.sleep(0.3)
            l.release(old)
        with mock.patch.object(l, "make_plan", return_value={"refuse": None, "ngl": 99}), \
                mock.patch.object(l, "launch", return_value=new), mock.patch.object(serve, "GROW_WAIT", 5):
            threading.Timer(0.2, game_starts).start()
            l.tick(QUIET)
        self.assertIs(l.engine, old)
        self.assertFalse(old.stopped)
        self.assertEqual(l.why_off_card, "stepped aside: an app needs the graphics card")


class SettleTest(MonitorCase):
    class Watch:
        """The monitor's Neighbors: samples (age in seconds, card memory in use), newest last."""
        pci = "0000:03:00.0"

        def __init__(self, samples, reason=None):
            now = time.monotonic()
            self.hist = [(now - age, {}, {"used": used}) for age, used in samples]
            self.reason = reason

        def update(self):
            return self.reason

    def settled(self, samples, quiet_for=60, reason=None):
        l = self.l
        l.nb, l.nb_thread = self.Watch(samples, reason), threading.current_thread()
        l.quiet_since = time.monotonic() - quiet_for
        return l.card_settled(SimpleNamespace(pci="0000:03:00.0"))

    def test_a_card_watched_calm_long_enough_skips_the_wait(self):
        self.assertTrue(self.settled([(a, 900 * MiB) for a in (5, 4, 3, 2, 1, 0)]))

    def test_too_short_a_watch_waits(self):
        self.assertFalse(self.settled([(a, 900 * MiB) for a in (2, 1, 0)]))
        self.assertFalse(self.settled([(a, 900 * MiB) for a in (5, 4, 3, 2, 1, 0)], quiet_for=2))

    def test_a_gap_in_the_watch_waits(self):
        self.assertFalse(self.settled([(a, 900 * MiB) for a in (6, 5, 1, 0)]))   # the monitor was busy starting

    def test_memory_still_growing_waits(self):
        self.assertFalse(self.settled([(a, (900 + 60 * (5 - a)) * MiB) for a in (5, 4, 3, 2, 1, 0)]))
        self.assertTrue(self.settled([(a, (900 - 300 * (5 - a)) * MiB + 2 * GiB) for a in (5, 4, 3, 2, 1, 0)]))

    def test_an_app_seen_now_waits_and_restarts_the_quiet_time(self):
        before = time.monotonic()
        self.assertFalse(self.settled([(a, 900 * MiB) for a in (5, 4, 3, 2, 1, 0)], reason="game is keeping it busy"))
        self.assertGreaterEqual(self.l.quiet_since, before)

    def test_only_the_monitors_own_thread_or_card_counts(self):
        calm = [(a, 900 * MiB) for a in (5, 4, 3, 2, 1, 0)]
        l = self.l
        self.assertFalse(l.card_settled(SimpleNamespace(pci="0000:03:00.0")))       # no monitor yet
        self.settled(calm)
        self.assertFalse(l.card_settled(SimpleNamespace(pci="0000:0a:00.0")))
        got = []
        t = threading.Thread(target=lambda: got.append(l.card_settled(SimpleNamespace(pci="0000:03:00.0"))))
        t.start()
        t.join()
        self.assertEqual(got, [False])


class PowerTest(MonitorCase):
    def test_unplugged_laptop_moves_off_the_card(self):
        l = self.l
        e = FakeEng(l.models["a"], where="card")
        l.install(e)
        card = SimpleNamespace(integrated=False)
        with mock.patch.object(serve.sysmem, "dgpu", return_value=card), \
                mock.patch.object(serve.gpus, "power_source", return_value=("battery", "on battery (BAT0 discharging)")), \
                mock.patch.object(serve.config, "get", return_value={"gpu_on_battery": False}), \
                mock.patch.object(l, "bring_up", return_value=True) as up:
            l.tick(QUIET)
            l.tick(QUIET)
        self.assertTrue(e.stopped)
        up.assert_called_with(want_card=False)
        self.assertIn("battery", l.why_off_card)
        self.assertEqual(l.quiet_needed, serve.QUIET_SECONDS)       # not a sign the card is contested

    def test_unplugged_seen_first_by_the_watchdog_is_not_contention(self):
        # the watchdog checks the power every second, serve every 10 s: whichever sees it first, the wait for
        # growing back mustn't grow (it did when the watchdog stopped the model)
        l = self.l
        e = FakeEng(l.models["a"], where="card")
        l.install(e)
        l.card_since = time.monotonic() - 60                       # on the card for a minute: "came back too soon"
        e.wd.reason = "the PC went on battery (gpu_on_battery in config.toml); giving the graphics card back"
        e._alive = False
        with mock.patch.object(serve.sysmem, "dgpu", return_value=SimpleNamespace(integrated=False)), \
                mock.patch.object(serve.gpus, "power_source", return_value=("battery", "on battery")), \
                mock.patch.object(serve.config, "get", return_value={"gpu_on_battery": False}), \
                mock.patch.object(l, "bring_up", return_value=True):
            l.tick(QUIET)
        self.assertEqual(l.quiet_needed, serve.QUIET_SECONDS)
        self.assertIn("battery", l.why_off_card)

    def test_asked_move_is_not_lost_to_the_power_check(self):
        l = self.l
        e = FakeEng(l.models["a"], where="card")
        l.install(e)

        def unplugged():
            l.force_off_card = True                             # POST /lodger/move while the power is read
            return None
        with mock.patch.object(l, "unplugged", side_effect=unplugged), \
                mock.patch.object(l, "bring_up", return_value=True):
            l.tick(QUIET)
        self.assertTrue(e.stopped)

    def test_plugged_in_or_allowed_stays(self):
        l = self.l
        e = FakeEng(l.models["a"], where="card")
        l.install(e)
        for src, allowed, integrated in (("ac", False, False), ("battery", True, False), ("battery", False, True)):
            l.last_power = 0
            with mock.patch.object(serve.sysmem, "dgpu", return_value=SimpleNamespace(integrated=integrated)), \
                    mock.patch.object(serve.gpus, "power_source", return_value=(src, "")), \
                    mock.patch.object(serve.config, "get", return_value={"gpu_on_battery": allowed}):
                l.tick(QUIET)
            self.assertFalse(e.stopped, (src, allowed, integrated))


MODELS_TOML = """
default = "{default}"
folders = []
[models.a]
file = "{d}/a.gguf"
{a_extra}
[models.{other}]
file = "{d}/{other}.gguf"
"""


class ReloadTest(MonitorCase):
    def setUp(self):
        super().setUp()
        self.d = tempfile.mkdtemp()
        for n in ("a", "b", "c"):
            open(os.path.join(self.d, f"{n}.gguf"), "wb").close()
        self.cfg = os.path.join(self.d, "models.toml")
        self.write(other="b")
        from lodger import catalog
        self.catalog = catalog
        self.p = [mock.patch.object(catalog, "CONFIG", self.cfg), mock.patch.object(catalog, "header", return_value={"general.architecture": "llama"})]
        for p in self.p:
            p.start()
        models, default = catalog.load(None, self.cfg)
        with mock.patch.object(serve, "RUNS", self.d):
            self.l = serve.Lodger(self.l.a, models, default)
        self.l.note = self.notes.append
        for e in self.l.models.values():
            e.ctx = e.ctx or 4096

    def tearDown(self):
        for p in self.p:
            p.stop()
        super().tearDown()

    def write(self, other="b", default="a", a_extra=""):
        with open(self.cfg, "w") as f:
            f.write(MODELS_TOML.format(d=self.d, other=other, default=default, a_extra=a_extra))

    def test_reload_adds_removes_and_updates_in_place(self):
        l = self.l
        a = l.models["a"]
        e = FakeEng(a)
        l.install(e)
        self.write(other="c", a_extra="temp = 0.5")
        with mock.patch.object(l, "prepare"):
            self.assertTrue(l.reload("test"))
        self.assertEqual(sorted(l.models), ["a", "c"])
        self.assertIs(l.models["a"], a)                         # the same model: requests in flight keep it
        self.assertEqual(a.settings.get("temp"), 0.5)           # its new settings apply from its next start
        self.assertIs(l.engine, e)
        self.assertFalse(e.stopped)
        self.assertTrue(any("b" in n and "removed" in n for n in self.notes), self.notes)

    def test_removed_current_model_is_unloaded_and_nothing_loads_unasked(self):
        l = self.l
        l.cur = l.models["b"]
        e = FakeEng(l.models["b"], where="card")
        l.install(e)
        b = l.models["b"]
        self.write(other="c")
        with mock.patch.object(l, "prepare"):
            l.reload("test")
        self.assertTrue(b.skip)
        self.assertIsNone(l.wait_engine(b, limit=0.2))
        self.assertIsNone(l.switch_to)
        with mock.patch.object(l, "bring_up") as up, mock.patch.object(l, "start_or_give_up") as start:
            l.tick(QUIET)
            l.tick(QUIET)
        self.assertTrue(e.stopped)
        up.assert_not_called()
        start.assert_not_called()
        self.assertTrue(l.asleep)                               # the default loads on the next request, not before
        self.assertIs(l.cur, l.models["a"])

    def test_removal_waits_for_the_answer_being_written(self):
        l = self.l
        l.cur = l.models["b"]
        e = FakeEng(l.models["b"])
        l.install(e)
        l.busy[e] = 1
        self.write(other="c")
        with mock.patch.object(l, "prepare"):
            l.reload("test")
        l.tick(QUIET)
        self.assertFalse(e.stopped)
        del l.busy[e]
        l.tick(QUIET)
        self.assertTrue(e.stopped)

    def test_skipped_current_model_is_unloaded(self):
        l = self.l
        a = l.models["a"]
        e = FakeEng(a)
        l.install(e)
        self.write(a_extra='skip = "not today"')
        with mock.patch.object(l, "prepare"):
            l.reload("test")
        self.assertTrue(a.skip)
        with mock.patch.object(l, "bring_up") as up:
            l.tick(QUIET)
        self.assertTrue(e.stopped)
        up.assert_not_called()
        self.assertIsNone(l.engine)

    def test_changed_loaded_model_keeps_its_running_context(self):
        l = self.l
        a = l.models["a"]
        a.ctx = 8192
        l.install(FakeEng(a))
        self.write(a_extra="temp = 0.5")
        with mock.patch.object(l, "prepare"):
            l.reload("test")
        self.assertEqual(a.ctx, 8192)
        self.assertEqual(l.status()["context"], 8192)
        self.write(a_extra="ctx = 2048")
        with mock.patch.object(l, "prepare"):
            l.reload("test")
        self.assertEqual(a.ctx, 8192)                          # until it starts again
        l.a.idle, l.last_used = 1, 0
        l.tick(QUIET)                                           # unloaded when unused
        self.assertEqual(a.ctx, 2048)

    def test_a_context_set_after_an_automatic_one_is_kept(self):
        l, a = self.l, self.l.models["a"]
        a.ctx = None
        with mock.patch.object(serve.planner, "make", return_value={"refuse": None, "ctx": 8192}):
            l.decide_ctx(a)
        self.write(a_extra="ctx = 2048")
        with mock.patch.object(l, "prepare"):
            l.reload("test")
        self.assertEqual(a.ctx, 2048)
        with mock.patch.object(serve.planner, "make", return_value={"refuse": None, "ctx": 65536}) as make, \
                mock.patch.object(l, "bring_up", return_value=True):
            l.wake_up()
        make.assert_not_called()
        self.assertEqual(a.ctx, 2048)

    def test_wrong_types_in_the_file_keep_the_models(self):
        l = self.l
        for text in ('defaults = "x"\n[models.a]\nfile = "a.gguf"\n', "models = 1\n"):
            with open(self.cfg, "w") as f:
                f.write(text)
            self.assertFalse(l.reload("test"), text)
            self.assertEqual(sorted(l.models), ["a", "b"])
            self.assertTrue(l.status()["models_file"]["error"], text)

    def test_broken_file_keeps_the_models(self):
        l = self.l
        with open(self.cfg, "w") as f:
            f.write("[models.a\nfile = ")
        self.assertFalse(l.reload("test"))
        self.assertEqual(sorted(l.models), ["a", "b"])
        self.assertIn("models.toml", l.status()["models_file"]["error"])

    def test_changed_file_is_noticed(self):
        l = self.l
        l.models_seen = l.models_stat()
        self.write(other="c")
        st = os.stat(self.cfg)
        os.utime(self.cfg, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
        with mock.patch.object(l, "reload") as reload:
            l.watch_models(time.monotonic())
            reload.assert_not_called()                          # just changed: maybe still being written
            l.watch_models(time.monotonic() + 1)
            reload.assert_not_called()
            l.watch_models(time.monotonic() + 5)
            reload.assert_called_once()

    def test_sighup_asks_for_a_reload(self):
        l = self.l
        l.install(FakeEng(l.models["a"]))
        handler = serve.on_hangup(l, tty=False)
        handler(signal.SIGHUP, None)
        with mock.patch.object(l, "reload") as reload:
            l.tick(QUIET)
        reload.assert_called_once()


class RelayTest(FrontCase):
    def test_clean_end_during_a_hand_over_is_not_a_move(self):
        chunks = [{"content": "one", "stop": False}, {"content": " two", "stop": True}]
        e = Engine(events=chunks, done=False)
        f = self.front(e)
        wait = f.wait_engine

        def handed_over(entry, limit=None, ping=None, turn=None):
            got = wait(entry, limit, ping, turn=turn)
            f.engine = object()                                 # the card engine took over; e finishes this one
            return got
        f.wait_engine = handed_over
        status, _, data = f.post("/completion", {"prompt": "count", "stream": True})
        self.assertEqual(status, 200)
        self.assertNotIn(b"moved", data)
        self.assertIn(b'"stop": true', data)


class HangupTest(MonitorCase):
    """SIGHUP reloads a lodger run as a service; a lodger whose terminal closed stops (its models with it), and
    writing to a terminal that is gone never stops it halfway."""
    def test_closed_terminal_stops_lodger(self):
        with self.assertRaises(KeyboardInterrupt):
            serve.on_hangup(self.l, tty=True)(signal.SIGHUP, None)
        self.assertIsNone(self.l.reload_wanted)

    def test_log_to_a_closed_terminal_does_not_raise(self):
        class Gone:
            def write(self, s):
                raise OSError(5, "Input/output error")

            def flush(self):
                raise OSError(5, "Input/output error")
        with mock.patch.object(serve.sys, "stdout", Gone()):
            serve.log("still here")

    def test_monitor_survives_its_own_error_note_failing(self):
        l = serve.Lodger.__new__(serve.Lodger)
        l.__dict__.update(self.l.__dict__)
        calls = []

        def tick(nb):
            calls.append(1)
            if len(calls) == 3:
                l.closing = True
            raise OSError("sysfs went away")

        def note(text):
            raise OSError(5, "Input/output error")
        l.note = note
        l.out = "/nonexistent/lodger-run"                   # monitor-errors.log can't be written either
        with mock.patch.object(l, "tick", side_effect=tick), mock.patch.object(serve, "Neighbors"), \
                mock.patch.object(serve.time, "sleep"):
            l.monitor()
        self.assertEqual(len(calls), 3)


class StatusTest(MonitorCase):
    def test_status_says_enough_to_find_a_problem(self):
        l = self.l
        e = FakeEng(l.models["a"])
        e.started, e.out = time.monotonic() - 30, "/runs/x"
        l.install(e)
        got = l.wait_engine(l.models["a"], limit=1)
        st = json.loads(json.dumps(l.status()))
        self.assertEqual(st["engine"]["where"], "processor")
        self.assertEqual(st["engine"]["log"], "/runs/x/engine.log")
        self.assertGreaterEqual(st["engine"]["up_s"], 29)
        self.assertEqual(st["answers_being_written"], 1)
        self.assertIn("waiting", st)
        self.assertIn("uptime_s", st)
        l.release(got)


class DesktopNoteTest(unittest.TestCase):
    """What lodger notes as the desktop's use of the card (reserve.py) never includes a lodger model: not its
    own, not another lodger's (lodger.service next to a test or stress lodger), and nothing is noted while lodger
    memory is on the move."""
    GiB = serve.GiB

    def setUp(self):
        self.l = lodger()
        self.used = 10 * self.GiB
        self.theirs = [9 * self.GiB, 9 * self.GiB]          # another lodger's model, as each look sees it
        self.card = SimpleNamespace(pci="0000:03:00.0", integrated=False, asleep=lambda: False,
                                    memory=lambda: {"used": self.used, "gtt_used": 0}, usage=self.usage)
        self.noted = []
        for p in (mock.patch.object(serve.sysmem, "dgpu", return_value=self.card),
                  mock.patch.object(serve.reserve, "note", lambda pci, used: self.noted.append(used)),
                  mock.patch.object(serve.sysmem, "lodger_use",
                                    lambda dev, ours=None: serve.sysmem.gpu_use(dev, [900]))):
            p.start()
            self.addCleanup(p.stop)

    def usage(self, pids):
        return {900: {"vram": self.theirs.pop(0) if len(self.theirs) > 1 else self.theirs[0], "gtt": 0}} \
            if 900 in pids else {}

    def test_another_lodgers_model_is_not_the_desktop(self):
        self.l.install(FakeEng(self.l.models["a"], where="processor"))
        self.l.note_desktop()
        self.assertEqual(self.noted, [1 * self.GiB])

    def test_our_card_model_counts_once(self):
        e = FakeEng(self.l.models["a"], where="card")
        e.wd.now["vram"] = 9 * self.GiB                     # the same model fdinfo sees as pid 900
        self.l.install(e)
        self.l.note_desktop()
        self.assertEqual(self.noted, [1 * self.GiB])

    def test_nothing_noted_while_a_lodger_model_loads(self):
        self.theirs = [6 * self.GiB, 9 * self.GiB]
        self.l.note_desktop()
        self.assertEqual(self.noted, [])

    def test_nothing_noted_while_our_engine_stops(self):
        e = FakeEng(self.l.models["a"], where="card")
        e.stopping = True
        self.l.install(e)
        self.l.note_desktop()
        self.assertEqual(self.noted, [])

    def test_wait_vram_release_waits_for_driver_drop(self):
        # First sample right after old.stop() is still high (18 GiB), drops over two 0.2 s polls to 3 GiB and stays steady
        samples = iter([{"used": 18 * self.GiB}, {"used": 10 * self.GiB}, {"used": 3 * self.GiB}, {"used": 3 * self.GiB}])
        card = mock.Mock(integrated=False, memory=lambda: next(samples, {"used": 3 * self.GiB}))
        slept = []
        with mock.patch.object(serve.sysmem, "dgpu", return_value=card), \
                mock.patch.object(serve.time, "sleep", side_effect=lambda s: slept.append(s)):
            serve.Lodger._wait_vram_release(20 * self.GiB, timeout_s=5.0, before_used=23 * self.GiB)
        self.assertEqual(len(slept), 3)


class StreamingKeepaliveAndErrorTest(FrontCase):
    def test_slow_prompt_disconnect_aborts_upstream_prompt_eval_quickly(self):
        started = threading.Event()
        closed = threading.Event()

        class SlowH(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                started.set()
                try:
                    closed.wait(5)
                finally:
                    pass

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), SlowH)
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        eng = SimpleNamespace(port=httpd.server_address[1], auth=lambda: {}, alive=lambda: True,
                              stopping=False, wd=SimpleNamespace(reason=None), where="processor")
        f = self.front(eng)
        exited = threading.Event()

        @contextlib.contextmanager
        def track_using(e):
            try:
                yield
            finally:
                exited.set()

        f.using = track_using
        s = socket.create_connection(("127.0.0.1", f.port), timeout=5)
        body = json.dumps({"model": "m", "stream": False, "messages": [{"role": "user", "content": "hi"}]}).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                  + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
        self.assertTrue(started.wait(2))
        t0 = time.monotonic()
        s.close()
        self.assertTrue(exited.wait(3.0))
        closed.set()
        self.assertLess(time.monotonic() - t0, 3.0)

    def test_chunked_sse_sends_keepalives_before_first_token_without_breaking_readline(self):
        class ChunkedSlowEngine:
            def __init__(self):
                self.where, self.stopping, self.wd = "processor", False, SimpleNamespace(reason=None)

                class H(BaseHTTPRequestHandler):
                    protocol_version = "HTTP/1.1"

                    def log_message(self, *args):
                        pass

                    def do_POST(self):
                        self.rfile.read(int(self.headers["Content-Length"]))
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Transfer-Encoding", "chunked")
                        self.end_headers()
                        time.sleep(0.35)
                        for part in (b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m",'
                                     b'"choices":[{"index":0,"delta":{"content":"hello"},"finish_reason":null}]}\n\n',
                                     b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m",'
                                     b'"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
                                     b'data: [DONE]\n\n'):
                            self.wfile.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
                            self.wfile.flush()
                        self.wfile.write(b"0\r\n\r\n")

                self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
                self.httpd.daemon_threads = True
                self.port = self.httpd.server_address[1]
                threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

            def auth(self):
                return {}

            def alive(self):
                return True

            def close(self):
                self.httpd.shutdown()
                self.httpd.server_close()

        eng = ChunkedSlowEngine()
        self.addCleanup(eng.close)
        f = self.front(eng)
        with mock.patch.object(serve, "PING", 0.1):
            status, headers, raw = f.post("/v1/chat/completions", dict(ASK, stream=True))
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Content-Type"), "text/event-stream")
        self.assertIn(b":\n\n", raw)
        self.assertIn(b'"content":"hello"', raw)
        self.assertIn(b"data: [DONE]", raw)

    def test_slow_load_ping_does_not_commit_headers_before_upstream_error(self):
        eng = Engine(whole={"error": {"message": "context exceeded", "type": "context_length_exceeded"}}, status=400)
        self.addCleanup(eng.close)
        f = self.front(eng)
        orig_wait = f.wait_engine

        def slow_wait(entry, limit=None, ping=None, turn=None):
            if ping:
                ping()  # must check client liveness without committing HTTP 200 headers
            return orig_wait(entry, limit=limit, ping=ping, turn=turn)

        f.wait_engine = slow_wait
        status, _, raw = f.post("/v1/chat/completions", dict(ASK, stream=True))
        self.assertEqual(status, 400)
        err = json.loads(raw)["error"]
        self.assertEqual(err["message"], "context exceeded")
        self.assertEqual(err["type"], "context_length_exceeded")

        # Same for Ollama streaming: ':' ping must not emit empty NDJSON chunk or commit 200 before 400
        eng2 = Engine(whole={"error": {"message": "bad prompt", "type": "invalid_request_error"}}, status=400)
        self.addCleanup(eng2.close)
        fo = self.front(eng2, ollama_api=True)
        orig_wait2 = fo.wait_engine

        def slow_wait2(entry, limit=None, ping=None, turn=None):
            if ping:
                ping()
            return orig_wait2(entry, limit=limit, ping=ping, turn=turn)

        fo.wait_engine = slow_wait2
        st2, _, raw2 = fo.post("/api/chat", {"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(st2, 400)
        self.assertEqual(json.loads(raw2), {"error": "bad prompt"})

    def test_relay_retries_pre_first_byte_move_and_preserves_status(self):
        stopping_eng = Engine(whole={"error": {"message": "shutting down"}}, status=503)
        stopping_eng.stopping = True
        good_eng = Engine(events=[{"content": "ok", "stop": True}], done=False)
        self.addCleanup(stopping_eng.close)
        self.addCleanup(good_eng.close)
        f = self.front(stopping_eng, good_eng)
        with mock.patch.object(serve.time, "sleep"):
            status, _, raw = f.post("/completion", {"prompt": "hi", "stream": True})
        self.assertEqual(status, 200)
        self.assertIn(b'"content": "ok"', raw)

    def test_http10_and_conn_close_slow_load_keepalives_and_disconnect_abort(self):
        class Http10SlowEngine:
            def __init__(self):
                self.where, self.stopping, self.wd = "processor", False, SimpleNamespace(reason=None)

                class H(BaseHTTPRequestHandler):
                    protocol_version = "HTTP/1.0"

                    def log_message(self, *args):
                        pass

                    def do_POST(self):
                        self.rfile.read(int(self.headers["Content-Length"]))
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.end_headers()
                        time.sleep(0.35)
                        for part in (
                            b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m",'
                            b'"choices":[{"index":0,"delta":{"content":"ok10"},"finish_reason":null}]}\n\n',
                            b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m",'
                            b'"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
                            b'data: [DONE]\n\n',
                        ):
                            self.wfile.write(part)
                            self.wfile.flush()

                self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
                self.httpd.daemon_threads = True
                self.port = self.httpd.server_address[1]
                threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

            def auth(self):
                return {}

            def alive(self):
                return True

            def close(self):
                self.httpd.shutdown()
                self.httpd.server_close()

        eng1 = Http10SlowEngine()
        self.addCleanup(eng1.close)
        f1 = self.front(eng1)
        with mock.patch.object(serve, "PING", 0.1):
            status, headers, raw = f1.post("/v1/chat/completions", dict(ASK, stream=True))
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Content-Type"), "text/event-stream")
        self.assertIn(b":\n\n", raw)
        self.assertIn(b'"content":"ok10"', raw)

        headers_sent = threading.Event()
        upstream_saw_close = threading.Event()

        class ConnCloseStallEngine:
            def __init__(self):
                self.where, self.stopping, self.wd = "processor", False, SimpleNamespace(reason=None)

                class H(BaseHTTPRequestHandler):
                    protocol_version = "HTTP/1.1"

                    def log_message(self, *args):
                        pass

                    def do_POST(self):
                        self.rfile.read(int(self.headers["Content-Length"]))
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        headers_sent.set()
                        deadline = time.monotonic() + 3.0
                        while time.monotonic() < deadline:
                            rlist, _, _ = select.select([self.connection], [], [], 0.2)
                            if rlist and self.connection.recv(1, socket.MSG_PEEK) == b"":
                                upstream_saw_close.set()
                                return

                self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
                self.httpd.daemon_threads = True
                self.port = self.httpd.server_address[1]
                threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

            def auth(self):
                return {}

            def alive(self):
                return True

            def close(self):
                self.httpd.shutdown()
                self.httpd.server_close()

        eng2 = ConnCloseStallEngine()
        self.addCleanup(eng2.close)
        f2 = self.front(eng2)
        with mock.patch.object(serve, "PING", 0.1), mock.patch.object(serve, "SILENCE", 5.0):
            s = socket.create_connection(("127.0.0.1", f2.port), timeout=5)
            body = json.dumps(dict(ASK, stream=True)).encode()
            s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                      + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
            self.assertTrue(headers_sent.wait(2.0))
            time.sleep(0.05)
            s.close()
            self.assertTrue(upstream_saw_close.wait(2.0))

    def test_relay_retries_after_ping_on_sse_and_ollama_raw_generate(self):
        class StallThenDieEngine:
            def __init__(self, chunked=False):
                self.where, self.stopping, self.wd = "processor", False, SimpleNamespace(reason=None)
                self._alive = True
                self.calls = []
                eng = self

                class H(BaseHTTPRequestHandler):
                    protocol_version = "HTTP/1.1"

                    def log_message(self, *args):
                        pass

                    def do_POST(self):
                        eng.calls.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        if chunked:
                            self.send_header("Transfer-Encoding", "chunked")
                        else:
                            self.send_header("Connection", "close")
                        self.end_headers()
                        threading.Event().wait(0.3)
                        eng._alive = False
                        eng.stopping = True

                self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
                self.httpd.daemon_threads = True
                self.port = self.httpd.server_address[1]
                threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

            def auth(self):
                return {}

            def alive(self):
                return self._alive

            def close(self):
                self.httpd.shutdown()
                self.httpd.server_close()

        # 1) POST /v1/completions retries on engine 2 even after ':' keep-alives were flushed
        e1 = StallThenDieEngine()
        e2 = Engine(events=[{"id": "1", "choices": [{"text": "ok", "finish_reason": "stop"}]}])
        self.addCleanup(e1.close)
        self.addCleanup(e2.close)
        f1 = self.front(e1, e2)
        with mock.patch.object(serve, "PING", 0.1), mock.patch.object(serve.time, "sleep"):
            status, _, raw = f1.post("/v1/completions", {"model": "m", "prompt": "hi", "stream": True})
        self.assertEqual(status, 200)
        self.assertEqual(len(e1.calls), 1)
        self.assertEqual(len(e2.calls), 1)
        self.assertIn(b":\n\n", raw)
        self.assertIn(b'"text": "ok"', raw)

        # 2) If engine 1 already flushed ':' keep-alives and engine 2 errors, emit SSE error (no 2nd HTTP status line)
        e3 = StallThenDieEngine()
        e4 = Engine(whole={"error": {"message": "boom"}}, status=500)
        self.addCleanup(e3.close)
        self.addCleanup(e4.close)
        f2 = self.front(e3, e4)
        req_body = json.dumps({"model": "m", "prompt": "hi", "stream": True}).encode()
        raw_http = b""
        with mock.patch.object(serve, "PING", 0.1), mock.patch.object(serve.time, "sleep"):
            raw_http = f2.raw(
                b"POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                + f"Content-Length: {len(req_body)}\r\nConnection: close\r\n\r\n".encode() + req_body,
                until=b'"boom"',
            )
        self.assertEqual(raw_http.count(b"HTTP/1."), 1)
        self.assertTrue(raw_http.startswith(b"HTTP/1.1 200"))
        self.assertIn(b'data: {"error":{"message":"boom","code":500}}', raw_http)

        # 3) POST /api/generate (raw=True, stream=True) retries cleanly on engine 2
        eo1 = StallThenDieEngine(chunked=True)
        eo2 = Engine(events=[{"id": "1", "choices": [{"text": "hello", "finish_reason": "stop"}]}])
        self.addCleanup(eo1.close)
        self.addCleanup(eo2.close)
        fo = self.front(eo1, eo2, ollama_api=True)
        with mock.patch.object(serve, "PING", 0.1), mock.patch.object(serve.time, "sleep"):
            st, _, raw_nd = fo.post("/api/generate", {"model": "m", "prompt": "hi", "raw": True, "stream": True})
        self.assertEqual(st, 200)
        self.assertEqual(len(eo1.calls), 1)
        self.assertEqual(len(eo2.calls), 1)
        objs = [json.loads(line) for line in raw_nd.decode().splitlines() if line.strip()]
        self.assertEqual("".join(o.get("response", "") for o in objs), "hello")
        self.assertTrue(objs[-1]["done"])

    def test_in_stream_shutdown_error_retries_and_continues_across_apis(self):
        shut_err = {"error": {"code": 500, "message": "server is shutting down", "type": "server_error"}}

        def chat_chunk(text=None, finish=None):
            delta = {"content": text} if text is not None else {}
            return {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        # 1) Chat streaming, 0 tokens before watchdog step-aside SIGTERM sends in-stream "server is shutting down"
        e1 = Engine(events=[shut_err], done=False)
        e1.wd.reason = "antigravity took 631 MiB of graphics memory in 5 s; giving the graphics card back"
        e2 = Engine(events=[chat_chunk("Hello!"), chat_chunk(finish="stop")])
        self.addCleanup(e1.close)
        self.addCleanup(e2.close)
        f = self.front(e1, e2)
        status, _, raw = f.post("/v1/chat/completions", dict(ASK, stream=True))
        self.assertEqual(status, 200)
        self.assertNotIn(b"shutting down", raw)
        self.assertIn(b'"content": "Hello!"', raw)
        self.assertIn(b"data: [DONE]", raw)
        self.assertEqual(len(e2.calls), 1)
        self.assertEqual(e2.calls[0][1]["messages"], ASK["messages"])

        # 2) Chat streaming mid-answer: partial text is preserved and continued on engine 2
        e3 = Engine(events=[chat_chunk("Hello"), shut_err], done=False)
        e3.wd.reason = "stepping aside"
        e4 = Engine(events=[chat_chunk(" world"), chat_chunk(finish="stop")])
        self.addCleanup(e3.close)
        self.addCleanup(e4.close)
        status, _, raw = self.front(e3, e4).post("/v1/chat/completions", dict(ASK, stream=True))
        self.assertEqual(status, 200)
        self.assertNotIn(b"shutting down", raw)
        self.assertIn(b'"content": "Hello"', raw)
        self.assertIn(b'"content":" world"', raw)
        self.assertEqual(e4.calls[0][1]["messages"][-1], {"role": "assistant", "content": "Hello"})

        # 3) Chat non-streaming: retries cleanly and returns HTTP 200 JSON
        e5 = Engine(events=[shut_err], done=False)
        e5.stopping = True
        e6 = Engine(events=[chat_chunk("whole ok"), chat_chunk(finish="stop")])
        self.addCleanup(e5.close)
        self.addCleanup(e6.close)
        status, _, raw = self.front(e5, e6).post("/v1/chat/completions", dict(ASK, stream=False))
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["choices"][0]["message"]["content"], "whole ok")

        # 4) Anthropic Messages streaming: event: error with shutting down retries cleanly
        m_err = 'event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"server is shutting down"}}\n\n'
        m_ok = [
            'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message",'
            '"role":"assistant","content":[],"model":"m","usage":{"input_tokens":5,"output_tokens":0}}}\n\n',
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}\n\n',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":1}}\n\n',
            'event: message_stop\ndata: {"type":"message_stop"}\n\n',
        ]
        em1 = Engine(events=[m_err], done=False)
        em1.stopping = True
        em2 = Engine(events=m_ok, done=False)
        self.addCleanup(em1.close)
        self.addCleanup(em2.close)
        status, _, raw = self.front(em1, em2).post("/v1/messages", {"model": "m", "max_tokens": 16,
                                                                     "messages": [{"role": "user", "content": "hi"}],
                                                                     "stream": True})
        self.assertEqual(status, 200)
        self.assertNotIn(b"shutting down", raw)
        self.assertIn(b'"text":"hi"', raw)

        # 5) OpenAI Responses streaming: response.failed with shutting down retries cleanly
        r_err = (
            'event: response.failed\ndata: {"type":"response.failed","response":{"status":"failed",'
            '"error":{"code":"server_error","message":"server is shutting down"}}}\n\n'
        )
        r_ok = [
            'event: response.created\ndata: {"type":"response.created","sequence_number":0,'
            '"response":{"id":"resp_1","object":"response","status":"in_progress","output":[]}}\n\n',
            'event: response.output_item.added\ndata: {"type":"response.output_item.added","sequence_number":1,'
            '"output_index":0,"item":{"id":"msg_1","type":"message","role":"assistant","status":"in_progress","content":[]}}\n\n',
            'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","sequence_number":2,'
            '"item_id":"msg_1","output_index":0,"content_index":0,"delta":"ok"}\n\n',
            'event: response.completed\ndata: {"type":"response.completed","sequence_number":3,'
            '"response":{"id":"resp_1","object":"response","status":"completed",'
            '"output":[{"id":"msg_1","type":"message","role":"assistant","status":"completed",'
            '"content":[{"type":"output_text","text":"ok"}]}]}}\n\n',
        ]
        er1 = Engine(events=[r_err], done=False)
        er1.stopping = True
        er2 = Engine(events=r_ok, done=False)
        self.addCleanup(er1.close)
        self.addCleanup(er2.close)
        status, _, raw = self.front(er1, er2).post("/v1/responses", {"model": "m", "input": "hi", "stream": True})
        self.assertEqual(status, 200)
        self.assertNotIn(b"shutting down", raw)
        self.assertIn(b'"delta":"ok"', raw)

        # 6) Ollama /api/chat streaming retries cleanly without emitting an error chunk
        eo1 = Engine(events=[shut_err], done=False)
        eo1.stopping = True
        eo2 = Engine(events=[chat_chunk("ollama ok"), chat_chunk(finish="stop")])
        self.addCleanup(eo1.close)
        self.addCleanup(eo2.close)
        status, _, raw = self.front(eo1, eo2, ollama_api=True).post(
            "/api/chat", {"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        objs = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
        self.assertFalse(any("error" in o for o in objs))
        self.assertEqual("".join(o.get("message", {}).get("content", "") for o in objs), "ollama ok")

        # 7) relay() (/v1/completions): pre-first-token retries cleanly; mid-stream reports move instead of shutting down
        ec1 = Engine(events=[shut_err], done=False)
        ec1.stopping = True
        ec2 = Engine(events=[{"id": "1", "choices": [{"text": "relayed ok", "finish_reason": "stop"}]}])
        self.addCleanup(ec1.close)
        self.addCleanup(ec2.close)
        with mock.patch.object(serve.time, "sleep"):
            status, _, raw = self.front(ec1, ec2).post("/v1/completions", {"model": "m", "prompt": "hi", "stream": True})
        self.assertEqual(status, 200)
        self.assertNotIn(b"shutting down", raw)
        self.assertIn(b'"text": "relayed ok"', raw)

        ec3 = Engine(events=[{"id": "1", "choices": [{"text": "part", "finish_reason": None}]}, shut_err], done=False)
        ec3.stopping = True
        self.addCleanup(ec3.close)
        status, _, raw = self.front(ec3).post("/v1/completions", {"model": "m", "prompt": "hi", "stream": True})
        self.assertEqual(status, 200)
        self.assertNotIn(b"shutting down", raw)
        self.assertIn(b"the model moved while writing", raw)

        # Truncated relay EOF right after a finish_reason=None chunk reports move even if alive() hasn't flipped yet
        ec4 = Engine(events=[{"id": "1", "choices": [{"text": "part", "finish_reason": None}]}], done=False)
        self.addCleanup(ec4.close)
        status, _, raw = self.front(ec4).post("/v1/completions", {"model": "m", "prompt": "hi", "stream": True})
        self.assertEqual(status, 200)
        self.assertIn(b"the model moved while writing", raw)

        # 8) External SIGTERM (stopping=False, wd.reason=None, engine dies right after sending "server is shutting down")
        ex1 = Engine(events=[shut_err], cut=True, done=False)
        ex2 = Engine(events=[chat_chunk("after ext"), chat_chunk(finish="stop")])
        self.addCleanup(ex1.close)
        self.addCleanup(ex2.close)
        status, _, raw = self.front(ex1, ex2).post("/v1/chat/completions", dict(ASK, stream=True))
        self.assertEqual(status, 200)
        self.assertNotIn(b"shutting down", raw)
        self.assertIn(b'"content": "after ext"', raw)

        ex3 = Engine(whole={"error": {"message": "server is shutting down"}}, status=503)
        ex4 = Engine(whole={"data": [{"embedding": [0.1]}]})
        self.addCleanup(ex3.close)
        self.addCleanup(ex4.close)
        timer = threading.Timer(0.05, setattr, args=(ex3, "dead", True))
        timer.start()
        self.addCleanup(timer.cancel)
        with mock.patch.object(serve.time, "sleep"):
            status, _, raw = self.front(ex3, ex4).post("/v1/embeddings", {"model": "m", "input": "hi"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw), {"data": [{"embedding": [0.1]}]})

        # 9) Healthy running engine sending a real in-stream error passes it straight through without retrying or waiting
        real_err = {"error": {"code": 400, "message": "context exceeded", "type": "exceed_context_size_error"}}
        eh1 = Engine(events=[real_err], done=False)
        eh2 = Engine(events=[chat_chunk("should not run"), chat_chunk(finish="stop")])
        self.addCleanup(eh1.close)
        self.addCleanup(eh2.close)
        t0 = time.monotonic()
        status, _, raw = self.front(eh1, eh2).post("/v1/chat/completions", dict(ASK, stream=True))
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertEqual(status, 200)
        self.assertIn(b"context exceeded", raw)
        self.assertEqual(len(eh2.calls), 0)


class ConcurrencyAndHardwareParityTest(MonitorCase):
    def test_wait_engine_disconnect_clears_or_reassigns_switch_to(self):
        l = self.l
        l.install(FakeEng(l.models["a"]))
        with mock.patch.object(serve, "PING", 0.05):
            with self.assertRaises(OSError):
                l.wait_engine(l.models["b"], limit=2, ping=lambda: (_ for _ in ()).throw(OSError("gone")))
        self.assertIsNone(l.switch_to)
        self.assertEqual(l.switch_ticket, 0)

    def test_wait_engine_updates_switch_ticket_when_earlier_same_model_waiter_disconnects(self):
        l = self.l
        e = FakeEng(l.models["a"])
        l.install(e)
        got = l.wait_engine(l.models["a"], limit=1)
        self.assertIs(got, e)
        disconnect_ev = threading.Event()
        t1_err = []

        def ping1():
            if disconnect_ev.wait(2):
                raise OSError("gone")

        def run1():
            try:
                with mock.patch.object(serve, "PING", 0.02):
                    l.wait_engine(l.models["b"], limit=3, ping=ping1)
            except OSError as ex:
                t1_err.append(ex)

        t1 = threading.Thread(target=run1, daemon=True)
        t1.start()
        for _ in range(50):
            with l.cv:
                if l.switch_to is l.models["b"] and len(l.waiting) == 1:
                    break
            time.sleep(0.01)
        self.assertIs(l.switch_to, l.models["b"])
        self.assertEqual(l.switch_ticket, 2)

        t2 = Waiter(l, "a", limit=3)
        for _ in range(50):
            with l.cv:
                if len(l.waiting) == 2:
                    break
            time.sleep(0.01)

        t3 = Waiter(l, "b", limit=3)
        for _ in range(50):
            with l.cv:
                if len(l.waiting) == 3:
                    break
            time.sleep(0.01)

        with l.cv:
            l.release(got)
            l.drop(e)
        disconnect_ev.set()
        t1.join(2)
        self.assertEqual(len(t1_err), 1)
        with l.cv:
            self.assertIs(l.switch_to, l.models["b"])
            self.assertEqual(l.switch_ticket, 4)
            self.assertFalse(l.may_switch())
        e2 = FakeEng(l.models["a"])
        l.install(e2)
        t2.join(2)
        self.assertIs(t2.got, e2)
        with l.cv:
            self.assertTrue(l.may_switch())
            l.cur = l.models["b"]
        eb = FakeEng(l.models["b"])
        l.install(eb)
        t3.join(2)
        self.assertIs(t3.got, eb)

    def test_wait_engine_detects_disconnect_via_gone_without_patching_ping(self):
        l = self.l
        e = FakeEng(l.models["a"])
        l.install(e)
        got = l.wait_engine(l.models["a"], limit=1)
        self.assertIs(got, e)
        try:
            for use_attr in (True, False):
                disconnect_ev = threading.Event()
                errs = []
                ping_calls = []

                def gone_fn():
                    if disconnect_ev.is_set():
                        raise OSError("gone")

                if use_attr:
                    ping_fn = lambda: ping_calls.append(1)  # noqa: E731
                    ping_fn.gone = gone_fn
                    kw = {"ping": ping_fn}
                else:
                    kw = {"gone": gone_fn}

                def run_wait():
                    try:
                        l.wait_engine(l.models["b"], limit=5, **kw)
                    except OSError as ex:
                        errs.append(ex)

                t = threading.Thread(target=run_wait, daemon=True)
                t.start()
                for _ in range(50):
                    with l.cv:
                        if l.switch_to is l.models["b"]:
                            break
                    time.sleep(0.01)
                self.assertIs(l.switch_to, l.models["b"])
                t0 = time.monotonic()
                disconnect_ev.set()
                t.join(1.0)
                elapsed = time.monotonic() - t0
                self.assertFalse(t.is_alive())
                self.assertLess(elapsed, 0.6)
                self.assertEqual(len(errs), 1)
                self.assertEqual(ping_calls, [])
                with l.cv:
                    self.assertIsNone(l.switch_to)
                    self.assertEqual(l.switch_ticket, 0)
                    self.assertEqual(l.waiting, {})
        finally:
            l.release(got)

    def test_handler_wait_ping_attaches_gone_and_clears_switch_ticket_on_socket_close(self):
        # 1) H._wait_ping attaches .gone for both non-streaming and streaming handlers
        e_whole = Engine(whole={"tokens": [1]})
        self.addCleanup(e_whole.close)
        f1 = Front([e_whole])
        self.addCleanup(f1.close)
        st, _, _ = f1.post("/tokenize", {"content": "hi"})
        self.assertEqual(st, 200)
        self.assertEqual(len(f1.waits), 1)
        self.assertTrue(callable(getattr(f1.waits[0], "gone", None)))

        e_err = Engine(whole={"error": {"message": "bad", "type": "invalid_request_error"}}, status=400)
        self.addCleanup(e_err.close)
        f2 = Front([e_err])
        self.addCleanup(f2.close)
        orig_wait = f2.wait_engine

        def inspect_stream_ping(entry, limit=None, ping=None, turn=None):
            self.assertTrue(callable(getattr(ping, "gone", None)))
            ping()
            ping.gone()
            return orig_wait(entry, limit=limit, ping=ping, turn=turn)

        f2.wait_engine = inspect_stream_ping
        st2, _, _ = f2.post("/v1/chat/completions", dict(ASK, stream=True))
        self.assertEqual(st2, 400)

        # 2) Real H + real Lodger detects closed switcher socket in < 0.6s without patching serve.PING
        started = threading.Event()
        release_upstream = threading.Event()

        class SlowAnswerH(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                started.set()
                release_upstream.wait(3.0)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                ev = {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "a",
                      "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]}
                self.wfile.write(b"data: " + json.dumps(ev).encode() + b"\n\ndata: [DONE]\n\n")

        up_httpd = ThreadingHTTPServer(("127.0.0.1", 0), SlowAnswerH)
        up_httpd.daemon_threads = True
        threading.Thread(target=up_httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (release_upstream.set(), up_httpd.shutdown(), up_httpd.server_close()))

        l = self.l
        eng_a = FakeEng(l.models["a"])
        eng_a.port = up_httpd.server_address[1]
        eng_a.auth = lambda: {}
        l.install(eng_a)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(l))
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        port = httpd.server_address[1]

        a_res = []

        def run_a():
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                body = json.dumps({"model": "a", "stream": False, "messages": [{"role": "user", "content": "hi"}]})
                c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
                r = c.getresponse()
                a_res.append((r.status, r.read()))
            finally:
                c.close()

        ta = threading.Thread(target=run_a, daemon=True)
        ta.start()
        self.assertTrue(started.wait(2.0))

        body_b = json.dumps({"model": "b", "stream": False, "messages": [{"role": "user", "content": "b"}]}).encode()
        sb = socket.create_connection(("127.0.0.1", port), timeout=5)
        try:
            sb.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                + f"Content-Length: {len(body_b)}\r\n\r\n".encode()
                + body_b
            )
            for _ in range(100):
                with l.cv:
                    if l.switch_to is l.models["b"]:
                        break
                time.sleep(0.01)
            self.assertIs(l.switch_to, l.models["b"])
        finally:
            t0 = time.monotonic()
            sb.close()

        cleared = False
        while time.monotonic() - t0 < 0.6:
            with l.cv:
                if l.switch_to is None and l.switch_ticket == 0 and not l.waiting:
                    cleared = True
                    break
            time.sleep(0.02)
        self.assertTrue(cleared, f"switch_to={l.switch_to} switch_ticket={l.switch_ticket} waiting={l.waiting}")
        release_upstream.set()
        ta.join(3.0)
        self.assertEqual(len(a_res), 1)
        self.assertEqual(a_res[0][0], 200)
        self.assertIs(l.cur, l.models["a"])

    def test_wake_up_preserves_fifo_order_while_asleep(self):
        l = lodger(idle=5)
        l.note = lambda *_: None
        self.assertTrue(l.asleep)
        t_a = threading.Thread(target=l.wait_engine, args=(l.models["a"], 1), daemon=True)
        t_a.start()
        time.sleep(0.05)
        t_b = threading.Thread(target=l.wait_engine, args=(l.models["b"], 1), daemon=True)
        t_b.start()
        time.sleep(0.05)
        with mock.patch.object(l, "start_or_give_up", return_value=True):
            l.wake_up()
        self.assertIs(l.cur, l.models["a"])
        self.assertIs(l.switch_to, l.models["b"])
        t_a.join(2)
        t_b.join(2)

    def test_tick_while_asleep_preserves_fifo_order_and_unload_wanted_wakes_queued_waiters(self):
        l = lodger(idle=5)
        l.note = lambda *_: None
        self.assertTrue(l.asleep)
        loaded_order = []

        def fake_start():
            loaded_order.append(l.cur.name)
            l.install(FakeEng(l.cur))
            return True

        wa = Waiter(l, "a", limit=3)
        for _ in range(50):
            with l.cv:
                if len(l.waiting) == 1:
                    break
            time.sleep(0.01)
        wb = Waiter(l, "b", limit=3)
        for _ in range(50):
            with l.cv:
                if len(l.waiting) == 2 and l.switch_to is l.models["b"]:
                    break
            time.sleep(0.01)

        with l.cv:
            self.assertFalse(l.may_switch())
        with mock.patch.object(l, "others_coming", return_value=None), \
                mock.patch.object(l, "note_desktop"), \
                mock.patch.object(l, "unpause"), \
                mock.patch.object(l, "start_or_give_up", side_effect=fake_start):
            l.tick(QUIET)
            self.assertEqual(loaded_order, ["a"])
            self.assertIs(l.cur, l.models["a"])
            self.assertIs(l.switch_to, l.models["b"])
            self.assertFalse(l.asleep)
            wa.join(2)
            self.assertIs(wa.got and wa.got.entry, l.models["a"])
            l.tick(QUIET)
            self.assertEqual(loaded_order, ["a", "b"])
            wb.join(2)
            self.assertIs(wb.got and wb.got.entry, l.models["b"])

            # unload_wanted finishing into asleep=True wakes queued waiters on the next tick
            e_b = l.engine
            got = l.wait_engine(l.models["b"], limit=1)
            self.assertIs(got, e_b)
            wa2 = Waiter(l, "a", limit=3)
            for _ in range(50):
                with l.cv:
                    if l.switch_to is l.models["a"]:
                        break
                time.sleep(0.01)
            l.unload_wanted = "asked to unload"
            l.release(got)
            l.tick(QUIET)
            self.assertTrue(e_b.stopped)
            self.assertTrue(l.asleep)
            self.assertTrue(l.wake)
            l.tick(QUIET)
            self.assertEqual(loaded_order, ["a", "b", "a"])
            wa2.join(2)
            self.assertIs(wa2.got and wa2.got.entry, l.models["a"])

    def test_card_settled_works_for_nvidia_and_integrated_gpus(self):
        l = self.l
        now = time.monotonic()
        nb = SimpleNamespace(
            pci="0000:01:00.0",
            hist=[(now - a, {100: (1, 500 * MiB)}, None) for a in (5, 4, 3, 2, 1, 0)],
            update=lambda: None,
        )
        l.nb, l.nb_thread = nb, threading.current_thread()
        l.quiet_since = now - 60
        self.assertTrue(l.card_settled(SimpleNamespace(pci="0000:01:00.0", sees_every_app=True, integrated=False)))
        nb.hist = [(now - a, {100: (1, 500 * MiB)}, {"used": None}) for a in (5, 4, 3, 2, 1, 0)]
        self.assertTrue(l.card_settled(SimpleNamespace(pci="0000:01:00.0", sees_every_app=False, integrated=True)))

    def test_grow_wait_checks_watched_new_and_restores_old(self):
        l = self.l
        l.a.allow_gpu = True
        old = FakeEng(l.models["a"])
        l.install(old)
        l.quiet_since = l.last_aside = 0
        new = FakeEng(l.models["a"], where="card")
        new.watched = lambda: False
        got = l.wait_engine(l.models["a"], limit=1)
        self.assertIs(got, old)
        threading.Timer(0.15, lambda: l.release(old)).start()
        with mock.patch.object(l, "make_plan", return_value={"refuse": None, "ngl": 99}), \
                mock.patch.object(l, "launch", return_value=new), \
                mock.patch.object(serve, "GROW_WAIT", 5):
            l.tick(QUIET)
        self.assertIs(l.engine, old)
        self.assertTrue(new.stopped)
        self.assertIn("watchdog", l.why_off_card)

    def test_apu_model_gtt_in_note_desktop_and_loaded_wall_clock_expires(self):
        l = lodger(idle=10)
        l.note = lambda *_: None
        l.asleep = False
        e = FakeEng(l.models["a"], where="card")
        e.wd.card = SimpleNamespace(integrated=True)
        e.wd.now = {"vram": 500 * MiB, "gtt": 2 * GiB}
        e.wd.peak = {"model_vram": 500 * MiB, "model_gtt": 2 * GiB}
        l.install(e)
        l.last_used = time.monotonic() - 60
        ent, vram, expires = l.loaded()
        self.assertIs(ent, l.models["a"])
        self.assertEqual(vram, 500 * MiB + 2 * GiB)
        self.assertAlmostEqual(expires, time.time() + 9 * 60, delta=5.0)

        noted = []
        card = SimpleNamespace(pci="0000:c4:00.0", integrated=True, asleep=lambda: False,
                               memory=lambda: {"total": 2 * GiB, "used": 1 * GiB, "gtt_total": 16 * GiB, "gtt_used": 4 * GiB})
        with mock.patch.object(serve.sysmem, "dgpu", return_value=card), \
                mock.patch.object(serve.sysmem, "lodger_use", return_value={"vram": 500 * MiB, "gtt": 2 * GiB}), \
                mock.patch.object(serve.reserve, "note", side_effect=lambda pci, u: noted.append(u)):
            l.note_desktop()
        self.assertEqual(noted, [5 * GiB - (2 * GiB + 500 * MiB)])

    def test_post_unload_and_status_counters_and_slot_save_restore(self):
        l = self.l
        e = FakeEng(l.models["a"], where="card")
        e.port = 12345
        e.auth = lambda: {"Authorization": "Bearer k"}
        e.wd.peak = {"model_vram": 100, "model_gtt": 0}
        e.plan["n_cpu_ffn"] = 2
        l.install(e)
        l.requests = 4
        l.continuations = 1
        st = l.status()
        self.assertEqual(st["requests"], 4)
        self.assertEqual(st["continuations"], 1)
        self.assertEqual(st["plan"]["n_cpu_ffn"], 2)
        self.assertIn("now", st["engine"])
        self.assertIn("peak", st["engine"])

        # Busy unload defers via unload_wanted
        got = l.wait_engine(l.models["a"], limit=1)
        res = l.unload()
        self.assertEqual(res, {"unloaded": False, "unloading": True, "where": "card"})
        l.release(got)
        l.unload_wanted = None
        res2 = l.unload()
        self.assertEqual(res2, {"unloaded": True, "unloading": False, "where": "asleep"})
        self.assertTrue(e.stopped)
        self.assertTrue(l.asleep)

        # Slot save/restore on switch
        l.asleep = False
        e1 = FakeEng(l.models["a"], where="processor")
        e1.port = 11111
        e1.auth = lambda: {}
        l.install(e1)
        l.switch_to = l.models["b"]
        slot_calls = []

        def fake_slot(eng, action, filename, timeout=10.0):
            slot_calls.append((eng.entry.name, action, filename))
            return True

        with mock.patch.object(l, "_slot_action", side_effect=fake_slot), \
                mock.patch.object(l, "start_or_give_up", return_value=True):
            l.switch()
        self.assertEqual(slot_calls, [("a", "save", serve._slot_filename("switch", "a"))])
        self.assertIn("a", l.saved_slots)

        # Slot restore checks planned p["ctx"], not advertised snap.ctx.
        a = l.models["a"]
        a.ctx = 131072
        l.cur = a
        l.switch_to = None
        l.asleep = False
        restore_calls = []

        def fake_restore(eng, action, filename, timeout=10.0):
            restore_calls.append((action, filename))
            return True

        def fake_make_engine(p, snap, out, card):
            return SimpleNamespace(
                where="processor", started=time.monotonic(), wd=SimpleNamespace(reason=None),
                wait_ready=lambda abort=None: True, alive=lambda: True, stop=lambda: None, finish=lambda: None,
            )

        plan_49k = {"refuse": None, "ngl": 0, "ctx": 49152, "threads": 4, "n_cpu_moe": 0,
                    "moe_cache_mib": 0, "keep": 0, "model": a.path}
        l.saved_slots["a"] = ("switch-a.bin", a.path, 131072)
        with mock.patch.object(l, "make_plan", return_value=plan_49k), \
                mock.patch.object(l, "_make_engine", side_effect=fake_make_engine), \
                mock.patch.object(l, "_slot_action", side_effect=fake_restore), \
                mock.patch.object(l, "_remove_slot_file") as rm_slot, \
                mock.patch.object(l, "watched", return_value=True):
            eng = l.launch(want_card=False)
        self.assertIsNotNone(eng)
        self.assertEqual(restore_calls, [])
        rm_slot.assert_called_once_with("switch-a.bin")

        l.saved_slots["a"] = ("switch-a.bin", a.path, 49152)
        with open(os.path.join(l.slot_dir, "switch-a.bin"), "wb") as fp:
            fp.write(b"kv")
        with mock.patch.object(l, "make_plan", return_value=plan_49k), \
                mock.patch.object(l, "_make_engine", side_effect=fake_make_engine), \
                mock.patch.object(l, "_slot_action", side_effect=fake_restore), \
                mock.patch.object(l, "_remove_slot_file") as rm_slot2, \
                mock.patch.object(l, "watched", return_value=True):
            eng2 = l.launch(want_card=False)
        self.assertIsNotNone(eng2)
        self.assertEqual(restore_calls, [("restore", "switch-a.bin")])
        rm_slot2.assert_called_once_with("switch-a.bin")


class ReloadConfigAndApiCompatTest(ReloadTest):
    def test_reload_updates_config_and_rejects_broken_config(self):
        from lodger import config
        l = self.l
        cfg_file = os.path.join(self.d, "config.toml")
        with open(cfg_file, "w") as f:
            f.write("[serve]\nthreads = 6\nallow_gpu = true\n")
        l.a.cli_set = set()
        try:
            with mock.patch.object(config, "PATH", cfg_file), mock.patch.object(l, "prepare"):
                self.assertTrue(l.reload("sighup"))
            self.assertEqual(l.a.threads, 6)
            self.assertTrue(l.a.allow_gpu)
            with open(cfg_file, "w") as f:
                f.write("[serve\nbroken = ")
            with mock.patch.object(config, "PATH", cfg_file), mock.patch.object(l, "prepare"):
                self.assertFalse(l.reload("sighup"))
            self.assertEqual(l.a.threads, 6)
        finally:
            config.use(None)

    def test_reload_aborts_stale_launch_and_install_rejects_removed_entry(self):
        l = self.l
        b = l.models["b"]
        l.cur = b
        l.launching = b
        stale_eng = FakeEng(b)
        stale_eng._launch_gen = l.launch_gen
        self.write(other="c")
        with mock.patch.object(l, "prepare"):
            self.assertTrue(l.reload("removed launching"))
        self.assertIs(l.install(stale_eng), None)
        self.assertIsNone(l.engine)

    def test_model_by_id_endpoint_and_dual_stack_ipv6(self):
        f = Front([])
        self.addCleanup(f.close)
        c = http.client.HTTPConnection("127.0.0.1", f.port, timeout=5)
        c.request("GET", "/v1/models/m")
        r = c.getresponse()
        obj = json.loads(r.read())
        self.assertEqual(r.status, 200)
        self.assertEqual(obj["id"], "m")
        self.assertIsInstance(obj["created"], int)
        c.request("GET", "/v1/models/nope")
        self.assertEqual(c.getresponse().status, 404)
        c.close()

        port = serve.free_port()
        h = serve._bind_local(port, serve.make_handler(f))
        threading.Thread(target=h.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (h.shutdown(), h.server_close()))
        c4 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c4.request("GET", "/v1/models")
        self.assertEqual(c4.getresponse().status, 200)
        c4.close()
        if len(h.servers) > 1:
            c6 = http.client.HTTPConnection("::1", port, timeout=5)
            c6.request("GET", "/v1/models")
            self.assertEqual(c6.getresponse().status, 200)
            c6.close()

    def test_post_move_does_not_clobber_existing_reason_and_post_unload_works(self):
        l = self.l
        e = FakeEng(l.models["a"], where="card")
        l.install(e)
        l.force_off_card = "on battery"
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(l))
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
        c.request("POST", "/lodger/move", "{}", {"Content-Type": "application/json"})
        r = c.getresponse()
        r.read()
        self.assertEqual(r.status, 200)
        self.assertEqual(l.force_off_card, "on battery")
        c.request("POST", "/lodger/unload", "{}", {"Content-Type": "application/json"})
        r2 = c.getresponse()
        obj = json.loads(r2.read())
        self.assertEqual(r2.status, 200)
        self.assertTrue(obj["unloaded"])
        self.assertEqual(obj["where"], "asleep")
        c.close()

    def test_reload_explicit_ctx_not_overwritten_by_inflight_decide_ctx(self):
        l = self.l
        a = l.models["a"]
        a.ctx = None
        entered = threading.Event()
        proceed = threading.Event()

        def slow_make(*args, **kwargs):
            entered.set()
            proceed.wait(3)
            return {"refuse": None, "ctx": 32768}

        t = threading.Thread(target=l.decide_ctx, args=(a,), daemon=True)
        with mock.patch.object(serve.planner, "make", side_effect=slow_make):
            t.start()
            self.assertTrue(entered.wait(2))
            self.write(a_extra="ctx = 8192")
            with mock.patch.object(l, "prepare"):
                self.assertTrue(l.reload("explicit ctx"))
            self.assertEqual(a.ctx, 8192)
            proceed.set()
            t.join(2)
        self.assertEqual(a.ctx, 8192)
        self.assertNotIn("a", l.auto_ctx)

    def test_reload_path_change_never_tags_saved_slot_with_new_path(self):
        l = self.l
        a = l.models["a"]
        old_path = a.path
        e = FakeEng(a, where="processor")
        e.port = 11111
        e.auth = lambda: {}
        e.plan["model"] = old_path
        l.install(e)
        l.switch_to = l.models["b"]
        l.switch_ticket = 1
        a2 = os.path.join(self.d, "a2.gguf")
        with open(a2, "wb") as f:
            f.write(b"GGUF")
        with open(self.cfg, "w") as f:
            f.write(f'[models.a]\nfile = "{a2}"\n[models.b]\nfile = "{l.models["b"].path}"\n')
        with mock.patch.object(l, "prepare"):
            self.assertTrue(l.reload("path changed"))
        self.assertEqual(a.path, a2)
        self.assertTrue(l.unload_wanted)
        with mock.patch.object(l, "_slot_action", return_value=True), \
                mock.patch.object(l, "start_or_give_up", return_value=True):
            l.tick(QUIET)
        self.assertTrue(e.stopped)
        self.assertNotIn("a", l.saved_slots)

    def test_reload_changing_path_and_ctx_during_launch_applies_next_ctx_on_abort(self):
        from lodger import config
        l = self.l
        a = l.models["a"]
        a.ctx = 4096
        a2 = os.path.join(self.d, "a2.gguf")
        with open(a2, "wb") as f:
            f.write(b"GGUF")
        plan = {"refuse": None, "ngl": 0, "ctx": 4096, "threads": 4, "n_cpu_moe": 0,
                "moe_cache_mib": 0, "keep": 0, "model": a.path}
        missing_cfg = os.path.join(self.d, "missing-config.toml")

        class LaunchEng:
            def __init__(self, entry, mode):
                self.entry = entry
                self.where = "processor"
                self.started = time.monotonic()
                self.wd = SimpleNamespace(reason=None)
                self.plan = dict(plan)
                self.out = l.out
                self.mode = mode
                self.stopped = False
                self.finished = False

            def alive(self):
                return not self.stopped

            def wait_ready(self, abort=lambda: False):
                if self.mode == "abort_path_and_ctx":
                    with open(self.out_cfg, "w") as f:
                        f.write(f'[models.a]\nfile = "{a2}"\nctx = 8192\n'
                                f'[models.b]\nfile = "{l.models["b"].path}"\n')
                    with mock.patch.object(l, "prepare"):
                        l.reload("path and ctx changed during launch")
                    return not abort()
                # same-path ctx update while launching succeeds -> defer until stop
                with open(self.out_cfg, "w") as f:
                    f.write(f'[models.a]\nfile = "{a2}"\nctx = 16384\n'
                            f'[models.b]\nfile = "{l.models["b"].path}"\n')
                with mock.patch.object(l, "prepare"):
                    l.reload("ctx changed during successful launch")
                return not abort()

            def stop(self):
                self.stopped = True

            def finish(self):
                self.finished = True

        made = []

        def fake_make_engine(p, snap, out, card):
            eng = LaunchEng(a, made[-1] if made else "abort_path_and_ctx")
            eng.out_cfg = self.cfg
            return eng

        with mock.patch.object(config, "PATH", missing_cfg), \
                mock.patch.object(serve.sysmem, "dgpu", return_value=None), \
                mock.patch.object(l, "make_plan", return_value=plan), \
                mock.patch.object(l, "watched", return_value=True), \
                mock.patch.object(l, "_make_engine", side_effect=fake_make_engine):
            made.append("abort_path_and_ctx")
            res = l._launch(want_card=False)
            self.assertIsNone(res)
            self.assertIsNone(l.launching)
            self.assertEqual(a.path, a2)
            self.assertEqual(a.ctx, 8192)
            self.assertEqual(l.next_ctx, {})

            made.append("succeed_ctx_only")
            res2 = l._launch(want_card=False)
            self.assertIsNotNone(res2)
            self.assertIsNone(l.launching)
            self.assertEqual(a.ctx, 8192)
            self.assertEqual(l.next_ctx, {"a": 16384})
            l.stopped(res2)
            self.assertEqual(a.ctx, 16384)
            self.assertEqual(l.next_ctx, {})

    def test_models_endpoint_ensures_ctx_before_returning_and_excludes_skipped(self):
        l = self.l
        a = l.models["a"]
        a.ctx = 8192
        a.settings = {"mmproj": os.path.join(self.d, "mm.gguf")}
        b = l.models["b"]
        b.ctx = None
        bad = SimpleNamespace(name="bad", path=os.path.join(self.d, "c.gguf"), skip=None, ctx=None,
                              reasoning=False, settings={}, planning_args=lambda: [], args=lambda: [])
        l.models["bad"] = bad
        l.conf["bad"] = l.fingerprint(bad)

        def fake_make(path, **kwargs):
            if path == bad.path:
                raise ValueError("unsupported arch")
            return {"refuse": None, "ctx": 16384, "ngl": 0}

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(l))
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))

        pi_dir = os.path.join(self.d, "pi")
        with mock.patch.object(serve.planner, "make", side_effect=fake_make), \
                mock.patch.object(serve, "PI_DIR", pi_dir):
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
            self.addCleanup(c.close)
            c.request("GET", "/v1/models")
            r = c.getresponse()
            obj = json.loads(r.read())
            self.assertEqual(r.status, 200)
            by_id = {m["id"]: m for m in obj["data"]}
            self.assertEqual(set(by_id), {"a", "b"})
            self.assertEqual(by_id["a"]["context_window"], 8192)
            self.assertTrue(by_id["a"]["vision"])
            self.assertEqual(by_id["b"]["context_window"], 16384)
            self.assertFalse(by_id["b"]["vision"])
            self.assertTrue(bad.skip)

            self.assertTrue(serve.write_pi_config(httpd.server_address[1], obj["data"], "a"))
            with open(os.path.join(pi_dir, "models.json")) as f:
                pi_models = {m["id"]: m for m in json.load(f)["providers"]["lodger"]["models"]}
            self.assertEqual(set(pi_models), {"a", "b"})
            self.assertEqual(pi_models["a"]["input"], ["text", "image"])
            self.assertEqual(pi_models["b"]["input"], ["text"])
            self.assertEqual(pi_models["b"]["contextWindow"], 16384)

            # Single-model endpoint also ensures ctx on demand and returns 404 if decide_ctx skips it
            b.ctx = None
            bad.skip = None
            bad.ctx = None
            c.request("GET", "/v1/models/b")
            rb = c.getresponse()
            self.assertEqual(rb.status, 200)
            self.assertEqual(json.loads(rb.read())["context_window"], 16384)

            c.request("GET", "/v1/models/bad")
            rbad = c.getresponse()
            rbad.read()
            self.assertEqual(rbad.status, 404)
            self.assertTrue(bad.skip)

    def test_ensure_ctx_waits_for_prepare_and_handles_closing_and_reload(self):
        l = self.l
        b = l.models["b"]
        b.ctx = None
        entered = threading.Event()
        proceed = threading.Event()
        calls = []

        def slow_make(path, **kwargs):
            calls.append(path)
            entered.set()
            proceed.wait(3)
            return {"refuse": None, "ctx": 32768, "ngl": 0}

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(l))
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))

        res_box = {}

        def fetch_b():
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
            try:
                c.request("GET", "/v1/models/b")
                r = c.getresponse()
                res_box["status"] = r.status
                res_box["body"] = json.loads(r.read())
            finally:
                c.close()

        with mock.patch.object(serve.planner, "make", side_effect=slow_make):
            t_prep = threading.Thread(target=l.prepare, daemon=True)
            t_prep.start()
            self.assertTrue(entered.wait(2))
            t_req = threading.Thread(target=fetch_b, daemon=True)
            t_req.start()
            t_req.join(0.1)
            self.assertTrue(t_req.is_alive())
            proceed.set()
            t_req.join(2)
            t_prep.join(2)

        self.assertEqual(res_box.get("status"), 200)
        self.assertEqual(res_box.get("body", {}).get("context_window"), 32768)
        self.assertEqual(calls, [b.path])

        # closing=True returns immediately without running decide_ctx
        b.ctx = None
        l.closing = True
        with mock.patch.object(l, "decide_ctx") as dec:
            l.ensure_ctx()
            dec.assert_not_called()
        self.assertIsNone(b.ctx)

        # prepare_gen changing mid-call (via reload) retries and resolves newly added model
        l.closing = False
        reloaded_once = False

        def reload_mid_decide(entry, again=False):
            nonlocal reloaded_once
            if not reloaded_once:
                reloaded_once = True
                self.write(other="c")
                with mock.patch.object(l, "prepare"):
                    l.reload("mid-ensure")
                return
            entry.ctx = 24576

        with mock.patch.object(l, "decide_ctx", side_effect=reload_mid_decide):
            l.ensure_ctx()
        self.assertIn("c", l.models)
        self.assertEqual(l.models["c"].ctx, 24576)

    def test_concurrent_reload_models_endpoints_never_return_null_ctx_or_torn_fields(self):
        l = self.l
        mm = os.path.join(self.d, "mm.gguf")
        open(mm, "wb").close()
        missing_cfg = os.path.join(self.d, "no-config.toml")
        pi_dir = os.path.join(self.d, "pi")

        def write_variant(state):
            b_extra = (f'mmproj = "{mm}"\nreasoning = "on"\ntemp = 0.2\n'
                       if state % 2 == 0 else 'reasoning = "off"\ntemp = 0.8\n')
            c_block = f'[models.c]\nfile = "{self.d}/c.gguf"\nctx = 4096\n' if state % 3 == 0 else ""
            with open(self.cfg, "w") as f:
                f.write(
                    f'default = "a"\nfolders = []\n'
                    f'[models.a]\nfile = "{self.d}/a.gguf"\nctx = 4096\n'
                    f'[models.b]\nfile = "{self.d}/b.gguf"\n{b_extra}'
                    f'{c_block}'
                )

        def fake_make(path, **kwargs):
            extra = kwargs.get("extra") or ()
            ctx = 16384 if "--mmproj" in extra else 8192
            return {"refuse": None, "ctx": ctx, "ngl": 0}

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(l))
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))

        stop = threading.Event()
        errors, null_ctx, torn = [], [], []
        counts = {"reloads": 0, "reqs": 0}
        cnt_lock = threading.Lock()
        valid_b = {(True, True, 16384), (False, False, 8192)}

        def reloader():
            i = 0
            while not stop.is_set():
                write_variant(i)
                try:
                    l.reload(f"hammer-{i}")
                except Exception as ex:
                    with cnt_lock:
                        errors.append(f"reload:{ex!r}")
                with cnt_lock:
                    counts["reloads"] += 1
                i += 1
                time.sleep(0.001)

        def client(idx):
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
            try:
                j = 0
                while not stop.is_set():
                    path = "/v1/models" if (idx + j) % 2 == 0 else "/v1/models/B"
                    try:
                        c.request("GET", path)
                        r = c.getresponse()
                        body = r.read()
                        if r.status != 200:
                            with cnt_lock:
                                errors.append((path, r.status, body))
                            continue
                        obj = json.loads(body)
                        items = obj["data"] if path == "/v1/models" else [obj]
                        for m in items:
                            if m.get("context_window") is None or (m.get("meta") or {}).get("n_ctx") is None:
                                with cnt_lock:
                                    null_ctx.append((path, m))
                            elif m.get("id") == "b":
                                sig = (bool(m.get("vision")), bool(m.get("reasoning")), m.get("context_window"))
                                if sig not in valid_b or m["meta"]["n_ctx"] != m["context_window"]:
                                    with cnt_lock:
                                        torn.append((path, m))
                        with cnt_lock:
                            counts["reqs"] += 1
                    except Exception as ex:
                        with cnt_lock:
                            errors.append(f"req:{path}:{ex!r}")
                        c.close()
                        c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
                    j += 1
            finally:
                c.close()

        with mock.patch.object(serve.config, "PATH", missing_cfg), \
                mock.patch.object(serve.planner, "make", side_effect=fake_make), \
                mock.patch.object(serve, "PI_DIR", pi_dir):
            write_variant(0)
            l.reload("init")
            t_rel = threading.Thread(target=reloader, daemon=True)
            t_cls = [threading.Thread(target=client, args=(i,), daemon=True) for i in range(6)]
            t_rel.start()
            for t in t_cls:
                t.start()
            time.sleep(0.8)
            stop.set()
            t_rel.join(5)
            for t in t_cls:
                t.join(5)
            l.closing = True
            with l.prepare_lock:
                pass

        self.assertEqual(errors, [])
        self.assertEqual(null_ctx, [])
        self.assertEqual(torn, [])
        self.assertGreaterEqual(counts["reloads"], 10)
        self.assertGreaterEqual(counts["reqs"], 50)

    def test_prepare_passes_cv_synchronized_snapshot_to_write_pi_config(self):
        l = self.l
        l.a.port = 8181
        mm = os.path.join(self.d, "mm.gguf")
        open(mm, "wb").close()
        missing_cfg = os.path.join(self.d, "no-config.toml")
        with open(self.cfg, "w") as f:
            f.write(
                f'default = "a"\nfolders = []\n'
                f'[models.a]\nfile = "{self.d}/a.gguf"\nctx = 4096\n'
                f'[models.b]\nfile = "{self.d}/b.gguf"\nmmproj = "{mm}"\nreasoning = "on"\n'
            )
        with mock.patch.object(serve.config, "PATH", missing_cfg), mock.patch.object(l, "prepare"):
            l.reload("setup-vision")
        self.assertIsNone(l.models["b"].ctx)

        captured = []
        entered = threading.Event()
        proceed = threading.Event()

        def fake_make(path, **kwargs):
            entered.set()
            proceed.wait(3)
            ctx = 16384 if "--mmproj" in (kwargs.get("extra") or ()) else 8192
            return {"refuse": None, "ctx": ctx, "ngl": 0}

        def fake_write_pi(port, models, default, api_key="lodger"):
            captured.append((port, models, default))
            return True

        with mock.patch.object(serve.config, "PATH", missing_cfg), \
                mock.patch.object(serve.config, "extra", side_effect=lambda k: k == "pi"), \
                mock.patch.object(serve.planner, "make", side_effect=fake_make), \
                mock.patch.object(serve, "write_pi_config", side_effect=fake_write_pi):
            # Case 1: reload mid-prepare skips stale write_pi_config
            t = threading.Thread(target=l.prepare, daemon=True)
            t.start()
            self.assertTrue(entered.wait(2))
            with open(self.cfg, "w") as f:
                f.write(
                    f'default = "a"\nfolders = []\n'
                    f'[models.a]\nfile = "{self.d}/a.gguf"\nctx = 4096\n'
                    f'[models.b]\nfile = "{self.d}/b.gguf"\nreasoning = "off"\n'
                )
            with mock.patch.object(l, "prepare"):
                l.reload("supersede")
            proceed.set()
            t.join(2)
            self.assertEqual(captured, [])

            # Case 2: clean prepare passes consistent snapshot even if reload runs right after
            l.prepare()
            with open(self.cfg, "w") as f:
                f.write(
                    f'default = "a"\nfolders = []\n'
                    f'[models.a]\nfile = "{self.d}/a.gguf"\nctx = 4096\n'
                    f'[models.b]\nfile = "{self.d}/b.gguf"\nmmproj = "{mm}"\nreasoning = "on"\n'
                )
            with mock.patch.object(l, "prepare"):
                l.reload("after-prepare")

        self.assertEqual(len(captured), 1)
        by_id = {m["id"]: m for m in captured[0][1]}
        self.assertEqual(by_id["b"]["context_window"], 8192)
        self.assertFalse(by_id["b"]["vision"])
        self.assertFalse(by_id["b"]["reasoning"])
        self.assertEqual(by_id["b"]["meta"], {"n_ctx": 8192})

    def test_models_endpoints_fallback_when_ensure_ctx_absent_or_returns_none(self):
        f = Front([])
        self.addCleanup(f.close)

        c = http.client.HTTPConnection("127.0.0.1", f.port, timeout=5)
        self.addCleanup(c.close)
        c.request("GET", "/v1/models")
        r1 = c.getresponse()
        d1 = json.loads(r1.read())
        self.assertEqual(r1.status, 200)
        self.assertEqual([m["id"] for m in d1["data"]], ["m"])

        c.request("GET", "/v1/models/M")
        r2 = c.getresponse()
        self.assertEqual(r2.status, 200)
        self.assertEqual(json.loads(r2.read())["context_window"], 4096)

        c.request("GET", "/v1/models/missing")
        r3 = c.getresponse()
        r3.read()
        self.assertEqual(r3.status, 404)

        f.ensure_ctx = lambda name=None: None
        c.request("GET", "/models")
        r4 = c.getresponse()
        self.assertEqual(r4.status, 200)
        self.assertEqual(json.loads(r4.read())["data"][0]["id"], "m")
        c.request("GET", "/models/m")
        r5 = c.getresponse()
        self.assertEqual(r5.status, 200)
        self.assertEqual(json.loads(r5.read())["id"], "m")


class SlowCpuFallbackTest(MonitorCase):
    @staticmethod
    def _ready_eng(entry, where):
        eng = FakeEng(entry, where=where)
        eng.started = time.monotonic()
        eng.wait_ready = lambda abort=None: True
        return eng

    def test_step_aside_skips_slow_cpu_fallback_and_grows_back_when_quiet(self):
        l = self.l
        l.a.allow_gpu = True
        e = FakeEng(l.models["a"], where="card")
        l.install(e)
        e.wd.reason = "game is keeping the graphics card busy (80%)"
        e._alive = False

        slow_cpu = {"refuse": None, "ngl": 0, "ctx": 4096, "slow": True}
        gpu_plan = {"refuse": None, "ngl": 42, "ctx": 4096, "slow": False}
        made = []

        def fake_make_engine(p, snap, out, card):
            made.append(p)
            return self._ready_eng(l.models["a"], "card" if p["ngl"] else "processor")

        with mock.patch.object(l, "make_plan", side_effect=lambda on_card, card=None: gpu_plan if on_card else slow_cpu), \
                mock.patch.object(l, "_make_engine", side_effect=fake_make_engine), \
                mock.patch.object(serve, "gpu_blockers", return_value=None), \
                mock.patch.object(l, "unplugged", return_value=None), \
                mock.patch.object(l, "others_coming", return_value=None):
            l.tick(QUIET)
            self.assertIsNone(l.engine)
            self.assertTrue(l.waiting_for_card)
            self.assertEqual(l.failures, 0)
            self.assertEqual(made, [])
            st = l.status()
            self.assertEqual(st["where"], "waiting")
            self.assertIsNone(st["retry_in_s"])
            self.assertIn("don't fit in RAM", st["why"])
            # Waiters fail fast instead of hanging for MOVE_WAIT
            t0 = time.monotonic()
            self.assertIsNone(l.wait_engine(l.models["a"], limit=5))
            self.assertLess(time.monotonic() - t0, 1.0)

            # While still in cooldown, stays waiting without retrying CPU
            l.tick(QUIET)
            self.assertIsNone(l.engine)
            self.assertTrue(l.waiting_for_card)
            self.assertEqual(made, [])

            # Once the card has been quiet long enough, loads straight back onto the GPU
            l.quiet_since = l.last_aside = 0
            l.tick(QUIET)
            self.assertIsNotNone(l.engine)
            self.assertEqual(l.engine.where, "card")
            self.assertFalse(l.waiting_for_card)
            self.assertEqual(len(made), 1)
            self.assertEqual(made[0]["ngl"], 42)

    def test_slow_cpu_plan_still_runs_when_gpu_is_not_allowed(self):
        l = self.l
        l.a.allow_gpu = False
        slow_cpu = {"refuse": None, "ngl": 0, "ctx": 4096, "slow": True}
        with mock.patch.object(l, "make_plan", return_value=slow_cpu), \
                mock.patch.object(l, "_make_engine", return_value=self._ready_eng(l.models["a"], "processor")):
            self.assertTrue(l.bring_up(want_card=False))
        self.assertIsNotNone(l.engine)
        self.assertEqual(l.engine.where, "processor")
        self.assertFalse(l.waiting_for_card)

    def test_wake_up_while_card_busy_skips_slow_cpu_without_fail_cooldown(self):
        l = self.l
        l.a.allow_gpu = True
        l.asleep = True
        slow_cpu = {"refuse": None, "ngl": 0, "ctx": 4096, "slow": True}
        with mock.patch.object(serve, "gpu_blockers", return_value="game is keeping the graphics card busy (90%)"), \
                mock.patch.object(l, "make_plan", return_value=slow_cpu), \
                mock.patch.object(l, "_make_engine", side_effect=AssertionError("must not start slow CPU")):
            l.wake_up()
        self.assertIsNone(l.engine)
        self.assertTrue(l.waiting_for_card)
        self.assertFalse(l.asleep)
        self.assertIsNone(l.cooling(l.models["a"]))

    def test_waiting_for_card_sleeps_when_idle_and_allows_model_switch(self):
        l = self.l
        l.a.allow_gpu = True
        l.a.idle = 5
        l.waiting_for_card = True
        l.last_used = time.monotonic() - 600
        l.tick(QUIET)
        self.assertTrue(l.asleep)
        self.assertFalse(l.waiting_for_card)

        # Switching to another model while waiting for the card is allowed immediately
        l.asleep = False
        l.waiting_for_card = True
        l.switch_to = l.models["b"]
        l.switch_ticket = 1
        with l.cv:
            self.assertTrue(l.may_switch())


class ControlPlaneAliasesAndProtocolTest(FrontCase):
    def test_aliases_load_reload_find_and_http_resolution(self):
        with tempfile.TemporaryDirectory() as d:
            g1 = os.path.join(d, "qwen.gguf")
            open(g1, "wb").close()
            mcfg = os.path.join(d, "models.toml")
            with open(mcfg, "w") as f:
                f.write(f'folders = []\n[models.qwen]\nfile = "{g1}"\nctx = 8192\n[aliases]\n"gpt-4*" = "qwen"\n')
            from lodger import catalog
            with mock.patch.object(catalog, "CONFIG", mcfg), \
                    mock.patch.object(catalog, "header", return_value={"general.architecture": "llama"}):
                models, default = catalog.load(None, mcfg)
                a = SimpleNamespace(allow_gpu=False, idle=0, pause=[], threads=4, leave_gpu=0,
                                    min_ctx=4096, port=9999, api_key=None, api_key_file=None,
                                    files=[], default=None)
                with mock.patch.object(serve, "RUNS", d):
                    l = serve.Lodger(a, models, default or "qwen")
                self.addCleanup(l.close)
                self.assertIs(l.find("gpt-4o"), l.models["qwen"])
                self.assertIsNone(l.find("unknown"))

                # Reload updates aliases
                with open(mcfg, "w") as f:
                    f.write(f'folders = []\n[models.qwen]\nfile = "{g1}"\nctx = 8192\n[aliases]\n"claude-*" = "qwen"\n')
                with mock.patch.object(serve.config, "PATH", os.path.join(d, "no-cfg.toml")), \
                        mock.patch.object(l, "prepare"):
                    self.assertTrue(l.reload("aliases"))
                self.assertIs(l.find("claude-sonnet"), l.models["qwen"])
                self.assertIsNone(l.find("gpt-4o"))

                # HTTP GET /v1/models/<alias> resolves cleanly
                httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(l))
                httpd.daemon_threads = True
                threading.Thread(target=httpd.serve_forever, daemon=True).start()
                self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
                c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
                self.addCleanup(c.close)
                c.request("GET", "/v1/models/claude-sonnet")
                r = c.getresponse()
                obj = json.loads(r.read())
                self.assertEqual(r.status, 200)
                self.assertEqual(obj["id"], "qwen")

    def test_events_sse_replay_live_stream_and_control_endpoints(self):
        l = lodger(allow_gpu=True)
        self.addCleanup(l.close)
        l.nb = SimpleNamespace(snapshot=lambda: [{"app": "firefox", "vram_mib": 400, "gtt_mib": 0, "busy_pct": 0, "pids": [10]}])
        e = FakeEng(l.models["a"], where="card")
        l.install(e)
        l.emit("test_kind", "first event", detail=1)
        first_id = l._event_seq

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(l))
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (setattr(l, "closing", True), l.close(), httpd.shutdown(), httpd.server_close()))
        port = httpd.server_address[1]

        # Enriched /lodger/status
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        self.addCleanup(c.close)
        c.request("GET", "/lodger/status")
        st = json.loads(c.getresponse().read())
        self.assertEqual(st["residency"]["gear"], "full_gpu")
        self.assertEqual(st["neighbors"][0]["app"], "firefox")
        self.assertIn("telemetry", st)
        self.assertIn("hardware", st)
        self.assertTrue(any(ev.get("kind") == "test_kind" for ev in st["event_log"]))
        self.assertIsInstance(st["events"][0], list)

        # POST /lodger/yield (bad -> 400, timed -> 200, 0 -> resume)
        c.request("POST", "/lodger/yield", json.dumps({"seconds": -5}), {"Content-Type": "application/json"})
        r_bad = c.getresponse()
        r_bad.read()
        self.assertEqual(r_bad.status, 400)

        c.request("POST", "/lodger/yield", json.dumps({"seconds": 300}), {"Content-Type": "application/json"})
        r_y = c.getresponse()
        y_obj = json.loads(r_y.read())
        self.assertEqual(r_y.status, 200)
        self.assertTrue(y_obj["yielding"])
        self.assertTrue(y_obj["moving"])
        self.assertTrue(l.yielded())

        c.request("POST", "/lodger/yield", json.dumps({"seconds": 0}), {"Content-Type": "application/json"})
        y_res = json.loads(c.getresponse().read())
        self.assertFalse(y_res["yielding"])
        self.assertFalse(l.yielded())

        # POST /lodger/grow resets quiet backoff to QUIET_SECONDS and sets grow_wanted
        l.quiet_needed = 1800
        l.install(FakeEng(l.models["a"], where="processor"))
        c.request("POST", "/lodger/grow", "{}", {"Content-Type": "application/json"})
        g_obj = json.loads(c.getresponse().read())
        self.assertTrue(g_obj["growing"])
        self.assertEqual(l.quiet_needed, serve.QUIET_SECONDS)
        self.assertTrue(l.grow_wanted)

        # POST /lodger/load (400, 404, 200 switch)
        c.request("POST", "/lodger/load", json.dumps({"model": ""}), {"Content-Type": "application/json"})
        r_l400 = c.getresponse()
        r_l400.read()
        self.assertEqual(r_l400.status, 400)

        c.request("POST", "/lodger/load", json.dumps({"model": "missing"}), {"Content-Type": "application/json"})
        r_l404 = c.getresponse()
        r_l404.read()
        self.assertEqual(r_l404.status, 404)

        c.request("POST", "/lodger/load", json.dumps({"model": "b"}), {"Content-Type": "application/json"})
        r_l = c.getresponse()
        l_obj = json.loads(r_l.read())
        self.assertEqual(r_l.status, 200)
        self.assertTrue(l_obj["loading"])
        self.assertEqual(l_obj["model"], "b")
        self.assertIs(l.switch_to, l.models["b"])

        # GET /lodger/events with Last-Event-ID replays missed events and streams live events
        csse = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        self.addCleanup(csse.close)
        csse.request("GET", "/lodger/events", headers={"Last-Event-ID": str(first_id - 1)})
        rsse = csse.getresponse()
        self.assertEqual(rsse.status, 200)
        self.assertEqual(rsse.getheader("Content-Type"), "text/event-stream")
        lines = []
        threading.Timer(0.15, lambda: l.emit("live_ev", "arrived live")).start()
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            ln = rsse.readline().decode(errors="replace")
            if not ln:
                break
            lines.append(ln)
            if '"live_ev"' in ln:
                break
        joined = "".join(lines)
        self.assertIn("event: test_kind", joined)
        self.assertIn('"first event"', joined)
        self.assertIn("event: live_ev", joined)
        self.assertIn('"arrived live"', joined)
        csse.close()

    def test_protocol_wiring_headers_anthropic_effort_ollama_keepalive_and_gemini_count_tokens(self):
        # 1) Anthropic /v1/messages output_config.effort clamping
        entry = SimpleNamespace(name="qwen4", reasoning=True, reasoning_efforts=("low", "high"))
        msg_body = {"model": "qwen4", "output_config": {"effort": "medium"}, "messages": []}
        fixed = serve._normalize_reasoning_effort(msg_body, entry, "/v1/messages")
        self.assertEqual(fixed["output_config"]["effort"], "high")
        self.assertEqual(msg_body["output_config"]["effort"], "medium")

        # 2) X-Lodger-* headers on fresh and continued non-streaming reply
        c1 = {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m",
              "choices": [{"index": 0, "delta": {"content": "hel"}, "finish_reason": None}]}
        c2 = {"id": "c2", "object": "chat.completion.chunk", "created": 1, "model": "m",
              "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": "stop"}]}
        e1 = Engine(events=[c1], cut=True, where="card")
        e2 = Engine(events=[c2], where="processor")
        self.addCleanup(e1.close)
        self.addCleanup(e2.close)
        st, hdrs, raw = self.front(e1, e2).post("/v1/chat/completions", dict(ASK, stream=False))
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("X-Lodger-Where"), "processor")
        self.assertEqual(hdrs.get("X-Lodger-Model"), "m")
        self.assertEqual(hdrs.get("X-Lodger-Continued"), "true")
        self.assertEqual(json.loads(raw)["choices"][0]["message"]["content"], "hello")

        # 3) Ollama keep_alive: 0 calls lodger.unload() and mark_loaded() is called on load
        e_ol = Engine(events=[c2], where="card")
        self.addCleanup(e_ol.close)
        fo = self.front(e_ol, ollama_api=True)
        unloads = []
        second_unload = threading.Event()

        def fake_unload():
            unloads.append(1)
            if len(unloads) >= 2:
                second_unload.set()
            return {"unloaded": True, "unloading": False, "where": "asleep"}

        fo.unload = fake_unload
        st_u, _, raw_u = fo.post("/api/generate", {"model": "m", "keep_alive": 0})
        self.assertEqual(st_u, 200)
        self.assertEqual(unloads, [1])
        self.assertTrue(json.loads(raw_u)["done"])

        st_g, _, _ = fo.post("/api/generate", {"model": "m", "prompt": "hi", "stream": False, "keep_alive": "0s"})
        self.assertEqual(st_g, 200)
        self.assertTrue(second_unload.wait(2.0))
        self.assertEqual(unloads, [1, 1])

        # 4) Gemini countTokens uses /apply-template + /tokenize when count_tokens_messages is present
        e_gem = Engine(paths={
            "/apply-template": {"prompt": "<user>hello</user>"},
            "/tokenize": {"tokens": [1, 2, 3, 4, 5]},
        }, where="card")
        self.addCleanup(e_gem.close)
        st_ct, hdrs_ct, raw_ct = self.front(e_gem).post(
            "/v1beta/models/m:countTokens",
            {"contents": [{"role": "user", "parts": [{"text": "hello"}]}]},
        )
        self.assertEqual(st_ct, 200)
        self.assertEqual(json.loads(raw_ct), {"totalTokens": 5})
        self.assertEqual([p for p, _ in e_gem.calls], ["/apply-template", "/tokenize"])
        self.assertEqual(hdrs_ct.get("X-Lodger-Where"), "card")

        # 5) Gemini countTokens falls back to /tokenize on the SAME engine when /apply-template lacks "prompt"
        e_fallback = Engine(whole={"tokens": [1, 2, 3]}, where="processor")
        self.addCleanup(e_fallback.close)
        f_fb = self.front(e_fallback)
        st_fb, hdrs_fb, raw_fb = f_fb.post(
            "/v1beta/models/m:countTokens",
            {"contents": [{"role": "user", "parts": [{"text": "hello"}]}]},
        )
        self.assertEqual(st_fb, 200)
        self.assertEqual(json.loads(raw_fb), {"totalTokens": 3})
        self.assertEqual([p for p, _ in e_fallback.calls], ["/apply-template", "/tokenize"])
        self.assertEqual(hdrs_fb.get("X-Lodger-Where"), "processor")

    def test_anthropic_and_gemini_sse_keepalive_pings_and_transient_disconnect_watcher(self):
        class SlowAnthropicAndGeminiEngine:
            def __init__(self, payload):
                self.where, self.stopping, self.wd = "processor", False, SimpleNamespace(reason=None)
                self.payload = payload
                eng = self

                class H(BaseHTTPRequestHandler):
                    protocol_version = "HTTP/1.1"

                    def log_message(self, *args):
                        pass

                    def do_POST(self):
                        self.rfile.read(int(self.headers["Content-Length"]))
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        time.sleep(0.32)
                        self.wfile.write(eng.payload)
                        self.wfile.flush()

                self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
                self.httpd.daemon_threads = True
                self.port = self.httpd.server_address[1]
                threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

            def auth(self):
                return {}

            def alive(self):
                return True

            def close(self):
                self.httpd.shutdown()
                self.httpd.server_close()

        # Anthropic spec keepalive: event: ping\ndata: {"type":"ping"}\n\n
        anth_payload = (
            b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message",'
            b'"role":"assistant","content":[],"model":"m","usage":{"input_tokens":1,"output_tokens":0}}}\n\n'
            b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
            b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}\n\n'
            b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
            b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":1}}\n\n'
            b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
        )
        ea = SlowAnthropicAndGeminiEngine(anth_payload)
        self.addCleanup(ea.close)
        with mock.patch.object(serve, "PING", 0.1):
            st, _, raw = self.front(ea).post("/v1/messages", {"model": "m", "max_tokens": 16,
                                                              "messages": [{"role": "user", "content": "hi"}],
                                                              "stream": True})
        self.assertEqual(st, 200)
        self.assertIn(b'event: ping\ndata: {"type":"ping"}\n\n', raw)

        # Gemini ?alt=sse now receives :\n\n keepalive pings
        gem_payload = (
            b'data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m",'
            b'"choices":[{"index":0,"delta":{"content":"gem"},"finish_reason":"stop"}]}\n\n'
            b'data: [DONE]\n\n'
        )
        eg = SlowAnthropicAndGeminiEngine(gem_payload)
        self.addCleanup(eg.close)
        with mock.patch.object(serve, "PING", 0.1):
            st2, _, raw2 = self.front(eg).post(
                "/v1beta/models/m:streamGenerateContent?alt=sse",
                {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
            )
        self.assertEqual(st2, 200)
        self.assertIn(b":\n\n", raw2)
        self.assertIn(b'"gem"', raw2)

        # Pipelined unread client bytes (conn readable, app_gone == False) must stop watching conn in select()
        # instead of spinning/skipping e.alive()/pings, while still checking disconnect via check_gone().
        Hcls = serve.make_handler(Front([]))
        h = object.__new__(Hcls)
        h.client_gone = False
        h.close_connection = False
        h.nd = None
        h.api = "openai"
        fake_sock = mock.Mock()
        fake_sock.fileno.return_value = 10
        fake_conn = mock.Mock()
        fake_conn.fileno.return_value = 11
        h.connection = fake_conn
        fake_r = mock.Mock()
        fake_r.fp = mock.Mock(spec=[])
        fake_c = mock.Mock(sock=fake_sock)
        fake_e = SimpleNamespace(alive=lambda: True)
        sel_calls = []
        app_gone_seq = iter([False, False, True])

        def fake_select(watch, w, x, timeout):
            sel_calls.append(list(watch))
            return ([fake_conn] if fake_conn in watch else []), [], []

        h.app_gone = lambda: next(app_gone_seq)
        with mock.patch.object(serve.select, "select", side_effect=fake_select):
            readline = h._make_readline(fake_c, fake_r, fake_e, stream_pings=False)
            with self.assertRaises(OSError):
                readline()
        # First select watched fake_conn; once unread bytes appeared, second select dropped fake_conn and still caught disconnect.
        self.assertEqual(len(sel_calls), 2)
        self.assertIn(fake_conn, sel_calls[0])
        self.assertNotIn(fake_conn, sel_calls[1])

    def test_events_sse_last_event_id_greater_than_seq_replays_after_restart(self):
        l = lodger(allow_gpu=True)
        self.addCleanup(l.close)
        l.emit("boot_ev", "fresh boot event")
        cur_seq = l._event_seq
        self.assertGreaterEqual(cur_seq, 1)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(l))
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (setattr(l, "closing", True), l.close(), httpd.shutdown(), httpd.server_close()))
        port = httpd.server_address[1]

        # Reconnect with Last-Event-ID far ahead of cur_seq (simulates server restart)
        csse = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        self.addCleanup(csse.close)
        csse.request("GET", "/lodger/events", headers={"Last-Event-ID": str(cur_seq + 500)})
        rsse = csse.getresponse()
        self.assertEqual(rsse.status, 200)

        threading.Timer(0.15, lambda: l.emit("after_restart", "next live event")).start()
        lines = []
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            ln = rsse.readline().decode(errors="replace")
            if not ln:
                break
            lines.append(ln)
            if '"after_restart"' in ln:
                break
        joined = "".join(lines)
        self.assertIn("event: boot_ev", joined)
        self.assertIn('"fresh boot event"', joined)
        self.assertIn("event: after_restart", joined)
        self.assertIn('"next live event"', joined)
        csse.close()

    def test_upstream_and_readline_convert_select_valueerror_and_handle_cross_thread_abort(self):
        Hcls = serve.make_handler(Front([]))
        h = object.__new__(Hcls)
        h.client_gone = False
        h.close_connection = False
        h.nd = None
        h.api = "openai"
        h.connection = None

        # 1) _make_readline converts select ValueError into OSError("connection closed")
        fake_sock = mock.Mock()
        fake_r = mock.Mock()
        fake_r.fp = mock.Mock(spec=[])
        fake_c = mock.Mock(sock=fake_sock)
        fake_e = SimpleNamespace(alive=lambda: True)
        with mock.patch.object(serve.select, "select", side_effect=ValueError("negative fd")):
            readline = h._make_readline(fake_c, fake_r, fake_e, stream_pings=False)
            with self.assertRaises(OSError) as cm:
                readline()
        self.assertIn("connection closed", str(cm.exception))

        # 2) upstream converts select ValueError into OSError("connection closed") and honors _aborted
        aborted_e = SimpleNamespace(port=1, auth=lambda: {}, alive=lambda: True, _aborted=True)
        with self.assertRaises(OSError) as cm2:
            h.upstream(aborted_e, {}, "/v1/chat/completions")
        self.assertIn("stopping", str(cm2.exception))

        # 3) Live blocked upstream connection wakes cleanly on Engine.abort_active_conns() with OSError/HTTPException
        req_seen = threading.Event()
        release_srv = threading.Event()

        class SlowH(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                req_seen.set()
                release_srv.wait(5.0)

        up_srv = ThreadingHTTPServer(("127.0.0.1", 0), SlowH)
        up_srv.daemon_threads = True
        threading.Thread(target=up_srv.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (release_srv.set(), up_srv.shutdown(), up_srv.server_close()))

        real_e = object.__new__(serve.Engine)
        real_e.port = up_srv.server_address[1]
        real_e._conn_lock = threading.Lock()
        real_e._conns = set()
        real_e._aborted = False
        real_e.auth = lambda: {}
        real_e.alive = lambda: True

        exc_box = []

        def worker():
            try:
                h.upstream(real_e, {"hello": "world"}, "/v1/chat/completions")
            except BaseException as ex:
                exc_box.append(ex)

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        self.assertTrue(req_seen.wait(2.0))
        real_e.abort_active_conns()
        t.join(3.0)
        self.assertFalse(t.is_alive())
        self.assertEqual(len(exc_box), 1)
        self.assertIsInstance(exc_box[0], (OSError, http.client.HTTPException))


class TrackDHttpAndProtocolTest(FrontCase):
    def test_pipelined_client_bytes_do_not_hang_upstream_or_suppress_pings(self):
        Hcls = serve.make_handler(Front([]))
        h = object.__new__(Hcls)
        h.client_gone = False
        h.close_connection = False
        h.nd = None
        h.api = "openai"
        h._req_vision = False
        fake_sock = mock.Mock()
        fake_sock.fileno.return_value = 10
        fake_conn = mock.Mock()
        fake_conn.fileno.return_value = 11
        h.connection = fake_conn
        h.app_gone = lambda: False  # unread pipelined bytes on conn

        # 1) upstream(): stops watching conn after unread bytes, detects dead engine, and runs pings
        sel_watches = []
        pings = []
        alive_state = [True]

        class FakeConn:
            def __init__(self, host, port, timeout=None):
                self.sock = fake_sock

            def request(self, *a, **kw):
                pass

            def close(self):
                pass

        def fake_select(watch, w, x, timeout):
            sel_watches.append(list(watch))
            if len(sel_watches) == 1:
                return [fake_conn], [], []  # pipelined bytes on conn!
            if len(sel_watches) >= 3:
                alive_state[0] = False
            return [], [], []

        fake_e = SimpleNamespace(port=1, auth=lambda: {}, alive=lambda: alive_state[0], vision_used=False)
        with mock.patch("http.client.HTTPConnection", FakeConn), \
                mock.patch.object(serve.select, "select", side_effect=fake_select), \
                mock.patch.object(serve, "PING", 0.0):
            with self.assertRaises(OSError) as cm:
                h.upstream(fake_e, {"messages": []}, "/v1/chat/completions", ping=lambda: pings.append(1))
        self.assertIn("engine went away", str(cm.exception))
        self.assertIn(fake_conn, sel_watches[0])
        self.assertNotIn(fake_conn, sel_watches[1])
        self.assertGreaterEqual(len(pings), 1)

        # 2) _make_readline(): stops watching conn after unread bytes and still triggers SILENCE timeout
        h2 = object.__new__(Hcls)
        h2.client_gone = False
        h2.close_connection = False
        h2.nd = None
        h2.api = "openai"
        h2.started = True
        h2.connection = fake_conn
        h2.app_gone = lambda: False
        fake_r = mock.Mock()
        fake_r.fp = mock.Mock(spec=[])
        fake_c = mock.Mock(sock=fake_sock)
        t_val = [100.0]

        def fake_mono():
            t_val[0] += 1.0
            return t_val[0]

        sel_watches2 = []

        def fake_select2(watch, w, x, timeout):
            sel_watches2.append(list(watch))
            return ([fake_conn] if fake_conn in watch else []), [], []

        with mock.patch.object(serve.select, "select", side_effect=fake_select2), \
                mock.patch.object(serve.time, "monotonic", side_effect=fake_mono), \
                mock.patch.object(serve, "SILENCE", 1.5):
            rl = h2._make_readline(fake_c, fake_r, SimpleNamespace(alive=lambda: True), stream_pings=False)
            with self.assertRaises(TimeoutError):
                rl()
        self.assertIn(fake_conn, sel_watches2[0])

    def test_post_lodger_move_aborts_inflight_gpu_launch_and_grow(self):
        l = lodger(allow_gpu=True)
        self.addCleanup(l.close)
        l.note = lambda *_: None
        l.launching = l.models["a"]
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(l))
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=5)
        self.addCleanup(c.close)
        c.request("POST", "/lodger/move", "{}", {"Content-Type": "application/json"})
        r = c.getresponse()
        obj = json.loads(r.read())
        self.assertEqual(r.status, 200)
        self.assertTrue(obj["moving"])
        self.assertTrue(l.force_off_card)

        # Also when _grow_in_progress is True while on CPU
        l.launching = None
        l.force_off_card = False
        l._grow_in_progress = True
        c.request("POST", "/lodger/move", "{}", {"Content-Type": "application/json"})
        r2 = c.getresponse()
        obj2 = json.loads(r2.read())
        self.assertEqual(r2.status, 200)
        self.assertTrue(obj2["moving"])
        self.assertTrue(l.force_off_card)

    def test_x_lodger_continued_and_continuations_accurate_across_relay_converse_and_errors(self):
        # 1) relay() pre-first-byte retry does NOT set X-Lodger-Continued: true or increment continuations
        stopping_eng = Engine(whole={"error": {"message": "shutting down"}}, status=503)
        stopping_eng.stopping = True
        good_eng = Engine(events=[{"content": "ok", "stop": True}], done=False, where="processor")
        self.addCleanup(stopping_eng.close)
        self.addCleanup(good_eng.close)
        f1 = self.front(stopping_eng, good_eng)
        f1.continuations = 0
        with mock.patch.object(serve.time, "sleep"):
            st, hdrs, _ = f1.post("/completion", {"prompt": "hi", "stream": True})
        self.assertEqual(st, 200)
        self.assertEqual(f1.continuations, 0)
        self.assertEqual(hdrs.get("X-Lodger-Continued"), "false")

        # 2) converse() pre-token retry does NOT increment continuations or set X-Lodger-Continued: true
        dead_pre = Engine(whole={"error": {"message": "server is shutting down"}}, status=503, where="card")
        dead_pre.stopping = True
        ok_chunk = {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                    "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}]}
        good2 = Engine(events=[ok_chunk], where="processor")
        self.addCleanup(dead_pre.close)
        self.addCleanup(good2.close)
        f2 = self.front(dead_pre, good2)
        f2.continuations = 0
        st2, hdrs2, raw2 = f2.post("/v1/chat/completions", dict(ASK, stream=False))
        self.assertEqual(st2, 200)
        self.assertEqual(f2.continuations, 0)
        self.assertEqual(hdrs2.get("X-Lodger-Continued"), "false")
        self.assertEqual(json.loads(raw2)["choices"][0]["message"]["content"], "hi")

        # 3) converse() after ans.reset() (non-streaming structured answer cut mid-JSON) does NOT increment continuations
        part_json = {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                     "choices": [{"index": 0, "delta": {"content": '{"a":'}, "finish_reason": None}]}
        full_json = {"id": "c2", "object": "chat.completion.chunk", "created": 1, "model": "m",
                     "choices": [{"index": 0, "delta": {"content": '{"a":1}'}, "finish_reason": "stop"}]}
        e_cut = Engine(events=[part_json], cut=True, where="card")
        e_ok = Engine(events=[full_json], where="processor")
        self.addCleanup(e_cut.close)
        self.addCleanup(e_ok.close)
        f3 = self.front(e_cut, e_ok)
        f3.continuations = 0
        st3, hdrs3, raw3 = f3.post("/v1/chat/completions", {
            **ASK, "stream": False, "response_format": {"type": "json_object"},
        })
        self.assertEqual(st3, 200)
        self.assertEqual(f3.continuations, 0)
        self.assertEqual(hdrs3.get("X-Lodger-Continued"), "false")
        # Engine 2 received clean attempt-0 messages (no assistant prefill appended after reset!)
        self.assertEqual(len(e_ok.calls[0][1]["messages"]), len(ASK["messages"]))
        self.assertEqual(json.loads(raw3)["choices"][0]["message"]["content"], '{"a":1}')

        # 4) Error responses in fail() / plain_fail() omit X-Lodger-Continued
        err_eng = Engine(whole={"error": {"message": "bad req"}}, status=400, where="card")
        self.addCleanup(err_eng.close)
        f4 = self.front(err_eng)
        st4, hdrs4, _ = f4.post("/v1/chat/completions", dict(ASK, stream=False))
        self.assertEqual(st4, 400)
        self.assertNotIn("X-Lodger-Continued", hdrs4)

    def test_gemini_count_tokens_non_dict_json_returns_502(self):
        e_bad = Engine(paths={"/apply-template": {"prompt": "hi"}, "/tokenize": [1, 2, 3]}, where="card")
        self.addCleanup(e_bad.close)
        st, _, _ = self.front(e_bad).post(
            "/v1beta/models/m:countTokens",
            {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
        )
        self.assertEqual(st, 502)

    def test_chunked_body_strict_validation(self):
        f = self.front()
        # Valid multi-chunk + valid trailer passes chunk parsing and reaches handler validation
        p1, p2 = b'{"model', b'": ["bad"]}'
        req_ok = (
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n"
            + f"{len(p1):x}\r\n".encode() + p1 + b"\r\n"
            + f"{len(p2):x};ext=1\r\n".encode() + p2 + b"\r\n"
            + b"0\r\nX-Trailer: ok\r\n\r\n"
        )
        out_ok = f.raw(req_ok, until=b"must be a string")
        self.assertIn(b" 400 ", out_ok.split(b"\r\n")[0])
        self.assertIn(b"'model' must be a string", out_ok)

        # Malformed chunk framing cases must all be rejected with 400 "chunked body is broken"
        bad_bodies = [
            b"0x5\r\nhello\r\n0\r\n\r\n",                         # non-hex prefix
            b"+5\r\nhello\r\n0\r\n\r\n",                          # leading +
            b"5\r\nhelloXX0\r\n\r\n",                             # bad CRLF terminator
            b"5\r\nhel",                                          # truncated chunk data
            b"0\r\n",                                             # premature EOF in trailers (no empty line)
            b"0\r\n" + b"X-T: v\r\n" * 66 + b"\r\n",              # too many trailer lines (>64)
        ]
        for body in bad_bodies:
            with socket.create_connection(("127.0.0.1", f.port), timeout=5) as sock:
                sock.sendall(
                    b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\n" + body
                )
                sock.shutdown(socket.SHUT_WR)
                resp = b""
                while True:
                    part = sock.recv(4096)
                    if not part:
                        break
                    resp += part
            self.assertIn(b" 400 ", resp.split(b"\r\n")[0], f"failed for body={body!r}")
            self.assertIn(b"chunked body is broken", resp)

    def test_ollama_show_ensure_ctx_and_keep_alive_zero_variants_and_guards(self):
        # 1) _is_zero_keep_alive covers numeric & unit variants
        for z in (0, -0, 0.0, -0.0, "0", "-0", "0.0", "-0.0", "0s", "0.0s", "0ms", "0us", "0µs", "0μs", "0ns", "0m", "0h"):
            self.assertTrue(serve._is_zero_keep_alive(z), f"expected zero for {z!r}")
        for nz in (None, False, True, 1, -1, 0.5, "1s", "0.5s", "5m", "abc", ""):
            self.assertFalse(serve._is_zero_keep_alive(nz), f"expected non-zero for {nz!r}")

        # 2) /api/show calls ensure_ctx(entry.name); keep_alive: 0 only unloads loaded model on success
        l = lodger(allow_gpu=False)
        self.addCleanup(l.close)
        l.note = lambda *_: None
        e_a = FakeEng(l.models["a"], where="processor")
        l.install(e_a)
        ensure_calls = []
        unload_calls = []

        def spy_ensure(name=None):
            ensure_calls.append(name)
            return []

        def spy_unload():
            unload_calls.append(1)
            return {"unloaded": True, "unloading": False, "where": "asleep"}

        l.ensure_ctx = spy_ensure
        l.unload = spy_unload

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), serve.make_handler(l, ollama_api=True))
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (httpd.shutdown(), httpd.server_close()))
        port = httpd.server_address[1]

        def post_ol(path, payload):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            c.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
            r = c.getresponse()
            out = r.status, r.read()
            c.close()
            return out

        st_show, _ = post_ol("/api/show", {"model": "a"})
        self.assertEqual(st_show, 200)
        self.assertEqual(ensure_calls, ["a"])

        # keep_alive: 0 for model "b" while model "a" is loaded MUST NOT unload "a"
        st_b, _ = post_ol("/api/generate", {"model": "b", "keep_alive": "0.0s"})
        self.assertEqual(st_b, 200)
        self.assertEqual(unload_calls, [])

        # keep_alive: 0 for currently loaded model "a" DOES unload
        st_a, _ = post_ol("/api/generate", {"model": "a", "keep_alive": "0µs"})
        self.assertEqual(st_a, 200)
        self.assertEqual(unload_calls, [1])

        # Non-empty generation failure (400) with keep_alive: 0 MUST NOT unload
        err_eng = Engine(whole={"error": {"message": "bad"}}, status=400, where="processor")
        self.addCleanup(err_eng.close)
        fo = self.front(err_eng, ollama_api=True)
        err_unloads = []
        fo.unload = lambda: err_unloads.append(1)
        st_err, _, _ = fo.post("/api/generate", {"model": "m", "prompt": "hi", "stream": False, "keep_alive": 0})
        self.assertEqual(st_err, 400)
        self.assertEqual(err_unloads, [])

    def test_vision_used_tracked_across_apis(self):
        self.assertFalse(serve._request_has_vision({"messages": [{"role": "user", "content": "just text"}]}))
        self.assertTrue(serve._request_has_vision({
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}]
        }))
        self.assertTrue(serve._request_has_vision({"messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": "AA"}}]}]}))
        self.assertTrue(serve._request_has_vision({"input": [{"role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64,AA"}]}]}))
        self.assertTrue(serve._request_has_vision({"contents": [{"role": "user", "parts": [{"inlineData": {"mimeType": "image/png", "data": "AA"}}]}]}))
        self.assertTrue(serve._request_has_vision({"prompt": "describe", "images": ["AA=="]}))
        self.assertFalse(serve._request_has_vision({"prompt": "describe", "images": []}))

        # End-to-end: text request keeps vision_used False, multimodal request flips vision_used True on engine
        ok_chunk = {"id": "c1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                    "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]}
        e_text = Engine(events=[ok_chunk], where="card")
        e_text.vision_used = False
        self.addCleanup(e_text.close)
        self.front(e_text).post("/v1/chat/completions", dict(ASK, stream=False))
        self.assertFalse(e_text.vision_used)

        e_vis = Engine(events=[ok_chunk], where="card")
        e_vis.vision_used = False
        self.addCleanup(e_vis.close)
        self.front(e_vis).post("/v1/chat/completions", {
            "model": "m", "stream": False,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "what is this?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            ]}],
        })
        self.assertTrue(e_vis.vision_used)


if __name__ == "__main__":
    unittest.main()
