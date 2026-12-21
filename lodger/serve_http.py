"""HTTP server, security checks, and API handlers (OpenAI, Anthropic, Gemini, LM Studio, Ollama, /lodger/*)."""
import contextlib
import errno
import hmac
import http.client
import json
import math
import os
import re
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit


def _s():
    from . import serve
    return serve


_GEMINI_POST_RE = re.compile(r"^/v1(?:beta)?/models/([^/]+):([^/]+)$")
_ZERO_KA_RE = re.compile(r"^[+-]?(?:0+(?:\.0*)?|\.0+)(?:ns|us|µs|μs|ms|s|m|h)?$", re.IGNORECASE)
_VISION_TYPES = frozenset({"image_url", "image", "input_image"})
_VISION_KEYS = frozenset({
    "image_url", "image", "inlineData", "inline_data",
    "fileData", "file_data", "images", "image_data", "input_image",
})

CHAT_PATHS = ("/v1/chat/completions", "/chat/completions", "/api/v0/chat/completions")
MESSAGES_PATHS = ("/v1/messages",)            # Anthropic's API (Claude Code and other Anthropic clients)
RESPONSES_PATHS = ("/v1/responses", "/responses")   # OpenAI's Responses API (Codex and other newer OpenAI clients)
# llama-server's other answers, passed through as they are (a streamed one cut by a move ends with an error, a whole
# one is asked again of the next engine)
PASS_PATHS = ("/v1/completions", "/completions", "/completion", "/api/v0/completions",
              "/v1/embeddings", "/embeddings", "/embedding", "/api/v0/embeddings",
              "/infill", "/tokenize", "/detokenize", "/apply-template", "/v1/rerank", "/rerank", "/v1/reranking",
              "/reranking", "/v1/messages/count_tokens", "/v1/responses/input_tokens", "/responses/input_tokens",
              "/v1/chat/completions/input_tokens", "/chat/completions/input_tokens")
STREAM_PATHS = ("/v1/completions", "/completions", "/completion", "/api/v0/completions", "/infill")
_PASS_REWRITE = {"/api/v0/completions": "/v1/completions", "/api/v0/embeddings": "/v1/embeddings"}
ANTHROPIC_PATHS = ("/v1/messages", "/v1/messages/count_tokens")   # errors in Anthropic's shape
OLLAMA_PATHS = ("/api/chat", "/api/generate", "/api/embed", "/api/embeddings", "/api/show")

_ALLOW_HEADERS = (
    "Authorization, Content-Type, X-Api-Key, X-Goog-Api-Key, X-Goog-Api-Client, Anthropic-Version, Anthropic-Beta, "
    "OpenAI-Beta, X-Title, HTTP-Referer, "
    "X-Stainless-Lang, X-Stainless-Package-Version, X-Stainless-OS, X-Stainless-Arch, "
    "X-Stainless-Runtime, X-Stainless-Runtime-Version, X-Stainless-Async, "
    "X-Stainless-Retry-Count, X-Stainless-Read-Timeout, X-Stainless-Helper-Method"
)
_ALLOW_LOWER = {h.strip().lower() for h in _ALLOW_HEADERS.split(",")}
_CLIENT_GONE = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


def _is_zero_keep_alive(val):
    """True when an Ollama keep_alive value requests immediate unload (0, -0, 0.0, 0s, 0.0s, 0us, 0µs, etc.)."""
    if isinstance(val, bool) or val is None:
        return False
    if isinstance(val, (int, float)):
        return val == 0
    if isinstance(val, str):
        return bool(_ZERO_KA_RE.match(val.strip()))
    return False


def _request_has_vision(obj, _depth=0):
    """True if a request JSON payload carries image/multimodal content (tracks vision_used for calibration)."""
    if _depth > 12 or obj is None:
        return False
    if isinstance(obj, dict):
        t = obj.get("type")
        if isinstance(t, str) and t in _VISION_TYPES:
            return True
        for k in _VISION_KEYS:
            v = obj.get(k)
            if v:
                if k in ("images", "image_data"):
                    if isinstance(v, list) and len(v) > 0:
                        return True
                else:
                    return True
        for k in ("messages", "content", "input", "contents", "parts"):
            if k in obj and _request_has_vision(obj[k], _depth + 1):
                return True
        return False
    if isinstance(obj, list):
        return any(_request_has_vision(item, _depth + 1) for item in obj)
    return False


def _ans_has_progress(ans):
    """True when an Answer already received output or opened stream state that must be continued."""
    return bool(
        getattr(ans, "pieces", 0) > 0
        or getattr(ans, "content", "")
        or getattr(ans, "reasoning", "")
        or getattr(ans, "blocks", None)
        or getattr(ans, "out", None)
        or getattr(ans, "_sent_any", False)
        or getattr(ans, "first", None)
        or getattr(ans, "start", None) is not None
        or getattr(ans, "resp", None) is not None
    )


def _is_loaded_model(lodger, entry):
    """True if `entry` is the model currently loaded (or launching) in `lodger`."""
    cv = getattr(lodger, "cv", None)
    with (cv if cv is not None else contextlib.nullcontext()):
        e = getattr(lodger, "engine", None)
        if e is not None and getattr(e, "entry", None) is not None:
            return e.entry is entry or e.entry.name == entry.name
        launching = getattr(lodger, "launching", None)
        if launching is not None:
            return launching is entry or launching.name == entry.name
        if hasattr(lodger, "cur"):
            if getattr(lodger, "waiting_for_card", False):
                return lodger.cur is entry or lodger.cur.name == entry.name
            return False
        # Minimal test double without `.cur` or `e.entry`
        return True


def _entry_reasoning_efforts(e):
    """Supported thinking-effort levels from `e` or its GGUF header cache, or None."""
    s = _s()
    eff = getattr(e, "reasoning_efforts", None)
    if eff:
        return tuple(eff)
    path = getattr(e, "path", None)
    if isinstance(path, str) and os.path.isfile(path):
        try:
            return s.model.load(path).reasoning_efforts
        except (OSError, ValueError, SystemExit):
            return None
    return None


def _normalize_reasoning_effort(body, entry, path):
    """Clamp unsupported reasoning_effort values (e.g. 'medium' on Qwen4) so OpenAI/Responses/Anthropic clients don't 400."""
    s = _s()
    if path not in ("/v1/chat/completions", "/v1/responses", "/v1/messages") or not isinstance(body, dict):
        return body
    efforts = _entry_reasoning_efforts(entry)
    if not efforts:
        return body
    if path == "/v1/chat/completions" and isinstance(body.get("reasoning_effort"), str):
        clamped = s.model.clamp_reasoning_effort(body["reasoning_effort"], efforts)
        if clamped != body["reasoning_effort"]:
            return {**body, "reasoning_effort": clamped}
    elif path == "/v1/responses" and isinstance(body.get("reasoning"), dict) and isinstance(body["reasoning"].get("effort"), str):
        clamped = s.model.clamp_reasoning_effort(body["reasoning"]["effort"], efforts)
        if clamped != body["reasoning"]["effort"]:
            return {**body, "reasoning": {**body["reasoning"], "effort": clamped}}
    elif (path == "/v1/messages" and isinstance(body.get("output_config"), dict)
          and isinstance(body["output_config"].get("effort"), str)):
        clamped = s.model.clamp_reasoning_effort(body["output_config"]["effort"], efforts)
        if clamped != body["output_config"]["effort"]:
            return {**body, "output_config": {**body["output_config"], "effort": clamped}}
    return body


def mtime(path):
    try:
        return os.path.getmtime(path)
    except (OSError, TypeError):
        return 0


def model_info(e):
    """One model in GET /v1/models: OpenAI's fields, and Anthropic's (type, display_name, created_at) for its clients."""
    s = _s()
    settings = e.settings if isinstance(getattr(e, "settings", None), dict) else {}
    ts = mtime(getattr(e, "path", None))
    info = {"id": e.name, "object": "model", "created": int(ts), "owned_by": "lodger", "context_window": e.ctx,
            "reasoning": e.reasoning, "vision": bool(settings.get("mmproj")), "meta": {"n_ctx": e.ctx},
            "type": "model", "display_name": e.name,
            "created_at": s.ollama.now(ts)}
    if e.reasoning:
        efforts = _entry_reasoning_efforts(e)
        if efforts:
            info["reasoning_efforts"] = list(efforts)
    return info


def lmstudio_model_info(e, loaded=None):
    """One model in GET /api/v0/models or GET /api/v0/models/{id} (LM Studio's REST API)."""
    s = _s()
    _, _, h = s.ollama.file_info(e)
    det = s.ollama.details(e)
    settings = e.settings if isinstance(getattr(e, "settings", None), dict) else {}
    mtype = "embeddings" if (settings.get("embedding") or settings.get("embeddings")) else "vlm" if settings.get("mmproj") else "llm"
    is_loaded = bool(loaded and loaded[0].name == e.name)
    arch = h.get("general.architecture") or det.get("family") or "unknown"
    info = {
        "id": e.name,
        "object": "model",
        "type": mtype,
        "publisher": "lodger",
        "arch": arch,
        "compatibility_type": "gguf",
        "quantization": det.get("quantization_level") or "",
        "state": "loaded" if is_loaded else "not-loaded",
        "max_context_length": e.ctx,
    }
    if is_loaded and e.ctx:
        info["loaded_context_length"] = e.ctx
    return info


def local_host(value):
    """Is this Host header this PC (127.0.0.1, localhost or [::1], with or without a port)? A web page that
    points its own name at 127.0.0.1 (DNS rebinding) still sends its own name here."""
    s = _s()
    v = (value or "").strip().lower()
    if v.startswith("["):
        name, _, rest = v.partition("]")
        name += "]"
        if rest and not rest.startswith(":"):
            return False
        port = rest[1:] if rest else None
    else:
        name, colon, port = v.partition(":")
        port = port if colon else None
    return name in s.LOCAL_NAMES and (port is None or (port.isascii() and port.isdigit()))


def local_origin(value):
    """Is this Origin header a page served from this PC (http(s)://localhost etc.) or a desktop app's own
    page (app://, file://, tauri://, vscode-webview://, as Ollama allows; a browser never sends these)?
    "null" (a file opened in a browser, a sandboxed frame) is not."""
    s = _s()
    scheme, sep, rest = (value or "").strip().partition("://")
    scheme = scheme.lower()
    return bool(sep) and (scheme in s.APP_SCHEMES or scheme in ("http", "https") and s.local_host(rest))


def check(method, path, headers, key=None):
    """May this request reach lodger? None if so, else (HTTP status, why in plain words). `headers` is any
    mapping with .get(); `key` is the API key apps must send (None: no key needed)."""
    s = _s()
    host = headers.get("Host")
    if not s.local_host(host):
        return 403, (f"lodger only answers requests addressed to 127.0.0.1, localhost or [::1], not {host!r} "
                     "(a web page may be trying to reach it through its own name)")
    origin = headers.get("Origin")
    if origin is not None and not s.local_origin(origin):
        return 403, f"lodger doesn't answer web pages from other sites (this request came from {origin!r})"
    if method == "OPTIONS":                     # a browser asking first; it never sends the key with that
        return None
    if key and path.split("?")[0] not in ("/health", "/v1/health"):
        scheme, _, given = (headers.get("Authorization") or "").strip().partition(" ")
        if scheme.lower() != "bearer":
            given = headers.get("X-Api-Key") or headers.get("X-Goog-Api-Key") or ""
        if not given.strip():
            q = parse_qs(urlsplit(path).query)
            given = (q.get("key") or [""])[0]
        if not (given.strip() and hmac.compare_digest(given.strip().encode(), key.encode())):
            return 401, ("lodger wants its API key: send the header 'Authorization: Bearer KEY' "
                         "(or 'x-api-key' / 'x-goog-api-key') "
                         "(the key in lodger's --api-key-file or LODGER_API_KEY)")
    return None


def _gemini_post_parts(path):
    m = _GEMINI_POST_RE.match(path)
    return (unquote(m.group(1)), m.group(2)) if m else None


def _is_gemini_path(path):
    return path == "/v1beta/models" or path.startswith("/v1beta/models/") or _GEMINI_POST_RE.match(path) is not None


def _cors_allow_headers(req_headers):
    s = _s()
    extra = []
    for raw in (req_headers or "").split(","):
        h = raw.strip()
        lo = h.lower()
        if lo.startswith("x-stainless-") and re.fullmatch(r"[a-z0-9-]+", lo) and lo not in _ALLOW_LOWER:
            if lo not in {e.lower() for e in extra}:
                extra.append(h)
    return s._ALLOW_HEADERS + (", " + ", ".join(extra) if extra else "")


def make_handler(lodger, key=None, ollama_api=False):
    """The request handler. ollama_api: the Ollama-style listener, which answers /api/... (ollama.py) as well."""
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 300                            # a connection that sends nothing for this long is closed
        cors = None                              # the local page's origin to allow in the answer, if any
        api = "openai"                           # the shape of this request's answers: openai, anthropic, gemini or ollama
        started = False                          # a streamed reply's headers went out
        head = False                             # HEAD: headers only
        client_gone = False
        oreq = False                             # this request is Ollama's kind: answered in its shape
        nd = None                                # an Ollama/Gemini answer being streamed
        conv = None                              # turns a whole answer into Ollama/Gemini's shape
        _oans = None                             # Ollama Answer (streaming or whole) for mark_loaded()
        _resp_where = None                       # X-Lodger-Where response header
        _resp_model = None                       # X-Lodger-Model response header
        _resp_continued = False                  # X-Lodger-Continued response header
        _resp_error = False                      # suppress X-Lodger-Continued on error responses
        _last_status = None                      # last HTTP status code written on this request
        _req_vision = False                      # whether this request carries image/multimodal content

        def log_message(self, *args):
            pass

        def send_response(self, code, message=None):
            self._last_status = code
            super().send_response(code, message)

        def handle_expect_100(self):
            """Say "go ahead" only to a request that may reach lodger; the others get their refusal at once."""
            if _s().check(self.command, self.path, self.headers, key):
                return True                      # do_POST refuses it (and closes: the body is never sent)
            return super().handle_expect_100()

        def send_json(self, code, obj, headers=()):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for k, v in headers:
                self.send_header(k, v)
            self.end_headers()
            if not self.head:
                self.wfile.write(body)

        def send_error_json(self, code, msg, close=False, kind=None):
            s = _s()
            self._resp_error = True
            self._resp_continued = False
            if close:
                self.close_connection = True
            if self.api == "ollama":
                body = {"error": msg}
            elif self.api == "gemini":
                body = s.gemini.error(code, msg)
            elif self.api == "anthropic":
                body = s.answers.anthropic_error(code, msg)
                if kind:
                    body["error"]["type"] = kind
            else:
                body = s.answers.openai_error(code, msg)
                if kind:
                    body["error"]["type"] = kind
            self.send_json(code, body, [("Connection", "close")] if close else ())

        def send_text(self, code, text):
            body = text.encode()
            self.send_response(code)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if not self.head:
                self.wfile.write(body)

        def end_headers(self):
            if self._resp_where:
                self.send_header("X-Lodger-Where", self._resp_where)
            if self._resp_model:
                self.send_header("X-Lodger-Model", self._resp_model)
                if not self._resp_error:
                    self.send_header("X-Lodger-Continued", "true" if self._resp_continued else "false")
            if self.cors:
                self.send_header("Access-Control-Allow-Origin", self.cors)
                self.send_header("Access-Control-Expose-Headers",
                                 "X-Lodger-Where, X-Lodger-Model, X-Lodger-Continued")
                self.send_header("Vary", "Origin")
            super().end_headers()

        def refused(self):
            """Answer a request that may not reach lodger (see check()); True if it was refused."""
            s = _s()
            self._resp_where = None
            self._resp_model = None
            self._resp_continued = False
            self._resp_error = False
            self._last_status = None
            self._req_vision = False
            self._oans = None
            origin = self.headers.get("Origin")
            self.cors = origin if origin and s.local_origin(origin) else None
            route = self.route()
            self.oreq = ollama_api and route.startswith("/api/") and not route.startswith("/api/v0/")
            self.api = ("ollama" if self.oreq else "gemini" if _is_gemini_path(route)
                        else "anthropic" if route in ANTHROPIC_PATHS else "openai")
            why = s.check(self.command, self.path, self.headers, key)
            if not why:
                return False
            code, msg = why
            self._resp_error = True
            extra = [("Connection", "close")]   # its body (if any) is left unread
            self.close_connection = True
            if code == 401:
                extra.append(("WWW-Authenticate", 'Bearer realm="lodger"'))
            err_body = ({"error": msg} if self.oreq else s.gemini.error(code, msg) if self.api == "gemini"
                        else s.answers.anthropic_error(code, msg) if self.api == "anthropic"
                        else s.answers.openai_error(code, msg))
            self.send_json(code, err_body, extra)
            return True

        def route(self):
            return urlsplit(self.path).path

        def do_OPTIONS(self):
            if self.refused():
                return
            self.send_response(204)
            self.send_header("Allow", "GET, HEAD, POST, DELETE, OPTIONS")
            if self.cors:
                self.send_header("Access-Control-Allow-Methods", "GET, HEAD, POST, DELETE, OPTIONS")
                self.send_header("Access-Control-Allow-Headers",
                                 _cors_allow_headers(self.headers.get("Access-Control-Request-Headers")))
                self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_HEAD(self):
            self.head = True                     # this connection's next request may be a GET
            try:
                self.do_GET()
            finally:
                self.head = False

        def do_DELETE(self):
            s = _s()
            if self.refused():
                return
            path = self.route()
            if self.oreq and path.startswith(s.ollama.UNSUPPORTED):
                return self.send_error_json(501, f"{path} is not supported by lodger: it serves the GGUF files "
                                                 f"listed in {s.catalog.CONFIG} (add models there)")
            self.send_error_json(405, "method not allowed")

        def do_GET(self):
            s = _s()
            if self.refused():
                return
            path = self.route()
            if path in ("/health", "/v1/health"):
                if lodger.asleep:                     # a request wakes it, so apps may go ahead
                    return self.send_json(200, {"status": "ok", "asleep": True})
                return self.send_json(200 if lodger.ready else 503, {"status": "ok" if lodger.ready else "loading"})
            if path in ("/v1/models", "/models"):
                ensure = getattr(lodger, "ensure_ctx", None)
                snap = ensure() if ensure else None
                data = snap if snap is not None else [s.model_info(e) for e in lodger.available()]
                return self.send_json(200, {"object": "list", "data": data, "has_more": False,   # Anthropic's too
                                            "first_id": data[0]["id"] if data else None,
                                            "last_id": data[-1]["id"] if data else None})
            for prefix in ("/v1/models/", "/models/"):
                if path.startswith(prefix):
                    mid = unquote(path[len(prefix):])
                    if not mid or "/" in mid:
                        return self.send_error_json(404, "not found")
                    ensure = getattr(lodger, "ensure_ctx", None)
                    snap = ensure(mid) if ensure else None
                    if snap is not None:
                        if snap:
                            return self.send_json(200, snap[0])
                        alias_entry = lodger.find(mid)
                        if alias_entry:
                            snap = ensure(alias_entry.name)
                            if snap:
                                return self.send_json(200, snap[0])
                        return self.no_model(mid)
                    avail = lodger.available()
                    entry = (next((e for e in avail if e.name == mid), None)
                             or next((e for e in avail if e.name.lower() == mid.lower()), None)
                             or lodger.find(mid))
                    if not entry:
                        return self.no_model(mid)
                    return self.send_json(200, s.model_info(entry))
            if path == "/api/v0/models":
                ensure = getattr(lodger, "ensure_ctx", None)
                if ensure:
                    ensure()
                loaded = lodger.loaded()
                return self.send_json(200, {"object": "list",
                                            "data": [s.lmstudio_model_info(e, loaded) for e in lodger.available()]})
            if path.startswith("/api/v0/models/"):
                mid = unquote(path[len("/api/v0/models/"):])
                if not mid or "/" in mid:
                    return self.send_error_json(404, "not found")
                ensure = getattr(lodger, "ensure_ctx", None)
                if ensure:
                    ensure(mid)
                avail = lodger.available()
                entry = (next((e for e in avail if e.name == mid), None)
                         or next((e for e in avail if e.name.lower() == mid.lower()), None)
                         or lodger.find(mid))
                if not entry:
                    return self.no_model(mid)
                if ensure and entry.ctx is None:
                    ensure(entry.name)
                return self.send_json(200, s.lmstudio_model_info(entry, lodger.loaded()))
            if path in ("/v1beta/models", "/v1beta/models/"):
                ensure = getattr(lodger, "ensure_ctx", None)
                if ensure:
                    ensure()
                return self.send_json(200, {"models": [s.gemini.listed(e) for e in lodger.available()]})
            if path.startswith("/v1beta/models/"):
                mid = unquote(path[len("/v1beta/models/"):])
                if not mid or "/" in mid:
                    return self.send_error_json(404, "not found")
                ensure = getattr(lodger, "ensure_ctx", None)
                if ensure:
                    ensure(mid)
                avail = lodger.available()
                entry = (next((e for e in avail if e.name == mid), None)
                         or next((e for e in avail if e.name.lower() == mid.lower()), None)
                         or lodger.find(mid))
                if not entry:
                    return self.no_model(mid)
                if ensure and entry.ctx is None:
                    ensure(entry.name)
                return self.send_json(200, s.gemini.listed(entry))
            if path == "/lodger/status":
                return self.send_json(200, lodger.status())
            if path == "/lodger/events":
                return self.serve_events()
            if ollama_api and path == "/":
                return self.send_text(200, "Ollama is running")     # what apps look for
            if self.oreq and path == "/api/version":
                return self.send_json(200, {"version": s.ollama.VERSION})
            if self.oreq and path == "/api/tags":
                return self.send_json(200, {"models": [s.ollama.listed(e) for e in lodger.available()]})
            if self.oreq and path == "/api/ps":
                now = lodger.loaded()
                return self.send_json(200, {"models": [s.ollama.running(*now)] if now else []})
            self.send_error_json(404, "not found")

        def _write_sse_event(self, ev):
            chunk = (f"id: {ev['id']}\nevent: {ev.get('kind', 'info')}\n"
                     f"data: {json.dumps(ev, ensure_ascii=False)}\n\n").encode()
            self.write(chunk)

        def serve_events(self):
            """GET /lodger/events: live SSE stream of structured lifecycle events with Last-Event-ID replay."""
            s = _s()
            ev_cv = getattr(lodger, "_event_cv", None)
            ev_log = getattr(lodger, "_event_log", None)
            if ev_cv is None or ev_log is None:
                return self.send_error_json(503, "event stream is not available")
            raw_last = self.headers.get("Last-Event-ID")
            if raw_last is None:
                q = parse_qs(urlsplit(self.path).query)
                raw_last = (q.get("last_event_id") or [None])[0]
            last_id = None
            if raw_last is not None:
                with contextlib.suppress(ValueError):
                    last_id = int(str(raw_last).strip())
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.close_connection = True
            if self.head:
                return
            try:
                with ev_cv:
                    seq = getattr(lodger, "_event_seq", 0)
                    if last_id is not None:
                        if last_id > seq:
                            # Server restarted (sequence reset): replay current buffer from start
                            backlog = list(ev_log)
                            cursor = backlog[-1]["id"] if backlog else seq
                        else:
                            backlog = [ev for ev in ev_log if ev["id"] > last_id]
                            cursor = backlog[-1]["id"] if backlog else seq
                    else:
                        backlog = []
                        cursor = seq
                self.write(b": connected\n\n")
                for ev in backlog:
                    self._write_sse_event(ev)
                next_ping = s.time.monotonic() + s.PING
                while not getattr(lodger, "closing", False) and not self.client_gone:
                    if self.app_gone():
                        return
                    with ev_cv:
                        if getattr(lodger, "closing", False):
                            return
                        pending = [ev for ev in ev_log if ev["id"] > cursor]
                        if not pending:
                            rem = max(0.05, min(0.5, next_ping - s.time.monotonic()))
                            ev_cv.wait(rem)
                            pending = [ev for ev in ev_log if ev["id"] > cursor]
                    for ev in pending:
                        cursor = ev["id"]
                        self._write_sse_event(ev)
                        next_ping = s.time.monotonic() + s.PING
                    now = s.time.monotonic()
                    if not pending and now >= next_ping:
                        self.write(b": keepalive\n\n")
                        next_ping = now + s.PING
            except OSError:
                self.client_gone = True

        def body(self):
            """The request's body (bytes), or None after answering a broken one. Chunked bodies are read strictly."""
            s = _s()
            te = (self.headers.get("Transfer-Encoding") or "").strip().lower()
            if te and te != "identity":
                if te != "chunked":
                    self.send_error_json(501, f"lodger can't read a {te!r} body", close=True)
                    return None
                parts, total = [], 0
                try:
                    while True:
                        size_line = self.rfile.readline(1024)
                        if not size_line or not size_line.endswith(b"\r\n"):
                            raise ValueError("bad chunk size line")
                        size_raw = size_line[:-2].split(b";", 1)[0].strip()
                        if not re.fullmatch(rb"[0-9a-fA-F]+", size_raw):
                            raise ValueError("bad chunk size")
                        size = int(size_raw, 16)
                        if size == 0:
                            for _ in range(65):
                                tline = self.rfile.readline(1024)
                                if not tline or not tline.endswith(b"\r\n"):
                                    raise ValueError("truncated chunk trailer")
                                if tline == b"\r\n":
                                    return b"".join(parts)
                            raise ValueError("too many chunk trailers")
                        total += size
                        if total > s.MAX_BODY:
                            self.send_error_json(413, f"the request is bigger than {s.MAX_BODY // s.MiB} MiB", close=True)
                            return None
                        chunk = self.rfile.read(size)
                        if len(chunk) != size:
                            raise ValueError("truncated chunk data")
                        if self.rfile.read(2) != b"\r\n":
                            raise ValueError("bad chunk terminator")
                        parts.append(chunk)
                except (ValueError, OSError):
                    self.send_error_json(400, "the request's chunked body is broken", close=True)
                    return None
            n = (self.headers.get("Content-Length") or "0").strip()
            if not (n.isascii() and n.isdigit()):
                self.send_error_json(400, f"bad Content-Length {n!r}", close=True)
                return None
            if int(n) > s.MAX_BODY:
                self.send_error_json(413, f"the request is bigger than {s.MAX_BODY // s.MiB} MiB", close=True)
                return None
            raw = self.rfile.read(int(n)) if int(n) else b""
            if len(raw) < int(n):
                self.close_connection = True     # the app went away in the middle of sending it
                return None
            return raw

        def json_body(self, raw):
            """The request's JSON object, or None after answering a broken one."""
            try:
                body = json.loads(raw or b"{}")
            except ValueError:
                return self.send_error_json(400, "body is not JSON")
            if not isinstance(body, dict):
                return self.send_error_json(400, "body must be a JSON object")
            return body

        def no_model(self, name):
            names = ", ".join(e.name for e in lodger.available())
            self.send_error_json(404, f"lodger has no model called {name!r}; it has: {names}")

        def do_POST(self):
            if self.refused():
                return
            self.nd = self.conv = None
            self.started = False
            self._arr_first = True
            raw = self.body()
            if raw is None:
                return
            path = self.route()
            if path == "/lodger/reload":
                ok = lodger.reload("asked to")
                return self.send_json(200 if ok else 422, {"reloaded": ok, "error": lodger.models_error,
                                                           "models": [e.name for e in lodger.available()]})
            if path == "/lodger/move":
                with lodger.cv:
                    e = lodger.engine
                    on_card = bool(e and e.where == "card" and lodger.ready)
                    in_flight_gpu = bool(
                        (getattr(lodger, "launching", None) is not None
                         and getattr(getattr(lodger, "a", None), "allow_gpu", True))
                        or getattr(lodger, "_grow_in_progress", False)
                        or (e and e.where == "card")
                    )
                    moving = on_card or in_flight_gpu
                    if moving:
                        if not lodger.force_off_card:
                            lodger.force_off_card = True
                        if hasattr(lodger, "grow_wanted"):
                            lodger.grow_wanted = False
                        if hasattr(lodger, "_tick_now"):
                            lodger._tick_now = True
                    where = e.where if e else None
                    lodger.cv.notify_all()
                return self.send_json(200, {"moving": moving, "where": where})
            if path == "/lodger/unload":
                return self.send_json(200, lodger.unload())
            if path == "/lodger/grow":
                fn = getattr(lodger, "request_grow", None)
                if not callable(fn):
                    return self.send_error_json(501, "grow is not supported")
                return self.send_json(200, fn())
            if path == "/lodger/yield":
                body = self.json_body(raw) if raw else {}
                if body is None:
                    return
                secs = body.get("seconds", 3600)
                if isinstance(secs, bool) or not isinstance(secs, (int, float)) or not math.isfinite(secs) or secs < 0:
                    return self.send_error_json(400, "'seconds' must be a non-negative number")
                fn = getattr(lodger, "yield_gpu", None)
                if not callable(fn):
                    return self.send_error_json(501, "yield is not supported")
                return self.send_json(200, fn(float(secs)))
            if path == "/lodger/load":
                body = self.json_body(raw)
                if body is None:
                    return
                name = body.get("model")
                if not isinstance(name, str) or not name.strip():
                    return self.send_error_json(400, "'model' must be a non-empty string")
                entry = lodger.find(name.strip())
                if not entry:
                    return self.no_model(name)
                fn = getattr(lodger, "request_load", None)
                if not callable(fn):
                    return self.send_error_json(501, "load is not supported")
                return self.send_json(200, fn(entry))
            if self.oreq:
                return self.ollama_post(raw, path)
            if self.api == "gemini":
                return self.gemini_post(raw, path)
            if path not in CHAT_PATHS + MESSAGES_PATHS + RESPONSES_PATHS + PASS_PATHS:
                return self.send_error_json(404, "not found")
            body = self.json_body(raw)
            if body is None:
                return
            name = body.get("model")
            if name is not None and not isinstance(name, str):
                return self.send_error_json(400, "'model' must be a string")
            if path in CHAT_PATHS + MESSAGES_PATHS and not isinstance(body.get("messages", []), list):
                return self.send_error_json(400, "'messages' must be a list")
            if path in RESPONSES_PATHS and not isinstance(body.get("input", ""), (str, list)):
                return self.send_error_json(400, "'input' must be text or a list")
            if body.get("stream") is not None and not isinstance(body["stream"], bool):
                return self.send_error_json(400, "'stream' must be true or false")
            entry = lodger.find(name)
            if not entry:
                return self.no_model(name)
            target = ("/v1/chat/completions" if path in CHAT_PATHS
                      else "/v1/responses" if path in RESPONSES_PATHS
                      else _PASS_REWRITE.get(path, path))
            self.answer(body, entry, target)

        def answer(self, body, entry, path):
            """Answer `body` with `entry`'s engine at llama-server's `path`. Chat, Messages and Responses answers
            continue after a move (converse), whole ones too; the others are passed through."""
            s = _s()
            body = s._normalize_reasoning_effort(body, entry, path)
            if not self._req_vision and _request_has_vision(body):
                self._req_vision = True
            with lodger.cv:
                lodger.active += 1
                if hasattr(lodger, "requests"):
                    lodger.requests += 1
            try:
                stream = bool(body.get("stream"))
                kind = (s.answers.Chat if path == "/v1/chat/completions"
                        else s.answers.Messages if path == "/v1/messages"
                        else s.answers.Responses if path == "/v1/responses" else None)
                if kind and not (kind is s.answers.Chat and not stream and s.answers.Chat.wanted_plain(body)):
                    self.converse(kind(body, stream), entry)
                elif not stream or path not in STREAM_PATHS + ("/v1/chat/completions",):
                    self.whole(body, entry, path)
                else:
                    self.relay(body, entry, path)
                if self.nd and stream and self.started and not self.client_gone:
                    self.send_lines(self.nd.close())   # llama-server's own kinds of stream end without [DONE]
                    if not kind:
                        self._arr_close()
            except OSError:                          # the app went away while lodger answered it
                self.close_connection = True
            finally:
                with lodger.cv:
                    lodger.active -= 1
                    lodger.last_used = s.time.monotonic()
                    if lodger.active == 0 and getattr(lodger, "grow_wanted", False):
                        if hasattr(lodger, "_tick_now"):
                            lodger._tick_now = True
                        lodger.cv.notify_all()

        def _gemini_count_tokens_templated(self, body, entry):
            """Use gemini.count_tokens_messages() + /apply-template + /tokenize when available; falls back to
            plain /tokenize on the same engine if /apply-template is unavailable or returns no prompt."""
            s = _s()
            fn = getattr(s.gemini, "count_tokens_messages", None)
            if not callable(fn):
                return False
            tpl_req = fn(body)
            if not tpl_req:
                return False
            if isinstance(tpl_req, list):
                tpl_req = {"messages": tpl_req}
            elif not isinstance(tpl_req, dict):
                return False
            # Pre-compute the fallback /tokenize request so we never acquire a second engine on fallback
            fallback_req = None
            with contextlib.suppress(ValueError):
                _, fallback_req, _ = s.gemini.request("countTokens", body, entry.name, stream=False, sse=False)
            with lodger.cv:
                lodger.active += 1
                if hasattr(lodger, "requests"):
                    lodger.requests += 1
            try:
                turn = {}
                for _ in range(4):
                    e = lodger.wait_engine(entry, ping=self._wait_ping(), turn=turn)
                    if not e:
                        self.send_error_json(503, self.unavailable(entry))
                        return True
                    self._resp_where = getattr(e, "where", None)
                    self._resp_model = getattr(entry, "name", None)
                    c = r = c2 = r2 = None
                    try:
                        with lodger.using(e):
                            c, r = self.upstream(e, tpl_req, "/apply-template", ping=self.check_gone)
                            raw1, st1 = r.read(), r.status
                            r.close()
                            r = None
                            self._close_upstream(e, c)
                            c = None
                            if st1 != 200 and (not self.running(e)
                                               or (self._is_shutdown_error(st1, raw1) and self.moved(e))):
                                s.time.sleep(1)
                                continue
                            prompt = None
                            if st1 == 200:
                                with contextlib.suppress(ValueError):
                                    parsed1 = json.loads(raw1)
                                    p = parsed1.get("prompt") if isinstance(parsed1, dict) else None
                                    if isinstance(p, str):
                                        prompt = p
                            if prompt is not None:
                                tok_req = {"content": prompt, "add_special": False}
                            elif fallback_req is not None:
                                tok_req = fallback_req
                            else:
                                return False
                            c2, r2 = self.upstream(e, tok_req, "/tokenize", ping=self.check_gone)
                            raw2, st2 = r2.read(), r2.status
                            r2.close()
                            r2 = None
                            self._close_upstream(e, c2)
                            c2 = None
                            if st2 != 200:
                                if not self.running(e) or (self._is_shutdown_error(st2, raw2) and self.moved(e)):
                                    s.time.sleep(1)
                                    continue
                                self.send_error_json(st2, s.answers.error_message(raw2))
                                return True
                            parsed2 = json.loads(raw2)
                            tokens = parsed2.get("tokens") if isinstance(parsed2, dict) else None
                            if not isinstance(tokens, list):
                                self.send_error_json(502, "the model's engine sent a token count lodger can't read")
                                return True
                            self.send_json(200, {"totalTokens": len(tokens)})
                            return True
                    except (OSError, http.client.HTTPException) as ex:
                        if self.client_gone:
                            return True
                        if not self.moved(e):
                            self.send_error_json(502, f"the model's engine stopped answering ({ex})")
                            return True
                        s.time.sleep(1)
                        continue
                    except ValueError:
                        self.send_error_json(502, "the model's engine sent a token count lodger can't read")
                        return True
                    finally:
                        for resp in (r, r2):
                            if resp is not None:
                                with contextlib.suppress(Exception):
                                    resp.close()
                        for conn_u in (c, c2):
                            if conn_u is not None:
                                self._close_upstream(e, conn_u)
                self.send_error_json(503, "the model kept moving; try again")
                return True
            finally:
                with lodger.cv:
                    lodger.active -= 1
                    lodger.last_used = s.time.monotonic()
                    if lodger.active == 0 and getattr(lodger, "grow_wanted", False):
                        if hasattr(lodger, "_tick_now"):
                            lodger._tick_now = True
                        lodger.cv.notify_all()

        def gemini_post(self, raw, path):
            """Google Gemini POST /v1beta/models/{id}:{action}."""
            s = _s()
            parsed = _gemini_post_parts(path)
            if not parsed:
                return self.send_error_json(404, "not found")
            mid, action = parsed
            if action not in s.gemini.ACTIONS:
                return self.send_error_json(404, f"unknown action {action!r}")
            body = self.json_body(raw)
            if body is None:
                return
            entry = lodger.find(mid) or lodger.find(s.gemini.plain(mid))
            if not entry:
                return self.no_model(mid)
            if _request_has_vision(body):
                self._req_vision = True
            if action == "countTokens":
                try:
                    if self._gemini_count_tokens_templated(body, entry):
                        return
                except ValueError as ex:
                    return self.send_error_json(400, str(ex))
            q = parse_qs(urlsplit(self.path).query)
            sse = (q.get("alt") or [""])[0].lower() == "sse"
            stream = action == "streamGenerateContent"
            try:
                target, req, ans = s.gemini.request(action, body, entry.name, stream=stream, sse=sse)
            except ValueError as ex:
                return self.send_error_json(400, str(ex))
            self.conv = ans.whole
            self.nd = ans if stream else None
            self.answer(req, entry, target)

        def ollama_post(self, raw, path):
            """Ollama's POST /api/...: translated to llama-server's kind and answered as the others are."""
            s = _s()
            if path.startswith(s.ollama.UNSUPPORTED):
                return self.send_error_json(501, f"{path} is not supported by lodger: it serves the GGUF files "
                                                 f"listed in {s.catalog.CONFIG} (add models there)")
            if path not in OLLAMA_PATHS:
                return self.send_error_json(404, "not found")
            body = self.json_body(raw)
            if body is None:
                return
            name = body.get("model") or body.get("name")    # /api/show: older apps send "name"
            if name is not None and not isinstance(name, str):
                return self.send_error_json(400, "'model' must be a string")
            entry = lodger.find(name) or lodger.find(s.ollama.plain(name))
            if not entry:
                return self.no_model(name)
            if path == "/api/show":
                ensure = getattr(lodger, "ensure_ctx", None)
                if callable(ensure):
                    ensure(entry.name)
                return self.send_json(200, s.ollama.show(entry))
            if _request_has_vision(body):
                self._req_vision = True
            try:
                target, req, ans = s.ollama.request(path, body, entry.name)
            except ValueError as ex:
                return self.send_error_json(400, str(ex))
            zero_ka = _is_zero_keep_alive(body.get("keep_alive"))
            if req is None:                          # nothing to write: load the model (or, keep_alive 0, unload)
                if zero_ka:
                    unload_fn = getattr(lodger, "unload", None)
                    if callable(unload_fn) and _is_loaded_model(lodger, entry):
                        unload_fn()
                    return self.send_json(200, ans.loaded(load=False))
                try:
                    e = lodger.wait_engine(entry, ping=self._wait_ping())
                except OSError:
                    return
                if not e:
                    return self.send_error_json(503, self.unavailable(entry))
                ml = getattr(ans, "mark_loaded", None)
                if callable(ml):
                    ml()
                self._resp_where = getattr(e, "where", None)
                self._resp_model = getattr(entry, "name", None)
                lodger.release(e)
                return self.send_json(200, ans.loaded())
            self._oans = ans
            self.conv, self.nd = ans.whole, ans if req.get("stream") else None
            self.answer(req, entry, target)
            if zero_ka and self._last_status == 200 and not self._resp_error and not self.client_gone:
                unload_fn = getattr(lodger, "unload", None)
                if callable(unload_fn) and _is_loaded_model(lodger, entry):
                    unload_fn()

        def _ping_bytes(self, ans=None):
            """Wire-appropriate SSE keepalive bytes (empty bytes for NDJSON / JSON-array streams)."""
            if self.nd is not None:
                fn = getattr(self.nd, "ping_bytes", None)
                if callable(fn):
                    return fn()
                return b":\n\n" if getattr(self.nd, "wire", "ndjson") == "sse" else b""
            if ans is not None:
                fn = getattr(ans, "ping_bytes", None)
                if callable(fn):
                    return fn()
                if self.api == "anthropic":
                    return b'event: ping\ndata: {"type":"ping"}\n\n'
            return b":\n\n"

        def _mark_ollama_loaded(self):
            oans = getattr(self, "_oans", None)
            if oans is not None:
                ml = getattr(oans, "mark_loaded", None)
                if callable(ml):
                    ml()

        @staticmethod
        def _close_upstream(e, c):
            unreg = getattr(e, "unregister_conn", None)
            if callable(unreg):
                unreg(c)
            with contextlib.suppress(Exception):
                c.close()
            with contextlib.suppress(Exception):
                c._lodger_sock = None

        def _wait_ping(self, stream=False, ans=None):
            """Periodic liveness/keep-alive hook during wait_engine() and upstream() header waits.
            Before HTTP 200 stream headers are committed (`not self.started`), intentionally only checks
            client disconnect (`check_gone()`) so upstream 4xx/5xx errors keep their HTTP status; once
            stream headers are sent (including during prefill in `_make_readline` or after a move),
            flushes wire-appropriate SSE keep-alive bytes."""
            if stream:
                def ping():
                    if not self.started:
                        self.check_gone()
                        return
                    pb = self._ping_bytes(ans)
                    if pb:
                        self.write(pb)
                    else:
                        self.check_gone()
                fn = ping
            else:
                def fn():
                    return self.check_gone()
            fn.gone = self.check_gone
            return fn

        def app_gone(self):
            """Has the app closed its connection? (Checked while it waits for an answer without streaming.)"""
            s = _s()
            if self.client_gone:
                return True
            try:
                r, _, _ = s.select.select([self.connection], [], [], 0)
                if not r:
                    return False
                flags = socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0)
                gone = self.connection.recv(1, flags) == b""
            except BlockingIOError:
                gone = False
            except (OSError, ValueError):
                gone = True
            if gone:
                self.client_gone = self.close_connection = True
            return gone

        def _watch_sockets(self, sock):
            watch = [sock] if sock is not None else []
            conn = getattr(self, "connection", None)
            if conn is not None and watch:
                try:
                    conn.fileno()
                    watch.append(conn)
                except (AttributeError, TypeError, ValueError, OSError):
                    conn = None
            else:
                conn = None
            return watch, conn

        def upstream(self, e, body, path, ping=None):
            """Send the request to the engine and wait until its answer starts, however long it takes to read the
            conversation (on the processor, a long one can take many minutes). Meanwhile ping() is called every
            PING seconds: it pings a streaming app, or checks that an app waiting for a whole answer is still there
            (an app that went away ends the wait, and closing the connection stops the engine working on it).
            Raises OSError if the engine or the app goes away."""
            s = _s()
            if not getattr(e, "vision_used", False) and (self._req_vision or _request_has_vision(body)):
                e.vision_used = True
            c = http.client.HTTPConnection(s.HOST, e.port, timeout=10)
            reg = getattr(e, "register_conn", None)
            if callable(reg):
                reg(c)
            try:
                if getattr(e, "_aborted", False):
                    raise OSError("the engine is stopping")
                c.request("POST", path, json.dumps(body), {"Content-Type": "application/json", **e.auth()})
                sock = c.sock
                c._lodger_sock = sock
                if getattr(e, "_aborted", False):
                    raise OSError("the engine is stopping")
                if sock is None:
                    raise OSError("connection closed")
                watch, conn = self._watch_sockets(sock)
                next_ping = s.time.monotonic() + s.PING
                while True:
                    step = min(1.0, max(0.05, next_ping - s.time.monotonic())) if ping else 1.0
                    try:
                        rlist, _, _ = s.select.select(watch, [], [], step)
                    except (OSError, ValueError) as ex:
                        if conn is not None and conn in watch:
                            watch.remove(conn)
                            conn = None
                            continue
                        if isinstance(ex, ValueError):
                            raise OSError("connection closed") from None
                        raise
                    if conn is not None and conn in rlist:
                        if self.app_gone():
                            raise OSError("the app went away")
                        # Pipelined unread client bytes keep conn readable; stop watching conn in select()
                        # so sock readiness, e.alive(), and keep-alive pings continue without hanging/spinning.
                        if conn in watch:
                            watch.remove(conn)
                        conn = None
                    if sock in rlist:
                        break
                    if not e.alive():
                        raise OSError("the engine went away")
                    now = s.time.monotonic()
                    if ping and now >= next_ping:
                        next_ping = now + s.PING
                        ping()
                sock.settimeout(s.SILENCE)      # once it answers, llama-server sends something every 30 s
                return c, c.getresponse()
            except BaseException:
                self._close_upstream(e, c)
                raise

        def _make_readline(self, c, r, e, stream_pings=False, ans=None):
            """Wrap r.readline() with select() + non-blocking peek() so pre-first-token and inter-token waits
            send keep-alives / detect client disconnects without bricking Python's SocketIO on TimeoutError."""
            s = _s()
            ping_b = self._ping_bytes(ans) if stream_pings else b""
            do_pings = bool(stream_pings and ping_b)
            last_data = s.time.monotonic()
            next_ping = last_data + s.PING
            fp = getattr(r, "fp", None)
            sock = (getattr(c, "sock", None) or getattr(c, "_lodger_sock", None)
                    or getattr(getattr(fp, "raw", None), "_sock", None))
            watch, conn = self._watch_sockets(sock)

            def readline():
                nonlocal last_data, next_ping, conn
                fp = getattr(r, "fp", None)
                if sock is None or fp is None:
                    line = r.readline()
                    if line:
                        last_data = s.time.monotonic()
                    return line
                has_buf = False
                if hasattr(fp, "peek"):
                    old_t = None
                    try:
                        old_t = sock.gettimeout()
                        sock.settimeout(0.0)
                        has_buf = bool(fp.peek(1))
                    except BlockingIOError:
                        has_buf = False
                    except (OSError, ValueError):
                        has_buf = True
                    finally:
                        with contextlib.suppress(OSError):
                            sock.settimeout(old_t if old_t is not None else s.SILENCE)
                if not has_buf:
                    while True:
                        now = s.time.monotonic()
                        if now - last_data >= s.SILENCE:
                            raise TimeoutError("timed out")
                        step = min(1.0, max(0.05, next_ping - now)) if do_pings else 1.0
                        try:
                            rlist, _, _ = s.select.select(watch, [], [], step)
                        except (OSError, ValueError) as ex:
                            if conn is not None and conn in watch:
                                watch.remove(conn)
                                conn = None
                                continue
                            if isinstance(ex, ValueError):
                                raise OSError("connection closed") from None
                            raise
                        if conn is not None and conn in rlist:
                            if self.app_gone():
                                raise OSError("the app went away")
                            if conn in watch:
                                watch.remove(conn)
                            conn = None
                        if sock in rlist:
                            break
                        if not e.alive():
                            raise OSError("the engine went away")
                        now = s.time.monotonic()
                        if now - last_data >= s.SILENCE:
                            raise TimeoutError("timed out")
                        if do_pings:
                            if now >= next_ping:
                                next_ping = now + s.PING
                                if not self.started:
                                    self.start_stream()
                                self.write(ping_b)
                        else:
                            self.check_gone()
                line = r.readline()
                if line:
                    last_data = s.time.monotonic()
                    next_ping = last_data + s.PING
                return line

            return readline

        def running(self, e):
            """Is `e` still the engine, running and not being stopped?"""
            return lodger.engine is e and e.alive() and not self.stopping(e)

        def moved(self, e):
            """After an error talking to engine `e`: was it stopped or replaced (a move: ask again on the next one),
            rather than failing while it runs?"""
            s = _s()
            t0 = s.time.monotonic()
            while s.time.monotonic() - t0 < 5 and lodger.engine is e and e.alive() and not self.stopping(e):
                s.time.sleep(0.2)
            return lodger.engine is not e or not e.alive() or self.stopping(e)

        @staticmethod
        def stopping(e):
            wd = getattr(e, "wd", None)
            return getattr(e, "stopping", False) or bool(getattr(wd, "reason", None)) or bool(getattr(wd, "evict_pending", None))

        @staticmethod
        def _is_shutdown_error(status, err):
            return status >= 500 and "shutting down" in _s().answers.error_message(err).lower()

        def _stream_shutdown(self, e, ev):
            """Is `ev` an in-stream error from an engine that is stopping or shutting down (e.g. llama-server
            cancelling an in-flight stream on SIGTERM with 'server is shutting down')?"""
            msg = _s().answers.error_event(ev)
            if msg is None:
                return False
            return not e.alive() or self.stopping(e) or "shutting down" in msg.lower()

        def unavailable(self, entry):
            return f"{entry.name} is not available right now: " + (entry.skip or lodger.cooling(entry) or lodger.why)

        def whole(self, body, entry, path):
            """A whole answer passed through as llama-server gives it (asked again of the next engine after a
            move: nothing of it was sent yet)."""
            s = _s()
            turn = {}
            for _ in range(4):
                e = lodger.wait_engine(entry, ping=self._wait_ping(), turn=turn)
                if not e:
                    return self.send_error_json(503, self.unavailable(entry))
                self._mark_ollama_loaded()
                self._resp_where = getattr(e, "where", None)
                self._resp_model = getattr(entry, "name", None)
                c = r = None
                try:
                    with lodger.using(e):
                        c, r = self.upstream(e, body, path, ping=self.check_gone)
                        data = r.read()
                except (OSError, http.client.HTTPException) as ex:
                    if self.client_gone:
                        return
                    if not self.moved(e):
                        return self.send_error_json(502, f"the model's engine stopped answering ({ex})")
                    s.time.sleep(1)                   # the engine moved underneath us: ask again on the new one
                    continue
                finally:
                    if r is not None:
                        with contextlib.suppress(Exception):
                            r.close()
                    if c:
                        self._close_upstream(e, c)
                if r.status != 200 and (not self.running(e)
                                        or (self._is_shutdown_error(r.status, data) and self.moved(e))):
                    s.time.sleep(1)                   # an error from an engine being stopped: ask the next one
                    continue
                if r.status >= 400:
                    self._resp_error = True
                    self._resp_continued = False
                if self.conv:
                    return self.send_json(*self.conv(r.status, data))
                if r.status != 200 and self.api == "anthropic":
                    return self.send_json(r.status, s.answers.anthropic_error(r.status, s.answers.error_message(data)))
                self.send_response(r.status)
                self.send_header("Content-Type", r.getheader("Content-Type") or "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error_json(503, "the model kept moving; try again")

        def converse(self, ans, entry):
            """An answer that continues after a move (answers.py: chat, Messages, Responses). The engine always
            streams; a streaming app gets the events as they come (the reply's headers go out with the first real
            one, so an error before that keeps its HTTP status), a whole answer is sent once it's complete."""
            s = _s()
            ping = self._wait_ping(ans.stream, ans=ans)
            turn = {}
            cont_attempt = 0
            for _ in range(6):
                e = lodger.wait_engine(entry, ping=ping, turn=turn)
                if not e:
                    return self.fail(ans, 503, self.unavailable(entry))
                self._mark_ollama_loaded()
                self._resp_where = getattr(e, "where", None)
                self._resp_model = getattr(entry, "name", None)
                if cont_attempt:
                    self._resp_continued = True
                    if hasattr(lodger, "continuations"):
                        with lodger.cv:
                            lodger.continuations += 1
                    for obj in (ans, self.nd):
                        disc = getattr(obj, "discard_pending_tool", None)
                        if callable(disc):
                            disc()
                c = r = None
                try:
                    with lodger.using(e):
                        req = ans.request(cont_attempt)
                        if req is None:             # the length limit was reached just before the move
                            return self.complete(ans, entry, "length", e)
                        if cont_attempt and ans.stream:
                            self.event(ans.moved_note(e.where))
                        c, r = self.upstream(e, req, ans.path, ping=ping)
                        if r.status != 200:
                            err = r.read()
                            if self.running(e) and not self._is_shutdown_error(r.status, err):
                                return self.fail(ans, r.status, err)
                            raise OSError("the engine went away")
                        if not (r.getheader("Content-Type") or "").startswith("text/event-stream"):
                            data = r.read()                 # not a stream after all: passed on whole, as it is
                            if ans.stream:
                                return self.fail(ans, 502, "the model's engine didn't stream its answer")
                            return self.send_json(*self.conv(200, data)) if self.conv else self.send_raw(200, data)
                        look = s.time.monotonic() + 1
                        readline = self._make_readline(c, r, e, stream_pings=bool(ans.stream), ans=ans)
                        for ev in s.answers.events(readline):
                            if self._stream_shutdown(e, ev):
                                raise OSError("the engine went away")
                            for chunk_s in ans.feed(ev):
                                self.event(chunk_s)
                            if ans.done:
                                return self.complete(ans, entry)
                            if not ans.stream and s.time.monotonic() > look:
                                look = s.time.monotonic() + 1
                                self.check_gone()
                        raise OSError("stream ended early")
                except (OSError, http.client.HTTPException):
                    if self.client_gone:
                        return
                    if ans.finished:                # only the end was cut off
                        return self.complete(ans, entry)
                    if not self.moved(e):
                        return self.fail(ans, 502, "the model's engine stopped answering; please retry")
                    why = ans.cut()
                    if why and ans.stream:
                        return self.fail(ans, 503, why)
                    if why:
                        ans.reset()                 # the app has seen none of it: start over cleanly at attempt 0
                        cont_attempt = 0
                        self._resp_continued = False
                    else:
                        for obj in (ans, self.nd):
                            disc = getattr(obj, "discard_pending_tool", None)
                            if callable(disc):
                                disc()
                        if _ans_has_progress(ans):
                            cont_attempt += 1
                        else:
                            cont_attempt = 0
                            self._resp_continued = False
                finally:
                    if r is not None:
                        with contextlib.suppress(Exception):
                            r.close()
                    if c:
                        self._close_upstream(e, c)  # stops the engine writing if the app went away
            return self.fail(ans, 503, "the model kept moving; answer cut short")

        def complete(self, ans, entry, why=None, e=None):
            """The answer is complete (or reached its length limit): end the stream, or send the whole answer.
            `e`: an engine to count the request's tokens with, if the answer's own end never said."""
            path = e and ans.counting()
            if path:
                c = r = None
                with contextlib.suppress(Exception):
                    c, r = self.upstream(e, ans.body, path)
                    if r.status == 200:
                        parsed = json.loads(r.read())
                        n = parsed.get("input_tokens") if isinstance(parsed, dict) else None
                    else:
                        n = None
                    ans.input_tokens = n if isinstance(n, int) and not isinstance(n, bool) else None
                if r is not None:
                    with contextlib.suppress(Exception):
                        r.close()
                if c:
                    self._close_upstream(e, c)
            for chunk_s in ans.close(entry.name, why):
                self.event(chunk_s)
            if ans.stream:
                self._arr_close()
                return
            status, obj = ans.failure or (200, ans.whole(entry.name))
            if status >= 400:
                self._resp_error = True
                self._resp_continued = False
            if self.conv:
                return self.send_json(*self.conv(status, json.dumps(obj).encode()))
            self.send_json(status, obj)

        def fail(self, ans, status, err):
            """End the answer with an error: in the stream if one was started, else as the HTTP reply (an
            engine's own error answer for OpenAI's shapes as it is). `err`: lodger's words, or the engine's reply."""
            s = _s()
            self._resp_error = True
            self._resp_continued = False
            msg = s.answers.error_message(err) if isinstance(err, bytes) else err
            kind = s.answers.error_type(err) if isinstance(err, bytes) else None
            if self.started:
                with contextlib.suppress(OSError):
                    for chunk_s in ans.stream_error(msg, status=status, kind=kind):
                        self.event(chunk_s)
                    self._arr_close()
                return
            if self.oreq or self.api in ("anthropic", "gemini") or not isinstance(err, bytes):
                return self.send_error_json(status, msg, kind=kind)
            self.send_raw(status, err)

        def send_raw(self, status, data):
            """An engine's JSON reply, as it is."""
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if not self.head:
                self.wfile.write(data)

        def plain_fail(self, status, err):
            """fail() for a passed-through stream (llama-server's own kinds)."""
            s = _s()
            self._resp_error = True
            self._resp_continued = False
            msg = s.answers.error_message(err) if isinstance(err, bytes) else err
            kind = s.answers.error_type(err) if isinstance(err, bytes) else None
            if self.started:
                with contextlib.suppress(OSError):
                    self.event("data: " + s.answers.compact({"error": {"message": msg, "code": status}}))
                return
            if self.oreq or self.api == "gemini" or not isinstance(err, bytes):
                return self.send_error_json(status, msg, kind=kind)
            self.send_raw(status, err)

        def start_stream(self):
            self.started = True
            self.send_response(200)
            wire = getattr(self.nd, "wire", "ndjson") if self.nd else "sse"
            ctype = ("application/x-ndjson" if wire == "ndjson"
                     else "application/json" if wire == "json_array"
                     else "text/event-stream")
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            if wire == "json_array":
                self.write(b"[\n")

        def check_gone(self):
            """The ping for an app waiting for a whole answer: one that went away ends the wait (OSError)."""
            if self.app_gone():
                raise OSError("the app went away")

        def relay(self, body, entry, path):
            """A streaming answer of the other kinds (e.g. /v1/completions): passed through; retries before the
            first byte, a move after the first byte ends it."""
            s = _s()
            ping = self._wait_ping(True)
            turn = {}
            last = None
            for _ in range(4):
                e = lodger.wait_engine(entry, ping=ping, turn=turn)
                if not e:
                    return self.plain_fail(503, self.unavailable(entry))
                self._mark_ollama_loaded()
                self._resp_where = getattr(e, "where", None)
                self._resp_model = getattr(entry, "name", None)
                c = r = None
                try:
                    with lodger.using(e):
                        c, r = self.upstream(e, body, path, ping=ping)
                        if r.status != 200:
                            err = r.read()
                            can_retry = (not self.started) or (last is None and not self.nd)
                            if can_retry and (not self.running(e)
                                              or (self._is_shutdown_error(r.status, err) and self.moved(e))):
                                s.time.sleep(1)
                                continue
                            return self.plain_fail(r.status, err)
                        readline = self._make_readline(c, r, e, stream_pings=bool(body.get("stream")))
                        for ev in s.answers.events(readline):
                            if self._stream_shutdown(e, ev):
                                raise OSError("the engine went away")
                            if ev.name != ":":
                                last = ev
                            self.event(ev.text())
                            if ev.data == "[DONE]":
                                return
                        # a clean end: llama-server's own paths (/completion, /infill) end with "stop": true and no
                        # [DONE]. An engine handing over (grow-back) is no longer the current one but still finishes.
                        if not (stopped_cleanly(last)
                                or (last is not None and not _unfinished_event(last)
                                    and e.alive() and not self.stopping(e))):
                            raise OSError("the engine went away")
                        return
                except (OSError, http.client.HTTPException) as ex:
                    if self.client_gone:
                        return
                    if not self.started or (last is None and not self.nd):
                        if self.moved(e) and not self.client_gone:
                            s.time.sleep(1)
                            continue
                        return self.plain_fail(502, f"the model's engine stopped answering ({ex})")
                    return self.plain_fail(503, "the model moved while writing; please retry")
                finally:
                    if r is not None:
                        with contextlib.suppress(Exception):
                            r.close()
                    if c:
                        self._close_upstream(e, c)
            return self.plain_fail(503, "the model kept moving; try again")

        def event(self, chunk_s):
            """One server-sent event to the app (an Ollama app gets what it turns into instead); the first real
            event sends the reply's headers."""
            if self.nd:
                objs = self.nd.feed(chunk_s)
                if not objs:
                    if not self.started and chunk_s.startswith(":"):
                        self.check_gone()
                    return
                if not self.started:
                    self.start_stream()
                return self.send_lines(objs)
            if not self.started:
                if not chunk_s or chunk_s.startswith(":"):
                    self.check_gone()
                    return
                self.start_stream()
            self.write((chunk_s + "\n\n").encode())

        def _arr_close(self):
            if self.nd and getattr(self.nd, "wire", "ndjson") == "json_array" and self.started and not self.client_gone:
                self.write(b"\n]\n")

        def send_lines(self, objs):
            if not objs:
                return
            wire = getattr(self.nd, "wire", "ndjson")
            if wire == "sse":
                self.write(b"".join(b"data: " + json.dumps(o, ensure_ascii=False).encode() + b"\n\n" for o in objs))
            elif wire == "json_array":
                parts = []
                for o in objs:
                    prefix = b"" if getattr(self, "_arr_first", True) else b",\n"
                    self._arr_first = False
                    parts.append(prefix + json.dumps(o, ensure_ascii=False).encode())
                self.write(b"".join(parts))
            else:
                self.write(b"".join(json.dumps(o, ensure_ascii=False).encode() + b"\n" for o in objs))

        def write(self, data):
            try:
                self.wfile.write(data)
                self.wfile.flush()
            except OSError:
                self.client_gone = True
                raise

    return H


def stopped_cleanly(ev):
    """Is this the last event of a llama-server answer that ended on its own ("stop": true)?"""
    try:
        d = json.loads(ev.data) if ev else None
    except ValueError:
        return False
    return isinstance(d, dict) and d.get("stop") is True


def _unfinished_event(ev):
    """True when an SSE event explicitly marks an in-progress generation (no finish_reason yet, or stop is False),
    so an EOF right after it cannot be a clean end even if e.alive() has not flipped yet."""
    try:
        d = json.loads(ev.data) if ev else None
    except ValueError:
        return False
    if not isinstance(d, dict):
        return False
    if d.get("stop") is False:
        return True
    choices = d.get("choices")
    return (isinstance(choices, list) and bool(choices)
            and any(isinstance(c, dict) and c.get("finish_reason") is None for c in choices))


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False
    allow_reuse_address = True
    request_queue_size = 128

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], _CLIENT_GONE):
            return
        super().handle_error(request, client_address)


class _Server6(_Server):
    address_family = socket.AF_INET6

    def server_bind(self):
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        super().server_bind()


class _DualServer:
    """Single lifecycle handle wrapping IPv4 (127.0.0.1) and optional IPv6 (::1) HTTP servers."""

    def __init__(self, servers):
        self.servers = list(servers)
        self.server_address = self.servers[0].server_address
        self._lock = threading.Lock()
        self._stop_requested = False
        self._started = [threading.Event() for _ in self.servers]
        self._done = [threading.Event() for _ in self.servers]

    def _run_one(self, idx, srv):
        with self._lock:
            if self._stop_requested:
                self._started[idx].set()
                self._done[idx].set()
                return
            self._started[idx].set()
        try:
            srv.serve_forever()
        finally:
            self._done[idx].set()

    def serve_forever(self):
        threads = [
            threading.Thread(target=self._run_one, args=(i, srv), daemon=True)
            for i, srv in enumerate(self.servers[1:], start=1)
        ]
        for t in threads:
            t.start()
        self._run_one(0, self.servers[0])
        for t in threads:
            t.join(timeout=2.0)

    def shutdown(self):
        with self._lock:
            self._stop_requested = True
        for i, srv in enumerate(self.servers):
            if self._started[i].is_set() and not self._done[i].is_set():
                srv.shutdown()

    def server_close(self):
        for srv in self.servers:
            srv.server_close()


def _bind_local(port, handler):
    s = _s()
    v4 = s._Server((s.HOST, port), handler)
    servers = [v4]
    try:
        servers.append(s._Server6(("::1", port), handler))
    except OSError as ex:
        if ex.errno not in (errno.EAFNOSUPPORT, errno.EADDRNOTAVAIL, errno.EPROTONOSUPPORT):
            v4.server_close()
            raise
    return _DualServer(servers)


def port_taken(port):
    """Does a program answer on this port of this PC (IPv4 or IPv6)?"""
    s = _s()
    for family, addr in ((socket.AF_INET, s.HOST), (socket.AF_INET6, "::1")):
        with contextlib.suppress(OSError), socket.socket(family) as sock:
            sock.settimeout(1)
            if sock.connect_ex((addr, port)) == 0:
                return True
    return False


def ollama_listener(lodger, a):
    """Ollama's API (ollama.py) on HOST:a.ollama_port, with the same checks as the main port; None if the port
    is taken (by Ollama itself, say: its apps then keep talking to it)."""
    s = _s()
    try:
        if s.port_taken(a.ollama_port):
            raise OSError("another program answers there (Ollama itself?)")
        h = s._bind_local(a.ollama_port, s.make_handler(lodger, a.api_key, ollama_api=True))
    except OSError as ex:
        lodger.ollama = f"not started: port {a.ollama_port} is taken ({ex.strerror or ex})"
        s.log(f"Ollama's API {lodger.ollama}")
        return None
    threading.Thread(target=h.serve_forever, daemon=True).start()
    lodger.ollama = f"http://{s.HOST}:{a.ollama_port}"
    s.log(f"Ollama's API at {lodger.ollama} too")
    return h
