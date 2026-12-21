"""One answer in the shape of the API an app speaks, kept whole across moves of the model.

lodger always asks llama-server for a streamed answer (also when the app wants it whole), so that what was written
before a move is known: the next engine is asked to continue it (the partial answer goes in as the last assistant
message, which llama-server continues), and its events are joined onto the first engine's so the app sees one
answer. Three shapes: OpenAI's chat completions (Chat), Anthropic's Messages (Messages) and OpenAI's Responses
(Responses). Without a move the engine's events reach a streaming app as they are.

An answer object is fed the engine's events (feed) and gives what to send to the app: event texts for a streaming
app, or at the end the whole answer (whole). serve.py's handler does the talking; nothing here touches a socket.
Token counts after a move are lodger's count of the pieces written before it plus the engine's own after it (one
piece is about one token)."""
import json
import time

LIMITS = ("max_tokens", "max_completion_tokens", "n_predict")


def positive_int(v):
    if isinstance(v, bool):
        return None
    try:
        v = int(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return v if v > 0 else None


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


class Event:
    """One server-sent event: `name` (None for a plain `data:` event, ":" for a comment) and its `data`."""
    __slots__ = ("name", "data")

    def __init__(self, name, data):
        self.name, self.data = name, data

    def text(self):
        """As it is sent (without the blank line that ends it)."""
        if self.name == ":":
            return self.data
        return (f"event: {self.name}\n" if self.name else "") + "\n".join("data: " + d for d in self.data.split("\n"))


def events(readline):
    """The engine's server-sent events, read with `readline()`, until it closes. A line cut off in the middle (the
    engine went away while writing it) raises OSError: it is never passed on."""
    name, data = None, []
    while True:
        line = readline()
        if not line:
            if name is not None or data:
                raise OSError("stream ended early")
            return
        if not line.endswith(b"\n"):
            raise OSError("stream ended early")
        s = line.decode(errors="replace").rstrip("\r\n")
        if not s:
            if name is not None or data:
                yield Event(name, "\n".join(data))
            name, data = None, []
        elif s.startswith(":"):
            yield Event(":", s)
        else:
            field, _, value = s.partition(":")
            value = value[1:] if value.startswith(" ") else value
            if field == "event":
                name = value
            elif field == "data":
                data.append(value)


def parse(data):
    """An event's JSON object; OSError for anything else (a broken engine, never passed on as is)."""
    try:
        d = json.loads(data)
    except ValueError:
        raise OSError("broken event from the engine") from None
    if not isinstance(d, dict):
        raise OSError("broken event from the engine")
    return d


def error_message(body):
    """The message in an engine's error answer (bytes or text, any of the APIs' shapes), else the text itself."""
    text = body.decode(errors="replace") if isinstance(body, bytes) else str(body)
    try:
        d = json.loads(text)
    except ValueError:
        return text.strip()[:500]
    e = d.get("error", d) if isinstance(d, dict) else d
    if isinstance(e, dict):
        return str(e.get("message") or e)
    return str(e)


def error_type(body):
    """The error `type` in an engine's error answer (bytes or text), if present."""
    text = body.decode(errors="replace") if isinstance(body, bytes) else str(body)
    try:
        d = json.loads(text)
    except ValueError:
        return None
    if not isinstance(d, dict):
        return None
    e = d.get("error", d)
    if isinstance(e, dict):
        t = e.get("type")
        if isinstance(t, str) and t:
            return t
    return None


def error_event(ev):
    """If SSE event `ev` is an error from the engine (Chat, Messages, Responses, or a plain stream), return its
    message text; else None."""
    if ev.name == ":" or ev.data == "[DONE]":
        return None
    if ev.name not in ("error", "response.failed") and "error" not in ev.data and "response.failed" not in ev.data:
        return None
    try:
        d = json.loads(ev.data)
    except ValueError:
        return ev.data.strip()[:500] if ev.name in ("error", "response.failed") else None
    if not isinstance(d, dict):
        return ev.data.strip()[:500] if ev.name in ("error", "response.failed") else None
    kind = ev.name or d.get("type")
    if kind == "response.failed":
        r = d.get("response")
        err = r.get("error") if isinstance(r, dict) else d.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err)
        return str(err) if err else "response failed"
    if kind == "error" or ("error" in d and d["error"] is not None):
        return error_message(ev.data)
    return None


OPENAI_TYPES = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
                404: "not_found_error", 413: "invalid_request_error", 501: "not_supported_error",
                503: "unavailable_error"}


def openai_error(status, msg):
    return {"error": {"message": msg, "type": OPENAI_TYPES.get(status, "server_error"), "code": status}}


ANTHROPIC_TYPES = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
                   404: "not_found_error", 413: "request_too_large", 429: "rate_limit_error",
                   503: "overloaded_error", 529: "overloaded_error"}


def anthropic_error(status, msg):
    return {"type": "error", "error": {"type": ANTHROPIC_TYPES.get(status, "api_error"), "message": msg}}


def structured(body):
    """Is the answer held to a shape (JSON schema, JSON mode, a grammar)? Half of one can't be continued: the next
    engine would start the shape again."""
    text = body.get("text")
    formats = (body.get("response_format"), text.get("format") if isinstance(text, dict) else None,
               body.get("output_format"))
    return bool(body.get("json_schema") or body.get("grammar")
                or any(isinstance(f, dict) and f.get("type", "text") != "text" for f in formats))


class Answer:
    """What the three shapes share. Subclasses set `path` (llama-server's) and the shape's parts."""
    path = None
    limit_keys = LIMITS
    count_path = None               # where the engine counts the tokens of the app's request, if it can

    def __init__(self, body, stream):
        self.body, self.stream = body, stream
        self.structured = structured(body)
        self.input_tokens = None    # the request's tokens, when the engine never said (counted at count_path)
        self.limit = next((n for k in self.limit_keys if (n := positive_int(body.get(k))) is not None), None)
        self.pieces = 0             # pieces of text or thinking written so far, over all engines
        self.content_pieces = 0     # pieces of answer content (excluding reasoning/thinking)
        self.reasoning_pieces = 0   # pieces of reasoning/thinking
        self.before = 0             # ... before the engine now writing started
        self.attempt = 0
        self.done = False           # the engine's last event came (or an error): nothing more to read
        self.finished = False       # the answer is complete; only the end of the stream may be missing
        self.tooling = False        # a tool call is being written (buffered until atomic boundary)
        self.tool_committed = False # True once any tool-call event was forwarded to the client
        self._tool_buf = []         # buffered SSE events for the currently open, uncommitted tool call(s)
        self.failure = None         # (status, error object) the engine sent in the middle of a whole answer
        self.t0 = time.time()
        self.writing_ms = 0.0       # time the earlier engines spent writing their part
        self.t_first = self.t_last = None

    def wrote(self, text=None, reasoning=None):
        """A piece of text or thinking came: count it and its writing time."""
        if text is None and reasoning is None:
            self.content_pieces += 1
        else:
            if text:
                self.content_pieces += 1
            if reasoning:
                self.reasoning_pieces += 1
            if not (text or reasoning):
                return
        self.pieces = self.content_pieces + self.reasoning_pieces
        now = time.monotonic()
        self.t_first = self.t_first or now
        self.t_last = now

    def ping_bytes(self) -> bytes:
        """Keep-alive bytes sent on an idle SSE stream during loads, moves, or long prefills."""
        return b":\n\n"

    def discard_pending_tool(self):
        """Drop any buffered, uncommitted tool-call events so a resumed engine starts the call fresh."""
        self._tool_buf.clear()
        if not self.tool_committed:
            self.tooling = False

    def request(self, attempt):
        """The body for the engine (always streamed) for this attempt; None if the answer already reached its
        length limit (then close())."""
        if attempt:
            if self.limit and self.limit - self.pieces <= 0:
                return None
            if self.t_first:
                self.writing_ms += (self.t_last - self.t_first) * 1000
            self.t_first = self.t_last = None
        self.attempt, self.before = attempt, self.pieces
        req = dict(self.body)
        req["stream"] = True
        if attempt:
            if self.limit:
                for k in self.limit_keys:
                    if positive_int(req.get(k)) is not None:
                        req[k] = self.limit - self.pieces
            self.continue_from(req)
        return req

    def reset(self):
        """Start over (a whole answer that can't be continued: the app hasn't seen any of it)."""
        type(self).__init__(self, self.body, self.stream)

    def cut(self):
        """Why the answer can't be continued after a move (None: it can)."""
        if self.tooling and self.tool_committed:
            return "the model moved while writing a tool call; please retry"
        if self.structured and self.content_pieces:
            return "the model moved while writing a structured answer; please retry"
        return None

    def counting(self):
        """Where to count the request's tokens before close() (None: not needed)."""
        return None

    def usage(self, u, prompt_key, answer_key, total_key="total_tokens"):
        """Token counts of a continued answer: the pieces written before the move count as the answer's, not as
        the conversation the next engine read."""
        if not (isinstance(u, dict) and self.before):
            return u
        u = dict(u)
        if isinstance(u.get(answer_key), int):
            u[answer_key] += self.before
        if isinstance(u.get(prompt_key), int):
            u[prompt_key] = max(0, u[prompt_key] - self.before)
            if total_key and isinstance(u.get(total_key), int):
                u[total_key] = u[prompt_key] + u.get(answer_key, 0)
        return u

    def timings(self, t):
        """llama-server's timings for a continued answer: the writing numbers cover the whole answer."""
        if not (isinstance(t, dict) and self.before and isinstance(t.get("predicted_n"), (int, float))):
            return t
        t = dict(t)
        n = t["predicted_n"] + self.before
        ms = (t.get("predicted_ms") or 0) + self.writing_ms
        t.update(predicted_n=n, predicted_ms=ms)
        if n and ms:
            t.update(predicted_per_token_ms=ms / n, predicted_per_second=n * 1000 / ms)
        return t


class Chat(Answer):
    """OpenAI's chat completions (/v1/chat/completions)."""
    path = "/v1/chat/completions"

    def __init__(self, body, stream):
        super().__init__(body, stream)
        self.several = (positive_int(body.get("n")) or 1) > 1
        self.ended = set()          # several answers: the ones that are complete
        msgs = list(body.get("messages") or [])
        last = msgs[-1] if msgs and isinstance(msgs[-1], dict) else {}
        # the app's own start of the answer (a trailing assistant message) is continued, not repeated
        self.prefill = None
        if last.get("role") == "assistant" and not last.get("tool_calls"):
            c = last.get("content")
            if isinstance(c, str):
                self.prefill = msgs.pop()
            elif isinstance(c, list) and all(isinstance(p, dict) and p.get("type") == "text"
                                             and isinstance(p.get("text"), str) for p in c):
                msgs.pop()
                self.prefill = dict(last, content="".join(p["text"] for p in c))
            elif c is None and isinstance(last.get("reasoning_content"), str):
                self.prefill = msgs.pop()
        self.msgs = msgs
        self.content = self.reasoning = ""
        self.first = {}             # id, created, model and system_fingerprint of the answer's first piece
        self._sent_any = False      # whether any chunk was emitted to the client (beyond buffered tool calls)
        self._tool_text_len = 0     # characters of content appended while buffered in an uncommitted tool call
        self._tool_think_len = 0    # characters of reasoning appended while buffered in an uncommitted tool call
        self._tool_content_pieces = 0
        self._tool_reasoning_pieces = 0
        self.calls = {}             # tool calls by index: id, name, arguments
        self.reason = None
        self.last_usage = self.last_timings = None

    @staticmethod
    def wanted_plain(body):
        """Answers lodger passes on as they are (no continuation): several at once, or with token probabilities."""
        return ((positive_int(body.get("n")) or 1) > 1 or bool(body.get("logprobs")) or bool(body.get("n_probs"))
                or body.get("top_logprobs") is not None)

    def request(self, attempt):
        req = super().request(attempt)
        if req is not None and not self.stream:
            req["stream_options"] = {"include_usage": True}    # a whole answer has its token counts
        return req

    def _clear_tool_pending(self):
        self._tool_text_len = 0
        self._tool_think_len = 0
        self._tool_content_pieces = 0
        self._tool_reasoning_pieces = 0

    def discard_pending_tool(self):
        super().discard_pending_tool()
        if not self.tool_committed:
            if self._tool_text_len:
                self.content = self.content[:-self._tool_text_len]
            if self._tool_think_len:
                self.reasoning = self.reasoning[:-self._tool_think_len]
            if self._tool_content_pieces or self._tool_reasoning_pieces:
                self.content_pieces = max(0, self.content_pieces - self._tool_content_pieces)
                self.reasoning_pieces = max(0, self.reasoning_pieces - self._tool_reasoning_pieces)
                self.pieces = self.content_pieces + self.reasoning_pieces
                if not self.pieces:
                    self.t_first = self.t_last = None
            self._clear_tool_pending()
            self.calls.clear()
            if not self._sent_any and not self.pieces:
                self.first = {}

    def continue_from(self, req):
        self.discard_pending_tool()
        if self.content or self.reasoning:
            pre = self.prefill or {}
            text = (pre.get("content") or "") + self.content
            think = (pre.get("reasoning_content") or "") + self.reasoning
            # send "content": None when only reasoning exists so llama-server accepts the message and stays in thinking mode
            partial = {"role": "assistant", "content": text if (text or not think) else None}
            if think:
                partial["reasoning_content"] = think
            req["messages"] = self.msgs + [partial]

    def cut(self):
        if self.several and self.first:
            return "the model moved while writing several answers; please retry"
        if self.tooling and self.tool_committed:
            return "the model moved while writing a tool call; please retry"
        if self.structured and (self.content_pieces - self._tool_content_pieces) > 0:
            return "the model moved while writing a structured answer; please retry"
        return None

    def moved_note(self, where):
        return f": lodger restarted the model on the {where}; continuing the answer"

    def feed(self, ev):
        if ev.name == ":":
            return [ev.data] if self.stream else []          # pings
        if ev.data == "[DONE]":
            self.done = True
            if not self.stream:
                if self.tooling:
                    self.tool_committed = True
                self._clear_tool_pending()
                return []
            if self._tool_buf:
                out = self._tool_buf + ["data: [DONE]"]
                self._tool_buf = []
                if self.tooling:
                    self.tool_committed = True
                self._clear_tool_pending()
                self._sent_any = True
                return out
            return ["data: [DONE]"]
        d = parse(ev.data)
        if d.get("error") is not None:
            self.done = True
            self._tool_buf.clear()
            self._clear_tool_pending()
            if not self.stream:
                e = d["error"]
                code = e.get("code") if isinstance(e, dict) else None
                self.failure = (code if isinstance(code, int) and 400 <= code < 600 else 500, d)
            return ["data: " + ev.data] if self.stream else []
        changed = False
        choices = d.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        if self.several:                            # several answers: passed on as they are, never continued
            self.first = self.first or {k: d.get(k) for k in ("id", "created", "model", "system_fingerprint")}
            if choice.get("finish_reason"):
                self.ended.add(choice.get("index"))
                self.finished = len(self.ended) >= positive_int(self.body.get("n"))
            return ["data: " + ev.data] if self.stream else []
        delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
        text = delta.get("content") if isinstance(delta.get("content"), str) else ""
        think = delta.get("reasoning_content") if isinstance(delta.get("reasoning_content"), str) else ""
        if not self.first:
            self.first = {k: d.get(k) for k in ("id", "created", "model", "system_fingerprint")}
        elif self.attempt:
            if set(delta) <= {"role"} and not choice.get("finish_reason") and not d.get("usage"):
                return []                           # the next engine's "assistant here" piece: said already
            d.update({k: v for k, v in self.first.items() if v is not None})   # one answer to the app
            changed = True
        if self.before and (d.get("usage") or d.get("timings")):
            d["usage"] = self.usage(d.get("usage"), "prompt_tokens", "completion_tokens")
            d["timings"] = self.timings(d.get("timings"))
            d = {k: v for k, v in d.items() if v is not None}
            changed = True
        if text or think:
            self.wrote(text=text, reasoning=think)
        self.content += text
        self.reasoning += think
        tool_calls = [c for c in (delta.get("tool_calls") or []) if isinstance(c, dict)]
        for c in tool_calls:
            self.tooling = True
            f = c.get("function") if isinstance(c.get("function"), dict) else {}
            raw_idx = c.get("index")
            cid = c.get("id")
            if isinstance(raw_idx, int) and not isinstance(raw_idx, bool):
                idx = raw_idx
            else:
                idx = next((k for k, v in self.calls.items() if cid and v.get("id") == cid), None)
                if idx is None:
                    last = max(self.calls) if self.calls else None
                    if last is not None and not cid and (
                        not f.get("name") or (not self.calls[last]["args"] and not f.get("arguments"))
                    ):
                        idx = last
                    else:
                        idx = 0 if last is None else last + 1
            call = self.calls.setdefault(idx, {"id": None, "name": "", "args": ""})
            call["id"] = cid or call["id"]
            call["name"] += f.get("name") or ""
            call["args"] += f.get("arguments") or ""
        finish = choice.get("finish_reason")
        if finish:
            self.finished, self.reason = True, finish
        self.last_usage = d.get("usage") or self.last_usage
        self.last_timings = d.get("timings") or self.last_timings
        buffering_tool = not finish and (bool(tool_calls) or bool(self._tool_buf)
                                         or (self.tooling and not self.tool_committed))
        if buffering_tool:
            if text:
                self._tool_text_len += len(text)
                self._tool_content_pieces += 1
            if think:
                self._tool_think_len += len(think)
                self._tool_reasoning_pieces += 1
        if not self.stream:
            if finish and self.tooling:
                self.tool_committed = True
                self._clear_tool_pending()
            return []
        line = "data: " + (compact(d) if changed else ev.data)
        if tool_calls or self._tool_buf:
            if finish:
                out = self._tool_buf + [line]
                self._tool_buf = []
                if self.tooling:
                    self.tool_committed = True
                self._clear_tool_pending()
                self._sent_any = True
                return out
            self._tool_buf.append(line)
            return []
        self._sent_any = True
        return [line]

    def close(self, entry_name, why=None):
        """End a streamed answer now: at its length limit (why="length"), or after an engine stopped once the
        answer was complete."""
        if self.done:
            return []
        self.done = True
        flushed = []
        if self._tool_buf:
            flushed = self._tool_buf
            self._tool_buf = []
            if self.tooling:
                self.tool_committed = True
            self._clear_tool_pending()
            self._sent_any = True
        if why:
            self.reason = self.reason or why
            if not self.stream:
                return []
            return flushed + [
                "data: " + compact({"id": self.first.get("id") or "chatcmpl-lodger",
                                    "object": "chat.completion.chunk",
                                    "created": self.first.get("created") or int(time.time()),
                                    "model": self.first.get("model") or entry_name,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": why}]}),
                "data: [DONE]",
            ]
        return (flushed + ["data: [DONE]"]) if self.stream else []

    def whole(self, entry_name):
        """The whole answer, as llama-server gives one."""
        msg = {"role": "assistant", "content": self.content}
        if self.reasoning:
            msg["reasoning_content"] = self.reasoning
        if self.calls:
            msg["tool_calls"] = []
            for _, c in sorted(self.calls.items()):
                tc = {"type": "function", "function": {"name": c["name"], "arguments": c["args"]}}
                if c["id"]:
                    tc["id"] = c["id"]
                msg["tool_calls"].append(tc)
        out = {"choices": [{"finish_reason": self.reason or "length", "index": 0, "message": msg}],
               "created": self.first.get("created") or int(self.t0), "model": self.first.get("model") or entry_name,
               "system_fingerprint": self.first.get("system_fingerprint"), "object": "chat.completion",
               "usage": self.last_usage, "id": self.first.get("id") or "chatcmpl-lodger"}
        if self.last_timings:
            out["timings"] = self.last_timings
        return {k: v for k, v in out.items() if v is not None}

    def error(self, status, msg):
        return openai_error(status, msg)

    def stream_error(self, msg, status=503, kind=None):
        err = openai_error(status, msg)["error"]
        if kind:
            err["type"] = kind
        return ["data: " + compact({"error": err})]


KINDS = {"text_delta": "text", "thinking_delta": "thinking", "input_json_delta": "tool_use"}   # delta -> block


class Messages(Answer):
    """Anthropic's Messages API (/v1/messages): content blocks (thinking, text, tool_use) in numbered events.
    After a move the next engine's message_start is left out, its first block joins the cut one if it is of the
    same kind, its block numbers follow on from the first engine's, and blocks it didn't close are closed."""
    path = "/v1/messages"
    limit_keys = ("max_tokens",)

    def __init__(self, body, stream):
        super().__init__(body, stream)
        msgs = list(body.get("messages") or [])
        last = msgs[-1] if msgs and isinstance(msgs[-1], dict) else {}
        self.pre_text, self.pre_thinking, self.pre_other = "", "", False
        if last.get("role") == "assistant":           # the app's own start of the answer
            msgs.pop()
            c = last.get("content")
            for b in ([{"type": "text", "text": c}] if isinstance(c, str) else c if isinstance(c, list) else []):
                t = b.get("type") if isinstance(b, dict) else None
                if t == "text" and isinstance(b.get("text"), str):
                    self.pre_text += b["text"]
                elif t == "thinking" and isinstance(b.get("thinking"), str):
                    self.pre_thinking += b["thinking"]
                else:
                    self.pre_other = True              # e.g. a tool call: can't be joined to a continuation
            if self.pre_other:
                msgs.append(last)
        self.msgs = msgs
        self.start = None           # the first engine's message (message_start)
        self.blocks = []            # our blocks: type, open, text / thinking / json, id, name
        self.map = {}               # the engine now writing: its block number -> ours
        self.cont = None            # our block the next engine's first block continues
        self.stop = {}              # stop_reason and stop_sequence
        self.out_tokens = None
        self._in_tool_block = False
        self._tool_block_idx = None
        self._usage_attempt = None
        self._cache_read = None
        self._cache_create = None

    def ping_bytes(self) -> bytes:
        return b'event: ping\ndata: {"type":"ping"}\n\n'

    def _record_cache_usage(self, u):
        if not isinstance(u, dict):
            return
        if self._usage_attempt is not None and self.attempt != self._usage_attempt:
            return
        if self._usage_attempt is None:
            self._usage_attempt = self.attempt
        cr = u.get("cache_read_input_tokens")
        if isinstance(cr, int) and not isinstance(cr, bool):
            self._cache_read = cr
        cc = u.get("cache_creation_input_tokens")
        if isinstance(cc, int) and not isinstance(cc, bool):
            self._cache_create = cc

    def discard_pending_tool(self):
        super().discard_pending_tool()
        if self._tool_block_idx is not None:
            if not self.tool_committed:
                self.blocks = [b for b in self.blocks if b["type"] != "tool_use"]
            elif self._tool_block_idx < len(self.blocks) and self.blocks[self._tool_block_idx]["open"]:
                self.blocks.pop(self._tool_block_idx)
            self._tool_block_idx = None
        self._in_tool_block = False
        self.map = {}

    def text_of(self, kind):
        return "".join(b.get(kind, "") for b in self.blocks if b["type"] == kind)

    def continue_from(self, req):
        self.discard_pending_tool()
        last = self.blocks[-1] if self.blocks else None
        self.cont = len(self.blocks) - 1 if last and last["open"] and last["type"] in ("text", "thinking") else None
        self.map = {}
        thinking, text = self.text_of("thinking"), self.text_of("text")
        if not (thinking or text):
            return
        # llama-server goes on with the thinking only when the message has no text part, not even an empty one
        if not (thinking or self.pre_thinking):
            content = self.pre_text + text
        else:
            content = [{"type": "thinking", "thinking": self.pre_thinking + thinking, "signature": ""}]
            if text or self.pre_text:
                content.append({"type": "text", "text": self.pre_text + text})
        req["messages"] = self.msgs + [{"role": "assistant", "content": content}]

    def cut(self):
        if self.pre_other and self.blocks:
            return "the model moved while answering after a tool call of the app's own; please retry"
        return super().cut()

    def moved_note(self, where):
        return f": lodger restarted the model on the {where}; continuing the answer"

    @staticmethod
    def event(name, d):
        return f"event: {name}\ndata: {compact(d)}"

    def latest(self, kind):
        """Our newest block of this kind the engine now writing has started or continued (None: none)."""
        mine = [o for o in self.map.values() if self.blocks[o]["type"] == kind]
        return max(mine) if mine else None

    def closing(self, our):
        """Events that close our block `our` (a thinking block gets its empty signature first, as llama-server
        sends it)."""
        b = self.blocks[our]
        b["open"] = False
        out = []
        if b["type"] == "thinking" and not b.get("sig"):
            b["sig"] = True
            out.append(self.event("content_block_delta", {"type": "content_block_delta", "index": our,
                                                          "delta": {"type": "signature_delta", "signature": ""}}))
        return out + [self.event("content_block_stop", {"type": "content_block_stop", "index": our})]

    def _flush_tool_block(self, close=True):
        out = list(self._tool_buf)
        self._tool_buf.clear()
        idx = self._tool_block_idx
        self._in_tool_block = False
        self._tool_block_idx = None
        self.tool_committed = True
        if close and idx is not None and idx < len(self.blocks) and self.blocks[idx]["open"]:
            out += self.closing(idx)
        return out if self.stream else []

    def feed(self, ev):
        if ev.name == ":":
            return [ev.data] if self.stream else []
        d = parse(ev.data)
        kind = ev.name or d.get("type")
        same = [ev.text()] if self.stream else []
        if kind == "error":
            self.done = True
            self._tool_buf.clear()
            if not self.stream:
                self.failure = (500, d if d.get("type") == "error" else anthropic_error(500, error_message(ev.data)))
            return same
        if kind == "message_start":
            msg = d.get("message") if isinstance(d.get("message"), dict) else {}
            if self.start is None:
                self.start = msg
                self._usage_attempt = self.attempt
                self._record_cache_usage(msg.get("usage"))
                return same
            return []                                   # a continuation: the app has its start already
        if kind == "content_block_start":
            i, cb = d.get("index"), d.get("content_block") if isinstance(d.get("content_block"), dict) else {}
            t, out = cb.get("type"), []
            if self.attempt and self.cont is not None and not self.map and self.blocks[self.cont]["type"] == t:
                self.map[i] = self.cont                 # the cut block goes on
                return []
            if self._in_tool_block:
                out += self._flush_tool_block(close=True)
            if self.attempt:
                for j, b in enumerate(self.blocks):
                    if b["open"]:
                        out += self.closing(j)
                self.cont = None
            our = len(self.blocks)
            self.blocks.append({"type": t, "open": True, "id": cb.get("id"), "name": cb.get("name")})
            self.map[i] = our
            if our != i and self.attempt:
                d["index"] = our
                ev_str = self.event(ev.name or kind, d)
            else:
                ev_str = ev.text()
            if t == "tool_use":
                self.tooling = True
                self._in_tool_block = True
                self._tool_block_idx = our
                if self.stream:
                    self._tool_buf.append(ev_str)
                return out if self.stream else []
            out.append(ev_str)
            return out if self.stream else []
        if kind in ("content_block_delta", "content_block_stop"):
            delta = d.get("delta") if isinstance(d.get("delta"), dict) else {}
            if kind == "content_block_stop":
                our = self.map.get(d.get("index"))
                if our is None or not self.blocks[our]["open"]:
                    return same if not self.attempt else []
                self.blocks[our]["open"] = False
            elif delta.get("type") == "signature_delta":
                our = self.map.get(d.get("index"))
                if our is None or self.blocks[our]["type"] != "thinking":
                    our = self.latest("thinking")
                if our is None or not self.blocks[our]["open"]:
                    return same if not self.attempt else []
                b = self.blocks[our]
                b["sig"] = True
                if isinstance(delta.get("signature"), str):
                    b["signature"] = b.get("signature", "") + delta["signature"]
            else:
                our = self.map.get(d.get("index"))
                if our is None or self.blocks[our]["type"] != KINDS.get(delta.get("type")):
                    our = self.latest(KINDS.get(delta.get("type")))
                if our is None:
                    return same if not self.attempt else []
                b = self.blocks[our]
                field = {"text_delta": "text", "thinking_delta": "thinking", "input_json_delta": "partial_json"}.get(
                    delta.get("type"))
                if field and isinstance(delta.get(field), str):
                    name = "json" if field == "partial_json" else field
                    b[name] = b.get(name, "") + delta[field]
                    if field != "partial_json" and delta[field]:
                        self.wrote(text=delta[field] if field == "text" else None,
                                   reasoning=delta[field] if field == "thinking" else None)
            if our != d.get("index") and self.attempt:
                d["index"] = our
                ev_str = self.event(ev.name or kind, d)
            else:
                ev_str = ev.text()
            if self._in_tool_block and our == self._tool_block_idx:
                if kind == "content_block_stop":
                    flushed = self._tool_buf + [ev_str]
                    self._tool_buf = []
                    self._in_tool_block = False
                    self._tool_block_idx = None
                    self.tool_committed = True
                    return flushed if self.stream else []
                if self.stream:
                    self._tool_buf.append(ev_str)
                return []
            return [ev_str] if self.stream else []
        if kind == "message_delta":
            out = []
            if self._in_tool_block:
                out += self._flush_tool_block(close=True)
            if self.attempt:
                for our, b in enumerate(self.blocks):
                    if b["open"]:
                        out += self.closing(our)        # in order, as llama-server closes them
            self.finished = True
            self.stop = d.get("delta") if isinstance(d.get("delta"), dict) else {}
            u = d.get("usage")
            if isinstance(u, dict):
                self._record_cache_usage(u)
                new_u = dict(u)
                changed_u = False
                if self.before and isinstance(u.get("output_tokens"), int):
                    new_u["output_tokens"] = u["output_tokens"] + self.before
                    changed_u = True
                if self._usage_attempt is not None and self.attempt != self._usage_attempt:
                    if self._cache_read is not None:
                        if self._cache_read or "cache_read_input_tokens" in new_u:
                            if new_u.get("cache_read_input_tokens") != self._cache_read:
                                new_u["cache_read_input_tokens"] = self._cache_read
                                changed_u = True
                    elif "cache_read_input_tokens" in new_u:
                        new_u.pop("cache_read_input_tokens", None)
                        changed_u = True
                    if self._cache_create is not None:
                        if self._cache_create or "cache_creation_input_tokens" in new_u:
                            if new_u.get("cache_creation_input_tokens") != self._cache_create:
                                new_u["cache_creation_input_tokens"] = self._cache_create
                                changed_u = True
                    elif "cache_creation_input_tokens" in new_u:
                        new_u.pop("cache_creation_input_tokens", None)
                        changed_u = True
                self.out_tokens = new_u.get("output_tokens")
                if changed_u:
                    d["usage"] = new_u
                    return (out + [self.event(ev.name or kind, d)]) if self.stream else []
            else:
                self.out_tokens = None
            return (out + same) if self.stream else []
        if kind == "message_stop":
            self.done = True
        return same

    def close(self, entry_name, why=None):
        if self.done:
            return []
        self.done = True
        out = []
        if self._in_tool_block:
            out += self._flush_tool_block(close=True)
        if not self.finished:
            for our, b in enumerate(self.blocks):
                if b["open"]:
                    out += self.closing(our)
            self.stop = {"stop_reason": "max_tokens" if why == "length" else "end_turn", "stop_sequence": None}
            self.out_tokens = self.pieces
            out.append(self.event("message_delta", {"type": "message_delta", "delta": self.stop,
                                                    "usage": {"output_tokens": self.pieces}}))
        out.append(self.event("message_stop", {"type": "message_stop"}))
        return out if self.stream else []

    def whole(self, entry_name):
        start = self.start or {}
        content = []
        for b in self.blocks:
            if b["type"] == "thinking":
                content.append({"type": "thinking", "thinking": b.get("thinking", ""),
                                "signature": b.get("signature", "")})
            elif b["type"] == "text":
                content.append({"type": "text", "text": b.get("text", "")})
            elif b["type"] == "tool_use":
                try:
                    args = json.loads(b.get("json") or "{}")
                except ValueError:
                    args = {}
                content.append({"type": "tool_use", "id": b.get("id"), "name": b.get("name"),
                                "input": args if isinstance(args, dict) else {}})
        usage = dict(start.get("usage") or {})
        usage["output_tokens"] = self.out_tokens if self.out_tokens is not None else self.pieces
        if self._cache_read is not None:
            usage["cache_read_input_tokens"] = self._cache_read
        if self._cache_create is not None:
            usage["cache_creation_input_tokens"] = self._cache_create
        return {"id": start.get("id") or "msg_lodger", "type": "message", "role": "assistant", "content": content,
                "model": start.get("model") or entry_name, "stop_reason": self.stop.get("stop_reason") or "max_tokens",
                "stop_sequence": self.stop.get("stop_sequence"), "usage": usage}

    def error(self, status, msg):
        return anthropic_error(status, msg)

    def stream_error(self, msg, status=503, kind=None):
        d = anthropic_error(status, msg)
        if kind:
            d["error"]["type"] = kind
        return [self.event("error", d)]


DELTAS = {"response.output_text.delta": "message", "response.reasoning_text.delta": "reasoning",
          "response.function_call_arguments.delta": "function_call"}   # delta event -> item type


class Responses(Answer):
    """OpenAI's Responses API (/v1/responses): output items (reasoning, message, function_call) in events named
    response.*. After a move the next engine's response.created/in_progress are left out, its first item joins
    the cut one if it is of the same kind (its ids and numbers become ours), and the closing events carry the
    whole answer's text."""
    path = "/v1/responses"
    limit_keys = ("max_output_tokens",)

    def __init__(self, body, stream):
        super().__init__(body, stream)
        inp = body.get("input")
        items = [{"type": "message", "role": "user", "content": inp}] if isinstance(inp, str) else \
            list(inp) if isinstance(inp, list) else []
        last = items[-1] if items and isinstance(items[-1], dict) else {}
        self.pre_text = ""
        if last.get("role") == "assistant" and last.get("type", "message") == "message":
            c = last.get("content")
            parts = [{"type": "output_text", "text": c}] if isinstance(c, str) else c if isinstance(c, list) else []
            if all(isinstance(p, dict) and p.get("type") in ("output_text", "input_text")
                   and isinstance(p.get("text"), str) for p in parts):
                items.pop()                             # the app's own start of the answer: continued, not repeated
                self.pre_text = "".join(p["text"] for p in parts)
        self.items = items
        self.resp = None            # the first engine's response (id, ...)
        self.out = []               # our output items: type, id, text, done, and the engine's item fields
        self.map = {}               # the engine now writing: its output_index -> ours
        self.ids = {}               # ... its item ids -> ours
        self.cont = None
        self.completed = None
        self.opened = set()         # response.created / in_progress passed on (once, from whichever engine)
        self.seq = 0
        self._in_tool_item = False
        self._tool_item_idx = None
        self._tool_seq = 0

    count_path = "/v1/responses/input_tokens"

    def counting(self):
        return None if self.done or self.input_tokens is not None else self.count_path

    def discard_pending_tool(self):
        if self._tool_buf:
            self.seq = self._tool_seq
            self._tool_buf.clear()
        if self._tool_item_idx is not None:
            if not self.tool_committed:
                self.out = [o for o in self.out if o["type"] != "function_call"]
            elif self._tool_item_idx < len(self.out) and not self.out[self._tool_item_idx]["done"]:
                self.out.pop(self._tool_item_idx)
            self._tool_item_idx = None
        self._in_tool_item = False
        if not self.tool_committed:
            self.tooling = False
        self.map, self.ids = {}, {}

    def _flush_tool_item(self, close=True):
        out = list(self._tool_buf)
        self._tool_buf.clear()
        idx = self._tool_item_idx
        self._in_tool_item = False
        self._tool_item_idx = None
        self.tool_committed = True
        if close and idx is not None and idx < len(self.out) and not self.out[idx]["done"]:
            out += self.finishing(idx)
        return out if self.stream else []

    def continue_from(self, req):
        self.discard_pending_tool()
        last = self.out[-1] if self.out else None
        self.cont = len(self.out) - 1 if last and not last["done"] and last["type"] in ("reasoning", "message") else None
        self.map, self.ids = {}, {}
        reasoning = "".join(o["text"] for o in self.out if o["type"] == "reasoning")
        text = "".join(o["text"] for o in self.out if o["type"] == "message")
        if not (reasoning or text):
            return
        extra = []
        if reasoning:
            extra.append({"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": reasoning}]})
        if text or self.pre_text:               # an empty one would make llama-server end the reasoning
            extra.append({"type": "message", "role": "assistant",
                          "content": [{"type": "output_text", "text": self.pre_text + text}]})
        req["input"] = self.items + extra

    def moved_note(self, where):
        return f": lodger restarted the model on the {where}; continuing the answer"

    @staticmethod
    def event(name, d):
        return f"event: {name}\ndata: {compact(d)}"

    def next_seq(self):
        s = self.seq
        self.seq += 1
        return s

    def seq_event(self, name, d):
        return self.event(name, dict(d, sequence_number=self.next_seq()))

    def pass_through(self, ev, d):
        s = d.get("sequence_number")
        if isinstance(s, int) and not isinstance(s, bool):
            self.seq = max(self.seq + 1, s + 1)
        else:
            self.seq += 1
        return [ev.text()] if self.stream else []

    def full(self, o):
        """Our item `o` as a finished output item, with all of its text."""
        item = dict(o["item"])
        item["id"], item["status"] = o["id"], "completed"
        if o["type"] == "reasoning":
            item["content"] = [{"text": o["text"], "type": "reasoning_text"}]
        elif o["type"] == "message":
            item["content"] = [{"type": "output_text", "annotations": [], "logprobs": [], "text": o["text"]}]
        elif o["type"] == "function_call":
            item["arguments"] = o["text"]
        return item

    def finishing(self, our):
        """The closing events of our item `our` (as llama-server sends them at the end)."""
        o = self.out[our]
        o["done"] = True
        out = []
        if o["type"] == "reasoning":
            if not o.get("text_done"):
                o["text_done"] = True
                out.append(self.seq_event("response.reasoning_text.done", {
                    "type": "response.reasoning_text.done", "item_id": o["id"], "output_index": our,
                    "content_index": 0, "text": o["text"]}))
            if o.get("part") and not o.get("part_done"):
                o["part_done"] = True
                out.append(self.seq_event("response.content_part.done", {
                    "type": "response.content_part.done", "item_id": o["id"], "output_index": our,
                    "content_index": 0, "part": {"type": "reasoning_text", "text": o["text"]}}))
        elif o["type"] == "message":
            part = {"type": "output_text", "annotations": [], "logprobs": [], "text": o["text"]}
            if not o.get("text_done"):
                o["text_done"] = True
                out.append(self.seq_event("response.output_text.done", {
                    "type": "response.output_text.done", "item_id": o["id"], "output_index": our,
                    "content_index": 0, "text": o["text"]}))
            if o.get("part") and not o.get("part_done"):
                o["part_done"] = True
                out.append(self.seq_event("response.content_part.done", {
                    "type": "response.content_part.done", "item_id": o["id"], "output_index": our,
                    "content_index": 0, "part": part}))
        elif o["type"] == "function_call":
            if not o.get("text_done"):
                o["text_done"] = True
                out.append(self.seq_event("response.function_call_arguments.done", {
                    "type": "response.function_call_arguments.done", "item_id": o["id"], "output_index": our,
                    "arguments": o["text"]}))
        out.append(self.seq_event("response.output_item.done", {"type": "response.output_item.done",
                                                                "output_index": our, "item": self.full(o)}))
        return out

    def ours(self, d, t=None):
        """Our item for an event of the engine now writing: by its output_index, else by its item id, else (after a
        move) its newest item of type `t`. None: no such item."""
        def fits(o):
            return o is not None and (not t or self.out[o]["type"] == t)
        our = self.map.get(d.get("output_index"))
        if not fits(our):
            iid = self.ids.get(d.get("item_id"), d.get("item_id"))
            our = next((o for o in self.map.values() if iid and self.out[o]["id"] == iid), None)
        if not fits(our) and self.attempt and t:
            mine = [o for o in self.map.values() if self.out[o]["type"] == t]
            our = max(mine) if mine else None
        return our if fits(our) else None

    def feed(self, ev):
        if ev.name == ":":
            return [ev.data] if self.stream else []
        d = parse(ev.data)
        kind = ev.name or d.get("type")
        same = [ev.text()] if self.stream else []
        if kind == "error" or (d.get("error") is not None and not ev.name):
            self.done = True
            if self._tool_buf:
                self.seq = self._tool_seq
                self._tool_buf.clear()
            self._in_tool_item = False
            self._tool_item_idx = None
            if not self.stream:
                self.failure = (500, openai_error(500, error_message(ev.data)))
            return same
        if kind in ("response.created", "response.in_progress"):
            if self.resp is None and isinstance(d.get("response"), dict):
                self.resp = d["response"]
            if kind in self.opened:
                return []                               # a continuation: the app has its start already
            self.opened.add(kind)
            return ([self.seq_event(kind, d)] if self.stream else []) if self.attempt else self.pass_through(ev, d)
        changed = bool(self.attempt)
        if kind == "response.output_item.added":
            item = d.get("item") if isinstance(d.get("item"), dict) else {}
            t = item.get("type")
            if self.cont is not None and not self.map and self.out[self.cont]["type"] == t:
                self.map[d.get("output_index")] = self.cont
                self.ids[item.get("id")] = self.out[self.cont]["id"]
                return []                               # the cut item goes on
            out = []
            if self._in_tool_item:
                out += self._flush_tool_item(close=True)
            if self.attempt:
                for j, o in enumerate(self.out):
                    if not o["done"]:
                        out += self.finishing(j)
                self.cont = None
            our = len(self.out)
            self.out.append({"type": t, "id": item.get("id"), "text": "", "done": False, "item": item})
            self.map[d.get("output_index")] = our
            if t == "function_call":
                self.tooling = True
                self.out[our]["text"] = item.get("arguments") or ""
                self._in_tool_item = True
                self._tool_item_idx = our
                self._tool_seq = self.seq
            d["output_index"] = our
            if not self.stream:
                return []
            if t == "function_call":
                ev_list = [self.seq_event(ev.name or kind, d)] if changed else self.pass_through(ev, d)
                self._tool_buf.extend(ev_list)
                return out
            return (out + [self.seq_event(ev.name or kind, d)]) if changed else (out + self.pass_through(ev, d))
        elif kind == "response.content_part.added":
            our = self.ours(d)
            if our is None:
                return [] if self.attempt else self.pass_through(ev, d)
            if self.attempt and our == self.cont and (self.out[our].get("part") or self.out[our]["type"] == "reasoning"):
                return []
            self.out[our]["part"] = True
            d["output_index"], d["item_id"] = our, self.out[our]["id"]
        elif kind in DELTAS:
            our = self.ours(d, DELTAS[kind])
            if our is None:
                return [] if self.attempt else self.pass_through(ev, d)
            delta = d.get("delta") if isinstance(d.get("delta"), str) else ""
            self.out[our]["text"] += delta
            if delta and kind != "response.function_call_arguments.delta":
                self.wrote(text=delta if kind == "response.output_text.delta" else None,
                           reasoning=delta if kind == "response.reasoning_text.delta" else None)
            d["output_index"], d["item_id"] = our, self.out[our]["id"]
            if self._in_tool_item and our == self._tool_item_idx:
                if not self.stream:
                    return []
                ev_list = [self.seq_event(ev.name or kind, d)] if changed else self.pass_through(ev, d)
                self._tool_buf.extend(ev_list)
                return []
        elif kind in ("response.output_text.done", "response.reasoning_text.done", "response.content_part.done",
                      "response.output_item.done", "response.function_call_arguments.done"):
            our = self.ours(d)
            item_obj = d.get("item") if isinstance(d.get("item"), dict) else {}
            if self._in_tool_item and kind == "response.function_call_arguments.done":
                if not self.attempt:
                    if our is None:
                        our = self._tool_item_idx
                    self.out[our]["text_done"] = True
                    if self.stream:
                        self._tool_buf.extend(self.pass_through(ev, d))
                return []
            if self._in_tool_item and kind == "response.output_item.done":
                idx = self._tool_item_idx
                is_fc = (our == idx or item_obj.get("type") == "function_call"
                         or (item_obj.get("id") and self.ids.get(item_obj.get("id"), item_obj.get("id")) == self.out[idx]["id"]))
                if is_fc:
                    if not self.attempt:
                        self.out[idx]["done"] = True
                        flushed = self._tool_buf + (self.pass_through(ev, d) if self.stream else [])
                        self._tool_buf = []
                        self._in_tool_item = False
                        self._tool_item_idx = None
                        self.tool_committed = True
                        return flushed if self.stream else []
                    return self._flush_tool_item(close=True)
            if self.attempt:
                # after a move lodger finishes the items itself (at response.completed / next item): the engine
                # numbers its closing events counting the reasoning it was given, not the items it streamed
                return []
            if our is not None:
                if kind in ("response.output_text.done", "response.reasoning_text.done",
                            "response.function_call_arguments.done"):
                    self.out[our]["text_done"] = True
                elif kind == "response.content_part.done":
                    self.out[our]["part_done"] = True
                elif kind == "response.output_item.done":
                    self.out[our]["done"] = True
            return self.pass_through(ev, d)
        elif kind == "response.failed":
            self.finished = self.done = True
            if self._tool_buf:
                self.seq = self._tool_seq
                self._tool_buf.clear()
            self._in_tool_item = False
            self._tool_item_idx = None
            if not self.stream:
                self.failure = (500, openai_error(500, error_event(ev) or "response failed"))
                return []
            if self.attempt:
                r = dict(d["response"]) if isinstance(d.get("response"), dict) else {}
                if self.resp and self.resp.get("id"):
                    r["id"] = self.resp["id"]
                d["response"] = r
                return [self.seq_event(ev.name or kind, d)]
            return self.pass_through(ev, d)
        elif kind in ("response.completed", "response.incomplete"):
            self.finished = self.done = True
            if not self.attempt:
                self.completed = d.get("response") if isinstance(d.get("response"), dict) else {}
                out = self._flush_tool_item(close=False) if self._in_tool_item else []
                return (out + self.pass_through(ev, d)) if self.stream else []
            out = self._flush_tool_item(close=True) if self._in_tool_item else []
            for our, o in enumerate(self.out):
                if not o["done"]:
                    out += self.finishing(our)          # items the next engine didn't finish
            r = dict(d.get("response") or {})
            if self.resp and self.resp.get("id"):
                r["id"] = self.resp["id"]
            r["output"] = [self.full(o) for o in self.out]
            r["usage"] = self.usage(r.get("usage"), "input_tokens", "output_tokens")
            if self.before and isinstance(d.get("timings"), dict):
                d["timings"] = self.timings(d["timings"])
            d["response"] = r
            self.completed = r
            return (out + [self.seq_event(ev.name or kind, d)]) if self.stream else []
        else:
            if not self.attempt:
                return self.pass_through(ev, d)
            if (isinstance(d.get("sequence_number"), int) and not isinstance(d.get("sequence_number"), bool)) \
                    or (isinstance(kind, str) and kind.startswith("response.")):
                return [self.seq_event(ev.name or kind, d)] if self.stream else []
            return same
        if not self.stream:
            return []
        return [self.seq_event(ev.name or kind, d)] if changed else self.pass_through(ev, d)

    def close(self, entry_name, why=None):
        if self.done:
            return []
        self.done = True
        out = self._flush_tool_item(close=True) if self._in_tool_item else []
        for our, o in enumerate(self.out):
            if not o["done"]:
                out += self.finishing(our)
        r = {"id": (self.resp or {}).get("id") or "resp_lodger", "object": "response", "created_at": int(self.t0),
             "status": "incomplete" if why == "length" else "completed", "model": entry_name,
             "output": [self.full(o) for o in self.out]}
        if self.input_tokens is not None:                   # never a made-up count
            r["usage"] = {"input_tokens": self.input_tokens, "output_tokens": self.pieces,
                          "total_tokens": self.input_tokens + self.pieces}
        if why == "length":
            r["incomplete_details"] = {"reason": "max_output_tokens"}
        self.completed = r
        ev_name = "response.incomplete" if why == "length" else "response.completed"
        out.append(self.seq_event(ev_name, {"type": ev_name, "response": r}))
        return out if self.stream else []

    def whole(self, entry_name):
        r = dict(self.completed or {"id": (self.resp or {}).get("id") or "resp_lodger", "object": "response",
                                     "created_at": int(self.t0), "status": "completed", "model": entry_name,
                                     "output": [self.full(o) for o in self.out]})
        r.setdefault("completed_at", r.get("created_at"))
        return r

    def error(self, status, msg):
        return openai_error(status, msg)

    def stream_error(self, msg, status=503, kind=None):
        if self._tool_buf:
            self.seq = self._tool_seq
            self._tool_buf.clear()
        code = kind or (OPENAI_TYPES.get(status, "server_error") if status != 503 else "server_error")
        return [self.seq_event("response.failed", {"type": "response.failed", "response": {
            "id": (self.resp or {}).get("id") or "resp_lodger", "object": "response", "status": "failed",
            "error": {"code": code, "message": msg}}})]
