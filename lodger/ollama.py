"""Ollama's API (https://github.com/ollama/ollama/blob/main/docs/api.md) in front of lodger, for apps that only
speak it (Raycast, Home Assistant, Open WebUI's Ollama mode, editor plugins). `lodger serve --ollama` answers it
on 127.0.0.1:11434; serve.py's handler does the work, so answers still continue after a move. This file only
translates: Ollama requests to the OpenAI-style ones llama-server knows, and its answers back.

Not here: pull, push, create, copy, delete (lodger serves the GGUF files in models.toml) and the model's
context (`num_ctx`: lodger decides it). `keep_alive` is ignored too: lodger loads and unloads models itself."""
import base64
import binascii
import datetime
import hashlib
import json
import math
import os
import re
import threading
import time

from .model import header, parts, read_gguf

VERSION = "0.12.0"          # the Ollama version lodger answers like (apps check it before using newer fields)
FOREVER = "2318-01-01T00:00:00Z"
UNSUPPORTED = ("/api/pull", "/api/push", "/api/create", "/api/copy", "/api/delete", "/api/blobs/")
# Ollama's options that llama-server knows (most by the same name); the others (num_ctx, num_gpu, num_thread,
# num_batch, use_mmap, ...) are lodger's to decide and are ignored
OPTIONS = {"num_predict": "max_tokens", "num_keep": "n_keep", "temperature": "temperature", "top_k": "top_k",
           "top_p": "top_p", "min_p": "min_p", "typical_p": "typical_p", "seed": "seed", "stop": "stop",
           "repeat_penalty": "repeat_penalty", "repeat_last_n": "repeat_last_n",
           "presence_penalty": "presence_penalty", "frequency_penalty": "frequency_penalty",
           "mirostat": "mirostat", "mirostat_tau": "mirostat_tau", "mirostat_eta": "mirostat_eta"}
# llama.cpp's file types (llama.h), shown as Ollama's quantization_level
FILE_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S",
              12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
              19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL",
              26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
              36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE"}


def now(t=None):
    """Ollama's time stamps: RFC 3339 in UTC."""
    t = datetime.datetime.fromtimestamp(time.time() if t is None else t, datetime.timezone.utc)
    return t.isoformat(timespec="microseconds").replace("+00:00", "Z")


def tagged(name):
    """A model's name as Ollama shows it (name:tag; lodger's models have only `latest`)."""
    return name if ":" in name else name + ":latest"


def plain(name):
    """The lodger model an Ollama name means: "qwen:latest" is "qwen"."""
    return name[:-len(":latest")] if isinstance(name, str) and name.endswith(":latest") else name


_files = {}
_cache_lock = threading.Lock()


def file_info(entry):
    """(size, modified, header settings) of a model's file(s), read once per change of the file."""
    try:
        paths = parts(entry.path)
        st = [os.stat(p) for p in paths]
    except (OSError, SystemExit):
        return 0, 0, {}
    key = tuple((p, s.st_mtime_ns, s.st_size) for p, s in zip(paths, st))
    with _cache_lock:
        hit = _files.get(entry.path)
        if hit and hit[0] == key:
            return hit[1]
    info = (sum(s.st_size for s in st), max(s.st_mtime for s in st), header(entry.path))
    with _cache_lock:
        hit = _files.get(entry.path)
        if hit and hit[0] == key:
            return hit[1]
        if len(_files) >= 64:
            _files.clear()
        _files[entry.path] = (key, info)
        return info


_QUANT = re.compile(
    r"(?<![A-Z0-9])(IQ[1-4]_(?:XXS|XS|NL|S|M)|Q[1-8]_K_(?:XL|XXS|XS|S|M|L)|"
    r"Q[1-8]_[01K]|TQ[12]_0|MXFP4(?:_MOE)?|NVFP4|BF16|F16|F32)(?![A-Z0-9])"
)


def details(entry):
    size, _, h = file_info(entry)
    arch = h.get("general.architecture") or ""
    quant = FILE_TYPES.get(h.get("general.file_type"), "")
    if not quant:
        up = os.path.basename(entry.path).upper()
        m = _QUANT.search(up)
        quant = m.group(1) if m else next((q for q in sorted(FILE_TYPES.values(), key=len, reverse=True) if q in up), "")
    return {"parent_model": "", "format": "gguf", "family": arch, "families": [arch] if arch else None,
            "parameter_size": h.get("general.size_label") or "", "quantization_level": quant}


def digest(entry):
    """A stable id for the file (Ollama's is the content's sha256; hashing gigabytes per listing is too slow)."""
    size, mtime, _ = file_info(entry)
    return hashlib.sha256(f"{entry.path}\0{size}\0{mtime}".encode()).hexdigest()


def listed(entry):
    size, mtime, _ = file_info(entry)
    return {"name": tagged(entry.name), "model": tagged(entry.name), "modified_at": now(mtime), "size": size,
            "digest": digest(entry), "details": details(entry)}


_templates = {}
_TOOL_TEMPLATE = re.compile(
    r"\b(?:tools|tool_calls?|tool_use|available_tools|builtin_tools|function_calls?)\b",
    re.IGNORECASE,
)


def _chat_template(entry):
    """The model's chat template text, or None when unavailable/unreadable (cached by file mtime+size)."""
    tpl = getattr(entry, "chat_template", None)
    if isinstance(tpl, str) and tpl.strip():
        return tpl
    s = entry.settings if isinstance(getattr(entry, "settings", None), dict) else {}
    tfile = s.get("chat-template-file")
    if isinstance(tfile, str) and os.path.isfile(tfile):
        try:
            with open(tfile, encoding="utf-8", errors="replace") as f:
                text = f.read()
            if text.strip():
                return text
        except OSError:
            pass
    path = getattr(entry, "path", None)
    if not isinstance(path, str) or not path:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (path, st.st_mtime_ns, st.st_size)
    with _cache_lock:
        hit = _templates.get(path)
        if hit and hit[0] == key:
            return hit[1]
    found = None
    try:
        kv, _ = read_gguf(path)
        tpls = [v for k, v in kv.items()
                if (k == "tokenizer.chat_template" or k.startswith("tokenizer.chat_template."))
                and isinstance(v, str) and v.strip()]
        if tpls:
            found = "\n".join(tpls)
        elif any(k.startswith("tokenizer.chat_template.tool") for k in kv):
            found = "tool_use"
    except (OSError, ValueError, SystemExit):
        found = None
    with _cache_lock:
        hit = _templates.get(path)
        if hit and hit[0] == key:
            return hit[1]
        if len(_templates) >= 64:
            _templates.clear()
        _templates[path] = (key, found)
        return found


def _supports_tools(entry):
    tpl = _chat_template(entry)
    if tpl is None:
        return True
    return bool(_TOOL_TEMPLATE.search(tpl))


def capabilities(entry):
    s = entry.settings if isinstance(getattr(entry, "settings", None), dict) else {}
    if s.get("embedding") or s.get("embeddings"):
        return ["embedding"]
    return (["completion"] + (["tools"] if _supports_tools(entry) else [])
            + (["thinking"] if entry.reasoning else [])
            + (["vision"] if s.get("mmproj") else []))


def show(entry):
    """POST /api/show. The context is lodger's (what apps may send), not the one the model was trained for."""
    _, mtime, h = file_info(entry)
    arch = h.get("general.architecture") or "unknown"
    info = {k: v for k, v in h.items() if not (isinstance(v, float) and not math.isfinite(v))}   # JSON has no NaN
    info["general.architecture"] = arch
    if entry.ctx:                                # not decided yet just after lodger started
        info[f"{arch}.context_length"] = entry.ctx
    return {"modelfile": f"# served by lodger from {entry.path}\nFROM {entry.path}\n",
            "parameters": f"num_ctx {entry.ctx}" if entry.ctx else "", "template": "",
            "details": details(entry), "model_info": info, "capabilities": capabilities(entry),
            "modified_at": now(mtime)}


def running(entry, vram, expires):
    """One model in GET /api/ps. `expires` is a wall-clock Unix epoch timestamp (seconds) or None."""
    out = {**listed(entry), "expires_at": now(expires) if expires else FOREVER, "size_vram": vram}
    if entry.ctx:
        out["context_length"] = entry.ctx
    return out


def image_url(item):
    """Validate an Ollama image string (data URI or base64) and return a data URI with sniffed MIME type."""
    if item.startswith("data:"):
        return item
    b64 = "".join(item.split())
    if not b64:
        raise ValueError("'images' must contain valid base64 image data")
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("'images' must contain valid base64 image data") from None
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif raw.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif raw.startswith((b"GIF87a", b"GIF89a")):
        mime = "image/gif"
    elif len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        raise ValueError("'images' must contain PNG, JPEG, GIF or WebP images")
    return f"data:{mime};base64,{b64}"


def message(m, ids):
    """One Ollama chat message as llama-server wants it. Ollama's tool calls carry no ids, and some chat templates
    want them (Mistral's: 9 letters or digits): `ids` keeps a count and the (id, name) pairs of the last assistant
    message's calls, matched to the tool answers that follow by tool_name first, then FIFO."""
    if not isinstance(m, dict):
        raise ValueError("each message must be an object")
    content = m.get("content") or ""
    if not isinstance(content, str):
        raise ValueError("a message's 'content' must be text")
    out = {"role": m.get("role") or "user", "content": content}
    images = m.get("images") or []
    if not isinstance(images, list) or not all(isinstance(i, str) for i in images):
        raise ValueError("'images' must be a list of base64 texts")
    if images:
        out["content"] = [{"type": "text", "text": content}] + [
            {"type": "image_url", "image_url": {"url": image_url(i)}}
            for i in images]
    if out["role"] == "assistant":
        if m.get("thinking"):
            out["reasoning_content"] = m["thinking"]
        calls = m.get("tool_calls") or []
        if not isinstance(calls, list):
            raise ValueError("'tool_calls' must be a list")
        ids["last"] = []
        if calls:
            out["tool_calls"] = []
            for c in calls:
                c = c if isinstance(c, dict) else {}
                f = c.get("function") if isinstance(c.get("function"), dict) else {}
                args = f.get("arguments", {})
                ids["n"] = ids.get("n", 0) + 1
                cid = c.get("id") or f"{ids['n']:09d}"
                fname = f.get("name") or ""
                ids["last"].append((cid, fname))
                out["tool_calls"].append({"id": cid, "type": "function", "function": {
                    "name": fname, "arguments": args if isinstance(args, str) else json.dumps(args or {})}})
    elif out["role"] == "tool":
        last = ids.get("last") or []
        tname = m.get("tool_name") or m.get("name")
        if m.get("tool_call_id"):
            cid = m["tool_call_id"]
            for idx, (pid, _) in enumerate(last):
                if pid == cid:
                    last.pop(idx)
                    break
        elif tname:
            idx = next((i for i, (_, pname) in enumerate(last) if pname == tname), None)
            cid = last.pop(idx)[0] if idx is not None else (last.pop(0)[0] if last else None)
        else:
            cid = last.pop(0)[0] if last else None
        if cid:
            out["tool_call_id"] = cid
        if tname:
            out["name"] = tname
    return out


def sampling(body, req, chat=True, predict_key="max_tokens"):
    """Ollama's options, format and think, as llama-server fields in `req`."""
    opts = body.get("options") or {}
    if not isinstance(opts, dict):
        raise ValueError("'options' must be an object")
    for k, v in opts.items():
        if k not in OPTIONS or v is None:
            continue
        if k == "num_predict":
            if isinstance(v, int) and not isinstance(v, bool) and v > 0:   # -1, -2: as long as it takes
                req[predict_key] = v
        elif k == "stop":
            req["stop"] = [v] if isinstance(v, str) else v
        else:
            req[OPTIONS[k]] = v
    fmt = body.get("format")
    if fmt == "json":
        if chat:
            req["response_format"] = {"type": "json_object"}
        else:
            req["json_schema"] = {"type": "object"}
    elif isinstance(fmt, dict):
        if chat:
            req["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": fmt}}
        else:
            req["json_schema"] = fmt
    elif fmt not in (None, ""):
        raise ValueError("'format' must be \"json\" or a JSON schema")
    think = body.get("think")
    if chat and isinstance(think, bool):
        req["chat_template_kwargs"] = {"enable_thinking": think}
        if not think:
            req["reasoning_budget"] = 0
    elif chat and isinstance(think, str) and think:
        req["reasoning_effort"] = think                  # "low", "medium", "high"
    return req


def request(path, body, name):
    """(llama-server path, OpenAI-style request, Answer) for an Ollama request; the request is None when it
    only asks for the model to be loaded (an empty prompt). Raises ValueError for a request that's wrong."""
    model = body.get("model") or tagged(name)
    if path in ("/api/embed", "/api/embeddings"):
        inp = body.get("input") if path == "/api/embed" else body.get("prompt")
        if inp is None and path == "/api/embed":
            return "/v1/embeddings", None, Answer("embed", model)       # Ollama's way to load the model
        if isinstance(inp, list):
            inp = [i.get("text", "") if isinstance(i, dict) else i for i in inp]
        if not (isinstance(inp, str) or isinstance(inp, list) and all(isinstance(i, str) for i in inp)):
            raise ValueError("'input' must be text or a list of texts" if path == "/api/embed" else
                             "'prompt' must be text")
        req = {"model": name, "input": inp}
        if path == "/api/embed":
            dims = body.get("dimensions")
            if dims is not None:
                if isinstance(dims, bool) or not isinstance(dims, int) or dims <= 0:
                    raise ValueError("'dimensions' must be a positive integer")
                req["dimensions"] = dims
            trunc = body.get("truncate")
            if trunc is not None:
                if not isinstance(trunc, bool):
                    raise ValueError("'truncate' must be true or false")
                req["truncate"] = trunc
        return "/v1/embeddings", req, Answer(path[5:], model)
    stream = True if body.get("stream") is None else body["stream"]
    if not isinstance(stream, bool):
        raise ValueError("'stream' must be true or false")
    req = {"model": name, "stream": stream}
    if stream:
        req["stream_options"] = {"include_usage": True}
    if path == "/api/chat":
        msgs = body.get("messages") or []
        if not isinstance(msgs, list):
            raise ValueError("'messages' must be a list")
        tools = body.get("tools")
        if tools is not None and not isinstance(tools, list):
            raise ValueError("'tools' must be a list")
        ids = {}
        req["messages"] = [message(m, ids) for m in msgs]
        if tools:
            req["tools"] = tools
        return "/v1/chat/completions", sampling(body, req) if msgs else None, Answer("chat", model)
    prompt, suffix, system = body.get("prompt") or "", body.get("suffix") or "", body.get("system") or ""
    images = body.get("images") or []
    if not all(isinstance(v, str) for v in (prompt, suffix, system)):
        raise ValueError("'prompt', 'suffix' and 'system' must be text")
    if not isinstance(images, list) or not all(isinstance(i, str) for i in images):
        raise ValueError("'images' must be a list of base64 texts")
    if not (prompt or suffix or images):
        return "/v1/chat/completions", None, Answer("generate", model)
    if suffix:                                  # fill in the middle (code models)
        req.update(input_prefix=prompt, input_suffix=suffix, prompt="")
        return "/infill", sampling(body, req, chat=False, predict_key="n_predict"), Answer("generate", model)
    if body.get("raw"):                         # the app wrote the whole prompt, template and all
        req["prompt"] = prompt
        if images:
            for i in images:
                image_url(i)
            req["images"] = images
        return "/v1/completions", sampling(body, req, chat=False), Answer("generate", model)
    req["messages"] = ([{"role": "system", "content": system}] if system else []) + [
        message({"role": "user", "content": prompt, "images": images}, {})]
    return "/v1/chat/completions", sampling(body, req), Answer("generate", model)


def error_text(data, depth=0):
    """The message in an error answer from llama-server (or the text itself; lodger may have wrapped one)."""
    try:
        d = json.loads(data)
    except ValueError:
        return data.decode(errors="replace") if isinstance(data, bytes) else str(data)
    e = d.get("error", d) if isinstance(d, dict) else d
    msg = str(e.get("message", e) if isinstance(e, dict) else e)
    return error_text(msg, 1) if not depth and msg.lstrip().startswith("{") else msg


def arguments(a):
    """A tool call's arguments as Ollama gives them: an object (llama-server writes JSON text)."""
    if a is None:
        return {}
    if isinstance(a, str):
        try:
            v = json.loads(a or "{}")
            return v if isinstance(v, dict) else a
        except ValueError:
            return a
    return a


class Answer:
    """One answer in Ollama's shape: kind is "chat", "generate", "embed" or "embeddings". feed() takes the
    engine's stream line by line (as lodger passes it on) and gives the NDJSON objects for the app; whole()
    turns a whole answer around. Thinking is passed on even after think: false (a model whose template can't
    turn it off still thinks, and its answer comes after that)."""

    def __init__(self, kind, model):
        self.kind, self.model = kind, model
        self.t0, self.t_loaded, self.first, self.count = time.monotonic(), None, None, 0
        self.calls, self.reason, self.timings, self.usage = {}, None, {}, {}
        self.ended = False
        self.tool_committed = False

    def ping_bytes(self) -> bytes:
        """NDJSON has no comment syntax; keep-alive bytes are empty."""
        return b""

    def mark_loaded(self):
        """Record when the model engine finished loading/switching, before prompt evaluation begins."""
        if self.t_loaded is None:
            self.t_loaded = time.monotonic()

    def discard_pending_tool(self):
        """Drop buffered, unemitted tool calls so a resumed engine can emit them cleanly."""
        if not self.tool_committed:
            self.calls.clear()

    def cut(self):
        """Why the answer can't be continued after a move (None: buffered tool calls weren't emitted yet)."""
        if self.tool_committed:
            return "the model moved while writing a tool call; please retry"
        return None

    def piece(self, text="", thinking="", calls=None, done=False):
        out = {"model": self.model, "created_at": now()}
        if self.kind == "chat":
            out["message"] = {"role": "assistant", "content": text}
            if thinking:
                out["message"]["thinking"] = thinking
            if calls:
                out["message"]["tool_calls"] = calls
        else:
            out["response"] = text
            if thinking:
                out["thinking"] = thinking
        out["done"] = done
        return out

    def stats(self):
        t, u, end = self.timings, self.usage, time.monotonic()
        load_end = self.t_loaded if self.t_loaded is not None else self.t0
        load_ns = max(0, int((self.t_loaded - self.t0) * 1e9)) if self.t_loaded is not None else 0
        first = self.first if self.first is not None else end
        n = int(t.get("predicted_n") or u.get("completion_tokens") or 0)
        return {"total_duration": max(0, int((end - self.t0) * 1e9)), "load_duration": load_ns,
                "prompt_eval_count": int(t.get("prompt_n") or u.get("prompt_tokens") or 0),
                "prompt_eval_duration": int(t["prompt_ms"] * 1e6 if t.get("prompt_ms")
                                            else max(0, (first - load_end) * 1e9)),
                "eval_count": max(self.count, n),
                # after a move the engine's own numbers cover only the last part
                "eval_duration": int(t["predicted_ms"] * 1e6 if t.get("predicted_ms") and self.count <= n
                                     else max(0, (end - first) * 1e9))}

    def end(self):
        self.ended = True
        out = []
        if self.calls:
            calls = []
            for idx, c in sorted(self.calls.items()):
                tc = {"index": idx, "function": {"name": c["name"], "arguments": arguments(c["args"])}}
                if c.get("id"):
                    tc["id"] = c["id"]
                calls.append(tc)
            out.append(self.piece(calls=calls))
            self.tool_committed = True
        final = self.piece(done=True)
        final["done_reason"] = "length" if self.reason == "length" else "stop"
        return out + [{**final, **self.stats()}]

    def feed(self, s):
        """One line of the engine's stream (as serve.py sends it on) -> the objects to send to the app."""
        if self.ended:
            return []
        if s.startswith(":"):                    # lodger's pings / comments: suppress empty chunks
            return []
        if s == "data: [DONE]":
            return self.end()
        if not s.startswith("data:"):
            return []
        try:
            d = json.loads(s[5:])
        except ValueError:
            return []
        if not isinstance(d, dict):
            return []
        if d.get("error") is not None:
            self.ended = True
            return [{"error": error_text(json.dumps(d))}]
        try:
            return self.read(d)
        except (AttributeError, TypeError, ValueError):     # not what llama-server sends: left out
            return []

    def read(self, d):
        self.timings = d.get("timings") or self.timings
        self.usage = d.get("usage") or self.usage
        saw_tool = False
        if "choices" in d:
            choice = (d.get("choices") or [{}])[0]
            choice = choice if isinstance(choice, dict) else {}
            delta = choice.get("delta") or {}
            text = delta.get("content") or choice.get("text") or ""
            think = delta.get("reasoning_content") or ""
            for c in delta.get("tool_calls") or []:
                f = c.get("function") or {}
                raw_idx = c.get("index")
                cid = c.get("id")
                if isinstance(raw_idx, int) and not isinstance(raw_idx, bool):
                    idx = raw_idx
                else:
                    idx = next((k for k, v in self.calls.items() if cid and v.get("id") == cid), None)
                    if idx is None:
                        last = max(self.calls) if self.calls else None
                        if last is not None and not cid and (not f.get("name") or (not self.calls[last]["args"] and not f.get("arguments"))):
                            idx = last
                        else:
                            idx = 0 if last is None else last + 1
                call = self.calls.setdefault(idx, {"id": None, "name": "", "args": ""})
                call["id"] = cid or call["id"]
                call["name"] += f.get("name") or ""
                call["args"] += f.get("arguments") or ""
                saw_tool = True
            self.reason = choice.get("finish_reason") or self.reason
        else:                                    # llama-server's own kind (/infill)
            text, think = d.get("content") or "", ""
            if d.get("stop"):
                self.reason = "length" if d.get("stop_type") == "limit" else "stop"
        if not (text or think):
            if saw_tool:
                if self.first is None:
                    self.first = time.monotonic()
                self.count += 1
            return []
        if self.first is None:
            self.first = time.monotonic()
        self.count += 1
        return [self.piece(text, think)]

    def close(self):
        """The engine's stream ended without [DONE] (llama-server's own kinds end so): the last object."""
        return [] if self.ended else self.end()

    def whole(self, status, data):
        """(HTTP status, object) for the app from a whole answer of llama-server."""
        if status != 200:
            return status, {"error": error_text(data)}
        try:
            d = json.loads(data)
        except (TypeError, ValueError):
            return 502, {"error": "the model's engine sent an answer lodger can't read"}
        if isinstance(d, dict) and d.get("error") is not None:
            return 500, {"error": error_text(json.dumps(d))}
        try:
            return self.read_whole(d)
        except (AttributeError, TypeError, ValueError):
            return 502, {"error": "the model's engine sent an answer lodger can't read"}

    def read_whole(self, d):
        self.usage, self.timings = d.get("usage") or {}, d.get("timings") or {}
        if self.kind in ("embed", "embeddings"):
            vecs = [x.get("embedding") for x in sorted(d.get("data") or [], key=lambda x: x.get("index", 0))]
            if self.kind == "embeddings":
                return 200, {"embedding": vecs[0] if vecs else []}
            load_ns = max(0, int((self.t_loaded - self.t0) * 1e9)) if self.t_loaded is not None else 0
            return 200, {"model": self.model, "embeddings": vecs,
                         "total_duration": max(0, int((time.monotonic() - self.t0) * 1e9)),
                         "load_duration": load_ns, "prompt_eval_count": int(self.usage.get("prompt_tokens") or 0)}
        if "choices" in d:
            choice = (d.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            text = msg.get("content") or choice.get("text") or ""
            think = msg.get("reasoning_content") or ""
            calls = []
            for i, c in enumerate(msg.get("tool_calls") or []):
                f = c.get("function") or {}
                idx = c.get("index")
                if isinstance(idx, bool) or not isinstance(idx, int):
                    fidx = f.get("index")
                    idx = fidx if isinstance(fidx, int) and not isinstance(fidx, bool) else i
                tc = {"index": idx, "function": {"name": f.get("name", ""),
                                                  "arguments": arguments(f.get("arguments", "{}"))}}
                if c.get("id"):
                    tc["id"] = c["id"]
                calls.append(tc)
            self.reason = choice.get("finish_reason")
        else:                                    # /infill
            text, think, calls = d.get("content") or "", "", []
            self.reason = "length" if d.get("stop_type") == "limit" else "stop"
        base = self.t_loaded if self.t_loaded is not None else self.t0
        self.first = base + (self.timings.get("prompt_ms") or 0) / 1000
        out = self.piece(text, think, calls, done=True)
        out["done_reason"] = "length" if self.reason == "length" else "stop"
        return 200, {**out, **self.stats()}

    def loaded(self, load=True):
        """The answer to a request with nothing to write: Ollama's way to load a model, or with keep_alive 0 to
        unload it (lodger unloads models itself, with --idle)."""
        if self.kind == "embed":
            return {"model": self.model, "embeddings": []}
        out = self.piece(done=True)
        if load:
            out["done_reason"] = "load"
        return out
