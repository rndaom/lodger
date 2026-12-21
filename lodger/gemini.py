"""Google Gemini REST API in front of lodger, for apps and SDKs that speak it (/v1beta/models/...).

lodger's own server translates Gemini requests (generateContent, streamGenerateContent, countTokens,
embedContent, batchEmbedContents) into llama-server's OpenAI-style requests and turns the answers back.
Because chat and stream answers go through serve.py's continuation path, a model can step aside onto the
processor mid-answer without losing the reply."""
import base64
import binascii
import json

from . import ollama

ACTIONS = ("generateContent", "streamGenerateContent", "countTokens", "embedContent", "batchEmbedContents")

STATUS = {
    400: "INVALID_ARGUMENT",
    401: "UNAUTHENTICATED",
    403: "PERMISSION_DENIED",
    404: "NOT_FOUND",
    405: "UNIMPLEMENTED",
    413: "INVALID_ARGUMENT",
    429: "RESOURCE_EXHAUSTED",
    501: "UNIMPLEMENTED",
    503: "UNAVAILABLE",
}

_FINISH = {
    "stop": "STOP",
    "length": "MAX_TOKENS",
    "content_filter": "SAFETY",
    "tool_calls": "STOP",
}
_TOOL_MODE = {"AUTO": "auto", "NONE": "none", "ANY": "required"}
_TYPES = {"OBJECT", "STRING", "INTEGER", "NUMBER", "BOOLEAN", "ARRAY", "NULL"}
_SCHEMA_MAPS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
_LITERAL_KEYS = ("const", "default", "enum", "examples", "example")


def error(code, msg):
    """Error response in Google Gemini's JSON shape."""
    return {"error": {"code": code, "message": msg, "status": STATUS.get(code, "INTERNAL")}}


def plain(name):
    """Strip an optional 'models/' prefix from a Gemini model name."""
    if isinstance(name, str) and name.startswith("models/"):
        return name[len("models/"):]
    return name


def listed(entry):
    """One model entry in GET /v1beta/models or GET /v1beta/models/{id}."""
    s = entry.settings if isinstance(getattr(entry, "settings", None), dict) else {}
    embed = bool(s.get("embedding") or s.get("embeddings"))
    methods = (["embedContent", "batchEmbedContents", "countTokens"]
               if embed else ["generateContent", "streamGenerateContent", "countTokens"])
    ctx = entry.ctx or 32768
    out_limit = min(32768, ctx // 4) if entry.ctx else 8192
    return {
        "name": f"models/{entry.name}",
        "baseModelId": entry.name,
        "version": "1.0",
        "displayName": entry.name,
        "description": "Served locally by lodger",
        "inputTokenLimit": ctx,
        "outputTokenLimit": out_limit,
        "supportedGenerationMethods": methods,
    }


def _allows_null(node):
    if not isinstance(node, dict):
        return False
    t = node.get("type")
    return t == "null" or (isinstance(t, list) and "null" in t)


def normalize_schema(obj):
    """Convert OpenAPI uppercase Gemini schema types (OBJECT, STRING, ...) into standard JSON Schema."""
    if isinstance(obj, list):
        return [normalize_schema(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    out = {}
    nullable = obj.get("nullable") is True
    for k, v in obj.items():
        if k == "nullable":
            continue
        if k == "type":
            if isinstance(v, str):
                up = v.upper()
                if up == "TYPE_UNSPECIFIED":
                    continue
                out[k] = v.lower() if up in _TYPES else v
            elif isinstance(v, list):
                types = [
                    x.lower() if isinstance(x, str) and x.upper() in _TYPES else x
                    for x in v
                    if not (isinstance(x, str) and x.upper() == "TYPE_UNSPECIFIED")
                ]
                if types:
                    out[k] = types
            else:
                out[k] = normalize_schema(v)
        elif k in _SCHEMA_MAPS and isinstance(v, dict):
            out[k] = {pk: normalize_schema(pv) for pk, pv in v.items()}
        elif k == "dependencies" and isinstance(v, dict):
            out[k] = {pk: normalize_schema(pv) if isinstance(pv, dict) else pv for pk, pv in v.items()}
        elif k in _LITERAL_KEYS:
            out[k] = v
        else:
            out[k] = normalize_schema(v)
    if nullable:
        if "type" in out:
            t = out["type"]
            if isinstance(t, str):
                if t != "null":
                    out["type"] = [t, "null"]
            elif isinstance(t, list) and "null" not in t:
                out["type"] = list(t) + ["null"]
        elif isinstance(out.get("anyOf"), list):
            if not any(_allows_null(b) for b in out["anyOf"]):
                out["anyOf"] = list(out["anyOf"]) + [{"type": "null"}]
        elif out:
            out = {"anyOf": [out, {"type": "null"}]}
    return out


def _pick(d, camel, snake, default=None):
    if camel in d:
        return d[camel]
    if snake in d:
        return d[snake]
    return default


def _image_url(inline):
    if not isinstance(inline, dict):
        raise ValueError("'inlineData' must be an object")
    data = inline.get("data")
    mime = _pick(inline, "mimeType", "mime_type", "")
    if not isinstance(data, str) or not data.strip():
        raise ValueError("'inlineData.data' must be base64 image data")
    b64 = "".join(data.split())
    try:
        base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("'inlineData.data' must be valid base64") from None
    if mime is None or (isinstance(mime, str) and not mime.strip()):
        return ollama.image_url(b64)
    if not isinstance(mime, str):
        raise ValueError("'inlineData.mimeType' must be a MIME type string")
    clean_mime = mime.strip()
    media_type = clean_mime.split(";", 1)[0].strip().lower()
    if not (media_type.startswith("image/") and len(media_type) > len("image/")):
        raise ValueError(f"unsupported inlineData mimeType {clean_mime!r}: only image/* is supported")
    return f"data:{clean_mime};base64,{b64}"


def _parts_text(parts):
    if parts is None:
        return ""
    if not isinstance(parts, list):
        raise ValueError("'parts' must be a list")
    out = []
    for p in parts:
        if not isinstance(p, dict):
            raise ValueError("each part must be an object")
        if "text" in p:
            if not isinstance(p["text"], str):
                raise ValueError("part 'text' must be text")
            out.append(p["text"])
        elif "functionCall" in p or "function_call" in p:
            fc = _pick(p, "functionCall", "function_call")
            out.append(json.dumps(fc))
        elif "functionResponse" in p or "function_response" in p:
            fr = _pick(p, "functionResponse", "function_response")
            out.append(json.dumps(fr))
    return "".join(out)


def _match_tool_id(ids, call_id, name):
    last = ids.get("last") or []
    if call_id:
        for i, (pid, _) in enumerate(last):
            if pid == call_id:
                last.pop(i)
                break
        return call_id
    if name:
        idx = next((i for i, (_, pname) in enumerate(last) if pname == name), None)
        if idx is not None:
            return last.pop(idx)[0]
    return last.pop(0)[0] if last else None


def _contents_to_messages(contents, system_inst):
    out = []
    if system_inst is not None:
        if not isinstance(system_inst, dict):
            raise ValueError("'systemInstruction' must be an object")
        stext = _parts_text(system_inst.get("parts") or [])
        if stext:
            out.append({"role": "system", "content": stext})
    if not isinstance(contents, list) or not contents:
        raise ValueError("'contents' must be a non-empty list")
    ids = {}
    for c in contents:
        if not isinstance(c, dict):
            raise ValueError("each item in 'contents' must be an object")
        role = c.get("role") or "user"
        if role not in ("user", "model", "function", "tool"):
            raise ValueError(f"unsupported role {role!r}")
        parts = c.get("parts")
        if not isinstance(parts, list):
            raise ValueError("each content's 'parts' must be a list")
        if role == "model":
            ids["last"] = []
            text_buf, think_buf, calls = [], [], []
            for p in parts:
                if not isinstance(p, dict):
                    raise ValueError("each part must be an object")
                if "text" in p:
                    if not isinstance(p["text"], str):
                        raise ValueError("part 'text' must be text")
                    if p.get("thought") is True:
                        think_buf.append(p["text"])
                    else:
                        text_buf.append(p["text"])
                elif "functionCall" in p or "function_call" in p:
                    fc = _pick(p, "functionCall", "function_call")
                    if not isinstance(fc, dict) or not isinstance(fc.get("name"), str):
                        raise ValueError("'functionCall' must have a 'name'")
                    args = fc.get("args") if "args" in fc else {}
                    ids["n"] = ids.get("n", 0) + 1
                    cid = fc.get("id") or f"{ids['n']:09d}"
                    ids.setdefault("last", []).append((cid, fc["name"]))
                    calls.append({
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": fc["name"],
                            "arguments": args if isinstance(args, str) else json.dumps(args or {}),
                        },
                    })
            msg = {"role": "assistant", "content": "".join(text_buf)}
            if think_buf:
                msg["reasoning_content"] = "".join(think_buf)
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:
            content_items, text_only = [], True
            tool_msgs = []
            for p in parts:
                if not isinstance(p, dict):
                    raise ValueError("each part must be an object")
                if "text" in p:
                    if not isinstance(p["text"], str):
                        raise ValueError("part 'text' must be text")
                    content_items.append({"type": "text", "text": p["text"]})
                elif "inlineData" in p or "inline_data" in p:
                    text_only = False
                    url = _image_url(_pick(p, "inlineData", "inline_data"))
                    content_items.append({"type": "image_url", "image_url": {"url": url}})
                elif "functionResponse" in p or "function_response" in p:
                    fr = _pick(p, "functionResponse", "function_response")
                    if not isinstance(fr, dict) or not isinstance(fr.get("name"), str):
                        raise ValueError("'functionResponse' must have a 'name'")
                    cid = _match_tool_id(ids, fr.get("id"), fr["name"])
                    resp = fr.get("response")
                    tmsg = {
                        "role": "tool",
                        "name": fr["name"],
                        "content": resp if isinstance(resp, str) else json.dumps(resp if resp is not None else {}),
                    }
                    if cid:
                        tmsg["tool_call_id"] = cid
                    tool_msgs.append(tmsg)
            out.extend(tool_msgs)
            if content_items:
                if text_only:
                    out.append({"role": "user", "content": "".join(x["text"] for x in content_items)})
                else:
                    out.append({"role": "user", "content": content_items})
    return out


def _apply_tools(body, req):
    tools = body.get("tools")
    if tools is not None:
        if not isinstance(tools, list):
            raise ValueError("'tools' must be a list")
        decls = []
        for t in tools:
            if not isinstance(t, dict):
                raise ValueError("each tool must be an object")
            fns = _pick(t, "functionDeclarations", "function_declarations") or []
            if not isinstance(fns, list):
                raise ValueError("'functionDeclarations' must be a list")
            for fn in fns:
                if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                    raise ValueError("each functionDeclaration must have a 'name'")
                f = {"name": fn["name"]}
                if isinstance(fn.get("description"), str):
                    f["description"] = fn["description"]
                params = fn.get("parameters") if "parameters" in fn else _pick(fn, "parametersJsonSchema", "parameters_json_schema")
                if params is not None:
                    f["parameters"] = normalize_schema(params)
                decls.append({"type": "function", "function": f})
        if decls:
            req["tools"] = decls
    tcfg = _pick(body, "toolConfig", "tool_config")
    if isinstance(tcfg, dict):
        fcfg = _pick(tcfg, "functionCallingConfig", "function_calling_config")
        if isinstance(fcfg, dict):
            raw_mode = str(fcfg.get("mode") or "").upper()
            mode = _TOOL_MODE.get(raw_mode)
            if mode:
                req["tool_choice"] = mode
            allowed = _pick(fcfg, "allowedFunctionNames", "allowed_function_names")
            if allowed is not None:
                if not isinstance(allowed, list) or not all(isinstance(x, str) for x in allowed):
                    raise ValueError("'allowedFunctionNames' must be a list of strings")
                if allowed and raw_mode in ("ANY", "AUTO", "") and "tools" in req:
                    allow_set = set(allowed)
                    filtered = [t for t in req["tools"] if t["function"]["name"] in allow_set]
                    if filtered:
                        req["tools"] = filtered
                    else:
                        req.pop("tools", None)
                        req.pop("tool_choice", None)


def _apply_gen_config(cfg, req):
    include_thoughts = True
    if cfg is None:
        return include_thoughts
    if not isinstance(cfg, dict):
        raise ValueError("'generationConfig' must be an object")
    for src, dst in (
        (("temperature",), "temperature"),
        (("topP", "top_p"), "top_p"),
        (("topK", "top_k"), "top_k"),
        (("seed",), "seed"),
        (("presencePenalty", "presence_penalty"), "presence_penalty"),
        (("frequencyPenalty", "frequency_penalty"), "frequency_penalty"),
    ):
        for k in src:
            if k in cfg and cfg[k] is not None:
                req[dst] = cfg[k]
                break
    max_tok = _pick(cfg, "maxOutputTokens", "max_output_tokens")
    if max_tok is not None:
        if isinstance(max_tok, bool) or not isinstance(max_tok, int) or max_tok <= 0:
            raise ValueError("'maxOutputTokens' must be a positive integer")
        req["max_tokens"] = max_tok
    stops = _pick(cfg, "stopSequences", "stop_sequences")
    if stops is not None:
        if not isinstance(stops, list) or not all(isinstance(s, str) for s in stops):
            raise ValueError("'stopSequences' must be a list of strings")
        req["stop"] = stops
    schema = (_pick(cfg, "responseSchema", "response_schema")
              or _pick(cfg, "responseJsonSchema", "response_json_schema"))
    mime = _pick(cfg, "responseMimeType", "response_mime_type")
    if isinstance(schema, dict):
        req["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": normalize_schema(schema)},
        }
    elif mime == "application/json":
        req["response_format"] = {"type": "json_object"}
    tcfg = _pick(cfg, "thinkingConfig", "thinking_config")
    if tcfg is not None:
        if not isinstance(tcfg, dict):
            raise ValueError("'thinkingConfig' must be an object")
        inc = _pick(tcfg, "includeThoughts", "include_thoughts")
        if isinstance(inc, bool):
            include_thoughts = inc
        budget = _pick(tcfg, "thinkingBudget", "thinking_budget")
        if budget is not None:
            if isinstance(budget, bool) or not isinstance(budget, int):
                raise ValueError("'thinkingBudget' must be an integer")
            if budget == 0:
                req["chat_template_kwargs"] = {"enable_thinking": False}
                req["reasoning_budget"] = 0
            elif budget > 0:
                req["chat_template_kwargs"] = {"enable_thinking": True}
                req["reasoning_budget"] = budget
        level = _pick(tcfg, "thinkingLevel", "thinking_level")
        if isinstance(level, str) and level.strip():
            low = level.strip().lower()
            if low in ("none", "off"):
                req["chat_template_kwargs"] = {"enable_thinking": False}
                req["reasoning_budget"] = 0
            else:
                req["reasoning_effort"] = low
    return include_thoughts


def _embed_text(content):
    if not isinstance(content, dict):
        raise ValueError("'content' must be an object")
    parts = content.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ValueError("'content.parts' must be a non-empty list")
    return _parts_text(parts)


def count_tokens_text(body):
    """Plain text fallback for Gemini countTokens when chat-template tokenization is unavailable."""
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON object")
    src = _pick(body, "generateContentRequest", "generate_content_request")
    src = src if isinstance(src, dict) else body
    chunks = []
    sys_inst = _pick(src, "systemInstruction", "system_instruction")
    if isinstance(sys_inst, dict):
        st = _parts_text(sys_inst.get("parts") or [])
        if st:
            chunks.append(st)
    contents = src.get("contents")
    if contents is not None:
        if not isinstance(contents, list):
            raise ValueError("'contents' must be a list")
        for c in contents:
            if not isinstance(c, dict):
                raise ValueError("each item in 'contents' must be an object")
            t = _parts_text(c.get("parts") or [])
            if t:
                chunks.append(t)
    return "\n".join(chunks)


def count_tokens_messages(body):
    """OpenAI-format {messages, tools?} payload for /apply-template + /tokenize, or None when empty."""
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON object")
    src = _pick(body, "generateContentRequest", "generate_content_request")
    src = src if isinstance(src, dict) else body
    sys_inst = _pick(src, "systemInstruction", "system_instruction")
    contents = src.get("contents")
    if contents is None or contents == []:
        msgs = []
        if sys_inst is not None:
            if not isinstance(sys_inst, dict):
                raise ValueError("'systemInstruction' must be an object")
            stext = _parts_text(sys_inst.get("parts") or [])
            if stext:
                msgs.append({"role": "system", "content": stext})
    else:
        msgs = _contents_to_messages(contents, sys_inst)
    if not msgs:
        return None
    payload = {"messages": msgs}
    _apply_tools(src, payload)
    payload.pop("tool_choice", None)
    return payload


def count_tokens_response(n_tokens):
    """Format a token count (int or llama-server /tokenize dict) into Gemini's countTokens response."""
    if isinstance(n_tokens, dict):
        tokens = n_tokens.get("tokens")
        if not isinstance(tokens, list):
            raise ValueError("missing 'tokens' list")
        n_tokens = len(tokens)
    return {"totalTokens": int(n_tokens)}


def request(action, body, name, stream=False, sse=True):
    """(llama-server path, OpenAI-style request, Answer) for a Gemini POST action."""
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON object")
    if action == "embedContent":
        text = _embed_text(body.get("content"))
        req = {"model": name, "input": text}
        dims = _pick(body, "outputDimensionality", "output_dimensionality")
        if dims is not None:
            if isinstance(dims, bool) or not isinstance(dims, int) or dims <= 0:
                raise ValueError("'outputDimensionality' must be a positive integer")
            req["dimensions"] = dims
        return "/v1/embeddings", req, Answer("embed", name)
    if action == "batchEmbedContents":
        reqs = body.get("requests")
        if not isinstance(reqs, list) or not reqs:
            raise ValueError("'requests' must be a non-empty list")
        texts = [_embed_text((r or {}).get("content") if isinstance(r, dict) else None) for r in reqs]
        req = {"model": name, "input": texts}
        dims = _pick(reqs[0], "outputDimensionality", "output_dimensionality") if isinstance(reqs[0], dict) else None
        if dims is not None:
            if isinstance(dims, bool) or not isinstance(dims, int) or dims <= 0:
                raise ValueError("'outputDimensionality' must be a positive integer")
            req["dimensions"] = dims
        return "/v1/embeddings", req, Answer("batch_embed", name)
    if action == "countTokens":
        return "/tokenize", {"content": count_tokens_text(body), "add_special": True}, Answer("count", name)
    if action not in ("generateContent", "streamGenerateContent"):
        raise ValueError(f"unsupported action {action!r}")
    sys_inst = _pick(body, "systemInstruction", "system_instruction")
    msgs = _contents_to_messages(body.get("contents"), sys_inst)
    req = {"model": name, "messages": msgs, "stream": bool(stream)}
    if stream:
        req["stream_options"] = {"include_usage": True}
    _apply_tools(body, req)
    inc_thoughts = _apply_gen_config(_pick(body, "generationConfig", "generation_config"), req)
    wire = ("sse" if sse else "json_array") if stream else "json"
    return "/v1/chat/completions", req, Answer("stream" if stream else "generate", name,
                                              wire=wire, include_thoughts=inc_thoughts)


def _usage_metadata(usage, count=0):
    u = usage if isinstance(usage, dict) else {}
    prompt = int(u.get("prompt_tokens") or 0)
    cand = max(count, int(u.get("completion_tokens") or 0))
    out = {
        "promptTokenCount": prompt,
        "candidatesTokenCount": cand,
        "totalTokenCount": int(u.get("total_tokens") or (prompt + cand)),
    }
    comp_details = u.get("completion_tokens_details")
    thoughts = comp_details.get("reasoning_tokens") if isinstance(comp_details, dict) else None
    if thoughts is None:
        thoughts = u.get("reasoning_tokens")
    if isinstance(thoughts, int) and not isinstance(thoughts, bool) and thoughts > 0:
        out["thoughtsTokenCount"] = thoughts
    prompt_details = u.get("prompt_tokens_details")
    cached = prompt_details.get("cached_tokens") if isinstance(prompt_details, dict) else None
    if cached is None:
        cached = u.get("cached_tokens")
    if isinstance(cached, int) and not isinstance(cached, bool) and cached > 0:
        out["cachedContentTokenCount"] = cached
    return out


def _parse_args(raw):
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            v = json.loads(raw or "{}")
            return v if isinstance(v, dict) else {"raw": raw}
        except ValueError:
            return {"raw": raw}
    return {}


class Answer:
    """One answer in Gemini's shape: feed() converts OpenAI SSE chunks into Gemini stream objects;
    whole() converts a complete OpenAI/llama-server answer into Gemini's JSON reply."""

    def __init__(self, kind, model, wire="json", include_thoughts=True):
        self.kind, self.model, self.wire = kind, model, wire
        self.include_thoughts = include_thoughts
        self.calls = {}
        self.reason = None
        self.usage = {}
        self.count = 0
        self.ended = False
        self.tool_committed = False

    def ping_bytes(self) -> bytes:
        """Keep-alive bytes for SSE streams (?alt=sse); empty for JSON-array or whole replies."""
        return b":\n\n" if self.wire == "sse" else b""

    def discard_pending_tool(self):
        """Drop buffered, unemitted tool calls so a resumed engine can emit them cleanly."""
        if not self.tool_committed:
            self.calls.clear()

    def _chunk(self, parts, finish=None, usage=None):
        cand = {"content": {"role": "model", "parts": parts}, "index": 0}
        if finish:
            cand["finishReason"] = finish
        out = {"candidates": [cand], "modelVersion": self.model}
        if usage is not None:
            out["usageMetadata"] = usage
        return out

    def end(self):
        if self.ended:
            return []
        self.ended = True
        parts = []
        if self.calls:
            for _, c in sorted(self.calls.items()):
                fc = {"name": c["name"], "args": _parse_args(c["args"])}
                if c.get("id"):
                    fc["id"] = c["id"]
                parts.append({"functionCall": fc})
            self.tool_committed = True
        finish = _FINISH.get(self.reason, "STOP")
        return [self._chunk(parts, finish=finish, usage=_usage_metadata(self.usage, self.count))]

    def feed(self, s):
        if self.ended:
            return []
        if s.startswith(":"):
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
            err = d["error"]
            msg = err.get("message") if isinstance(err, dict) else str(err)
            code = (err.get("code") if isinstance(err, dict) and isinstance(err.get("code"), int)
                    and not isinstance(err.get("code"), bool) else 500)
            return [error(code, msg or "engine error")]
        try:
            return self._read(d)
        except (AttributeError, TypeError, ValueError):
            return []

    def _read(self, d):
        usage = d.get("usage")
        if usage is not None:
            if not isinstance(usage, dict):
                raise TypeError("usage must be an object")
            _usage_metadata(usage, self.count)
            self.usage = usage
        choices = d.get("choices")
        if choices is not None and not isinstance(choices, list):
            raise TypeError("choices must be a list")
        choice = (choices or [{}])[0]
        delta = choice.get("delta") or {}
        if choice.get("finish_reason"):
            self.reason = choice["finish_reason"]
        parts = []
        think = delta.get("reasoning_content") or ""
        if think and self.include_thoughts:
            parts.append({"text": think, "thought": True})
        text = delta.get("content") or ""
        if text:
            parts.append({"text": text})
        saw_tool = False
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
            saw_tool = True
        if think or text or saw_tool:
            self.count += 1
        return [self._chunk(parts)] if parts else []

    def close(self):
        return [] if self.ended else self.end()

    def whole(self, status, data):
        """(HTTP status, object) for a whole Gemini response."""
        if status != 200:
            return status, error(status, ollama.error_text(data))
        try:
            d = json.loads(data)
        except (TypeError, ValueError):
            return 502, error(502, "the model's engine sent an answer lodger can't read")
        if not isinstance(d, dict):
            return 502, error(502, "the model's engine sent an answer lodger can't read")
        if d.get("error") is not None:
            err = d["error"]
            msg = err.get("message") if isinstance(err, dict) else str(err)
            code = (err.get("code") if isinstance(err, dict) and isinstance(err.get("code"), int)
                    and not isinstance(err.get("code"), bool) and 400 <= err.get("code") < 600 else 500)
            return code, error(code, msg or "engine error")
        try:
            return self._read_whole(d)
        except (AttributeError, TypeError, ValueError):
            return 502, error(502, "the model's engine sent an answer lodger can't read")

    def _read_whole(self, d):
        if self.kind == "count":
            tokens = d.get("tokens")
            if not isinstance(tokens, list):
                return 502, error(502, "the model's engine sent a token count lodger can't read")
            return 200, count_tokens_response(len(tokens))
        if self.kind in ("embed", "batch_embed"):
            raw_items = d.get("data") or []
            if not isinstance(raw_items, list):
                raise TypeError("data must be a list")
            items = sorted(raw_items, key=lambda x: x.get("index", 0))
            vecs = [x.get("embedding") or [] for x in items]
            if self.kind == "embed":
                return 200, {"embedding": {"values": vecs[0] if vecs else []}}
            return 200, {"embeddings": [{"values": v} for v in vecs]}
        choices = d.get("choices")
        if choices is not None and not isinstance(choices, list):
            raise TypeError("choices must be a list")
        choice = (choices or [{}])[0]
        msg = choice.get("message") or {}
        parts = []
        if msg.get("reasoning_content") and self.include_thoughts:
            parts.append({"text": msg["reasoning_content"], "thought": True})
        if msg.get("content"):
            parts.append({"text": msg["content"]})
        for c in msg.get("tool_calls") or []:
            f = c.get("function") or {}
            fc = {"name": f.get("name", ""), "args": _parse_args(f.get("arguments", "{}"))}
            if c.get("id"):
                fc["id"] = c["id"]
            parts.append({"functionCall": fc})
        finish = _FINISH.get(choice.get("finish_reason"), "STOP")
        return 200, self._chunk(parts, finish=finish, usage=_usage_metadata(d.get("usage")))
