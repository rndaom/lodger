"""CLI client commands (status, move, grow, yield, load, reload, unload, ask, pi) and pi config sync."""
import argparse
import contextlib
import http.client
import json
import math
import os
import shlex
import stat
import sys
import tempfile


def _s():
    from . import serve
    return serve


def read_key(path=None):
    """The API key: the first line of `path` that isn't empty or a #comment, else $LODGER_API_KEY, else None."""
    if path:
        try:
            with open(os.path.expanduser(path)) as f:
                lines = [l.strip() for l in f if l.strip() and not l.lstrip().startswith("#")]
        except OSError as ex:
            sys.exit(f"can't read the API key file: {ex}")
        if not lines:
            sys.exit(f"the API key file {path} is empty")
        return lines[0]
    return os.environ.get("LODGER_API_KEY", "").strip() or None


def auth_header(key):
    return {"Authorization": f"Bearer {key}"} if key else {}


def _client_opts(port, api_key_file, ap=None):
    s = _s()
    sc = s.config.get().get("serve") or {}
    port = sc.get("port", 8181) if port is None else port
    key_file = sc.get("api_key_file") if api_key_file is None else api_key_file
    if not (1 <= port <= 65535):
        msg = f"--port must be between 1 and 65535, not {port}"
        if ap:
            ap.error(msg)
        sys.exit(msg)
    return port, s.read_key(key_file), key_file


def _client_call(method, path, port, key, body=None, timeout=10):
    s = _s()
    c = http.client.HTTPConnection(s.HOST, port, timeout=timeout)
    try:
        headers = s.auth_header(key)
        if body is not None:
            headers = {"Content-Type": "application/json", **headers}
            c.request(method, path, json.dumps(body), headers)
        else:
            c.request(method, path, headers=headers)
        r = c.getresponse()
        return r.status, r.read()
    finally:
        c.close()


def _client_fail(port, ex=None, http_status=None, raw=b""):
    s = _s()
    if http_status == 401:
        print("error 401: lodger serve wants an API key (pass --api-key-file PATH or set LODGER_API_KEY)",
              file=sys.stderr)
        return 1
    if http_status is not None:
        print(f"error {http_status}: {s.answers.error_message(raw)}", file=sys.stderr)
        return 1
    print(f"can't reach lodger serve on {s.HOST}:{port}: {ex} (is it running?)", file=sys.stderr)
    return 1


def _print_status_summary(st):
    s = _s()
    print(f"model:   {st.get('model')} (default: {st.get('default')}, where: {st.get('where')}, ready: {st.get('ready')})")
    res = st.get("residency") or {}
    if res.get("gear"):
        extra_bits = []
        if res.get("extra_leave_gpu_mib"):
            extra_bits.append(f"extra headroom {res['extra_leave_gpu_mib']} MiB")
        if res.get("yield_remaining_s"):
            extra_bits.append(f"yielded {res['yield_remaining_s']}s left")
        if res.get("blocker_pids"):
            extra_bits.append(f"blocker pids {','.join(map(str, res['blocker_pids']))}")
        print(f"gear:    {res['gear']}" + (f" ({'; '.join(extra_bits)})" if extra_bits else ""))
    print(f"why:     {st.get('why')}")
    print(f"context: {st.get('context')}")
    eng = st.get("engine")
    if eng:
        now_m = eng.get("now") or {}
        peak_m = eng.get("peak") or {}
        print(f"engine:  {eng.get('where')} (up {eng.get('up_s')}s, "
              f"vram {now_m.get('vram', 0) // s.MiB} MiB, peak {peak_m.get('model_vram', 0) // s.MiB} MiB)")
    hw = st.get("hardware") or {}
    if hw:
        bits = []
        if hw.get("vram_total_mib") is not None:
            bits.append(f"VRAM {hw.get('vram_used_mib', 0)}/{hw['vram_total_mib']} MiB "
                        f"(free {hw.get('vram_free_mib', 0)} MiB)")
        if hw.get("gtt_total_mib"):
            bits.append(f"GTT {hw.get('gtt_used_mib', 0)}/{hw['gtt_total_mib']} MiB")
        if hw.get("temp_c") is not None:
            bits.append(f"{hw['temp_c']} C")
        if hw.get("ram_avail_mib") is not None:
            bits.append(f"RAM avail {hw['ram_avail_mib']} MiB")
        if hw.get("reserve_mib") is not None:
            bits.append(f"reserve {hw['reserve_mib']} MiB (kill {hw.get('kill_vram_mib', 0)} MiB)")
        if bits:
            print("hardware: " + ", ".join(bits))
    nbs = st.get("neighbors") or []
    if nbs:
        parts = []
        for n in nbs[:5]:
            app = n.get("app") or "?"
            v = n.get("vram_mib", 0)
            b = n.get("busy_pct", 0)
            parts.append(f"{app} ({v} MiB" + (f", {b}% busy" if b else "") + ")")
        print("neighbors: " + ", ".join(parts))
    if st.get("idle_in_s") is not None:
        print(f"idle in: {st['idle_in_s']}s")
    tel = st.get("telemetry") or {}
    shrink_part = f" shrinks={tel['shrinks']}" if tel.get("shrinks") else ""
    print(f"counts:  requests={st.get('requests', 0)} continuations={st.get('continuations', 0)} "
          f"moves={st.get('moves', 0)}{shrink_part}")
    if tel and (tel.get("slot_saves") or tel.get("slot_restores") or tel.get("slot_tier")):
        ms = f", last restore {tel['slot_restore_ms_last']} ms" if tel.get("slot_restore_ms_last") is not None else ""
        print(f"slots:   tier={tel.get('slot_tier', 'disk')} saves={tel.get('slot_saves', 0)} "
              f"restores={tel.get('slot_restores', 0)}{ms}")
    for name, state in (st.get("models") or {}).items():
        print(f"  {name}: {state}")
    evs = st.get("events") or []
    if evs:
        print("events:")
        for ev in evs[-10:]:
            if isinstance(ev, (list, tuple)) and len(ev) >= 2:
                print(f"  {ev[0]} {ev[1]}")
            else:
                print(f"  {ev}")


def _watch_events(port, key, as_json=False, last_event_id=None):
    s = _s()
    c = http.client.HTTPConnection(s.HOST, port, timeout=None)
    try:
        headers = s.auth_header(key)
        if last_event_id is not None:
            headers = {**headers, "Last-Event-ID": str(last_event_id)}
        c.request("GET", "/lodger/events", headers=headers)
        r = c.getresponse()
        if r.status != 200:
            raw = r.read()
            return _client_fail(port, http_status=r.status, raw=raw)
        data_lines = []
        while True:
            raw_line = r.readline()
            if not raw_line:
                return 0
            line = raw_line.decode(errors="replace").rstrip("\r\n")
            if not line:
                if data_lines:
                    payload = "\n".join(data_lines)
                    data_lines.clear()
                    if as_json:
                        print(payload, flush=True)
                    else:
                        try:
                            ev = json.loads(payload)
                            ts = str(ev.get("ts") or "")[-8:]
                            kind = ev.get("kind") or "info"
                            msg = ev.get("msg") or payload
                            print(f"{ts} [{kind}] {msg}", flush=True)
                        except ValueError:
                            print(payload, flush=True)
                continue
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip(" "))
    except KeyboardInterrupt:
        return 0
    except (OSError, http.client.HTTPException) as ex:
        return _client_fail(port, ex=ex)
    finally:
        c.close()


def status(argv):
    ap = argparse.ArgumentParser(prog="lodger status")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--api-key-file", metavar="PATH", default=None)
    ap.add_argument("--json", action="store_true", help="print raw JSON status")
    ap.add_argument("--watch", action="store_true", help="stream live events until Ctrl-C")
    a = ap.parse_args(argv)
    port, key, _ = _client_opts(a.port, a.api_key_file, ap)
    if a.watch and a.json:
        return _watch_events(port, key, as_json=True)
    try:
        code, raw = _client_call("GET", "/lodger/status", port, key)
        if code != 200:
            return _client_fail(port, http_status=code, raw=raw)
        st = json.loads(raw)
    except (OSError, http.client.HTTPException, ValueError) as ex:
        return _client_fail(port, ex=ex)
    if a.json:
        print(json.dumps(st, indent=2))
        return 0
    _print_status_summary(st)
    if a.watch:
        ev_log = st.get("event_log") or []
        last_id = ev_log[-1].get("id") if (ev_log and isinstance(ev_log[-1], dict)) else None
        print("watching events (Ctrl-C to stop)...", flush=True)
        return _watch_events(port, key, as_json=False, last_event_id=last_id)
    return 0


def move(argv):
    ap = argparse.ArgumentParser(prog="lodger move")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--api-key-file", metavar="PATH", default=None)
    a = ap.parse_args(argv)
    port, key, _ = _client_opts(a.port, a.api_key_file, ap)
    try:
        code, raw = _client_call("POST", "/lodger/move", port, key, body={})
        if code != 200:
            return _client_fail(port, http_status=code, raw=raw)
        obj = json.loads(raw)
    except (OSError, http.client.HTTPException, ValueError) as ex:
        return _client_fail(port, ex=ex)
    print("moving off the graphics card" if obj.get("moving") else f"already off the graphics card (where: {obj.get('where')})")
    return 0


def grow(argv):
    ap = argparse.ArgumentParser(prog="lodger grow")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--api-key-file", metavar="PATH", default=None)
    a = ap.parse_args(argv)
    port, key, _ = _client_opts(a.port, a.api_key_file, ap)
    try:
        code, raw = _client_call("POST", "/lodger/grow", port, key, body={})
        if code != 200:
            return _client_fail(port, http_status=code, raw=raw)
        obj = json.loads(raw)
    except (OSError, http.client.HTTPException, ValueError) as ex:
        return _client_fail(port, ex=ex)
    if obj.get("growing"):
        print("growing back onto the graphics card")
    elif obj.get("reason"):
        print(obj["reason"])
    else:
        print(f"already on the graphics card (where: {obj.get('where')})")
    return 0


def yield_cmd(argv):
    ap = argparse.ArgumentParser(prog="lodger yield")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--api-key-file", metavar="PATH", default=None)
    ap.add_argument("--for", dest="seconds", type=float, default=3600, metavar="SECONDS",
                    help="keep off the graphics card for this many seconds (default: 3600)")
    ap.add_argument("--resume", action="store_true", help="cancel yield and allow automatic graphics card use")
    a = ap.parse_args(argv)
    if not a.resume and (not math.isfinite(a.seconds) or a.seconds < 0):
        ap.error(f"--for must be a finite number >= 0, not {a.seconds}")
    secs = 0 if a.resume else a.seconds
    port, key, _ = _client_opts(a.port, a.api_key_file, ap)
    try:
        code, raw = _client_call("POST", "/lodger/yield", port, key, body={"seconds": secs})
        if code != 200:
            return _client_fail(port, http_status=code, raw=raw)
        obj = json.loads(raw)
    except (OSError, http.client.HTTPException, ValueError) as ex:
        return _client_fail(port, ex=ex)
    if obj.get("yielding"):
        print(f"yielding the graphics card for {obj.get('yield_remaining_s', int(secs))}s")
    else:
        print("resumed automatic graphics card use")
    return 0


def load(argv):
    ap = argparse.ArgumentParser(prog="lodger load")
    ap.add_argument("model", help="model name (or alias) to load")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--api-key-file", metavar="PATH", default=None)
    a = ap.parse_args(argv)
    port, key, _ = _client_opts(a.port, a.api_key_file, ap)
    try:
        code, raw = _client_call("POST", "/lodger/load", port, key, body={"model": a.model})
        if code != 200:
            return _client_fail(port, http_status=code, raw=raw)
        obj = json.loads(raw)
    except (OSError, http.client.HTTPException, ValueError) as ex:
        return _client_fail(port, ex=ex)
    if obj.get("loaded"):
        print(f"{obj.get('model')} is already loaded ({obj.get('where')})")
    else:
        print(f"loading {obj.get('model')}")
    return 0


def reload(argv):
    ap = argparse.ArgumentParser(prog="lodger reload")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--api-key-file", metavar="PATH", default=None)
    a = ap.parse_args(argv)
    port, key, _ = _client_opts(a.port, a.api_key_file, ap)
    try:
        code, raw = _client_call("POST", "/lodger/reload", port, key, body={}, timeout=30)
        if code == 401:
            return _client_fail(port, http_status=code, raw=raw)
        obj = json.loads(raw)
    except (OSError, http.client.HTTPException, ValueError) as ex:
        return _client_fail(port, ex=ex)
    if code != 200 or not obj.get("reloaded"):
        print(obj.get("error") or f"reload failed (HTTP {code})", file=sys.stderr)
        return 1
    print("reloaded: " + (", ".join(obj.get("models") or ()) or "none"))
    return 0


def unload(argv):
    ap = argparse.ArgumentParser(prog="lodger unload")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--api-key-file", metavar="PATH", default=None)
    a = ap.parse_args(argv)
    port, key, _ = _client_opts(a.port, a.api_key_file, ap)
    try:
        code, raw = _client_call("POST", "/lodger/unload", port, key, body={})
        if code != 200:
            return _client_fail(port, http_status=code, raw=raw)
        obj = json.loads(raw)
    except (OSError, http.client.HTTPException, ValueError) as ex:
        return _client_fail(port, ex=ex)
    print("unloading..." if obj.get("unloading") else "unloaded (asleep)")
    return 0


def ask(argv):
    s = _s()
    ap = argparse.ArgumentParser(prog="lodger ask")
    ap.add_argument("question", nargs="?", default=None, help="question to ask (or '-' / piped stdin)")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--model", default="", help="which model (default: the one loaded)")
    ap.add_argument("-n", type=int, default=512, help="most words in the answer")
    ap.add_argument("--system", help="system prompt")
    ap.add_argument("--no-think", action="store_true", help="disable reasoning/thinking output")
    ap.add_argument("--api-key-file", metavar="PATH", default=None,
                    help="the key lodger serve wants, if any (or LODGER_API_KEY)")
    a = ap.parse_args(argv)
    port, key, _ = _client_opts(a.port, a.api_key_file, ap)
    if a.n < 1:
        ap.error(f"-n must be at least 1, not {a.n}")
    stdin = s.sys.stdin
    if a.question is None or a.question == "-":
        if stdin.isatty():
            ap.error("give a question or pipe one on stdin")
        prompt = stdin.read().strip()
        if not prompt:
            ap.error("give a question or pipe one on stdin")
    else:
        prompt = a.question
        if not stdin.isatty():
            piped = stdin.read().strip()
            if piped:
                prompt = f"{prompt}\n\n{piped}"
    messages = ([{"role": "system", "content": a.system}] if a.system else []) + [{"role": "user", "content": prompt}]
    body = {"model": a.model, "stream": True, "max_tokens": a.n, "messages": messages}
    if a.no_think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
        body["reasoning_budget"] = 0
    c = None
    try:
        c = http.client.HTTPConnection(s.HOST, port, timeout=900)
        c.request("POST", "/v1/chat/completions", json.dumps(body),
                  {"Content-Type": "application/json", **s.auth_header(key)})
        r = c.getresponse()
        if r.status != 200:
            raw = r.read()
            print(f"error {r.status}: {s.answers.error_message(raw)}", file=sys.stderr)
            if r.status == 401:
                print("lodger serve was started with an API key: pass --api-key-file PATH or set LODGER_API_KEY",
                      file=sys.stderr)
            return 1
        t0, words, timings = s.time.monotonic(), 0, None
        for line in r:
            txt = line.decode(errors="replace").strip()
            if txt.startswith(": lodger"):
                print(f"\n[{txt[2:]}]", file=sys.stderr, flush=True)
            elif txt.startswith("data: ") and txt != "data: [DONE]":
                d = json.loads(txt[6:])
                if "error" in d:
                    print(f"\n[error: {d['error'].get('message')}]", file=sys.stderr)
                    return 1
                delta = (d.get("choices") or [{}])[0].get("delta") or {}
                if delta.get("reasoning_content"):      # thinking: shown dimmed, apart from the answer
                    print(f"\033[2m{delta['reasoning_content']}\033[0m", end="", file=sys.stderr, flush=True)
                text = delta.get("content") or ""
                words += bool(text)
                print(text, end="", flush=True)
                timings = d.get("timings") or timings
        print(flush=True)
        if timings:
            print(f"[{timings.get('predicted_per_second', 0):.1f} words/s writing, {s.time.monotonic() - t0:.0f} s total]",
                  file=sys.stderr)
        return 0
    except (OSError, http.client.HTTPException, ValueError) as ex:
        return _client_fail(port, ex=ex)
    finally:
        if c:
            c.close()


def pi_key(key, path=None):
    """What to put as the lodger provider's apiKey in pi's models.json: a key from a file is read by pi itself
    (`!cat FILE`, so the key isn't copied); one from LODGER_API_KEY is written as is (escaped for pi);
    no key: a placeholder, which lodger ignores."""
    if not key:
        return "lodger"
    if path:
        return "!cat " + shlex.quote(os.path.abspath(os.path.expanduser(path)))
    k = key.replace("$", "$$")
    return "$" + k if k.startswith("!") else k


def read_json(path):
    """The JSON object in `path`: {} if there is no file, None if it isn't a JSON object (then it's left alone)."""
    try:
        with open(path) as f:
            obj = json.load(f)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def write_json(path, obj, mode):
    """Replace `path` (or, if it's a link, the file it points to) with `obj` in one step, with these permissions."""
    real = os.path.realpath(path)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(real), prefix=".lodger-", suffix=".tmp")
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, real)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.remove(tmp)
        raise


def _pi_thinking_level_map(efforts):
    """Build pi's thinkingLevelMap from the model's supported GGUF reasoning_effort levels."""
    supported = set(efforts)
    out = {"off": "none"}
    for lvl in ("minimal", "low", "medium", "high"):
        if lvl not in supported:
            out[lvl] = None
    for lvl in ("xhigh", "max"):
        if lvl in supported:
            out[lvl] = lvl
    return out


def _pi_model(m):
    """One model entry for pi's models.json."""
    out = {
        "id": m["id"],
        "name": f"{m['id']} (local)",
        "reasoning": bool(m.get("reasoning")),
        "contextWindow": m["context_window"],
        "maxTokens": min(32768, m["context_window"] // 4),
        "input": (["text", "image"]
                  if (m.get("vision") or m.get("mmproj") or "image" in (m.get("input") or ()))
                  else ["text"]),
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "compat": {"supportsDeveloperRole": False},
    }
    if m.get("reasoning") and m.get("reasoning_efforts"):
        out["thinkingLevelMap"] = _pi_thinking_level_map(m["reasoning_efforts"])
    return out


def write_pi_config(port, models, default, api_key="lodger"):
    """Tell pi about lodger's models: a "lodger" provider in pi's models.json (other providers are kept),
    and lodger's default model as pi's default unless you chose another provider or lodger model in pi's settings.
    `api_key`: see pi_key(). A file lodger can't read as JSON is left as it is (it may be half-edited), and
    False returned."""
    s = _s()
    pi_dir = s.PI_DIR
    path = os.path.join(pi_dir, "models.json")
    cfg = read_json(path)
    if cfg is None or not isinstance(cfg.get("providers", {}), dict):
        print(f"lodger: not updating {path}: it isn't the JSON pi expects (fix it, then run lodger pi)", file=sys.stderr)
        return False
    cfg.setdefault("providers", {})["lodger"] = {
        "baseUrl": f"http://{s.HOST}:{port}/v1", "apiKey": api_key, "api": "openai-completions",
        "models": [_pi_model(m) for m in models if m.get("context_window")]}
    os.makedirs(pi_dir, exist_ok=True)
    write_json(path, cfg, 0o600)              # only you may read it (it can hold API keys, lodger's and others')
    spath = os.path.join(pi_dir, "settings.json")
    settings = read_json(spath)
    if settings is None:
        print(f"lodger: not updating {spath}: it isn't JSON lodger can read", file=sys.stderr)
    elif (settings.get("defaultProvider") is None or settings.get("defaultProvider") == "lodger"
          and settings.get("defaultModel") not in [m["id"] for m in models]):   # keep a lodger model you picked
        settings.update(defaultProvider="lodger", defaultModel=default)
        try:
            mode = stat.S_IMODE(os.stat(spath).st_mode)
        except OSError:
            mode = 0o644
        write_json(spath, settings, mode)
    return True


def pi(argv):
    """`lodger pi [pi options]`: pi with lodger's models (refreshes pi's list of them first). Plain `pi`
    works too: `lodger serve` writes the same list when it starts. With an API key, set LODGER_API_KEY
    (or rely on the list `lodger serve` wrote)."""
    s = _s()
    ap = argparse.ArgumentParser(prog="lodger pi", add_help=False)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--api-key-file", default=None)
    a, rest = ap.parse_known_args(argv)
    port, key, key_file = _client_opts(a.port, a.api_key_file, ap)
    c = None
    try:
        c = http.client.HTTPConnection(s.HOST, port, timeout=5)
        c.request("GET", "/v1/models", headers=s.auth_header(key))
        r = c.getresponse()
        data = r.read()
        if r.status == 401:
            data = None
            print("lodger wants an API key (pass --api-key-file PATH or set LODGER_API_KEY to refresh the model list); "
                  "using the list lodger serve wrote", file=sys.stderr)
        elif r.status != 200:
            print(f"error {r.status}: {s.answers.error_message(data)}", file=sys.stderr)
            return 1
        else:
            models = json.loads(data)["data"]
            c.request("GET", "/lodger/status", headers=s.auth_header(key))
            default = json.loads(c.getresponse().read())["default"]
    except (OSError, http.client.HTTPException, ValueError, KeyError):
        print("lodger isn't running. Start it:  systemctl --user start lodger", file=sys.stderr)
        return 1
    finally:
        if c:
            c.close()
    if data is not None:
        out_key = s.pi_key(key, key_file)
        if key_file is None:
            existing = read_json(os.path.join(s.PI_DIR, "models.json"))
            cur_key = ((existing or {}).get("providers") or {}).get("lodger", {}).get("apiKey")
            if isinstance(cur_key, str) and cur_key.startswith("!cat "):
                out_key = cur_key
        s.write_pi_config(port, models, default, out_key)
    try:
        s.os.execvp("pi", ["pi"] + rest)
    except FileNotFoundError:
        print("pi isn't installed (https://github.com/earendil-works/pi)", file=sys.stderr)
        return 1
