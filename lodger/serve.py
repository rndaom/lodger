"""lodger serve: keep your local models ready for apps on this PC, and move them out of your way and back.

  lodger serve [MODEL.gguf ...] [--allow-gpu] [--port 8181] [--idle MIN] [--api-key-file PATH]
  lodger ask "question" [--model NAME] [--port 8181] [--api-key-file PATH]
  lodger pi [pi options]

Apps talk to lodger at http://127.0.0.1:8181/v1/chat/completions (the usual OpenAI-style API); only
this PC can reach it, and web pages in your browser can't use it (only pages served from this PC can).
With --api-key-file or LODGER_API_KEY, apps must also send the key (Authorization: Bearer KEY).
It serves every model in ~/.config/lodger/models.toml (or the files given), one at a time:
a request naming another model switches to it once nothing is being written. Behind it, lodger runs
llama.cpp's server on a private port, with the same plan, fence and watchdog as `lodger run`.
pi (https://github.com/earendil-works/pi) can list all of them: `lodger pi` writes a "lodger" provider into
pi's models.json (and `lodger serve` keeps it current when extras.pi is on in config.toml).
- Steps aside: when another app needs the graphics card, the model is stopped on the card and started
  again on the processor at once. An answer being written continues where it stopped.
- Grows back: when the card has been quiet for a while and no answer is being written, the model moves
  back onto the card.
- Sleeps (with --idle MIN): unloads the model after MIN minutes unused and loads it again on the next
  request, so it holds no memory while you don't use it.
GET /lodger/status says where the model is and why. POST /lodger/move moves it off the card now
(it grows back later as usual). With --ollama (or `ollama = true` in config.toml), apps that only speak
Ollama's API find lodger at http://127.0.0.1:11434 too."""
import argparse
import collections
import contextlib
import copy
import http.client
import inspect
import json
import math
import os
import re
import secrets
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback

from . import (answers, catalog, config, doctor, engine, fence, gemini, gpu as gpus, host, model, neighbors, ollama,
               plan as planner, reserve, sysmem)
from .launch import (GAME_GUARD_FLAG, RUNS, SETTLE_GROWTH, SETTLE_SECONDS, Watchdog, card_fields, gpu_blockers,
                     router_coming, unit_cgroup, unit_props)
from .neighbors import Neighbors
from .serve_cli import (_client_call, _client_fail, _client_opts, _pi_model, _pi_thinking_level_map,
                        _print_status_summary, _watch_events, ask, auth_header, grow, load, move, pi, pi_key,
                        read_json, read_key, reload, status, unload, write_json, write_pi_config, yield_cmd)
from .serve_http import (ANTHROPIC_PATHS, CHAT_PATHS, MESSAGES_PATHS, OLLAMA_PATHS, PASS_PATHS, RESPONSES_PATHS,
                         STREAM_PATHS, _ALLOW_HEADERS, _ALLOW_LOWER, _CLIENT_GONE, _GEMINI_POST_RE, _PASS_REWRITE,
                         _DualServer, _Server, _Server6, _bind_local, _cors_allow_headers, _entry_reasoning_efforts,
                         _gemini_post_parts, _is_gemini_path, _is_zero_keep_alive, _normalize_reasoning_effort,
                         _request_has_vision, _unfinished_event, check, lmstudio_model_info, local_host, local_origin,
                         make_handler, model_info, mtime, ollama_listener, port_taken, stopped_cleanly)
from .serve_slots import (SlotManagerMixin, _cleanup_shm_dir, _is_tmpfs_dir, _slot_filename, _slot_tag, _unpack_slot,
                          reap_orphan_shm)

MiB, GiB = sysmem.MiB, sysmem.GiB
MOVING = 256 * MiB        # lodger memory that changed this much between two looks is on the move
HOST = "127.0.0.1"          # only this PC; part of the approved exception (../CLAUDE.md)
QUIET_SECONDS = 60          # the card must be quiet this long before the model grows back
MOVE_WAIT = 600             # how long a request waits for its model (a switch may wait for an answer)
GROW_WAIT = 60              # growing back: how long an answer on the processor may finish before it moves to the card
FAIL_COOLDOWN = 300         # a model that didn't start is tried again on a request after this long
PING = 15                   # while the engine reads a long conversation: keep the app's connection open this often
SILENCE = 300               # an engine that started answering and then says nothing for this long is stuck
MAX_BODY = 64 * MiB         # largest request lodger reads
PAUSE_IDLE_VRAM = 128 * MiB  # a --pause service holding less graphics memory than this counts as idle
RUNTIME_DIR = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
SHM_DIR = "/dev/shm"
SHM_MIN_FREE = 1 * GiB      # only use /dev/shm for hot KV slots when at least this much space is free
SLOT_RAM_PRESSURE = 3 * GiB  # demote/evict tmpfs KV slots when MemAvailable falls under this
EVENT_HISTORY = 200          # structured events kept in memory for /lodger/events replay
GROW_FULL_HYSTERESIS = 1 * GiB  # extra free VRAM beyond delta before expanding a shrunk GPU placement
BLOCKER_EXIT_QUIET = 15.0    # short settle wait once the app that evicted lodger has exited
LOCAL_NAMES = ("127.0.0.1", "localhost", "[::1]")
APP_SCHEMES = ("app", "file", "tauri", "vscode-webview", "vscode-file", "chrome-extension", "moz-extension")
PI_DIR = os.environ.get("PI_CODING_AGENT_DIR") or os.path.expanduser("~/.pi/agent")
positive_int = answers.positive_int

# Keep re-exported submodule helpers referenced for ruff / explicit public surface
__all__ = [
    "ANTHROPIC_PATHS", "APP_SCHEMES", "BLOCKER_EXIT_QUIET", "CHAT_PATHS", "EVENT_HISTORY", "Engine",
    "FAIL_COOLDOWN", "GROW_FULL_HYSTERESIS", "GROW_WAIT", "GiB", "HOST", "LOCAL_NAMES", "Lodger",
    "MAX_BODY", "MESSAGES_PATHS", "MOVING", "MOVE_WAIT", "MiB", "Neighbors", "OLLAMA_PATHS", "PASS_PATHS",
    "PAUSE_IDLE_VRAM", "PING", "PI_DIR", "QUIET_SECONDS", "RESPONSES_PATHS", "RUNS", "RUNTIME_DIR",
    "SHM_DIR", "SHM_MIN_FREE", "SILENCE", "SLOT_RAM_PRESSURE", "STREAM_PATHS", "SlotManagerMixin",
    "Watchdog", "_ALLOW_HEADERS", "_ALLOW_LOWER", "_CLIENT_GONE", "_DualServer", "_GEMINI_POST_RE",
    "_PASS_REWRITE", "_Server", "_Server6", "_bind_local", "_cleanup_shm_dir", "_client_call",
    "_client_fail", "_client_opts", "_cors_allow_headers", "_entry_reasoning_efforts", "_gemini_post_parts",
    "_is_gemini_path", "_is_tmpfs_dir", "_is_zero_keep_alive", "_normalize_reasoning_effort", "_pi_model",
    "_pi_thinking_level_map", "_pick_default", "_placement_score", "_plan_shrunk", "_print_status_summary",
    "_request_has_vision", "_slot_filename", "_slot_tag", "_unfinished_event", "_unpack_slot",
    "_watch_events", "answers", "ask", "auth_header", "catalog", "check", "config", "doctor", "engine",
    "fence", "free_port", "gemini", "gpus", "grow", "host", "lmstudio_model_info", "load", "local_host",
    "local_origin", "lodger_alive", "log", "make_handler", "model", "model_info", "move", "mtime",
    "neighbors", "ollama", "ollama_listener", "on_hangup", "pause_flag", "pause_owner", "pi", "pi_key",
    "planner", "port_owned", "port_taken", "positive_int", "read_json", "read_key", "reap_orphan_shm",
    "reload", "reserve", "select", "serve", "short_error", "status", "stop_all", "stopped_cleanly",
    "sysmem", "unit_active", "unit_vram", "unload", "unpause_all", "write_json", "write_pi_config",
    "yield_cmd",
]


def unit_active(unit):
    return subprocess.run(["systemctl", "--user", "is-active", "-q", unit]).returncode == 0


def unit_vram(unit):
    """Graphics memory the processes of a systemd user service hold on the card."""
    cg = unit_cgroup(unit)
    try:
        with open(cg + "/cgroup.procs") as f:
            pids = [int(x) for x in f.read().split()]
    except (OSError, TypeError):
        return 0
    return sysmem.gpu_use(sysmem.dgpu(), pids)["vram"]


def pause_flag(unit):
    return os.path.join(RUNTIME_DIR, f"lodger.paused-{unit}")


def lodger_alive(pid):
    """Is `pid` a lodger that is still running (not a dead one's number, reused by another program)?"""
    if pid == os.getpid():
        return True
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return b"lodger" in f.read()
    except OSError:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False


def pause_owner(unit):
    """The pid of the lodger that paused `unit` (None: nobody, or an old flag without one)."""
    try:
        with open(pause_flag(unit)) as f:
            return int(f.read().strip() or 0) or None
    except (OSError, ValueError):
        return None


def unpause_all(argv=()):
    """Start again every service a lodger paused and can't start again itself, because it is gone (after a
    crash: `lodger unpause`). Services another running lodger paused stay paused: its model is on the card."""
    for name in sorted(os.listdir(RUNTIME_DIR)):
        if name.startswith("lodger.paused-"):
            unit = name[len("lodger.paused-"):]
            owner = pause_owner(unit)
            if owner and owner != os.getpid() and lodger_alive(owner):
                log(f"{unit} stays paused: lodger {owner} uses the graphics card and starts it again itself")
                continue
            subprocess.run(["systemctl", "--user", "start", unit], capture_output=True)
            with contextlib.suppress(FileNotFoundError):
                os.remove(os.path.join(RUNTIME_DIR, name))
            log(f"started {unit} again")
    return 0


def log(msg):
    """A line on lodger's output. Never raises: a closed terminal (EIO) must not stop the monitor halfway."""
    with contextlib.suppress(OSError, ValueError):
        print(time.strftime("%H:%M:%S ") + msg, flush=True)


def short_error(ex, most=160):
    """An error's cause in one line: llama.cpp's first error line after lodger's own heading, without its time."""
    lines = [l.strip() for l in str(ex).splitlines() if l.strip()]
    line = re.sub(r"^[\d.]+ E ", "", lines[1] if len(lines) > 1 else lines[0] if lines else "unknown error")
    return line if len(line) <= most else line[:most - 3] + "..."


def free_port():
    with socket.socket() as s:
        s.bind((HOST, 0))
        return s.getsockname()[1]


def port_owned(port, pids):
    """Is the program listening on HOST:port one of `pids`? (The port was free when lodger picked it; another
    program could have taken it before the engine did, and must not get the engine's key or your chats.)"""
    want = f"{socket.inet_aton(HOST)[::-1].hex().upper()}:{port:04X}"
    inodes = set()
    try:
        with open("/proc/net/tcp") as f:
            for line in f.readlines()[1:]:
                x = line.split()
                if len(x) > 9 and x[1] == want and x[3] == "0A":      # 0A: listening
                    inodes.add(f"socket:[{x[9]}]")
    except OSError:
        return False
    for pid in pids:
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            continue
        for fd in fds:
            with contextlib.suppress(OSError):
                if os.readlink(f"/proc/{pid}/fd/{fd}") in inodes:
                    return True
    return False


def _has_flag(extra, flag):
    return any(x == flag or x.startswith(flag + "=") for x in extra)


def _flag_value(extra, flag):
    args = list(extra or ())
    for i, x in enumerate(args):
        if x == flag and i + 1 < len(args):
            return args[i + 1]
        if x.startswith(flag + "="):
            return x.split("=", 1)[1]
    return None


def _entry_flag(entry, flag):
    fn = getattr(entry, "args", None)
    if not callable(fn):
        return None
    try:
        return _flag_value(fn(), flag)
    except Exception:
        return None


def _load_aliases(path=None):
    fn = getattr(catalog, "load_aliases", None)
    if callable(fn):
        try:
            return dict(fn(path) or {})
        except (Exception, SystemExit):
            return {}
    return {}


def _resolve_alias(name, aliases, models=None):
    if not name or not aliases:
        return None
    fn = getattr(catalog, "resolve_alias", None)
    if callable(fn):
        if models is not None:
            try:
                params = inspect.signature(fn).parameters
                has_var = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                if has_var or "models" in params:
                    return fn(name, aliases, models=models)
            except (TypeError, ValueError):
                return fn(name, aliases, models=models)
        return fn(name, aliases)
    if name in aliases:
        return aliases[name]
    low = name.lower()
    for k, v in aliases.items():
        if k.lower() == low:
            return v
    return None


def _call_planner_make(path, **kw):
    """Call planner.make(), stripping optional new kwargs only if the target signature does not accept them."""
    optional = ("pin_kv", "ram_credit", "backend")
    if any(k in kw for k in optional):
        try:
            params = inspect.signature(planner.make).parameters
            has_var = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if not has_var:
                for k in optional:
                    if k in kw and k not in params:
                        kw.pop(k)
        except (TypeError, ValueError):
            pass
    return planner.make(path, **kw)


def _placement_score(p):
    """Higher tuple means a better GPU placement (matching plan.py's qual ordering: partial whole layers
    rank ahead of last-resort all-CPU FFN)."""
    layers = p.get("layers") or 0
    ngl = p.get("ngl") or 0
    ngl_layers = p.get("ngl_layers") if p.get("ngl_layers") is not None else ngl
    n_cpu_moe = p.get("n_cpu_moe") or 0
    n_cpu_ffn = p.get("n_cpu_ffn") or 0
    all_cpu_ffn = bool(ngl > 0 and layers and n_cpu_ffn >= layers)
    full_layers = bool(layers and ngl_layers >= layers)
    return (
        1 if ngl > 0 else 0,
        0 if all_cpu_ffn else 1,
        1 if full_layers else 0,
        0 if n_cpu_ffn else 1,
        -n_cpu_moe,
        -n_cpu_ffn,
        ngl_layers,
        1 if p.get("mmproj_offload") is not False else 0,
    )


def _is_better_gpu_plan(trial, current):
    """True when `trial` strictly improves GPU placement over `current` (layers, experts, FFN, mmproj, or ctx)."""
    if not trial or trial.get("refuse") or not trial.get("ngl"):
        return False
    cur = current or {}
    t_score = _placement_score(trial)
    c_score = _placement_score(cur)
    if t_score > c_score:
        return True
    if t_score < c_score:
        return False
    t_ctx = trial.get("ctx") or 0
    c_ctx = cur.get("ctx") or 0
    return t_ctx >= max(c_ctx + 4096, int(c_ctx * 1.25))


def _plan_shrunk(old_plan, new_plan):
    """True when `new_plan` is a valid GPU placement that frees meaningful VRAM or offloads more than `old_plan`."""
    if not isinstance(new_plan, dict) or new_plan.get("refuse") or (new_plan.get("ngl") or 0) <= 0:
        return False
    old = old_plan if isinstance(old_plan, dict) else {}
    old_gpu = int(old.get("gpu_est") or 0)
    new_gpu = int(new_plan.get("gpu_est") or 0)
    if old_gpu > 0 and new_gpu > 0 and new_gpu <= old_gpu - 256 * MiB:
        return True
    if (new_plan.get("n_cpu_moe") or 0) > (old.get("n_cpu_moe") or 0):
        return True
    if (new_plan.get("n_cpu_ffn") or 0) > (old.get("n_cpu_ffn") or 0):
        return True
    old_ngl_layers = old.get("ngl_layers") if old.get("ngl_layers") is not None else (old.get("ngl") or 0)
    new_ngl_layers = new_plan.get("ngl_layers") if new_plan.get("ngl_layers") is not None else (new_plan.get("ngl") or 0)
    if new_ngl_layers < old_ngl_layers:
        return True
    if old.get("mmproj_offload", True) and not new_plan.get("mmproj_offload", True):
        return True
    old_ctx = old.get("ctx") or 0
    new_ctx = new_plan.get("ctx") or 0
    if new_ctx > 0 and old_ctx > new_ctx:
        return True
    return False


def _wants_engine_arg(fn):
    """True if `fn` declares at least two positional parameters (e.g. (eng, info))."""
    try:
        pos = [p for p in inspect.signature(fn).parameters.values()
               if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]
        return len(pos) >= 2
    except (TypeError, ValueError):
        return False


class Engine:
    """One llama-server process in its own fence (see fence.py), with a watchdog."""
    count = 0
    all = []
    _lock = threading.RLock()
    _accepts_slot_dir = True
    _accepts_on_evict = True
    _accepts_backend = True

    def __init__(self, plan, entry, out, card=planner.AUTO, slot_dir=None, on_evict=None, backend=None):
        with Engine._lock:
            Engine.count += 1
            n = Engine.count
        card = sysmem.dgpu() if card is planner.AUTO else card     # one card for the command, watchdog and notes
        self.plan, self.entry, self.out = plan, entry, out
        self.port = free_port()
        self.where = "card" if plan["ngl"] else "processor"
        self.name = f"lodger-{os.getpid()}-{n}"
        self.stopping, self.ready_at, self.logf = False, None, None
        self.vision_used = False
        self._finish_lock, self._finished = threading.Lock(), False
        self._conn_lock, self._conns, self._aborted = threading.Lock(), set(), False
        # its own key, so other programs on this PC can't use its private port; handed over in a file only
        # we can read (a command line is visible to every user), removed once the engine has read it
        self.key = secrets.token_urlsafe(32)
        self.keyfile = os.path.join(RUNTIME_DIR, self.name + ".key")
        fd = os.open(self.keyfile, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(self.key + "\n")
        p = plan
        try:
            extra = list(entry.args())
            cmd = [engine.tool("llama-server"), "-m", p["model"], "-c", str(p["ctx"]),
                   "-t", str(p["threads"]), "--fit", "off", "-np", "1", "--host", HOST, "--port", str(self.port),
                   "--api-key-file", self.keyfile, "--no-ui", "-a", entry.name,
                   "--cache-ram", str(p.get("cache_ram_mib", 0))]
            if slot_dir and not _has_flag(extra, "--slot-save-path"):
                cmd += ["--slot-save-path", slot_dir]
            cmd += extra
            da_kw = {}
            n_cpu_ffn = p.get("n_cpu_ffn", 0)
            if n_cpu_ffn:
                da_kw["n_cpu_ffn"] = n_cpu_ffn
            if backend:
                da_kw["backend"] = backend
            dargs, env = engine.device_args(p["ngl"], card, p["n_cpu_moe"], p.get("moe_cache_mib", 0), **da_kw)
            cmd += dargs
            if p.get("ctx_checkpoints") is not None and not _has_flag(extra, "--ctx-checkpoints"):
                cmd += ["--ctx-checkpoints", str(p["ctx_checkpoints"])]
            if p.get("cache_type_k") and not _has_flag(extra, "--cache-type-k"):
                cmd += ["--cache-type-k", str(p["cache_type_k"])]
            if p.get("cache_type_v") and not _has_flag(extra, "--cache-type-v"):
                cmd += ["--cache-type-v", str(p["cache_type_v"])]
            if p.get("draft_ngl") is not None and not _has_flag(extra, "--spec-draft-ngl"):
                cmd += ["--spec-draft-ngl", str(p["draft_ngl"])]
            if p.get("no_repack") and not _has_flag(extra, "--no-repack") and not _has_flag(extra, "--repack"):
                cmd += ["--no-repack"]
            if p.get("load_mode") and not any(_has_flag(extra, f) for f in ("--load-mode", "--mmap", "--no-mmap", "--mlock")):
                cmd += ["--load-mode", str(p["load_mode"])]
            if (p.get("mmproj_offload") is False
                    and not _has_flag(extra, "--mmproj-offload")
                    and not _has_flag(extra, "--no-mmproj-offload")):
                cmd += ["--no-mmproj-offload"]
            cache_reuse = p.get("cache_reuse") or 0
            if cache_reuse > 0 and not _has_flag(extra, "--cache-reuse"):
                supports_fn = getattr(engine, "supports_flag", None)
                if callable(supports_fn) and supports_fn(os.path.dirname(cmd[0]), "--cache-reuse"):
                    cmd += ["--cache-reuse", str(cache_reuse)]
            moe_share = p.get("moe_cache_cpu_share") or 0
            if moe_share > 0 and not _has_flag(extra, "--moe-cache-cpu-share"):
                supports_fn = getattr(engine, "supports_flag", None)
                if callable(supports_fn) and supports_fn(os.path.dirname(cmd[0]), "--moe-cache-cpu-share"):
                    cmd += ["--moe-cache-cpu-share", str(moe_share)]
            with open(os.path.join(out, "plan.json"), "w") as f:
                json.dump({**p, "cmd": cmd, "env": env, "fence": fence.mode()[0]}, f, indent=1)
            self.logf = open(os.path.join(out, "engine.log"), "w")
            self.started = time.monotonic()
            # own session: Ctrl-C in the terminal reaches lodger only, which then stops the engine itself
            self.fence = fence.Fenced(cmd, env, unit_props(p), stdout=self.logf, stderr=subprocess.STDOUT,
                                      new_session=True, name=self.name)
        except BaseException:
            self.forget_keyfile()
            if self.logf:
                self.logf.close()
            raise
        with Engine._lock:
            Engine.all.append(self)              # from here on, lodger's exit stops it whatever happens next
        self.proc = self.fence.proc
        try:
            wd_kw = {"log": os.path.join(out, "engine.log"), "keep": p["keep"], "card": card}
            opt_wd = {}
            cpu_weights = int(p.get("cpu_weights", p.get("ram_weights", 0)) or 0)
            if cpu_weights:
                opt_wd["cpu_weights"] = cpu_weights
            if on_evict is not None:
                opt_wd["on_evict"] = (
                    (lambda info, _cb=on_evict, _eng=self: _cb(_eng, info))
                    if _wants_engine_arg(on_evict) else on_evict
                )
            if "ngl" in p:
                opt_wd["ngl"] = p["ngl"]
            if p.get("ngl_layers") is not None:
                opt_wd["ngl_layers"] = p["ngl_layers"]
            n_layer = p.get("layers") if p.get("layers") is not None else p.get("n_layer")
            if n_layer is not None:
                opt_wd["n_layer"] = n_layer
            if "n_cpu_moe" in p:
                opt_wd["n_cpu_moe"] = p["n_cpu_moe"] or 0
            if "n_cpu_ffn" in p:
                opt_wd["n_cpu_ffn"] = p["n_cpu_ffn"] or 0
            if opt_wd:
                try:
                    params = inspect.signature(Watchdog).parameters
                    has_var = any(par.kind == inspect.Parameter.VAR_KEYWORD for par in params.values())
                    for k, v in opt_wd.items():
                        if has_var or k in params:
                            wd_kw[k] = v
                except (TypeError, ValueError):
                    wd_kw.update(opt_wd)
            self.wd = Watchdog(self.fence, bool(p["ngl"]), out, **wd_kw)
            self.wd.start()
        except BaseException:                    # never leave a model running without its watchdog
            self.fence.stop()
            with Engine._lock, contextlib.suppress(ValueError):
                Engine.all.remove(self)
            self.forget_keyfile()
            self.logf.close()
            raise
        try:
            # which card and backend, for calibration
            self.card = card_fields(bool(p["ngl"]), card, backend=backend) if backend else card_fields(bool(p["ngl"]), card)
        except (Exception, SystemExit):
            self.card = {}

    def register_conn(self, conn):
        """Track an open upstream HTTPConnection so soft-evict or planned move can abort decode promptly."""
        with Engine._lock:
            lock = self.__dict__.setdefault("_conn_lock", threading.Lock())
        with lock:
            if self.__dict__.get("_aborted"):
                return
            self.__dict__.setdefault("_conns", set()).add(conn)

    def unregister_conn(self, conn):
        lock = self.__dict__.get("_conn_lock")
        if lock is None:
            return
        with lock:
            conns = self.__dict__.get("_conns")
            if conns is not None:
                conns.discard(conn)

    def abort_active_conns(self):
        """Shut down all open upstream HTTP connections immediately so llama-server halts decode and leaves slot 0 idle."""
        self._aborted = True
        lock = self.__dict__.get("_conn_lock")
        if lock is None:
            return
        with lock:
            self._aborted = True
            conns = list(self.__dict__.get("_conns") or ())
            if "_conns" in self.__dict__:
                self._conns.clear()
        for c in conns:
            with contextlib.suppress(Exception):
                sock = getattr(c, "sock", None) or getattr(c, "_lodger_sock", None)
                if isinstance(sock, socket.socket):
                    with contextlib.suppress(OSError):
                        sock.shutdown(socket.SHUT_RDWR)
                elif not isinstance(c, http.client.HTTPConnection):
                    if sock is not None:
                        with contextlib.suppress(OSError):
                            sock.shutdown(socket.SHUT_RDWR)
                    c.close()

    def alive(self):
        return self.proc.poll() is None

    def watched(self):
        """Is the watchdog still on duty? (If its thread died before the model stopped, nothing would stop it.)"""
        if hasattr(self.wd, "watching"):
            return self.wd.watching(stale=10)
        return self.wd.healthy(stale=10) or self.fence.gone()

    def auth(self):
        return {"Authorization": f"Bearer {self.key}"}

    def forget_keyfile(self):
        with contextlib.suppress(FileNotFoundError):
            os.remove(self.keyfile)

    def wait_ready(self, limit=600, abort=lambda: False):
        """Wait until the engine answers. /health needs no key, and the key is only sent once the program on the
        port is known to be the engine (see port_owned)."""
        while time.monotonic() - self.started < limit and self.alive() and not abort():
            try:
                c = http.client.HTTPConnection(HOST, self.port, timeout=2)
                c.request("GET", "/health")
                ok = c.getresponse().status == 200
                c.close()
                if ok:
                    if not port_owned(self.port, self.fence.pids()):
                        self.wd.reason = self.wd.reason or f"another program took the engine's port {self.port}"
                        return False
                    self.forget_keyfile()
                    self.ready_at = time.monotonic()
                    return True
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(0.5)
        return False

    def stop(self):
        """Planned stop (not the watchdog). Disarm the watchdog first so it cannot fire concurrently and
        pollute reasons or calibration during a clean stop."""
        self.stopping = True
        wd = getattr(self, "wd", None)
        if wd is not None and getattr(wd, "stop_flag", None) is not None:
            wd.stop_flag.set()
        self.abort_active_conns()
        self.fence.stop()
        self.finish()

    def finish(self):
        with Engine._lock:
            lock = self.__dict__.setdefault("_finish_lock", threading.Lock())
        with lock:
            if self.__dict__.get("_finished"):
                return
            self._finished = True
            self.forget_keyfile()
            self.abort_active_conns()
            if self.logf.closed:
                return
            self.wd.stop_flag.set()
            self.wd.join(timeout=5)
            self.logf.close()
            if self.fence.pids():
                self.fence.stop()
            else:
                self.fence.close()
            with Engine._lock, contextlib.suppress(ValueError):
                Engine.all.remove(self)
            # learn: planned vs really used on the card (only once it had loaded and run a little)
            if self.plan["ngl"] and self.ready_at and time.monotonic() - self.ready_at > 10:
                integrated = bool(getattr(self.wd.card, "integrated", False) or self.plan.get("shared_memory"))
                gpu_real = self.wd.peak["model_vram"] + (self.wd.peak["model_gtt"] if integrated else 0)
                with open(os.path.join(RUNS, "calibration.jsonl"), "a") as f:
                    f.write(json.dumps({"time": time.strftime("%F %T"), "model": self.entry.name, "ngl": self.plan["ngl"],
                                        "n_cpu_moe": self.plan["n_cpu_moe"], "ctx": self.plan["ctx"],
                                        "gpu_est": self.plan["gpu_est"], "llama_gpu_est": self.plan.get("llama_gpu_est"),
                                        "beside_llama": self.plan.get("beside_llama", 0),
                                        "proj_work_est": self.plan.get("proj_work_est", 0),
                                        "vision_used": bool(getattr(self, "vision_used", False)),
                                        "gpu_real": gpu_real or None, "stopped": self.wd.reason,
                                        "run": os.path.basename(self.out), "via": "serve", **self.card}) + "\n")


def _snapshot_entry(e):
    snap = copy.copy(e)
    if isinstance(getattr(e, "settings", None), dict):
        snap.settings = dict(e.settings)
    return snap


def _pick_default(models, preferred=None, fallback=None):
    if preferred and preferred in models and not models[preferred].skip:
        return preferred
    if fallback and fallback in models and not models[fallback].skip:
        return fallback
    return next((n for n, e in models.items() if not e.skip), next(iter(models)))


class Lodger(SlotManagerMixin):
    _unloading = None

    def __init__(self, a, models, default):
        self.a = a
        self.models = models                  # name -> catalog.Entry
        self.cur = models[default]            # the model loaded (or to load next)
        self.default = default
        self.switch_to = None                 # a request is waiting for this model
        self.switch_ticket = 0                # ... and its place in line: requests that came before it go first
        self.ticket = 0                       # requests take numbers as they come in
        self.waiting = {}                     # requests waiting for an engine: token -> (model, ticket)
        self.busy = {}                        # engine -> answers being written on it now
        self.cv = threading.Condition()
        self.engine = None
        self._unloading = None
        self.launching = None                 # Entry currently being launched in _launch()
        self.launch_gen = 0
        self.ready = False
        self.active = 0
        self.why = "starting"
        self.why_off_card = None if a.allow_gpu else "the graphics card is only used when you allow it (--allow-gpu)"
        self.last_aside = 0.0
        self.quiet_since = time.monotonic()
        self.quiet_needed = QUIET_SECONDS     # doubles each time the model has to step aside soon after growing back
        self.nb = self.nb_thread = None       # the monitor's watch on the card, and its thread (see card_settled)
        self.card_since = None
        self.events = []                      # (time, text) shown in /lodger/status
        self.force_off_card = False
        self.waiting_for_card = False         # off the card temporarily, and CPU fallback would thrash the disk
        self._slow_off_card = False
        self.closing = False
        self._starting = False
        self._tick_now = False
        self._grow_in_progress = False
        self.asleep = bool(a.idle)            # with --idle: load a model on the first request, not at start
        self.wake = False
        self.last_used = time.monotonic()
        self.last_note = 0.0
        self.last_fail = None                 # why the last engine didn't start
        self.failed = {}                      # name -> (time it may be tried again, why it didn't start)
        self.failures = 0                     # the current model's starts that failed in a row
        self.retry_at, self.retry_delay = 0.0, 10
        self.ollama = None                    # where Ollama's API is answered, or why not
        self.t_start = time.monotonic()
        self.last_power = 0.0                 # when the power source was last looked at
        self.unload_wanted = None             # why the loaded model is to be unloaded (removed from the list), or None
        self.next_ctx = {}                    # model -> its context from its next start (it changed while loaded)
        self.auto_ctx = set()                 # models whose context lodger decided (none in models.toml)
        self.auto_ctx_full = set()            # ... of those, models whose decided context fit fully on the card
        self.reload_wanted = None             # why the model list is to be read again (SIGHUP), or None
        self.reloading = threading.Lock()
        self.prepare_lock = threading.Lock()
        self.prepare_gen = 0
        self.requests = 0
        self.continuations = 0
        self.moves = 0
        self.shrinks = 0
        self.slot_saves = 0
        self.slot_restores = 0
        self.slot_restore_ms_last = None
        self.extra_leave_gpu = 0
        self.blocker_pids = ()
        self.blocker_app = None
        self.yield_until = 0.0
        self.evict_req = None
        self.grow_wanted = False
        self._event_cv = threading.Condition()
        self._event_seq = 0
        self._event_log = collections.deque(maxlen=EVENT_HISTORY)
        self.conf = {n: self.fingerprint(e) for n, e in models.items()}   # each model as models.toml had it
        self.models_file = catalog.CONFIG
        self.aliases = {} if getattr(a, "files", None) else _load_aliases(self.models_file)
        self.models_seen, self.models_changed_at = self.models_stat(), None
        self.models_read, self.models_error = time.time(), None
        self.monitor_error = None
        self.clock_off = time.time() - time.monotonic()   # moves when the PC sleeps or the clock is set (clock())
        self.grace_until = 0.0                # monotonic: until then a stale watchdog heartbeat may be the clock's doing
        self.out = os.path.join(RUNS, time.strftime("%Y-%m-%d-%H%M%S") + "-serve")
        os.makedirs(self.out)
        self.warm_slot_dir = os.path.join(self.out, "slots")
        self._slot_dir_is_tmpfs = False
        self._shm_root = None
        self._shm_finalizer = None
        self._deferred_demote = {}
        self._deferred_warm_remove = set()
        self.slot_dir = self._init_slot_dir()
        ram_total = sysmem.meminfo().get("MemTotal", 0)
        if self._slot_dir_is_tmpfs:
            self.max_slot_bytes = min(4 * GiB, max(512 * MiB, ram_total // 6)) if ram_total else 4 * GiB
        else:
            self.max_slot_bytes = min(8 * GiB, max(1 * GiB, ram_total // 4)) if ram_total else 4 * GiB
        self.max_warm_slot_bytes = min(8 * GiB, max(1 * GiB, ram_total // 4)) if ram_total else 4 * GiB
        self.saved_slots = {}
        self._slot_lock = threading.Lock()
        self._startup_cfg = {
            "port": getattr(a, "port", 8181),
            "ollama_port": getattr(a, "ollama_port", 11434),
            "api_key_file": getattr(a, "api_key_file", None),
            "ollama": getattr(a, "ollama", None),
        }

    def close(self):
        """Clean up slot files, any /dev/shm tmpfs slot directory, and wake SSE event subscribers."""
        self._clear_slots()
        shm_root = getattr(self, "_shm_root", None)
        if shm_root:
            _cleanup_shm_dir(shm_root)
            self._shm_root = None
            fin = getattr(self, "_shm_finalizer", None)
            if fin is not None:
                fin.detach()
        ev_cv = getattr(self, "_event_cv", None)
        if ev_cv is not None:
            with ev_cv:
                ev_cv.notify_all()

    def _next_switch(self):
        return min(((m, t) for m, t in self.waiting.values()
                    if m is not self.cur and not m.skip and not self.cooling(m)),
                   key=lambda mt: mt[1], default=None)

    def _apply_serve_config(self, cfg):
        sc = cfg.get("serve") or {}
        cli_set = getattr(self.a, "cli_set", set())
        was_allowed = bool(self.a.allow_gpu)
        restart_changed = []
        for k in ("port", "ollama_port", "api_key_file"):
            if k not in cli_set and k in self._startup_cfg and sc.get(k) != self._startup_cfg[k]:
                restart_changed.append(k)
        if "ollama" not in cli_set and self._startup_cfg.get("ollama") is not None:
            if bool(cfg.get("ollama", False)) != bool(self._startup_cfg["ollama"]):
                restart_changed.append("ollama")
        if restart_changed:
            self.note(f"settings for {', '.join(restart_changed)} changed in config.toml "
                      "(restart lodger serve for them to take effect)")
        if "backend" not in cli_set and "backend" in sc:
            self.a.backend = None if sc["backend"] == "auto" else sc["backend"]
        if "allow_gpu" not in cli_set and "allow_gpu" in sc:
            allow = bool(sc["allow_gpu"])
            if getattr(self.a, "backend", None) == "cpu":
                allow = False
            self.a.allow_gpu = allow
        elif getattr(self.a, "backend", None) == "cpu" and "allow_gpu" not in cli_set:
            self.a.allow_gpu = False
        if "threads" not in cli_set and "threads" in sc:
            self.a.threads = sc["threads"]
        if "leave_gpu" not in cli_set and "leave_gpu" in sc:
            self.a.leave_gpu = sc["leave_gpu"]
        if "idle" not in cli_set and "idle" in sc:
            self.a.idle = sc["idle"]
        if "default" not in cli_set and "default" in sc:
            self.a.default = sc["default"]
        if "pause" not in cli_set and "pause" in sc:
            self.a.pause = list(sc["pause"])
        off_msg = "the graphics card is only used when you allow it (--allow-gpu)"
        if not self.a.allow_gpu:
            self.grow_wanted = False
            if not self.why_off_card:
                self.why_off_card = off_msg
            on_card_or_launching = bool(
                (self.engine and self.engine.where == "card")
                or (was_allowed and self.launching is not None)
                or getattr(self, "_grow_in_progress", False)
            )
            if on_card_or_launching and not self.force_off_card:
                self.force_off_card = off_msg
                self._tick_now = True
        elif self.a.allow_gpu and self.why_off_card == off_msg:
            self.why_off_card = None
        self.last_power = 0.0

    def clock(self):
        """Did the PC sleep, or the clock get set, since the last look? The monotonic clock stops while the PC is
        suspended, the wall clock doesn't. After such a jump the watchdog's heartbeat (wall time) looks stale until
        its next round, so it gets a short grace instead of its model being stopped; and the card wasn't watched
        meanwhile, so its quiet time starts again."""
        off = time.time() - time.monotonic()
        jump, self.clock_off = off - self.clock_off, off
        if abs(jump) > 5:
            self.grace_until = time.monotonic() + 15
            self.quiet_since = time.monotonic()
            self.note(f"the PC slept or its clock was set ({jump / 60:+.0f} min): carrying on")
        return jump

    def watched(self, e):
        """Is engine `e`'s watchdog on duty (or, just after the clock jumped, not yet known to be off it)?"""
        self.clock()
        return e.watched() or time.monotonic() < self.grace_until

    @staticmethod
    def fingerprint(e):
        """A model as the model list gives it (file, settings, context, skip) and its file's size and time: when
        this changes, lodger plans the model afresh."""
        try:
            st = os.stat(e.path)
            stamp = (st.st_mtime_ns, st.st_size)
        except (OSError, TypeError):
            stamp = None
        return (e.path, json.dumps(getattr(e, "settings", None), sort_keys=True, default=str), e.ctx, e.skip, stamp)

    def models_stat(self):
        try:
            st = os.stat(self.models_file)
            return st.st_mtime_ns, st.st_size
        except OSError:
            return None

    def watch_models(self, now):
        """Read the model list again once models.toml changed and then stayed the same for 3 s (an editor may
        still be writing it)."""
        seen = self.models_stat()
        if seen != self.models_seen:
            self.models_seen, self.models_changed_at = seen, now
        elif self.models_changed_at and now - self.models_changed_at >= 3:
            self.models_changed_at = None
            self.reload(f"{self.models_file} changed")

    def reload(self, why):
        """Read the model list and config.toml again: new models are served, removed ones no longer (an answer
        being written finishes first), and a model whose settings or file changed is planned afresh from its next
        start (the same object, so requests in flight keep it). A broken file leaves the previous models/settings
        untouched. True if read cleanly."""
        with self.reloading:
            cfg = None
            if os.path.exists(config.PATH):
                try:
                    new_cfg, cfg_errors, cfg_warnings = config.check()
                    for w in cfg_warnings:
                        if w not in config._warned:
                            config._warned.add(w)
                            self.note(f"warning: {w}")
                    if cfg_errors:
                        self.models_error = f"{config.PATH}: " + "; ".join(cfg_errors)
                        self.note(self.models_error + "; keeping previous settings")
                        return False
                    cfg = new_cfg
                except (Exception, SystemExit) as ex:
                    self.models_error = f"{config.PATH} couldn't be read again ({ex}); keeping previous settings"
                    self.note(self.models_error)
                    return False
            try:
                models, default = catalog.load(self.a.files or None, self.models_file)
                if not models:
                    raise ValueError("it lists no models")
            except (Exception, SystemExit) as ex:   # unreadable, not TOML, or wrong types (defaults = "x")
                self.models_error = f"{self.models_file} couldn't be read again ({ex}); serving the models read before"
                self.note(self.models_error)
                return False
            new_aliases = {} if self.a.files else _load_aliases(self.models_file)
            if cfg is not None:
                config.use(cfg)
            changes = []
            with self.cv:
                if cfg is not None:
                    self._apply_serve_config(cfg)
                if new_aliases != getattr(self, "aliases", {}):
                    self.aliases = new_aliases
                    changes.append("updated aliases")
                out = {}
                for name, new in models.items():
                    cur, fp = self.models.get(name), self.fingerprint(new)
                    if cur is None:
                        out[name] = new
                        changes.append(f"added {name}")
                    else:
                        out[name] = cur
                        if self.conf.get(name) != fp:
                            self.auto_ctx.discard(name)       # decided again from its new settings
                            self.auto_ctx_full.discard(name)
                            self._clear_slots(name)
                            loaded = ((self.engine and self.engine.entry is cur) or (self.launching is cur)
                                      or (self._unloading and self._unloading.entry is cur))
                            path_changed = cur.path != new.path
                            running = cur.ctx
                            cur.__dict__.update(new.__dict__)
                            if loaded:
                                # the running engine keeps its context (status, plans for a move) until it stops
                                self.next_ctx[name], cur.ctx = cur.ctx, running
                                if path_changed:
                                    if self.launching is cur:
                                        self.launch_gen += 1
                                    if self.engine and self.engine.entry is cur:
                                        self.unload_wanted = f"{name}: model file changed"
                            changes.append(f"changed {name}" + (" (from its next start)" if loaded else ""))
                    self.conf[name] = fp
                for name, cur in self.models.items():
                    if name not in out:
                        cur.skip = "removed from the model list"
                        self.conf.pop(name, None)
                        self.next_ctx.pop(name, None)
                        self._clear_slots(name)
                        changes.append(f"removed {name}")
                self.models = out
                self.default = _pick_default(out, self.a.default, default)
                if self.switch_to is not None and (self.switch_to.skip or self.switch_to is not out.get(self.switch_to.name)):
                    nxt = self._next_switch()
                    self.switch_to, self.switch_ticket = nxt if nxt else (None, 0)
                if self.cur is not out.get(self.cur.name) or self.cur.skip:   # the loaded model was removed
                    why = self.cur.skip or "removed from the model list"
                    if self.engine:
                        self.unload_wanted = f"{self.cur.name}: {why}"           # once its answers are written
                    else:
                        self.cur = out[self.default]
                        self.waiting_for_card = False
                        self.asleep = self.asleep or self.switch_to is None     # nothing loads until asked
                        self.launch_gen += 1
                self.models_read, self.models_error = time.time(), None
                self.prepare_gen += 1
                self.cv.notify_all()
            self.note(f"read the model list again ({why}): " + (", ".join(changes) or "nothing changed"))
        threading.Thread(target=self.prepare, daemon=True).start()   # new models' contexts, pi's list
        return True

    def unplugged(self):
        """Why the model should leave the graphics card now: the PC runs on battery and gpu_on_battery is off
        (lodger doesn't start work on the card then, and work already there would drain the battery). None if not."""
        card = sysmem.dgpu()
        detail = gpus.blocked_on_battery(card, gpu_on_battery=bool(config.get().get("gpu_on_battery")),
                                         include_integrated=False)
        if not detail:
            return None
        return f"{detail}: the graphics card is used only when plugged in (gpu_on_battery in config.toml)"

    def _record_event(self, kind, text, append_legacy=False, **extra):
        ev_cv = getattr(self, "_event_cv", None)
        if ev_cv is None:
            if append_legacy:
                self.events = (self.events + [(time.strftime("%H:%M:%S"), text)])[-20:]
            return
        with ev_cv:
            if append_legacy:
                self.events = (self.events + [(time.strftime("%H:%M:%S"), text)])[-20:]
            self._event_seq = getattr(self, "_event_seq", 0) + 1
            ev = {"id": self._event_seq, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": kind, "msg": text}
            if extra:
                ev.update(extra)
            self._event_log.append(ev)
            ev_cv.notify_all()

    def note(self, text):
        log(text)
        self._record_event("info", text, append_legacy=True)

    def emit(self, kind, text, **extra):
        """Log a note and publish a typed structured event on /lodger/events (safe if tests override self.note)."""
        if "note" not in self.__dict__:
            log(text)
            self._record_event(kind, text, append_legacy=True, **extra)
        else:
            self.note(text)
            self._record_event(kind, text, append_legacy=False, **extra)

    def find(self, name):
        """The model a request names: exact, case-insensitive, or [aliases] target; none/'lodger' = the loaded one."""
        with self.cv:
            models = dict(self.models)
            cur = self.cur
            aliases = dict(getattr(self, "aliases", None) or {})
        if not name or name == "lodger":
            return cur if not cur.skip else next((m for m in models.values() if not m.skip), None)
        e = models.get(name) or next((m for n, m in models.items() if n.lower() == name.lower()), None)
        if e is None:
            target = _resolve_alias(name, aliases, models=models)
            if target:
                e = models.get(target) or next((m for n, m in models.items() if n.lower() == target.lower()), None)
        return e if e and not e.skip else None

    def available(self):
        with self.cv:
            return [e for e in self.models.values() if not e.skip]

    def cooling(self, entry):
        """Why `entry` didn't start a little while ago (lodger tries again after FAIL_COOLDOWN), or None."""
        until, why = self.failed.get(entry.name, (0, None))
        return why if time.monotonic() < until else None

    def decide_ctx(self, entry, again=False):
        """A model's context for this session: automatic (see plan.CTX_CAP/CTX_SHARE) for where it runs.
        When the graphics card is allowed and fits the model, its context is decided from the card so tight
        CPU RAM does not shrink the GPU context (CPU fallback trims via min_ctx if needed). Planning only.
        again: the model starts from unloaded; a context lodger decided may grow now (it was decided while
        something else held memory), or step down to a full-GPU context if keeping the old one would spill
        layers/experts to the processor (while no saved slot depends on the old size)."""
        with self.cv:
            if entry.skip or (entry.ctx and not (again and entry.name in self.auto_ctx)):
                return
            gen = self.prepare_gen
            orig_conf = self.conf.get(entry.name)
            snap = _snapshot_entry(entry)
            backend = getattr(self.a, "backend", None)
        cpu_ctx = None
        try:
            cpu_kw = dict(cpu_only=True, threads=self.a.threads, why_gpu_off="deciding the context",
                          extra=snap.planning_args())
            if backend:
                cpu_kw["backend"] = backend
            p = _call_planner_make(snap.path, **cpu_kw)
        except (Exception, SystemExit) as ex:   # e.g. a file type this llama.cpp can't read
            if again:
                return                            # it was read before: keep the context it has
            with self.cv:
                if (self.prepare_gen != gen or self.models.get(entry.name) is not entry
                        or self.conf.get(entry.name) != orig_conf or entry.ctx):
                    return
                entry.skip = f"can't be read by this llama.cpp build ({short_error(ex)})"
            log(f"{entry.name}: {entry.skip}")
            return
        if not p["refuse"]:
            cpu_ctx = p["ctx"]
        card_full = False
        card_ctx = None
        if self.a.allow_gpu:
            # as if lodger's own model weren't on the card: that memory is freed before this one loads
            try:
                with self.cv:
                    e = self.engine
                card = sysmem.dgpu()
                mine = 0
                if e and e.where == "card" and e.alive():
                    peak = getattr(e.wd, "peak", {}) or {}
                    mine = peak.get("model_vram", 0) + (peak.get("model_gtt", 0) if card and card.integrated else 0)
                    mine = mine or e.plan["gpu_bytes"]
                free = card.free() if card else None    # None: can't be read, so plan from what's there now
                gpu_kw = dict(leave_gpu=self.a.leave_gpu * MiB, threads=self.a.threads,
                              extra=snap.planning_args(), vram_free=free + mine if free is not None else None)
                if backend:
                    gpu_kw["backend"] = backend
                p = _call_planner_make(snap.path, **gpu_kw)
                if not p["refuse"] and p["ngl"]:
                    card_ctx = p["ctx"]
                    card_full = ((p.get("layers") is None or p.get("ngl_layers") == p.get("layers"))
                                 and not p.get("n_cpu_moe") and not p.get("n_cpu_ffn"))
            except (Exception, SystemExit) as ex:   # the processor plan worked: the model runs there at least
                log(f"{entry.name}: planning for the graphics card failed, context from the processor's plan ({str(ex)[:120]})")
        ctx = card_ctx if card_ctx is not None else (cpu_ctx if cpu_ctx is not None else planner.MIN_CTX)
        pi_sync = None
        with self.cv:
            if (self.prepare_gen != gen or self.models.get(entry.name) is not entry
                    or self.conf.get(entry.name) != orig_conf):
                return
            if again:
                if entry.name not in self.auto_ctx:
                    return
                if ctx > (entry.ctx or 0):
                    # Don't grow context by falling out of a full-GPU placement into partial CPU offload
                    # (when less VRAM is free, step 2 of place_on_gpu can pick a longer context with CPU layers).
                    if entry.name in self.auto_ctx_full and not card_full:
                        return
                    self.note(f"{entry.name}: context {entry.ctx} -> {ctx} (more memory free than when it was decided)")
                    entry.ctx = ctx
                    if card_full:
                        self.auto_ctx_full.add(entry.name)
                    if self.a.port == 8181 and config.extra("pi"):
                        pi_sync = ([model_info(e) for e in self.available()], self.default)
                else:
                    with self._get_slot_lock():
                        has_saved_slot = entry.name in (getattr(self, "saved_slots", None) or {})
                    if (entry.name in self.auto_ctx_full and card_full
                            and card_ctx is not None and card_ctx < (entry.ctx or 0)
                            and not has_saved_slot):
                        self.note(f"{entry.name}: context {entry.ctx} -> {ctx} (keeping all layers on the graphics card)")
                        entry.ctx = ctx
                        if self.a.port == 8181 and config.extra("pi"):
                            pi_sync = ([model_info(e) for e in self.available()], self.default)
                if pi_sync:
                    models_snap, default = pi_sync
                else:
                    return
            else:
                if entry.ctx:
                    return
                entry.ctx = ctx
                self.auto_ctx.add(entry.name)
                if card_full:
                    self.auto_ctx_full.add(entry.name)
                return
        write_pi_config(self.a.port, models_snap, default, pi_key(self.a.api_key, self.a.api_key_file))

    def _models_snapshot(self, avail, name=None):
        if name is None:
            return [model_info(e) for e in avail]
        want = name.lower()
        entry = (next((e for e in avail if e.name == name), None)
                 or next((e for e in avail if e.name.lower() == want), None))
        return [model_info(entry)] if entry else []

    def prepare(self):
        """At start: work out every model's context (cached after the first time), then tell pi about them."""
        with self.prepare_lock:
            with self.cv:
                gen = self.prepare_gen
                entries = list(self.models.values())
            for e in entries:
                with self.cv:
                    if self.closing or gen != self.prepare_gen:
                        return
                    if e.skip:
                        continue
                self.decide_ctx(e)
            with self.cv:
                if self.closing or gen != self.prepare_gen:
                    return
                ok = self.available()
                ready_msg = f"{len(ok)} models ready to serve: " + ", ".join(f"{e.name} ({e.ctx})" for e in ok)
                skipped = [(e.name, e.skip) for e in self.models.values() if e.skip]
                default = self.default
                want_pi = self.a.port == 8181 and config.extra("pi")
                pi_models = [model_info(e) for e in ok] if want_pi else None
            log(ready_msg)
            for name, why in skipped:
                log(f"not served: {name}: {why}")
            if want_pi:
                write_pi_config(self.a.port, pi_models, default,
                                pi_key(self.a.api_key, self.a.api_key_file))

    def ensure_ctx(self, name=None):
        """Ensure automatic contexts are decided for available models (or `name`) and return a snapshot."""
        want = name.lower() if name is not None else None
        with self.cv:
            if self.closing:
                return []
            avail = self.available()
            pending = [e for e in avail
                       if e.ctx is None and (want is None or e.name.lower() == want)]
            if not pending:
                return self._models_snapshot(avail, name)
        with self.prepare_lock:
            while True:
                with self.cv:
                    if self.closing:
                        return []
                    gen = self.prepare_gen
                    avail = self.available()
                    todo = [e for e in avail
                            if e.ctx is None and (want is None or e.name.lower() == want)]
                    if not todo:
                        return self._models_snapshot(avail, name)
                for e in todo:
                    with self.cv:
                        if self.closing:
                            return []
                        if gen != self.prepare_gen:
                            break
                        if e.skip or e.ctx is not None:
                            continue
                    self.decide_ctx(e)
                else:
                    with self.cv:
                        if self.closing:
                            return []
                        if gen == self.prepare_gen:
                            return self._models_snapshot(self.available(), name)

    def yield_remaining(self, now=None):
        now = time.monotonic() if now is None else now
        return max(0.0, getattr(self, "yield_until", 0.0) - now)

    def yielded(self, now=None):
        return self.yield_remaining(now) > 0

    def _is_degraded_gpu(self, e):
        if not e or e.where != "card":
            return False
        if getattr(self, "extra_leave_gpu", 0) > 0:
            return True
        p = getattr(e, "plan", None) or {}
        if "degraded" in p:
            return bool(p["degraded"])
        layers = p.get("layers")
        ngl_layers = p.get("ngl_layers")
        return bool(
            (p.get("n_cpu_moe") or 0) > 0
            or (p.get("n_cpu_ffn") or 0) > 0
            or (layers and ngl_layers is not None and ngl_layers < layers)
        )

    @staticmethod
    def _engine_ram(e):
        """Approximate RAM (bytes) currently held by engine `e`, freed when `e` stops."""
        f = getattr(e, "fence", None)
        if f is not None:
            own = getattr(f, "own_memory", None)
            if callable(own):
                with contextlib.suppress(Exception):
                    val = own()
                    if val and val > 0:
                        return int(val)
            mem = getattr(f, "memory", None)
            if callable(mem):
                with contextlib.suppress(Exception):
                    res = mem()
                    if res and res[0] and res[0] > 0:
                        return int(res[0])
        plan = getattr(e, "plan", None) or {}
        return int(plan.get("ram_anon_est", 0) or 0)

    def _call_make_plan(self, on_card, card=planner.AUTO, *, extra_leave=None, ram_credit=0, vram_free=None):
        """Call self.make_plan keeping the 1/2-arg signature when optional kwargs are default (preserves test mocks)."""
        if extra_leave is None and not ram_credit and vram_free is None:
            return self.make_plan(on_card) if card is planner.AUTO else self.make_plan(on_card, card)
        kw = {}
        if extra_leave is not None:
            kw["extra_leave"] = extra_leave
        if ram_credit:
            kw["ram_credit"] = ram_credit
        if vram_free is not None:
            kw["vram_free"] = vram_free
        return self.make_plan(on_card, card, **kw)

    def make_plan(self, on_card, card=planner.AUTO, extra_leave=None, ram_credit=0, vram_free=None):
        for _ in range(8):
            with self.cv:
                if self.closing:
                    return {"refuse": "lodger is stopping"}
                e = self.cur
                gen = self.prepare_gen
                orig_conf = self.conf.get(e.name)
            self.decide_ctx(e)
            with self.cv:
                if self.closing:
                    return {"refuse": "lodger is stopping"}
                if e is not self.cur or self.prepare_gen != gen or self.conf.get(e.name) != orig_conf:
                    continue
                snap = _snapshot_entry(e)
                backend = getattr(self.a, "backend", None)
                break
        else:
            return {"refuse": "the model list kept changing while planning"}
        if snap.skip:
            return {"refuse": snap.skip}
        if snap.ctx is None:
            return {"refuse": f"{snap.name}: context is not decided yet"}
        extra_gpu = getattr(self, "extra_leave_gpu", 0) if extra_leave is None else max(0, int(extra_leave))
        leave = self.a.leave_gpu * MiB + extra_gpu
        pin_kv = None
        with self._get_slot_lock():
            saved = (getattr(self, "saved_slots", None) or {}).get(snap.name)
        if saved:
            _, spath, _, sctk, sctv = _unpack_slot(saved)
            if spath == snap.path and sctk and sctv:
                pin_kv = (sctk, sctv)
        kw = dict(
            target_ctx=snap.ctx,
            min_ctx=snap.ctx if on_card else self.a.min_ctx,
            cpu_only=not on_card,
            extra=snap.planning_args(),
            leave_gpu=leave,
            threads=self.a.threads,
            device_check=on_card,
            card=card,
            why_gpu_off=None if on_card else (self.why_off_card or "the card is not wanted now"),
        )
        if backend:
            kw["backend"] = backend
        if pin_kv is not None:
            kw["pin_kv"] = pin_kv
        if ram_credit:
            kw["ram_credit"] = int(ram_credit)
        if vram_free is not None:
            kw["vram_free"] = int(vram_free)
        try:
            p = _call_planner_make(snap.path, **kw)
        except (Exception, SystemExit) as ex:   # a failed llama.cpp probe must not take the server down
            if pin_kv is None:
                return {"refuse": f"planning failed: {ex}"}
            kw.pop("pin_kv", None)
            try:
                return _call_planner_make(snap.path, **kw)
            except (Exception, SystemExit) as ex2:
                return {"refuse": f"planning failed: {ex2}"}
        if pin_kv is not None and p.get("refuse"):
            kw.pop("pin_kv", None)
            try:
                return _call_planner_make(snap.path, **kw)
            except (Exception, SystemExit) as ex2:
                return {"refuse": f"planning failed: {ex2}"}
        return p

    def pausable_busy(self):
        for u in self.a.pause:
            if unit_active(u) and unit_vram(u) >= PAUSE_IDLE_VRAM:
                return f"{u} has a model loaded on the graphics card (it's being used)"
        return None

    def others_coming(self):
        """Is another AI server about to need the card? Services in --pause count only while busy."""
        if config.extra("llama_router") and os.path.exists(GAME_GUARD_FLAG):
            return "llama-game-guard paused llama-router for a game"
        busy = self.pausable_busy()
        if busy:
            return busy
        return None if "llama-router" in self.a.pause else router_coming()

    def pause_others(self):
        """Stop idle --pause services before the model takes the card (they could load a model at any moment)."""
        for u in self.a.pause:
            if unit_active(u):
                subprocess.run(["systemctl", "--user", "stop", u], capture_output=True)
                with open(pause_flag(u), "w") as f:
                    f.write(f"{os.getpid()}\n")        # who starts it again (see unpause_all)
                self.note(f"paused {u} (idle) while the model uses the graphics card")

    def unpause(self):
        for u in self.a.pause:
            if os.path.exists(pause_flag(u)) and pause_owner(u) in (None, os.getpid()):
                subprocess.run(["systemctl", "--user", "start", u], capture_output=True)
                with contextlib.suppress(FileNotFoundError):
                    os.remove(pause_flag(u))
                self.note(f"started {u} again (the model left the graphics card)")

    def _on_evict(self, eng, info):
        """Watchdog soft-evict callback: record request and wake the monitor immediately."""
        if eng is None or getattr(eng, "stopping", False):
            return
        req = dict(info) if isinstance(info, dict) else {"kind": "compute", "reason": str(info)}
        req["_engine"] = eng
        with self.cv:
            if getattr(eng, "stopping", False) or eng is getattr(self, "_unloading", None):
                return
            if self.evict_req is None or self.evict_req.get("_engine") is not self.engine:
                self.evict_req = req
            self._tick_now = True
            self.cv.notify_all()

    def _make_engine(self, p, snap, out, card):
        kw = {}
        if getattr(Engine, "_accepts_slot_dir", False):
            kw["slot_dir"] = getattr(self, "slot_dir", None)
        if p.get("ngl") and getattr(Engine, "_accepts_on_evict", False):
            kw["on_evict"] = self._on_evict
        backend = getattr(self.a, "backend", None)
        if backend and getattr(Engine, "_accepts_backend", False):
            kw["backend"] = backend
        return Engine(p, snap, out, card, **kw)

    def launch(self, want_card, card_only=False, extra_leave=None, skip_settle=False, plan_check=None):
        self._did_pause = False
        if extra_leave is None and not skip_settle and plan_check is None:
            e = self._launch(want_card, card_only)
        else:
            kw = {}
            if extra_leave is not None:
                kw["extra_leave"] = extra_leave
            if skip_settle:
                kw["skip_settle"] = skip_settle
            if plan_check is not None:
                kw["plan_check"] = plan_check
            e = self._launch(want_card, card_only, **kw)
        if ((self._did_pause or any(os.path.exists(pause_flag(u)) for u in self.a.pause))
                and not (e and e.where == "card")
                and not (self.engine and self.engine.where == "card" and self.engine.alive())):
            self.unpause()                       # the card isn't ours after all
        return e

    def _launch(self, want_card, card_only=False, extra_leave=None, skip_settle=False, plan_check=None):
        """Start an engine for the current model (card if wanted and possible, else processor) and wait until
        it answers. card_only: give up instead of falling back to the processor. Returns the Engine, or None
        (self.last_fail says why)."""
        with self.cv:
            if self.closing or self.asleep or self.unload_wanted or self.cur.skip:
                return None
            target = self.cur
            prev_launching = self.launching
            self.launching = target
            my_gen = self.launch_gen
            snap = _snapshot_entry(target)
        self._slow_off_card = False
        launched_ok = False
        try:
            card = sysmem.dgpu()                 # one card for the checks, the plan, the command and the watchdog
            if want_card:
                with self.cv:
                    force_pre = self.force_off_card
                    if force_pre and not (self.engine and self.engine.where == "card"):
                        self.force_off_card = False
                rem = self.yield_remaining()
                if rem > 0:
                    self.why_off_card = f"yielded the graphics card ({int(rem)} s left)"
                elif force_pre:
                    self.why_off_card = force_pre if isinstance(force_pre, str) else "asked to move off the card"
                else:
                    self.why_off_card = self.a.allow_gpu and self.pausable_busy()
                if not self.why_off_card:
                    if self.a.allow_gpu:
                        with self.cv:
                            aborted = (self.closing or target.skip or target is not self.cur or self.asleep
                                       or bool(self.unload_wanted) or my_gen != self.launch_gen
                                       or bool(self.force_off_card) or self.yielded())
                        if aborted:
                            return None
                        self._did_pause = True
                        self.pause_others()
                    settled = True if skip_settle else self.card_settled(card)
                    self.why_off_card = gpu_blockers(self.a.allow_gpu, card, settled=settled)
            if card_only and self.why_off_card:
                self.last_fail = self.why_off_card
                return None
            p = self._call_make_plan(want_card and not self.why_off_card, card, extra_leave=extra_leave)
            with self.cv:
                snap = _snapshot_entry(target)
                stale = (self.closing or target.skip or target is not self.cur or self.asleep
                         or bool(self.unload_wanted) or my_gen != self.launch_gen)
            if stale:
                return None
            if p["refuse"] or (card_only and not p["ngl"]):
                self.last_fail = p["refuse"] or "it doesn't fit on the graphics card now"
                if p["refuse"]:
                    self.note(f"can't start {snap.name}: {p['refuse']}")
                return None
            if plan_check is not None and not plan_check(p):
                self.last_fail = "the shrunken plan did not free enough graphics memory"
                return None
            if self.a.allow_gpu and not p["ngl"] and p.get("slow") and (not want_card or self.why_off_card):
                self._slow_off_card = True
                self.last_fail = (f"{snap.name}'s weights don't fit in RAM to run on the processor without reading "
                                  "from the disk; waiting for the graphics card")
                return None
            with Engine._lock:
                n = Engine.count + 1
            out = os.path.join(self.out, f"engine-{n}-{snap.name}-{'card' if p['ngl'] else 'processor'}")
            try:
                os.makedirs(out, exist_ok=True)
                e = self._make_engine(p, snap, out, card)
                e.entry = target
                e._launch_gen = my_gen
            except (Exception, SystemExit) as ex:   # e.g. llama.cpp's files were moved, the fence can't be made
                self.last_fail = f"it couldn't be started ({ex})"
                self.note(f"can't start {snap.name}: {self.last_fail}")
                return None
            self.note(f"starting {snap.name} on the {e.where}"
                      + (f" ({self.why_off_card})" if self.why_off_card and not p["ngl"] else "")
                      + f", context {p['ctx']}" + (f", {p['ngl']} layers on the card" if p["ngl"] else ""))

            def abort_wait():
                ev_req = getattr(self, "evict_req", None)
                ev_for_e = bool(isinstance(ev_req, dict) and ev_req.get("_engine") is e)
                card_cancelled = bool(e.where == "card" and (self.force_off_card or self.yielded()))
                return (self.closing or target.skip or target is not self.cur or self.asleep
                        or bool(self.unload_wanted) or my_gen != self.launch_gen or not self.watched(e)
                        or bool(getattr(e.wd, "evict_pending", None)) or ev_for_e or card_cancelled)

            if not e.wait_ready(abort=abort_wait) or abort_wait():
                ev_pend = getattr(e.wd, "evict_pending", None)
                ev_req = getattr(self, "evict_req", None)
                ev_for_e = isinstance(ev_req, dict) and ev_req.get("_engine") is e
                ev_reason = (ev_pend.get("reason") if isinstance(ev_pend, dict)
                             else ev_req.get("reason") if ev_for_e else None)
                card_force = bool(e.where == "card" and (self.force_off_card or self.yielded()))
                force_reason = (f"yielded the graphics card ({int(self.yield_remaining())} s left)"
                                if (e.where == "card" and self.yielded())
                                else (self.force_off_card if isinstance(self.force_off_card, str)
                                      else "asked to move off the card") if card_force else None)
                reason = e.wd.reason or ev_reason or force_reason or (
                    "lodger is stopping" if self.closing else "its watchdog stopped working"
                    if not self.watched(e) else "asked to unload"
                    if (self.asleep or self.unload_wanted)
                    else "the model list changed while loading"
                    if (target.skip or target is not self.cur or my_gen != self.launch_gen)
                    else "it exited while loading (see engine.log)")
                if e.alive():
                    e.stop()
                else:
                    e.finish()
                with self.cv:
                    if isinstance(self.evict_req, dict) and self.evict_req.get("_engine") is e:
                        self.evict_req = None
                    if e.where == "card" and self.force_off_card and not (self.engine and self.engine.where == "card"):
                        self.force_off_card = False
                self.last_fail = reason
                self.note(f"the {e.where} engine didn't come up: {reason}")
                return None
            with self._get_slot_lock():
                saved = (getattr(self, "saved_slots", None) or {}).pop(target.name, None)
            restored_saved = None
            if saved:
                fname, spath, sctx, sctk, sctv = _unpack_slot(saved)
                p_ctk = (p.get("cache_type_k") or _entry_flag(snap, "--cache-type-k") or "f16").lower()
                p_ctv = (p.get("cache_type_v") or _entry_flag(snap, "--cache-type-v") or "f16").lower()
                kv_ok = ((sctk is None or str(sctk).lower() == p_ctk)
                         and (sctv is None or str(sctv).lower() == p_ctv))
                if spath == snap.path and sctx == p["ctx"] and kv_ok:
                    self._restore_slot(e, fname)
                    restored_saved = (saved, fname)
                else:
                    self._remove_slot_file(fname)
            # Re-check eviction / move / lifecycle right after _restore_slot() so an already-evicting GPU engine is not returned.
            with self.cv:
                ev_req = getattr(self, "evict_req", None)
                ev_for_e = bool(isinstance(ev_req, dict) and ev_req.get("_engine") is e)
                ev_pend = getattr(e.wd, "evict_pending", None)
                card_force = bool(e.where == "card" and (self.force_off_card or self.yielded()))
                stale_post = (self.closing or target.skip or target is not self.cur or self.asleep
                              or bool(self.unload_wanted) or my_gen != self.launch_gen
                              or not e.alive() or bool(e.wd.reason) or not self.watched(e)
                              or bool(ev_pend) or ev_for_e or card_force)
                if stale_post:
                    if ev_for_e:
                        self.evict_req = None
                    if e.where == "card" and self.force_off_card and not (self.engine and self.engine.where == "card"):
                        self.force_off_card = False
            if stale_post:
                ev_reason = (ev_pend.get("reason") if isinstance(ev_pend, dict)
                             else ev_req.get("reason") if (ev_for_e and isinstance(ev_req, dict)) else None)
                force_reason = (f"yielded the graphics card ({int(self.yield_remaining())} s left)"
                                if (e.where == "card" and self.yielded())
                                else (self.force_off_card if isinstance(self.force_off_card, str)
                                      else "asked to move off the card") if card_force else None)
                reason = e.wd.reason or ev_reason or force_reason or (
                    "lodger is stopping" if self.closing else "its watchdog stopped working"
                    if not self.watched(e) else "asked to unload"
                    if (self.asleep or self.unload_wanted)
                    else "the model list changed while loading")
                if restored_saved is not None:
                    orig_saved, _ = restored_saved
                    with self._get_slot_lock():
                        if target.name not in self.saved_slots:
                            self.saved_slots[target.name] = orig_saved
                if e.alive():
                    e.stop()
                else:
                    e.finish()
                self.last_fail = reason
                self.note(f"the {e.where} engine didn't come up: {reason}")
                return None
            if restored_saved is not None:
                self._remove_slot_file(restored_saved[1])
            self.note(f"{snap.name} ready on the {e.where} after {time.monotonic() - e.started:.0f} s")
            launched_ok = True
            return e
        finally:
            with self.cv:
                if self.launching is target:
                    self.launching = prev_launching if prev_launching is target else None
                if not launched_ok and not (self.engine and self.engine.entry is target):
                    self.unloaded(target)
                self.cv.notify_all()

    def install(self, e):
        with self.cv:
            if (self.closing or e.entry.skip or e.entry is not self.cur or self.asleep
                    or self.unload_wanted or getattr(e, "_launch_gen", self.launch_gen) != self.launch_gen):
                return None
            old, self.engine, self.ready = self.engine, e, True
            if self.evict_req is not None and self.evict_req.get("_engine") is not e:
                self.evict_req = None
            self.waiting_for_card = False
            if e.where == "card":
                self.why_off_card = None
            if self.launching is e.entry:
                self.launching = None
            self.why = f"{e.entry.name} on the {e.where}" + (
                f": {self.why_off_card}" if e.where == "processor" and self.why_off_card else "")
            self.card_since = time.monotonic() if e.where == "card" else None
            self.failed.pop(e.entry.name, None)
            self.failures, self.retry_delay = 0, 10
            self.cv.notify_all()
        return old

    def bring_up(self, want_card, card_only=False, extra_leave=None, skip_settle=False,
                 plan_check=None, count_failure=True):
        """One try at starting an engine for the current model; True once it is up and answering."""
        with self.cv:
            if self.closing or self.asleep or self.unload_wanted or self.cur.skip:
                self._finish_pending_unload()
                return False
            target = self.cur
            prev_launching = self.launching
            self.launching = target
        try:
            if extra_leave is None and not skip_settle and plan_check is None:
                e = self.launch(want_card, card_only=card_only)
            else:
                kw = {}
                if extra_leave is not None:
                    kw["extra_leave"] = extra_leave
                if skip_settle:
                    kw["skip_settle"] = skip_settle
                if plan_check is not None:
                    kw["plan_check"] = plan_check
                e = self.launch(want_card, card_only=card_only, **kw)
            if e:
                self.install(e)
                with self.cv:
                    installed = (self.engine is e)
                    e_unloading = (self._unloading is e)
                    on_card = bool(self.engine and self.engine.where == "card" and self.engine.alive())
                    unloading_card = bool(self._unloading and self._unloading.where == "card")
                    still_loaded = bool(self.engine and self.engine.entry is e.entry)
                if not installed:
                    if not e_unloading:
                        if e.alive():
                            e.stop()
                        else:
                            e.finish()
                    if (not e_unloading and not on_card and not unloading_card
                            and (e.where == "card" or any(os.path.exists(pause_flag(u)) for u in self.a.pause))):
                        self.unpause()
                    if not still_loaded:
                        self.unloaded(e.entry)
                    return False
                return True
            slow_wait = False
            with self.cv:
                if not (self.closing or self.asleep or self.unload_wanted):
                    if self._slow_off_card:
                        slow_wait = True
                        self.waiting_for_card = True
                        why_off = f"{self.why_off_card}; " if self.why_off_card else ""
                        self.why = (f"waiting for the graphics card ({why_off}{target.name}'s weights don't fit "
                                    "in RAM to run on the processor)")
                    elif count_failure:
                        self.failures += 1
            if slow_wait:
                self.note(f"not moving {target.name} to the processor (its weights don't fit in RAM and would "
                          "read from the disk); waiting for the graphics card")
            return False
        finally:
            with self.cv:
                if self.launching is target:
                    self.launching = prev_launching if prev_launching is target else None
                if self.launching is None and self.engine is None and self.unload_wanted:
                    self._finish_pending_unload()
                self.cv.notify_all()

    def retry_later(self):
        """No engine is up for the current model: the monitor tries again in a while (10 s, doubling to 5 min)."""
        self.retry_at = time.monotonic() + self.retry_delay
        self.why = f"{self.cur.name} couldn't start ({self.last_fail}); trying again in {self.retry_delay} s"
        self.note(self.why)
        self.retry_delay = min(self.retry_delay * 2, 300)

    def _finish_pending_unload(self):
        """(Under self.cv.) If unload_wanted arrived while no engine is running, sleep cleanly and return True."""
        if self.unload_wanted and not self.closing and not self.engine:
            why, self.unload_wanted = self.unload_wanted, None
            self.ready, self.asleep, self.waiting_for_card = False, True, False
            self.grow_wanted = False
            self.extra_leave_gpu = 0
            if self.cur is not self.models.get(self.cur.name) or self.cur.skip:
                default = self.models.get(self.default)
                self.cur = default if default and not default.skip else next(iter(self.available()), self.cur)
            self.why = f"asleep: {why} (a model loads on the next request)"
            self.cv.notify_all()
            return True
        return False

    def start_or_give_up(self):
        """Load the model a request asked for (switch, wake-up): card if allowed, else (or if that fails) the
        processor. If neither starts, it waits FAIL_COOLDOWN before a request may try again."""
        with self.cv:
            if self._finish_pending_unload() or self.closing or self.asleep or self.cur.skip:
                return False
            target = self.cur
            my_gen = self.launch_gen
            prev_launching = self.launching
            self.launching = target
        try:
            self.decide_ctx(target, again=True)
            with self.cv:
                if (self._finish_pending_unload() or self.closing or self.asleep or target.skip
                        or target is not self.cur or my_gen != self.launch_gen):
                    return False
            if self.bring_up(want_card=self.a.allow_gpu):
                return True
            with self.cv:
                if (self._finish_pending_unload() or self.closing or self.asleep or target.skip
                        or target is not self.cur or my_gen != self.launch_gen or self.waiting_for_card):
                    return False
            if self.a.allow_gpu and self.bring_up(False):
                # GPU start failed and we fell back to CPU: record backoff so monitor doesn't thrash every 60 s.
                self.card_since = self.card_since or time.monotonic()
                self.stepped_aside()
                return True
            with self.cv:
                if (self._finish_pending_unload() or self.closing or self.asleep or target.skip
                        or target is not self.cur or my_gen != self.launch_gen or self.waiting_for_card):
                    return False
                why = self.last_fail or "see the engine logs"
                self.failed[target.name] = (time.monotonic() + FAIL_COOLDOWN, why)
                self.asleep, self.cur = True, self.models[self.default] if not self.models[self.default].skip else target
                self.wake = (any(not m.skip and not self.cooling(m) for m, _ in self.waiting.values())
                             or (self.switch_to is not None and not self.switch_to.skip and not self.cooling(self.switch_to)))
                self.why = (f"{target.name} couldn't start ({why}); a request may try it again after "
                            f"{FAIL_COOLDOWN // 60} min")
                self.failures = 0
                self.cv.notify_all()
            self.note(self.why)
            return False
        finally:
            with self.cv:
                if self.launching is target:
                    self.launching = prev_launching if prev_launching is target else None
                if not (self.engine and self.engine.entry is target):
                    self.unloaded(target)
                self.cv.notify_all()

    def wait_engine(self, entry, limit=MOVE_WAIT, ping=None, turn=None, gone=None):
        """The engine for `entry`, once it's loaded and ready (asks for a switch or a wake-up if needed), counted
        as busy until release(); None if that doesn't happen within `limit` seconds or the model can't run.
        Requests are served in the order they came: when another model is asked for, the requests for this one
        that came first still get it before the switch, and the request that asked for the switch gets the new
        model before the next one (two apps using two models would otherwise keep switching, serving neither).
        ping(): called every PING seconds while waiting, without the lock (it may raise OSError: the app left).
        gone(): optional fast disconnect check called every <= 0.2 s without the lock (defaults to ping.gone).
        turn: a dict the request keeps over its tries: an answer continued after a move keeps its place in line."""
        gone = gone or getattr(ping, "gone", None)
        end = time.monotonic() + limit
        token, next_ping = object(), time.monotonic() + PING
        with self.cv:
            if turn is not None and "ticket" in turn:
                ticket = turn["ticket"]
            else:
                self.ticket += 1
                ticket = self.ticket
                if turn is not None:
                    turn["ticket"] = ticket
            self.waiting[token] = (entry, ticket)
            try:
                while True:
                    self.last_used = time.monotonic()
                    if entry.skip or self.closing:
                        return None
                    e = self.engine
                    if (self.cur is entry and self.ready and e and e.alive() and not e.stopping
                            and not e.wd.reason and not getattr(e.wd, "evict_pending", None)
                            and (self.switch_to in (None, entry) or ticket < self.switch_ticket)):
                        self.busy[e] = self.busy.get(e, 0) + 1     # under the lock: no switch or sleep can slip in
                        return e
                    if self.cooling(entry):
                        return None
                    if self.cur is entry and not e and not self.asleep and self.failures >= 2:
                        return None                       # it keeps failing to start: say so now, not in 10 minutes
                    if (self.cur is entry and not e and not self.asleep and self.waiting_for_card
                            and self.launching is not entry):
                        return None                       # off the card and too big for RAM: say so now, not in 10 minutes
                    if self.cur is not entry and self.switch_to is None:
                        # first in line: the monitor switches once nothing is written and the requests that came
                        # before this one have their answers
                        self.switch_to, self.switch_ticket = entry, ticket
                    if self.asleep:
                        self.wake = True
                    left = end - time.monotonic()
                    if left <= 0:
                        return None
                    if ping and time.monotonic() >= next_ping:
                        next_ping = time.monotonic() + PING
                        self.cv.release()
                        try:
                            ping()
                        finally:
                            self.cv.acquire()
                        continue
                    wait_s = max(0.01, min(1.0, left, next_ping - time.monotonic() if ping else 1.0,
                                           0.2 if gone else 1.0))
                    self.cv.wait(wait_s)
                    if gone:
                        self.cv.release()
                        try:
                            gone()
                        finally:
                            self.cv.acquire()
            finally:
                del self.waiting[token]
                if self.switch_to is entry:
                    rem = [t for m, t in self.waiting.values() if m is entry]
                    if rem:
                        self.switch_ticket = min(rem)
                    else:
                        nxt = self._next_switch()
                        self.switch_to, self.switch_ticket = nxt if nxt else (None, 0)
                self.cv.notify_all()

    def may_switch(self):
        """(Under the lock.) May the monitor switch to the model asked for now? Not while asleep, nor while
        an answer is being written, nor while requests for the loaded model that came before the switch request
        wait for it."""
        e = self.engine
        if self.asleep or self.unload_wanted or self.switch_to is None or self.switch_to is self.cur or (e and self.busy.get(e)):
            return False
        earlier = any(m is self.cur and t < self.switch_ticket for m, t in self.waiting.values())
        if e and self.ready and e.alive():
            return not earlier
        if earlier and self.failures < 2 and not self.cooling(self.cur):
            return False                          # the model is coming back after a move: its earlier requests first
        return True

    def release(self, e):
        with self.cv:
            self.busy[e] -= 1
            if not self.busy[e]:
                del self.busy[e]
            self.cv.notify_all()

    @contextlib.contextmanager
    def using(self, e):
        """An engine from wait_engine(), released at the end."""
        try:
            yield
        finally:
            self.release(e)

    def stepped_aside(self):
        now = time.monotonic()
        self.last_aside = now
        if self.card_since and now - self.card_since < 600:
            self.quiet_needed = min(max(QUIET_SECONDS, self.quiet_needed) * 2, 1800)   # it came back too soon: wait longer next time
        elif self.card_since:
            self.quiet_needed = QUIET_SECONDS
        self.card_since = None

    def card_quiet(self, now=None):
        now = now or time.monotonic()
        return now - self.quiet_since >= self.quiet_needed and now - self.last_aside >= self.quiet_needed

    def card_settled(self, card):
        """Has the monitor's own watch just seen the card as calm as launch.settle() wants it after its wait? No
        app busy on it or taking memory for SETTLE_SECONDS, looked at every 2 s or more often up to now, and the
        memory in use not grown by SETTLE_GROWTH meanwhile. Then a start on the card skips that wait (4.5 s)."""
        nb = self.nb
        if nb is None or threading.current_thread() is not self.nb_thread or card is None or nb.pci != card.pci:
            return False
        now = time.monotonic()
        if nb.update() or self.others_coming():
            self.quiet_since = now
            return False
        used = [(t, w["used"]) for t, _, w in nb.hist if w and w.get("used") is not None]
        if not used and (getattr(card, "sees_every_app", False) or getattr(card, "integrated", False)):
            used = [(t, sum(rec[1] for rec in cur.values())) for t, cur, _ in nb.hist]
        if now - self.quiet_since < SETTLE_SECONDS or not used or now - used[0][0] < SETTLE_SECONDS:
            return False
        times = [t for t, _ in used]
        if max(b - a for a, b in zip(times, times[1:] + [now])) > 2.0:
            return False                      # not looked at for a while (the monitor was starting or stopping)
        return used[-1][1] - min(u for _, u in used) < SETTLE_GROWTH

    def drop(self, e):
        with self.cv:
            if self.engine is e:
                self.engine, self.ready = None, False

    def switch(self):
        """Unload the current model and load the one a request is waiting for."""
        with self.cv:
            target, old = self.switch_to, self.engine
            if not self.may_switch():
                return                                # an answer started meanwhile: switch after it
            self.ready, self.engine, self.cur = False, None, target
            self.switch_to, self.switch_ticket = None, 0
            self.asleep, self.wake, self.waiting_for_card = False, False, False
            if old:
                self._unloading = old
            else:
                self.launching = target
            self.why = f"switching to {target.name}"
        self.note(f"switching to {target.name}" + (f" (from {old.entry.name})" if old else ""))
        if old:
            try:
                with self.cv:
                    self.moves += 1
                old_path = old.plan.get("model") or old.entry.path
                if not self.unload_wanted and not old.entry.skip and old_path == old.entry.path:
                    fname = _slot_filename("switch", old.entry.name)
                    self._save_slot(old, fname, record=True)
                peak_vram = (getattr(getattr(old, "wd", None), "peak", {}) or {}).get("model_vram", 0)
                before_used = None
                if old.where == "card" and peak_vram > 0:
                    card = sysmem.dgpu()
                    m = card.memory() if card and not card.integrated else None
                    before_used = m.get("used") if m else None
                old.stop()
                if old.where == "card":
                    self.unpause()
                    if peak_vram > 0:
                        self._wait_vram_release(peak_vram, before_used=before_used)
                self.unloaded(old.entry)
            finally:
                with self.cv:
                    self._unloading = None
                    if (not self.closing and not self.asleep and not self.unload_wanted
                            and self.cur is target and not target.skip):
                        self.launching = target
                    self.cv.notify_all()
        try:
            self.card_since, self.quiet_needed = None, QUIET_SECONDS
            self.extra_leave_gpu = 0
            self.start_or_give_up()
        finally:
            with self.cv:
                if self.launching is target:
                    self.launching = None
                    self.cv.notify_all()

    @staticmethod
    def _wait_vram_release(peak_vram, timeout_s=5.0, before_used=None):
        """Wait briefly for the driver to return the previous model's VRAM before planning the next one."""
        card = sysmem.dgpu()
        m = card.memory() if card and not card.integrated else None
        if not m or m.get("used") is None:
            return
        start_used = before_used if before_used is not None else m["used"]
        prev = m["used"]
        deadline = time.monotonic() + timeout_s
        steady_since = None
        while time.monotonic() < deadline:
            time.sleep(0.2)
            m = card.memory()
            if not m or m.get("used") is None:
                break
            cur = m["used"]
            now = time.monotonic()
            if abs(cur - prev) <= 64 * MiB:
                if steady_since is None:
                    steady_since = now
                if start_used - cur >= 0.75 * peak_vram or now - steady_since >= 1.0:
                    break
            else:
                steady_since = None
            prev = cur

    def stopped(self, e):
        """Stop engine `e`, unloaded on purpose (unused, or its model left the list)."""
        e.stop()
        self.card_since = None
        self.extra_leave_gpu = 0
        self.unpause()
        self.unloaded(e.entry)

    def unloaded(self, entry):
        """A model no longer running: settings that changed while it ran apply from its next start."""
        with self.cv:
            if entry.name in self.next_ctx:
                ctx = self.next_ctx.pop(entry.name)
                if self.models.get(entry.name) is entry:
                    entry.ctx = ctx
                    if ctx is None:
                        self.prepare_gen += 1

    def request_grow(self):
        """Clear yield timer and quiet backoff and ask the monitor to grow back/expand onto the card."""
        with self.cv:
            if not self.a.allow_gpu:
                where = self.engine.where if self.engine else ("asleep" if self.asleep else "waiting" if self.waiting_for_card else None)
                return {"growing": False, "where": where, "reason": "the graphics card is not allowed (--allow-gpu)"}
            self.yield_until = 0.0
            self.force_off_card = False
            self.quiet_needed = QUIET_SECONDS
            self.last_aside = 0.0
            self.grow_wanted = True
            self._tick_now = True
            e = self.engine
            where = e.where if e else ("asleep" if self.asleep else "waiting" if self.waiting_for_card else None)
            can = bool(self.waiting_for_card or (e and (e.where == "processor" or self._is_degraded_gpu(e))))
            self.cv.notify_all()
        if can:
            self.emit("grow_requested", "asked to grow back onto the graphics card now")
        return {"growing": can, "where": where}

    def yield_gpu(self, seconds=3600):
        """Force the model off the graphics card for `seconds` (0 resumes automatic card use)."""
        now = time.monotonic()
        if seconds <= 0:
            with self.cv:
                self.yield_until = 0.0
                if isinstance(self.force_off_card, str) and "yielded" in self.force_off_card:
                    self.force_off_card = False
                if isinstance(self.why_off_card, str) and "yielded" in self.why_off_card:
                    self.why_off_card = None
                self._tick_now = True
                e = self.engine
                where = e.where if e else ("asleep" if self.asleep else "waiting" if self.waiting_for_card else None)
                self.cv.notify_all()
            self.emit("yield_resumed", "resumed automatic graphics card use")
            return {"yielding": False, "moving": False, "yield_remaining_s": 0, "where": where}
        with self.cv:
            self.yield_until = now + seconds
            self.grow_wanted = False
            e = self.engine
            on_card = bool(e and e.where == "card" and self.ready)
            in_flight_gpu = bool(
                (self.launching is not None and self.a.allow_gpu)
                or getattr(self, "_grow_in_progress", False)
                or (e and e.where == "card")
            )
            moving = on_card or in_flight_gpu
            if moving and not self.force_off_card:
                self.force_off_card = f"yielded the graphics card for {int(seconds)} s"
            self._tick_now = True
            where = e.where if e else ("asleep" if self.asleep else "waiting" if self.waiting_for_card else None)
            self.cv.notify_all()
        self.emit("yield", f"yielding the graphics card for {int(seconds)} s", seconds=int(seconds))
        return {"yielding": True, "moving": moving, "yield_remaining_s": round(seconds), "where": where}

    def request_load(self, entry):
        """Ask the monitor to load or switch to `entry` cleanly."""
        with self.cv:
            self.failed.pop(entry.name, None)
            e = self.engine
            if e and e.entry is entry and self.ready and e.alive() and not self.asleep and not self.unload_wanted:
                return {"loading": False, "loaded": True, "model": entry.name, "where": e.where}
            mandatory_unload = bool(
                self.unload_wanted and self.unload_wanted != "asked to unload"
                and (e and e.entry is entry)
            )
            if not mandatory_unload:
                self.unload_wanted = None
            if self.asleep:
                self.cur = entry
                self.switch_to, self.switch_ticket = None, 0
                self.wake = True
                self._tick_now = True
            elif self.cur is not entry:
                self.ticket += 1
                self.switch_to, self.switch_ticket = entry, self.ticket
                self._tick_now = True
            elif mandatory_unload:
                self.ticket += 1
                self.switch_to, self.switch_ticket = entry, self.ticket
                self._tick_now = True
            else:
                self.retry_at = 0.0
                self.failures = 0
                if self.waiting_for_card:
                    self.grow_wanted = True
                self._tick_now = True
            where = e.where if e else ("asleep" if self.asleep else "waiting" if self.waiting_for_card else None)
            self.cv.notify_all()
        self.emit("load_requested", f"asked to load {entry.name}", model=entry.name)
        return {"loading": True, "loaded": False, "model": entry.name, "where": where}

    def unload(self):
        """Unload the running model until the next request (or mark unload_wanted if busy/launching)."""
        with self.cv:
            self.grow_wanted = False
            if self._unloading is not None:
                if not self.asleep:
                    self.unload_wanted = "asked to unload"
                    self._tick_now = True
                    self.cv.notify_all()
                return {"unloaded": False, "unloading": True, "where": self._unloading.where}
            e = self.engine
            if e is None and not self.launching:
                self.asleep = True
                self.ready = False
                self.waiting_for_card = False
                self.force_off_card = False
                self.extra_leave_gpu = 0
                self.why = "asleep: asked to unload (a model loads on the next request)"
                self.cv.notify_all()
                return {"unloaded": True, "unloading": False, "where": "asleep"}
            if (e and self.busy.get(e)) or self.launching:
                self.unload_wanted = "asked to unload"
                self._tick_now = True
                self.cv.notify_all()
                return {"unloaded": False, "unloading": True, "where": e.where if e else None}
            self.ready, self.engine, self.asleep, self.waiting_for_card = False, None, True, False
            self.force_off_card = False
            self.extra_leave_gpu = 0
            self._unloading = e
            self.why = f"unloading {e.entry.name} (asked to unload)"
            self.cv.notify_all()
        try:
            self.note(f"unloading {e.entry.name} (asked to unload)")
            self._save_idle_slot(e)
            self.stopped(e)
        finally:
            with self.cv:
                self._unloading = None
                if self.asleep:
                    self.why = "asleep: asked to unload (a model loads on the next request)"
                self.cv.notify_all()
        return {"unloaded": True, "unloading": False, "where": "asleep"}

    def wake_up(self):
        with self.cv:
            while self._unloading is not None and not self.closing:
                self.cv.wait()
            if self.closing or self.unload_wanted:
                return
            self.wake = False
            if self.waiting:
                elig = [(m, t) for m, t in self.waiting.values() if not m.skip and not self.cooling(m)]
                pool = elig or list(self.waiting.values())
                first_m, _ = min(pool, key=lambda mt: mt[1])
                self.cur = first_m
                nxt = min(((m, t) for m, t in pool if m is not first_m), key=lambda mt: mt[1], default=None)
                self.switch_to, self.switch_ticket = nxt if nxt else (None, 0)
            elif self.switch_to:
                self.cur, self.switch_to, self.switch_ticket = self.switch_to, None, 0
            target = self.cur
            self.asleep, self.waiting_for_card = False, False
            self.extra_leave_gpu = 0
            self.launching = target
        try:
            self.note(f"a request came in: loading {target.name}")
            self.start_or_give_up()
        finally:
            with self.cv:
                if self.launching is target:
                    self.launching = None
                    self.cv.notify_all()

    def monitor(self):
        """Switches models, steps aside / grows back, sleeps. Runs for the life of `lodger serve`; an error in
        one round is written down and the next round goes on (a dead monitor would strand every request)."""
        nb = self.nb = Neighbors(ours=fence.our_pids)
        self.nb_thread = threading.current_thread()
        last_error = None
        while not self.closing:
            with self.cv:
                can_unload_now = bool(
                    self.unload_wanted and self._unloading is None and not self.launching
                    and not (self.engine and self.busy.get(self.engine))
                )
                can_wake_now = bool(
                    self.wake and (not self.asleep or (self._unloading is None and not self.launching))
                )
                if not (self.closing or getattr(self, "_tick_now", False)
                        or getattr(self, "evict_req", None) or self.force_off_card
                        or self.reload_wanted or can_unload_now or can_wake_now):
                    self.cv.wait(1.0)
                self._tick_now = False
            if self.closing:
                return
            try:
                self.tick(nb)
            except (Exception, SystemExit) as ex:
                # nothing here may end the monitor either (a note to a closed terminal, a full disk)
                with contextlib.suppress(Exception):
                    with open(os.path.join(self.out, "monitor-errors.log"), "a") as f:
                        f.write(time.strftime("%F %T\n"))
                        traceback.print_exc(file=f)
                if repr(ex) != last_error:
                    with contextlib.suppress(Exception):
                        self.note(f"lodger's monitor hit an error and carries on (see monitor-errors.log): {ex!r}")
                self.monitor_error = f"{time.strftime('%H:%M:%S')} {ex!r}"
                last_error = repr(ex)
                time.sleep(5)

    def _handle_pending_unload(self):
        do_unload = False
        unload_e = None
        unload_why = None
        with self.cv:
            if self.unload_wanted and self._unloading is None and not self.launching:
                e = self.engine
                if not (e and self.busy.get(e)):      # its answers are written: unload, load nothing until asked
                    do_unload = True
                    unload_e = e
                    unload_why, self.unload_wanted = self.unload_wanted, None
                    self.ready, self.engine, self.asleep = False, None, True
                    self.grow_wanted = False
                    self.extra_leave_gpu = 0
                    if e:
                        self._unloading = e
                    if self.cur is not self.models.get(self.cur.name) or self.cur.skip:
                        default = self.models.get(self.default)
                        self.cur = default if default and not default.skip else next(iter(self.available()), self.cur)
                    self.why = (f"unloading {e.entry.name} ({unload_why})" if e
                                else f"asleep: {unload_why} (a model loads on the next request)")
                    self.wake = (any(not m.skip and not self.cooling(m) for m, _ in self.waiting.values())
                                 or (self.switch_to is not None and not self.switch_to.skip
                                     and not self.cooling(self.switch_to)))
                    self.cv.notify_all()
        if do_unload:
            if unload_e:
                try:
                    self.note(f"unloading {unload_e.entry.name} ({unload_why})")
                    self._save_idle_slot(unload_e)
                    self.stopped(unload_e)
                finally:
                    with self.cv:
                        self._unloading = None
                        if self.asleep:
                            self.why = f"asleep: {unload_why} (a model loads on the next request)"
                        self.cv.notify_all()
            return True
        return False

    def _set_blocker(self, pids, app, nb=None):
        self.blocker_pids = pids
        self.blocker_app = app
        for watcher in (self.nb, nb):
            if watcher is not None and hasattr(watcher, "scanned"):
                watcher.scanned = 0

    def _handle_evict(self, nb):
        """Handle a Watchdog cooperative soft-evict: snapshot KV slot, stop cleanly, and either shrink
        elastically on the GPU (kind == 'memory') or step aside to the processor."""
        with self.cv:
            info = getattr(self, "evict_req", None)
            if not info:
                return False
            self.evict_req = None
            e = self.engine
            target_e = info.get("_engine")
            if (e is None or e.where != "card" or self._unloading is not None or self.asleep
                    or target_e is not e):
                return False
            self.ready = False
            self.engine = None
            self._unloading = e
            self.cv.notify_all()

        kind = info.get("kind") or "compute"
        reason = info.get("reason") or "another app needs the graphics card"
        app = info.get("app") or ""
        ev_bytes = int(info.get("bytes") or 0)
        pids = tuple(int(p) for p in (info.get("pids") or ()) if isinstance(p, int))
        if pids:
            self._set_blocker(pids, app or "another app", nb)

        old_plan = getattr(e, "plan", None) or {}
        peak_vram = (getattr(getattr(e, "wd", None), "peak", {}) or {}).get("model_vram", 0)
        before_used = None
        if peak_vram > 0:
            card0 = sysmem.dgpu()
            m0 = card0.memory() if card0 and not card0.integrated else None
            before_used = m0.get("used") if m0 else None
        evict_fname = _slot_filename("move", e.entry.name)
        try:
            # Urgent soft-evict: stay strictly within Watchdog's 3.5 s soft_deadline and never block on disk I/O before e.stop().
            self._evict_save_slot(e, evict_fname, save_timeout=2.2, wait_idle=True, urgent=True)
            e.stop()
        finally:
            with self.cv:
                self._unloading = None
                self.cv.notify_all()
        self._flush_deferred_slot_demotions()

        with self.cv:
            can_shrink = (kind == "memory" and app != neighbors.UNSEEN and self.a.allow_gpu
                          and not self.closing and not self.asleep and not self.unload_wanted
                          and not self.yielded())
        if can_shrink:
            if peak_vram > 0:
                self._wait_vram_release(peak_vram, timeout_s=3.0, before_used=before_used)
            card = sysmem.dgpu()
            max_vram = (card.total() if card and not card.asleep() else None) or (32 * GiB)
            bump = max(1 * GiB, 2 * ev_bytes)
            cand_extra = min(self.extra_leave_gpu + bump, max_vram)
            self.unloaded(e.entry)
            trial = self._call_make_plan(True, card, extra_leave=cand_extra)
            if _plan_shrunk(old_plan, trial):
                self.extra_leave_gpu = cand_extra
                shrunk = False
                unshrunk_e = None
                bu_kw = {"want_card": True, "card_only": True, "extra_leave": self.extra_leave_gpu, "skip_settle": True}
                opt_bu = {"plan_check": lambda p: _plan_shrunk(old_plan, p), "count_failure": False}
                try:
                    target_fn = self.bring_up
                    se = getattr(target_fn, "side_effect", None)
                    if callable(se):
                        target_fn = se
                    params = inspect.signature(target_fn).parameters
                    has_var = any(par.kind == inspect.Parameter.VAR_KEYWORD for par in params.values())
                    for k, v in opt_bu.items():
                        if has_var or k in params:
                            bu_kw[k] = v
                except (TypeError, ValueError):
                    bu_kw.update(opt_bu)
                if self.bring_up(**bu_kw):
                    with self.cv:
                        cur_e = self.engine
                        if (cur_e and cur_e.where == "card"
                                and _plan_shrunk(old_plan, getattr(cur_e, "plan", None) or {})):
                            shrunk = True
                        elif cur_e and self._unloading is None:
                            unshrunk_e = cur_e
                            self.ready = False
                            self.engine = None
                            self._unloading = cur_e
                            self.cv.notify_all()
                if unshrunk_e is not None:
                    try:
                        self._save_slot(unshrunk_e, _slot_filename("move", unshrunk_e.entry.name), record=True)
                        unshrunk_e.stop()
                    finally:
                        with self.cv:
                            self._unloading = None
                            self.cv.notify_all()
                if shrunk:
                    with self.cv:
                        self.moves += 1
                        self.shrinks += 1
                    self.quiet_since = time.monotonic()
                    who = app or "another app"
                    self.emit("shrink",
                              f"shrunk {e.entry.name} on the graphics card to leave room for {who} "
                              f"(+{self.extra_leave_gpu // MiB} MiB headroom)",
                              app=who, extra_leave_gpu_mib=self.extra_leave_gpu // MiB)
                    return True
                self.extra_leave_gpu = 0

        with self.cv:
            self.moves += 1
        self.extra_leave_gpu = 0
        self.unpause()
        self.unloaded(e.entry)
        if kind == "battery" or self.unplugged():
            self.last_aside, self.card_since = time.monotonic(), None
        else:
            self.stepped_aside()
        self.why_off_card = "stepped aside: " + reason
        self.emit("evict", f"stepped aside from the card: {reason}", evict_kind=kind, app=app)
        with self.cv:
            should_restart = (not self.closing and not self.asleep
                              and self._unloading is None and not self.unload_wanted)
        if not should_restart:
            self._clear_slots(e.entry.name)
        elif not self.bring_up(want_card=False):
            with self.cv:
                still_awake = (not self.closing and not self.asleep
                               and self._unloading is None and not self.unload_wanted
                               and not self.waiting_for_card)
                waiting_card = self.waiting_for_card
            if not waiting_card:
                self._clear_slots(e.entry.name)
            if still_awake:
                self.retry_later()
        return True

    def _grow_gpu_full(self, e, now):
        """Expand a shrunk/degraded GPU placement back to full GPU once headroom + hysteresis return."""
        with self.cv:
            self._grow_in_progress = True
        try:
            card = sysmem.dgpu()
            free = card.free() if card and not card.asleep() else None
            peak = getattr(getattr(e, "wd", None), "peak", {}) or {}
            now_m = getattr(getattr(e, "wd", None), "now", {}) or {}
            integrated = bool((card and card.integrated) or (e.plan or {}).get("shared_memory"))
            mine_live = max(
                peak.get("model_vram", 0) + (peak.get("model_gtt", 0) if integrated else 0),
                now_m.get("vram", 0) + (now_m.get("gtt", 0) if integrated else 0),
            )
            mine = mine_live or (e.plan or {}).get("gpu_bytes") or (e.plan or {}).get("gpu_est") or 0
            vram_free = (free + mine) if free is not None else None
            trial = self._call_make_plan(True, card, extra_leave=0, vram_free=vram_free)
            if not _is_better_gpu_plan(trial, e.plan):
                self.quiet_since = time.monotonic()
                self.grow_wanted = False
                return
            trial_gpu = trial.get("gpu_bytes") or trial.get("gpu_est") or 0
            delta = max(0, trial_gpu - mine)
            keep_b = trial.get("keep") or (e.plan or {}).get("keep") or 0
            leave_b = self.a.leave_gpu * MiB
            if free is not None and free < keep_b + leave_b + delta + GROW_FULL_HYSTERESIS:
                self.quiet_since = time.monotonic()
                self.grow_wanted = False
                return
            with self.cv:
                if (e is not self.engine or self._unloading is not None or self.asleep
                        or self.unload_wanted or self.closing or e.entry.skip or e.entry is not self.cur
                        or self.active != 0 or self.busy.get(e)):
                    return
                self.ready = False
                self.engine = None
                self._unloading = e
                self.cv.notify_all()
            peak_vram = peak.get("model_vram", 0)
            before_used = None
            if card and not card.integrated and peak_vram > 0:
                m = card.memory()
                before_used = m.get("used") if m else None
            prev_extra = self.extra_leave_gpu
            try:
                self.emit("grow_full", f"expanding {e.entry.name} back to full graphics card placement")
                self._save_slot(e, _slot_filename("grow", e.entry.name), record=True)
                e.stop()
                if peak_vram > 0:
                    self._wait_vram_release(peak_vram, before_used=before_used)
                self.unloaded(e.entry)
            finally:
                with self.cv:
                    self._unloading = None
                    self.cv.notify_all()
            self.extra_leave_gpu = 0
            self.grow_wanted = False
            with self.cv:
                should_start = (not self.closing and not self.asleep
                                and self._unloading is None and not self.unload_wanted)
            if not should_start:
                self._clear_slots(e.entry.name)
                return
            if self.bring_up(want_card=True, card_only=True, extra_leave=0, skip_settle=True):
                with self.cv:
                    self.moves += 1
                if self.quiet_needed < QUIET_SECONDS:
                    self.quiet_needed = QUIET_SECONDS
                return
            with self.cv:
                should_rollback = (not self.closing and not self.asleep
                                   and self._unloading is None and not self.unload_wanted)
            if not should_rollback:
                self._clear_slots(e.entry.name)
                return
            self.extra_leave_gpu = prev_extra
            self.quiet_since = time.monotonic()
            if not self.bring_up(want_card=True, card_only=True, extra_leave=prev_extra, skip_settle=True):
                self.extra_leave_gpu = 0
                with self.cv:
                    still_ok = (not self.closing and not self.asleep
                                and self._unloading is None and not self.unload_wanted)
                if not still_ok:
                    self._clear_slots(e.entry.name)
                    return
                if not self.bring_up(want_card=False):
                    with self.cv:
                        still_awake = (not self.closing and not self.asleep
                                       and self._unloading is None and not self.unload_wanted
                                       and not self.waiting_for_card)
                    if still_awake:
                        self.retry_later()
        finally:
            with self.cv:
                self._grow_in_progress = False
                self.cv.notify_all()

    def _grow_cpu_to_gpu(self, e, nb, now):
        """Move a model on the processor back to the graphics card: overlapped when RAM allows both engines,
        or atomic (save slot -> stop CPU -> start GPU -> restore slot) when GPU only fits with RAM credit."""
        with self.cv:
            self._grow_in_progress = True
        try:
            self._grow_cpu_to_gpu_inner(e, nb, now)
        finally:
            with self.cv:
                self._grow_in_progress = False
                self.cv.notify_all()

    def _grow_cpu_to_gpu_inner(self, e, nb, now):
        trial = self._call_make_plan(True)
        need_atomic = False
        if trial["refuse"] or not trial["ngl"]:
            old_ram = self._engine_ram(e)
            if old_ram > 0:
                trial2 = self._call_make_plan(True, ram_credit=old_ram)
                if not trial2["refuse"] and trial2["ngl"]:
                    trial = trial2
                    need_atomic = True
        if trial["refuse"] or not trial["ngl"]:
            self.quiet_since = time.monotonic()      # no room on the card yet; look again in a while
            self.grow_wanted = False
            return

        grow_fname = _slot_filename("grow", e.entry.name)
        if need_atomic:
            with self.cv:
                if (e is not self.engine or self._unloading is not None or self.asleep
                        or self.unload_wanted or self.closing or e.entry.skip or e.entry is not self.cur
                        or self.active != 0 or self.busy.get(e)):
                    return
                self.ready = False
                self.engine = None
                self._unloading = e
                self.cv.notify_all()
            try:
                self.emit("grow",
                          f"the card has been quiet for {max(0.0, now - self.quiet_since):.0f} s: "
                          f"moving {e.entry.name} back onto it (freeing RAM first)")
                self._save_slot(e, grow_fname, record=True)
                e.stop()
                self.unloaded(e.entry)
            finally:
                with self.cv:
                    self._unloading = None
                    self.cv.notify_all()
            self.grow_wanted = False
            with self.cv:
                should_start = (not self.closing and not self.asleep
                                and self._unloading is None and not self.unload_wanted)
            if not should_start:
                self._clear_slots(e.entry.name)
                return
            self.extra_leave_gpu = 0
            if self.bring_up(want_card=True, card_only=True):
                with self.cv:
                    self.moves += 1
                if self.quiet_needed < QUIET_SECONDS:
                    self.quiet_needed = QUIET_SECONDS
                return
            self.quiet_since = time.monotonic()
            self.note("not growing back after all: " + (self.last_fail or "the card engine didn't come up"))
            if not self.bring_up(want_card=False):
                with self.cv:
                    still_awake = (not self.closing and not self.asleep
                                   and self._unloading is None and not self.unload_wanted
                                   and not self.waiting_for_card)
                if still_awake:
                    self.retry_later()
            return

        with self.cv:
            if (e is not self.engine or self._unloading is not None or self.asleep
                    or self.unload_wanted or self.closing or e.entry.skip or e.entry is not self.cur):
                self._finish_pending_unload()
                pending = bool(self.unload_wanted)
                target = None
            else:
                pending = False
                target = self.cur
                prev_launching = self.launching
                self.launching = target
        if target is None:
            if pending:
                self._handle_pending_unload()
            return
        self.emit("grow", f"the card has been quiet for {max(0.0, now - self.quiet_since):.0f} s: growing back onto it")
        # The processor engine keeps answering while the card engine loads. When idle, transfer the KV slot
        # BEFORE installing `new` so no arriving request can race on restore. When an answer is in progress
        # on `old`, install `new` for incoming requests during GROW_WAIT and roll back to `old` on contention.
        old = e
        new = None
        try:
            new = self.launch(want_card=True, card_only=True)
            if not new:
                self.quiet_since = time.monotonic()
                self.grow_wanted = False
                self.note("not growing back after all: " + (self.last_fail or "the card engine didn't come up"))
                return

            installed_during_wait = False
            with self.cv:
                busy_old = bool(self.busy.get(old))
                still_old = (self.engine is old and not self.closing and not self.asleep
                             and not self.unload_wanted and not old.entry.skip and old.entry is self.cur)
            if busy_old and still_old:
                prev = self.install(new)
                with self.cv:
                    installed_during_wait = (self.engine is new)
                    new_unloading = (self._unloading is new)
                    on_card = bool(self.engine and self.engine.where == "card" and self.engine.alive())
                    is_asleep = self.asleep
                    if installed_during_wait and self.launching is target:
                        self.launching = prev_launching if prev_launching is target else None
                        self.cv.notify_all()
                if not installed_during_wait:
                    if not new_unloading:
                        if new.alive():
                            new.stop()
                        else:
                            new.finish()
                    if prev is not None:
                        if prev.alive():
                            prev.stop()
                        else:
                            prev.finish()
                        with self.cv:
                            still_loaded = bool(self.engine and self.engine.entry is prev.entry)
                        if not still_loaded:
                            self.unloaded(prev.entry)
                    if not new_unloading and not on_card and not is_asleep:
                        self.unpause()
                    return

            expected_eng = new if installed_during_wait else old
            end = time.monotonic() + GROW_WAIT
            last_pwr = time.monotonic()
            contention = unplugged_reason = None
            force_move = False
            evict_seen = False
            unloaded_during_grow = False
            while True:
                with self.cv:
                    busy_old = bool(self.busy.get(old))
                    closing = self.closing
                    unloaded_during_grow = (self.asleep or bool(self.unload_wanted)
                                            or self.engine is not expected_eng or old.entry is not self.cur)
                    force_move = bool(self.force_off_card)
                    if force_move:
                        self.force_off_card = False
                    ev_req = getattr(self, "evict_req", None)
                    evict_seen = bool(
                        (isinstance(ev_req, dict) and ev_req.get("_engine") is new)
                        or getattr(new.wd, "evict_pending", None)
                    )
                if not busy_old or closing or unloaded_during_grow:
                    break
                if not new.alive() or new.wd.reason or not self.watched(new) or force_move or evict_seen or self.yielded():
                    break
                if old.alive() and not self.watched(old):
                    old.stopping = True
                    old.fence.stop()
                contention = nb.update() or self.others_coming()
                if contention:
                    break
                now_g = time.monotonic()
                if now_g - last_pwr >= 10:
                    last_pwr = now_g
                    unplugged_reason = self.unplugged()
                    if unplugged_reason:
                        break
                if now_g >= end:
                    break
                with self.cv:
                    ev_req = getattr(self, "evict_req", None)
                    ev_for_new = bool(
                        (isinstance(ev_req, dict) and ev_req.get("_engine") is new)
                        or getattr(new.wd, "evict_pending", None)
                    )
                    if (not self.busy.get(old) or self.closing or self.force_off_card
                            or ev_for_new or self.asleep or self.unload_wanted
                            or self.engine is not expected_eng or self.yielded()):
                        continue
                    self.cv.wait(min(1.0, max(0.05, end - time.monotonic())))

            with self.cv:
                closing = self.closing
                unloaded_during_grow = (self.asleep or bool(self.unload_wanted)
                                        or self.engine is not expected_eng or old.entry is not self.cur)

            if closing or unloaded_during_grow:
                if installed_during_wait:
                    if old.alive():
                        old.stop()
                    else:
                        old.finish()
                    with self.cv:
                        still_loaded = bool(self.engine and self.engine.entry is old.entry)
                        new_is_engine = (self.engine is new)
                        new_unloading = (self._unloading is new)
                    if not still_loaded:
                        self.unloaded(old.entry)
                    if closing and not new_unloading and not new_is_engine:
                        if new.alive():
                            new.stop()
                        else:
                            new.finish()
                    return
                if new.alive():
                    new.stop()
                else:
                    new.finish()
                with self.cv:
                    on_card = bool(self.engine and self.engine.where == "card" and self.engine.alive())
                    is_asleep = self.asleep
                if not on_card and not is_asleep:
                    self.unpause()
                return

            if (not new.alive() or new.wd.reason or not self.watched(new)
                    or contention or unplugged_reason or force_move or evict_seen or self.yielded()):
                ev_req = getattr(self, "evict_req", None)
                ev_info = (ev_req if isinstance(ev_req, dict) and ev_req.get("_engine") is new
                           else (getattr(new.wd, "evict_pending", None) or {}))
                yield_msg = f"yielded the graphics card ({int(self.yield_remaining())} s left)" if self.yielded() else None
                reason = (new.wd.reason
                          or ("lodger's watchdog stopped working" if not self.watched(new) else None)
                          or (ev_info.get("reason") if isinstance(ev_info, dict) else None)
                          or contention
                          or unplugged_reason
                          or yield_msg
                          or ("asked to move off the card" if force_move else None)
                          or "it stopped (see engine.log)")
                off_why = ((unplugged_reason or yield_msg or "asked to move off the card")
                           if (unplugged_reason or force_move or yield_msg) else "stepped aside: " + reason)
                if installed_during_wait:
                    reinstalled = False
                    with self.cv:
                        if not (self.closing or self.asleep or self.unload_wanted):
                            prev_why_off = self.why_off_card
                            self.why_off_card = off_why
                            if self.install(old) is not None and self.engine is old:
                                reinstalled = True
                                self.ready = bool(old.alive())
                            else:
                                self.why_off_card = prev_why_off
                        if isinstance(self.evict_req, dict) and self.evict_req.get("_engine") is new:
                            self.evict_req = None
                        new_is_engine = (self.engine is new)
                        new_unloading = (self._unloading is new)
                        on_card = bool(self.engine and self.engine.where == "card" and self.engine.alive())
                        is_asleep = self.asleep
                        is_closing = self.closing
                    if reinstalled:
                        if unplugged_reason or force_move or yield_msg:
                            self.last_aside, self.card_since = time.monotonic(), None
                        else:
                            self.stepped_aside()
                    else:
                        if old.alive():
                            old.stop()
                        else:
                            old.finish()
                        with self.cv:
                            still_loaded = bool(self.engine and self.engine.entry is old.entry)
                        if not still_loaded:
                            self.unloaded(old.entry)
                    if not new_unloading and (is_closing or not new_is_engine):
                        if new.alive():
                            new.stop()
                        else:
                            new.finish()
                    if reinstalled:
                        self.note(f"stepped aside from the card while growing back: {reason}")
                    if not new_unloading and not on_card and not is_asleep and not new_is_engine:
                        self.unpause()
                    self.grow_wanted = False
                    return
                with self.cv:
                    self.why_off_card = off_why
                    if self.engine is old:
                        self.why = f"{old.entry.name} on the {old.where}: {off_why}"
                    if isinstance(self.evict_req, dict) and self.evict_req.get("_engine") is new:
                        self.evict_req = None
                if unplugged_reason or force_move or yield_msg:
                    self.last_aside, self.card_since = time.monotonic(), None
                else:
                    self.stepped_aside()
                if new.alive():
                    new.stop()
                else:
                    new.finish()
                self.note(f"stepped aside from the card while growing back: {reason}")
                self.unpause()
                self.grow_wanted = False
                return

            if installed_during_wait:
                with self.cv:
                    self.moves += 1
                self.extra_leave_gpu = 0
                self.grow_wanted = False
                if self.quiet_needed < QUIET_SECONDS:
                    self.quiet_needed = QUIET_SECONDS
                if old.alive():
                    old.stop()
                else:
                    old.finish()
                return

            paused_old = False
            handed_over = False
            try:
                with self.cv:
                    can_transfer = (self.engine is old and not self.busy.get(old) and not self.closing
                                    and not self.asleep and not self.unload_wanted and not old.entry.skip
                                    and old.entry is self.cur)
                    if can_transfer:
                        self.ready = False
                        paused_old = True
                if can_transfer:
                    old_p = getattr(old, "plan", None) or {}
                    new_p = getattr(new, "plan", None) or {}
                    old_path = old_p.get("model") or old.entry.path
                    new_path = new_p.get("model") or new.entry.path
                    old_ctx = old_p.get("ctx") or getattr(old.entry, "ctx", None)
                    new_ctx = new_p.get("ctx") or getattr(new.entry, "ctx", None)
                    old_ctk = str(old_p.get("cache_type_k") or _entry_flag(old.entry, "--cache-type-k") or "f16").lower()
                    old_ctv = str(old_p.get("cache_type_v") or _entry_flag(old.entry, "--cache-type-v") or "f16").lower()
                    new_ctk = str(new_p.get("cache_type_k") or _entry_flag(new.entry, "--cache-type-k") or "f16").lower()
                    new_ctv = str(new_p.get("cache_type_v") or _entry_flag(new.entry, "--cache-type-v") or "f16").lower()
                    slot_compat = (old_path == new_path and old_ctx == new_ctx
                                   and old_ctk == new_ctk and old_ctv == new_ctv)
                    if slot_compat:
                        saved_grow = self._save_slot(old, grow_fname, record=False)
                        if saved_grow:
                            try:
                                if (new.alive() and not new.wd.reason and not getattr(new.wd, "evict_pending", None)
                                        and not self.closing and not self.asleep and not self.unload_wanted):
                                    self._restore_slot(new, grow_fname)
                            finally:
                                self._remove_slot_file(grow_fname)

                # Re-check `new` health and preemption right before installing (slot transfer may take seconds)
                new_bad_hw = (not new.alive() or bool(new.wd.reason)
                              or bool(getattr(new.wd, "evict_pending", None)) or not self.watched(new))
                with self.cv:
                    pre_force = bool(self.force_off_card)
                    if pre_force:
                        self.force_off_card = False
                    pre_ev_req = getattr(self, "evict_req", None)
                    pre_ev = bool(
                        (isinstance(pre_ev_req, dict) and pre_ev_req.get("_engine") is new)
                        or getattr(new.wd, "evict_pending", None)
                    )
                    pre_yield = self.yielded()
                    new_unhealthy = new_bad_hw or pre_ev or pre_force or pre_yield
                    if new_unhealthy:
                        if paused_old and self.engine is old and not self.unload_wanted and not self.asleep and not self.closing:
                            self.ready = bool(old.alive())
                        if isinstance(self.evict_req, dict) and self.evict_req.get("_engine") is new:
                            self.evict_req = None
                        self.cv.notify_all()
                if new_unhealthy:
                    ev_info = (pre_ev_req if isinstance(pre_ev_req, dict) and pre_ev_req.get("_engine") is new
                               else (getattr(new.wd, "evict_pending", None) or {}))
                    yield_msg = f"yielded the graphics card ({int(self.yield_remaining())} s left)" if pre_yield else None
                    reason = (new.wd.reason
                              or ("lodger's watchdog stopped working" if not self.watched(new) else None)
                              or (ev_info.get("reason") if isinstance(ev_info, dict) else None)
                              or yield_msg
                              or ("asked to move off the card" if pre_force else None)
                              or "it stopped (see engine.log)")
                    off_why = ((yield_msg or "asked to move off the card")
                               if (pre_force or pre_yield) else "stepped aside: " + reason)
                    with self.cv:
                        self.why_off_card = off_why
                        if self.engine is old:
                            self.why = f"{old.entry.name} on the {old.where}: {off_why}"
                    if pre_force or pre_yield:
                        self.last_aside, self.card_since = time.monotonic(), None
                    else:
                        self.stepped_aside()
                    if new.alive():
                        new.stop()
                    else:
                        new.finish()
                    self.note(f"stepped aside from the card while growing back: {reason}")
                    with self.cv:
                        on_card = bool(self.engine and self.engine.where == "card" and self.engine.alive())
                        is_asleep = self.asleep
                    if not on_card and not is_asleep:
                        self.unpause()
                    self.grow_wanted = False
                    handed_over = True
                    return

                prev = self.install(new)
                with self.cv:
                    still_new = (self.engine is new)
                    new_unloading = (self._unloading is new)
                    on_card = bool(self.engine and self.engine.where == "card" and self.engine.alive())
                    is_asleep = self.asleep
                    if still_new and self.launching is target:
                        self.launching = prev_launching if prev_launching is target else None
                        self.cv.notify_all()
                    elif not still_new and paused_old and self.engine is old and not self.unload_wanted and not self.asleep and not self.closing:
                        self.ready = bool(old.alive())
                        self.cv.notify_all()
                handed_over = True

                if not still_new:
                    if not new_unloading:
                        if new.alive():
                            new.stop()
                        else:
                            new.finish()
                    if prev is not None:
                        if prev.alive():
                            prev.stop()
                        else:
                            prev.finish()
                        with self.cv:
                            still_loaded = bool(self.engine and self.engine.entry is prev.entry)
                        if not still_loaded:
                            self.unloaded(prev.entry)
                    if not new_unloading and not on_card and not is_asleep:
                        self.unpause()
                    return

                with self.cv:
                    self.moves += 1
                self.extra_leave_gpu = 0
                self.grow_wanted = False
                if self.quiet_needed < QUIET_SECONDS:
                    self.quiet_needed = QUIET_SECONDS
                if prev is not None:
                    if prev.alive():
                        prev.stop()
                    else:
                        prev.finish()
            finally:
                if not handed_over:
                    with self.cv:
                        if (paused_old and self.engine is old and not self.unload_wanted
                                and not self.asleep and not self.closing):
                            self.ready = bool(old.alive())
                        if isinstance(self.evict_req, dict) and self.evict_req.get("_engine") is new:
                            self.evict_req = None
                        new_is_engine = (self.engine is new)
                        new_unloading = (self._unloading is new)
                        on_card = bool(self.engine and self.engine.where == "card" and self.engine.alive())
                        is_asleep = self.asleep
                        self.cv.notify_all()
                    if not new_is_engine and not new_unloading:
                        if new.alive():
                            new.stop()
                        else:
                            new.finish()
                        if not on_card and not is_asleep:
                            self.unpause()
        finally:
            with self.cv:
                if self.launching is target:
                    self.launching = prev_launching if prev_launching is target else None
                if self.launching is None and self.engine is None and self.unload_wanted:
                    self._finish_pending_unload()
                self.cv.notify_all()
            self._handle_pending_unload()

    def tick(self, nb):
        """One round of the monitor."""
        with self.cv:
            self._tick_now = False
            if not self.asleep:
                self.wake = False
        self.clock()
        if self._handle_evict(nb):
            return
        now = time.monotonic()
        if self.reload_wanted:
            why, self.reload_wanted = self.reload_wanted, None
            self.reload(why)
        self.watch_models(now)
        if getattr(self, "_deferred_demote", None) or getattr(self, "_deferred_warm_remove", None):
            self._flush_deferred_slot_demotions()
        # RAM-pressure safety: demote tmpfs KV slots to disk if available RAM gets tight
        if getattr(self, "_slot_dir_is_tmpfs", False):
            if sysmem.meminfo().get("MemAvailable", SLOT_RAM_PRESSURE) < SLOT_RAM_PRESSURE:
                self._enforce_slot_quota(demote_all=True)
        # Timed yield expiry
        if getattr(self, "yield_until", 0.0) > 0.0 and now >= self.yield_until:
            with self.cv:
                self.yield_until = 0.0
                if isinstance(self.why_off_card, str) and "yielded" in self.why_off_card:
                    self.why_off_card = None
                self.cv.notify_all()
            self.emit("yield_resumed", "yield timer ended; automatic graphics card use resumed")
        if nb.update() or self.others_coming():
            self.quiet_since = now
        elif now - self.last_note >= 10:
            with self.cv:
                in_transition = bool(
                    self._starting or self.launching or self._grow_in_progress or self._unloading is not None
                )
            if not in_transition:
                self.last_note = now
                self.note_desktop()
        # Blocker-exit fast recovery: don't strand the model in 30-min backoff after the blocker exited
        if getattr(self, "blocker_pids", ()):
            alive_fn = getattr(nb, "blocker_alive", None)
            still_alive = (alive_fn(self.blocker_pids) if callable(alive_fn)
                           else any(os.path.exists(f"/proc/{p}") for p in self.blocker_pids))
            if not still_alive:
                app = getattr(self, "blocker_app", None) or "the other app"
                self.blocker_pids = ()
                self.blocker_app = None
                self.quiet_needed = min(self.quiet_needed, BLOCKER_EXIT_QUIET)
                self.emit("blocker_exit", f"{app} left the graphics card; ready to grow back soon", app=app)
        if self._handle_pending_unload():
            return
        with self.cv:
            if self.asleep:
                do_wake = bool(self.wake and self._unloading is None and not self.launching)
                asleep = True
            else:
                do_wake = False
                asleep = False
        if asleep:
            if do_wake:
                self.wake_up()
            return
        # another model wanted: switch once nothing is being written with this one
        with self.cv:
            switching = self.may_switch()
        if switching:
            return self.switch()
        with self.cv:
            e = self.engine if (self._unloading is None and not self.asleep) else None
        if e and e.alive() and not self.watched(e):
            # nothing would stop the model if memory ran out: stop it now (planned stops tell the watchdog first)
            with self.cv:
                still_active = (e is self.engine and self._unloading is None and not self.asleep)
            if still_active:
                e.wd.reason = "lodger's watchdog stopped working, so the model was stopped to be safe"
                self.note(e.wd.reason)
                e.fence.stop()
        # unused for a while: unload, so the memory is yours again until the next request
        if self.a.idle:
            with self.cv:
                e = self.engine if (self._unloading is None and not self.asleep) else None
                idle_wait = (e is None and self.waiting_for_card and self._unloading is None
                             and not self.asleep and not self.launching and self.active == 0
                             and time.monotonic() - self.last_used >= self.a.idle * 60)
                if idle_wait:
                    self.waiting_for_card, self.asleep = False, True
                    self.grow_wanted = False
                    self.extra_leave_gpu = 0
                    self.why = f"asleep: unused for {self.a.idle:g} min (loads again on the next request)"
                    self.cv.notify_all()
            if idle_wait:
                self.note(f"unused for {self.a.idle:g} min while waiting for the graphics card: sleeping until the next request")
                return
            if e and e.alive():
                unused_e = None
                with self.cv:
                    if (e is self.engine and self._unloading is None and not self.asleep
                            and self.active == 0 and not self.busy.get(e)
                            and time.monotonic() - self.last_used >= self.a.idle * 60):
                        self.ready, self.asleep, self.engine = False, True, None
                        self.grow_wanted = False
                        self._unloading = e
                        self.why = f"unloading {e.entry.name} (unused for {self.a.idle:g} min)"
                        self.cv.notify_all()
                        unused_e = e
                if unused_e:
                    try:
                        self.note(f"unused for {self.a.idle:g} min: unloading {unused_e.entry.name} until the next request")
                        self._save_idle_slot(unused_e)
                        self.stopped(unused_e)
                    finally:
                        with self.cv:
                            self._unloading = None
                            if self.asleep:
                                self.why = f"asleep: unloaded after {self.a.idle:g} min unused (loads again on the next request)"
                            self.cv.notify_all()
                    return
        with self.cv:
            e = self.engine if (self._unloading is None and not self.asleep) else None
        if e and not e.alive():
            dead_e = None
            with self.cv:
                if e is self.engine and self._unloading is None and not self.asleep:
                    self.ready, self.engine = False, None
                    dead_e = e
            if dead_e:
                reason = dead_e.wd.reason
                ev_info = getattr(dead_e.wd, "evict_info", None)
                if isinstance(ev_info, dict) and ev_info.get("pids"):
                    pids = tuple(int(p) for p in ev_info["pids"] if isinstance(p, int))
                    if pids:
                        self._set_blocker(pids, ev_info.get("app") or "another app", nb)
                else:
                    last_ev = getattr(getattr(dead_e.wd, "neighbors", None), "last_event", None)
                    if last_ev and getattr(last_ev, "pids", None):
                        pids = tuple(int(p) for p in last_ev.pids if isinstance(p, int))
                        if pids:
                            self._set_blocker(pids, getattr(last_ev, "app", None) or "another app", nb)
                dead_e.finish()
                self.unloaded(dead_e.entry)
                if reason and dead_e.where == "card":
                    with self.cv:
                        self.moves += 1
                    self.extra_leave_gpu = 0
                    if self.unplugged():                  # the watchdog saw it first: not a contested card either
                        self.last_aside, self.card_since = time.monotonic(), None
                    else:
                        self.stepped_aside()
                    self.why_off_card = "stepped aside: " + reason
                    self.emit("evict", f"stepped aside from the card: {reason}")
                else:
                    self.note(f"the {dead_e.where} engine stopped" + (f": {reason}" if reason else
                              f" unexpectedly (see {dead_e.out}/engine.log)"))
                    time.sleep(3)
                if dead_e.where == "card":
                    self.extra_leave_gpu = 0
                    self.unpause()
                with self.cv:
                    should_restart = (not self.closing and not self.asleep
                                      and self._unloading is None and not self.unload_wanted)
                if should_restart and not self.bring_up(want_card=False):   # straight back up on the processor
                    with self.cv:
                        still_awake = (not self.closing and not self.asleep
                                       and self._unloading is None and not self.unload_wanted
                                       and not self.waiting_for_card)
                    if still_awake:
                        self.retry_later()
                return
        with self.cv:
            e = self.engine
            check_power = bool(e and self._unloading is None and not self.asleep and e.where == "card"
                               and now - self.last_power >= 10 and not self.force_off_card)
        if check_power:
            self.last_power = now
            why = self.unplugged()
            if why:                               # never False: a POST /lodger/move meanwhile must not be lost
                with self.cv:
                    if not self.force_off_card:
                        self.force_off_card = why
        move_e = None
        force_off = False
        busy_e = False
        with self.cv:
            e = self.engine
            if self.yielded(now) and e and self._unloading is None and not self.asleep and e.where == "card" and not self.force_off_card:
                self.force_off_card = f"yielded the graphics card ({int(self.yield_remaining(now))} s left)"
            if self.force_off_card:
                if e and self._unloading is None and not self.asleep and e.where == "card":
                    force_off = self.force_off_card
                    self.force_off_card = False
                    self.grow_wanted = False
                    move_e = e
                    self.ready = False
                    self.engine = None
                    self._unloading = e
                    busy_e = bool(self.busy.get(e))
                elif (self.asleep or not e or e.where != "card") and not self.launching and not self._grow_in_progress:
                    self.force_off_card = False
        if move_e:
            why = force_off if isinstance(force_off, str) else "asked to move off the card"
            # asked to (POST /lodger/move) or unplugged: not a sign the card is contested, so the quiet wait
            # doesn't grow
            move_fname = _slot_filename("move", move_e.entry.name)
            try:
                with self.cv:
                    self.moves += 1
                self.extra_leave_gpu = 0
                self.last_aside, self.card_since = time.monotonic(), None
                self.emit("move", f"moving off the card ({why})")
                self.why_off_card = why
                if busy_e:
                    self._evict_save_slot(move_e, move_fname, save_timeout=2.2, wait_idle=True, urgent=True)
                else:
                    old_path = move_e.plan.get("model") or move_e.entry.path
                    if not move_e.entry.skip and old_path == move_e.entry.path:
                        self._save_slot(move_e, move_fname, record=True, urgent=True)
                move_e.stop()
                self.unpause()
                self.unloaded(move_e.entry)
            finally:
                with self.cv:
                    self._unloading = None
                    self.cv.notify_all()
            self._flush_deferred_slot_demotions()
            with self.cv:
                should_bring_up = (not self.closing and not self.asleep
                                   and not self.unload_wanted and self._unloading is None)
            if not should_bring_up:
                self._clear_slots(move_e.entry.name)
            elif not self.bring_up(want_card=False):
                with self.cv:
                    still_awake = (not self.closing and not self.asleep
                                   and self._unloading is None and not self.unload_wanted
                                   and not self.waiting_for_card)
                    waiting_card = self.waiting_for_card
                if not waiting_card:
                    self._clear_slots(move_e.entry.name)
                if still_awake:
                    self.retry_later()
            return
        with self.cv:
            e = self.engine
            waiting_card = (e is None and self.waiting_for_card and self._unloading is None
                            and not self.asleep and not self.closing and not self.unload_wanted)
            should_retry = (e is None and not self.waiting_for_card and self._unloading is None
                            and not self.launching and not getattr(self, "_starting", False)
                            and not self.asleep and not self.closing and not self.unload_wanted
                            and now >= self.retry_at)
        if e is None:
            if waiting_card:
                grow_due = bool(getattr(self, "grow_wanted", False)) or self.card_quiet(now)
                if not self.a.allow_gpu or self.yielded(now):
                    self.grow_wanted = False
                    return
                if grow_due and not self.unplugged() and not self.others_coming():
                    trial = self._call_make_plan(True)
                    if trial["refuse"] or not trial["ngl"]:
                        self.quiet_since = time.monotonic()
                        self.grow_wanted = False
                        return
                    self.emit("grow",
                              f"the card has been quiet for {max(0.0, now - self.quiet_since):.0f} s: "
                              f"loading {self.cur.name} back onto it")
                    self.grow_wanted = False
                    if not self.bring_up(want_card=True, card_only=True):
                        with self.cv:
                            if not (self.closing or self.asleep or self.unload_wanted or self.cur.skip):
                                self.quiet_since = time.monotonic()
                                self.waiting_for_card = True
                                self.failures = 0
                                self.why = (f"waiting for the graphics card "
                                            f"({self.last_fail or 'the card is still busy'})")
                                self.cv.notify_all()
                    elif self.quiet_needed < QUIET_SECONDS:
                        self.quiet_needed = QUIET_SECONDS
                return
            # no engine (it stepped aside and the processor didn't start, or the first start failed): try again
            if getattr(self, "grow_wanted", False) and (not self.a.allow_gpu or self.yielded(now)):
                self.grow_wanted = False
            if should_retry:
                self.note(f"trying to start {self.cur.name} again")
                want_gpu = self.a.allow_gpu and not self.yielded(now) and (bool(self.grow_wanted) or self.card_quiet(now))
                self.grow_wanted = False
                if not self.bring_up(want_card=want_gpu):
                    with self.cv:
                        still_awake = (not self.closing and not self.asleep
                                       and self._unloading is None and not self.unload_wanted
                                       and not self.waiting_for_card)
                    if still_awake:
                        self.retry_later()
            return
        # grow back (CPU -> GPU) or grow full (shrunk/degraded GPU -> full GPU)
        with self.cv:
            grow_wanted = bool(getattr(self, "grow_wanted", False))
            if grow_wanted and (not self.a.allow_gpu or self.yielded(now)
                                or (e.where == "card" and not self._is_degraded_gpu(e))):
                self.grow_wanted = False
                grow_wanted = False
            grow_due = grow_wanted or self.card_quiet(now)
            base_grow = (e is self.engine and self._unloading is None and not self.asleep
                         and not self.unload_wanted and self.a.allow_gpu and self.active == 0
                         and not self.yielded(now) and grow_due)
            can_grow_cpu = base_grow and e.where == "processor"
            can_grow_gpu = base_grow and e.where == "card" and self._is_degraded_gpu(e) and not self.busy.get(e)
        if can_grow_cpu and not self.unplugged() and not self.others_coming():
            self._grow_cpu_to_gpu(e, nb, now)
        elif can_grow_gpu and not self.unplugged() and not self.others_coming():
            self._grow_gpu_full(e, now)

    def note_desktop(self):
        """While no app needs the card: note how much of it everything but lodger's models uses (reserve.py).
        Any lodger's model is left out, ours and another's (lodger.service next to a test lodger), and nothing is
        noted while lodger memory is on the move (an engine loading or stopping)."""
        card = sysmem.dgpu()
        if not card or card.asleep():
            return
        with self.cv:
            busy_transition = bool(
                self._starting or self.launching or self._grow_in_progress or self._unloading is not None
            )
            e = self.engine
        if busy_transition or (e and (e.stopping or not (e.alive() and e.ready_at))):
            return                                # loading or stopping: its memory changes faster than it's logged
        u_before = sysmem.lodger_use(card)
        m = card.memory()
        u_after = sysmem.lodger_use(card)
        if not m:
            return
        if card.integrated:
            has_carve = (m.get("total") or 0) >= gpus.CARVEOUT_MIN
            before = u_before["gtt"] + (u_before["vram"] if has_carve else 0)
            after = u_after["gtt"] + (u_after["vram"] if has_carve else 0)
            ours = (e.wd.now["gtt"] + (e.wd.now["vram"] if has_carve else 0)) if e and e.where == "card" else 0
            used = (m.get("gtt_used") or 0) + ((m.get("used") or 0) if has_carve else 0)
        else:
            before, after = u_before["vram"], u_after["vram"]
            ours = e.wd.now["vram"] if e and e.where == "card" else 0
            used = m["used"]
        if abs(after - before) > MOVING:
            return                                # another lodger's model is loading or stopping
        reserve.note(card.pci, max(0, used - max(ours, before, after)))

    def _hardware_snapshot(self, e):
        """Read-only hardware memory/thermal snapshot (never wakes a sleeping card, never raises)."""
        hw = {}
        with contextlib.suppress(Exception):
            mi = sysmem.meminfo() or {}
            if "MemTotal" in mi:
                hw["ram_total_mib"] = mi["MemTotal"] // MiB
            if "MemAvailable" in mi:
                hw["ram_avail_mib"] = mi["MemAvailable"] // MiB
        with contextlib.suppress(Exception):
            card = sysmem.dgpu()
            if card and not card.asleep():
                m = card.memory()
                if m:
                    if m.get("total") is not None:
                        hw["vram_total_mib"] = m["total"] // MiB
                    if m.get("used") is not None:
                        hw["vram_used_mib"] = m["used"] // MiB
                    free = card.free(m)
                    if free is not None:
                        hw["vram_free_mib"] = free // MiB
                    if m.get("gtt_total"):
                        hw["gtt_total_mib"] = m["gtt_total"] // MiB
                    if m.get("gtt_used") is not None and m.get("gtt_total"):
                        hw["gtt_used_mib"] = m["gtt_used"] // MiB
                heat_fn = getattr(card, "heat", None)
                if callable(heat_fn):
                    temps = heat_fn()
                    if temps:
                        hw["temp_c"] = round(max(t for _, t, _, _ in temps), 1)
                total = card.total(m) if m else None
                keep_b = (e.plan.get("keep") if e and e.where == "card" and isinstance(getattr(e, "plan", None), dict)
                          else None)
                if keep_b is None and total:
                    keep_b = reserve.reserve(card.pci, total)[0]
                if keep_b is not None:
                    hw["reserve_mib"] = keep_b // MiB
                    hw["kill_vram_mib"] = reserve.kill_line(keep_b) // MiB
        return hw

    def status(self):
        now = time.monotonic()
        with self.cv:
            models = {}
            for n, m in self.models.items():
                why = m.skip or self.cooling(m)
                models[n] = ("not served: " if m.skip else "didn't start: ") + why if why else "ok"
            e = self.engine
            cur_name = self.cur.name
            cur_ctx = self.cur.ctx
            default_name = self.default
            switch_to_name = self.switch_to.name if self.switch_to else None
            asleep = self.asleep
            waiting_card = self.waiting_for_card
            ready = self.ready
            why = self.why
            why_off_card = self.why_off_card
            quiet_needed = self.quiet_needed
            quiet_since = self.quiet_since
            last_used = self.last_used
            active = self.active
            requests = self.requests
            continuations = self.continuations
            moves = self.moves
            shrinks = getattr(self, "shrinks", 0)
            retry_at = self.retry_at
            last_fail = self.last_fail
            models_read = self.models_read
            models_error = self.models_error
            monitor_error = self.monitor_error
            ollama_info = self.ollama
            unloading = self._unloading
            waiting = {}
            for m, _ in self.waiting.values():
                waiting[m.name] = waiting.get(m.name, 0) + 1
            writing = sum(self.busy.values())
            extra_leave = getattr(self, "extra_leave_gpu", 0)
            blocker_pids = list(getattr(self, "blocker_pids", ()))
            aliases = dict(getattr(self, "aliases", None) or {})
            yield_rem = round(self.yield_remaining(now))
            gear_degraded = self._is_degraded_gpu(e) if (e and e.where == "card") else False
        ev_cv = getattr(self, "_event_cv", None)
        if ev_cv is not None:
            with ev_cv:
                events = list(self.events)
                event_log = list(getattr(self, "_event_log", ()))[-50:]
        else:
            events = list(self.events)
            event_log = []
        with self._get_slot_lock():
            slot_saves = getattr(self, "slot_saves", 0)
            slot_restores = getattr(self, "slot_restores", 0)
            slot_restore_ms_last = getattr(self, "slot_restore_ms_last", None)
            slot_tier = "tmpfs" if getattr(self, "_slot_dir_is_tmpfs", False) else "disk"
        started = getattr(e, "started", None)
        idle_s = getattr(self.a, "idle", 0)
        idle_in_s = (round(max(0.0, last_used + idle_s * 60 - now))
                     if idle_s and ((e and ready) or waiting_card) and not asleep else None)
        if asleep:
            gear = "asleep"
        elif e is None:
            gear = "waiting"
        elif e.where == "processor":
            gear = "cpu"
        elif gear_degraded:
            gear = "shrunk_gpu"
        else:
            gear = "full_gpu"
        nb = self.nb
        nb_snap = []
        snap_fn = getattr(nb, "snapshot", None)
        if callable(snap_fn):
            with contextlib.suppress(Exception):
                nb_snap = snap_fn() or []
        return {"model": cur_name, "default": default_name, "ready": ready,
                "where": (unloading.where if unloading else "asleep" if asleep
                          else e.where if e else "waiting" if waiting_card else None), "why": why,
                "context": cur_ctx, "answers_in_progress": active, "answers_being_written": writing,
                "waiting": waiting, "switching_to": switch_to_name,
                "off_card": why_off_card,
                "quiet_needed_s": quiet_needed, "card_quiet_for_s": round(max(0.0, now - quiet_since)),
                "idle_in_s": idle_in_s,
                "requests": requests, "continuations": continuations, "moves": moves,
                "engine": {"model": e.entry.name, "where": e.where, "up_s": round(now - started) if started else None,
                           "answering": bool(e.ready_at), "stopping": e.wd.reason or (e.stopping or None),
                           "now": dict(getattr(getattr(e, "wd", None), "now", {}) or {}),
                           "peak": dict(getattr(getattr(e, "wd", None), "peak", {}) or {}),
                           "log": os.path.join(e.out, "engine.log")} if e else None,
                "retry_in_s": round(retry_at - now) if not e and not waiting_card and retry_at > now else None,
                "last_fail": last_fail,
                "plan": {k: e.plan.get(k) for k in ("ngl", "n_cpu_moe", "n_cpu_ffn", "ctx", "gpu_est",
                                                    "cache_type_k", "cache_type_v", "degraded")} if e else None,
                "residency": {
                    "gear": gear,
                    "extra_leave_gpu_mib": extra_leave // MiB,
                    "yield_remaining_s": yield_rem,
                    "blocker_pids": blocker_pids,
                },
                "hardware": self._hardware_snapshot(e),
                "neighbors": nb_snap,
                "telemetry": {
                    "shrinks": shrinks,
                    "slot_saves": slot_saves,
                    "slot_restores": slot_restores,
                    "slot_restore_ms_last": slot_restore_ms_last,
                    "slot_tier": slot_tier,
                },
                "aliases": aliases,
                "models": models, "models_file": {"path": self.models_file, "read": time.strftime(
                    "%F %T", time.localtime(models_read)), "error": models_error},
                "monitor_error": monitor_error, "uptime_s": round(now - self.t_start),
                "ollama": ollama_info, "events": events, "event_log": event_log}

    def loaded(self):
        """(model, graphics memory it uses, when it unloads or None) for the model loaded now, or None."""
        with self.cv:
            e = self.engine
            ready = self.ready
            last_used = self.last_used
        if not (e and ready and e.alive()):
            return None
        integrated = bool((getattr(getattr(e, "wd", None), "card", None) and e.wd.card.integrated)
                          or e.plan.get("shared_memory"))
        peak = getattr(getattr(e, "wd", None), "peak", {}) or {}
        used = peak.get("model_vram", 0) + (peak.get("model_gtt", 0) if integrated else 0)
        vram = (used or e.plan["gpu_bytes"]) if e.where == "card" else 0
        expires = (time.time() + max(0.0, last_used + self.a.idle * 60 - time.monotonic())) if self.a.idle else None
        return e.entry, vram, expires


def ctx_arg(v):
    n = int(v)
    if n < planner.SMALLEST_CTX:
        raise argparse.ArgumentTypeError(f"at least {planner.SMALLEST_CTX}")
    return n


def serve(argv):
    cfg = config.get()
    sc = cfg.get("serve") or {}
    ap = argparse.ArgumentParser(prog="lodger serve", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", metavar="MODEL.gguf",
                    help=f"serve only these files (default: the models in {catalog.CONFIG})")
    ap.add_argument("--default", default=None, help="model to load when a request doesn't name one")
    ap.add_argument("--allow-gpu", dest="allow_gpu", action="store_true", default=None,
                    help="the graphics card may be used")
    ap.add_argument("--no-gpu", dest="allow_gpu", action="store_false", default=None,
                    help="do not use the graphics card (overrides serve.allow_gpu in config.toml)")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--min-ctx", type=ctx_arg, default=planner.MIN_CTX)
    ap.add_argument("--leave-gpu", type=int, default=None, metavar="MiB")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--idle", type=float, default=None, metavar="MIN",
                    help="unload the model after MIN minutes unused, and load it on the next request "
                         "(it then also waits for the first request before loading); 0 = keep it loaded")
    ap.add_argument("--pause", action="append", default=None, metavar="SERVICE",
                    help="a systemd user service running another AI server (e.g. llama-router): while it is idle, "
                         "lodger stops it before using the graphics card and starts it again when it leaves the "
                         "card; while it has a model loaded, lodger stays off the card. Repeatable.")
    ap.add_argument("--api-key-file", default=None, metavar="PATH",
                    help="apps must send the key in this file (Authorization: Bearer KEY); LODGER_API_KEY does the "
                         "same. Default: no key (web pages still can't use lodger; other programs on this PC can)")
    ap.add_argument("--ollama", dest="ollama", action="store_true", default=None,
                    help="also answer Ollama's API, for apps that only speak it, at http://127.0.0.1:11434 "
                         "(`ollama = true` in config.toml does the same); not if that port is taken, by Ollama say")
    ap.add_argument("--no-ollama", dest="ollama", action="store_false", default=None,
                    help="do not start Ollama's API listener (overrides ollama = true in config.toml)")
    ap.add_argument("--ollama-port", type=int, default=None, metavar="PORT")
    ap.add_argument("--backend", choices=config.SERVE_BACKENDS, default=None,
                    help="graphics backend preference (auto, rocm, cuda, vulkan, cpu)")
    a = ap.parse_args(argv)
    a.cli_set = {k for k in ("default", "allow_gpu", "port", "leave_gpu", "threads", "idle", "pause",
                             "api_key_file", "ollama", "ollama_port", "backend") if getattr(a, k) is not None}
    if a.port is None:
        a.port = sc.get("port", 8181)
    if a.ollama_port is None:
        a.ollama_port = sc.get("ollama_port", 11434)
    if a.idle is None:
        a.idle = sc.get("idle", 0)
    if a.allow_gpu is None:
        a.allow_gpu = bool(sc.get("allow_gpu", False))
    if a.api_key_file is None:
        a.api_key_file = sc.get("api_key_file")
    if a.default is None:
        a.default = sc.get("default")
    if a.threads is None:
        a.threads = sc.get("threads")
    if a.leave_gpu is None:
        a.leave_gpu = sc.get("leave_gpu", 0)
    if a.pause is None:
        a.pause = list(sc.get("pause") or ())
    if a.backend is None:
        a.backend = sc.get("backend")
    if a.backend == "auto":
        a.backend = None
    if a.backend == "cpu":
        if "allow_gpu" in a.cli_set and a.allow_gpu:
            ap.error("--allow-gpu cannot be used with --backend cpu")
        a.allow_gpu = False
    if a.ollama is None:
        a.ollama = bool(cfg.get("ollama", False))
    if not (1 <= a.port <= 65535):
        ap.error(f"--port must be between 1 and 65535, not {a.port}")
    if not (1 <= a.ollama_port <= 65535):
        ap.error(f"--ollama-port must be between 1 and 65535, not {a.ollama_port}")
    if not math.isfinite(a.idle) or a.idle < 0:
        ap.error(f"--idle must be a finite number >= 0, not {a.idle}")
    if a.leave_gpu < 0:
        ap.error(f"--leave-gpu cannot be negative, not {a.leave_gpu}")
    if a.threads is not None and a.threads < 1:
        ap.error(f"--threads must be at least 1, not {a.threads}")
    if a.api_key_file is not None and not a.api_key_file.strip():
        ap.error("--api-key-file cannot be empty")
    if any(not p.strip() for p in a.pause):
        ap.error("--pause service name cannot be empty")
    a.pause = [p.strip() for p in a.pause]
    a.api_key = read_key(a.api_key_file)
    missing = [p for p in a.files if not os.path.exists(os.path.expanduser(p))]
    if missing:
        sys.exit(f"no such file: {', '.join(missing)} (lodger serve takes model files; to start with one of the "
                 f"models in {catalog.CONFIG}, name it with --default NAME)")
    models, default = catalog.load(a.files or None)
    if not models:
        sys.exit(f"no models found: add folders or files to {catalog.CONFIG}, or download one: `lodger models`")
    if a.default is not None:
        if a.default not in models:
            sys.exit(f"no model called {a.default!r} (models: {', '.join(models)})")
        if models[a.default].skip:
            sys.exit(f"{a.default} is not served: {models[a.default].skip}")
    default = a.default or _pick_default(models, fallback=default)
    for path in reap_orphan_shm():               # /dev/shm slot dirs left behind by crashed lodgers
        log(f"removed leftover slot directory {path}")
    lodger = Lodger(a, models, default)
    if a.backend and a.allow_gpu:
        have = engine.backends()
        if have and a.backend not in have:
            lodger.note(f"requested backend {a.backend!r} not in llama.cpp build ({', '.join(sorted(have))})")
    for line in fence.reap_orphans():            # models a crashed lodger left running: they hold memory, unwatched
        log(f"cleaned up after an earlier lodger: {line}")
    unpause_all()                                # left over from a crash
    try:
        httpd = _bind_local(a.port, make_handler(lodger, a.api_key))
    except OSError as ex:
        if hasattr(lodger, "close"):
            lodger.close()
        else:
            lodger._clear_slots()
        sys.exit(f"can't start lodger serve on {HOST}:{a.port}: {ex.strerror or ex}")
    ohttpd = ollama_listener(lodger, a) if a.ollama else None
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    signal.signal(signal.SIGINT, signal.default_int_handler)   # also when started in the background of a script
    signal.signal(signal.SIGHUP, on_hangup(lodger))
    log(f"lodger serving {len(models)} models at http://{HOST}:{a.port}/v1 (only this PC"
        + (", API key required" if a.api_key else "") + f"); default {default}; logs in {lodger.out}")
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monitor = threading.Thread(target=lodger.monitor, daemon=True)
    # Start the monitor before initial bring_up so neighbors, signals, and control endpoints are live during boot.
    lodger._starting = True
    monitor.start()
    try:
        try:
            lodger.decide_ctx(lodger.cur)
            if lodger.asleep:
                lodger.why = "asleep until the first request"
                log("waiting for the first request before loading a model")
            elif not lodger.bring_up(want_card=a.allow_gpu) and not lodger.waiting_for_card:
                lodger.retry_later()             # the monitor tries again
        finally:
            with lodger.cv:
                lodger._starting = False
                lodger.cv.notify_all()
        threading.Thread(target=lodger.prepare, daemon=True).start()
        while True:
            # short sleep so SIGHUP/SIGTERM delivered by Linux to a worker thread is handled promptly on the main thread
            time.sleep(0.5)
    except KeyboardInterrupt:
        log("stopping")
    finally:
        # a second Ctrl-C or TERM must not cut this short: the models run outside lodger and must be stopped
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        lodger.closing = True
        lodger.why = "lodger is stopping"            # what a request still waiting is told
        with lodger.cv:
            lodger.cv.notify_all()
        ev_cv = getattr(lodger, "_event_cv", None)
        if ev_cv is not None:
            with ev_cv:
                ev_cv.notify_all()
        # Abort active upstream connections and stop engines first so active streams unblock promptly.
        stop_all()
        httpd.shutdown()
        httpd.server_close()
        if ohttpd:
            ohttpd.shutdown()
            ohttpd.server_close()
        if monitor.is_alive():
            monitor.join(20)                     # it may be starting one right now
            stop_all()
        if hasattr(lodger, "close"):
            lodger.close()
        else:
            lodger._clear_slots()
        lodger.unpause()
    return 0


def on_hangup(lodger, tty=None):
    """SIGHUP. Run as a service (`systemctl --user reload lodger`, `kill -HUP`): read the model list again (the
    monitor does it). Run in a terminal, SIGHUP means the terminal closed: stop, with the models, as Ctrl-C does."""
    if tty is None:
        try:
            tty = os.isatty(sys.stdout.fileno())
        except (OSError, ValueError, AttributeError):
            tty = False

    def handler(sig, frame):
        if tty:
            raise KeyboardInterrupt
        lodger.reload_wanted = "SIGHUP"
    return handler


def stop_all():
    with Engine._lock:
        engines = list(Engine.all)               # also one still loading for a move
    for e in engines:
        try:
            e.stop()
        except Exception as ex:                  # stop the others anyway
            log(f"couldn't stop {e.name}: {ex!r}")
