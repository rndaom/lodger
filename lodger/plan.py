"""Decide where each piece of a model goes, from live free memory minus margins.
Every number is in bytes. Each choice records a plain-words reason in plan["why"]."""
import bisect
import concurrent.futures
import contextlib
import hashlib
import json
import math
import os
import re
import signal
import threading
import time

from . import config, engine, fence, host, reserve, sysmem
from . import gpu as gpus
from . import model as models
from .model import Model

MiB, GiB = sysmem.MiB, sysmem.GiB
AUTO = object()                  # make(card=AUTO): the card lodger chose (gpus.choose)

# Margins (see NOTES.md "How lodger decides"). Graphics memory kept for the desktop: reserve.py.
EST_MARGIN = 0.10                # our estimate can be this much too low ...
EST_MARGIN_FIXED = 256 * MiB     # ... plus this
CHECK_MARGIN = 0.05              # tighter cushion after llama-fit-params confirms the card placement ...
CHECK_MARGIN_FIXED = 128 * MiB   # ... plus this
HIP_OVERHEAD = 512 * MiB         # HIP runtime, memory pools, staging (grew ~0.35 GiB at runtime on 2026-10-25)
BACKEND_OVERHEAD = {"vulkan": 256 * MiB}
OVERHEAD_FLOOR = 256 * MiB
OVERHEAD_CAP = 1536 * MiB
RAM_KEEP_FREE_MIN = 4 * GiB      # RAM left for everything else: at least this ...
RAM_KEEP_FREE_FRAC = 0.15        # ... or this share of all RAM
PROC_OVERHEAD = 512 * MiB        # the program itself, tokenizer, buffers outside llama.cpp's estimate
MIN_CTX = 4096
SMALLEST_CTX = 256               # shorter than this isn't a usable context (and 0 would never end the ladder)
# Context when you don't name one: as long as the model can take, up to CTX_CAP, as long as it costs no
# more than CTX_SHARE of the memory the model may use there (the rest is better spent on the model itself).
CTX_CAP = 131072
CTX_SHARE = 0.25
MMPROJ_SCRATCH = GiB             # a vision projector's working space for pictures, when its file doesn't say
PICTURE_TOKENS = 4096            # the most words a picture becomes in llama.cpp's projectors that take any size,
PICTURE_TOKENS_BY_TYPE = {
    "youtuvl": 62500, "hunyuanvl": 16384,
    "deepseek4v": 384, "deepseek41v": 1024,
    "qwen2vl_merger": 2116, "qwen2.5vl_merger": 2116, "qwen3vl_merger": 2116,
    "ling3vl": 2116, "dots_ocr": 2116, "dots3note_v": 2116, "kimik31": 2116,
    "magevl": 2116, "lfm3vl": 2116, "mimovl": 2116, "glm4v": 2116, "glm5v": 2116,
    "hy_v4_flash": 2116, "exaone4_5": 2116,
    "inkling2v": 1024, "muse_glimmer": 1024, "kimivl": 1024,
    "minimax_m3": 576, "gemma4v": 280, "gemma4uv": 280,
}  # or these (clip.cpp defaults)
CHECKPOINTS = 32                 # llama-server's --ctx-checkpoints: copies of the state a model can't roll back
UBATCH = 512                     # llama.cpp's default --ubatch-size
DRAFT_MAX = 3                    # llama.cpp's default --spec-draft-n-max
# llama.cpp's expert cache (--moe-cache-mib), made by lodger when experts stay in RAM and none is set: at most this, and
# at most half the experts' room on the card. Qwen3.6-35B-A3B on the RX 7800 XT (2026-11-04): words written per second
# 41-45 without, 50 / 49-55 / 53-60 / 57-65 with 512 / 1024 / 2048 / 4096 MiB in place of experts kept on the card;
# reading a long prompt 1021 / 899 / 816 words/s with none / 2048 / 4096 MiB
AUTO_MOE_CACHE = 2 * GiB
# --load-mode values that keep the weights in the program's own memory instead of the page cache (older builds:
# --no-mmap, --mlock): then Linux can't drop them again, so they must fit in RAM
HELD = {"none", "mlock", "mmap+mlock", "dio"}
LAZY_PLE_WORK = GiB              # working-set page cache counted for --lazy-mode on per_layer_token_embd (reads rows on demand)
PROBE_KEYS = ("model", "context", "compute")
PROBE_TIMEOUT = 120              # llama-fit-params answers in well under a second on the processor, seconds with a card
PROBE_CACHE_TTL = 30 * 86400
PROBE_CACHE_MAX = 512
_cache_prune_lock = threading.Lock()


def cache_dir():
    return os.path.join(config.runs_dir(), "probe-cache")


def _prune_cache(cache):
    now = time.time()
    with _cache_prune_lock:
        entries = []
        with contextlib.suppress(OSError):
            with os.scandir(cache) as it:
                for ent in it:
                    try:
                        st = ent.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if ent.name.endswith(".tmp"):
                        if now - st.st_mtime > 3600:
                            with contextlib.suppress(OSError):
                                os.remove(ent.path)
                    elif ent.name.endswith((".json", ".unreadable")):
                        if now - st.st_mtime > PROBE_CACHE_TTL:
                            with contextlib.suppress(OSError):
                                os.remove(ent.path)
                        else:
                            entries.append((st.st_mtime, ent.path))
        if len(entries) > PROBE_CACHE_MAX:
            entries.sort()
            for _, path in entries[:-PROBE_CACHE_MAX]:
                with contextlib.suppress(OSError):
                    os.remove(path)


# llama.cpp's words for a model file it can't read (a type, an architecture or a layout this build doesn't know)
UNREADABLE = re.compile(r"gguf_init_from_\w+:|invalid ggml type|unknown model architecture|error loading model")


def llama_errors(text, most=8, no_card=False):
    """llama.cpp's own error lines in its output (log level E, an exception's what()), the last few; "" if none.
    no_card: leave out the backends finding no card (expected when the card is hidden)."""
    errs = [l.strip() for l in text.splitlines()
            if (re.match(r"\s*[\d.]+ E ", l) or l.lstrip().startswith(("what():", "error:")))
            and not (no_card and re.search(r"ggml_\w+_init:", l))]
    return "\n".join(dict.fromkeys(errs[-most:]))


def probe(model, ctx, gpu=None, extra=(), dev=None, backend=None):
    """Ask llama.cpp what this model needs, without loading it (llama-fit-params --fit-print).
    gpu=None: processor only, in a unit with no device files, so the graphics card is never touched.
    gpu=(ngl, n_cpu_moe[, n_cpu_ffn]): llama.cpp's own estimate for the card `dev` with that placement. This starts
    the card's driver briefly (no big allocations), so only when the graphics card is allowed.
    extra: llama.cpp options that change memory use (e.g. --cache-type-k q8_0).
    Returns {model, context, compute} in bytes for the device. Cached (per llama.cpp build)."""
    cache = cache_dir()
    os.makedirs(cache, exist_ok=True)
    fit = engine.tool("llama-fit-params")
    if gpu is None:
        dargs, denv = engine.device_args(0, None)
        name, prefix, pci = None, "Host ", ""
    else:
        dev = dev or sysmem.dgpu()
        n_cpu_ffn = gpu[2] if len(gpu) > 2 else 0
        da_kw = {}
        if n_cpu_ffn:
            da_kw["n_cpu_ffn"] = n_cpu_ffn
        if backend:
            da_kw["backend"] = backend
        dargs, denv = engine.device_args(gpu[0], dev, gpu[1], **da_kw)
        name, prefix, pci = dargs[1], dargs[1] + " ", (dev.pci if dev else "")
    put_env, _ = engine.child_env(denv)
    env_sig = [(k, v) for k, v in sorted(put_env.items()) if k != "GGML_NO_BACKTRACE"]
    libs = [fit] + build_libs(fit)
    lib_stamp = stamp(libs)
    file_stamp = stamp(model.files)
    # every part of the model, every library of the build, card PCI, and backend runtime env
    key_raw = (f"{model.path}:{file_stamp}:{ctx}:{gpu}" + (f":{list(extra)}" if extra else "")
               + f":{fit}:{lib_stamp}" + (f":{name}" if gpu is not None else "") + f":{pci}:{env_sig}")
    key = hashlib.sha1(key_raw.encode()).hexdigest()[:16]
    cf = os.path.join(cache, key + ".json")
    hit = read_cached(cf)
    if hit:
        return hit
    # a model file this build can't read is remembered (per file and build): llama-fit-params aborts on it, and
    # each abort is a crash report and a desktop notice, so it isn't run on that file again until either changes
    bad = os.path.join(cache, hashlib.sha1(f"{model.path}:{file_stamp}:{fit}:{lib_stamp}"
                                           .encode()).hexdigest()[:16] + ".unreadable")
    try:
        st = os.stat(bad)
        if time.time() - st.st_mtime > PROBE_CACHE_TTL:
            with contextlib.suppress(OSError):
                os.remove(bad)
            known = None
        else:
            with open(bad) as f:
                known = f.read()
    except OSError:
        known = None
    if known:
        raise SystemExit(known)
    props = {"MemoryMax": "4G", "MemorySwapMax": "0", "LimitCORE": "0"}
    args = [fit, "-m", model.files[0], "-c", str(ctx), "--fit-print", "on"] + list(extra)
    if gpu is None:
        props["PrivateDevices"] = "yes"
    args += dargs
    started = time.monotonic()
    r = fence.run(args, dict(denv, GGML_NO_BACKTRACE="1"), props, timeout=PROBE_TIMEOUT)  # no debugger on a crash
    # the device's line: model, context and compute in MiB (llama.cpp's common_fit_print)
    row = re.compile(re.escape(prefix) + r"\s*(\d+)\s+(\d+)\s+(\d+)(?:\s|$)")
    found = next((m for l in (r.stdout + "\n" + r.stderr).splitlines() if (m := row.match(l))), None)
    if r.returncode or not found:
        if r.returncode and time.monotonic() - started >= PROBE_TIMEOUT - 1:
            why = f"didn't answer within {PROBE_TIMEOUT} s and was stopped"
        elif r.returncode and r.returncode < 0:
            why = f"crashed ({signal.Signals(-r.returncode).name if -r.returncode in signal.valid_signals() else r.returncode})"
        elif r.returncode:
            why = f"failed (exit {r.returncode})"
        else:
            why = f"gave no estimate for {prefix.strip()} (its --fit-print output isn't what lodger reads)"
        tail = llama_errors(r.stderr, no_card=gpu is None) or (r.stderr.strip()[-2000:] + ("\n" + r.stdout.strip()[-500:] if not found
                                                                         else "")).strip()
        msg = f"llama-fit-params {why} for {os.path.basename(model.files[0])}" + (f":\n{tail}" if tail else ".")
        if r.returncode and UNREADABLE.search(r.stderr):
            tmp_bad = f"{bad}.{os.getpid()}-{threading.get_ident()}.tmp"
            try:
                with open(tmp_bad, "w") as f:
                    f.write(msg + "\n(remembered: lodger asks again when the file or the llama.cpp build changes)")
                os.replace(tmp_bad, bad)
                _prune_cache(cache)
            except OSError:
                with contextlib.suppress(OSError):
                    os.remove(tmp_bad)
        raise SystemExit(msg)
    out = {k: int(v) * MiB for k, v in zip(PROBE_KEYS, found.groups())}
    tmp = f"{cf}.{os.getpid()}-{threading.get_ident()}.tmp"     # two plans may probe at once
    try:
        with open(tmp, "w") as f:
            json.dump(out, f)
        os.replace(tmp, cf)                     # never a half-written file under the real name
        _prune_cache(cache)
    except OSError:
        with contextlib.suppress(OSError):
            os.remove(tmp)
    return out


def stamp(paths):
    """Size and change time of each file: what a cached probe depends on."""
    out = []
    for p in paths:
        st = os.stat(p)
        out.append(f"{st.st_size}:{st.st_mtime}")
    return ",".join(out)


def build_libs(tool):
    """The llama.cpp libraries next to a program (or in ../lib, ../lib64): most of a build's code lives in them."""
    d = os.path.dirname(tool)
    parent = os.path.dirname(d)
    out, seen = [], set()
    for lib in (d, os.path.join(parent, "lib"), os.path.join(parent, "lib64")):
        real = os.path.realpath(lib)
        if real in seen:
            continue
        seen.add(real)
        with contextlib.suppress(OSError):
            out += sorted(os.path.join(lib, n) for n in os.listdir(lib)
                          if n.startswith(("libggml", "libllama", "libmtmd")) and ".so" in n
                          and os.path.isfile(os.path.join(lib, n)))
    return out


def read_cached(path):
    """A cached probe result, or None if there is none, expired, or damaged (then llama.cpp is asked again)."""
    try:
        st = os.stat(path)
        if time.time() - st.st_mtime > PROBE_CACHE_TTL:
            with contextlib.suppress(OSError):
                os.remove(path)
            return None
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict) or not all(type(d.get(k)) is int and d[k] >= 0 for k in PROBE_KEYS):
        return None
    return {k: d[k] for k in PROBE_KEYS}


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0


def _nonneg_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0


def learned_overhead(pci=None, backend=None):
    """What the card really used beyond llama.cpp's own estimate in recent runs (HIP/Vulkan runtime, memory pools,
    staging). Until there is data: BACKEND_OVERHEAD or HIP_OVERHEAD. Runs that say which card (pci) and engine
    backend they used count only for that card and backend; when either is requested, legacy lines that don't
    say are skipped. A damaged line is skipped on its own."""
    path = os.path.join(config.runs_dir(), "calibration.jsonl")
    seen = []
    try:
        with open(path, errors="replace") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(d, dict) or not (_number(d.get("llama_gpu_est")) and _number(d.get("gpu_real"))):
                    continue
                if (pci and d.get("pci") != pci) or (backend and d.get("backend") != backend):
                    continue
                beside = d.get("beside_llama")
                beside = beside if _nonneg_number(beside) else 0
                proj_work = d.get("proj_work_est")
                proj_work = proj_work if _nonneg_number(proj_work) else 0
                if proj_work > 0:
                    beside_resident = max(0, beside - proj_work)
                    delta_full = max(0, d["gpu_real"] - d["llama_gpu_est"] - beside)
                    delta_text = max(0, d["gpu_real"] - d["llama_gpu_est"] - beside_resident)
                    vision_used = d.get("vision_used")
                    if vision_used is True:
                        seen.append(delta_full)
                    elif vision_used is False:
                        seen.append(delta_text)
                    elif d["gpu_real"] <= d["llama_gpu_est"] + beside_resident + HIP_OVERHEAD:
                        seen.append(delta_text)
                    elif d["gpu_real"] > d["llama_gpu_est"] + beside:
                        seen.append(delta_full)
                    # else: ambiguous partial vision scratch (between text-only and full proj_work): skip
                else:
                    seen.append(max(0, d["gpu_real"] - d["llama_gpu_est"] - beside))
    except OSError:
        pass
    if not seen:
        return BACKEND_OVERHEAD.get(backend, HIP_OVERHEAD), "no runs measured yet"
    worst = max(seen[-5:])
    return min(OVERHEAD_CAP, max(OVERHEAD_FLOOR, worst + 128 * MiB)), f"learned from {len(seen[-5:])} recent runs"


class Costs:
    """Context memory grows in a straight line with the context length (plus a fixed part, e.g. the
    state of recurrent layers), so two probes give it for any length. Sliding-window layers grow only up to
    their window: then llama.cpp is also asked at the bend (`points`), and lengths between are read off the
    straight pieces."""

    def __init__(self, model, lo, hi, extra=(), points=()):
        self.lo, self.hi = lo, hi
        # one length (serve plans the card for the context it chose) can't tell what grows from what's fixed:
        # half of it (or twice the shortest) is asked too
        a_lo = lo if lo < hi else hi // 2 if hi // 2 >= SMALLEST_CTX else lo
        b_hi = hi if a_lo < hi else hi * 2
        ctxs = sorted({a_lo, b_hi} | {p for p in points if a_lo < p < b_hi})
        if len(ctxs) == 1:
            got = {ctxs[0]: probe(model, ctxs[0], extra=extra)}
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(ctxs))) as pool:
                futs = {c: pool.submit(probe, model, c, extra=extra) for c in ctxs}
                got = {c: fut.result() for c, fut in futs.items()}
        a, b = got[a_lo], got[b_hi]
        lo, hi = a_lo, b_hi
        grow = b["context"] - a["context"]
        self.per_tok = grow / (hi - lo) if hi > lo and grow > 0 else 0.0
        # no growth measured: the larger of the two, so neither length is planned below llama.cpp's own number
        self.base = a["context"] - self.per_tok * lo if self.per_tok else max(a["context"], b["context"])
        self.compute_points = sorted((c, g["compute"]) for c, g in got.items())
        self.compute = max(g["compute"] for g in got.values())
        self.probe_hi = b_hi
        self.bend = points[0] if points else None
        self.swa_full = "--swa-full" in extra
        self.points = sorted((c, g["context"]) for c, g in got.items()) if len(got) > 2 else None
        if self.points:
            # what grows with every word once the windows are full: the slope of the last piece
            (c1, v1), (c2, v2) = self.points[-2:]
            self.per_tok = max(0.0, (v2 - v1) / (c2 - c1))

    draft_tok = 0.0                 # what a multi-token prediction draft context adds per word (add_draft) ...
    draft_compute = 0               # ... its scratch ...
    snapshots = 0                   # ... and the recurrent state's copies for rolling back a draft
    _draft_compute_frac = None

    def _base_compute_at(self, ctx):
        pts = getattr(self, "compute_points", None)
        if not pts:
            return max(0, self.compute - self.draft_compute)
        if len(pts) == 1 or ctx <= pts[0][0]:
            return pts[0][1]
        i = max(0, min(len(pts) - 2, bisect.bisect_right([c for c, _ in pts], ctx) - 1))
        (c1, v1), (c2, v2) = pts[i], pts[i + 1]
        if v1 >= v2:
            return max(v1, v2)
        return int(v1 + (v2 - v1) * (ctx - c1) / (c2 - c1))

    def draft_compute_at(self, ctx):
        if not self.draft_compute:
            return 0
        if self._draft_compute_frac is None:
            return self.draft_compute
        base = self._base_compute_at(ctx)
        return min(base, max(32 * MiB, int(base * self._draft_compute_frac))) if base else 0

    def compute_at(self, ctx):
        """Interpolated compute scratch at `ctx` (keeps `.compute` as max for backward compatibility)."""
        if not getattr(self, "compute_points", None):
            return self.compute
        return self._base_compute_at(ctx) + self.draft_compute_at(ctx)

    def context(self, ctx):
        return self._trunk(ctx) + self.draft(ctx)

    def draft(self, ctx):
        """The part of context(ctx) that drafting adds."""
        return int(self.draft_tok * ctx) + self.snapshots

    def _trunk(self, ctx):
        if not self.points:
            return int(self.base + self.per_tok * ctx)
        pts = self.points
        i = max(0, min(len(pts) - 2, bisect.bisect_right([c for c, _ in pts], ctx) - 1))
        (c1, v1), (c2, v2) = pts[i], pts[i + 1]
        return max(v1, v2) if v1 >= v2 else int(v1 + (v2 - v1) * (ctx - c1) / (c2 - c1))

    def fixed(self, ctx):
        """The part of context(ctx) that doesn't grow with more words (recurrent state, full sliding windows)."""
        return max(0, self._trunk(ctx) - int(self.per_tok * ctx))

    def add_draft(self, m, n_max=DRAFT_MAX):
        """Multi-token prediction drafting (--spec-type draft-mtp): llama-server makes a second context as long as
        the main one, with a plain attention cache for the MTP layers only and its own scratch (llama.cpp's
        common/speculative.cpp), and a model with recurrent layers keeps n_max more copies of their state to roll
        a draft back (common.cpp: n_rs_seq = the draft length; llama-memory-recurrent.cpp). llama-fit-params
        sizes none of it."""
        kinds = m.kinds or {}
        attn_ids = [i for i in range(m.n_layer) if kinds.get(i) == "attn"]
        if attn_ids:
            logical_attn = sum(m.loop_mult(i) for i in attn_ids)
        else:
            nonempty = [i for i in range(m.n_layer) if kinds.get(i)]
            logical_attn = sum(m.loop_mult(i) for i in nonempty) if nonempty else max(1, m.n_layer - len(m.mtp))
        self.draft_tok = len(m.mtp) * self.per_tok / logical_attn
        self._draft_compute_frac = len(m.mtp) / max(1, m.n_layer)
        self.draft_compute = (
            min(self.compute, max(32 * MiB, int(self.compute * self._draft_compute_frac)))
            if self.compute else 0
        )
        self.compute += self.draft_compute
        self.snapshots = n_max * self.fixed(self.hi) if "recr" in kinds.values() else 0


_KV_TYPE_BYTES = {
    "f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 1.0625,
    "q5_0": 0.6875, "q5_1": 0.75, "q4_0": 0.5625, "q4_1": 0.625, "iq4_nl": 0.5625,
}


class _StaticDraftCosts:
    """Analytical KV + compute estimate for drafts llama-fit-params cannot instantiate standalone (e.g. dflash)."""

    def __init__(self, global_per_tok, swa_per_tok, swa_cells, compute):
        self.global_per_tok = global_per_tok
        self.swa_per_tok = swa_per_tok
        self.swa_cells = swa_cells
        self.compute = compute

    def context(self, ctx):
        return int(self.global_per_tok * ctx + self.swa_per_tok * min(ctx, self.swa_cells))

    def compute_at(self, ctx):
        return self.compute


def _dflash_costs(dm, extra=()):
    """Estimate KV cache and compute scratch for a dflash draft model from its GGUF metadata."""
    kt = vt = "f16"
    args = iter(extra)
    for a in args:
        if a in ("--cache-type-k", "-ctk"):
            kt = str(next(args, "f16")).strip().lower()
        elif a in ("--cache-type-v", "-ctv"):
            vt = str(next(args, "f16")).strip().lower()
    kb = _KV_TYPE_BYTES.get(kt, 2.0)
    vb = _KV_TYPE_BYTES.get(vt, 2.0)
    arch = dm.meta.get("arch") or "dflash"
    n_head = dm.kv.get(f"{arch}.attention.head_count") or 1
    n_embd = dm.kv.get(f"{arch}.embedding_length") or 0
    head_kv_raw = dm.kv.get(f"{arch}.attention.head_count_kv")
    default_dim = n_embd // n_head if n_embd and n_head else 128
    k_dim = dm.kv.get(f"{arch}.attention.key_length") or default_dim
    v_dim = dm.kv.get(f"{arch}.attention.value_length") or default_dim
    swa_full = "--swa-full" in extra
    kinds = dm.kinds or {}
    global_per_tok = swa_per_tok = 0.0
    for i in range(dm.n_layer):
        if isinstance(head_kv_raw, (list, tuple)):
            h_kv = head_kv_raw[i] if i < len(head_kv_raw) else n_head
        else:
            h_kv = head_kv_raw if type(head_kv_raw) is int and head_kv_raw > 0 else n_head
        per_tok = h_kv * (k_dim * kb + v_dim * vb)
        if kinds.get(i) == "swa" and dm.window and not swa_full:
            swa_per_tok += per_tok
        else:
            global_per_tok += per_tok
    swa_cells = ((2 * dm.window + UBATCH + 255) // 256 * 256) if dm.window else 0
    compute = max(256 * MiB, int(dm.total * 0.15))
    return _StaticDraftCosts(global_per_tok, swa_per_tok, swa_cells, compute)


def window_bend(m, extra):
    """The context length where a model's sliding windows stop growing (llama.cpp: window + ubatch, in steps
    of 256), or None."""
    w = m.window
    if not w or "--swa-full" in extra:
        return None
    ub = UBATCH
    args = list(extra)
    for i, a in enumerate(args):
        if a in ("--ubatch-size", "-ub") and i + 1 < len(args) and str(args[i + 1]).isdigit() and int(args[i + 1]) > 0:
            ub = int(args[i + 1])
        elif isinstance(a, str) and a.startswith(("--ubatch-size=", "-ub=")):
            val = a.split("=", 1)[1]
            if val.isdigit() and int(val) > 0:
                ub = int(val)
    return (w + ub + 255) // 256 * 256


def layer_ctx(m, costs, ctx):
    """Each layer's part of the context memory at `ctx` (they add up to costs.context(ctx)): what grows with the
    context belongs to the layers that see all of it, the fixed rest (recurrent state, sliding windows) to the
    layers that keep it. Weighted by KV dimensions/heads and loop multiplicity."""
    L = m.n_layer
    total = costs.context(ctx) - costs.draft(ctx)
    kinds = m.kinds or {}
    swa_grows = bool(getattr(costs, "swa_full", False))
    if not swa_grows and m.window:
        bend = getattr(costs, "bend", None)
        if bend is None:
            bend = window_bend(m, ())
        probe_hi = getattr(costs, "probe_hi", getattr(costs, "hi", ctx))
        swa_grows = bool(bend and probe_hi <= bend)
    grows = [i for i in range(L) if kinds.get(i) == "attn" or (swa_grows and kinds.get(i) == "swa")]
    keeps = [i for i in range(L) if kinds.get(i) == "recr" or (not swa_grows and kinds.get(i) == "swa")]
    out = dict.fromkeys(range(L), 0.0)
    if not grows and not keeps:
        grows = list(range(L))

    def _spread(ids, amount, weight_fn):
        w = [weight_fn(i) for i in ids]
        s = sum(w)
        if s <= 0:
            w = [float(m.loop_mult(i)) for i in ids]
            s = sum(w)
        for i, wi in zip(ids, w):
            out[i] = amount * wi / s

    def _keep_w(i):
        return m.kv_weight(i) if kinds.get(i) == "swa" else float(m.loop_mult(i))

    if not grows or not keeps:
        target = grows or keeps
        _spread(target, total, m.kv_weight if grows else _keep_w)
    else:
        tok = min(total, costs.per_tok * ctx)
        _spread(grows, tok, m.kv_weight)
        _spread(keeps, total - tok, _keep_w)
    for i, part in draft_ctx(m, costs, ctx).items():
        out[i] += part
    return out


def draft_ctx(m, costs, ctx):
    """Each layer's part of what drafting adds to the context (costs.draft): the draft cache with the MTP layers,
    the state's copies with the recurrent layers."""
    out = {}
    for i in m.mtp if costs.draft_tok else ():
        out[i] = out.get(i, 0) + costs.draft_tok * ctx / len(m.mtp)
    recr = [i for i, k in (m.kinds or {}).items() if k == "recr"]
    for i in recr if costs.snapshots else ():
        out[i] = out.get(i, 0) + costs.snapshots / len(recr)
    return out


def cpu_repacks():
    """The weights llama.cpp copies into a faster layout in its own memory when they run on this processor
    (ggml-cpu/repack.cpp): {ggml type: rows a tensor must be a multiple of}. Such copies can't be dropped and read
    again like the model file's pages, so they count as the model's own memory."""
    flags, arm = set(), False
    for line in (host.read("/proc/cpuinfo") or "").splitlines():
        k, _, v = line.partition(":")
        if k.strip() in ("flags", "Features"):
            flags |= set(v.split())
            arm |= k.strip() == "Features"
    if "avx2" in flags:                                 # Q4_0 Q4_K IQ4_NL MXFP4, and Q2_K with AVX-512
        return {2: 8, 12: 8, 20: 8, 39: 8} | ({10: 8} if "avx512f" in flags else {})
    if arm and flags & {"asimddp", "i8mm"}:             # Q4_0 Q8_0 Q1_0 IQ4_NL MXFP4 Q4_K Q5_K Q6_K
        return {2: 4, 8: 4, 41: 4, 20: 4, 39: 4, 12: 8, 13: 8, 14: 8}
    return {}


def physical_cores():
    cores = set()
    base = "/sys/devices/system/cpu"
    for d in os.listdir(base):
        if d.startswith("cpu") and d[3:].isdigit():
            try:
                with open(f"{base}/{d}/topology/core_id") as f, open(f"{base}/{d}/topology/physical_package_id") as g:
                    cores.add((g.read().strip(), f.read().strip()))
            except OSError:
                pass
    return len(cores) or os.cpu_count() or 4


def ladder(target, lo, ctx_train):
    """Context lengths to try, longest first: `target` halved step by step (with intermediate 96K/48K/24K steps),
    ending at exactly `lo`, never longer than the model was trained for."""
    if target < SMALLEST_CTX or lo < SMALLEST_CTX:
        raise ValueError(f"a context shorter than {SMALLEST_CTX} words isn't usable (asked for {min(target, lo)})")
    top = min(target, int(ctx_train)) if ctx_train and int(ctx_train) > 0 else target
    lo = min(lo, top)
    out, c = [], top
    while c > lo:
        out.append(c)
        c //= 2
    out.append(lo)
    steps = (98304, 65536, 49152, 32768, 24576, 16384, 8192)
    return sorted(set(out) | {m for m in steps if lo < m < top}, reverse=True)


def _lora_bytes(raw, scaled=False):
    total = 0
    for item in str(raw).split(","):
        item = item.strip()
        if not item:
            continue
        p = item.rpartition(":")[0].strip() if scaled and ":" in item else item
        total += os.path.getsize(os.path.expanduser(p))
    return total


def supports_cache_reuse(model):
    """True iff the model uses pure full-attention KV cache (safe for --cache-reuse KV shifting)."""
    if getattr(model, "window", None):
        return False
    kv = getattr(model, "kv", None) or {}
    arch = (getattr(model, "meta", None) or {}).get("arch")
    for suffix in (".attention.shared_kv_layers", ".attention.kv_lora_rank"):
        v = kv.get(f"{arch}{suffix}") if arch else None
        if type(v) is int and v > 0:
            return False
        if any(k.endswith(suffix) and type(val) is int and val > 0 for k, val in kv.items()):
            return False
    loop_count = kv.get(f"{arch}.loop.count") if arch else None
    if type(loop_count) is int and loop_count > 1:
        return False
    if any(k.endswith(".loop.count") and type(val) is int and val > 1 for k, val in kv.items()):
        return False
    if hasattr(model, "loop_mult") and any(model.loop_mult(i) > 1 for i in range(getattr(model, "n_layer", 0))):
        return False
    kinds = getattr(model, "kinds", None) or {}
    vals = set(kinds.values())
    return "attn" in vals and "recr" not in vals and "swa" not in vals


def _model_file_bytes(m):
    try:
        return m.file_bytes()
    except OSError:
        return m.total


def own_costs(extra):
    """llama-server options that change memory but that llama-fit-params can't size (see catalog.py) are
    counted here. Returns {fit: options for llama-fit-params, proj: vision projector bytes, proj_work: its working
    memory, proj_card: projector on the card, proj_card_set: explicit --[no-]mmproj-offload, held: weights held in RAM,
    repack: weights may be repacked,
    checkpoints: --ctx-checkpoints, checkpoints_set: explicit --ctx-checkpoints, mtp: multi-token prediction
    drafting, moe_cache: --moe-cache-mib in bytes, moe_cache_set: moe-cache-mib was given,
    moe_cache_cpu_share, moe_cache_cpu_share_set, cache_reuse, cache_reuse_set,
    fa_on: flash-attn enabled (default auto=True unless explicitly off), kv_set: explicit cache-type-k/v,
    kv_k, kv_v, lora: LoRA bytes, model_draft, draft_ngl, draft_ngl_set, draft_kv}."""
    out = {"fit": [], "proj": 0, "proj_work": 0, "proj_card": True, "proj_card_set": False, "held": False, "mlock": False,
           "load_mode_set": False, "lazy_mode": "auto", "repack": True, "repack_set": False,
           "checkpoints": CHECKPOINTS, "checkpoints_set": False, "mtp": False, "draft_max": DRAFT_MAX,
           "moe_cache": 0, "moe_cache_set": False, "moe_cache_cpu_share": 0.0, "moe_cache_cpu_share_set": False,
           "cache_reuse": 0, "cache_reuse_set": False, "no_host": False, "fa_on": True,
           "kv_set": False, "kv_k": None, "kv_v": None,
           "lora": 0, "model_draft": None, "draft_ngl": None, "draft_ngl_set": False, "draft_kv": []}
    proj, tokens, fa = None, None, True
    args = iter(extra)
    for a in args:
        if a == "--mmproj":
            proj = next(args)
            out["proj"] = os.path.getsize(proj)
        elif a == "--image-max-tokens":
            tokens = int(next(args))
        elif a == "--spec-type":
            out["mtp"] = "draft-mtp" in [t.strip() for t in str(next(args)).split(",")]
        elif a == "--spec-draft-n-max":
            out["draft_max"] = max(0, int(next(args)))
        elif a == "--moe-cache-mib":
            out["moe_cache"] = max(0, int(next(args))) * MiB
            out["moe_cache_set"] = True
        elif a == "--moe-cache-cpu-share":
            out["moe_cache_cpu_share"] = float(next(args))
            out["moe_cache_cpu_share_set"] = True
        elif a == "--cache-reuse":
            out["cache_reuse"] = max(0, int(next(args)))
            out["cache_reuse_set"] = True
        elif a in ("--mmproj-offload", "--no-mmproj-offload"):
            out["proj_card"] = a == "--mmproj-offload"
            out["proj_card_set"] = True
        elif a == "--no-mmap":
            out["held"] = True
            out["load_mode_set"] = True
        elif a == "--mlock":
            out["held"] = True
            out["mlock"] = True
            out["load_mode_set"] = True
        elif a == "--mmap":
            out["load_mode_set"] = True
        elif a == "--ctx-checkpoints":
            out["checkpoints"] = max(0, int(next(args)))
            out["checkpoints_set"] = True
        elif a == "--lora":
            out["lora"] += _lora_bytes(next(args), scaled=False)
        elif a == "--lora-scaled":
            out["lora"] += _lora_bytes(next(args), scaled=True)
        elif a == "--model-draft":
            out["model_draft"] = os.path.expanduser(next(args))
        elif a == "--spec-draft-ngl":
            v = str(next(args)).strip().lower()
            out["draft_ngl_set"] = True
            out["draft_ngl"] = 0 if v == "0" else None if v in ("all", "auto") else int(v)
        elif a == "--spec-draft-type-k":
            out["draft_kv"] += ["--cache-type-k", next(args)]
        elif a == "--spec-draft-type-v":
            out["draft_kv"] += ["--cache-type-v", next(args)]
        elif a == "--load-mode":
            v = next(args)
            lv = str(v).strip().lower()
            out["held"] = lv in HELD
            out["mlock"] = lv in ("mlock", "mmap+mlock")
            out["load_mode_set"] = True
            out["fit"] += [a, v]
        elif a == "--lazy-mode":
            v = next(args)
            out["lazy_mode"] = str(v).strip().lower()
            out["fit"] += [a, v]
        else:
            if a in ("--repack", "--no-repack"):
                out["repack"] = a == "--repack"
                out["repack_set"] = True
            out["no_host"] |= a == "--no-host"
            if a in ("--cache-type-k", "-ctk"):
                v = str(next(args))
                out["kv_set"] = True
                out["kv_k"] = v
                out["fit"] += ["--cache-type-k", v]
                continue
            if a in ("--cache-type-v", "-ctv"):
                v = str(next(args))
                out["kv_set"] = True
                out["kv_v"] = v
                out["fit"] += ["--cache-type-v", v]
                continue
            if a in ("--flash-attn", "-fa"):
                v = next(args)
                lv = str(v).strip().lower()
                fa = lv not in ("off", "0", "false", "disabled", "no")
                out["fa_on"] = fa
                out["fit"] += ["--flash-attn", v]
                continue
            out["fit"].append(a)
    if proj:
        out["proj_work"] = projector_work(proj, tokens, fa)
    return out


def projector_work(path, tokens=None, flash_attn=True):
    """A vision projector's working memory for the largest picture it takes: clip.cpp sizes it for a test picture
    and grows it for a bigger one. About 4 bytes x (3 x its width + its ffn width) per patch with flash attention
    (on the processor 120 MiB at 4096 patches and 248 MiB at 8464 for Qwen3-VL's, within 2 % of this), plus a
    patches x patches table per head without. Half again on top (measured on the processor, not yet on a card),
    at least 256 MiB; MMPROJ_SCRATCH when the file doesn't say enough. tokens: --image-max-tokens."""
    try:
        kv, _ = models.read_gguf(path)
    except (OSError, ValueError):
        return MMPROJ_SCRATCH

    def num(k):
        v = kv.get("clip.vision." + k)
        return v if type(v) is int and v > 0 else None
    width, ffn, heads, size, patch = (num(k) for k in ("embedding_length", "feed_forward_length",
                                                      "attention.head_count", "image_size", "patch_size"))
    if not kv.get("clip.has_vision_encoder") or not all((width, ffn, heads, size, patch)) or kv.get("clip.has_audio_encoder"):
        return MMPROJ_SCRATCH
    merge = num("spatial_merge_size") or num("projector.scale_factor") or 1
    kind = kv.get("clip.vision.projector_type") or kv.get("clip.projector_type")
    if tokens and tokens > 0:
        patches = tokens * merge * merge
    elif kind in PICTURE_TOKENS_BY_TYPE:                # clip.cpp's own limit for these, whatever the file says
        patches = PICTURE_TOKENS_BY_TYPE[kind] * merge * merge
    elif num("image_max_pixels"):
        patches = num("image_max_pixels") // (patch * patch)
    elif merge > 1:
        patches = PICTURE_TOKENS * merge * merge       # pictures of any size, up to llama.cpp's usual limit
    else:
        patches = (size // patch) ** 2                 # every picture is scaled to image_size
    work = patches * (3 * width + ffn) * 4 + (0 if flash_attn else heads * patches * patches * 4)
    return max(256 * MiB, int(1.5 * work))


def with_margin(x, frac=EST_MARGIN, fixed=EST_MARGIN_FIXED):
    return int(x * (1 + frac) + fixed)


def padded(exact, uncertain, frac=EST_MARGIN, fixed=EST_MARGIN_FIXED):
    return int(exact + (with_margin(uncertain, frac, fixed) if uncertain else 0))


def make(model_path, target_ctx=None, min_ctx=MIN_CTX, cpu_only=False, leave_gpu=0,
         vram_free=None, ram_avail=None, threads=None, why_gpu_off=None, device_check=False, extra=(),
         card=AUTO, mem=None, keep=None, pin_kv=None, ram_credit=0, backend=None):
    """Return a plan dict, or one with plan["refuse"] set to the reason.
    target_ctx: context to aim for; None = automatic (see CTX_CAP, CTX_SHARE).
    device_check: also ask llama.cpp for its own estimate on the card (starts the card's driver briefly).
    extra: llama-server options that change memory (catalog.Entry.planning_args()); see own_costs for the ones
    lodger counts itself.
    card: the graphics card (default: the one lodger chose; None: there is none); mem: /proc/meminfo numbers;
    keep: graphics memory to leave for the desktop (default: reserve.py). model_path may also be a Model.
    pin_kv: optional (k_type, v_type) tuple pinning KV cache dtypes and disabling automatic KV quantization.
    ram_credit: extra RAM bytes to credit to ram_avail (clamped at MemTotal) before computing ram_budget.
    backend: optional graphics backend preference ('rocm', 'cuda', 'vulkan', 'cpu', 'auto', or None)."""
    req_backend = backend.strip().lower() if isinstance(backend, str) else None
    if req_backend in ("", "auto"):
        req_backend = None
    if req_backend == "cpu":
        cpu_only = True
    m = model_path if isinstance(model_path, Model) else models.load(model_path)
    L = m.n_layer
    why = []
    raw_extra = list(extra)
    init_k = str(pin_kv[0]) if pin_kv is not None else "f16"
    init_v = str(pin_kv[1]) if pin_kv is not None else "f16"
    init_cache_reuse = 256 if supports_cache_reuse(m) else 0
    init_mmproj_offload = True
    pin_extra = []

    def refused(reason):
        return {
            "model": m.path, "name": m.meta.get("name"), "why": why, "refuse": reason,
            "cache_type_k": init_k, "cache_type_v": init_v,
            "mmproj_offload": init_mmproj_offload, "proj_work_est": 0,
            "cache_reuse": init_cache_reuse, "degraded": False,
            "extra_args": list(raw_extra) + list(pin_extra),
        }
    if not L:
        return refused(f"lodger can't place this model: it has no layers it knows ({m.meta.get('arch') or 'unknown'} design)")
    leave_gpu = max(0, leave_gpu)
    own_extra = own_costs(raw_extra)
    extra, proj, proj_card, held = (own_extra[k] for k in ("fit", "proj", "proj_card", "held"))
    user_k, user_v = own_extra["kv_k"], own_extra["kv_v"]
    if pin_kv is not None:
        pin_k, pin_v = str(pin_kv[0]), str(pin_kv[1])
        if (not own_extra["fa_on"]
                and (pin_k.strip().lower() not in ("f16", "f32", "bf16")
                     or pin_v.strip().lower() not in ("f16", "f32", "bf16"))):
            pin_kv = None
    if pin_kv is not None:
        pin_k, pin_v = str(pin_kv[0]), str(pin_kv[1])
        base_k = user_k or pin_k
        base_v = user_v or pin_v
        pin_extra = (([] if user_k is not None else ["--cache-type-k", pin_k])
                     + ([] if user_v is not None else ["--cache-type-v", pin_v]))
    else:
        base_k = user_k or "f16"
        base_v = user_v or "f16"
    init_k, init_v = base_k, base_v
    cache_reuse = own_extra["cache_reuse"] if own_extra["cache_reuse_set"] else init_cache_reuse
    init_cache_reuse = cache_reuse
    init_mmproj_offload = True if not proj else bool(proj_card)
    extra = list(extra) + list(pin_extra)
    moe_cache = own_extra["moe_cache"]
    lora_bytes = own_extra["lora"]
    if own_extra["mtp"]:
        if not m.mtp:
            return refused("its settings ask for multi-token prediction drafting (spec-type draft-mtp), but this model "
                           "file has no MTP layers")
        mtp_bytes = sum(l["dense"] + l["experts"] for l in m.mtp.values())
        m = m.with_mtp()
    if moe_cache:
        if not m.is_moe:
            return refused("its settings ask for an expert cache (moe-cache-mib), but this isn't a mixture-of-experts model")
        least = min_moe_cache(m)
        if moe_cache < least:
            return refused(f"its expert cache (moe-cache-mib {moe_cache // MiB}) is too small for one word's experts: "
                           f"llama.cpp needs at least {-(-least // MiB)}")
    dm = None
    if own_extra["model_draft"]:
        try:
            dm = models.load(own_extra["model_draft"])
        except (OSError, ValueError, SystemExit) as ex:
            return refused(f"its draft model (model-draft) can't be read: {ex}")
        if not dm.n_layer:
            return refused(f"its draft model (model-draft) has no layers it knows ({dm.meta.get('arch') or 'unknown'})")
    card = sysmem.dgpu() if card is AUTO else card
    mem = sysmem.meminfo() if mem is None else mem
    cfg = config.get()
    live = vram_free is None                    # not a --pretend plan
    ram_avail = mem["MemAvailable"] if ram_avail is None else ram_avail
    credit = max(0, ram_credit or 0)
    if credit:
        ram_avail = min(mem["MemTotal"], ram_avail + credit)
    eff_mem = dict(mem, MemAvailable=ram_avail) if (credit or ram_avail != mem.get("MemAvailable")) else mem
    active_backend = None
    if card is None:
        no_card = gpus.why_none(cfg["gpu"])
    elif live and card.asleep() and not cfg["wake_gpu"]:
        no_card = "the graphics card is asleep (power saving); lodger doesn't wake it (wake_gpu in config.toml)"
    elif live and not card.integrated and gpus.power_source()[0] == "battery" and not cfg["gpu_on_battery"]:
        no_card = "the PC is on battery; lodger starts work on the graphics card only when plugged in (gpu_on_battery)"
    elif live and card.free(meminfo=eff_mem) is None:
        no_card = card.why_unknown() or "its free memory can't be read"
    else:
        t = engine.for_device(card, backend=req_backend) if req_backend else engine.for_device(card)
        no_card, active_backend = t.get("why"), t.get("backend")
    if live:
        vram_free = (card.free(meminfo=eff_mem) or 0) if card else 0
    ram_keep = max(RAM_KEEP_FREE_MIN, int(mem["MemTotal"] * RAM_KEEP_FREE_FRAC))
    ram_budget = ram_avail - ram_keep
    shared = bool(card and card.integrated)
    carve = 0
    if shared:
        co = card.carveout() if hasattr(card, "carveout") else None
        if isinstance(co, dict) and co.get("total", 0) >= gpus.CARVEOUT_MIN:
            carve = min(max(0, vram_free), max(0, co.get("free", 0)))
        # built-in graphics take their GTT memory from RAM (never more than RAM can spare),
        # while dedicated BIOS UMA carve-out (>= CARVEOUT_MIN) is outside MemAvailable already
        vram_free = carve + max(0, min(vram_free - carve, ram_budget))
    keep_why = None
    if keep is None:
        keep, keep_why = reserve.reserve(card.pci, card.total(meminfo=eff_mem)) if card else (reserve.floor(0), None)
    vram_budget = vram_free - keep - leave_gpu

    auto = target_ctx is None
    min_ctx = MIN_CTX if min_ctx is None else min_ctx
    ctxs = ladder(CTX_CAP if auto else target_ctx, min(min_ctx, CTX_CAP if auto else target_ctx), m.meta.get("ctx_train"))
    bend = window_bend(m, extra)
    draft_costs = None
    if dm is not None:
        if dm.meta.get("arch") == "dflash":
            draft_costs = _dflash_costs(dm, own_extra["draft_kv"])
        else:
            dbend = window_bend(dm, own_extra["draft_kv"])
            draft_costs = Costs(dm, ctxs[-1], ctxs[0], own_extra["draft_kv"], [dbend] if dbend else ())

    costs_by_kv = {}
    gpu_disabled = bool(cpu_only or no_card or why_gpu_off)
    usable_ctx = min(32768, ctxs[0])
    probe_kw = {"backend": req_backend} if req_backend else {}
    has_n_cpu_ffn = bool(
        not gpu_disabled and not m.is_moe and m.ffn() > 0
        and engine.supports_flag(engine.bin_dir(), "--n-cpu-ffn")
    )

    def _ckpt_size(costs_obj, c):
        """One checkpoint at context c: the recurrent state and the sliding windows."""
        f = costs_obj.fixed(c)
        if bend and bend >= ctxs[0]:
            kinds = m.kinds or {}
            swa_w = sum((m.kv_weight(i) or float(m.loop_mult(i))) for i, k in kinds.items() if k == "swa")
            attn_w = sum((m.kv_weight(i) or float(m.loop_mult(i))) for i, k in kinds.items() if k == "attn")
            f += int(costs_obj.per_tok * c * (swa_w / (swa_w + attn_w) if swa_w else 1))
        return f

    def _get_costs(kv_key):
        if kv_key not in costs_by_kv:
            c = Costs(m, ctxs[-1], ctxs[0], list(extra) + list(kv_key), [bend] if bend else ())
            if own_extra["mtp"]:
                c.add_draft(m, own_extra["draft_max"])
            costs_by_kv[kv_key] = c
        return costs_by_kv[kv_key]

    def _attempt(kv_extra=(), use_draft_gpu=True, allow_repack=True, proj_card_override=None):
        eff_proj_card = proj_card if proj_card_override is None else bool(proj_card_override)
        auto_shed_mmproj = bool(proj and proj_card and not eff_proj_card)
        mmproj_offload = True if not proj else eff_proj_card
        kv_key = tuple(kv_extra)
        fit_extra = list(extra) + list(kv_key)
        kv_k, kv_v = base_k, base_v
        it = iter(kv_key)
        for tok in it:
            if tok in ("--cache-type-k", "-ctk"):
                kv_k = str(next(it))
            elif tok in ("--cache-type-v", "-ctv"):
                kv_v = str(next(it))
        resolved_extra = list(raw_extra) + list(pin_extra) + list(kv_key)
        if auto_shed_mmproj:
            resolved_extra = [x for x in resolved_extra if x != "--mmproj-offload"]
            if "--no-mmproj-offload" not in resolved_extra:
                resolved_extra.append("--no-mmproj-offload")
        why = []
        costs = _get_costs(kv_key)

        def unseen_parts(g):
            """What llama-fit-params doesn't know about on the card with placement g: (weights, runtime) of MTP
            drafting (its layers, cache, state copies and scratch; llama-fit-params isn't told --spec-type)."""
            if not own_extra["mtp"]:
                return 0, 0
            on = range(L - g["ngl_layers"], L)
            weights = sum(m.mtp[i]["dense"] + (m.mtp[i]["experts"] if i >= g["n_cpu_moe"] else 0)
                          for i in m.mtp if i in on)
            runtime = int(sum(v for i, v in draft_ctx(m, costs, g["ctx"]).items() if i in on)) + costs.draft_compute_at(g["ctx"])
            return weights, runtime

        def unseen(g):
            return sum(unseen_parts(g))

        def fair(budget):
            """Automatic context: the lengths that cost at most CTX_SHARE of `budget` (at least the shortest)."""
            if not auto:
                return ctxs
            return [c for c in ctxs if with_margin(costs.context(c)) <= CTX_SHARE * budget] or ctxs[-1:]

        def _finish_fields(p):
            p["cache_type_k"] = kv_k
            p["cache_type_v"] = kv_v
            p["mmproj_offload"] = mmproj_offload
            p.setdefault("proj_work_est", 0)
            p["cache_reuse"] = cache_reuse
            p["extra_args"] = list(resolved_extra)
            p["degraded"] = bool(
                p.get("ngl", 0) > 0
                and (p.get("n_cpu_moe", 0) > 0
                     or p.get("n_cpu_ffn", 0) > 0
                     or p.get("ngl_layers", 0) < L
                     or auto_shed_mmproj)
            )
            return p

        plan = {
            "model": m.path, "name": m.meta.get("name"), "arch": m.meta.get("arch"),
            "layers": L, "moe": m.is_moe, "model_bytes": m.total,
            "vram_free": vram_free, "vram_budget": vram_budget, "ram_avail": ram_avail, "ram_budget": ram_budget,
            "keep": keep, "shared_memory": shared,
            "threads": threads or max(2, physical_cores() - 2),
            "why": why, "refuse": None,
        }
        why.append(f"Model: {m.meta.get('name')} ({m.meta.get('arch')}), {m.total / GiB:.1f} GiB, {L} layers"
                   + (f", mixture of experts ({m.meta.get('expert_used')} of {m.meta.get('expert_count')} "
                      "experts per word)" if m.is_moe else "") + ".")
        why.append(f"Free right now: {vram_free / GiB:.1f} GiB on the graphics card, {ram_avail / GiB:.1f} GiB RAM."
                   if not shared else (
                       f"Free right now: {carve / GiB:.1f} GiB dedicated UMA + {ram_avail / GiB:.1f} GiB RAM, "
                       f"shared by the processor and its built-in graphics (graphics can take {vram_free / GiB:.1f} GiB "
                       "in total, within its GTT limit)."
                       if carve else
                       f"Free right now: {ram_avail / GiB:.1f} GiB RAM, shared by the processor and "
                       f"its built-in graphics; the graphics can take {vram_free / GiB:.1f} GiB of it (what RAM can spare, "
                       "within its GTT limit)."))
        if credit:
            why.append(f"RAM credit: +{credit / GiB:.1f} GiB from the running model (capped at "
                       f"{mem['MemTotal'] / GiB:.1f} GiB total).")
        if keep_why:
            why.append(f"Desktop reserve: {keep_why}.")
        why.append(f"Kept back: {keep / GiB:.1f} GiB of graphics memory for the desktop"
                   + (f" + {leave_gpu / GiB:.1f} GiB you asked to leave" if leave_gpu else "")
                   + f", {ram_keep / GiB:.1f} GiB RAM for everything else. "
                   f"Our runtime estimates (context and scratch) get +{EST_MARGIN:.0%} + "
                   f"{EST_MARGIN_FIXED // MiB} MiB extra on top.")
        trained = m.meta.get("ctx_train")
        if not (type(trained) is int and trained > 0):
            why.append("The model file doesn't say how long a context it was trained for; "
                       "lodger doesn't limit it to that.")
        elif not auto and target_ctx > trained:
            why.append(f"Context at most {trained} words, what this model was trained for (asked for {target_ctx}).")

        if own_extra["mtp"]:
            why.append(f"Multi-token prediction drafting (spec-type draft-mtp): its {len(m.mtp)} MTP layer(s) are loaded "
                       f"too ({mtp_bytes / GiB:.1f} GiB), with a second context as long as the main one and its own "
                       "scratch, counted.")
        proj_need = proj + own_extra["proj_work"] if proj else 0
        if proj:
            if auto_shed_mmproj:
                why.append(f"Vision projector: {proj / GiB:.1f} GiB + {own_extra['proj_work'] / GiB:.1f} GiB for "
                           "pictures; vision projector kept in RAM to fit on the card (--no-mmproj-offload).")
            else:
                why.append(f"Vision projector: {proj / GiB:.1f} GiB + {own_extra['proj_work'] / GiB:.1f} GiB for pictures, "
                           "counted " + ("on the graphics card when the model is there, else in RAM."
                                         if eff_proj_card else "in RAM (no-mmproj-offload)."))
        if lora_bytes:
            why.append(f"LoRA adapters: {lora_bytes / MiB:.0f} MiB, counted "
                       "on the graphics card when the model is there, else in RAM.")
        if dm is not None:
            why.append(f"Draft model ({dm.meta.get('name') or os.path.basename(dm.path)}): "
                       f"{dm.total / GiB:.1f} GiB, counted.")

        gpu = None
        cur_moe_cache = moe_cache
        draft_on_gpu = dm is not None and use_draft_gpu and own_extra["draft_ngl"] != 0
        draft_gpu_w = (dm.dense() + dm.experts() + dm.output + dm.other) if dm is not None else 0
        draft_spec = ({"exact": draft_gpu_w, "uncertain": lambda c: draft_costs.context(c) + draft_costs.compute_at(c)}
                      if draft_on_gpu else None)
        if gpu_disabled:
            why.append("Graphics card not used: "
                       + (why_gpu_off or ("you asked for processor only" if cpu_only else no_card)) + ".")
        else:
            overhead, src = learned_overhead(card.pci, active_backend)
            proj_on_card = proj_need if eff_proj_card else 0
            proj_work_on_card = own_extra["proj_work"] if (proj and eff_proj_card) else 0
            more = overhead + proj_on_card + lora_bytes          # on the card besides llama.cpp's own estimate
            budget, w = vram_budget, []

            def apply_auto_cache(g, cur_budget):
                if not (g and g["n_cpu_moe"] and not own_extra["moe_cache_set"]):
                    return g, [], 0, False
                room = max(0, cur_budget - g["gpu_bytes"])
                size = auto_moe_cache(m, g, room, vram_budget=cur_budget)
                if not size:
                    return g, [], 0, False
                w2 = []
                fair_ctxs = fair(cur_budget)
                # Keep the already-selected context fixed so best_offload doesn't shift context down and reject cache
                cached = place_on_gpu(m, costs, [g["ctx"]], cur_budget, w2, more, size, draft_spec,
                                      auto=False, allow_ffn=has_n_cpu_ffn)
                # only where it costs neither context nor whole layers
                if cached and cached["n_cpu_moe"] and cached["ctx"] == g["ctx"] and cached["ngl"] == g["ngl"]:
                    if g["ctx"] != fair_ctxs[0]:
                        w2.append(f"Context shortened from {fair_ctxs[0]} to {g['ctx']} words to make room.")
                    return cached, w2, size, True
                return g, [], 0, False

            gpu = place_on_gpu(m, costs, fair(budget), budget, w, more, cur_moe_cache, draft_spec,
                               auto=auto, allow_ffn=has_n_cpu_ffn)
            promoted_full = False
            if (gpu and device_check and gpu["ngl_layers"] == L
                    and (gpu["n_cpu_moe"] > 0 or gpu.get("n_cpu_ffn", 0) > 0)):
                d_w = draft_gpu_w if draft_on_gpu else 0
                d_r = (draft_costs.context(gpu["ctx"]) + draft_costs.compute_at(gpu["ctx"])) if draft_on_gpu else 0
                full_exact = m.dense() + m.experts() + m.output + m.other + more + d_w
                full_uncertain = costs.context(gpu["ctx"]) + costs.compute_at(gpu["ctx"]) + d_r
                if full_exact + full_uncertain <= vram_budget:
                    full_g = gpu_plan(m, L, 0, gpu["ctx"], 0, True)
                    try:
                        d_full = probe(m, gpu["ctx"], (full_g["ngl"], 0), fit_extra, dev=card, **probe_kw)
                    except SystemExit:
                        d_full = None
                    if d_full is not None:
                        llama_full = d_full["model"] + d_full["context"] + d_full["compute"]
                        u_w, u_r = unseen_parts(full_g)
                        exact_full = d_full["model"] + overhead + proj_on_card + lora_bytes + u_w + d_w
                        uncertain_full = d_full["context"] + d_full["compute"] + u_r + d_r
                        check_full = padded(exact_full, uncertain_full, CHECK_MARGIN, CHECK_MARGIN_FIXED)
                        if check_full <= vram_budget:
                            beside_full = overhead + proj_on_card + lora_bytes + u_w + u_r + d_w + d_r
                            plan["llama_gpu_est"] = llama_full
                            gpu = gpu_plan(m, L, 0, gpu["ctx"], llama_full + beside_full, True, check_full)
                            w = [f"Everything fits on the graphics card with a {gpu['ctx']}-word context "
                                 f"({check_full / GiB:.1f} GiB of {vram_budget / GiB:.1f} GiB usable, confirmed by llama.cpp with margin)."]
                            promoted_full = True
            if not promoted_full:
                gpu, w_ac, size_ac, used_ac = apply_auto_cache(gpu, budget)
                if used_ac:
                    w, cur_moe_cache = w_ac, size_ac
                    plan["moe_cache_mib"] = size_ac // MiB

            seen_keys = set()
            prev_check = None
            for attempt in range(4):
                if not (gpu and device_check) or promoted_full:
                    break
                g_key = ((gpu["ngl"], gpu["n_cpu_moe"], gpu["n_cpu_ffn"])
                         if gpu.get("n_cpu_ffn") else (gpu["ngl"], gpu["n_cpu_moe"]))
                place_key = (gpu["ctx"], g_key, cur_moe_cache)
                if place_key in seen_keys:
                    w.append("Couldn't get our plan and llama.cpp's estimate to agree; not using the graphics card.")
                    gpu = None
                    break
                seen_keys.add(place_key)
                try:
                    d = probe(m, gpu["ctx"], g_key, fit_extra, dev=card, **probe_kw)
                except SystemExit as ex:
                    msg = (str(ex).strip() or "probe failed").splitlines()[0]
                    w.append(f"llama.cpp couldn't check the card placement ({msg}); not using the graphics card.")
                    gpu = None
                    break
                llama = d["model"] + d["context"] + d["compute"]
                plan["llama_gpu_est"] = llama
                u_weights, u_runtime = unseen_parts(gpu)
                moe_c = cur_moe_cache if gpu["n_cpu_moe"] else 0
                d_w = draft_gpu_w if draft_on_gpu else 0
                d_r = (draft_costs.context(gpu["ctx"]) + draft_costs.compute_at(gpu["ctx"])) if draft_on_gpu else 0
                beside_llama = proj_on_card + lora_bytes + moe_c + u_weights + u_runtime + d_w + d_r
                beside = overhead + beside_llama
                exact_llama = d["model"] + overhead + proj_on_card + lora_bytes + moe_c + u_weights + d_w
                uncertain_llama = d["context"] + d["compute"] + u_runtime + d_r
                check_bytes = padded(exact_llama, uncertain_llama, CHECK_MARGIN, CHECK_MARGIN_FIXED)
                if llama + beside <= gpu["gpu_est"] and check_bytes <= vram_budget:
                    break                                   # our own estimate is the higher one and llama.cpp fits
                short = check_bytes - gpu["gpu_bytes"]
                if check_bytes <= vram_budget:              # the real limit, not the shrunk working budget
                    gpu.update(gpu_est=llama + beside, gpu_bytes=check_bytes)
                    break
                if not own_extra["moe_cache_set"] and cur_moe_cache > 0 and check_bytes - cur_moe_cache <= vram_budget:
                    room = vram_budget - (check_bytes - cur_moe_cache)
                    cap_mc = min(auto_moe_cache(m, gpu, room, vram_budget=vram_budget), room // MiB * MiB)
                    new_mc = cap_mc if cap_mc >= min_moe_cache(m) else 0
                    delta = cur_moe_cache - new_mc
                    cur_moe_cache = new_mc
                    if cur_moe_cache:
                        plan["moe_cache_mib"] = cur_moe_cache // MiB
                    else:
                        plan.pop("moe_cache_mib", None)
                    gpu.update(gpu_est=llama + beside - delta, gpu_bytes=check_bytes - delta)
                    break
                if attempt == 3:
                    w.append("Couldn't get our plan and llama.cpp's estimate to agree; not using the graphics card.")
                    gpu = None
                    break
                # Avoid compounding prior shrink deltas when llama.cpp responds to shrinks; if check_bytes stayed
                # flat or grew despite shrinking, step down by short so retries escape a flat plateau within 4 tries.
                overshoot = max(0, check_bytes - vram_budget)
                if attempt > 0 and prev_check is not None and check_bytes >= prev_check:
                    budget -= max(short, overshoot)
                else:
                    budget = min(budget - overshoot, vram_budget - short)
                prev_check = check_bytes
                shrink_msg = (f"llama.cpp's own estimate for the card was {max(0, short) // MiB} MiB higher than ours; "
                              "planned smaller.")
                w = [shrink_msg]
                cur_moe_cache = moe_cache
                plan.pop("moe_cache_mib", None)
                gpu = place_on_gpu(m, costs, fair(vram_budget), budget, w, more, cur_moe_cache, draft_spec,
                                   auto=auto, allow_ffn=has_n_cpu_ffn)
                gpu2, w2, size2, used2 = apply_auto_cache(gpu, budget)
                if used2:
                    gpu, w, cur_moe_cache = gpu2, [shrink_msg] + w2, size2
                    plan["moe_cache_mib"] = size2 // MiB

            why.extend(w)
            if gpu and dm is not None and not draft_on_gpu and not own_extra["draft_ngl_set"]:
                plan["draft_ngl"] = 0
                why.append("Draft model placed on the processor (spec-draft-ngl 0) so the main model fits on the card.")
            if gpu and cur_moe_cache and gpu["n_cpu_moe"]:
                why.append(f"Expert cache (moe-cache-mib): {cur_moe_cache // MiB} MiB on the card for experts "
                           "kept in RAM, counted"
                           + (" (chosen by lodger: the experts used most stay on the card, which writes faster than "
                              "keeping fixed layers' experts there; moe-cache-mib = 0 in models.toml turns it off)."
                              if "moe_cache_mib" in plan else "."))
                if not own_extra["moe_cache_cpu_share_set"]:
                    plan["moe_cache_cpu_share"] = (
                        0.25 if plan["threads"] >= 6 and engine.supports_flag(engine.bin_dir(), "--moe-cache-cpu-share")
                        else 0.0
                    )
            if gpu:
                d_need = (draft_gpu_w + draft_costs.context(gpu["ctx"]) + draft_costs.compute_at(gpu["ctx"])) if draft_on_gpu else 0
                # Everything reserved on the card beyond llama.cpp's estimate (proj_work_est is tracked separately
                # so learned_overhead() can exclude on-demand vision scratch on text-only VLM runs).
                plan["beside_llama"] = (proj_on_card + lora_bytes
                                        + (cur_moe_cache if gpu["n_cpu_moe"] else 0) + unseen(gpu) + d_need)
                plan["proj_work_est"] = proj_work_on_card
                why.append("Card estimate: "
                           + (f"llama.cpp says {plan['llama_gpu_est'] / GiB:.1f} GiB" if "llama_gpu_est" in plan
                              else "our own (llama.cpp asked only for real runs)")
                           + f", plus {overhead // MiB} MiB for the card's runtime ({src}).")
            plan["overhead"] = overhead

        if gpu is None:
            plan.update(ngl=0, ngl_layers=0, n_cpu_moe=0, n_cpu_ffn=0, ctx=None, output_on_gpu=False,
                        gpu_bytes=0, gpu_est=0, beside_llama=0, proj_work_est=0)
            plan.pop("moe_cache_mib", None)
            plan.pop("moe_cache_cpu_share", None)
            plan.pop("llama_gpu_est", None)
            plan.pop("draft_ngl", None)
            draft_on_gpu = False
            if own_extra["moe_cache"]:
                plan["refuse"] = ("Its settings ask for an expert cache on the graphics card (moe-cache-mib), but "
                                  "the card isn't used for this model; llama.cpp would stop "
                                  "('MoE cache requires a GPU backend').")
                return _finish_fields(plan), None, True
        else:
            plan.update(gpu)
            if shared:
                gtt_share = max(0, gpu["gpu_bytes"] - carve)
                ram_budget_rem = ram_budget - gtt_share    # only the GTT portion comes out of RAM
                plan["ram_budget"] = ram_budget_rem
                if carve:
                    why.append(f"The built-in graphics' part ({gpu['gpu_bytes'] / GiB:.1f} GiB: "
                               f"{min(gpu['gpu_bytes'], carve) / GiB:.1f} GiB dedicated UMA, "
                               f"{gtt_share / GiB:.1f} GiB from RAM); "
                               f"{max(0, ram_budget_rem) / GiB:.1f} GiB RAM is left for the rest.")
                else:
                    why.append(f"The built-in graphics' part ({gpu['gpu_bytes'] / GiB:.1f} GiB) comes out of RAM; "
                               f"{max(0, ram_budget_rem) / GiB:.1f} GiB RAM is left for the rest.")
            else:
                ram_budget_rem = ram_budget
        if gpu is None:
            ram_budget_rem = ram_budget

        on_cpu_layers = set(range(L - plan["ngl_layers"]))
        ffn_on_cpu = set(range(plan.get("n_cpu_ffn", 0))) - on_cpu_layers
        experts_on_cpu = on_cpu_layers | set(range(plan["n_cpu_moe"]))
        out_cpu = not plan["output_on_gpu"]
        cpu_weights = (m.token_embd + m.per_layer_embd + m.other + m.dense(on_cpu_layers)
                       + m.ffn(ffn_on_cpu) + m.experts(experts_on_cpu) + (m.output if out_cpu else 0))
        if dm is not None:
            if draft_on_gpu:
                cpu_weights += dm.token_embd + dm.per_layer_embd
            else:
                cpu_weights += dm.total

        lazy_ple = 0
        if own_extra["lazy_mode"] == "on" and not own_extra["mlock"]:
            lazy_ple = m.per_layer_embd + (dm.per_layer_embd if dm is not None else 0)
        resident_weights = cpu_weights - lazy_ple
        lazy_work = min(lazy_ple, LAZY_PLE_WORK)

        potential_copied = 0
        if held:
            copied, cached = resident_weights, lazy_work
        else:
            all_repacks = cpu_repacks() if own_extra["repack"] and (gpu is None or own_extra["no_host"]) else {}
            if all_repacks and not allow_repack:
                potential_copied, _ = m.repacked(all_repacks, on_cpu_layers, experts_on_cpu, out_cpu,
                                                 ffn_layers=on_cpu_layers | ffn_on_cpu)
                if dm is not None and not draft_on_gpu:
                    dm_potential, _ = dm.repacked(all_repacks, set(range(dm.n_layer)), set(range(dm.n_layer)), True)
                    potential_copied += dm_potential
            repacks = all_repacks if allow_repack else {}
            copied, copied_out = m.repacked(repacks, on_cpu_layers, experts_on_cpu, out_cpu,
                                            ffn_layers=on_cpu_layers | ffn_on_cpu)
            tied_saved = (m.token_embd - copied_out) if (m.tied and out_cpu) else 0
            if dm is not None and not draft_on_gpu:
                dm_copied, dm_out = dm.repacked(repacks, set(range(dm.n_layer)), set(range(dm.n_layer)), True)
                copied += dm_copied
                if dm.tied:
                    tied_saved += dm.token_embd - dm_out
            cached = resident_weights - copied - tied_saved + lazy_work
        plan["ram_copied"] = copied
        if lazy_ple:
            plan["lazy_weights"] = lazy_ple
            why.append(f"Lazy-loaded per-layer embeddings (lazy-mode on): {lazy_ple / GiB:.1f} GiB read from disk on "
                       f"demand ({lazy_work / GiB:.1f} GiB working set counted in RAM).")
        if not held and not allow_repack and potential_copied:
            plan["no_repack"] = True

        keeps = m.window or any(k in ("swa", "recr") for k in (m.kinds or {}).values())
        extra_mtp_ckpt = 1 if own_extra["mtp"] and m.window else 0
        base_ckpts = own_extra["checkpoints"] if keeps else 0
        n_ckpt = (base_ckpts + extra_mtp_ckpt) if keeps else 0

        def ckpt(c):
            return _ckpt_size(costs, c)

        exact_ram = (PROC_OVERHEAD
                     + (proj_need if gpu is None or not eff_proj_card else 0)
                     + (lora_bytes if gpu is None else 0)
                     + copied)

        def draft_cpu_u(c):
            return (draft_costs.context(c) + draft_costs.compute_at(c)) if (dm is not None and not draft_on_gpu) else 0

        def uncertain_no_ckpt(c):
            if gpu is None:
                return costs.context(c) + costs.compute_at(c) + draft_cpu_u(c)
            share = layer_ctx(m, costs, c)
            cpu_ctx_share = sum(share[i] for i in on_cpu_layers) if plan["ngl_layers"] < L else 0
            comp = costs.compute_at(c) if (plan["n_cpu_moe"] or plan.get("n_cpu_ffn") or plan["ngl_layers"] < L) else 0
            return int(cpu_ctx_share) + comp + draft_cpu_u(c)

        def cap_ckpts(c, min_cap=0):
            per_c = ckpt(c)
            base_u = uncertain_no_ckpt(c)
            if not keeps or per_c <= 0:
                return n_ckpt, None
            if padded(exact_ram, base_u + n_ckpt * per_c) <= ram_budget_rem:
                return n_ckpt, None
            if own_extra["checkpoints_set"]:
                return n_ckpt, None
            for cap_n in range(base_ckpts - 1, min_cap - 1, -1):
                tot = cap_n + extra_mtp_ckpt
                if padded(exact_ram, base_u + tot * per_c) <= ram_budget_rem:
                    return tot, cap_n
            return None, None

        def less(c, cur_n_ckpt):
            """What a setting in models.toml would take off the model's own memory, in words."""
            ways = ([f"no-repack = true leaves out the {copied / GiB:.1f} GiB of repacked weights (the processor gets "
                     "slower)"] if copied and not held else [])
            ways += ([f"a smaller ctx-checkpoints (now {cur_n_ckpt}) saves {ckpt(c) / GiB:.2f} GiB per checkpoint"]
                     if cur_n_ckpt and ckpt(c) else [])
            return (" In models.toml, " + "; ".join(ways) + ".") if ways else ""

        if held:
            why.append(f"The weights kept in RAM ({resident_weights / GiB:.1f} GiB) are held there (no-mmap or mlock), "
                       "so they count as the model's own memory.")
        elif copied:
            why.append(f"llama.cpp copies {copied / GiB:.1f} GiB of the weights the processor runs into a faster layout "
                       "(repack) in its own memory: counted as the model's own.")
        elif plan.get("no_repack"):
            why.append(f"Weight repacking turned off (--no-repack) to save {potential_copied / GiB:.1f} GiB of RAM "
                       "(the processor runs slower, but keeps room for the model and its context).")
        u = 0
        if gpu is None:
            ram_ctxs = fair(ram_budget_rem)
            fair_top_ram = ram_ctxs[0]

            def need_at(c, ck):
                return exact_ram + uncertain_no_ckpt(c) + ck * ckpt(c)

            def need_bytes_at(c, ck):
                return padded(exact_ram, uncertain_no_ckpt(c) + ck * ckpt(c))

            ctx = next((c for c in ram_ctxs if need_bytes_at(c, n_ckpt) <= ram_budget_rem), None)
            if ctx is None and keeps and not own_extra["checkpoints_set"]:
                for min_c in (1, 0):
                    for c in ram_ctxs:
                        chosen_n, capped = cap_ckpts(c, min_cap=min_c)
                        if chosen_n is not None:
                            ctx, n_ckpt = c, chosen_n
                            plan["ctx_checkpoints"] = capped
                            why.append(f"Context checkpoints capped from {base_ckpts} to {capped} to fit in RAM.")
                            break
                    if ctx is not None:
                        break
            if ctx is None:
                plan["refuse"] = (f"Not enough RAM even on the processor: context, scratch and the model's own "
                                  f"copies need {need_bytes_at(ctxs[-1], n_ckpt) / GiB:.1f} GiB (with margin), "
                                  f"{max(0, ram_budget_rem) / GiB:.1f} GiB can be spared." + less(ctxs[-1], n_ckpt))
                return (_finish_fields(plan),
                        ((False, False, 0, False) if gpu_disabled
                         else (False, False, False, False, False, False, 0, 0, 0, False, 0, False, False)), True)
            plan["ctx"] = ctx
            anon, anon_bytes = need_at(ctx, n_ckpt), need_bytes_at(ctx, n_ckpt)
            why.append(f"Running on the processor only, context {ctx} words.")
        else:
            chosen_n, capped = cap_ckpts(plan["ctx"], min_cap=0)
            if chosen_n is not None and capped is not None:
                n_ckpt = chosen_n
                plan["ctx_checkpoints"] = capped
                why.append(f"Context checkpoints capped from {base_ckpts} to {capped} to fit in RAM.")
            u = uncertain_no_ckpt(plan["ctx"]) + n_ckpt * ckpt(plan["ctx"])
            anon, anon_bytes = exact_ram + u, padded(exact_ram, u)
            if (lazy_ple and not held and not own_extra["load_mode_set"]
                    and engine.supports_flag(engine.bin_dir(), "--load-mode")):
                held_exact = exact_ram - copied + resident_weights
                held_anon, held_bytes = held_exact + u, padded(held_exact, u)
                if held_bytes + lazy_work <= ram_budget_rem:
                    copied, cached = resident_weights, lazy_work
                    exact_ram, anon, anon_bytes = held_exact, held_anon, held_bytes
                    plan["ram_copied"] = copied
                    plan.pop("no_repack", None)
                    plan["load_mode"] = "none"
                    why.append("Loading without mmap (--load-mode none): faster load with lazy-loaded embeddings; "
                               f"the {resident_weights / GiB:.1f} GiB of other CPU weights fit in RAM.")

        if n_ckpt and ckpt(plan["ctx"]):
            why.append(f"Context checkpoints: llama-server keeps up to {n_ckpt} copies of the state this model can't "
                       f"roll back ({ckpt(plan['ctx']) / MiB:.0f} MiB each) in RAM, counted as the model's own.")
        if auto:
            why.append(f"Context chosen automatically: {plan['ctx']} words (this model can take up to "
                       f"{m.meta.get('ctx_train') or '?'}; lodger aims for at most {CTX_CAP} and lets the context use "
                       f"at most {CTX_SHARE:.0%} of the memory it may take, so the model itself keeps the rest).")
        plan["ram_anon_est"] = anon
        plan["ram_weights"] = resident_weights + lazy_work
        plan["checkpoint_bytes"] = n_ckpt * ckpt(plan["ctx"])
        if gpu and plan["n_cpu_moe"] and not cur_moe_cache:
            # what llama.cpp's expert cache (--moe-cache-mib) could use on the card here; not passed on (yet)
            room = max(0, int(vram_budget - gpu["gpu_bytes"]) // MiB)
            plan["moe_cache_room_mib"] = room if room * MiB >= min_moe_cache(m) else 0

        if anon_bytes > ram_budget_rem:
            plan["refuse"] = (f"Not enough RAM: the model needs {anon_bytes / GiB:.1f} GiB of its own memory "
                              f"(with margin) and only {max(0, ram_budget_rem) / GiB:.1f} GiB can be spared."
                              + less(plan["ctx"], n_ckpt))
            all_cpu_ffn = bool(gpu and gpu.get("n_cpu_ffn", 0) >= L)
            q_fail = ((False, gpu is not None, (plan["ctx"] or 0) >= usable_ctx,
                       not all_cpu_ffn, gpu["ngl_layers"] == L if gpu else False,
                       not (gpu and gpu.get("n_cpu_ffn")), -(gpu["n_cpu_moe"] if gpu else 0),
                       -(gpu.get("n_cpu_ffn", 0) if gpu else 0), gpu["ngl_layers"] if gpu else 0,
                       False, plan["ctx"] or 0, not auto_shed_mmproj, not plan.get("no_repack", False))
                      if not gpu_disabled else (False, False, plan["ctx"] or 0, not plan.get("no_repack", False)))
            return _finish_fields(plan), q_fail, True

        prelim_cache_mib = max(0, min(8192, (ram_budget_rem - anon_bytes - cached) // MiB))
        prelim_ram_cap = max(anon_bytes, min(ram_budget_rem, anon_bytes + cached + prelim_cache_mib * MiB))
        if (gpu is not None and plan["ngl_layers"] == L and plan["n_cpu_moe"] == 0
                and plan.get("n_cpu_ffn", 0) == 0 and not held and not own_extra["load_mode_set"]
                and not lazy_ple and _model_file_bytes(m) > prelim_ram_cap
                and engine.supports_flag(engine.bin_dir(), "--load-mode")):
            held_exact = exact_ram - copied + resident_weights
            held_anon, held_bytes = held_exact + u, padded(held_exact, u)
            if held_bytes <= ram_budget_rem:
                copied, cached = resident_weights, 0
                exact_ram, anon, anon_bytes = held_exact, held_anon, held_bytes
                plan["ram_copied"] = copied
                plan["ram_anon_est"] = anon
                plan.pop("no_repack", None)
                plan["load_mode"] = "none"
                why.append("Loading without mmap (--load-mode none): the model file is larger than the RAM fence, "
                           "so reading straight to the card avoids page-cache reclaim while loading.")

        room_for_weights = ram_budget_rem - anon_bytes
        if cached > room_for_weights:
            plan["slow"] = True
            why.append(f"Weights kept in RAM: {cached / GiB:.1f} GiB, but only {room_for_weights / GiB:.1f} GiB fits "
                       "next to your apps. The rest is read from the SSD again as needed: safe, but slower.")
        else:
            plan["slow"] = False
            why.append(f"Weights kept in RAM: {cached / GiB:.1f} GiB (fits).")
        cache_ram_mib = max(0, min(8192, (ram_budget_rem - anon_bytes - cached) // MiB))
        plan["ram_cap"] = max(anon_bytes, min(ram_budget_rem, anon_bytes + cached + cache_ram_mib * MiB))
        plan["cache_ram_mib"] = cache_ram_mib
        why.append(f"RAM fence for the model: {plan['ram_cap'] / GiB:.1f} GiB, no swap. "
                   f"Processor threads: {plan['threads']} (leaves cores for your apps).")

        if gpu_disabled:
            want_ctx = fair_top_ram if auto else ctxs[0]
            incomplete = plan["ctx"] < want_ctx or bool(plan.get("no_repack"))
            qual = (True, not plan["slow"], plan["ctx"], not plan.get("no_repack", False))
        else:
            want_ctx = fair(vram_budget)[0] if auto else ctxs[0]
            incomplete = (gpu is None or gpu["ngl_layers"] < L or gpu.get("n_cpu_ffn", 0) > 0
                          or gpu["n_cpu_moe"] > 0 or plan["ctx"] < want_ctx or bool(plan.get("no_repack"))
                          or auto_shed_mmproj)
            meets_usable_ctx = (plan["ctx"] or 0) >= usable_ctx
            all_cpu_ffn = bool(gpu and gpu.get("n_cpu_ffn", 0) >= L)
            qual = (True, gpu is not None, meets_usable_ctx, not all_cpu_ffn,
                    gpu["ngl_layers"] == L if gpu else False,
                    not (gpu and gpu.get("n_cpu_ffn")), -(gpu["n_cpu_moe"] if gpu else 0),
                    -(gpu.get("n_cpu_ffn", 0) if gpu else 0), gpu["ngl_layers"] if gpu else 0,
                    not plan["slow"], plan["ctx"] or 0, not auto_shed_mmproj, not plan.get("no_repack", False))
        return _finish_fields(plan), qual, incomplete

    def _attempt_repack(kv_extra=(), use_draft_gpu=True, proj_card_override=None):
        p1, q1, inc1 = _attempt(kv_extra, use_draft_gpu=use_draft_gpu, allow_repack=True,
                                proj_card_override=proj_card_override)
        if ((inc1 or p1["refuse"] is not None)
                and p1.get("ram_copied", 0) > 0
                and own_extra["repack"] and not own_extra["repack_set"] and not held):
            p2, q2, inc2 = _attempt(kv_extra, use_draft_gpu=use_draft_gpu, allow_repack=False,
                                    proj_card_override=proj_card_override)
            if p2["refuse"] is None and (p1["refuse"] is not None or (q2 is not None and (q1 is None or q2 > q1))):
                return p2, q2, inc2
        return p1, q1, inc1

    def _attempt_draft(kv_extra=(), proj_card_override=None):
        p1, q1, inc1 = _attempt_repack(kv_extra, use_draft_gpu=True, proj_card_override=proj_card_override)
        main_spilled = (p1.get("ngl_layers", 0) < L
                        or p1.get("n_cpu_moe", 0) > 0
                        or p1.get("n_cpu_ffn", 0) > 0)
        if (dm is not None and own_extra["draft_ngl"] != 0 and not own_extra["draft_ngl_set"]
                and not gpu_disabled and main_spilled):
            p2, q2, inc2 = _attempt_repack(kv_extra, use_draft_gpu=False, proj_card_override=proj_card_override)
            if p2["refuse"] is None and (q1 is None or q2 > q1):
                return p2, q2, inc2
        return p1, q1, inc1

    def _mmproj_shed_worthwhile(p_card, p_shed):
        if p_shed["refuse"] is not None or not p_shed.get("ngl"):
            return False
        if p_card["refuse"] is not None:
            return True
        if not p_card.get("slow") and p_shed.get("slow"):
            return False
        if not p_card.get("ngl"):
            return True
        c_old = p_card.get("ctx") or 0
        c_new = p_shed.get("ctx") or 0
        card_spills = (p_card.get("ngl_layers", 0) < L
                       or p_card.get("n_cpu_moe", 0) > 0
                       or p_card.get("n_cpu_ffn", 0) > 0)
        shed_full = (p_shed.get("ngl_layers", 0) == L
                     and p_shed.get("n_cpu_moe", 0) == 0
                     and p_shed.get("n_cpu_ffn", 0) == 0)
        if card_spills and shed_full and (c_new >= c_old or c_new >= min(32768, ctxs[0])):
            return True
        if p_card.get("ngl_layers", 0) < L and p_shed.get("ngl_layers", 0) == L and p_shed.get("n_cpu_ffn", 0) == 0:
            return True
        no_worse_offload = (
            p_shed.get("ngl_layers", 0) >= p_card.get("ngl_layers", 0)
            and p_shed.get("n_cpu_moe", 0) <= p_card.get("n_cpu_moe", 0)
            and p_shed.get("n_cpu_ffn", 0) <= p_card.get("n_cpu_ffn", 0)
        )
        return no_worse_offload and (c_new >= 2 * c_old or (c_old < 32768 and c_new >= 32768))

    def _attempt_best(kv_extra=()):
        p1, q1, inc1 = _attempt_draft(kv_extra, proj_card_override=None)
        if proj and proj_card and not own_extra["proj_card_set"] and not gpu_disabled:
            costs = costs_by_kv[tuple(kv_extra)]
            want_ctx = (([c for c in ctxs if with_margin(costs.context(c)) <= CTX_SHARE * vram_budget] or ctxs[-1:])[0]
                        if auto else ctxs[0])
            good_ctx = min(32768, want_ctx)
            full_good = (
                p1["refuse"] is None
                and p1.get("ngl", 0) > 0
                and p1.get("ngl_layers", 0) == L
                and p1.get("n_cpu_moe", 0) == 0
                and p1.get("n_cpu_ffn", 0) == 0
                and (p1.get("ctx") or 0) >= good_ctx
            )
            if not full_good:
                p2, q2, inc2 = _attempt_draft(kv_extra, proj_card_override=False)
                if _mmproj_shed_worthwhile(p1, p2):
                    return p2, q2, inc2
        return p1, q1, inc1

    allow_kv_fallback = own_extra["fa_on"] and not own_extra["kv_set"] and pin_kv is None
    p1, q1, incomplete = _attempt_best(())
    if (incomplete or p1["refuse"] is not None) and allow_kv_fallback:
        f16_costs = costs_by_kv[()]
        want_ctx = (
            ([c for c in ctxs if with_margin(f16_costs.context(c))
              <= CTX_SHARE * (ram_budget if gpu_disabled else vram_budget)] or ctxs[-1:])[0]
            if auto else ctxs[0]
        )
        check_ctx = max(want_ctx, p1.get("ctx") or 0)
        keeps_ckpts = bool(m.window or any(k in ("swa", "recr") for k in (m.kinds or {}).values()))
        n_ck = (own_extra["checkpoints"] + (1 if own_extra["mtp"] and m.window else 0)) if keeps_ckpts else 0
        f16_kv = f16_costs.context(check_ctx)
        f16_eff = f16_kv + n_ck * _ckpt_size(f16_costs, check_ctx)
        if f16_eff >= 128 * MiB:
            kv_q8 = ("--cache-type-k", "q8_0", "--cache-type-v", "q8_0")
            try:
                q8_costs = _get_costs(kv_q8)
                q8_eff = q8_costs.context(check_ctx) + n_ck * _ckpt_size(q8_costs, check_ctx)
                if f16_eff - q8_eff >= 64 * MiB:
                    p2, q2, _ = _attempt_best(kv_q8)
                else:
                    p2, q2 = None, None
            except SystemExit:
                p2, q2 = None, None
            if (p2 is not None and q2 is not None
                    and (p2["refuse"] is None or p1["refuse"] is not None) and (q1 is None or q2 > q1)):
                p2["why"].append("KV cache quantized to q8_0 (flash-attn is on) because f16 didn't fully fit.")
                return p2
    return p1


def place_on_gpu(m, costs, ctxs, budget, why, overhead, moe_cache=0, draft=None, auto=True, allow_ffn=True):
    """Best placement on the card, or None. Order of preference (NOTES.md step 4). overhead: what the card holds
    beyond the model's pieces, context and scratch (its runtime, a vision projector). moe_cache: llama.cpp's
    expert cache, made on the card only when some experts stay in RAM."""
    L = m.n_layer
    d_exact = draft["exact"] if draft else 0
    comp_at = getattr(costs, "compute_at", lambda _c: costs.compute)

    def try_full(sub_ctxs):
        for c in sub_ctxs:
            exact = m.dense() + m.experts() + m.output + m.other + overhead + d_exact
            uncertain = costs.context(c) + comp_at(c) + (draft["uncertain"](c) if draft else 0)
            bytes_ = padded(exact, uncertain)
            if bytes_ <= budget:
                why.append(f"Everything fits on the graphics card with a {c}-word context "
                           f"({bytes_ / GiB:.1f} GiB of {budget / GiB:.1f} GiB usable, margin included).")
                return gpu_plan(m, L, 0, c, exact + uncertain, True, bytes_)
        return None

    def try_moe(sub_ctxs, best_offload=False):
        if not m.is_moe:
            return None
        best = None
        for c in sub_ctxs:
            exact = m.dense() + m.output + m.other + overhead + moe_cache + d_exact
            uncertain = costs.context(c) + comp_at(c) + (draft["uncertain"](c) if draft else 0)
            if padded(exact, uncertain) > budget:
                continue
            k = 0
            while k < L:
                exp = m.layers.get(L - 1 - k, {"experts": 0})["experts"]
                if padded(exact + exp, uncertain) > budget:
                    break
                exact += exp
                k += 1
            cand = (k, c, exact, uncertain, padded(exact, uncertain))
            if not best_offload:
                best = cand
                break
            if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                best = cand
        if best is None:
            return None
        k, c, exact, uncertain, bytes_ = best
        why.append(f"Too big for the card as a whole. On the card: every layer's dense part, the {c}-word context"
                   f" and the experts of {k} of {L} layers ({bytes_ / GiB:.1f} GiB with margin). "
                   f"Experts of the other {L - k} layers stay in RAM and the processor runs them; each word "
                   "only uses a few experts, so this costs less speed than it sounds.")
        if c != ctxs[0]:
            why.append(f"Context shortened from {ctxs[0]} to {c} words to make room.")
        return gpu_plan(m, L, L - k, c, exact + uncertain, True, bytes_)

    def try_ffn(sub_ctxs, best_offload=False, allow_all_cpu=False):
        if not allow_ffn or m.is_moe or m.ffn() <= 0:
            return None
        non_ffn_dense = m.dense() - m.ffn()
        best = None
        for c in sub_ctxs:
            exact = non_ffn_dense + m.output + m.other + overhead + d_exact
            uncertain = costs.context(c) + comp_at(c) + (draft["uncertain"](c) if draft else 0)
            if padded(exact, uncertain) > budget:
                continue
            k = 0
            while k < L:
                f = m.layers.get(L - 1 - k, {}).get("ffn", 0)
                if padded(exact + f, uncertain) > budget:
                    break
                exact += f
                k += 1
            has_gpu_ffn = 0 < k < L and any(m.layers.get(i, {}).get("ffn", 0) > 0 for i in range(L - k, L))
            if (0 <= k < L) if allow_all_cpu else has_gpu_ffn:
                cand = (k, c, exact, uncertain, padded(exact, uncertain))
                if not best_offload:
                    best = cand
                    break
                if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                    best = cand
        if best is None:
            return None
        k, c, exact, uncertain, bytes_ = best
        has_gpu_ffn = any(m.layers.get(i, {}).get("ffn", 0) > 0 for i in range(L - k, L))
        if has_gpu_ffn:
            why.append(f"Too big for the card as a whole. On the card: every layer's attention, the {c}-word "
                       f"context and the FFN weights of {k} of {L} layers ({bytes_ / GiB:.1f} GiB with margin). "
                       f"FFN weights of the other {L - k} layers stay in RAM and the processor runs them.")
        else:
            why.append(f"Too big for the card as a whole. On the card: every layer's attention and the {c}-word "
                       f"context ({bytes_ / GiB:.1f} GiB with margin). All {L - k} layers' FFN weights stay in RAM "
                       "and the processor runs them.")
        if c != ctxs[0]:
            why.append(f"Context shortened from {ctxs[0]} to {c} words to make room.")
        return gpu_plan(m, L, 0, c, exact + uncertain, True, bytes_, n_cpu_ffn=L - k)

    if m.is_moe and ctxs[0] >= 32768:
        hi_ctxs = [c for c in ctxs if c >= 32768]
        lo_ctxs = [c for c in ctxs if c < 32768]
        # 1a. everything on the card at usable contexts (>= 32768), longest first
        g = try_full(hi_ctxs)
        if g is not None:
            return g
        # 2a. dense + context on the card with expert offload at usable contexts:
        #     only trade auto-picked context down toward 32K for more experts when auto=True
        g = try_moe(hi_ctxs, best_offload=auto)
        if g is not None:
            return g
        # 1b. everything on the card at shorter contexts (< 32768), longest first
        g = try_full(lo_ctxs)
        if g is not None:
            return g
        # 2b. expert offload at shorter contexts, longest first
        g = try_moe(lo_ctxs, best_offload=False)
        if g is not None:
            return g
    else:
        # 1. everything on the card, longest context first
        g = try_full(ctxs)
        if g is not None:
            return g
        # 2. expert offload (MoE) or partial FFN offload (dense, >= 1 GPU FFN layer), longest context first
        g = try_moe(ctxs, best_offload=False) or try_ffn(ctxs, best_offload=False, allow_all_cpu=False)
        if g is not None:
            return g
    # 3. fewer whole layers on the card (all experts in RAM). llama.cpp's -ngl N puts the output layer on the
    #    card first, then the last N - 1 layers
    too_few_msg = None
    for c in ctxs:
        share = layer_ctx(m, costs, c)
        exact = overhead + m.other + m.output + (moe_cache if m.is_moe else 0) + d_exact
        uncertain = comp_at(c) + (draft["uncertain"](c) if draft else 0)
        # (pieces outside the layers: counted on the card to be safe)
        if padded(exact, uncertain) > budget:
            continue
        n = 0
        while n < L:
            i = L - 1 - n
            add_exact = m.layers.get(i, {"dense": 0})["dense"]
            add_uncertain = share[i]
            if padded(exact + add_exact, uncertain + add_uncertain) > budget:
                break
            exact += add_exact
            uncertain += add_uncertain
            n += 1
        if n >= max(1, L // 2) or c == ctxs[-1]:
            if n < max(1, L // 4):
                too_few_msg = (f"Only {n} of {L} layers would fit on the graphics card: too little to be worth "
                               "taking memory from your apps.")
                break
            bytes_ = padded(exact, uncertain)
            why.append(f"Only {n} of {L} layers fit on the card, with the output layer (context {c} words, "
                       f"{bytes_ / GiB:.1f} GiB with margin); the rest runs on the processor.")
            return gpu_plan(m, n, L if m.is_moe else 0, c, int(exact + uncertain), True, bytes_)
    # 4. last-resort GPU rescue for dense models: keep all attention + KV on the card with all FFN weights in RAM
    g = try_ffn(ctxs, best_offload=False, allow_all_cpu=True)
    if g is not None:
        return g
    if too_few_msg:
        why.append(too_few_msg)
    else:
        why.append(f"Nothing useful fits on the graphics card ({budget / GiB:.1f} GiB usable after margins).")
    return None


def auto_moe_cache(m, gpu, room=0, vram_budget=0):
    """The expert cache lodger makes for a placement that keeps experts in RAM (0: none): up to 2..4 GiB
    scaled by card VRAM budget (AUTO_MOE_CACHE floor, 4 GiB cap). Trades at most half of the smaller of
    on-card / off-card experts, and never evicts extra GPU layers when only 1-2 layers spilled (using only
    unused leftover room there); never less than llama.cpp takes."""
    n_cpu = gpu["n_cpu_moe"]
    off_card = sum(m.layers.get(i, {"experts": 0})["experts"] for i in range(n_cpu))
    on_card = sum(m.layers.get(i, {"experts": 0})["experts"] for i in range(n_cpu, m.n_layer))
    if off_card <= 0:
        return 0
    cap = min(4 * GiB, max(AUTO_MOE_CACHE, vram_budget // 6)) if vram_budget > 0 else AUTO_MOE_CACHE
    trade = min(on_card, off_card) // 2 if n_cpu >= 3 else 0
    pool = max(trade, min(off_card, max(0, room)))
    size = min(cap, pool) // MiB * MiB
    return size if size and size >= min_moe_cache(m) else 0


def min_moe_cache(m):
    """The smallest --moe-cache-mib llama.cpp takes: room for the experts one word uses in one layer, plus one
    (llama.cpp's llama-moe-cache.cpp)."""
    n, used = m.meta.get("expert_count"), m.meta.get("expert_used")
    one = max((l["experts"] for l in m.layers.values()), default=0)
    if type(n) is not int or n <= 0 or type(used) is not int or used <= 0:
        return 0
    return -(-one // n) * (used + 1)


def gpu_plan(m, n_layers, n_cpu_moe, ctx, need, output_on_gpu, gpu_bytes=None, n_cpu_ffn=0):
    return {
        "ngl": m.ngl_for(n_layers, output_on_gpu),   # -ngl counts the output layer (and logical looped layers)
        "ngl_layers": n_layers,
        "n_cpu_moe": n_cpu_moe,
        "n_cpu_ffn": n_cpu_ffn,
        "ctx": ctx,
        "output_on_gpu": output_on_gpu,
        "gpu_est": need,
        "gpu_bytes": with_margin(need) if gpu_bytes is None else gpu_bytes,
    }
