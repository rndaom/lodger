"""The models lodger serves: every .gguf file in the folders named in ~/.config/lodger/models.toml (see
that file), with names and llama-server settings from it. Without `folders` there (or without the file), the
folder `lodger models get` downloads into: ~/.local/share/lodger/models."""
import fnmatch
import math
import os
import re
import tomllib

from . import config as settings
from .model import header, is_adapter_header

CONFIG = os.environ.get("LODGER_MODELS") or os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "lodger", "models.toml")
SPLIT = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")
SMALLEST_CTX = 256                                   # plan.SMALLEST_CTX
DOWNLOADS = os.path.join(settings.DATA, "models")    # where `lodger models get` puts models (picker.py)

# llama-server's other names (llama.cpp common/arg.cpp) for the options lodger looks at, so a setting is
# known whichever name it is written with; it is passed on under the long name
ALIASES = {
    "c": "ctx-size", "ngl": "n-gpu-layers", "gpu-layers": "n-gpu-layers", "ncmoe": "n-cpu-moe", "cmoe": "cpu-moe",
    "t": "threads", "tb": "threads-batch", "m": "model", "a": "alias", "np": "parallel", "fitt": "fit-target",
    "fitc": "fit-ctx", "fitp": "fit-print", "dev": "device", "sm": "split-mode", "ts": "tensor-split", "mg": "main-gpu",
    "ot": "override-tensor", "mu": "model-url", "hf": "hf-repo", "hfr": "hf-repo", "hff": "hf-file", "hft": "hf-token",
    "dr": "docker-repo", "ui": "webui", "no-ui": "no-webui", "mmdev": "mmproj-device", "mmu": "mmproj-url",
    "md": "model-draft", "spec-draft-model": "model-draft", "hfd": "hf-repo-draft",
    "hfrd": "hf-repo-draft", "spec-draft-hf": "hf-repo-draft", "nkvo": "no-kv-offload", "kvo": "kv-offload",
    "ctk": "cache-type-k", "ctv": "cache-type-v", "fa": "flash-attn", "ub": "ubatch-size", "b": "batch-size",
    "nr": "no-repack", "cram": "cache-ram", "mm": "mmproj", "lm": "load-mode", "lzm": "lazy-mode", "kvu": "kv-unified",
    "no-kvu": "no-kv-unified", "rea": "reasoning",
    "ctkd": "spec-draft-type-k", "cache-type-k-draft": "spec-draft-type-k",
    "ctvd": "spec-draft-type-v", "cache-type-v-draft": "spec-draft-type-v",
    "otd": "override-tensor-draft", "cmoed": "cpu-moe-draft", "ncmoed": "n-cpu-moe-draft", "devd": "device-draft",
    "ngld": "spec-draft-ngl", "gpu-layers-draft": "spec-draft-ngl", "n-gpu-layers-draft": "spec-draft-ngl",
    "td": "threads-draft", "tbd": "threads-batch-draft", "ncffn": "n-cpu-ffn",
    "ctxcp": "ctx-checkpoints", "swa-checkpoints": "ctx-checkpoints", "draft-p-split": "spec-draft-p-split",
    "draft-p-min": "spec-draft-p-min",
}
# set by lodger itself for every run (its plan, its card, its server); a model's settings can't change them
OWNED = {"n-gpu-layers", "n-cpu-moe", "cpu-moe", "host", "port", "api-key", "api-key-file", "threads",
         "threads-batch", "model", "alias", "fit", "fit-target", "fit-ctx", "fit-print", "parallel", "device",
         "split-mode", "tensor-split", "main-gpu", "override-tensor", "rpc", "model-url", "hf-repo", "hf-file",
         "hf-token", "docker-repo", "webui", "no-webui", "models-dir", "models-preset", "mmproj-device", "mmproj-url",
         "cache-ram", "n-cpu-ffn"}
# change memory in ways lodger can't plan yet: a remote draft model, control vectors, or the context moved to RAM
UNPLANNED = {"hf-repo-draft": "a draft model (speculative decoding)",
             "control-vector": "control vectors", "control-vector-scaled": "control vectors",
             "override-kv": "changed model settings (override-kv)", "no-kv-offload": "the context kept in RAM (no-kv-offload)"}
# change memory, and llama.cpp's own estimate (llama-fit-params) sizes them: the planner passes them on
PLANNED = {"cache-type-k", "cache-type-v", "spec-draft-type-k", "spec-draft-type-v",
           "flash-attn", "ubatch-size", "batch-size", "swa-full", "no-host", "repack",
           "no-repack", "op-offload", "no-op-offload", "kv-offload", "load-mode", "lazy-mode"}
# change memory, but llama-fit-params can't size them: plan.own_costs counts them itself
COUNTED = {"mmproj", "mmproj-offload", "no-mmproj-offload", "no-mmap", "mlock", "mmap", "ctx-checkpoints",
           "moe-cache-mib", "moe-cache-cpu-share", "cache-reuse", "image-max-tokens", "spec-type", "spec-draft-n-max",
           "spec-draft-ngl", "model-draft", "lora", "lora-scaled"}
# valid in models.toml and llama-server, but not accepted by llama-cli (`lodger run` strips them)
SERVER_ONLY = {"cache-reuse"}
# speculative decoding types lodger supports (MTP, external draft types, and n-grams)
SPEC_TYPES = {
    "none", "draft", "draft-mtp", "draft-simple", "draft-eagle3", "draft-dflash", "draft-dflash2", "draft-dspark",
    "draft-lilicorr", "ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-mod", "ngram-cache",
}
# settings of those that don't change memory, or only make it smaller (spec-draft-n-max does: it is COUNTED)
SPEC_OK = {"spec-draft-n-min", "spec-draft-p-min", "spec-draft-p-split", "spec-draft-n-ubatch",
           "spec-draft-sampling", "spec-draft-backend-sampling", "no-spec-draft-backend-sampling"}
WHOLE = {"ctx-checkpoints", "moe-cache-mib", "cache-reuse", "image-max-tokens", "spec-draft-n-max"}  # whole number >= 0
MEMORY_SETTINGS = PLANNED | COUNTED
_OPPOSITE_PAIRS = (
    ("repack", "no-repack"),
    ("mmap", "no-mmap"),
    ("warmup", "no-warmup"),
    ("op-offload", "no-op-offload"),
    ("kv-offload", "no-kv-offload"),
    ("kv-unified", "no-kv-unified"),
    ("mmproj-offload", "no-mmproj-offload"),
    ("webui", "no-webui"),
    ("spec-draft-backend-sampling", "no-spec-draft-backend-sampling"),
)
OPPOSITES = {a: b for a, b in _OPPOSITE_PAIRS} | {b: a for a, b in _OPPOSITE_PAIRS}


def name_of(key):
    """The long llama-server name of a setting written as `key` (with or without dashes, or a short name)."""
    k = str(key).lstrip("-")
    return ALIASES.get(k, k)


def _expand_path(p):
    return os.path.abspath(os.path.expanduser(p))


def _expand_lora(v, scaled=False):
    def one(item):
        if not isinstance(item, str):
            return item
        item = item.strip()
        if scaled and ":" in item:
            path, _, scale = item.rpartition(":")
            return f"{_expand_path(path.strip())}:{scale.strip()}"
        return _expand_path(item)

    if isinstance(v, list):
        return [one(x) for x in v]
    if isinstance(v, str):
        if "," in v:
            return ",".join(one(x) for x in v.split(",") if x.strip())
        return one(v)
    return v


def _lora_items(v):
    if isinstance(v, list):
        return v
    if isinstance(v, str):
        return [x.strip() for x in v.split(",") if x.strip()]
    return None


def problem(settings, ctx):
    """Why lodger can't run a model with these settings (plain words), or None."""
    if ctx is not None and (type(ctx) is not int or ctx < SMALLEST_CTX):
        return f"ctx must be a whole number of words, at least {SMALLEST_CTX} (it is {ctx!r})"
    for k, v in settings.items():
        if v is False:
            continue                                 # not passed on at all
        if k == "ctx-size":
            return "its settings set ctx-size; write ctx = N instead, so lodger plans with it"
        if k in OWNED:
            return f"its settings set {k}, which lodger sets itself for every run; remove it from models.toml"
        if isinstance(v, dict):
            return f"its setting {k} is a table; give it a value, like {k} = 1"
        if k == "spec-type" and v is not True:
            raw_items = v if isinstance(v, list) else (v.split(",") if isinstance(v, str) else [v])
            if not raw_items or any(not isinstance(t, str) or not t.strip() for t in raw_items):
                return f"its setting {k} needs a speculative decoding type (it is {v!r})"
            other = [t.strip() for t in raw_items if t.strip() not in SPEC_TYPES]
            if other:
                return (f"its settings ask for an unknown speculative decoding type (spec-type {','.join(other)}), "
                        "which lodger can't plan memory for")
        if k == "spec-draft-ngl" and v is not True:
            ok = ((type(v) is int and v >= 0)
                  or (isinstance(v, str) and (v.strip().lower() in ("all", "auto") or v.strip().isdigit())))
            if not ok:
                return f"its setting {k} must be a whole number (0 or more), \"all\", or \"auto\" (it is {v!r})"
        if k in WHOLE and v is not True and (type(v) is not int or v < 0):
            return f"its setting {k} must be a whole number, 0 or more (it is {v!r})"
        if k == "moe-cache-cpu-share" and v is not True:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not (0.0 <= float(v) <= 1.0):
                return f"its setting {k} must be a number between 0 and 1 (it is {v!r})"
        if (k in UNPLANNED
                or (k.startswith("spec-draft-") and k not in SPEC_OK | COUNTED | PLANNED)
                or (k.endswith("-draft") and k not in COUNTED)):
            return (f"its settings ask for {UNPLANNED.get(k, 'a draft model (speculative decoding)')} ({k}), which "
                    "lodger can't plan memory for yet")
        if v is True and k in ("flash-attn", "cache-type-k", "cache-type-v", "spec-draft-type-k",
                               "spec-draft-type-v", "ubatch-size", "batch-size", "load-mode",
                               "lazy-mode", "mmproj", "model-draft", "lora", "lora-scaled", "spec-type",
                               "spec-draft-ngl", "moe-cache-cpu-share", *WHOLE):
            return f"its setting {k} needs a value, not true"
        if k == "mmproj" and not (isinstance(v, str) and os.path.isfile(v)):
            return f"its vision projector (mmproj) isn't there: {v}"
        if k == "model-draft" and not (isinstance(v, str) and os.path.isfile(v)):
            return f"its draft model (model-draft) isn't there: {v}"
        if k in ("lora", "lora-scaled"):
            items = _lora_items(v)
            if not items or not all(isinstance(x, str) and x for x in items):
                return f"its LoRA adapter ({k}) needs a file path"
            for item in items:
                if k == "lora-scaled":
                    path, sep, scale = item.rpartition(":")
                    if not sep:
                        return f"its scaled LoRA adapter (lora-scaled) needs path:scale ({item})"
                    try:
                        if not math.isfinite(float(scale)):
                            raise ValueError
                    except ValueError:
                        return f"its scaled LoRA adapter (lora-scaled) has a bad scale: {item}"
                    if not os.path.isfile(path):
                        return f"its LoRA adapter (lora-scaled) isn't there: {path}"
                elif not os.path.isfile(item):
                    return f"its LoRA adapter (lora) isn't there: {item}"
    return None


class Entry:
    def __init__(self, name, path, settings, skip=None, own=None):
        self.name, self.path = name, path
        self.settings = {}                           # llama-server options by long name, e.g. {"temp": 0.7}
        items = list(dict(settings).items()) + (list(dict(own).items()) if own else [])
        for k, v in items:
            k = k if k == "ctx" else name_of(k)
            if k in OPPOSITES and v is not False:
                self.settings.pop(OPPOSITES[k], None)
            if k in ("mmproj", "model-draft") and isinstance(v, str):
                v = _expand_path(v)
            elif k in ("lora", "lora-scaled"):
                v = _expand_lora(v, scaled=(k == "lora-scaled"))
            self.settings[k] = v
        self.ctx = self.settings.pop("ctx", None)    # None: decided automatically
        self.skip = skip or problem(self.settings, self.ctx)
        self.reasoning = str(self.settings.get("reasoning", "on")) != "off"

    def args(self, keys=None):
        """llama-server command-line options for these settings (only `keys`, if given)."""
        out = []
        for k, v in self.settings.items():
            if keys is not None and k not in keys:
                continue
            if v is True:
                out.append("--" + k)
            elif v is not False:
                out += ["--" + k, ",".join(map(str, v)) if isinstance(v, list) else str(v)]
        return out

    def planning_args(self):
        """The settings that change memory, for plan.make(extra=...)."""
        return self.args(MEMORY_SETTINGS)


def slug(path):
    name = SPLIT.sub(".gguf", os.path.basename(path))
    return re.sub(r"[^a-z0-9.]+", "-", name[:-5].lower()).strip("-")


def listed(cfg, key):
    """A list setting of models.toml; one string counts as a list of one."""
    v = cfg.get(key, [])
    if isinstance(v, str):
        return [v]
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise ValueError(f"{key} in models.toml must be a list of strings, like {key} = [\"...\"]")
    return v


def _ignored(p, ignore):
    base = os.path.basename(p)
    for g in ignore:
        pat = os.path.expanduser(g)
        if "/" in pat or os.sep in pat:
            if fnmatch.fnmatch(p, pat):
                return True
        elif fnmatch.fnmatch(base, g):
            return True
    return False


def load(paths=None, config=CONFIG):
    """Entries by name, in the config's order, then the files found. `paths`: serve only these files.
    A name used twice (the same file name in two folders, or a file named like a [models.NAME] section)
    stays with the first; the later one is listed as name-2 (-3, ...) and not served, with why."""
    cfg = {}
    if os.path.exists(config):
        with open(config, "rb") as f:
            cfg = tomllib.load(f)
    defaults = cfg.get("defaults", {})
    ignore = listed(cfg, "ignore")
    named, again = {}, []
    for name, sec in cfg.get("models", {}).items():
        if not isinstance(sec, dict) or not isinstance(sec.get("file"), str):
            raise ValueError(f'[models.{name}] in models.toml needs file = "path/to/model.gguf"')
        path = os.path.abspath(os.path.expanduser(sec["file"]))
        own = (name, {k: v for k, v in sec.items() if k not in ("file", "skip")}, sec.get("skip"))
        if path in named:                            # the first section of a file counts; the others are listed, not served
            again.append((path, own, named[path][0]))
            continue
        named[path] = own
    files = [os.path.abspath(os.path.expanduser(p)) for p in paths] if paths else []
    if not paths:
        files = list(named)
        seen_dirs = set()
        seen_files = {os.path.realpath(f): i for i, f in enumerate(files)}
        for folder in listed(cfg, "folders") if "folders" in cfg else [DOWNLOADS]:
            for root, dirs, names in os.walk(os.path.expanduser(folder), followlinks=True):
                real_root = os.path.realpath(root)
                if real_root in seen_dirs:
                    dirs[:] = []
                    continue
                seen_dirs.add(real_root)
                dirs[:] = [d for d in sorted(dirs) if os.path.realpath(os.path.join(root, d)) not in seen_dirs]
                for n in sorted(names):
                    p = os.path.abspath(os.path.join(root, n))
                    rp = os.path.realpath(p)
                    m = SPLIT.search(n)
                    if (not n.endswith(".gguf") or (m and m.group(1) != "00001") or p in files
                            or _ignored(p, ignore)):
                        continue
                    if rp in seen_files:
                        idx = seen_files[rp]
                        prev = files[idx]
                        if prev not in named and os.path.islink(prev) and not os.path.islink(p):
                            files[idx] = p
                        continue
                    h = header(p)
                    if h.get("general.architecture") == "clip" or is_adapter_header(h):
                        continue
                    seen_files[rp] = len(files)
                    files.append(p)
    out, first = {}, {}
    for p in files:
        if not os.path.exists(p):
            continue
        name, own, skip = named.get(p, (slug(p), {}, None))
        h = header(p)
        if h.get("general.architecture") == "clip":
            skip = skip or "it is a vision projector, not a model: give it to its model as mmproj = \"...\" instead"
        elif is_adapter_header(h):
            skip = skip or "it is a LoRA adapter, not a model: give it to its model as lora = \"...\" instead"
        if name in out:
            n = 2
            while f"{name}-{n}" in out:
                n += 1
            skip = skip or f"its name {name} is already used by {first[name]}; give it its own [models.NAME] section"
            name = f"{name}-{n}"
        first.setdefault(name, p)
        out[name] = Entry(name, p, defaults, skip, own=own)
    for p, (name, own, _), used in again:
        if (not paths or p in files) and name not in out:
            out[name] = Entry(name, p, defaults, f"its file is already served as {used}; one [models.NAME] "
                              "section per file", own=own)
    return out, cfg.get("default")


def load_aliases(path=None):
    """Optional [aliases] table from models.toml (pattern or name -> target model name); {} if absent or unreadable."""
    path = CONFIG if path is None else path
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, "rb") as f:
            cfg = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError, ValueError):
        return {}
    raw = cfg.get("aliases")
    if not isinstance(raw, dict):
        return {}
    out = {}
    for k, v in raw.items():
        if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
            out[k.strip()] = v.strip()
    return out


def _is_glob(pat):
    return any(c in pat for c in "*?[")


def _glob_specificity(pat):
    return sum(c not in "*?" for c in re.sub(r"\[[^\]]*\]", "", pat))


def _match_alias_kind(name, aliases):
    if name in aliases and not _is_glob(name):
        return aliases[name], False
    low = name.lower()
    for pat, target in aliases.items():
        if not _is_glob(pat) and pat.lower() == low:
            return target, False
    globs = sorted(((pat, target) for pat, target in aliases.items() if _is_glob(pat)),
                   key=lambda kv: _glob_specificity(kv[0]), reverse=True)
    for pat, target in globs:
        if fnmatch.fnmatchcase(name, pat):
            return target, True
    for pat, target in globs:
        if fnmatch.fnmatchcase(low, pat.lower()):
            return target, True
    return None, False


def _match_alias(name, aliases):
    return _match_alias_kind(name, aliases)[0]


def resolve_alias(name, aliases, models=None):
    """Resolve a requested model name through [aliases] (exact CS -> exact CI -> glob CS -> glob CI).
    Follows chained exact aliases while rejecting cycles; stops as soon as a known model in `models` is
    reached and never re-applies a glob rule (such as `*`) to the target of a previous hop.
    Returns target model name or None."""
    if not isinstance(name, str) or not name or not aliases:
        return None
    cur = name
    seen = {cur}
    resolved = None
    for _ in range(len(aliases) + 2):
        if models is not None and cur in models:
            return resolved
        nxt, is_glob = _match_alias_kind(cur, aliases)
        if nxt is None or nxt == cur:
            return resolved
        if resolved is not None and is_glob:
            return resolved
        if nxt in seen:
            return None
        seen.add(nxt)
        cur = resolved = nxt
    return None
