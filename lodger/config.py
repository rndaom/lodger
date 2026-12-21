"""lodger's settings: ~/.config/lodger/config.toml (LODGER_CONFIG points elsewhere). Every key is optional;
see systemd/config.example.toml. The model list is a separate file (models.toml, see catalog.py).

A file that isn't valid TOML, or a setting of the wrong kind (gpu = 3, extras = true), stops lodger with a
plain message saying which; a setting lodger doesn't know (a typo like gpu_on_batery) is ignored with a
warning on stderr. `lodger doctor` lists both."""
import math
import os
import re
import sys
import tomllib

from . import gpu

PATH = os.environ.get("LODGER_CONFIG") or os.path.join(
    os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "lodger", "config.toml")
STATE = os.path.join(os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state"), "lodger")
DATA = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "lodger")

DEFAULTS = {
    "llama_cpp": None,              # llama.cpp folder (its programs in it, in bin/ or in build/bin/); env LODGER_LLAMA_CPP
    "gpu": "auto",                  # "auto", "none", or a PCI address like "0000:03:00.0"
    "desktop_reserve_mib": None,    # graphics memory always left for the desktop, at least; None: by card size
    "desktop_reserve_max_mib": None,  # cap on the learned desktop reserve (MiB); None: 1/4 of the card
    "gpu_on_battery": False,        # start work on a graphics card while the laptop runs on battery
    "wake_gpu": False,              # use a card that is asleep (power saving), waking it
    "runs_dir": None,               # logs, learned numbers, caches; None: ~/.local/state/lodger
    "ollama": False,                # `lodger serve` also answers Ollama's API on 127.0.0.1:11434 (as --ollama)
    "serve": {                      # defaults for `lodger serve` (CLI flags override these)
        "port": 8181,
        "ollama_port": 11434,
        "idle": 0,
        "allow_gpu": False,
        "api_key_file": None,
        "default": None,
        "threads": None,
        "leave_gpu": 0,
        "pause": [],
        "backend": None,
    },
    "extras": {
        "llama_router": False,      # watch a llama-router service and llama-game-guard's marker (the author's PC)
        "pi": False,                # `lodger serve` on port 8181 writes a "lodger" provider into pi's config
    },
}

# what each setting may be (None: may be left unset); extras are all true/false
KINDS = {"llama_cpp": (str, None), "gpu": (str,), "desktop_reserve_mib": (int, None),
         "desktop_reserve_max_mib": (int, None), "gpu_on_battery": (bool,),
         "wake_gpu": (bool,), "runs_dir": (str, None), "ollama": (bool,), "serve": (dict,), "extras": (dict,)}
SERVE_KINDS = {
    "port": (int,),
    "ollama_port": (int,),
    "idle": (int, float),
    "allow_gpu": (bool,),
    "api_key_file": (str, None),
    "default": (str, None),
    "threads": (int, None),
    "leave_gpu": (int,),
    "pause": (list,),
    "backend": (str, None),
}
SERVE_BACKENDS = ("auto", "rocm", "cuda", "vulkan", "cpu")
_NAMES = {str: "text in quotes", int: "a whole number", float: "a number", bool: "true or false", dict: "a [table]", list: "a list"}
GPU = re.compile(r"^(auto|none|([0-9a-f]{4}:)?[0-9a-f]{2}:[0-9a-f]{2}\.[0-7])$")

_cache = None
_warned = set()


def _kind_ok(v, kinds):
    if v is None:
        return None in kinds
    return any(k is not None and isinstance(v, k) and not (k is int and isinstance(v, bool)) for k in kinds)


def _want(kinds):
    ts = [t for t in kinds if t is not None]
    if set(ts) == {int, float}:
        return _NAMES[float]
    return " or ".join(_NAMES[t] for t in ts)


def check(path=None):
    """(settings, errors, warnings) from `path` (default PATH) on top of the defaults. Errors: the file can't
    be read, or a setting has the wrong kind (that setting keeps its default); warnings: unknown settings."""
    cfg = {k: ({sk: (list(sv) if isinstance(sv, list) else sv) for sk, sv in v.items()} if isinstance(v, dict) else v)
           for k, v in DEFAULTS.items()}
    errors, warnings = [], []
    p = path or PATH
    if not os.path.exists(p):
        return cfg, errors, warnings
    try:
        with open(p, "rb") as f:
            got = tomllib.load(f)
    except tomllib.TOMLDecodeError as ex:
        return cfg, [f"{p} isn't valid TOML: {ex}"], warnings
    except OSError as ex:
        return cfg, [f"can't read {p}: {ex.strerror or ex}"], warnings
    for k, v in got.items():
        if k not in KINDS:
            warnings.append(f"{p}: unknown setting {k!r} (ignored; the settings are {', '.join(DEFAULTS)})")
        elif not _kind_ok(v, KINDS[k]):
            errors.append(f"{p}: {k} must be {_want(KINDS[k])}, not {v!r}")
        elif k == "extras":
            for e, ev in v.items():
                if e not in DEFAULTS["extras"]:
                    warnings.append(f"{p}: unknown extra {e!r} (ignored; the extras are {', '.join(DEFAULTS['extras'])})")
                elif not isinstance(ev, bool):
                    errors.append(f"{p}: extras.{e} must be true or false, not {ev!r}")
                else:
                    cfg["extras"][e] = ev
        elif k == "serve":
            for sk, sv in v.items():
                if sk not in SERVE_KINDS:
                    warnings.append(f"{p}: unknown serve setting {sk!r} (ignored; the serve settings are {', '.join(DEFAULTS['serve'])})")
                elif not _kind_ok(sv, SERVE_KINDS[sk]):
                    errors.append(f"{p}: serve.{sk} must be {_want(SERVE_KINDS[sk])}, not {sv!r}")
                elif sk in ("port", "ollama_port") and not (1 <= sv <= 65535):
                    errors.append(f"{p}: serve.{sk} must be between 1 and 65535, not {sv!r}")
                elif sk == "idle" and (not math.isfinite(sv) or sv < 0):
                    errors.append(f"{p}: serve.idle can't be negative or non-finite, not {sv!r}")
                elif sk == "api_key_file" and sv is not None and (not sv.strip() or not os.path.isabs(os.path.expanduser(sv))):
                    errors.append(f"{p}: serve.api_key_file must be a full path (or start with ~/), not {sv!r}")
                elif sk == "default" and sv is not None:
                    if not sv.strip():
                        errors.append(f"{p}: serve.default can't be empty")
                    else:
                        cfg["serve"][sk] = sv.strip()
                elif sk == "threads" and sv is not None and sv < 1:
                    errors.append(f"{p}: serve.threads must be at least 1, not {sv!r}")
                elif sk == "leave_gpu" and sv < 0:
                    errors.append(f"{p}: serve.leave_gpu can't be negative")
                elif sk == "pause":
                    if not all(isinstance(x, str) and x.strip() for x in sv):
                        errors.append(f"{p}: serve.pause must be a list of non-empty service names, not {sv!r}")
                    else:
                        cfg["serve"][sk] = [x.strip() for x in sv]
                elif sk == "backend" and sv is not None:
                    b = sv.strip().lower()
                    if b not in SERVE_BACKENDS:
                        errors.append(f"{p}: serve.backend must be one of {', '.join(SERVE_BACKENDS)}, not {sv!r}")
                    else:
                        cfg["serve"][sk] = None if b == "auto" else b
                else:
                    cfg["serve"][sk] = sv
        elif k == "gpu":
            norm = gpu.normalize(v)
            if not norm or not GPU.match(norm):
                errors.append(f"{p}: gpu must be \"auto\", \"none\" or a PCI address like \"0000:03:00.0\", not {v!r}")
            else:
                cfg[k] = norm
        elif k in ("llama_cpp", "runs_dir") and v is not None and not os.path.isabs(os.path.expanduser(v)):
            errors.append(f"{p}: {k} must be a full path (or start with ~/), not {v!r}: lodger runs from "
                          "different folders (a login service starts in your home folder)")
        elif k in ("desktop_reserve_mib", "desktop_reserve_max_mib") and v is not None and v < 0:
            errors.append(f"{p}: {k} can't be negative")
        else:
            cfg[k] = v
    if (cfg["desktop_reserve_mib"] is not None and cfg["desktop_reserve_max_mib"] is not None
            and cfg["desktop_reserve_mib"] > cfg["desktop_reserve_max_mib"]):
        errors.append(f"{p}: desktop_reserve_mib ({cfg['desktop_reserve_mib']}) can't be greater than "
                      f"desktop_reserve_max_mib ({cfg['desktop_reserve_max_mib']})")
        cfg["desktop_reserve_max_mib"] = None
    return cfg, errors, warnings


def load(path=None):
    """Settings from `path` (default PATH) on top of the defaults. Stops with a plain message if the file is
    broken; warns once about settings lodger doesn't know."""
    cfg, errors, warnings = check(path)
    for w in warnings:
        if w not in _warned:
            _warned.add(w)
            print("lodger: warning: " + w, file=sys.stderr)
    if errors:
        raise SystemExit("lodger: problem in the settings: " + "; ".join(errors))
    return cfg


def get():
    global _cache
    if _cache is None:
        _cache = load()
    return _cache


def use(cfg):
    """Replace the settings (tests); None reads the file again on next use."""
    global _cache
    _cache = cfg


def extra(name):
    return bool(get()["extras"].get(name))


def runs_dir():
    d = get()["runs_dir"]
    return os.path.realpath(os.path.expanduser(d)) if d else STATE
