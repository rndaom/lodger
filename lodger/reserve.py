"""How much graphics memory lodger always leaves free for your desktop (the compositor, browsers, the
apps you have open), beyond what they use right now.

It is the larger of
- a floor: desktop_reserve_mib in config.toml, else 1/8 of the card, between 1 and 2 GiB, and
- what the desktop showed it needs: while `lodger serve` runs and no app is busy on the card, it notes how
  much memory everything but lodger's model uses, minute by minute (kept 7 days, per card). The reserve is
  how far that use rises within 10 minutes, at worst 1 time in 20, plus 256 MiB. It counts once there is at
  least an hour of notes, and at most a quarter of the card (MAX_SHARE).
Apps that really need the card (a game loading) aren't covered by this: lodger steps aside for those. But an
app that holds a lot while idle (a game in its menu, a test's memory grabber) looks like the desktop in the
notes: the quarter-of-the-card limit keeps such notes from taking the card away for a week."""
import contextlib
import json
import math
import os
import threading
import time

from . import config

MiB, GiB = 1 << 20, 1 << 30
WINDOW = 10            # minutes a rise is measured over
KEEP = 7 * 24 * 60     # minutes of notes kept
MIN_NOTES = 60         # minutes of notes before the measured part counts
HEADROOM = 256 * MiB
SHARE = 0.95           # rises at or below this share of all windows are covered
MAX_SHARE = 0.25       # the measured part never asks for more than this share of the card

_notes = {}            # pci -> {minute: [lowest, highest, intra_rise]} (legacy files may store [lowest, highest])
_mtimes = {}           # pci -> st_mtime_ns or None
_lock = threading.RLock()


def floor(total):
    """desktop_reserve_mib from config.toml can raise the reserve above the one for the card's size, never
    lower it: a smaller number (or 0, or a negative one) leaves the reserve for the card's size."""
    step = 256 * MiB                                   # a "16 GB" card has 15.98 GiB: round up
    t = int(total) if isinstance(total, (int, float)) and not isinstance(total, bool) and math.isfinite(total) and total > 0 else 0
    auto = min(2 * GiB, max(GiB, -(-t // 8 // step) * step))
    cfg = config.get().get("desktop_reserve_mib")
    if cfg is None:
        return auto
    if isinstance(cfg, bool) or not isinstance(cfg, (int, float)):
        raise ValueError(f"desktop_reserve_mib in config.toml must be a number of MiB, like 2048 (it is {cfg!r})")
    return max(auto, int(cfg * MiB))


def _path(pci):
    return os.path.join(config.runs_dir(), f"desktop-{pci}.json")


def _valid(v):
    # json reads Infinity and NaN too: an endless reserve would keep the model off the card for good
    return (isinstance(v, list) and len(v) in (2, 3)
            and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                    and math.isfinite(x) and x >= 0 for x in v))


def _load(pci):
    """The notes for a card; a damaged or strange file counts as no notes (the floor still holds)."""
    with _lock:
        path = _path(pci)
        try:
            mtime = os.stat(path).st_mtime_ns
        except OSError:
            mtime = None
        if pci in _notes and _mtimes.get(pci) == mtime:
            return _notes[pci]
        try:
            with open(path) as f:
                d = json.load(f)
            notes = {int(k): v for k, v in d.items()}
            if not all(_valid(v) for v in notes.values()):
                raise ValueError("not [lowest, highest[, intra_rise]] records")
            _notes[pci] = notes
        except (OSError, ValueError, AttributeError, TypeError):
            _notes[pci] = {}
        _mtimes[pci] = mtime
        return _notes[pci]


def note(pci, used, now=None):
    """Remember that everything but lodger's model uses `used` bytes on the card now. Saved once a minute."""
    if not pci or isinstance(used, bool) or not isinstance(used, (int, float)) or not math.isfinite(used) or used < 0:
        return
    minute = int((time.time() if now is None else now) // 60)
    with _lock:
        notes = _load(pci)
        new_minute = minute not in notes
        entry = notes.get(minute)
        if entry is None:
            notes[minute] = [used, used, 0]
        else:
            lo, hi = entry[0], entry[1]
            intra = entry[2] if len(entry) >= 3 else max(0, hi - lo)
            new_lo = min(lo, used)
            new_hi = max(hi, used)
            new_intra = max(intra, used - new_lo)
            notes[minute] = [new_lo, new_hi, new_intra]
        if new_minute:
            for m in [m for m in notes if m < minute - KEEP]:
                del notes[m]
            path = _path(pci)
            tmp = f"{path}.{os.getpid()}-{threading.get_ident()}.tmp"
            payload = dict(notes)
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(tmp, "w") as f:
                    json.dump(payload, f)
                os.replace(tmp, path)
                with contextlib.suppress(OSError):
                    _mtimes[pci] = os.stat(path).st_mtime_ns
            except BaseException as exc:
                with contextlib.suppress(OSError):
                    os.remove(tmp)
                if not isinstance(exc, OSError):
                    raise


def _disjoint_rise(notes, mins, start_offset=0):
    """SHARE-percentile rise across disjoint WINDOW-minute buckets starting at mins[0] + start_offset."""
    rises = []
    n = len(mins)
    i = 0
    if start_offset:
        cutoff = mins[0] + start_offset
        while i < n and mins[i] < cutoff:
            i += 1
    while i < n:
        end = mins[i] + WINDOW
        low = None
        best = 0
        while i < n and mins[i] < end:
            entry = notes[mins[i]]
            lo, hi = entry[0], entry[1]
            intra = entry[2] if len(entry) >= 3 else max(0, hi - lo)
            best = max(best, intra)
            if low is not None:
                best = max(best, hi - low)
            low = lo if low is None else min(low, lo)
            i += 1
        rises.append(best)
    if not rises:
        return 0
    rises.sort()
    return rises[int(SHARE * (len(rises) - 1))]


def rise(notes):
    """How far use rose within disjoint WINDOW-minute windows (using chronological intra-minute and
    inter-minute directional rises so drops never count as rises), at worst for SHARE of the windows;
    None without enough notes."""
    with _lock:
        if len(notes) < MIN_NOTES:
            return None
        mins = sorted(notes)
        return _disjoint_rise(notes, mins, 0)


def cap(total, f):
    """Maximum bytes the learned reserve may take: desktop_reserve_max_mib when set (never below `f`), else
    MAX_SHARE of `total`."""
    cfg = config.get().get("desktop_reserve_max_mib")
    if cfg is not None:
        if isinstance(cfg, bool) or not isinstance(cfg, (int, float)):
            raise ValueError(f"desktop_reserve_max_mib in config.toml must be a number of MiB, like 3072 (it is {cfg!r})")
        return max(f, int(cfg * MiB))
    valid_total = isinstance(total, (int, float)) and not isinstance(total, bool) and math.isfinite(total) and total > 0
    return max(f, int(total * MAX_SHARE)) if valid_total else f


def reserve(pci, total):
    """(bytes to keep free, plain words about where the number came from)."""
    f = floor(total)
    with _lock:
        r = rise(_load(pci)) if pci else None
    if r is None or r + HEADROOM <= f:
        return f, None
    keep = int(r + HEADROOM)
    limit = cap(total, f)
    if limit is not None and keep > limit:
        if limit <= f:
            return f, None
        capped_by_cfg = config.get().get("desktop_reserve_max_mib") is not None
        detail = "" if capped_by_cfg else ", a quarter of the card,"
        return limit, (f"your desktop's graphics memory use rose by up to {r / GiB:.1f} GiB within {WINDOW} minutes "
                       f"lately (likely an app holding memory while idle), so lodger keeps {limit / GiB:.1f} GiB"
                       f"{detail} instead of its usual {f / GiB:.1f} GiB")
    return keep, (f"your desktop's graphics memory use rose by up to {r / GiB:.1f} GiB within "
                  f"{WINDOW} minutes lately, so lodger keeps more than its usual {f / GiB:.1f} GiB")


def report(pci, total):
    """For lodger doctor: {floor, measured (bytes the notes ask for, or None), keep, notes (minutes noted), capped,
    warning (plain words when the notes ask for far more than the floor, else None)}."""
    f = floor(total)
    with _lock:
        notes = _load(pci) if pci else {}
        r = rise(notes)
        n_notes = len(notes)
        keep, _ = reserve(pci, total)
    measured = None if r is None else int(r + HEADROOM)
    warning = None
    explicit_cap = config.get().get("desktop_reserve_max_mib") is not None
    if measured is not None and measured > 2 * f and (not explicit_cap or keep > 2 * f):
        warning = (f"lodger learned that your desktop needs {measured / GiB:.1f} GiB of graphics memory, far above the "
                   f"usual {f / GiB:.1f} GiB: an app holding memory while idle (a game in its menu), or lodger's own "
                   f"model, may have been noted as desktop use. The notes are in {_path(pci)}; removing that file "
                   "starts them over")
    return {"floor": f, "measured": measured, "keep": keep, "notes": n_notes,
            "capped": measured is not None and keep < measured, "warning": warning}


def kill_line(keep):
    """Stop the model at once below this much free graphics memory: 3/4 of the reserve (1.5 GiB for 2 GiB),
    so a plan that leaves the reserve free never trips it. LODGER_KILL_VRAM_FREE_MIB can only raise it."""
    return max(int(os.environ.get("LODGER_KILL_VRAM_FREE_MIB", 0)) * MiB, keep * 3 // 4)
