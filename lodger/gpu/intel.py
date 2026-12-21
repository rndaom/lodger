"""Intel graphics (i915 and xe). Per-app use comes from fdinfo. Built-in graphics share the PC's RAM.

Free memory on Intel Arc cards (their own memory) isn't used yet, and here is why (checked 2026-11-03):
- sysfs has no "memory used" file for i915 or xe (amdgpu's mem_info_vram_used has no Intel twin; xe even
  dropped its vram size file in favour of the query ioctl), and hwmon gives power and heat, not memory;
- the ioctls (xe: DRM_XE_DEVICE_QUERY_MEM_REGIONS; i915: DRM_I915_QUERY_MEMORY_REGIONS) need /dev/dri opened,
  which can wake a sleeping card, and report the used/unallocated number only with CAP_PERFMON;
- adding up fdinfo (drm-resident-vram0 / local0) sees only this user's apps, so a root compositor or another
  user's game would be missed: a number that is too high, the unsafe direction (CONTRIBUTING rule 6).
A way in: debugfs (vram0_mm, root only), or an ioctl helper run while the card is known to be awake, with
CAP_PERFMON. Until then lodger runs on the processor next to an Arc card and says why."""
import os
import threading
import time

from .. import host
from . import fdinfo


_idle_lock = threading.Lock()
_idle = {}              # (host.ROOT, pci) -> (monotonic_s, idle_ms, last_busy)
MIN_WINDOW = 0.25       # minimum seconds between counter samples to avoid 0/1 quantization spikes


def integrated(dev):
    """Intel's built-in graphics always sits at PCI 00:02.0; Arc cards are elsewhere."""
    return dev.pci.endswith(":00:02.0")


def _page_size():
    try:
        return int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return 4096


def _gtt_total():
    """Upper bound on system RAM Intel built-in graphics can map: TTM pages_limit * page size when set (> 0),
    else the kernel's default 50% of MemTotal."""
    raw = (host.read("/sys/module/ttm/parameters/pages_limit") or "").strip()
    if raw.isdigit():
        pages = int(raw)
        if pages > 0:
            return pages * _page_size()
    mem_total = host.meminfo().get("MemTotal", 0)
    return mem_total // 2 if mem_total > 0 else None


def memory(dev):
    if integrated(dev):
        gtt = _gtt_total()
        return {"total": 0, "used": 0, "gtt_total": gtt, "gtt_used": 0 if gtt is not None else None}
    return None


def why_unknown(dev):
    return None if integrated(dev) else ("lodger can't read free memory on Intel Arc cards yet "
                                         "(see lodger/gpu/intel.py; a contribution is welcome)")


def usage(dev, pids):
    return fdinfo.usage(dev.pci, pids)


def _idle_path(dev):
    for rel in ("tile0/gt0/gtidle/idle_residency_ms", "gt0/gtidle/idle_residency_ms"):
        p = f"{dev.sys}/{rel}"
        if os.path.exists(host.path(p)):
            return p
    for n in sorted(host.listdir(dev.sys)):
        if n.startswith("tile") and n[4:].isdigit():
            p = f"{dev.sys}/{n}/gt0/gtidle/idle_residency_ms"
            if os.path.exists(host.path(p)):
                return p
    # i915 RC6 idle residency fallback when xe gtidle is absent
    candidates = [f"{dev.sys}/gt/gt0/rc6_residency_ms"]
    if getattr(dev, "card", None):
        candidates.append(f"{dev.sys}/drm/{dev.card}/gt/gt0/rc6_residency_ms")
        candidates.append(f"/sys/class/drm/{dev.card}/gt/gt0/rc6_residency_ms")
    for p in candidates:
        if os.path.exists(host.path(p)):
            return p
    return None


def has_busy(dev):
    return _idle_path(dev) is not None


def busy(dev):
    """How busy the card's GT is, 0..1 (xe gtidle/idle_residency_ms or i915 rc6_residency_ms), or None.
    Never wakes a sleeping card."""
    key = (host.ROOT, dev.pci)
    if dev.asleep():
        with _idle_lock:
            _idle.pop(key, None)
        return None
    p = _idle_path(dev)
    if not p:
        return None
    with _idle_lock:
        if dev.asleep():
            _idle.pop(key, None)
            return None
        now = time.monotonic()
        prev = _idle.get(key)
        if prev is not None:
            dt = now - prev[0]
            if 0.0 <= dt < MIN_WINDOW - 1e-6:
                return prev[2] if len(prev) > 2 else None
        s = (host.read(p) or "").strip()
        if not s.isdigit():
            return None
        idle_ms = int(s)
        if prev is None:
            _idle[key] = (now, idle_ms, None)
            return None
        dt_ms = (now - prev[0]) * 1000.0
        d_idle = idle_ms - prev[1]
        if dt_ms <= 0 or d_idle < 0:
            _idle[key] = (now, idle_ms, None)
            return None
        frac = max(0.0, min(1.0, 1.0 - d_idle / dt_ms))
        _idle[key] = (now, idle_ms, frac)
        return frac
