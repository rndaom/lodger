"""Graphics cards, for any vendor. Everything here reads /sys and /proc only and never opens /dev/dri or
/dev/nvidia*, so looking never wakes a sleeping card (NVIDIA's NVML is only called while the card is awake).

Adding a kind of card: write lodger/gpu/<vendor>.py with
  integrated(dev)     True for a processor's built-in graphics (shares the PC's RAM)
  memory(dev)         {total, used, gtt_total, gtt_used} in bytes, or None (unknown, or asleep: never wake it)
  why_unknown(dev)    plain words for why memory() is None
  reads_when_awake    (optional) True if memory() is None only while the card sleeps (NVML): such a card
                      still counts for `gpu = "auto"`, ranked by the size seen while it was awake
  usage(dev, pids)    {pid: {vram, gtt, busy_ns, cycles}} (for drivers with DRM fdinfo: fdinfo.usage, plus
                      a row in fdinfo.DRIVERS)
  busy(dev)           (optional) how busy the whole card's 3D/compute engine is, 0..1, or None; never wakes
                      the card (only called while it's awake). With fdinfo, lodger sees only its own user's
                      apps: this and the card's memory use are how it notices other users' (neighbors.py)
  has_busy(dev)       (optional) whether busy() can be read on this card, without reading it
  sees_every_app      (optional) True if usage() covers every user's apps (NVML), so no such fallback is needed
add its kernel driver to BACKENDS, and tell lodger/engine.py how llama.cpp finds the card."""
import os
import re

from .. import host
from . import amd, generic, intel, nvidia

BACKENDS = {"amdgpu": amd, "nvidia": nvidia, "i915": intel, "xe": intel}
VENDORS = {0x1002: "AMD", 0x10de: "NVIDIA", 0x8086: "Intel"}
PCI_IDS = ("/usr/share/hwdata/pci.ids", "/usr/share/misc/pci.ids")


def _hex(s):
    try:
        return int((s or "0").strip(), 16)
    except ValueError:
        return 0


HOT_OVER = 3        # degrees C past critical (where the card gives no emergency line): a running model steps aside
COOL_UNDER = 10     # degrees C below critical before a model starts on the card
CARVEOUT_MIN = 1 << 30  # built-in graphics carve-outs >= 1 GiB count as dedicated UMA VRAM alongside GTT

class Device:
    """One graphics card (or built-in graphics), named by its PCI address."""

    def __init__(self, pci):
        self.pci = pci
        self.sys = f"/sys/bus/pci/devices/{pci}"
        self.vendor_id = _hex(host.read(f"{self.sys}/vendor"))
        self.device_id = _hex(host.read(f"{self.sys}/device"))
        self.vendor = VENDORS.get(self.vendor_id, f"vendor {self.vendor_id:04x}")
        self.driver = host.realname(f"{self.sys}/driver")
        self.backend = BACKENDS.get(self.driver, generic)
        cards = sorted((n for n in host.listdir(f"{self.sys}/drm") if re.fullmatch(r"card\d+", n)),
                       key=lambda n: int(n[4:]))
        self.card = cards[0] if cards else None
        self.boot_vga = host.read_int(f"{self.sys}/boot_vga") == 1
        self.integrated = self.backend.integrated(self)

    def __repr__(self):
        return f"<{self.vendor} {self.pci} {self.driver}{' integrated' if self.integrated else ''}>"

    @property
    def known(self):
        """lodger has a backend for this card's driver."""
        return self.backend is not generic

    def power(self):
        """The kernel's runtime power state: active, suspended, ... ('unsupported' when it never sleeps)."""
        return (host.read(f"{self.sys}/power/runtime_status") or "unsupported").strip()

    def asleep(self):
        return self.power() in ("suspended", "suspending")

    def memory(self):
        return self.backend.memory(self)

    def why_unknown(self):
        return self.backend.why_unknown(self)

    def usage(self, pids):
        return self.backend.usage(self, pids)

    def extra_pids(self):
        """Additional PIDs using this card beyond /proc/<pid> (e.g. NVML under hidepid), when awake."""
        fn = getattr(self.backend, "pids", None)
        return fn(self) if fn and not self.asleep() else []

    @property
    def sees_every_app(self):
        """usage() covers every user's apps (NVML). fdinfo, which the kernel shows only for the user's own
        processes, doesn't."""
        return getattr(self.backend, "sees_every_app", False)

    def has_busy(self):
        fn = getattr(self.backend, "has_busy", None)
        return bool(fn and fn(self))

    def busy(self):
        """How busy the whole card is right now (3D/compute, 0..1), or None (the driver doesn't say, or it sleeps)."""
        fn = getattr(self.backend, "busy", None)
        return fn(self) if fn and not self.asleep() else None

    def whole(self):
        """The whole card's numbers, for apps lodger can't look into: {busy (0..1), used (bytes on the card)},
        None where unknown (used: also on built-in graphics, whose own memory is a sliver of RAM); or None
        where usage() lists every app anyway."""
        if self.sees_every_app:
            return None
        m = None if self.integrated else self.memory()
        return {"busy": self.busy(), "used": m["used"] if m else None}

    def carveout(self, mem=None):
        """For built-in graphics with a BIOS-reserved UMA carve-out: {total, used, free} in bytes, or None if
        memory() is unknown; non-integrated cards return all zeros."""
        m = self.memory() if mem is None else mem
        if m is None:
            return None
        if not self.integrated or not m.get("total"):
            return {"total": 0, "used": 0, "free": 0}
        return {"total": m["total"], "used": m["used"], "free": max(0, m["total"] - m["used"])}

    def free(self, mem=None, meminfo=None):
        """Graphics memory free right now in bytes, or None if unknown. Built-in graphics share RAM: what
        it can still get is the smaller of RAM available and its GTT limit (the most RAM the driver lets the
        card map) minus what it has mapped, plus any substantial (>= CARVEOUT_MIN) BIOS UMA carve-out."""
        m = self.memory() if mem is None else mem
        if m is None:
            return None
        if self.integrated:
            avail = (meminfo or host.meminfo()).get("MemAvailable", 0)
            gtt = min(avail, max(0, m["gtt_total"] - m["gtt_used"])) if m.get("gtt_total") else avail
            carve = max(0, m["total"] - m["used"]) if m.get("total", 0) >= CARVEOUT_MIN else 0
            return gtt + carve
        return max(0, m["total"] - m["used"])

    def total(self, mem=None, meminfo=None):
        """The card's memory size (built-in graphics: its GTT limit or all RAM, plus any carve-out >= CARVEOUT_MIN),
        or None if unknown."""
        m = self.memory() if mem is None else mem
        if m is None:
            return None
        if self.integrated:
            gtt = m.get("gtt_total") or (meminfo or host.meminfo()).get("MemTotal", 0)
            carve = m["total"] if m.get("total", 0) >= CARVEOUT_MIN else 0
            return gtt + carve
        return m["total"]

    def crash_report(self):
        """True while the kernel keeps a crash report (devcoredump) or backend fault from this card's driver."""
        base = "/sys/class/devcoredump"
        if any(host.realname(f"{base}/{n}/failing_device") == self.pci
               for n in host.listdir(base) if n.startswith("devcd")):
            return True
        fn = getattr(self.backend, "crash_report", None)
        return bool(fn and fn(self))

    def heat(self):
        """[(sensor, degrees C now, critical, emergency or None)] from the card's hwmon (or backend), for
        sensors with a critical line; [] without them, and while the card sleeps (reading may wake it)."""
        if self.asleep():
            return []
        out = []
        for h in sorted(host.listdir(f"{self.sys}/hwmon")):
            d = f"{self.sys}/hwmon/{h}"
            for n in sorted(host.listdir(d)):
                m = re.fullmatch(r"(temp\d+)_input", n)
                if not m:
                    continue
                t = m.group(1)
                now, crit = host.read_int(f"{d}/{n}", None), host.read_int(f"{d}/{t}_crit", None)
                if now is not None and crit:
                    emergency = host.read_int(f"{d}/{t}_emergency", None)
                    out.append(((host.read(f"{d}/{t}_label") or t).strip(), now / 1000, crit / 1000,
                                emergency / 1000 if emergency and emergency > crit else None))
        if not out:
            fn = getattr(self.backend, "heat", None)
            if fn:
                return fn(self)
        return out

    def too_hot(self, starting=False):
        """Plain words for the sensors too hot, or None. A card's critical temperature is where it slows itself
        down to stay there (amdgpu; an RX 7800 XT's junction sits at 110 °C under long full load), so reaching it
        isn't trouble: a running model steps aside only once the card is past it, halfway to its emergency line
        (where it shuts down), or HOT_OVER degrees past it where there's no such line. A model starts only once
        the card is COOL_UNDER degrees below critical, so a card at its limit doesn't stop and start one in turns."""
        hot = []
        for name, t, crit, emergency in self.heat():
            line = crit - COOL_UNDER if starting else (crit + emergency) / 2 if emergency else crit + HOT_OVER
            if (t > line) if starting else (t >= line):
                hot.append(f"{name} {t:.0f} °C (critical {crit:.0f} °C)")
        return ", ".join(hot) or None

    def outputs(self):
        """Connected screens, e.g. ['DP-1', 'HDMI-A-1']."""
        if not self.card:
            return []
        base = f"{self.sys}/drm/{self.card}"
        return sorted(n[len(self.card) + 1:] for n in host.listdir(base)
                      if n.startswith(self.card + "-") and (host.read(f"{base}/{n}/status") or "").strip() == "connected")

    def name(self):
        """Marketing name from the PCI ID list, if the system has one (reading a file; touches no card)."""
        vid, did = f"{self.vendor_id:04x}", f"{self.device_id:04x}"
        for path in PCI_IDS:
            try:
                with open(path, errors="replace") as f:
                    in_vendor = False
                    for line in f:
                        if line.startswith("#") or not line.strip():
                            continue
                        if not line.startswith("\t"):
                            in_vendor = line.startswith(vid + "  ")
                        elif in_vendor and line.startswith(f"\t{did}  "):
                            return line.strip()[len(did):].strip()
            except OSError:
                continue
        return None


_PCI_BDF = re.compile(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]")


def _vfio_driver(drv):
    return bool(drv and (drv in ("vfio-pci", "pci-stub") or drv.startswith("vfio-")))


def _vfio(pci):
    """True when the card (or an ancestor PCIe bridge) is bound to vfio-pci / pci-stub for VM passthrough."""
    if _vfio_driver(host.realname(f"/sys/bus/pci/devices/{pci}/driver")):
        return True
    sys_pci = host.path(f"/sys/bus/pci/devices/{pci}")
    if os.path.islink(sys_pci):
        cur = os.path.dirname(os.path.realpath(sys_pci))
        while cur and _PCI_BDF.fullmatch(os.path.basename(cur)):
            drv = None
            try:
                drv_link = os.path.join(cur, "driver")
                if os.path.lexists(drv_link):
                    drv = os.path.basename(os.path.realpath(drv_link))
            except OSError:
                drv = None
            if _vfio_driver(drv):
                return True
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    return False


def devices():
    """Every host display controller on the PCI bus (PCI class 03xxxx, excluding VFIO passthrough), in address order."""
    out = []
    for pci in sorted(host.listdir("/sys/bus/pci/devices")):
        if (host.read(f"/sys/bus/pci/devices/{pci}/class") or "").strip().startswith("0x03") and not _vfio(pci):
            out.append(Device(pci))
    return out


def normalize(pci):
    """'03:00.0' -> '0000:03:00.0' (leaves '', 'auto', 'none' unchanged)."""
    pci = (pci or "").strip().lower()
    if pci in ("", "auto", "none"):
        return pci
    return pci if pci.count(":") == 2 else "0000:" + pci


_seen = {}              # pci -> the card's memory size when it was last readable (a sleeping NVIDIA card)


def _rank_total(d):
    """The card's memory size for ranking, vendor-neutral (built-in graphics: what it may borrow), or None
    if lodger can't read its memory (such a card can't be planned for, so it never wins)."""
    m = d.memory()
    if m is not None:
        t = d.total(m)
        _seen[d.pci] = t
        return t
    if d.asleep() and getattr(d.backend, "reads_when_awake", False):
        return _seen.get(d.pci, 0)
    return None


def choose(want="auto", devs=None, wake_gpu=None):
    """The card lodger uses: want = 'auto', 'none' or a PCI address. Auto takes only cards lodger has a
    backend for and can read the memory of (a sleeping NVIDIA card counts: it is read once awake). When
    `wake_gpu` is False (default), awake usable cards are preferred over sleeping ones so hybrid laptops use
    an awake iGPU rather than picking a sleeping dGPU and falling back to CPU-only; within the same wake
    tier it prefers a card with its own memory over built-in graphics, then the most memory, then the one the
    PC started on. None: processor only."""
    devs = devices() if devs is None else devs
    want = (want or "auto").strip().lower()
    if want == "none":
        return None
    if want != "auto":
        return next((d for d in devs if d.pci == normalize(want)), None)
    if wake_gpu is None:
        from .. import config
        try:
            wake_gpu = bool(config.get().get("wake_gpu", False))
        except SystemExit:
            wake_gpu = False
    cands = [(d, t) for d in devs if d.known for t in [_rank_total(d)] if t is not None]
    if not cands:
        return None
    have_backends = None
    try:
        from .. import engine
        have_backends = engine.backends() or None
        prefer = engine.PREFER
    except Exception:
        have_backends = None
        prefer = {}

    def _drivable(dev):
        if not have_backends:
            return True
        return any(b in have_backends for b in prefer.get(dev.vendor, ()))

    return max(
        cands,
        key=lambda c: (
            _drivable(c[0]),
            True if wake_gpu else not c[0].asleep(),
            not c[0].integrated,
            c[1],
            c[0].boot_vga,
        ),
    )[0]


def why_none(want="auto", devs=None):
    """Plain words for why choose() found no card."""
    devs = devices() if devs is None else devs
    want = (want or "auto").strip().lower()
    if want == "none":
        return "the settings say not to use a graphics card (gpu = \"none\")"
    if want != "auto":
        return f"no graphics card at {normalize(want)} (the settings' gpu = \"{want}\")"
    if not devs:
        return "no graphics card found"
    return "no graphics card lodger can use (" + ", ".join(
        f"{d.pci}: " + (d.why_unknown() or "?" if d.known else f"driver {d.driver or 'none'}") for d in devs) + ")"


def power_source():
    """('ac' | 'battery', detail). Batteries of a mouse or headset (scope=Device) don't count. A PC without
    a battery is on mains power. A discharging battery beats an online mains supply (a weak USB-C charger)."""
    base = "/sys/class/power_supply"
    batteries, mains = [], []
    for n in sorted(host.listdir(base)):
        kind = (host.read(f"{base}/{n}/type") or "").strip()
        if (host.read(f"{base}/{n}/scope") or "").strip().lower() == "device":
            continue
        if kind == "Battery":
            batteries.append((n, (host.read(f"{base}/{n}/status") or "").strip()))
        elif host.read_int(f"{base}/{n}/online") == 1:
            mains.append(n)
    if not batteries:
        return "ac", "no battery"
    if any(s.lower() == "discharging" for _, s in batteries):
        bat_detail = ", ".join(f"{n} {s.lower()}" for n, s in batteries)
        if mains:
            return "battery", f"on battery ({bat_detail}; {', '.join(mains)} online)"
        return "battery", f"on battery ({bat_detail})"
    if mains:
        return "ac", "plugged in (" + ", ".join(mains) + ")"
    return "ac", "battery " + ", ".join(s.lower() or "?" for _, s in batteries)


def blocked_on_battery(card, gpu_on_battery=False, power=None, include_integrated=False):
    """Plain reason if `card` should stay off GPU on battery, else None."""
    if card is None or gpu_on_battery:
        return None
    if card.integrated and not include_integrated:
        return None
    src, detail = power if power is not None else power_source()
    return detail if src == "battery" else None
