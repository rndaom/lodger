"""NVIDIA cards with NVIDIA's own driver. That driver has no fdinfo, so lodger asks NVML
(libnvidia-ml.so.1, part of the driver) through ctypes: free memory, memory per process, and how busy the
card is for each process. NVML wakes a sleeping card, so it is only called while the card is awake
(a sleeping card has nobody using it anyway), and an open NVML session holds the card's device files, which
can keep it from going to sleep: where the card may sleep (power/control "auto"), lodger closes the session
a few seconds after its last question, unless lodger's own model is on that card. If NVML can't be opened,
lodger tries again later (5 s, doubling up to 5 min) rather than giving up for good. Without NVML,
/proc/<pid>/fd links to /dev/nvidiaN still say which processes hold the card.

Untested on real NVIDIA hardware so far (tests use a fake NVML)."""
import contextlib
import ctypes
import os
import re
import threading
import time

from .. import host

NVML_SUCCESS = 0
NVML_ERROR_NOT_SUPPORTED = 3
NVML_ERROR_NOT_FOUND = 6
NVML_ERROR_INSUFFICIENT_SIZE = 7
NVML_ERROR_TIMEOUT = 10
NVML_ERROR_GPU_IS_LOST = 15
NVML_TEMPERATURE_GPU = 0
NVML_TEMPERATURE_THRESHOLD_SHUTDOWN = 0
NVML_TEMPERATURE_THRESHOLD_SLOWDOWN = 1
NVML_TEMPERATURE_THRESHOLD_GPU_MAX = 3
NVML_EVENT_TYPE_XID_CRITICAL_ERROR = 0x8
NOT_AVAILABLE = (1 << 64) - 1
PID_TTL = 60.0          # monotonic seconds before pruning a PID absent from /proc (e.g. hidepid)
XID_WINDOW = 300.0      # seconds an Xid / GPU-lost fault remains visible in crash_report()
MAX_SAMPLE_GAP = 250_000  # µs ceiling per sparse NVML utilization sample (~4 Hz) to avoid 1 s blip inflation


def integrated(dev):
    return False


reads_when_awake = True     # memory() is None while the card sleeps, not for good (see gpu/__init__.py)
sees_every_app = True       # NVML lists every user's processes, unlike fdinfo (unchecked on real hardware)


class _Memory(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


class _Process(ctypes.Structure):        # nvmlProcessInfo_t, as the *_v3 calls fill it
    _fields_ = [("pid", ctypes.c_uint), ("usedGpuMemory", ctypes.c_ulonglong),
                ("gpuInstanceId", ctypes.c_uint), ("computeInstanceId", ctypes.c_uint)]


class _Sample(ctypes.Structure):         # nvmlProcessUtilizationSample_t
    _fields_ = [("pid", ctypes.c_uint), ("timeStamp", ctypes.c_ulonglong), ("smUtil", ctypes.c_uint),
                ("memUtil", ctypes.c_uint), ("encUtil", ctypes.c_uint), ("decUtil", ctypes.c_uint)]


class _EventData(ctypes.Structure):      # nvmlEventData_t
    _fields_ = [("device", ctypes.c_void_p), ("eventType", ctypes.c_ulonglong),
                ("eventData", ctypes.c_ulonglong), ("gpuInstanceId", ctypes.c_uint),
                ("computeInstanceId", ctypes.c_uint)]


_hlock = threading.RLock()
_fault_lock = threading.Lock()
_faults = {}            # (host.ROOT, pci) -> monotonic timestamp
_fault_busy_ref = None


def _sync_faults_locked():
    global _fault_busy_ref
    if _busy is not _fault_busy_ref:
        _faults.clear()
        _fault_busy_ref = _busy


def _record_fault(pci):
    with _fault_lock:
        _sync_faults_locked()
        _faults[(host.ROOT, pci)] = time.monotonic()


def _has_fault(pci, now=None):
    with _fault_lock:
        _sync_faults_locked()
        ts = _faults.get((host.ROOT, pci))
        if ts is None:
            return False
        return (time.monotonic() if now is None else now) - ts < XID_WINDOW


class NVML:
    """The few NVML calls lodger needs. Raises OSError when the library or a call fails."""

    def __init__(self, libname="libnvidia-ml.so.1"):
        self.lib = ctypes.CDLL(libname)
        self.handles = {}
        self.events = {}
        self._check(self.lib.nvmlInit_v2(), "nvmlInit_v2")

    def shutdown(self):
        with _hlock:
            events = getattr(self, "events", {})
            for es in events.values():
                if es:
                    with contextlib.suppress(OSError, AttributeError):
                        self.lib.nvmlEventSetFree(es)
            if hasattr(self, "events"):
                self.events.clear()
            self.handles = {}
            self.lib.nvmlShutdown()

    def _check(self, rc, what, pci=None):
        if rc != NVML_SUCCESS:
            if rc == NVML_ERROR_GPU_IS_LOST and pci:
                _record_fault(pci)
            raise OSError(f"NVML {what} failed (error {rc})")

    def _handle(self, pci):
        with _hlock:
            handles = self.__dict__.setdefault("handles", {})
            if pci not in handles:
                h = ctypes.c_void_p()
                self._check(self.lib.nvmlDeviceGetHandleByPciBusId_v2(pci.encode(), ctypes.byref(h)),
                            "GetHandleByPciBusId", pci)
                handles[pci] = h
            return handles[pci]

    def memory(self, pci):
        """(total, free, used) bytes."""
        m = _Memory()
        self._check(self.lib.nvmlDeviceGetMemoryInfo(self._handle(pci), ctypes.byref(m)), "GetMemoryInfo", pci)
        return m.total, m.free, m.used

    def processes(self, pci):
        """{pid: graphics memory bytes} for compute and graphics processes (max across contexts)."""
        out = {}
        h = self._handle(pci)
        found_call = False
        for base in ("nvmlDeviceGetComputeRunningProcesses", "nvmlDeviceGetGraphicsRunningProcesses"):
            fn = f"{base}_v3"
            call = getattr(self.lib, fn, None)
            if call is None:
                fn = f"{base}_v2"
                call = getattr(self.lib, fn, None)
            if call is None:
                continue
            found_call = True
            n = ctypes.c_uint(0)
            rc = call(h, ctypes.byref(n), None)
            if rc == NVML_SUCCESS:
                continue
            if rc != NVML_ERROR_INSUFFICIENT_SIZE:
                self._check(rc, fn, pci)
            cap = max(n.value + 8, 8)
            for _ in range(3):
                cnt = ctypes.c_uint(cap)
                buf = (_Process * cap)()
                rc = call(h, ctypes.byref(cnt), buf)
                if rc == NVML_SUCCESS:
                    per_fn = {}
                    for p in buf[:cnt.value]:
                        used = 0 if p.usedGpuMemory == NOT_AVAILABLE else p.usedGpuMemory
                        per_fn[p.pid] = per_fn.get(p.pid, 0) + used
                    for pid, used in per_fn.items():
                        out[pid] = max(out.get(pid, 0), used)
                    break
                if rc != NVML_ERROR_INSUFFICIENT_SIZE:
                    self._check(rc, fn, pci)
                cap = max(cnt.value + 8, cap * 2)
            else:
                self._check(rc, fn, pci)
        if not found_call:
            raise OSError("NVML GetRunningProcesses not available")
        return out

    def utilization(self, pci, since_us):
        """[(pid, timestamp µs, 3D/compute busy %)] for samples newer than since_us."""
        h = self._handle(pci)
        n = ctypes.c_uint(0)
        rc = self.lib.nvmlDeviceGetProcessUtilization(h, None, ctypes.byref(n), ctypes.c_ulonglong(since_us))
        if rc in (NVML_SUCCESS, NVML_ERROR_NOT_FOUND):
            return []
        if rc != NVML_ERROR_INSUFFICIENT_SIZE:
            self._check(rc, "GetProcessUtilization", pci)
        if not n.value:
            return []
        cap = max(n.value + 16, n.value * 2)
        for _ in range(3):
            cnt = ctypes.c_uint(cap)
            buf = (_Sample * cap)()
            rc = self.lib.nvmlDeviceGetProcessUtilization(h, buf, ctypes.byref(cnt), ctypes.c_ulonglong(since_us))
            if rc == NVML_ERROR_NOT_FOUND:
                return []
            if rc == NVML_SUCCESS:
                return [(s.pid, s.timeStamp, s.smUtil) for s in buf[:cnt.value]]
            if rc != NVML_ERROR_INSUFFICIENT_SIZE:
                self._check(rc, "GetProcessUtilization", pci)
            cap = max(cnt.value + 16, cap * 2)
        self._check(rc, "GetProcessUtilization", pci)

    def heat(self, pci):
        """[(sensor, degrees C now, critical, emergency or None)] from NVML."""
        get_temp = getattr(self.lib, "nvmlDeviceGetTemperature", None)
        get_thresh = getattr(self.lib, "nvmlDeviceGetTemperatureThreshold", None)
        if not get_temp or not get_thresh:
            return []
        h = self._handle(pci)
        now = ctypes.c_uint(0)
        rc = get_temp(h, NVML_TEMPERATURE_GPU, ctypes.byref(now))
        if rc == NVML_ERROR_NOT_SUPPORTED:
            return []
        self._check(rc, "GetTemperature", pci)
        crit = ctypes.c_uint(0)
        rc = get_thresh(h, NVML_TEMPERATURE_THRESHOLD_SLOWDOWN, ctypes.byref(crit))
        if rc not in (NVML_SUCCESS, NVML_ERROR_NOT_SUPPORTED, NVML_ERROR_NOT_FOUND):
            self._check(rc, "GetTemperatureThreshold", pci)
        if rc in (NVML_ERROR_NOT_SUPPORTED, NVML_ERROR_NOT_FOUND) or not crit.value:
            crit.value = 0
            rc = get_thresh(h, NVML_TEMPERATURE_THRESHOLD_GPU_MAX, ctypes.byref(crit))
            if rc not in (NVML_SUCCESS, NVML_ERROR_NOT_SUPPORTED, NVML_ERROR_NOT_FOUND):
                self._check(rc, "GetTemperatureThreshold", pci)
        if rc != NVML_SUCCESS or not crit.value:
            return []
        shut = ctypes.c_uint(0)
        rc_s = get_thresh(h, NVML_TEMPERATURE_THRESHOLD_SHUTDOWN, ctypes.byref(shut))
        if rc_s not in (NVML_SUCCESS, NVML_ERROR_NOT_SUPPORTED, NVML_ERROR_NOT_FOUND):
            self._check(rc_s, "GetTemperatureThreshold", pci)
        emergency = float(shut.value) if rc_s == NVML_SUCCESS and shut.value > crit.value else None
        return [("gpu", float(now.value), float(crit.value), emergency)]

    def xid_error(self, pci):
        """True if NVML queued an Xid critical error since the last check."""
        for fn in ("nvmlEventSetCreate", "nvmlDeviceRegisterEvents", "nvmlEventSetWait_v2", "nvmlEventSetFree"):
            if getattr(self.lib, fn, None) is None:
                return False
        h = self._handle(pci)
        with _hlock:
            events = self.__dict__.setdefault("events", {})
            if pci not in events:
                es = ctypes.c_void_p()
                rc = self.lib.nvmlEventSetCreate(ctypes.byref(es))
                if rc == NVML_ERROR_NOT_SUPPORTED:
                    events[pci] = None
                    return False
                self._check(rc, "EventSetCreate", pci)
                rc = self.lib.nvmlDeviceRegisterEvents(h, ctypes.c_ulonglong(NVML_EVENT_TYPE_XID_CRITICAL_ERROR), es)
                if rc == NVML_ERROR_NOT_SUPPORTED:
                    with contextlib.suppress(OSError, AttributeError):
                        self.lib.nvmlEventSetFree(es)
                    events[pci] = None
                    return False
                if rc != NVML_SUCCESS:
                    with contextlib.suppress(OSError, AttributeError):
                        self.lib.nvmlEventSetFree(es)
                    self._check(rc, "DeviceRegisterEvents", pci)
                events[pci] = es
            es = events[pci]
            if not es:
                return False
            found = False
            ev = _EventData()
            for _ in range(32):
                rc = self.lib.nvmlEventSetWait_v2(es, ctypes.byref(ev), 1)
                if rc == NVML_ERROR_TIMEOUT:
                    break
                if rc != NVML_SUCCESS:
                    self._check(rc, "EventSetWait_v2", pci)
                if ev.eventType & NVML_EVENT_TYPE_XID_CRITICAL_ERROR:
                    found = True
            return found


_nvml = None            # tests put a fake here
_nvml_error = None      # after a failure: (why, when to try again, the wait before that try)
_lock = threading.Lock()
_busy_lock = threading.Lock()
_closer = None
_in_use = 0
_epoch = 0
_session_nvml = None
_session_devs = {}
_busy_ref = None
LINGER = 3.0            # seconds an unused session stays open where the card may sleep
RETRY = (5.0, 300.0)    # first and longest wait before trying to open NVML again


def _sync_state():
    """Reset session tracking when tests replace _nvml or _busy (tests/support.py)."""
    global _busy_ref, _session_nvml, _closer, _in_use, _epoch
    if _busy is not _busy_ref:
        if _closer:
            _closer.cancel()
            _closer = None
        _session_devs.clear()
        _session_nvml = None
        _in_use = 0
        _epoch += 1
        _busy_ref = _busy
    if _nvml is not _session_nvml:
        if _closer:
            _closer.cancel()
            _closer = None
        _session_devs.clear()
        _session_nvml = _nvml
        _epoch += 1


def _open_nvml_locked():
    global _nvml, _nvml_error
    _sync_state()
    if _nvml is None and (_nvml_error is None or time.monotonic() >= _nvml_error[1]):
        try:
            _nvml = NVML()
            _nvml_error = None
            _sync_state()
        except (OSError, AttributeError) as ex:
            wait = min(RETRY[1], _nvml_error[2] * 2) if _nvml_error else RETRY[0]
            _nvml_error = (str(ex) or "libnvidia-ml.so.1 not found", time.monotonic() + wait, wait)
    return _nvml


def nvml():
    """The NVML connection, opened on first use (only ever called while the card is awake). After a failure
    it is tried again once the wait has passed, so a driver that was still loading doesn't stay unknown."""
    with _lock:
        return _open_nvml_locked()


def _borrow(dev):
    global _closer, _in_use, _epoch
    with _lock:
        if _closer:
            _closer.cancel()
            _closer = None
        _epoch += 1
        n = _open_nvml_locked()
        if n is None:
            return None
        _in_use += 1
        _session_devs[dev.pci] = dev
        return n


def _release(dev):
    global _in_use
    with _lock:
        _in_use = max(0, _in_use - 1)
        epoch = _epoch
        n = _nvml
    if n is not None:
        _done(dev, n, epoch)


def _close(expected_nvml=None, expected_epoch=None):
    global _nvml, _closer, _session_nvml
    with _lock:
        if _nvml is None or _in_use > 0:
            return
        if expected_nvml is not None and _nvml is not expected_nvml:
            return
        if expected_epoch is not None and _epoch != expected_epoch:
            return
        _closer = None
        if isinstance(_nvml, NVML):
            with contextlib.suppress(OSError, AttributeError):
                _nvml.shutdown()
            _nvml = None
            _session_nvml = None
            _session_devs.clear()


def may_sleep(dev):
    """The kernel may put this card to sleep (runtime power management on)."""
    return (host.read(f"{dev.sys}/power/control") or "").strip() == "auto"


def _done(dev, expected_nvml=None, expected_epoch=None):
    """After a question: where any used card may sleep and lodger's model isn't on any of them, close soon."""
    global _closer
    with _lock:
        if _nvml is None or (expected_nvml is not None and _nvml is not expected_nvml):
            return
        if _closer:
            _closer.cancel()
            _closer = None
        if _in_use > 0:
            return
        devs = list(_session_devs.values())
        if dev.pci not in _session_devs:
            devs.append(dev)
        if not all(may_sleep(d) for d in devs):
            return
    from .. import fence
    our = fence.our_pids()
    held = any(holders(d, our) for d in devs)
    with _lock:
        if held or _in_use > 0 or _nvml is None:
            return
        if expected_nvml is not None and _nvml is not expected_nvml:
            return
        if expected_epoch is not None and _epoch != expected_epoch:
            return
        if _closer:
            _closer.cancel()
        _closer = threading.Timer(LINGER, _close, args=(_nvml, _epoch))
        _closer.daemon = True
        _closer.start()


def why_unknown(dev):
    if dev.asleep():
        return "the card is asleep (power saving); lodger doesn't wake it just to look"
    n = _borrow(dev)
    if n is None:
        return f"NVML isn't available ({_nvml_error[0] if _nvml_error else 'unknown error'}; lodger tries again later)"
    _release(dev)
    return None


def memory(dev):
    """{total, used, gtt_total, gtt_used} or None (asleep, or no NVML)."""
    if dev.asleep():
        return None
    n = _borrow(dev)
    if n is None:
        return None
    try:
        total, free, used = n.memory(dev.pci)
    except OSError:
        return None
    finally:
        _release(dev)
    return {"total": total, "used": max(0, total - free), "gtt_total": None, "gtt_used": None}


_idle_probe = {}       # pci -> monotonic time when NVML last reported zero processes on an idle may_sleep card


def _idle_may_sleep(dev, check_pids=None):
    """True if `dev` has runtime PM ('auto'), no visible process holds /dev/nvidiaN, and a recent NVML probe
    (within LINGER + 1.5 s) already confirmed zero processes on `dev` — so 1 Hz background polls stop cancelling
    `_closer` and let RTD3 suspend engage, without blinding NVML to first-seen hidepid processes."""
    if not may_sleep(dev) or minor(dev) is None:
        return False
    if check_pids is None:
        check_pids = [int(p) for p in host.listdir("/proc") if p.isdigit()]
    if holders(dev, check_pids):
        with _busy_lock:
            _idle_probe.pop(dev.pci, None)
        return False
    now = time.monotonic()
    with _busy_lock:
        st = _busy.get(dev.pci)
        if st and (st.get("ns") or st.get("alive")):
            _idle_probe.pop(dev.pci, None)
            return False
        probed_at = _idle_probe.get(dev.pci)
        if probed_at is not None and now - probed_at < LINGER + 1.5:
            return True
    return False


_busy = {}              # pci -> {"since_us": last sample seen, "ns": {pid: busy ns so far}}


def _proc_start(pid):
    """Start time field from /proc/<pid>/stat to detect PID reuse, or None if unreadable/gone."""
    s = host.read(f"/proc/{pid}/stat")
    if not s:
        return None
    rp = s.rfind(")")
    if rp < 0:
        return None
    fields = s[rp + 1:].split()
    return fields[19] if len(fields) > 19 else None


def usage(dev, pids):
    """{pid: {vram, gtt, busy_ns, cycles}} for the given processes. NVML gives busy as a share per sample;
    lodger adds those up into a running busy time, like the kernel's fdinfo counters."""
    if dev.asleep():
        with _busy_lock:
            _idle_probe.pop(dev.pci, None)
        return {}
    if _idle_may_sleep(dev, pids):
        return {}
    n = _borrow(dev)
    if n is None:
        return {}
    want = set(pids)
    try:
        try:
            procs = n.processes(dev.pci)
        except OSError:
            return {}
        now_mono = time.monotonic()
        now_us = int(time.time() * 1e6)
        with _busy_lock:
            st = _busy.setdefault(dev.pci, {"since_us": now_us - 1_000_000, "ns": {}, "seen": {}, "start": {}, "alive": {}})
            since_us = st["since_us"]
            if since_us > now_us + 1_000_000:
                since_us = now_us - 1_000_000
                st["since_us"], st["seen"] = since_us, {}
        samples = []
        try:
            samples = sorted(n.utilization(dev.pci, since_us), key=lambda s: s[1])
        except OSError:
            samples = []
        valid_samples = [
            (pid, ts, sm) for pid, ts, sm in samples
            if ts <= now_us + 1_000_000
            and not isinstance(sm, bool) and isinstance(sm, (int, float)) and 0 <= sm <= 100
        ]
        nvml_now = set(procs) | {pid for pid, _, _ in valid_samples}
        proc_starts = {pid: _proc_start(pid) for pid in nvml_now}
        with _busy_lock:
            st = _busy.setdefault(dev.pci, {"since_us": now_us - 1_000_000, "ns": {}, "seen": {}, "start": {}, "alive": {}})
            start = st.setdefault("start", {})
            alive = st.setdefault("alive", {})
            for pid in nvml_now:
                alive[pid] = now_mono
                cur_s = proc_starts[pid]
                if cur_s is not None:
                    if pid in start and start[pid] != cur_s:
                        st["ns"].pop(pid, None)
                        st["seen"].pop(pid, None)
                    start[pid] = cur_s
            for _, ts, _ in samples:
                if ts <= now_us + 1_000_000:
                    st["since_us"] = max(st["since_us"], ts)
            for pid, ts, sm in valid_samples:
                prev = st["seen"].get(pid, ts - 1_000_000 // 6)       # NVML samples about 6 times a second
                gap = min(max(0, ts - prev), MAX_SAMPLE_GAP)
                st["ns"][pid] = st["ns"].get(pid, 0) + int(sm / 100 * gap * 1000)
                st["seen"][pid] = ts
            stale = []
            for pid in set(st["ns"]) | set(st["seen"]) | set(start) | set(alive):
                if pid in nvml_now:
                    continue
                if pid in start:
                    cur_s = _proc_start(pid)
                    if cur_s is None or cur_s != start[pid]:
                        stale.append(pid)
                elif now_mono - alive.get(pid, 0) > PID_TTL:
                    stale.append(pid)
            for pid in stale:
                for d in (st["ns"], st["seen"], start, alive):
                    d.pop(pid, None)
            if not procs and not st["ns"] and not alive and may_sleep(dev):
                _idle_probe[dev.pci] = now_mono
            else:
                _idle_probe.pop(dev.pci, None)
            out = {}
            for pid in want & (set(procs) | set(st["ns"])):
                out[pid] = {"vram": procs.get(pid, 0), "gtt": 0, "busy_ns": st["ns"].get(pid, 0), "cycles": {}}
            return out
    finally:
        _release(dev)


def pids(dev):
    """PIDs known to NVML on this card (includes other users' under /proc hidepid)."""
    if dev.asleep():
        with _busy_lock:
            _idle_probe.pop(dev.pci, None)
        return []
    if _idle_may_sleep(dev):
        return []
    n = _borrow(dev)
    if n is None:
        return []
    try:
        try:
            procs = n.processes(dev.pci)
        except OSError:
            procs = {}
        now_mono = time.monotonic()
        with _busy_lock:
            st = _busy.get(dev.pci, {})
            start = st.get("start", {})
            alive = st.get("alive", {})
            ns_pids = {p for p in st.get("ns", ()) if p in start or now_mono - alive.get(p, 0) <= PID_TTL}
            if not procs and not ns_pids and may_sleep(dev):
                _idle_probe[dev.pci] = now_mono
            else:
                _idle_probe.pop(dev.pci, None)
        return sorted(set(procs) | ns_pids)
    finally:
        _release(dev)


def heat(dev):
    """NVML temperature readings when awake, else []."""
    if dev.asleep():
        return []
    n = _borrow(dev)
    if n is None:
        return []
    try:
        fn = getattr(n, "heat", None)
        if not fn:
            return []
        try:
            return fn(dev.pci)
        except OSError:
            return []
    finally:
        _release(dev)


def crash_report(dev):
    """True if an Xid critical error or GPU-lost fault was seen recently."""
    now = time.monotonic()
    if _has_fault(dev.pci, now):
        return True
    if dev.asleep():
        return False
    n = _borrow(dev)
    if n is None:
        return False
    try:
        fn = getattr(n, "xid_error", None)
        if fn:
            try:
                if fn(dev.pci):
                    _record_fault(dev.pci)
                    return True
            except OSError:
                if _has_fault(dev.pci):
                    return True
        return False
    finally:
        _release(dev)


def minor(dev):
    """N in /dev/nvidiaN for this card (from the driver's /proc file; doesn't wake the card)."""
    for line in (host.read(f"/proc/driver/nvidia/gpus/{dev.pci}/information") or "").splitlines():
        if line.startswith("Device Minor:"):
            return line.split(":", 1)[1].strip()
    return None


def holders(dev, pids):
    """Processes with /dev/nvidiaN open: the cheap check that needs no NVML."""
    n = minor(dev)
    if n is None:
        return []
    target = f"/dev/nvidia{n}"
    out = []
    for pid in pids:
        for fd in host.listdir(f"/proc/{pid}/fd"):
            try:
                if os.readlink(host.path(f"/proc/{pid}/fd/{fd}")) == target:
                    out.append(pid)
                    break
            except OSError:
                pass
    return out


def cuda_index(dev, devices):
    """CUDA's number for this card with CUDA_DEVICE_ORDER=PCI_BUS_ID: its place among NVIDIA cards by PCI address."""
    ours = sorted(d.pci for d in devices if d.driver == "nvidia")
    return ours.index(dev.pci) if dev.pci in ours else None


# CUDA builds and the oldest Linux driver each needs (NVIDIA's CUDA toolkit release notes): CUDA 12.x runs
# on 525.60.13 and newer (minor version compatibility); CUDA 13.x needs 580 and newer, and dropped
# Maxwell, Pascal and Volta cards.
CUDA_DRIVER = {12: (525, 60, 13), 13: (580, 0, 0)}
_VERSION = re.compile(r"(?:Module|x86_64|aarch64|arm64)\s+(\d+)\.(\d+)(?:\.(\d+))?")


def driver_version():
    """NVIDIA's kernel driver version as a tuple, e.g. (550, 54, 14), from /proc/driver/nvidia/version
    ("NVRM version: NVIDIA UNIX x86_64 Kernel Module  550.54.14  ..."; the open module says "... for x86_64"),
    or None."""
    first = (host.read("/proc/driver/nvidia/version") or "").split("\n", 1)[0]
    m = _VERSION.search(first)
    return tuple(int(x or 0) for x in m.groups()) if m else None


def cuda_ok(major, version=None):
    """Can this PC's NVIDIA driver run a CUDA `major` build? None when the driver version is unknown."""
    version = driver_version() if version is None else version
    if not version or major not in CUDA_DRIVER:
        return None
    return version >= CUDA_DRIVER[major]
