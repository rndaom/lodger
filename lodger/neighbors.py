"""Does another app need the graphics card right now? Works for any app (a game, a browser drawing 3D,
another AI tool), with no list of names: it watches what each app does on the card.

An app "needs the card" when, on the card the model uses, it either
- keeps the card's 3D or compute engine busy BUSY_FRAC of the time for BUSY_SECONDS in a row, or
- takes enough graphics memory within GROWTH_SECONDS (something is loading: 1/16 of the card, between
  GROWTH and GROWTH_MAX, dropping back to GROWTH whenever free memory is near the desktop reserve or
  unknown; on built-in graphics, which keep apps' memory in shared RAM, that counts too).
Lodger's models never count: its own, and any other lodger's (a lodger-* unit or cgroup, or a 'none' fence's
program, told by its LODGER_FENCE_NAME). Times are monotonic: the wall clock can jump.

Apps lodger can't look into: the kernel shows /proc/<pid>/fdinfo only to the app's own user, so another
user's game, a compositor or Xorg running as root, or a system container using the card show no per-app
numbers. Nor does compute work that bypasses the kernel's per-app counters (ROCm's queues: another AI tool,
Blender, Resolve), though its memory shows. Where the driver gives the whole card's numbers (amdgpu:
gpu_busy_percent, memory used), lodger compares them with the sum of every app it can see, its own model
included: what is left over is those apps, judged by the same rules. Busy is compared only while lodger's
own model leaves the card mostly idle and doesn't run on ROCm (the numbers aren't measured alike, and its
ROCm work would look like a stranger's). NVIDIA's NVML lists every user's apps, so it needs none of this."""
import collections
from dataclasses import dataclass
import os
import threading
import time

from . import fence, host, reserve, sysmem
from .gpu import fdinfo

MiB, GiB = sysmem.MiB, sysmem.GiB
BUSY_FRAC = float(os.environ.get("LODGER_BUSY_FRAC", 0.25))
BUSY_SECONDS = 3.0
GROWTH = 512 * MiB
GROWTH_MAX = 2 * GiB        # card-scaled ceiling (1/16 of card memory, between GROWTH and GROWTH_MAX)
GROWTH_SECONDS = 5.0
CREEP_MARGIN = 256 * MiB    # yellow zone above desktop reserve where slow VRAM creep triggers
CREEP_SECONDS = 1.5
CREEP_UNSEEN_FLOOR = 64 * MiB  # minimum settled unseen VRAM growth before slow-creep triggers on UNSEEN
OURS = sysmem.OURS
UNSEEN = "an app lodger can't look into (another user's, the system's, or ROCm compute)"
OURS_QUIET = 0.10      # the whole card's busy is compared only while lodger's own model keeps it under this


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


@dataclass(frozen=True)
class Contention:
    """Classified contention event reported by Neighbors.update()."""
    kind: str
    app: str
    bytes: int = 0
    busy: float = 0.0
    pids: tuple[int, ...] = ()
    reason: str = ""


def coverage(card):
    """What lodger can see of the apps on `card`, for lodger doctor: (sees every app, plain words)."""
    if card is None:
        return False, "no graphics card"
    if card.sees_every_app:
        return True, "the driver lists every app on the card, any user's"
    wide = []
    if card.has_busy():
        wide.append("how busy the whole card is")
    if not card.integrated and card.known and card.memory() is not None:
        wide.append("the whole card's memory use")
    return False, ("per-app use comes from /proc/<pid>/fdinfo, which the kernel shows only for your own apps; "
                   "apps of other users or the system (a root Xorg, gamescope, a system container) are seen "
                   + ("only through " + " and ".join(wide) if wide else "not at all on this card"))


def _app_engines(rec):
    return dict(rec["engines"]) if rec.get("engines") else {"_": rec["busy_ns"]}


def _busy_frac(cur, prev, dt):
    eng, _, cyc = cur
    eng0, _, cyc0 = prev
    frac = 0.0
    for e, b in eng.items():
        b0 = eng0.get(e, b)
        frac = max(frac, max(0, b - b0) / dt / 1e9)
    for e, (c, tot) in cyc.items():
        c0, tot0 = cyc0.get(e, (c, tot))
        if tot > tot0:
            frac = max(frac, max(0, c - c0) / (tot - tot0))
    return frac


class Neighbors:
    def __init__(self, card=None, ours=None, keep=None):
        self.card = card or sysmem.dgpu()
        self.pci = self.card.pci if self.card else None
        self.ours = ours or (lambda: ())     # pids of lodger's own model (when it runs without a lodger-* cgroup)
        self.keep = keep                     # desktop reserve for this card (default: reserve.floor of card size)
        self.hist = collections.deque()      # (time, {app: (engines, vram, cycles)}, the whole card: see _whole)
        self.busy_since = {}                 # app -> time it went over BUSY_FRAC
        self.gpu_pids, self.scanned = {}, 0  # pid -> app, for processes that hold the card (rescanned every 2 s)
        self.shared = bool(getattr(self.card, "integrated", False))
        self.whole = None                    # the whole card at the last sample
        self.last_event = None               # Contention from the latest update(), or None
        self._lock = threading.Lock()        # protects snapshot() / blocker_alive() / last_event state across threads
        self._app_pids = {}                  # non-lodger app -> sorted tuple[int, ...] from latest sample
        self._last_pids = set()              # non-lodger GPU holder PIDs from latest sample
        self._last_pid_mem = {}              # non-lodger pid -> (vram, gtt) from latest sample
        self._last_pid_app = {}              # non-lodger pid -> app name from latest sample
        self._last_raw = {}                  # non-lodger app -> {"vram": bytes, "gtt": bytes}
        self._last_busy = {}                 # non-lodger app -> busy fraction (0..1)
        self._pid_starts = {}                # pid -> /proc/<pid>/stat starttime from latest observation
        self._blocker_starts = {}            # blocker pid -> recorded starttime to reject PID reuse
        self._sampled = False
        self._creep_since = None             # monotonic time free VRAM entered yellow zone with non-lodger growth
        self._last_unseen_busy = None

    def _growth_limit(self, free=None, keep=None):
        """How big a GROWTH_SECONDS memory jump means an app needs the card: 1/16 of the card (between
        GROWTH and GROWTH_MAX) while free memory is at least CREEP_MARGIN above the desktop reserve,
        dropping back to GROWTH when free memory is tighter or can't be read."""
        card = self.card
        total_fn = getattr(card, "total", None)
        free_fn = getattr(card, "free", None)
        if not (callable(total_fn) and callable(free_fn)):
            return GROWTH
        mem_fn = getattr(card, "memory", None)
        if callable(mem_fn):
            mem = mem_fn()
            if mem is None:
                return GROWTH
            try:
                total = total_fn(mem)
                card_free = free_fn(mem) if free is None else free
            except TypeError:
                total = total_fn()
                card_free = free_fn() if free is None else free
        else:
            total = total_fn()
            card_free = free_fn() if free is None else free
        if not total or total <= 0 or card_free is None:
            return GROWTH
        eff_keep = (keep if keep is not None and keep > 0
                    else self.keep if self.keep is not None else reserve.floor(total))
        if card_free < eff_keep + CREEP_MARGIN:
            return GROWTH
        return min(GROWTH_MAX, max(GROWTH, total // 16))

    def _sample(self):
        now = time.monotonic()
        full = now - self.scanned > 2
        if full:
            self.scanned = now
        self.whole = None
        if not self.card:
            with self._lock:
                self._app_pids = {}
                self._last_pids = set()
                self._last_pid_mem = {}
                self._last_pid_app = {}
                self._last_raw = {}
                self._last_busy = {}
                self._sampled = True
            return {}
        # Capture ours before and after card.usage(pids) so a lodger PID exiting (or starting) mid-scan is
        # never misattributed to "system"
        ours_before = set(self.ours())
        # always in pid order, as a full scan is: a client shared by two processes then always counts for the
        # same one, and never looks like one app suddenly taking another's memory
        pids = sysmem.pids() if full else sorted(set(self.gpu_pids) | ours_before, key=int)
        if full and getattr(self.card, "sees_every_app", False):
            extra = getattr(self.card, "extra_pids", None)
            if extra:
                pids = sorted(set(pids) | set(extra()), key=int)
        use = self.card.usage(pids)
        ours = ours_before | set(self.ours())  # then every lodger's model (another's too) on the card joins them
        seen = {}                              # every app on the card, lodger's models too (as OURS)
        app_pids = {}
        pid_mem = {}
        pid_app = {}
        pid_starts = dict(self._pid_starts)
        for pid in pids:
            if pid not in use:
                self.gpu_pids.pop(pid, None)
                pid_starts.pop(int(pid), None)
                continue
            rec = use[pid]
            pi = int(pid)
            cur_start = _proc_start(pi)
            prev_start = pid_starts.get(pi)
            reused = prev_start is not None and cur_start is not None and cur_start != prev_start
            if cur_start is not None:
                pid_starts[pi] = cur_start
            name = (None if reused else self.gpu_pids.get(pid)) or self._name(pid)
            self.gpu_pids[pid] = name
            if name == OURS:
                ours.add(pid)
            # Keep secondary shared-client PIDs (all-zero placeholder from fdinfo.usage) registered in
            # self.gpu_pids so PID handoff is seamless, without polluting seen/snapshot with empty rows
            if not (rec["vram"] or rec["gtt"] or rec["busy_ns"] or rec.get("engines") or rec.get("cycles")):
                continue
            if pid not in ours:
                app_pids.setdefault(name, []).append(pi)
                pid_mem[pi] = (rec["vram"], rec["gtt"])
                pid_app[pi] = name
            fdinfo.add(seen.setdefault(OURS if pid in ours else name, fdinfo.empty()), rec)
        for pid in list(self.gpu_pids):
            if pid not in use:
                self.gpu_pids.pop(pid, None)
                pid_starts.pop(int(pid), None)
        new_app_pids = {app: tuple(sorted(set(ps))) for app, ps in app_pids.items()}
        new_last_pids = {p for ps in new_app_pids.values() for p in ps}
        new_last_raw = {app: {"vram": r["vram"], "gtt": r["gtt"]} for app, r in seen.items() if app != OURS}
        with self._lock:
            self._app_pids = new_app_pids
            self._last_pids = new_last_pids
            self._last_pid_mem = pid_mem
            self._last_pid_app = pid_app
            self._last_raw = new_last_raw
            self._pid_starts = pid_starts
            self._sampled = True
        self.whole = self._whole(full, use, ours, seen)
        # built-in graphics keep apps' memory in shared RAM (GTT): a game loading there shows up in that
        return {app: (_app_engines(r), r["vram"] + (r["gtt"] if self.shared else 0), r["cycles"])
                for app, r in seen.items() if app != OURS}

    def blocker_alive(self, pids) -> bool:
        """True if any PID in `pids` still actively holds GPU memory (>0 VRAM/GTT) or had a recent
        non-zero busy rate (not merely a stale cumulative counter, idle DRM fd, or reused PID)."""
        if not pids:
            return False
        wanted = {int(p) for p in pids}
        with self._lock:
            sampled = self._sampled
            holders = set(self._last_pids) if sampled else {int(p) for p, app in self.gpu_pids.items() if app != OURS}
            last_pid_mem = dict(self._last_pid_mem)
            last_pid_app = dict(self._last_pid_app)
            last_busy = dict(self._last_busy)
            gpu_pids = dict(self.gpu_pids)
            blocker_starts = dict(self._blocker_starts)
            pid_starts = dict(self._pid_starts)

        def check_start(p):
            """Returns (ok, cur_start). ok is False if PID exited or was reused since recorded starttime."""
            expected = blocker_starts.get(p)
            if expected is None:
                expected = pid_starts.get(p)
            cur = _proc_start(p)
            if expected is not None and (cur is None or cur != expected):
                return False, cur
            return True, cur

        def latch_start(p, cur):
            if cur is not None:
                with self._lock:
                    self._blocker_starts.setdefault(p, cur)

        if sampled:
            for p in sorted(wanted & holders):
                ok, cur = check_start(p)
                if not ok:
                    continue
                vram, gtt = last_pid_mem.get(p, (0, 0))
                app = last_pid_app.get(p)
                busy = last_busy.get(app, 0.0) if app is not None else 0.0
                if vram > 0 or gtt > 0 or busy > 0:
                    latch_start(p, cur)
                    return True
        if not self.card:
            return False
        ours = {int(p) for p in self.ours()}
        missing = sorted(
            p for p in (wanted - holders if sampled else wanted)
            if p not in ours and gpu_pids.get(p) != OURS
        )
        if not missing:
            return False
        asleep_fn = getattr(self.card, "asleep", None)
        if callable(asleep_fn) and asleep_fn():
            return False
        extra = set()
        if getattr(self.card, "sees_every_app", False):
            extra_fn = getattr(self.card, "extra_pids", None)
            if callable(extra_fn):
                extra = {int(x) for x in extra_fn()}
        alive_missing = []
        starts_missing = {}
        for p in missing:
            ok, cur = check_start(p)
            if not ok:
                continue
            if os.path.exists(host.path(f"/proc/{p}")) or p in extra:
                alive_missing.append(p)
                starts_missing[p] = cur
        if not alive_missing:
            return False
        use = self.card.usage(alive_missing)
        for p, rec in use.items():
            pi = int(p)
            if pi not in wanted or pi in ours:
                continue
            app = self._name(pi)
            if app == OURS:
                continue
            if (rec.get("vram", 0) > 0
                    or rec.get("gtt", 0) > 0
                    or rec.get("busy", 0) > 0
                    or last_busy.get(app, 0.0) > 0):
                latch_start(pi, starts_missing.get(pi))
                return True
        return False

    def snapshot(self, limit: int | None = 8) -> list[dict]:
        """Top non-lodger apps from the latest sample, sorted by VRAM descending."""
        with self._lock:
            last_raw = {app: dict(raw) for app, raw in self._last_raw.items()}
            last_busy = dict(self._last_busy)
            app_pids = dict(self._app_pids)
        rows = []
        for app, raw in last_raw.items():
            busy_pct = int(round(min(1.0, max(0.0, last_busy.get(app, 0.0))) * 100))
            rows.append((
                -raw["vram"], -raw["gtt"], -busy_pct, app,
                {
                    "app": app,
                    "vram_mib": raw["vram"] // MiB,
                    "gtt_mib": raw["gtt"] // MiB,
                    "busy_pct": busy_pct,
                    "pids": list(app_pids.get(app, ())),
                },
            ))
        rows.sort(key=lambda r: r[:4])
        out = [r[4] for r in rows]
        if limit is not None:
            return out[:max(0, limit)]
        return out

    @staticmethod
    def _name(pid):
        """The app a process belongs to; any lodger's model (a lodger-* unit or cgroup, or a 'none' fence's
        program, told by its LODGER_FENCE_NAME) is OURS."""
        name = sysmem.app_name(pid)
        return OURS if name == OURS or fence.fence_name(pid) else name

    def _whole(self, full, use, ours, seen):
        """The whole card's numbers next to the sum of what lodger sees: {full, busy (0..1), used (bytes),
        seen: {app: (engines, vram, cycles)}}, or None where the driver gives none (or lists every app itself)."""
        whole = getattr(self.card, "whole", None)
        w = whole() if whole else None
        if not w or (w["busy"] is None and w["used"] is None):
            return None
        # a lodger model holds the card yet its fdinfo shows nothing (a kernel without DRM usage stats): the
        # card's numbers would count lodger's own work as a stranger's
        if any(pid not in use and fdinfo.drm_fds(pid, self.pci) for pid in ours):
            return None
        used = w["used"]
        if used is not None:
            ours_after = set(self.ours())
            if ours_after - ours:
                # a new lodger PID appeared between usage() and whole()
                used = None
            elif ours:
                asleep_fn = getattr(self.card, "asleep", None)
                if not (callable(asleep_fn) and asleep_fn()):
                    # bracket whole() with ours' usage so our own loading/freeing model can't look unseen
                    recheck = self.card.usage(sorted(ours, key=int))
                    ours_vram_before = seen.get(OURS, fdinfo.empty())["vram"]
                    ours_vram_after = sum(r["vram"] for r in recheck.values())
                    if ours_vram_after != ours_vram_before:
                        used = None
        # ROCm's compute queues bypass the per-app counters: a lodger ROCm model's work would look like a stranger's
        busy = None if any(fdinfo.holds(pid, "/dev/kfd") for pid in ours) else w["busy"]
        if busy is None and used is None:
            return None
        return {"full": full, "busy": busy, "used": used,
                "seen": {app: (_app_engines(r), r["vram"], r["cycles"]) for app, r in seen.items()}}

    def _unseen_vram_growth(self, now=None):
        """Settled positive unseen VRAM growth over self.hist, or 0 if unavailable, unsettled, or flat."""
        w = self.whole
        if not w or w["used"] is None:
            return 0
        if now is None:
            now = self.hist[-1][0] if self.hist else time.monotonic()

        def rest(x):
            return x["used"] - sum(r[1] for r in x["seen"].values())

        known = [(t, x) for t, _, x in self.hist if x and x["used"] is not None]
        recent = [rest(x) for t, x in known if now - t <= 1.5]
        earlier = [rest(x) for t, x in known if 1.5 < now - t <= GROWTH_SECONDS]
        if not earlier or len(recent) < 2:
            return 0
        return max(0, min(recent) - min(earlier))

    def _record_event(self, event, new_last_busy=None):
        with self._lock:
            if new_last_busy is not None:
                self._last_busy = new_last_busy
            self.last_event = event
            if event is not None and event.pids:
                for p in event.pids:
                    pi = int(p)
                    st = self._pid_starts.get(pi)
                    if st is None:
                        st = _proc_start(pi)
                    if st is not None:
                        self._blocker_starts[pi] = st
                    else:
                        self._blocker_starts.pop(pi, None)

    def update(self, free=None, keep=0, kill_vram=0):
        """Take a sample; return the reason another app needs the card, or None. Sets self.last_event."""
        with self._lock:
            self.last_event = None
        self._last_unseen_busy = None
        now = time.monotonic()
        cur = self._sample()
        self.hist.append((now, cur, self.whole))
        while self.hist and now - self.hist[0][0] > max(GROWTH_SECONDS, BUSY_SECONDS, CREEP_SECONDS) + 1:
            self.hist.popleft()
        with self._lock:
            new_last_busy = {app: b for app, b in self._last_busy.items() if app in cur}
            app_pids = dict(self._app_pids)
            self._last_busy = dict(new_last_busy)
        in_yellow = free is not None and keep > 0 and kill_vram <= free < keep + CREEP_MARGIN
        oldest = self.hist[0][1] if len(self.hist) >= 2 else cur
        vis_growths = {
            app: max(0, rec[1] - oldest.get(app, ({}, 0, {}))[1])
            for app, rec in cur.items()
        }
        max_vis_growth = max(vis_growths.values(), default=0)
        unseen_growth = self._unseen_vram_growth(now)
        has_non_lodger_growth = max_vis_growth > 0 or unseen_growth >= CREEP_UNSEEN_FLOOR
        if not (in_yellow and has_non_lodger_growth):
            self._creep_since = None
        elif self._creep_since is None:
            self._creep_since = now
        if len(self.hist) < 2:
            return None
        # busy share over the last second or more (frames come in bursts; shorter windows are too jumpy)
        ref = next(((t, s, w) for t, s, w in reversed(self.hist) if now - t >= 1.0), None)
        if ref is None:
            return None
        t_prev, prev, _ = ref
        dt = max(1e-3, now - t_prev)
        compute_event = None
        memory_event = None
        limit = None
        max_busy = 0.0
        old = next(((t, s) for t, s, _ in self.hist if now - t <= GROWTH_SECONDS), None)
        prev_tick_t, prev_tick_s, _ = self.hist[-2]
        debounced_ok = old is not None and now - prev_tick_t <= 1.5
        for app, rec in cur.items():
            # an app seen for the first time starts counting from its next sample
            frac = _busy_frac(rec, prev.get(app, rec), dt)
            clamped = min(1.0, max(0.0, frac))
            new_last_busy[app] = clamped
            max_busy = max(max_busy, clamped)
            if frac >= BUSY_FRAC:
                onset = max(t_prev, now - 1.0)
                if app not in self.busy_since and UNSEEN in self.busy_since:
                    # A newly discovered app taking over busyness already seen as UNSEEN keeps that elapsed time.
                    onset = min(onset, max(self.busy_since[UNSEEN], now - 2.0))
                self.busy_since.setdefault(app, onset)
                if now - self.busy_since[app] >= BUSY_SECONDS:
                    why = f"{app} is keeping the graphics card busy ({clamped:.0%})"
                    cand = Contention(
                        kind="compute", app=app, bytes=0, busy=clamped,
                        pids=app_pids.get(app, ()), reason=why,
                    )
                    if compute_event is None or (cand.busy, cand.app) > (compute_event.busy, compute_event.app):
                        compute_event = cand
            else:
                self.busy_since.pop(app, None)
            if debounced_ok:
                old_v = old[1].get(app, ({}, 0, {}))[1]
                sustained_v = min(rec[1], prev_tick_s.get(app, ({}, 0, {}))[1])
                grew = sustained_v - old_v
                if grew >= GROWTH:
                    if limit is None:
                        limit = self._growth_limit(free=free, keep=keep)
                    if grew >= limit:
                        why = f"{app} took {grew // MiB} MiB of graphics memory in {now - old[0]:.0f} s"
                        kind = "compute" if frac >= BUSY_FRAC else "memory"
                        cand = Contention(
                            kind=kind, app=app, bytes=grew, busy=clamped,
                            pids=app_pids.get(app, ()), reason=why,
                        )
                        if kind == "compute":
                            if compute_event is None or (cand.busy, cand.bytes, cand.app) > (
                                compute_event.busy, compute_event.bytes, compute_event.app
                            ):
                                compute_event = cand
                        elif memory_event is None or (cand.bytes, cand.app) > (memory_event.bytes, memory_event.app):
                            memory_event = cand
        for app in list(self.busy_since):
            if app != UNSEEN and app not in cur:
                self.busy_since.pop(app, None)
        event = compute_event
        if event is None:
            unseen_ev = self._unseen(now, ref, limit, free=free, keep=keep)
            if unseen_ev is not None and unseen_ev.kind == "compute":
                event = unseen_ev
            else:
                event = memory_event or unseen_ev
        if event is not None:
            self._creep_since = None
            self._record_event(event, new_last_busy)
            return event.reason
        if self._last_unseen_busy is not None:
            max_busy = max(max_busy, self._last_unseen_busy)
        busy_now = max_busy >= BUSY_FRAC or UNSEEN in self.busy_since
        creep_wait = (BUSY_SECONDS + 1.5) if busy_now else CREEP_SECONDS
        if self._creep_since is not None and now - self._creep_since >= creep_wait:
            if unseen_growth >= CREEP_UNSEEN_FLOOR and unseen_growth > max_vis_growth:
                if not (self.whole and self.whole["full"]):
                    self.scanned = 0
                    with self._lock:
                        self._last_busy = new_last_busy
                    return None
                top_app = UNSEEN
                top_pids = ()
                top_busy = min(1.0, max(0.0, self._last_unseen_busy or 0.0))
            elif max_vis_growth > 0:
                growing = [app for app, g in vis_growths.items() if g > 0]
                top_app = max(growing, key=lambda a: (vis_growths[a], cur[a][1], a))
                top_pids = app_pids.get(top_app, ())
                top_busy = new_last_busy.get(top_app, 0.0)
            else:
                with self._lock:
                    self._last_busy = new_last_busy
                return None
            excess = max(512 * MiB, (keep + CREEP_MARGIN) - free)
            why = f"{top_app} pushed free graphics memory down to {free // MiB} MiB (reserve {keep // MiB} MiB)"
            event = Contention(
                kind="memory", app=top_app, bytes=excess, busy=top_busy,
                pids=top_pids, reason=why,
            )
            self._creep_since = None
            self._record_event(event, new_last_busy)
            return event.reason
        with self._lock:
            self._last_busy = new_last_busy
        return None

    def _unseen(self, now, ref, limit=None, free=None, keep=0):
        """Apps lodger can't look into, from what the whole card does or holds beyond every app lodger sees.
        Only said after a full scan (an app that just started is found by one); a sign between scans brings
        the next full scan forward."""
        w = self.whole
        if not w:
            self.busy_since.pop(UNSEEN, None)
            return None
        t_prev, _, wp = ref
        event = None
        busy = None
        cards = [x["busy"] for t, _, x in self.hist if x and t_prev < t <= now and x["busy"] is not None]
        ours = None
        # an app that came or went in between makes its share of the window unknown: no judgement this round
        if wp and set(wp["seen"]) == set(w["seen"]):
            dt = max(1e-3, now - t_prev)
            seen = sum(_busy_frac(rec, wp["seen"][app], dt) for app, rec in w["seen"].items())
            ours = _busy_frac(w["seen"][OURS], wp["seen"][OURS], dt) if OURS in w["seen"] else 0.0
            if cards and ours < OURS_QUIET:
                busy = sum(cards) / len(cards) - seen
                self._last_unseen_busy = min(1.0, max(0.0, busy))
        if w["busy"] is None or (ours is not None and ours >= OURS_QUIET):
            self.busy_since.pop(UNSEEN, None)
        elif busy is not None and busy >= BUSY_FRAC:
            if not w["full"]:
                self.scanned = 0
            self.busy_since.setdefault(UNSEEN, max(t_prev, now - 1.0))
            if now - self.busy_since[UNSEEN] >= BUSY_SECONDS:
                clamped = min(1.0, max(0.0, busy))
                why = f"{UNSEEN} is keeping the graphics card busy ({clamped:.0%})"
                event = Contention(kind="compute", app=UNSEEN, bytes=0, busy=clamped, pids=(), reason=why)
        elif busy is not None or not cards or sum(cards) / len(cards) < BUSY_FRAC:
            self.busy_since.pop(UNSEEN, None)
        if event is None and w["used"] is not None:
            def rest(x):
                return x["used"] - sum(r[1] for r in x["seen"].values())
            known = [(t, x) for t, _, x in self.hist if x and x["used"] is not None]
            # still there after a second: memory an app freed shows in the card's use a moment after its
            # fdinfo is gone, which would look like a stranger taking it
            recent = [rest(x) for t, x in known if now - t <= 1.5]
            earlier = [(t, rest(x)) for t, x in known if 1.5 < now - t <= GROWTH_SECONDS]
            if earlier and len(recent) >= 2:
                old_t, old_v = min(earlier, key=lambda tv: tv[1])
                grew = min(recent) - old_v
                if grew >= GROWTH:
                    if limit is None:
                        limit = self._growth_limit(free=free, keep=keep)
                    if grew >= limit:
                        why = f"{UNSEEN} took {grew // MiB} MiB of graphics memory in {now - old_t:.0f} s"
                        unseen_busy = min(1.0, max(0.0, busy or 0.0))
                        kind = "compute" if (busy is not None and busy >= BUSY_FRAC) else "memory"
                        event = Contention(kind=kind, app=UNSEEN, bytes=grew, busy=unseen_busy, pids=(), reason=why)
        if event is not None and not w["full"]:
            self.scanned = 0
            return None
        return event

    def watch(self, seconds, interval=0.25):
        """Sample for `seconds`; return the first reason seen, or None."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            r = self.update()
            if r:
                return r
            time.sleep(interval)
        return None
