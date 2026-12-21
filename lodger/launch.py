"""lodger plan / lodger run: run a model on what is free right now, fenced in and watched.

  lodger plan MODEL [--ctx N] [--cpu-only] [--leave-gpu MiB] [--allow-gpu] [--pretend-vram-free MiB] [--pretend-ram-avail MiB]
  lodger run  MODEL [same options] [--prompt TEXT] [-n 256] [--runtime SEC]

plan: say what would go where, and why, without starting anything.
run:  start our llama.cpp (llama-cli) with that plan in its own cgroup (RAM cap, no swap, no crash
      dumps, low CPU/disk priority) and watch it several times a second. It steps aside (stops) at once
      if free VRAM or RAM gets too low, or if another app needs the graphics card: keeps it busy or
      takes a lot of its memory. Without --prompt it opens an interactive chat in this terminal.
The graphics card is only used when you allow it: --allow-gpu (or answer the question on a terminal).
Otherwise the model runs on the processor only."""
import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import traceback

from . import config, engine, fence, gpu, neighbors, plan as planner, reserve, sysmem
from .gpu import fdinfo, nvidia
from .neighbors import Neighbors

MiB, GiB = sysmem.MiB, sysmem.GiB
RUNS = config.runs_dir()
# watchdog: stop the model if RAM available falls under this (graphics memory: reserve.kill_line).
# LODGER_KILL_*_MIB can only raise these (used to test the stop path), never lower them.
KILL_RAM_AVAIL = max(1536, int(os.environ.get("LODGER_KILL_RAM_AVAIL_MIB", 0))) * MiB
LOAD_SECONDS = 90          # watch faster while the model loads (its biggest allocations happen then)
OTHER_CARD = 256 * MiB     # the model holding this much on a card lodger didn't choose: wrong card, stop it
HOT_SECONDS = 5.0          # the card past its critical temperature this long: step aside (Device.too_hot)
# The author's own setup (extras.llama_router in config.toml): ~/.local/bin/llama-game-guard leaves this while it
# has llama-router stopped for a game; the router comes back after
GAME_GUARD_FLAG = os.path.join(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"),
                               "llama-game-guard.router-stopped")


def router_active(on_timeout=True):
    try:   # must never hang near Watchdog.STALE (3.0 s)
        return subprocess.run(["systemctl", "--user", "is-active", "-q", "llama-router"], timeout=0.8).returncode == 0
    except subprocess.TimeoutExpired:
        return on_timeout                       # can't tell: count it as running at start (keeps off the card)
    except OSError:
        return False


def router_coming(on_timeout=True):
    if not config.extra("llama_router"):
        return None
    if router_active() if on_timeout else router_active(on_timeout=False):
        return ("llama-router is running and can load a big model at any moment; "
                "stop it first (systemctl --user stop llama-router) and start it again afterwards")
    if os.path.exists(GAME_GUARD_FLAG):
        return "llama-game-guard stopped llama-router for a game and will start it again when the game ends"
    return None


SETTLE_SECONDS = neighbors.BUSY_SECONDS + 1.5    # long enough to see an app busy for BUSY_SECONDS in a row
SETTLE_GROWTH = 256 * MiB                         # memory in use growing more than this: an app is still loading


def settle(card, seconds=None, limit=30.0):
    """Before taking memory on the card: is another app busy on it, or still loading (free memory
    falling)? Returns a reason the card is taken, or None once it has been calm for `seconds` (default
    SETTLE_SECONDS, measured over 1-second windows)."""
    seconds = max(seconds or 0, SETTLE_SECONDS)
    nb = Neighbors(card, ours=fence.our_pids)
    t0 = time.monotonic()
    while time.monotonic() - t0 < limit:
        start = sysmem.vram_free(card)
        busy = nb.watch(seconds)
        if busy:
            return busy
        if start - sysmem.vram_free(card) < SETTLE_GROWTH:
            return None
        print("(memory on the graphics card is still changing: waiting for it to settle)", flush=True)
    return "memory on the graphics card kept changing for 30 s (another app is loading)"


def card_trouble(card):
    """Why a card is in no state for a model right now (None = fine): it reset or hung a few minutes ago, or it
    is too hot to start on (see Device.too_hot)."""
    if card is None:
        return None
    if card.crash_report():
        return ("the graphics card reset or hung in the last few minutes (its driver saved a crash report); "
                "lodger stays off it for now")
    hot = card.too_hot(starting=True)
    return f"the graphics card is too hot: {hot}" if hot else None


def gpu_blockers(allowed, card, settled=False):
    """Reasons the graphics card must not be used right now (None = fine). settled: the caller has just watched
    the card as long as settle() would (lodger serve's monitor does all the time), so its wait is skipped."""
    if not allowed:
        return "the graphics card is only used when you allow it (pass --allow-gpu)"
    return card_trouble(card) or router_coming() or (None if settled else settle(card))


def fmt_cmd(cmd, env):
    e = " ".join(f"{k}={v}" for k, v in env.items())
    return (e + " " if e else "") + " ".join(shlex.quote(c) for c in cmd)


def _has_flag(extra, flag):
    return any(x == flag or x.startswith(flag + "=") for x in extra)


def _strip_server_only(extra):
    from . import catalog
    server_flags = {f"--{k}" for k in catalog.SERVER_ONLY}
    if not server_flags:
        return list(extra)
    out = []
    i = 0
    n = len(extra)
    while i < n:
        tok = str(extra[i])
        if tok in server_flags:
            i += 2 if (i + 1 < n and not str(extra[i + 1]).startswith("--")) else 1
            continue
        if any(tok.startswith(f + "=") for f in server_flags):
            i += 1
            continue
        out.append(extra[i])
        i += 1
    return out


def llama_cmd(p, a, card=None):
    cmd = [engine.tool("llama-cli"), "-m", p["model"], "-c", str(p["ctx"]), "-t", str(p["threads"]),
           "--fit", "off"]
    # only the chosen card is visible to llama.cpp, so it's always device 0 (see engine.py)
    extra = _strip_server_only(getattr(a, "extra", ()))  # a models.toml entry's memory settings, minus server-only flags
    plan_extra = p.get("extra_args")
    if (p.get("mmproj_offload") is False
            and plan_extra is not None
            and _has_flag(plan_extra, "--no-mmproj-offload")
            and not _has_flag(plan_extra, "--mmproj-offload")):
        extra = [x for x in extra if x != "--mmproj-offload" and not x.startswith("--mmproj-offload=")]
    n_cpu_ffn = p.get("n_cpu_ffn", 0)
    moe_share = 0.0 if _has_flag(extra, "--moe-cache-cpu-share") else (p.get("moe_cache_cpu_share") or 0.0)
    da_kw = {"moe_cache_cpu_share": moe_share}
    if n_cpu_ffn:
        da_kw["n_cpu_ffn"] = n_cpu_ffn
    dargs, env = engine.device_args(p["ngl"], card or sysmem.dgpu(), p["n_cpu_moe"],
                                    p.get("moe_cache_mib", 0), **da_kw)
    cmd += dargs
    if p.get("ctx_checkpoints") is not None and "--ctx-checkpoints" not in extra:
        cmd += ["--ctx-checkpoints", str(p["ctx_checkpoints"])]
    if p.get("cache_type_k") and "--cache-type-k" not in extra:
        cmd += ["--cache-type-k", str(p["cache_type_k"])]
    if p.get("cache_type_v") and "--cache-type-v" not in extra:
        cmd += ["--cache-type-v", str(p["cache_type_v"])]
    if p.get("draft_ngl") is not None and "--spec-draft-ngl" not in extra:
        cmd += ["--spec-draft-ngl", str(p["draft_ngl"])]
    if p.get("no_repack") and "--no-repack" not in extra and "--repack" not in extra:
        cmd += ["--no-repack"]
    if p.get("load_mode") and not any(f in extra for f in ("--load-mode", "--mmap", "--no-mmap", "--mlock")):
        cmd += ["--load-mode", str(p["load_mode"])]
    if (p.get("mmproj_offload") is False
            and not _has_flag(extra, "--mmproj-offload")
            and not _has_flag(extra, "--no-mmproj-offload")):
        cmd += ["--no-mmproj-offload"]
    if not a.think:
        cmd += ["--reasoning", "off"]
    cmd += extra
    if a.prompt is not None:
        cmd += ["-st", "-n", str(a.n), "-p", a.prompt]
    return cmd, env


def show(p, cmd=None, env=None):
    print("\n".join("- " + w for w in p["why"]))
    if p["refuse"]:
        print(f"\nREFUSED: {p['refuse']}")
        return
    where = (f"graphics card: {p['ngl_layers']} of {p['layers']} layers"
             + (f", experts of {p['layers'] - p['n_cpu_moe']} layers" if p["moe"] and p["ngl"] else "")
             + (f", FFN of {p['layers'] - p['n_cpu_ffn']} layers" if p.get("n_cpu_ffn") and p["ngl"] else "")
             + f", ~{p['gpu_est'] / GiB:.1f} GiB (planned with margin {p['gpu_bytes'] / GiB:.1f} GiB)") if p["ngl"] else "processor only"
    print(f"\nPlan: {where}; context {p['ctx']} words; RAM fence {p['ram_cap'] / GiB:.1f} GiB.")
    if cmd:
        print("Command: " + fmt_cmd(cmd, env))


def unit_props(p, runtime=None):
    """The fence around the model (as systemd unit properties; see fence.py for PCs without systemd)."""
    props = {
        "MemoryMax": str(p["ram_cap"]), "MemorySwapMax": "0",
        "LimitCORE": "0",                       # no crash dump: a dumping process keeps its VRAM for seconds
        "OOMScoreAdjust": "1000",               # if memory runs out anyway, the kernel stops the model first
        "CPUWeight": "20", "IOWeight": "20",    # your apps get the processor and disks first
        "Nice": "10",
    }
    if not p["ngl"]:
        props["PrivateDevices"] = "yes"         # processor only: the graphics card's device files don't exist for it
    if runtime:
        props["RuntimeMaxSec"] = str(runtime)
    return props


def unit_cgroup(unit):
    """The cgroup of a systemd user service (for --pause services)."""
    r = fence._systemctl("show", "-p", "ControlGroup", "--value", unit + ".service")
    cg = r.stdout.strip() if r and r.returncode == 0 else ""
    return "/sys/fs/cgroup" + cg if cg else None


def _say(text):
    """A line on lodger's terminal; never fails (the terminal may be closed, or a pipe nobody reads)."""
    try:
        print(text, file=sys.stderr, flush=True)
    except Exception:
        pass


def _trace():
    try:
        traceback.print_exc()
    except Exception:
        pass


def _dev_asleep(dev):
    asleep_fn = getattr(dev, "asleep", None)
    if callable(asleep_fn):
        return bool(asleep_fn())
    awake_fn = getattr(dev, "awake", None)
    if callable(awake_fn):
        return not bool(awake_fn())
    return False


_MH_UNSET = object()


class Watchdog(threading.Thread):
    """Watches a running model and stops it when memory gets low or another app needs the card.
    It fails closed: an error in its checks stops the model too, and once it has decided to stop the model it
    keeps killing it every tick until the fence is empty. healthy() says whether it is still watching; a
    caller that finds it isn't must stop the model itself (do_run does)."""
    STALE = 3.0                                 # seconds without a finished check before healthy() says no

    def __init__(self, fenced, on_gpu, out, log=None, keep=None, card=None,
                 on_evict=None, soft_deadline=3.5, cpu_weights=0, other_devs=None,
                 ngl=None, n_cpu_moe=0, n_cpu_ffn=0, n_layer=0, ngl_layers=None):
        """card: the card the model was planned for (default: the one lodger chooses now, which can differ from
        the plan's if a card's memory can't be read for a moment)."""
        super().__init__(daemon=True)
        self.keep = keep if keep is not None else reserve.floor(0)
        self.kill_vram = reserve.kill_line(self.keep)
        self.fenced, self.on_gpu, self.out = fenced, on_gpu, out
        self.log, self.device_seen = log, False   # the engine's log, if llama.cpp says there which card it uses
        self._log_pos, self._log_tail = 0, ""
        self.stop_flag = threading.Event()
        self.reason = None
        self.on_evict = on_evict
        self.soft_deadline = float(soft_deadline)
        self.cpu_weights = int(cpu_weights or 0)
        self._has_placement = (
            ngl is not None or n_layer > 0 or ngl_layers is not None
            or n_cpu_moe > 0 or n_cpu_ffn > 0
        )
        self.ngl = (0 if not on_gpu else 1) if ngl is None else int(ngl)
        self.n_cpu_moe = int(n_cpu_moe or 0)
        self.n_cpu_ffn = int(n_cpu_ffn or 0)
        self.n_layer = int(n_layer or 0)
        self.ngl_layers = self.n_layer if ngl_layers is None else int(ngl_layers)
        self._graceful_killing = False
        self.evict_pending = None
        self.evict_deadline = None
        self.evict_kind = None
        self.evict_info = None
        self.peak = {"model_vram": 0, "model_gtt": 0, "cgroup_ram": 0}
        self.now = {"vram": 0, "gtt": 0}
        self.low = {"vram_free": None, "ram_avail": None}
        self.card = (card or sysmem.dgpu()) if on_gpu else None
        self.neighbors = Neighbors(self.card, ours=fence.our_pids, keep=keep) if on_gpu else None
        mine = self.card.pci if self.on_gpu and self.card else None
        devs = other_devs if other_devs is not None else gpu.devices()
        self.other_devs = [d for d in devs if getattr(d, "pci", None) != mine]
        # when the safety checks last finished, on the monotonic clock: a wall-clock step back would hide a stuck
        # watchdog, and a resume from suspend (wall time jumps, monotonic doesn't) would look like one
        self.beat = time.monotonic()
        self.last_nb = self.last_slow = self.last_mem_high = 0.0
        self.hot_since = None
        self._lock = threading.Lock()
        self._mh_lock = threading.Lock()
        self._mh_disabled = False
        self._mh_relaxed_at = float("-inf")
        self._mh_pending = _MH_UNSET
        self._mh_target = _MH_UNSET
        self._mh_worker = None
        self._mh_idle = threading.Event()
        self._mh_idle.set()

    def _has_cpu_weights(self):
        if not self.on_gpu or self.ngl == 0:
            return True
        if self._has_placement:
            return (self.n_cpu_moe > 0 or self.n_cpu_ffn > 0
                    or (self.n_layer > 0 and self.ngl_layers < self.n_layer))
        return self.cpu_weights > 0

    def healthy(self, stale=None):
        """True while the thread runs and its last round of checks finished within `stale` seconds."""
        return self.is_alive() and time.monotonic() - self.beat < (stale or self.STALE)

    def watching(self, stale=None):
        """Is the model watched? Yes while healthy() or once the model is gone; a watchdog that decided to stop the
        model (reason set) but died before it was gone is not watching it."""
        return self.healthy(stale) or self.fenced.gone()

    def kill(self, why, graceful=False, kind=None, info=None):
        """Stop the model (the first reason given is kept). Every call sends SIGKILL again, so a kill that
        didn't land (cgroup.kill failed, say) is retried."""
        with self._lock:
            first = self.reason is None
            if first:
                self.reason = why
                if info is not None:
                    self.evict_info = dict(info)
                    self.evict_kind = info.get("kind", kind)
                elif kind is not None:
                    self.evict_kind = kind
                    self.evict_info = {"kind": kind, "reason": why, "app": "", "bytes": 0, "pids": ()}
                elif self.evict_pending is not None:
                    self.evict_info = dict(self.evict_pending)
                    self.evict_kind = self.evict_pending.get("kind")
                else:
                    self.evict_kind = "graceful" if graceful else "emergency"
                    self.evict_info = {"kind": self.evict_kind, "reason": why, "app": "", "bytes": 0, "pids": ()}
                if graceful:
                    self._graceful_killing = True
            elif not graceful:
                self._graceful_killing = False
        if first and graceful:
            try:
                self.fenced.kill(signal.SIGTERM)
                t0 = time.monotonic()
                while (time.monotonic() - t0 < 1.5
                       and self._graceful_killing
                       and not self.fenced.gone()
                       and not self.short()):
                    time.sleep(0.1)
                    self.beat = time.monotonic()    # waiting on purpose, not stuck
            finally:
                with self._lock:
                    self._graceful_killing = False
        self.fenced.kill(signal.SIGKILL)
        if first:                               # said after: a terminal that's gone must not stop the kill
            _say(f"\n[lodger] STOPPING THE MODEL: {why}")

    def _request_evict(self, now, info):
        """Graceful eviction: notify on_evict off the watchdog loop and arm a soft deadline,
        or stop gracefully if no callback is set."""
        cb = self.on_evict
        if cb is None:
            self.kill(info["reason"], graceful=True, info=info)
            return
        with self._lock:
            if self.evict_pending is not None:
                return
            self.evict_pending = dict(info)
            self.evict_deadline = now + self.soft_deadline
            self.evict_kind = info["kind"]
            self.evict_info = dict(info)
        payload = dict(info)

        def _notify():
            try:
                cb(payload)
            except Exception:
                _trace()
                self.kill(payload["reason"], graceful=True, info=payload)

        t = threading.Thread(target=_notify, name="lodger-evict", daemon=True)
        try:
            t.start()
        except RuntimeError:
            self.kill(payload["reason"], graceful=True, info=payload)
            return
        # Briefly wait so fast/non-blocking callbacks complete right away without letting a blocked
        # callback (e.g. contending on serve.py's lock/cv) stall emergency watchdog checks.
        t.join(timeout=0.05)

    def card_free(self):
        """Free memory on the model's card, or None if it can't be read (a reset, an unplugged card)."""
        return self.card.free() if self.card else None

    def short(self):
        """Is memory under a stop line already? A graceful stop doesn't wait then (an app that needs the card
        may be loading fast). Can't tell: yes."""
        try:
            if self.on_gpu:
                vf = self.card_free()
                if vf is None or vf < self.kill_vram:
                    return True
            return sysmem.meminfo()["MemAvailable"] < KILL_RAM_AVAIL
        except Exception:
            return True

    def check_device(self):
        """Stop the engine if it uses another card than the one lodger chose (or any card, on the processor
        only). Checks DRM fdinfo, awake non-chosen devices (including NVIDIA via NVML), and llama.cpp's
        'using device' log line. True if stopped."""
        mine = self.card.pci if self.on_gpu and self.card else None
        pids = self.fenced.pids()
        if pids:
            for pci, used in fdinfo.per_card(pids).items():
                if pci != mine and used >= OTHER_CARD:
                    self.kill(f"the model put {used // MiB} MiB on the graphics card at {pci}, "
                              + (f"not on the one lodger chose ({mine})" if mine else "but it was meant to run on the processor only"),
                              kind="emergency_device")
                    return True
            int_pids = [int(p) for p in pids]
            for dev in self.other_devs:
                pci = getattr(dev, "pci", None)
                if not pci or pci == mine or not getattr(dev, "sees_every_app", False) or _dev_asleep(dev):
                    continue
                if getattr(dev, "sys", None) and nvidia.may_sleep(dev):
                    nv_minor = nvidia.minor(dev)
                    if nv_minor is None or not nvidia.holders(dev, int_pids):
                        continue
                used = sum(u.get("vram", 0) for u in dev.usage(int_pids).values())
                if used >= OTHER_CARD:
                    self.kill(f"the model put {used // MiB} MiB on the graphics card at {pci}, "
                              + (f"not on the one lodger chose ({mine})" if mine else "but it was meant to run on the processor only"),
                              kind="emergency_device")
                    return True
        if not (self.on_gpu and self.card and self.log) or self.device_seen:
            return False
        try:
            with open(self.log, "rb") as f:
                size = os.fstat(f.fileno()).st_size
                if size < self._log_pos:
                    self._log_pos, self._log_tail = 0, ""
                if size == self._log_pos:
                    return False
                f.seek(self._log_pos)
                while True:
                    raw = f.read(1 << 20)
                    if not raw:
                        break
                    self._log_pos += len(raw)
                    chunk = self._log_tail + raw.decode("utf-8", errors="replace")
                    self._log_tail = "" if chunk.endswith("\n") else chunk.rsplit("\n", 1)[-1][-4096:]
                    if engine.USING.search(chunk):
                        self.device_seen = True
                        self._log_tail = ""
                        why = engine.check_log(chunk, self.card)
                        if why:
                            self.kill(why, kind="emergency_device")
                            return True
                        break
        except OSError:
            return False
        return False

    def _queue_memory_high(self, set_high, target):
        """Write cgroup memory.high off the watchdog thread so synchronous kernel reclaim can't stall it."""
        start_thread = False
        with self._mh_lock:
            self._mh_pending = (set_high, target)
            self._mh_target = target
            self._mh_idle.clear()
            if self._mh_worker is None or not self._mh_worker.is_alive():
                t = threading.Thread(target=self._memory_high_loop, name="lodger-memhigh", daemon=True)
                self._mh_worker = t
                start_thread = True
        if start_thread:
            try:
                t.start()
            except RuntimeError:
                with self._mh_lock:
                    if self._mh_worker is t:
                        self._mh_worker = None
                        self._mh_pending = _MH_UNSET
                        self._mh_target = _MH_UNSET
                        self._mh_idle.set()

    def _memory_high_loop(self):
        while True:
            with self._mh_lock:
                job = self._mh_pending
                if job is _MH_UNSET:
                    self._mh_worker = None
                    self._mh_target = _MH_UNSET
                    self._mh_idle.set()
                    return
                self._mh_pending = _MH_UNSET
            set_high, target = job
            try:
                ok = set_high(target)
            except Exception:
                ok = False
            if ok is False:
                with self._mh_lock:
                    self._mh_disabled = True
                    self._mh_pending = _MH_UNSET
                    self._mh_target = _MH_UNSET

    def wait_memory_high(self, timeout=2.0):
        """Wait for any pending background memory.high write to finish."""
        return self._mh_idle.wait(timeout)

    def _adjust_memory_high(self, ra, meminfo, now=None):
        """Tighten cgroup memory.high under RAM pressure to reclaim cached model weights, and relax when calm."""
        with self._mh_lock:
            if self._mh_disabled:
                return
            cur_high = (self._mh_target if self._mh_target is not _MH_UNSET
                        else getattr(self.fenced, "memory_high", None))
        set_high = getattr(self.fenced, "set_memory_high", None)
        own_fn = getattr(self.fenced, "own_memory", None)
        if not (callable(set_high) and callable(own_fn)):
            return
        now = time.monotonic() if now is None else now
        mem_total = meminfo.get("MemTotal", 0)
        ram_tight = max(4 * GiB, int(mem_total * 0.15))
        psi = fence.read_memory_psi()
        # Relax back to "max" as soon as MemAvailable recovers past the deadband; never let our own
        # memory.high throttling PSI keep the fence latched indefinitely.
        if cur_high is not None and ra >= ram_tight + GiB:
            self._mh_relaxed_at = now
            self._queue_memory_high(set_high, None)
            return
        # Only use PSI to trigger tightening when not already throttled (with a cooldown past avg10 decay).
        psi_tight = (cur_high is None and psi is not None and psi >= 15.0
                     and now - self._mh_relaxed_at >= 15.0)
        if ra < ram_tight or psi_tight:
            own = own_fn()
            if own is None:
                return
            target = max(int(own) + 512 * MiB, 512 * MiB)
            if cur_high is None or target < cur_high:
                mem_fn = getattr(self.fenced, "memory", None)
                if callable(mem_fn):
                    try:
                        res = mem_fn()
                        cur_mem = res[0] if isinstance(res, tuple) else res
                    except Exception:
                        cur_mem = None
                    if cur_mem is not None and cur_mem <= target + 256 * MiB:
                        return
            if cur_high is None or abs(cur_high - target) >= 128 * MiB:
                self._queue_memory_high(set_high, target)
        elif cur_high is not None:
            # Inside the [ram_tight, ram_tight + GiB) deadband: keep the current cap, but still raise
            # memory.high if the model's own anonymous memory grew so we don't starve it.
            own = own_fn()
            if own is None:
                return
            target = max(int(own) + 512 * MiB, 512 * MiB)
            if target > cur_high + 128 * MiB:
                self._queue_memory_high(set_high, target)

    def check(self, now, dev_due):
        """One round of safety checks; stops the model if one fails. Returns (free VRAM, available RAM)."""
        # cheap: checked every tick, but only for a model on the card (asking NVIDIA's driver keeps its card awake)
        vf = self.card_free() if self.on_gpu else None
        mi = sysmem.meminfo()
        ra = mi["MemAvailable"]
        if vf is not None:
            self.low["vram_free"] = vf if self.low["vram_free"] is None else min(self.low["vram_free"], vf)
        self.low["ram_avail"] = ra if self.low["ram_avail"] is None else min(self.low["ram_avail"], ra)
        # Emergency triggers ALWAYS immediate SIGKILL, even if a soft eviction is pending (Promise #1)
        if self.on_gpu and (vf is None or vf < self.kill_vram):  # stopping a processor-only model frees no VRAM
            self.kill(f"only {vf // MiB} MiB of graphics memory left (limit {self.kill_vram // MiB})" if vf is not None
                      else "the graphics card's memory can't be read (it may be resetting, or gone); stopped to be safe"
                      if self.card else "the graphics card the model is on can't be found",
                      kind="emergency_vram")
            return vf, ra
        if ra < KILL_RAM_AVAIL:
            self.kill(f"only {ra // MiB} MiB of RAM left (limit {KILL_RAM_AVAIL // MiB})",
                      kind="emergency_ram")
            return vf, ra
        if self.fenced.over_cap():                    # no kernel fence on this PC: we are the fence
            self.kill(f"the model went over its RAM cap ({self.fenced.cap // MiB} MiB)",
                      kind="emergency_cap")
            return vf, ra
        if dev_due and self.check_device():
            return vf, ra
        if self.on_gpu and now - self.last_slow >= 1.0 and self.check_card(now):
            return vf, ra
        if self._has_cpu_weights() and now - self.last_mem_high >= 1.0:
            self.last_mem_high = now
            self._adjust_memory_high(ra, mi, now=now)
        if self.evict_pending is not None:
            if self.evict_deadline is not None and now >= self.evict_deadline and not self.stop_flag.is_set():
                self.kill(self.evict_pending["reason"], graceful=True, info=self.evict_pending)
            return vf, ra
        if self.on_gpu and now - self.last_nb >= 0.25:
            self.last_nb = now
            why = self.neighbors.update(free=vf, keep=self.keep, kill_vram=self.kill_vram)
            if why:
                ev = getattr(self.neighbors, "last_event", None)
                full_reason = why + "; giving the graphics card back"
                if ev is not None:
                    info = {"kind": ev.kind, "reason": full_reason, "app": ev.app,
                            "bytes": ev.bytes, "pids": tuple(ev.pids)}
                else:
                    info = {"kind": "compute", "reason": full_reason, "app": "", "bytes": 0, "pids": ()}
                self._request_evict(now, info)
        return vf, ra

    def check_card(self, now):
        """Once a second, for a model on the card: did the card reset or hang, did the laptop go on battery, is
        the card overheating? True if stopped or eviction requested."""
        self.last_slow = now
        if not self.card:
            return False
        if self.card.crash_report():
            # the card is in trouble already: no waiting for the model to wind down
            self.kill("the graphics card reset or hung (its driver saved a crash report); stopped to be safe",
                      kind="emergency_crash")
            return True
        if self.evict_pending is not None:
            return False
        if (not self.card.integrated and not config.get()["gpu_on_battery"]
                and gpu.power_source()[0] == "battery"):
            reason = "the PC went on battery (gpu_on_battery in config.toml); giving the graphics card back"
            self._request_evict(now, {"kind": "battery", "reason": reason, "app": "", "bytes": 0, "pids": ()})
            return True
        why = router_coming(on_timeout=False)
        if why:
            reason = why + "; giving the graphics card back"
            self._request_evict(now, {"kind": "router", "reason": reason, "app": "llama-router", "bytes": 0, "pids": ()})
            return True
        hot = self.card.too_hot()
        self.hot_since = (self.hot_since or now) if hot else None
        if hot and now - self.hot_since >= HOT_SECONDS:
            reason = f"the graphics card is too hot ({hot}); giving the graphics card back"
            self._request_evict(now, {"kind": "thermal", "reason": reason, "app": "", "bytes": 0, "pids": ()})
            return True
        return False

    def note(self, f, t, vf, ra):
        """The model's own use, for the log and for learning (not a safety check)."""
        mv = mg = 0
        ram = None
        pids = self.fenced.pids()
        if pids:
            if self.on_gpu and self.card:
                use = sysmem.gpu_use(self.card, pids)
                mv, mg = use["vram"], use["gtt"]
            ram, peak = self.fenced.memory()
            self.peak["cgroup_ram"] = max(self.peak["cgroup_ram"], peak or ram or 0)
        self.now = {"vram": mv, "gtt": mg}
        self.peak["model_vram"] = max(self.peak["model_vram"], mv)
        self.peak["model_gtt"] = max(self.peak["model_gtt"], mg)
        if f:
            f.write(f"{t:.1f}\t{(vf or 0) // MiB}\t{(ra or 0) // MiB}\t{mv // MiB}\t{mg // MiB}\t{(ram or 0) // MiB}\n")
            f.flush()

    def run(self):
        t0 = time.monotonic()
        last_log = last_dev = 0.0
        f = None
        try:                                    # the log is a nice-to-have: watching goes on without it
            f = open(os.path.join(self.out, "watch.tsv"), "w")
            f.write("t\tvram_free_MiB\tram_avail_MiB\tmodel_vram_MiB\tmodel_gtt_MiB\tmodel_ram_MiB\n")
        except OSError:
            pass
        while not self.stop_flag.is_set():
            now = time.monotonic()
            loading = now - t0 < LOAD_SECONDS
            dev_due = now - last_dev >= (0.1 if loading else 1.0)          # which card is the model on?
            if dev_due:
                last_dev = now
            vf = ra = None
            try:
                if self.reason:
                    with self._lock:
                        graceful_wait = self._graceful_killing
                    if graceful_wait:
                        if self.short() and not self.fenced.gone():
                            with self._lock:
                                self._graceful_killing = False
                            self.fenced.kill(signal.SIGKILL)
                    elif not self.fenced.gone():
                        self.fenced.kill(signal.SIGKILL)                    # until it's really gone
                else:
                    vf, ra = self.check(now, dev_due)
            except Exception as ex:                                         # can't check: don't guess, stop it
                _trace()
                try:
                    self.kill(f"the watchdog couldn't check the model ({type(ex).__name__}: {ex}); stopped to be safe",
                              kind="emergency_error")
                except Exception:
                    _trace()
            self.beat = time.monotonic()
            if now - last_log >= 0.5:                                       # logged twice a second
                last_log = now
                try:
                    self.note(f, now - t0, vf, ra)
                except Exception:
                    pass
            self.stop_flag.wait(0.1 if (loading or self.evict_pending is not None) else 0.25)
        if f:
            f.close()


def card_fields(on_card, card=None, backend=None):
    """Which card and engine backend a run used, for calibration.jsonl: plan.learned_overhead learns per card."""
    card = (card or sysmem.dgpu()) if on_card else None
    if not card:
        return {}
    info = engine.for_device(card, backend=backend) if backend else engine.for_device(card)
    return {"pci": card.pci, "backend": info.get("backend")}


def wait_watched(fenced, wd, every=0.5, interrupted=None):
    """Wait for the model to end; if the watchdog stops watching (its thread died or hangs), stop the model:
    nothing may run unwatched. Returns the exit code."""
    while True:
        if interrupted and interrupted():
            wd.kill("you pressed Ctrl+C", graceful=True)
            interrupted = None
        try:
            return fenced.wait(timeout=every)
        except subprocess.TimeoutExpired:
            pass
        if not wd.healthy():
            try:
                wd.kill("the watchdog stopped watching the model" if not wd.is_alive() else
                        "the watchdog stopped answering (no check finished for a few seconds)")
            except Exception:
                traceback.print_exc()           # tried again in half a second


def build_plan(a, for_run, card=None):
    """card: the card to plan for (default: the one lodger chooses now)."""
    pretend = a.pretend_vram_free is not None or a.pretend_ram_avail is not None
    if for_run and pretend:
        sys.exit("--pretend-* is for 'plan' only: a real run always uses the real free memory.")
    why_off = None
    card = card or sysmem.dgpu()
    allowed = a.allow_gpu
    if not a.cpu_only and not pretend:
        if for_run and not allowed and sys.stdin.isatty():
            allowed = input("Use the graphics card? [y/N] ").strip().lower() == "y"
        if for_run or allowed:
            why_off = gpu_blockers(allowed, card)
        else:
            b = router_coming()
            print("(note: this plan assumes the graphics card is allowed; a real run needs --allow-gpu"
                  + (f", and now: {b}" if b else "") + ")\n")
    return planner.make(
        a.model, target_ctx=a.ctx, min_ctx=a.min_ctx, cpu_only=a.cpu_only, leave_gpu=a.leave_gpu * MiB,
        vram_free=None if a.pretend_vram_free is None else a.pretend_vram_free * MiB,
        ram_avail=None if a.pretend_ram_avail is None else a.pretend_ram_avail * MiB,
        threads=a.threads, why_gpu_off=why_off, card=card, extra=getattr(a, "extra", ()),
        device_check=bool(allowed and not why_off and not pretend and not a.cpu_only))   # a "y" at the question counts too


def model_spec(model):
    """(file, settings that change memory, ctx or None) for MODEL: a file, or a model's name (or alias) in models.toml."""
    from . import catalog
    if os.path.isfile(model):
        return model, [], None
    try:
        models, _ = catalog.load()
    except (OSError, ValueError) as ex:
        sys.exit(f"{model}: no such file, and {catalog.CONFIG} can't be read ({ex})")
    resolved = model
    if resolved not in models:
        try:
            aliases = catalog.load_aliases()
        except (OSError, ValueError):
            aliases = {}
        target = catalog.resolve_alias(resolved, aliases, models=models)
        if target is not None:
            resolved = target
    if resolved not in models:
        sys.exit(f"{model}: no such file, and no model by that name in {catalog.CONFIG} "
                 f"(names there: {', '.join(sorted(models)) or 'none'})")
    e = models[resolved]
    if e.skip:
        sys.exit(f"{resolved} is not served: {e.skip}")
    return e.path, e.planning_args(), getattr(e, "ctx", None)


def model_arg(model):
    """(file, settings that change memory) for MODEL: a file, or a model's name in models.toml (its memory
    settings there, such as a q8_0 context cache, are planned and used)."""
    path, extra, _ = model_spec(model)
    return path, extra


def do_run(a):
    for line in fence.reap_orphans():           # a model a crashed lodger left running holds memory, unwatched
        print(f"(cleaned up: {line})")
    card = sysmem.dgpu()        # one card for the plan, the command and the watchdog
    p = build_plan(a, True, card)
    cmd, env = llama_cmd(p, a, card) if not p["refuse"] else (None, None)
    show(p, cmd, env)
    if p["refuse"]:
        return 2
    if p["ngl"] and not a.cpu_only:
        # last look right before starting: if another app took memory while we planned, replan against live VRAM
        live_vram = sysmem.vram_free(card)
        if p.get("shared_memory"):
            mem = sysmem.meminfo()
            ram_keep = max(planner.RAM_KEEP_FREE_MIN, int(mem["MemTotal"] * planner.RAM_KEEP_FREE_FRAC))
            ram_budget = mem["MemAvailable"] - ram_keep
            co = card.carveout() if hasattr(card, "carveout") else None
            carve = (min(max(0, live_vram), max(0, co.get("free", 0)))
                     if isinstance(co, dict) and co.get("total", 0) >= gpu.CARVEOUT_MIN else 0)
            live_vram = carve + max(0, min(live_vram - carve, ram_budget))
        drop = p["vram_free"] - live_vram
        if drop > 256 * MiB:
            print(f"\n{drop // MiB} MiB of graphics memory was taken while planning: replanning for what is free now.")
            why_off = card_trouble(card) or router_coming()
            try:
                p2 = planner.make(
                    a.model, target_ctx=a.ctx, min_ctx=a.min_ctx, cpu_only=False,
                    leave_gpu=a.leave_gpu * MiB, threads=a.threads, why_gpu_off=why_off,
                    card=card, extra=getattr(a, "extra", ()), device_check=not why_off,
                )
            except (Exception, SystemExit):
                p2 = None
            if not p2 or p2.get("refuse"):
                print("\nReplanning on the graphics card failed: running on the processor instead.")
                p = planner.make(
                    a.model, target_ctx=a.ctx, min_ctx=a.min_ctx, cpu_only=True,
                    leave_gpu=a.leave_gpu * MiB, threads=a.threads,
                    card=card, extra=getattr(a, "extra", ()), device_check=False,
                )
            else:
                p = p2
            cmd, env = llama_cmd(p, a, card) if not p["refuse"] else (None, None)
            show(p, cmd, env)
            if p["refuse"]:
                return 2
    name = re.sub(r"[^A-Za-z0-9.]+", "-", p["name"] or "model")[:40]
    out = os.path.join(RUNS, time.strftime("%Y-%m-%d-%H%M%S") + "-run-" + name)
    os.makedirs(out)
    props = unit_props(p, a.runtime)
    interactive = a.prompt is None
    kind, why = fence.mode()
    if not fence.hard_cap():
        print(f"\n(fence: {why})")
    with open(os.path.join(out, "plan.json"), "w") as f:
        json.dump({**p, "cmd": cmd, "env": env, "cgroup": props, "fence": kind}, f, indent=1)

    t0 = time.monotonic()
    if interactive:
        o = e = None
        fenced = fence.Fenced(cmd, env, props, stdin=None, pty=True, name=f"lodger-{os.getpid()}")
    else:
        o, e = open(os.path.join(out, "output.txt"), "w"), open(os.path.join(out, "log.txt"), "w")
        fenced = fence.Fenced(cmd, env, props, stdout=o, stderr=e, name=f"lodger-{os.getpid()}")
    try:
        has_cpu_weights = (
            not p["ngl"]
            or p.get("n_cpu_moe", 0) > 0
            or p.get("n_cpu_ffn", 0) > 0
            or (p.get("layers", 0) > 0 and p.get("ngl_layers", p.get("layers", 0)) < p.get("layers", 0))
        )
        wd = Watchdog(
            fenced, bool(p["ngl"]), out,
            log=None if interactive else os.path.join(out, "log.txt"),
            keep=p["keep"], card=card,
            cpu_weights=p.get("ram_weights", 0) if has_cpu_weights else 0,
            ngl=p.get("ngl"),
            ngl_layers=p.get("ngl_layers"),
            n_layer=p.get("layers", 0),
            n_cpu_moe=p.get("n_cpu_moe", 0),
            n_cpu_ffn=p.get("n_cpu_ffn", 0),
        )
        wd.start()
    except BaseException:                       # never leave the model running without its watchdog
        fenced.stop()
        raise
    sigint = False

    def on_sigint(*_):
        nonlocal sigint
        sigint = True

    prev_sigint = signal.signal(signal.SIGINT, on_sigint)
    try:
        rc = wait_watched(fenced, wd, every=0.2, interrupted=lambda: sigint)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
    if sigint and not wd.reason:
        wd.reason = "you pressed Ctrl+C"
    secs = time.monotonic() - t0
    wd.stop_flag.set()
    wd.join()
    fenced.stop() if fenced.pids() else fenced.close()
    for fh in (o, e):
        if fh:
            fh.close()

    speed, text = None, ""
    if not interactive:
        text = open(os.path.join(out, "output.txt"), errors="ignore").read()
        log = open(os.path.join(out, "log.txt"), errors="ignore").read()
        speed = [l.strip() for l in (text + log).splitlines() if "t/s" in l][-3:]
        answer = text[text.find("\n> ") + 1:] if "\n> " in text else text
        print("\n--- answer ---\n" + "\n".join(l for l in answer.strip().splitlines() if "t/s" not in l and l != "Exiting...").strip())
        if speed:
            print("--- speed ---\n" + "\n".join(speed))
    res = {
        "exit": rc, "seconds": round(secs, 1), "stopped_by_watchdog": wd.reason,
        "model_vram_peak": wd.peak["model_vram"], "model_gtt_peak": wd.peak["model_gtt"],
        "model_ram_peak": wd.peak["cgroup_ram"],
        "vram_free_lowest": wd.low["vram_free"], "ram_avail_lowest": wd.low["ram_avail"], "speed": speed,
    }
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    # learn: what we planned vs what it really used (a run stopped while loading hasn't shown its full use)
    loaded = (rc == 0 and not wd.reason) or (bool(wd.reason) and (secs > LOAD_SECONDS or (not interactive and "\n> " in text)))
    gpu_real = (wd.peak["model_vram"] + wd.peak["model_gtt"]) if (card and card.integrated) else wd.peak["model_vram"]
    with open(os.path.join(RUNS, "calibration.jsonl"), "a") as f:
        f.write(json.dumps({"time": time.strftime("%F %T"), "model": p["name"], "ngl": p["ngl"],
                            "n_cpu_moe": p["n_cpu_moe"], "ctx": p["ctx"],
                            "gpu_est": p["gpu_est"], "llama_gpu_est": p.get("llama_gpu_est"),
                            "beside_llama": p.get("beside_llama", 0),
                            "proj_work_est": p.get("proj_work_est", 0),
                            "gpu_real": (gpu_real or None) if (p["ngl"] and loaded) else None,
                            "ram_anon_est": p["ram_anon_est"], "ram_cap": p["ram_cap"],
                            "ram_real_peak": wd.peak["cgroup_ram"], "exit": rc, "stopped": wd.reason,
                            "run": os.path.basename(out), **card_fields(p["ngl"], card)}) + "\n")
    lo_v = wd.low["vram_free"]
    print(f"\nexit {rc} after {secs:.0f} s"
          + (f"; STOPPED: {wd.reason}" if wd.reason else "")
          + f". Model used at most {wd.peak['model_vram'] // MiB} MiB VRAM (planned {p['gpu_est'] // MiB}),"
          f" {wd.peak['cgroup_ram'] // MiB} MiB RAM incl. cached weights (fence {p['ram_cap'] // MiB})."
          + (f" Lowest free VRAM {lo_v // MiB} MiB," if lo_v is not None else "")
          + f" lowest free RAM {(wd.low['ram_avail'] or 0) // MiB} MiB.\nLogs: {out}")
    return 0 if rc == 0 and not wd.reason else 1


def main(argv):
    ap = argparse.ArgumentParser(prog="lodger", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["plan", "run"])
    ap.add_argument("model", help="a .gguf file, or a model's name in models.toml")
    ap.add_argument("--ctx", type=int, help="context length to aim for (words/tokens; default: automatic)")
    ap.add_argument("--min-ctx", type=int, default=planner.MIN_CTX)
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--allow-gpu", action="store_true", help="the graphics card may be used")
    ap.add_argument("--leave-gpu", type=int, default=0, metavar="MiB", help="extra graphics memory to leave free")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--pretend-vram-free", type=int, metavar="MiB", help="plan only: pretend this much VRAM is free")
    ap.add_argument("--pretend-ram-avail", type=int, metavar="MiB", help="plan only: pretend this much RAM is available")
    ap.add_argument("--prompt")
    ap.add_argument("-n", type=int, default=256, help="most words to write for --prompt")
    ap.add_argument("--think", action="store_true", help="let the model reason before answering")
    ap.add_argument("--runtime", type=int, help="stop after this many seconds")
    a = ap.parse_args(argv)
    a.model, a.extra, model_ctx = model_spec(a.model)
    if a.ctx is None:
        a.ctx = model_ctx
    for opt, v in (("--ctx", a.ctx), ("--min-ctx", a.min_ctx)):
        if v is not None and v < planner.SMALLEST_CTX:
            ap.error(f"{opt} must be at least {planner.SMALLEST_CTX} words")
    if a.leave_gpu < 0 or (a.threads is not None and a.threads < 1):
        ap.error("--leave-gpu can't be negative, and --threads must be at least 1")
    if a.action == "plan":
        p = build_plan(a, False)
        cmd, env = llama_cmd(p, a) if not p["refuse"] else (None, None)
        show(p, cmd, env)
        return 2 if p["refuse"] else 0
    return do_run(a)
