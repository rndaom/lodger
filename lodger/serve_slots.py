"""KV slot teleportation, /dev/shm tmpfs tiering, quota enforcement, and dead-PID reaping for lodger serve."""
import contextlib
import hashlib
import http.client
import json
import os
import re
import shutil
import tempfile
import threading
import weakref


def _s():
    from . import serve
    return serve


def _unpack_slot(saved):
    """Accept both legacy 3-tuples (fname, path, ctx) and 5-tuples (fname, path, ctx, ctk, ctv)."""
    if len(saved) >= 5:
        return saved[0], saved[1], saved[2], saved[3], saved[4]
    return saved[0], saved[1], saved[2], None, None


def _slot_tag(name):
    """Collision-resistant filename tag for a model name (sanitized prefix + short sha256 digest)."""
    raw = str(name or "model")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-")[:40] or "model"
    digest = hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:8]
    return f"{safe}-{digest}"


def _slot_filename(kind, name):
    """Per-model unique KV slot filename for `kind` ('move', 'switch', 'idle', 'grow')."""
    return f"{kind}-{_slot_tag(name)}.bin"


def _cleanup_shm_dir(path):
    if path:
        with contextlib.suppress(OSError):
            shutil.rmtree(path, ignore_errors=True)


def _resolve_shm_paths(shm):
    """Return (check_path, logical_path) for `shm`, honoring host.ROOT when targeting /dev/shm."""
    s = _s()
    h = s.host
    if h.ROOT and not shm.startswith(h.ROOT) and (shm == "/dev/shm" or shm.startswith("/dev/")):
        return h.path(shm), os.path.normpath(shm)
    return shm, os.path.normpath(os.path.realpath(shm))


def _is_tmpfs_dir(shm):
    """Verify `shm` exists, is writable, and is mounted on tmpfs or ramfs. Returns (ok, check_path)."""
    if not shm:
        return False, None
    s = _s()
    check_path, logical_path = _resolve_shm_paths(shm)
    if not os.path.isdir(check_path) or not os.access(check_path, os.W_OK | os.X_OK):
        return False, check_path
    fstype = s.doctor._mount_fs_type(logical_path)
    return fstype in ("tmpfs", "ramfs"), check_path


def reap_orphan_shm():
    """Remove leftover /dev/shm/lodger-<uid>-<pid>-* directories whose owning lodger process is dead."""
    s = _s()
    shm = s.SHM_DIR
    if not shm:
        return []
    check_path, _ = _resolve_shm_paths(shm)
    if not os.path.isdir(check_path):
        return []
    uid = s.os.getuid()
    pat = re.compile(rf"^lodger-{uid}-([1-9][0-9]*)-[A-Za-z0-9_-]+$")
    my_pid = s.os.getpid()
    removed = []
    with contextlib.suppress(OSError):
        for name in sorted(os.listdir(check_path)):
            m = pat.match(name)
            if not m:
                continue
            pid = int(m.group(1))
            if pid == my_pid or s.lodger_alive(pid):
                continue
            path = os.path.join(check_path, name)
            if os.path.islink(path) or not os.path.isdir(path):
                continue
            _cleanup_shm_dir(path)
            if not os.path.exists(path):
                removed.append(path)
    return removed


class SlotManagerMixin:
    """Hot (/dev/shm tmpfs) and warm (disk) KV slot management mixed into Lodger."""

    @staticmethod
    def _slot_filename(kind, name):
        return _slot_filename(kind, name)

    def _init_slot_dir(self):
        """Prefer a private /dev/shm tmpfs directory for fast KV slot teleportation, falling back to disk."""
        s = _s()
        shm = s.SHM_DIR
        ok_tmpfs, check_path = _is_tmpfs_dir(shm)
        if ok_tmpfs and check_path:
            try:
                st = s.os.statvfs(check_path)
                if st.f_bavail * st.f_frsize >= s.SHM_MIN_FREE:
                    prefix = f"lodger-{s.os.getuid()}-{s.os.getpid()}-"
                    root = tempfile.mkdtemp(prefix=prefix, dir=check_path)
                    try:
                        hot = os.path.join(root, "slots")
                        os.mkdir(hot, 0o700)
                        with contextlib.suppress(OSError):
                            os.chmod(root, 0o700)
                            os.chmod(hot, 0o700)
                    except OSError:
                        _cleanup_shm_dir(root)
                        raise
                    self._shm_root = root
                    self._slot_dir_is_tmpfs = True
                    self._shm_finalizer = weakref.finalize(self, _cleanup_shm_dir, root)
                    return hot
            except OSError:
                pass
        os.makedirs(self.warm_slot_dir, mode=0o700, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(self.warm_slot_dir, 0o700)
        return self.warm_slot_dir

    @staticmethod
    def _slot_timeout(e):
        plan = getattr(e, "plan", None) or {}
        entry = getattr(e, "entry", None)
        ctx = plan.get("ctx") or (getattr(entry, "ctx", None) if entry else None) or 4096
        return max(15.0, min(60.0, ctx / 2048.0))

    @staticmethod
    def _get_slot0(e, timeout=0.5):
        s = _s()
        if not getattr(e, "port", None) or not e.alive():
            return None
        c = None
        try:
            c = http.client.HTTPConnection(s.HOST, e.port, timeout=timeout)
            auth = e.auth() if callable(getattr(e, "auth", None)) else {}
            c.request("GET", "/slots", headers=auth)
            r = c.getresponse()
            raw = r.read()
            if r.status != 200:
                return None
            obj = json.loads(raw)
            if isinstance(obj, list) and obj:
                slot = next((sl for sl in obj if isinstance(sl, dict) and sl.get("id") == 0), obj[0])
                return slot if isinstance(slot, dict) else None
            return obj if isinstance(obj, dict) else None
        except (OSError, http.client.HTTPException, ValueError):
            return None
        finally:
            if c:
                c.close()

    @staticmethod
    def _slot_dict_has_tokens(slot):
        if not isinstance(slot, dict):
            return False
        if slot.get("is_processing"):
            return True
        saw_indicator = False
        token_keys = ("n_past", "n_decoded", "tokens_cached", "n_tokens", "cache_tokens")
        for k in token_keys:
            if k in slot:
                saw_indicator = True
                v = slot[k]
                if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                    return True
        if "next_token" in slot:
            saw_indicator = True
            nt = slot["next_token"]
            if isinstance(nt, list):
                for item in nt:
                    if isinstance(item, dict):
                        for k in token_keys:
                            v = item.get(k)
                            if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                                return True
        if "id_task" in slot:
            saw_indicator = True
            v = slot["id_task"]
            if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
                return True
        if "state" in slot:
            saw_indicator = True
            v = slot["state"]
            if isinstance(v, int) and not isinstance(v, bool) and v > 0:
                return True
        return not saw_indicator

    def _slot_has_tokens(self, e):
        """True if engine `e`'s slot 0 is processing or holds cached KV tokens (or /slots is unavailable)."""
        if not e or (callable(getattr(e, "alive", None)) and not e.alive()):
            return False
        slot = self._get_slot0(e)
        return self._slot_dict_has_tokens(slot) if slot is not None else True

    def _wait_slot_idle(self, e, timeout=1.0):
        """Poll GET /slots every 20 ms until slot 0 reports is_processing == False (or timeout expires)."""
        s = _s()
        deadline = s.time.monotonic() + max(0.0, timeout)
        while True:
            if not e.alive():
                return False
            rem = deadline - s.time.monotonic()
            slot = self._get_slot0(e, timeout=min(0.5, max(0.05, rem)))
            if slot is None:
                return False
            if not slot.get("is_processing"):
                return True
            rem = deadline - s.time.monotonic()
            if rem <= 0:
                return False
            s.time.sleep(min(0.02, rem))

    def _slot_action(self, e, action, filename, timeout=None):
        s = _s()
        slot_dir = getattr(self, "slot_dir", None)
        if not slot_dir or not getattr(e, "port", None) or not e.alive():
            return False
        if timeout is None:
            timeout = self._slot_timeout(e)
        c = None
        try:
            c = http.client.HTTPConnection(s.HOST, e.port, timeout=timeout)
            c.request("POST", f"/slots/0?action={action}", json.dumps({"filename": filename}),
                      {"Content-Type": "application/json", **e.auth()})
            r = c.getresponse()
            r.read()
            return r.status == 200
        except (OSError, http.client.HTTPException, ValueError):
            return False
        finally:
            if c:
                c.close()

    def _get_slot_lock(self):
        lock = getattr(self, "_slot_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._slot_lock = lock
        return lock

    def _tmpfs_has_room(self):
        """True if available RAM and /dev/shm free space allow writing a hot tmpfs KV slot."""
        s = _s()
        if s.sysmem.meminfo().get("MemAvailable", s.SLOT_RAM_PRESSURE) < s.SLOT_RAM_PRESSURE:
            return False
        try:
            st = s.os.statvfs(self.slot_dir)
        except OSError:
            return False
        return st.f_bavail * st.f_frsize >= 256 * s.MiB

    def _enforce_warm_slot_quota_locked(self, keep_files=()):
        """(Under _slot_lock.) Keep warm disk slot directory bounded under self.max_warm_slot_bytes (LRU)."""
        s = _s()
        warm_dir = getattr(self, "warm_slot_dir", None)
        if not warm_dir or not os.path.isdir(warm_dir):
            return
        slot_dir = getattr(self, "slot_dir", None)
        if warm_dir == slot_dir:
            return
        keep = {os.path.basename(f) for f in keep_files if f}
        entries = []
        total = 0
        with contextlib.suppress(OSError):
            with os.scandir(warm_dir) as it:
                for ent in it:
                    if not ent.is_file(follow_symlinks=False):
                        continue
                    try:
                        st = ent.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    total += st.st_size
                    entries.append((st.st_mtime, st.st_size, ent.name, ent.path))
        cap = getattr(self, "max_warm_slot_bytes", 4 * s.GiB)
        if total <= cap:
            return
        entries.sort()  # oldest first (LRU)
        for _, sz, name, path in entries:
            if name in keep:
                continue
            if total <= cap:
                break
            with contextlib.suppress(OSError):
                os.remove(path)
            hot_p = os.path.join(slot_dir, name) if slot_dir else None
            if not (hot_p and os.path.isfile(hot_p)):
                self._forget_slot_filename_locked(name)
            total -= sz

    def _demote_slot_file_locked(self, filename):
        """(Under _slot_lock.) Move a slot file from /dev/shm hot tier to the warm disk tier."""
        if not getattr(self, "_slot_dir_is_tmpfs", False) or not filename:
            return False
        base = os.path.basename(filename)
        hot_p = os.path.join(self.slot_dir, base)
        if not os.path.isfile(hot_p):
            return False
        warm_dir = getattr(self, "warm_slot_dir", None)
        if not warm_dir or warm_dir == self.slot_dir:
            return False
        try:
            os.makedirs(warm_dir, mode=0o700, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(warm_dir, 0o700)
            shutil.move(hot_p, os.path.join(warm_dir, base))
            self._enforce_warm_slot_quota_locked(keep_files=(base,))
            return True
        except OSError:
            with contextlib.suppress(OSError):
                os.remove(hot_p)
            return False

    def _demote_slot_file(self, filename):
        """Move a slot file from /dev/shm hot tier to the warm disk tier so sleeping/pressure frees RAM."""
        with self._get_slot_lock():
            return self._demote_slot_file_locked(filename)

    def _promote_slot_file_locked(self, filename):
        """(Under _slot_lock.) Copy a warm disk-tier slot file back into /dev/shm before restore."""
        if not filename:
            return False
        s = _s()
        base = os.path.basename(filename)
        slot_dir = getattr(self, "slot_dir", None)
        hot_p = os.path.join(slot_dir, base) if slot_dir else None
        if hot_p and os.path.isfile(hot_p):
            return True
        if not getattr(self, "_slot_dir_is_tmpfs", False):
            return False
        warm_dir = getattr(self, "warm_slot_dir", None)
        if not warm_dir or warm_dir == slot_dir:
            return False
        warm_p = os.path.join(warm_dir, base)
        if not os.path.isfile(warm_p):
            return False
        if s.sysmem.meminfo().get("MemAvailable", s.SLOT_RAM_PRESSURE) < s.SLOT_RAM_PRESSURE:
            return False
        try:
            size = os.path.getsize(warm_p)
            cap = getattr(self, "max_slot_bytes", 4 * s.GiB)
            if size > cap:
                return False
            st = s.os.statvfs(slot_dir)
            if st.f_bavail * st.f_frsize < size + 256 * s.MiB:
                self._enforce_slot_quota_locked(demote_all=True)
                st = s.os.statvfs(slot_dir)
                if st.f_bavail * st.f_frsize < size + 256 * s.MiB:
                    return False
            shutil.copy2(warm_p, hot_p)
            self._enforce_slot_quota_locked(keep_files=(base,))
            return True
        except OSError:
            if hot_p:
                with contextlib.suppress(OSError):
                    os.remove(hot_p)
            return False

    def _promote_slot_file(self, filename):
        """Copy a warm disk-tier slot file back into /dev/shm before asking llama-server to restore it."""
        with self._get_slot_lock():
            return self._promote_slot_file_locked(filename)

    def _enforce_slot_quota_locked(self, keep_files=(), demote_all=False, allow_warm_io=True):
        """(Under _slot_lock.) Keep hot slot directory under self.max_slot_bytes (and demote/evict on RAM pressure)."""
        s = _s()
        slot_dir = getattr(self, "slot_dir", None)
        if not slot_dir or not os.path.isdir(slot_dir):
            return
        keep = {os.path.basename(f) for f in keep_files if f}
        entries = []
        total = 0
        with contextlib.suppress(OSError):
            with os.scandir(slot_dir) as it:
                for ent in it:
                    if not ent.is_file(follow_symlinks=False):
                        continue
                    try:
                        st = ent.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    total += st.st_size
                    entries.append((st.st_mtime, st.st_size, ent.name, ent.path))
        cap = getattr(self, "max_slot_bytes", 4 * s.GiB)
        if not demote_all and total <= cap:
            if allow_warm_io:
                self._enforce_warm_slot_quota_locked(keep_files=keep)
            return
        entries.sort()  # oldest first (LRU)
        for _, sz, name, path in entries:
            if name in keep and not demote_all:
                continue
            if not demote_all and total <= cap:
                break
            if demote_all and getattr(self, "_slot_dir_is_tmpfs", False):
                if not self._demote_slot_file_locked(name):
                    with contextlib.suppress(OSError):
                        os.remove(path)
                    self._forget_slot_filename_locked(name)
            else:
                if allow_warm_io:
                    self._remove_slot_file_locked(name)
                else:
                    with contextlib.suppress(OSError):
                        os.remove(path)
                    self._queue_warm_remove_locked(name)
                self._forget_slot_filename_locked(name)
            total -= sz
        if allow_warm_io:
            self._enforce_warm_slot_quota_locked(keep_files=keep)

    def _enforce_slot_quota(self, keep_files=(), demote_all=False):
        """Keep hot slot directory under self.max_slot_bytes (and demote/evict on RAM pressure)."""
        with self._get_slot_lock():
            self._enforce_slot_quota_locked(keep_files=keep_files, demote_all=demote_all)

    def _queue_warm_remove_locked(self, filename):
        if not filename:
            return
        q = getattr(self, "_deferred_warm_remove", None)
        if q is None:
            q = set()
            self._deferred_warm_remove = q
        q.add(os.path.basename(filename))

    def _queue_demote_locked(self, filename, oversized=False):
        if not filename:
            return
        q = getattr(self, "_deferred_demote", None)
        if q is None:
            q = {}
            self._deferred_demote = q
        base = os.path.basename(filename)
        q[base] = bool(q.get(base) or oversized)

    def _flush_deferred_slot_demotions(self):
        """Complete any disk demotions / stale warm cleanups deferred during an urgent soft-evict."""
        with self._get_slot_lock():
            warm_rm = getattr(self, "_deferred_warm_remove", None)
            if warm_rm:
                warm_dir = getattr(self, "warm_slot_dir", None)
                slot_dir = getattr(self, "slot_dir", None)
                for base in list(warm_rm):
                    if warm_dir and warm_dir != slot_dir:
                        with contextlib.suppress(OSError):
                            os.remove(os.path.join(warm_dir, base))
                warm_rm.clear()
            demotes = getattr(self, "_deferred_demote", None)
            if demotes:
                slot_dir = getattr(self, "slot_dir", None)
                for base, oversized in list(demotes.items()):
                    hot_p = os.path.join(slot_dir, base) if slot_dir else None
                    if hot_p and os.path.isfile(hot_p):
                        moved = self._demote_slot_file_locked(base)
                        if not moved and (oversized or os.path.isfile(hot_p)):
                            with contextlib.suppress(OSError):
                                os.remove(hot_p)
                            self._forget_slot_filename_locked(base)
                demotes.clear()
            self._enforce_slot_quota_locked(allow_warm_io=True)

    def _forget_slot_filename_locked(self, filename):
        base = os.path.basename(filename)
        saved = getattr(self, "saved_slots", None)
        if not saved:
            return
        for k in [name for name, val in saved.items() if os.path.basename(_unpack_slot(val)[0]) == base]:
            saved.pop(k, None)

    def _forget_slot_filename(self, filename):
        with self._get_slot_lock():
            self._forget_slot_filename_locked(filename)

    def _save_slot(self, e, filename, record=True, demote=False, timeout=None, check_idle=False,
                   urgent=False, deadline=None):
        """Save engine `e`'s slot 0 to `filename`; skips confirmed-empty or still-processing slots.
        When `urgent=True`, keeps total latency strictly bounded and defers any disk demotion
        (`shutil.move`) until after VRAM has been released."""
        s = _s()
        if not e or not e.alive():
            return False
        if urgent and deadline is None:
            budget = min(timeout, 2.2) if timeout is not None else 2.2
            deadline = s.time.monotonic() + max(0.0, budget)
        get_t = 0.5
        if deadline is not None:
            rem = deadline - s.time.monotonic()
            if rem <= 0.05:
                return False
            get_t = min(0.4, max(0.05, rem))
        slot = self._get_slot0(e, timeout=get_t)
        if slot is not None:
            if check_idle and slot.get("is_processing"):
                return False
            if not self._slot_dict_has_tokens(slot):
                return False
        is_tmpfs = bool(getattr(self, "_slot_dir_is_tmpfs", False))
        if is_tmpfs and not self._tmpfs_has_room():
            if urgent:
                return False
            self._enforce_slot_quota(demote_all=True)
            if not self._tmpfs_has_room():
                return False
        act_timeout = timeout
        if deadline is not None:
            rem = deadline - s.time.monotonic()
            if rem <= 0.05:
                return False
            act_timeout = min(act_timeout, rem) if act_timeout is not None else rem
        ok = (self._slot_action(e, "save", filename) if act_timeout is None
              else self._slot_action(e, "save", filename, timeout=act_timeout))
        if not ok:
            with self._get_slot_lock():
                if urgent:
                    slot_dir = getattr(self, "slot_dir", None)
                    if slot_dir:
                        with contextlib.suppress(OSError):
                            os.remove(os.path.join(slot_dir, os.path.basename(filename)))
                    self._queue_warm_remove_locked(filename)
                else:
                    self._remove_slot_file_locked(filename)
                self._forget_slot_filename_locked(filename)
            return False
        with self._get_slot_lock():
            base = os.path.basename(filename)
            slot_dir = getattr(self, "slot_dir", None)
            warm_dir = getattr(self, "warm_slot_dir", None)
            hot_p = os.path.join(slot_dir, base) if slot_dir else None
            oversized = False
            if is_tmpfs and hot_p:
                with contextlib.suppress(OSError):
                    if os.path.isfile(hot_p) and os.path.getsize(hot_p) > getattr(self, "max_slot_bytes", 4 * s.GiB):
                        oversized = True
            prev_fname = None
            if record:
                prev_saved = self.saved_slots.get(e.entry.name)
                if prev_saved:
                    prev_fname = _unpack_slot(prev_saved)[0]
                plan = getattr(e, "plan", None) or {}
                old_path = plan.get("model") or e.entry.path
                old_ctx = plan.get("ctx") or e.entry.ctx
                old_ctk = plan.get("cache_type_k") or s._entry_flag(e.entry, "--cache-type-k") or "f16"
                old_ctv = plan.get("cache_type_v") or s._entry_flag(e.entry, "--cache-type-v") or "f16"
                self.saved_slots[e.entry.name] = (filename, old_path, old_ctx, old_ctk, old_ctv)
            # Clean up overwritten previous slot file for the same model so it never leaks
            if prev_fname and os.path.basename(prev_fname) != base:
                if urgent:
                    if slot_dir:
                        with contextlib.suppress(OSError):
                            os.remove(os.path.join(slot_dir, os.path.basename(prev_fname)))
                    self._queue_warm_remove_locked(prev_fname)
                else:
                    self._remove_slot_file_locked(prev_fname)
            # Remove stale warm copy of the same filename when keeping hot
            if is_tmpfs and warm_dir and warm_dir != slot_dir and not (demote or oversized):
                if urgent:
                    self._queue_warm_remove_locked(base)
                else:
                    with contextlib.suppress(OSError):
                        os.remove(os.path.join(warm_dir, base))
            if demote or oversized:
                if urgent:
                    # Never block VRAM release on synchronous disk shutil.move; flush after e.stop().
                    self._queue_demote_locked(base, oversized=oversized)
                else:
                    moved = self._demote_slot_file_locked(filename)
                    if oversized and not moved:
                        if hot_p:
                            with contextlib.suppress(OSError):
                                os.remove(hot_p)
                        self._forget_slot_filename_locked(filename)
                        return False
                    if demote and not moved and hot_p and os.path.isfile(hot_p):
                        with contextlib.suppress(OSError):
                            os.remove(hot_p)
                        self._forget_slot_filename_locked(filename)
                        return False
            keep = (filename,) if (urgent or not (demote or oversized)) else ()
            self._enforce_slot_quota_locked(keep_files=keep, allow_warm_io=not urgent)
            self.slot_saves = getattr(self, "slot_saves", 0) + 1
        return True

    def _restore_slot(self, e, filename):
        s = _s()
        if not self._promote_slot_file(filename):
            return False
        t0 = s.time.monotonic()
        ok = self._slot_action(e, "restore", filename)
        if ok:
            with self._get_slot_lock():
                self.slot_restores = getattr(self, "slot_restores", 0) + 1
                self.slot_restore_ms_last = round((s.time.monotonic() - t0) * 1000.0, 1)
        return ok

    def _remove_slot_file_locked(self, filename):
        if not filename:
            return
        base = os.path.basename(filename)
        dirs = {d for d in (getattr(self, "slot_dir", None), getattr(self, "warm_slot_dir", None)) if d}
        for d in dirs:
            with contextlib.suppress(OSError):
                os.remove(os.path.join(d, base))

    def _remove_slot_file(self, filename):
        with self._get_slot_lock():
            self._remove_slot_file_locked(filename)

    def _clear_slots(self, name=None):
        with self._get_slot_lock():
            saved = getattr(self, "saved_slots", None)
            if name is not None:
                if saved and name in saved:
                    fname = _unpack_slot(saved.pop(name))[0]
                    self._remove_slot_file_locked(fname)
                return
            if saved:
                saved.clear()
            for attr in ("_deferred_demote", "_deferred_warm_remove"):
                col = getattr(self, attr, None)
                if col is not None:
                    col.clear()
            dirs = {d for d in (getattr(self, "slot_dir", None), getattr(self, "warm_slot_dir", None)) if d}
            for d in dirs:
                with contextlib.suppress(OSError):
                    for fn in os.listdir(d):
                        with contextlib.suppress(OSError):
                            os.remove(os.path.join(d, fn))

    def _save_idle_slot(self, e):
        """Save slot 0 before sleeping/unloading and demote it out of /dev/shm so sleep holds zero RAM."""
        if not e or not e.alive() or e.entry.skip:
            return False
        if e.entry is not self.models.get(e.entry.name):
            return False
        old_path = (getattr(e, "plan", None) or {}).get("model") or e.entry.path
        if old_path != e.entry.path:
            return False
        return self._save_slot(e, _slot_filename("idle", e.entry.name), record=True, demote=True)

    def _evict_save_slot(self, e, filename=None, save_timeout=2.0, wait_idle=True, urgent=False):
        """Cancel active upstream requests, wait briefly for slot 0 idle, and snapshot KV cache."""
        s = _s()
        if not e or not e.alive() or e.entry.skip:
            return False
        old_path = (getattr(e, "plan", None) or {}).get("model") or e.entry.path
        if old_path != e.entry.path:
            return False
        if not filename:
            filename = _slot_filename("move", e.entry.name)
        deadline = (s.time.monotonic() + min(save_timeout, 2.2)) if urgent else None
        abort = getattr(e, "abort_active_conns", None)
        if callable(abort):
            abort()
        if wait_idle and getattr(e, "port", None):
            idle_t = 0.5
            if deadline is not None:
                idle_t = min(0.4, max(0.0, deadline - s.time.monotonic()))
            if idle_t > 0:
                self._wait_slot_idle(e, timeout=idle_t)
        if deadline is not None:
            rem = deadline - s.time.monotonic()
            if rem <= 0.05:
                return False
            return self._save_slot(e, filename, record=True, timeout=rem, check_idle=wait_idle,
                                   urgent=True, deadline=deadline)
        return self._save_slot(e, filename, record=True, timeout=save_timeout, check_idle=wait_idle)
