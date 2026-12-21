"""Stdlib-only opaque-box E2E harness for lodger (Tiers 1-4).

Provides:
- IsolatedEnv: temporary HOME/XDG/LODGER_* workspace, sitecustomize VFS + NVML + HTTP
  overlay, 4 hardware profile builders + sysroot mutators, GGUF v3 / mmproj / LoRA /
  split model writers, config/catalog writers, fake llama.cpp tools, and system shims.
- run_cli: subprocess runner for bin/lodger.
- ServeProcess: live `lodger serve` process manager with readiness and teardown.
- http_json / http_sse / http_ndjson / http_raw / allocate_port: stdlib HTTP/socket clients.
"""
from __future__ import annotations

import contextlib
import errno
import fcntl
import http.client
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
BIN_LODGER = REPO_ROOT / "bin" / "lodger"
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"

PROFILES = ("desktop-amd", "laptop-nvidia", "laptop-apu", "desktop-arc")
SHIM_NAMES = (
    "systemctl",
    "systemd-run",
    "setpriv",
    "ldd",
    "gio",
    "pgrep",
    "journalctl",
    "coredumpctl",
    "pi",
    "uwsm-app",
    "steam",
)

_CLEAR_ENV_KEYS = (
    "LODGER_API_KEY",
    "LODGER_KILL_VRAM_FREE_MIB",
    "LODGER_KILL_RAM_AVAIL_MIB",
    "LODGER_BUSY_FRAC",
    "LODGER_E2E_HTTP_MAP",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
    "GGML_VK_VISIBLE_DEVICES",
    "MESA_VK_DEVICE_SELECT",
    "MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE",
    "DRI_PRIME",
    "VK_ICD_FILENAMES",
    "VK_DRIVER_FILES",
    "VK_ADD_DRIVER_FILES",
    "VK_IMPLICIT_LAYER_PATH",
    "VK_ADD_IMPLICIT_LAYER_PATH",
    "VK_LOADER_DRIVERS_SELECT",
    "VK_LOADER_DRIVERS_DISABLE",
    "VK_LOADER_DEVICE_SELECT",
    "VK_LOADER_LAYERS_ENABLE",
    "VK_LOADER_LAYERS_DISABLE",
    "LLAMA_API_KEY",
    "GITHUB_TOKEN",
)

# GGUF tensor types: (block_elements, block_bytes)
_GGUF_TYPES: dict[int, tuple[int, int]] = {
    0: (1, 4),
    1: (1, 2),
    2: (32, 18),
    3: (32, 20),
    6: (32, 22),
    7: (32, 24),
    8: (32, 34),
    9: (32, 36),
    10: (256, 84),
    11: (256, 110),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    15: (256, 292),
    16: (256, 66),
    17: (256, 74),
    18: (256, 98),
    19: (256, 50),
    20: (32, 18),
    21: (256, 110),
    22: (256, 82),
    23: (256, 136),
    24: (1, 1),
    25: (1, 2),
    26: (1, 4),
    27: (1, 8),
    28: (1, 8),
    29: (256, 56),
    30: (1, 2),
    34: (256, 54),
    35: (256, 66),
    39: (32, 17),
    40: (64, 36),
    41: (128, 18),
    42: (64, 18),
}

_FILE_TYPE_BY_QUANT = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    8: 7,
    10: 10,
    12: 15,
    13: 17,
    14: 18,
    20: 25,
    23: 30,
    30: 32,
    39: 38,
}

_PROFILE_DEFAULTS: dict[str, dict[str, Any]] = {
    "desktop-amd": {
        "pci": "0000:03:00.0",
        "device_name": "Vulkan0",
        "device_desc": "AMD Radeon RX 7800 XT",
        "free_mib": 15000,
    },
    "laptop-nvidia": {
        "pci": "0000:01:00.0",
        "device_name": "CUDA0",
        "device_desc": "NVIDIA GeForce RTX 4060 Laptop GPU",
        "free_mib": 7500,
    },
    "laptop-apu": {
        "pci": "0000:c4:00.0",
        "device_name": "Vulkan0",
        "device_desc": "AMD Radeon Graphics",
        "free_mib": 12000,
    },
    "desktop-arc": {
        "pci": "0000:03:00.0",
        "device_name": "Vulkan0",
        "device_desc": "Intel Arc Graphics",
        "free_mib": 14000,
    },
}


def allocate_port(ipv6: bool = False) -> int:
    """Allocate a free ephemeral localhost port."""
    family = socket.AF_INET6 if ipv6 else socket.AF_INET
    addr = "::1" if ipv6 else "127.0.0.1"
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.bind((addr, 0))
        return int(sock.getsockname()[1])


def _toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return repr(val)
    if isinstance(val, str):
        return json.dumps(val)
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in val) + "]"
    raise TypeError(f"Unsupported TOML value: {val!r}")


def _dict_to_toml(data: dict[str, Any]) -> str:
    lines: list[str] = []
    tables: list[tuple[str, dict[str, Any]]] = []
    for key, val in data.items():
        if val is None:
            continue
        if isinstance(val, dict):
            tables.append((key, val))
        else:
            lines.append(f"{key} = {_toml_value(val)}")
    for tbl_name, tbl in tables:
        if lines:
            lines.append("")
        lines.append(f"[{tbl_name}]")
        for key, val in tbl.items():
            if val is not None:
                lines.append(f"{key} = {_toml_value(val)}")
    return "\n".join(lines) + "\n"


def _encode_gguf_kv(key: str, val: Any) -> bytes:
    kbytes = key.encode("utf-8")
    out = bytearray(struct.pack("<Q", len(kbytes)) + kbytes)
    if isinstance(val, bool):
        out += struct.pack("<I?", 7, val)
    elif isinstance(val, int):
        if 0 <= val < (1 << 32):
            out += struct.pack("<II", 4, val)
        elif -(1 << 31) <= val < (1 << 31):
            out += struct.pack("<Ii", 5, val)
        elif val >= 0:
            out += struct.pack("<IQ", 10, val)
        else:
            out += struct.pack("<Iq", 11, val)
    elif isinstance(val, float):
        out += struct.pack("<If", 6, val)
    elif isinstance(val, str):
        vbytes = val.encode("utf-8")
        out += struct.pack("<IQ", 8, len(vbytes)) + vbytes
    elif isinstance(val, (list, tuple)):
        if not val:
            out += struct.pack("<IIQ", 9, 4, 0)
        elif all(isinstance(x, bool) for x in val):
            out += struct.pack("<IIQ", 9, 7, len(val))
            for x in val:
                out += struct.pack("<?", x)
        elif all(isinstance(x, int) and not isinstance(x, bool) for x in val):
            out += struct.pack("<IIQ", 9, 4, len(val))
            for x in val:
                out += struct.pack("<I", x)
        elif all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in val):
            out += struct.pack("<IIQ", 9, 6, len(val))
            for x in val:
                out += struct.pack("<f", float(x))
        elif all(isinstance(x, str) for x in val):
            out += struct.pack("<IIQ", 9, 8, len(val))
            for x in val:
                xb = x.encode("utf-8")
                out += struct.pack("<Q", len(xb)) + xb
        else:
            raise TypeError(f"Unsupported GGUF array element types for {key}: {val!r}")
    else:
        raise TypeError(f"Unsupported GGUF KV value for {key}: {val!r}")
    return bytes(out)


def _tensor_nbytes(dims: Sequence[int], kind: int) -> int:
    n_elems = 1
    for d in dims:
        n_elems *= int(d)
    block_elems, block_bytes = _GGUF_TYPES.get(kind, (1, 4))
    if n_elems % block_elems == 0:
        return (n_elems // block_elems) * block_bytes
    return max(block_bytes, (n_elems * block_bytes + block_elems - 1) // block_elems)


def write_gguf_file(
    path: Path,
    kv: dict[str, Any],
    tensors: Sequence[tuple[str, Sequence[int], int]],
    align: int = 32,
) -> Path:
    """Write a sparse valid GGUF v3 file with ordered metadata and aligned tensors."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep general.* and non-tokenizer keys ahead of tokenizer.* so model.header() never misses them.
    ordered_kv: list[tuple[str, Any]] = []
    tok_kv: list[tuple[str, Any]] = []
    for k, v in kv.items():
        if k.startswith("tokenizer."):
            tok_kv.append((k, v))
        else:
            ordered_kv.append((k, v))
    all_kv = ordered_kv + tok_kv

    buf = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(all_kv)))
    for k, v in all_kv:
        buf += _encode_gguf_kv(k, v)

    offset = 0
    for name, dims, kind in tensors:
        nbytes = _tensor_nbytes(dims, kind)
        nb = name.encode("utf-8")
        buf += struct.pack("<Q", len(nb)) + nb
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", int(d))
        buf += struct.pack("<IQ", kind, offset)
        offset += ((nbytes + align - 1) // align) * align

    data_start = ((len(buf) + align - 1) // align) * align
    if data_start > len(buf):
        buf += b"\x00" * (data_start - len(buf))
    with open(path, "wb") as f:
        f.write(buf)
        f.truncate(data_start + offset)
    return path


_SITECUSTOMIZE_CODE = textwrap.dedent(
    """\
    import builtins
    import ctypes
    import io
    import json
    import os
    import socket
    import stat as _stat_mod
    import urllib.request

    _E2E_ROOT = os.environ.get("LODGER_E2E_ROOT", "")
    _E2E_SESSION = os.environ.get("LODGER_E2E_SESSION", "")
    _HTTP_MAP_RAW = os.environ.get("LODGER_E2E_HTTP_MAP", "")

    if _E2E_ROOT:
        _FAKE_ROOT = os.path.abspath(_E2E_ROOT)
        _SELF_PID = str(os.getpid())
        _MY_UID = os.getuid()

        _orig_open = builtins.open
        _orig_os_open = os.open
        _orig_stat = os.stat
        _orig_lstat = os.lstat
        _orig_listdir = os.listdir
        _orig_scandir = os.scandir
        _orig_readlink = os.readlink
        _orig_access = os.access
        _orig_mkdir = os.mkdir
        _orig_rmdir = os.rmdir
        _orig_remove = os.remove
        _orig_unlink = os.unlink
        _orig_replace = os.replace
        _orig_rename = os.rename
        _orig_cdll = ctypes.CDLL
        _orig_urlopen = urllib.request.urlopen

        _STRICT_PREFIXES = (
            "/sys",
            "/usr/share/vulkan",
            "/usr/local/share/vulkan",
            "/etc/vulkan",
            "/usr/share/hwdata",
            "/usr/share/misc",
        )

        def _lexists_orig(p):
            try:
                _orig_lstat(p)
                return True
            except OSError:
                return False

        def _exists_orig(p):
            try:
                _orig_stat(p)
                return True
            except OSError:
                return False

        def _norm_abs(path):
            if isinstance(path, int):
                return None, False
            raw = os.fspath(path)
            is_bytes = isinstance(raw, bytes)
            s = raw.decode("utf-8", "surrogateescape") if is_bytes else raw
            if not s.startswith("/"):
                return None, is_bytes
            norm = os.path.normpath(s)
            return norm, is_bytes

        def _ret_path(p, is_bytes):
            return p.encode("utf-8", "surrogateescape") if is_bytes else p

        def _is_strict(norm):
            for pref in _STRICT_PREFIXES:
                if norm == pref or norm.startswith(pref + "/"):
                    return True
            if _lexists_orig(_FAKE_ROOT + "/dev"):
                if norm in ("/dev/dri", "/dev/kfd") or norm.startswith("/dev/dri/") or norm.startswith("/dev/nvidia"):
                    return True
            return False

        def _is_session_pid(pid_str):
            if pid_str == _SELF_PID:
                return True
            if not _E2E_SESSION:
                return False
            try:
                st = _orig_stat(f"/proc/{pid_str}")
                if st.st_uid != _MY_UID:
                    return False
                with _orig_open(f"/proc/{pid_str}/environ", "rb") as f:
                    data = f.read()
                tag = ("LODGER_E2E_SESSION=" + _E2E_SESSION).encode("utf-8")
                return tag in data.split(b"\\x00")
            except OSError:
                return False

        def _resolve_read_path(norm):
            if _is_strict(norm):
                return _FAKE_ROOT + norm
            if norm == "/proc":
                return None
            if norm.startswith("/proc/"):
                parts = norm[6:].split("/")
                first = parts[0]
                if first.isdigit():
                    fake_p = _FAKE_ROOT + norm
                    if len(parts) == 2 and parts[1] in ("fd", "fdinfo"):
                        return None
                    if _lexists_orig(fake_p):
                        return fake_p
                    if _is_session_pid(first):
                        return norm
                    return fake_p
                if first == "self":
                    fake_p = _FAKE_ROOT + norm
                    return fake_p if _lexists_orig(fake_p) else norm
                if first == "net":
                    fake_p = _FAKE_ROOT + norm
                    return fake_p if _lexists_orig(fake_p) else norm
                return _FAKE_ROOT + norm
            return norm

        def _resolve_write_path(norm):
            if _is_strict(norm):
                return _FAKE_ROOT + norm
            if norm.startswith("/proc/"):
                parts = norm[6:].split("/")
                if parts[0].isdigit() and _is_session_pid(parts[0]) and not _lexists_orig(_FAKE_ROOT + norm):
                    return norm
                if parts[0] == "self" and not _lexists_orig(_FAKE_ROOT + norm):
                    return norm
                return _FAKE_ROOT + norm
            return norm

        def _proc_root_entries():
            names = set()
            fake_proc = _FAKE_ROOT + "/proc"
            if _lexists_orig(fake_proc):
                try:
                    for n in _orig_listdir(fake_proc):
                        names.add(n)
                except OSError:
                    pass
            try:
                for n in _orig_listdir("/proc"):
                    if n.isdigit() and _is_session_pid(n):
                        names.add(n)
            except OSError:
                pass
            return sorted(names)

        def _proc_fd_entries(norm, pid_str):
            names = set()
            fake_dir = _FAKE_ROOT + norm
            if _lexists_orig(fake_dir):
                try:
                    for n in _orig_listdir(fake_dir):
                        names.add(n)
                except OSError:
                    pass
            if _is_session_pid(pid_str):
                try:
                    for n in _orig_listdir(norm):
                        names.add(n)
                except OSError:
                    pass
            if not names and not _lexists_orig(fake_dir) and not _is_session_pid(pid_str):
                raise FileNotFoundError(2, "No such file or directory", norm)
            return sorted(names)

        class _VirtualDirEntry:
            def __init__(self, name, dir_norm):
                is_bytes = isinstance(name, bytes) or isinstance(dir_norm, bytes)
                name_s = name.decode("utf-8", "surrogateescape") if isinstance(name, bytes) else name
                dir_s = dir_norm.decode("utf-8", "surrogateescape") if isinstance(dir_norm, bytes) else dir_norm
                self._entry_full = dir_s + "/" + name_s if dir_s != "/" else "/" + name_s
                if is_bytes:
                    name_b = name if isinstance(name, bytes) else name_s.encode("utf-8", "surrogateescape")
                    dir_b = dir_norm if isinstance(dir_norm, bytes) else dir_s.encode("utf-8", "surrogateescape")
                    self.name = name_b
                    self.path = dir_b + b"/" + name_b if dir_b != b"/" else b"/" + name_b
                else:
                    self.name = name_s
                    self.path = self._entry_full

            def __fspath__(self):
                return self.path

            def _target(self):
                t = _resolve_read_path(self._entry_full)
                return t if t is not None else self._entry_full

            def stat(self, *, follow_symlinks=True):
                fn = _orig_stat if follow_symlinks else _orig_lstat
                return fn(self._target())

            def is_dir(self, *, follow_symlinks=True):
                try:
                    return _stat_mod.S_ISDIR(self.stat(follow_symlinks=follow_symlinks).st_mode)
                except OSError:
                    return False

            def is_file(self, *, follow_symlinks=True):
                try:
                    return _stat_mod.S_ISREG(self.stat(follow_symlinks=follow_symlinks).st_mode)
                except OSError:
                    return False

            def is_symlink(self):
                try:
                    return _stat_mod.S_ISLNK(_orig_lstat(self._target()).st_mode)
                except OSError:
                    return False

            def inode(self):
                return self.stat(follow_symlinks=False).st_ino

        class _VirtualScandir:
            def __init__(self, entries):
                self._entries = iter(entries)

            def __iter__(self):
                return self

            def __next__(self):
                return next(self._entries)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def close(self):
                pass

        def _hook_open(file, mode="r", *args, **kwargs):
            norm, is_bytes = _norm_abs(file)
            if norm is None:
                return _orig_open(file, mode, *args, **kwargs)
            writing = any(c in mode for c in ("w", "a", "x", "+"))
            mapped = _resolve_write_path(norm) if writing else _resolve_read_path(norm)
            if mapped is None:
                mapped = norm
            return _orig_open(_ret_path(mapped, is_bytes), mode, *args, **kwargs)

        def _hook_os_open(path, flags, mode=0o777, *, dir_fd=None):
            if dir_fd is not None:
                return _orig_os_open(path, flags, mode, dir_fd=dir_fd)
            norm, is_bytes = _norm_abs(path)
            if norm is None:
                return _orig_os_open(path, flags, mode)
            writing = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            mapped = _resolve_write_path(norm) if writing else _resolve_read_path(norm)
            if mapped is None:
                mapped = norm
            return _orig_os_open(_ret_path(mapped, is_bytes), flags, mode)

        def _hook_stat(path, *, dir_fd=None, follow_symlinks=True):
            if isinstance(path, int) or dir_fd is not None:
                return _orig_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)
            norm, is_bytes = _norm_abs(path)
            if norm is None:
                return _orig_stat(path, follow_symlinks=follow_symlinks)
            if norm == "/proc":
                return _orig_stat("/proc", follow_symlinks=follow_symlinks)
            if norm.startswith("/proc/"):
                parts = norm[6:].split("/")
                if len(parts) == 2 and parts[0].isdigit() and parts[1] in ("fd", "fdinfo"):
                    fake_d = _FAKE_ROOT + norm
                    if _lexists_orig(fake_d):
                        return _orig_stat(fake_d, follow_symlinks=follow_symlinks)
                    if _is_session_pid(parts[0]):
                        return _orig_stat(norm, follow_symlinks=follow_symlinks)
                    return _orig_stat(fake_d, follow_symlinks=follow_symlinks)
            mapped = _resolve_read_path(norm)
            return _orig_stat(_ret_path(mapped or norm, is_bytes), follow_symlinks=follow_symlinks)

        def _hook_lstat(path, *, dir_fd=None):
            if dir_fd is not None:
                return _orig_lstat(path, dir_fd=dir_fd)
            norm, is_bytes = _norm_abs(path)
            if norm is None:
                return _orig_lstat(path)
            if norm == "/proc":
                return _orig_lstat("/proc")
            if norm.startswith("/proc/"):
                parts = norm[6:].split("/")
                if len(parts) == 2 and parts[0].isdigit() and parts[1] in ("fd", "fdinfo"):
                    fake_d = _FAKE_ROOT + norm
                    if _lexists_orig(fake_d):
                        return _orig_lstat(fake_d)
                    if _is_session_pid(parts[0]):
                        return _orig_lstat(norm)
                    return _orig_lstat(fake_d)
            mapped = _resolve_read_path(norm)
            return _orig_lstat(_ret_path(mapped or norm, is_bytes))

        def _hook_listdir(path="."):
            if isinstance(path, int):
                return _orig_listdir(path)
            norm, is_bytes = _norm_abs(path)
            if norm is None:
                return _orig_listdir(path)
            if norm == "/proc":
                items = _proc_root_entries()
                return [x.encode("utf-8", "surrogateescape") for x in items] if is_bytes else items
            if norm.startswith("/proc/"):
                parts = norm[6:].split("/")
                if len(parts) == 2 and parts[0].isdigit() and parts[1] in ("fd", "fdinfo"):
                    items = _proc_fd_entries(norm, parts[0])
                    return [x.encode("utf-8", "surrogateescape") for x in items] if is_bytes else items
            mapped = _resolve_read_path(norm)
            return _orig_listdir(_ret_path(mapped or norm, is_bytes))

        def _hook_scandir(path="."):
            if isinstance(path, int):
                return _orig_scandir(path)
            norm, is_bytes = _norm_abs(path)
            if norm is None:
                return _orig_scandir(path)
            if norm == "/proc":
                items = _proc_root_entries()
                d_arg = _ret_path(norm, is_bytes)
                return _VirtualScandir([_VirtualDirEntry(_ret_path(n, is_bytes), d_arg) for n in items])
            if norm.startswith("/proc/"):
                parts = norm[6:].split("/")
                if len(parts) == 2 and parts[0].isdigit() and parts[1] in ("fd", "fdinfo"):
                    items = _proc_fd_entries(norm, parts[0])
                    d_arg = _ret_path(norm, is_bytes)
                    return _VirtualScandir([_VirtualDirEntry(_ret_path(n, is_bytes), d_arg) for n in items])
            mapped = _resolve_read_path(norm)
            if mapped and mapped != norm:
                raw_names = _orig_listdir(mapped)
                d_arg = _ret_path(norm, is_bytes)
                return _VirtualScandir([_VirtualDirEntry(_ret_path(n, is_bytes), d_arg) for n in raw_names])
            return _orig_scandir(path)

        def _hook_readlink(path, *, dir_fd=None):
            if dir_fd is not None:
                return _orig_readlink(path, dir_fd=dir_fd)
            norm, is_bytes = _norm_abs(path)
            if norm is None:
                return _orig_readlink(path)
            mapped = _resolve_read_path(norm)
            return _orig_readlink(_ret_path(mapped or norm, is_bytes))

        def _hook_access(path, mode, *, dir_fd=None, effective_ids=False, follow_symlinks=True):
            if isinstance(path, int) or dir_fd is not None:
                return _orig_access(path, mode, dir_fd=dir_fd, effective_ids=effective_ids, follow_symlinks=follow_symlinks)
            norm, is_bytes = _norm_abs(path)
            if norm is None:
                return _orig_access(path, mode, effective_ids=effective_ids, follow_symlinks=follow_symlinks)
            mapped = _resolve_read_path(norm)
            return _orig_access(_ret_path(mapped or norm, is_bytes), mode, effective_ids=effective_ids, follow_symlinks=follow_symlinks)

        def _hook_mkdir(path, mode=0o777, *, dir_fd=None):
            if dir_fd is not None:
                return _orig_mkdir(path, mode, dir_fd=dir_fd)
            norm, is_bytes = _norm_abs(path)
            if norm is None:
                return _orig_mkdir(path, mode)
            return _orig_mkdir(_ret_path(_resolve_write_path(norm), is_bytes), mode)

        def _hook_rmdir(path, *, dir_fd=None):
            if dir_fd is not None:
                return _orig_rmdir(path, dir_fd=dir_fd)
            norm, is_bytes = _norm_abs(path)
            if norm is None:
                return _orig_rmdir(path)
            return _orig_rmdir(_ret_path(_resolve_write_path(norm), is_bytes))

        def _hook_remove(path, *, dir_fd=None):
            if dir_fd is not None:
                return _orig_remove(path, dir_fd=dir_fd)
            norm, is_bytes = _norm_abs(path)
            if norm is None:
                return _orig_remove(path)
            return _orig_remove(_ret_path(_resolve_write_path(norm), is_bytes))

        def _hook_unlink(path, *, dir_fd=None):
            if dir_fd is not None:
                return _orig_unlink(path, dir_fd=dir_fd)
            norm, is_bytes = _norm_abs(path)
            if norm is None:
                return _orig_unlink(path)
            return _orig_unlink(_ret_path(_resolve_write_path(norm), is_bytes))

        def _hook_replace(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
            if src_dir_fd is not None or dst_dir_fd is not None:
                return _orig_replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
            sn, sb = _norm_abs(src)
            dn, db = _norm_abs(dst)
            s_out = _ret_path(_resolve_write_path(sn), sb) if sn else src
            d_out = _ret_path(_resolve_write_path(dn), db) if dn else dst
            return _orig_replace(s_out, d_out)

        def _hook_rename(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
            if src_dir_fd is not None or dst_dir_fd is not None:
                return _orig_rename(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
            sn, sb = _norm_abs(src)
            dn, db = _norm_abs(dst)
            s_out = _ret_path(_resolve_write_path(sn), sb) if sn else src
            d_out = _ret_path(_resolve_write_path(dn), db) if dn else dst
            return _orig_rename(s_out, d_out)

        builtins.open = _hook_open
        io.open = _hook_open
        os.open = _hook_os_open
        os.stat = _hook_stat
        os.lstat = _hook_lstat
        os.listdir = _hook_listdir
        os.scandir = _hook_scandir
        os.readlink = _hook_readlink
        os.access = _hook_access
        os.mkdir = _hook_mkdir
        os.rmdir = _hook_rmdir
        os.remove = _hook_remove
        os.unlink = _hook_unlink
        os.replace = _hook_replace
        os.rename = _hook_rename

        # ---- NVML CDLL shim ----
        class _NVMLMemory(ctypes.Structure):
            _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

        class _NVMLProcess(ctypes.Structure):
            _fields_ = [
                ("pid", ctypes.c_uint),
                ("usedGpuMemory", ctypes.c_ulonglong),
                ("gpuInstanceId", ctypes.c_uint),
                ("computeInstanceId", ctypes.c_uint),
            ]

        class _NVMLSample(ctypes.Structure):
            _fields_ = [
                ("pid", ctypes.c_uint),
                ("timeStamp", ctypes.c_ulonglong),
                ("smUtil", ctypes.c_uint),
                ("memUtil", ctypes.c_uint),
                ("encUtil", ctypes.c_uint),
                ("decUtil", ctypes.c_uint),
            ]

        class _NVMLUtil(ctypes.Structure):
            _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

        class _NVMLEventData(ctypes.Structure):
            _fields_ = [
                ("device", ctypes.c_void_p),
                ("eventType", ctypes.c_ulonglong),
                ("eventData", ctypes.c_ulonglong),
                ("gpuInstanceId", ctypes.c_uint),
                ("computeInstanceId", ctypes.c_uint),
            ]

        class _FakeNVMLCDLL:
            def __init__(self):
                self._handles = {}
                self._initialized = False
                self._next_es = 0
                self._event_sets = {}
                self._xid_seen = {}
                state = self._state()
                if state.get("missing"):
                    raise OSError("libnvidia-ml.so.1: cannot open shared object file: No such file or directory")

            def _state(self):
                p = os.path.join(_FAKE_ROOT, "nvml_state.json")
                try:
                    with _orig_open(p, "r", encoding="utf-8") as f:
                        return json.load(f)
                except OSError:
                    return {"missing": True}
                except ValueError:
                    return {}

            def _dev_or_err(self, handle):
                if not self._initialized:
                    return None, None, 1
                h_val = handle.value if isinstance(handle, ctypes.c_void_p) else int(handle or 0)
                if not h_val:
                    return None, None, 2
                pci = self._handles.get(h_val)
                if not pci:
                    return None, None, 2
                devs = self._state().get("devices") or {}
                if pci not in devs:
                    return None, None, 6
                return pci, devs[pci], 0

            def _dev_entry(self, handle):
                pci, dev, err = self._dev_or_err(handle)
                if err:
                    return None, None
                return pci, dev

            def nvmlInit_v2(self):
                err = self._state().get("init_error")
                if err is not None:
                    self._initialized = False
                    return int(err)
                self._initialized = True
                return 0

            nvmlInit = nvmlInit_v2

            def nvmlShutdown(self):
                self._initialized = False
                self._handles.clear()
                self._event_sets.clear()
                self._xid_seen.clear()
                return 0

            def nvmlErrorString(self, rc):
                return f"NVML error {rc}".encode("utf-8")

            def nvmlDeviceGetCount_v2(self, count_ptr):
                if not self._initialized:
                    return 1
                devs = self._state().get("devices") or {}
                ctypes.cast(count_ptr, ctypes.POINTER(ctypes.c_uint))[0] = len(devs)
                return 0

            def nvmlDeviceGetHandleByIndex_v2(self, idx, handle_ptr):
                if not self._initialized:
                    return 1
                devs = sorted((self._state().get("devices") or {}).keys())
                i = idx.value if hasattr(idx, "value") else int(idx)
                if not (0 <= i < len(devs)):
                    return 6
                h_val = i + 1
                self._handles[h_val] = devs[i]
                ctypes.cast(handle_ptr, ctypes.POINTER(ctypes.c_void_p))[0] = h_val
                return 0

            def nvmlDeviceGetHandleByPciBusId_v2(self, pci_bytes, handle_ptr):
                if not self._initialized:
                    return 1
                pci = pci_bytes.decode("utf-8", "replace").strip().lower()
                devs = self._state().get("devices") or {}
                matched = None
                for i, k in enumerate(sorted(devs)):
                    if k.lower() == pci or k.lower().endswith(pci):
                        matched = (i + 1, k)
                        break
                if matched is None:
                    return 6
                h_val, real_pci = matched
                self._handles[h_val] = real_pci
                ctypes.cast(handle_ptr, ctypes.POINTER(ctypes.c_void_p))[0] = h_val
                return 0

            def nvmlDeviceGetMemoryInfo(self, handle, mem_ptr):
                _, dev, err = self._dev_or_err(handle)
                if err:
                    return err
                if dev.get("memory_error") is not None:
                    return int(dev["memory_error"])
                total = int(dev.get("total", 0))
                used = int(dev.get("used", 0))
                free = int(dev.get("free", max(0, total - used)))
                m = ctypes.cast(mem_ptr, ctypes.POINTER(_NVMLMemory)).contents
                m.total = total
                m.free = free
                m.used = used
                return 0

            nvmlDeviceGetMemoryInfo_v2 = nvmlDeviceGetMemoryInfo

            def _procs(self, handle, count_ptr, buf, kind):
                _, dev, err = self._dev_or_err(handle)
                if err:
                    return err
                if dev.get("procs_error") is not None:
                    return int(dev["procs_error"])
                if kind == "compute":
                    raw = dev.get("compute_procs") or {}
                else:
                    raw = dev.get("graphics_procs")
                    if raw is None:
                        raw = dev.get("procs") or {}
                items = [(int(pid), int(mem)) for pid, mem in raw.items()]
                n_ptr = ctypes.cast(count_ptr, ctypes.POINTER(ctypes.c_uint))
                if buf is None or n_ptr[0] < len(items):
                    n_ptr[0] = len(items)
                    return 0 if not items else 7
                n_ptr[0] = len(items)
                arr = ctypes.cast(buf, ctypes.POINTER(_NVMLProcess))
                for i, (pid, mem) in enumerate(items):
                    arr[i].pid = pid
                    arr[i].usedGpuMemory = mem
                    arr[i].gpuInstanceId = 0xFFFFFFFF
                    arr[i].computeInstanceId = 0xFFFFFFFF
                return 0

            def nvmlDeviceGetComputeRunningProcesses_v3(self, handle, count_ptr, buf):
                return self._procs(handle, count_ptr, buf, "compute")

            nvmlDeviceGetComputeRunningProcesses_v2 = nvmlDeviceGetComputeRunningProcesses_v3

            def nvmlDeviceGetGraphicsRunningProcesses_v3(self, handle, count_ptr, buf):
                return self._procs(handle, count_ptr, buf, "graphics")

            nvmlDeviceGetGraphicsRunningProcesses_v2 = nvmlDeviceGetGraphicsRunningProcesses_v3

            def nvmlDeviceGetProcessUtilization(self, handle, buf, count_ptr, since_us):
                _, dev, err = self._dev_or_err(handle)
                if err:
                    return err
                if dev.get("util_error") is not None:
                    if int(dev["util_error"]) == 7:
                        n_ptr = ctypes.cast(count_ptr, ctypes.POINTER(ctypes.c_uint))
                        n_ptr[0] = max(1, n_ptr[0])
                    return int(dev["util_error"])
                since = since_us.value if hasattr(since_us, "value") else int(since_us)
                samples = [s for s in (dev.get("samples") or []) if int(s[1]) > since]
                n_ptr = ctypes.cast(count_ptr, ctypes.POINTER(ctypes.c_uint))
                if not samples:
                    n_ptr[0] = 0
                    return 6
                if buf is None or n_ptr[0] < len(samples):
                    n_ptr[0] = len(samples)
                    return 7
                n_ptr[0] = len(samples)
                arr = ctypes.cast(buf, ctypes.POINTER(_NVMLSample))
                for i, s in enumerate(samples):
                    arr[i].pid = int(s[0])
                    arr[i].timeStamp = int(s[1])
                    arr[i].smUtil = int(s[2])
                    arr[i].memUtil = int(s[3]) if len(s) > 3 else 0
                    arr[i].encUtil = int(s[4]) if len(s) > 4 else 0
                    arr[i].decUtil = int(s[5]) if len(s) > 5 else 0
                return 0

            def nvmlDeviceGetTemperature(self, handle, sensor_type, temp_ptr):
                _, dev, err = self._dev_or_err(handle)
                if err:
                    return err
                if dev.get("temp_error") is not None:
                    return int(dev["temp_error"])
                if dev.get("temp_c") is None:
                    return 3
                ctypes.cast(temp_ptr, ctypes.POINTER(ctypes.c_uint))[0] = int(dev["temp_c"])
                return 0

            def nvmlDeviceGetTemperatureThreshold(self, handle, thresh_type, temp_ptr):
                _, dev, err = self._dev_or_err(handle)
                if err:
                    return err
                if dev.get("temp_error") is not None:
                    return int(dev["temp_error"])
                t_type = thresh_type.value if hasattr(thresh_type, "value") else int(thresh_type)
                if t_type == 0:
                    val = dev.get("temp_emergency_c")
                    if val is None:
                        return 3
                    ctypes.cast(temp_ptr, ctypes.POINTER(ctypes.c_uint))[0] = int(val)
                    return 0
                if t_type == 1 and dev.get("slowdown_error") is not None:
                    return int(dev["slowdown_error"])
                val = dev.get("temp_crit_c")
                if val is None:
                    return 3
                ctypes.cast(temp_ptr, ctypes.POINTER(ctypes.c_uint))[0] = int(val)
                return 0

            def nvmlEventSetCreate(self, set_ptr):
                if not self._initialized:
                    return 1
                state = self._state()
                if state.get("event_set_error") is not None:
                    return int(state["event_set_error"])
                self._next_es += 1
                es_id = self._next_es
                self._event_sets[es_id] = None
                ctypes.cast(set_ptr, ctypes.POINTER(ctypes.c_void_p))[0] = es_id
                return 0

            def nvmlDeviceRegisterEvents(self, handle, event_types, event_set):
                pci, dev, err = self._dev_or_err(handle)
                if err:
                    return err
                es_id = event_set.value if isinstance(event_set, ctypes.c_void_p) else int(event_set or 0)
                if es_id not in self._event_sets:
                    return 2
                if dev.get("register_events_error") is not None:
                    return int(dev["register_events_error"])
                h_val = handle.value if isinstance(handle, ctypes.c_void_p) else int(handle or 0)
                mask = event_types.value if hasattr(event_types, "value") else int(event_types)
                self._event_sets[es_id] = (pci, h_val, mask)
                return 0

            def nvmlEventSetWait_v2(self, event_set, data_ptr, timeout_ms):
                if not self._initialized:
                    return 1
                es_id = event_set.value if isinstance(event_set, ctypes.c_void_p) else int(event_set or 0)
                if es_id not in self._event_sets:
                    return 2
                entry = self._event_sets[es_id]
                if entry is None:
                    return 10
                pci, h_val, mask = entry
                devs = self._state().get("devices") or {}
                if pci not in devs:
                    return 6
                dev = devs[pci]
                if dev.get("xid_wait_error") is not None:
                    return int(dev["xid_wait_error"])
                xid_val = dev.get("xid_error")
                if not xid_val:
                    self._xid_seen.pop(es_id, None)
                    return 10
                token = (dev.get("xid_seq"), xid_val)
                if self._xid_seen.get(es_id) == token or not (mask & 0x8):
                    return 10
                self._xid_seen[es_id] = token
                ev = ctypes.cast(data_ptr, ctypes.POINTER(_NVMLEventData)).contents
                ev.device = h_val
                ev.eventType = 0x8
                ev.eventData = int(xid_val) if isinstance(xid_val, int) and not isinstance(xid_val, bool) else 79
                ev.gpuInstanceId = 0xFFFFFFFF
                ev.computeInstanceId = 0xFFFFFFFF
                return 0

            nvmlEventSetWait = nvmlEventSetWait_v2

            def nvmlEventSetFree(self, event_set):
                es_id = event_set.value if isinstance(event_set, ctypes.c_void_p) else int(event_set or 0)
                self._event_sets.pop(es_id, None)
                self._xid_seen.pop(es_id, None)
                return 0

            def nvmlDeviceGetUtilizationRates(self, handle, util_ptr):
                _, dev, err = self._dev_or_err(handle)
                if err:
                    return err
                u = ctypes.cast(util_ptr, ctypes.POINTER(_NVMLUtil)).contents
                u.gpu = int(dev.get("util_gpu", 0))
                u.memory = int(dev.get("util_mem", 0))
                return 0

            def nvmlDeviceGetClockInfo(self, handle, clock_type, clock_ptr):
                _, dev, err = self._dev_or_err(handle)
                if err:
                    return err
                ctypes.cast(clock_ptr, ctypes.POINTER(ctypes.c_uint))[0] = int(dev.get("clock_sm", 1500))
                return 0

            def nvmlDeviceGetCurrentClocksThrottleReasons(self, handle, reasons_ptr):
                _, dev, err = self._dev_or_err(handle)
                if err:
                    return err
                ctypes.cast(reasons_ptr, ctypes.POINTER(ctypes.c_ulonglong))[0] = int(dev.get("throttle_reasons", 0))
                return 0

        def _hook_cdll(name, *args, **kwargs):
            if name is not None:
                n_str = os.fsdecode(os.fspath(name)) if isinstance(name, (str, bytes, os.PathLike)) else ""
                if os.path.basename(n_str).startswith("libnvidia-ml"):
                    return _FakeNVMLCDLL()
            return _orig_cdll(name, *args, **kwargs)

        ctypes.CDLL = _hook_cdll
        if hasattr(ctypes.cdll, "_dlltype"):
            ctypes.cdll._dlltype = _hook_cdll
        else:
            ctypes.cdll = ctypes.LibraryLoader(_hook_cdll)

        if _HTTP_MAP_RAW:
            try:
                _http_map = json.loads(_HTTP_MAP_RAW)
            except ValueError:
                _http_map = {}

            def _rewrite_url(u):
                for pref, target in _http_map.items():
                    if u.startswith(pref):
                        return target.rstrip("/") + u[len(pref):]
                return u

            def _hook_urlopen(url, data=None, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, **kwargs):
                if isinstance(url, str):
                    url = _rewrite_url(url)
                elif isinstance(url, urllib.request.Request):
                    new_url = _rewrite_url(url.full_url)
                    if new_url != url.full_url:
                        url = urllib.request.Request(
                            new_url,
                            data=url.data,
                            headers=dict(url.header_items()),
                            method=url.get_method(),
                        )
                return _orig_urlopen(url, data=data, timeout=timeout, **kwargs)

            urllib.request.urlopen = _hook_urlopen
    """
)


_FAKE_LLAMA_SERVER_CODE = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import atexit
    import fcntl
    import http.server
    import json
    import os
    import signal
    import socket
    import sys
    import threading
    import time
    import urllib.parse

    STATE_DIR = os.environ.get("LODGER_FAKE_LLAMA_DIR", "")
    E2E_ROOT = os.environ.get("LODGER_E2E_ROOT", "")
    PID_FILE = os.path.join(STATE_DIR, "pids", str(os.getpid())) if STATE_DIR else ""

    def _cleanup_pid():
        if PID_FILE:
            try:
                os.remove(PID_FILE)
            except OSError:
                pass
        if E2E_ROOT:
            fd_dir = os.path.join(E2E_ROOT, "proc", str(os.getpid()))
            if os.path.isdir(fd_dir):
                import shutil
                shutil.rmtree(fd_dir, ignore_errors=True)

    def _register_pid():
        if PID_FILE:
            os.makedirs(os.path.dirname(PID_FILE), exist_ok=True)
            with open(PID_FILE, "w", encoding="utf-8") as f:
                f.write(str(os.getpid()))
        atexit.register(_cleanup_pid)
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    def _append_jsonl(filename, obj):
        if not STATE_DIR:
            return
        path = os.path.join(STATE_DIR, filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            f.write(json.dumps(obj) + "\\n")
            f.flush()
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def _pop_launch_scenario():
        if not STATE_DIR:
            return {}
        path = os.path.join(STATE_DIR, "llama_server_scenarios.json")
        if not os.path.exists(path):
            return {}
        with open(path, "r+", encoding="utf-8") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                data = json.load(f)
            except ValueError:
                data = []
            if isinstance(data, list) and data:
                sc = data.pop(0)
                f.seek(0)
                f.truncate()
                json.dump(data, f)
                f.flush()
                return sc if isinstance(sc, dict) else {}
            if isinstance(data, dict):
                return data
            return {}

    def _parse_args(argv):
        parsed = {"flags": [], "raw": list(argv)}
        i = 0
        while i < len(argv):
            a = argv[i]
            if a.startswith("-"):
                if "=" in a:
                    k, v = a.split("=", 1)
                    parsed[k] = v
                elif i + 1 < len(argv) and not argv[i + 1].startswith("-"):
                    parsed[a] = argv[i + 1]
                    i += 1
                else:
                    parsed["flags"].append(a)
                    parsed[a] = True
            i += 1
        return parsed

    def _read_api_key(path):
        if not path or not os.path.exists(path):
            return None
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s and not s.startswith("#"):
                    return s
        return None

    def _profile_meta():
        if not STATE_DIR:
            return {}
        p = os.path.join(STATE_DIR, "profile_meta.json")
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def _setup_fdinfo(sc):
        info = sc.get("fdinfo")
        if not info or not E2E_ROOT:
            return
        pid_dir = os.path.join(E2E_ROOT, "proc", str(os.getpid()))
        fd_num = str(info.get("fd", 900))
        os.makedirs(os.path.join(pid_dir, "fd"), exist_ok=True)
        os.makedirs(os.path.join(pid_dir, "fdinfo"), exist_ok=True)
        link_p = os.path.join(pid_dir, "fd", fd_num)
        if not os.path.lexists(link_p):
            os.symlink(info.get("dri_node", "/dev/dri/renderD128"), link_p)
        kv = info.get("kv") or {}
        with open(os.path.join(pid_dir, "fdinfo", fd_num), "w", encoding="utf-8") as f:
            for k, v in kv.items():
                f.write(f"{k}:\\t{v}\\n")

    _HELP_TEXT = (
        "usage: llama-server [options]\\n"
        "  -h, --help\\n"
        "  --version\\n"
        "  --host HOST\\n"
        "  --port PORT\\n"
        "  --api-key KEY\\n"
        "  --api-key-file FILE\\n"
        "  -m, --model FNAME\\n"
        "  -a, --alias STRING\\n"
        "  -c, --ctx-size N\\n"
        "  -t, --threads N\\n"
        "  -ngl, --n-gpu-layers N\\n"
        "  --device DEV\\n"
        "  --n-cpu-moe N, -ncmoe N\\n"
        "  --n-cpu-ffn N, -ncffn N\\n"
        "  --moe-cache-mib N\\n"
        "  --moe-cache-cpu-share F\\n"
        "  --load-mode MODE\\n"
        "  --mmap, --no-mmap, --mlock\\n"
        "  --repack, --no-repack\\n"
        "  --cache-reuse N\\n"
        "  --cache-ram N\\n"
        "  --slot-save-path PATH\\n"
        "  --slots, --metrics, --props\\n"
        "  --ctx-checkpoints N\\n"
        "  --cache-type-k TYPE, --cache-type-v TYPE\\n"
        "  -fa, --flash-attn\\n"
        "  --mmproj FNAME\\n"
        "  --mmproj-offload, --no-mmproj-offload\\n"
        "  --image-max-tokens N\\n"
        "  --spec-type TYPE\\n"
        "  --model-draft FNAME\\n"
        "  --spec-draft-ngl N\\n"
        "  --spec-draft-n-max N\\n"
        "  --spec-draft-type-k TYPE, --spec-draft-type-v TYPE\\n"
        "  --lora FNAME, --lora-scaled FNAME SCALE\\n"
        "  --fit MODE\\n"
        "  -ub, --ubatch-size N, -b, --batch-size N\\n"
        "  --swa-full\\n"
        "  --reasoning MODE\\n"
        "  --webui, --no-webui\\n"
        "  --models-dir DIR, --models-preset FILE\\n"
    )

    def _has_cli_flag(argv, names):
        i = 0
        while i < len(argv):
            a = argv[i]
            if a == "--":
                break
            if a in names:
                return True
            if a in ("-m", "--model", "-a", "--alias", "--api-key", "--api-key-file", "--slot-save-path", "--mmproj", "--model-draft"):
                i += 2
                continue
            i += 1
        return False

    def main():
        argv = sys.argv[1:]
        if _has_cli_flag(argv, ("--help", "-h")):
            sys.stdout.write(_HELP_TEXT)
            sys.stdout.flush()
            sys.exit(0)
        if _has_cli_flag(argv, ("--version",)):
            print("version: 9999 (fake-llama-server)", flush=True)
            sys.exit(0)
        _register_pid()
        parsed = _parse_args(argv)
        sc = _pop_launch_scenario()
        interesting_env = {
            k: v for k, v in os.environ.items()
            if k.startswith(("HIP_", "ROCR_", "CUDA_", "GGML_", "MESA_", "VK_", "DRI_", "HSA_", "LODGER_FENCE"))
        }
        _append_jsonl(
            "llama_server_calls.jsonl",
            {
                "pid": os.getpid(),
                "ts": time.time(),
                "argv": sys.argv[1:],
                "parsed": parsed,
                "env": interesting_env,
                "scenario": sc,
            },
        )
        for line in sc.get("stderr_lines") or []:
            print(line, file=sys.stderr, flush=True)

        dev_arg = parsed.get("--device", "")
        device_line = sc.get("device_line", "auto")
        if device_line == "auto" and dev_arg != "none":
            meta = _profile_meta()
            pci = meta.get("pci", "0000:03:00.0")
            dname = dev_arg or meta.get("device_name", "Vulkan0")
            ddesc = meta.get("device_desc", "Fake GPU")
            free_mib = meta.get("free_mib", 15000)
            print(f"load_backend: using device {dname} ({ddesc}) ({pci}) - {free_mib} MiB free", flush=True)
        elif isinstance(device_line, str) and device_line:
            print(device_line, flush=True)

        if sc.get("startup_exit_code"):
            sys.exit(int(sc["startup_exit_code"]))

        _setup_fdinfo(sc)
        api_key = _read_api_key(parsed.get("--api-key-file"))
        host = str(parsed.get("--host", "127.0.0.1"))
        port = int(parsed.get("--port", 8080))
        ctx = int(parsed.get("-c") or parsed.get("--ctx-size") or 4096)
        model_name = str(parsed.get("-a") or parsed.get("--alias") or "test-model")
        slot_dir = parsed.get("--slot-save-path")
        started = time.monotonic()
        health_delay = float(sc.get("health_delay_s", 0.0))

        # Build per-request response queue from scenario
        if isinstance(sc.get("responses"), list):
            resp_queue = list(sc["responses"])
        elif isinstance(sc.get("response"), dict):
            resp_queue = [dict(sc["response"])]
        elif any(k in sc for k in (
            "type", "text", "chunks", "drop_after_chunks", "first_token_delay_s",
            "header_delay_s", "post_header_delay_s", "tool_calls", "reasoning",
            "http_status", "error_body", "embeddings", "non_stream_json", "invalid_sse",
            "finish_reason", "usage", "timings", "input_tokens",
        )):
            resp_queue = [dict(sc)]
        else:
            resp_queue = []
        q_lock = threading.Lock()

        def next_response():
            with q_lock:
                if not resp_queue:
                    return {}
                if len(resp_queue) == 1 and resp_queue[0].get("repeat"):
                    return dict(resp_queue[0])
                return resp_queue.pop(0)

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def _send_json(self, status, obj):
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()

            def _read_body(self):
                n = int(self.headers.get("Content-Length") or 0)
                return self.rfile.read(n) if n > 0 else b""

            def _authorized(self):
                if not api_key:
                    return True
                auth = self.headers.get("Authorization") or ""
                return auth == f"Bearer {api_key}"

            def do_GET(self):
                parsed_url = urllib.parse.urlsplit(self.path)
                path = parsed_url.path
                if path == "/health":
                    if sc.get("health_status"):
                        return self._send_json(int(sc["health_status"]), {"status": "loading"})
                    if time.monotonic() - started < health_delay:
                        return self._send_json(503, {"status": "loading model"})
                    return self._send_json(200, {"status": "ok"})
                if not self._authorized():
                    return self._send_json(401, {"error": {"message": "Invalid API key", "type": "authentication_error", "code": 401}})
                _append_jsonl("llama_server_requests.jsonl", {
                    "pid": os.getpid(), "ts": time.time(), "method": "GET",
                    "path": path, "query": parsed_url.query, "body": None,
                })
                if path == "/props":
                    props = sc.get("props") or {
                        "default_generation_settings": {"n_ctx": ctx},
                        "total_slots": 1,
                        "model_path": parsed.get("-m") or parsed.get("--model") or "",
                    }
                    return self._send_json(200, props)
                if path == "/slots":
                    return self._send_json(200, [{"id": 0, "n_ctx": ctx, "is_processing": False}])
                return self._send_json(404, {"error": {"message": "not found"}})

            def do_POST(self):
                parsed_url = urllib.parse.urlsplit(self.path)
                path = parsed_url.path
                raw = self._read_body()
                try:
                    body = json.loads(raw.decode("utf-8")) if raw else {}
                except ValueError:
                    body = {"_raw": raw.decode("utf-8", "replace")}
                if not self._authorized():
                    return self._send_json(401, {"error": {"message": "Invalid API key", "type": "authentication_error", "code": 401}})
                _append_jsonl("llama_server_requests.jsonl", {
                    "pid": os.getpid(), "ts": time.time(), "method": "POST",
                    "path": path, "query": parsed_url.query, "body": body,
                })

                if path.startswith("/slots/"):
                    slot_id = int(path.rsplit("/", 1)[-1] or 0)
                    qs = urllib.parse.parse_qs(parsed_url.query)
                    action = (qs.get("action") or [""])[0]
                    fname = body.get("filename") or f"slot-{slot_id}.bin"
                    if sc.get("slot_save_fail"):
                        return self._send_json(500, {"error": {"message": "slot op failed"}})
                    if slot_dir:
                        os.makedirs(slot_dir, exist_ok=True)
                        spath = os.path.join(slot_dir, os.path.basename(fname))
                        if action == "save":
                            with open(spath, "w", encoding="utf-8") as sf:
                                json.dump({"slot": slot_id, "saved_at": time.time()}, sf)
                            return self._send_json(200, {"id_slot": slot_id, "filename": fname, "n_saved": 3, "n_written": 128})
                        if action == "restore":
                            if not os.path.exists(spath):
                                return self._send_json(404, {"error": {"message": "slot file not found"}})
                            return self._send_json(200, {"id_slot": slot_id, "filename": fname, "n_restored": 3, "n_read": 128})
                    return self._send_json(200, {"id_slot": slot_id, "filename": fname, "ok": True})

                util_cfg = (sc.get("utility_routes") or {}).get(path) or {}
                if util_cfg.get("http_status") and int(util_cfg["http_status"]) != 200:
                    return self._send_json(
                        int(util_cfg["http_status"]),
                        util_cfg.get("error_body") or {"error": {"message": "utility error"}},
                    )
                if path in (
                    "/v1/responses/input_tokens",
                    "/responses/input_tokens",
                    "/v1/messages/count_tokens",
                    "/v1/chat/completions/input_tokens",
                    "/chat/completions/input_tokens",
                ):
                    tok_val = util_cfg.get("input_tokens", sc.get("input_tokens", 12))
                    return self._send_json(200, {"input_tokens": int(tok_val)})
                if path == "/tokenize":
                    return self._send_json(200, {"tokens": util_cfg.get("tokens", sc.get("tokens", [1, 2, 3]))})
                if path == "/detokenize":
                    return self._send_json(200, {"content": util_cfg.get("text", util_cfg.get("content", "hello"))})
                if path == "/apply-template":
                    return self._send_json(200, {"prompt": util_cfg.get("prompt", sc.get("prompt", "User: hi\\nAssistant:"))})
                if path in ("/v1/rerank", "/rerank", "/v1/reranking", "/reranking"):
                    if "results" in util_cfg:
                        return self._send_json(200, {"results": util_cfg["results"]})
                    docs = body.get("documents") or []
                    return self._send_json(200, {"results": [{"index": i, "relevance_score": round(0.9 - i * 0.1, 3)} for i, _ in enumerate(docs)]})

                r = next_response()
                if path in ("/v1/embeddings", "/embeddings", "/embedding"):
                    if r.get("http_status") and int(r["http_status"]) != 200:
                        return self._send_json(int(r["http_status"]), r.get("error_body") or {"error": {"message": "embedding error"}})
                    vec = list(r.get("embeddings") or [0.1, 0.2, 0.3, 0.4])
                    dims = body.get("dimensions")
                    if isinstance(dims, int) and dims > 0:
                        vec = vec[:dims]
                    inp = body.get("input")
                    if inp is None and "content" in body:
                        inp = body["content"]
                    items = inp if isinstance(inp, list) else [inp or ""]
                    data = [{"object": "embedding", "index": i, "embedding": vec} for i, _ in enumerate(items)]
                    return self._send_json(200, {"object": "list", "data": data, "model": model_name, "usage": {"prompt_tokens": 4, "total_tokens": 4}})

                delay = float(r.get("first_token_delay_s") or r.get("header_delay_s") or 0.0)
                if delay > 0:
                    time.sleep(delay)

                if r.get("http_status") and int(r["http_status"]) != 200:
                    err = r.get("error_body") or {
                        "error": {"message": r.get("error_message", "fake error"), "type": "server_error", "code": int(r["http_status"])}
                    }
                    return self._send_json(int(r["http_status"]), err)

                def _nonstream_chat_payload():
                    tool_calls = r.get("tool_calls") or []
                    msg = {"role": "assistant", "content": r.get("text", "" if tool_calls else "hello")}
                    if tool_calls:
                        msg["tool_calls"] = [
                            {
                                "id": tc.get("id", f"call_{idx}"),
                                "type": "function",
                                "function": {"name": tc.get("name", "fn"), "arguments": tc.get("arguments", "{}")},
                            }
                            for idx, tc in enumerate(tool_calls)
                        ]
                    finish_reason = r.get("finish_reason", "tool_calls" if tool_calls else "stop")
                    return {
                        "id": "chatcmpl-fake-1",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": model_name,
                        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                        "usage": r.get("usage") or {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
                    }

                if r.get("non_stream_json"):
                    return self._send_json(200, _nonstream_chat_payload())

                stream = bool(body.get("stream", True))
                if not stream and path in ("/v1/chat/completions", "/chat/completions"):
                    return self._send_json(200, _nonstream_chat_payload())

                if path in ("/v1/completions", "/completions", "/completion", "/infill") and not stream:
                    text = r.get("text", "hello")
                    if path in ("/completion", "/infill"):
                        return self._send_json(200, {"content": text, "stop": True, "tokens_predicted": 1, "tokens_evaluated": 4})
                    return self._send_json(200, {
                        "id": "cmpl-fake-1", "object": "text_completion", "created": int(time.time()), "model": model_name,
                        "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
                    })

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                post_delay = float(r.get("post_header_delay_s") or 0.0)
                if post_delay > 0:
                    time.sleep(post_delay)

                if r.get("invalid_sse"):
                    self.wfile.write(b"data: {not-valid-json\\n\\n")
                    self.wfile.flush()
                    return

                if path == "/v1/messages":
                    self._stream_messages(r, model_name)
                elif path == "/v1/responses":
                    self._stream_responses(r, model_name)
                elif path in ("/completion", "/infill"):
                    self._stream_llama_completion(r)
                elif path in ("/v1/completions", "/completions"):
                    self._stream_openai_completion(r, model_name)
                else:
                    self._stream_chat(r, model_name)

            def _emit_sse(self, event_name, payload):
                if event_name:
                    msg = f"event: {event_name}\\ndata: {payload}\\n\\n".encode("utf-8")
                else:
                    msg = f"data: {payload}\\n\\n".encode("utf-8")
                self.wfile.write(msg)
                self.wfile.flush()

            def _maybe_drop(self, emitted, r):
                drop_after = r.get("drop_after_chunks")
                if drop_after is not None and emitted >= int(drop_after):
                    mode = r.get("drop_mode", "exit")
                    self.wfile.flush()
                    if mode == "socket":
                        try:
                            self.connection.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                        self.connection.close()
                        return True
                    _cleanup_pid()
                    os._exit(int(r.get("drop_exit_code", 1)))
                return False

            def _chunks_from(self, r):
                if isinstance(r.get("chunks"), list):
                    return list(r["chunks"])
                default_txt = "" if r.get("tool_calls") else "hello from fake llama"
                txt = r.get("text", default_txt)
                return [txt] if txt else []

            def _stream_chat(self, r, model_name):
                created = int(time.time())
                cid = r.get("id", "chatcmpl-fake-1")
                emitted = 0
                reasoning = r.get("reasoning")
                if reasoning:
                    r_chunks = reasoning if isinstance(reasoning, list) else [reasoning]
                    for piece in r_chunks:
                        self._emit_sse(None, json.dumps({
                            "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                            "choices": [{"index": 0, "delta": {"role": "assistant", "reasoning_content": piece}, "finish_reason": None}],
                        }))
                        emitted += 1
                        if self._maybe_drop(emitted, r):
                            return
                for piece in self._chunks_from(r):
                    delta = piece if isinstance(piece, dict) else {"role": "assistant", "content": piece}
                    self._emit_sse(None, json.dumps({
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }))
                    emitted += 1
                    if self._maybe_drop(emitted, r):
                        return
                tool_calls = r.get("tool_calls") or []
                for idx, tc in enumerate(tool_calls):
                    self._emit_sse(None, json.dumps({
                        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                        "choices": [{"index": 0, "delta": {"tool_calls": [
                            {"index": idx, "id": tc.get("id", f"call_{idx}"), "type": "function",
                             "function": {"name": tc.get("name", "fn"), "arguments": tc.get("arguments", "{}")}}
                        ]}, "finish_reason": None}],
                    }))
                    emitted += 1
                    if self._maybe_drop(emitted, r):
                        return
                finish_reason = r.get("finish_reason", "tool_calls" if tool_calls else "stop")
                usage = r.get("usage") or {"prompt_tokens": 10, "completion_tokens": max(1, emitted), "total_tokens": 10 + max(1, emitted)}
                final_obj = {
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    "usage": usage,
                }
                if r.get("timings"):
                    final_obj["timings"] = r["timings"]
                self._emit_sse(None, json.dumps(final_obj))
                self._emit_sse(None, "[DONE]")

            def _stream_messages(self, r, model_name):
                self._emit_sse("message_start", json.dumps({
                    "type": "message_start",
                    "message": {
                        "id": r.get("id", "msg_fake_1"), "type": "message", "role": "assistant",
                        "model": model_name, "content": [], "stop_reason": None, "stop_sequence": None,
                        "usage": {"input_tokens": 10, "output_tokens": 0},
                    },
                }))
                idx = 0
                emitted = 0
                reasoning = r.get("reasoning")
                if reasoning:
                    self._emit_sse("content_block_start", json.dumps({
                        "type": "content_block_start", "index": idx,
                        "content_block": {"type": "thinking", "thinking": ""},
                    }))
                    r_chunks = reasoning if isinstance(reasoning, list) else [reasoning]
                    for piece in r_chunks:
                        self._emit_sse("content_block_delta", json.dumps({
                            "type": "content_block_delta", "index": idx,
                            "delta": {"type": "thinking_delta", "thinking": piece},
                        }))
                        emitted += 1
                        if self._maybe_drop(emitted, r):
                            return
                    self._emit_sse("content_block_delta", json.dumps({
                        "type": "content_block_delta", "index": idx,
                        "delta": {"type": "signature_delta", "signature": "sig1"},
                    }))
                    self._emit_sse("content_block_stop", json.dumps({"type": "content_block_stop", "index": idx}))
                    idx += 1
                chunks = self._chunks_from(r)
                if chunks:
                    self._emit_sse("content_block_start", json.dumps({
                        "type": "content_block_start", "index": idx,
                        "content_block": {"type": "text", "text": ""},
                    }))
                    for piece in chunks:
                        txt = piece.get("content", "") if isinstance(piece, dict) else piece
                        self._emit_sse("content_block_delta", json.dumps({
                            "type": "content_block_delta", "index": idx,
                            "delta": {"type": "text_delta", "text": txt},
                        }))
                        emitted += 1
                        if self._maybe_drop(emitted, r):
                            return
                    self._emit_sse("content_block_stop", json.dumps({"type": "content_block_stop", "index": idx}))
                    idx += 1
                tool_calls = r.get("tool_calls") or []
                for tc in tool_calls:
                    self._emit_sse("content_block_start", json.dumps({
                        "type": "content_block_start", "index": idx,
                        "content_block": {"type": "tool_use", "id": tc.get("id", f"toolu_{idx}"), "name": tc.get("name", "fn"), "input": {}},
                    }))
                    arg_chunks = tc.get("arguments_chunks")
                    pieces = list(arg_chunks) if isinstance(arg_chunks, list) else [tc.get("arguments", "{}")]
                    for piece in pieces:
                        self._emit_sse("content_block_delta", json.dumps({
                            "type": "content_block_delta", "index": idx,
                            "delta": {"type": "input_json_delta", "partial_json": piece},
                        }))
                        emitted += 1
                        if self._maybe_drop(emitted, r):
                            return
                    self._emit_sse("content_block_stop", json.dumps({"type": "content_block_stop", "index": idx}))
                    idx += 1
                stop_reason = r.get("finish_reason", "tool_use" if tool_calls else "end_turn")
                self._emit_sse("message_delta", json.dumps({
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                    "usage": {"output_tokens": max(1, emitted)},
                }))
                self._emit_sse("message_stop", json.dumps({"type": "message_stop"}))

            def _stream_responses(self, r, model_name):
                seq = 0
                def next_seq():
                    nonlocal seq
                    s = seq
                    seq += 1
                    return s

                rid = r.get("id", "resp_fake_1")
                self._emit_sse("response.created", json.dumps({
                    "type": "response.created", "sequence_number": next_seq(),
                    "response": {"id": rid, "object": "response", "status": "in_progress", "model": model_name, "output": []},
                }))
                self._emit_sse("response.in_progress", json.dumps({
                    "type": "response.in_progress", "sequence_number": next_seq(),
                    "response": {"id": rid, "object": "response", "status": "in_progress", "model": model_name, "output": []},
                }))
                out_idx = 0
                emitted = 0
                output_items = []
                reasoning = r.get("reasoning")
                if reasoning:
                    r_id = "rs_fake_1"
                    r_item = {"id": r_id, "type": "reasoning", "status": "in_progress", "summary": [], "content": []}
                    self._emit_sse("response.output_item.added", json.dumps({
                        "type": "response.output_item.added", "sequence_number": next_seq(), "output_index": out_idx, "item": r_item,
                    }))
                    r_chunks = reasoning if isinstance(reasoning, list) else [reasoning]
                    r_full = ""
                    for piece in r_chunks:
                        r_full += piece
                        self._emit_sse("response.reasoning_text.delta", json.dumps({
                            "type": "response.reasoning_text.delta", "sequence_number": next_seq(),
                            "item_id": r_id, "output_index": out_idx, "content_index": 0, "delta": piece,
                        }))
                        emitted += 1
                        if self._maybe_drop(emitted, r):
                            return
                    done_r = {"id": r_id, "type": "reasoning", "status": "completed", "summary": [],
                              "content": [{"type": "reasoning_text", "text": r_full}]}
                    self._emit_sse("response.reasoning_text.done", json.dumps({
                        "type": "response.reasoning_text.done", "sequence_number": next_seq(),
                        "item_id": r_id, "output_index": out_idx, "content_index": 0, "text": r_full,
                    }))
                    self._emit_sse("response.output_item.done", json.dumps({
                        "type": "response.output_item.done", "sequence_number": next_seq(), "output_index": out_idx, "item": done_r,
                    }))
                    output_items.append(done_r)
                    out_idx += 1

                chunks = self._chunks_from(r)
                tool_calls = r.get("tool_calls") or []
                if chunks or (not reasoning and not tool_calls):
                    m_id = "msg_fake_1"
                    m_item = {"id": m_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []}
                    self._emit_sse("response.output_item.added", json.dumps({
                        "type": "response.output_item.added", "sequence_number": next_seq(), "output_index": out_idx, "item": m_item,
                    }))
                    self._emit_sse("response.content_part.added", json.dumps({
                        "type": "response.content_part.added", "sequence_number": next_seq(),
                        "item_id": m_id, "output_index": out_idx, "content_index": 0,
                        "part": {"type": "output_text", "annotations": [], "logprobs": [], "text": ""},
                    }))
                    m_full = ""
                    for piece in chunks:
                        txt = piece.get("content", "") if isinstance(piece, dict) else piece
                        m_full += txt
                        self._emit_sse("response.output_text.delta", json.dumps({
                            "type": "response.output_text.delta", "sequence_number": next_seq(),
                            "item_id": m_id, "output_index": out_idx, "content_index": 0, "delta": txt,
                        }))
                        emitted += 1
                        if self._maybe_drop(emitted, r):
                            return
                    part_done = {"type": "output_text", "annotations": [], "logprobs": [], "text": m_full}
                    self._emit_sse("response.output_text.done", json.dumps({
                        "type": "response.output_text.done", "sequence_number": next_seq(),
                        "item_id": m_id, "output_index": out_idx, "content_index": 0, "text": m_full,
                    }))
                    self._emit_sse("response.content_part.done", json.dumps({
                        "type": "response.content_part.done", "sequence_number": next_seq(),
                        "item_id": m_id, "output_index": out_idx, "content_index": 0, "part": part_done,
                    }))
                    done_m = {"id": m_id, "type": "message", "status": "completed", "role": "assistant", "content": [part_done]}
                    self._emit_sse("response.output_item.done", json.dumps({
                        "type": "response.output_item.done", "sequence_number": next_seq(), "output_index": out_idx, "item": done_m,
                    }))
                    output_items.append(done_m)
                    out_idx += 1

                for tc_idx, tc in enumerate(tool_calls):
                    fc_id = tc.get("item_id") or f"fc_fake_{tc_idx}"
                    call_id = tc.get("call_id") or tc.get("id") or f"call_{tc_idx}"
                    fn_name = tc.get("name", "fn")
                    fc_item = {
                        "id": fc_id, "type": "function_call", "status": "in_progress",
                        "call_id": call_id, "name": fn_name, "arguments": "",
                    }
                    self._emit_sse("response.output_item.added", json.dumps({
                        "type": "response.output_item.added", "sequence_number": next_seq(), "output_index": out_idx, "item": fc_item,
                    }))
                    arg_chunks = tc.get("arguments_chunks")
                    pieces = list(arg_chunks) if isinstance(arg_chunks, list) else [tc.get("arguments", "{}")]
                    args_full = ""
                    for piece in pieces:
                        args_full += piece
                        self._emit_sse("response.function_call_arguments.delta", json.dumps({
                            "type": "response.function_call_arguments.delta", "sequence_number": next_seq(),
                            "item_id": fc_id, "output_index": out_idx, "delta": piece,
                        }))
                        emitted += 1
                        if self._maybe_drop(emitted, r):
                            return
                    self._emit_sse("response.function_call_arguments.done", json.dumps({
                        "type": "response.function_call_arguments.done", "sequence_number": next_seq(),
                        "item_id": fc_id, "output_index": out_idx, "arguments": args_full,
                    }))
                    done_fc = {
                        "id": fc_id, "type": "function_call", "status": "completed",
                        "call_id": call_id, "name": fn_name, "arguments": args_full,
                    }
                    self._emit_sse("response.output_item.done", json.dumps({
                        "type": "response.output_item.done", "sequence_number": next_seq(), "output_index": out_idx, "item": done_fc,
                    }))
                    output_items.append(done_fc)
                    out_idx += 1

                self._emit_sse("response.completed", json.dumps({
                    "type": "response.completed", "sequence_number": next_seq(),
                    "response": {
                        "id": rid, "object": "response", "status": "completed", "model": model_name,
                        "output": output_items,
                        "usage": {"input_tokens": 10, "output_tokens": max(1, emitted), "total_tokens": 10 + max(1, emitted)},
                    },
                }))

            def _stream_llama_completion(self, r):
                emitted = 0
                for piece in self._chunks_from(r):
                    txt = piece.get("content", "") if isinstance(piece, dict) else piece
                    self._emit_sse(None, json.dumps({"content": txt, "stop": False}))
                    emitted += 1
                    if self._maybe_drop(emitted, r):
                        return
                self._emit_sse(None, json.dumps({
                    "content": "", "stop": True, "stop_type": "eos", "tokens_predicted": max(1, emitted), "tokens_evaluated": 4,
                }))

            def _stream_openai_completion(self, r, model_name):
                emitted = 0
                for piece in self._chunks_from(r):
                    txt = piece.get("content", "") if isinstance(piece, dict) else piece
                    self._emit_sse(None, json.dumps({
                        "id": "cmpl-fake-1", "object": "text_completion", "created": int(time.time()), "model": model_name,
                        "choices": [{"index": 0, "text": txt, "finish_reason": None}],
                    }))
                    emitted += 1
                    if self._maybe_drop(emitted, r):
                        return
                self._emit_sse(None, json.dumps({
                    "id": "cmpl-fake-1", "object": "text_completion", "created": int(time.time()), "model": model_name,
                    "choices": [{"index": 0, "text": "", "finish_reason": "stop"}],
                }))
                self._emit_sse(None, "[DONE]")

        class Server(http.server.ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        httpd = Server((host, port), Handler)
        httpd.serve_forever()

    if __name__ == "__main__":
        main()
    """
)


_FAKE_FIT_PARAMS_CODE = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import fcntl
    import json
    import os
    import sys
    import time

    STATE_DIR = os.environ.get("LODGER_FAKE_LLAMA_DIR", "")

    def _append_jsonl(filename, obj):
        if not STATE_DIR:
            return
        path = os.path.join(STATE_DIR, filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            f.write(json.dumps(obj) + "\\n")
            f.flush()
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def _load_rules():
        if not STATE_DIR:
            return []
        p = os.path.join(STATE_DIR, "fit_params_script.json")
        if not os.path.exists(p):
            return []
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else [data] if isinstance(data, dict) else []
        except (OSError, ValueError):
            return []

    _HELP_TEXT = (
        "usage: llama-fit-params [options]\\n"
        "  -h, --help\\n"
        "  --version\\n"
        "  -m, --model FNAME\\n"
        "  -c, --ctx-size N\\n"
        "  -ngl, --n-gpu-layers N\\n"
        "  --device DEV, -dev DEV\\n"
        "  --fit-print MODE\\n"
        "  --n-cpu-moe N, -ncmoe N\\n"
        "  --n-cpu-ffn N, -ncffn N\\n"
        "  --load-mode MODE\\n"
        "  --mmap, --no-mmap, --mlock\\n"
        "  --cache-type-k TYPE, --cache-type-v TYPE\\n"
        "  -fa, --flash-attn\\n"
        "  --mmproj FNAME\\n"
        "  --mmproj-offload, --no-mmproj-offload\\n"
        "  -ub, --ubatch-size N, -b, --batch-size N\\n"
        "  --swa-full\\n"
    )

    def _has_cli_flag(argv, names):
        i = 0
        while i < len(argv):
            a = argv[i]
            if a == "--":
                break
            if a in names:
                return True
            if a in ("-m", "--model", "--mmproj", "--model-draft"):
                i += 2
                continue
            i += 1
        return False

    def main():
        argv = sys.argv[1:]
        if _has_cli_flag(argv, ("--help", "-h")):
            sys.stdout.write(_HELP_TEXT)
            sys.stdout.flush()
            sys.exit(0)
        if _has_cli_flag(argv, ("--version",)):
            print("version: 9999 (fake-llama-fit-params)", flush=True)
            sys.exit(0)
        dev = "Host"
        ctx = 4096
        ngl = "0"
        i = 0
        while i < len(argv):
            if argv[i] in ("--device", "-dev") and i + 1 < len(argv):
                dev = argv[i + 1]
                i += 2
                continue
            if argv[i] in ("-c", "--ctx-size") and i + 1 < len(argv):
                ctx = int(argv[i + 1])
                i += 2
                continue
            if argv[i] in ("-ngl", "--n-gpu-layers") and i + 1 < len(argv):
                ngl = argv[i + 1]
                i += 2
                continue
            i += 1
        prefix = "Host" if dev == "none" else dev
        interesting_env = {
            k: v for k, v in os.environ.items()
            if k.startswith(("HIP_", "ROCR_", "CUDA_", "GGML_", "MESA_", "VK_", "DRI_", "HSA_"))
        }
        _append_jsonl("fit_params_calls.jsonl", {
            "pid": os.getpid(), "ts": time.time(), "argv": argv,
            "device": dev, "ctx": ctx, "ngl": ngl, "env": interesting_env,
        })

        rule = {}
        for cand in _load_rules():
            if not isinstance(cand, dict):
                continue
            if cand.get("device") and cand["device"] not in (dev, prefix):
                continue
            if cand.get("ctx") is not None and int(cand["ctx"]) != ctx:
                continue
            if cand.get("ngl") is not None and str(cand["ngl"]) != str(ngl):
                continue
            if cand.get("contains") and cand["contains"] not in " ".join(argv):
                continue
            rule = cand
            break

        if rule.get("sleep_s"):
            time.sleep(float(rule["sleep_s"]))
        if rule.get("stderr"):
            print(rule["stderr"], file=sys.stderr, flush=True)
        if rule.get("stdout"):
            print(rule["stdout"], flush=True)
        elif not rule.get("omit_row"):
            model_mib = int(rule.get("model_mib", 512))
            if "context_mib" in rule:
                ctx_mib = int(rule["context_mib"])
            else:
                ctx_mib = max(16, ctx // 128)
            compute_mib = int(rule.get("compute_mib", 128))
            print(f"{prefix}  {model_mib}  {ctx_mib}  {compute_mib}", flush=True)
        sys.exit(int(rule.get("returncode", 0)))

    if __name__ == "__main__":
        main()
    """
)


_FAKE_LLAMA_CLI_CODE = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import fcntl
    import json
    import os
    import sys
    import time

    STATE_DIR = os.environ.get("LODGER_FAKE_LLAMA_DIR", "")

    _HELP_TEXT = (
        "usage: llama-cli [options]\\n"
        "  -h, --help\\n"
        "  --version\\n"
        "  -m, --model FNAME\\n"
        "  -c, --ctx-size N\\n"
        "  -t, --threads N\\n"
        "  -ngl, --n-gpu-layers N\\n"
        "  --device DEV\\n"
        "  -p, --prompt TEXT\\n"
        "  -n, --predict N\\n"
        "  --n-cpu-moe N, -ncmoe N\\n"
        "  --n-cpu-ffn N, -ncffn N\\n"
        "  --moe-cache-mib N\\n"
        "  --moe-cache-cpu-share F\\n"
        "  --load-mode MODE\\n"
        "  --mmap, --no-mmap, --mlock\\n"
        "  --repack, --no-repack\\n"
        "  --cache-ram N\\n"
        "  --ctx-checkpoints N\\n"
        "  --cache-type-k TYPE, --cache-type-v TYPE\\n"
        "  -fa, --flash-attn\\n"
        "  --mmproj FNAME\\n"
        "  --mmproj-offload, --no-mmproj-offload\\n"
        "  --image-max-tokens N\\n"
        "  --spec-type TYPE\\n"
        "  --model-draft FNAME\\n"
        "  --spec-draft-ngl N\\n"
        "  --spec-draft-n-max N\\n"
        "  --spec-draft-type-k TYPE, --spec-draft-type-v TYPE\\n"
        "  --lora FNAME, --lora-scaled FNAME SCALE\\n"
        "  --fit MODE\\n"
        "  -ub, --ubatch-size N, -b, --batch-size N\\n"
        "  --swa-full\\n"
        "  --reasoning MODE\\n"
    )

    def _has_cli_flag(argv, names):
        i = 0
        while i < len(argv):
            a = argv[i]
            if a == "--":
                break
            if a in names:
                return True
            if a in ("-p", "--prompt", "-m", "--model", "--mmproj", "--model-draft"):
                i += 2
                continue
            i += 1
        return False

    def main():
        argv = sys.argv[1:]
        if _has_cli_flag(argv, ("--help", "-h")):
            sys.stdout.write(_HELP_TEXT)
            sys.stdout.flush()
            sys.exit(0)
        if _has_cli_flag(argv, ("--version",)):
            print("version: 9999 (fake-llama-cli)", flush=True)
            sys.exit(0)
        if STATE_DIR:
            path = os.path.join(STATE_DIR, "llama_cli_calls.jsonl")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                f.write(json.dumps({"pid": os.getpid(), "ts": time.time(), "argv": argv}) + "\\n")
                f.flush()
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        script = {}
        if STATE_DIR:
            sp = os.path.join(STATE_DIR, "llama_cli_script.json")
            if os.path.exists(sp):
                try:
                    with open(sp, "r", encoding="utf-8") as f:
                        script = json.load(f)
                except (OSError, ValueError):
                    script = {}
        if script.get("sleep_s"):
            time.sleep(float(script["sleep_s"]))
        if script.get("stderr"):
            print(script["stderr"], file=sys.stderr, flush=True)
        out = script.get("stdout", "\\n> fake llama-cli answer\\n\\n[ 42.5 t/s ]\\n")
        if out:
            sys.stdout.write(out)
            sys.stdout.flush()
        sys.exit(int(script.get("returncode", 0)))

    if __name__ == "__main__":
        main()
    """
)


_SHIM_CODE = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import fcntl
    import json
    import os
    import sys
    import time

    NAME = os.path.basename(sys.argv[0])
    STATE_DIR = os.environ.get("LODGER_FAKE_LLAMA_DIR", "")

    def _log(argv):
        if not STATE_DIR:
            return
        path = os.path.join(STATE_DIR, "shims.jsonl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            f.write(json.dumps({"name": NAME, "argv": argv, "ts": time.time(), "pid": os.getpid()}) + "\\n")
            f.flush()
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def _cfg():
        if not STATE_DIR:
            return {}
        p = os.path.join(STATE_DIR, "shim_config.json")
        if not os.path.exists(p):
            return {}
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f).get(NAME, {})
        except (OSError, ValueError):
            return {}

    def main():
        argv = sys.argv[1:]
        _log(argv)
        cfg = _cfg()
        if cfg.get("sleep_s"):
            time.sleep(float(cfg["sleep_s"]))
        if NAME == "setpriv":
            if "--help" in argv:
                print("--pdeathsig")
                return 0
            rest = list(argv)
            if len(rest) >= 2 and rest[0] == "--pdeathsig":
                rest = rest[2:]
            if rest:
                os.execvp(rest[0], rest)
            return 0
        if NAME == "systemd-run":
            if cfg.get("exec_cmd"):
                cmd_idx = 0
                for idx, tok in enumerate(argv):
                    if not tok.startswith("-"):
                        cmd_idx = idx
                        break
                else:
                    cmd_idx = len(argv)
                if cmd_idx < len(argv):
                    os.execvp(argv[cmd_idx], argv[cmd_idx:])
            if cfg.get("stderr"):
                print(cfg["stderr"], file=sys.stderr)
            if cfg.get("stdout"):
                print(cfg["stdout"])
            return int(cfg.get("returncode", 0))
        if NAME == "ldd":
            target = argv[-1] if argv else ""
            missing = cfg.get("missing_libs", {})
            if isinstance(missing, dict):
                libs = missing.get(os.path.basename(target), missing.get("*", []))
            else:
                libs = list(missing)
            if libs:
                for lib in libs:
                    print(f"\\t{lib} => not found")
            else:
                print(cfg.get("stdout", "\\tlibc.so.6 => /usr/lib/libc.so.6 (0x00007f0000000000)"))
            return int(cfg.get("returncode", 0))
        if NAME == "systemctl":
            joined = " ".join(argv)
            for rule in cfg.get("rules", []):
                if rule.get("contains", "") in joined:
                    if rule.get("stdout"):
                        sys.stdout.write(rule["stdout"])
                    if rule.get("stderr"):
                        sys.stderr.write(rule["stderr"])
                    return int(rule.get("returncode", 0))
            if "is-system-running" in argv:
                print(cfg.get("system_running", "running"))
                return int(cfg.get("returncode", 0))
            if "ActiveState,UnitFileState" in argv:
                print(cfg.get("unit_show", "inactive\\ndisabled"))
                return int(cfg.get("returncode", 0))
            if "is-active" in argv:
                return int(cfg.get("is_active_rc", 3))
            if "is-enabled" in argv:
                print(cfg.get("is_enabled", "disabled"))
                return int(cfg.get("is_enabled_rc", 1))
            if "show" in argv:
                return int(cfg.get("returncode", 0))
            if cfg.get("stdout"):
                sys.stdout.write(cfg["stdout"])
            return int(cfg.get("returncode", 0))
        if cfg.get("stderr"):
            sys.stderr.write(cfg["stderr"])
        if cfg.get("stdout"):
            sys.stdout.write(cfg["stdout"])
        return int(cfg.get("returncode", 0))

    if __name__ == "__main__":
        sys.exit(main())
    """
)


class IsolatedEnv:
    """Isolated opaque-box environment for E2E testing of bin/lodger."""

    def __init__(
        self,
        *,
        profile: str | None = "desktop-amd",
        fence_mode: str = "none",
        install_llama: bool = True,
        backends: Sequence[str] = ("vulkan",),
        install_shims: bool = True,
    ) -> None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="lodger-e2e-")
        self.root = Path(self._tmpdir.name)
        self.home = self.root / "home"
        self.config_home = self.root / "config"
        self.data_home = self.root / "data"
        self.state_home = self.root / "state"
        self.cache_home = self.root / "cache"
        self.runtime_dir = self.root / "runtime"
        self.pi_dir = self.root / "pi"
        self.shim_bin = self.root / "shim_bin"
        self.py_site = self.root / "py_site"
        self.llama_cpp = self.root / "llama_cpp"
        self.llama_bin = self.llama_cpp / "build" / "bin"
        self.llama_lib = self.llama_cpp / "build" / "lib"
        self.models = self.root / "models"
        self.sysroot = self.root / "sysroot"
        self.fake_state = self.root / "fake_state"
        self.pids_dir = self.fake_state / "pids"
        self.slots_dir = self.root / "slots"

        for d in (
            self.home,
            self.config_home / "lodger",
            self.data_home / "lodger",
            self.state_home / "lodger",
            self.cache_home / "lodger",
            self.runtime_dir,
            self.pi_dir,
            self.shim_bin,
            self.py_site,
            self.llama_bin,
            self.llama_lib,
            self.models,
            self.sysroot,
            self.fake_state,
            self.pids_dir,
            self.slots_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

        self.config_file = self.config_home / "lodger" / "config.toml"
        self.models_file = self.config_home / "lodger" / "models.toml"
        self.session_id = f"e2e-{os.getpid()}-{uuid.uuid4().hex[:10]}"

        (self.py_site / "sitecustomize.py").write_text(_SITECUSTOMIZE_CODE, encoding="utf-8")

        base_env = dict(os.environ)
        for k in list(base_env):
            if k in _CLEAR_ENV_KEYS or k.startswith("LLAMA_ARG_"):
                base_env.pop(k, None)
        base_env.update(
            {
                "HOME": str(self.home),
                "XDG_CONFIG_HOME": str(self.config_home),
                "XDG_DATA_HOME": str(self.data_home),
                "XDG_STATE_HOME": str(self.state_home),
                "XDG_CACHE_HOME": str(self.cache_home),
                "XDG_RUNTIME_DIR": str(self.runtime_dir),
                "XDG_CONFIG_DIRS": "/nonexistent",
                "XDG_DATA_DIRS": "",
                "PI_CODING_AGENT_DIR": str(self.pi_dir),
                "LODGER_CONFIG": str(self.config_file),
                "LODGER_MODELS": str(self.models_file),
                "LODGER_LLAMA_CPP": str(self.llama_cpp),
                "LODGER_FENCE": fence_mode,
                "LODGER_E2E_ROOT": str(self.sysroot),
                "LODGER_E2E_SESSION": self.session_id,
                "LODGER_E2E_ROOT_PID": str(os.getpid()),
                "LODGER_FAKE_LLAMA_DIR": str(self.fake_state),
                "PATH": f"{self.shim_bin}:{base_env.get('PATH', '')}",
                "PYTHONPATH": f"{self.py_site}:{REPO_ROOT}",
            }
        )
        self.env = base_env
        self._closed = False
        self._nvml_xid_seq = 0

        if profile is not None:
            self.apply_profile(profile)
        if install_llama:
            self.install_llama_build(backends=backends)
        if install_shims:
            self.install_shims()

    def __enter__(self) -> IsolatedEnv:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.cleanup_pids()
        self._tmpdir.cleanup()

    def cleanup_pids(self) -> None:
        """Terminate and reap any lingering fake child processes registered in fake_state/pids/."""
        if not self.pids_dir.exists():
            return
        pids: list[int] = []
        for entry in self.pids_dir.iterdir():
            if entry.name.isdigit():
                pids.append(int(entry.name))
        for pid in pids:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 2.0
        for pid in pids:
            while time.monotonic() < deadline:
                try:
                    os.kill(pid, 0)
                except OSError as ex:
                    if ex.errno == errno.ESRCH:
                        break
                time.sleep(0.05)
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)
            with contextlib.suppress(OSError):
                os.waitpid(pid, os.WNOHANG)

    # ---- Hardware profiles & sysroot mutators ----

    def apply_profile(self, profile: str) -> Path:
        """Populate sysroot/ from tests/fixtures/<profile> plus required CPU/dev/NVML metadata."""
        if profile not in PROFILES:
            raise ValueError(f"Unknown profile {profile!r}; expected one of {PROFILES}")
        src = FIXTURES_DIR / profile
        if self.sysroot.exists():
            shutil.rmtree(self.sysroot)
        shutil.copytree(src, self.sysroot, symlinks=True)

        # Ensure /sys/devices/system/cpu/cpu{0..3}/topology exists so plan.physical_cores() succeeds.
        for cpu_idx in range(4):
            topo = self.sysroot / "sys" / "devices" / "system" / "cpu" / f"cpu{cpu_idx}" / "topology"
            topo.mkdir(parents=True, exist_ok=True)
            (topo / "core_id").write_text(f"{cpu_idx}\n", encoding="utf-8")
            (topo / "physical_package_id").write_text("0\n", encoding="utf-8")

        # Ensure /proc/cpuinfo and /proc/sys/kernel/osrelease exist.
        proc_dir = self.sysroot / "proc"
        proc_dir.mkdir(parents=True, exist_ok=True)
        if not (proc_dir / "cpuinfo").exists():
            blocks = []
            for cpu_idx in range(4):
                blocks.append(
                    f"processor\t: {cpu_idx}\n"
                    "vendor_id\t: AuthenticAMD\n"
                    "cpu family\t: 25\n"
                    "model name\t: Test CPU\n"
                    "flags\t\t: fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush mmx fxsr sse sse2 ht syscall nx lm avx avx2\n"
                )
            (proc_dir / "cpuinfo").write_text("\n".join(blocks), encoding="utf-8")
        osrel = proc_dir / "sys" / "kernel" / "osrelease"
        if not osrel.exists():
            osrel.parent.mkdir(parents=True, exist_ok=True)
            osrel.write_text("6.12.0-lodger-e2e\n", encoding="utf-8")

        # Ensure /proc/meminfo has realistic fields if minimal.
        meminfo_p = proc_dir / "meminfo"
        if not meminfo_p.exists():
            self.set_meminfo(32 << 30, 24 << 30, 0)

        # Materialize /dev/dri and /dev/kfd nodes under sysroot/dev/ matching profile.
        dev_dir = self.sysroot / "dev"
        dri_dir = dev_dir / "dri"
        dri_dir.mkdir(parents=True, exist_ok=True)
        drm_class = self.sysroot / "sys" / "class" / "drm"
        if drm_class.exists():
            for node in drm_class.iterdir():
                if node.name.startswith(("card", "renderD")):
                    p = dri_dir / node.name
                    p.touch()
                    os.chmod(p, 0o660)
        if (self.sysroot / "sys" / "class" / "kfd").exists():
            kfd_p = dev_dir / "kfd"
            kfd_p.touch()
            os.chmod(kfd_p, 0o660)

        if profile == "laptop-nvidia":
            self.set_nvml_state(
                pci="0000:01:00.0",
                total=8 << 30,
                used=1 << 30,
                procs={},
                samples=[],
                temp_c=45,
                temp_crit_c=90,
            )
            nvidia_dev = dev_dir / "nvidia0"
            nvidia_dev.touch()
            os.chmod(nvidia_dev, 0o660)
        else:
            self.set_nvml_state(missing=True)

        meta = _PROFILE_DEFAULTS[profile]
        (self.fake_state / "profile_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        return self.sysroot

    def _sys_dev(self, pci: str) -> Path:
        return self.sysroot / "sys" / "bus" / "pci" / "devices" / pci

    @staticmethod
    def _atomic_write(path: Path, text: str) -> None:
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)

    def set_vram_used(self, pci: str, used_bytes: int) -> None:
        d = self._sys_dev(pci)
        d.mkdir(parents=True, exist_ok=True)
        self._atomic_write(d / "mem_info_vram_used", f"{int(used_bytes)}\n")
        nvml_p = self.sysroot / "nvml_state.json"
        if nvml_p.exists():
            state = json.loads(nvml_p.read_text(encoding="utf-8"))
            devs = state.get("devices") or {}
            if pci in devs:
                devs[pci]["used"] = int(used_bytes)
                total = int(devs[pci].get("total", 0))
                devs[pci]["free"] = max(0, total - int(used_bytes))
                self._atomic_write(nvml_p, json.dumps(state))

    def set_gtt_used(self, pci: str, used_bytes: int) -> None:
        d = self._sys_dev(pci)
        d.mkdir(parents=True, exist_ok=True)
        self._atomic_write(d / "mem_info_gtt_used", f"{int(used_bytes)}\n")

    def set_gpu_busy(self, pci: str, pct: int) -> None:
        d = self._sys_dev(pci)
        d.mkdir(parents=True, exist_ok=True)
        self._atomic_write(d / "gpu_busy_percent", f"{int(pct)}\n")

    def set_power_state(self, pci: str, status: str, *, control: str | None = None) -> None:
        pwr = self._sys_dev(pci) / "power"
        pwr.mkdir(parents=True, exist_ok=True)
        self._atomic_write(pwr / "runtime_status", f"{status}\n")
        if control is not None:
            self._atomic_write(pwr / "control", f"{control}\n")

    def set_power_source(
        self,
        ac_online: int | bool,
        bat_status: str,
        *,
        ac_name: str = "ACAD",
        bat_name: str = "BAT0",
    ) -> None:
        ps = self.sysroot / "sys" / "class" / "power_supply"
        ps.mkdir(parents=True, exist_ok=True)
        # Update existing AC/Battery entries if present and names omitted, or write specified ones.
        ac_dirs = [d for d in ps.iterdir() if d.is_dir() and (d / "type").exists() and (d / "type").read_text(encoding="utf-8").strip() == "Mains"]
        bat_dirs = [
            d for d in ps.iterdir()
            if d.is_dir()
            and (d / "type").exists()
            and (d / "type").read_text(encoding="utf-8").strip() == "Battery"
            and (not (d / "scope").exists() or (d / "scope").read_text(encoding="utf-8").strip().lower() != "device")
        ]
        if not ac_dirs:
            d = ps / ac_name
            d.mkdir(parents=True, exist_ok=True)
            (d / "type").write_text("Mains\n", encoding="utf-8")
            ac_dirs = [d]
        for d in ac_dirs:
            self._atomic_write(d / "online", f"{1 if ac_online else 0}\n")
        if not bat_dirs:
            d = ps / bat_name
            d.mkdir(parents=True, exist_ok=True)
            self._atomic_write(d / "type", "Battery\n")
            bat_dirs = [d]
        for d in bat_dirs:
            self._atomic_write(d / "status", f"{bat_status}\n")

    def add_proc_fdinfo(
        self,
        pid: int,
        fd: int | str,
        dri_node: str,
        kv_dict: dict[str, Any],
        *,
        comm: str = "app",
        cgroup: str | None = None,
    ) -> Path:
        proc_p = self.sysroot / "proc" / str(pid)
        fd_dir = proc_p / "fd"
        fdinfo_dir = proc_p / "fdinfo"
        fd_dir.mkdir(parents=True, exist_ok=True)
        fdinfo_dir.mkdir(parents=True, exist_ok=True)
        if not (proc_p / "comm").exists():
            self._atomic_write(proc_p / "comm", f"{comm}\n")
        if cgroup is not None or not (proc_p / "cgroup").exists():
            cg_val = cgroup if cgroup is not None else f"0::/user.slice/user-{os.getuid()}.slice/session-1.scope/{comm}"
            self._atomic_write(proc_p / "cgroup", f"{cg_val}\n")
        link_p = fd_dir / str(fd)
        target = dri_node if dri_node.startswith("/") else f"/dev/dri/{dri_node}"
        if not (link_p.is_symlink() and os.readlink(link_p) == target):
            tmp_link = link_p.with_name(f".{link_p.name}.{os.getpid()}.tmp")
            if tmp_link.is_symlink() or tmp_link.exists():
                tmp_link.unlink()
            tmp_link.symlink_to(target)
            os.replace(tmp_link, link_p)
        fdinfo_p = fdinfo_dir / str(fd)
        lines = [f"{k}:\t{v}\n" for k, v in kv_dict.items()]
        self._atomic_write(fdinfo_p, "".join(lines))
        return fdinfo_p

    def set_devcoredump(self, pci: str, present: bool = True, *, name: str = "devcd0") -> None:
        base = self.sysroot / "sys" / "class" / "devcoredump"
        cd = base / name
        if not present:
            if cd.exists():
                shutil.rmtree(cd)
            return
        cd.mkdir(parents=True, exist_ok=True)
        failing = cd / "failing_device"
        if failing.is_symlink() or failing.exists():
            failing.unlink()
        failing.symlink_to(f"../../../bus/pci/devices/{pci}")

    def set_temp(
        self,
        pci: str,
        millideg_c: int,
        crit_millideg_c: int | None = None,
        *,
        emergency_millideg_c: int | None = None,
        label: str = "edge",
        hwmon: str = "hwmon0",
        sensor: str = "temp1",
    ) -> None:
        hdir = self._sys_dev(pci) / "hwmon" / hwmon
        hdir.mkdir(parents=True, exist_ok=True)
        self._atomic_write(hdir / f"{sensor}_input", f"{int(millideg_c)}\n")
        self._atomic_write(hdir / f"{sensor}_label", f"{label}\n")
        if crit_millideg_c is not None:
            self._atomic_write(hdir / f"{sensor}_crit", f"{int(crit_millideg_c)}\n")
        if emergency_millideg_c is not None:
            self._atomic_write(hdir / f"{sensor}_emergency", f"{int(emergency_millideg_c)}\n")

    def set_meminfo(
        self,
        total_bytes: int,
        avail_bytes: int,
        swap_total_bytes: int = 0,
        *,
        free_bytes: int | None = None,
        swap_free_bytes: int | None = None,
    ) -> None:
        p = self.sysroot / "proc" / "meminfo"
        p.parent.mkdir(parents=True, exist_ok=True)
        free_b = avail_bytes // 2 if free_bytes is None else free_bytes
        sfree_b = swap_total_bytes if swap_free_bytes is None else swap_free_bytes
        text = (
            f"MemTotal:       {total_bytes // 1024} kB\n"
            f"MemFree:        {free_b // 1024} kB\n"
            f"MemAvailable:   {avail_bytes // 1024} kB\n"
            f"SwapTotal:      {swap_total_bytes // 1024} kB\n"
            f"SwapFree:       {sfree_b // 1024} kB\n"
        )
        self._atomic_write(p, text)

    def set_nvml_state(
        self,
        *,
        pci: str = "0000:01:00.0",
        total: int = 8 << 30,
        used: int = 1 << 30,
        procs: dict[int | str, int] | None = None,
        compute_procs: dict[int | str, int] | None = None,
        graphics_procs: dict[int | str, int] | None = None,
        samples: Sequence[Sequence[int]] | None = None,
        missing: bool = False,
        init_error: int | None = None,
        temp_c: int | None = 45,
        temp_crit_c: int | None = 90,
        temp_emergency_c: int | None = None,
        xid_error: bool | int | None = None,
        memory_error: int | None = None,
        procs_error: int | None = None,
        util_error: int | None = None,
        temp_error: int | None = None,
        by_pci: dict[str, dict[str, Any]] | None = None,
    ) -> Path:
        if xid_error:
            self._nvml_xid_seq += 1
        if by_pci is not None:
            devices = by_pci
        elif missing:
            devices = {}
        else:
            dev_obj: dict[str, Any] = {
                "total": int(total),
                "used": int(used),
                "free": max(0, int(total) - int(used)),
                "procs": {str(k): int(v) for k, v in (procs or {}).items()},
                "samples": [list(s) for s in (samples or [])],
                "temp_c": temp_c,
                "temp_crit_c": temp_crit_c,
                "temp_emergency_c": temp_emergency_c,
            }
            if compute_procs is not None:
                dev_obj["compute_procs"] = {str(k): int(v) for k, v in compute_procs.items()}
            if graphics_procs is not None:
                dev_obj["graphics_procs"] = {str(k): int(v) for k, v in graphics_procs.items()}
            if xid_error:
                dev_obj["xid_error"] = xid_error
                dev_obj["xid_seq"] = self._nvml_xid_seq
            if memory_error is not None:
                dev_obj["memory_error"] = int(memory_error)
            if procs_error is not None:
                dev_obj["procs_error"] = int(procs_error)
            if util_error is not None:
                dev_obj["util_error"] = int(util_error)
            if temp_error is not None:
                dev_obj["temp_error"] = int(temp_error)
            devices = {pci: dev_obj}
        state = {"missing": missing, "init_error": init_error, "devices": devices}
        out = self.sysroot / "nvml_state.json"
        self._atomic_write(out, json.dumps(state))
        return out

    def set_vulkan_icd(
        self,
        icds: dict[str, dict[str, Any] | str] | None = None,
        layers: dict[str, dict[str, Any] | str] | None = None,
        *,
        clear: bool = False,
    ) -> None:
        icd_dir = self.sysroot / "usr" / "share" / "vulkan" / "icd.d"
        layer_dir = self.sysroot / "usr" / "share" / "vulkan" / "implicit_layer.d"
        if clear:
            for d in (icd_dir, layer_dir):
                if d.exists():
                    shutil.rmtree(d)
        if icds is not None:
            icd_dir.mkdir(parents=True, exist_ok=True)
            for name, content in icds.items():
                txt = content if isinstance(content, str) else json.dumps(content)
                (icd_dir / name).write_text(txt, encoding="utf-8")
        if layers is not None:
            layer_dir.mkdir(parents=True, exist_ok=True)
            for name, content in layers.items():
                txt = content if isinstance(content, str) else json.dumps(content)
                (layer_dir / name).write_text(txt, encoding="utf-8")

    # ---- Fake llama.cpp & system shims ----

    def install_llama_build(
        self,
        backends: Sequence[str] = ("vulkan",),
        *,
        cuda_major: int | None = None,
        use_lib64: bool = False,
        no_fit_params: bool = False,
        static_build: bool = False,
    ) -> Path:
        if self.llama_cpp.exists():
            shutil.rmtree(self.llama_cpp)
        self.llama_bin = self.llama_cpp / "build" / "bin"
        self.llama_lib = self.llama_cpp / "build" / ("lib64" if use_lib64 else "lib")
        self.llama_bin.mkdir(parents=True, exist_ok=True)
        self.llama_lib.mkdir(parents=True, exist_ok=True)

        scripts = {
            "llama-server": _FAKE_LLAMA_SERVER_CODE,
            "llama-cli": _FAKE_LLAMA_CLI_CODE,
        }
        if not no_fit_params:
            scripts["llama-fit-params"] = _FAKE_FIT_PARAMS_CODE
        for name, code in scripts.items():
            p = self.llama_bin / name
            p.write_text(code, encoding="utf-8")
            os.chmod(p, 0o755)

        if not static_build:
            (self.llama_lib / "libllama.so").write_text("", encoding="utf-8")
            lib_map = {
                "vulkan": "libggml-vulkan.so",
                "rocm": "libggml-hip.so",
                "cuda": "libggml-cuda.so",
            }
            for b in backends:
                if b in lib_map:
                    (self.llama_lib / lib_map[b]).write_text("", encoding="utf-8")
            if cuda_major is not None:
                (self.llama_lib / f"libcudart.so.{int(cuda_major)}").write_text("", encoding="utf-8")
        return self.llama_cpp

    def install_shims(self, names: Sequence[str] = SHIM_NAMES) -> None:
        self.shim_bin.mkdir(parents=True, exist_ok=True)
        for name in names:
            p = self.shim_bin / name
            p.write_text(_SHIM_CODE, encoding="utf-8")
            os.chmod(p, 0o755)

    def configure_shim(self, name: str, **cfg: Any) -> None:
        p = self.fake_state / "shim_config.json"
        current: dict[str, Any] = {}
        if p.exists():
            with contextlib.suppress(ValueError, OSError):
                current = json.loads(p.read_text(encoding="utf-8"))
        current[name] = cfg
        p.write_text(json.dumps(current), encoding="utf-8")

    # ---- GGUF, config, and catalog writers ----

    def _model_path(self, rel_path: str | Path) -> Path:
        p = Path(rel_path)
        return p if p.is_absolute() else self.models / p

    def write_gguf(
        self,
        rel_path: str | Path,
        *,
        arch: str = "llama",
        name: str = "test-model",
        layers: int = 4,
        cols: int = 256,
        rows: int = 256,
        ctx_train: int = 131072,
        experts: int = 0,
        expert_used: int = 0,
        swa_window: int | None = None,
        swa_pattern: int | Sequence[bool] | None = None,
        loop_start: int | None = None,
        loop_end: int | None = None,
        loop_count: int | None = None,
        recurrent: bool = False,
        nextn_predict_layers: int = 0,
        shared_kv_layers: int | None = None,
        key_length: int | None = None,
        key_length_swa: int | None = None,
        value_length: int | None = None,
        value_length_swa: int | None = None,
        per_layer_token_embd: bool = False,
        tied: bool = False,
        quant_type: int = 2,
        extra_kv: dict[str, Any] | None = None,
        extra_tensors: Sequence[tuple[str, Sequence[int], int]] | None = None,
        align: int = 32,
    ) -> Path:
        kv: dict[str, Any] = {
            "general.alignment": int(align),
            "general.architecture": arch,
            "general.name": name,
            "general.file_type": _FILE_TYPE_BY_QUANT.get(quant_type, 2),
            f"{arch}.block_count": int(layers),
            f"{arch}.context_length": int(ctx_train),
        }
        if experts > 0:
            kv[f"{arch}.expert_count"] = int(experts)
            kv[f"{arch}.expert_used_count"] = int(expert_used or min(2, experts))
        if swa_window is not None:
            kv[f"{arch}.attention.sliding_window"] = int(swa_window)
        if swa_pattern is not None:
            kv[f"{arch}.attention.sliding_window_pattern"] = list(swa_pattern) if isinstance(swa_pattern, (list, tuple)) else int(swa_pattern)
        if loop_start is not None:
            kv[f"{arch}.loop.start"] = int(loop_start)
        if loop_end is not None:
            kv[f"{arch}.loop.end"] = int(loop_end)
        if loop_count is not None:
            kv[f"{arch}.loop.count"] = int(loop_count)
        if nextn_predict_layers > 0:
            kv[f"{arch}.nextn_predict_layers"] = int(nextn_predict_layers)
        if shared_kv_layers is not None:
            kv[f"{arch}.attention.shared_kv_layers"] = int(shared_kv_layers)
        if key_length is not None:
            kv[f"{arch}.attention.key_length"] = int(key_length)
        if key_length_swa is not None:
            kv[f"{arch}.attention.key_length_swa"] = int(key_length_swa)
        if value_length is not None:
            kv[f"{arch}.attention.value_length"] = int(value_length)
        if value_length_swa is not None:
            kv[f"{arch}.attention.value_length_swa"] = int(value_length_swa)
        if extra_kv:
            kv.update(extra_kv)

        tensors: list[tuple[str, Sequence[int], int]] = [
            ("token_embd.weight", [cols, rows], quant_type),
        ]
        if per_layer_token_embd:
            tensors.append(("per_layer_token_embd.weight", [cols, rows], quant_type))
        if not tied:
            tensors.append(("output.weight", [cols, rows], quant_type))
        for i in range(layers):
            if nextn_predict_layers > 0 and i >= layers - nextn_predict_layers:
                tensors.append((f"blk.{i}.nextn.eh_proj.weight", [cols, rows], quant_type))
                tensors.append((f"blk.{i}.nextn.attn_q.weight", [cols, rows], quant_type))
            else:
                if recurrent:
                    tensors.append((f"blk.{i}.ssm_in.weight", [cols, rows], quant_type))
                else:
                    tensors.append((f"blk.{i}.attn_q.weight", [cols, rows], quant_type))
                    tensors.append((f"blk.{i}.attn_k.weight", [cols, rows], quant_type))
                    tensors.append((f"blk.{i}.attn_v.weight", [cols, rows], quant_type))
                if experts > 0:
                    tensors.append((f"blk.{i}.ffn_gate_exps.weight", [cols, rows, experts], quant_type))
                else:
                    tensors.append((f"blk.{i}.ffn_gate.weight", [cols, rows], quant_type))
        if extra_tensors:
            tensors.extend(extra_tensors)
        return write_gguf_file(self._model_path(rel_path), kv, tensors, align=align)

    def write_mmproj(
        self,
        rel_path: str | Path,
        *,
        projector_type: str = "mlp",
        width: int = 1152,
        ffn: int = 4304,
        heads: int = 16,
        image_size: int = 768,
        patch_size: int = 16,
        spatial_merge_size: int | None = 2,
        has_audio: bool = False,
        extra_kv: dict[str, Any] | None = None,
    ) -> Path:
        kv: dict[str, Any] = {
            "general.alignment": 32,
            "general.architecture": "clip",
            "general.name": "mmproj",
            "clip.has_vision_encoder": True,
            "clip.projector_type": projector_type,
            "clip.vision.embedding_length": int(width),
            "clip.vision.feed_forward_length": int(ffn),
            "clip.vision.attention.head_count": int(heads),
            "clip.vision.image_size": int(image_size),
            "clip.vision.patch_size": int(patch_size),
        }
        if spatial_merge_size is not None:
            kv["clip.vision.spatial_merge_size"] = int(spatial_merge_size)
        if has_audio:
            kv["clip.has_audio_encoder"] = True
        if extra_kv:
            kv.update(extra_kv)
        tensors = [("v.patch_embd.weight", [256, 256], 1)]
        return write_gguf_file(self._model_path(rel_path), kv, tensors)

    def write_lora(
        self,
        rel_path: str | Path,
        *,
        alpha: float = 16.0,
        layers: int = 4,
        cols: int = 256,
        rank: int = 16,
    ) -> Path:
        kv: dict[str, Any] = {
            "general.alignment": 32,
            "general.type": "adapter",
            "general.adapter.type": "lora",
            "general.architecture": "llama",
            "adapter.lora.alpha": float(alpha),
        }
        tensors: list[tuple[str, Sequence[int], int]] = []
        for i in range(layers):
            tensors.append((f"blk.{i}.attn_q.weight.lora_a", [cols, rank], 0))
            tensors.append((f"blk.{i}.attn_q.weight.lora_b", [rank, cols], 0))
        return write_gguf_file(self._model_path(rel_path), kv, tensors)

    def write_split_gguf(self, rel_prefix: str | Path, shards: int = 2, **kwargs: Any) -> list[Path]:
        if shards < 2:
            raise ValueError("shards must be >= 2")
        layers = int(kwargs.pop("layers", 4))
        arch = kwargs.get("arch", "llama")
        name = kwargs.get("name", "split-model")
        cols = int(kwargs.get("cols", 256))
        rows = int(kwargs.get("rows", 256))
        ctx_train = int(kwargs.get("ctx_train", 131072))
        experts = int(kwargs.get("experts", 0))
        expert_used = int(kwargs.get("expert_used", 0))
        tied = bool(kwargs.get("tied", False))
        quant_type = int(kwargs.get("quant_type", 2))
        align = int(kwargs.get("align", 32))

        base_kv: dict[str, Any] = {
            "general.alignment": align,
            "general.architecture": arch,
            "general.name": name,
            "general.file_type": _FILE_TYPE_BY_QUANT.get(quant_type, 2),
            f"{arch}.block_count": layers,
            f"{arch}.context_length": ctx_train,
        }
        if experts > 0:
            base_kv[f"{arch}.expert_count"] = experts
            base_kv[f"{arch}.expert_used_count"] = expert_used or min(2, experts)
        if kwargs.get("extra_kv"):
            base_kv.update(kwargs["extra_kv"])

        shard_tensors: list[list[tuple[str, Sequence[int], int]]] = [[] for _ in range(shards)]
        shard_tensors[0].append(("token_embd.weight", [cols, rows], quant_type))
        for i in range(layers):
            target = (i * shards) // max(1, layers)
            shard_tensors[target].append((f"blk.{i}.attn_q.weight", [cols, rows], quant_type))
            shard_tensors[target].append((f"blk.{i}.attn_k.weight", [cols, rows], quant_type))
            shard_tensors[target].append((f"blk.{i}.attn_v.weight", [cols, rows], quant_type))
            if experts > 0:
                shard_tensors[target].append((f"blk.{i}.ffn_gate_exps.weight", [cols, rows, experts], quant_type))
            else:
                shard_tensors[target].append((f"blk.{i}.ffn_gate.weight", [cols, rows], quant_type))
        if not tied:
            shard_tensors[-1].append(("output.weight", [cols, rows], quant_type))

        prefix_p = self._model_path(rel_prefix)
        out: list[Path] = []
        for idx in range(shards):
            shard_p = Path(f"{prefix_p}-{idx + 1:05d}-of-{shards:05d}.gguf")
            kv = base_kv if idx == 0 else {"general.alignment": align, "general.architecture": arch}
            out.append(write_gguf_file(shard_p, kv, shard_tensors[idx], align=align))
        return out

    def write_config(self, text_or_dict: str | dict[str, Any]) -> Path:
        text = _dict_to_toml(text_or_dict) if isinstance(text_or_dict, dict) else text_or_dict
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        self.config_file.write_text(text, encoding="utf-8")
        return self.config_file

    def write_models(self, text: str) -> Path:
        self.models_file.parent.mkdir(parents=True, exist_ok=True)
        self.models_file.write_text(text, encoding="utf-8")
        return self.models_file

    # ---- Scenario & inspection APIs ----

    def set_llama_server_scenarios(self, scenarios: list[dict[str, Any]]) -> Path:
        p = self.fake_state / "llama_server_scenarios.json"
        with open(p, "w", encoding="utf-8") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            json.dump(list(scenarios), f)
            f.flush()
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        return p

    def enqueue_llama_server_scenario(self, scenario: dict[str, Any]) -> Path:
        p = self.fake_state / "llama_server_scenarios.json"
        if not p.exists():
            return self.set_llama_server_scenarios([scenario])
        with open(p, "r+", encoding="utf-8") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                cur = json.load(f)
            except ValueError:
                cur = []
            if not isinstance(cur, list):
                cur = [cur] if isinstance(cur, dict) else []
            cur.append(scenario)
            f.seek(0)
            f.truncate()
            json.dump(cur, f)
            f.flush()
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        return p

    def set_fit_params_script(self, rules: list[dict[str, Any]] | dict[str, Any]) -> Path:
        p = self.fake_state / "fit_params_script.json"
        p.write_text(json.dumps(rules), encoding="utf-8")
        return p

    def set_llama_cli_script(self, script: dict[str, Any]) -> Path:
        p = self.fake_state / "llama_cli_script.json"
        p.write_text(json.dumps(script), encoding="utf-8")
        return p

    def _read_jsonl(self, filename: str) -> list[dict[str, Any]]:
        p = self.fake_state / filename
        if not p.exists():
            return []
        rows: list[dict[str, Any]] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                with contextlib.suppress(ValueError):
                    rows.append(json.loads(line))
        return rows

    def llama_server_calls(self) -> list[dict[str, Any]]:
        return self._read_jsonl("llama_server_calls.jsonl")

    def llama_server_requests(self, *, include_health: bool = False) -> list[dict[str, Any]]:
        reqs = self._read_jsonl("llama_server_requests.jsonl")
        return reqs if include_health else [r for r in reqs if r.get("path") != "/health"]

    def fit_params_calls(self) -> list[dict[str, Any]]:
        return self._read_jsonl("fit_params_calls.jsonl")

    def llama_cli_calls(self) -> list[dict[str, Any]]:
        return self._read_jsonl("llama_cli_calls.jsonl")

    def shim_calls(self, name: str | None = None) -> list[dict[str, Any]]:
        rows = self._read_jsonl("shims.jsonl")
        return [r for r in rows if r.get("name") == name] if name is not None else rows

    def runs_dir(self) -> Path:
        return self.state_home / "lodger"

    def read_calibration(self) -> list[dict[str, Any]]:
        p = self.runs_dir() / "calibration.jsonl"
        if not p.exists():
            return []
        out: list[dict[str, Any]] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                with contextlib.suppress(ValueError):
                    out.append(json.loads(line))
        return out

    def read_desktop_reserve(self, pci: str) -> dict[str, Any]:
        p = self.runs_dir() / f"desktop-{pci}.json"
        if not p.exists():
            return {}
        return json.loads(p.read_text(encoding="utf-8"))


def run_cli(
    env: IsolatedEnv,
    args: Sequence[str],
    *,
    stdin: str | None = None,
    timeout: float = 30.0,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run bin/lodger as a real isolated subprocess."""
    proc_env = dict(env.env)
    if extra_env:
        proc_env.update(extra_env)
    return subprocess.run(
        [sys.executable, str(BIN_LODGER), *args],
        input=stdin,
        text=True,
        capture_output=True,
        env=proc_env,
        cwd=str(REPO_ROOT),
        timeout=timeout,
    )


def _split_url(base_url: str | tuple[str, int]) -> tuple[str, int, str]:
    if isinstance(base_url, tuple):
        return str(base_url[0]), int(base_url[1]), ""
    parsed = urllib.parse.urlsplit(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return host, int(port), parsed.path.rstrip("/")


def http_json(
    base_url: str | tuple[str, int],
    path: str,
    *,
    method: str | None = None,
    body: Any = None,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], Any]:
    """Send an HTTP request and parse JSON (falling back to text if non-JSON)."""
    host, port, prefix = _split_url(base_url)
    full_path = prefix + path
    req_method = method or ("POST" if body is not None else "GET")
    hdrs = dict(headers or {})
    payload: bytes | None = None
    if body is not None:
        if isinstance(body, (bytes, bytearray)):
            payload = bytes(body)
        elif isinstance(body, str):
            payload = body.encode("utf-8")
        else:
            payload = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(req_method, full_path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        text = raw.decode("utf-8", errors="replace")
        try:
            data = json.loads(text) if text else None
        except ValueError:
            data = text
        return resp.status, resp_hdrs, data
    finally:
        conn.close()


def http_sse(
    base_url: str | tuple[str, int],
    path: str,
    *,
    method: str = "POST",
    body: Any = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, str], list[tuple[str | None, str]]]:
    """Send an HTTP request and collect SSE events as (event_name_or_colon, data)."""
    host, port, prefix = _split_url(base_url)
    full_path = prefix + path
    hdrs = dict(headers or {})
    payload: bytes | None = None
    if body is not None:
        if isinstance(body, (bytes, bytearray)):
            payload = bytes(body)
        elif isinstance(body, str):
            payload = body.encode("utf-8")
        else:
            payload = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, full_path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        ctype = resp_hdrs.get("content-type", "")
        if resp.status != 200 and not ctype.startswith("text/event-stream"):
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, resp_hdrs, [(None, raw)]
        events_out: list[tuple[str | None, str]] = []
        ev_name: str | None = None
        data_lines: list[str] = []
        while True:
            line_b = resp.readline()
            if not line_b:
                if ev_name is not None or data_lines:
                    events_out.append((ev_name, "\n".join(data_lines)))
                break
            line = line_b.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line:
                if ev_name is not None or data_lines:
                    events_out.append((ev_name, "\n".join(data_lines)))
                ev_name, data_lines = None, []
            elif line.startswith(":"):
                events_out.append((":", line))
            else:
                field, _, val = line.partition(":")
                val = val[1:] if val.startswith(" ") else val
                if field == "event":
                    ev_name = val
                elif field == "data":
                    data_lines.append(val)
        return resp.status, resp_hdrs, events_out
    finally:
        conn.close()


def http_ndjson(
    base_url: str | tuple[str, int],
    path: str,
    *,
    method: str = "POST",
    body: Any = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, str], list[dict[str, Any]]]:
    """Send an HTTP request and parse NDJSON response lines (Ollama streaming)."""
    host, port, prefix = _split_url(base_url)
    full_path = prefix + path
    hdrs = dict(headers or {})
    payload: bytes | None = None
    if body is not None:
        if isinstance(body, (bytes, bytearray)):
            payload = bytes(body)
        elif isinstance(body, str):
            payload = body.encode("utf-8")
        else:
            payload = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, full_path, body=payload, headers=hdrs)
        resp = conn.getresponse()
        resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
        items: list[dict[str, Any]] = []
        while True:
            line_b = resp.readline()
            if not line_b:
                break
            line = line_b.decode("utf-8", errors="replace").strip()
            if line:
                items.append(json.loads(line))
        return resp.status, resp_hdrs, items
    finally:
        conn.close()


def http_raw(
    host: str,
    port: int,
    raw_bytes: bytes,
    *,
    ipv6: bool = False,
    timeout: float = 5.0,
) -> bytes:
    """Send raw TCP bytes and return the complete response bytes."""
    family = socket.AF_INET6 if ipv6 else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect((host, int(port)))
        sock.sendall(raw_bytes)
        chunks: list[bytes] = []
        while True:
            try:
                data = sock.recv(65536)
            except socket.timeout:
                break
            if not data:
                break
            chunks.append(data)
        return b"".join(chunks)


class ServeProcess:
    """Context manager running `bin/lodger serve` as an isolated background subprocess."""

    def __init__(
        self,
        env: IsolatedEnv,
        args: Sequence[str] = (),
        *,
        port: int | None = None,
        ollama: bool = False,
        ollama_port: int | None = None,
        wait_ready: bool = True,
        timeout: float = 20.0,
        headers: dict[str, str] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.env = env
        self.port = port or allocate_port()
        self.ollama_port = ollama_port or (allocate_port() if ollama else None)
        self.headers = dict(headers or {})
        self._timeout = timeout
        self._wait_ready = wait_ready
        self._extra_env = dict(extra_env or {})

        cmd_args = list(args)
        if not any(a == "--port" or a.startswith("--port=") for a in cmd_args):
            cmd_args += ["--port", str(self.port)]
        if (ollama or ollama_port is not None) and "--ollama" not in cmd_args:
            cmd_args.append("--ollama")
        if self.ollama_port is not None and not any(a == "--ollama-port" or a.startswith("--ollama-port=") for a in cmd_args):
            cmd_args += ["--ollama-port", str(self.ollama_port)]

        self._cmd = [sys.executable, str(BIN_LODGER), "serve", *cmd_args]
        self._log_path = env.fake_state / f"serve-{self.port}.log"
        self._log_file = None
        self.proc: subprocess.Popen[str] | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def ollama_url(self) -> str | None:
        return f"http://127.0.0.1:{self.ollama_port}" if self.ollama_port is not None else None

    def __enter__(self) -> ServeProcess:
        proc_env = dict(self.env.env)
        proc_env.update(self._extra_env)
        self._log_file = open(self._log_path, "w+", encoding="utf-8")
        self.proc = subprocess.Popen(
            self._cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            text=True,
            env=proc_env,
            cwd=str(REPO_ROOT),
            start_new_session=True,
        )
        try:
            self.wait_http(timeout=min(10.0, self._timeout))
            if self._wait_ready:
                self.wait_ready(timeout=self._timeout)
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def log_text(self) -> str:
        if not self._log_path.exists():
            return ""
        return self._log_path.read_text(encoding="utf-8", errors="replace")

    def _fail_msg(self, why: str) -> str:
        rc = self.proc.poll() if self.proc else None
        return f"{why} (port={self.port}, rc={rc})\n--- serve.log ---\n{self.log_text()[-3000:]}"

    def wait_http(self, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc and self.proc.poll() is not None:
                raise RuntimeError(self._fail_msg("lodger serve exited before listening"))
            try:
                code, _, _ = http_json(self.base_url, "/health", timeout=1.0)
                if code in (200, 401, 503):
                    return
            except OSError:
                pass
            time.sleep(0.1)
        raise TimeoutError(self._fail_msg("timed out waiting for HTTP listener"))

    def wait_ready(self, timeout: float = 20.0, headers: dict[str, str] | None = None) -> dict[str, Any]:
        hdrs = self.headers if headers is None else headers
        deadline = time.monotonic() + timeout
        last_status: Any = None
        while time.monotonic() < deadline:
            if self.proc and self.proc.poll() is not None:
                raise RuntimeError(self._fail_msg("lodger serve exited before becoming ready"))
            try:
                code, _, st = http_json(self.base_url, "/lodger/status", headers=hdrs, timeout=2.0)
                last_status = st
                if code == 200 and isinstance(st, dict) and (st.get("ready") or st.get("where") == "asleep"):
                    return st
                if code == 401:
                    hcode, _, hbody = http_json(self.base_url, "/health", timeout=2.0)
                    if hcode == 200 and isinstance(hbody, dict):
                        return hbody
            except OSError:
                pass
            time.sleep(0.15)
        raise TimeoutError(self._fail_msg(f"timed out waiting for ready status; last={last_status!r}"))

    def status(self, headers: dict[str, str] | None = None) -> dict[str, Any]:
        hdrs = self.headers if headers is None else headers
        code, _, data = http_json(self.base_url, "/lodger/status", headers=hdrs, timeout=5.0)
        if code != 200 or not isinstance(data, dict):
            raise RuntimeError(f"GET /lodger/status returned {code}: {data!r}")
        return data

    def sighup(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGHUP)

    def sigterm(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)

    def close(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                with contextlib.suppress(OSError):
                    self.proc.send_signal(signal.SIGTERM)
                try:
                    self.proc.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(OSError):
                        os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        self.proc.wait(timeout=3.0)
            self.proc = None
        self.env.cleanup_pids()
        if self._log_file is not None:
            with contextlib.suppress(OSError):
                self._log_file.close()
            self._log_file = None
