"""The engine: which llama.cpp lodger runs, what kind of build it is (ROCm, CUDA, Vulkan, processor only), and
how to point it at exactly the card lodger chose.

Where llama.cpp is, first found wins:
  1. LODGER_LLAMA_CPP (environment)
  2. llama_cpp in ~/.config/lodger/config.toml
  3. ~/.local/share/lodger/llama.cpp/current (what `lodger setup` downloads)
  4. llama-server on your PATH (with llama-fit-params next to it)
The folder may hold the programs itself, or bin/ or build/bin/ (a source build).

Picking the card: lodger makes only the chosen card visible to the engine (HIP_VISIBLE_DEVICES,
CUDA_VISIBLE_DEVICES, Mesa's Vulkan device selection), so it is always device 0 (ROCm0, CUDA0, Vulkan0), and
checks llama.cpp's "using device ... (PCI address)" line when it starts: a different card means stop at once.

The engine's environment is the same under every fence (fence.py applies child_env()):
- DEVICE_VARS pick the card. lodger sets the ones it needs and removes the rest, so a ROCR_VISIBLE_DEVICES,
  CUDA_VISIBLE_DEVICES, MESA_VK_DEVICE_SELECT ... in your shell can't move the model to another card.
- RUNTIME_VARS (by name or prefix) tune the drivers and runtimes: HSA_OVERRIDE_GFX_VERSION, RADV_*, ROCm,
  CUDA and Vulkan settings, LD_LIBRARY_PATH. They come from the environment lodger was started in, also
  under systemd (whose services otherwise get the user manager's environment instead).
- llama.cpp's own LLAMA_ARG_* settings are removed: lodger sets llama.cpp's options on its command line."""
import fnmatch
import json
import mmap
import os
import re
import shutil
import struct
import subprocess
import sys
import threading

from . import config, host
from .gpu import amd, nvidia

# backend -> (llama.cpp's device name prefix, library that marks a build with it, vendors it can drive)
BACKENDS = {
    "rocm": ("ROCm", "libggml-hip", {"AMD"}),
    "cuda": ("CUDA", "libggml-cuda", {"NVIDIA"}),
    "vulkan": ("Vulkan", "libggml-vulkan", {"AMD", "NVIDIA", "Intel"}),
}
# a vendor's own backend first, Vulkan otherwise
PREFER = {"AMD": ("rocm", "vulkan"), "NVIDIA": ("cuda", "vulkan"), "Intel": ("vulkan",)}
DEVICE_VARS = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", "CUDA_VISIBLE_DEVICES",
               "CUDA_DEVICE_ORDER", "GGML_VK_VISIBLE_DEVICES", "MESA_VK_DEVICE_SELECT",
               "MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE", "DRI_PRIME", "VK_LOADER_DRIVERS_DISABLE",
               "NODEVICE_SELECT", "VK_LOADER_LAYERS_DISABLE",
               # the Vulkan loader's own ways to choose drivers and devices: they can change which card is Vulkan0
               "VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES", "VK_DRIVER_FILES", "VK_LOADER_DRIVERS_SELECT",
               "VK_LOADER_DEVICE_SELECT", "VK_LOADER_DEVICE_ID_FILTER", "VK_LOADER_VENDOR_ID_FILTER",
               "VK_LOADER_DRIVER_ID_FILTER", "VK_INSTANCE_LAYERS", "VK_LOADER_LAYERS_ENABLE")
RUNTIME_VARS = ("HSA_", "HIP_", "ROCM_", "ROCBLAS_", "HIPBLASLT_", "AMD_", "GPU_", "RADV_", "ACO_", "MESA_", "VK_",
                "ANV_", "INTEL_", "CUDA_", "__GL_", "GGML_", "LD_LIBRARY_PATH")
CLEARED = ("LLAMA_ARG_", "LLAMA_API_KEY")
USING = re.compile(r"using device (\S+) \((.*)\) \(([0-9A-Fa-f]{4,8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7])\)")


def root():
    """The llama.cpp folder lodger uses, and where that came from."""
    env = os.environ.get("LODGER_LLAMA_CPP")
    if env:
        return os.path.expanduser(env), "LODGER_LLAMA_CPP"
    cfg = config.get().get("llama_cpp")
    if cfg:
        return os.path.expanduser(cfg), f"llama_cpp in {config.PATH}"
    setup = os.path.join(config.DATA, "llama.cpp", "current")
    if os.path.isdir(setup):
        return setup, "lodger setup"
    found = shutil.which("llama-fit-params")
    if found:
        return os.path.dirname(os.path.realpath(found)), "PATH"
    return None, "not found"


def bin_dir():
    r, _ = root()
    if not r:
        return None
    for d in (os.path.join(r, "build", "bin"), os.path.join(r, "bin"), r):
        if os.path.exists(os.path.join(d, "llama-server")):
            return d
    return None


def tool(name):
    """Full path of a llama.cpp program (llama-server, llama-fit-params, llama-cli)."""
    d = bin_dir()
    if not d or not os.path.exists(os.path.join(d, name)):
        r, src = root()
        raise SystemExit(f"lodger can't find llama.cpp's {name} (llama.cpp: {r or 'none'}, from {src}). "
                         "Run `lodger setup` to download llama.cpp, or set llama_cpp in "
                         f"{config.PATH} or LODGER_LLAMA_CPP to your own build.")
    return os.path.join(d, name)


_FLAG_RE = re.compile(r"(?:(?<=^)|(?<=[\s,]))(--?[A-Za-z][A-Za-z0-9-]*)")
_FLAG_TOKEN_BYTES = frozenset(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
_SERVER_ONLY_FLAGS = frozenset({
    "--cache-reuse", "--slot-save-path", "--slots", "--metrics", "--props",
    "--api-key", "--api-key-file", "--host", "--port", "--webui", "--no-webui",
    "--models-dir", "--models-preset",
})
_flag_cache = {}
_flag_cache_lock = threading.Lock()


def _resolve_binary(llama_dir, binary):
    if llama_dir is None:
        d = bin_dir()
        if not d:
            return None
        p = os.path.join(d, binary)
        return p if os.path.isfile(p) else None
    base = os.path.expanduser(str(llama_dir))
    for d in (base, os.path.join(base, "build", "bin"), os.path.join(base, "bin")):
        p = os.path.join(d, binary)
        if os.path.isfile(p):
            return p
    return None


def _has_bounded_bytes(buf, needle, lo=0, hi=None):
    if hi is None:
        hi = len(buf)
    nlen = len(needle)
    start = lo
    while True:
        idx = buf.find(needle, start, hi)
        if idx < 0:
            return False
        if (idx == lo or buf[idx - 1] not in _FLAG_TOKEN_BYTES) and (
            idx + nlen == hi or buf[idx + nlen] not in _FLAG_TOKEN_BYTES
        ):
            return True
        start = idx + 1


def _elf_data_ranges(mm):
    """Byte ranges of .rodata*/.data* sections in an ELF image, or None to fall back to a full-file scan."""
    mlen = len(mm)
    if mlen < 52 or mm[:4] != b"\x7fELF":
        return None
    ei_class, ei_data = mm[4], mm[5]
    if ei_class not in (1, 2) or ei_data not in (1, 2):
        return None
    endian = "<" if ei_data == 1 else ">"
    try:
        if ei_class == 2:
            if mlen < 64:
                return None
            e_shoff = struct.unpack_from(endian + "Q", mm, 40)[0]
            e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(endian + "HHH", mm, 58)
            min_sh = 64
        else:
            e_shoff = struct.unpack_from(endian + "I", mm, 32)[0]
            e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(endian + "HHH", mm, 46)
            min_sh = 40
        if not e_shoff or not e_shnum or e_shnum > 4096 or e_shentsize < min_sh or e_shstrndx >= e_shnum:
            return None
        if e_shoff + e_shnum * e_shentsize > mlen:
            return None
        shstr_hdr = e_shoff + e_shstrndx * e_shentsize
        if ei_class == 2:
            shstr_off, shstr_sz = struct.unpack_from(endian + "QQ", mm, shstr_hdr + 24)
        else:
            shstr_off, shstr_sz = struct.unpack_from(endian + "II", mm, shstr_hdr + 16)
        if not shstr_sz or shstr_sz > (32 << 20) or shstr_off + shstr_sz > mlen:
            return None
        shstr = mm[shstr_off:shstr_off + shstr_sz]
        ranges = []
        for i in range(e_shnum):
            off = e_shoff + i * e_shentsize
            sh_name, sh_type = struct.unpack_from(endian + "II", mm, off)
            if sh_type == 8:  # SHT_NOBITS
                continue
            if ei_class == 2:
                s_off, s_sz = struct.unpack_from(endian + "QQ", mm, off + 24)
            else:
                s_off, s_sz = struct.unpack_from(endian + "II", mm, off + 16)
            if not s_sz or s_off + s_sz > mlen or sh_name >= shstr_sz:
                continue
            end = shstr.find(b"\x00", sh_name)
            name = shstr[sh_name:] if end < 0 else shstr[sh_name:end]
            if name.startswith((b".rodata", b".data", b".srodata", b".sdata")):
                ranges.append((s_off, s_off + s_sz))
        return ranges or None
    except struct.error:
        return None


def _elf_file_has_flag(path, needle):
    try:
        with open(path, "rb") as f:
            sz = os.fstat(f.fileno()).st_size
            if sz < len(needle):
                return False
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                ranges = _elf_data_ranges(mm)
                if ranges:
                    return any(_has_bounded_bytes(mm, needle, lo, hi) for lo, hi in ranges)
                return _has_bounded_bytes(mm, needle)
    except (OSError, ValueError):
        return False


def _elf_flag_targets(exe, binary=None):
    d = os.path.dirname(exe)
    base = os.path.basename(binary) if binary else os.path.basename(exe)
    is_server = "server" in base
    targets = [exe]
    seen = {exe}
    common, server = [], []

    def _collect(folder, common_pats, server_pats):
        try:
            names = sorted(os.listdir(folder))
        except OSError:
            return
        for n in names:
            if any(fnmatch.fnmatchcase(n, pat) for pat in common_pats):
                p = os.path.realpath(os.path.join(folder, n))
                if p not in seen and os.path.isfile(p):
                    seen.add(p)
                    common.append(p)
            elif is_server and any(fnmatch.fnmatchcase(n, pat) for pat in server_pats):
                p = os.path.realpath(os.path.join(folder, n))
                if p not in seen and os.path.isfile(p):
                    seen.add(p)
                    server.append(p)

    _collect(d, ("lib*common*.so*",), ("lib*server*.so*",))
    need_common, need_server = not common, is_server and not server
    if os.path.basename(d) == "bin" and (need_common or need_server):
        parent = os.path.dirname(d)
        for sub in (os.path.join(parent, "lib"), os.path.join(parent, "lib64")):
            _collect(
                sub,
                ("libllama*common*.so*", "libcommon*.so*") if need_common else (),
                ("libllama*server*.so*", "libserver*.so*") if need_server else (),
            )
    return targets + common + server


def supports_flag(llama_dir, flag, binary="llama-server"):
    """True if `binary` in `llama_dir` (or the active build when None) supports `flag`.
    ELF binaries (and their companion common/server shared libraries) are scanned directly without
    spawning a subprocess; non-ELF executables (e.g. wrapper scripts) fall back to `--help` with
    GPU backends hidden. Cached per binary + companion library stat stamps; returns False on error."""
    if not flag or not isinstance(flag, str):
        return False
    want = flag if flag.startswith("-") else "--" + flag
    try:
        needle = want.encode("ascii")
    except UnicodeEncodeError:
        return False
    path = _resolve_binary(llama_dir, binary)
    if not path:
        return False
    exe = os.path.realpath(path)
    if not os.path.isfile(exe):
        return False
    try:
        st = os.stat(exe)
        with open(exe, "rb") as f:
            magic = f.read(4)
    except OSError:
        return False
    base = os.path.basename(binary) if binary else os.path.basename(exe)
    is_server = "server" in base
    if magic == b"\x7fELF":
        targets = _elf_flag_targets(exe, binary=binary)
        stamps = []
        for p in targets:
            try:
                ps = st if p == exe else os.stat(p)
                stamps.append((p, ps.st_mtime_ns, ps.st_size))
            except OSError:
                stamps.append((p, 0, 0))
        key = (exe, base, tuple(stamps))
        with _flag_cache_lock:
            cached = _flag_cache.get(key)
            if isinstance(cached, dict) and want in cached:
                return cached[want]
        if not is_server and want in _SERVER_ONLY_FLAGS:
            hit = False
        else:
            hit = any(_elf_file_has_flag(p, needle) for p in targets)
        with _flag_cache_lock:
            entry = _flag_cache.get(key)
            if not isinstance(entry, dict):
                if len(_flag_cache) >= 64:
                    _flag_cache.clear()
                entry = {}
                _flag_cache[key] = entry
            elif len(entry) >= 256:
                entry.clear()
            entry[want] = hit
        return hit
    key = (exe, base, st.st_mtime_ns, st.st_size)
    with _flag_cache_lock:
        cached = _flag_cache.get(key)
        if isinstance(cached, frozenset):
            return want in cached
    if st.st_size > 0 and os.access(exe, os.X_OK):
        try:
            env = {
                **os.environ,
                **cpu_env(BACKENDS),
                "VK_LOADER_DRIVERS_DISABLE": "*nvidia*",
                "GGML_NO_BACKTRACE": "1",
            }
            r = subprocess.run([path, "--help"], capture_output=True, text=True, timeout=5, env=env)
            text = (r.stdout or "") + "\n" + (r.stderr or "")
            flags = frozenset(_FLAG_RE.findall(text))
        except (OSError, subprocess.SubprocessError):
            flags = frozenset()
    else:
        flags = frozenset()
    with _flag_cache_lock:
        if len(_flag_cache) >= 64:
            _flag_cache.clear()
        _flag_cache[key] = flags
    return want in flags


_ELF_NEEDED_BACKENDS = {
    "rocm": ("libamdhip64.so", "libhipblas.so", "librocblas.so"),
    "cuda": ("libcudart.so", "libcublas.so", "libcuda.so"),
    "vulkan": ("libvulkan.so",),
}
_ELF_STATIC_MARKERS = {
    "vulkan": (b"ggml_backend_vk_reg", b"ggml_vulkan"),
    "rocm": (b"hipGetDeviceCount", b"ggml_backend_hip_reg"),
    # Do not match ggml_backend_cuda_reg / ggml_cuda_init: ggml-hip also embeds them.
    "cuda": (b"cudaGetDeviceCount", b"cuDeviceGet"),
}


def _elf_needed(path):
    """Return DT_NEEDED library names from an ELF32/ELF64 file, or None if not a valid ELF."""
    try:
        with open(path, "rb") as f:
            hdr = f.read(64)
            if len(hdr) < 52 or hdr[:4] != b"\x7fELF":
                return None
            ei_class, ei_data = hdr[4], hdr[5]
            if ei_class not in (1, 2) or ei_data not in (1, 2):
                return None
            endian = "<" if ei_data == 1 else ">"
            if ei_class == 2:
                if len(hdr) < 64:
                    return None
                e_phoff, e_shoff = struct.unpack(endian + "QQ", hdr[32:48])
                e_phentsize, e_phnum, e_shentsize, e_shnum = struct.unpack(endian + "HHHH", hdr[54:62])
            else:
                e_phoff, e_shoff = struct.unpack(endian + "II", hdr[28:36])
                e_phentsize, e_phnum, e_shentsize, e_shnum = struct.unpack(endian + "HHHH", hdr[42:50])

            dyn_fmt = endian + ("QQ" if ei_class == 2 else "II")
            dyn_step = 16 if ei_class == 2 else 8

            def _parse_dyn(dyn_bytes, strtab):
                out = []
                for off in range(0, len(dyn_bytes) - dyn_step + 1, dyn_step):
                    d_tag, d_val = struct.unpack(dyn_fmt, dyn_bytes[off:off + dyn_step])
                    if d_tag == 0:
                        break
                    if d_tag == 1 and d_val < len(strtab):
                        end = strtab.find(b"\x00", d_val)
                        raw = strtab[d_val:] if end < 0 else strtab[d_val:end]
                        out.append(raw.decode("utf-8", errors="replace"))
                return out

            if e_shoff and e_shnum and e_shentsize >= (64 if ei_class == 2 else 40):
                sections = []
                for i in range(e_shnum):
                    f.seek(e_shoff + i * e_shentsize)
                    sh = f.read(e_shentsize)
                    if len(sh) < (64 if ei_class == 2 else 40):
                        return []
                    if ei_class == 2:
                        sh_type = struct.unpack(endian + "I", sh[4:8])[0]
                        sh_off, sh_size = struct.unpack(endian + "QQ", sh[24:40])
                        sh_link = struct.unpack(endian + "I", sh[40:44])[0]
                    else:
                        sh_type = struct.unpack(endian + "I", sh[4:8])[0]
                        sh_off, sh_size, sh_link = struct.unpack(endian + "III", sh[16:28])
                    sections.append((sh_type, sh_off, sh_size, sh_link))
                out = []
                for sh_type, sh_off, sh_size, sh_link in sections:
                    if sh_type == 6 and sh_size and sh_link < len(sections):
                        _, str_off, str_size, _ = sections[sh_link]
                        if not str_size or sh_size > (8 << 20) or str_size > (32 << 20):
                            continue
                        f.seek(sh_off)
                        dyn_bytes = f.read(sh_size)
                        f.seek(str_off)
                        strtab = f.read(str_size)
                        out.extend(_parse_dyn(dyn_bytes, strtab))
                return out

            if e_phoff and e_phnum and e_phentsize >= (56 if ei_class == 2 else 32):
                loads, dyn_seg = [], None
                for i in range(e_phnum):
                    f.seek(e_phoff + i * e_phentsize)
                    ph = f.read(e_phentsize)
                    if len(ph) < (56 if ei_class == 2 else 32):
                        return []
                    if ei_class == 2:
                        p_type = struct.unpack(endian + "I", ph[0:4])[0]
                        p_offset, p_vaddr, _, p_filesz = struct.unpack(endian + "QQQQ", ph[8:40])
                    else:
                        p_type, p_offset, p_vaddr, _, p_filesz = struct.unpack(endian + "IIIII", ph[0:20])
                    if p_type == 1:
                        loads.append((p_vaddr, p_filesz, p_offset))
                    elif p_type == 2:
                        dyn_seg = (p_offset, p_filesz)
                if not dyn_seg or dyn_seg[1] > (8 << 20):
                    return []
                f.seek(dyn_seg[0])
                dyn_bytes = f.read(dyn_seg[1])
                str_va = str_sz = 0
                for off in range(0, len(dyn_bytes) - dyn_step + 1, dyn_step):
                    d_tag, d_val = struct.unpack(dyn_fmt, dyn_bytes[off:off + dyn_step])
                    if d_tag == 0:
                        break
                    if d_tag == 5:
                        str_va = d_val
                    elif d_tag == 10:
                        str_sz = d_val
                if not str_va or not str_sz or str_sz > (32 << 20):
                    return []
                for va, fsz, foff in loads:
                    if va <= str_va < va + fsz:
                        f.seek(foff + (str_va - va))
                        strtab = f.read(min(str_sz, va + fsz - str_va))
                        return _parse_dyn(dyn_bytes, strtab)
            return []
    except OSError:
        return None


def _elf_static_backends(path):
    """Fallback for statically-linked ELF binaries without shared GPU DT_NEEDED entries."""
    found = set()
    try:
        with open(path, "rb") as f:
            tail = b""
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                buf = tail + chunk
                for b, markers in _ELF_STATIC_MARKERS.items():
                    if b not in found and any(m in buf for m in markers):
                        found.add(b)
                if len(found) == len(_ELF_STATIC_MARKERS):
                    break
                tail = buf[-64:]
    except OSError:
        pass
    return found


def _libs(d):
    names = set()
    for sub in (d, os.path.join(d, "..", "lib"), os.path.join(d, "..", "lib64")):
        try:
            names.update(os.listdir(sub))
        except OSError:
            pass
    return names


def backends(d=None):
    """The graphics backends this llama.cpp build has, e.g. {'rocm'} or {'vulkan'}; empty: processor only."""
    d = d or bin_dir()
    if not d:
        return set()
    names = _libs(d)
    found = {b for b, (_, lib, _) in BACKENDS.items() if any(n.startswith(lib + ".so") or n.startswith(lib + "-") for n in names)}
    if found:
        return found
    for n in ("llama-server", "llama-fit-params"):
        p = os.path.join(d, n)
        if not os.path.isfile(p):
            continue
        needed = _elf_needed(p)
        if needed is None:
            continue
        for b, libs in _ELF_NEEDED_BACKENDS.items():
            if any(dep == lib or dep.startswith(lib + ".") for dep in needed for lib in libs):
                found.add(b)
        if not found:
            found |= _elf_static_backends(p)
    return found


def cuda_major(d=None):
    """The CUDA version (12, 13 ...) a CUDA build's own runtime libraries are for, or None if it doesn't
    carry them (it then uses the system's CUDA)."""
    d = d or bin_dir()
    if not d:
        return None
    found = [re.match(r"^lib(?:cudart|cublas)\.so\.(\d+)", n) for n in _libs(d)]
    majors = {int(m.group(1)) for m in found if m}
    if not majors:
        for n in ("llama-server", "llama-fit-params"):
            p = os.path.join(d, n)
            if os.path.isfile(p):
                for dep in (_elf_needed(p) or ()):
                    m = re.match(r"^lib(?:cudart|cublas)\.so\.(\d+)", dep)
                    if m:
                        majors.add(int(m.group(1)))
    return max(majors) if majors else None


def _match(name, names):
    return any(name == n or (n.endswith("_") and name.startswith(n)) for n in names)


def child_env(env, environ=None):
    """(variables to set, names to remove) for a fenced engine given lodger's `env` (device_args): `env`
    itself, plus the runtime settings of the environment lodger runs in; removed: every card-picking
    variable lodger didn't set, and llama.cpp's own settings."""
    environ = os.environ if environ is None else environ
    put = {k: v for k, v in environ.items()
           if _match(k, RUNTIME_VARS) and k not in DEVICE_VARS and not _match(k, CLEARED)}
    put.update(env)
    drop = [k for k in DEVICE_VARS if k not in put]
    drop += sorted(k for k in environ if _match(k, CLEARED) and k not in put)
    return put, drop


def for_device(dev, devices=None, have=None, backend=None):
    """How the engine reaches `dev`: {backend, name, env}, or {why} if it can't."""
    have = backends() if have is None else have
    if not dev.known:
        return {"why": f"lodger has no backend for this card's driver ({dev.driver or 'none'})"}
    if not have:
        return {"why": "this llama.cpp build has no graphics backend (processor only)"}
    req = backend.strip().lower() if isinstance(backend, str) else None
    if req in ("", "auto"):
        req = None
    if req == "cpu":
        return {"why": "processor only was requested (backend = cpu)"}
    if req is not None:
        if req not in BACKENDS:
            return {"why": f"unknown graphics backend {backend!r}"}
        if req not in have:
            return {"why": f"requested backend {req} is not in this llama.cpp build ({', '.join(sorted(have))})"}
        if dev.vendor not in BACKENDS[req][2]:
            return {"why": f"requested backend {req} can't drive a {dev.vendor} card"}
        order = [req]
    else:
        order = [b for b in PREFER.get(dev.vendor, ()) if b in have]
    old_driver = None
    if "cuda" in order:
        major = cuda_major()
        if major and nvidia.cuda_ok(major) is False:
            need = ".".join(str(x) for x in nvidia.CUDA_DRIVER[major] if x) or "?"
            old_driver = (f"this llama.cpp's CUDA {major} build needs NVIDIA's driver {need} or newer (this PC has "
                          f"{'.'.join(map(str, nvidia.driver_version()))}); `lodger setup --backend cuda` picks one it can run")
            order.remove("cuda")
    b = order[0] if order else None
    if b is None:
        return {"why": old_driver or f"this llama.cpp build ({', '.join(sorted(have))}) can't drive a {dev.vendor} card; "
                                     "`lodger setup` can download one that can (Vulkan works on all)"}
    from . import gpu
    devices = gpu.devices() if devices is None else devices
    env = {}
    if b == "rocm":
        i = amd.kfd_index(dev)
        if i is None:
            return {"why": "ROCm doesn't list this card (no matching KFD node)"}
        env["HIP_VISIBLE_DEVICES"] = str(i)
    elif b == "cuda":
        i = nvidia.cuda_index(dev, devices)
        if i is None:
            return {"why": f"CUDA doesn't list this card (driver {dev.driver or 'none'}, not NVIDIA's)"}
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(i)
    elif b == "vulkan":
        why = vulkan_ambiguous(dev, devices)
        if why:
            return {"why": why}
        env.update(vulkan_env(dev, devices))
    return {"backend": b, "name": BACKENDS[b][0] + "0", "env": env}


def _classify_icd(path):
    base = os.path.basename(path).lower()
    is_32 = any(tok in base for tok in (".i686.", ".i386.", "32.json"))
    if base.startswith("radeon_icd"):
        return "radv", is_32
    if base.startswith(("amd_icd", "amdvlk", "amd_pro_icd")):
        return "amdvlk", is_32
    if base.startswith("nvidia_icd"):
        return "nvidia", is_32
    if base.startswith("nouveau_icd"):
        return "nvk", is_32
    raw = host.read(path)
    if not raw:
        return None, is_32
    try:
        lib = str((json.loads(raw).get("ICD") or {}).get("library_path") or "").lower()
    except (ValueError, TypeError, AttributeError):
        return None, is_32
    if "i686" in lib or "i386" in lib or "lib32" in lib.split("/"):
        is_32 = True
    if "libvulkan_radeon" in lib:
        return "radv", is_32
    if "amdvlk" in lib:
        return "amdvlk", is_32
    if "libglx_nvidia" in lib:
        return "nvidia", is_32
    if "libvulkan_nouveau" in lib:
        return "nvk", is_32
    return None, is_32


def _filter_icd_arch(items):
    if sys.maxsize > (1 << 32):
        native = [p for p, is_32 in items if not is_32]
        if native:
            return list(dict.fromkeys(native))
    return list(dict.fromkeys(p for p, _ in items))


def _preferred_icds(dev):
    """When competing Vulkan drivers for `dev`'s vendor are installed (e.g. RADV + AMDVLK, or nvidia + NVK),
    return the preferred ICD JSON paths to pin via VK_DRIVER_FILES / VK_ICD_FILENAMES; [] otherwise."""
    icds = []
    for d in _vulkan_dirs("icd.d"):
        for n in sorted(host.listdir(d)):
            if n.endswith(".json"):
                p = os.path.join(d, n)
                kind, is_32 = _classify_icd(p)
                if kind:
                    icds.append((p, kind, is_32))
    if dev.vendor == "AMD":
        radv = _filter_icd_arch([(p, i32) for p, k, i32 in icds if k == "radv"])
        amdvlk = _filter_icd_arch([(p, i32) for p, k, i32 in icds if k == "amdvlk"])
        if radv and amdvlk:
            return radv
    elif dev.vendor == "NVIDIA" and dev.driver == "nvidia":
        nv = _filter_icd_arch([(p, i32) for p, k, i32 in icds if k == "nvidia"])
        nvk = _filter_icd_arch([(p, i32) for p, k, i32 in icds if k == "nvk"])
        if nv and nvk:
            return nv
    return []


def vulkan_env(dev, devices):
    """Show the Vulkan engine only this card: Mesa's device-select layer by PCI address (DRI_PRIME) and by
    vendor:device id when that is unique, then device 0. If another vendor's card is NVIDIA, its driver
    isn't loaded at all (listing devices through it would wake it)."""
    env = {"GGML_VK_VISIBLE_DEVICES": "0",
           "DRI_PRIME": "pci-" + dev.pci.replace(":", "_").replace(".", "_"),
           "MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE": "1"}
    vd = (dev.vendor_id, dev.device_id)
    if sum((d.vendor_id, d.device_id) == vd for d in devices) == 1:
        env["MESA_VK_DEVICE_SELECT"] = f"{dev.vendor_id:04x}:{dev.device_id:04x}!"
    if dev.vendor != "NVIDIA" and any(d.vendor == "NVIDIA" for d in devices):
        env["VK_LOADER_DRIVERS_DISABLE"] = "*nvidia*"
    sel = _preferred_icds(dev)
    if sel:
        joined = ":".join(sel)
        env["VK_DRIVER_FILES"] = joined
        env["VK_ICD_FILENAMES"] = joined
    return env


def _vulkan_dirs(kind):
    """The Vulkan loader's search folders for implicit layers ('implicit_layer.d') or drivers ('icd.d')."""
    home = os.path.expanduser("~")
    dirs = [os.environ.get("XDG_CONFIG_HOME") or os.path.join(home, ".config")]
    dirs += (os.environ.get("XDG_CONFIG_DIRS") or "/etc/xdg").split(":")
    dirs += ["/etc", os.environ.get("XDG_DATA_HOME") or os.path.join(home, ".local", "share")]
    dirs += (os.environ.get("XDG_DATA_DIRS") or "").split(":") + ["/usr/local/share", "/usr/share"]   # always: a superset
    if kind == "implicit_layer.d" and os.environ.get("VK_IMPLICIT_LAYER_PATH"):
        dirs, found = [], os.environ["VK_IMPLICIT_LAYER_PATH"].split(":")
    else:
        found = []
    found = found + [os.path.join(d, "vulkan", kind) for d in dirs if d]
    if kind == "implicit_layer.d":
        found += (os.environ.get("VK_ADD_IMPLICIT_LAYER_PATH") or "").split(":")
    return list(dict.fromkeys(d for d in found if d))


def vulkan_layer():
    """Path of Mesa's device-select layer (VkLayer_MESA_device_select.json), or None if it isn't installed."""
    for d in _vulkan_dirs("implicit_layer.d"):
        for n in host.listdir(d):
            if n.startswith("VkLayer_MESA_device_select") and n.endswith(".json"):
                return os.path.join(d, n)
    return None


def software_vulkan():
    """A processor 'card' (lavapipe, SwiftShader) is installed: without the layer it is listed like a card."""
    files = [f for v in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES") for f in (os.environ.get(v) or "").split(":") if f]
    if not files:
        files = [n for d in _vulkan_dirs("icd.d") for n in host.listdir(d)]
    files += (os.environ.get("VK_ADD_DRIVER_FILES") or "").split(":")
    return any(("lvp" in n or "swiftshader" in n.lower()) for n in (os.path.basename(f) for f in files))


def vulkan_ambiguous(dev, devices):
    """Why GGML_VK_VISIBLE_DEVICES=0 might not be `dev`, or None. Mesa's device-select layer leaves only the
    chosen card in the list; without it, Vulkan lists every card (and lavapipe) in no set order, and NVIDIA's
    driver has no fdinfo to catch a wrong pick, so lodger uses the card only when it is the only one listed."""
    if vulkan_layer():
        return None
    if _preferred_icds(dev):
        listed = [d for d in devices if d.vendor == dev.vendor]
        if len(listed) > 1:
            return ("Vulkan can't be pointed at one card here: Mesa's device-select layer isn't installed "
                    "(VkLayer_MESA_device_select.json, in vulkan-mesa-layers or mesa-vulkan-drivers), so device 0 "
                    "could be another card; install it, or use the card's own backend (ROCm or CUDA build)")
        return None
    # (for another vendor's card, NVIDIA's driver is kept off: vulkan_env)
    listed = [d for d in devices if dev.vendor == "NVIDIA" or d.vendor != "NVIDIA"]
    if len(listed) > 1 or software_vulkan():
        return ("Vulkan can't be pointed at one card here: Mesa's device-select layer isn't installed "
                "(VkLayer_MESA_device_select.json, in vulkan-mesa-layers or mesa-vulkan-drivers), so device 0 "
                "could be another card; install it, or use the card's own backend (ROCm or CUDA build)")
    return None


def cpu_env(have=None):
    """Hide every card from a processor-only engine (on top of systemd's PrivateDevices where there is one)."""
    have = backends() if have is None else have
    env = {}
    if "rocm" in have:
        env.update(HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1")
    if "cuda" in have:
        env["CUDA_VISIBLE_DEVICES"] = ""
    if "vulkan" in have:
        env["GGML_VK_VISIBLE_DEVICES"] = ""
    return env


def device_args(plan_ngl, dev, n_cpu_moe=0, moe_cache_mib=0, n_cpu_ffn=0, moe_cache_cpu_share=0.0, backend=None):
    """llama.cpp options and environment for a plan: on the card (`dev`) or processor only. moe_cache_mib: the
    expert cache lodger chose itself (one set in models.toml is among the model's own options)."""
    if plan_ngl and dev is not None:
        t = for_device(dev, backend=backend) if backend else for_device(dev)
        if "why" in t:
            raise SystemExit(f"can't put the model on the graphics card: {t['why']}")
        return (["--device", t["name"], "-ngl", str(plan_ngl)]
                + (["-ncmoe", str(n_cpu_moe)] if n_cpu_moe else [])
                + (["--moe-cache-mib", str(moe_cache_mib)] if n_cpu_moe and moe_cache_mib else [])
                + (["--moe-cache-cpu-share", f"{float(moe_cache_cpu_share):g}"]
                   if n_cpu_moe and moe_cache_cpu_share and moe_cache_cpu_share > 0 else [])
                + (["--n-cpu-ffn", str(n_cpu_ffn)] if n_cpu_ffn else [])), t["env"]
    return ["--device", "none", "-ngl", "0"], cpu_env()


def check_log(text, dev):
    """llama.cpp's 'using device NAME (description) (PCI)' lines: None if they match `dev` (or haven't come
    yet), else why not. The safety net for the visibility settings above."""
    for name, desc, pci in USING.findall(text or ""):
        if pci.lower()[-12:] != dev.pci.lower()[-12:]:
            return f"llama.cpp used {name} ({desc}, {pci}), not the card lodger chose ({dev.pci})"
    return None


def describe():
    """For `lodger doctor`: where llama.cpp is and what it has."""
    r, src = root()
    d = bin_dir()
    return {"root": r, "from": src, "bin": d, "backends": sorted(backends(d)) if d else [], "cuda": cuda_major(d) if d else None,
            "llama-server": bool(d and os.path.exists(os.path.join(d, "llama-server"))),
            "llama-fit-params": bool(d and os.path.exists(os.path.join(d, "llama-fit-params"))),
            "llama-cli": bool(d and os.path.exists(os.path.join(d, "llama-cli"))),
            "kfd": bool(host.listdir("/sys/class/kfd/kfd/topology/nodes"))}
