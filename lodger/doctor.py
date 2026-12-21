"""lodger doctor: what lodger sees on this PC, and what it would do with it. Only reads: it starts no model,
writes nothing, and never wakes a graphics card that is asleep (its memory isn't read then).

  lodger doctor

Paste its output into a bug report: it holds no personal files, only the hardware, the settings and paths
(your home folder is written as ~)."""
import contextlib
import glob
import http.client
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys

from . import __version__, config, engine, fence, gpu, host, neighbors, reserve
from .gpu import nvidia

GiB = 1 << 30
SHM_DIR = "/dev/shm"
SLOT_RAM_PRESSURE = 3 * GiB  # matches serve.py: tmpfs KV slots demote to disk below this MemAvailable


def gib(b):
    return f"{b / GiB:.1f} GiB"


def _unescape_mount(s):
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), s)


def _mount_fs_type(logical_path):
    """Filesystem type backing `logical_path` from /proc/self/mountinfo or /proc/mounts, or None."""
    target = os.path.normpath(logical_path)
    best_len = -1
    best_fs = None

    def consider(mp, fstype):
        nonlocal best_len, best_fs
        mp = os.path.normpath(_unescape_mount(mp))
        if mp == "/" or target == mp or target.startswith(mp.rstrip("/") + "/"):
            if len(mp) >= best_len:
                best_len = len(mp)
                best_fs = fstype

    mi = host.read("/proc/self/mountinfo")
    if mi is not None:
        for line in mi.splitlines():
            left, sep, right = line.partition(" - ")
            if not sep:
                continue
            lparts = left.split()
            rparts = right.split()
            if len(lparts) >= 5 and rparts:
                consider(lparts[4], rparts[0])
        return best_fs

    mounts = host.read("/proc/mounts")
    if mounts is not None:
        for line in mounts.splitlines():
            parts = line.split()
            if len(parts) >= 3:
                consider(parts[1], parts[2])
        return best_fs

    return None


def shm_status(path=None):
    """Read-only check of /dev/shm tmpfs availability for fast KV slot saves: (available, plain words)."""
    if path is None:
        label = SHM_DIR
        check_path = host.path(SHM_DIR)
        logical_path = SHM_DIR
    else:
        label = path
        if host.ROOT and not path.startswith(host.ROOT) and (path == SHM_DIR or path.startswith("/dev/")):
            check_path = host.path(path)
            logical_path = os.path.normpath(path)
        else:
            check_path = path
            logical_path = os.path.normpath(os.path.realpath(path))
    if not os.path.isdir(check_path):
        return False, f"{label} is not present (KV slot saves fall back to disk)"
    if not os.access(check_path, os.W_OK | os.X_OK):
        return False, f"{label} is not writable (KV slot saves fall back to disk)"
    fstype = _mount_fs_type(logical_path)
    if fstype is None:
        return False, f"{label} is not confirmed as a tmpfs mount (KV slot saves fall back to disk)"
    if fstype not in ("tmpfs", "ramfs"):
        return False, f"{label} is on {fstype}, not tmpfs (KV slot saves fall back to disk)"
    try:
        st = os.statvfs(check_path)
        free = st.f_bavail * st.f_frsize
    except OSError as ex:
        return False, f"can't read free space on {label}: {ex} (KV slot saves fall back to disk)"
    if free < GiB:
        return False, f"{label} has only {gib(free)} free (needs at least 1.0 GiB; KV slot saves fall back to disk)"
    avail = host.meminfo().get("MemAvailable")
    if avail is not None and avail < SLOT_RAM_PRESSURE:
        return False, (f"{label} tmpfs has {gib(free)} free, but RAM available is only {gib(avail)} "
                       f"(under {gib(SLOT_RAM_PRESSURE)}; KV slot saves fall back to disk)")
    return True, f"{label} tmpfs available ({gib(free)} free, fast KV slot saves)"


def dmem_status():
    """Read-only check of the cgroup v2 dmem controller (informational): (available, plain words)."""
    kind, _ = fence.mode()
    if kind == "none":
        return False, "not used (no cgroup fence)"
    ok = bool(fence.dmem_available())
    return ok, ("available (cgroup v2 dmem controller)" if ok else "not available on this kernel or cgroup")


def system():
    try:
        osr = platform.freedesktop_os_release()
        name = osr.get("PRETTY_NAME") or osr.get("NAME", "?")
    except OSError:
        name = "unknown Linux"
    u = os.uname()
    return f"{name}, Linux {u.release} ({u.machine}), Python {platform.python_version()}"


def memory():
    m = host.meminfo()
    swap = f", swap {gib(m['SwapTotal'])}" if m.get("SwapTotal") else ", no swap"
    lim = host.cgroup_limit()
    capped = f"; the cgroups lodger runs in cap it at {gib(lim[0])} ({gib(lim[1])} of that free)" if lim else ""
    return f"RAM {gib(m.get('MemTotal', 0))}, {gib(m.get('MemAvailable', 0))} available now{swap}{capped}"


def private(text, home=None):
    """The report with the home folder written as ~ (it names the user)."""
    home = (os.path.expanduser("~") if home is None else home).rstrip("/")
    if not home:
        return text
    return re.sub(re.escape(home) + r"(?=/|\b|$)", "~", text)


def missing_libs(bin_dir):
    """{library: [programs or backends that need it]} that the system's loader can't find, for llama.cpp's
    programs and the backend libraries it loads later (ldd reads them; nothing of llama.cpp runs)."""
    if not bin_dir or not shutil.which("ldd"):
        return {}
    files = [os.path.join(bin_dir, n) for n in ("llama-server", "llama-fit-params", "llama-cli")]
    for sub in (bin_dir, os.path.join(bin_dir, "..", "lib"), os.path.join(bin_dir, "..", "lib64")):
        files += sorted(glob.glob(os.path.join(sub, "libggml*.so*")) + glob.glob(os.path.join(sub, "libllama*.so*")))
    gone = {}
    for f in dict.fromkeys(os.path.realpath(f) for f in files if os.path.isfile(f)):
        try:
            r = subprocess.run(["ldd", f], capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            continue
        for line in r.stdout.splitlines():
            m = re.match(r"\s*(\S+) => not found", line)
            if m:
                gone.setdefault(m.group(1), []).append(os.path.basename(f))
    return gone


def port_health(port, path="/health"):
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        c.request("GET", path)
        resp = c.getresponse()
        body = resp.read(4096).decode(errors="replace")
        c.close()
        return f"{resp.status} {body.strip()}"
    except (OSError, http.client.HTTPException):
        return None


def ollama_health(port):
    """Short summary of Ollama's /api/tags answer (model count, not the whole JSON list)."""
    raw = port_health(port, "/api/tags")
    if raw is None:
        return None
    status, _, body = raw.partition(" ")
    if status == "200":
        with contextlib.suppress(ValueError, TypeError):
            data = json.loads(body)
            if isinstance(data, dict) and isinstance(data.get("models"), list):
                n = len(data["models"])
                return f"200 ({n} {'model' if n == 1 else 'models'})"
    return raw if len(raw) <= 120 else raw[:117] + "..."


def serving(port=8181):
    """lodger serve on this PC: (systemd unit state or None, what /health on `port` answered or None)."""
    unit = None
    if shutil.which("systemctl"):
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            r = subprocess.run(["systemctl", "--user", "show", "-P", "ActiveState,UnitFileState", "lodger.service"],
                               capture_output=True, text=True, timeout=10)
            got = [x.strip() for x in r.stdout.splitlines() if x.strip()]
            if r.returncode == 0 and len(got) == 2 and got[1]:
                unit = f"{got[0]}, {got[1]}"
    return unit, port_health(port, "/health")


def card_lines(dev, chosen):
    name = dev.name() or "unknown model"
    kind = "built-in (shares RAM)" if dev.integrated else "own memory"
    out = [f"  {dev.pci}  {dev.vendor} {name} [{dev.vendor_id:04x}:{dev.device_id:04x}]"
           + ("   <- lodger uses this one" if chosen else "")]
    out.append(f"      driver {dev.driver or 'none'}, {kind}, power {dev.power()}"
               + ("" if dev.known else ", lodger has no backend for this driver"))
    if dev.asleep():
        out.append("      memory: not read (the card is asleep; lodger doesn't wake it to look)")
    else:
        m = dev.memory()
        if m is None:
            out.append(f"      memory: unknown ({dev.why_unknown()})")
        elif dev.integrated:
            gtt = f" (the driver lets it map up to {gib(m['gtt_total'])})" if m.get("gtt_total") else ""
            out.append(f"      memory: can borrow {gib(dev.free(m))} of RAM now{gtt}")
        else:
            out.append(f"      memory: {gib(m['total'])}, {gib(m['used'])} used, {gib(m['total'] - m['used'])} free")
    screens = dev.outputs()
    if screens:
        out.append("      screens: " + ", ".join(screens))
    return out


def main(argv):
    if argv and argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            return report()
    finally:
        sys.stdout.write(private(out.getvalue()))
        sys.stdout.flush()


def report():
    checked, errors, warnings = config.check()
    try:
        cfg = config.get()
    except SystemExit:
        cfg = checked                       # a broken setting keeps its default here, and is listed
        config.use(cfg)
    problems = list(errors)
    print(f"lodger doctor {__version__} (reads only; wakes nothing)\n")
    print("System:   " + system())
    print("Memory:   " + memory())
    _, shm_msg = shm_status()
    print("Slots:    " + shm_msg)
    src, detail = gpu.power_source()
    print("Power:    " + detail)
    cfgnote = "" if os.path.exists(config.PATH) else " (not there: defaults)"
    print(f"Settings: {config.PATH}{cfgnote}")
    for e in errors:
        print("          problem: " + e)
    for w in warnings:
        print("          warning: " + w)
    on = [k for k, v in cfg["extras"].items() if v]
    if on:
        print("          extras on: " + ", ".join(on))

    devs = gpu.devices()
    chosen = gpu.choose(cfg["gpu"], devs, wake_gpu=cfg["wake_gpu"])
    print("\nGraphics:")
    if not devs:
        print("  none found")
    for d in devs:
        print("\n".join(card_lines(d, chosen is not None and d.pci == chosen.pci)))
    print(f"  setting: gpu = \"{cfg['gpu']}\"")
    kfd = host.path("/dev/kfd")
    if os.path.exists(kfd) and not os.access(kfd, os.R_OK | os.W_OK):
        print("  permission problem: /dev/kfd is not readable and writable (add user to the render/video group)")
        problems.append("no read/write permission on /dev/kfd")
    for n in sorted(host.listdir("/dev/dri")):
        if not re.fullmatch(r"renderD\d+", n):
            continue
        rp = host.path(f"/dev/dri/{n}")
        if os.path.exists(rp) and not os.access(rp, os.R_OK | os.W_OK):
            pci = host.realname(f"/sys/class/drm/{n}/device")
            where = f" ({pci})" if pci else ""
            print(f"  permission problem: /dev/dri/{n}{where} is not readable and writable (add user to the render/video group)")
            problems.append(f"no read/write permission on /dev/dri/{n}")
    if chosen is None:
        why = gpu.why_none(cfg["gpu"], devs)
        print(f"  lodger runs models on the processor only: {why}")
        if devs and cfg["gpu"] != "none":
            problems.append(why)
    else:
        if chosen.asleep() and not cfg["wake_gpu"]:
            print("  the chosen card is asleep: lodger leaves it alone until something else wakes it (wake_gpu = true to use it anyway)")
        if gpu.blocked_on_battery(chosen, cfg["gpu_on_battery"], power=(src, detail)):
            print("  on battery: lodger keeps work off the card (gpu_on_battery = true to allow it)")
        elif src == "battery" and chosen.integrated:
            print("  on battery: built-in graphics stay usable on battery")
        total = None if chosen.asleep() else chosen.total()
        if total:
            keep, why = reserve.reserve(chosen.pci, total)
            print(f"  left free for your desktop: {gib(keep)}" + (f" ({why})" if why else ""))
            r = reserve.report(chosen.pci, total)
            if r["warning"]:
                print("  note: " + r["warning"] + (f"; lodger keeps {gib(r['keep'])} at most" if r["capped"] else ""))
                problems.append("the learned desktop reserve looks too high")
        sees_all, how = neighbors.coverage(chosen)
        print("  apps lodger sees on it: " + ("all" if sees_all else "yours") + f" ({how})")
        if chosen.crash_report():
            print("  the card reset or hung in the last few minutes (the kernel holds its driver's crash report): "
                  "lodger keeps off it for now")
            problems.append("the graphics card reset or hung recently")
        hot = chosen.too_hot(starting=True)
        if hot:
            print(f"  at its critical temperature: {hot} (lodger keeps off it while it is)")
            problems.append("the graphics card is at its critical temperature")

    e = engine.describe()
    print("\nllama.cpp:")
    if not e["root"]:
        print("  not found. `lodger setup` downloads it; or set llama_cpp in the settings, or LODGER_LLAMA_CPP")
        problems.append("no llama.cpp")
    else:
        if os.path.islink(e["root"]):
            target = os.path.basename(os.path.realpath(e["root"]))
            print(f"  {e['root']} -> {target} (from {e['from']})")
        else:
            print(f"  {e['root']} (from {e['from']})")
        missing = [t for t in ("llama-server", "llama-fit-params", "llama-cli") if not e.get(t, t == "llama-cli")]
        if missing:
            print("  missing: " + ", ".join(missing))
            problems.append("llama.cpp is missing " + ", ".join(missing))
        print("  graphics backends: " + (", ".join(e["backends"]) or "none (processor only)"))
        if "rocm" in e["backends"] and chosen is not None and chosen.vendor == "AMD" and os.path.exists(host.path("/dev")) and not os.path.exists(kfd):
            print("  note: /dev/kfd is missing (ROCm kernel driver /dev/kfd not loaded)")
            problems.append("no /dev/kfd")
        if chosen is not None:
            t = engine.for_device(chosen, devs)
            if "why" in t:
                print(f"  can't use the chosen card: {t['why']}")
                problems.append(t["why"])
            else:
                env = " ".join(f"{k}={v}" for k, v in t["env"].items())
                print(f"  reaches the chosen card as {t['name']} ({env})")
        gone = missing_libs(e["bin"])
        for lib, who in sorted(gone.items()):
            print(f"  MISSING library {lib} (needed by {', '.join(sorted(set(who)))})")
        if gone:
            problems.append("llama.cpp can't load " + ", ".join(sorted(gone)) + " (install them, or `lodger setup "
                            "--backend` another build)")
        if "vulkan" in e["backends"]:
            layer = engine.vulkan_layer()
            print("  Vulkan: " + (f"Mesa's device-select layer found ({layer})" if layer else
                                  "Mesa's device-select layer NOT found (VkLayer_MESA_device_select.json): lodger uses "
                                  "Vulkan only where one card is listed"))
            if engine.software_vulkan():
                print("  Vulkan warning: software renderer (lavapipe/SwiftShader) is installed"
                      + ("; without the device-select layer lodger won't use Vulkan" if not layer else ""))
        if "cuda" in e["backends"]:
            drv = nvidia.driver_version()
            ok = nvidia.cuda_ok(e["cuda"], drv) if e["cuda"] else None
            print(f"  CUDA: build for CUDA {e['cuda'] or '? (uses the system CUDA)'}, NVIDIA driver "
                  + (".".join(map(str, drv)) if drv else "not loaded")
                  + {True: " (fine)", False: " (TOO OLD for this build)", None: ""}[ok])
            if ok is False:
                problems.append(f"NVIDIA driver too old for this llama.cpp's CUDA {e['cuda']} build")

    print()
    kind, why = fence.mode()
    print(f"\nFence:    {kind}: {why}")
    if kind == "systemd":
        capped, cwhy = fence.systemd_memory()
        print("          memory cap: " + ("the user manager has the memory controller (each unit's cap is checked "
                                         "again once it runs)" if capped else f"NOT applied ({cwhy}): the watchdog enforces it"))
        if not capped:
            problems.append("no hard memory fence")
        d, nwhy = fence.delegated()
        print("          without systemd lodger would use " + (f"its own cgroups under {d}" if d else f"no hard fence ({nwhy})"))
    elif kind == "none":
        problems.append("no hard memory fence")
    _, dmem_msg = dmem_status()
    print(f"          dmem: {dmem_msg}")
    left = fence.find_orphans()
    for o in left:
        where = o["where"] if isinstance(o["where"], str) else "processes " + ", ".join(map(str, o["where"]))
        print(f"          LEFT BEHIND: {o['name']} ({o['kind']}: {where}); the lodger that started it ({o['owner']}) is gone")
    if left:
        problems.append(f"{len(left)} model fence(s) left behind by a lodger that is gone (the next `lodger serve` "
                        "or `lodger run` stops them)")

    from . import catalog
    try:
        models, default = catalog.load()
        n = len([m for m in models.values() if not getattr(m, "skip", None)])
        print(f"Models:   {n} in {catalog.CONFIG}" + (f", default {default}" if default else ""))
    except Exception as ex:                  # a broken models.toml is a finding, not a crash
        print(f"Models:   can't read {catalog.CONFIG}: {ex}")
        problems.append("models.toml unreadable")

    serve_cfg = cfg.get("serve", {})
    port = serve_cfg.get("port", 8181)
    ollama_port = serve_cfg.get("ollama_port", 11434)
    unit, health = serving(port)
    line = ("lodger.service " + unit if unit else "no lodger.service") + \
           f"; 127.0.0.1:{port} " + (f"answers /health: {health}" if health else "doesn't answer")
    if cfg.get("ollama"):
        ohealth = ollama_health(ollama_port)
        line += f"; Ollama 127.0.0.1:{ollama_port} " + (f"answers /api/tags: {ohealth}" if ohealth else "doesn't answer")
    print("Serving:  " + line)

    print("\n" + ("All fine." if not problems else "To look at: " + "; ".join(problems)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
