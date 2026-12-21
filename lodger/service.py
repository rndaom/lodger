"""lodger service: start `lodger serve` with your desktop session, through a systemd user unit.

  lodger service install [--no-gpu] [--idle MIN] [--ollama] [--port PORT] [--ollama-port PORT]
                         [--api-key-file PATH] [--pause SERVICE] [--backend NAME] [--leave-gpu MiB]
                         [--threads N] [--default MODEL] [--min-ctx N] [--from-config]
                         [--force] [--no-start]
  lodger service remove
  lodger service status

install writes ~/.config/systemd/user/lodger.service for the lodger you ran it with (so it works however lodger
was installed: pipx, uv tool, pip, a checkout's bin/lodger), then enables and starts it. Starting holds no
memory: the model loads on the first request and unloads after --idle minutes unused (10 by default). A unit
that a package installed (in /usr/lib/systemd/user) is used as it is: install only enables it. A unit file you
wrote or linked yourself is left alone unless you add --force.

remove stops and disables the service, and deletes the unit file if `lodger service install` wrote it."""
import argparse
import math
import os
import re
import shutil
import subprocess
import sys

from . import config, plan as planner

UNIT = "lodger.service"
MARK = "# Written by `lodger service install`"

TEMPLATE = """# lodger serve: http://127.0.0.1:8181/v1 (only this PC can reach it).
# Starts with your desktop session and stops when you log out. Serves every model in
# ~/.config/lodger/models.toml, one at a time. {idle}
{mark}[Unit]
Description=lodger: local AI that steps aside for your apps
PartOf=graphical-session.target
After=graphical-session.target

[Service]
ExecStart={exe} serve{flags}
# `systemctl --user reload lodger`: read models.toml again
ExecReload=/bin/kill -HUP $MAINPID
Environment=PYTHONUNBUFFERED=1
{service_extra}# lodger stops its model itself on SIGTERM; give it time to
TimeoutStopSec=40
Restart=on-failure
RestartSec=30

[Install]
WantedBy=graphical-session.target
"""


def unit_dir():
    return os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "systemd", "user")


def unit_path():
    return os.path.join(unit_dir(), UNIT)


def command(argv0=None, which=shutil.which, exe=None):
    """The lodger command to put in the unit: the one running now when it is a `lodger` script (bin/lodger
    in a checkout, ~/.local/bin/lodger), else `lodger` on PATH, else this Python with `-m lodger.cli`.
    Links are kept as they are, so an upgrade that moves the real file doesn't break the unit."""
    argv0 = sys.argv[0] if argv0 is None else argv0
    if os.path.basename(argv0) == "lodger" and os.path.isfile(argv0):
        return [os.path.abspath(argv0)]
    found = which("lodger")
    if found:
        return [os.path.abspath(found)]
    return [exe or sys.executable, "-m", "lodger.cli"]


def exec_line(cmd, home=None):
    """ExecStart's command: quoted where needed, % doubled (systemd specifiers), the home folder as %h."""
    home = (os.path.expanduser("~") if home is None else home).rstrip("/")
    out = []
    for i, part in enumerate(cmd):
        lead = ""
        if i == 0 and home and part.startswith(home + "/"):
            lead, part = "%h", part[len(home):]
        part = lead + part.replace("%", "%%")
        if not part or re.search(r"[\s\"'\\;]", part):
            part = '"' + part.replace("\\", "\\\\").replace('"', '\\"') + '"'
        out.append(part)
    return " ".join(out)


def _systemd_val(val):
    part = str(val).replace("%", "%%")
    if not part or re.search(r"[\s\"'\\;]", part):
        return '"' + part.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return part


def _checkout_root():
    root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    if os.path.isdir(os.path.join(root, "lodger")) and os.path.isfile(os.path.join(root, "pyproject.toml")):
        return root
    return None


def render(cmd, gpu=True, idle=10, ollama=False, mark=True, home=None,
           port=None, api_key_file=None, ollama_port=None, pause=(),
           backend=None, leave_gpu=None, threads=None, default=None, min_ctx=None,
           from_config=False):
    flag_args = []
    if from_config:
        if gpu is True and backend != "cpu":
            flag_args.append("--allow-gpu")
        elif gpu is False:
            flag_args.append("--no-gpu")
        if idle is not None:
            flag_args.extend(["--idle", f"{idle:g}"])
    else:
        if gpu and backend != "cpu":
            flag_args.append("--allow-gpu")
        if idle:
            flag_args.extend(["--idle", f"{idle:g}"])
    if ollama:
        flag_args.append("--ollama")
    if port is not None:
        flag_args.extend(["--port", str(port)])
    if api_key_file is not None:
        flag_args.extend(["--api-key-file", api_key_file])
    if ollama_port is not None:
        flag_args.extend(["--ollama-port", str(ollama_port)])
    if backend is not None:
        flag_args.extend(["--backend", str(backend)])
    if leave_gpu is not None:
        flag_args.extend(["--leave-gpu", str(leave_gpu)])
    if threads is not None:
        flag_args.extend(["--threads", str(threads)])
    if default is not None:
        flag_args.extend(["--default", str(default)])
    if min_ctx is not None:
        flag_args.extend(["--min-ctx", str(min_ctx)])
    for svc in (pause or ()):
        flag_args.extend(["--pause", svc])
    flags = (" " + exec_line(flag_args, home="")) if flag_args else ""
    if from_config and idle is None:
        said = "Options not set here are read from ~/.config/lodger/config.toml."
    else:
        said = (f"A model loads on the first request for it and unloads\n# after {idle:g} minutes unused, so lodger "
                "holds no memory while you don't use it." if idle else "A model stays loaded once a request loaded it.")
    service_extra = ""
    if len(cmd) >= 3 and cmd[1:3] == ["-m", "lodger.cli"]:
        croot = _checkout_root()
        if croot:
            service_extra = (f"WorkingDirectory={croot.replace('%', '%%')}\n"
                             f"Environment={_systemd_val('PYTHONPATH=' + croot)}\n")
    return TEMPLATE.format(exe=exec_line(cmd, home), flags=flags, idle=said, service_extra=service_extra,
                           mark=(MARK + "; `lodger service remove` deletes it.\n") if mark else "")


def systemctl(*args, run=subprocess.run):
    """(exit code, output) of `systemctl --user ARGS`; (None, why) if there is no systemctl."""
    if not shutil.which("systemctl"):
        return None, "systemctl not found"
    try:
        r = run(["systemctl", "--user", *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as ex:
        return None, str(ex)
    return r.returncode, (r.stdout + r.stderr).strip()


def user_manager():
    """Whether a systemd user manager answers (None if yes, else why not)."""
    code, out = systemctl("is-system-running")
    if code is None:
        return out
    if out.splitlines() and out.splitlines()[0].strip() in ("running", "degraded", "starting", "initializing", "maintenance"):
        return None
    return out or "no systemd user session"


def fragment():
    """Where systemd reads lodger.service from now ('' if it doesn't know one)."""
    code, out = systemctl("show", "-P", "FragmentPath", UNIT)
    return out.strip() if code == 0 else ""


def ours(path):
    try:
        with open(path) as f:
            return MARK in f.read()
    except OSError:
        return False


def install(a):
    config.get()                                     # a broken config.toml stops here, not in the service
    why = user_manager()
    if why:
        raise SystemExit(f"lodger service needs a systemd user session ({why}). Without one, start `lodger serve"
                         f"{' --allow-gpu' if a.gpu else ''}` from your desktop's autostart instead.")
    port = getattr(a, "port", None)
    api_key_file = getattr(a, "api_key_file", None)
    ollama_port = getattr(a, "ollama_port", None)
    pause = [p.strip() for p in (getattr(a, "pause", None) or [])]
    backend = getattr(a, "backend", None)
    leave_gpu = getattr(a, "leave_gpu", None)
    threads = getattr(a, "threads", None)
    default = getattr(a, "default", None)
    min_ctx = getattr(a, "min_ctx", None)
    from_config = bool(getattr(a, "from_config", False))
    if api_key_file is not None:
        api_key_file = os.path.abspath(os.path.expanduser(api_key_file))
        if not os.path.isfile(api_key_file):
            print(f"Note: {api_key_file} does not exist yet.")
    custom = (
        from_config or (not a.gpu) or (a.idle != 10) or bool(a.ollama)
        or (port is not None) or (api_key_file is not None) or (ollama_port is not None)
        or bool(pause) or (backend is not None) or (leave_gpu is not None)
        or (threads is not None) or (default is not None) or (min_ctx is not None)
    )

    path = unit_path()
    frag = fragment()
    _, was_active = systemctl("is-active", UNIT)
    wrote = False
    if frag and os.path.realpath(frag) != os.path.realpath(path) and not os.path.lexists(path) and not a.force and not custom:
        print(f"Using the installed unit {frag} (from a package) as it is.")
    else:
        text = render(command(), a.gpu, a.idle, a.ollama, port=port, api_key_file=api_key_file,
                      ollama_port=ollama_port, pause=pause, backend=backend, leave_gpu=leave_gpu,
                      threads=threads, default=default, min_ctx=min_ctx, from_config=from_config)
        if os.path.lexists(path) and not a.force:
            if os.path.islink(path) or not ours(path):
                raise SystemExit(f"{path} is already there and `lodger service install` didn't write it"
                                 f"{' (it is a link to ' + os.path.realpath(path) + ')' if os.path.islink(path) else ''}: "
                                 "it is left alone. --force replaces it.")
        os.makedirs(unit_dir(), exist_ok=True)
        old = None
        if os.path.isfile(path):
            with open(path) as f:
                old = f.read()
        if old != text:
            tmp = path + ".new"
            with open(tmp, "w") as f:
                f.write(text)
            if os.path.islink(path):
                os.remove(path)
            os.replace(tmp, path)
            wrote = True
            print(f"Wrote {path}")
        else:
            print(f"{path} is up to date")
        code, out = systemctl("daemon-reload")
        if code:
            raise SystemExit(f"systemctl --user daemon-reload failed: {out}")
    code, drop = systemctl("show", "-P", "DropInPaths", UNIT)
    if code == 0 and drop:
        print(f"Note: drop-in files change this unit and win over it: {drop}")
    code, out = systemctl("enable", *([] if a.no_start else ["--now"]), UNIT)
    if code:
        raise SystemExit(f"systemctl --user enable failed: {out}")
    if wrote and was_active == "active" and not a.no_start:
        rcode, rout = systemctl("restart", UNIT)
        if rcode:
            raise SystemExit(f"systemctl --user restart failed: {rout}")
        print("Restarted lodger.service with the updated settings.")
    code, active = systemctl("is-active", UNIT)
    print(f"lodger serve starts with your desktop session; now {active or 'unknown'}.")
    gcode, gstate = systemctl("is-active", "graphical-session.target")
    if gcode != 0 or gstate != "active":
        print(f"Warning: graphical-session.target is not active ({gstate or 'inactive'}); lodger.service may not "
              "start automatically until you run `systemctl --user start lodger` or use WantedBy=default.target.")
    print("Logs: journalctl --user -u lodger -f")
    return 0


def remove(a):
    why = user_manager()
    if why:
        raise SystemExit(f"no systemd user session ({why}): nothing to remove")
    frag = fragment()
    path = unit_path()
    code, out = systemctl("disable", "--now", UNIT)
    if code is None:
        raise SystemExit(f"systemctl --user disable failed: {out}")
    if code != 0:
        if not os.path.lexists(path) and not frag:
            print("lodger.service is not installed")
            return 0
        _, active = systemctl("is-active", UNIT)
        if active == "active":
            raise SystemExit(f"systemctl --user disable failed (service still active): {out}")
        print(f"Warning: systemctl --user disable --now returned {code}: {out}")
    if os.path.isfile(path) and not os.path.islink(path) and ours(path):
        os.remove(path)
        dcode, dout = systemctl("daemon-reload")
        if dcode:
            print(f"Warning: systemctl --user daemon-reload failed: {dout}")
        print(f"Stopped, disabled and removed {path}")
    elif os.path.lexists(path):
        print(f"Stopped and disabled; {path} was not written by `lodger service install`, so it stays")
    else:
        rem = fragment()
        print("Stopped and disabled" + (f" ({rem} stays: a package installed it)" if rem else ""))
    return 0


def status(a):
    why = user_manager()
    if why:
        print(f"no systemd user session ({why})")
        return 1
    _, enabled = systemctl("is-enabled", UNIT)
    _, active = systemctl("is-active", UNIT)
    frag = fragment()
    print(f"{UNIT}: {enabled or 'not installed'}, {active or 'unknown'}" + (f" ({frag})" if frag else ""))
    code, out = systemctl("show", "-P", "ExecStart", UNIT)
    if code == 0 and out:
        argv = out.split("argv[]=", 1)[-1].split(" ;", 1)[0] if "argv[]=" in out else out
        print("runs: " + argv)
    return 0 if active == "active" else 3


def main(argv):
    ap = argparse.ArgumentParser(prog="lodger service", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("install", help="write, enable and start the user unit")
    i.add_argument("--allow-gpu", dest="gpu", action="store_true", default=None,
                   help="allow using the graphics card (default unless --from-config or --backend cpu)")
    i.add_argument("--no-gpu", dest="gpu", action="store_false", default=None,
                   help="processor only (default: use the card while it's free)")
    i.add_argument("--idle", type=float, default=None, metavar="MIN",
                   help="unload a model after MIN minutes unused (0: never; default 10)")
    i.add_argument("--ollama", action="store_true", help="also answer Ollama's API on 127.0.0.1:11434")
    i.add_argument("--port", type=int, default=None, metavar="PORT", help="listen port for the OpenAI/Anthropic API (default: config/8181)")
    i.add_argument("--ollama-port", type=int, default=None, metavar="PORT", help="listen port for the Ollama API (default: config/11434)")
    i.add_argument("--api-key-file", default=None, metavar="PATH", help="file holding the API bearer key")
    i.add_argument("--pause", action="append", default=[], metavar="SERVICE",
                   help="systemd user service to pause while lodger uses the card (repeatable)")
    i.add_argument("--backend", choices=config.SERVE_BACKENDS, default=None,
                   help="graphics backend preference (auto, rocm, cuda, vulkan, cpu)")
    i.add_argument("--leave-gpu", type=int, default=None, metavar="MiB",
                   help="extra graphics memory to leave free")
    i.add_argument("--threads", type=int, default=None, metavar="N",
                   help="processor threads for llama-server")
    i.add_argument("--default", default=None, metavar="MODEL",
                   help="model to load when a request doesn't name one")
    i.add_argument("--min-ctx", type=int, default=None, metavar="N",
                   help="minimum context length in words/tokens")
    i.add_argument("--from-config", action="store_true",
                   help="let [serve] in config.toml control unset options (omit default --allow-gpu and --idle)")
    i.add_argument("--force", action="store_true", help="replace a lodger.service that lodger didn't write")
    i.add_argument("--no-start", action="store_true", help="enable it, but start it only at the next login")
    sub.add_parser("remove", help="stop and disable it; delete the unit if lodger wrote it")
    sub.add_parser("status", help="installed, enabled, running?")
    a = ap.parse_args(argv)
    if a.cmd == "install":
        if a.backend == "cpu" and a.gpu is True:
            ap.error("--allow-gpu cannot be used with --backend cpu")
        if not a.from_config:
            if a.gpu is None:
                a.gpu = (a.backend != "cpu")
            if a.idle is None:
                a.idle = 10
        if a.idle is not None and (not math.isfinite(a.idle) or a.idle < 0):
            ap.error("--idle must be a finite non-negative number")
        if a.port is not None and not (1 <= a.port <= 65535):
            ap.error("--port must be between 1 and 65535")
        if a.ollama_port is not None and not (1 <= a.ollama_port <= 65535):
            ap.error("--ollama-port must be between 1 and 65535")
        if a.leave_gpu is not None and a.leave_gpu < 0:
            ap.error("--leave-gpu can't be negative")
        if a.threads is not None and a.threads < 1:
            ap.error("--threads must be at least 1")
        if a.default is not None and not a.default.strip():
            ap.error("--default can't be empty")
        if a.min_ctx is not None and a.min_ctx < planner.SMALLEST_CTX:
            ap.error(f"--min-ctx must be at least {planner.SMALLEST_CTX} words")
        if a.api_key_file is not None and not a.api_key_file.strip():
            ap.error("--api-key-file can't be empty")
        if any(not p.strip() for p in a.pause):
            ap.error("--pause service name can't be empty")
    return {"install": install, "remove": remove, "status": status}[a.cmd](a)
