"""lodger measure: log live VRAM and RAM use per app while you use the PC normally, then summarize
the peaks. Read-only (sysfs + /proc); safe to run any time, even unattended.

  lodger measure [--seconds 600] [--interval 2] [--label everyday]

Writes <runs folder>/<date>-measure-<label>/samples.jsonl (one line per sample) and summary.md.
Ctrl+C stops early and still writes the summary."""
import argparse
import json
import math
import os
import re
import signal
import threading
import time

from . import config, gpu, sysmem
from .gpu import nvidia

MiB = sysmem.MiB


def sanitize_label(label):
    clean = re.sub(r"[^A-Za-z0-9._-]+", "-", (label or "").strip())
    clean = re.sub(r"\.\.+", ".", clean).strip(".-")
    return clean or "desktop"


def _make_out_dir(root, label):
    root_real = os.path.realpath(root)
    os.makedirs(root_real, exist_ok=True)
    safe = sanitize_label(label)
    stamp = time.strftime("%Y-%m-%d-%H%M%S")
    for suffix in ("", *(f"-{i}" for i in range(2, 1000))):
        cand = os.path.realpath(os.path.join(root_real, f"{stamp}-measure-{safe}{suffix}"))
        if os.path.commonpath([root_real, cand]) != root_real or cand == root_real:
            raise ValueError(f"invalid output directory: {cand}")
        try:
            os.makedirs(cand, exist_ok=False)
            return cand
        except FileExistsError:
            continue
    raise SystemExit(f"can't create measurement directory under {root_real}")


def main(argv):
    ap = argparse.ArgumentParser(prog="lodger measure", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=600)
    ap.add_argument("--interval", type=float, default=2)
    ap.add_argument("--label", default="desktop")
    ap.add_argument("--quiet", action="store_true", help="no live table")
    a = ap.parse_args(argv)
    if not (math.isfinite(a.seconds) and a.seconds > 0):
        ap.error("--seconds must be a finite positive number")
    if not (math.isfinite(a.interval) and a.interval > 0):
        ap.error("--interval must be a finite positive number")

    devs = gpu.devices()
    interval = a.interval
    if any(cd.driver == "nvidia" and nvidia.may_sleep(cd) for cd in devs) and interval <= nvidia.LINGER:
        interval = nvidia.LINGER + 1.0
        if not a.quiet:
            print(f"Note: raising --interval to {interval:g}s (> {nvidia.LINGER:g}s) so NVIDIA runtime sleep can engage",
                  flush=True)

    root = config.runs_dir()
    out = _make_out_dir(root, a.label)
    stop = threading.Event()
    old_int = signal.signal(signal.SIGINT, lambda *_: stop.set())
    old_term = signal.signal(signal.SIGTERM, lambda *_: stop.set())

    dev = gpu.choose(config.get()["gpu"], devs)
    pci = dev.pci if dev else None
    d = None
    seen_cards = {}
    peaks = {}          # app -> {vram, gtt, vram_igpu, gtt_igpu, pss}
    totals = []         # (t, vram_used, gtt_used, ram_avail, swap_used)
    t0 = time.monotonic()
    try:
        with open(os.path.join(out, "samples.jsonl"), "w") as f:
            step = 0
            while not stop.is_set():
                now = time.monotonic()
                if now - t0 >= a.seconds:
                    break
                snap = sysmem.snapshot()
                t = round(time.monotonic() - t0, 1)
                for c in snap["cards"]:
                    seen_cards[c["pci"]] = c
                card = next((c for c in snap["cards"] if c["pci"] == pci), None)
                if card is not None:
                    d = card
                mem = snap["mem"]
                row = {
                    "t": t,
                    "vram_used": card["used"] if card else 0,
                    "vram_total": card["total"] if card else 0,
                    "gtt_used": card["gtt_used"] if card else 0,
                    "ram_avail": mem.get("MemAvailable", 0),
                    "ram_total": mem.get("MemTotal", 0),
                    "swap_used": max(0, mem.get("SwapTotal", 0) - mem.get("SwapFree", 0)),
                    "apps": {},
                }
                for name, ap_ in snap["apps"].items():
                    v = ap_["vram"].get(pci, 0)
                    g = ap_["gtt"].get(pci, 0)
                    vi = sum(x for k, x in ap_["vram"].items() if k != pci)
                    gi = sum(x for k, x in ap_["gtt"].items() if k != pci)
                    if v or g or vi or gi or ap_["pss"] >= 20 * MiB:
                        row["apps"][name] = {"vram": v, "gtt": g, "vram_igpu": vi, "gtt_igpu": gi,
                                             "pss": ap_["pss"], "procs": ap_["procs"]}
                        p = peaks.setdefault(name, {"vram": 0, "gtt": 0, "vram_igpu": 0, "gtt_igpu": 0, "pss": 0})
                        for k in p:
                            p[k] = max(p[k], row["apps"][name][k])
                f.write(json.dumps(row) + "\n")
                f.flush()
                totals.append((t, row["vram_used"], row["gtt_used"], row["ram_avail"], row["swap_used"]))
                if not a.quiet:
                    live(row)
                step += 1
                rem = a.seconds - (time.monotonic() - t0)
                if rem <= 0:
                    break
                next_tick = t0 + step * interval
                wait = min(rem, max(0.0, next_tick - time.monotonic()))
                if wait > 0:
                    stop.wait(wait)
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)

    summary = summarize(out, d, peaks, totals, seen_cards=seen_cards, chosen=dev)
    print(summary)
    return 0


def live(row):
    top = sorted(row["apps"].items(),
                 key=lambda kv: -(kv[1]["vram"] * 4 + kv[1].get("gtt_igpu", 0) * 2 + kv[1]["pss"]))[:6]
    apps = "  ".join(f"{n[:14]} {v['vram'] // MiB}V/{v['pss'] // MiB}R" for n, v in top)
    print(f"{row['t']:7.1f}s  VRAM used {row['vram_used'] // MiB:5} MiB  RAM avail {row['ram_avail'] // MiB:6} MiB  | {apps}",
          flush=True)


def summarize(out, d, peaks, totals, seen_cards=None, chosen=None):
    if not totals:
        return "no samples"
    vram_peak = max(x[1] for x in totals)
    vram_min = min(x[1] for x in totals)
    gtt_peak = max(x[2] for x in totals)
    avail_min = min(x[3] for x in totals)
    swap_peak = max(x[4] for x in totals)
    total = d["total"] if d else 0
    counted_peak = 0
    if d:
        cname = d.get("card") or d["dev"].vendor
        if d["dev"].integrated and total == 0:
            card_line = (f"{len(totals)} samples over {totals[-1][0]:.0f} s. Graphics card: {cname} ({d['pci']}), "
                         f"built-in (shares RAM), screens on it: {', '.join(d['outputs']) or 'none'}.")
            vram_line = f"- VRAM used on the graphics card: {vram_peak // MiB} MiB (built-in graphics shares RAM)."
        else:
            card_line = (f"{len(totals)} samples over {totals[-1][0]:.0f} s. Graphics card: {cname} ({d['pci']}), "
                         f"{total // MiB} MiB VRAM, screens on it: {', '.join(d['outputs']) or 'none'}.")
            vram_line = (f"- VRAM used on the graphics card: lowest {vram_min // MiB} MiB, highest {vram_peak // MiB} MiB "
                         f"(so at worst {(total - vram_peak) // MiB} MiB was free).")
    elif seen_cards:
        desc = ", ".join(f"{c.get('card') or c['dev'].vendor} ({c['pci']})" for c in seen_cards.values())
        if chosen is not None:
            card_line = (f"{len(totals)} samples over {totals[-1][0]:.0f} s. Graphics card {chosen.pci} ({chosen.vendor}) "
                         f"was asleep/unread; visible graphics: {desc}.")
        else:
            card_line = f"{len(totals)} samples over {totals[-1][0]:.0f} s. Visible graphics: {desc}."
        vram_line = "- VRAM used on the primary graphics card: not read (card asleep or built-in only)."
    elif chosen is not None:
        card_line = (f"{len(totals)} samples over {totals[-1][0]:.0f} s. Graphics card {chosen.pci} ({chosen.vendor}) "
                     "was asleep/unread.")
        vram_line = "- VRAM used on the primary graphics card: not read (card asleep or unread)."
    else:
        card_line = "No graphics card found."
        vram_line = f"- VRAM used on the graphics card: lowest {vram_min // MiB} MiB, highest {vram_peak // MiB} MiB."

    lines = [
        f"# Measurement {os.path.basename(out)}",
        "",
        card_line,
        "",
        "## Whole PC",
        vram_line,
        f"- GTT (normal RAM the card borrows) highest: {gtt_peak // MiB} MiB.",
        f"- RAM available, lowest: {avail_min // MiB} MiB. Swap used, highest: {swap_peak // MiB} MiB.",
        "",
        "## Per app (highest value seen for each; peaks may come at different times)",
        "| app | VRAM on card (MiB) | GTT (MiB) | VRAM on built-in graphics (MiB) | GTT on built-in graphics (MiB) | RAM (MiB, PSS) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, p in sorted(peaks.items(),
                          key=lambda kv: -(kv[1]["vram"] * 4 + kv[1].get("gtt_igpu", 0) * 2 + kv[1]["pss"])):
        vi = p.get("vram_igpu", 0)
        gi = p.get("gtt_igpu", 0)
        if p["vram"] < MiB and p["gtt"] < MiB and vi < MiB and gi < MiB and p["pss"] < 50 * MiB:
            continue
        counted_peak += p["vram"]
        lines.append(f"| {name} | {p['vram'] // MiB} | {p['gtt'] // MiB} | {vi // MiB} | {gi // MiB} | {p['pss'] // MiB} |")
    lines += [
        "",
        f"Apps' own VRAM adds up to at most {counted_peak // MiB} MiB; the rest of the card's \"used\" is the "
        "kernel driver, firmware and the screens' frame buffers that no app owns.",
        "RAM is PSS: memory shared between processes is split between them, so the column adds up.",
    ]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(text)
    return text + f"\n(saved in {out})"
