#!/usr/bin/env python3
"""cotenant.py — who else is on the GPU, and is it quiet enough to measure?

Why this exists
---------------
RESULTS.md §22.15 concluded that the moge2 CUDA mode split (30.6 / 33.3 / 36.4 ms
production min inside ONE session, same binary / GGUF / frames) is the DESKTOP
CO-TENANT's GPU share, measured with `nvidia-smi pmon -s um` while the benchmark
ran (Xorg 17 %, gnome-shell 12 %, the IDE 9 % SM against the benchmark's own
44 %). Closing that item needs a measurement taken while the co-tenant is quiet,
so the same probe has to double as a GATE: "may I measure right now?".

pmon prints one line per process per sampling interval, with the command in the
LAST column (it may contain spaces), so the first 11 fields are positional:
`gpu pid type sm mem enc dec jpg ofa fb ccpm command`. `-` means "no value" and
counts as 0. There is no timestamp and no blank line between intervals, so a new
interval is detected by a repeated pid.

Sub-commands
------------
  probe        run pmon for N seconds and summarise it
  summarize    summarise a pmon file captured earlier (e.g. during one arm)
  idle-check   probe + verdict; exit 0 = quiet enough to measure, 1 = not quiet

"Co-tenant" means every GPU process EXCEPT the pids passed with --exclude-pid
(usually the benchmark's own pid). The summary also reports the foreign COMPUTE
apps, because the decisive control in §22.15 was that ONE extra CUDA context
doubled the runtime — a graphics context and a compute context are not the same
kind of interference.
"""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path


def _num(x):
    try:
        return float(x)
    except ValueError:
        return 0.0


def parse_pmon(path):
    """-> list of intervals; each interval = list of per-process dicts."""
    samples, cur, seen = [], [], set()
    for line in Path(path).read_text(errors="replace").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 11:
            continue
        try:
            pid = int(parts[1])
        except ValueError:
            continue
        if pid in seen:                 # pmon repeats the whole process list
            samples.append(cur)
            cur, seen = [], set()
        seen.add(pid)
        cur.append({
            "gpu": parts[0],
            "pid": pid,
            "type": parts[2],
            "sm": _num(parts[3]),
            "mem": _num(parts[4]),
            "fb": _num(parts[9]),
            "cmd": " ".join(parts[11:]) if len(parts) > 11 else "",
        })
    if cur:
        samples.append(cur)
    return samples


def compute_apps():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return []
    pids = []
    for line in out.splitlines():
        line = line.strip()
        if line.isdigit():
            pids.append(int(line))
    return pids


def summarize(samples, exclude_pids=(), only_when_pid=None):
    """Co-tenant SM% per interval (sum over the non-excluded processes), plus a
    per-process breakdown. With --only-when-pid the intervals in which that pid
    was NOT present are dropped, so a pmon file captured around an arm yields
    "the co-tenant DURING the arm" instead of "around it"."""
    if only_when_pid is not None:
        samples = [s for s in samples
                   if any(r["pid"] == only_when_pid for r in s)]
    per = {}
    totals = []
    for s in samples:
        t = 0.0
        for r in s:
            key = (r["pid"], r["type"], r["cmd"])
            per.setdefault(key, []).append(r["sm"])
            if r["pid"] not in exclude_pids:
                t += r["sm"]
        totals.append(t)
    procs = []
    for (pid, typ, cmd), vals in sorted(per.items(),
                                        key=lambda kv: -statistics.median(kv[1])):
        procs.append({"pid": pid, "type": typ, "cmd": cmd, "n": len(vals),
                      "sm_med": statistics.median(vals),
                      "sm_min": min(vals), "sm_max": max(vals),
                      "excluded": pid in exclude_pids})
    out = {"n_intervals": len(samples), "procs": procs}
    if totals:
        out.update({
            "cotenant_sm_med": statistics.median(totals),
            "cotenant_sm_min": min(totals),
            "cotenant_sm_max": max(totals),
            "cotenant_sm_mean": sum(totals) / len(totals),
        })
    else:
        out.update({"cotenant_sm_med": None, "cotenant_sm_min": None,
                    "cotenant_sm_max": None, "cotenant_sm_mean": None})
    return out


def one_line(res, compute=None):
    parts = [f"intervals={res['n_intervals']}"]
    for k in ("cotenant_sm_med", "cotenant_sm_min", "cotenant_sm_max"):
        v = res.get(k)
        parts.append(f"{k.replace('cotenant_sm_', 'sm_')}="
                     + ("n/a" if v is None else f"{v:.1f}"))
    top = [f"{p['cmd'][:18] or p['pid']}({p['type']})={p['sm_med']:.0f}"
           for p in res["procs"] if not p["excluded"]][:6]
    parts.append("top=" + ",".join(top) if top else "top=-")
    if compute is not None:
        parts.append(f"compute_apps={compute}")
    return " ".join(parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--exclude-pid", type=int, action="append", default=[])
        p.add_argument("--json", default=None)
        p.add_argument("--print-procs", action="store_true")

    p = sub.add_parser("probe")
    p.add_argument("--seconds", type=int, default=10)
    p.add_argument("--file", default=None, help="keep the raw pmon output here")
    common(p)

    p = sub.add_parser("summarize")
    p.add_argument("--file", required=True)
    p.add_argument("--only-when-pid", type=int, default=None)
    common(p)

    p = sub.add_parser("idle-check")
    p.add_argument("--seconds", type=int, default=10)
    p.add_argument("--sm-max", type=float, default=5.0)
    p.add_argument("--max-compute", type=int, default=0)
    p.add_argument("--file", default=None)
    common(p)

    args = ap.parse_args()
    exclude = set(args.exclude_pid)

    if args.cmd == "probe":
        raw = args.file or "/tmp/cotenant_probe.pmon"
        with open(raw, "w") as f:
            subprocess.run(["nvidia-smi", "pmon", "-s", "um",
                            "-c", str(args.seconds), "-d", "1"],
                           stdout=f, stderr=subprocess.STDOUT, check=False)
        res = summarize(parse_pmon(raw), exclude)
        comp = compute_apps()
        res["compute_apps"] = comp
        print(one_line(res, len(comp)))
        if args.print_procs:
            for pr in res["procs"]:
                print(f"  pid={pr['pid']:>8} {pr['type']} "
                      f"sm_med={pr['sm_med']:5.1f} sm_max={pr['sm_max']:5.1f} "
                      f"n={pr['n']:3d} excluded={pr['excluded']} {pr['cmd']}")
        if args.json:
            Path(args.json).write_text(json.dumps(res, indent=2))
        return 0

    if args.cmd == "summarize":
        res = summarize(parse_pmon(args.file), exclude, args.only_when_pid)
        comp = compute_apps()
        res["compute_apps"] = comp
        print(one_line(res, len(comp)))
        if args.print_procs:
            for pr in res["procs"]:
                print(f"  pid={pr['pid']:>8} {pr['type']} "
                      f"sm_med={pr['sm_med']:5.1f} sm_max={pr['sm_max']:5.1f} "
                      f"n={pr['n']:3d} excluded={pr['excluded']} {pr['cmd']}")
        if args.json:
            Path(args.json).write_text(json.dumps(res, indent=2))
        return 0

    # idle-check
    raw = args.file or "/tmp/cotenant_idle.pmon"
    with open(raw, "w") as f:
        subprocess.run(["nvidia-smi", "pmon", "-s", "um",
                        "-c", str(args.seconds), "-d", "1"],
                       stdout=f, stderr=subprocess.STDOUT, check=False)
    res = summarize(parse_pmon(raw), exclude)
    comp = [p for p in compute_apps() if p not in exclude]
    res["compute_apps"] = comp
    med = res["cotenant_sm_med"]
    quiet = (med is not None and med <= args.sm_max
             and len(comp) <= args.max_compute)
    res["idle"] = quiet
    res["sm_max"] = args.sm_max
    print(("IDLE   " if quiet else "BUSY   ") + one_line(res, len(comp)))
    if args.print_procs:
        for pr in res["procs"]:
            print(f"  pid={pr['pid']:>8} {pr['type']} "
                  f"sm_med={pr['sm_med']:5.1f} sm_max={pr['sm_max']:5.1f} "
                  f"n={pr['n']:3d} excluded={pr['excluded']} {pr['cmd']}")
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2))
    return 0 if quiet else 1


if __name__ == "__main__":
    sys.exit(main())
