#!/usr/bin/env python3
"""Host-side CPU load around one benchmark arm.

The idle-gated harness gates on the GPU co-tenant (cotenant.py), but
`moge2_vulkan_ctrl_r2` of the 2026-12-13 run was 20-50 % slow while the GPU
co-tenant read 0-2 % SM and 0-1 % MEM, and the benchmark's own pmon SM% was
only 31 % — i.e. the arm was NOT GPU-bound. A host-side disturbance is the
remaining candidate, so the harness now measures it instead of assuming it.

/proc/stat is snapshotted before and after the arm; busy cores over the arm are
total-minus-idle jiffies divided by wall time. The benchmark's own CPU time is
NOT subtracted (its pid is gone by the time the arm ends), so the number is an
upper bound that is comparable between arms of the same workload — which is
exactly what a gate needs.
"""
import argparse
import json
import time
from pathlib import Path

HZ = 100.0


def snap():
    parts = Path("/proc/stat").read_text().splitlines()[0].split()
    vals = [int(x) for x in parts[1:]]
    total = sum(vals)
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    return {"t": time.time(), "total": total, "idle": idle}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("snap")
    p.add_argument("--out", required=True)
    p = sub.add_parser("delta")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    args = ap.parse_args()

    if args.cmd == "snap":
        Path(args.out).write_text(json.dumps(snap()))
        return 0

    a = json.loads(Path(args.a).read_text())
    b = json.loads(Path(args.b).read_text())
    dt = b["t"] - a["t"]
    dbusy = (b["total"] - a["total"]) - (b["idle"] - a["idle"])
    cores = dbusy / (dt * HZ) if dt > 0 else 0.0
    print(f"{cores:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
