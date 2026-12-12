#!/usr/bin/env python3
"""Parse the three-arm GPU A/B produced by gpu_3arm_ab.sh.

Per arm per round the harness already wrote a JSON with the raw per-iteration
times. Here we take min-of-N over the iterations (contention only ADDS latency,
so the min converges to the uncontended floor) and then min over rounds, and we
also report the per-round spread so a session that drifted is visible instead
of being hidden inside a single headline number.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ROUNDS = sorted(p for p in ROOT.glob("r*") if p.is_dir())


def torch_cell(arch, r):
    f = ROOT / r / f"torch_{arch}_cuda.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return {"min": d["infer_ms_min"], "p50": d["infer_ms_p50"],
            "n": len(d.get("times_ms", []))}


def cpp_cell(arch, r, backend):
    f = ROOT / r / f"latency_{arch}_518x518x1_{backend}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    ent = d["entries"].get("f16")
    if not ent:
        return None
    it = ent.get("iterations_ms") or []
    if not it:
        return None
    s = sorted(it)
    return {"min": s[0], "p50": s[len(s) // 2], "n": len(s)}


ARMS = [("torch-CUDA", torch_cell, None),
        ("cpp-CUDA", cpp_cell, "CUDA0"),
        ("cpp-Vulkan", cpp_cell, "Vulkan0")]

ARCHES = sys.argv[1:] or ["moge2", "moge3"]

for arch in ARCHES:
    print(f"\n=== {arch} f16, 518x518 S=1 ===")
    rows = {}
    for label, fn, backend in ARMS:
        per_round = []
        for rd in ROUNDS:
            c = fn(arch, rd.name, backend) if backend else fn(arch, rd.name)
            if c:
                per_round.append((rd.name, c))
        if not per_round:
            print(f"  {label:12s}  -- no data")
            continue
        mins = [c["min"] for _, c in per_round]
        p50s = [c["p50"] for _, c in per_round]
        best = min(mins)
        rows[label] = best
        spread = (max(mins) - min(mins)) / min(mins) * 100.0
        detail = "  ".join(f"{n}:{c['min']:.2f}" for n, c in per_round)
        print(f"  {label:12s}  min={best:7.2f} ms  p50/round={p50s}  "
              f"spread={spread:.2f}%  [{detail}]  n={per_round[0][1]['n']}")
    if "torch-CUDA" in rows:
        ref = rows["torch-CUDA"]
        print(f"  --- speedup vs the official pytorch-CUDA arm (higher = faster) ---")
        for label in ("cpp-CUDA", "cpp-Vulkan"):
            if label in rows:
                ratio = ref / rows[label]
                verdict = "AHEAD" if ratio > 1.0 else "BEHIND"
                print(f"  {label:12s}  {rows[label]:7.2f} ms  = {ratio:.4f}x  {verdict}")
