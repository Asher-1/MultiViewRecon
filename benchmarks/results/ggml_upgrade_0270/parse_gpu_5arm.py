#!/usr/bin/env python3
"""Parse the five-arm GPU A/B (torch-CUDA | base 0.24 CUDA/Vulkan | cand 0.27 CUDA/Vulkan).

min-of-N per arm per round (contention only ADDS latency), then min over rounds;
the per-round spread is printed so a drifting session is visible.
"""
import json, sys
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else
            "/home/asher/develop/code/dl/MultiViewRecon/benchmarks/results/ggml_upgrade_0270/gpu_ab")
ROUNDS = sorted(p for p in ROOT.glob("r*") if p.is_dir())
ARCHES = sys.argv[2:] or ["moge2", "moge3"]


def torch_cell(arch, r):
    f = ROOT / r / f"torch_{arch}_cuda.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return {"min": d["infer_ms_min"], "p50": d["infer_ms_p50"],
            "n": len(d.get("times_ms", []))}


def cpp_cell(arch, r, tag, be, backend):
    f = ROOT / r / f"{tag}_{be}" / f"latency_{arch}_518x518x1_{backend}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    ent = d["entries"].get("f16")
    if not ent:
        return None
    it = sorted(ent.get("iterations_ms") or [])
    if not it:
        return None
    return {"min": it[0], "p50": it[len(it) // 2], "n": len(it)}


ARMS = [("torch-CUDA", lambda a, r: torch_cell(a, r)),
        ("base-CUDA", lambda a, r: cpp_cell(a, r, "base024", "cuda", "CUDA0")),
        ("base-Vulkan", lambda a, r: cpp_cell(a, r, "base024", "vulkan", "Vulkan0")),
        ("cand-CUDA", lambda a, r: cpp_cell(a, r, "cand027", "cuda", "CUDA0")),
        ("cand-Vulkan", lambda a, r: cpp_cell(a, r, "cand027", "vulkan", "Vulkan0"))]

for arch in ARCHES:
    print(f"\n=== {arch} f16, 518x518 S=1 ===")
    rows = {}
    for label, fn in ARMS:
        per_round = []
        for rd in ROUNDS:
            c = fn(arch, rd.name)
            if c:
                per_round.append((rd.name, c))
        if not per_round:
            print(f"  {label:12s}  -- no data")
            continue
        mins = [c["min"] for _, c in per_round]
        best = min(mins)
        rows[label] = best
        spread = (max(mins) - min(mins)) / min(mins) * 100.0
        detail = "  ".join(f"{n}:{c['min']:.2f}" for n, c in per_round)
        print(f"  {label:12s}  min={best:7.2f} ms  spread={spread:5.2f}%  [{detail}]  n={per_round[0][1]['n']}")
    if "torch-CUDA" in rows:
        ref = rows["torch-CUDA"]
        print("  --- speedup vs the official pytorch-CUDA arm (higher = faster) ---")
        for label in ("base-CUDA", "base-Vulkan", "cand-CUDA", "cand-Vulkan"):
            if label in rows:
                ratio = ref / rows[label]
                print(f"  {label:12s}  {rows[label]:7.2f} ms = {ratio:.4f}x  "
                      f"{'AHEAD' if ratio > 1 else 'BEHIND'}")
    if "base-CUDA" in rows and "cand-CUDA" in rows:
        print(f"  --- upgrade gain (base/cand, >1 = 0.27.0 faster) ---")
        print(f"  CUDA    {rows['base-CUDA']/rows['cand-CUDA']:.4f}x")
        if "base-Vulkan" in rows and "cand-Vulkan" in rows:
            print(f"  Vulkan  {rows['base-Vulkan']/rows['cand-Vulkan']:.4f}x")
