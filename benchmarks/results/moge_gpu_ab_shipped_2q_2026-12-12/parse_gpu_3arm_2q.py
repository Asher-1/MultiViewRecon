#!/usr/bin/env python3
"""Parse the SHIPPED-binary 3-arm GPU session (torch / cpp-CUDA / cpp-Vulkan).

Unlike `parse_gpu_3arm.py` (f16 only) this session ran `--quants "f16 q8_0"`,
so both cpp tiers are reported; the torch arm is the official fp32 module and
is the denominator for BOTH tiers (the fleet's other rows quote the same
"q8_0 vs official fp32" convention).

Statistic: min-of-30 per arm per round, then min over rounds — contention only
ADDS latency, so the min converges to the uncontended floor. The per-round
spread is printed so a drifting session is visible instead of hidden inside one
headline number (RESULTS.md §21.7).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ROUNDS = sorted(p for p in ROOT.glob("r*") if p.is_dir())
ARCHES = sys.argv[1:] or ["moge2", "moge3"]


def torch_cell(arch, r):
    f = ROOT / r / f"torch_{arch}_cuda.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return {"min": d["infer_ms_min"], "p50": d["infer_ms_p50"],
            "n": len(d.get("times_ms", []))}


def cpp_cell(arch, r, backend, quant):
    f = ROOT / r / f"latency_{arch}_518x518x1_{backend}.json"
    if not f.exists():
        return None
    ent = json.loads(f.read_text())["entries"].get(quant)
    if not ent:
        return None
    it = ent.get("iterations_ms") or []
    if not it:
        return None
    s = sorted(it)
    return {"min": s[0], "p50": s[len(s) // 2], "n": len(s)}


def row(label, cells):
    if not cells:
        print(f"  {label:16s}  -- no data")
        return None
    mins = [c["min"] for _, c in cells]
    best = min(mins)
    spread = (max(mins) - min(mins)) / min(mins) * 100.0
    detail = "  ".join(f"{n}:{c['min']:.2f}" for n, c in cells)
    print(f"  {label:16s}  min={best:7.2f} ms  spread={spread:5.2f}%  "
          f"[{detail}]  n={cells[0][1]['n']}")
    return best


for arch in ARCHES:
    print(f"\n=== {arch}, 518x518 S=1 (shipped ggml 0.27.0 binaries) ===")
    t = row("torch-CUDA fp32",
            [(r.name, c) for r in ROUNDS
             if (c := torch_cell(arch, r.name))])
    for quant in ("f16", "q8_0"):
        for backend, name in (("CUDA0", "cpp-CUDA"), ("Vulkan0", "cpp-Vulkan")):
            v = row(f"{name} {quant}",
                    [(r.name, c) for r in ROUNDS
                     if (c := cpp_cell(arch, r.name, backend, quant))])
            if t and v:
                ratio = t / v
                print(f"  {'':16s}  -> vs official pytorch-cuda: "
                      f"{ratio:.4f}x  {'AHEAD' if ratio > 1 else 'BEHIND'}")
    print()
