#!/usr/bin/env python3
"""Parse the SHIPPED-binary CPU matched session (torch / cpp, f16 + q8_0).

Statistic: min-of-30 per arm per round, then min over rounds. The CPU floor
moves with the box's thermal state, which is why both arms alternate inside
each round and the order rotates — a ratio whose two sides come from different
sessions is not a measurement (RESULTS.md §21.7, AGENTS iron rule #2).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ROUNDS = sorted(p for p in ROOT.glob("r*") if p.is_dir())
ARCHES = sys.argv[1:] or ["moge2", "moge3"]


def torch_cell(arch, r):
    f = ROOT / r / f"torch_{arch}_cpu.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return {"min": d["infer_ms_min"], "p50": d["infer_ms_p50"],
            "n": len(d.get("times_ms", []))}


def cpp_cell(arch, r, quant):
    f = ROOT / r / f"latency_{arch}_518x518x1_CPU.json"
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
        print(f"  {label:18s}  -- no data")
        return None
    mins = [c["min"] for _, c in cells]
    best = min(mins)
    spread = (max(mins) - min(mins)) / min(mins) * 100.0
    detail = "  ".join(f"{n}:{c['min']:.2f}" for n, c in cells)
    print(f"  {label:18s}  min={best:9.2f} ms  spread={spread:5.2f}%  "
          f"[{detail}]  n={cells[0][1]['n']}")
    return best


for arch in ARCHES:
    print(f"\n=== {arch}, 518x518 S=1, CPU (shipped ggml 0.27.0 binary) ===")
    t = row("torch-CPU fp32",
            [(r.name, c) for r in ROUNDS if (c := torch_cell(arch, r.name))])
    for quant in ("f16", "q8_0"):
        v = row(f"cpp-CPU {quant}",
                [(r.name, c) for r in ROUNDS
                 if (c := cpp_cell(arch, r.name, quant))])
        if t and v:
            ratio = t / v
            print(f"  {'':18s}  -> vs official pytorch-cpu: "
                  f"{ratio:.4f}x  {'AHEAD' if ratio > 1 else 'BEHIND'}")
    print()
