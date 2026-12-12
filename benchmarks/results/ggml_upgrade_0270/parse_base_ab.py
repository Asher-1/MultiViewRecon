#!/usr/bin/env python3
"""Summarise the ggml BASE-version A/B (0.24.0 vs 0.27.0), CPU backend only.

Input : /tmp/ggml_base_ab/r<round>_<arm>_<model>/latency_*.json
Output: /tmp/ggml_base_ab_report.txt
Statistic: min over the per-iteration times, then min over the rounds; the
per-round p50 is printed so a bimodal run cannot hide behind the min.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

BASE = Path("/tmp/ggml_base_ab")
OUT = Path("/tmp/ggml_base_ab_report.txt")

runs = defaultdict(list)
for d in sorted(BASE.glob("r*_*_*")):
    m = re.match(r"r(\d+)_(base|cand)_(moge\d)$", d.name)
    if not m:
        continue
    rnd, arm, model = int(m.group(1)), m.group(2), m.group(3)
    for f in sorted(d.glob("latency_*.json")):
        j = json.loads(f.read_text())
        for q, e in j["entries"].items():
            it = e.get("iterations_ms") or []
            if not it:
                continue
            runs[(model, arm, q)].append(
                (rnd, min(it), e["inference_ms"]["p50"], len(it)))

out = []
w = out.append
w("ggml BASE-version A/B, CPU backend only (2026-12-12)")
w("BASE = 0.24.0 (456172e) + the full 13-patch stack  -> build-cpu/bin/vggt-cli")
w("CAND = 0.27.0 (a05c992) + the SAME CPU-path patch content -> /tmp/mvr027/build-cpu")
w("       (0010/0011/0012/0013 land clean; 0001/0004 ggml.h+ggml.c hunks land;")
w("        the 7 rejected hunks are .cu/.comp/ggml-vulkan.cpp, not compiled on CPU)")
w("protocol: bench_latency.py --repeats 12 --warmup 3, frames /tmp/frames518_s1.bin")
w("          (S=1, 518x518), arms ALTERNATING inside each round, arm order")
w("          flipped every round")
w("stat    : min over the per-iteration times, then min over the rounds")
w("")
w("| model | quant | arm | r1 min | r2 min | r3 min | MIN | p50 (r1) |")
w("|-------|-------|-----|--------|--------|--------|-----|----------|")
best = {}
for (model, arm, q), rs in sorted(runs.items()):
    rs = sorted(rs)
    mn = min(r[1] for r in rs)
    best[(model, arm, q)] = mn
    cells = []
    for rnd in (1, 2, 3):
        got = [r for r in rs if r[0] == rnd]
        cells.append(f"{got[0][1]:.2f}" if got else "--")
    p50 = [r[2] for r in rs if r[0] == 1]
    w(f"| {model} | {q} | {arm} | {cells[0]} | {cells[1]} | {cells[2]} | "
      f"**{mn:.2f}** | {p50[0]:.2f} |" if p50 else
      f"| {model} | {q} | {arm} | {cells[0]} | {cells[1]} | {cells[2]} | "
      f"**{mn:.2f}** | -- |")
w("")
w("| model | quant | 0.24.0 ms | 0.27.0 ms | delta | ratio |")
w("|-------|-------|-----------|-----------|-------|-------|")
for model in ("moge2", "moge3"):
    for q in ("f16", "q8_0"):
        b = best.get((model, "base", q))
        c = best.get((model, "cand", q))
        if b and c:
            w(f"| {model} | {q} | {b:.2f} | {c:.2f} | {c-b:+.2f} | "
              f"**{b/c:.4f}x** |")
w("")
w("ratio > 1 means the 0.27.0 base is FASTER.")

OUT.write_text("\n".join(out) + "\n")
print("\n".join(out))
print(f"\nwrote {OUT}")
