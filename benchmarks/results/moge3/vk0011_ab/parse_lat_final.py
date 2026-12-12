#!/usr/bin/env python3
"""Summarise the FINAL-binary, same-session 3-backend latency run.

Input : /tmp/vk0011_lat_final/r<round>_<model>_<backend>/latency_*.json
        (run_lat_final_3backend.sh; 2 rounds x {moge3,moge2} x {cuda,vulkan,cpu},
         each a single process with --warmup 5 --repeats 30, quants f16 + q8_0)
Output: benchmarks/results/moge3/vk0011_ab/lat_final_3backend_2026-12-12.txt

Statistic: per (model, backend, quant) the MIN over the 30 per-iteration
`iterations_ms` of each round, then the MIN over the 2 rounds. min-of-N is the
contention-robust statistic this repo uses everywhere (the box has a permanent
display co-tenant). The per-round p50 is printed next to it so the spread is
visible and a bimodal run cannot hide behind the min.

The Vulkan/CUDA ratio is the number this round is about, so it is printed per
model and quant from the SAME session and the SAME binaries.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

BASE = Path("/tmp/vk0011_lat_final")
OUT = Path("/home/asher/develop/code/dl/MultiViewRecon/benchmarks/results/"
           "moge3/vk0011_ab/lat_final_3backend_2026-12-12.txt")

MODEL = {"moge3": "moge3", "moge2": "moge2"}
BACKEND = {"cuda": "CUDA0", "vulkan": "Vulkan0", "cpu": "CPU"}


def load():
    """-> {(model, backend, quant): [(round, min_ms, p50_ms, n_iter), ...]}"""
    runs = defaultdict(list)
    for d in sorted(BASE.glob("r*_*_*")):
        m = re.match(r"r(\d+)_(moge\d)_(cuda|vulkan|cpu)$", d.name)
        if not m:
            continue
        rnd, model, be = int(m.group(1)), m.group(2), m.group(3)
        for f in sorted(d.glob("latency_*.json")):
            j = json.loads(f.read_text())
            for q, e in j["entries"].items():
                it = e.get("iterations_ms") or []
                if not it:
                    continue
                runs[(model, be, q)].append(
                    (rnd, min(it), e["inference_ms"]["p50"], len(it)))
    return runs


runs = load()
out = []
w = out.append
w("FINAL-binary end-to-end latency, THREE BACKENDS, ONE SESSION (2026-12-12)")
w("binaries: build-{cpu,cuda,vulkan}/bin/vggt-cli, all linked 2026-12-12 00:34:50")
w("           (the final rebuild; the round's earlier CPU rows were measured at")
w("            00:29-00:32 on the PREVIOUS link of the same sources)")
w("protocol : bench_latency.py --repeats 30 --warmup 5, one process per")
w("           (model, backend, quant), frames /tmp/frames518_s1.bin (S=1, 518x518)")
w("stat     : min over the 30 per-iteration times, then min over the 2 rounds;")
w("           the per-round p50 is printed as the spread")
w("")
w("1. Per (model, backend, quant)")
w("")
w("   | model | backend | quant | r1 min | r1 p50 | r2 min | r2 p50 | MIN |")
w("   |-------|---------|-------|--------|--------|--------|--------|-----|")
best = {}
for (model, be, q), rs in sorted(runs.items()):
    rs = sorted(rs)
    mn = min(r[1] for r in rs)
    best[(model, be, q)] = mn
    cells = []
    for rnd in (1, 2):
        got = [r for r in rs if r[0] == rnd]
        cells += ([f"{got[0][1]:.2f}", f"{got[0][2]:.2f}"] if got
                  else ["--", "--"])
    w(f"   | {model} | {BACKEND[be]} | {q} | {cells[0]} | {cells[1]} | "
      f"{cells[2]} | {cells[3]} | **{mn:.2f}** |")
w("")
w("2. Vulkan / CUDA on the SAME binaries and the SAME session (min-of-30 x 2)")
w("")
w("   | model | quant | CUDA ms | Vulkan ms | Vulkan/CUDA |")
w("   |-------|-------|---------|-----------|-------------|")
for model in ("moge3", "moge2"):
    for q in ("f16", "q8_0"):
        cu = best.get((model, "cuda", q))
        vk = best.get((model, "vulkan", q))
        if cu and vk:
            w(f"   | {model} | {q} | {cu:.2f} | {vk:.2f} | **{vk/cu:.3f}x** |")
w("")
w("3. cpp CPU rows (for the cpu_matched3_torch_A_D_2026-12-11.txt comparison)")
w("")
w("   | model | quant | cpp CPU ms |")
w("   |-------|-------|------------|")
for model in ("moge3", "moge2"):
    for q in ("f16", "q8_0"):
        c = best.get((model, "cpu", q))
        if c:
            w(f"   | {model} | {q} | {c:.2f} |")
w("")
w("NOTE: the official torch CPU arm is NOT re-run here; the two-sided")
w("      torch-vs-cpp comparison is cpu_matched3_torch_A_D_2026-12-11.txt,")
w("      which is a matched-protocol, one-session, three-arm run. This file")
w("      only re-anchors the cpp side on the final binaries.")

OUT.write_text("\n".join(out) + "\n")
print("\n".join(out))
print(f"\nwrote {OUT}")
