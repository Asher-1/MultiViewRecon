#!/usr/bin/env python3
"""Summarise the FINAL-binary, same-session 3-backend latency run of the
patch-0013 round, and diff it against the vk0011 final-binary rows.

Input : /tmp/vk0013_lat_final/r<round>_<model>_<backend>/latency_*.json
        (run_lat_final_3backend.sh; 2 rounds x {moge3,moge2} x {cuda,vulkan,cpu},
         each a single process with --warmup 5 --repeats 30, quants f16 + q8_0)
Output: benchmarks/results/moge3/vk0013_ab/lat_final_3backend_2026-12-12.txt

Statistic: per (model, backend, quant) the MIN over the 30 per-iteration
`iterations_ms` of each round, then the MIN over the 2 rounds. min-of-N is the
contention-robust statistic this repo uses everywhere (the box has a permanent
display co-tenant). The per-round p50 is printed next to it so the spread is
visible and a bimodal run cannot hide behind the min.

Section 4 is the point of the round: patch 0013 changes ggml-cpu only, so the
CPU rows must move and the CUDA / Vulkan rows must NOT (the 12-cell gate log
already shows those cells byte-identical to the vk0012 baseline). The vk0011
rows are the pre-patch final-binary numbers, measured with this same protocol.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

BASE = Path("/tmp/vk0013_lat_final")
OUT = Path("/home/asher/develop/code/dl/MultiViewRecon/benchmarks/results/"
           "moge3/vk0013_ab/lat_final_3backend_2026-12-12.txt")

MODEL = {"moge3": "moge3", "moge2": "moge2"}
BACKEND = {"cuda": "CUDA0", "vulkan": "Vulkan0", "cpu": "CPU"}

# the vk0011 final-binary rows (benchmarks/results/moge3/vk0011_ab/
# lat_final_3backend_2026-12-12.txt), same protocol, same box
VK0011 = {
    ("moge3", "cuda", "f16"): 39.23, ("moge3", "cuda", "q8_0"): 36.74,
    ("moge3", "vulkan", "f16"): 46.63, ("moge3", "vulkan", "q8_0"): 45.71,
    ("moge3", "cpu", "f16"): 2472.42, ("moge3", "cpu", "q8_0"): 2489.10,
    ("moge2", "cuda", "f16"): 34.05, ("moge2", "cuda", "q8_0"): 31.44,
    ("moge2", "vulkan", "f16"): 40.45, ("moge2", "vulkan", "q8_0"): 39.45,
    ("moge2", "cpu", "f16"): 2237.64, ("moge2", "cpu", "q8_0"): 2213.81,
}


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
w("binaries: build-{cpu,cuda,vulkan}/bin/vggt-cli, all linked 2026-12-12 14:07")
w("           (the rebuild after ggml patch 0013 landed)")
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
w("3. patch 0013 delta: vk0011 final binaries -> vk0013 final binaries")
w("   (patch 0013 is CPU-only; CUDA / Vulkan must not move)")
w("")
w("   | model | backend | quant | vk0011 ms | vk0013 ms | delta | ratio |")
w("   |-------|---------|-------|-----------|-----------|-------|-------|")
for model in ("moge3", "moge2"):
    for be in ("cpu", "cuda", "vulkan"):
        for q in ("f16", "q8_0"):
            new = best.get((model, be, q))
            old = VK0011.get((model, be, q))
            if new is None or old is None:
                continue
            w(f"   | {model} | {BACKEND[be]} | {q} | {old:.2f} | {new:.2f} | "
              f"{new-old:+.2f} | **{old/new:.4f}x** |")
w("")
w("NOTE: the official torch CPU arm is NOT re-run here. The two-sided")
w("      torch-vs-cpp comparison stays cpu_matched3_torch_A_D_2026-12-11.txt")
w("      (matched protocol, one session, three arms); this file only re-anchors")
w("      the cpp side on the patch-0013 binaries. The same-binary A/B that")
w("      isolates the patch is cpu_convt_e2e_2arm_2026-12-12.txt.")

OUT.write_text("\n".join(out) + "\n")
print("\n".join(out))
print(f"\nwrote {OUT}")
