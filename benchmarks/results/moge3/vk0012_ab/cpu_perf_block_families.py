#!/usr/bin/env python3
"""Per-op-family cost of ONE steady block (not the per-node min sum).

WHY: the per-node MIN over 4 blocks sums to 2392.64 ms while the fastest single
block sums to 2659.54 ms -- taking the best case per node removes ~11% of real
work (each node's min comes from a different block). A two-sided comparison
against torch must therefore use ONE iteration on both sides: torch's landed
profile is a single profiled iteration (self-time sum 1647.20 ms, wall
1758.62 ms), so the ggml side has to be a single block too.

Input : cpu_perf_nodes_raw_moge3_2026-12-12.txt
Output: cpu_perf_block_families_moge3_2026-12-12.txt
"""
import re
from collections import defaultdict

RAW = ("/home/asher/develop/code/dl/MultiViewRecon/benchmarks/results/moge3/"
       "vk0012_ab/cpu_perf_nodes_raw_moge3_2026-12-12.txt")
OUT = ("/home/asher/develop/code/dl/MultiViewRecon/benchmarks/results/moge3/"
       "vk0012_ab/cpu_perf_block_families_moge3_2026-12-12.txt")

ROW = re.compile(
    r"^CPU_PERF (?P<node>\d+) (?P<fused>\d+) (?P<op>\S+) (?P<type>\S+) "
    r"(?P<nd>\d+) (?P<ne0>\d+) (?P<ne1>\d+) (?P<ne2>\d+) (?P<ne3>\d+) "
    r"(?P<us>[\d.]+)$")
TOTAL = re.compile(r"^CPU_PERF_TOTAL (?P<n>\d+) nodes$")

blocks, cur = [], None
for line in open(RAW):
    line = line.rstrip("\n")
    m = ROW.match(line)
    if m:
        if cur is None:
            cur = []
        cur.append((m.group("op"), float(m.group("us"))))
        continue
    if TOTAL.match(line):
        blocks.append(cur or [])
        cur = None

steady = blocks[2:]
sums = [sum(u for _o, u in b) for b in steady]
best = steady[sums.index(min(sums))]

# torch side, from torch_cpu_profile_moge3_2026-12-11.txt (single profiled
# iteration, self CPU time). Only the entries that map onto a ggml op family.
TORCH = [
    ("MUL_MAT (encoder linears + conv GEMM)", "addmm 786.90 + linear 1.81", 788.71),
    ("IM2COL + conv GEMM -> mkldnn", "mkldnn_convolution", 422.07),
    ("CONV_TRANSPOSE_2D", "NOT in the profile (see torch_convt_shapes)", 56.47),
    ("FLASH_ATTN_EXT", "_scaled_dot_product_flash_attention_for_cpu", 234.14),
    ("ADD", "add", 28.14),
    ("UNARY (gelu/relu)", "gelu 16.94 + clamp_min 6.00", 22.94),
    ("UPSCALE", "upsample_bilinear2d", 21.92),
    ("PAD", "replication_pad2d", 27.15),
    ("NORM", "native_layer_norm 4.27 + linalg_vector_norm 18.99", 23.26),
    ("MUL", "mul", 4.68),
    ("CONT", "copy_", 32.81),
    ("CONCAT", "cat", 1.85),
]

fam = defaultdict(lambda: [0, 0.0])
for op, us in best:
    fam[op][0] += 1
    fam[op][1] += us
total = sum(v[1] for v in fam.values())

out = []
w = out.append
w("ggml-CPU op families, ONE steady block (the fair single-iteration basis)")
w("source : cpu_perf_nodes_raw_moge3_2026-12-12.txt, the fastest of the 4")
w("         steady blocks (blocks 3-6; 1-2 are warmup)")
w(f"block  : {len(best)} nodes, {total/1000:.2f} ms")
w("torch  : torch_cpu_profile_moge3_2026-12-11.txt, ONE profiled iteration")
w("         (self CPU sum 1647.20 ms, unprofiled wall 1758.62 ms)")
w("")
w("   | ggml family | nodes | ggml ms | torch op(s) | torch ms |")
w("   |-------------|-------|---------|-------------|----------|")
for (name, tops, tms) in TORCH:
    key = name.split(" ")[0]
    n, us = fam.get(key, (0, 0.0))
    w(f"   | {name} | {n} | {us/1000:.2f} | {tops} | {tms:.2f} |")
rest = {k: v for k, v in fam.items()
        if k not in {t[0].split(" ")[0] for t in TORCH}}
for k, (n, us) in sorted(rest.items(), key=lambda kv: -kv[1][1]):
    w(f"   | {k} (unmapped) | {n} | {us/1000:.2f} | - | - |")
w(f"   | **TOTAL** | {sum(v[0] for v in fam.values())} | "
  f"**{total/1000:.2f}** | | **1647.20** |")
w("")
w("CAVEAT: the ggml MUL_MAT row covers BOTH the encoder linears and the")
w("conv-path GEMM (the conv weights are a mul_mat too), while torch splits")
w("them into addmm and mkldnn_convolution. The split on the ggml side is in")
w("cpu_perf_join_moge3_2026-12-12.txt: encoder linears 958.64 ms, conv-path")
w("GEMM 441.11 ms (both as per-node mins; the block-level ratio is the same")
w("to within the 11% min-sum effect).")

open(OUT, "w").write("\n".join(out) + "\n")
print("\n".join(out))
print(f"\nwrote {OUT}")
