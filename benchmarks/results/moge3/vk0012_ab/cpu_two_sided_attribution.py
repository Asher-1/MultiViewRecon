#!/usr/bin/env python3
"""Two-sided CPU attribution, ONE iteration on each side, joined per node.

Input : cpu_perf_nodes_raw_moge3_2026-12-12.txt (patch-0012 logger, 6 blocks)
        /tmp/moge3_cpu_post0011.dot             (same binary, node index in label)
        benchmarks/results/moge3/vk0011_ab/torch_cpu_profile_moge3_2026-12-11.txt
        benchmarks/results/moge3/vk0012_ab/torch_convt_shapes_2026-12-12.txt
Output: cpu_two_sided_attribution_moge3_2026-12-12.txt

Basis: ONE iteration on each side. ggml = the fastest of the 4 steady blocks
(the per-node min sum understates by ~11% because each node's min comes from a
different block); torch = the single profiled iteration (self-CPU sum 1647.20
ms, unprofiled wall 1758.62 ms).

Families are derived from the node's src0/src1 shapes, NOT from the dst shape:
the 120 MUL_MAT nodes with dst (1024,1370) are 96 x src0{1024,1024} (qkv/proj)
and 24 x src0{4096,1024} (fc2), a 4x FLOP difference hidden behind one row.
"""
import re
from collections import defaultdict

RAW = ("/home/asher/develop/code/dl/MultiViewRecon/benchmarks/results/moge3/"
       "vk0012_ab/cpu_perf_nodes_raw_moge3_2026-12-12.txt")
DOT = "/tmp/moge3_cpu_post0011.dot"
OUT = ("/home/asher/develop/code/dl/MultiViewRecon/benchmarks/results/moge3/"
       "vk0012_ab/cpu_two_sided_attribution_moge3_2026-12-12.txt")

PTR = re.compile(r'^\s*"(0x[0-9a-f]+)"')
NODE = re.compile(r'label="(?P<name>[^"|]*)\s*\((?P<type>[a-z0-9_]+)\)\|'
                  r'(?P<id>\d+) \[(?P<shape>[^\]]*)\] \| <x>(?P<op>[^"]*)"')
CONST = re.compile(r'label="<x>(?P<name>[^"|]*)\s*\((?P<type>[a-z0-9_]+)\)\|'
                   r'CONST (?P<id>\d+) \[(?P<shape>[^\]]*)\]"')
EDGE = re.compile(r'"(?P<src>0x[0-9a-f]+)"\s*->\s*"(?P<dst>0x[0-9a-f]+)"'
                  r'[^]]*label\s*=\s*"src (?P<idx>\d+)"')

nodes, consts, edges = {}, {}, defaultdict(dict)
for line in open(DOT):
    m = NODE.search(line)
    if m:
        p = PTR.match(line)
        if p:
            nodes[p.group(1)] = (int(m.group("id")), m.group("op").strip(),
                                  tuple(int(x) for x in m.group("shape").split(",")))
        continue
    m = CONST.search(line)
    if m:
        p = PTR.match(line)
        if p:
            consts[p.group(1)] = tuple(int(x) for x in m.group("shape").split(","))
        continue
    m = EDGE.search(line)
    if m:
        edges[m.group("dst")][int(m.group("idx"))] = m.group("src")

def shape_of(ptr):
    if ptr in nodes:
        return nodes[ptr][2]
    if ptr in consts:
        return consts[ptr]
    return ()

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
        cur.append((int(m.group("node")), m.group("op"), float(m.group("us"))))
        continue
    if TOTAL.match(line):
        blocks.append(cur or [])
        cur = None

steady = blocks[2:]
sums = [sum(u for _n, _o, u in b) for b in steady]
best = steady[sums.index(min(sums))]

id2ptr = {v[0]: p for p, v in nodes.items()}

def family(node, op, ptr):
    """classify by src shapes"""
    if op == "MUL_MAT":
        s = edges.get(ptr, {})
        s0, s1 = shape_of(s.get(0, "")), shape_of(s.get(1, ""))
        if len(s0) >= 2 and len(s1) >= 2:
            k0, n0 = s0[0], s0[1]
            k1, m1 = s1[0], s1[1]
            if k0 == k1 and m1 == 1370:
                return "MUL_MAT encoder linears (qkv/proj/fc1/fc2)"
            if k0 == k1 and m1 in (1369,):
                return "MUL_MAT patch-embed / head"
            # conv path: src0 is the im2col dst {Cin*KH*KW, N*OH*OW} and src1
            # is the small weight {Cin*KH*KW, Cout} -- the roles are INVERTED
            # relative to the encoder linears
            if k0 == k1 and s1[1] <= 256 and s0[1] >= 5476:
                return "MUL_MAT conv-path GEMM (im2col dst x weight)"
            return "MUL_MAT other"
        return "MUL_MAT other"
    if op == "IM2COL":
        return "IM2COL (conv im2col)"
    return op

fam = defaultdict(lambda: [0, 0.0])
for (node, op, us) in best:
    ptr = id2ptr.get(node)
    f = family(node, op, ptr) if ptr else op
    fam[f][0] += 1
    fam[f][1] += us
total = sum(v[1] for v in fam.values())

# torch side: ONE profiled iteration, self CPU time.
TORCH = {
    "MUL_MAT encoder linears (qkv/proj/fc1/fc2)":
        ("aten::addmm 786.90 + aten::linear 1.81", 788.71),
    "MUL_MAT conv-path GEMM (im2col dst x weight)":
        ("(part of mkldnn_convolution, see IM2COL row)", 0.0),
    "IM2COL (conv im2col)":
        ("aten::mkldnn_convolution 422.07 + aten::_convolution 30.49", 452.56),
    "CONV_TRANSPOSE_2D":
        ("NOT in the profiler; measured: torch_convt_shapes_2026-12-12.txt",
         56.47),
    "FLASH_ATTN_EXT":
        ("aten::_scaled_dot_product_flash_attention_for_cpu", 234.14),
    "ADD": ("aten::add", 28.14),
    "UNARY": ("aten::gelu 16.94 + aten::clamp_min 6.00", 22.94),
    "UPSCALE": ("aten::upsample_bilinear2d", 21.92),
    "PAD": ("aten::replication_pad2d", 27.15),
    "NORM": ("native_layer_norm 4.27 + linalg_vector_norm 18.99", 23.26),
    "MUL": ("aten::mul", 4.68),
    "CONT": ("aten::copy_", 32.81),
    "CONCAT": ("aten::cat", 1.85),
}

out = []
w = out.append
w("TWO-SIDED CPU ATTRIBUTION, one iteration per side, joined per node")
w("ggml : patch-0012 logger, fastest of the 4 steady blocks, moge3 f16 CPU")
w("torch: official moge3 CPU arm, 24 threads, mkldnn, one profiled iteration")
w("")
w("   | family | nodes | ggml ms | torch op(s) | torch ms | gap |")
w("   |--------|-------|---------|-------------|----------|-----|")
gap_total = 0.0
for f, (n, us) in sorted(fam.items(), key=lambda kv: -kv[1][1]):
    tops, tms = TORCH.get(f, ("-", 0.0))
    gap = us / 1000.0 - tms
    if tms:
        gap_total += gap
    w(f"   | {f} | {n} | {us/1000:.2f} | {tops} | "
      f"{tms:.2f} | {gap:+.2f} |")
w(f"   | **TOTAL** | {sum(v[0] for v in fam.values())} | "
  f"**{total/1000:.2f}** | | **1647.20** | |")
w("")
w(f"Sum of the mapped gaps: {gap_total:+.2f} ms")
w("End-to-end gap in the matched 3-arm session "
  "(cpu_matched3_torch_A_D_2026-12-11.txt): 2555.22 - 1750.94 = +804.28 ms")
w("Residual = torch's own non-op time (self sum 1647.20 vs wall 1758.62 = "
  "111.4 ms) + ggml's preprocess/upload/write + the two sides' protocol "
  "differences. It is NOT attributed to any op family and is not guessed.")
w("")
w("NOTE on the conv family: ggml pays IM2COL + a GEMM where torch pays one")
w("mkldnn_convolution, so the two rows must be read TOGETHER:")
w("  ggml  IM2COL + conv-path GEMM = "
  f"{(fam['IM2COL (conv im2col)'][1] + fam['MUL_MAT conv-path GEMM (im2col dst x weight)'][1])/1000:.2f} ms")
w("  torch mkldnn_convolution + _convolution = 452.56 ms")

open(OUT, "w").write("\n".join(out) + "\n")
print("\n".join(out))
print(f"\nwrote {OUT}")
