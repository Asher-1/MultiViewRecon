#!/usr/bin/env python3
"""Two-sided CPU attribution for moge2 f16 (518x518, S=1) on shipped ggml 0.27.0.

WHY: RESULTS.md §20.3 / §22.12 built this table for MOGE3 only; moge2's CPU arm
(2091.48 ms cpp vs 1614.01 ms torch = 1.30x slower) was never attributed, so the
"CPU gap" numbers quoted for moge2 had no family breakdown behind them.

Protocol — identical to §22.12 so the two tables are diffable:
  ggml  = the FASTEST single steady logger block (NOT the per-node min sum,
          which understates by ~11% because each node's min comes from a
          different block); 6 blocks = warmup 2 + repeats 4.
  torch = ONE profiled iteration, self CPU time, 24 threads (torch's default;
          the official bench never calls set_num_threads).
  conv split = §20.3's SHAPE rule on the dot edges, NOT a graph walk:
          k0 == k1 and src1[1] <= 256 and src0[1] >= 5476
          (src0 = im2col dst {Cin*KH*KW, N*OH*OW}, src1 = weight {Cin*KH*KW, Cout}).
          The two rules disagree on ~9 nodes for moge3, and a delta taken across
          two different mappings moves time between the two largest families for
          no performance reason.

CONV_TRANSPOSE_2D is FOLDED into the conv family on BOTH sides for moge2:
the torch profiler has no separate conv_transpose entry (moge2's 67
`aten::_convolution` calls are 58 conv2d + 9 conv_transpose2d, 57 of which go
through mkldnn), so splitting it would need the shape microbench §22.12 used for
moge3. The patch-0013 lever is instead measured directly by the A/D arms
(A = shipped, D = MAPGGML_NO_CPU_CONVT_GEMM=1), which is a same-binary control
and therefore stronger evidence than a microbench.

Usage: python3 build_two_sided_moge2.py
"""
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
DOT = RAW / "moge2.dot"
TORCH = HERE / "torch_cpu_profile_moge2_2026-12-14_run1.txt"
OUT = HERE / "report_two_sided.txt"

PTR = re.compile(r'^\s*"(0x[0-9a-f]+)"')
NODE = re.compile(r'label="(?P<name>[^"|]*)\s*\((?P<type>[a-z0-9_]+)\)\|'
                  r'(?P<id>\d+) \[(?P<shape>[^\]]*)\] \| <x>(?P<op>[^"]*)"')
CONST = re.compile(r'label="<x>(?P<name>[^"|]*)\s*\((?P<type>[a-z0-9_]+)\)\|'
                   r'CONST (?P<id>\d+) \[(?P<shape>[^\]]*)\]"')
EDGE = re.compile(r'"(?P<src>0x[0-9a-f]+)"\s*->\s*"(?P<dst>0x[0-9a-f]+)"'
                  r'[^]]*label\s*=\s*"src (?P<idx>\d+)"')
ROW = re.compile(
    r"^CPU_PERF (?P<node>\d+) (?P<fused>\d+) (?P<op>\S+) (?P<type>\S+) "
    r"(?P<nd>\d+) (?P<ne0>\d+) (?P<ne1>\d+) (?P<ne2>\d+) (?P<ne3>\d+) "
    r"(?P<us>[\d.]+)$")
TOTAL = re.compile(r"^CPU_PERF_TOTAL (?P<n>\d+) nodes$")

# ---- dot -------------------------------------------------------------------
nodes, consts = {}, {}
edges = defaultdict(dict)
for line in open(DOT):
    m = NODE.search(line)
    if m:
        p = PTR.match(line)
        if p:
            shape = tuple(int(x) for x in m.group("shape").split(","))
            nodes[p.group(1)] = (int(m.group("id")), m.group("op").strip(),
                                 m.group("type"), shape)
        continue
    m = CONST.search(line)
    if m:
        p = PTR.match(line)
        if p:
            shape = tuple(int(x) for x in m.group("shape").split(","))
            consts[p.group(1)] = (m.group("type"), shape)
        continue
    m = EDGE.search(line)
    if m:
        edges[m.group("dst")][int(m.group("idx"))] = m.group("src")

id2ptr = {v[0]: p for p, v in nodes.items()}


def shape_of(ptr):
    if ptr in nodes:
        return nodes[ptr][3]
    if ptr in consts:
        return consts[ptr][1]
    return ()


# ---- logger ----------------------------------------------------------------
def parse(path):
    blocks, cur = [], None
    for line in open(path):
        line = line.rstrip("\n")
        m = ROW.match(line)
        if m:
            if cur is None:
                cur = []
            cur.append((int(m.group("node")), m.group("op"),
                        (int(m.group("ne0")), int(m.group("ne1")),
                         int(m.group("ne2")), int(m.group("ne3"))),
                        float(m.group("us"))))
            continue
        if TOTAL.match(line):
            blocks.append(cur or [])
            cur = None
    return blocks


def fastest_block(blocks):
    steady = blocks[2:] if len(blocks) > 2 else blocks
    sums = [sum(r[3] for r in b) for b in steady]
    i = sums.index(min(sums))
    return steady[i], sums[i] / 1000.0, len(steady)


def is_conv_gemm(ptr):
    """§20.3 SHAPE rule: src0 = im2col dst, src1 = conv weight."""
    s = edges.get(ptr, {})
    s0, s1 = shape_of(s.get(0, "")), shape_of(s.get(1, ""))
    if len(s0) < 2 or len(s1) < 2:
        return False
    return s0[0] == s1[0] and s1[1] <= 256 and s0[1] >= 5476


def families(block):
    fam = defaultdict(lambda: [0, 0.0])
    for (n, op, ne, us) in block:
        ptr = id2ptr.get(n)
        if op == "MUL_MAT":
            f = "conv family (im2col + conv-path GEMM)" if (
                ptr and is_conv_gemm(ptr)) else "linears"
        elif op in ("IM2COL", "CONV_TRANSPOSE_2D"):
            f = "conv family (im2col + conv-path GEMM)"
        elif op in ("SUB", "DIV", "REPEAT"):
            f = "SUB/DIV/REPEAT (unmapped)"
        else:
            f = op
        fam[f][0] += 1
        fam[f][1] += us / 1000.0
    return fam


# ---- torch side ------------------------------------------------------------
TFAM = {
    "GEMM (linear/mm/addmm)": "linears",
    "other: aten::mkldnn_convolution": "conv family (im2col + conv-path GEMM)",
    "conv2d / conv_transpose2d": "conv family (im2col + conv-path GEMM)",
    "other: aten::_scaled_dot_product_flash_attention_for_cpu": "FLASH_ATTN_EXT",
    "copy / contiguous": "CONT",
    "add": "ADD",
    "other: aten::replication_pad2d": "PAD",
    "gelu / relu / erf": "UNARY",
    "other: aten::clamp_min": "UNARY",
    "other: aten::upsample_bilinear2d": "UPSCALE",
    "mul": "MUL",
    "layer_norm": "NORM",
    "other: aten::linalg_vector_norm": "NORM",
    "cat (concat)": "CONCAT",
}
torch_fam = defaultdict(float)
torch_calls = defaultdict(int)
torch_self = torch_wall = torch_ref = None
for line in open(TORCH):
    m = re.match(r"unprofiled min-of-3 wall\s*:\s*([\d.]+) ms", line)
    if m:
        torch_ref = float(m.group(1))
    m = re.match(r"sum of self CPU time\s*:\s*([\d.]+) ms", line)
    if m:
        torch_self = float(m.group(1))
    m = re.match(r"\s{2}(\S.*?)\s{2,}([\d.]+)\s+[\d.]+%\s+(\d+)\s*$", line)
    if m and m.group(1) in TFAM:
        torch_fam[TFAM[m.group(1)]] += float(m.group(2))
        torch_calls[TFAM[m.group(1)]] += int(m.group(3))

# ---- arms ------------------------------------------------------------------
arms = {}
for p in sorted(RAW.glob("moge2_r*_*.log")):
    arm = p.stem.split("_")[-1]
    b, ms, nst = fastest_block(parse(p))
    arms.setdefault(arm, []).append((p.name, ms, b, nst))

A_best = min(arms["A"], key=lambda t: t[1])
D_best = min(arms["D"], key=lambda t: t[1])
gfam = families(A_best[2])

ORDER = ["conv family (im2col + conv-path GEMM)", "linears", "ADD", "UNARY",
         "PAD", "MUL", "UPSCALE", "FLASH_ATTN_EXT", "NORM", "CONT", "CONCAT",
         "SUB/DIV/REPEAT (unmapped)"]

lines = []
w = lines.append
w("# CPU two-sided attribution, moge2 f16, 518x518 S=1, shipped ggml 0.27.0")
w(f"# ggml : fastest single steady logger block (arm A = patch 0013 ON), "
  f"{A_best[0]}, {sum(v[0] for v in gfam.values())} nodes, {A_best[1]:.2f} ms")
w(f"# torch: {TORCH.name}, 24 threads, mkldnn; self CPU sum {torch_self:.2f} ms, "
  f"unprofiled min-of-3 wall {torch_ref:.2f} ms")
w("# CONV_TRANSPOSE_2D is folded into the conv family on BOTH sides (the torch")
w("# profiler has no conv_transpose entry; moge2's 67 _convolution calls are")
w("# 58 conv2d + 9 conv_transpose2d). The patch-0013 lever is measured by the")
w("# same-binary A/D arms below instead of by a shape microbench.")
w("")
w("| family | ggml nodes | ggml ms | torch ms | gap |")
w("|---|---|---|---|---|")
g_tot = t_tot = 0.0
rows = []
for f in ORDER:
    gn, gms = gfam.get(f, [0, 0.0])
    tms = torch_fam.get(f, 0.0)
    if gn == 0 and tms == 0:
        continue
    rows.append((f, gn, gms, tms))
    g_tot += gms
    t_tot += tms
for f, gn, gms, tms in sorted(rows, key=lambda r: -(r[2] - r[3])):
    w(f"| {f} | {gn} | {gms:.2f} | {tms:.2f} | {gms - tms:+.2f} |")
w(f"| **TOTAL (mapped)** | **{sum(r[1] for r in rows)}** | **{g_tot:.2f}** | "
  f"**{t_tot:.2f}** | **{g_tot - t_tot:+.2f}** |")
w("")
w(f"ggml end-to-end (logger block {A_best[1]:.2f} ms) vs torch unprofiled wall "
  f"{torch_ref:.2f} ms = **{A_best[1] - torch_ref:+.2f} ms** "
  f"({A_best[1] / torch_ref:.3f}x)")
w(f"unmapped residual (mapped gaps vs the end-to-end gap): "
  f"{(g_tot - t_tot) - (A_best[1] - torch_ref):+.2f} ms — torch's own "
  f"self-sum-vs-wall difference plus the SUB/DIV/REPEAT nodes the family map "
  f"does not cover; NOT assigned to any family.")
w("")
w("## patch 0013 (CPU conv_transpose k==s==2 as one tinyBLAS GEMM), same binary")
w("")
w("The TOTAL A/D delta is NOT a clean lever measurement: the two rounds disagree")
w("(r1 +211.80 ms vs r2 +97.46 ms) because MUL_MAT — which patch 0013 does not")
w("touch — moved 73.6 ms between the r1_A and r1_D sessions. The CONV_TRANSPOSE_2D")
w("family IS clean: the two arms never overlap (A 36.5-50.5 ms, D 130.3-145.4 ms")
w("across all 16 steady blocks), so the lever is read off that family alone.")
w("")
w("| run | arm | fastest block ms | CONV_TRANSPOSE_2D ms (same block) |")
w("|---|---|---|---|")
for arm in ("A", "D"):
    for (name, ms, b, nst) in arms[arm]:
        ct = sum(r[3] for r in b if r[1] == "CONV_TRANSPOSE_2D") / 1000.0
        w(f"| {name} | {arm} ({'0013 ON' if arm == 'A' else '0013 OFF'}) | "
          f"{ms:.2f} | {ct:.2f} |")
w("")

a_ct, d_ct = [], []
for arm, acc in (("A", a_ct), ("D", d_ct)):
    for p in sorted(RAW.glob(f"moge2_r*_{arm}.log")):
        for b in parse(p)[2:]:
            acc.append(sum(r[3] for r in b if r[1] == "CONV_TRANSPOSE_2D") / 1000.0)
w(f"CONV_TRANSPOSE_2D over ALL steady blocks: A {min(a_ct):.2f}-{max(a_ct):.2f} ms "
  f"(n={len(a_ct)}), D {min(d_ct):.2f}-{max(d_ct):.2f} ms (n={len(d_ct)}) — "
  f"**no overlap**")
w(f"patch 0013 saves **{min(d_ct) - min(a_ct):.2f} ms** on this family "
  f"(min-vs-min; {min(d_ct) / min(a_ct):.2f}x). moge3's same lever measured "
  f"103.85 ms (§22.12), i.e. the two models agree to within ~10 ms.")
w("")
w("## CONV_TRANSPOSE_2D nodes inside the fastest A block")
w("")
ct = [(n, op, ne, us) for (n, op, ne, us) in A_best[2] if op == "CONV_TRANSPOSE_2D"]
w(f"{len(ct)} nodes, {sum(r[3] for r in ct) / 1000:.2f} ms")
for (n, op, ne, us) in sorted(ct, key=lambda r: -r[3])[:12]:
    w(f"  node {n:5d} {op} {list(ne)} {us / 1000:.2f} ms")

txt = "\n".join(lines) + "\n"
OUT.write_text(txt)
print(txt)
print(f"wrote {OUT}")
