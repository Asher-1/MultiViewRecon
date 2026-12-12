#!/usr/bin/env python3
"""Aggregate the patch-0012 CPU per-node logger into the per-family table.

The logger (third_party/ggml-patches/0012) prints, for every
`ggml_graph_compute` call, one line per node:

    CPU_PERF <node_n> <n_fused> <op> <type> <n_dims> ne0 ne1 ne2 ne3 <us>

plus a trailing `CPU_PERF_TOTAL <n> nodes`. Each block is one full inference,
so the run log holds warmup + repeats blocks; the steady ones are everything
after the warmup and the reported figure is the FASTEST steady block (the same
statistic RESULTS.md 20.3 used), because contention only adds latency.

Family mapping follows 20.3 so the table can be diffed against it:
  conv family = IM2COL + the conv-path MUL_MATs
  linears     = every other MUL_MAT

The conv-path join is done on the GRAPH EDGES, not on shapes. A shape join
(`MUL_MAT.dst.ne0 in {IM2COL.ne1*ne2}`) mis-assigns 9 nodes on moge3 — the
linear layers whose output width happens to equal an im2col OH*OW — so it
silently moves ~5 ms/node between the two largest families. With `--dot` the
script walks src0 backwards through the RESHAPE/VIEW/PERMUTE/CONT chain and
classifies the MUL_MAT as conv-path only when that chain actually reaches an
IM2COL node. Without `--dot` it falls back to the shape join and says so.
"""
import argparse
import collections
import json
import re
import sys

LINE = re.compile(
    r"^CPU_PERF (?P<n>\d+) (?P<fused>\d+) (?P<op>\S+) (?P<type>\S+) "
    r"(?P<ndim>\d+) (?P<ne0>\d+) (?P<ne1>\d+) (?P<ne2>\d+) (?P<ne3>\d+) "
    r"(?P<us>[\d.]+)$")

SYMBOL = {
    "x+y": "ADD", "x-y": "SUB", "x*y": "MUL", "x/y": "DIV",
    "X*Y": "MUL_MAT", "X[i]*Y": "MUL_MAT_ID",
    "concat(x, y)": "CONCAT", "cont(x)": "CONT", "reshape(x)": "RESHAPE",
    "view(x, nb, offset)": "VIEW", "permute(x)": "PERMUTE",
    "im2col(x)": "IM2COL", "pad(x)": "PAD", "upscale(x)": "UPSCALE",
    "norm(x)": "NORM", "unary(x)": "UNARY", "repeat(x)": "REPEAT",
    "flash_attn_ext(x)": "FLASH_ATTN_EXT",
    "conv_transpose_2d(x)": "CONV_TRANSPOSE_2D",
    "conv_2d(x)": "CONV_2D", "soft_max(x)": "SOFT_MAX",
}

NODE = re.compile(r'label="(?P<name>[^"|]*)\s*\((?P<type>[a-z0-9_]+)\)\|'
                  r'(?P<id>\d+) \[(?P<shape>[^\]]*)\] \| <x>(?P<op>[^"]*)"')
PTR = re.compile(r'^\s*"(0x[0-9a-f]+)"')
EDGE = re.compile(r'"(?P<src>0x[0-9a-f]+)"\s*->\s*"(?P<dst>0x[0-9a-f]+)"'
                  r'[^]]*label\s*=\s*"src (?P<idx>\d+)"')

TRANSPARENT = {"RESHAPE", "VIEW", "PERMUTE", "CONT"}

ap = argparse.ArgumentParser()
ap.add_argument("--log", required=True)
ap.add_argument("--dot", default=None)
ap.add_argument("--warmup", type=int, default=2)
ap.add_argument("--out", default=None)
args = ap.parse_args()

# ---- dot graph (optional, for the exact conv-path join) ----
ptr_op, ptr_id, srcs = {}, {}, collections.defaultdict(dict)
if args.dot:
    for line in open(args.dot, errors="replace"):
        m = NODE.search(line)
        p = PTR.match(line)
        if m and p:
            ptr_op[p.group(1)] = SYMBOL.get(m.group("op").strip(), m.group("op").strip())
            ptr_id[p.group(1)] = int(m.group("id"))
        e = EDGE.search(line)
        if e:
            srcs[e.group("dst")][int(e.group("idx"))] = e.group("src")


def reaches_im2col(ptr, depth=0):
    """Walk src0 backwards from a MUL_MAT through the layout-only chain.

    depth 0 is the MUL_MAT itself, which is NOT transparent but must still be
    entered; from there only RESHAPE/VIEW/PERMUTE/CONT are traversed, so a
    MUL_MAT whose src0 is another MUL_MAT (a real linear) is not misread as
    conv-path. The first version returned False at depth 0 because MUL_MAT is
    not in TRANSPARENT, which classified every GEMM as a linear.
    """
    if depth > 8 or ptr not in ptr_op:
        return False
    op = ptr_op[ptr]
    if op == "IM2COL":
        return True
    if depth > 0 and op not in TRANSPARENT:
        return False
    s0 = srcs.get(ptr, {}).get(0)
    return reaches_im2col(s0, depth + 1) if s0 else False


id_is_conv_gemm = set()
if args.dot:
    for ptr, op in ptr_op.items():
        if op == "MUL_MAT" and reaches_im2col(ptr):
            id_is_conv_gemm.add(ptr_id[ptr])

# ---- logger blocks ----
blocks, cur = [], []
timing = None
for line in open(args.log, errors="replace"):
    line = line.rstrip("\n")
    if line.startswith("CPU_PERF_TOTAL"):
        blocks.append(cur)
        cur = []
        continue
    m = LINE.match(line)
    if m:
        cur.append((int(m.group("n")), m.group("op"), m.group("type"),
                    int(m.group("ne0")), int(m.group("ne1")),
                    int(m.group("ne2")), int(m.group("ne3")),
                    float(m.group("us"))))
    elif line.startswith("{"):
        try:
            timing = json.loads(line)
        except json.JSONDecodeError:
            pass

steady = blocks[args.warmup:]
if not steady:
    sys.exit(f"no steady blocks: {len(blocks)} blocks, warmup {args.warmup}")

totals = [sum(n[7] for n in b) for b in steady]
best = steady[totals.index(min(totals))]

im2col_ow = {n[4] * n[5] for n in best if n[1] == "IM2COL"}

agg = collections.defaultdict(lambda: [0, 0.0])
opagg = collections.defaultdict(lambda: [0, 0.0])
conv_gemm = 0
for (idx, op, typ, ne0, ne1, ne2, ne3, us) in best:
    ms = us / 1000.0
    opagg[op][0] += 1
    opagg[op][1] += ms
    if op == "IM2COL":
        fam = "conv family"
    elif op == "MUL_MAT":
        is_conv = (idx in id_is_conv_gemm) if args.dot else (ne0 in im2col_ow)
        if is_conv:
            fam = "conv family"
            conv_gemm += 1
        else:
            fam = "linears"
    elif op in ("GELU", "RELU", "SILU", "TANH", "SIGMOID", "HARDSIGMOID",
                "HARDSWISH", "EXP", "LOG", "NEG", "ABS", "SQR", "SQRT",
                "CLAMP", "FLOOR", "CEIL", "ROUND", "TRUNC"):
        fam = "UNARY"
    else:
        fam = op
    agg[fam][0] += 1
    agg[fam][1] += ms

total_nodes = len(best)
total_ms = sum(v[1] for v in agg.values())

dot_desc = args.dot or ("(none - SHAPE join, mis-assigns the linears whose "
                        "width equals an im2col OH*OW)")
print("# CPU per-node logger aggregation")
print(f"# log      : {args.log}")
print(f"# dot      : {dot_desc}")
print(f"# blocks   : {len(blocks)} total, {len(steady)} steady "
      f"(warmup {args.warmup}); steady totals ms = "
      + ", ".join(f"{t/1000.0:.2f}" for t in totals))
print(f"# reported : FASTEST steady block, {total_nodes} nodes, "
      f"{total_ms:.2f} ms")
if timing:
    tm = timing["timing_ms"]
    print(f"# CLI --timing inference p50 = {tm['inference_p50']:.2f} ms, "
          f"min = {min(tm['iterations_ms']):.2f} ms "
          f"(the logger's block total excludes input upload / readback)")
print(f"# conv-path MUL_MAT nodes: {conv_gemm}")
print()
print(f"| {'family':24s} | {'nodes':>6s} | {'ggml ms':>10s} |")
print("|" + "-" * 26 + "|" + "-" * 8 + "|" + "-" * 12 + "|")
for fam, (cnt, ms) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
    print(f"| {fam:24s} | {cnt:6d} | {ms:10.2f} |")
print(f"| {'TOTAL':24s} | {total_nodes:6d} | {total_ms:10.2f} |")
print()
print("# per-op (all ops, for the family mapping audit)")
for op, (cnt, ms) in sorted(opagg.items(), key=lambda kv: -kv[1][1]):
    print(f"  {op:24s} {cnt:6d} {ms:10.2f}")

if args.out:
    with open(args.out, "w") as f:
        json.dump({"blocks": len(blocks), "steady": len(steady),
                   "dot": args.dot, "conv_gemm_nodes": conv_gemm,
                   "nodes": total_nodes, "total_ms": total_ms,
                   "families": {k: {"nodes": v[0], "ms": v[1]}
                                for k, v in agg.items()},
                   "ops": {k: {"nodes": v[0], "ms": v[1]}
                           for k, v in opagg.items()}}, f, indent=2)
