#!/usr/bin/env python3
"""Join the patch-0012 per-node CPU logger with the dot graph, per NODE INDEX.

WHY: aggregating the logger by dst shape is wrong for MUL_MAT -- the 120 nodes
with dst (1024,1370) are 96 x src0{1024,1024} (qkv/proj) and 24 x
src0{4096,1024} (fc2), i.e. a 4x difference in FLOPs hidden behind one row.
The dot label carries the node index (`%d` printed by ggml_graph_dump_dot from
the loop variable i), and the logger prints the same index, so the two can be
joined exactly.

Input : cpu_perf_nodes_raw_moge3_2026-12-12.txt   (logger, per-node min us)
        /tmp/moge3_cpu_post0011.dot               (the SAME binary, --dot)
Output: cpu_perf_join_moge3_2026-12-12.txt
"""
import re
from collections import defaultdict

RAW = ("/home/asher/develop/code/dl/MultiViewRecon/benchmarks/results/moge3/"
       "vk0012_ab/cpu_perf_nodes_raw_moge3_2026-12-12.txt")
DOT = "/tmp/moge3_cpu_post0011.dot"
OUT = ("/home/asher/develop/code/dl/MultiViewRecon/benchmarks/results/moge3/"
       "vk0012_ab/cpu_perf_join_moge3_2026-12-12.txt")

# ---- dot parsing -----------------------------------------------------------
PTR = re.compile(r'^\s*"(0x[0-9a-f]+)"')
NODE = re.compile(r'label="(?P<name>[^"|]*)\s*\((?P<type>[a-z0-9_]+)\)\|'
                  r'(?P<id>\d+) \[(?P<shape>[^\]]*)\] \| <x>(?P<op>[^"]*)"')
CONST = re.compile(r'label="<x>(?P<name>[^"|]*)\s*\((?P<type>[a-z0-9_]+)\)\|'
                   r'CONST (?P<id>\d+) \[(?P<shape>[^\]]*)\]"')
EDGE = re.compile(r'"(?P<src>0x[0-9a-f]+)"\s*->\s*"(?P<dst>0x[0-9a-f]+)"'
                  r'[^]]*label\s*=\s*"src (?P<idx>\d+)"')

nodes = {}      # ptr -> (id, op, type, shape tuple)
consts = {}     # ptr -> (type, shape tuple)
edges = defaultdict(dict)   # dst ptr -> {src idx: src ptr}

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

def shape_of(ptr):
    if ptr in nodes:
        return (nodes[ptr][2], nodes[ptr][3])
    if ptr in consts:
        return consts[ptr]
    return ("?", ())

# ---- logger parsing --------------------------------------------------------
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
        cur.append((int(m.group("node")), m.group("op"), m.group("type"),
                    (int(m.group("ne0")), int(m.group("ne1")),
                     int(m.group("ne2")), int(m.group("ne3"))),
                    float(m.group("us"))))
        continue
    if TOTAL.match(line):
        blocks.append(cur or [])
        cur = None

steady = blocks[2:] if len(blocks) > 2 else blocks
per_node = {}
for b in steady:
    for (n, op, typ, ne, us) in b:
        if n not in per_node or us < per_node[n][0]:
            per_node[n] = (us, op, typ, ne)

# ---- join ------------------------------------------------------------------
id2ptr = {v[0]: p for p, v in nodes.items()}
joined = []
missing = 0
for n, (us, op, typ, ne) in sorted(per_node.items()):
    ptr = id2ptr.get(n)
    if ptr is None:
        missing += 1
        joined.append((n, op, typ, ne, us, ("?", ()), ("?", ()), "?"))
        continue
    srcs = edges.get(ptr, {})
    s0 = shape_of(srcs.get(0, ""))
    s1 = shape_of(srcs.get(1, ""))
    joined.append((n, op, typ, ne, us, s0, s1, nodes[ptr][1]))

out = []
w = out.append
w("CPU per-node cost joined with the dot graph, by NODE INDEX")
w("logger : cpu_perf_nodes_raw_moge3_2026-12-12.txt (min over 4 steady blocks)")
w("dot    : /tmp/moge3_cpu_post0011.dot (same binary, ggml_graph_dump_dot; the")
w("         label's leading integer IS the index into cgraph->nodes)")
w(f"nodes  : logger {len(per_node)}, dot {len(nodes)}, unmatched {missing}")
w("")
w("1. By (op, src0, src1) -- the production shapes, not the dst-shape proxy")
w("")
w("   | op | src0 | src1 | nodes | ms | us/node |")
w("   |----|------|------|-------|----|---------|")
agg = defaultdict(lambda: [0, 0.0])
for (n, op, typ, ne, us, s0, s1, sym) in joined:
    key = (op, f"{s0[0]}{list(s0[1])}", f"{s1[0]}{list(s1[1])}")
    agg[key][0] += 1
    agg[key][1] += us
total = sum(v[1] for v in agg.values())
for (op, s0, s1), (cnt, us) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:45]:
    w(f"   | {op} | {s0} | {s1} | {cnt} | {us/1000:.2f} | {us/cnt:.1f} |")
w("")
w(f"   TOTAL over all joined nodes: {total/1000:.2f} ms")
w("")
w("2. The encoder-linears split (the row the dst-shape proxy could not split)")
w("")
w("   | src0 (weight) | src1 (activations) | nodes | ms | us/node | GFLOP/s |")
w("   |---------------|--------------------|-------|----|---------|---------|")
for (op, s0, s1), (cnt, us) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
    if op != "MUL_MAT":
        continue
    m0 = re.match(r"f(\d+)\[(\d+), (\d+)\]", s0)
    m1 = re.match(r"f(\d+)\[(\d+), (\d+)\]", s1)
    if not (m0 and m1):
        continue
    k, n_ = int(m0.group(2)), int(m0.group(3))
    k2, m = int(m1.group(2)), int(m1.group(3))
    if k != k2:
        continue
    flops = 2.0 * k * n_ * m
    gflops = flops / (us / cnt / 1e6) / 1e9
    w(f"   | {s0} | {s1} | {cnt} | {us/1000:.2f} | {us/cnt:.1f} | {gflops:.1f} |")

open(OUT, "w").write("\n".join(out) + "\n")
print("\n".join(out))
print(f"\nwrote {OUT}")
