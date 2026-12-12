#!/usr/bin/env python3
"""Like-for-like conv-family split on the NEW logger data.

Why: the §20.3 table says "conv family = 74 IM2COL + **65** conv-path GEMM",
while the parser used for the re-anchor (`parse_cpu_logger.py --dot`) reports
**74** conv-path GEMMs. The two use DIFFERENT rules:

  * §20.3 / cpu_two_sided_attribution.py — a SHAPE rule on the dot edges:
        k0 == k1 and src1[1] <= 256 and src0[1] >= 5476
    (src0 = the im2col dst {Cin*KH*KW, N*OH*OW}, src1 = the weight
     {Cin*KH*KW, Cout}; the roles are inverted vs the encoder linears);
  * parse_cpu_logger.py — a GRAPH walk: src0 (or src1) reaches an IM2COL node
    through RESHAPE/VIEW/PERMUTE/CONT.

A delta of the individual conv / linears rows across the two rules would
therefore move ~9 nodes between the two largest families and say nothing about
performance. This script applies BOTH rules to the SAME new block and prints
the two splits plus the nodes that differ, so the re-anchored table can be
read like-for-like.
"""
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
MODEL = "moge3"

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

TRANSPARENT = {"reshape(x)", "view(x, nb, offset)", "permute(x)", "cont(x)"}


def parse_dot(path):
    nodes, consts, edges = {}, {}, defaultdict(dict)
    for line in path.read_text(errors="replace").splitlines():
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
    return nodes, consts, edges


def shape_of(ptr, nodes, consts):
    if ptr in nodes:
        return (nodes[ptr][2], nodes[ptr][3])
    if ptr in consts:
        return consts[ptr]
    return ("?", ())


def old_rule_is_conv(ptr, nodes, consts, edges):
    """§20.3's shape rule, verbatim from cpu_two_sided_attribution.py."""
    s = edges.get(ptr, {})
    s0, s1 = shape_of(s.get(0, ""), nodes, consts), \
        shape_of(s.get(1, ""), nodes, consts)
    if len(s0[1]) >= 2 and len(s1[1]) >= 2:
        k0, k1 = s0[1][0], s1[1][0]
        if k0 == k1 and s1[1][1] <= 256 and s0[1][1] >= 5476:
            return True
    return False


def walk_is_conv(ptr, nodes, edges, depth=0):
    """parse_cpu_logger.py's edge walk (src0 chain through layout-only ops)."""
    if ptr not in nodes or depth > 8:
        return False
    op = nodes[ptr][1]
    if op == "im2col(x)":
        return True
    if depth > 0 and op not in TRANSPARENT:
        return False
    s0 = edges.get(ptr, {}).get(0)
    return walk_is_conv(s0, nodes, edges, depth + 1) if s0 else False


def main():
    log = sorted(RAW.glob(f"{MODEL}_r*_A.log"))[0]
    nodes, consts, edges = parse_dot(RAW / f"{MODEL}.dot")
    id2ptr = {v[0]: p for p, v in nodes.items()}

    blocks, cur = [], []
    for line in log.read_text(errors="replace").splitlines():
        m = ROW.match(line)
        if m:
            cur.append((int(m.group("node")), m.group("op"), float(m.group("us"))))
            continue
        if TOTAL.match(line):
            blocks.append(cur)
            cur = []
    steady = blocks[2:]
    totals = [sum(r[2] for r in b) for b in steady]
    best = steady[totals.index(min(totals))]

    old_conv = new_conv = 0.0
    old_n = new_n = 0
    im2col_ms = im2col_n = 0
    diff_nodes = []
    for (n, op, us) in best:
        if op == "IM2COL":
            im2col_ms += us / 1000.0
            im2col_n += 1
            continue
        if op != "MUL_MAT":
            continue
        ptr = id2ptr.get(n)
        if ptr is None:
            continue
        o = old_rule_is_conv(ptr, nodes, consts, edges)
        nw = walk_is_conv(ptr, nodes, edges)
        if o:
            old_conv += us / 1000.0
            old_n += 1
        if nw:
            new_conv += us / 1000.0
            new_n += 1
        if o != nw:
            s0 = shape_of(edges.get(ptr, {}).get(0, ""), nodes, consts)
            s1 = shape_of(edges.get(ptr, {}).get(1, ""), nodes, consts)
            diff_nodes.append((n, us / 1000.0, old_rule_is_conv(ptr, nodes, consts, edges),
                               f"src0={s0[0]}{list(s0[1])} src1={s1[0]}{list(s1[1])}"))

    total_ms = sum(r[2] for r in best) / 1000.0
    out = []
    w = out.append
    w(f"# conv-family split, BOTH rules on the SAME new block ({log.name})")
    w(f"# block: {len(best)} nodes, {total_ms:.2f} ms (fastest steady block)")
    w("")
    w("| rule | IM2COL nodes/ms | conv-path GEMM nodes/ms | conv family total |")
    w("|---|---|---|---|")
    w(f"| §20.3 SHAPE rule | {im2col_n} / {im2col_ms:.2f} | {old_n} / "
      f"{old_conv:.2f} | {im2col_ms + old_conv:.2f} |")
    w(f"| parse_cpu_logger EDGE walk | {im2col_n} / {im2col_ms:.2f} | {new_n} / "
      f"{new_conv:.2f} | {im2col_ms + new_conv:.2f} |")
    w("")
    w(f"# nodes the two rules disagree on: {len(diff_nodes)} "
      f"({sum(d[1] for d in diff_nodes):.2f} ms)")
    for (n, ms, o, shapes) in diff_nodes:
        w(f"   node {n:5d}  {ms:8.3f} ms  old_rule_conv={o}  {shapes}")
    w("")
    w("# reading: the §20.3 shape rule requires src0[1] >= 5476, so conv-path "
      "GEMMs whose im2col output is smaller (the 37x37 level) fall through to "
      "'other MUL_MAT'. The edge walk finds them. The re-anchored table "
      "therefore quotes the EDGE-WALK split (74 conv GEMMs) and the "
      "conv+linears SUM for the like-for-like delta against §20.3.")
    text = "\n".join(out) + "\n"
    (HERE / "conv_split_report.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
