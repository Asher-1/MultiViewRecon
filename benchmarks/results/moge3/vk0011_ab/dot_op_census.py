#!/usr/bin/env python3
"""Per-(op, dst shape, src shapes) census of a ggml --dot dump.

WHY: the Vulkan perf logger aggregates ADD/MUL/NORM/PAD/... into ONE row per op
(`ADD | 368 | 5483.97 us`), so the shape mix behind a row is invisible, and the
dot node label only carries the DST shape. A microbench needs the real src
shapes too: an ADD of {1024,1370}+{1024,1370} moves 3x5.6 MB while the same ADD
against a {1024,1} bias moves 2x5.6 MB, so the traffic -- and therefore the
achievable GB/s -- differs by 1.5x. Guessing the src shape would make the
weighted sum incomparable with the end-to-end number.

Layout (iron rule #4): the dot label prints ggml ne[] with ne[0] FASTEST, i.e.
{W,H,C,S} -> numpy (S,C,H,W). Nothing is reinterpreted here; the strings are
printed verbatim.

usage: python3 dot_op_census.py /tmp/moge3_vk0011.dot [OP ...]
       python3 dot_op_census.py --edges /tmp/moge3_vk0011.dot [OP ...]
"""
import collections
import re
import sys

# ggml_op_symbol() table, only the symbols this graph actually contains.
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
SHAPE_ONLY = re.compile(r'label="(?P<name>[^"|]*)\s*\((?P<type>[a-z0-9_]+)\)\|'
                        r'(?P<id>\d+) \[(?P<shape>[^\]]*)\] \| \(#\)"')
# ggml prints a const leaf as label="<x>NAME (type)|CONST ID [shape]" (no
# trailing "| (#)"), which is why a CONST src came out as "?" before.
CONST_NODE = re.compile(r'label="<x>(?P<name>[^"|]*)\s*\((?P<type>[a-z0-9_]+)\)\|'
                        r'CONST (?P<id>\d+) \[(?P<shape>[^\]]*)\]"')
# ggml's dot printer emits one edge per src, in src[] order, labelled "src N",
# and points it FROM the src TO the dst.
EDGE = re.compile(r'"(?P<src>0x[0-9a-f]+)"\s*->\s*"(?P<dst>0x[0-9a-f]+)"'
                  r'[^]]*label\s*=\s*"src (?P<idx>\d+)"')
# the node id is the FIRST quoted token on the line
PTR = re.compile(r'^\s*"(0x[0-9a-f]+)"')


def main():
    args = sys.argv[1:]
    with_edges = False
    if args and args[0] == "--edges":
        with_edges = True
        args = args[1:]
    path = args[0]
    want = set(args[1:])

    nodes = {}          # ptr -> (op, type, shape)
    order = []
    edges = collections.defaultdict(dict)   # dst ptr -> {idx: src ptr}
    for line in open(path):
        m = NODE.search(line)
        if m:
            ptr = PTR.search(line)
            if not ptr:
                continue
            sym = m.group("op").strip()
            op = SYMBOL.get(sym, sym)
            nodes[ptr.group(1)] = (op, m.group("type"), m.group("shape").strip())
            order.append(ptr.group(1))
            continue
        m = SHAPE_ONLY.search(line)
        if m:
            ptr = PTR.search(line)
            if not ptr:
                continue
            nodes[ptr.group(1)] = ("CONST", m.group("type"),
                                   m.group("shape").strip())
            order.append(ptr.group(1))
            continue
        m = CONST_NODE.search(line)
        if m:
            ptr = PTR.search(line)
            if not ptr:
                continue
            nodes[ptr.group(1)] = ("CONST", m.group("type"),
                                   m.group("shape").strip())
            order.append(ptr.group(1))
            continue
        m = EDGE.search(line)
        if m:
            idx = int(m.group("idx")) if m.group("idx") else 0
            edges[m.group("dst")][idx] = m.group("src")

    by_op = collections.defaultdict(lambda: collections.Counter())
    for ptr in order:
        op, ty, shape = nodes[ptr]
        if with_edges:
            srcs = []
            for i in sorted(edges.get(ptr, {})):
                s = nodes.get(edges[ptr][i])
                srcs.append("%s[%s]" % (s[1], s[2]) if s else "?")
            key = (ty, shape, " <- " + " + ".join(srcs) if srcs else "")
        else:
            key = (ty, shape, "")
        by_op[op][key] += 1

    print("# %-18s %5s  %s" % ("op", "nodes", "shape census"))
    total = 0
    for op in sorted(by_op, key=lambda o: -sum(by_op[o].values())):
        n = sum(by_op[op].values())
        total += n
        if want and op not in want:
            continue
        print("%-18s %5d" % (op, n))
        for (ty, shape, srcs), c in by_op[op].most_common():
            print("      %4d x  (%s) [%s]%s" % (c, ty, shape, srcs))
    print("# total nodes parsed: %d" % total)


if __name__ == "__main__":
    main()
