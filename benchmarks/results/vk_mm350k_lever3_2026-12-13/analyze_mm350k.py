#!/usr/bin/env python3
"""Per-shape / per-node in-situ device times for the lever-3 screening arms.

Same statistic as every other analysis in this repo (AGENTS.md #87): for each
(op, ne0..ne3) group take the per-call SUM over the nodes of that shape, then
the MIN over the instrumented calls. `op=NONE` rows (patch 0019's FA split
boundary) are not nodes and are dropped.

The node indices are stable across arms (same graph, same order), so the
per-node table below is a like-for-like comparison even when a knob changes
which pipeline a node runs.

NOTE: the screening arms are CONTAMINATED (no quiet-GPU gate). Use the control
shapes to judge whether two arms are comparable at all.
"""
import argparse
import collections
import pathlib
import sys

TARGETS = [
    ("MUL_MAT", (350464, 32, 1, 1)),
    ("MUL_MAT", (350464, 3, 1, 1)),
    ("MUL_MAT", (350464, 1, 1, 1)),
    # patch 0021 also fires here (wg0=1369, saved 101 MiB) but the screening
    # showed it is compute-bound (38.9 TFLOP/s), so the saving does not land.
    ("MUL_MAT", (87616, 64, 1, 1)),
]
CONTROLS = [
    ("FLASH_ATTN_EXT", (64, 16, 1370, 1)),
    ("MUL_MAT", (1024, 1370, 1, 1)),
    ("MUL_MAT", (4096, 1370, 1, 1)),
    ("MUL_MAT", (21904, 128, 1, 1)),
    ("MUL_MAT", (5476, 256, 1, 1)),
    ("CONV_TRANSPOSE_2D", (74, 74, 256, 1)),
]
BIG_NODES = [866, 871, 954]  # the three k=576 {350464,32} nodes


def load_blocks(path):
    blocks, cur, recs, total = [], None, [], None
    for line in pathlib.Path(path).read_text(errors="replace").splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "GPU_TS_HEADER":
            if cur is not None:
                blocks.append((cur, recs, total))
            cur = int(p[2].split("=")[1])
            recs, total = [], None
            continue
        if p[0] == "GPU_TS_TOTAL":
            total = float(p[2])
            continue
        if p[0] != "GPU_TS" or cur is None or len(p) < 16:
            continue
        try:
            node_idx = int(p[2])
            op = p[5]
            ne = tuple(int(x) for x in p[8:12])
            us = float(p[15])
        except ValueError:
            continue
        recs.append((op, ne, us, node_idx))
    if cur is not None:
        blocks.append((cur, recs, total))
    return blocks


def min_per_shape(blocks):
    best = {}
    for _call, recs, _total in blocks:
        agg = collections.Counter()
        cnt = collections.Counter()
        for op, ne, us, _ni in recs:
            if op == "NONE":
                continue
            agg[(op, ne)] += us
            cnt[(op, ne)] += 1
        for k, v in agg.items():
            if k not in best or v < best[k][0]:
                best[k] = (v, cnt[k])
    return best


def merge_min(dst, src):
    """Min over rounds: co-tenancy only ADDS latency, so the min converges."""
    for k, v in src.items():
        if k not in dst or v[0] < dst[k][0]:
            dst[k] = v
    return dst


def load_arm(raw, arm):
    """All moge2_<arm>_r*.ts of one arm, merged by min."""
    files = sorted(raw.glob(f"moge2_{arm}_r*.ts"))
    files = [f for f in files if ".invalid" not in f.name]
    if not files:
        return None
    shapes, nodes, devs, nfiles = {}, {}, [], 0
    for f in files:
        blocks = load_blocks(f)
        if not blocks:
            continue
        nfiles += 1
        merge_min(shapes, min_per_shape(blocks))
        merge_min(nodes, min_per_node(blocks))
        devs.append(dev_min(blocks))
    if not nfiles:
        return None
    return shapes, nodes, min(devs), nfiles


def min_per_node(blocks):
    best = {}
    for _call, recs, _total in blocks:
        for op, ne, us, ni in recs:
            if op == "NONE":
                continue
            if ni not in best or us < best[ni][0]:
                best[ni] = (us, op, ne)
    return best


def dev_min(blocks):
    vals = [t for _c, _r, t in blocks if t is not None]
    return min(vals) if vals else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--arms", required=True, help="comma separated arm names")
    args = ap.parse_args()

    raw = pathlib.Path(args.raw)
    arms = [a for a in args.arms.split(",") if a]
    data = {}
    for arm in arms:
        r = load_arm(raw, arm)
        if r is None:
            print(f"!! no data for arm {arm} under {raw}", file=sys.stderr)
            continue
        data[arm] = (r[0], r[1], r[2])
        print(f"# arm {arm}: {r[3]} round file(s), min over rounds and calls")

    if not data:
        print("no arms parsed", file=sys.stderr)
        return 1

    base = "base" if "base" in data else arms[0]

    def fmt(k):
        row = []
        for arm in data:
            v = data[arm][0].get(k)
            row.append(f"{v[0]:9.1f}" if v else "        -")
        return row

    print(f"in-situ device time per shape, min over instrumented calls [us]")
    print(f"{'shape':38s} {'n':>3s} " + " ".join(f"{a:>9s}" for a in data))
    for label, group in (("TARGET", TARGETS), ("CONTROL", CONTROLS)):
        print(f"--- {label} ---")
        for op, ne in group:
            k = (op, ne)
            n = data[base][0].get(k, (0, 0))[1]
            name = f"{op} {ne}"
            print(f"{name:38s} {n:3d} " + " ".join(fmt(k)))
    print("--- graph ---")
    print(f"{'device total [ms]':38s} {'':3s} " +
          " ".join(f"{data[a][2]/1000.0:9.3f}" for a in data))

    print()
    print("per-node, the three k=576 {350464,32} nodes [us]")
    print(f"{'node':38s} {'':3s} " + " ".join(f"{a:>9s}" for a in data))
    for ni in BIG_NODES:
        row = []
        for arm in data:
            v = data[arm][1].get(ni)
            row.append(f"{v[0]:9.1f}" if v else "        -")
        print(f"{'node %d' % ni:38s} {'':3s} " + " ".join(row))

    print()
    print("delta vs %s on the TARGET shapes [us]" % base)
    for op, ne in TARGETS:
        k = (op, ne)
        if k not in data[base][0]:
            continue
        b = data[base][0][k][0]
        parts = []
        for arm in data:
            v = data[arm][0].get(k)
            if v:
                parts.append(f"{arm}={v[0]-b:+8.1f}")
        print(f"  {op} {ne}: " + "  ".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
