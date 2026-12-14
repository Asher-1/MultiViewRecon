#!/usr/bin/env python3
"""Per-shape / per-node / per-round in-situ device times for the FA tile screen.

Statistic (identical to every other analysis in this repo, AGENTS.md #87): for
each (op, ne0..ne3) group take the per-call SUM over the nodes of that shape,
then the MIN over the instrumented calls. Across rounds take the MIN again --
co-tenancy only ADDS latency, so the min converges to the uncontended value.

`op=NONE` rows (patch 0019's optional FA split boundary) are not nodes and are
dropped.

The FA shape is the TARGET. Everything under CONTROL is a shape that no
MAPGGML_VK_FA_* knob can reach, so it is the comparability judge: if a control
moves between two arms, the arms are not comparable and the target delta is not
readable. The PER-ROUND control table exists because a fixed arm order inside a
round makes the FIRST arm of each round systematically the most contended one,
which an aggregate min hides.

This is a CONTAMINATED screening (no quiet-GPU gate). Numbers here are NOT
acceptance numbers.
"""
import argparse
import collections
import pathlib
import sys

TARGETS = [
    ("FLASH_ATTN_EXT", (64, 16, 1370, 1)),
]
CONTROLS = [
    ("MUL_MAT", (1024, 1370, 1, 1)),
    ("MUL_MAT", (4096, 1370, 1, 1)),
    ("MUL_MAT", (21904, 128, 1, 1)),
    ("MUL_MAT", (5476, 256, 1, 1)),
    ("CONV_TRANSPOSE_2D", (74, 74, 256, 1)),
    ("CONT", (64, 1370, 16, 1)),
]
ALL_SHAPES = TARGETS + CONTROLS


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


def merge_min(dst, src):
    for k, v in src.items():
        if k not in dst or v[0] < dst[k][0]:
            dst[k] = v
    return dst


def load_arm(raw, arm):
    files = sorted(raw.glob(f"moge2_{arm}_r*.ts"))
    files = [f for f in files if ".invalid" not in f.name]
    if not files:
        return None
    shapes, nodes, devs, per_round = {}, {}, [], []
    for f in files:
        blocks = load_blocks(f)
        if not blocks:
            continue
        sh = min_per_shape(blocks)
        merge_min(shapes, sh)
        merge_min(nodes, min_per_node(blocks))
        devs.append(dev_min(blocks))
        per_round.append((f.stem.split("_r")[-1], sh, dev_min(blocks)))
    if not per_round:
        return None
    return shapes, nodes, min(devs), per_round


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--per-round", action="store_true")
    args = ap.parse_args()

    raw = pathlib.Path(args.raw)
    arms = [a for a in args.arms.split(",") if a]
    data = {}
    for arm in arms:
        r = load_arm(raw, arm)
        if r is None:
            print(f"!! no data for arm {arm} under {raw}", file=sys.stderr)
            continue
        data[arm] = r
        print(f"# arm {arm}: {len(r[3])} round file(s)")

    if not data:
        print("no arms parsed", file=sys.stderr)
        return 1

    base = "base" if "base" in data else arms[0]

    print()
    print("in-situ device time per shape, min over rounds and instrumented calls [us]")
    print(f"{'shape':38s} {'n':>3s} " + " ".join(f"{a:>10s}" for a in data))
    for label, group in (("TARGET", TARGETS), ("CONTROL", CONTROLS)):
        print(f"--- {label} ---")
        for op, ne in group:
            k = (op, ne)
            n = data[base][0].get(k, (0, 0))[1]
            row = []
            for arm in data:
                v = data[arm][0].get(k)
                row.append(f"{v[0]:10.1f}" if v else "         -")
            print(f"{op + ' ' + str(ne):38s} {n:3d} " + " ".join(row))

    print("--- graph (min of whole-graph device totals, DIFFERENT statistic) ---")
    print(f"{'device total [ms]':38s} {'':3s} " +
          " ".join(f"{data[a][2] / 1000.0:10.3f}" for a in data))

    # target delta vs base
    tk = TARGETS[0]
    bv = data[base][0].get(tk)
    if bv:
        print()
        print(f"delta vs {base} on {tk[0]} {tk[1]} (min-of-per-shape-sums):")
        for arm in data:
            if arm == base:
                continue
            v = data[arm][0].get(tk)
            if not v:
                continue
            d = v[0] - bv[0]
            pct = 100.0 * d / bv[0] if bv[0] else float("nan")
            per = d / max(1, bv[1])
            print(f"  {arm:10s} {v[0]:9.1f} us  {d:+9.1f} us  {pct:+7.2f} %  "
                  f"{per:+7.2f} us/node")

    # control flatness
    print()
    print("control flatness vs base (a moving control invalidates the target delta):")
    for op, ne in CONTROLS:
        k = (op, ne)
        bv = data[base][0].get(k)
        if not bv:
            continue
        row = []
        for arm in data:
            if arm == base:
                continue
            v = data[arm][0].get(k)
            if not v:
                row.append(f"{arm}:      -")
                continue
            pct = 100.0 * (v[0] - bv[0]) / bv[0] if bv[0] else float("nan")
            row.append(f"{arm}:{pct:+7.2f}%")
        print(f"  {op + ' ' + str(ne):38s} " + "  ".join(row))

    if args.per_round:
        print()
        print("PER-ROUND control table (detects fixed-arm-order contention bias):")
        for op, ne in (CONTROLS[:3] + TARGETS):
            k = (op, ne)
            print(f"  {op} {ne}")
            for arm in data:
                cells = []
                for rnd, sh, _dev in data[arm][3]:
                    v = sh.get(k)
                    cells.append(f"r{rnd}={v[0]:8.1f}" if v else f"r{rnd}=       -")
                print(f"    {arm:10s} " + " ".join(cells))

    # per-node FA
    fa_nodes = sorted(ni for ni, (_us, op, _ne) in data[base][1].items()
                     if op == "FLASH_ATTN_EXT")
    if fa_nodes:
        print()
        print(f"per-node FLASH_ATTN_EXT ({len(fa_nodes)} nodes) [us]")
        print(f"{'node':>6s} " + " ".join(f"{a:>10s}" for a in data))
        for ni in fa_nodes:
            row = []
            for arm in data:
                v = data[arm][1].get(ni)
                row.append(f"{v[0]:10.2f}" if v else "         -")
            print(f"{ni:6d} " + " ".join(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
