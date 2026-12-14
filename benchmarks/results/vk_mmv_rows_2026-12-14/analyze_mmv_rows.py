#!/usr/bin/env python3
"""Per-shape / per-node in-situ device times + production wall time for the
patch-0025 GEMV rows-per-workgroup screen.

Statistic discipline (AGENTS.md): the two numbers below are NOT mixed.

  * per-shape device time  = for each (op, ne0..ne3) group take the per-call SUM
    over the nodes of that shape, then the MIN over the INSTRUMENTED calls
    (patch-0016 device timestamps; DUMP_AT=20 so calls 20.. are instrumented).
    This is a min-of-per-shape-sums.
  * production wall time   = MIN over the UNINSTRUMENTED calls (0..DUMP_AT-1)
    of the whole-graph iteration wall time, read from the CLI's `iterations_ms`.
    This is a min-of-whole-graph-total. `inference_p50` in the log is NOT used:
    it is computed over all 40 calls, i.e. it mixes instrumented and
    uninstrumented calls.

`op=NONE` rows (patch 0019's FA split boundary) are not nodes and are dropped.
Node indices are stable across arms (same graph, same order), so the per-node
table is a like-for-like comparison even when a knob changes which pipeline a
node runs.

The control shapes are what decides whether two arms are comparable at all:
patch 0025 only touches the non-quantised GEMV pipelines, so every control
shape that does NOT route to ggml_vk_mul_mat_vec_q_f16 must stay flat.
"""
import argparse
import collections
import json
import pathlib
import re
import sys

TARGETS = [
    ("MUL_MAT", (350464, 3, 1, 1)),
    ("MUL_MAT", (350464, 1, 1, 1)),
]
# Controls that must NOT move (patch 0025 cannot reach them: they are either
# coopmat MUL_MAT, FA, or CONV_TRANSPOSE_2D).
CONTROLS = [
    ("FLASH_ATTN_EXT", (64, 16, 1370, 1)),
    ("MUL_MAT", (1024, 1370, 1, 1)),
    ("MUL_MAT", (4096, 1370, 1, 1)),
    ("MUL_MAT", (350464, 32, 1, 1)),
    ("MUL_MAT", (5476, 256, 1, 1)),
    ("MUL_MAT", (21904, 128, 1, 1)),
    ("MUL_MAT", (87616, 64, 1, 1)),
    ("CONV_TRANSPOSE_2D", (74, 74, 256, 1)),
]
# GEMV nodes that patch 0025 DOES reach but that are not the target: they are
# reported separately so a regression on them cannot hide behind the target win.
GEMV_SIDE = [
    ("MUL_MAT", (1024, 1, 1, 1)),
]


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


def load_arm(raw, arm, model="moge2"):
    files = sorted(raw.glob(f"{model}_{arm}_r*.ts"))
    files = [f for f in files if ".invalid" not in f.name]
    if not files:
        return None
    shapes, nodes, devs, nfiles = {}, {}, [], 0
    per_round = {}
    for f in files:
        blocks = load_blocks(f)
        if not blocks:
            continue
        nfiles += 1
        s = min_per_shape(blocks)
        merge_min(shapes, s)
        merge_min(nodes, min_per_node(blocks))
        d = dev_min(blocks)
        devs.append(d)
        m = re.search(r"_r(\d+)\.ts$", f.name)
        per_round[int(m.group(1)) if m else -1] = (s, d)
    if not nfiles:
        return None
    return shapes, nodes, min(devs), nfiles, per_round


def load_production(raw, arm, model="moge2", dump_at=20):
    """min over the UNINSTRUMENTED calls of the whole-graph wall time [ms]."""
    out = {}
    for f in sorted(raw.glob(f"{model}_{arm}_r*.log")):
        if ".invalid" in f.name:
            continue
        txt = f.read_text(errors="replace")
        line = None
        for ln in txt.splitlines():
            if ln.startswith("{") and '"timing_ms"' in ln:
                line = ln
                break
        if line is None:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        it = d["timing_ms"].get("iterations_ms") or []
        m = re.search(r"_r(\d+)\.log$", f.name)
        r = int(m.group(1)) if m else -1
        if not it:
            continue
        prod = it[:dump_at]
        out[r] = (min(prod), len(prod), d["timing_ms"].get("inference_p50"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--arms", required=True, help="comma separated arm names")
    ap.add_argument("--base", default="base")
    ap.add_argument("--dump-at", type=int, default=20)
    ap.add_argument("--per-round", action="store_true")
    ap.add_argument("--list-all", action="store_true",
                    help="print EVERY (op, ne) shape with its per-arm time and "
                         "delta vs --base, sorted by |delta| -- used for the "
                         "blast-radius check on models other than moge2, where "
                         "the TARGETS/CONTROLS lists above do not apply")
    ap.add_argument("--list-top", type=int, default=25)
    ap.add_argument("--model", default="moge2",
                    help="tag prefix used by run_screen.sh (MODEL=...)")
    args = ap.parse_args()

    raw = pathlib.Path(args.raw)
    arms = [a for a in args.arms.split(",") if a]
    data, prod = {}, {}
    for arm in arms:
        r = load_arm(raw, arm, model=args.model)
        if r is None:
            print(f"!! no .ts data for arm {arm} under {raw}", file=sys.stderr)
            continue
        data[arm] = (r[0], r[1], r[2], r[4])
        print(f"# arm {arm}: {r[3]} round file(s), min over rounds and instrumented calls")
        prod[arm] = load_production(raw, arm, model=args.model, dump_at=args.dump_at)
    if not data:
        print("no arms parsed", file=sys.stderr)
        return 1

    base = args.base if args.base in data else arms[0]

    def row(k):
        return " ".join(
            f"{data[a][0][k][0]:9.1f}" if k in data[a][0] else "        -"
            for a in data
        )

    print()
    print("in-situ device time per shape, min over instrumented calls [us]")
    print(f"{'shape':38s} {'n':>3s} " + " ".join(f"{a:>9s}" for a in data))
    for label, group in (("TARGET", TARGETS), ("GEMV-SIDE", GEMV_SIDE),
                         ("CONTROL", CONTROLS)):
        print(f"--- {label} ---")
        for op, ne in group:
            k = (op, ne)
            n = data[base][0].get(k, (0, 0))[1]
            print(f"{op + ' ' + str(ne):38s} {n:3d} {row(k)}")
    print("--- graph ---")
    print(f"{'device total [ms]':38s} {'':3s} " +
          " ".join(f"{data[a][2] / 1000.0:9.3f}" for a in data))

    print()
    print("delta vs %s [us] (negative = faster)" % base)
    for label, group in (("TARGET", TARGETS), ("GEMV-SIDE", GEMV_SIDE),
                         ("CONTROL", CONTROLS)):
        print(f"--- {label} ---")
        for op, ne in group:
            k = (op, ne)
            if k not in data[base][0]:
                continue
            b = data[base][0][k][0]
            parts = [f"{a}={data[a][0][k][0] - b:+9.1f}"
                     for a in data if k in data[a][0]]
            print(f"  {op} {ne}: " + "  ".join(parts))

    if args.list_all:
        keys = set()
        for a in data:
            keys |= set(data[a][0].keys())
        rows = []
        for k in keys:
            if k not in data[base][0]:
                continue
            b = data[base][0][k][0]
            worst = max((abs(data[a][0][k][0] - b) for a in data if k in data[a][0]),
                        default=0.0)
            rows.append((worst, k, b))
        rows.sort(reverse=True)
        print()
        print("ALL shapes, sorted by |delta| vs %s [us]" % base)
        print(f"{'shape':40s} {'n':>3s} " + " ".join(f"{a:>9s}" for a in data)
              + "   delta")
        for worst, k, b in rows[: args.list_top]:
            n = data[base][0][k][1]
            vals = " ".join(
                f"{data[a][0][k][0]:9.1f}" if k in data[a][0] else "        -"
                for a in data)
            print(f"{k[0] + ' ' + str(k[1]):40s} {n:3d} {vals}   {worst:9.1f}")
        return 0

    print()
    print("production wall time, min over UNINSTRUMENTED calls 0..%d [ms]" % (args.dump_at - 1))
    print(f"{'arm':12s} {'min':>9s} {'n':>4s} {'per-round mins':>40s}  (p50 over all calls, NOT used)")
    for a in data:
        pr = prod.get(a, {})
        if not pr:
            print(f"{a:12s} {'-':>9s}")
            continue
        mins = [pr[r][0] for r in sorted(pr)]
        print(f"{a:12s} {min(mins):9.3f} {pr[sorted(pr)[0]][1]:4d} "
              f"{' '.join(f'{m:.2f}' for m in mins):>40s}  p50={pr[sorted(pr)[0]][2]}")

    if args.per_round:
        print()
        print("per-round device total [ms] (round-order effect detector)")
        rounds = sorted({r for a in data for r in data[a][3]})
        print(f"{'arm':12s} " + " ".join(f"{'r%d' % r:>9s}" for r in rounds))
        for a in data:
            vals = []
            for r in rounds:
                v = data[a][3].get(r)
                vals.append(f"{v[1] / 1000.0:9.3f}" if v else "        -")
            print(f"{a:12s} " + " ".join(vals))
        print()
        print("per-round TARGET shape sum [us]")
        for op, ne in TARGETS:
            k = (op, ne)
            print(f"  {op} {ne}")
            for a in data:
                vals = []
                for r in rounds:
                    v = data[a][3].get(r)
                    vals.append(f"{v[0][k][0]:9.1f}"
                                if v and k in v[0] else "        -")
                print(f"    {a:12s} " + " ".join(vals))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
