#!/usr/bin/env python3
"""Per-shape node-level Vulkan-vs-CUDA comparison from the patch-0016 dumps.

WHY: the family table says the 147 `linears` mul_mats carry +3.998 ms of the
moge2 production gap (53.95 %) and FLASH_ATTN_EXT another +2.061 ms (27.80 %),
but the family row cannot say WHICH shapes inside those families carry it, and
the 2026-12-11 microbench (RESULTS.md 19.5) disagreed with the in-situ number.
This groups every boundary by (op, ne0..ne3) so the gap is attributed to
concrete shapes, on BOTH backends, from the SAME dump format.
"""
import argparse
import collections
import pathlib
import sys


def load_calls(path):
    """Return {call_no: [(op, ne0, ne1, ne2, ne3, us), ...]}."""
    calls = collections.OrderedDict()
    cur = None
    for line in pathlib.Path(path).read_text(errors="replace").splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "GPU_TS_HEADER":
            cur = int(p[2].split("=")[1])
            calls[cur] = []
            continue
        if p[0] != "GPU_TS" or cur is None:
            continue
        if len(p) < 16:
            continue
        try:
            # GPU_TS idx node flag srcs OP prec dtype ne0 ne1 ne2 ne3 src0op src1op nsrc us
            op = p[5]
            ne = tuple(int(x) for x in p[8:12])
            us = float(p[15])
        except ValueError:
            continue
        calls[cur].append((op, ne, us))
    return calls


def min_per_shape(calls):
    """min over calls of the per-call sum per shape -> {shape: (us, n)}."""
    best = {}
    for _call, rows in calls.items():
        agg = collections.Counter()
        cnt = collections.Counter()
        for op, ne, us in rows:
            agg[(op, ne)] += us
            cnt[(op, ne)] += 1
        for k, v in agg.items():
            if k not in best or v < best[k][0]:
                best[k] = (v, cnt[k])
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuda", required=True)
    ap.add_argument("--vulkan", required=True)
    ap.add_argument("--op", default=None, help="only this op (e.g. MUL_MAT)")
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()

    cu = min_per_shape(load_calls(args.cuda))
    vk = min_per_shape(load_calls(args.vulkan))

    rows = []
    for k in set(cu) | set(vk):
        op, ne = k
        if args.op and op != args.op:
            continue
        cu_us, cu_n = cu.get(k, (0.0, 0))
        vk_us, vk_n = vk.get(k, (0.0, 0))
        n = max(cu_n, vk_n)
        d = vk_us - cu_us
        ratio = (vk_us / cu_us) if cu_us > 0 else float("nan")
        rows.append((d, op, ne, n, cu_us, vk_us, ratio))

    rows.sort(reverse=True)
    tot_cu = sum(r[4] for r in rows)
    tot_vk = sum(r[5] for r in rows)
    tot_d = sum(r[0] for r in rows)
    print(f"# shapes={len(rows)}  cuda={tot_cu/1e3:.3f} ms  "
          f"vulkan={tot_vk/1e3:.3f} ms  delta={tot_d/1e3:+.3f} ms  "
          f"v/c={tot_vk/tot_cu:.4f}x" if tot_cu else "# empty")
    print(f"{'op':<18}{'ne0':>8}{'ne1':>8}{'ne2':>5}{'ne3':>5}{'n':>5}"
          f"{'cu us':>11}{'vk us':>11}{'delta us':>11}{'v/c':>8}{'us/node cu':>12}{'us/node vk':>12}")
    for d, op, ne, n, cu_us, vk_us, ratio in rows[: args.top]:
        print(f"{op:<18}{ne[0]:>8}{ne[1]:>8}{ne[2]:>5}{ne[3]:>5}{n:>5}"
              f"{cu_us:>11.1f}{vk_us:>11.1f}{d:>+11.1f}{ratio:>8.3f}"
              f"{cu_us/n:>12.2f}{vk_us/n:>12.2f}")
    if len(rows) > args.top:
        rest = rows[args.top:]
        print(f"# ... {len(rest)} more shapes, delta "
              f"{sum(r[0] for r in rest)/1e3:+.3f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
