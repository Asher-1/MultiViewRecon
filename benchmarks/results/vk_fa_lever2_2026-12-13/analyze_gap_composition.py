#!/usr/bin/env python3
"""Same-session Vulkan/CUDA gap composition from the QUIET lever-2 session.

Reads the patch-0016 device timestamps of `raw/` (the idle-gated session that
closed on 2026-12-13 14:34) and answers the question RESULTS.md §23.1 asked
before patch 0018 shipped: *which shapes carry the moge2 Vulkan/CUDA gap NOW*.

Statistic — identical to shape_delta.py / analyze_fa_variant.py: for every
(op, ne0..ne3) group take the per-call SUM over the nodes of that shape, then
the MIN over the instrumented calls, then the MIN over the rounds. The device
total is the min over the calls of GPU_TS_TOTAL.

Only arms that arms.tsv marks valid=1 are used. The op=NONE rows written by
patch 0019's split boundary are not nodes and are dropped, so an arm that ran
with MAPGGML_VK_FA_TS_SPLIT=1 is still comparable with one that did not.

This is an IN-SITU attribution (AGENTS.md #87): it is NOT a per-op microbench
and must not be read as one.
"""
import argparse
import collections
import json
import pathlib
import re
import sys

CALL = re.compile(r"^CALL (?P<idx>\d+) (?P<mode>pass|prof) (?P<n>\d+) "
                  r"(?P<us>[\d.]+) (?P<sig>\S+)$")


def load_blocks(path):
    """[(call_no, [(op, ne, us, node_idx), ...], total_us)]"""
    blocks = []
    cur, recs, total = None, [], None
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
    """{(op, ne): (min over calls of the per-call sum, node count)}"""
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


def prod_min(path, pass_warmup, dump_at):
    us = []
    for line in pathlib.Path(path).read_text(errors="replace").splitlines():
        m = CALL.match(line)
        if m and m.group("mode") == "pass":
            i = int(m.group("idx"))
            if pass_warmup <= i < dump_at - 1:
                us.append(float(m.group("us")))
    return (min(us) / 1000.0, len(us)) if us else (float("nan"), 0)


def collect(raw, model, pass_warmup, dump_at):
    valid = set()
    tsv = raw / "arms.tsv"
    if tsv.exists():
        lines = tsv.read_text().splitlines()
        head = lines[0].split("\t")
        for line in lines[1:]:
            d = dict(zip(head, line.split("\t")))
            if d.get("valid") == "1":
                valid.add((d["arm"], d["round"]))

    arms = {}
    for f in sorted(raw.glob(f"{model}_*_r[0-9].ts")):
        m = re.match(rf"{model}_(?P<arm>.+)_r(?P<r>\d+)\.ts$", f.name)
        if not m:
            continue
        arm, rnd = m.group("arm"), int(m.group("r"))
        if valid and (arm, str(rnd)) not in valid:
            continue
        blocks = load_blocks(f)
        if not blocks or blocks[0][2] is None:
            continue
        rec = raw / f"{model}_{arm}_r{rnd}.txt"
        a = arms.setdefault(arm, {"shapes": {}, "dev": [], "prod": [],
                                  "rounds": [], "blocks": 0})
        a["dev"].append(min(b[2] for b in blocks) / 1000.0)
        a["rounds"].append(rnd)
        a["blocks"] += len(blocks)
        a["prod"].append(prod_min(rec, pass_warmup, dump_at)[0]
                         if rec.exists() else float("nan"))
        for k, v in min_per_shape(blocks).items():
            if k not in a["shapes"] or v[0] < a["shapes"][k][0]:
                a["shapes"][k] = v
    return arms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--model", default="moge2")
    ap.add_argument("--ref", default="cu_ref")
    ap.add_argument("--vulkan", default="f16kv_off")
    ap.add_argument("--pass-warmup", type=int, default=2)
    ap.add_argument("--dump-at", type=int, default=20)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    raw = pathlib.Path(args.raw)
    arms = collect(raw, args.model, args.pass_warmup, args.dump_at)
    if args.ref not in arms or args.vulkan not in arms:
        print(f"need both {args.ref} and {args.vulkan}; have {sorted(arms)}")
        return 1
    ref, vk = arms[args.ref], arms[args.vulkan]

    out = []
    w = out.append
    w(f"# same-session Vulkan/CUDA gap composition — model={args.model}")
    w(f"# ref={args.ref}  vulkan={args.vulkan}  "
      f"rounds ref={ref['rounds']} vulkan={vk['rounds']}  "
      f"instrumented blocks ref={ref['blocks']} vulkan={vk['blocks']}")
    w("# statistic: min over rounds of (min over instrumented calls of the "
      "per-call sum per shape)")
    w("")
    w("## whole graph")
    w(f"{'':<14}{'dev ms':>10}{'prod ms':>10}")
    for name, a in ((args.ref, ref), (args.vulkan, vk)):
        w(f"{name:<14}{min(a['dev']):>10.3f}{min(a['prod']):>10.3f}")
    d_dev = min(vk["dev"]) - min(ref["dev"])
    d_prod = min(vk["prod"]) - min(ref["prod"])
    w(f"{'delta':<14}{d_dev:>10.3f}{d_prod:>10.3f}")
    w(f"{'V/C':<14}{min(vk['dev'])/min(ref['dev']):>10.4f}"
      f"{min(vk['prod'])/min(ref['prod']):>10.4f}")
    w("")

    rows = []
    keys = set(ref["shapes"]) | set(vk["shapes"])
    for k in keys:
        r = ref["shapes"].get(k, (0.0, 0))
        v = vk["shapes"].get(k, (0.0, 0))
        if r[1] == 0 and v[1] == 0:
            continue
        rows.append((v[0] - r[0], k, r, v))
    rows.sort(key=lambda t: -t[0])
    tot = sum(t[0] for t in rows if t[0] > 0)

    w("## gap composition (Vulkan - CUDA device time per shape, us)")
    w(f"{'shape':<36}{'n':>5}{'CUDA us':>12}{'VK us':>12}{'delta':>10}"
      f"{'V/C':>8}{'share':>8}")
    for d, k, r, v in rows[:args.top]:
        op, ne = k
        name = f"{op} {ne[0]}x{ne[1]}x{ne[2]}"
        n = max(r[1], v[1])
        vc = (v[0] / r[0]) if r[0] else float("nan")
        share = (d / tot * 100.0) if (tot and d > 0) else 0.0
        w(f"{name:<36}{n:>5}{r[0]:>12.1f}{v[0]:>12.1f}{d:>10.1f}"
          f"{vc:>8.3f}{share:>7.1f}%")
    w("")
    neg = [t for t in rows if t[0] < 0]
    w(f"sum of positive deltas = {tot:.1f} us "
      f"({tot/1000.0:.3f} ms) vs whole-graph device delta {d_dev*1000.0:.1f} us; "
      f"{len(neg)} shape(s) are FASTER on Vulkan "
      f"(sum {sum(t[0] for t in neg):.1f} us)")
    w("")

    w("## per-node view of the top shapes")
    w(f"{'shape':<36}{'n':>5}{'CUDA us/node':>14}{'VK us/node':>13}{'V/C':>8}")
    for d, k, r, v in rows[:args.top]:
        op, ne = k
        name = f"{op} {ne[0]}x{ne[1]}x{ne[2]}"
        n = max(r[1], v[1]) or 1
        w(f"{name:<36}{n:>5}{r[0]/n:>14.2f}{v[0]/n:>13.2f}"
          f"{(v[0]/r[0]) if r[0] else float('nan'):>8.3f}")
    text = "\n".join(out)
    print(text)

    if args.json:
        payload = {
            "model": args.model,
            "ref": args.ref,
            "vulkan": args.vulkan,
            "ref_rounds": ref["rounds"],
            "vulkan_rounds": vk["rounds"],
            "ref_dev_ms": min(ref["dev"]),
            "vulkan_dev_ms": min(vk["dev"]),
            "ref_prod_ms": min(ref["prod"]),
            "vulkan_prod_ms": min(vk["prod"]),
            "dev_delta_ms": d_dev,
            "prod_delta_ms": d_prod,
            "vc_dev": min(vk["dev"]) / min(ref["dev"]),
            "vc_prod": min(vk["prod"]) / min(ref["prod"]),
            "sum_positive_delta_us": tot,
            "shapes": [
                {"op": k[0], "ne": list(k[1]),
                 "n": max(r[1], v[1]),
                 "cuda_us": r[0], "vulkan_us": v[0], "delta_us": d,
                 "vc": (v[0] / r[0]) if r[0] else None,
                 "share_pct": (d / tot * 100.0) if (tot and d > 0) else 0.0}
                for d, k, r, v in rows
            ],
        }
        pathlib.Path(args.json).write_text(json.dumps(payload, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
