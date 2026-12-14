#!/usr/bin/env python3
"""Lever-2 analysis: FLASH_ATTN_EXT dst={64,16,1370} IN SITU, per patch-0020 arm.

Judges by the patch-0016 device timestamps only (AGENTS.md #87: a per-op
microbench cannot rank what carries an end-to-end gap). The statistic is the
min over the instrumented calls of the per-call SUM per shape — exactly the one
shape_delta.py uses for RESULTS.md §23.1, so the tables read side by side.

What this adds over shape_delta.py:

  * the FA node is split into DISPATCH and GAP when the arm ran with
    MAPGGML_VK_FA_TS_SPLIT=1 (patch 0019). Patch 0016 attributes
    [mark_k, mark_{k+1}) to node k; patch 0019 writes an extra boundary right
    after the FA dispatch, so that interval becomes [mark_k, mark_post) =
    dispatch and [mark_post, mark_{k+1}) = gap, recorded as an op=NONE row with
    node_idx -1. The two halves sum to exactly the patch-0016 interval, so the
    `fa_total` column is comparable with arms that did not split.
  * the production min-of-N of the SAME process is reported next to the device
    total, so a change that only moves device time and not wall time is visible
    as such (and vice versa).
"""
import argparse
import collections
import json
import pathlib
import re
import sys

CALL = re.compile(r"^CALL (?P<idx>\d+) (?P<mode>pass|prof) (?P<n>\d+) "
                  r"(?P<us>[\d.]+) (?P<sig>\S+)$")

FA = ("FLASH_ATTN_EXT", (64, 16, 1370, 1))
FOCUS = [
    FA,
    ("MUL_MAT", (1024, 1370, 1, 1)),
    ("MUL_MAT", (4096, 1370, 1, 1)),
    ("CONT", (64, 1370, 16, 1)),
    ("CONV_TRANSPOSE_2D", (74, 74, 256, 1)),
]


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


def fa_split(blocks):
    """per call: (dispatch_us, gap_us, n_nodes) for the FA shape."""
    out = []
    for _call, recs, _total in blocks:
        disp = gap = 0.0
        n = 0
        for i, (op, ne, us, _ni) in enumerate(recs):
            if (op, ne) != FA:
                continue
            n += 1
            disp += us
            # the next record is the post-dispatch boundary of patch 0019 when
            # the arm ran with MAPGGML_VK_FA_TS_SPLIT=1; it is an op=NONE row
            # with node_idx -1, and its interval is the gap
            if i + 1 < len(recs) and recs[i + 1][0] == "NONE" and recs[i + 1][3] == -1:
                gap += recs[i + 1][2]
        out.append((disp, gap, n))
    return out


def min_per_shape(blocks):
    """{(op, ne): (min over calls of the per-call sum, node count)}"""
    best = {}
    for _call, recs, _total in blocks:
        agg = collections.Counter()
        cnt = collections.Counter()
        for op, ne, us, _ni in recs:
            if op == "NONE":
                continue  # patch-0019 boundaries, not nodes
            agg[(op, ne)] += us
            cnt[(op, ne)] += 1
        for k, v in agg.items():
            if k not in best or v < best[k][0]:
                best[k] = (v, cnt[k])
    return best


def prod_min(path, pass_warmup, dump_at):
    """min over the UNINSTRUMENTED steady calls (the production reference)."""
    us = []
    for line in pathlib.Path(path).read_text(errors="replace").splitlines():
        m = CALL.match(line)
        if m and m.group("mode") == "pass":
            i = int(m.group("idx"))
            if pass_warmup <= i < dump_at - 1:
                us.append(float(m.group("us")))
    return (min(us) / 1000.0, len(us)) if us else (float("nan"), 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--model", default="moge2")
    ap.add_argument("--pass-warmup", type=int, default=2)
    ap.add_argument("--dump-at", type=int, default=20)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    raw = pathlib.Path(args.raw)

    arms = {}
    tsv = raw / "arms.tsv"
    valid = set()
    if tsv.exists():
        lines = tsv.read_text().splitlines()
        head = lines[0].split("\t")
        for line in lines[1:]:
            d = dict(zip(head, line.split("\t")))
            if d.get("valid") == "1":
                valid.add((d["arm"], d["round"]))

    for f in sorted(raw.glob(f"{args.model}_*_r[0-9].ts")):
        m = re.match(rf"{args.model}_(?P<arm>.+)_r(?P<r>\d+)\.ts$", f.name)
        if not m:
            continue
        arm, rnd = m.group("arm"), int(m.group("r"))
        if valid and (arm, str(rnd)) not in valid:
            continue
        rec = raw / f"{args.model}_{arm}_r{rnd}.txt"
        blocks = load_blocks(f)
        if not blocks or blocks[0][2] is None:
            continue
        shapes = min_per_shape(blocks)
        fa = fa_split(blocks)
        dev_total = min(b[2] for b in blocks) / 1000.0
        pm, nprod = prod_min(rec, args.pass_warmup, args.dump_at) if rec.exists() \
            else (float("nan"), 0)
        a = arms.setdefault(arm, {"shapes": {}, "dev_total": [], "prod": [],
                                  "rounds": [], "n_blocks": 0,
                                  "fa_disp": [], "fa_gap": [], "fa_n": 0})
        a["dev_total"].append(dev_total)
        a["prod"].append(pm)
        a["rounds"].append(rnd)
        a["n_blocks"] += len(blocks)
        if fa:
            a["fa_disp"].append(min(x[0] for x in fa))
            a["fa_gap"].append(min(x[1] for x in fa))
            a["fa_n"] = max(a["fa_n"], max(x[2] for x in fa))
        for k, (v, n) in shapes.items():
            if k not in a["shapes"] or v < a["shapes"][k][0]:
                a["shapes"][k] = (v, n)

    if not arms:
        print("no valid arms found")
        return 1

    out = []
    w = out.append
    w(f"# lever-2 in-situ device attribution — model={args.model}")
    w(f"# min over rounds of the per-round min over instrumented calls; "
      f"production = min over the uninstrumented calls [{args.pass_warmup}, "
      f"{args.dump_at - 1})")
    w("")
    w("## whole graph")
    w(f"{'arm':<16}{'rounds':>8}{'blocks':>8}{'dev total ms':>15}"
      f"{'prod min ms':>14}{'dev/prod':>10}")
    for arm in sorted(arms):
        a = arms[arm]
        dev = min(a["dev_total"])
        prod = min(a["prod"])
        w(f"{arm:<16}{len(a['rounds']):>8}{a['n_blocks']:>8}{dev:>15.3f}"
          f"{prod:>14.3f}{dev/prod if prod else float('nan'):>10.3f}")
    w("")

    w("## FLASH_ATTN_EXT dst={64,16,1370} — dispatch vs gap (patch 0019 split)")
    w(f"{'arm':<16}{'nodes':>7}{'dispatch us':>14}{'gap us':>11}"
      f"{'total us':>12}{'us/node':>10}")
    for arm in sorted(arms):
        a = arms[arm]
        if not a["fa_disp"]:
            continue
        d = min(a["fa_disp"])
        g = min(a["fa_gap"])
        n = a["fa_n"] or 1
        w(f"{arm:<16}{a['fa_n']:>7}{d:>14.1f}{g:>11.3f}{d+g:>12.1f}"
          f"{(d+g)/n:>10.2f}")
    w("")

    ref = arms.get("cu_ref")
    w("## per-shape device time (us summed over the nodes of that shape)")
    hdr = f"{'shape':<34}{'n':>5}" + "".join(f"{a:>16}" for a in sorted(arms))
    w(hdr)
    for op, ne in FOCUS:
        k = (op, ne)
        if not any(k in a["shapes"] for a in arms.values()):
            continue
        n = max(a["shapes"].get(k, (0, 0))[1] for a in arms.values())
        name = f"{op} {ne[0]}x{ne[1]}x{ne[2]}"
        row = f"{name:<34}{n:>5}"
        for arm in sorted(arms):
            v = arms[arm]["shapes"].get(k, (float("nan"), 0))[0]
            row += f"{v:>16.1f}"
        w(row)
    w("")

    if ref:
        w("## end-to-end Vulkan/CUDA (cu_ref) from the SAME session")
        w(f"{'arm':<16}{'prod ms':>10}{'V/C prod':>10}{'dev ms':>10}{'V/C dev':>10}")
        refp = min(ref["prod"])
        refd = min(ref["dev_total"])
        for arm in sorted(arms):
            if arm == "cu_ref":
                continue
            p = min(arms[arm]["prod"])
            d = min(arms[arm]["dev_total"])
            w(f"{arm:<16}{p:>10.3f}{p/refp:>10.4f}{d:>10.3f}{d/refd:>10.4f}")
        w("")
        fa_ref = ref["shapes"].get(FA)
        if fa_ref:
            w("## FLASH_ATTN_EXT shape V/C")
            for arm in sorted(arms):
                if arm == "cu_ref":
                    continue
                v = arms[arm]["shapes"].get(FA)
                if v:
                    w(f"{arm:<16}{v[0]:>12.1f} us  V/C={v[0]/fa_ref[0]:>7.4f}")
    text = "\n".join(out)
    print(text)

    if args.json:
        payload = {arm: {"dev_total_ms": min(a["dev_total"]),
                         "prod_min_ms": min(a["prod"]),
                         "rounds": a["rounds"],
                         "fa_dispatch_us": min(a["fa_disp"]) if a["fa_disp"] else None,
                         "fa_gap_us": min(a["fa_gap"]) if a["fa_gap"] else None,
                         "shapes": {"|".join(str(x) for x in k): list(v)
                                    for k, v in a["shapes"].items()}}
                   for arm, a in arms.items()}
        pathlib.Path(args.json).write_text(json.dumps(payload, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
