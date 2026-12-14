#!/usr/bin/env python3
"""Lever-1 analysis: per-shape IN-SITU device time per patch-0017 probe variant.

Judges by the patch-0016 device timestamps only (AGENTS.md #87: a per-op
microbench cannot rank what carries an end-to-end gap). The numbers are the
min over the instrumented calls of the per-call SUM per shape, i.e. exactly the
statistic shape_delta.py uses for RESULTS.md §23.1, so the two tables can be
read side by side.

Two things this adds over shape_delta.py:

  * the dst={1024,1370} family is SPLIT BY k. The record format carries the dst
    ne only, but that family is 96 qkv/proj GEMMs (k=1024) plus 24 fc2 GEMMs
    (k=4096) — same dst shape, 4x the inner product — so a single per-node mean
    hides both. The split is structural, not statistical: a {1024,1370} MUL_MAT
    whose PREVIOUS MUL_MAT in graph order is the {4096,1370} fc1 output is the
    fc2 of the same block (fc1 -> GELU -> fc2), every other one is k=1024.
  * the production min-of-N of the SAME process is reported next to the device
    total, so a variant that only moves device time and not wall time is visible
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

TARGET = ("MUL_MAT", (1024, 1370, 1, 1))
FOCUS = [
    ("MUL_MAT", (1024, 1370, 1, 1)),
    ("MUL_MAT", (4096, 1370, 1, 1)),
    ("MUL_MAT", (1369, 1024, 1, 1)),
    ("MUL_MAT", (5476, 256, 1, 1)),
    ("MUL_MAT", (21904, 128, 1, 1)),
    ("MUL_MAT", (87616, 64, 1, 1)),
    ("MUL_MAT", (350464, 32, 1, 1)),
    ("FLASH_ATTN_EXT", (64, 16, 1370, 1)),
    ("CONV_TRANSPOSE_2D", (74, 74, 256, 1)),
]


def load_blocks(path):
    """[(call_no, [(op, ne, us, kclass), ...], total_us)] — kclass only for MUL_MAT."""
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
            op = p[5]
            ne = tuple(int(x) for x in p[8:12])
            us = float(p[15])
        except ValueError:
            continue
        recs.append((op, ne, us))
    if cur is not None:
        blocks.append((cur, recs, total))

    # structural k split for the dst={1024,1370} MUL_MATs
    out = []
    for call, recs, total in blocks:
        prev_mm_ne = None
        tagged = []
        for op, ne, us in recs:
            kclass = None
            if op == "MUL_MAT":
                if ne == TARGET[1]:
                    kclass = "k4096" if prev_mm_ne == (4096, 1370, 1, 1) else "k1024"
                prev_mm_ne = ne
            tagged.append((op, ne, us, kclass))
        out.append((call, tagged, total))
    return out


def min_per_shape(blocks):
    """{(op, ne[, kclass]): (min over calls of the per-call sum, node count)}."""
    best = {}
    for _call, recs, _total in blocks:
        agg = collections.Counter()
        cnt = collections.Counter()
        for op, ne, us, kclass in recs:
            key = (op, ne, kclass) if kclass else (op, ne)
            agg[key] += us
            cnt[key] += 1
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
    for f in sorted(raw.glob(f"{args.model}_*_r*.ts")):
        m = re.match(rf"{args.model}_(?P<arm>.+)_r(?P<r>\d+)\.ts$", f.name)
        if not m:
            continue
        arm, rnd = m.group("arm"), int(m.group("r"))
        tsv = raw / "arms.tsv"
        if tsv.exists():
            head = tsv.read_text().splitlines()[0].split("\t")
            ok = False
            for line in tsv.read_text().splitlines()[1:]:
                d = dict(zip(head, line.split("\t")))
                if (d["arm"] == arm and d["round"] == str(rnd)
                        and d["valid"] == "1"):
                    ok = True
                    break
            if not ok:
                continue
        rec = raw / f"{args.model}_{arm}_r{rnd}.txt"
        blocks = load_blocks(f)
        if not blocks or blocks[0][2] is None:
            continue
        shapes = min_per_shape(blocks)
        dev_total = min(b[2] for b in blocks) / 1000.0
        pm, nprod = prod_min(rec, args.pass_warmup, args.dump_at) if rec.exists() \
            else (float("nan"), 0)
        a = arms.setdefault(arm, {"shapes": {}, "dev_total": [], "prod": [],
                                  "rounds": [], "n_blocks": 0})
        a["dev_total"].append(dev_total)
        a["prod"].append(pm)
        a["rounds"].append(rnd)
        a["n_blocks"] += len(blocks)
        for k, (v, n) in shapes.items():
            if k not in a["shapes"] or v < a["shapes"][k][0]:
                a["shapes"][k] = (v, n)

    if not arms:
        print("no valid arms found")
        return 1

    out = []
    w = out.append
    w(f"# lever-1 in-situ device attribution — model={args.model}")
    w(f"# min over rounds of the per-round min over instrumented calls; "
      f"production = min over the uninstrumented calls [{args.pass_warmup}, "
      f"{args.dump_at - 1})")
    w("")
    w("## whole graph")
    w(f"{'arm':<10}{'rounds':>8}{'blocks':>8}{'dev total ms':>15}"
      f"{'prod min ms':>14}{'dev/prod':>10}")
    for arm in sorted(arms):
        a = arms[arm]
        dev = min(a["dev_total"])
        prod = min(a["prod"])
        w(f"{arm:<10}{len(a['rounds']):>8}{a['n_blocks']:>8}{dev:>15.3f}"
          f"{prod:>14.3f}{dev/prod if prod else float('nan'):>10.3f}")
    w("")

    ref = arms.get("cu_ref")
    w("## per-shape device time (us summed over the nodes of that shape)")
    hdr = f"{'shape':<34}{'n':>5}" + "".join(f"{a:>13}" for a in sorted(arms))
    w(hdr)
    keys = []
    for op, ne in FOCUS:
        for k in ((op, ne, "k1024"), (op, ne, "k4096"), (op, ne)):
            if any(k in a["shapes"] for a in arms.values()) and k not in keys:
                keys.append(k)
    for k in keys:
        op, ne = k[0], k[1]
        kc = k[2] if len(k) > 2 else None
        n = max(a["shapes"].get(k, (0, 0))[1] for a in arms.values())
        name = f"{op} {ne[0]}x{ne[1]}x{ne[2]}" + (f" {kc}" if kc else "")
        row = f"{name:<34}{n:>5}"
        for arm in sorted(arms):
            v = arms[arm]["shapes"].get(k, (float('nan'), 0))[0]
            row += f"{v:>13.1f}"
        w(row)
    w("")

    if ref:
        w("## end-to-end Vulkan/CUDA (cu_ref) from the SAME session")
        base = arms.get("base")
        w(f"{'arm':<10}{'prod ms':>10}{'V/C prod':>10}{'dev ms':>10}{'V/C dev':>10}")
        refp = min(ref["prod"])
        refd = min(ref["dev_total"])
        for arm in sorted(arms):
            if arm == "cu_ref":
                continue
            p = min(arms[arm]["prod"])
            d = min(arms[arm]["dev_total"])
            w(f"{arm:<10}{p:>10.3f}{p/refp:>10.4f}{d:>10.3f}{d/refd:>10.4f}")
        if base:
            w("")
            w(f"baseline (base) prod {min(base['prod']):.3f} ms")
    text = "\n".join(out)
    print(text)

    if args.json:
        payload = {arm: {"dev_total_ms": min(a["dev_total"]),
                         "prod_min_ms": min(a["prod"]),
                         "rounds": a["rounds"],
                         "shapes": {"|".join(str(x) for x in k): list(v)
                                    for k, v in a["shapes"].items()}}
                   for arm, a in arms.items()}
        pathlib.Path(args.json).write_text(json.dumps(payload, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
