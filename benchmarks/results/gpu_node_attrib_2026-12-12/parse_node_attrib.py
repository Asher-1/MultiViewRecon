#!/usr/bin/env python3
"""Aggregate the LD_PRELOAD per-node GPU records into the CUDA-vs-Vulkan
attribution table (RESULTS.md §19.6).

Method (identical for both backends, see node_prof_preload.c):
  * every intercepted ggml_backend_graph_compute call is either "pass"
    (production: the real function is called once for the whole graph) or
    "prof" (the graph is split into single-node views, each timed);
  * both phases run in the SAME process, so a backend's profile and its own
    production reference can never come from different sessions;
  * per round the parser takes the min over the steady calls of each phase
    (the first PASS_WARMUP / PROF_WARMUP calls are dropped: CUDA graph capture
    needs two identical calls before it replays), then the min over the
    clock-gated valid rounds.

What the table can and cannot say: the profiled total is ABOVE the production
total on both backends, because per-node splitting removes the batched
submission (whole-graph CUDA-graph replay / Vulkan command-buffer batching) and
adds one synchronize per node. The difference between the production gap and
the profiled gap is printed as an explicit UNATTRIBUTED residual — it is never
folded into a family.
"""
import argparse
import collections
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"

CALL = re.compile(r"^CALL (?P<idx>\d+) (?P<mode>pass|prof) (?P<n>\d+) "
                  r"(?P<us>[\d.]+) (?P<sig>\S+)$")
NODE = re.compile(r"^NODE (?P<idx>\d+) (?P<i>\d+) (?P<opid>\d+) (?P<op>\S+) "
                  r"(?P<type>\S+) (?P<ne0>\d+) (?P<ne1>\d+) (?P<ne2>\d+) "
                  r"(?P<ne3>\d+) (?P<us>[\d.]+) (?P<s0>\S+) (?P<s1>\S+) "
                  r"(?P<flags>\d+)$")

UNARY_OPS = {"GELU", "GELU_ERF", "GELU_QUICK", "RELU", "SILU", "TANH",
             "SIGMOID", "HARDSIGMOID", "HARDSWISH", "EXP", "LOG", "NEG",
             "ABS", "SQR", "SQRT", "CLAMP", "FLOOR", "CEIL", "ROUND", "TRUNC"}

# rows the brief asks for, plus the extra ops the moge graph actually contains
FAMILY_ORDER = [
    "im2col",
    "conv-GEMM (mul_mat fed by im2col)",
    "conv ops (CONV_2D / CONV_TRANSPOSE_2D)",
    "linears (mul_mat)",
    "ADD",
    "UNARY",
    "concat",
    "cont",
    "FLASH_ATTN_EXT",
    "NORM",
    "MUL",
    "PAD",
    "UPSCALE",
    "SUB/DIV/other binary",
    "other ops",
    "no-op views (not submitted)",
]
CONV_ROLLUP = ["im2col", "conv-GEMM (mul_mat fed by im2col)",
               "conv ops (CONV_2D / CONV_TRANSPOSE_2D)"]


def family(rec):
    op, flags = rec["op"], rec["flags"]
    if flags & 1:
        return "no-op views (not submitted)"
    if op == "IM2COL":
        return "im2col"
    if op == "MUL_MAT":
        if flags & (2 | 4):
            return "conv-GEMM (mul_mat fed by im2col)"
        return "linears (mul_mat)"
    if op in ("CONV_2D", "CONV_TRANSPOSE_2D"):
        return "conv ops (CONV_2D / CONV_TRANSPOSE_2D)"
    if op == "ADD":
        return "ADD"
    if op in UNARY_OPS or op == "UNARY":
        return "UNARY"
    if op == "CONCAT":
        return "concat"
    if op == "CONT":
        return "cont"
    if op == "FLASH_ATTN_EXT":
        return "FLASH_ATTN_EXT"
    if op == "NORM":
        return "NORM"
    if op == "MUL":
        return "MUL"
    if op == "PAD":
        return "PAD"
    if op == "UPSCALE":
        return "UPSCALE"
    if op in ("SUB", "DIV"):
        return "SUB/DIV/other binary"
    return "other ops"


def parse_record(path):
    calls = {}          # idx -> dict(mode, n, us, nodes=[...])
    for line in path.read_text(errors="replace").splitlines():
        m = CALL.match(line)
        if m:
            idx = int(m.group("idx"))
            c = calls.setdefault(idx, {"mode": m.group("mode"),
                                       "n": int(m.group("n")),
                                       "us": float(m.group("us")),
                                       "sig": m.group("sig"), "nodes": []})
            c["mode"], c["n"], c["us"], c["sig"] = (m.group("mode"),
                                                    int(m.group("n")),
                                                    float(m.group("us")),
                                                    m.group("sig"))
            continue
        m = NODE.match(line)
        if m:
            # the interposer writes a prof call's NODE lines BEFORE its CALL
            # line, so the call dict has to be created lazily
            rec = {"i": int(m.group("i")), "op": m.group("op"),
                   "opid": int(m.group("opid")), "type": m.group("type"),
                   "ne": [int(m.group(k)) for k in ("ne0", "ne1", "ne2", "ne3")],
                   "us": float(m.group("us")), "s0": m.group("s0"),
                   "s1": m.group("s1"), "flags": int(m.group("flags"))}
            calls.setdefault(int(m.group("idx")),
                             {"mode": "prof", "n": 0, "us": 0.0,
                              "sig": "", "nodes": []})["nodes"].append(rec)
    return [calls[k] for k in sorted(calls) if calls[k]["n"] > 0]


def steady(calls, mode, warmup):
    sel = [c for c in calls if c["mode"] == mode]
    return sel[warmup:] if len(sel) > warmup else []


def load_clocks():
    rows = []
    f = RAW / "clocks.tsv"
    if f.exists():
        head = f.read_text().splitlines()[0].split("\t")
        for line in f.read_text().splitlines()[1:]:
            rows.append(dict(zip(head, line.split("\t"))))
    return rows


def main():
    global RAW
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["moge3", "moge2"])
    ap.add_argument("--raw", default=str(RAW),
                    help="raw record directory (default ./raw)")
    ap.add_argument("--pass-warmup", type=int, default=2)
    ap.add_argument("--prof-warmup", type=int, default=2)
    ap.add_argument("--out", default=str(HERE / "report.txt"))
    ap.add_argument("--json", default=str(HERE / "report.json"))
    args = ap.parse_args()
    RAW = Path(args.raw)

    clocks = load_clocks()
    out = []
    w = out.append
    result = {"models": {}, "pass_warmup": args.pass_warmup,
              "prof_warmup": args.prof_warmup}

    for model in args.models:
        arms = {}
        for arm in ("cuda", "vulkan"):
            per_round = []
            for r in sorted(RAW.glob(f"{model}_{arm}_r*.txt")):
                m = re.match(rf"{model}_{arm}_r(\d+)\.txt$", r.name)
                if not m:
                    continue
                rnd = int(m.group(1))
                clk = [c for c in clocks
                       if c["model"] == model and c["arm"] == arm
                       and c["round"] == str(rnd) and c["valid"] == "1"]
                if not clk:
                    continue          # no clock-gated valid attempt
                calls = parse_record(r)
                sp = steady(calls, "pass", args.pass_warmup)
                sf = steady(calls, "prof", args.prof_warmup)
                if not sp or not sf:
                    continue
                fam_min = collections.defaultdict(lambda: float("inf"))
                fam_best = None
                best_total = float("inf")
                for c in sf:
                    agg = collections.defaultdict(float)
                    cnt = collections.Counter()
                    for rec in c["nodes"]:
                        f = family(rec)
                        agg[f] += rec["us"] / 1000.0
                        cnt[f] += 1
                    for f, v in agg.items():
                        fam_min[f] = min(fam_min[f], v)
                    if c["us"] / 1000.0 < best_total:
                        best_total = c["us"] / 1000.0
                        fam_best = (agg, cnt)
                per_round.append({
                    "round": rnd,
                    "prod_min_ms": min(c["us"] for c in sp) / 1000.0,
                    "prof_min_ms": best_total,
                    "fam_min": dict(fam_min),
                    "fam_best": fam_best,
                    "nodes": len(sf[0]["nodes"]),
                    "sig": sf[0]["sig"],
                    "clk": clk[-1],
                    "n_pass_steady": len(sp),
                    "n_prof_steady": len(sf),
                })
            arms[arm] = per_round

        if not arms["cuda"] or not arms["vulkan"]:
            w(f"!! {model}: missing a valid arm "
              f"(cuda rounds={len(arms['cuda'])}, vulkan rounds={len(arms['vulkan'])})")
            continue

        def agg_arm(per_round, key):
            if key == "fam_min":
                acc = collections.defaultdict(lambda: float("inf"))
                for pr in per_round:
                    for f, v in pr["fam_min"].items():
                        acc[f] = min(acc[f], v)
                return dict(acc)
            return min(pr[key] for pr in per_round)

        fam_c, fam_v = agg_arm(arms["cuda"], "fam_min"), agg_arm(arms["vulkan"], "fam_min")
        prod_c, prod_v = agg_arm(arms["cuda"], "prod_min_ms"), agg_arm(arms["vulkan"], "prod_min_ms")
        prof_c, prof_v = agg_arm(arms["cuda"], "prof_min_ms"), agg_arm(arms["vulkan"], "prof_min_ms")
        sum_c, sum_v = sum(fam_c.values()), sum(fam_v.values())

        # node counts / op histogram from the fastest profiled call of each arm
        best_c = min(arms["cuda"], key=lambda pr: pr["prof_min_ms"])["fam_best"]
        best_v = min(arms["vulkan"], key=lambda pr: pr["prof_min_ms"])["fam_best"]
        cnt_c, cnt_v = best_c[1], best_v[1]

        w(f"## {model} — per-node GPU attribution, CUDA vs Vulkan (f16, 518x518, S=1)")
        w("")
        w(f"rounds used (clock-gated): cuda {len(arms['cuda'])}, "
          f"vulkan {len(arms['vulkan'])}; "
          f"steady calls per round: pass {arms['cuda'][0]['n_pass_steady']} / "
          f"prof {arms['cuda'][0]['n_prof_steady']}")
        w(f"graph nodes: cuda {arms['cuda'][0]['nodes']}, "
          f"vulkan {arms['vulkan'][0]['nodes']}")
        for arm, prs in arms.items():
            clks = ", ".join(
                f"r{p['round']}: in-run clk median {p['clk']['clk_median']} "
                f"(min {p['clk']['clk_min']} / max {p['clk']['clk_max']}), "
                f"BUSY median {p['clk']['clk_median_busy']} MHz over "
                f"{p['clk']['n_busy']}/{p['clk']['n_samples']} samples, "
                f"util median {p['clk']['util_median']}% "
                f"max {p['clk']['util_max']}%"
                for p in prs)
            w(f"{arm} clock/util per round: {clks}")
        w("")
        w("### production reference (pass phase, whole-graph compute, min-of-N)")
        w(f"CUDA {prod_c:.2f} ms | Vulkan {prod_v:.2f} ms | "
          f"Vulkan/CUDA {prod_v / prod_c:.4f}x | gap {prod_v - prod_c:+.2f} ms")
        w("")
        w("### profiled (per-node) totals")
        w(f"CUDA min-total call {prof_c:.2f} ms (sum of per-family minima "
          f"{sum_c:.2f} ms) | Vulkan {prof_v:.2f} ms ({sum_v:.2f} ms) | "
          f"profiled gap {prof_v - prof_c:+.2f} ms "
          f"({prof_v / prof_c:.4f}x)")
        w("")
        w("### family table (per-family min-of-N; ms and share of that backend's "
          "profiled total)")
        w("")
        w("| family | nodes C/V | CUDA ms | CUDA % | Vulkan ms | Vulkan % | "
          "Δ ms (V−C) | % of profiled gap |")
        w("|---|---|---|---|---|---|---|---|")
        gap_prof = sum_v - sum_c
        rows = []
        fams = [f for f in FAMILY_ORDER if f in fam_c or f in fam_v]
        for f in fams:
            c = fam_c.get(f, 0.0)
            v = fam_v.get(f, 0.0)
            d = v - c
            rows.append((f, cnt_c.get(f, 0), cnt_v.get(f, 0), c, v, d))
            w(f"| {f} | {cnt_c.get(f, 0)}/{cnt_v.get(f, 0)} | {c:.3f} | "
              f"{100.0 * c / sum_c:.2f}% | {v:.3f} | {100.0 * v / sum_v:.2f}% | "
              f"{d:+.3f} | {100.0 * d / gap_prof if gap_prof else 0:.2f}% |")
        # conv rollup (the §20.3 grouping)
        rc = sum(fam_c.get(f, 0.0) for f in CONV_ROLLUP)
        rv = sum(fam_v.get(f, 0.0) for f in CONV_ROLLUP)
        w(f"| **conv family rollup** (im2col + conv-GEMM + conv ops) | "
          f"{sum(cnt_c.get(f, 0) for f in CONV_ROLLUP)}/"
          f"{sum(cnt_v.get(f, 0) for f in CONV_ROLLUP)} | {rc:.3f} | "
          f"{100.0 * rc / sum_c:.2f}% | {rv:.3f} | {100.0 * rv / sum_v:.2f}% | "
          f"{rv - rc:+.3f} | {100.0 * (rv - rc) / gap_prof if gap_prof else 0:.2f}% |")
        w(f"| **TOTAL (sum of per-family minima)** | "
          f"{sum(cnt_c.values())}/{sum(cnt_v.values())} | {sum_c:.3f} | 100% | "
          f"{sum_v:.3f} | 100% | {gap_prof:+.3f} | 100% |")
        w("")
        w("### residual (stated, not folded into any family)")
        prod_gap = prod_v - prod_c
        w(f"production gap {prod_gap:+.2f} ms vs profiled gap {gap_prof:+.2f} ms "
          f"-> UNATTRIBUTED {prod_gap - gap_prof:+.2f} ms "
          f"({100.0 * (prod_gap - gap_prof) / prod_gap if prod_gap else 0:.1f}% "
          f"of the production gap)")
        w("the residual is what per-node splitting itself changes: whole-graph "
          "CUDA-graph replay and Vulkan command-buffer batching both disappear, "
          "and every node pays one synchronize. It is a property of the METHOD, "
          "not of a family.")
        w("")
        w("### the PRODUCTION gap by family: TWO MODELS, neither a measurement")
        w("The profiled table above is the measurement. It cannot be read as the")
        w("composition of the production gap, because the method inflates the two")
        w("backends by DIFFERENT factors (measured below) — so the profiled gap is")
        w("several times the production gap. Two candidate corrections are printed")
        w("for completeness; both reproduce the production total BY CONSTRUCTION")
        w("(one free parameter per backend), so only their family DISTRIBUTION is a")
        w("model, and neither is verified.")
        w("")
        infl_c = sum_c / prod_c
        infl_v = sum_v / prod_v
        w(f"measured method inflation: CUDA {infl_c:.4f}x, Vulkan {infl_v:.4f}x "
          f"(profiled total / production total of the SAME process)")
        # model A: uniform scaling inside a backend
        # model B: the method's overhead is a FIXED COST PER SUBMITTED NODE
        sub_c = sum(cnt_c.get(f, 0) for f in fams if f != "no-op views (not submitted)")
        sub_v = sum(cnt_v.get(f, 0) for f in fams if f != "no-op views (not submitted)")
        cc = (sum_c - prod_c) / sub_c * 1000.0 if sub_c else 0.0
        cv = (sum_v - prod_v) / sub_v * 1000.0 if sub_v else 0.0
        w(f"model B parameter: per-submitted-node method overhead CUDA "
          f"{cc:.2f} us, Vulkan {cv:.2f} us ({sub_c}/{sub_v} submitted nodes)")
        w("")
        w("| family | nodes C/V | model A (uniform) Δ ms | model B (per-node) Δ ms |")
        w("|---|---|---|---|")
        ga = gb = 0.0
        for f in fams:
            n_c, n_v = cnt_c.get(f, 0), cnt_v.get(f, 0)
            a_c, a_v = fam_c.get(f, 0.0) / infl_c, fam_v.get(f, 0.0) / infl_v
            if f == "no-op views (not submitted)":
                # never submitted, so model B charges it nothing
                b_c = b_v = 0.0
            else:
                b_c = fam_c.get(f, 0.0) - cc / 1000.0 * n_c
                b_v = fam_v.get(f, 0.0) - cv / 1000.0 * n_v
            ga += a_v - a_c
            gb += b_v - b_c
            w(f"| {f} | {n_c}/{n_v} | {a_v - a_c:+.3f} | {b_v - b_c:+.3f} |")
        w(f"| **TOTAL** | {sum(cnt_c.values())}/{sum(cnt_v.values())} | {ga:+.3f} | "
          f"{gb:+.3f} |")
        w("")
        w(f"both models sum to the measured production gap {prod_gap:+.2f} ms by "
          f"construction (model A {ga:+.2f}, model B {gb:+.2f}).")
        w("")
        w("**VERDICT ON THE PRODUCTION COMPOSITION: NOT ATTRIBUTED.** The two")
        w("models disagree about which family carries the gap (e.g. model A makes")
        w("im2col NEGATIVE, model B does not), because the method's overhead is")
        w("neither uniform across families nor a pure per-node constant. What IS")
        w("measured: the per-family table above, the two inflation factors, and the")
        w("production totals. Closing the production composition needs GPU-side")
        w("timestamps inside the backends (CUDA events / Vulkan query pool), i.e. a")
        w("ggml patch — which this round was explicitly told not to add.")
        w("")
        w("### the fastest profiled call per backend (single-call breakdown, "
          "sum == that call's total)")
        w("")
        w("| family | CUDA ms | Vulkan ms | Δ ms |")
        w("|---|---|---|---|")
        for f in fams:
            c = best_c[0].get(f, 0.0)
            v = best_v[0].get(f, 0.0)
            w(f"| {f} | {c:.3f} | {v:.3f} | {v - c:+.3f} |")
        w(f"| **TOTAL** | {sum(best_c[0].values()):.3f} | "
          f"{sum(best_v[0].values()):.3f} | "
          f"{sum(best_v[0].values()) - sum(best_c[0].values()):+.3f} |")
        w("")

        result["models"][model] = {
            "prod_ms": {"cuda": prod_c, "vulkan": prod_v},
            "prof_min_call_ms": {"cuda": prof_c, "vulkan": prof_v},
            "fam_min_ms": {"cuda": fam_c, "vulkan": fam_v},
            "nodes": {"cuda": arms["cuda"][0]["nodes"],
                      "vulkan": arms["vulkan"][0]["nodes"]},
            "rounds": {"cuda": [p["round"] for p in arms["cuda"]],
                       "vulkan": [p["round"] for p in arms["vulkan"]]},
            "clocks": {arm: [p["clk"] for p in prs] for arm, prs in arms.items()},
            "production_gap_ms": prod_gap,
            "profiled_gap_ms": gap_prof,
            "residual_ms": prod_gap - gap_prof,
        }

    text = "\n".join(out) + "\n"
    Path(args.out).write_text(text)
    Path(args.json).write_text(json.dumps(result, indent=2) + "\n")
    print(text, end="")


if __name__ == "__main__":
    main()
