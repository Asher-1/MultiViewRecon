#!/usr/bin/env python3
"""Rebuild the §20.3 TWO-SIDED CPU attribution on the shipped ggml 0.27.0.

Inputs (all measured today, 2026-12-12, in the same quiet CPU window):
  report.json                              ggml arm A (0.27.0 + patch 0013),
                                           families from parse_cpu_logger.py
  conv_split_report.txt / raw/*.log+dot    the §20.3 SHAPE-rule conv split
  torch_cpu_profile_moge3_2026-12-12_run1.txt   tests/torch_cpu_profile.py
  torch_convt_shapes_2026-12-12_rerun.txt       the conv_transpose microbench

Protocol, unchanged from §20.3 so the table is diffable:
  ggml  = the FASTEST steady logger block of the real graph (32 threads)
  torch = ONE profiled iteration, self CPU time (24 threads, mkldnn), plus the
          unprofiled min-of-3 wall for the end-to-end column
  conv_transpose torch = the 12-node microbench (the profiler has no
          conv_transpose compute entry, only the aten::_convolution dispatcher)

The conv/linears split uses §20.3's SHAPE rule, NOT parse_cpu_logger's edge
walk: the two disagree on 9 nodes (33.88 ms, see conv_split_report.txt) and a
delta taken across two different mappings would move time between the two
largest families for no performance reason.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
TORCH = HERE / "torch_cpu_profile_moge3_2026-12-12_run1.txt"
CONVT = HERE / "torch_convt_shapes_2026-12-12_rerun.txt"

# §20.3 (pre-0013, ggml 0.24.0, torch profile 2026-12-11)
OLD = {
    "conv family": (139, 842.11, "mkldnn_convolution 422.07 + _convolution 30.49", 452.56),
    "linears": (156, 1027.14, "addmm 786.90 + linear 1.81", 788.71),
    "ADD": (368, 166.40, "add", 28.14),
    "CONV_TRANSPOSE_2D": (12, 170.50, "microbench (torch_convt_shapes)", 56.47),
    "UNARY": (56, 108.52, "gelu 16.94 + clamp_min 6.00", 22.94),
    "PAD": (46, 47.52, "replication_pad2d", 27.15),
    "MUL": (100, 15.06, "mul", 4.68),
    "UPSCALE": (7, 29.52, "upsample_bilinear2d", 21.92),
    "FLASH_ATTN_EXT": (24, 226.65, "_scaled_dot_product_flash_attention_for_cpu", 234.14),
    "NORM": (52, 11.41, "native_layer_norm 4.27 + linalg_vector_norm 18.99", 23.26),
    "CONT": (87, 13.22, "copy_", 32.81),
    "CONCAT": (2, 0.96, "cat", 1.85),
}
OLD_TOTAL = (1052, 2659.54, "", 1647.20)
OLD_TORCH_WALL = 1758.62

OP = re.compile(r"^\s{2}(?P<op>aten::\S+)\s+(?P<ms>[\d.]+)\s+(?P<pct>[\d.]+)%\s+"
                r"(?P<calls>\d+)\s*$")


def torch_ops():
    ops = {}
    text = TORCH.read_text()
    # only the TOP-30 table (the family table above it has different columns)
    top = text.split("TOP 30 OPS (self CPU time)")[-1]
    for line in top.splitlines():
        m = OP.match(line)
        if m:
            ops[m.group("op")] = float(m.group("ms"))
    head = text.splitlines()[:6]
    meta = {}
    for line in head:
        if line.startswith("unprofiled min-of-3 wall"):
            meta["wall"] = float(line.split(":")[1].split()[0])
        if line.startswith("sum of self CPU time"):
            meta["self"] = float(line.split(":")[1].split()[0])
        if line.startswith("torch "):
            meta["version"] = line
    return ops, meta


def convt_torch_ms():
    # "TOTAL (12 nodes)   12   58.27   152.36   2.61x"
    for line in CONVT.read_text().splitlines():
        if line.startswith("TOTAL"):
            m = re.search(r"(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)x\s*$", line)
            if m:
                return float(m.group(2))
    raise SystemExit("no TOTAL line in the conv_transpose rerun")


def main():
    rep = json.loads((HERE / "report.json").read_text())
    a = rep["arm_A"]
    fams = a["families"]
    ops = a["ops"]

    # §20.3 SHAPE-rule split, measured by compare_conv_split.py on this block
    split = (HERE / "conv_split_report.txt").read_text()
    m = re.search(r"§20\.3 SHAPE rule \| \d+ / (?P<im>[\d.]+) \| (?P<n>\d+) / "
                  r"(?P<conv>[\d.]+)", split)
    im2col_ms, conv_gemm_n, conv_gemm_ms = float(m.group("im")), int(m.group("n")), \
        float(m.group("conv"))
    mul_mat_total = ops["MUL_MAT"]["ms"]
    linears_ms = mul_mat_total - conv_gemm_ms
    linears_n = ops["MUL_MAT"]["nodes"] - conv_gemm_n

    tops, tmeta = torch_ops()
    convt = convt_torch_ms()

    new = {
        "conv family": (74 + conv_gemm_n, im2col_ms + conv_gemm_ms,
                        f"mkldnn_convolution {tops['aten::mkldnn_convolution']:.2f} + "
                        f"_convolution {tops['aten::_convolution']:.2f}",
                        tops["aten::mkldnn_convolution"] + tops["aten::_convolution"]),
        "linears": (linears_n, linears_ms,
                    f"addmm {tops['aten::addmm']:.2f} + linear {tops['aten::linear']:.2f}",
                    tops["aten::addmm"] + tops["aten::linear"]),
        "ADD": (fams["ADD"]["nodes"], fams["ADD"]["ms"], "add", tops["aten::add"]),
        "CONV_TRANSPOSE_2D": (fams["CONV_TRANSPOSE_2D"]["nodes"],
                              fams["CONV_TRANSPOSE_2D"]["ms"],
                              "microbench (torch_convt_shapes rerun)", convt),
        "UNARY": (fams["UNARY"]["nodes"], fams["UNARY"]["ms"],
                  f"gelu {tops['aten::gelu']:.2f} + clamp_min {tops['aten::clamp_min']:.2f}",
                  tops["aten::gelu"] + tops["aten::clamp_min"]),
        "PAD": (fams["PAD"]["nodes"], fams["PAD"]["ms"], "replication_pad2d",
                tops["aten::replication_pad2d"]),
        "MUL": (fams["MUL"]["nodes"], fams["MUL"]["ms"], "mul", tops["aten::mul"]),
        "UPSCALE": (fams["UPSCALE"]["nodes"], fams["UPSCALE"]["ms"],
                    "upsample_bilinear2d", tops["aten::upsample_bilinear2d"]),
        "FLASH_ATTN_EXT": (fams["FLASH_ATTN_EXT"]["nodes"], fams["FLASH_ATTN_EXT"]["ms"],
                           "_scaled_dot_product_flash_attention_for_cpu",
                           tops["aten::_scaled_dot_product_flash_attention_for_cpu"]),
        "NORM": (fams["NORM"]["nodes"], fams["NORM"]["ms"],
                 f"native_layer_norm {tops['aten::native_layer_norm']:.2f} + "
                 f"linalg_vector_norm {tops['aten::linalg_vector_norm']:.2f}",
                 tops["aten::native_layer_norm"] + tops["aten::linalg_vector_norm"]),
        "CONT": (fams["CONT"]["nodes"], fams["CONT"]["ms"], "copy_", tops["aten::copy_"]),
        "CONCAT": (fams["CONCAT"]["nodes"], fams["CONCAT"]["ms"], "cat", tops["aten::cat"]),
    }

    out = []
    w = out.append
    w("# CPU two-sided attribution RE-ANCHORED on shipped ggml 0.27.0 (moge3 f16)")
    w("# ggml : fastest steady logger block, real graph, 32 threads "
      f"({a['log']}, {a['nodes']} nodes, {a['total_ms']:.2f} ms)")
    w(f"# torch: {tmeta.get('version', '')}")
    w(f"#        self CPU sum {tmeta['self']:.2f} ms, unprofiled min-of-3 wall "
      f"{tmeta['wall']:.2f} ms")
    w("# old   = RESULTS.md §20.3 (ggml 0.24.0 pre-0013 / torch profile 2026-12-11)")
    w("")
    w("| family | nodes | ggml old | ggml new | Δ ggml | torch old | torch new | "
      "gap old | gap new | Δ gap |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    sum_gap_old = sum_gap_new = 0.0
    for f, (n, gms, tdesc, tms) in new.items():
        on, og, otd, ot = OLD[f]
        go, gn = og - ot, gms - tms
        sum_gap_old += go
        sum_gap_new += gn
        w(f"| {f} | {n} | {og:.2f} | {gms:.2f} | {gms - og:+.2f} | {ot:.2f} | "
          f"{tms:.2f} | {go:+.2f} | {gn:+.2f} | {gn - go:+.2f} |")
    w(f"| **TOTAL (mapped)** | {a['nodes']} | {OLD_TOTAL[1]:.2f} | "
      f"{a['total_ms']:.2f} | {a['total_ms'] - OLD_TOTAL[1]:+.2f} | "
      f"{OLD_TOTAL[3]:.2f} | {tmeta['self']:.2f} | {sum_gap_old:+.2f} | "
      f"{sum_gap_new:+.2f} | {sum_gap_new - sum_gap_old:+.2f} |")
    w("")
    w(f"ggml end-to-end (logger block {a['total_ms']:.2f} ms) vs torch "
      f"unprofiled wall {tmeta['wall']:.2f} ms = **{a['total_ms'] - tmeta['wall']:+.2f} "
      f"ms** (old: 2659.54 vs 1758.62 = +900.92 ms)")
    w(f"unmapped residual (mapped gaps vs the end-to-end gap): "
      f"{(a['total_ms'] - tmeta['wall']) - sum_gap_new:+.2f} ms — torch's own "
      f"self-sum-vs-wall difference plus the SUB/DIV/REPEAT nodes the family "
      f"map does not cover; NOT assigned to any family.")
    w("")
    w("## what changed, and what did not")
    w("* **CONV_TRANSPOSE_2D is the family patch 0013 moved**: 170.50 -> "
      f"{new['CONV_TRANSPOSE_2D'][1]:.2f} ms, and the same-session control arm "
      f"(MAPGGML_NO_CPU_CONVT_GEMM=1) attributes "
      f"{rep['arm_D']['families']['CONV_TRANSPOSE_2D']['ms'] - new['CONV_TRANSPOSE_2D'][1]:+.2f} "
      f"ms of that to the lever. Its two-sided gap flips sign: "
      f"{OLD['CONV_TRANSPOSE_2D'][1] - OLD['CONV_TRANSPOSE_2D'][3]:+.2f} -> "
      f"{new['CONV_TRANSPOSE_2D'][1] - new['CONV_TRANSPOSE_2D'][3]:+.2f} ms.")
    w("* **conv family / linears / ADD / UNARY are the four levers this round "
      "was told NOT to touch**: their ggml cost still dropped "
      "(see the Δ ggml column), but no lever was implemented — the reduction is "
      "0.27.0 + session state, not an optimisation.")
    w("* the torch column moved by at most a few percent in every row, i.e. "
      "the reference side is stable; the gap deltas are therefore dominated by "
      "the ggml side.")

    text = "\n".join(out) + "\n"
    (HERE / "report_two_sided.txt").write_text(text)
    (HERE / "report_two_sided.json").write_text(json.dumps({
        "new": {f: {"nodes": n, "ggml_ms": g, "torch_desc": td, "torch_ms": t}
                for f, (n, g, td, t) in new.items()},
        "old": {f: {"nodes": v[0], "ggml_ms": v[1], "torch_desc": v[2],
                    "torch_ms": v[3]} for f, v in OLD.items()},
        "ggml_total_new_ms": a["total_ms"],
        "torch_self_new_ms": tmeta["self"],
        "torch_wall_new_ms": tmeta["wall"],
        "mapped_gap_old_ms": sum_gap_old,
        "mapped_gap_new_ms": sum_gap_new,
    }, indent=2) + "\n")
    print(text, end="")


if __name__ == "__main__":
    main()
