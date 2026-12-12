#!/usr/bin/env python3
"""Chart the moge3 CPU speed attribution: which torch arm, and where cpp spends.

Reads
  benchmarks/results/moge3/work/ab_cpu_cpp_vs_torch.json
  benchmarks/results/moge3/work/ab_cuda_cpp_vs_torch.json
  benchmarks/results/moge3/work/probe_sdpa_backend.json
  benchmarks/results/moge3/work/perf_cpu_moge3.json
and writes
  benchmarks/charts/moge3/speed_attribution.png

Why this chart exists
---------------------
RESULTS.md 14.4 reported the moge3 CPU cell as 0.89x -- the only cell in the
fleet where cpp loses -- and it was never attributed. Three separate things had
to be separated before any of it could be explained, and each panel is one of
them:

  (a) WHICH torch arm. `bench_torch_moge3.py` built from the mapanything
      VENDORED copy while the official baseline and `bench_torch_moge2.py`
      build from `third_party/moge-src`. Same-session interleaved, the vendored
      copy is 1.38x slower on CPU and 0.99x on CUDA. So the module copy, not the
      model, produced most of the CPU gap -- and the cell is 0.62x, not 0.89x.

  (b) WHY the copies differ. The vendored copy installs pi3's `FlashAttention`,
      which wraps SDPA in `sdpa_kernel([MATH, EFFICIENT_ATTENTION])`.
      EFFICIENT_ATTENTION is CUDA-only, so on CPU that forces MATH and
      materialises the B*H*N*N score matrix; official moge-src calls SDPA
      unrestricted and gets torch's fused CPU flash kernel. The 2x2 probe is
      what makes this a mechanism rather than a story: forcing MATH on the
      OFFICIAL model reproduces the vendored gap, and lifting the restriction on
      the VENDORED model brings it to 1.001x of official.

  (c) WHERE cpp actually spends its CPU time. `perf` says tinyBLAS GEMM is
      ~half and im2col ~15%, while attention is only ~5.5%. The gap is GEMM
      throughput (hand-rolled tinyBLAS vs MKL/oneDNN), not attention and not a
      missing ISA: this CPU has no AVX512, and GGML_NATIVE is already on.

Usage:
  python3 scripts/plot_moge3_speed_attrib.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
WORK = REPO / "benchmarks" / "results" / "moge3" / "work"

C_CPP = "#1f77b4"
C_OFF = "#2ca02c"
C_VEN = "#d62728"
C_HI = "#ff7f0e"


def load(p):
    return json.loads(Path(p).read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "benchmarks" / "charts" /
                                         "moge3" / "speed_attribution.png"))
    a = ap.parse_args()

    cpu = load(WORK / "ab_cpu_cpp_vs_torch.json")
    cuda = load(WORK / "ab_cuda_cpp_vs_torch.json")
    sdpa = load(WORK / "probe_sdpa_backend.json")
    perf = load(WORK / "perf_cpu_moge3.json")

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4))

    # (a) which torch arm ---------------------------------------------------
    ax = axes[0]
    arms = ["cpp_f16", "torch_official", "torch_vendored"]
    labels = ["cpp f16", "torch\nofficial", "torch\nvendored"]
    width = 0.36
    for i, (d, col, tag) in enumerate([(cpu, C_CPP, "CPU"),
                                       (cuda, C_HI, "CUDA")]):
        vals = [d["arms"][k]["p50"] for k in arms]
        xs = [j + (i - 0.5) * width for j in range(len(arms))]
        ax.bar(xs, vals, width=width, color=col, alpha=0.88,
               edgecolor="white", label=tag)
        for x, v in zip(xs, vals):
            ax.text(x, v, f"{v:.0f}" if v > 200 else f"{v:.1f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("p50 ms  (log scale)")
    ax.set_yscale("log")
    ax.set_title("(a) the module copy decides the CPU cell\n"
                 f"CPU vendored/official = {cpu['vendored_over_official']:.4f}x   "
                 f"CUDA = {cuda['vendored_over_official']:.4f}x",
                 fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25, axis="y")

    # (b) 2x2 SDPA backend --------------------------------------------------
    ax = axes[1]
    order = ["official_unrestricted", "official_math_forced",
             "vendored_math_efficient", "vendored_unrestricted"]
    nice = ["official\nunrestricted", "official\nMATH forced",
            "vendored\n[MATH, EFF]", "vendored\nunrestricted"]
    vals = [sdpa["arms"][k]["p50"] for k in order]
    cols = [C_OFF, C_OFF, C_VEN, C_VEN]
    bars = ax.bar(range(4), vals, color=cols, alpha=0.88, edgecolor="white")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}",
                ha="center", va="bottom", fontsize=8.5)
    base = sdpa["arms"]["official_unrestricted"]["p50"]
    for i, v in enumerate(vals):
        ax.text(i, v * 0.5, f"{v / base:.4f}x", ha="center", va="center",
                fontsize=9, color="white", fontweight="bold")
    ax.set_xticks(range(4))
    ax.set_xticklabels(nice, fontsize=8.5)
    ax.set_ylabel("encoder-only p50 ms")
    ax.set_ylim(0, max(vals) * 1.16)
    ax.set_title("(b) one line: sdpa_kernel([MATH, EFFICIENT])\n"
                 "forcing MATH on official == the vendored gap; "
                 "unrestricted vendored == 1.001x",
                 fontsize=10)
    ax.grid(alpha=0.25, axis="y")

    # (c) perf attribution --------------------------------------------------
    ax = axes[2]
    syms = sorted(perf["symbols"], key=lambda s: s["share_pct"])
    ys = range(len(syms))
    vals = [s["share_pct"] for s in syms]
    cols = [C_HI if s["label"].startswith("tinyBLAS") else
            C_CPP if "im2col" in s["label"] else "#8c8c8c" for s in syms]
    ax.barh(list(ys), vals, color=cols, alpha=0.9, edgecolor="white")
    ax.set_yticks(list(ys))
    ax.set_yticklabels([s["label"] for s in syms], fontsize=7.6)
    for y, v in zip(ys, vals):
        ax.text(v + 0.4, y, f"{v:.1f}%", va="center", fontsize=7.6)
    ax.set_xlabel("self-time share  (%)")
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_title("(c) cpp CPU is a GEMM problem, not an attention one\n"
                 "no AVX512 on this CPU; GGML_NATIVE already on",
                 fontsize=10)
    ax.grid(alpha=0.25, axis="x")

    fig.suptitle(
        "MoGe-3 CPU speed: the 0.89x was measured against a torch arm whose "
        "encoder ran 1.57x slower than the official one -- the real cell is "
        f"{cpu['speedup_torch_official']:.2f}x",
        fontsize=11.5, y=1.03)
    fig.tight_layout()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
