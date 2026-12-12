#!/usr/bin/env python3
"""Chart the moge3 cpp-vs-torch `fov_x` delta: bias, not chaos.

Reads `benchmarks/results/moge3/fovdiag/fov_per_image_moge3.json` (written by
`scripts/diag_moge3_fov.py`) and produces
`benchmarks/charts/moge3/fov_x_delta_distribution.png`.

Why this chart exists
---------------------
RESULTS.md 14.1 calls the f16 `fov_x` rows over 1e-2 "the same chaotic-metric
family moge2 shows", while admitting no per-sample diagnostic was ever run. The
aggregate cannot settle it, because `metrics.py` defines

    deviation = rad2deg(pred_fov_x - gt_fov_x).item()        # MEAN, signed
    mae       = rad2deg(pred_fov_x - gt_fov_x).abs().mean()  # MEAN, absolute

so a cpp-vs-torch `deviation` delta is mean_i(delta_i) -- a zero-mean chaotic
spread and a systematic bias produce the SAME aggregate. Only the per-image
distribution separates them, which is what the three panels show:

  (a) the delta histogram: 93.4% one-signed, mean -0.0666 deg, t = -24.4
  (b) delta vs the model's OWN error: flat across quartiles, so the offset does
      not grow with how wrong the model already was -- not chaos
  (c) delta vs fov_x: a near-constant RELATIVE offset (~-1268 ppm), the
      signature of a precision tier rather than a protocol defect

Usage:
  python3 scripts/plot_moge3_fov.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-image", default=str(
        REPO / "benchmarks" / "results" / "moge3" / "fovdiag" /
        "fov_per_image_moge3.json"))
    ap.add_argument("--summary", default=str(
        REPO / "benchmarks" / "results" / "moge3" / "fovdiag" /
        "fov_summary_moge3.json"))
    ap.add_argument("--out", default=str(
        REPO / "benchmarks" / "charts" / "moge3" /
        "fov_x_delta_distribution.png"))
    a = ap.parse_args()

    rows = json.loads(Path(a.per_image).read_text())
    summ = json.loads(Path(a.summary).read_text())
    d = np.array([r["delta"] for r in rows], dtype=float)
    te = np.array([r["torch_err"] for r in rows], dtype=float)
    tf = np.array([r["torch_fov_x"] for r in rows], dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # (a) histogram -------------------------------------------------------
    ax = axes[0]
    ax.hist(d, bins=30, color="#1f77b4", edgecolor="white", alpha=0.9)
    ax.axvline(0.0, color="k", lw=1.6, ls="--", label="zero (chaos predicts "
                                                        "the mean lands here)")
    ax.axvline(d.mean(), color="#d62728", lw=2.0,
               label=f"measured mean {d.mean():+.4f} deg")
    ax.set_xlabel("per-image fov_x delta  (cpp - torch)  [deg]")
    ax.set_ylabel("images")
    ax.set_title(f"(a) systematic, not chaotic\n"
                 f"{summ['frac_same_sign_as_mean'] * 100:.1f}% one-signed, "
                 f"t = {summ['delta_t_stat']:.1f}, n = {len(d)}",
                 fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)

    # (b) delta vs the model's own error ---------------------------------
    ax = axes[1]
    ax.scatter(te, d, s=9, alpha=0.55, color="#1f77b4", edgecolors="none")
    ax.axhline(d.mean(), color="#d62728", lw=1.6,
               label=f"mean {d.mean():+.4f}")
    qs = np.quantile(te, [0, 0.25, 0.5, 0.75, 1.0])
    qm = [d[(te >= qs[i]) & (te <= qs[i + 1])].mean() for i in range(4)]
    for i in range(4):
        xm = 0.5 * (qs[i] + qs[i + 1])
        ax.plot([qs[i], qs[i + 1]], [qm[i]] * 2, color="#ff7f0e", lw=2.4,
                solid_capstyle="butt")
    ax.plot([], [], color="#ff7f0e", lw=2.4, label="quartile means")
    ax.set_xlabel("torch's OWN fov_x error  (torch - gt)  [deg]")
    ax.set_ylabel("cpp - torch  [deg]")
    ax.set_title("(b) flat across the model's error\n"
                 "a chaotic metric would fan out with the error",
                 fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)

    # (c) delta vs fov_x --------------------------------------------------
    ax = axes[2]
    ax.scatter(tf, d, s=9, alpha=0.55, color="#1f77b4", edgecolors="none")
    k = np.polyfit(tf, d, 1)
    xs = np.linspace(tf.min(), tf.max(), 50)
    ax.plot(xs, np.polyval(k, xs), color="#d62728", lw=1.8,
            label=f"fit: {k[0]:+.2e} deg/deg")
    ppm = d.mean() / tf.mean() * 1e6
    ax.set_xlabel("torch fov_x  [deg]")
    ax.set_ylabel("cpp - torch  [deg]")
    ax.set_title(f"(c) near-constant RELATIVE offset\n"
                 f"mean delta / mean fov_x = {ppm:+.0f} ppm",
                 fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)

    fig.suptitle(
        "MoGe-3 fov_x: the cpp-vs-torch delta is a one-signed bias, "
        "not the \"chaotic metric\" RESULTS.md 14.1 assumed",
        fontsize=11.5, y=1.02)
    fig.tight_layout()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
