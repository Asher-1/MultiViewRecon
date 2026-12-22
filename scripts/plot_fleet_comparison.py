"""Cross-model comparison charts — accuracy (TDX-style ETH3D multi-view:
2/4/8/16 views, 50 sets) vs speed (steady-state P50 latency at S=2 square
inputs) vs GGUF size, for the seven-model fleet.

  python3 scripts/plot_fleet_comparison.py            # charts/fleet/*
  python3 scripts/plot_fleet_comparison.py --no-plot  # tables only

Inputs (all produced by this repo's own scripts, nothing hand-typed):
  results/fleet/multiview/*.json                 TDX-style ETH3D multi-view
      accuracy per model x shipped tier from scripts/bench_multiview_fleet.py
      (official MapAnything ETH3DWAI random-walk sampler, seed 777,
      covisibility 0.025, views 2/4/8/16, 1 set per (scene,count) pair = 50
      sets, equal weight per view count; C++ CLI f16 + shipped K tier).
      For mapanything/pi3x the DEFAULT arm is the `*_all_priors.json` file
      (all available official ETH3D geometric GT priors fed natively through
      the C++ multimodal graph); their plain `*.json` files are the explicit
      images-only ablation. The other five models are images-only (no prior
      input path).
  results/fleet/multiview_torch_{mapanything,pi3x}.json: official PyTorch
      images-only control on the same 50 sets;
      results/fleet/multiview_torch_{mapanything,pi3x}_all.json: official
      PyTorch all-priors counterpart of the C++ default arm (same 50 sets,
      oracle prior). The legacy *_intrinsics.json files are superseded
      calibration-only evidence kept for history.
  results/fleet/fleet_ref_7models.json           verbatim snapshot of the
      reference 7-model summary produced in the archived parent repo
      (map-anything-ggml @ 4004b3f, 2026-11-27/28 session): steady-state
      P50 latency (S=2), torch fp32 CUDA baselines, GGUF sizes, and the
      legacy 130-set 2-view official-protocol accuracy (parity evidence,
      not the multi-view ranking)
  models/gguf/<stem>-<q>.gguf                    file sizes (current files)

Outputs: benchmarks/charts/fleet/{accuracy_vs_latency,speedup_vs_torch,
size_vs_accuracy,multiview_views_vs_metrics}.png + fleet_summary.{md,json}
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CPP = Path(__file__).resolve().parent.parent
RES = CPP / "benchmarks/results"
FLEET_RES = RES / "fleet"
MV_DIR = FLEET_RES / "multiview"
REF_JSON = FLEET_RES / "fleet_ref_7models.json"
GGUF = CPP / "models/gguf"
QUANT_ORDER = ["f32", "f16", "q8_0", "q6_K", "q5_K"]
QCOLOR = {"f32": "#8c564b", "f16": "#ff7f0e", "q8_0": "#2ca02c",
          "q6_K": "#9467bd", "q5_K": "#d62728"}
MCOLOR = {"vggt-omega": "#1f77b4", "pi3x": "#ff7f0e",
          "mapanything": "#2ca02c", "pi3": "#d62728",
          "vggt-1b": "#9467bd", "dust3r": "#8c564b", "pi4": "#17becf"}
# results-dir | gguf/latency stem | primary (130-set 2-view) md | per-quant mds
# (SHIPPED tiers only; retired tiers are listed in RETIRED and stay out of
# every chart/table even though their measured mds/latency rows still exist)
# (the primary cpp column is the f16 GGUF for every model)
FLEET = [
    ("vggt-omega", "vggt-omega-1b-512", "bench_official_eth3d_130set.md",
     {"q8_0": "bench_official_eth3d_q8_0.md",
      "q6_K": "bench_official_eth3d_q6_K.md"}),
    ("pi4", "pi4", "bench_official_eth3d_pi4.md",
     {"q8_0": "bench_official_eth3d_pi4_q8_0.md"}),
    ("pi3x", "pi3x", "bench_official_eth3d_pi3x.md",
     {"q8_0": "bench_official_eth3d_pi3x_q8_0.md",
      "q6_K": "bench_official_eth3d_pi3x_q6_K.md"}),
    ("mapanything", "mapanything", "bench_official_eth3d_mapanything.md",
     {"q8_0": "bench_official_eth3d_mapanything_q8_0.md",
      "q5_K": "bench_official_eth3d_mapanything_q5_K.md"}),
    ("pi3", "pi3", "bench_official_eth3d_pi3.md",
     {"q8_0": "bench_official_eth3d_pi3_q8_0.md",
      "q5_K": "bench_official_eth3d_pi3_q5_K.md"}),
    ("vggt-1b", "vggt-1b", "bench_official_eth3d_vggt.md",
     {"q8_0": "bench_official_eth3d_vggt_q8_0.md"}),
    ("dust3r", "dust3r", "bench_official_eth3d_dust3r.md",
     {"q8_0": "bench_official_eth3d_dust3r_q8_0.md",
      "q6_K": "bench_official_eth3d_dust3r_q6_K.md"}),
]
# model -> {tier: landed multiview JSON}; dust3r is pair-wise (S=2 only)
# and has NO multi-view accuracy point.
MV_FILES = {
    "vggt-omega": {"f16": "vggt_omega_f16.json",
                   "q6_K": "vggt_omega_q6_K.json"},
    "pi4": {"f16": "pi4_f16.json", "q8_0": "pi4_q8_0.json"},
    "pi3x": {"f16": "pi3x_f16.json", "q6_K": "pi3x_q6_K.json"},
    "mapanything": {"f16": "mapanything_f16.json",
                    "q5_K": "mapanything_q5_K.json"},
    "pi3": {"f16": "pi3_f16.json", "q5_K": "pi3_q5_K.json"},
    "vggt-1b": {"f16": "vggt_1b_f16.json", "q8_0": "vggt_1b_q8_0.json"},
}
MV_VIEWS = (2, 4, 8, 16)
# Prior-capable models (mapanything / pi3x) default to ALL available official
# ETH3D geometric priors in the 2026-12-21 protocol: mapanything = rays +
# depth_along_ray + camera pose quats/trans + metric scale; pi3x = pixel
# intrinsics + z-depth + camera poses. Implemented natively in C++ (prior
# branches in the GGUF graph) and parity-checked against the official PyTorch
# wrapper. The other five fleet models have no prior input path and remain
# images-only.
MV_PRIOR_FILES = {
    "mapanything": {"f16": "mapanything_f16_all_priors.json",
                    "q5_K": "mapanything_q5_K_all_priors.json"},
    "pi3x": {"f16": "pi3x_f16_all_priors.json",
             "q6_K": "pi3x_q6_K_all_priors.json"},
}
TORCH_IO_FILES = {
    "mapanything": "multiview_torch_mapanything.json",
    "pi3x": "multiview_torch_pi3x.json",
}
TORCH_PRIOR_ALL_FILES = {
    "mapanything": "multiview_torch_mapanything_all.json",
    "pi3x": "multiview_torch_pi3x_all.json",
}
PRIOR_LABELS = {
    "mapanything": "rays + depth_along_ray + camera poses + metric scale",
    "pi3x": "intrinsics + z-depth + camera poses",
}
METRICS = ["pointmaps_abs_rel", "z_depth_abs_rel", "pose_ate_rmse",
           "pose_auc_5", "rot_err_deg", "metric_scale_abs_rel"]
# the sub-f16 tier each model ships (one handled tier, FLEET_QUANT_CONFIRMATION.md)
KTIER = {"vggt-omega": "q6_K", "pi4": "q8_0", "pi3x": "q6_K",
         "mapanything": "q5_K", "pi3": "q5_K", "vggt-1b": "q8_0",
         "dust3r": "q6_K"}
# retired tiers (GGUF removed local + HF; measured tables/latency rows kept
# under results/<m>/ as retirement evidence, never plotted): the two
# models whose K tier stops at q8_0 (pi4, vggt-1b) carry it in the KTIER
# column instead
RETIRED = {
    # f32: every model (incl. pi4) — numeric tier retired 2026-11-28, f16 is
    # the accuracy tier (its weights are staged as F32 at load)
    "pi4": {"q6_K": "gate 0/3 (kart frames, scale rel 0.065-0.085, local_points med "
                          "0.069-0.083 vs thr 0.047, tracks_2d mean 25 vs 3.6), never "
                          "smaller than q8_0 (0.89 GB)",
            "q5_K": "measured 2026-11-28, never shipped: gate 0/3 (local_points med "
                     "0.126-0.153 vs thr 0.047, tracking 5/5 FAIL), worst tier on all "
                     "six headline metrics (130 sets); 0.85 GB = 95% of q8_0",
            "f32": "dev probe only (torch-autocast-off reference); regenerate on demand"},
    "mapanything": {"q6_K": "no headline best on the 11-27 bench; replaced the same day by "
                                "q5_K, a size tier (68% of q8_0) within 1.7% of f16 on depth / pointmaps"},
    "vggt-1b": {"q5_K": "best pointmaps/ATE, worst depth/AUC@5/rotation"},
}


def load_json(p):
    return json.loads(Path(p).read_text())


def load_arm_file(p):
    """One multi-view JSON (C++ or torch, images-only or prior arm) ->
    normalized final/curves/rows with the canonical metric keys."""
    d = load_json(p)
    final = {}
    for m in METRICS:
        src = "depth_abs_rel" if m == "z_depth_abs_rel" else m
        v = d["final"].get(src)
        final[m] = float(v) if v is not None else np.nan
    curves = {}
    for nv in MV_VIEWS:
        blk = d.get("per_view", {}).get(str(nv))
        if not blk:
            continue
        for k, v in blk.get("mean", {}).items():
            if v is None:
                continue
            mk = "z_depth_abs_rel" if k == "depth_abs_rel" else k
            if mk in METRICS:
                curves.setdefault(mk, {})[nv] = float(v)
    rows = {nv: d["per_view"][str(nv)]["rows"] for nv in MV_VIEWS
            if str(nv) in d.get("per_view", {})}
    return {"final": final, "curves": curves, "rows": rows,
            "prior": d.get("prior", "none"),
            "prior_note": d.get("prior_note")}


def load_mv_acc(name):
    """Images-only multi-view accuracy per shipped tier (ablation arm)."""
    acc = {}
    for tier, fn in MV_FILES.get(name, {}).items():
        p = MV_DIR / fn
        if not p.exists():
            raise SystemExit(f"missing multi-view input: {p}")
        acc[tier] = load_arm_file(p)["final"]
    return acc


def load_mv_curves(name):
    """Images-only {tier: {metric: {views: value}}} (ablation arm)."""
    curves = {}
    for tier, fn in MV_FILES.get(name, {}).items():
        p = MV_DIR / fn
        if not p.exists():
            continue
        curves[tier] = load_arm_file(p)["curves"]
    return curves


def load_torch_arm(fn):
    """Official-PyTorch multi-view JSON in the same normalized layout."""
    p = FLEET_RES / fn
    if not p.exists():
        raise SystemExit(f"missing multi-view torch input: {p}")
    return load_arm_file(p)


def load_prior_latency(stem):
    """Optional C++ prior-mode latency JSONs landed by
    benchmarks/bench_latency.py --tag all_priors; returns
    {backend_prefix: {tier: p50_ms}}."""
    out = {}
    for f in sorted(FLEET_RES.glob(
            f"latency_{stem}_518x518x2_all_priors_*.json")):
        d = load_json(f)
        for q, ent in d.get("entries", {}).items():
            if q not in ("f16", "q8_0", "q6_K", "q5_K"):
                continue
            backend = ent.get("backend", "CUDA0")
            if backend.startswith("CUDA"):
                b = "CUDA"
            elif backend.startswith("Vulkan"):
                b = "Vulkan"
            else:
                b = backend
            out.setdefault(b, {})[q] = float(ent["inference_ms"]["p50"])
    return out


def paired_wins(a_rows, b_rows, metric, higher_better=False):
    """Per-set paired wins of arm b over arm a on identical sets."""
    key = "depth_abs_rel" if metric == "z_depth_abs_rel" else metric
    wins = total = 0
    for nv in MV_VIEWS:
        ra, rb = a_rows.get(nv), b_rows.get(nv)
        if not ra:
            continue
        assert [r["set"] for r in ra] == [r["set"] for r in rb]
        for x, y in zip(ra, rb):
            va, vb = x.get(key), y.get(key)
            if va is None or vb is None:
                continue
            total += 1
            wins += int(vb > va if higher_better else vb < va)
    return wins, total


def collect():
    ref = load_json(REF_JSON)
    fleet = {}
    for name, stem, primary, perq in FLEET:
        r = ref[name]
        images_acc = load_mv_acc(name)
        images_curves = load_mv_curves(name)
        row = {"name": name, "stem": stem,
               "acc": dict(images_acc), "mv_curves": dict(images_curves),
               "images_acc": images_acc, "images_curves": images_curves,
               "acc_2v": r["acc"], "lat": r["latency_ms"],
               "size": {}, "torch": {"cuda": r["torch_cuda_ms"]},
               "res": r["res"], "date": r.get("date"),
               "cdate": r.get("cpu_date")}
        # GGUF sizes: current local files (shipped tiers only)
        for q in QUANT_ORDER:
            g = GGUF / f"{stem}-{q}.gguf"
            if g.exists():
                row["size"][q] = g.stat().st_size / 1e9
        if not row["size"]:
            row["size"] = dict(r["gguf_gb"])
        if name in MV_PRIOR_FILES:
            arms = {}
            for tier, fn in MV_PRIOR_FILES[name].items():
                p = MV_DIR / fn
                if not p.exists():
                    raise SystemExit(f"missing prior C++ input: {p}")
                arms[tier] = load_arm_file(p)
                # default protocol: prior-capable models use all available
                # official priors (C++ native multimodal path)
                row["acc"][tier] = arms[tier]["final"]
                row["mv_curves"][tier] = arms[tier]["curves"]
            row["prior_cpp"] = arms
            row["torch_io"] = load_torch_arm(TORCH_IO_FILES[name])
            if (FLEET_RES / TORCH_PRIOR_ALL_FILES[name]).exists():
                row["torch_prior_all"] = load_torch_arm(
                    TORCH_PRIOR_ALL_FILES[name])
            row["prior_lat"] = load_prior_latency(stem)
            # historical calibration-only (intrinsics) arm, kept available
            old_fn = ("multiview_torch_mapanything_intrinsics.json"
                      if name == "mapanything"
                      else "multiview_torch_pi3x_intrinsics.json")
            if (FLEET_RES / old_fn).exists():
                row["torch_intrinsics_legacy"] = load_torch_arm(old_fn)
        fleet[name] = row
    return fleet


# f16-point label offsets (points) where two models land on the same spot
# in a panel (pi4 / vggt-1b share AUC@5 ~63.7 at 171 / 180 ms in the legacy
# 2-view slice; the multi-view panel keeps a small offset for tight pairs)
LABEL_OFF = {("pi4", "pose_auc_5"): (-34, -14)}


def chart_accuracy_vs_latency(fleet, out):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    for ax, m in zip(axes.ravel(), METRICS):
        for name, r in fleet.items():
            plat = r.get("prior_lat") or {}
            l16 = (plat.get("CUDA", {}).get("f16") or
                   r["lat"].get("CUDA", {}).get("f16"))
            a16 = r["acc"].get("f16", {}).get(m, np.nan)
            if l16 is None or not np.isfinite(a16):
                continue
            kq = KTIER[name]
            lk = (plat.get("CUDA", {}).get(kq) or
                  r["lat"].get("CUDA", {}).get(kq))
            ak = r["acc"].get(kq, {}).get(m, np.nan)
            c = MCOLOR[name]
            if lk is not None and np.isfinite(ak):
                ax.plot([l16, lk], [a16, ak], "-", color=c, lw=1, alpha=0.6)
            # the K-tier ring is drawn ON TOP of the f16 dot and larger: when the
            # two tiers coincide (pi4: q8_0 buys no latency, 171.5 -> 171.0 ms)
            # it shows as a ring around the dot instead of being hidden by it
            ax.scatter([l16], [a16], s=90, color=c, zorder=3)
            if lk is not None and np.isfinite(ak):
                ax.scatter([lk], [ak], s=170, facecolors="none",
                           edgecolors=c, linewidths=1.6, zorder=4)
            ax.annotate(name, (l16, a16), textcoords="offset points",
                        xytext=LABEL_OFF.get((name, m), (6, 4)), fontsize=9, color=c)
        ax.set_xlabel("CUDA latency, ms (P50, log)")
        ax.set_ylabel(f"{m} (multi-view 2-16, lower is better)"
                      if m != "pose_auc_5"
                      else "pose AUC@5 x100 (multi-view 2-16, higher is better)")
        ax.grid(alpha=0.3)
        ax.set_xscale("log")
    fig.suptitle("Fleet: TDX-style ETH3D multi-view accuracy (2/4/8/16 views, "
                 "50 sets, C++ f16) vs CUDA latency (S=2 square, RTX 4090)",
                 fontsize=12.5)
    fig.supxlabel("filled = f16 (accuracy tier)   ring = the model's shipped K tier "
                  "(q8_0 for pi4 / vggt-1b; a ring AROUND the dot = both tiers equally fast)   "
                  "line joins the two tiers of one model\n"
                  "default protocol: mapanything / pi3x use all available official "
                  "GT priors (C++ native multimodal path); other models images-only "
                  "(no prior input path). Latency uses the measured C++ prior-mode "
                  "latency where landed, else images-only (see fleet_summary.md)\n"
                  "dust3r is pair-wise (S=2 only) and has no multi-view accuracy point",
                  fontsize=8.6)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    fig.savefig(out / "accuracy_vs_latency.png", dpi=130)
    plt.close(fig)


def chart_speedup(fleet, out):
    names = [n for n, r in fleet.items() if r["torch"].get("cuda")]
    bars = [("CUDA f16", "CUDA", "f16"), ("CUDA K tier (q8_0 if none)", "CUDA", None),
            ("Vulkan f16", "Vulkan", "f16"), ("Vulkan K tier (q8_0 if none)", "Vulkan", None)]
    colors = ["#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(16, 5.5),
                                  gridspec_kw={"width_ratios": [1.4, 1]})
    x = np.arange(len(names))
    w = 0.2
    for i, (lbl, b, q) in enumerate(bars):
        vals = []
        for n in names:
            r = fleet[n]
            ms = r["lat"].get(b, {}).get(q or KTIER[n])
            vals.append(r["torch"]["cuda"] / ms if ms else np.nan)
        h = ax.bar(x + (i - 1.5) * w, vals, w, label=lbl, color=colors[i])
        # rotated: four bars per model with 3-digit labels collide when horizontal
        ax.bar_label(h, fmt="%.2f", fontsize=7, padding=2, rotation=90)
    ax.axhline(1.0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylabel("speedup = torch fp32 CUDA / cpp (x, log; >1 = cpp faster)")
    ax.set_yscale("log")
    ax.set_ylim(0.05, 5)
    ax.set_title("vs the official torch fp32 CUDA baseline (same shapes)")
    ax.legend(fontsize=8, ncol=4)
    ax.grid(alpha=0.3, axis="y")
    # CPU: absolute latency (seconds, log) — torch CPU baselines exist only
    # for some models, so absolute bars are the honest view
    for i, q in enumerate(("f16", "q8_0")):
        vals = [fleet[n]["lat"].get("CPU", {}).get(q, np.nan) / 1000.0
                for n in names]
        h = ax2.bar(x + (i - 0.5) * 0.4, vals, 0.4, label=q, color=QCOLOR[q])
        ax2.bar_label(h, fmt="%.1f", fontsize=7, padding=2, rotation=90)
    ax2.set_xticks(x, names, fontsize=9)
    ax2.set_yscale("log")
    ax2.set_ylabel("CPU latency, s (P50, log)")
    ax2.set_title("absolute CPU latency (torch CPU is not available for all)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3, axis="y")
    fig.suptitle("Fleet speed vs the official PyTorch baseline (RTX 4090, S=2 "
                 "square latency — images-only same-shape baseline; prior-mode "
                 "latency is in fleet_summary.md)")
    fig.tight_layout()
    fig.savefig(out / "speedup_vs_torch.png", dpi=130)
    plt.close(fig)


# f16-point label offsets (points) for the size chart where two models sit on
# the same spot (vggt-omega / vggt-1b share metric_scale ~0.76-0.79)
SIZE_LABEL_OFF = {("vggt-omega", "metric_scale_abs_rel"): (-82, -14),
                  ("vggt-omega", "pose_ate_rmse"): (-82, -12)}


def chart_size_accuracy(fleet, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, m in zip(axes, ("z_depth_abs_rel", "pose_ate_rmse",
                           "metric_scale_abs_rel")):
        for name, r in fleet.items():
            c = MCOLOR[name]
            pts = []
            for q in QUANT_ORDER:
                a = r["acc"].get(q, {}).get(m, np.nan)
                s = r["size"].get(q, np.nan)
                if np.isfinite(a) and np.isfinite(s):
                    pts.append((s, a, q))
            pts.sort()
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=c,
                    label=name, ms=5)
            for s, a, q in pts:
                if q == "f16":
                    ax.annotate(name, (s, a), textcoords="offset points",
                                xytext=SIZE_LABEL_OFF.get((name, m), (5, 4)),
                                fontsize=8, color=c)
        ax.set_xlabel("GGUF size, GB")
        ax.set_ylabel(f"{m} (cpp, multi-view 2/4/8/16 views)")
        ax.set_title(m + (" (only pi4 / pi3x / mapanything are metric)"
                          if m == "metric_scale_abs_rel" else ""))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Fleet: quantization Pareto per model — TDX-style ETH3D "
                 "multi-view, default arm (mapanything/pi3x = all official "
                 "priors; others images-only; 2/4/8/16 views; dust3r pair-wise "
                 "S=2 omitted)")
    fig.tight_layout()
    fig.savefig(out / "size_vs_accuracy.png", dpi=130)
    plt.close(fig)


def chart_multiview_curves(fleet, out):
    """Fleet f16 default-arm accuracy across the 2/4/8/16-view sweep."""
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.2))
    panels = [
        ("pose_auc_5", "pose AUC@5 x100 (higher is better)"),
        ("z_depth_abs_rel", "z-depth AbsRel (lower is better)"),
        ("pointmaps_abs_rel", "pointmaps AbsRel (lower is better)"),
        ("pose_ate_rmse", "pose ATE RMSE (lower is better)"),
    ]
    for ax, (metric, ylab) in zip(axes.ravel(), panels):
        for name, r in fleet.items():
            per = r["mv_curves"].get("f16", {}).get(metric, {})
            if not per:
                continue
            xs = [nv for nv in MV_VIEWS if nv in per]
            ys = [per[nv] for nv in xs]
            c = MCOLOR[name]
            lbl = (f"{name} (all priors, C++)"
                   if name in MV_PRIOR_FILES else name)
            ax.plot(xs, ys, marker="o", ms=5, color=c, label=lbl,
                    lw=1.6, zorder=3)
            if name in MV_PRIOR_FILES:
                per_i = r["images_curves"].get("f16", {}).get(metric, {})
                if per_i:
                    xi = [nv for nv in MV_VIEWS if nv in per_i]
                    yi = [per_i[nv] for nv in xi]
                    ax.plot(xi, yi, marker="o", ms=3, color=c, ls=":",
                            lw=1.0, alpha=0.55,
                            label=f"{name} images-only (ablation)", zorder=2)
        ax.set_xticks(list(MV_VIEWS))
        ax.set_xlabel("views")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7.0, ncol=2)
    fig.suptitle("TDX-style ETH3D multi-view: accuracy vs view count\n"
                 "solid = default arm (mapanything/pi3x: all available official "
                 "GT priors, C++ native; others images-only); dotted = images-only "
                 "ablation for prior-capable models\n50 sets (1 per scene x view "
                 "count; 2/4/8/16 views), equal weight per view count; "
                 "dust3r is pair-wise (S=2 only)", fontsize=10.0)
    fig.tight_layout()
    fig.savefig(out / "multiview_views_vs_metrics.png", dpi=130)
    plt.close(fig)


def write_tables(fleet, out):
    lines = ["# Fleet comparison — TDX-style ETH3D multi-view accuracy vs speed", "",
             "Accuracy = **TDX-style ETH3D multi-view, default arm (2026-12-21 "
             "protocol)** (official MapAnything ETH3DWAI random-walk sampler, "
             "seed 777, covisibility 0.025): views 2 / 4 / 8 / 16, one set per "
             "(scene, count) pair = **50 sets** (13/13/13/11 sets per view "
             "count), 512x336 for patch-16 models (vggt-omega / pi4) and "
             "518x336 for patch-14 models (pi3x / mapanything / pi3 / vggt-1b), "
             "equal weight per view count. **MapAnything and Pi3X are multimodal "
             "unified architectures, so their default arm feeds every available "
             "official ETH3D geometric prior natively in C++** — MapAnything: "
             "rays + depth_along_ray + camera poses (quats/trans) + metric "
             "scale; Pi3X: pixel intrinsics + z-depth + camera poses. The other "
             "five fleet models have no prior input path and remain images-only. "
             "The images-only arms for MapAnything / Pi3X are kept as an "
             "explicit ablation below. Landed inputs: "
             "`results/fleet/multiview/*.json` from "
             "`scripts/bench_multiview_fleet.py` (C++ f16 and shipped K tier "
             "through each model's `--bin-list` CLI, same official metric code); "
             "official PyTorch all-prior counterparts (same 50 sets) are in "
             "`results/fleet/multiview_torch_{mapanything,pi3x}_all.json`. "
             "Speed = steady-state P50 latency (S=2 square inputs, RTX 4090, "
             "desktop load present), from `benchmarks/bench_latency.py` and the "
             "per-model `bench_torch_*.py` harnesses; prior-mode C++ latency is "
             "reported separately when landed. Nothing here is hand-typed.", "",
             "Why multi-view replaces the 130-set 2-view slice as the headline "
             "accuracy ranking: these are N-view models, and the official "
             "MapAnything dense-N-view benchmark sweeps view counts 2..100 "
             "with this exact sampler (`bash_scripts/benchmark/dense_n_view/"
             "*.sh`); a single 2-view slice cannot show how a model behaves "
             "as views grow (the per-view table and "
             "`multiview_views_vs_metrics.png` below show the curves); each view "
             "count draws its OWN random walk per scene (the official dense_n_view "
             "protocol is not a nested-prefix sweep), so the curves mix view count "
             "with set difficulty. The 130-set 2-view protocol stays landed under "
             "`results/<model>/` as the C++<->torch parity evidence (table further "
             "down).", "",
             "## Fairness rules", "",
             "- **Same sampler/sets for every model**: the ETH3DWAI random-walk "
             "sampler is deterministic (seed 777 + per-index seed offset); every "
             "model's JSON was checked to carry the same per-view scene/first-frame "
             "list (row-for-row identical sets).",
             "- **Resolution convention**: official dense_n_view configs — "
             "patch-16 models 512x336 (512_1_52_ar), patch-14 models 518x336 "
             "(518_1_52_ar). The same convention the per-model 130-set tables "
             "already use.",
             "- **View counts & aggregation**: 2/4/8/16 views, 1 set per "
             "(scene, count) pair (scenes with >= n views; 13/13/13/11 sets; "
             "16-view drops meadow/pipes), mean inside a view count then equal "
             "weight per view count (the paper's multi-view aggregation). The "
             "view-count sets are independent walks, not nested prefixes; a "
             "paired nested-prefix control for MapAnything (33 walks) is in "
             "`results/fleet/mapanything_rootcause.json` / "
             "`results/fleet/README.md`. The panel stops at 16 views "
             "because the reference CLI has no chunked schedule and the "
             "un-chunked graph exceeds the 24 GB RTX 4090 at 24/32 views; "
             "`scripts/bench_multiview_fleet.py --views` accepts larger counts "
             "on larger cards.",
             "- **Dust3r**: pair-wise model (CLI rejects S>2), so it has no "
             "multi-view accuracy point or curve; its latency / size stay in "
             "the speed table and its legacy 2-view accuracy is kept only in "
             "the parity table.",
             "- **Prior capability / default arm**: mapanything and pi3x "
             "officially accept multimodal geometric conditions, so their "
             "default comparison arm feeds ALL available official ETH3D GT "
             "priors (see capability matrix below) through the C++ native prior "
             "branches; vggt-omega, pi4, pi3, vggt-1b and pair-wise dust3r have "
             "no prior input path and stay images-only. The images-only arms of "
             "mapanything / pi3x and the official PyTorch two-sided parity "
             "controls are reported in the prior section and ablation table; "
             "the prior arms are oracle-prior (GT inputs) and are explicitly "
             "labelled, not disguised as same-input.",
             "- **metric_scale_abs_rel** is a real metric only for pi4 / pi3x / "
             "mapanything (real metric-scale heads); the other reference rows "
             "carry the arbitrary avg-dis norm-factor proxy.", "",
             "## Accuracy — TDX-style ETH3D multi-view, default arm "
             "(C++ f16 / shipped K tier)", "",
             "Default arm: mapanything = all available official priors (rays + "
             "depth_along_ray + camera poses + metric scale); pi3x = all "
             "available official priors (intrinsics + z-depth + camera poses); "
             "the other five models are images-only (no prior interface). "
             "Each cell is `f16 / K tier` (tier names in the footnote); "
             "`— (pairwise only)` marks dust3r (S=2 only).", "",
             "| Model | pointmaps | z_depth | ATE | AUC@5 | rot° | metric_scale |",
             "|---|---|---|---|---|---|---|"]
    for name, r in fleet.items():
        kq = KTIER[name]

        def cell(src, m, fmt):
            v = r["acc"].get(src, {}).get(m, np.nan)
            return f"{v:{fmt}}" if np.isfinite(v) else "—"

        def pair(m, fmt):
            a = cell("f16", m, fmt)
            b = cell(kq, m, fmt)
            if a == "—" and b == "—":
                return "— (pairwise only)" if name == "dust3r" else "—"
            return f"{a} / {b}"

        row = [name]
        for m, fmt in (("pointmaps_abs_rel", ".4f"), ("z_depth_abs_rel", ".4f"),
                       ("pose_ate_rmse", ".4f"), ("pose_auc_5", ".1f"),
                       ("rot_err_deg", ".3f"), ("metric_scale_abs_rel", ".4f")):
            row.append(pair(m, fmt))
        lines.append("| " + " | ".join(row) + " |")
    lines += ["",
              "Tier names: " + ", ".join(f"{n}={KTIER[n]}" for n in fleet) + ".",
              "",
              "### Per-view sweep (f16; 2 → 4 → 8 → 16 views)", "",
              "| Model | AUC@5 | ATE RMSE | pointmaps AbsRel |", "|---|---|---|---|"]
    for name, r in fleet.items():
        c = r["mv_curves"].get("f16", {})
        if not c:
            lines.append(f"| {name} | — (pairwise only) | — | — |")
            continue

        def curve(m, fmt):
            per = c.get(m, {})
            return " → ".join(f"{(per[v]):{fmt}}" for v in MV_VIEWS if v in per)

        lines.append(f"| {name} | {curve('pose_auc_5', '.1f')} | "
                     f"{curve('pose_ate_rmse', '.4f')} | "
                     f"{curve('pointmaps_abs_rel', '.4f')} |")

    # ---- images-only ablation + multimodal prior arms (default for
    # mapanything / pi3x) ----
    prior_rows = [n for n in MV_PRIOR_FILES
                  if n in fleet and "prior_cpp" in fleet[n]]
    if prior_rows:
        lines += ["",
                  "## Images-only same-input ablation (C++ f16 / shipped K tier)", "",
                  "All seven models on images alone — the previous headline "
                  "condition; mapanything / pi3x images-only arms are the explicit "
                  "ablation for the default all-priors arms above.", "",
                  "| Model | pointmaps | z_depth | ATE | AUC@5 | rot° | metric_scale |",
                  "|---|---|---|---|---|---|---|"]
        for name, r in fleet.items():
            kq = KTIER[name]

            def cell_i(src, m, fmt):
                v = r["images_acc"].get(src, {}).get(m, np.nan)
                return f"{v:{fmt}}" if np.isfinite(v) else "—"

            def pair_i(m, fmt):
                a = cell_i("f16", m, fmt)
                b = cell_i(kq, m, fmt)
                if a == "—" and b == "—":
                    return "— (pairwise only)" if name == "dust3r" else "—"
                return f"{a} / {b}"

            row = [name]
            for m, fmt in (("pointmaps_abs_rel", ".4f"),
                           ("z_depth_abs_rel", ".4f"),
                           ("pose_ate_rmse", ".4f"),
                           ("pose_auc_5", ".1f"),
                           ("rot_err_deg", ".3f"),
                           ("metric_scale_abs_rel", ".4f")):
                row.append(pair_i(m, fmt))
            lines.append("| " + " | ".join(row) + " |")
        lines += ["", "Images-only per-view sweep (f16; 2 → 4 → 8 → 16 views):", "",
                  "| Model | AUC@5 | ATE RMSE | pointmaps AbsRel |",
                  "|---|---|---|---|"]
        for name, r in fleet.items():
            c = r["images_curves"].get("f16", {})
            if not c:
                lines.append(f"| {name} | — (pairwise only) | — | — |")
                continue

            def curve_i(m, fmt):
                per = c.get(m, {})
                return " → ".join(f"{(per[v]):{fmt}}" for v in MV_VIEWS
                                 if v in per)

            lines.append(f"| {name} | {curve_i('pose_auc_5', '.1f')} | "
                         f"{curve_i('pose_ate_rmse', '.4f')} | "
                         f"{curve_i('pointmaps_abs_rel', '.4f')} |")
        lines += ["",
                  "## Multimodal prior arms — default all-priors (C++ native vs "
                  "official PyTorch)", "",
                  "| Model | Official optional geometric modalities | C++ integration | "
                  "Default comparison arm |", "|---|---|---|---|",
                  "| mapanything | camera calibration (intrinsics→rays), depth "
                  "(`depth_along_ray` / `depth_z`), camera poses (quats/trans), "
                  "metric-scale flags | native optional branches in GGUF graph + "
                  "CLI + C ABI v5 | ALL available ETH3D GT priors: rays + "
                  "depth_along_ray + camera pose quats/trans + metric scale |",
                  "| pi3x | calibration (`intrinsics` / rays), z-depth maps, camera "
                  "poses | native optional branches in GGUF graph + CLI + C ABI v5 "
                  "| ALL available ETH3D GT priors: pixel intrinsics + z-depth + "
                  "camera poses |",
                  "| vggt-omega / pi4 / pi3 / vggt-1b / dust3r | no official "
                  "geometric-prior input path | n.a. | images-only |", "",
                  "Both prior-capable models are integrated natively in C++: the "
                  "converters keep every official geometric-encoder tensor "
                  "(mapanything `ray_dirs_encoder`, `depth_encoder`, "
                  "`depth_scale_encoder`, `cam_rot_encoder`, `cam_trans_encoder`, "
                  "`cam_trans_scale_encoder`, `fusion_norm_layer`; pi3x "
                  "`ray_embed`, `depth_encoder`, `depth_emb`, `pose_inject_blk`). "
                  "`RuntimeOptions::geom_priors` selects the graph branches at "
                  "build time; with 0 the images-only graph and latency are "
                  "unchanged. The CLI adds `--rays/--intrinsics/--depth/"
                  "--depth-z/--poses/--pose-quats/--pose-trans/"
                  "--is-metric-scale` plus `--bin-list` `key=value` tokens; the C "
                  "ABI adds `mapggml_prior_inputs` and "
                  "`mapggml_run_frames_priors` / `mapggml_run_images_priors` "
                  "(ABI v5).", "",
                  "| Model | arm | pointmaps | z_depth | ATE | AUC@5 | rot° | "
                  "metric_scale |", "|---|---|---|---|---|---|---|---|"]
        pm_fmt = (("pointmaps_abs_rel", ".4f"),
                  ("z_depth_abs_rel", ".4f"),
                  ("pose_ate_rmse", ".4f"),
                  ("pose_auc_5", ".1f"),
                  ("rot_err_deg", ".3f"),
                  ("metric_scale_abs_rel", ".4f"))
        for name in prior_rows:
            r = fleet[name]
            kq = KTIER[name]
            arms = [("C++ f16 — all priors", r["acc"].get("f16", {})),
                    (f"C++ {kq} — all priors", r["acc"].get(kq, {})),
                    ("C++ f16 — images-only ablation",
                     r["images_acc"].get("f16", {})),
                    (f"C++ {kq} — images-only ablation",
                     r["images_acc"].get(kq, {})),
                    ("official torch — all priors",
                     r.get("torch_prior_all", {}).get("final", {})),
                    ("official torch — images-only", r["torch_io"]["final"])]
            for arm_lbl, vals in arms:
                cells = [f"{vals.get(m, np.nan):{fmt}}"
                         if np.isfinite(vals.get(m, np.nan)) else "—"
                         for m, fmt in pm_fmt]
                lines.append(f"| {name} | {arm_lbl} | " +
                             " | ".join(cells) + " |")
        lines += ["", "Per-view sweep (2 → 4 → 8 → 16 views; default all-priors "
                  "vs images-only ablation):", "",
                  "| Model | arm | AUC@5 | ATE RMSE | pointmaps AbsRel |",
                  "|---|---|---|---|---|"]
        for name in prior_rows:
            r = fleet[name]
            arm_curves = [
                ("C++ f16 — all priors", r["mv_curves"].get("f16", {})),
                ("C++ f16 — images-only ablation",
                 r["images_curves"].get("f16", {})),
                ("official torch — all priors",
                 r.get("torch_prior_all", {}).get("curves", {})),
                ("official torch — images-only", r["torch_io"]["curves"])]
            for arm_lbl, curves in arm_curves:
                def c_arm(m, fmt, curves=curves):
                    per = curves.get(m, {})
                    return " → ".join(f"{per[v]:{fmt}}"
                                     for v in MV_VIEWS if v in per)
                lines.append(f"| {name} | {arm_lbl} | "
                             f"{c_arm('pose_auc_5', '.1f')} | "
                             f"{c_arm('pose_ate_rmse', '.4f')} | "
                             f"{c_arm('pointmaps_abs_rel', '.4f')} |")
        lines += [""]
        for name in prior_rows:
            r = fleet[name]
            if "torch_prior_all" not in r:
                continue
            pw = []
            for m, hb in (("pointmaps_abs_rel", False),
                          ("z_depth_abs_rel", False),
                          ("pose_ate_rmse", False),
                          ("pose_auc_5", True)):
                w, tot = paired_wins(r["torch_io"]["rows"],
                                     r["torch_prior_all"]["rows"], m, hb)
                pw.append(f"{m} {w}/{tot}")
            lines.append(f"- **{name}** paired per-set wins (torch all-priors "
                         "better than torch images-only, same 50 sets): "
                         + ", ".join(pw) + ".")
        lines += ["", "C++ vs official PyTorch all-priors parity (f16 final "
                  "metric relative difference):", "",
                  "| Model | pointmaps | z_depth | ATE | AUC@5 | rot° | "
                  "metric_scale |", "|---|---|---|---|---|---|---|"]
        for name in prior_rows:
            r = fleet[name]
            cpp = r["acc"].get("f16", {})
            ref = r.get("torch_prior_all", {}).get("final", {})
            cells = []
            for m in METRICS:
                a, b = cpp.get(m, np.nan), ref.get(m, np.nan)
                cells.append(f"{abs(a - b) / max(abs(b), 1e-9):.4f}"
                             if np.isfinite(a) and np.isfinite(b) else "—")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines += [
            "",
            "Notes on the C++ multimodal implementation and output contract:",
            "- MapAnything default prior inputs are the official forward keys "
            "from the ETH3D batch: `ray_directions_cam`, `depth_along_ray`, "
            "`camera_pose_quats/trans`, `is_metric_scale=true`. Pi3X default "
            "inputs: `camera_intrinsics` (pixel K), `depthmap` z-depth (official "
            "`depths`; z-depth = depth_along_ray * ray_z, so `depth_along_ray` "
            "is NOT the pi3x `depths` input), `camera_pose` 4x4 c2w.",
            "- mapanything `.local_points.bin` now follows the official "
            "pi3-family contract = metric camera-frame `pts3d_cam = "
            "ray_directions * depth_along_ray`; `.depth.bin` = camera-frame z "
            "(`depth_z`). Extra official outputs are written explicitly: "
            "`.ray_directions.bin`, `.depth_along_ray.bin`, `.depth_z.bin`, "
            "`.intrinsics.bin` (recovered pixel K), `.non_ambiguous_mask.bin` "
            "(binary >0.5), `.non_ambiguous_mask_logits.bin`; `.mask.bin` "
            "remains the sigmoid probability. pi3x writes `.ray_directions.bin`, "
            "`.depth.bin` (camera z), `.depth_along_ray.bin`, `.depth_z.bin` "
            "alongside the existing `.local_points/.points/.conf/.pose/.pose_raw/.scale` files.",
            "- Prior-mode parity is gated across CPU/CUDA/Vulkan and shipped "
            "tiers by `scripts/test_multimodal_parity.py` (official PyTorch "
            "reference vs C++ CLI on identical frames/prior files). The historical "
            "calibration-only (GT intrinsics) PyTorch arms from earlier on "
            "2026-12-21 remain in `multiview_torch_{mapanything,pi3x}_intrinsics.json` "
            "as superseded evidence.",
            "- MapAnything images-only note: its low images-only multi-view "
            "numbers are the checkpoint's images-only behaviour, not a harness/"
            "CLI/metric bug (C++ f16 and official PyTorch agree per set at "
            "2/4/8/16 views). Ray/depth/camera INPUT embeddings are inactive in "
            "the images-only ablation; the default all-priors arm above feeds "
            "every official prior natively in C++ (and is reproduced by the "
            "official PyTorch wrapper on all 50 sets).",
            "",
            "### Legacy 130-set 2-view protocol (C++<->torch parity; NOT the "
            "accuracy ranking)", "",
            ]
    lines += [
              "Keep this table as the parity audit of the 130-set 2-view "
              "official MapAnything slice (`bench_official_eth3d.py`, seed 777, "
              "2 views, 130 sets = 10 per scene). It is the protocol the gate/"
              "parity tables use; it is not used for ranking above.", "",
              "| Model | pointmaps torch | f16 | K tier | z_depth torch | "
              "f16 | K tier | ATE torch | f16 | K tier | AUC@5 torch | f16 "
              "| K tier |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in fleet.items():
        kq = KTIER[name]

        def cell2(src, m, fmt):
            v = r["acc_2v"].get(src, {}).get(m, np.nan)
            return f"{v:{fmt}}" if np.isfinite(v) else "—"
        row = [name]
        for m, fmt in (("pointmaps_abs_rel", ".4f"),
                       ("z_depth_abs_rel", ".4f"),
                       ("pose_ate_rmse", ".4f"), ("pose_auc_5", ".1f")):
            row += [cell2("torch", m, fmt), cell2("f16", m, fmt),
                    cell2(kq, m, fmt)]
        row[-1] += f" ({kq})"
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## Speed (ms, P50; speedup = torch fp32 CUDA / cpp)", "",
              "| Model | shape | torch fp32 CUDA | CUDA f16 | CUDA K tier | "
              "Vulkan f16 | Vulkan K tier | CPU f16 | CPU q8_0 | CUDA f16 "
              "speedup | CUDA K speedup | Vulkan f16 speedup | CUDA/Vulkan latency | CPU latency |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in fleet.items():
        kq = KTIER[name]
        t = r["torch"].get("cuda")

        def lat(b, q):
            v = r["lat"].get(b, {}).get(q)
            return f"{v:.1f}" if v is not None else "—"

        def sp(b, q):
            v = r["lat"].get(b, {}).get(q)
            return f"{t / v:.2f}x" if (v and t) else "—"

        lines.append(
            f"| {name} | {r['res'] or '—'} | {t:.1f} | {lat('CUDA', 'f16')} | "
            f"{lat('CUDA', kq)} | {lat('Vulkan', 'f16')} | "
            f"{lat('Vulkan', kq)} | {lat('CPU', 'f16')} | "
            f"{lat('CPU', 'q8_0')} | {sp('CUDA', 'f16')} | {sp('CUDA', kq)} | "
            f"{sp('Vulkan', 'f16')} | {r['date'] or '—'} | {r.get('cdate') or '—'} |")
    lines += ["", "Notes: each model ships f16 + q8_0 plus at most ONE "
              "measured K tier (q6_K for omega/pi3x/dust3r, q5_K for "
              "pi3/mapanything; FLEET_QUANT_CONFIRMATION.md). pi4 and vggt-1b "
              "ship no K tier, so their K-tier column carries the shipped q8_0. "
              "The f32 GGUF of every model was retired on 2026-11-28 (f16 is "
              "the accuracy tier). MoGe-2 / MoGe-3 (monocular, S=1, official "
              "MoGe harness) are outside this seven-model multi-view "
              "comparison — see models/MODEL_CARDS.md §3.10-3.11. The latency "
              "columns above are the shared images-only baseline shape (S=2 "
              "square, no prior inputs) used for the apples-to-apples speed "
              "ranking; mapanything/pi3x prior-mode latency (default arm, all "
              "priors) is reported separately below when landed via "
              "`bench_latency.py --extra-arg ... --tag all_priors`.", ""]
    prior_lat_rows = [(n, r) for n, r in fleet.items()
                      if r.get("prior_lat")]
    if prior_lat_rows:
        lines += ["### Prior-mode latency (default arm, all priors, S=2 square)", "",
                  "| Model | CUDA f16 | CUDA q8_0 | CUDA K tier | Vulkan f16 | "
                  "Vulkan q8_0 | Vulkan K tier |",
                  "|---|---|---|---|---|---|---|"]
        for name, r in prior_lat_rows:
            kq = KTIER[name]
            plat = r["prior_lat"]

            def plat_v(b, q):
                v = plat.get(b, {}).get(q)
                return f"{v:.1f}" if v is not None else "—"

            lines.append(
                f"| {name} | {plat_v('CUDA', 'f16')} | "
                f"{plat_v('CUDA', 'q8_0')} | {plat_v('CUDA', kq)} | "
                f"{plat_v('Vulkan', 'f16')} | {plat_v('Vulkan', 'q8_0')} | "
                f"{plat_v('Vulkan', kq)} |")
        lines.append("")
    lines += [
              "Retired or never-shipped tiers (GGUF removed local + HF, or never "
              "uploaded; the measured tables stay under results/<m>/ as the "
              "evidence and no chart plots them):", ""]
    for n, tiers in RETIRED.items():
        for q, why in tiers.items():
            lines.append(f"- {n} {q}: {why}")
    lines += ["", "Latency dates: a model whose CUDA/Vulkan latency column is "
              "dated later than the others (mapanything: 2026-11-28, "
              "re-measured when q5_K was added) ran in a heavier shared-load "
              "session than the 2026-11-27 fleet pass — read its speedups within "
              "the model, not against the other rows. Latency JSONs come from "
              "`benchmarks/bench_latency.py`; torch baselines from the "
              "per-model `bench_torch_*.py` harnesses on their own dates.", "",
              "![accuracy vs latency](accuracy_vs_latency.png)", "",
              "![speedup vs torch](speedup_vs_torch.png)", "",
              "![size vs accuracy](size_vs_accuracy.png)", "",
              "![multi-view views vs metrics](multiview_views_vs_metrics.png)"]
    (out / "fleet_summary.md").write_text("\n".join(lines) + "\n")
    slim = {}
    for n, r in fleet.items():
        slim[n] = {
            "res": r["res"], "date": r["date"], "cpu_date": r.get("cdate"),
            "torch_cuda_ms": r["torch"].get("cuda"),
            "latency_ms": r["lat"], "gguf_gb": r["size"],
            "acc": r["acc"],
            "acc_2v_parity": r["acc_2v"],
        }
        if "prior_cpp" in r:
            kq = KTIER[n]
            slim[n]["prior"] = {
                "default_arm": "all available official ETH3D GT priors "
                               "(C++ native multimodal path)",
                "modalities": PRIOR_LABELS[n],
                "cpp_all_f16": r["prior_cpp"]["f16"]["final"],
                "cpp_all_k": r["prior_cpp"].get(kq, {}).get("final"),
                "torch_all": r.get("torch_prior_all", {}).get("final"),
                "images_only_cpp_f16": r["images_acc"].get("f16"),
                "images_only_torch": r["torch_io"]["final"],
                "prior_note": r["prior_cpp"]["f16"].get("prior_note"),
                "prior_latency_ms": r.get("prior_lat"),
            }
    (out / "fleet_summary.json").write_text(json.dumps(slim, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(CPP / "benchmarks/charts/fleet"))
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fleet = collect()
    missing = [n for n, r in fleet.items() if not r["lat"] or not r["acc_2v"].get("f16")]
    if missing:
        raise SystemExit(f"missing latency/accuracy inputs for: {missing}")
    if not args.no_plot:
        chart_accuracy_vs_latency(fleet, out)
        chart_speedup(fleet, out)
        chart_size_accuracy(fleet, out)
        chart_multiview_curves(fleet, out)
    write_tables(fleet, out)
    print("wrote", out, "for", len(fleet), "models")


if __name__ == "__main__":
    main()
