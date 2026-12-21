#!/usr/bin/env python3
"""Official PyTorch counterpart of scripts/bench_multiview_fleet.py.

Runs the same TDX-style ETH3D multi-view sampler (official MapAnything
ETH3DWAI random-walk covisibility sampling, seed 777, covisibility 0.025,
views 2/4/8/16, 1 set per (scene, count) pair, equal weight per view count)
through the official PyTorch wrapper of a fleet model, computes the same
official metric set as the C++ multi-view script, and writes the same JSON
schema (`final`, `per_view`, per-set rows).

Used to verify the loopmap-ggml multi-view fleet finding inside this repo:
the MapAnything checkpoint's low multi-view scores reproduce exactly in the
official PyTorch forward on the identical frames (per-view 2/4/8/16; see
benchmarks/results/fleet/README.md). Root-cause controls (GT rays, paired
nested-prefix walks, order/context/pairs) live in
diag_mapanything_multiview.py.

`--prior auto` (default) evaluates the two fleet models that officially
accept multimodal geometric conditions with ALL available official ETH3D GT
priors: mapanything -> rays + depth_along_ray + camera pose quats/trans +
metric scale (official forward keys); pi3x -> pixel intrinsics + z-depth +
camera poses.  Other fleet architectures have no prior input path and remain
images-only.  `--prior none` is the images-only control; `all` or a comma
list (intrinsics/rays/depth/poses) runs a modality ablation.

Usage:
  python3 scripts/bench_multiview_torch.py --arch mapanything \
      --out benchmarks/results/fleet/multiview_torch_mapanything_all.json
  python3 scripts/bench_multiview_torch.py --arch pi3x --prior all \
      --out benchmarks/results/fleet/multiview_torch_pi3x_all.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

if not hasattr(np.linalg, "linalg"):
    # upstream mapanything/utils/metrics.py align() still spells the private
    # np.linalg.linalg alias, removed on numpy >= 2.3; runtime shim only.
    np.linalg.linalg = np.linalg

CPP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CPP / "scripts"))
sys.path.insert(0, str(CPP / "third_party" / "mapanything-src"))
sys.path.insert(0, str(CPP / "third_party" / "vggt-omega-src"))
sys.path.insert(
    0, str(CPP / "third_party" / "mapanything-src" / "benchmarking" / "dense_n_view")
)

import bench_official_eth3d as boe  # noqa: E402
from mapanything.datasets.base.easy_dataset import ResizedDataset  # noqa: E402
from mapanything.datasets.wai.eth3d import ETH3DWAI  # noqa: E402
from benchmark import get_all_info_for_metric_computation  # noqa: E402
from mapanything.utils.metrics import (  # noqa: E402
    calculate_auc_np,
    evaluate_ate,
    l2_distance_of_unit_ray_directions_to_angular_error,
    m_rel_ae,
    se3_to_relative_pose_error,
    thresh_inliers,
)

METRICS = [
    "pose_auc_1",
    "pose_auc_5",
    "pose_auc_30",
    "pose_ate_rmse",
    "ray_dirs_err_deg",
    "depth_abs_rel",
    "depth_inlier_thres_103",
    "pointmaps_abs_rel",
    "pointmaps_inlier_thres_103",
    "rot_err_deg",
    "center_err",
    "rot_auc_30",
    "metric_scale_abs_rel",
]

IGNORE = {
    "depthmap",
    "dataset",
    "label",
    "instance",
    "idx",
    "true_shape",
    "rng",
    "data_norm_type",
}

DEFAULT_RES = {
    "vggt_omega": "512x336",
    "pi4": "512x336",
    "pi3": "518x336",
    "pi3x": "518x336",
    "mapanything": "518x336",
    "vggt": "518x336",
}


def scene_frame_counts(data_root: Path) -> dict[str, int]:
    out = {}
    for p in sorted(data_root.iterdir()):
        meta_p = p / "scene_meta.json"
        if p.is_dir() and meta_p.exists():
            meta = json.loads(meta_p.read_text())
            out[p.name] = len(meta["frames"])
    return out


def resolve_prior_modes(arch: str, spec: str) -> set[str]:
    """Mirror bench_multiview_fleet.resolve_prior_modes (auto = all
    available official priors for mapanything/pi3x, images-only for the
    five architectures with no prior input path)."""
    if spec in (None, "", "auto"):
        spec = "all" if arch in ("mapanything", "pi3x") else "none"
    if spec == "none":
        return set()
    if arch not in ("mapanything", "pi3x"):
        raise SystemExit(
            f"--prior {spec} is only supported for mapanything and pi3x "
            "(the other fleet architectures have no geometric-input path)")
    if spec == "all":
        return ({"rays", "depth", "poses"} if arch == "mapanything"
                else {"intrinsics", "depth", "poses"})
    modes = {x.strip() for x in spec.split(",") if x.strip()}
    allowed = {"intrinsics", "rays", "depth", "poses"}
    bad = modes - allowed
    if bad:
        raise SystemExit(f"unknown --prior modality(s): {sorted(bad)}")
    if "intrinsics" in modes and "rays" in modes:
        raise SystemExit("--prior: intrinsics and rays are mutually exclusive")
    if arch == "pi3x" and "poses" in modes and not (
        "intrinsics" in modes or "rays" in modes
    ):
        raise SystemExit(
            "--prior: pi3x poses require rays or intrinsics (official "
            "forward asserts rays is not None with poses)")
    return modes


def make_wrapper(args):
    if args.arch == "vggt":
        return boe.VGGTOriginalWrapper(args.vggt_src, args.vggt_ckpt)
    if args.arch == "pi3":
        return boe.Pi3LocalWrapper(args.pi3_ckpt)
    if args.arch == "pi3x":
        return boe.Pi3XLocalWrapper(args.pi3x_ckpt)
    if args.arch == "pi4":
        return boe.Pi4LocalWrapper(args.pi4_ckpt)
    if args.arch == "mapanything":
        return boe.MapAnythingLocalWrapper(args.ma_ckpt)
    return boe.VGGTOmegaWrapper(
        "vggt_omega", False, args.ckpt).cuda().eval()


def _metric_row_impl(batch, preds, nv):
    gt_info, pr_info, valid_masks = get_all_info_for_metric_computation(
        batch, preds)
    vals = {k: [] for k in (
        "pointmaps_abs_rel", "pointmaps_inlier_thres_103",
        "depth_abs_rel", "depth_inlier_thres_103", "ray_dirs_err_deg")}
    gt_poses, pr_poses = [], []
    for v in range(nv):
        vm = valid_masks[v][0].numpy()
        vals["pointmaps_abs_rel"].append(m_rel_ae(
            gt_info["pts3d"][v][0].numpy(), pr_info["pts3d"][v][0].numpy(), vm))
        vals["pointmaps_inlier_thres_103"].append(thresh_inliers(
            gt=gt_info["pts3d"][v][0].numpy(),
            pred=pr_info["pts3d"][v][0].numpy(), mask=vm, thresh=1.03))
        vals["depth_abs_rel"].append(m_rel_ae(
            gt_info["z_depths"][v][0].numpy(),
            pr_info["z_depths"][v][0].numpy(), vm))
        vals["depth_inlier_thres_103"].append(thresh_inliers(
            gt=gt_info["z_depths"][v][0].numpy(),
            pred=pr_info["z_depths"][v][0].numpy(), mask=vm, thresh=1.03))
        l2 = torch.norm(
            gt_info["ray_directions"][v][0] - pr_info["ray_directions"][v][0],
            dim=-1)
        vals["ray_dirs_err_deg"].append(float(
            l2_distance_of_unit_ray_directions_to_angular_error(l2).mean()))
        gt_poses.append(gt_info["poses"][v][0])
        pr_poses.append(pr_info["poses"][v][0])
    ate = float(evaluate_ate(gt_traj=gt_poses, est_traj=pr_poses))
    rr, tt = se3_to_relative_pose_error(
        torch.stack(pr_poses), torch.stack(gt_poses), nv)
    rr_np, tt_np = rr.cpu().numpy(), tt.cpu().numpy()
    out = {k: float(np.mean(v)) for k, v in vals.items()}
    out["pose_ate_rmse"] = ate
    out["pose_auc_1"] = float(
        calculate_auc_np(rr_np, tt_np, max_threshold=1)[0] * 100)
    out["pose_auc_5"] = float(
        calculate_auc_np(rr_np, tt_np, max_threshold=5)[0] * 100)
    out["pose_auc_30"] = float(
        calculate_auc_np(rr_np, tt_np, max_threshold=30)[0] * 100)
    out["rot_err_deg"] = float(rr.mean().cpu())
    out["center_err"] = float(tt.mean().cpu())
    out["rot_auc_30"] = out["pose_auc_30"]
    out["metric_scale_abs_rel"] = None
    if (gt_info["metric_scale"] is not None
            and pr_info["metric_scale"] is not None
            and len(gt_info["metric_scale"]) > 0):
        gtn = float(gt_info["metric_scale"][0])
        prn = float(pr_info["metric_scale"][0])
        if gtn > 0:
            out["metric_scale_abs_rel"] = abs(prn - gtn) / gtn
    return out


def metric_row(batch, preds, nv):
    """Metric computation with TF32 off.

    Importing MapAnything (via bench_official_eth3d) turns TF32 on globally
    (its official inference policy, kept for the model forward above); the
    metric computation must run in exact FP32 — the relative-pose bmm in
    mapanything.utils.metrics is sensitive to TF32's 10-bit mantissa (audit
    2026-12-15/17: TF32 noise moved a 2-view rot_err by up to 1.3 deg and
    flipped one AUC 20-point bin).
    """
    prev_m = torch.backends.cuda.matmul.allow_tf32
    prev_c = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        return _metric_row_impl(batch, preds, nv)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_m
        torch.backends.cudnn.allow_tf32 = prev_c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=sorted(DEFAULT_RES))
    ap.add_argument("--resolution", default=None)
    ap.add_argument(
        "--data-root",
        default=str(CPP / "data" / "map-anything-benchmarking" / "eth3d_extracted"),
    )
    ap.add_argument(
        "--metadata-dir",
        default=str(CPP / "data" / "map-anything-benchmarking" / "metadata"),
    )
    ap.add_argument("--views", default="2,4,8,16")
    ap.add_argument("--max-sets", type=int, default=0)
    ap.add_argument(
        "--prior", default="auto",
        help="geometric prior mode: auto (mapanything/pi3x=all available "
             "priors, other models=none), none, all, or comma list of "
             "intrinsics/rays/depth/poses (mapanything/pi3x only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=str(CPP / "models/pytorch/vggt-omega/"
                                          "vggt_omega_1b_512.pt"))
    ap.add_argument("--vggt-src", default=str(CPP / "third_party" / "vggt-src"))
    ap.add_argument("--vggt-ckpt", default=str(CPP / "models/pytorch/"
                                              "vggt1b/model.pt"))
    ap.add_argument("--pi3-ckpt", default=str(CPP / "models/pytorch/pi3"))
    ap.add_argument("--pi3x-ckpt", default=str(CPP / "models/pytorch/pi3x"))
    ap.add_argument("--pi4-ckpt", default=str(CPP / "models/pytorch/pi4/"
                                              "model.safetensors"))
    ap.add_argument("--ma-ckpt", default=str(CPP / "models/pytorch/mapanything"))
    args = ap.parse_args()
    if args.resolution is None:
        args.resolution = DEFAULT_RES[args.arch]
    prior_modes = resolve_prior_modes(args.arch, args.prior)
    prior_note = None
    if prior_modes:
        prior_note = (
            ("official MapAnything forward geometric priors -> "
             if args.arch == "mapanything"
             else "official Pi3X multimodal forward conditions -> ")
            + ", ".join(sorted(prior_modes)))

    torch.manual_seed(777)
    np.random.seed(777)
    W, H = (int(x) for x in args.resolution.split("x"))
    counts = scene_frame_counts(Path(args.data_root))
    all_scenes = sorted(counts)
    views = [int(v) for v in args.views.split(",") if v]
    t_start = time.time()
    wrapper = make_wrapper(args)
    per_view = {}
    for nv in views:
        scenes = [s for s in all_scenes if counts[s] >= nv]
        if len(scenes) * 3 < len(all_scenes):
            print(f"  {nv} views: skipped (fewer than 1/3 scenes qualify)")
            continue
        base = ETH3DWAI(
            resolution=(W, H),
            principal_point_centered=False,
            seed=777,
            transform="imgnorm",
            data_norm_type="identity",
            ROOT=args.data_root,
            dataset_metadata_dir=args.metadata_dir,
            variable_num_views=False,
            num_views=nv,
            covisibility_thres=0.025,
        )
        base.scenes = list(scenes)
        base.num_of_scenes = len(base.scenes)
        ds = ResizedDataset(len(scenes), base)
        loader = torch.utils.data.DataLoader(
            ds, batch_size=1, shuffle=False, num_workers=2)
        loader.dataset.set_epoch(0)
        rows = []
        t0 = time.time()
        for it, batch in enumerate(loader):
            if args.max_sets and it >= args.max_sets:
                break
            for view in batch:
                view["idx"] = view["idx"][2:]
            for view in batch:
                for k in list(view.keys()):
                    if k not in IGNORE:
                        view[k] = view[k].cuda(non_blocking=True)
            with torch.no_grad():
                if args.arch in ("mapanything", "pi3x"):
                    preds = wrapper(batch, prior_modes=prior_modes)
                else:
                    preds = wrapper(batch)
            row = {"set": it, "scene": str(batch[0]["instance"][0])}
            row.update(metric_row(batch, preds, nv))
            rows.append(row)
            print(
                f"  {nv}v set {it} ({row['scene']}): AUC@5 "
                f"{row['pose_auc_5']:.1f} ATE {row['pose_ate_rmse']:.4f} "
                f"pm {row['pointmaps_abs_rel']:.4f} "
                f"depth {row['depth_abs_rel']:.4f}", flush=True)
            del preds
            torch.cuda.empty_cache()
        mean = {}
        for m in METRICS:
            vals = [r[m] for r in rows
                    if r.get(m) is not None and np.isfinite(r[m])]
            if vals:
                mean[m] = float(np.mean(vals))
        per_view[str(nv)] = {"sets": len(rows), "mean": mean, "rows": rows}
        print(f"  {nv} views done: " + json.dumps(
            {k: round(v, 4) for k, v in mean.items()}), flush=True)
    final = {}
    for m in METRICS:
        vals = [d["mean"][m] for d in per_view.values() if m in d["mean"]]
        if vals:
            final[m] = float(np.mean(vals))
    result = {
        "arch": args.arch,
        "arm": "torch",
        "prior": sorted(prior_modes),
        "resolution": args.resolution,
        "views": views,
        "final": final,
        "per_view": per_view,
        "kstop": None,
        "elapsed_s": time.time() - t_start,
    }
    if prior_note is not None:
        result["prior_note"] = prior_note
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print("WRITTEN", out)


if __name__ == "__main__":
    main()
