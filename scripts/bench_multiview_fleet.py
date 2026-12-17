#!/usr/bin/env python3
"""TDX-style ETH3D multi-view accuracy for one fleet model and tier.

Extends the 130-set 2-view official MapAnything ETH3D slice (which remains
the C++<->torch parity protocol) to the official dense-N-view benchmark's
view sweep: the same official MapAnything ETH3DWAI random-walk covisibility
sampler (seed 777, covisibility_thres 0.025), view counts evaluated one by
one on the scenes that actually have enough frames, 1 set per (scene, count)
pair by default (66 sets for 2-32 views; the fleet panel uses 2,4,8,16 =
50 sets: 13/13/13/11), and the paper aggregation averages sets inside a view
count and then averages the view counts with equal weight.

Why the fleet script stops at 16 views: the reference CLI has no chunked
schedule and the un-chunked graph exceeds the 24 GB RTX 4090 at 24/32 views
(measured 17.4 / 30.6 GiB at 24/32 for the heaviest patch-14 reference
models).  Dust3r is pair-wise (S=2 only) and has no multi-view point.

Resolution follows the official dense_n_view benchmark configs:
patch-16 models (vggt-omega / pi4) use 512x336 (512_1_52_ar), patch-14
models (pi3x / mapanything / pi3 / vggt-1b) use 518x336 (518_1_52_ar).

Both the C++ CLI and the official PyTorch wrapper implement the same
per-view prediction contract as `scripts/bench_official_eth3d.py`; the
metric code is the official `get_all_info_for_metric_computation` plus the
`mapanything.utils.metrics` functions, identical to the 130-set script.
The runtime np.linalg.linalg shim below keeps the upstream MapAnything
metric module runnable on numpy >= 2.3 without touching the submodule
(AGENTS.md iron rule #6).

Metrics are the paper's dense-geometry/pose set plus the fleet's rotation,
center and metric-scale diagnostics:
  pose_auc_1, pose_auc_5, pose_auc_30, pose_ate_rmse, ray_dirs_err_deg,
  depth_abs_rel, depth_inlier_thres_103, pointmaps_abs_rel,
  pointmaps_inlier_thres_103, rot_err_deg, center_err, rot_auc_30,
  metric_scale_abs_rel (reference proxy where the model is not metric).

Usage:
  python3 scripts/bench_multiview_fleet.py --arch mapanything \
      --cli build-cuda/bin/vggt-cli --gguf models/gguf/mapanything-f16.gguf \
      --resolution 518x336 --views 2,4,8,16 --out <result.json>
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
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

# Importing MapAnything turns TF32 on at import time (model.py). This script
# only evaluates C++ outputs, and the metric computation must run in exact
# FP32: the relative-pose bmm inside mapanything.utils.metrics is sensitive to
# TF32's 10-bit mantissa (audit 2026-12-17: TF32 noise moved a 2-view rot_err
# by up to 1.3 deg and flipped one AUC 20-point bin; with TF32 off the script
# reproduces the landed loopmap-ggml JSON rows exactly).
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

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

# official dense_n_view benchmark resolutions (patch 16 / patch 14)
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


def make_loader(args, nv: int, scenes: list[str]):
    W, H = (int(x) for x in args.resolution.split("x"))
    base = ETH3DWAI(
        resolution=(W, H),
        principal_point_centered=False,
        seed=777,
        transform="imgnorm",
        data_norm_type="identity",
        ROOT=str(args.data_root),
        dataset_metadata_dir=str(args.metadata_dir),
        variable_num_views=False,
        num_views=nv,
        covisibility_thres=0.025,
    )
    base.scenes = list(scenes)
    base.num_of_scenes = len(base.scenes)
    ds = ResizedDataset(args.sets_per_pair * len(scenes), base)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=1, shuffle=False, num_workers=2
    )
    loader.dataset.set_epoch(0)
    return loader


def mat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """Same branch-selecting PyTorch3D conversion the official
    bench_official_eth3d.py helpers use (vggt_omega.utils.rotation)."""
    from vggt_omega.utils.rotation import mat_to_quat as _impl

    return _impl(R)


def _read(prefix: str, suffix: str, shape, dtype=np.float32):
    return torch.from_numpy(
        np.fromfile(f"{prefix}.{suffix}", dtype=dtype).reshape(shape)
    )


def _pi_family_preds(arch: str, prefix: str, S: int, H: int, W: int):
    ext = _read(prefix, "pose.bin", (S, 4, 4)).unsqueeze(0).cuda()
    cam_trans = ext[..., :3, 3]
    cam_quats = mat_to_quat(ext[..., :3, :3])
    conf = _read(prefix, "conf.bin", (S, H, W, 1)).unsqueeze(0).cuda()
    if arch == "mapanything":
        rays = (
            _read(prefix, "local_points.bin", (S, H, W, 3)).unsqueeze(0).cuda()
        )
        dal = (
            _read(prefix, "depth.bin", (S, H, W))
            .unsqueeze(0)
            .unsqueeze(-1)
            .cuda()
        )
        pts = _read(prefix, "points.bin", (S, H, W, 3)).unsqueeze(0).cuda()
        pts3d_cam = rays * dal
        scale = float(_read(prefix, "scale.bin", (1,))[0])
        msf = torch.full((1,), scale, dtype=torch.float32, device="cuda")
        return [
            {
                "pts3d": pts[:, v],
                "pts3d_cam": pts3d_cam[:, v],
                "ray_directions": rays[:, v],
                "depth_along_ray": dal[:, v],
                "cam_trans": cam_trans[:, v],
                "cam_quats": cam_quats[:, v],
                "conf": conf[:, v],
                "metric_scaling_factor": msf,
            }
            for v in range(S)
        ]
    lp = _read(prefix, "local_points.bin", (S, H, W, 3)).unsqueeze(0).cuda()
    pts = _read(prefix, "points.bin", (S, H, W, 3)).unsqueeze(0).cuda()
    dal = torch.norm(lp, dim=-1, keepdim=True)
    rays = lp / dal.clamp_min(1e-12)
    scale_path = Path(f"{prefix}.scale.bin")
    scale = (
        float(_read(prefix, "scale.bin", (1,))[0])
        if arch in ("pi3x", "pi4") and scale_path.exists()
        else None
    )
    msf = (
        torch.full((1,), scale, dtype=torch.float32, device="cuda")
        if scale is not None
        else None
    )
    return [
        {
            "pts3d": pts[:, v],
            "pts3d_cam": lp[:, v],
            "ray_directions": rays[:, v],
            "depth_along_ray": dal[:, v],
            "cam_trans": cam_trans[:, v],
            "cam_quats": cam_quats[:, v],
            "conf": conf[:, v],
            **({"metric_scaling_factor": msf} if msf is not None else {}),
        }
        for v in range(S)
    ]


def load_preds(arch: str, prefix: str, S: int, H: int, W: int):
    if arch in ("vggt", "vggt_omega"):
        pose = _read(prefix, "pose.bin", (S, 9)).unsqueeze(0).cuda()
        depth = _read(prefix, "depth.bin", (S, H, W)).unsqueeze(0).cuda()
        conf = _read(prefix, "depth_conf.bin", (S, H, W)).unsqueeze(0).cuda()
        return boe.format_contract(pose, depth, conf, H, W)
    return _pi_family_preds(arch, prefix, S, H, W)


def metric_row(batch, preds, n_views: int) -> dict:
    gt_info, pr_info, valid_masks = get_all_info_for_metric_computation(
        batch, preds
    )
    vals = {
        k: []
        for k in (
            "pointmaps_abs_rel",
            "pointmaps_inlier_thres_103",
            "depth_abs_rel",
            "depth_inlier_thres_103",
            "ray_dirs_err_deg",
        )
    }
    gt_poses, pr_poses = [], []
    for v in range(n_views):
        vm = valid_masks[v][0].numpy()
        vals["pointmaps_abs_rel"].append(
            m_rel_ae(
                gt_info["pts3d"][v][0].numpy(),
                pr_info["pts3d"][v][0].numpy(),
                vm,
            )
        )
        vals["pointmaps_inlier_thres_103"].append(
            thresh_inliers(
                gt=gt_info["pts3d"][v][0].numpy(),
                pred=pr_info["pts3d"][v][0].numpy(),
                mask=vm,
                thresh=1.03,
            )
        )
        vals["depth_abs_rel"].append(
            m_rel_ae(
                gt_info["z_depths"][v][0].numpy(),
                pr_info["z_depths"][v][0].numpy(),
                vm,
            )
        )
        vals["depth_inlier_thres_103"].append(
            thresh_inliers(
                gt=gt_info["z_depths"][v][0].numpy(),
                pred=pr_info["z_depths"][v][0].numpy(),
                mask=vm,
                thresh=1.03,
            )
        )
        l2 = torch.norm(
            gt_info["ray_directions"][v][0] - pr_info["ray_directions"][v][0],
            dim=-1,
        )
        vals["ray_dirs_err_deg"].append(
            float(
                l2_distance_of_unit_ray_directions_to_angular_error(l2).mean()
            )
        )
        gt_poses.append(gt_info["poses"][v][0])
        pr_poses.append(pr_info["poses"][v][0])
    ate = float(evaluate_ate(gt_traj=gt_poses, est_traj=pr_poses))
    rr, tt = se3_to_relative_pose_error(
        torch.stack(pr_poses), torch.stack(gt_poses), n_views
    )
    rr_np = rr.cpu().numpy()
    tt_np = tt.cpu().numpy()
    out = {k: float(np.mean(v)) for k, v in vals.items()}
    out["pose_ate_rmse"] = ate
    out["pose_auc_1"] = float(
        calculate_auc_np(rr_np, tt_np, max_threshold=1)[0] * 100
    )
    out["pose_auc_5"] = float(
        calculate_auc_np(rr_np, tt_np, max_threshold=5)[0] * 100
    )
    out["pose_auc_30"] = float(
        calculate_auc_np(rr_np, tt_np, max_threshold=30)[0] * 100
    )
    out["rot_err_deg"] = float(rr.mean().cpu())
    out["center_err"] = float(tt.mean().cpu())
    out["rot_auc_30"] = out["pose_auc_30"]
    out["metric_scale_abs_rel"] = None
    if (
        gt_info["metric_scale"] is not None
        and pr_info["metric_scale"] is not None
        and len(gt_info["metric_scale"]) > 0
    ):
        gtn = float(gt_info["metric_scale"][0])
        prn = float(pr_info["metric_scale"][0])
        if gtn > 0:
            out["metric_scale_abs_rel"] = abs(prn - gtn) / gtn
    return out


def cli_bin_list(args, list_path: Path, S: int, H: int, W: int):
    cmd = [
        args.cli,
        "--model",
        args.gguf,
        "--bin-list",
        str(list_path),
        "--H",
        str(H),
        "--W",
        str(W),
        "--S",
        str(S),
    ]
    t0 = time.time()
    p = __import__("subprocess").run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if p.returncode != 0:
        raise RuntimeError(
            f"CLI failed ({' '.join(cmd[:4])}):\n{p.stderr[-1500:]}"
        )
    return time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=sorted(DEFAULT_RES))
    ap.add_argument("--cli", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument(
        "--resolution",
        default=None,
        help="WxH; default: 512x336 for patch-16 (vggt_omega / pi4), "
        "518x336 for patch-14 (pi3x / mapanything / pi3 / vggt)",
    )
    ap.add_argument(
        "--data-root",
        default=str(CPP / "data" / "map-anything-benchmarking" / "eth3d_extracted"),
    )
    ap.add_argument(
        "--metadata-dir",
        default=str(CPP / "data" / "map-anything-benchmarking" / "metadata"),
    )
    ap.add_argument("--views", default="2,4,8,16")
    ap.add_argument("--sets-per-pair", type=int, default=1)
    ap.add_argument("--max-sets", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.resolution is None:
        args.resolution = DEFAULT_RES[args.arch]

    torch.manual_seed(777)
    np.random.seed(777)
    W, H = (int(x) for x in args.resolution.split("x"))
    data_root = Path(args.data_root)
    counts = scene_frame_counts(data_root)
    all_scenes = sorted(counts)
    views = [int(v) for v in args.views.split(",") if v]
    per_view = {}
    t0 = time.time()
    for nv in views:
        scenes = [s for s in all_scenes if counts[s] >= nv]
        if len(scenes) * 3 < len(all_scenes):
            print(f"  {nv} views: skipped (fewer than 1/3 scenes qualify)")
            continue
        loader = make_loader(args, nv, scenes)
        batches = []
        with tempfile.TemporaryDirectory() as td:
            list_path = Path(td) / "list.txt"
            lines = []
            for it, batch in enumerate(loader):
                if args.max_sets and it >= args.max_sets:
                    break
                frames = (
                    torch.stack([v["img"] for v in batch], dim=1)[0]
                    .contiguous()
                    .numpy()
                )
                bin_path = Path(td) / f"set{it}.bin"
                frames.tofile(bin_path)
                prefix = str(Path(td) / f"out{it}")
                lines.append(f"{bin_path} {prefix}\n")
                batches.append((it, batch, prefix))
            list_path.write_text("".join(lines))
            dt = cli_bin_list(args, list_path, nv, H, W)
            print(
                f"  {nv} views: {len(batches)} sets, CLI {dt:.1f}s",
                flush=True,
            )
            rows = []
            for it, batch, prefix in batches:
                for view in batch:
                    view["idx"] = view["idx"][2:]
                for view in batch:
                    for k in list(view.keys()):
                        if k not in IGNORE:
                            view[k] = view[k].cuda(non_blocking=True)
                preds = load_preds(args.arch, prefix, nv, H, W)
                row = {"set": it}
                row.update(metric_row(batch, preds, nv))
                row["scene"] = str(batch[0]["instance"][0])
                rows.append(row)
                del preds
                torch.cuda.empty_cache()
            del batches
            torch.cuda.empty_cache()
        mean = {}
        for m in METRICS:
            vals = [
                r[m] for r in rows if r.get(m) is not None and np.isfinite(r[m])
            ]
            if vals:
                mean[m] = float(np.mean(vals))
        per_view[str(nv)] = {
            "sets": len(rows),
            "mean": mean,
            "rows": rows,
        }
        print(
            f"  {nv} views done: AUC@5 "
            f"{mean.get('pose_auc_5', float('nan')):.2f}"
            f" depth {mean.get('depth_abs_rel', float('nan')):.4f}"
            f" pointmaps {mean.get('pointmaps_abs_rel', float('nan')):.4f}",
            flush=True,
        )
    final = {}
    for m in METRICS:
        vals = [d["mean"][m] for d in per_view.values() if m in d["mean"]]
        if vals:
            final[m] = float(np.mean(vals))
    result = {
        "arch": args.arch,
        "gguf": args.gguf,
        "resolution": args.resolution,
        "views": views,
        "sets_per_pair": args.sets_per_pair,
        "max_sets": args.max_sets,
        "final": final,
        "per_view": per_view,
        "kstop": None,
        "elapsed_s": time.time() - t0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(
        json.dumps(
            {
                "arch": args.arch,
                "gguf": Path(args.gguf).name,
                "final": {k: round(v, 5) for k, v in final.items()},
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
