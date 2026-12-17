#!/usr/bin/env python3
"""Root-cause controls for MapAnything's low multi-view metrics (images-only).

The official protocol (`bench_multiview_fleet.py` / `bench_multiview_torch.py`)
evaluates every model from images only.  This diagnostic runs the official
PyTorch MapAnything forward on the same ETH3D WAI frames and isolates four
questions (raw results: `benchmarks/results/fleet/mapanything_rootcause.json`):

  1. geometry-input encoders (ray/depth/camera embeddings): are they active in
     images-only mode?  Compares the HF `from_pretrained` geometric probs
     (all 1.0) against the official `model/task=images_only` probs (all 0).
     With no geometric keys in the views, both must be identical.
  2. view count on PAIRED frames: samples 3 nested random walks of length 16
     per scene (11 scenes with >=16 frames; seed 777 + walk offset) and
     evaluates prefixes 2/4/8/16.  The landed 50-set sweep draws an
     independent walk for every view count, so its 2->16 differences mix
     view count with set difficulty.
  3. optional GT calibration (ray_directions_cam; official `calibrated_sfm`
     geometric config): does enabling the ray encoder change accuracy?
  4. multi-view context / order sensitivity: first-k-view metrics from a
     16-view forward vs a standalone k-view forward; reverse / shuffled
     order; pairwise (view0, view_i) forwards; and per-view errors.

Usage (CUDA-torch env, e.g. ~/anaconda3/envs/python3.13/bin/python):
  python3 scripts/diag_mapanything_multiview.py \
      --out benchmarks/results/fleet/mapanything_rootcause.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

if not hasattr(np.linalg, "linalg"):
    # upstream mapanything/utils/metrics.py align() still spells the private
    # np.linalg.linalg alias, removed on numpy >= 2.3; runtime shim only.
    np.linalg.linalg = np.linalg

CPP = Path(__file__).resolve().parent.parent
for _p in (
    CPP / "scripts",
    CPP / "third_party" / "mapanything-src",
    CPP / "third_party" / "vggt-omega-src",
    CPP / "third_party" / "mapanything-src" / "benchmarking" / "dense_n_view",
):
    sys.path.insert(0, str(_p))

import bench_multiview_torch as bmt  # noqa: E402
from mapanything.datasets.base.easy_dataset import ResizedDataset  # noqa: E402
from mapanything.datasets.wai.eth3d import ETH3DWAI  # noqa: E402
from mapanything.models.mapanything.model import MapAnything  # noqa: E402
from mapanything.utils.metrics import (  # noqa: E402
    l2_distance_of_unit_ray_directions_to_angular_error,
    m_rel_ae,
)

MEAN = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
ROW_KEYS = (
    "pose_auc_5", "pose_auc_1", "pose_ate_rmse", "pointmaps_abs_rel",
    "depth_abs_rel", "rot_err_deg", "center_err", "ray_dirs_err_deg",
    "metric_scale_abs_rel",
)
PAIR_SCENES = {"delivery_area", "playground", "relief_2", "terrace"}


def make_loader(root, meta, nv, scenes, walks=1):
    base = ETH3DWAI(
        resolution=(518, 336), principal_point_centered=False, seed=777,
        transform="imgnorm", data_norm_type="identity", ROOT=root,
        dataset_metadata_dir=meta, variable_num_views=False, num_views=nv,
        covisibility_thres=0.025,
    )
    base.scenes = list(scenes)
    base.num_of_scenes = len(base.scenes)
    ds = ResizedDataset(walks * len(scenes), base)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=1, shuffle=False, num_workers=2)
    loader.dataset.set_epoch(0)
    return loader


def make_single_scene_walks(root, meta, scene, walks=3):
    base = ETH3DWAI(
        resolution=(518, 336), principal_point_centered=False, seed=777,
        transform="imgnorm", data_norm_type="identity", ROOT=root,
        dataset_metadata_dir=meta, variable_num_views=False, num_views=16,
        covisibility_thres=0.025,
    )
    base.scenes = [scene]
    base.num_of_scenes = 1
    ds = ResizedDataset(walks, base)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=1, shuffle=False, num_workers=2)
    loader.dataset.set_epoch(0)
    return loader


def prep_batch(raw):
    batch = list(raw)
    for view in batch:
        view["idx"] = view["idx"][2:]
    for view in batch:
        for k in list(view.keys()):
            if k not in bmt.IGNORE:
                view[k] = view[k].cuda(non_blocking=True)
    return batch


def forward(model, batch, rays=False):
    imgs = torch.stack([v["img"] for v in batch], dim=1).cuda()
    imgs = (imgs - MEAN) / STD
    S = imgs.shape[1]
    views = []
    for v in range(S):
        d = {"img": imgs[:, v], "data_norm_type": ["dinov2"]}
        if rays:
            d["ray_directions_cam"] = batch[v]["ray_directions_cam"]
        views.append(d)
    res = model(views)
    keys = ("pts3d", "pts3d_cam", "ray_directions", "depth_along_ray",
            "cam_trans", "cam_quats", "conf", "metric_scaling_factor")
    return [{k: res[v][k] for k in keys} for v in range(S)]


def set_geom(model, overall, dropout, ray, depth, cam):
    model.geometric_input_config.update(dict(
        overall_prob=overall, dropout_prob=dropout, ray_dirs_prob=ray,
        depth_prob=depth, cam_prob=cam, sparse_depth_prob=0.0,
        depth_scale_norm_all_prob=0.0, pose_scale_norm_all_prob=0.0))


def per_view_stats(batch, preds, nv):
    gt_info, pr_info, valid_masks = bmt.get_all_info_for_metric_computation(
        batch, preds)
    pm, dep, ray, rot, trans = [], [], [], [], []
    for v in range(nv):
        vm = valid_masks[v][0].numpy()
        pm.append(float(m_rel_ae(
            gt_info["pts3d"][v][0].numpy(),
            pr_info["pts3d"][v][0].numpy(), vm)))
        dep.append(float(m_rel_ae(
            gt_info["z_depths"][v][0].numpy(),
            pr_info["z_depths"][v][0].numpy(), vm)))
        l2 = torch.norm(
            gt_info["ray_directions"][v][0] - pr_info["ray_directions"][v][0],
            dim=-1)
        ray.append(float(
            l2_distance_of_unit_ray_directions_to_angular_error(l2).mean()))
        Rp = pr_info["poses"][v][0][:3, :3]
        Rg = gt_info["poses"][v][0][:3, :3]
        tr = (Rp.transpose(0, 1) @ Rg).trace().clamp(-1, 3)
        rot.append(float(torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))))
        tp = pr_info["poses"][v][0][:3, 3]
        tg = gt_info["poses"][v][0][:3, 3]
        den = tp.norm() * tg.norm()
        if float(den) > 1e-12:
            trans.append(float(torch.rad2deg(
                torch.arccos((tp @ tg / den).clamp(-1, 1)))))
        else:
            trans.append(0.0 if float(tp.norm()) < 1e-6 else 180.0)
    return {"pointmaps_abs_rel": pm, "depth_abs_rel": dep,
            "ray_dirs_err_deg": ray, "rot_err_deg": rot,
            "center_angle_deg": trans}


def summarize(rows):
    out = {}
    for m in ROW_KEYS:
        vals = [r[m] for r in rows if r.get(m) is not None]
        if vals:
            out[m] = float(np.mean(vals))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-root",
        default=str(CPP / "data" / "map-anything-benchmarking" / "eth3d_extracted"))
    ap.add_argument(
        "--metadata-dir",
        default=str(CPP / "data" / "map-anything-benchmarking" / "metadata"))
    ap.add_argument("--out", default=str(
        CPP / "benchmarks" / "results" / "fleet" / "mapanything_rootcause.json"))
    args = ap.parse_args()

    torch.manual_seed(777)
    np.random.seed(777)
    counts = bmt.scene_frame_counts(Path(args.data_root))
    scenes16 = [s for s in sorted(counts) if counts[s] >= 16]
    model = MapAnything.from_pretrained(
        str(CPP / "models" / "pytorch" / "mapanything")).cuda().eval()
    orig_cfg = dict(model.geometric_input_config)
    result = {
        "model": "MapAnything from_pretrained(models/pytorch/mapanything)",
        "protocol": {
            "dataset": "ETH3DWAI official test sampler, seed 777, covisibility 0.025",
            "resolution": "518x336 (518_1_52_ar, official dense_n_view config)",
            "scenes_16v": scenes16,
            "views": [2, 4, 8, 16],
            "nested_walks_per_scene": 3,
            "order_shuffle_seed": 123,
        },
        "checks": {},
        "controls_16v": {"scenes": {}},
        "nested_prefix": {"scenes": {}},
    }

    loader16 = make_loader(args.data_root, args.metadata_dir, 16, scenes16)
    with torch.no_grad():
        for raw in loader16:
            batch = prep_batch(raw)
            label = str(batch[0]["label"][0])
            rec = {}

            # 1. images-only forward (HF config probs 1.0, missing keys force
            #    every geometric mask False) + official images_only check
            #    (probs 0.0) on the first scene.
            preds16 = forward(model, batch)
            rec["images_only"] = bmt.metric_row(batch, preds16, 16)
            rec["per_view"] = per_view_stats(batch, preds16, 16)
            if not result["checks"].get("images_only_config"):
                set_geom(model, 0.0, 1.0, 0.0, 0.0, 0.0)
                p0 = forward(model, batch)
                d = max(
                    float((a[k] - b[k]).abs().max())
                    for a, b in zip(preds16, p0)
                    for k in ("pts3d", "pts3d_cam", "ray_directions",
                              "depth_along_ray", "cam_trans", "cam_quats",
                              "metric_scaling_factor"))
                result["checks"]["images_only_config"] = {
                    "scene": label,
                    "what": "max |HF config probs=1 (missing keys) - official images_only probs=0|",
                    "max_abs_diff": d,
                }
                set_geom(model, orig_cfg["overall_prob"],
                         orig_cfg["dropout_prob"], orig_cfg["ray_dirs_prob"],
                         orig_cfg["depth_prob"], orig_cfg["cam_prob"])

            # 2. GT ray directions as optional geometric input (official
            #    calibrated_sfm probs: overall=1, dropout=0, ray=1, depth/cam=0)
            set_geom(model, 1.0, 0.0, 1.0, 0.0, 0.0)
            rec["rays16"] = bmt.metric_row(batch, forward(model, batch, rays=True), 16)
            rec["rays2"] = bmt.metric_row(
                batch[:2], forward(model, batch[:2], rays=True), 2)
            set_geom(model, orig_cfg["overall_prob"], orig_cfg["dropout_prob"],
                     orig_cfg["ray_dirs_prob"], orig_cfg["depth_prob"],
                     orig_cfg["cam_prob"])

            # 3. multi-view context: first k views of the 16-view forward vs
            #    a standalone k-view forward on the same prefix frames
            for k in (2, 4, 8):
                rec[f"ctx{k}"] = bmt.metric_row(batch[:k], preds16[:k], k)
                rec[f"images_only{k}"] = bmt.metric_row(
                    batch[:k], forward(model, batch[:k]), k)

            # 4. order perturbations on the same 16 frames
            breverse = batch[::-1]
            rec["reverse16"] = bmt.metric_row(
                breverse, forward(model, breverse), 16)
            perm = np.random.default_rng(123).permutation(16).tolist()
            bshuf = [batch[i] for i in perm]
            rec["shuffle16"] = bmt.metric_row(bshuf, forward(model, bshuf), 16)

            # 5. pairwise forwards (view0, view_i) on selected scenes
            if label in PAIR_SCENES:
                pair_rows = []
                for j in range(1, 16):
                    b2 = [batch[0], batch[j]]
                    pair_rows.append(bmt.metric_row(b2, forward(model, b2), 2))
                rec["pairs_from_view0_mean"] = summarize(pair_rows)

            result["controls_16v"]["scenes"][label] = rec
            print(f"controls {label}: auc={rec['images_only']['pose_auc_5']:.1f} "
                  f"rays={rec['rays16']['pose_auc_5']:.1f}", flush=True)

        # 6. paired nested-prefix walks (3 walks x 11 scenes)
        for sc in scenes16:
            result["nested_prefix"]["scenes"][sc] = {}
            loader = make_single_scene_walks(
                args.data_root, args.metadata_dir, sc, walks=3)
            for wi, raw in enumerate(loader):
                batch = prep_batch(raw)
                wr = {}
                for k in (2, 4, 8, 16):
                    pr = forward(model, batch[:k])
                    row = bmt.metric_row(batch[:k], pr, k)
                    wr[str(k)] = {m: row[m] for m in ROW_KEYS}
                result["nested_prefix"]["scenes"][sc][str(wi)] = wr
                print(f"nested {sc} walk{wi}: "
                      + " ".join(f"{k}v={wr[str(k)]['pose_auc_5']:.1f}"
                                 for k in (2, 4, 8, 16)), flush=True)

    # aggregate means
    ctrl = result["controls_16v"]["scenes"]
    result["controls_16v"]["means"] = summarize(
        [v["images_only"] for v in ctrl.values()])
    for key in ("rays16", "rays2", "reverse16", "shuffle16", "ctx2", "ctx4", "ctx8",
                "images_only2", "images_only4", "images_only8"):
        result["controls_16v"][f"means_{key}"] = summarize(
            [v[key] for v in ctrl.values()])
    result["controls_16v"]["means_pairs_from_view0"] = summarize(
        [v["pairs_from_view0_mean"] for v in ctrl.values()
         if "pairs_from_view0_mean" in v])
    nested_rows = {
        k: [w[k] for sc in result["nested_prefix"]["scenes"].values()
            for w in sc.values()]
        for k in ("2", "4", "8", "16")
    }
    result["nested_prefix"]["means"] = {
        k: summarize(rows) for k, rows in nested_rows.items()}
    result["nested_prefix"]["n_walks"] = len(nested_rows["16"])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print("wrote", out)
    for line in (
        "16v images_only: " + json.dumps(result["controls_16v"]["means"]),
        "16v rays: " + json.dumps(result["controls_16v"]["means_rays16"]),
        "nested means: " + json.dumps(result["nested_prefix"]["means"]),
    ):
        print(line)


if __name__ == "__main__":
    main()
