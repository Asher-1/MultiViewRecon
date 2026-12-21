# Fleet comparison — TDX-style ETH3D multi-view accuracy vs speed

Accuracy = **TDX-style ETH3D multi-view, default arm (2026-12-21 protocol)** (official MapAnything ETH3DWAI random-walk sampler, seed 777, covisibility 0.025): views 2 / 4 / 8 / 16, one set per (scene, count) pair = **50 sets** (13/13/13/11 sets per view count), 512x336 for patch-16 models (vggt-omega / pi4) and 518x336 for patch-14 models (pi3x / mapanything / pi3 / vggt-1b), equal weight per view count. **MapAnything and Pi3X are multimodal unified architectures, so their default arm feeds every available official ETH3D geometric prior natively in C++** — MapAnything: rays + depth_along_ray + camera poses (quats/trans) + metric scale; Pi3X: pixel intrinsics + z-depth + camera poses. The other five fleet models have no prior input path and remain images-only. The images-only arms for MapAnything / Pi3X are kept as an explicit ablation below. Landed inputs: `results/fleet/multiview/*.json` from `scripts/bench_multiview_fleet.py` (C++ f16 and shipped K tier through each model's `--bin-list` CLI, same official metric code); official PyTorch all-prior counterparts (same 50 sets) are in `results/fleet/multiview_torch_{mapanything,pi3x}_all.json`. Speed = steady-state P50 latency (S=2 square inputs, RTX 4090, desktop load present), from `benchmarks/bench_latency.py` and the per-model `bench_torch_*.py` harnesses; prior-mode C++ latency is reported separately when landed. Nothing here is hand-typed.

Why multi-view replaces the 130-set 2-view slice as the headline accuracy ranking: these are N-view models, and the official MapAnything dense-N-view benchmark sweeps view counts 2..100 with this exact sampler (`bash_scripts/benchmark/dense_n_view/*.sh`); a single 2-view slice cannot show how a model behaves as views grow (the per-view table and `multiview_views_vs_metrics.png` below show the curves); each view count draws its OWN random walk per scene (the official dense_n_view protocol is not a nested-prefix sweep), so the curves mix view count with set difficulty. The 130-set 2-view protocol stays landed under `results/<model>/` as the C++<->torch parity evidence (table further down).

## Fairness rules

- **Same sampler/sets for every model**: the ETH3DWAI random-walk sampler is deterministic (seed 777 + per-index seed offset); every model's JSON was checked to carry the same per-view scene/first-frame list (row-for-row identical sets).
- **Resolution convention**: official dense_n_view configs — patch-16 models 512x336 (512_1_52_ar), patch-14 models 518x336 (518_1_52_ar). The same convention the per-model 130-set tables already use.
- **View counts & aggregation**: 2/4/8/16 views, 1 set per (scene, count) pair (scenes with >= n views; 13/13/13/11 sets; 16-view drops meadow/pipes), mean inside a view count then equal weight per view count (the paper's multi-view aggregation). The view-count sets are independent walks, not nested prefixes; a paired nested-prefix control for MapAnything (33 walks) is in `results/fleet/mapanything_rootcause.json` / `results/fleet/README.md`. The panel stops at 16 views because the reference CLI has no chunked schedule and the un-chunked graph exceeds the 24 GB RTX 4090 at 24/32 views; `scripts/bench_multiview_fleet.py --views` accepts larger counts on larger cards.
- **Dust3r**: pair-wise model (CLI rejects S>2), so it has no multi-view accuracy point or curve; its latency / size stay in the speed table and its legacy 2-view accuracy is kept only in the parity table.
- **Prior capability / default arm**: mapanything and pi3x officially accept multimodal geometric conditions, so their default comparison arm feeds ALL available official ETH3D GT priors (see capability matrix below) through the C++ native prior branches; vggt-omega, pi4, pi3, vggt-1b and pair-wise dust3r have no prior input path and stay images-only. The images-only arms of mapanything / pi3x and the official PyTorch two-sided parity controls are reported in the prior section and ablation table; the prior arms are oracle-prior (GT inputs) and are explicitly labelled, not disguised as same-input.
- **metric_scale_abs_rel** is a real metric only for pi4 / pi3x / mapanything (real metric-scale heads); the other reference rows carry the arbitrary avg-dis norm-factor proxy.

## Accuracy — TDX-style ETH3D multi-view, default arm (C++ f16 / shipped K tier)

Default arm: mapanything = all available official priors (rays + depth_along_ray + camera poses + metric scale); pi3x = all available official priors (intrinsics + z-depth + camera poses); the other five models are images-only (no prior interface). Each cell is `f16 / K tier` (tier names in the footnote); `— (pairwise only)` marks dust3r (S=2 only).

| Model | pointmaps | z_depth | ATE | AUC@5 | rot° | metric_scale |
|---|---|---|---|---|---|---|
| vggt-omega | 0.0252 / 0.0267 | 0.0165 / 0.0166 | 0.0075 / 0.0088 | 82.7 / 78.1 | 0.618 / 0.832 | 0.7694 / 0.7686 |
| pi4 | 0.0302 / 0.0301 | 0.0230 / 0.0228 | 0.0102 / 0.0101 | 76.6 / 76.6 | 0.782 / 0.783 | 0.2024 / 0.2032 |
| pi3x | 0.0117 / 0.0128 | 0.0062 / 0.0064 | 0.0043 / 0.0050 | 88.5 / 86.6 | 0.407 / 0.481 | 0.2165 / 0.2187 |
| mapanything | 0.0489 / 0.0489 | 0.0433 / 0.0435 | 0.0092 / 0.0088 | 98.3 / 97.7 | 0.236 / 0.290 | 0.0357 / 0.0356 |
| pi3 | 0.0558 / 0.0558 | 0.0448 / 0.0411 | 0.0290 / 0.0266 | 61.8 / 58.7 | 1.020 / 1.004 | 0.7348 / 0.7365 |
| vggt-1b | 0.0436 / 0.0440 | 0.0365 / 0.0370 | 0.0196 / 0.0200 | 61.0 / 60.4 | 1.288 / 1.309 | 0.7856 / 0.7858 |
| dust3r | — (pairwise only) | — (pairwise only) | — (pairwise only) | — (pairwise only) | — (pairwise only) | — (pairwise only) |

Tier names: vggt-omega=q6_K, pi4=q8_0, pi3x=q6_K, mapanything=q5_K, pi3=q5_K, vggt-1b=q8_0, dust3r=q6_K.

### Per-view sweep (f16; 2 → 4 → 8 → 16 views)

| Model | AUC@5 | ATE RMSE | pointmaps AbsRel |
|---|---|---|---|
| vggt-omega | 83.1 → 88.2 → 80.3 → 79.0 | 0.0048 → 0.0065 → 0.0099 → 0.0087 | 0.0257 → 0.0235 → 0.0238 → 0.0279 |
| pi4 | 76.9 → 74.6 → 75.9 → 79.1 | 0.0083 → 0.0130 → 0.0092 → 0.0102 | 0.0361 → 0.0348 → 0.0239 → 0.0259 |
| pi3x | 87.7 → 89.2 → 87.9 → 89.3 | 0.0024 → 0.0038 → 0.0053 → 0.0059 | 0.0100 → 0.0114 → 0.0119 → 0.0136 |
| mapanything | 100.0 → 99.7 → 97.7 → 95.6 | 0.0077 → 0.0096 → 0.0107 → 0.0088 | 0.0480 → 0.0487 → 0.0516 → 0.0473 |
| pi3 | 58.5 → 70.0 → 56.9 → 61.9 | 0.0254 → 0.0257 → 0.0335 → 0.0315 | 0.0555 → 0.0540 → 0.0552 → 0.0585 |
| vggt-1b | 63.1 → 73.8 → 57.2 → 50.0 | 0.0102 → 0.0155 → 0.0221 → 0.0307 | 0.0406 → 0.0362 → 0.0399 → 0.0577 |
| dust3r | — (pairwise only) | — | — |

## Images-only same-input ablation (C++ f16 / shipped K tier)

All seven models on images alone — the previous headline condition; mapanything / pi3x images-only arms are the explicit ablation for the default all-priors arms above.

| Model | pointmaps | z_depth | ATE | AUC@5 | rot° | metric_scale |
|---|---|---|---|---|---|---|
| vggt-omega | 0.0252 / 0.0267 | 0.0165 / 0.0166 | 0.0075 / 0.0088 | 82.7 / 78.1 | 0.618 / 0.832 | 0.7694 / 0.7686 |
| pi4 | 0.0302 / 0.0301 | 0.0230 / 0.0228 | 0.0102 / 0.0101 | 76.6 / 76.6 | 0.782 / 0.783 | 0.2024 / 0.2032 |
| pi3x | 0.0354 / 0.0353 | 0.0290 / 0.0287 | 0.0152 / 0.0149 | 71.3 / 70.2 | 0.716 / 0.792 | 0.2567 / 0.2580 |
| mapanything | 0.0560 / 0.0571 | 0.0458 / 0.0470 | 0.0235 / 0.0243 | 55.4 / 53.7 | 1.267 / 1.314 | 0.1631 / 0.1629 |
| pi3 | 0.0558 / 0.0558 | 0.0448 / 0.0411 | 0.0290 / 0.0266 | 61.8 / 58.7 | 1.020 / 1.004 | 0.7348 / 0.7365 |
| vggt-1b | 0.0436 / 0.0440 | 0.0365 / 0.0370 | 0.0196 / 0.0200 | 61.0 / 60.4 | 1.288 / 1.309 | 0.7856 / 0.7858 |
| dust3r | — (pairwise only) | — (pairwise only) | — (pairwise only) | — (pairwise only) | — (pairwise only) | — (pairwise only) |

Images-only per-view sweep (f16; 2 → 4 → 8 → 16 views):

| Model | AUC@5 | ATE RMSE | pointmaps AbsRel |
|---|---|---|---|
| vggt-omega | 83.1 → 88.2 → 80.3 → 79.0 | 0.0048 → 0.0065 → 0.0099 → 0.0087 | 0.0257 → 0.0235 → 0.0238 → 0.0279 |
| pi4 | 76.9 → 74.6 → 75.9 → 79.1 | 0.0083 → 0.0130 → 0.0092 → 0.0102 | 0.0361 → 0.0348 → 0.0239 → 0.0259 |
| pi3x | 67.7 → 77.2 → 69.6 → 70.6 | 0.0119 → 0.0153 → 0.0154 → 0.0184 | 0.0384 → 0.0365 → 0.0304 → 0.0364 |
| mapanything | 56.9 → 61.5 → 56.5 → 46.8 | 0.0066 → 0.0199 → 0.0288 → 0.0387 | 0.0497 → 0.0549 → 0.0580 → 0.0616 |
| pi3 | 58.5 → 70.0 → 56.9 → 61.9 | 0.0254 → 0.0257 → 0.0335 → 0.0315 | 0.0555 → 0.0540 → 0.0552 → 0.0585 |
| vggt-1b | 63.1 → 73.8 → 57.2 → 50.0 | 0.0102 → 0.0155 → 0.0221 → 0.0307 | 0.0406 → 0.0362 → 0.0399 → 0.0577 |
| dust3r | — (pairwise only) | — | — |

## Multimodal prior arms — default all-priors (C++ native vs official PyTorch)

| Model | Official optional geometric modalities | C++ integration | Default comparison arm |
|---|---|---|---|
| mapanything | camera calibration (intrinsics→rays), depth (`depth_along_ray` / `depth_z`), camera poses (quats/trans), metric-scale flags | native optional branches in GGUF graph + CLI + C ABI v2 | ALL available ETH3D GT priors: rays + depth_along_ray + camera pose quats/trans + metric scale |
| pi3x | calibration (`intrinsics` / rays), z-depth maps, camera poses | native optional branches in GGUF graph + CLI + C ABI v2 | ALL available ETH3D GT priors: pixel intrinsics + z-depth + camera poses |
| vggt-omega / pi4 / pi3 / vggt-1b / dust3r | no official geometric-prior input path | n.a. | images-only |

Both prior-capable models are integrated natively in C++: the converters keep every official geometric-encoder tensor (mapanything `ray_dirs_encoder`, `depth_encoder`, `depth_scale_encoder`, `cam_rot_encoder`, `cam_trans_encoder`, `cam_trans_scale_encoder`, `fusion_norm_layer`; pi3x `ray_embed`, `depth_encoder`, `depth_emb`, `pose_inject_blk`). `RuntimeOptions::geom_priors` selects the graph branches at build time; with 0 the images-only graph and latency are unchanged. The CLI adds `--rays/--intrinsics/--depth/--depth-z/--poses/--pose-quats/--pose-trans/--is-metric-scale` plus `--bin-list` `key=value` tokens; the C ABI adds `mapggml_prior_inputs` and `mapggml_run_frames_priors` / `mapggml_run_images_priors` (ABI v2).

| Model | arm | pointmaps | z_depth | ATE | AUC@5 | rot° | metric_scale |
|---|---|---|---|---|---|---|---|
| mapanything | C++ f16 — all priors | 0.0489 | 0.0433 | 0.0092 | 98.3 | 0.236 | 0.0357 |
| mapanything | C++ q5_K — all priors | 0.0489 | 0.0435 | 0.0088 | 97.7 | 0.290 | 0.0356 |
| mapanything | C++ f16 — images-only ablation | 0.0560 | 0.0458 | 0.0235 | 55.4 | 1.267 | 0.1631 |
| mapanything | C++ q5_K — images-only ablation | 0.0571 | 0.0470 | 0.0243 | 53.7 | 1.314 | 0.1629 |
| mapanything | official torch — all priors | 0.0489 | 0.0433 | 0.0093 | 98.3 | 0.236 | 0.0366 |
| mapanything | official torch — images-only | 0.0561 | 0.0459 | 0.0236 | 55.4 | 1.271 | 0.1635 |
| pi3x | C++ f16 — all priors | 0.0117 | 0.0062 | 0.0043 | 88.5 | 0.407 | 0.2165 |
| pi3x | C++ q6_K — all priors | 0.0128 | 0.0064 | 0.0050 | 86.6 | 0.481 | 0.2187 |
| pi3x | C++ f16 — images-only ablation | 0.0354 | 0.0290 | 0.0152 | 71.3 | 0.716 | 0.2567 |
| pi3x | C++ q6_K — images-only ablation | 0.0353 | 0.0287 | 0.0149 | 70.2 | 0.792 | 0.2580 |
| pi3x | official torch — all priors | 0.0115 | 0.0062 | 0.0043 | 88.6 | 0.409 | 0.2158 |
| pi3x | official torch — images-only | 0.0356 | 0.0291 | 0.0151 | 71.7 | 0.716 | 0.2569 |

Per-view sweep (2 → 4 → 8 → 16 views; default all-priors vs images-only ablation):

| Model | arm | AUC@5 | ATE RMSE | pointmaps AbsRel |
|---|---|---|---|---|
| mapanything | C++ f16 — all priors | 100.0 → 99.7 → 97.7 → 95.6 | 0.0077 → 0.0096 → 0.0107 → 0.0088 | 0.0480 → 0.0487 → 0.0516 → 0.0473 |
| mapanything | C++ f16 — images-only ablation | 56.9 → 61.5 → 56.5 → 46.8 | 0.0066 → 0.0199 → 0.0288 → 0.0387 | 0.0497 → 0.0549 → 0.0580 → 0.0616 |
| mapanything | official torch — all priors | 100.0 → 99.7 → 97.7 → 95.5 | 0.0078 → 0.0097 → 0.0108 → 0.0090 | 0.0480 → 0.0486 → 0.0516 → 0.0474 |
| mapanything | official torch — images-only | 56.9 → 61.5 → 56.5 → 46.5 | 0.0068 → 0.0199 → 0.0289 → 0.0390 | 0.0497 → 0.0549 → 0.0581 → 0.0618 |
| pi3x | C++ f16 — all priors | 87.7 → 89.2 → 87.9 → 89.3 | 0.0024 → 0.0038 → 0.0053 → 0.0059 | 0.0100 → 0.0114 → 0.0119 → 0.0136 |
| pi3x | C++ f16 — images-only ablation | 67.7 → 77.2 → 69.6 → 70.6 | 0.0119 → 0.0153 → 0.0154 → 0.0184 | 0.0384 → 0.0365 → 0.0304 → 0.0364 |
| pi3x | official torch — all priors | 87.7 → 89.5 → 87.6 → 89.4 | 0.0023 → 0.0037 → 0.0054 → 0.0057 | 0.0097 → 0.0113 → 0.0117 → 0.0132 |
| pi3x | official torch — images-only | 69.2 → 77.4 → 69.9 → 70.3 | 0.0116 → 0.0150 → 0.0154 → 0.0185 | 0.0386 → 0.0367 → 0.0308 → 0.0365 |

- **mapanything** paired per-set wins (torch all-priors better than torch images-only, same 50 sets): pointmaps_abs_rel 22/50, z_depth_abs_rel 21/50, pose_ate_rmse 36/50, pose_auc_5 49/50.
- **pi3x** paired per-set wins (torch all-priors better than torch images-only, same 50 sets): pointmaps_abs_rel 49/50, z_depth_abs_rel 50/50, pose_ate_rmse 41/50, pose_auc_5 31/50.

C++ vs official PyTorch all-priors parity (f16 final metric relative difference):

| Model | pointmaps | z_depth | ATE | AUC@5 | rot° | metric_scale |
|---|---|---|---|---|---|---|
| mapanything | 0.0001 | 0.0004 | 0.0095 | 0.0000 | 0.0008 | 0.0255 |
| pi3x | 0.0187 | 0.0070 | 0.0090 | 0.0005 | 0.0047 | 0.0033 |

Notes on the C++ multimodal implementation and output contract:
- MapAnything default prior inputs are the official forward keys from the ETH3D batch: `ray_directions_cam`, `depth_along_ray`, `camera_pose_quats/trans`, `is_metric_scale=true`. Pi3X default inputs: `camera_intrinsics` (pixel K), `depthmap` z-depth (official `depths`; z-depth = depth_along_ray * ray_z, so `depth_along_ray` is NOT the pi3x `depths` input), `camera_pose` 4x4 c2w.
- mapanything `.local_points.bin` now follows the official pi3-family contract = metric camera-frame `pts3d_cam = ray_directions * depth_along_ray`; `.depth.bin` = camera-frame z (`depth_z`). Extra official outputs are written explicitly: `.ray_directions.bin`, `.depth_along_ray.bin`, `.depth_z.bin`, `.intrinsics.bin` (recovered pixel K), `.non_ambiguous_mask.bin` (binary >0.5), `.non_ambiguous_mask_logits.bin`; `.mask.bin` remains the sigmoid probability. pi3x writes `.ray_directions.bin`, `.depth.bin` (camera z), `.depth_along_ray.bin`, `.depth_z.bin` alongside the existing `.local_points/.points/.conf/.pose/.pose_raw/.scale` files.
- Prior-mode parity is gated across CPU/CUDA/Vulkan and shipped tiers by `scripts/test_multimodal_parity.py` (official PyTorch reference vs C++ CLI on identical frames/prior files). The historical calibration-only (GT intrinsics) PyTorch arms from earlier on 2026-12-21 remain in `multiview_torch_{mapanything,pi3x}_intrinsics.json` as superseded evidence.
- MapAnything images-only note: its low images-only multi-view numbers are the checkpoint's images-only behaviour, not a harness/CLI/metric bug (C++ f16 and official PyTorch agree per set at 2/4/8/16 views). Ray/depth/camera INPUT embeddings are inactive in the images-only ablation; the default all-priors arm above feeds every official prior natively in C++ (and is reproduced by the official PyTorch wrapper on all 50 sets).

### Legacy 130-set 2-view protocol (C++<->torch parity; NOT the accuracy ranking)

Keep this table as the parity audit of the 130-set 2-view official MapAnything slice (`bench_official_eth3d.py`, seed 777, 2 views, 130 sets = 10 per scene). It is the protocol the gate/parity tables use; it is not used for ranking above.

| Model | pointmaps torch | f16 | K tier | z_depth torch | f16 | K tier | ATE torch | f16 | K tier | AUC@5 torch | f16 | K tier |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vggt-omega | 0.0302 | 0.0301 | 0.0303 | 0.0209 | 0.0209 | 0.0208 | 0.0066 | 0.0066 | 0.0066 | 78.2 | 78.3 | 77.4 (q6_K) |
| pi4 | 0.0483 | 0.0481 | 0.0479 | 0.0371 | 0.0368 | 0.0367 | 0.0119 | 0.0118 | 0.0118 | 63.8 | 63.7 | 63.8 (q8_0) |
| pi3x | 0.0533 | 0.0535 | 0.0536 | 0.0369 | 0.0369 | 0.0369 | 0.0162 | 0.0163 | 0.0162 | 66.9 | 66.5 | 65.8 (q6_K) |
| mapanything | 0.0553 | 0.0552 | 0.0559 | 0.0469 | 0.0469 | 0.0477 | 0.0124 | 0.0124 | 0.0126 | 57.4 | 57.5 | 55.7 (q5_K) |
| pi3 | 0.0721 | 0.0695 | 0.0660 | 0.0511 | 0.0507 | 0.0517 | 0.0192 | 0.0184 | 0.0156 | 52.5 | 52.5 | 50.5 (q5_K) |
| vggt-1b | 0.0718 | 0.0716 | 0.0729 | 0.0510 | 0.0509 | 0.0512 | 0.0235 | 0.0234 | 0.0240 | 62.9 | 63.7 | 63.1 (q8_0) |
| dust3r | 0.1008 | 0.1009 | 0.1011 | 0.1033 | 0.1033 | 0.1030 | 0.0509 | 0.0510 | 0.0507 | 7.7 | 7.4 | 8.0 (q6_K) |

## Speed (ms, P50; speedup = torch fp32 CUDA / cpp)

| Model | shape | torch fp32 CUDA | CUDA f16 | CUDA K tier | Vulkan f16 | Vulkan K tier | CPU f16 | CPU q8_0 | CUDA f16 speedup | CUDA K speedup | Vulkan f16 speedup | CUDA/Vulkan latency | CPU latency |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vggt-omega | 512x512 | 64.9 | 111.5 | 78.6 | 96.2 | 96.0 | 7087.1 | 7370.7 | 0.58x | 0.82x | 0.67x | 2026-11-27 | 2026-11-28 |
| pi4 | 512x512 | 183.7 | 171.5 | 171.0 | 189.9 | 187.7 | 14632.5 | 14827.4 | 1.07x | 1.07x | 0.97x | 2026-11-27 | 2026-11-28 |
| pi3x | 518x518 | 290.9 | 265.5 | 216.4 | 255.3 | 256.3 | 13090.1 | 12618.2 | 1.10x | 1.34x | 1.14x | 2026-11-27 | 2026-11-28 |
| mapanything | 518x518 | 247.8 | 206.8 | 133.7 | 195.9 | 198.2 | 11473.2 | 11535.1 | 1.20x | 1.85x | 1.26x | 2026-11-28 | 2026-11-28 |
| pi3 | 518x518 | 238.4 | 175.6 | 119.4 | 122.9 | 123.4 | 9145.3 | 9683.5 | 1.36x | 2.00x | 1.94x | 2026-11-27 | 2026-11-28 |
| vggt-1b | 518x518 | 293.6 | 235.9 | 179.6 | 207.1 | 200.5 | 12726.4 | 13341.3 | 1.24x | 1.64x | 1.42x | 2026-11-27 | 2026-11-28 |
| dust3r | 512x512 | 132.9 | 89.7 | 79.5 | 78.5 | 81.1 | 4185.6 | 4117.4 | 1.48x | 1.67x | 1.69x | 2026-11-27 | 2026-11-28 |

Notes: each model ships f16 + q8_0 plus at most ONE measured K tier (q6_K for omega/pi3x/dust3r, q5_K for pi3/mapanything; FLEET_QUANT_CONFIRMATION.md). pi4 and vggt-1b ship no K tier, so their K-tier column carries the shipped q8_0. The f32 GGUF of every model was retired on 2026-11-28 (f16 is the accuracy tier). MoGe-2 / MoGe-3 (monocular, S=1, official MoGe harness) are outside this seven-model multi-view comparison — see models/MODEL_CARDS.md §3.10-3.11. The latency columns above are the shared images-only baseline shape (S=2 square, no prior inputs) used for the apples-to-apples speed ranking; mapanything/pi3x prior-mode latency (default arm, all priors) is reported separately below when landed via `bench_latency.py --extra-arg ... --tag all_priors_<tier>`.

### Prior-mode latency (default arm, all priors, S=2 square)

| Model | CUDA f16 | CUDA q8_0 | CUDA K tier | Vulkan f16 | Vulkan q8_0 | Vulkan K tier |
|---|---|---|---|---|---|---|
| pi3x | 407.2 | 238.0 | 247.7 | 716.0 | 721.6 | 771.0 |
| mapanything | 264.2 | 152.2 | 157.3 | 183.4 | 176.8 | 187.1 |

Retired or never-shipped tiers (GGUF removed local + HF, or never uploaded; the measured tables stay under results/<m>/ as the evidence and no chart plots them):

- pi4 q6_K: gate 0/3 (kart frames, scale rel 0.065-0.085, local_points med 0.069-0.083 vs thr 0.047, tracks_2d mean 25 vs 3.6), never smaller than q8_0 (0.89 GB)
- pi4 q5_K: measured 2026-11-28, never shipped: gate 0/3 (local_points med 0.126-0.153 vs thr 0.047, tracking 5/5 FAIL), worst tier on all six headline metrics (130 sets); 0.85 GB = 95% of q8_0
- pi4 f32: dev probe only (torch-autocast-off reference); regenerate on demand
- mapanything q6_K: no headline best on the 11-27 bench; replaced the same day by q5_K, a size tier (68% of q8_0) within 1.7% of f16 on depth / pointmaps
- vggt-1b q5_K: best pointmaps/ATE, worst depth/AUC@5/rotation

Latency dates: a model whose CUDA/Vulkan latency column is dated later than the others (mapanything: 2026-11-28, re-measured when q5_K was added) ran in a heavier shared-load session than the 2026-11-27 fleet pass — read its speedups within the model, not against the other rows. Latency JSONs come from `benchmarks/bench_latency.py`; torch baselines from the per-model `bench_torch_*.py` harnesses on their own dates.

![accuracy vs latency](accuracy_vs_latency.png)

![speedup vs torch](speedup_vs_torch.png)

![size vs accuracy](size_vs_accuracy.png)

![multi-view views vs metrics](multiview_views_vs_metrics.png)
