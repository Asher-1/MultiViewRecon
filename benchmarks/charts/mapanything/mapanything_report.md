# mapanything evaluation report — C++ ggml vs official PyTorch

> Data dates: accuracy tables + CUDA/Vulkan latency 2026-11-28, gate matrix + CPU latency 2026-11-28 · official facebookresearch/map-anything torch f32 vs cpp `mapanything-{f16,q8_0,q5_K}.gguf` · RTX 4090 (shared desktop load) · every number in the tables is read from this repo's own artifacts by the report generator; optimization history in [RESULTS.md](../../RESULTS.md).

## 1. Summary

| Dimension | Result |
|---|---|
| Gate matrix (3 tiers x CPU/CUDA/Vulkan, teaser parity frames, 2026-11-28) | 9/9 PASS; threshold table in [results/gate_matrix.md](../../results/gate_matrix.md). the q5_K cells are a separate same-day 3/3 run appended to the log after the 57-cell fleet pass (raw log: gate_matrix_log_mapanything_q5_K_2026-11-28.txt) |
| Official ETH3D 130-set 2-view protocol (parity, two-sided) | cpp f16 within 0.19% of torch on pointmaps / z-depth / ATE (0.05524 vs 0.05526, 0.04693 vs 0.04692, 0.01241 vs 0.01243); AUC@5 57.54 vs 57.38. q5_K is not the best cpp tier on any of the six headline metrics. The earlier K tier q6_K was retired on 2026-11-28 (no headline best on the 2026-11-27 table; measured table kept: `bench_official_eth3d_mapanything_q6_K.md`). The torch column reproduced the 2026-10-06 run bit-exactly; q5_K is a size tier (0.90 GB = 68% of q8_0), not a headline winner |
| TDX-style ETH3D multi-view (2/4/8/16 views, 50 sets) | default all-priors arm — f16 / q5_K: AUC@5 98.3 / 97.7, pointmaps 0.0489 / 0.0489, depth 0.0433 / 0.0435, ATE 0.0092 / 0.0088, rot 0.236 / 0.290° (images-only ablation: AUC@5 55.4, pointmaps 0.0560, depth 0.0458) |
| Real-scene reconstruction (courtyard, window [5,0]) | cpp f16 within 0.69% of torch on every depth / cloud metric (largest gap on AbsRel: 0.01845 vs 0.01858); pose diff of f16 vs torch 0.0090 deg / 1.4 mm. |
| Speed (518x518x2 steady-state P50) | CUDA q8_0 1.91x vs the official fp32 forward, q5_K 1.85x, f16 1.20x; Vulkan q8_0 1.30x. |

## 2. End-to-end accuracy charts

Gate cells (median relative error vs torch f32 on the teaser parity frames, per output, with the per-output threshold):

| quant | CPU | CUDA | Vulkan |
|---|---|---|---|
| f16 | pose_raw 0.00012 (<0.01) · rays 0.00000 (<0.01) · depth 0.00029 (<0.01) · conf 0.00000 (<0.01) · pts3d 0.00028 (<0.02) | pose_raw 0.00098 (<0.01) · rays 0.00002 (<0.01) · depth 0.00028 (<0.01) · conf 0.00001 (<0.01) · pts3d 0.00039 (<0.02) | pose_raw 0.00054 (<0.01) · rays 0.00010 (<0.01) · depth 0.00181 (<0.01) · conf 0.00002 (<0.01) · pts3d 0.00206 (<0.02) |
| q8_0 | pose_raw 0.00159 (<0.03) · rays 0.00064 (<0.03) · depth 0.00778 (<0.03) · conf 0.00010 (<0.03) · pts3d 0.00444 (<0.06) | pose_raw 0.00141 (<0.03) · rays 0.00043 (<0.03) · depth 0.00390 (<0.03) · conf 0.00012 (<0.03) · pts3d 0.00629 (<0.06) | pose_raw 0.00153 (<0.03) · rays 0.00044 (<0.03) · depth 0.00546 (<0.03) · conf 0.00013 (<0.03) · pts3d 0.00765 (<0.06) |
| q5_K | pose_raw 0.00746 (<0.06) · rays 0.00091 (<0.06) · depth 0.05029 (<0.06) · conf 0.00033 (<0.06) · pts3d 0.04564 (<0.12) | pose_raw 0.00093 (<0.06) · rays 0.00017 (<0.06) · depth 0.02594 (<0.06) · conf 0.00022 (<0.06) · pts3d 0.02522 (<0.12) | pose_raw 0.00117 (<0.06) · rays 0.00055 (<0.06) · depth 0.04216 (<0.06) · conf 0.00019 (<0.06) · pts3d 0.03957 (<0.12) |

![pose error heatmap](pose_error_heatmap.png)

![quant pareto](quant_pareto_3d.png)

![parity scatter](parity_scatter.png)

Full matrices: [results/gate_matrix.md](../../results/gate_matrix.md) (2026-11-28 fleet re-gate) and `results/mapanything/gate_matrix_log_2026-11-28.txt`.

## 3. Official ETH3D 130-set 2-view protocol (parity, seed 777, 518x336)

The cross-model accuracy ranking is the TDX-style multi-view protocol (50 sets, views 2/4/8/16; [fleet_summary.md](../fleet/fleet_summary.md), [results/fleet/README.md](../../results/fleet/README.md)). This 130-set 2-view official MapAnything slice is the C++<->torch parity protocol (and the gate protocol); it is not the cross-model accuracy ranking.

| Metric | torch f32 | cpp f16 | cpp q8_0 | cpp q5_K |
|---|---|---|---|---|
| pointmaps_abs_rel down | 0.055262 | 0.055238 | 0.055478 | 0.055900 |
| z_depth_abs_rel down | 0.046921 | 0.046931 | 0.047178 | 0.047707 |
| pose_ate_rmse down | 0.012431 | 0.012407 | 0.012420 | 0.012575 |
| pose_auc_5 up | 57.38 | 57.54 | 57.85 | 55.69 |
| rot_err_deg down | 0.921 | 0.915 | 0.890 | 0.894 |
| rot_auc_30 up | 86.85 | 86.87 | 86.95 | 86.46 |
| center_err down | 4.704 | 4.706 | 4.687 | 4.889 |
| ray_dirs_err_deg down | 1.1085 | 1.1066 | 1.1188 | 1.1232 |
| pointmaps_inlier@1.03 up | 0.6177 | 0.6179 | 0.6168 | 0.6161 |
| z_depth_inlier@1.03 up | 0.5329 | 0.5332 | 0.5287 | 0.5226 |
| metric_scale_abs_rel down | 0.161961 | 0.161426 | 0.161538 | 0.162103 |

Tier ranking over the cpp tiers (best / worst value per metric):

| metric | best tier | value | worst tier | value |
|---|---|---|---|---|
| pointmaps_abs_rel | f16 | 0.055262 | q5_K | 0.055900 |
| z_depth_abs_rel | f16 | 0.046921 | q5_K | 0.047707 |
| pose_ate_rmse | q8_0 | 0.012420 | q5_K | 0.012575 |
| pose_auc_5 | q8_0 | 57.85 | q5_K | 55.69 |
| rot_err_deg | q8_0 | 0.890 | f16 | 0.921 |
| metric_scale_abs_rel | q8_0 | 0.161538 | q5_K | 0.162103 |

Raw tables: `results/mapanything/bench_official_eth3d*.md` (torch + f16 in `bench_official_eth3d_mapanything.md`, each quant tier cpp-only); protocol: official `mapanything` benchmarking split, `ResizedDataset` (seed 777, 10 random walks per scene, 2 views, covisibility >= 0.025) with the official metric functions; lower is better except the AUC / inlier columns.

### 3.1 TDX-style ETH3D multi-view (2/4/8/16 views, 50 sets, default arm)

**Default arm = all available official ETH3D GT priors fed natively in C++** (rays + depth_along_ray + camera poses (quats/trans) + metric scale); the other five fleet models have no prior input path and stay images-only. This prior arm is an oracle-prior condition (GT ETH3D inputs), explicitly labelled and not disguised as same-input.

| Metric | cpp f16 | cpp q5_K |
|---|---|---|
| pointmaps_abs_rel down | 0.0489 | 0.0489 |
| z_depth_abs_rel down | 0.0433 | 0.0435 |
| pose_ate_rmse down | 0.0092 | 0.0088 |
| pose_auc_5 up | 98.3 | 97.7 |
| rot_err_deg down | 0.236 | 0.290 |
| metric_scale_abs_rel down | 0.0357 | 0.0356 |

f16 per-view curve (2 → 4 → 8 → 16 views): AUC@5 100.0 → 99.7 → 97.7 → 95.6; ATE RMSE 0.0077 → 0.0096 → 0.0107 → 0.0088. Raw JSONs: `results/fleet/multiview/mapanything_{f16,q5_K}_all_priors.json`; the same sampler, official metric code and equal-weight-per-view-count aggregation as the fleet chart (`scripts/bench_multiview_fleet.py`).

Root-cause controls for the images-only ablation (`results/fleet/mapanything_rootcause.json`, script `scripts/diag_mapanything_multiview.py`): the low images-only multi-view numbers are the checkpoint's images-only behaviour, not a harness/metric bug. The ray/depth/camera INPUT encoders are inactive in images-only inference (outputs equal the official `images_only` probs=0 config to max |diff| 0.0; the C++ GGUF retains those encoders and selects them via `RuntimeOptions::geom_priors`; `--prior auto` enables all of them by default). On paired nested-prefix walks (33 walks, same frames/order) images-only dense errors are flat/improving from 2 to 16 views (pointmaps 0.0583 -> 0.0561, depth 0.0490 -> 0.0505) while AUC@5 56.4 -> 51.7 and ATE 0.0160 -> 0.0283: most of the independent-walk fleet drop (AUC@5 56.9 -> 46.8, ATE 0.0066 -> 0.0387) is set difficulty, with a smaller real pose-degradation component. Multi-view context helps (first 2 views of a 16-view forward: AUC@5 63.64, ATE 0.0218, pointmaps 0.0586 vs standalone 2-view 54.55 / 0.0287 / 0.0837). Details in `results/fleet/README.md`.

Images-only ablation (same 50 sets/frames, geometric inputs inactive — the pre-2026-12-21 same-input condition):

| Metric | cpp f16 | cpp q5_K |
|---|---|---|
| pointmaps_abs_rel down | 0.0560 | 0.0571 |
| z_depth_abs_rel down | 0.0458 | 0.0470 |
| pose_ate_rmse down | 0.0235 | 0.0243 |
| pose_auc_5 up | 55.4 | 53.7 |
| rot_err_deg down | 1.267 | 1.314 |
| metric_scale_abs_rel down | 0.1631 | 0.1629 |

images-only f16 per-view AUC@5: 56.9 → 61.5 → 56.5 → 46.8. Raw JSONs: `results/fleet/multiview/mapanything_{f16,q5_K}.json`.

Two-sided control on the identical 50 sets (same sampler/metric code; official PyTorch `scripts/bench_multiview_torch.py --prior all` vs `--prior none`):

| Arm | pointmaps | z_depth | ATE | AUC@5 | rot° | metric_scale | ray° |
|---|---|---|---|---|---|---|---|
| C++ f16 — all priors (default) | 0.0489 | 0.0433 | 0.0092 | 98.3 | 0.236 | 0.0357 | 0.243 |
| C++ q5_K — all priors | 0.0489 | 0.0435 | 0.0088 | 97.7 | 0.290 | 0.0356 | 0.244 |
| official torch — all priors | 0.0489 | 0.0433 | 0.0093 | 98.3 | 0.236 | 0.0366 | 0.243 |
| C++ f16 — images-only ablation | 0.0560 | 0.0458 | 0.0235 | 55.4 | 1.267 | 0.1631 | 0.928 |
| official torch — images-only | 0.0561 | 0.0459 | 0.0236 | 55.4 | 1.271 | 0.1635 | 0.931 |

C++ f16 all-priors vs official torch all-priors: max relative difference 0.0095 across pointmaps / z-depth / ATE (C++ native multimodal path reproduces the official forward on all 50 sets).

Raw JSONs: `results/fleet/multiview/mapanything_{f16,q5_K}_all_priors.json` (C++ default), `results/fleet/multiview/mapanything_{f16,q5_K}.json` (C++ images-only ablation), `results/fleet/multiview_torch_mapanything_all.json` and `results/fleet/multiview_torch_mapanything.json` (official PyTorch). The historical `results/fleet/multiview_torch_mapanything_intrinsics.json` (GT-intrinsics-only arm) is retained as superseded evidence.

## 4. Real-scene reconstruction comparison (courtyard, window [5,0])

| metric | torch | f16 | q8_0 | q5_K |
|--------|--------|--------|--------|--------|
| AbsRel | 0.018576 | 0.018448 | 0.018591 | 0.020185 |
| SqRel | 0.000592 | 0.000588 | 0.000595 | 0.000664 |
| RMSE | 0.020621 | 0.020570 | 0.020661 | 0.021689 |
| RMSE-log | 0.028353 | 0.028218 | 0.028447 | 0.030576 |
| d1 | 0.999136 | 0.999136 | 0.999114 | 0.998994 |
| accuracy | 0.008615 | 0.008562 | 0.008571 | 0.008953 |
| completeness | 0.014638 | 0.014616 | 0.014637 | 0.014908 |
| chamfer | 0.011626 | 0.011589 | 0.011604 | 0.011931 |
| fscore | 0.984303 | 0.984333 | 0.984295 | 0.984306 |
| rot_deg | nan | 0.009014 | 0.023317 | 0.095328 |
| trans_m | nan | 0.001425 | 0.005293 | 0.031908 |

depth = local_points[..., 2] (camera z, metric), scale-aligned to the GT avg_dis factor (repo protocol); pose diff = cpp vs torch (mean over views, metric frames). Full per-view numbers: [recon_comparison.md](recon_comparison.md).

![depth comparison](recon_depth_comparison.png)

![pointcloud comparison](recon_pointcloud_comparison.png)

![reconstruction metrics](recon_metrics_comparison.png)

## 5. Speed (P50 ms, 518x518x2, RTX 4090; CUDA/Vulkan cpp measured 2026-11-28, CPU cpp 2026-11-28; shared desktop load)

![e2e latency](e2e_latency_bar.png)

| Backend | torch fp32 | cpp f16 | cpp q8_0 | cpp q5_K |
|---|---|---|---|---|
| CUDA | 247.8 | 206.8 (1.20x) | 130.1 (1.91x) | 133.7 (1.85x) |
| Vulkan | 247.8 | 195.9 (1.26x) | 191.2 (1.30x) | 198.2 (1.25x) |
| CPU | 12814 | 11473 (1.12x) | 11535 (1.11x) | 11805 (1.09x) |

Speedup = torch fp32 / cpp on the same device (torch has no Vulkan baseline: the Vulkan speedup uses the CUDA torch forward as reference; the torch CPU column keeps the 2026-09-22/23 exclusive measurement). CUDA/Vulkan 10 repeats / 3 warm-up, CPU 3 repeats / 1 warm-up. The f16 GGUF stages F16 weights as F32 since 2026-10-17, so f16 is the accuracy tier and q8_0 the speed tier. Paired old/new-binary A/B of these numbers and their attribution: [results/latency_ab_2026-11-27.md](../../results/latency_ab_2026-11-27.md). Raw JSONs: `results/mapanything/latency_*.json`, `bench_torch_*.json`.

mapanything's three backends were re-measured on 2026-11-28 after its q5_K tier was added, in a heavier shared-load session than the 2026-11-27 fleet pass: its f16 control reads CUDA 206.8 ms vs 184.0 (+12%), Vulkan 195.9 vs 159.3 (+23%), CPU 11473 vs 11362 (+1%) — compare its tiers with each other, not with the other models' rows.

Default-arm all-priors latency (S=2 square, same shared-load session): CUDA f16 264.2 ms / q8_0 152.2 ms / q5_K 157.3 ms; Vulkan f16 183.4 ms / q8_0 176.8 ms / q5_K 187.1 ms. Images-only latency above is the same-input speed baseline; raw JSONs: `results/fleet/latency_mapanything_518x518x2_all_priors_*.json`.

## 6. Reproduce

```bash
# gate matrix (CPU/CUDA/Vulkan)
scripts/e2e_gate_matrix.sh mapanything "f16 q8_0 q5_K"
# official ETH3D protocol: f16 run carries the torch column, quant runs are cpp-only
env PYTHONPATH=<repo> python3 scripts/bench_official_eth3d.py --arch mapanything \
    --data-root <eth3d scenes> --metadata-dir <metadata> \
    --cli build-cuda/bin/vggt-cli --gguf models/gguf/mapanything-f16.gguf \
    --resolution 518x336 --out benchmarks/results/mapanything/bench_official_eth3d_mapanything.md
env PYTHONPATH=<repo> python3 scripts/bench_official_eth3d.py --arch mapanything \
    --data-root <eth3d scenes> --metadata-dir <metadata> --skip-torch \
    --gguf models/gguf/mapanything-q8_0.gguf --resolution 518x336 \
    --out benchmarks/results/mapanything/bench_official_eth3d_mapanything_q8_0.md   # and q5_K -> bench_official_eth3d_mapanything_q5_K.md
# real-scene reconstruction + the three recon charts
env PYTHONPATH=<repo> python3 scripts/compare_reconstruction_pi3x.py --arch mapanything \
  --data-root <eth3d scenes> --metadata-dir <metadata>
# latency on the three backends (one call per build-*/bin/vggt-cli) + charts
python3 benchmarks/bench_latency.py --cli build-cuda/bin/vggt-cli --models-dir models/gguf \
    --model mapanything --quants "f16 q8_0 q5_K" --frames frames518.bin \
    --H 518 --W 518 --S 2
python3 scripts/plot_charts_model.py --arch mapanything \
  --gate-log benchmarks/results/mapanything/gate_matrix_log_2026-11-28.txt \
  --torch-prefix <torch-dump> --cpp-prefix <cpp-f16-dump>
# multimodal default arm (all priors): C++ + official PyTorch 50-set controls
python3 scripts/bench_multiview_fleet.py --arch mapanything \
    --cli build-cuda/bin/vggt-cli --gguf models/gguf/mapanything-f16.gguf \
    --resolution 518x336 --views 2,4,8,16 --prior auto \
    --out benchmarks/results/fleet/multiview/mapanything_f16_all_priors.json
python3 scripts/bench_multiview_torch.py --arch mapanything --prior all \
    --out benchmarks/results/fleet/multiview_torch_mapanything_all.json
python3 scripts/test_multimodal_parity.py --arch mapanything \
    --cli build-cuda/bin/vggt-cli --gguf models/gguf/mapanything-f16.gguf \
    --quant f16   # repeat per tier x CPU/CUDA/Vulkan build
```

