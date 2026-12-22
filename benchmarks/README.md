# benchmarks — charts, tables and the cross-model comparison

> All figures and referenced documents use **relative paths**, so this index
> renders both on GitHub and in a local checkout. (Before 2026-12-08 they were
> absolute URLs into `map-anything-ggml`, which is now the archived parent repo
> — those URLs no longer resolve to this tree.)

Every model ships the full five-piece verification suite (see
[../FEATURE_PARITY_AUDIT.md](../FEATURE_PARITY_AUDIT.md)): the
quantization x backend gate matrix, the TDX-style multi-view ETH3D accuracy
headline (plus the 130-set 2-view C++<->torch parity bench), the real-scene
reconstruction comparison, latency benchmarks, and an illustrated report. This README is the visual index. The gate matrix
is **69/69 PASS on 2026-12-15** on the shipped ggml 0.27.0 binaries (9 archs:
the seven multi-view models of 2026-11-28 — 57/57 + 3/3 mapanything q5_K —
plus moge2 2026-12-08 and moge3 2026-12-09; history in
[results/gate_matrix.md](results/gate_matrix.md) and
[../models/MODEL_CARDS.md](../models/MODEL_CARDS.md) §4).

**Measurement dates: cross-model accuracy tables = 2026-12-21 default arm
(TDX-style ETH3D multi-view, 2/4/8/16 views, 50 sets; mapanything/pi3x = all
available official GT priors fed natively in C++; other models images-only;
images-only ablation also landed); official PyTorch all-priors / images-only
50-set controls + C++ prior parity gates = 2026-12-21; 130-set 2-view parity
tables = 2026-11-27** (mapanything's q5_K column 2026-11-28); latency =
2026-11-27 (mapanything 2026-11-28; prior-mode latency + images-only controls
2026-12-21; CPU 2026-11-28). Latency was measured on a shared desktop RTX 4090
(not an exclusive GPU) at S=2, steady-state P50. **MoGe-2 / MoGe-3 are monocular**
(batch S>=1 supported; the archived numbers below were measured at S=1 on the
official MoGe harness 2026-12-08/09; latency from the 2026-12-12 shipped
sessions + a 2026-12-15 matched CPU session) — their
numbers are in [../models/MODEL_CARDS.md](../models/MODEL_CARDS.md)
§3.10-3.11 and their per-model charts below.

## Cross-model comparison (TDX-style ETH3D multi-view default arm, 2/4/8/16 views, 50 sets)

Protocol (2026-12-21): mapanything and pi3x are multimodal unified
architectures, so their **default arm feeds ALL available official ETH3D GT
priors natively in C++** — mapanything: rays + depth_along_ray + camera poses
(quats/trans) + metric scale; pi3x: pixel intrinsics + z-depth + camera poses.
The other five models have no prior input path and remain images-only. The
prior arm is an **oracle prior** (GT inputs), explicitly labelled and not a
same-input ranking; the images-only ablation for the two capable models is in
the second table. Every number is C++ f16 on the same official MapAnything
ETH3DWAI random-walk sampler (seed 777, covisibility 0.025, one set per
(scene, count) pair = 50 sets, 512x336 patch-16 / 518x336 patch-14, equal
weight per view count; raw JSONs under `results/fleet/multiview/`, script
`scripts/bench_multiview_fleet.py --prior auto`). Dust3r is pair-wise (S=2
only) and has no multi-view accuracy point.

### Default arm accuracy (C++ f16; mapanything / pi3x = all official priors)

| Model | pointmaps_abs_rel↓ | z_depth_abs_rel↓ | ATE RMSE↓ | AUC@5↑ | rot_err°↓ | metric scale↓ |
|---|---|---|---|---|---|---|
| **vggt-omega** (images-only) | **0.0252** | **0.0165** | 0.0075 | 82.7 | 0.62 | 0.769 (proxy) |
| **pi4** (images-only) | 0.0302 | 0.0230 | 0.0102 | 76.6 | 0.78 | 0.202 |
| pi3x (all priors, oracle) | **0.0117** | **0.0062** | **0.0043** | 88.5 | 0.41 | 0.216 |
| mapanything (all priors, oracle) | 0.0489 | 0.0433 | 0.0092 | **98.3** | **0.24** | **0.036** |
| pi3 (images-only) | 0.0558 | 0.0448 | 0.0290 | 61.8 | 1.02 | 0.735 (proxy) |
| vggt-1b (images-only) | 0.0436 | 0.0365 | 0.0196 | 61.0 | 1.29 | 0.786 (proxy) |
| dust3r (pair-wise) | — | — | — | — | — | — |

### Images-only same-input ablation (C++ f16; speedups from the images-only baseline)

C++ f16 accuracy on the identical 50 sets with all geometric inputs inactive;
CUDA speedup = torch fp32 P50 / cpp P50 for q8_0 / shipped K tier / f16 (S=2
square latency convention — images-only latency baseline):

| Model | pointmaps_abs_rel↓ | z_depth_abs_rel↓ | ATE RMSE↓ | AUC@5↑ | rot_err°↓ | metric scale↓ | CUDA speedup q8_0 / K / f16 |
|---|---|---|---|---|---|---|---|
| **vggt-omega** | **0.0252** | **0.0165** | 0.0075 | 82.7 | 0.62 | 0.769 | 0.88x / 0.83x / 0.58x |
| **pi4** | 0.0302 | 0.0230 | 0.0102 | 76.6 | 0.78 | 0.202 | 1.07x / — / 1.07x |
| pi3x | 0.0354 | 0.0290 | 0.0152 | 71.3 | 0.72 | 0.257 | 1.39x / 1.34x / 1.10x |
| mapanything | 0.0560 | 0.0458 | 0.0235 | 55.4 | 1.27 | 0.163 | 1.91x / 1.85x / 1.20x † |
| pi3 | 0.0558 | 0.0448 | 0.0290 | 61.8 | 1.02 | 0.735 | 2.06x / 2.00x / 1.36x |
| vggt-1b | 0.0436 | 0.0365 | 0.0196 | 61.0 | 1.29 | 0.786 | 1.63x / — / 1.24x |
| dust3r | — (pairwise) | — | — | — | — | — | 1.71x / 1.67x / 1.48x |

**C++ multimodal prior integration (2026-12-21)**: converters keep every
official geometric-encoder tensor (mapanything 896 tensors: `ray_dirs_encoder`
/ `depth_encoder` / 4 global encoders / `fusion_norm_layer`; pi3x 2289:
`ray_embed` / `depth_encoder` / `depth_emb` / `pose_inject_blk`);
`RuntimeOptions::geom_priors` bits select the graph branches (0 = images-only,
bit-identical to the previous images-only path); CLI flags `--rays/--intrinsics/
--depth/--depth-z/--poses/--pose-quats/--pose-trans/--is-metric-scale` + same
`key=value` tokens on `--bin-list`/`--serve`; C ABI v5 adds
`mapggml_prior_inputs` (incl. MoGe `moge` options pointer) and
`mapggml_run_*_priors` (v2 entry points; v3 added MoGe `fov_x_deg`; v4 added
MoGe-3 `mapggml_result.normal` and optional `return_per_step` per-step fields;
v5 adds `mapggml_moge_infer_options`, official infer flags and MoGe image-grid
setters); output contract adds
`.ray_directions.bin`, `.depth_along_ray.bin`, `.depth_z.bin`,
`.non_ambiguous_mask*.bin`, mapanything `.intrinsics.bin` (mapanything
`.local_points.bin` = metric `pts3d_cam`, `.depth.bin` = camera-z). Two-sided
prior gate `scripts/test_multimodal_parity.py`: **18/18 PASS** (mapanything
f16/q8_0/q5_K and pi3x f16/q8_0/q6_K x CPU/CUDA/Vulkan); the multimodal GGUFs
also pass the images-only gate matrix (9/9 PASS each,
`results/{mapanything,pi3x}/gate_matrix_2026-12-21.txt`). Pi3X depth maps are z-depth
(`depthmap`), not `depth_along_ray`; Vulkan pi3x depth priors automatically
use the F32-accuracy shader profile (fp16 profile diverges on the ~5e3
depth-backbone residuals). MapAnything S=16 f16 prior graph chunks DPT conv
im2col along the batch axis (pool 15068.7 -> 7812.1 MiB, per-view
bit-identical). Official PyTorch all-priors on the identical 50 sets: C++ f16
matches within 0.01-2.5% (mapanything) / 0.05-1.9% (pi3x) on the final metrics;
full tables, per-view sweeps and prior-mode latency (mapanything CUDA f16
264.2 ms, pi3x 407.2 ms; Vulkan 183.4 / 716.0 ms) in
[results/fleet/README.md](results/fleet/README.md) and
[../models/MODEL_CARDS.md](../models/MODEL_CARDS.md) §1.2b.


The 130-set 2-view official MapAnything slice remains the C++<->torch parity
protocol (`results/<model>/bench_official_eth3d*.md`; cpp f16 is within 1% of
torch on pointmaps / depth / ATE for six models and within 3.9% for pi3, where
cpp is the better side; its ranking table is
[results/fleet/README.md](results/fleet/README.md) and
[MODEL_CARDS §1.2a](../models/MODEL_CARDS.md)). MapAnything's low images-only
multi-view numbers (AUC@5 55.4, pointmaps 0.0560) are the checkpoint's
images-only behaviour, not a harness/CLI/metric bug: its 2-view slice matches
the 130-set parity row, the official PyTorch forward reproduces all 50 sets,
and the ray/multi-camera INPUT encoders are inactive in images-only mode
(outputs equal the official `images_only` config to max |diff| 0.0; the C++
GGUF retains those encoders and selects them via `RuntimeOptions::geom_priors`).
The default all-priors arm lifts mapanything to AUC@5 98.3 / ATE 0.0092 /
pointmaps 0.0489 / depth 0.0433 and pi3x to AUC@5 88.5 / ATE 0.0043 / pointmaps
0.0117 / depth 0.0062 (table above). Paired nested-prefix walks (33 walks,
images-only) show MapAnything's dense errors flat/improving from 2 to 16 views
(pointmaps 0.0583 -> 0.0561, depth 0.0490 -> 0.0505) while AUC@5 56.4 -> 51.7
and ATE 0.0160 -> 0.0283: most of the independent-walk images-only drop (56.9 ->
46.8 AUC@5, 0.0066 -> 0.0387 ATE) is set difficulty. Details and controls:
[results/fleet/README.md](results/fleet/README.md),
`results/fleet/mapanything_rootcause.json`.

(the K tier stops at q8_0 for pi4 (q6_K / q5_K fail the gate, 0/3 each) and vggt-1b
(its q5_K was best on no headline metric — retired 2026-11-28; mapanything's
q6_K was retired for the same reason and replaced the same day by q5_K, a
size tier at 68% of q8_0 pre-multimodal / 73% of the current 1.58 GB q8_0
(1.15 GB) with the 2026-12-21 multimodal GGUFs —
`results/FLEET_QUANT_CONFIRMATION.md`). **The f16 GGUF is the
accuracy tier, not the speed tier**: since
2026-10-17 F16-stored weights are staged as F32 on every backend, so the f16
tier runs F32 math at half the download size — q8_0 is the fastest tier for
every model.)

† mapanything's three latency rows were re-measured on 2026-11-28 (when q5_K
was added) in a heavier shared-load session than the 2026-11-27 fleet pass (its
f16 control: CUDA +12%, Vulkan +23%); compare its tiers with each other, not
across rows (`models/MODEL_CARDS.md` §1.1).

Protocol notes (130-set 2-view parity edition, 2026-11-27): pi3 is evaluated at
the fleet protocol's 518x336 (its 2026-10-06 table used 518x392) and vggt-1b's
f16 table at 518x336 (its 2026-09-20 table used 512x336) — hence their
different torch numbers, not regressions: torch and cpp moved together with
the resolution. The torch side ran torch 2.7.1+cu126 (mapanything's torch
column reproduced bit-exactly, pi3x's to 1e-6; omega's rotation column moved
0.56 -> 0.68 for a reason that was not isolated).

### Strengths, trade-offs and when to use which

| Model | Core strengths | Trade-offs | Best for |
|---|---|---|---|
| **vggt-omega** (default images-only) | best images-only accuracy on every multi-view metric; text-aligned embeddings (`.text_embedding.bin`); very quantization-robust | CUDA 0.83-0.88x vs its strong official baseline | maximum-accuracy images-only N-view reconstruction |
| **pi4** | best images-only metric scale of the pi3 family (0.202 multi-view) with the second-best images-only geometry (pointmaps 0.0302, ATE 0.0102); sparse depth refiner + tracking (`--tracking`) | CUDA 1.07x (the sparse refiner dominates; 14x faster than the first port, 2416 -> 171 ms); K tier cannot go below q8_0 (metric-scale error) | metric 4D geometry, dynamic scenes, tracking |
| **mapanything** | default all-priors arm leads AUC@5 98.3 / ATE 0.0092 / rot 0.24° / metric scale 0.036 (oracle priors, C++ native); images-only ablation keeps best metric scale 0.163 and rays/masks; fastest large model on CUDA (q8_0 1.91x images-only) | images-only geometry is the weakest of the top-4 (AUC@5 55.4, ATE 0.0235, pointmaps 0.0560; checkpoint behaviour); prior-mode latency CUDA 264 ms f16 | metric 3D, AR/robotics deployments when metric scale / multimodal conditioning matters |
| **pi3x** | default all-priors arm is the best dense geometry (pointmaps 0.0117, depth 0.0062, ATE 0.0043, AUC@5 88.5; oracle priors, C++ native); images-only ablation AUC@5 71.3; paper protocol pinned (<= 0.0021); CUDA 1.34-1.39x | scale head behind mapanything/pi4; Vulkan prior-mode uses the F32 shader profile (716 ms f16) | balanced accuracy + speed; multimodal conditioning with known calibration/depth/poses |
| **pi3** | the minimal cross-view decoder; parity reference; q8_0 2.06x | no dedicated metric head (scale 0.73); multi-view ATE worst of the N-view models (0.0290) | lineage / ablation baseline, fast non-metric geometry |
| **vggt-1b** | official VGGT-1B; world point-map head (`.points.bin`); f16 2.54 GB / q8_0 1.50 GB | slowest official baseline of the fleet (294 ms torch; cpp q8_0 180 ms); multi-view accuracy behind pi3x/pi4 | official-VGGT compatibility |
| **dust3r** | family ancestor; CUDA 1.67-1.71x; mildest quantization degradation; lowest latency (78 ms) and the smallest CPU time | pair-wise S=2 only (no multi-view accuracy point); no pose head (Procrustes-recovered) | resource-constrained devices, throughput, two-view matching |

### Fleet charts

![accuracy vs latency](charts/fleet/accuracy_vs_latency.png)

![speedup vs torch](charts/fleet/speedup_vs_torch.png)

![size vs accuracy](charts/fleet/size_vs_accuracy.png)

![multi-view views vs metrics](charts/fleet/multiview_views_vs_metrics.png)

Reading the fleet charts (full rank tables and per-model reading in
`models/MODEL_CARDS.md` §1.2-1.3):

- *accuracy vs latency*: filled = f16 (accuracy tier, F32 math), ring = the
  shipped K tier (q8_0 for pi4 / vggt-1b), line = one model; a short line is a
  quantization-robust model. A ring AROUND a dot = both tiers equally fast (pi4:
  q8_0 buys no latency, 171.5 -> 171.0 ms). Accuracy panels are the TDX-style
  multi-view default arm (2/4/8/16 views, 50 sets; mapanything / pi3x = all
  available official priors fed natively in C++; other models images-only);
  dust3r is pair-wise (S=2 only) and has no multi-view point. For mapanything /
  pi3x x uses the measured C++ all-priors latency (264.2 / 407.2 ms f16);
  other models use the images-only same-shape latency. In the default arm
  mapanything leads AUC@5 / ATE / rot / metric scale and pi3x leads dense
  geometry (oracle priors); on the images-only ablation omega leads every
  accuracy panel and is the lowest absolute CUDA latency (74 ms q8_0).
- *speedup vs torch*: pi3 2.00x leads the images-only baseline, omega 0.82x is
  the only model below parity on every tier; q8_0/K is 37%-13% faster than f16
  on CUDA (except pi4, 0.3%); on CPU q8_0 vs f16 is -3.6%..+5.9% (no speed
  gain). Prior-mode latency is reported separately in `fleet_summary.md`.
- *size vs accuracy*: q8_0 = 45%-72% of the f16 file (28%-55% smaller), the K tier a further
  17%-35% off q8_0; multi-view K-vs-f16 pointmaps move -0.3%..+9.4%
  (pi3's q5_K improves ATE but loses AUC@5 — the sign flips across metrics). The
  metric-scale panel is meaningful only for pi4 / pi3x / mapanything.
- *multi-view views vs metrics*: solid = default arm across the 2/4/8/16-view
  sweep (mapanything / pi3x all available official priors, C++ native; other
  models images-only; independent random walks per view count, not nested
  subsets); dotted = images-only ablation for mapanything / pi3x. All-priors
  AUC@5 curves: mapanything 100.0 -> 99.7 -> 97.7 -> 95.6, pi3x
  87.7 -> 89.2 -> 87.9 -> 89.3. On the images-only ablation mapanything's low
  absolute score and view-count curve are checkpoint/set-difficulty behaviour
  (PyTorch reproduces; paired nested-prefix control in
  `results/fleet/README.md`).

Source table: [charts/fleet/fleet_summary.md](charts/fleet/fleet_summary.md)
(every model x shipped tier x backend, P50 + speedup + GGUF size).

## Per-model charts (click through)

| Model | Latency (backends x quants) | Gate heatmap | Quant Pareto | Parity scatter | Recon |
|---|---|---|---|---|---|
| [vggt-omega](charts/vggt-omega/omega_report.md) | ![lat](charts/vggt-omega/e2e_latency_bar.png) | ![hm](charts/vggt-omega/pose_error_heatmap.png) | ![qp](charts/vggt-omega/quant_pareto_3d.png) | ![ps](charts/vggt-omega/parity_scatter.png) | ![rc](charts/vggt-omega/recon_depth_comparison.png) |
| [vggt-1b](charts/vggt-1b/vggt1b_report.md) | ![lat](charts/vggt-1b/e2e_latency_bar.png) | ![hm](charts/vggt-1b/pose_error_heatmap.png) | ![qp](charts/vggt-1b/quant_pareto_3d.png) | ![ps](charts/vggt-1b/parity_scatter.png) | ![rc](charts/vggt-1b/recon_depth_comparison.png) |
| [pi3](charts/pi3/pi3_report.md) | ![lat](charts/pi3/e2e_latency_bar.png) | ![hm](charts/pi3/pose_error_heatmap.png) | ![qp](charts/pi3/quant_pareto_3d.png) | ![ps](charts/pi3/parity_scatter.png) | ![rc](charts/pi3/recon_depth_comparison.png) |
| [pi3x](charts/pi3x/pi3x_report.md) | ![lat](charts/pi3x/e2e_latency_bar.png) | ![hm](charts/pi3x/pose_error_heatmap.png) | ![qp](charts/pi3x/quant_pareto_3d.png) | ![ps](charts/pi3x/parity_scatter.png) | ![rc](charts/pi3x/recon_depth_comparison.png) |
| [mapanything](charts/mapanything/mapanything_report.md) | ![lat](charts/mapanything/e2e_latency_bar.png) | ![hm](charts/mapanything/pose_error_heatmap.png) | ![qp](charts/mapanything/quant_pareto_3d.png) | ![ps](charts/mapanything/parity_scatter.png) | ![rc](charts/mapanything/recon_depth_comparison.png) |
| [dust3r](charts/dust3r/dust3r_report.md) | ![lat](charts/dust3r/e2e_latency_bar.png) | ![hm](charts/dust3r/pose_error_heatmap.png) | ![qp](charts/dust3r/quant_pareto_3d.png) | ![ps](charts/dust3r/parity_scatter.png) | ![rc](charts/dust3r/recon_depth_comparison.png) |
| [pi4](charts/pi4/pi4_report.md) | ![lat](charts/pi4/e2e_latency_bar.png) | ![hm](charts/pi4/pose_error_heatmap.png) | ![qp](charts/pi4/quant_pareto_3d.png) | ![ps](charts/pi4/parity_scatter.png) | ![rc](charts/pi4/recon_depth_comparison.png) |
| [moge2](charts/moge2/moge2_report.md) | ![lat](charts/moge2/e2e_latency_bar.png) | ![hm](charts/moge2/pose_error_heatmap.png) | ![qp](charts/moge2/quant_pareto_3d.png) | ![ps](charts/moge2/parity_scatter.png) | ![rc](charts/moge2/recon_depth_comparison.png) |
| [moge3](charts/moge3/moge3_report.md) | ![lat](charts/moge3/e2e_latency_bar.png) | ![hm](charts/moge3/pose_error_heatmap.png) | ![qp](charts/moge3/quant_pareto_3d.png) | ![ps](charts/moge3/parity_scatter.png) | ![rc](charts/moge3/recon_depth_comparison.png) |

Each linked report contains: the gate matrix table, the multi-view table,
the 130-set 2-view parity table, the courtyard reconstruction figures
(`recon_{depth,pointcloud,metrics}_comparison.png` + `recon_comparison.md`)
and reproduction commands.

## Directory layout

```
results/<model>/   raw artifacts: gate logs, official-protocol benches,
                   latency JSONs (CPU/CUDA/Vulkan), torch baselines, recon tables
                   (results/pi4/lev*/ = one archive per optimization lever)
results/fleet/     cross-model inputs: fleet_ref_7models.json (verbatim parent
                   snapshot: latency/torch/size + 130-set 2-view parity),
                   multiview/*.json (TDX-style ETH3D multi-view, 2/4/8/16 views,
                   50 sets, C++ f16 + shipped K tier; mapanything/pi3x default
                   *_all_priors arms + images-only ablation files);
                   multiview_torch_*.json (official PyTorch images-only controls,
                   all-priors controls, legacy GT-intrinsics-only evidence);
                   latency_*_all_priors_* / latency_*_images_only_1221_* (2026-12-21)
results/ggml_upgrade_0270/         2026-12-12 ggml 0.27.0 upgrade evidence
results/cpu_*_2026-12-1*/          2026-12-12..15 CPU attribution / MoGe CPU levers
results/vk_*_2026-12-13/14/        Vulkan attribution + lever archives (RESULTS §23-28)
results/<family>_ab_*_2026-12-12/  MoGe 0.27.0 acceptance sessions
charts/<model>/    rendered figures + <model>_report.md + gate_summary.json
charts/fleet/      cross-model charts + fleet_summary.{md,json}
results/gate_matrix.md           the full (model x quant x backend) gate matrix
results/eval_eth3d_matrix.md    vggt-omega 512 / 416-reproduce / 256-text x tier matrix (13 sets)
RESULTS.md         historical optimization records (vggt-omega journey)
bench_latency.py   steady-state latency of one gguf tier (all backends)
aggregate_fleet_quant.py, scripts/plot_fleet_comparison.py   fleet tables/charts
refresh_latency_charts.sh        re-measure + redraw everything (exclusive GPU!)
```

## Benchmark data

Cross-model accuracy uses the **MapAnything Benchmarking Dataset**
(`facebook/map-anything-benchmarking` on HuggingFace, WAI format) — the ETH3D
13 test scenes (`data/map-anything-benchmarking/eth3d_extracted/<scene>/`, or
any `--data-root` with the same layout) with the official `ETH3DWAI`
random-walk covisibility sampler (seed 777, covisibility >= 0.025):

- **Multi-view headline**: views 2/4/8/16, one set per (scene, count) pair =
  50 sets (13/13/13/11), equal weight per view count; 512x336 for patch-16
  models and 518x336 for patch-14 models (official dense_n_view configs).
- **Multimodal prior default arm** (2026-12-21): the same 50 sets with ALL
  available official ETH3D GT priors supplied natively in C++ to the two
  multimodal models (mapanything: rays + depth_along_ray + camera poses + metric
  scale; pi3x: intrinsics + z-depth + poses) — oracle priors, explicitly
  labelled and not a same-input ranking; images-only arms retained as ablation.
  Two-sided prior gate `scripts/test_multimodal_parity.py` and official PyTorch
  all-priors controls (`--prior all`).
- **Legacy 130-set 2-view parity**: 10 random walks per scene, 2 views
  (`bench_official_eth3d.py`); retained as the C++<->torch parity record.
- Both use the same official metric functions (`get_all_info_for_metric_computation`
  + `mapanything.utils.metrics`). MoGe-2 / MoGe-3 are monocular (batch S>=1
  supported; official harness/parity measurements use S=1) and use the official
  MoGe harness (`--mg moge2` / `--mg moge3`) instead — see
  [../models/MODEL_CARDS.md](../models/MODEL_CARDS.md) §3.10-3.11. Both
  MoGe models also support the official optional known-FoV input
  (`infer(fov_x=...)`: CLI `--fov-x` / `fov_x=` token / C ABI
  `mapggml_prior_inputs.fov_x_deg`, field since v3); two-sided `bench_moge_official.py
  --oracle` ETH3D subset-10 parity is recorded in
  `results/moge{2,3}/fov_x_oracle_2026-12-22.txt` (worst |delta| <= 0.00249,
  fov_x delta <= 2.4e-6).

Local cache — every committed result in this repo was produced from it. The
repo keeps only the archives and the metadata (`data/map-anything-benchmarking/`,
gitignored); the extracted scenes live under `eth3d_extracted/` (or an
external extract root with the same scene layout):

```
<repo>/data/map-anything-benchmarking/
├── eth3d/*.zip                                  # 13 scene archives, 9.2 GB
├── eth3d_extracted/<scene>/                     # 13 extracted scenes
│   └── {images,depth,covisibility,scene_meta.json}
└── metadata/test/eth3d_scene_list_test.npy
```

The bench scripts take `--data-root <extract-root>` and
`--metadata-dir <repo>/data/map-anything-benchmarking/metadata`.

Re-download from scratch if ever needed:

```bash
# from the repo root (--output_dir defaults to <repo>/data/map-anything-benchmarking)
python3 data_processing/download_and_extract_benchmarking_data.py \
    --download --extract --delete-zips
```

Regenerate everything for one model:

```bash
# multi-view accuracy (fleet headline; C++ f16/K arm) — python env with CUDA torch
python3 scripts/bench_multiview_fleet.py --arch <arch> --prior auto \
    --cli build-cuda/bin/vggt-cli --gguf models/gguf/<model>-<tier>.gguf \
    --out benchmarks/results/fleet/multiview/<arch>_<tier>_all_priors.json
# official PyTorch multi-view counterpart / MapAnything root-cause controls
python3 scripts/bench_multiview_torch.py --arch mapanything --prior all \
    --out benchmarks/results/fleet/multiview_torch_mapanything_all.json
# two-sided multimodal prior parity gate (all shipped tiers x CPU/CUDA/Vulkan)
python3 scripts/test_multimodal_parity.py --arch <arch> \
    --cli build-cuda/bin/vggt-cli --gguf models/gguf/<model>-<tier>.gguf \
    --quant <tier> --out-dir /tmp/mm_parity
# MoGe optional known-FoV two-sided oracle parity (GT intrinsics -> fov_x on both sides)
python3 scripts/bench_moge_official.py --arch moge2 --side both \
    --benchmarks ETH3D --subset 10 --oracle --tag oracle_eth3d_s10
python3 scripts/diag_mapanything_multiview.py \
    --out benchmarks/results/fleet/mapanything_rootcause.json
# 130-set 2-view parity accuracy (torch f32 vs cpp)
python3 scripts/bench_official_eth3d.py --arch <arch> \
    --data-root <extract-root> --metadata-dir <...>/metadata \
    --cli build-cuda/bin/vggt-cli --gguf models/gguf/<model>-<tier>.gguf \
    --resolution <W>x336 --out benchmarks/results/<model>/bench_official_eth3d_<tier>.md
# charts (latency bars + gate heatmap + pareto + parity scatter)
python3 scripts/plot_charts_model.py --arch <arch> \
  --gate-log <gate.log> --torch-prefix <torch-dump> --cpp-prefix <cpp-dump>
# courtyard reconstruction comparison (omega and vggt-1b: compare_reconstruction.py
# / compare_reconstruction_vggt.py with the same arguments)
python3 scripts/compare_reconstruction_pi3x.py \
  --arch <arch> --data-root <extract-root> \
  --metadata-dir ../data/map-anything-benchmarking/metadata
python3 scripts/plot_fleet_comparison.py        # fleet tables + the four fleet charts
python3 scripts/rerun_eval_matrix.sh            # omega 13-set matrix (3 variants x 4 tiers)
python3 scripts/build_matrix_md.py              # -> results/eval_eth3d_matrix.md
```
