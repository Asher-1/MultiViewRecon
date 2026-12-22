# Changelog

All notable changes to MultiViewRecon will be documented in this file.

## [Unreleased] — MoGe upstream alignment closure: official infer flags, batch S>=1, official image preprocessing, generic Sparse3DUNet, C ABI v5 (2026-12-22)

### Added
- **MoGe official `infer()` flags complete** (CLI + C ABI v5 + `MoGeInferOptions`):
  - `force_projection` (`--force-projection 0|1`, default 1): `0` emits the
    affine point map with the z shift/metric scale; depth/intrinsics unchanged.
  - `apply_mask` (`--apply-mask 0|1`, default 1 = official `infer()` default):
    points/depth `+inf` outside the per-step validity mask, normal zeroed
    outside; `--apply-mask 0` is the finite unmasked `infer_for_evaluation`
    contract (normal left unmasked like official torch). Evaluators/gate/baseline
    now pass `--apply-mask 0` / `apply_mask=0` explicitly.
  - `use_fp16` (`--use-fp16 0|1`; omitted = auto GGUF-tier native): 1 = F16
    autocast-like compute path (matmul/conv weights staged F16 on CUDA/Vulkan,
    F16 conv island/refiner kernels; f32 GGUF weight buffer 1.48->0.74 GB,
    266 tensors staged), 0 = F32 compute path (F16 weights widened, F16 islands
    off); CPU remains F32; quantized tensors keep their quantized tier.
  - `refine_steps` (`--refine-steps N`, `mapggml_moge_infer_options.refine_steps`)
    is now a true per-call runtime override (graph A builds refiner branches
    whenever `has_refiner`; 0 disables, N re-voxelizes per step; GGUF metadata
    `moge3.refine_steps` stays the default) and `return_per_step` is also
    per-call. Torch parity on the 518 gate frame (force_projection=0,
    refine_steps=1, return_per_step): points med_rel 3.8e-4 / depth 4.5e-4 /
    normal 1.9e-4 / fx 1.7e-4; apply_mask=1 inf/mask pattern matches (f16 mask
    edge noise only).
  - C ABI bumped **v4 -> v5**: `mapggml_moge_infer_options` (pointer in
    `mapggml_prior_inputs.moge`), `mapggml_options_set_resolution_level` /
    `mapggml_options_set_num_tokens`; `mapggml_result.scale` is per-view for
    MoGe batch.
- **Monocular batch S>=1**: MoGe-2/MoGe-3 builder no longer rejects S!=1;
  encoder taps/uv/heads/resizer carry the batch, refiner runs per-batch
  voxelization (per-batch z-offset/condition slice), host postprocess solves
  focal/shift/intrinsics/mask/scale per batch. CLI `--S n`/equal-size
  `--images` batch and C ABI `n_views`; `tests/test_moge_fov_capi` covers S=2.
  Two-sided torch batch parity (moge2 S=2 both views med_rel <=1.6e-3; moge3
  S=2 2-step refiner both views med_rel 1.4-1.7e-3). CUDA `conv_transpose_2d`
  k==s 4-GEMM fast path (patch 0002) is now gated to N==1: its flat layout
  assumed a single batch and was wrong for N>1; batched resamplers use the
  correct generic kernel.
- **Official infer() image preprocessing in `--images` / `mapggml_run_images`**:
  MoGe decodes the raw image at its original size, computes the official grid
  (`num_tokens_range`, `resolution_level` / `num_tokens`), resizes in-graph
  with bilinear `GGML_SCALE_FLAG_ANTIALIAS` and returns outputs at the original
  size. New CLI `--resolution-level L` / `--num-tokens N` and C ABI setters;
  multiple images batch at one shared size. Raw 240x320 `--images` vs official
  torch `infer(resolution_level=1)`: points med_rel 1.46e-4 / depth 3.55e-4 /
  mask exact / fx rel 2.84e-4 (ggml antialias matches torch F.interpolate to
  2.4e-7 on CUDA/Vulkan).
- **Fully metadata-driven Sparse3DUNet builder**: arbitrary level count >= 2,
  arbitrary downsample factors >1 (product == encoder_downsample, required to
  match the points-head grid like the upstream assert), arbitrary channel
  widths, encoder/decoder block counts (0 allowed), bottleneck blocks (0
  allowed), `in_channels >= 3` (host zero-pads extra channels), `out_channels
  == 1` (v3 `_refine_logz` contract), kernel_volume 27 (upstream fixed
  3x3x3). CUDA device index kernels stay on the shipped 5-level/2x/8-slot
  config; other configs use the generic host path on all backends (and F16
  custom conv kernels are gated to 32-wide channels). The CUDA pinned
  fast-upload path is also gated to the shipped layout, and pinned host
  buffers are unregistered before any graph-B rebuild reallocates them (a
  generic Sparse3DUNet rebuild previously left overlapping page registrations
  and crashed on the next CUDA call). Verified with a synthetic 3-level /
  ds=[4,4] / in=4 / bottleneck=0 GGUF (2 steps, including the graph-B
  capacity rebuild) on CPU, CUDA and Vulkan.

### Changed
- **MoGe-3 repeated-inference refiner cache fix**: `upload_ref_cond`'s
  graph-B input cache is now invalidated at the start of every inference.
  Reusing a runtime across calls (CLI `--serve` / `--bin-list`, C ABI same
  `ctx`) with S=1 previously skipped the encoder-feature upload on run 2+ and
  fed the previous inference's condition; `test_moge_fov_capi` now compares
  same-ctx consecutive different inputs against a fresh context. Also
  `VGGTOutputs::refiner_h/w` are zero when `refine_steps == 0` (contract
  matches the header comment).
- Evaluators (gate matrix, official baseline serve token, repo reconstruction
  and diagnostic scripts) request `--apply-mask 0` / `apply_mask=0` to keep
  the finite official `infer_for_evaluation` contract; gate normal comparison
  masks both sides with the reference mask (masked/unmasked serialization
  neutral).
- `FEATURE_PARITY_AUDIT.md` §5a/§5b/§7, README, AGENTS, MODEL_CARDS,
  MoGe-3_EVALUATION, `benchmarks/RESULTS.md` §45.8 updated; C ABI references
  bumped to v5; gate logs refreshed.

## [Unreleased] — Final upstream-alignment audit: MoGe-2 mask gate, C ABI v4 normal + return_per_step (2026-12-22)

> Superseded by the alignment closure entry above (C ABI v5) for the flags
> that this entry listed as not exposed.

### Changed
- **MoGe-2 strict mask gate enabled**: `strict_mask_gate()` now applies the
  official `mask_binary &= points[...,2] > 0` gate for both MoGe-2 and MoGe-3,
  matching `v2.py` / `v3.py` `infer()`. Gate frames contain no depth<=0 pixels,
  so the archived MoGe-2 gate/bench numbers are unchanged; on inputs with
  non-positive shifted depth the `.mask.bin` now matches the official mask.
- **C ABI v4**: `mapggml_result.normal` exposes the MoGe-3 L2-normalized normal
  map (`[n*H*W*3]`, zero outside the validity mask); `MAPGGML_CAPI_ABI_VERSION`
  3 -> 4, `mapggml_result_free` releases it, and `test_moge_fov_capi` verifies
  normal present on moge3 / NULL on moge2. `mask` / `scale` doc comments now
  cover MoGe-2/MoGe-3 as well.
- **MoGe-3 official `return_per_step` outputs**: `RuntimeOptions::return_per_step`
  + CLI `--return-per-step` write `.points_per_step{k}.bin` /
  `.depth_per_step{k}.bin` / `.intrinsics_per_step{k}.bin` for
  `k=0..refine_steps` (initial + each refinement; `meta.json` `point_steps`);
  C ABI v4 adds `mapggml_options_set_return_per_step` and
  `mapggml_result::{point_steps, points_per_step, depth_per_step,
  intrinsics_per_step}`. Last step is bit-identical to the final outputs;
  validated vs official torch `infer(return_per_step=True)` on the 518 gate
  frame (f16: points med_rel 3.3-4.3e-4, depth 4.0-5.4e-4, fx rel <=2.2e-4).
- **Audit docs**: `FEATURE_PARITY_AUDIT.md` §5a/§5b corrected and expanded
  (MoGe-2 normal head is metadata-driven in the shared builder; non-default
  infer flags `force_projection=False` / `apply_mask=True` / `use_fp16` /
  runtime `refine_steps` override are documented as not exposed; the official
  grid + antialias preprocessing protocol lives in
  `benchmarks/baselines/mapggml_cpp_moge2.py`); README/AGENTS/MODEL_CARDS/
  fleet docs updated to ABI v4; `official parity` medians standardized to
  `statistics.median` (4.82e-5 f16 / 1.36e-4 q8_0).

## [Unreleased] — MoGe-3 Stage B/C: 3-step Sparse3DUNet refiner implemented, gated and optimized (2026-12-22)

### Added
- **MoGe-3 Sparse3DUNet 3-step refiner in C++** (metadata-driven;
  `convert_moge3_to_gguf.py` now ships the 86 `ref.*` tensors by default:
  700-tensor GGUFs, `has_refiner=true`, `refine_steps=3`, `--no-refiner`
  byte-reproduces the 614-tensor Stage-A file). Graph A exposes the points-head
  output {rW,rH,3,1} and the slot-major 1026ch encoder feature; each step
  voxelizes `round(logz*256)` with actual-span tables (no 1024-bin cap — official
  resolution_level=9 runs 960x960 head with spans >1024), runs the 5-level
  sparse UNet (27-way im2col submconv, silu(LN)->conv->silu->conv+x residual
  blocks, per-cell-count mean pool, nearest upsample, encoder_fuse +
  fuse_proj bottleneck conditioner, out_proj) and updates logz; a dedicated
  resize graph bilinearly resizes the final coords before the existing remap.
  Per-step `logz_in` / `out_logz` / `logz_refined` dumps via the existing
  `VGGTOutputs` fields and CLI writer; `meta.json` records `refine_steps`.
- **Gate / official / recon / speed harnesses updated**: `cmp_gate_matrix.py`
  refiner-only rows recalibrated 2026-12-22 (worst-cell x1.5: logz 0.0028/0.018,
  out_logz 0.032/0.042, corr 0.85, |ratio-1| 0.12); `e2e_gate_matrix.sh`
  `REFS[moge3]=/tmp/mapggml/ref/moge3_refin3`; `regen_gate_refs.sh` generates the
  3-step refiner ref with CUDA torch + flex_gemm; `bench_moge_official.py`
  `--refine_steps 3` + `scripts/moge_official_torch_refiner.py` Triton-shim
  baseline wrapper; `compare_reconstruction_moge.py` refine_steps=3 + shim/
  SPCONV-TF32 pin; `bench_torch_moge3.py --refine-steps` (default 3).
- **Speed optimizations**: CUDA device-side index build (patch-0009 kernels;
  per-level pool counts via an optional `pool_cnt_lvl` field added to
  `0002-ggml-cuda.patch`, NULL = pi4 legacy byte-identical; standalone
  `ggml_cuda_refiner_conv0` also added to 0002) — bit-identical to the host
  path; F16-native refiner weights on GPU; pinned CUDA host buffers; Vulkan
  patch-0014 level-0 device conv0; q8_0 refiner dequant-to-F32 load staging on
  CUDA/CPU/Vulkan; dynamic z-domain tables (host + device).

### Results
- **Gate 6/6 PASS** on the 3-step refiner reference: f16/q8_0 x CPU/CUDA/Vulkan,
  end-to-end + step-count + per-step refiner rows (worst out_logz corr 0.9312
  f16 vk / 0.9019 q8_0 cuda; med_rel 0.02007 / 0.02773). Wrong arms still fail
  (1-step GGUF fails step count; zero residual fails ratio/corr; step1-vs-3
  torch corr 0.4457). With identical inputs the CUDA/Vulkan refiner graphs
  match official torch to rel 2.8-3.8e-4, corr 1.000000.
- **Official MoGe harness** ETH3D subset 10, refine_steps=3 both sides:
  32 metric rows per tier; f16 worst |delta| 0.00688 (median 4.82e-5, 0 rows
  > 1e-2); q8_0 worst 0.07103 (fov_x deviation; depth_metric delta1 0.88346
  vs 0.88091). Full Stage-A 141-row results remain historical.
- **Reconstruction** (5 native-aspect geometries, ref3 both sides): f16 depth
  med_rel 0.00023-0.00319, q8_0 0.00045-0.02322 (teaser q8_0 unchanged from
  Stage-A); figures/tables refreshed.
- **Speed** (same session, 518x518 S=1, 3-step): CUDA f16 91.7 ms / q8_0
  89.0 ms vs 137.65 ms official torch 3-step (**1.50x / 1.55x**); Vulkan
  179.9 / 178.2 ms; CPU 5.18 / 5.45 s (no torch CPU refiner arm). C++ refiner
  adds ~52-54 ms vs ~87 ms on torch; refiner breakdown and artifacts under
  `benchmarks/results/moge3/{gate_*,official_refiner_*,refiner_speed_}*2026-12-22*`.

## [Unreleased] — MoGe optional known-FoV input (infer(fov_x=...)) aligned; C ABI v3 (2026-12-22)

### Added
- **MoGe-2 / MoGe-3 optional known horizontal FoV** (official
  `infer(fov_x=...)`): `GeometricInputs::fov_x_deg` (degrees, range (0, 180),
  0 = estimate focal bit-identically to the previous path) + fixed-focal
  `MoGe2Impl::lm_shift_fixed()` (official `solve_optimal_shift`); focal fixed
  as `fx = 0.5/tan(fov_x/2)`, `fy = fx * aspect`. CLI `--fov-x <deg>` and
  `fov_x=<deg>` tokens on `--bin-list` / `--serve` lines; rejected on other
  architectures, out-of-range values and when mixed with pointer priors.
- **C ABI v3**: `mapggml_prior_inputs.fov_x_deg` (`MAPGGML_CAPI_ABI_VERSION`
  2 -> 3; v2 prior entry points unchanged). New `tests/test_moge_fov_capi.cpp`
  + CMake target (PASS on CPU/CUDA/Vulkan with moge2-f16 and CUDA with
  moge3-f16).
- **Official harness `--oracle`**: `scripts/bench_moge_official.py --oracle`
  (GT intrinsics -> `fov_x` on both sides);
  `benchmarks/baselines/mapggml_cpp_moge2.py` forwards GT intrinsics as the
  same `fov_x=<deg>` token the official baseline derives.
- **Two-sided results** (`bench_moge_official.py --oracle`, ETH3D subset 10,
  f16 / q8_0): worst |delta| 0.002493 / 0.000560 (moge2), 0.000314 / 0.001973
  (moge3); fov_x deviation/mae delta <= 2.4e-6; default auto-focal gate re-run
  6/6 PASS each (thresholds unchanged). Evidence:
  `benchmarks/results/moge{2,3}/fov_x_oracle_2026-12-22.txt`,
  `benchmarks/RESULTS.md` §44.

### Changed
- Docs synced: `README.md`, `models/MODEL_CARDS.md` (§3.10-3.11, §8),
  `FEATURE_PARITY_AUDIT.md` (§5a/§5b, ABI v3), `AGENTS.md`,
  `benchmarks/README.md`, `benchmarks/results/README.md`,
  `benchmarks/results/fleet/README.md`, `benchmarks/RESULTS.md` §44,
  `scripts/plot_fleet_comparison.py` ABI string; `run_mapggml.sh` forwards
  `--fov-x`.

## [Unreleased] — C++ native multimodal geometric priors (mapanything / pi3x) + all-priors default fleet protocol (2026-12-21)

### Added
- **GGUF converters retain every official geometric-encoder tensor**:
  mapanything 896 tensors (`ray_dirs_encoder.*` 18, `depth_encoder.*` 18,
  `cam_rot_encoder` / `cam_trans_encoder` / `depth_scale_encoder` /
  `cam_trans_scale_encoder`, `fusion_norm_layer.*`); pi3x 2289 tensors
  (`ray_embed.*` 2, `depth_encoder.*` 343, `depth_emb`, `pose_inject_blk.*`
  90); metadata `mapanything.multimodal=1` / `pi3x.multimodal=1`.
- **C++ multimodal graph + input/output contract**:
  `RuntimeOptions::geom_priors` bits (`rays=1`, `depth=2`, `poses=4`; 0 keeps
  the images-only graph bit-identical); `GeometricInputs` +
  `VGGTRuntime::run(images, geom*, out)`; `VGGTOutputs` gains
  `ray_directions`, `depth_along_ray`, `depth_z`, `non_ambiguous_mask`,
  `non_ambiguous_mask_logits`; mapanything `.local_points.bin` = metric
  `pts3d_cam`, `.depth.bin` = camera-z, `.conf.bin` = 1+exp, `.mask.bin` =
  sigmoid, `.scale.bin` = exp; CLI writes `.ray_directions.bin`,
  `.depth_along_ray.bin`, `.depth_z.bin`, `.intrinsics.bin`,
  `.non_ambiguous_mask*.bin`; CLI flags `--rays/--intrinsics/--depth/
  --depth-z/--poses/--pose-quats/--pose-trans/--is-metric-scale/
  --ignore-depth-scale/--ignore-pose-scale` plus `key=value` tokens on
  `--bin-list`/`--serve`; C ABI v2 (`mapggml_prior_inputs`,
  `mapggml_run_frames_priors`, `mapggml_run_images_priors`, result extras).
- **`scripts/test_multimodal_parity.py`**: two-sided prior parity gate
  (official PyTorch wrapper vs C++ CLI on identical ETH3D frames/prior files):
  **18/18 PASS** across mapanything f16/q8_0/q5_K and pi3x f16/q8_0/q6_K x
  CPU/CUDA/Vulkan. The multimodal GGUFs also pass the images-only gate matrix
  (9/9 each, 2026-12-21).
- **Default fleet arm protocol**: `bench_multiview_fleet.py` /
  `bench_multiview_torch.py` grow `--prior auto|none|all|<modalities>`;
  `auto` (default) feeds ALL available official ETH3D GT priors to
  mapanything (rays + depth_along_ray + pose quats/trans + metric scale) and
  pi3x (pixel intrinsics + z-depth + poses), while the other five models
  remain images-only (no prior interface). Images-only arms stay as the
  explicit ablation. New JSONs: `multiview/{mapanything,pi3x}_*_all_priors.json`
  (C++ default), `multiview_torch_{mapanything,pi3x}_all.json` (official
  PyTorch), `latency_*_all_priors_*` / `latency_*_images_only_1221_*`.
- **Results (identical 50 sets, 518x336, 2/4/8/16 views, equal weight)**:
  - mapanything all priors C++ f16 / q5_K: AUC@5 98.3 / 97.7, ATE 0.0092 /
    0.0088, pointmaps 0.0489 / 0.0489, depth 0.0433 / 0.0435, rot 0.236 /
    0.290°, metric scale 0.0357 / 0.0356 (images-only ablation: 55.4 / 53.7,
    0.0235 / 0.0243, 0.0560 / 0.0571, 0.0458 / 0.0470, 1.267 / 1.314°,
    0.1631 / 0.1629).
  - pi3x all priors C++ f16 / q6_K: AUC@5 88.5 / 86.6, ATE 0.0043 / 0.0050,
    pointmaps 0.0117 / 0.0128, depth 0.0062 / 0.0064, rot 0.407 / 0.481°,
    metric scale 0.2165 / 0.2187 (images-only ablation: 71.3 / 70.2, 0.0152 /
    0.0149, 0.0354 / 0.0353, 0.0290 / 0.0287, 0.716 / 0.792°, 0.2567 / 0.2580).
  - Official PyTorch all-priors matches C++ f16 on the same sets: final
    relative differences mapanything 0.01% pm / 0.04% depth / 0.95% ATE /
    0.001% AUC@5 / 0.08% rot / 0.002% ray / 2.5% scale; pi3x 1.9% pm / 0.7%
    depth / 0.9% ATE / 0.05% AUC@5 / 0.47% rot / 1.3% ray / 0.3% scale.
  - Prior-mode latency (S=2 518², 10×/3 warm-up): mapanything CUDA
    264.2 / 152.2 / 157.3 ms f16/q8_0/q5_K, Vulkan 183.4 / 176.8 / 187.1 ms;
    pi3x CUDA 407.2 / 238.0 / 247.7 ms, Vulkan 716.0 / 721.6 / 771.0 ms (F32
    shader profile). Same-session images-only controls: mapanything CUDA
    250.2 / 132.2 / 132.2, Vulkan 179.3 / 149.6 / 162.5; pi3x CUDA 316.0 /
    208.8 / 215.4, Vulkan 254.1 / 240.2 / 251.3 ms.

### Fixed
- **MapAnything f16 S=16 all-priors OOM**: DPT 3x3 conv im2col reached
  12,237.8 MiB (graph pool 15,068.7 MiB > 24 GB card with staged weights +
  desktop). `conv_2d_f32` now chunks a conv's batch axis when a single im2col
  would exceed 4 GiB: pool 15068.7 -> 7812.1 MiB, per-view outputs bit-identical
  (S=8 old/new binary 9/9 files bit-equal); `MAPGGML_NO_CONV_CHUNK` restores
  the old graph.
- **Vulkan pi3x depth-prior divergence**: the official DINOv2 depth backbone's
  residuals reach ~5e3; the Vulkan fp16 shader profile (`device->fp16`) rounds
  them and diverges catastrophically (prior gate med_rel ~0.95, local_points
  0.95 / conf 2.0), while `GGML_VK_DISABLE_F16=1` fixes it to ~6e-4. CLI now
  auto-enables the F32-accuracy profile for pi3x depth priors (single-shot
  flags and `--bin-list` depth tokens, conservative for `--serve`); C API
  rejects `f32_accuracy=0` for that combination; `BackendOptions` default is
  already true; documented in `vggt_graph.hpp`/`capi.h`.
- **Pi3X `depths` semantics**: official Pi3X `depths` are z-depth maps
  (`depthmap = depth_along_ray * ray_z`), NOT `depth_along_ray`; both C++ and
  torch wrappers/bench scripts now pass z-depth (using depth_along_ray gave pm
  0.077 vs 0.0064 on the 2-set check). `GeometricInputs::depth` docs updated.
- **MapAnything official output contract corrected**: `.local_points.bin` is
  the metric camera-frame `pts3d_cam` (was unit rays), `.depth.bin` is camera
  z-depth (`depth_z`), and the explicit `.ray_directions.bin` /
  `.depth_along_ray.bin` / `.intrinsics.bin` / `.non_ambiguous_mask*.bin`
  files carry the remaining official outputs. Updated
  `scripts/bench_official_eth3d.py` C++ parser, `bench_multiview_fleet.py`,
  `cmp_gate_matrix.py`, `compare_reconstruction_pi3x.py` (mapanything torch
  z-depth on both sides), `make_predictions_npz.py` docs, CLI header.

### Changed
- `scripts/plot_fleet_comparison.py`: default arm tables (C++/torch all-priors
  + images-only ablation), per-view curves, paired wins, prior-mode latency
  table, `fleet_summary.json` prior block; accuracy-vs-latency chart uses
  measured prior-mode latency for mapanything/pi3x; dotted ablation curves.
- `scripts/gen_model_reports.py`: report §3.1 default arm + ablation + two-sided
  torch control; prior-mode latency paragraph; reproduce commands.
- Docs synced to the C++ multimodal integration and all-priors default arm:
  `README.md`, `models/MODEL_CARDS.md`, `benchmarks/README.md`,
  `benchmarks/results/README.md`, `benchmarks/results/fleet/README.md`,
  `FEATURE_PARITY_AUDIT.md`, `benchmarks/RESULTS.md` §43, generated charts /
  reports and model cards (updated GGUF sizes 2.64/1.58/1.15 GB mapanything,
  2.78/1.53/1.20 GB pi3x).
- **HuggingFace `Asher-1/multi_view_recon`**: the 6 mapanything / pi3x GGUF
  files were replaced in place by the multimodal geometric-prior versions
  (`mapanything-{f16,q8_0,q5_K}.gguf`, `pi3x-{f16,q8_0,q6_K}.gguf`; same
  filenames, new sizes) and the model-card README was re-synced to the
  2026-12-21 `models/MODEL_CARDS.md` via `scripts/sync_hf_model_card.py`.

## [Unreleased] — TDX-style ETH3D multi-view becomes the fleet accuracy protocol; MapAnything multi-view root cause (2026-12-17)

### Added
- **Cross-model accuracy protocol: TDX-style ETH3D multi-view**
  (`scripts/bench_multiview_fleet.py`, `benchmarks/results/fleet/multiview/*.json`).
  Views 2 / 4 / 8 / 16, one set per (scene, count) pair = 50 sets
  (13/13/13/11), official MapAnything ETH3DWAI random-walk sampler (seed 777,
  covisibility 0.025), official dense_n_view resolutions (512x336 patch-16,
  518x336 patch-14), equal weight per view count, C++ f16 + shipped K tier via
  each model's `--bin-list` CLI, same official metric code as the 130-set
  bench. Adopted as the fleet accuracy ranking after auditing the
  loopmap-ggml multi-view finding (same sampler/metrics/aggregation; per-model
  JSONs verified to carry row-for-row identical per-view sets). The 130-set
  2-view official slice stays as the C++↔torch parity protocol.
- **`scripts/bench_multiview_torch.py`**: official PyTorch counterpart used to
  verify the MapAnything multi-view result (`benchmarks/results/fleet/multiview_torch_mapanything.json`):
  the official MapAnything forward reproduces all 50 sets like C++ f16
  (per-view AUC@5 56.92/56.92, 61.54/61.54, 56.54/56.48, 46.55/46.79), so
  MapAnything's low multi-view metrics are the checkpoint's images-only
  behaviour on this sampler, not a CLI/evaluator bug.
- **`scripts/diag_mapanything_multiview.py` + `benchmarks/results/fleet/mapanything_rootcause.json`**:
  root-cause controls. Findings: the ray/multi-camera INPUT encoders are
  inactive in images-only mode (outputs equal the official `images_only`
  config to max |diff| 0.0; the 2026-12-21 integration retains those encoders
  and selects them only when `RuntimeOptions::geom_priors` is set); GT rays
  (`calibrated_sfm`) improve 16-view means AUC@5 46.55 -> 59.85, ATE
  0.0390 -> 0.0228, pointmaps 0.0618 -> 0.0532, depth 0.0555 -> 0.0350, ray
  error 1.12 -> 0.28° but still trail vggt-omega (79.0); paired nested-prefix
  walks (33 walks, same frames/order) keep pointmaps/depth flat or improving
  from 2 to 16 views (0.0583 -> 0.0561 / 0.0490 -> 0.0505) while AUC@5
  56.4 -> 51.7 and ATE 0.0160 -> 0.0283 — most of the independent-walk fleet
  drop (56.9 -> 46.8 AUC@5, 0.0066 -> 0.0387 ATE) is set difficulty.
- **Fleet inputs landed in-repo**: `benchmarks/results/fleet/fleet_ref_7models.json`
  (verbatim parent snapshot: latency / torch / GGUF size + 130-set parity) and
  the 12 multi-view JSONs; `.gitignore` un-ignores `benchmarks/results/fleet/*.json`
  and `multiview/*.json`; `benchmarks/results/fleet/README.md` records provenance
  and fairness rules.

### Changed
- `scripts/plot_fleet_comparison.py` now plots the multi-view accuracy
  (accuracy-vs-latency, size-vs-accuracy) and adds the
  `multiview_views_vs_metrics.png` panel; `benchmarks/charts/fleet/fleet_summary.md`
  + all four PNGs regenerated (multi-view table + per-view sweep + legacy
  130-set parity table).
- docs synced to the multi-view headline: `README.md`, `models/MODEL_CARDS.md`
  (§1 table, §1.2 multi-view ranking + §1.2a parity table, per-model cards),
  `benchmarks/README.md`, `benchmarks/results/README.md`,
  `FEATURE_PARITY_AUDIT.md` §6, `run_mapggml.sh` guide, `scripts/gen_model_reports.py`
  + the six generated reports (§3.1 multi-view table), `benchmarks/RESULTS.md` §42;
  benchmark-data section and reproduction commands now describe the multi-view
  data/scripts, while the 130-set 2-view tables are labeled parity everywhere.
- `scripts/bench_multiview_fleet.py` / `scripts/bench_multiview_torch.py`
  force `torch.backends.cuda.matmul.allow_tf32 = False` during metric
  computation: importing MapAnything (via `bench_official_eth3d`) turns TF32
  on globally, and the `bmm` inside `se3_to_relative_pose_error` then corrupts
  small rotation errors — a 2-view `rot_err` moved up to 1.3° and one
  20-point AUC bin flipped vs exact FP32. With TF32 off, re-running
  `bench_multiview_fleet.py --arch mapanything` and `--arch vggt_omega` (f16)
  reproduces the landed JSONs bit-for-bit (every metric mean and per-set row,
  diff 0.0e+00 across 2/4/8/16 views; one arm per prediction-contract branch)
  and the official-PyTorch MapAnything check agrees with C++
  to ≤ 0.03° rot / ≤ 0.001 ATE per set (final means: AUC@5 55.39 vs 55.43,
  ATE 0.02362 vs 0.02352; both reproduce the same independent-walk sweep —
  root-cause controls in RESULTS §42.5).
- `scripts/bench_official_eth3d.py`: added the runtime `np.linalg.linalg`
  shim (upstream `mapanything/utils/metrics.py align()` still spells the
  private alias; numpy 2.4.6 has no `np.linalg.linalg`; submodule stays
  pristine) so the 130-set script runs on the current env.

## [Unreleased] — ggml 0.27.0 + four-patch stack, Vulkan coopmat2 default-off, MoGe CPU closure (2026-12-15)

### Changed
- **ggml upgraded 0.24.0 -> v0.27.0** (`a05c992`, 2026-12-12): the 13-patch
  stack conflict-ported (37/183 hunks rejected) into 15 patches; measured
  parity (same-session 5-arm A/B: CUDA +1.0-1.8%, Vulkan +-0.3%), fleet gate
  69/69 PASS (`benchmarks/results/ggml_upgrade_0270/`, RESULTS §22).
- **Patch stack consolidated to FOUR per-backend patches (2026-12-15)**:
  `0001-ggml-generic`, `0002-ggml-cuda`, `0003-ggml-vulkan`, `0004-ggml-cpu`
  (file-disjoint buckets; old 0001..0018 and per-lever ids map through
  `third_party/ggml-patches/README.md`). `verify_ggml_patch_stack.sh` PASS.
- **Vulkan NV_coopmat2 is off by default since 2026-12-10**
  (`BackendOptions::vk_coopmat2`; `--vk-coopmat2` re-enables it for control
  arms): the coopmat2 shaders round operands to fp16 regardless of weight
  dtype. On moge3 f16 the same cell moves local_points 0.00683 -> 0.00044
  (below CUDA's 0.00113) and runs faster (69.45 -> 63.35 ms); moge2/moge3 gate
  thresholds were recalibrated 2026-12-10 (RESULTS §14.8). This falsified the
  2026-12-08 "Vulkan floor is a checkpoint property" reading.
- **Vulkan attribution/lever sessions 2026-12-13/14** (patches folded into
  `0003-ggml-vulkan`): matmul occupancy tile, B-type F16 pre-convert, GEMV
  rows-per-workgroup (shape-gated), per-node GPU timestamps + probes;
  FLASH_ATTN K/V F16 scratch measured negative (RESULTS §23-§28).
- **mapanything local delta removed**: `third_party/mapanything-patches/`
  and `scripts/apply_mapanything_patches.sh` deleted; the submodule is pinned
  pristine upstream (the `np.linalg.linalg.svd` alias still resolves on
  numpy 1.26/2.2).
- **MoGe CPU gap closed (2026-12-15)**: a direct 3x3 F32 conv with fused
  replicate pad + bias and an explicit AVX2 4x3 F32 SGEMM microkernel
  (bit-exact), both in `0004-ggml-cpu.patch`: moge2 CPU 1.21 s f16 / 1.22 s
  q8_0 vs torch 1.58 s (1.31x / 1.30x), moge3 1.37 s / 1.37 s vs 1.75 s
  (1.28x / 1.28x). All three backends are now ahead of official torch
  (RESULTS §41). Fleet gate 69/69 PASS on the shipped 0.27.0 binaries
  (`benchmarks/results/gate_matrix_fleet_2026-12-15.log`; tracked per-arch
  moge logs `gate_matrix_moge{2,3}_2026-12-15.txt`).

### Docs
- Synced `models/MODEL_CARDS.md`, `README.md`, `benchmarks/README.md`,
  `benchmarks/results/README.md`, `benchmarks/results/gate_matrix.md`,
  `AGENTS.md` §8, `FEATURE_PARITY_AUDIT.md`, `MoGe-3_EVALUATION.md` and the
  HuggingFace model-card README (`Asher-1/multi_view_recon`) to the
  2026-12-15 state; `scripts/gen_moge2_report.py` /
  `scripts/gen_moge3_report.py` updated and both reports regenerated; the
  completed MoGe-2 execution ledger `TODO.md` removed (its content lives in
  CHANGELOG / RESULTS §12 / MODEL_CARDS §3.10).

## [Unreleased] — MoGe-3 completes the five-piece suite; a chart-provenance guard (2026-12-09)

### Added
- **Official MoGe harness for moge3.** `scripts/bench_moge_official.py` grows
  `--arch {moge2,moge3}`, which selects the metric suite, the benchmark config
  and the torch baseline version/refine_steps TOGETHER — they are one protocol,
  not three independent knobs. moge3 runs `--mg moge3` +
  `configs/eval/moge3.json` + `--version v3 --refine_steps 0`. Benchmarks with
  no local `data/eval/<name>` are skipped with a warning and recorded in a
  `config_<tag>.skipped.txt` sidecar; naming one explicitly via `--benchmarks`
  is an error instead, so a typo can never silently shrink a run. moge2's
  invocation is unchanged.
- **`scripts/moge_env.py`.** Resolves ONE interpreter + PYTHONPATH for both
  sides of an official run. The v3 path needs `flex_gemm` (Triton) because
  `moge/model/v3.py` imports it at MODULE scope even at `refine_steps=0`, and
  no interpreter here has CUDA torch + `utils3d_moge` + `flex_gemm` together.
  The pure-python `utils3d_moge` / `pipeline` packages are symlinked ALONE into
  a shim dir — prepending the donor's whole site-packages shadows the target's
  own `torch` and dies with "PyTorch has loaded the `torch/_C` folder ... rather
  than the C extensions". The harness's real import chain is then probed and
  any further pure-python gap shimmed, so a missing dependency surfaces once
  instead of once per bench attempt. `flex_gemm`, `torch`, `numpy` and friends
  are on a never-shim list.
- **`scripts/gen_moge3_report.py`.** A separate generator rather than a flag on
  `gen_moge2_report.py`: moge2's generator carries three moge2-only
  investigations (the `fov_x` solver root cause, the teaser `metric_scale`
  decomposition, the scale-head quantization probe) that have no moge3
  counterpart and would read as fabricated under a moge3 heading.
- **Normal-map figures and metrics** in `compare_reconstruction_moge.py`
  (`--arch moge3`): a `recon_normal_comparison*.png` per configuration plus
  `normal med_rel` / `normal cos` columns, both restricted to pixels valid on
  BOTH sides — torch leaves `normal` unmasked at `apply_mask=False` while the
  C++ CLI writes zeros outside the mask, so a full-frame comparison would score
  a serialization choice rather than the model.
- **`bench_torch_moge3.py --device cpu`**, so a CPU-vs-CPU ratio can be
  computed; the CUDA sync is now guarded, since a CPU run has no CUDA stream to
  wait on.

### Fixed
- **`plot_charts_model.py` could chart the wrong model.** `e2e_gate_matrix.sh`
  writes every cell to the SAME `/tmp/gate_matrix/out` prefix, so a stale path
  silently produced a parity scatter of whatever the last cell wrote —
  regenerating moge2's chart that way gave local_points corr 0.97108 and depth
  corr **-0.44055** from a moge3 q8_0 Vulkan dump. The dump sizes matched (both
  1x518x518x3), so `reshape` raised nothing. `check_cpp_prefix()` now reads the
  CLI's own `<prefix>.meta.json` and refuses a dump whose gguf stem is not this
  arch, or whose quant is not the f16 the title asserts. See AGENTS.md pitfall
  #52.
- **A malformed markdown header** in the moge3 reconstruction tables: appending
  the normal columns with `header[:-1] + " normal ..."` fused `mask px` and
  `normal med_rel` into one column.

### Verified
- **Official MoGe harness, moge3 f16 CUDA**: 141 metric rows over 8 benchmarks
  / 5462 images, median |delta| 7.18e-5, p95 8.16e-3, worst 0.06500 (Sintel
  `fov_x` deviation). **All 6 rows over 1e-2 are `fov_x`** (3 deviation + 3
  mae) — the same chaotic-metric family as moge2.
- **Real-scene reconstruction**: 5 configurations x 4 figures. f16 depth
  med_rel 0.00005-0.00300, normal med_rel 0.00044-0.00263, normal cosine
  >= 0.999997.
- **Same-session CPU pair** for moge3: torch 2348.41 ms vs cpp 2630.4 / 2627.2
  ms -> 0.89x / 0.89x. CPU is not a speedup path, consistent with moge2.
- moge2's committed `parity_scatter.png` was restored after the bad
  regeneration; `git status` on `benchmarks/charts/moge2/` is clean.

### Still open
- Synth4K (the 9th benchmark in `configs/eval/moge3.json`) has no local
  `data/eval/Synth4K`, so the run covers the other 8. Both sides see the same
  sets, so this is a data gap and not a protocol difference.
- The `normal` metric group is structurally unusable in the official harness:
  no benchmark in `moge3.json` ships a GT normal map, and the official torch
  baseline never returns `pred['normal']`.
- Stage B/C (the `Sparse3DUNet` refiner) is still not started — see
  `MoGe-3_EVALUATION.md` §8.

## [Unreleased] — MoGe-3 Stage A: the normal head ships, the refiner does not (2026-12-08)

### Added
- **MoGe-3 (`Ruicheng/moge-3-vitl`), Stage A = `refine_steps=0`.** New
  `scripts/convert_moge3_to_gguf.py`, `scripts/spy_torch_moge3.py`,
  `scripts/bench_torch_moge3.py`, a `MoGe3Impl : MoGe2Impl` builder registered
  as `general.architecture="moge3"`, and `models/gguf/moge3-{f16,q8_0}.gguf`
  (0.67 / 0.40 GiB, 614 tensors). Both GGUFs are on HuggingFace
  `Asher-1/multi_view_recon`.
- **The normal head.** A third ConvStack over the same neck outputs, built only
  when the GGUF says `has_normal_head` (so a moge2 GGUF is untouched), plus the
  `.normal.bin` output — `F.normalize(dim=-1)` on the host, zeroed outside the
  mask. The loader / `VGGTOutputs::normal` / CLI branch already existed; this
  release wires the graph and the host math.
- **`strict_mask_gate()`.** moge3 folds the official `points[...,2] > 0` into
  the mask before deriving depth / mask / normal; moge2's shipped tier does not
  (its gate and bench archives are calibrated to that), so it stays off there.
- **A `moge3` threshold table in `cmp_gate_matrix.py`** and moge3 rows in
  `e2e_gate_matrix.sh` / `run_mapggml.sh` / `regen_gate_refs.sh`.

### Decided
- **Stage A only.** The `Sparse3DUNet` depth refiner is NOT converted: all 86
  `refiner.*` tensors are dropped and `moge3.refine_steps = 0` is written into
  the metadata, so the shipped model produces the **un-refined** point map.
  `refine_steps=0` is a legitimate upstream mode, but MoGe-3's fine-detail gain
  is absent. `MoGe-3_EVALUATION.md` carries the stage B/C path and the five
  items that must be verified before it starts.

### Verified
- `bash scripts/e2e_gate_matrix.sh` **69/69 PASS, 0 FAIL** (the previous 63 plus
  moge3's 6) — no other architecture regressed.
- moge3 gate, all six cells: local_points 0.00033-0.00683, depth
  0.00035-0.00746, mask 0.000019-0.000801, scale 0.000235-0.006113, **normal
  0.00004-0.00150**.
- Same-session latency (518x518, S=1): CUDA moge3 **38.0 ms f16 / 35.4 ms
  q8_0** vs torch 39.95 ms; moge2 32.7 / 30.1 vs torch 38.03 ms. Vulkan
  89.5 / 88.2 (moge2 74.9 / 74.5); CPU 2601.8 / 2573.9 vs torch 2223.7 ms
  (moge2 2292.8 / 2287.3 vs 2049.4).

### Known / not done
- **moge3's Vulkan f16 floor is 3.6x moge2's** (0.00683 vs 0.00190). Four
  measurements attribute it to the checkpoint, not to this integration: the
  normal head is bit-identically irrelevant (patching `has_normal_head` to false
  gives the same numbers), an f32 moge3 GGUF shows the same floor while an f32
  moge2 GGUF does not, CPU/CUDA sit at moge2's level, and q8_0 is *more*
  accurate than f16 on Vulkan. moge3 therefore has its own thresholds.
  **SUPERSEDED 2026-12-10 (see the top entry): the floor was NV_coopmat2, not
  the checkpoint.**
- **The normal head costs cpp more than it costs torch** (+5.3 ms vs +1.92 ms on
  CUDA), so moge3's CUDA speedup (1.05x) trails moge2's (1.16x). The cpp
  ConvStack head is the obvious next optimization.
- **CPU is not a speedup path** for either model (0.85-0.90x).
- **Incomplete by the repo's own five-piece standard**: the official MoGe
  harness and the real-scene reconstruction comparison have not been run for
  moge3, and there are no charts under `benchmarks/charts/moge3/`.

## [Unreleased] — MultiViewRecon: the cpp_ggml stack becomes its own repository (2026-12-08)

### Changed
- **Repository split.** `map-anything-ggml`'s `cpp_ggml/` directory is now the
  repository root of **MultiViewRecon**; the python framework (training, data
  processing, the benchmark harness) is no longer part of this repo. History is
  preserved: this is a clone of `map-anything-ggml` at `4004b3f` with the
  upstream tree removed and `cpp_ggml/*` moved to the root with `git mv`, so
  every cpp_ggml commit is still reachable.
- **Upstream framework is a submodule.** `third_party/mapanything-src` points at
  `facebookresearch/map-anything` @ `3d10cf7` (upstream `main` at the time),
  `--depth 1`, next to the other model sources. Only two local commits ever
  touched upstream files; their squashed delta is
  `third_party/mapanything-patches/0001-mapanything-local-delta.patch`
  (5 files, +7/-9), applied idempotently by
  `scripts/apply_mapanything_patches.sh`. It carries the
  `np.linalg.linalg.svd` -> `np.linalg.svd` typo fix in
  `mapanything/utils/metrics.py:align()` — the upstream spelling raises
  `AttributeError` on the first call — and the `--output_dir` default
  `<repo-root>/data/map-anything-benchmarking`. (Removed 2026-12-15 — see the
  top entry: the submodule is pinned pristine and no patch applier ships.)
- **Path contract in the scripts.** `REPO` and `CPP` now both resolve to this
  root (they used to differ by the `cpp_ggml/` level); every `import mapanything`
  goes through `third_party/mapanything-src`; `REPO/assets`, `REPO/benchmarking`
  and the two `REPO/cpp_ggml/models/pytorch` ckpt paths were re-pointed.
  `run_mapggml.sh` initializes `mapanything-src` and applies the delta patch on
  demand (`check_submodules mapanything-src`), and `regen_gate_refs.sh` applies
  it up front. CMake, `apply_ggml_patches.sh` and
  `verify_ggml_patch_stack.sh` needed no change — they are all relative to their
  own location.
- **Documents use relative links.** The 98 absolute
  `github.com/Asher-1/map-anything-ggml` URLs (mostly figure links) became
  relative, so the docs render in a checkout and do not depend on the remote
  name; the `../AGENTS.md` link left over from the old nesting level was
  corrected. `.gitignore`'s three `cpp_ggml/`-prefixed rules became
  root-relative, and `models/gguf` / `models/pytorch` lost their trailing slash
  so a symlinked model directory is ignored too.

### Verified
- `scripts/verify_ggml_patch_stack.sh` **RESULT: PASS** — 0001-0007 replay
  byte-identical against a fresh worktree, reverse back to pristine HEAD.
- Fresh CUDA / CPU / Vulkan builds from a clean clone (ggml `456172e-dirty`,
  i.e. the patch stack applied).
- `bash scripts/e2e_gate_matrix.sh` **63/63 PASS, 0 FAIL** (all eight models x
  their shipped tiers x CPU/CUDA/Vulkan), plus the vggt-omega parity gate.
- `dump_torch_vggt.py` regenerated the vggt-1b reference from
  `third_party/vggt-src`, and the `mapanything` / `eval_cpp_cli` /
  `compare_reconstruction_moge` import paths resolve against
  `third_party/mapanything-src`.

### Not carried over
- `data/` (29.8 GB: `eval` 5.5 G, `map-anything-benchmarking` 19 G, `moge-eval`
  5.3 G) is gitignored and therefore absent from a fresh clone — re-download
  with the patched `data_processing/download_and_extract_benchmarking_data.py`
  or point the scripts at an existing tree.
- `models/gguf` (35 GB) and `models/pytorch` (37 GB) are gitignored as well.

## [Unreleased] — cpp_ggml CUDA staging granularity: pi4 scale floor + moge2 F16 im2col + replicate pad + F16 GEMM accumulator + im2col tiling + conv_transpose GEMM (2026-12-08)

### Added
- **ggml patch `0007-ggml-generic-convt-gemm.patch`** — the `k==s==2`
  conv_transpose runs as four cuBLAS GEMMs plus a phase scatter instead of the
  per-output-pixel `c_in` dot product. `oh = 2*ih+kh, ow = 2*iw+kw`, phase
  `p = kh*2+kw` turns `O_p[co, pix] = sum_ci Wp[p][co, ci] * X[ci, pix]` into a
  plain GEMM; `X` is already `[Cin, NP]` row-major in ggml order, only `W` needs
  a one-off repack (its ne layout interleaves the phase into the fastest axis).
  6.9x / 6.8x / 5.8x on the three moge2 shapes (3.4 -> 31.5 TFLOPS), **q8_0
  32.76 -> 29.37 ms, f16 37.71 -> 33.51 ms** end to end. The rewrite lives inside
  the op with pool buffers precisely because a 6-D interleave cannot be
  expressed with ggml's 4-D views. `MAPGGML_NO_CONVT_GEMM` is the A/B control.
- **ggml patch `0006-ggml-generic-im2col-adjacent-iow.patch`** — the CUDA im2col
  kernel gives one block 4 adjacent `iow` instead of 1, so with `s0==1` the 9x
  window taps land on consecutive elements of the same src cache line. Upstream
  gathers 576 elements over 64 channel planes 1.41 MB apart, so every tap misses
  to L1 and the kernel runs at 273 GB/s on a ~1000 GB/s part — the 34.7% im2col
  share was **not** bandwidth bound. Microbench 2.4-2.9x; **f16 43.3 -> 35.3 ms
  (-18.5%), q8_0 40.8 -> 32.9 ms (-19.6%)**. **Bit-exact** (all four moge2
  outputs hash identically with and without it); `MAPGGML_NO_IM2COL_TP4` is the
  A/B control. The four `(src, dst)` type pairs are declared in `im2col.cuh` so
  the template dispatch inside `im2col_cuda()` stays clear of 0001's hunks.
- `scripts/bench_torch_moge2.py` — the official torch reference arm of the
  same-session three-way speed comparison (fp32 weights, `num_tokens =
  (H//14)*(W//14)`, `apply_mask=False`, `use_fp16=False`, matching
  `spy_torch_moge2.py`). The `infer()` defaults would resolve `resolution_level=9`
  to `num_tokens=3600` and resize the image, which is a different model run.
- **ggml patch `0005-ggml-generic-f16-gemm-fp32-accum.patch`** — F16 x F16 GEMMs
  accumulate in **FP32** (`CUBLAS_COMPUTE_32F`) instead of upstream's FP16
  (`CUBLAS_COMPUTE_16F`), **opt-in** through `MAPGGML_F16_GEMM_ACC32` (default =
  upstream, because the change is not universally better — see Changed). Upstream
  only reaches FP32 compute (and F32 *operands*, losing the F16 bandwidth win)
  through `prefer_f32_output`, which fires on Volta / RDNA4 / CDNA and therefore
  never on SM 8.9. A uniform `get_compute_type()` accessor is added to the
  F32/BF16 traits as well: a dependent `traits::compute_type()` cannot be parsed
  while one specialisation exposes it as a variable. `verify_ggml_patch_stack.sh`
  replays 0001-0005 from HEAD byte-identically (`RESULT: PASS`).
- Two new hooks in `VGGTRuntime`, both defaulting to no-op / empty so no arch
  that does not override them changes behaviour: `f16_native_prefixes()` (which
  GGUF-F16 tensors stay F16 on CUDA instead of being widened to F32) and
  `configure_backend_env()` (backend knobs a model must set before the first
  kernel runs). A/B knobs `MAPGGML_NO_F16NATIVE`, `MAPGGML_F16NATIVE_PREFIXES`
  (attribution probe) and `MAPGGML_NO_F16ACC32`.
- `MoGe2Impl::f16_native_prefixes()` (`bb.` / `shead.`, 147 tensors) and
  `MoGe2Impl::configure_backend_env()` (sets `MAPGGML_F16_GEMM_ACC32`).
- **ggml patch `0004-ggml-generic-pad-replicate.patch`** — a third `GGML_OP_PAD`
  mode (`op_params[8] == 2`, edge clamp) exposed as `ggml_pad_ext_replicate()`.
  No new op enum and no new file: `ggml_pad_ext()` already carries a mode in
  `op_params[8]` (0 = zero, 1 = circular), so replicate is one more branch in
  `pad_f32`. CUDA-only by design — the CPU op is a zero/circular template pair
  and the Vulkan shader reads `op_params[8]` as a circular flag, so the builder
  keeps the concat chain there and CPU/Vulkan stay byte-for-byte unchanged.
  `verify_ggml_patch_stack.sh` replays 0001-0004 from HEAD byte-identically
  (`RESULT: PASS`).
- Two new **prefix hooks** in `VGGTRuntime::stage_weights()`, both defaulting to
  EMPTY so no arch that does not override them changes behaviour:
  `cuda_dequant_prefixes()` (which quantized tensors are staged F32 on CUDA,
  finer-grained than the all-or-nothing `dequant_quant_on_cuda()`) and
  `f16_weight_prefixes()` (which F32 weights are stored F16 on CUDA, to reach
  the F16 im2col path). A/B knobs `MAPGGML_CUDA_DEQUANT_PREFIXES`
  (comma-separated prefixes, `none` = native int8) and `MAPGGML_NO_F16CONV`
  (set-but-empty also disables, so an "on" run must UNSET it).
- `Pi4Impl::cuda_dequant_prefixes()` — the eight prefixes that are NOT the
  scale head (359 of 366 quantized tensors).
- `MoGe2Impl::f16_weight_prefixes()` (`neck.` / `phead.` / `mhead.`) plus
  `conv_2d_p16_moge` / `conv1x1_moge` / `conv3x3_rep_moge`, the F16 im2col
  conv path (biases and the resamplers' conv_transpose weights stay F32 —
  `ggml_add` does not type-check and `ggml_conv_transpose_2d` is F32-only).

### Changed
- **pi4 q8_0 CUDA metric scale 0.00682 -> 0.00468**, i.e. it now matches the CPU
  cell (0.00501) at the same latency. Per-prefix attribution on the gate frames
  showed **326 of the 366 quantized tensors are numerically INERT** — every
  weight consumed through `w16()`/`w16s()` is `f16(dequant(q8_0))` whether it is
  staged F32 (retyped at load) or left quantized (in-graph dequant+cast), so
  staging them only moves the cast from per-inference graph nodes to load time
  (245 island weights / 1 MB -> 371 / 529 MB). Only `ref.network` (geometry),
  `gdec.` (scale 0.00497 -> 0.00468) and `shead.` (0.00497 -> **0.00765**) are
  active, and the scale is fully determined by `{gdec., shead.}`. **The floor is
  the q8_0 WEIGHT error, not the arithmetic**: `--f32-accuracy` (every Q8_0
  weight dequantized per call, TF32 off) is the WORST variant on these frames
  (0.00894) while the f32 weight tier reaches 0.00041. Gate 63/63 PASS, official
  130-set bench `metric_scale_abs_rel` 0.208470 -> 0.208358 with every other row
  identical to the 6th decimal. Same-session speed: torch fp32 179.3 ms vs cpp
  q8_0 152.57 ms (**1.18x**), and the staging itself is worth 11.4 ms (7.5%) over
  native int8 at +1.07 GB VRAM. This supersedes the old hook comment that blamed
  MMQ's q8_1 activation noise.
- **moge2 CUDA is now faster than the official torch `infer()`.** `nsys` showed
  `im2col_kernel<float,float>` at 31.3% of the kernel time (15.55 ms of 49.7 ms);
  an F16 im2col dst halves its write traffic and drops the f16->f32->f16 round
  trip. Same-binary interleaved A/B (`MAPGGML_NO_F16CONV`): q8_0 48.42 -> **43.65
  ms (-9.9%)**, f16 56.62 -> **51.87 ms (-8.4%)**; against torch fp32 45.2 ms in
  the SAME session that is **1.04x faster** on q8_0, where the 12-07 build was
  1.27x slower. Gate 6/6 PASS (f16 CUDA depth 0.00051 -> 0.00170, gate 0.0032;
  q8_0 CUDA depth 0.01977 -> 0.02040, gate 0.03; CPU/Vulkan bit-for-bit unchanged,
  the `scale` column does not move at all because the scale head is a CLS-token
  MLP, not a conv). The first attempt measured nothing because the exclusion
  rule `name.find(".resamplers.")` also caught the resamplers' `.1.weight` — an
  ordinary 3x3 conv and the LARGEST im2col in the graph (592x592), i.e. 17 F32
  im2cols worth 10.4 ms; narrowing it to `.resamplers.` + `.0.weight` took the
  staged set from 41 to 62 weights.
- **moge2's REPLICATE pad was 144 of the graph's 146 concat nodes.** Re-profiling
  the build above put `concat_cont` at 4.83 ms (10.0%) and `cpy_scalar` at
  1.78 ms; `--dot` on the graph shows the shapes are all pad intermediates
  (`[594,594,64]`, `[594,593,64]`, `[593,592,64]`, ... — only `[37,37,1026]` and
  `[1024,1370]` are real concats), i.e. `pad_replicate_moge` built each ring out
  of four FULL-TENSOR concats plus four edge conts. One ring at level 4 is
  594x594x64 = 90 MB, so the chain moved ~720 MB where one kernel moves 180 MB.
  With patch 0004 the ring is a single `ggml_pad_ext_replicate` kernel:
  `concat_cont` disappears from the profile, `pad_f32` is 36 instances / 1.34
  ms, `cpy_scalar` drops 149 -> 77 instances. Same-binary interleaved A/B
  (`MAPGGML_NO_PADREP`): q8_0 43.66 -> **40.16 ms (-8.0%)**, f16 51.97 -> **48.45
  ms (-6.8%)**. **Bit-exact** — all four outputs hash identically, because the op
  is a pure gather — so the gate cells do not move at all. Cumulative on q8_0
  CUDA against torch's 45.2 ms: 58.1 ms (12-07, 1.27x slower) -> 43.65 (F16
  im2col, 1.04x) -> 40.16 (pad, 0.89x).
- **moge2's f16 tier now matches the official torch `infer()` too.** The gap was
  one line: `stage_weights()` widens every GGUF-F16 tensor to F32, so the f16
  tier's linears ran the **TF32** GEMM (17.88 ms = 31.7% of its kernel time,
  159 `cutlass s1688gemm` instances) instead of the F16 tensor-core path.
  Keeping the 147 F16 linears F16 **failed the gate** on its own (lp 0.00488, fx
  0.002731, scale 0.004778) — attribution by prefix isolated it to `bb.` (24
  blocks of 1024/4096-wide inner products) while `shead.` alone got *better*.
  The cause was **FP16 accumulation**, not operand precision: with patch 0005's
  FP32 accumulator the same F16 weights reach lp **0.00016** / depth 0.00012 /
  scale **0.000099**, i.e. **8x better than the widened baseline** (0.00130 /
  0.001209) *and* faster. Same-session three-way: torch fp32 45.70 ms vs cpp
  f16 **45.63 ms (0.998x)** and q8_0 **42.93 ms (0.939x)**; lever A/B f16 52.12
  -> 46.21 ms (**-11.3%**), weight buffer 1.27 -> 0.67 GB. Patch 0005 is opt-in
  because pi4's F16 island writes its dst F16 through 0001's `direct_out` path
  and gets **3.3x worse** on the metric scale (0.00468 -> 0.01538) under FP32
  accumulate — pi4's q8_0 CUDA cell stays bit-identical
  (md5 `80c96cfa6a` / `e1ad5e7d31`).

- **moge2 f16/q8_0 CUDA 45.63 / 42.93 ms -> 31.67 / 29.16 ms** — the two new
  generic CUDA patches (im2col adjacent-iow tiling, bit-exact; k==s conv_transpose
  as cuBLAS GEMMs) take both tiers from "at parity with upstream" to **1.42x /
  1.55x faster than the official torch `infer()`** (45.07 ms, five alternating
  rounds on a cold GPU, min of the per-process p50s; spread 31.67..31.73 /
  29.16..29.19 ms). The 12-07 build was 1.27x SLOWER (58.1 ms). CPU and Vulkan
  are untouched — both patches are CUDA-only. Gate **63/63 PASS**, moge2 6/6.
- **The one precision cost of the round is patch 0007.** 0006 is bit-exact
  (md5 identical); 0007 rounds the conv_transpose input to F16 before the GEMM,
  so moge2 f16 CUDA moves lp 0.00016 -> 0.00028, depth 0.00012 -> 0.00062 and
  fx 0.00027 -> 0.00079 (the fx cell is now at 79% of its 0.001 floor, was 26%).
  The recon f16 depth column moves +0.00006..+0.00035. Keeping `X` F32 through a
  TF32 GEMM would be WORSE, not better (10 vs 11 mantissa bits).

### Not shipped (measured, recorded)
- **cuBLAS writing the F32 dst directly out of an F16/FP32-accumulate GEMM**
  would drop the F16 `dst_temp` + `to_fp32_cuda` round trip
  (`convert_unary<__half,float>`, 1.74 ms over 197 instances) — but cuBLAS then
  picks `ampere_s1688gemm_fp16_..._tn`, a kernel **without** the `f2f` marker,
  i.e. it silently falls back to FP16 accumulation: lp 0.00016 -> 0.00144,
  scale 0.000099 -> 0.001529. `CUBLAS_COMPUTE_32F_PEDANTIC` recovers only part
  (lp 0.00061, fx 0.000826). The "free" 1.74 ms is an FP16-accumulate
  regression in disguise.
- **moge2 pad emitting F16** (so im2col would read half the bytes): costed, not
  attempted. `GGML_OP_PAD` is src-type-preserving, so an F32 conv input needs a
  cast kernel in front (90 MB read + 45 MB write at level 4) to save only 45 MB
  of im2col reads — the 3x3 window already amortises the read through cache and
  the write (9x the input, already F16) dominates. Net loss.
- moge2 encoder F32 staging on CUDA (`MAPGGML_CUDA_DEQUANT_PREFIXES=bb.`, the
  lever pi4 uses): scale error 7.7x better (0.014087 -> 0.001837, depth 0.02040
  -> 0.00467) but +22.8% latency (43.65 -> 53.62 ms, back to 1.19x slower than
  torch). Rejected because the task is speed parity with upstream; it stays
  available as an opt-in knob.

## [Unreleased] — cpp_ggml MoGe-2, the first monocular model (2026-12-07)

### Added
- **MoGe-2 (`Ruicheng/moge-2-vitl`) end-to-end in C++/ggml** — the repo's eighth
  architecture and its first MONOCULAR one (`general.architecture="moge2"`,
  S must be 1). DINOv2 ViT-L/14 encoder with taps + ConvStack neck and two
  heads (points / mask) + a CLS-token scale MLP, plus the host-side
  `recover_focal_shift` / `force_projection` post-processing that the official
  `infer()` performs. New **monocular output contract**: `.local_points.bin`
  (metric camera-frame pointmap), `.depth.bin`, `.mask.bin`,
  `.intrinsics.bin` (normalized 3x3, cx = cy = 0.5), `.scale.bin`;
  `meta.json` records `layout.pose = "none"`. `--out-size <H> <W>` reproduces
  the official "resize the head output to the ORIGINAL image size" behaviour.
- `scripts/convert_moge2_to_gguf.py` (QTYPES ctypes drift guard, `coerce()` in
  `main()`, qkv-split-aware `_LINEAR_PAT`, non-Linear tensors kept F32),
  `scripts/spy_torch_moge2.py`, `scripts/bench_moge_official.py`,
  `scripts/compare_reconstruction_moge.py` (now with `--native` for the
  official `round()` grid + non-square `--out-size` path), `scripts/gen_moge2_report.py`
  and `scripts/diag_moge2_fov.py` (the per-sample fov probe).
- `scripts/diag_moge2_teaser.py` + `scripts/diag_moge2_shead.py`: the two probes
  that attribute a `metric_scale` discrepancy to the CLS token rather than to the
  `shead.*` weights (see Changed below).
- `benchmarks/baselines/mapggml_cpp_moge2.py`: a drop-in replacement for
  `baselines/moge.py` under the official `moge/scripts/eval_baseline.py`
  harness; one `vggt-cli --serve` process per shape so the 1.3 GB weights and
  the built graph stay resident.
- `run_mapggml.sh` registry entry (`--models moge2`, infer forces `s=1`);
  `plot_charts_model.py --arch moge2`; `make_predictions_npz.py` monocular
  branch; `e2e_gate_matrix.sh` per-arch `VIEWS` (moge2 forces S=1 and derives
  the frame file from view 0 of the S=2 matrix frames); `cmp_gate_matrix.py`
  moge2 branch with per-quant thresholds calibrated to its own noise floor.
- Gate matrix **63/63 PASS** with moge2's six cells added
  (`benchmarks/results/gate_matrix_fleet_2026-12-07.log`); zero new ggml
  patches — `scripts/verify_ggml_patch_stack.sh` → RESULT: PASS, stack still
  0001/0002/0003.

### Fixed
- **`MoGe2Impl::lm_shift` solved nothing on ~9% of ETH3D images.** It took a
  finite-difference Hessian of the scalar cost with `h = 1e-6` and floored it
  with `std::max(..., 1e-12)`. The second difference of a cost of order 1 is
  `~H*1e-12` while the cost's own double rounding is `~1e-15`, so on some
  images the estimate landed `<= 0`; the floor then turned "no curvature
  information" into `step = -g/(1e-12*(1+lambda)) ~ 1e13`, every trial was
  rejected, `lambda` ran past 1e12 and the loop broke with `shift` still at 0 —
  cost ~1000x the optimum and `fov_x` off by 15-18 degrees. This was the whole
  `fov_x` tail of the official bench (17 of 191 rows above 1e-2, worst ETH3D
  deviation torch 2.074 vs cpp 1.399). Replaced by the ANALYTIC gradient and
  Gauss-Newton Hessian of the residual vector (`J^T J >= 0` by construction,
  so the state is unreachable). A faithful Python port reproduced both
  failures on torch's OWN point map — ruling out the point map, the protocol
  and the K convention — and after the fix matches scipy on 23/23 ETH3D
  samples (`benchmarks/results/moge2/fov_diag.json`; affected samples were
  `pipes/DSC_0639` and `terrains/DSC_0658`, now +0.037 / +0.117 degrees).
- `make_predictions_npz.py` crashed for EVERY family: it parsed
  `meta.json`'s `layout.depth` as three integers, but `cli.cpp` writes the
  literal `"S,<oH>,<oW>"` (the leading `S` is a label for the view axis), so
  every invocation raised `ValueError: invalid literal for int() with base
  10: 'S'`. Regression-tested on all four families (vggt / pi3 / dust3r /
  moge2) plus the `--out-size` path.

### Changed
- `bench_moge_official.py` gained `--merge-only`, so one side can be re-run
  after a builder fix without burning GPU time re-running the unchanged side.
- **The official MoGe bench now covers BOTH quant tiers.** Previously only f16
  (the `--gguf` default) ran the 10-benchmark / 7500-image protocol, so q8_0 was
  covered by the gate matrix and the reconstruction cases only. The q8_0 row
  re-runs just the cpp side and merges against the unchanged `torch_full.json`:
  191 rows, median |delta| 1.4e-4, max |delta| 0.125 (vs f16's 6.7e-5 / 0.047),
  and **no non-`fov_x` row above 0.0067**. Every metric group degrades 1.3-2.7x
  from f16 to q8_0. The q8_0 run used a different CUDA-torch interpreter than
  the f16 one (2.10.0+cu128 vs 2.6.0+cu124); the resulting metric difference was
  measured on a shared subset at 2.8e-8, i.e. 5000x below the smallest delta.
- **`metric_scale` is documented as a q8_0 sensitivity, not a defect.** The
  official `infer()` computes `depth = (z_raw + shift) * metric_scale` and
  `metric_scale` never sees the recovered intrinsics, so a CLS-token error lands
  1:1 on every output pixel. On the OOD `assets/teaser.png` the q8_0 scale is off
  by 6.4%, which is 88% of that case's 0.073 depth med_rel (dividing each side's
  scale out drops it to 0.0087; removing a constant offset takes it to 0.00046).
  Fake-quantizing only the `shead.*` weights accounts for 3.0% of that error, so
  excluding them from the converter would buy nothing (they are 0.54% of the
  file) — 97% is q8_0 noise already in the CLS token. The CPU backend is 8x
  better because `MoGe2Impl` inherits the base `cpu_dequant_prefixes() = {"bb."}`,
  staging the q8_0 encoder as F32. No code change was made; opting into
  `dequant_quant_on_cuda()` (as pi4 does) is a tier trade-off, left open.

## [Unreleased] — cpp_ggml pi4 phase 2 (2026-11-22)

### Added
- pi4 tracking heads fully ported to C++/ggml: MotionDecoder (8 steps + modulation), Tracker (4-step correlation + convex upsample), MotionMask (16-block Hiera + FPN), host lift_tracks; `--tracking` CLI flag writes `.tracks/.visibility/.track_conf/.dynamic_mask/.tracks_3d/.motion`
- All 1559 official pi4 tensors now converted AND consumed (699 geometry + 860 tracking, ~135M params)
- Tracking gate matrix 9/9 PASS (f32/f16/q8_0 x CPU/CUDA/Vulkan; thresholds = measured bf16-reference floors, flat across quants — see `cmp_gate_matrix.py` pi4 comment)
- `run_mapggml.sh infer --models pi4 --tracking` launcher entry; `pi4-viewer` auto-consumes the tracking bins (official viewer tracks + motion-mask layers verified in-browser)
- Two-sided tracking latency: `bench_latency.py --tracking` / `bench_torch_pi3x.py --arch pi4 --tracking`

### Fixed
- CPU quant-tier gate FAILs closed at the root (2026-11-28, fleet gate 57/57 PASS with the thresholds untouched): ggml-cpu's quantized matmul also quantizes the activations (Q8_0 blocks for q8_0 weights, Q8_K blocks with one fp16 scale for the K-quants) while CUDA/Vulkan dequantize the weights — the 2026-11-27 run had three CPU-only FAILs (omega q8_0 depth 0.01707 > 0.015, pi3 q5_K / pi3x q6_K local_points 0.07286 / 0.08182 > 0.06) with the same tiers passing on the GPUs. The builder-level `cpu_dequant_prefixes()` hook makes `stage_weights()` dequantize the encoder's quantized weights to F32 on the CPU backend only (`bb.` / `enc.` / `enc.blocks`); cost +1.12 GiB RAM (302M encoder params; mapanything +2.53 GiB, pi4 +0.84 GiB) on q8_0/K GGUFs only; `MAPGGML_CPU_NATIVE_QUANT=1` restores the old path (not gated). After the fix: omega q8_0 CPU 0.00544, pi3 q5_K 0.05739, pi3x q6_K 0.01886, pi4 q8_0 CPU 0.00750 / 0.00665 / 0.00501 — `benchmarks/results/gate_matrix.md` (2026-11-28 section), AGENTS.md pitfall #45
- MotionMask porting bugs: C++ negative modulo in window padding (`(win - H % win) % win`), FPN top-down merge condition (index 2 only), upscaling skip-add order (before norm/activation) — dynamic_mask cos 0.99996 vs official
- pi4 CUDA q8_0 metric-scale drift (21% -> 1.55%): CUDA dequant staging avoids MMQ online activation quantization noise
- vggt-1b f16 official table: its 2026-11-27 phase-6 re-run had failed silently (`ModuleNotFoundError: No module named 'vggt'` — the script's default `--vggt-src` pointed at a `/tmp` checkout wiped on 11-05 — while the wrapper printed `exit=0`), leaving the 09-20 table in place; the default now points at `third_party/vggt-src`, the step was re-run and its dependents (fleet charts, recon) re-drawn. That 09-20 table was measured at 512x336 (the script default of that date) while the fleet protocol is 518x336 — torch and cpp move together, not an accuracy regression. Lesson (`benchmarks/RESULTS.md` §9.1): grep the phase log for `Traceback` before trusting a table

### Changed
- pi4 CUDA geometry latency 2416.7 -> 641.3 ms (3.77x): im2col submconv (82 -> 4 nodes/conv), fixed-capacity static refiner graph, direct-address slot tables, CUDA-only f16 gather + tensor-core GEMM; geometry outputs bit-exact on CPU/Vulkan, gate 9/9 on both frame sets
- Remaining speed inversion honestly recorded: geometry 0.29x / with-tracking 0.49x vs official torch (refiner gather-bandwidth-bound; closing it needs a fused sparse-conv CUDA kernel) — see `benchmarks/charts/pi4/pi4_report.md`
- The speed inversion above is superseded (lev15–lev20, 2026-11-26/27): same-scene interleaved against official torch fp32 (187–189 ms, teaser 512x512 S=2 geometry, desktop load) CUDA 183 ms (1.02x) and Vulkan 171 ms (1.09x faster than official) — `benchmarks/results/pi4/lev14_gap1_plan/README.md` §5
- lev21/lev22 (2026-11-27, outputs bit-exact; gate 9/9 + `--f16-act` tier 6/6 + fleet Vulkan 21/21): refiner epilogue folded into graph B writing the `local_points`/`conf` layout directly; load-time staged F16 for the island weights; ggml patches 0021 (Vulkan refiner sync-point merge) and 0022 (cuBLAS direct F16 output) — CUDA 165.6 -> 150.7 ms (-9.0%, same-binary interleaved A/B under desktop load); staged F16 is CUDA-only (on Vulkan it fires only under `--f16-act`, where it saves 0.6% for +81 ms load — turned off 11-27, re-gate 9/9 + 6/6 + fleet Vulkan 21/21); lev23: the refiner's sentinel-padded gather source is a cpy into a persistent buffer instead of cast + concat (CUDA only, bit-exact, stage3 -4.1% / e2e -1.9%, re-gate 9/9 + 6/6) — `benchmarks/results/pi4/lev21_fastpath/README.md`
- ggml patch stack consolidated (2026-11-27) from 21 per-lever patches into two — `0001-ggml-generic-kernels` (kernels every model may execute) and `0002-ggml-pi4-refiner-and-submconv` (pi4-only) — by a line-level attribution splitter, not a hand merge: pristine + 0001 + 0002 is byte-identical to the worktree the 21-patch stack produced, `-R` returns to pristine, `scripts/verify_ggml_patch_stack.sh` PASS; the 21 old patches are archived verbatim under `third_party/ggml-patches/archive-2026-11-27_per-lever/` (old-number -> new-patch map in `ggml-patches/README.md`)
- lev24 (2026-11-27, outputs bit-identical, gate 9/9 + `--f16-act` 6/6): the pi4 refiner's pool layers collapse 8x `get_rows` + 7x `add` into one fused CUDA kernel (same left-to-right F32 accumulation order; graph B 360 -> 280 nodes) and the tensor-core submconv adds its bias in its epilogue — same-binary interleaved A/B (desktop load) CUDA f16 stage3 68.6 -> 63.3 ms, e2e 162.0 -> 156.3 ms (-3.5 ~ -4.7%); the bias fold is wall-clock neutral and kept for the fewer nodes. Shipped as the third ggml patch, `0003-ggml-pi4-refiner-pool-and-tc-bias.patch` (CUDA-only; Vulkan binary md5 unchanged) — `benchmarks/results/pi4/lev24_pool_fuse/README.md`
- Fleet re-measurement (2026-11-27): all six other models re-run under the official ETH3D protocol (both sides) and the gate x backend matrix after the Vulkan NORM / GET_ROWS / refiner shared-kernel changes; charts, `models/MODEL_CARDS.md` (now seven models, pi4 included) and the fleet comparison regenerated — `benchmarks/results/gate_matrix.md`, `models/MODEL_CARDS.md`
- Fleet re-measurement, continued (2026-11-27): omega 13-set eval matrix re-run on the current binary (12 tables + torch vs cpp; continuous columns within 3.15% of the 09-30 run) and assembled by the new `scripts/build_matrix_md.py` — `benchmarks/results/eval_eth3d_matrix.md`
- Latency attribution A/B (2026-11-27): two builds of the same lineage (d76732e of 10-06 vs the current one) ran alternating on the same frames — the CUDA f16 tier is what moved (+14% dust3r .. +40-47% omega/pi3: the 10-17 change that stages F16 weights as F32, so q8_0 is now the fastest tier everywhere; q8_0 / K tiers: first round within +-5%, the second round's +5-8% hits all tiers of every model alike — load drift; the exception is vggt-1b, end of this bullet), and Vulkan stays inside the old binary's own 5-13% round-to-round spread for omega/pi3 (-1..-10%, the Vulkan levers lev12-17) while pi3x/dust3r/mapanything/vggt-1b moved +2-13% without a consistent sign. vggt-1b q8_0/q5_K are the exception: a real +5-8% on CUDA in both orders that was not pinned to a single lever — `benchmarks/results/latency_ab_2026-11-27.md`
- The six fleet reports `charts/<model>/*_report.md` are generated from the raw artifacts by the new `scripts/gen_model_reports.py` (re-run after re-measuring); `results/pi3x/speed_pi3x.md` and `results/dust3r/speed_dust3r.md` (09-22/23 notes with q5_K columns) deleted; `charts/pi4/pi4_report.md` §1/§2.2/§3/§4 brought to the 11-27 tables with a new §5.0 (current geometry + tracking latency, lev15-lev24 index), its §5-§5.20 kept as the phase-2 history
- Stale fleet numbers corrected wherever they were copied (root `README.md`, `README.md`, `benchmarks/README.md`, `benchmarks/RESULTS.md` §9, `benchmarks/results/FLEET_QUANT_CONFIRMATION.md`, `AGENTS.md` §8, `models/MODEL_CARDS.md`): vggt-1b now on its 518x336 table, and mapanything q6_K is no longer the best depth tier (f16 is, 0.046931 vs 0.04706) — that K tier was retired on 2026-11-28 (see below)
- Quant tiers trimmed (2026-11-28): mapanything q6_K (best on no headline metric of the 2026-11-27 130-set table) and vggt-1b q5_K (best pointmaps/ATE by 0.02%/6% over f16, worst on depth / AUC@5 / rotation) retired — local and on HuggingFace `Asher-1/multi_view_recon`, where the eight f32 GGUFs of the six older models were deleted too (41 -> 27 files; f16 weights are staged as F32 at load since 10-17, pi4's f32 followed later the same day, 27 -> 26). Shipped tiers after that step: f16/q8_0 + q6_K for omega/pi3x/dust3r, q5_K for pi3, no K tier for pi4/mapanything/vggt-1b. The measured tables of the retired tiers stay in `results/` as the evidence — `benchmarks/results/FLEET_QUANT_CONFIRMATION.md`
- pi4 f32 GGUF retired (2026-11-28, later the same day; 27 -> 26 files, no model ships f32 any more): the official forward runs under bf16 autocast and the f16 tier's weight rounding is below that reference noise, so the file was a dev probe — regenerated on demand with `convert_pi4_to_gguf.py --outtype f32`
- mapanything q5_K shipped (2026-11-28): the K tier of mapanything after q6_K's retirement — a size tier (0.90 GB = 68% of q8_0, 31% of f16). Gate 3/3 in a separate run appended to `benchmarks/results/mapanything/gate_matrix_log_2026-11-28.txt` (CPU pose_raw 0.00746 / depth 0.05029 / pts3d 0.04564, thresholds 0.06 / 0.06 / 0.12); 130-set bench `bench_official_eth3d_mapanything_q5_K.md` (depth 0.047707 vs f16 0.046931 / q8_0 0.047178, AUC@5 55.69 vs 57.85 — weakest shipped tier on 5 of the 6 headline metrics); recon comparison with a q5_K column. Local + HuggingFace `Asher-1/multi_view_recon` (26 -> 27 files = 25 GGUFs). mapanything's three latency rows were re-measured for it on 2026-11-28 in a heavier shared-load session (f16 control CUDA 206.8 vs 184.0 ms = +12%, Vulkan +23%, CPU +4%): CUDA q8_0 130.1 ms = 1.91x, q5_K 133.7 ms = 1.85x, f16 1.20x; Vulkan q8_0 1.30x; CPU q8_0 1.11x — the earlier 2.12x / 1.60x / 1.17x figures are replaced by these everywhere in the docs; read them within the model
- `refresh_latency_charts.sh`, `e2e_gate_matrix.sh`, `run_mapggml.sh --quants`, `gen_model_reports.py`, `plot_charts_model.py`, `plot_fleet_comparison.py` and `compare_reconstruction_pi3x.py` switched mapanything to the shipped tier list f16/q8_0/q5_K
- pi4 K tiers measured, none shipped (2026-11-28): q6_K re-converted and re-gated, q5_K converted and measured for the first time — gate 0/3 each on the kart frames (q8_0 control 3/3, digit-identical), both the worst tiers on the 130-set table (q5_K vs f16: pointmaps +9.9%, depth +8.1%, ATE +10.3%, AUC@5 -6.46 points, rotation +14.0%), worse than q6_K on all five geometry / pose metrics, and neither file more than 5% smaller than q8_0 (`benchmarks/results/pi4/bench_official_eth3d_pi4_q5_K.md`, `gate_matrix_pi4_k_tiers_2026-11-28.log`). q4_K stays removed (2026-09-18, `benchmarks/RESULTS.md` §6)
- Chart audit (2026-11-28): the pi4 heatmap / quant pareto / latency bar were redrawn without the retired f32 row they still carried; all seven per-model chart sets and `charts/fleet/*` regenerated, the `fleet_summary.md` notes restructured (`plot_fleet_comparison.py`)
- Fleet comparison written up: the three fleet charts are now embedded with a reading guide
  and rank tables (accuracy / speed / size, every number from `fleet_summary.json`) in
  `models/MODEL_CARDS.md` §1.2-1.3, the root README, `README.md`,
  `benchmarks/README.md` and `benchmarks/RESULTS.md` §11; chart fixes (x-label overflow,
  colliding bar labels / AUC@5 labels, metric-scale panel title); the K-tier marker
  became a ring drawn over the f16 dot so pi4 (q8_0 = f16 latency) no longer
  looks like a single-point model.
- Merged `origin/main` (capi `BackendOptions` f32-accuracy profiles replacing the global env-writer
  functions, `RuntimeOptions::cameras_only`, the shared-weights `VGGTRuntime` constructor, legacy-quant
  dequant under `f32_accuracy`). `vggt_graph.cpp` auto-merged; `RuntimeOptions` kept both sides'
  fields. `cli.cpp` now builds `BackendOptions` explicitly with both accuracy profiles tied to
  `--f32-accuracy`, so the default binary keeps the TF32 / Vulkan fp16 paths every published latency
  table and gate threshold was measured on. Verified on the merged binary: lev24 md5 protocol
  identical on CUDA/Vulkan/CPU f16 + CUDA/Vulkan q8_0, pi4 q8_0 and omega f16/q8_0 gate cells
  metric-identical to the 2026-11-28 archives, full-fleet gate re-run (see the section below).
- CPU latency re-measured (2026-11-28) on the dequant-staged binary under shared desktop load (`models/MODEL_CARDS.md` §1.1); the first omega q8_0/q6_K rows of that session (10.1 s / 21.2 s, iteration times rising monotonically inside one process) were discarded as load drift after an interleaved staged-vs-native A/B reproduced 7.0-7.5 s for both arms and a re-run at lower load was written back

## [1.1.0] - 2026-01-18

### Added

**Modular Architecture**
- Model factory interface (`model_factory`, `init_model_from_config`) for running different 3D reconstruction models through a unified API
- Support for external models: VGGT, DUSt3R, MASt3R, MUSt3R, Pi3-X, Pow3R, MoGe, AnyCalib, Depth Anything 3
- Unified output format across all model wrappers (`pts3d`, `pts3d_cam`, `ray_directions`, `cam_trans`, `cam_quats`, `conf`, etc.)
- Optional dependencies installation for external models via pip extras

**New Model Capabilities**
- DINO initialization support for Multi-View Transformer
- Relative Pose Loss + Absolute Pose Loss training objectives
- Memory efficient inference mode (`memory_efficient_inference=True`) enabling up to 2000 views on 140GB

**New Checkpoints**
- MapAnything V1.1 checkpoints on Hugging Face Hub
- V1 checkpoints preserved as `facebook/map-anything-v1` and `facebook/map-anything-apache-v1`

**Profiling**
- GPU memory usage and inference speed profiling script
- Comparison profiling against external models
- Visualization outputs (memory and speed plots)

**Datasets**
- AerialMegaDepth dataset integration to WAI format
- ScanNet++V2 rendering and config updates for WAI

**Demos and Tools**
- Demo script for running MapAnything on COLMAP outputs (`demo_inference_on_colmap_outputs.py`)
- Confidence slider in Gradio demo
- Pure local weight implementation

**Documentation**
- Copyright headers added to source files

### Fixed
- Inference with depth map as input (Issue #17)
- COLMAP demo handling of partial pose information
- Various misspellings across codebase

### Changed
- TA-WB download source migrated to Hugging Face Hub
- Removed MPSD downloader script (users must accept TOS on dataset website)
- Updated finetuning results documentation
- Cleaned up `hf_helpers.py`
- Updated installation instructions

## [1.0.0] - 2025-09-15

### Added
- Initial public release of MapAnything: Universal Feed-Forward Metric 3D Reconstruction
- Complete codebase for inference, data processing, benchmarking, training, and ablations
- Two pre-trained model variants on Hugging Face Hub:
  - `facebook/map-anything` (CC-BY-NC 4.0 License) - Research & Academic Use
  - `facebook/map-anything-apache` (Apache 2.0 License) - Commercial Use
- Image-only inference support for metric 3D reconstruction from images
- Multi-modal inference support with flexible combinations of:
  - Images + Camera intrinsics
  - Images + Depth maps
  - Images + Camera poses
  - Any combination of the above inputs
- Interactive demos:
  - Online Hugging Face demo
  - Local Gradio demo with GUI interface
  - Rerun demo for interactive 3D visualization
- COLMAP & GSplat integration:
  - Direct export to COLMAP format
  - Bundle adjustment support
  - Gaussian Splatting compatibility
- Comprehensive data processing pipeline for 13 training datasets
- Complete training framework with:
  - Memory optimization support
  - All main model and ablation training scripts
  - Fine-tuning support for other geometry estimation models
- Benchmarking suite with:
  - Dense Up-to-N-View Reconstruction Benchmark
  - Single-View Image Calibration Benchmark
  - RobustMVD Benchmark
- Building blocks for the community:
  - UniCeption library for modular network components
  - WorldAI (WAI) unified data format for 3D/4D/Spatial AI
- Apache 2.0 licensed codebase for open-source development
- Complete documentation with installation instructions, API reference, and examples
