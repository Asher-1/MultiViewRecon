# MultiViewRecon — nine 3D-vision models in pure C++ (ggml 0.27.0)

Pure C++ ggml inference for nine feed-forward 3D-vision models, with zero
PyTorch dependency at runtime. MultiViewRecon is the C++/ggml stack that grew
inside `map-anything-ggml`'s `cpp_ggml/` directory; it now stands alone, with
the upstream MapAnything framework attached as `third_party/mapanything-src`
(parity reference only, pinned pristine upstream like the other model
submodules):

| Model | Alias | Family / paradigm | Outputs |
|---|---|---|---|
| [facebook/VGGT-Omega](https://github.com/facebookresearch/vggt-omega) | `512` `416` `text` | vggt (N-view) | camera pose_enc, depth, depth_conf, text-alignment embedding |
| [facebook/VGGT-1B](https://github.com/facebookresearch/vggt) | `vggt-1b` | vggt (N-view) | camera, depth, depth_conf, **world pointmap + conf** |
| [yyfz/Pi3](https://github.com/yyfz/Pi3) | `pi3` | pi3 (N-view) | c2w poses, local pointmaps, conf, depth |
| Pi3X | `pi3x` | pi3 + metric scale + official multimodal priors | + `.scale.bin`, optional intrinsics/rays/z-depth/poses inputs, official rays/depth outputs |
| Pi4 | `pi4` | pi3 + metric + sparse depth refiner | + `.scale.bin`, `--tracking` heads (tracks, visibility, dynamic mask, 3D tracks) |
| [facebook/map-anything](https://github.com/facebookresearch/map-anything) | `mapanything` | unified (N-view, AAT) + official multimodal priors | rays/depth_along_ray/pose/metric-scale inputs, rays, non-ambiguous mask, recovered intrinsics, metric scale |
| [naver/DUSt3R](https://github.com/naver/dust3r) | `dust3r` | pair-wise ancestor | two pointmaps in view1's frame, conf, depth (no pose head) |
| [microsoft/MoGe](https://github.com/microsoft/MoGe) (`Ruicheng/moge-2-vitl`) | `moge2` | **monocular** (batch S>=1) | metric pointmap, depth, validity mask, intrinsics, metric scale (no pose) |
| [microsoft/MoGe](https://github.com/microsoft/MoGe) (`Ruicheng/moge-3-vitl`) | `moge3` | **monocular** (batch S>=1) + normal head + 3-step Sparse3DUNet refiner | moge2's contract **+ `.normal.bin`**; 3-step sparse 3D refiner on by default (`refine_steps=3`, 86 `ref.*` tensors; runtime `--refine-steps N` override); per-step `.logz_in_step{k}.bin` / `.out_logz_step{k}.bin` / `.logz_refined_step{k}.bin` dumps |

ggml is pinned as a git submodule at v0.27.0 (`third_party/ggml` @
`a05c992`); each model's official source is attached under
`third_party/*-src` (reference only, for parity checks). All source-tree
modifications to ggml travel as git patches
(`third_party/ggml-patches/*.patch`, applied automatically by CMake at
configure time) so a fresh clone reproduces the build exactly. The stack is
four patches, one per backend — `0001-ggml-generic` (core-op API),
`0002-ggml-cuda`, `0003-ggml-vulkan` and `0004-ggml-cpu`;
`third_party/ggml-patches/README.md` records what each one carries and maps
the old patch / lever numbers that the reports still cite.

## Model selection guide

Accuracy below is cpp f16 on the **TDX-style ETH3D multi-view** **default arm**
(2026-12-21 protocol; views 2/4/8/16, 50 sets = 1 per scene x view count at
the official MapAnything ETH3DWAI sampler, seed 777, covisibility 0.025,
512x336 patch-16 / 518x336 patch-14, equal weight per view count).
**mapanything and pi3x are multimodal unified architectures whose official
forwards accept optional geometric priors; their default comparison arm feeds
ALL available official ETH3D GT priors natively in C++** — mapanything: rays +
depth_along_ray + camera poses (quats/trans) + metric scale; pi3x: pixel
intrinsics + z-depth + camera poses. The other five models have no prior input
path and remain images-only. This is an oracle-prior condition (GT inputs),
explicitly labelled; the images-only ablation for the two prior models is
reported alongside it. The legacy 130-set 2-view official slice stays landed as
the C++<->torch parity protocol. Full tables in
[models/MODEL_CARDS.md](models/MODEL_CARDS.md); per-model 130-set parity +
multi-view tables in the per-model reports:

| Model | pointmaps↓ | depth↓ | ATE↓ | AUC@5↑ | rot°↓ | metric scale↓ | speed vs official torch (CUDA P50) |
|---|---|---|---|---|---|---|---|
| **vggt-omega** | 0.0252 | 0.0165 | 0.0075 | 82.7 | 0.62 | 0.769 | q8_0 0.88x (74 ms) |
| pi4 | 0.0302 | 0.0230 | 0.0102 | 76.6 | 0.78 | 0.202 | q8_0 1.07x (171 ms) |
| pi3x (all priors, oracle) | **0.0117** | **0.0062** | **0.0043** | 88.5 | 0.41 | 0.216 | q8_0 1.39x (209 ms, images-only baseline) |
| mapanything (all priors, oracle) | 0.0489 | 0.0433 | 0.0092 | **98.3** | **0.24** | **0.036** | q8_0 1.91x (130 ms, images-only baseline; 2026-11-28 session) |
| pi3 | 0.0558 | 0.0448 | 0.0290 | 61.8 | 1.02 | 0.735 | q8_0 2.06x (116 ms) |
| vggt-1b | 0.0436 | 0.0365 | 0.0196 | 61.0 | 1.29 | 0.786 | q8_0 1.63x (180 ms) |
| dust3r | — (pair-wise) | — (pair-wise) | — (pair-wise) | — (pair-wise) | — (pair-wise) | — (pair-wise) | q8_0 **1.71x** (78 ms) |

Dust3r is pair-wise (S=2 only) and has no multi-view accuracy point; its
130-set 2-view parity row is in [models/MODEL_CARDS.md](models/MODEL_CARDS.md)
§1.2. `metric_scale` is a real metric only for pi4 / pi3x / mapanything (real
metric-scale heads); the other rows are the arbitrary avg-dis norm-factor
proxy. The speed column is the established images-only same-shape latency
baseline; prior-mode latency (S=2 square, CUDA/Vulkan) is separate — see
[benchmarks/charts/fleet/fleet_summary.md](benchmarks/charts/fleet/fleet_summary.md).
The **images-only same-input ablation** (all seven models) is: vggt-omega
0.0252/0.0165/0.0075/82.7/0.62/0.769; pi4 0.0302/0.0230/0.0102/76.6/0.78/0.202;
**pi3x 0.0354/0.0290/0.0152/71.3/0.72/0.257**; **mapanything
0.0560/0.0458/0.0235/55.4/1.27/0.163**; pi3 0.0558/0.0448/0.0290/61.8/1.02/0.735;
vggt-1b 0.0436/0.0365/0.0196/61.0/1.29/0.786.

**Multimodal geometric priors — C++ native integration (2026-12-21):** the C++
GGUF converters keep every official geometric-encoder tensor (mapanything
`ray_dirs_encoder` / `depth_encoder` / cam/scale encoders; pi3x `ray_embed` /
`depth_encoder` / `depth_emb` / `pose_inject_blk`), and `RuntimeOptions::geom_priors`
selects the graph branches (0 = images-only, bit-identical to the previous
images-only path). The CLI exposes `--rays/--intrinsics/--depth/--depth-z/
--poses/--pose-quats/--pose-trans/--is-metric-scale/--ignore-depth-scale/
--ignore-pose-scale` and the same keys as `key=value` tokens on `--bin-list` /
`--serve` lines; the C ABI v5 adds `mapggml_prior_inputs` (+ `moge`
options pointer) plus
`mapggml_run_frames_priors` / `mapggml_run_images_priors` (v2 introduced the
prior entry points; v3 added the MoGe `fov_x_deg` field; v4 added
`mapggml_result.normal` and optional `return_per_step` per-step fields for
MoGe-3; v5 adds `mapggml_moge_infer_options` and the MoGe resolution/
num-tokens image-grid setters). The fleet bench's
`--prior auto` feeds all official priors to mapanything/pi3x, and both sides
are parity-gated across CPU/CUDA/Vulkan x shipped tiers by
`scripts/test_multimodal_parity.py` (18/18 PASS). On the identical 50 sets the
default arm lifts mapanything AUC@5 55.4 -> 98.3, ATE 0.0235 -> 0.0092,
pointmaps 0.0560 -> 0.0489, rot 1.27 -> 0.24°, scale 0.163 -> 0.036 (paired
AUC wins 49/50, ATE 35/50) and pi3x AUC@5 71.3 -> 88.5, ATE 0.0152 -> 0.0043,
pointmaps 0.0354 -> 0.0117, depth 0.0290 -> 0.0062 (paired pointmap wins
49/50, depth 50/50, ATE 43/50). Official PyTorch all-priors on the same 50
sets matches the C++ arm; full two-sided tables and the images-only ablation
are in [benchmarks/charts/fleet/fleet_summary.md](benchmarks/charts/fleet/fleet_summary.md)
and [benchmarks/results/fleet/README.md](benchmarks/results/fleet/README.md).

**MoGe official `infer()` surface (2026-12-22 final audit):** MoGe-2 / MoGe-3
now expose the official infer flags end-to-end —
`--force-projection 0|1` (default 1), `--apply-mask 0|1` (default 1: points/
depth `+inf` outside the mask, normal zeroed outside; 0 keeps the finite
unmasked eval contract), `--use-fp16 0|1` (F16 autocast-like graph compute vs
F32 compute; omitted = GGUF-tier native), `--refine-steps N` (MoGe-3 runtime
override of the GGUF default), `--fov-x <deg>`, `--return-per-step`, plus
`--resolution-level` / `--num-tokens` for the official image grid. The same
flags are available as `key=value` tokens on `--bin-list` / `--serve` lines
and via C ABI v5 `mapggml_moge_infer_options` (pointer in
`mapggml_prior_inputs.moge`). Monocular batch `S>=1` is supported (graph,
refiner per-batch voxelization, per-batch focal/shift/intrinsics/metric
scale). The `--images` path and `mapggml_run_images` implement the official
`infer()` preprocessing natively: raw image at its original size -> `round()`
encoder grid (`num_tokens_range` / `resolution_level`) via in-graph bilinear
`antialias=True` resize -> outputs resized back to the original size.
Two-sided checks: raw-image 240x320 `--images` vs official torch `infer`
points med_rel 1.46e-4 / depth 3.55e-4 / mask exact / fx rel 2.84e-4; MoGe-3
flag combinations (`force_projection=0`, `apply_mask=1`, `refine_steps=0/1`,
`return_per_step=True`) match official torch to med_rel ~4e-4; `S=2` batch
matches official torch batch on both views. The Sparse3DUNet builder is
metadata-driven (arbitrary levels >= 2, downsample factors whose product
matches the points-head grid, channel/block counts, bottleneck 0, input
channels >= 3).

**MoGe optional known-FoV input (2026-12-22):** MoGe-2 / MoGe-3 expose the
official `infer(fov_x=...)` option as `--fov-x <deg>` (or `fov_x=<deg>` on
`--bin-list` / `--serve` lines / `mapggml_prior_inputs.fov_x_deg`, field
since v3): the horizontal FoV fixes the normalized focal
(`fx = 0.5/tan(fov_x/2)`) and only the z shift is solved. Default (unset)
estimates focal bit-identically to before. Two-sided official `--oracle`
ETH3D parity: worst |delta| 0.00249 (moge2 f16) / 0.00197 (moge3 q8_0),
fov_x delta <= 2.4e-6; see MODEL_CARDS §3.10-3.11.

- **vggt-omega** — best accuracy across the board on the images-only
  same-input multi-view protocol (every metric); the 256-text variant also
  emits language-aligned embeddings (`.text_embedding.bin`).
- **pi4** — second on images-only geometry (multi-view pointmaps 0.0302, depth
  0.0230, ATE 0.0102, AUC@5 76.6) with metric 4D tracking (`--tracking`); the
  smallest metric-scale GGUF (q8_0 0.89 GB).
- **mapanything** — unified multimodal architecture: with all available
  official priors (default arm, oracle prior) it leads AUC@5 98.3, ATE 0.0092,
  rot 0.24° and metric scale 0.036; its images-only ablation is the weakest of
  the top-4 (AUC@5 55.4, pointmaps 0.0560, ATE 0.0235) — checkpoint behaviour,
  reproduced by official PyTorch, not a harness/ray-embedding bug. Pick it for
  metric scale + rays/masks and multimodal conditioning; the fastest large
  model on CUDA (q8_0 1.91x, images-only shape).
- **dust3r** — pick for resource-constrained devices or maximum throughput
  (pair-wise S=2 only; the family's mildest quantization degradation).
- **pi3x** — balanced alternative with a pinned paper protocol; with all
  available official priors (default arm, oracle prior) it is the best dense
  geometry (pointmaps 0.0117, depth 0.0062) and AUC@5 88.5 / ATE 0.0043. Its
  images-only ablation is AUC@5 71.3, pointmaps 0.0354, depth 0.0290
  ([benchmarks/results/fleet/README.md](benchmarks/results/fleet/README.md)).
- **moge2** — the only MONOCULAR model (batch S>=1 supported; the harness
  and latency numbers below are at S=1): metric pointmap + depth +
  validity mask + intrinsics from a single image. It is NOT in the table
  above because that protocol is multi-view by construction; moge2 is
  evaluated on the OFFICIAL MoGe harness instead (`--mg moge2`, 10
  benchmarks, 7500 images) — see
  [benchmarks/charts/moge2/moge2_report.md](benchmarks/charts/moge2/moge2_report.md).
  CUDA **34.1 ms f16 / 31.5 ms q8_0** at 518x518 S=1 vs 52.3 ms official
  torch fp32 (**1.53x / 1.66x**; 2026-12-12 shipped-binary session); Vulkan
  41.3 / 40.2 ms; CPU **1.21 s f16 / 1.22 s q8_0 vs 1.58 s torch fp32 (1.31x /
  1.30x, matched session 2026-12-15)** — CPU was closed by the direct-3x3-conv
  + explicit-AVX2 SGEMM levers (RESULTS.md §41).
- **moge3** — MoGe-2's contract **plus a normal map** and the shipped
  **3-step Sparse3DUNet sparse-3D refiner** (Stage B/C done 2026-12-22;
  `refine_steps=3`, 86 `ref.*` tensors, 700-tensor GGUF; per-step refiner
  dumps written by the CLI; see [MoGe-3_EVALUATION.md](MoGe-3_EVALUATION.md)
  sixth status update). Evaluated on the official harness with the **moge3** suite
  (`--mg moge3`, `configs/eval/moge3.json`) — refiner two-sided parity
  re-run 2026-12-22 on ETH3D subset 10 (f16 worst |delta| 0.00688, q8_0
  0.07103 fov_x; 32 metric rows per tier) — see
  [benchmarks/charts/moge3/moge3_report.md](benchmarks/charts/moge3/moge3_report.md).
  Same-session 518x518 S=1 with the 3-step refiner (2026-12-22): CUDA 91.7 ms
  f16 / 89.0 ms q8_0 vs 137.65 ms official torch fp32 3-step (**1.50x /
  1.55x**); Vulkan 179.9 / 178.2 ms; CPU 5.18 s / 5.45 s (the official refiner
  is flex_gemm/CUDA-only, so no torch CPU arm). Refiner-only gate 6/6 PASS on
  the 3-step torch refiner reference (f16/q8_0 x CPU/CUDA/Vulkan); five
  native-aspect reconstruction comparisons re-run with refine_steps=3 on both
  sides. The historical Stage-A numbers (CUDA 39.3 / 37.2 ms vs torch 55.34 =
  1.41x / 1.49x; CPU 1.37 s; full 141-row official run) remain in the report
  and model card as the refine_steps=0 tier.

Every model's f16, q8_0 and K tier passes the quantization x backend gate
matrix on CPU/CUDA/Vulkan — **69/69 PASS on 2026-12-15** on the shipped
ggml 0.27.0 binaries (2026-11-28 was 57/57 + 3/3 for mapanything q5_K after
the CPU encoder dequant-staging fix in `src/vggt_graph.cpp`; 63/63 on
2026-12-08 with moge2; 69/69 on 2026-12-09 with moge3). The 2026-12-15 fleet
log `benchmarks/results/gate_matrix_fleet_2026-12-15.log` is a `.log`
(`.gitignore` excludes it); the tracked per-arch copies for the two monocular
models are
[benchmarks/results/moge2/gate_matrix_moge2_2026-12-15.txt](benchmarks/results/moge2/gate_matrix_moge2_2026-12-15.txt)
and the moge3 Stage-A log
[benchmarks/results/moge3/gate_matrix_moge3_2026-12-15.txt](benchmarks/results/moge3/gate_matrix_moge3_2026-12-15.txt)
(11-28/12-08 history in [benchmarks/results/gate_matrix.md](benchmarks/results/gate_matrix.md)).
The shipped moge3 refiner tier was re-gated **6/6 PASS on 2026-12-22**
(including the per-step refiner-only rows, floored on the measured floors):
[benchmarks/results/moge3/gate_matrix_moge3_2026-12-22.txt](benchmarks/results/moge3/gate_matrix_moge3_2026-12-22.txt).
Each model ships ONE measured K tier (q6_K for omega/pi3x/dust3r, q5_K for
pi3/mapanything; none below q8_0 for pi4/vggt-1b/moge2/moge3). No f32 GGUF is
shipped by any model (all retired 2026-11-28; `moge2-f32.gguf` / `moge3-f32.gguf`
are local dev probes only).
Charts and per-model numbers: [benchmarks/README.md](benchmarks/README.md).

Fleet charts (all seven under one protocol; reading guide and rank tables in
[models/MODEL_CARDS.md](models/MODEL_CARDS.md) §1.2-1.3):

![fleet accuracy vs latency](benchmarks/charts/fleet/accuracy_vs_latency.png)

![fleet speedup vs torch](benchmarks/charts/fleet/speedup_vs_torch.png)

![fleet size vs accuracy](benchmarks/charts/fleet/size_vs_accuracy.png)

![multi-view views vs metrics](benchmarks/charts/fleet/multiview_views_vs_metrics.png)

Filled = f16, ring = the shipped K tier, line = one model (a ring around the
dot = both tiers equally fast, as for pi4). Accuracy panels are the TDX-style
ETH3D multi-view default arm (2/4/8/16 views, 50 sets; mapanything/pi3x = all
available official GT priors fed natively in C++; other models images-only;
dust3r is pair-wise S=2 only and has no multi-view point). Latency is the
established S=2 steady-state convention; the accuracy-vs-latency chart uses the
measured C++ prior-mode latency where landed (mapanything/pi3x), else the
images-only latency. On the images-only same-input ablations vggt-omega leads
every accuracy panel and is the lowest absolute CUDA latency of the fleet
(74 ms q8_0), dust3r second; pi4 trades CUDA latency (171 ms) for metric scale;
pi3 is the largest speedup over its own baseline at 2.00x; omega is the only
model slower than its own official baseline (0.82x on q6_K, 0.88x on q8_0). In
the default all-priors arm (oracle priors, explicitly labelled) mapanything
leads AUC@5/ATE/rot/metric-scale and pi3x leads pointmap/depth accuracy. The
per-view chart shows solid = default arm and dotted = images-only ablation for
mapanything/pi3x; the 2-view slice matches the 130-set parity row, official
PyTorch all-priors reproduces the C++ default arm, and paired nested-prefix
controls show most of the images-only 2->16 drop is set difficulty (dense
errors flat/improving; residual pose-only degradation) — see
[benchmarks/results/fleet/README.md](benchmarks/results/fleet/README.md). On
CPU quantization does not speed anything up (q8_0 vs f16 -3.6%..+5.9%), it
only shrinks the file.

## Quick start

```bash
./run_mapggml.sh demo --models 512            # download -> convert -> build -> infer
./run_mapggml.sh demo --models dust3r --dry-run   # print the whole chain first
./run_mapggml.sh gate --models mapanything --quants f16
./run_mapggml.sh bench --models pi3x --quants all
./run_mapggml.sh help                          # subcommands + model selection guide
```

`demo` performs the whole chain automatically (submodules are initialized on
demand; missing python deps are named explicitly). Manual steps:

```bash
python3 scripts/download_pytorch_ckpts.py --only <model>   # official ckpt(s)
python3 scripts/convert_<model>_to_gguf.py <ckpt> models/gguf/<stem>.gguf --outtype f16
cmake -B build-cpu && cmake --build build-cpu -j           # or use the launcher
```

Each model directory under `models/MODEL_CARDS.md` documents its ckpt,
default resolution, use cases and the official-protocol artifacts.

## Inference

```bash
# Raw frames (S*3*H*W float32, torch (S,3,H,W) layout, [0,1]) — parity path
./build-cpu/bin/vggt-cli --model models/gguf/vggt-omega-1b-512-f16.gguf \
  --bin frames.bin --H 512 --W 512 --S 2 --out-prefix /tmp/out

# Image input (non-MoGe: official "balanced" preprocessing; --image-size per
# model; --resize-mode balanced|max_size. MoGe-2/MoGe-3 --images instead
# uses the official infer() raw-image protocol: original image -> round()
# encoder grid with bilinear antialias=True -> output at original size;
# tune with --resolution-level L / --num-tokens N; multiple images batch at
# one shared size)
./build-cpu/bin/vggt-cli --model models/gguf/vggt-omega-1b-416-reproduce-f16.gguf \
  --images a.jpg --images b.jpg --image-size 416 --out-prefix /tmp/out

# --timing: JSON phase breakdown on stderr, mirrored to <prefix>.meta.json

# Optional geometric priors (multimodal models: mapanything / pi3x):
# --rays f | --intrinsics f | --depth f | --depth-z f |
# --poses f | --pose-quats f --pose-trans f | --is-metric-scale 0|1
# [--ignore-depth-scale] [--ignore-pose-scale]
./build-cuda/bin/vggt-cli --model models/gguf/pi3x-f16.gguf \
  --bin frames.bin --H 336 --W 518 --S 2 --out-prefix /tmp/out \
  --intrinsics K.bin --depth z_depth.bin --poses c2w.bin --is-metric-scale 1

# MoGe optional known horizontal FoV (official infer(fov_x=...)); the same
# key works as fov_x=<deg> on --bin-list / --serve lines:
./build-cuda/bin/vggt-cli --model models/gguf/moge2-f16.gguf \
  --bin frames.bin --H 518 --W 518 --S 1 --out-prefix /tmp/out --fov-x 60
```

Output files are dispatched by the GGUF architecture into **four contract
families** (file names identical within a family; see
`src/cli.cpp` header):

- vggt family: `.pose.bin` (Sx9 trans|quat|fov), `.depth.bin`,
  `.depth_conf.bin` (+ vggt-1b: `.points.bin`/`.points_conf.bin`; + omega
  text: `.text_embedding.bin`);
- pi3 family: `.pose.bin` (row-major c2w 4x4 stack, translation at flat
  3/7/11), `.pose_raw.bin`, `.local_points.bin` (metric camera-frame point
  map; for mapanything this is official `pts3d_cam = ray * depth_along_ray`),
  `.conf.bin`, `.depth.bin` (= local_points camera-z / `depth_z`),
  `.points.bin`; mapanything also writes `.mask.bin` (sigmoid probability),
  `.scale.bin`; mapanything / pi3x also write the official multimodal outputs
  `.ray_directions.bin`, `.depth_along_ray.bin`, `.depth_z.bin`
  (mapanything additionally `.intrinsics.bin` recovered pixel K,
  `.non_ambiguous_mask.bin` (>0.5 bool), `.non_ambiguous_mask_logits.bin`);
- dust3r family: `.local_points.bin` (both views in view1's frame),
  `.conf.bin`, `.depth.bin`, `.points.bin`.
- **monocular family** (moge2 / moge3): `.local_points.bin` (metric camera-frame
  pointmap rebuilt by `force_projection=True`, or the affine point map with
  `--force-projection 0`), `.depth.bin` (camera-z), `.mask.bin` (binary
  sigmoid > 0.5 validity, plus the `depth>0` gate), `.intrinsics.bin`
  (NORMALIZED 3x3: fx/fy relative to W/H, cx = cy = 0.5),
  `.scale.bin` (S metric-scale values, exp of the scale head) — plus
  **moge3 only** `.normal.bin` (L2-normalized normal map; zeroed outside
  the mask under the default `--apply-mask 1`, unmasked under `--apply-mask 0`).
  **Official `infer()` defaults apply**: `--apply-mask 1` writes `+inf` for
  points/depth outside the mask; pass `--apply-mask 0` for the finite
  `infer_for_evaluation` contract. `meta.json` records
  `layout.pose = "none"`; batch S>=1 is supported. `--out-size <H> <W>`
  resizes the head output to the ORIGINAL image size (official `infer()`),
  so dense outputs may live at a resolution different from the encoder input —
  `meta.json`'s `layout.depth = "S,<oH>,<oW>"` carries the actual geometry.
  For moge3, `--return-per-step` additionally writes official
  `infer(return_per_step=True)` per-step maps `.points_per_step{k}.bin` /
  `.depth_per_step{k}.bin` / `.intrinsics_per_step{k}.bin` (k=0..refine_steps).

Package into the official demo's `predictions.npz` contract with
`scripts/make_predictions_npz.py --prefix /tmp/out`.

## Parity methodology

Debug dump switch: `MAPGGML_DUMP_STAGE=/dir vggt-cli ...` dumps selected
intermediate nodes as raw f32 bins; pair with the per-model
`scripts/{spy,dump}_torch_*.py` for same-location torch references.

Token export (production builds, no dump flags needed):
`RuntimeOptions::expose_tokens = true` fills `VGGTOutputs::cached_tokens`
with the aggregator's cached-layer outputs — per layer {2*embed_dim, Nagg,
S} f32, blocks appended in cached_layer_idx order — plus
`VGGTOutputs::patch_token_start` (camera/register rows ahead of the patch
rows). This is the seam token-consuming models (QuerySplat-style decoders)
build their graphs on.

**Memory-order rules for parity** (every false positive so far came from
these):

- a ggml ne `{a,b,c,d}` dump is numpy `reshape(d,c,b,a)` (ne[0] fastest);
- torch `(B, nh, T, dh)` and ggml `{dh, nh, T, B}` dumps are memory-identical;
- `ggml_flash_attn_ext` returns ne `{dh, nh, T, B}`; reshaping to
  `{dim, T, B}` gives head-major token vectors — do **not** permute again.

One-click gates:

```bash
scripts/e2e_gate.sh --quant f16            # omega self-contained (auto torch ref)
scripts/e2e_gate_matrix.sh <arch>          # pi3/pi3x/mapanything/vggt/dust3r
scripts/cmp_gate_matrix.py <arch> <prefix> f16 [ref] [S H W]
```

Gate thresholds are calibrated per model to its own noise floor (see the
comments in `cmp_gate_matrix.py`); all thresholds carry >= 1.7x headroom at
f16.

## Quantization matrix (vggt-omega 512x512x2, CUDA parity med_rel; gate 2026-11-28)

| Format | File size | pose med_rel | depth med_rel | gate (CPU / CUDA / Vulkan) |
|-------|-----------|--------------|---------------|--------------------------|
| f16 | 2.29 GB | 0.00042 | 0.00314 | PASS / PASS / PASS |
| q8_0 | 1.32 GB | 0.00115 | 0.00802 | PASS / PASS / PASS (CPU depth 0.00544, see below) |
| q6_K | 1.05 GB | 0.00480 | 0.01930 | PASS / PASS / PASS |

Since 2026-10-17 F16-stored weights are staged as F32 on every backend, so
the f16 GGUF is the accuracy tier (the f32 GGUF was retired 2026-11-28 —
a 2x-size numeric duplicate; it was last gated on 2026-09-30: PASS on all
three backends). Real-data
verdict on the legacy official ETH3D 130-set 2-view parity slice (2026-11-27;
the multi-view f16/K deltas are in
[benchmarks/charts/fleet/fleet_summary.md](benchmarks/charts/fleet/fleet_summary.md)):
**q6_K matches torch f32
depth AbsRel (0.02084 vs 0.02087) and beats it on ATE (0.00655 vs 0.00657)** —
the ~1 GB sweet spot; q8_0 stays within 1.5% relative and is the fastest
tier (74 ms vs f16 111 ms on CUDA). The q8_0 CPU gate cell failed on the
2026-11-27 teaser frames (depth 0.01707 vs threshold 0.015): the cause was
ggml-cpu quantizing the ACTIVATIONS under quantized weights (Q8_0 blocks for
q8_0, Q8_K for K-quants), not the conv routing; since 2026-11-28 the CPU
backend stages the encoder's quantized weights as F32 at load
(`cpu_dequant_prefixes()` in `src/vggt_graph.cpp`, `MAPGGML_CPU_NATIVE_QUANT=1`
restores the old path) and the cell reads 0.00544. q5_K was removed for
omega on 2026-09-30 (dominated by q6_K); pi3x and dust3r followed on
2026-10-01.
The final rule is ONE measured K tier per model: pi3 keeps q5_K (its best
pointmaps/ATE/rotation tier on 2026-11-27). On 2026-11-28 the K tiers that
were best on no headline metric were retired: **mapanything q6_K** (f16 wins
depth/ATE/pointmaps/scale, q8_0 wins AUC@5/rotation) and **vggt-1b q5_K**
(best pointmaps/ATE, worst depth/AUC@5/rotation) — vggt-1b now stops at
q8_0, like pi4 (q6_K / q5_K fail the gate 0/3 each); mapanything ships q5_K instead
(added on 2026-11-28 as a size tier, 0.90 GB pre-multimodal / 1.15 GB with the
2026-12-21 multimodal encoder weights; best on no headline metric).

q4_K was removed (2026-09-18): its 4.5-bit SNR doubles the pose error vs
q5_K while saving only 13% size — not a valid Pareto point. Per-model
quantization degradation tables live in
[benchmarks/results/gate_matrix.md](benchmarks/results/gate_matrix.md).

## Known numeric differences (not bugs)

Per-op parity all passes (conv/ln/lin/rope/FA/mlp single-op max diff
3e-3~4e-5 with f32 weights). Remaining final-output differences come from
**floating-point summation order** (ggml blocked mul_mat, FA online-softmax
chunking vs torch's order): single-layer FA diff ~4e-5, amplified through 24
transformer layers to ~0.8% mean on features, while the pose head (global
pooling) barely notices (pose 0.0007). f32 and f16 weights produce nearly
identical final outputs, proving this is not a quantization issue.

## Porting notes (hard-won)

1. `ggml_flash_attn_ext` output ne is `{dh,nh,T,B}`, see above;
2. CPU mul_mat with f16 weights x f32 activations misbehaves for some shapes
   -> lin() casts to f32 and flattens to 2-D;
3. Linear bias must be an explicit `ggml_add` (ggml has no fused bias);
4. RoPE row layout `[Ah16|Aw16|Ah16|Aw16]` (cos first half = second half);
   special-token rows are identity (cos=1/sin=0) guaranteed by host tables;
5. the vggt backbone is per-frame attention (S as batch); only inter_frame
   is cross-frame;
6. `ggml_reshape_2d/4d` on contiguous tensors are pure aliases; ne products
   must match memory (64x16x1029 = 1053696 — do not eyeball it);
7. `ggml_gallocr` never reuses/frees memory of nodes marked with
   `ggml_set_output`; the intermediate-dump mechanism relies on this;
8. **strided views cannot be read via `ggml_backend_tensor_get` directly**
   (CPU get is a linear memcpy) — materialize with `ggml_cont` first;
9. CUDA unary/concat kernels require contiguous inputs; CUDA cpy does not
   support K-quant->f32 casts, so K-quant weights go through mul_mat's
   native quantized vec_dot path;
10. dust3r-style DPT must crop refinenet4's output to tap2's grid (odd
    patch grids, e.g. 336/16=21, otherwise hit `ggml_add` can_repeat
    asserts).

## Documentation map

- [FEATURE_PARITY_AUDIT.md](FEATURE_PARITY_AUDIT.md) — feature-parity audit
  vs the official repos + the cross-model metric comparison + the open-items
  list (vggt-1b TrackHead is the next milestone candidate);
- [benchmarks/README.md](benchmarks/README.md) — per-model charts, tables
  and the horizontal comparison;
- [models/MODEL_CARDS.md](models/MODEL_CARDS.md) — all nine models in one
  document: ckpt, GGUF tiers and sizes, official-protocol accuracy, latency,
  gate status and figures (mirrored as the HuggingFace model-card README via
  `scripts/sync_hf_model_card.py`);
- [AGENTS.md](AGENTS.md) — extension guide for adding new models
  (ten-step checklist, iron rules, pitfalls);
- [benchmarks/RESULTS.md](benchmarks/RESULTS.md) — historical optimization
  records.

## C API for host-application integration (ACloudViewer AICore)

`include/mapggml/capi.h` is the integration surface: a pure C ABI that
mirrors the AICore plugin contract (see ACloudViewer's
`.agents/skills/acloudviewer-aicore-plugin/SKILL.md`) — opaque contexts,
explicit options handles, typed results with release functions,
thread-local `last_error`, borrowed stride-aware image views, and no
environment variables. One context serves all nine architectures (the GGUF
`general.architecture` key dispatches internally).

```c
#include "mapggml/capi.h"

mapggml_options* o = mapggml_options_new();
mapggml_options_set_device(o, "auto");          // cpu|cuda|vulkan|metal|auto
// MoGe-3 only: mapggml_options_set_return_per_step(o, 1);  // before load
// MoGe image protocol grid: mapggml_options_set_resolution_level(o, 9);
//                           mapggml_options_set_num_tokens(o, 0);
void* ctx = mapggml_load("models/gguf/mapanything-f16.gguf", o);
mapggml_options_free(o);

mapggml_result r;
mapggml_run_images(ctx, views, n_views, &r);    // borrowed RGB8/RGBA8/... views
// or the bit-exact parity path:
// mapggml_run_frames(ctx, frames_f32, n, h, w, &r);
// optional priors / MoGe infer flags (ABI v5):
// mapggml_prior_inputs pr = {0};
// mapggml_moge_infer_options mo = {
//     -1, -1, -1, -1, -1 };  // all defaults (-1): force_projection=1,
//     // apply_mask=1, refine_steps=metadata, use_fp16=auto, return_per_step=option
// mo.force_projection = 0; mo.apply_mask = 0; mo.refine_steps = 1;
// pr.moge = &mo;
// pr.fov_x_deg = 60.0f;      // MoGe known horizontal FoV (fov_x=...)
// mapggml_run_frames_priors(ctx, frames_f32, n, h, w, &pr, &r);
// MoGe-3 optional per-step outputs (set the option before load or
// mo.return_per_step = 1):
// r.point_steps / r.points_per_step / r.depth_per_step / r.intrinsics_per_step.
// r.pose / r.depth / r.local_points / r.points / r.mask / r.scale /
// r.ray_directions / r.depth_along_ray / r.depth_z / r.intrinsics /
// r.non_ambiguous_mask / r.non_ambiguous_mask_logits / r.normal (MoGe-3) —
// family-specific fields are documented in capi.h; free with
mapggml_result_free(&r);
mapggml_ctx_free(ctx);
```

Integration notes:

- `mapggml_image_view` is layout-compatible with AICore's
  `aicore_image_view` (field-by-field conversion in the host adapter).
- `mapggml_patch_size` / `mapggml_default_image_size` let the host pick a
  patch-aligned input size; the checkpoint's own mean/std normalization is
  the graph's first op, so callers feed [0,1] pixels.
- Result fields are architecture-dependent (dust3r has no pose; the text
  embedding only exists on the omega text variant) — branch on
  `r.architecture`; every field's semantics is documented in the header.
- Contexts are not thread-safe: serialize `run_*` calls per context.
- A resolution change rebuilds the runtime (weights re-stage); keeping the
  input geometry across calls reuses everything.

Contract test: `build-cpu/bin/test_capi <model.gguf>` (options NULL-safety,
device enumeration, load-error path, frames-vs-image-view bit equality at
the nominal resolution, and multi-run bit-identical stability). MoGe C ABI:
`build-cpu/bin/test_moge_fov_capi <moge2|moge3>.gguf` (fixed-focal intrinsics
formula, rejection paths, NULL-priors bit-identity, apply_mask/force_projection/
refine_steps/return_per_step/use_fp16 options, batch S=2, and the official
image-preprocessing path).
