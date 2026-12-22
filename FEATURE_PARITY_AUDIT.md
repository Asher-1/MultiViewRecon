# Feature Parity Audit — MultiViewRecon integrated models vs the official repos, end to end

> 2026-09-24 (updated through 2026-12-22). Model-by-model comparison of every inference-side feature
> module in the official source repos (third_party/*-src + the mapanything
> main repo) against the current C++ (src/) implementation. Every row cites
> file-level evidence from the official side.
> Status: ✅ aligned and numerically verified / ⚠️ semantically equivalent,
> different implementation path / ❌ not implemented (with reasoning and a
> follow-up home).

## 1. vggt-omega (facebook/vggt-omega)

| Official feature | Official location | C++ status |
|---|---|---|
| DINOv2 ViT-L backbone + patch_embed | `vggt_omega/models/layers/vision_transformer.py`, `patch_embed.py` | ✅ `DinoVisionTransformer` (bb.*) |
| Aggregator: frame blocks + inter-frame global/register alternation (incl. AAT qk-norm) | `aggregator.py` `_run_frame_block` / `_run_inter_frame_attention_block` | ✅ `aggregator()` (register_attn_block_idx parameterized) |
| CameraHead -> pose_enc(9) | `heads/camera_head.py` | ✅ (gate pose < 0.005) |
| DenseHead -> depth/depth_conf (pixel-shuffle) | `heads/dense_head.py` | ✅ |
| **TextAlignmentHead** (language-aligned embedding: camera/register tokens -> 4 SelfAttentionBlocks -> projector -> L2 norm) | `heads/text_alignment_head.py` | ✅ **implemented 2026-09-24**: `text_head()` (reuses `block()`, rope-free), CLI emits `.text_embedding.bin`; 256-text f16 gate **PASS** (pose 0.0002 / depth 0.0001 / **text cos = 1.000000**) |
| enable_alignment switch | `vggt_omega.py:37` | ✅ GGUF `vggt.enable_text_alignment` (written by the converter's `has_text_head`) |
| Arbitrary /16-resolution inference | demo | ✅ 512 weights @ 256 input first-verified, pose maxdiff 8.7e-5 (2026-09-24) |
| autocast / amp | model side | N/A (C++ backends have their own precision semantics, calibrated by the f16/f32 gates) |

Weight variants: 512 / 416-reproduce / 256-text are all converted, each in
f16 / q8_0 / q6_K (q5_K removed 2026-09-30, dominated by q6_K; f32 retired
2026-11-28 — f16 weights are staged as F32 at load).

## 2. vggt-1b (facebook/vggt, third_party/vggt-src)

| Official feature | C++ status |
|---|---|
| DINOv2 backbone + alternating aggregator | ✅ (gate 12/12) |
| CameraHead / DepthHead / PointHead | ✅ (pt.* point head gate-verified) |
| **PointHead output to disk** (`.points.bin`/`.points_conf.bin`) | ✅ **fixed 2026-09-24**: VGGTImpl always captured world_points but the cli's vggt-family branch never wrote the files (the torch reference generator always did); after the fix the gate passes (points med_rel 0.00004 / conf 0.00000) |
| **TrackHead** (`vggt/heads/track_head.py` 104 lines + `track_modules/` 4 files ~26KB: DPT features + correlation pyramid (7 levels, radius 4) + 4-iteration trajectory refinement) | ❌ **not implemented**. The converter drops `track_head.*` explicitly (counted). Two parts are missing: (a) the C++ graph for BaseTrackerPredictor (the correlation pyramid is data-dependent, needs an im2col/warp scheme); (b) the CLI needs a **query-point input interface** (the official head accepts a grid or user-specified queries). **Follow-up: M6 candidate (~2-3 person-days)** |
| Multi-view S>2 | ✅ **numerically first-verified 2026-09-24**: vggt-1b S=4 gate PASS (pose/depth/depth_conf/points/points_conf med_rel <= 0.00006, point map included); omega S=4 pose max 0.0015 / depth med_rel 0.0006 PASS. Before that only S=2 gates and an omega throughput sweep existed |

## 3. pi3 (yyfz/Pi3) / pi3x

| Official feature | C++ status |
|---|---|
| backbone + per-layer cross-view decoder | ✅ |
| local_points / conf heads | ✅ |
| c2w pose (SVD orthogonalization) | ✅ |
| pi3x: metric scale head (`.scale.bin`) + ConvHead regression chain |  ✅ (gate 12/12 + paper protocol pinned on 13 scenes <= 0.0021) |
| pi3x: multimodal conditioning (official `intrinsics=` / rays / depth / poses branches) | ✅ **C++ native (2026-12-21)**: converter keeps `ray_embed` (2), `depth_encoder` (343), `depth_emb`, `pose_inject_blk` (90) = 2289 tensors; graph adds ray patch-add, DINOv2 depth encoder, 5 PRoPE pose-inject blocks + PRoPE attention behind `RuntimeOptions::geom_priors`; CLI `--intrinsics/--rays/--depth/--depth-z/--poses/--is-metric-scale`; C ABI v5 `mapggml_run_*_priors` (prior entry points since v2/v3). Official PyTorch all-priors parity gated 9/9 (f16/q8_0/q6_K x CPU/CUDA/Vulkan, all cells PASS); default 50-set arm AUC@5 88.5 / ATE 0.0043 / pointmaps 0.0117 / depth 0.0062 vs images-only ablation 71.3 / 0.0152 / 0.0354 / 0.0290. Pi3X depth input is z-depth (`depthmap`), not depth_along_ray; Vulkan uses the F32-accuracy profile automatically for depth priors (fp16 shader profile diverges on the ~5e3 depth-backbone residuals) |
| Multi-view | ✅ |

## 3a. pi4 (yyfz233/Pi4)

| Official feature | C++ status |
|---|---|
| custom ViT encoder (periodic 2D rotary pairs (i,i+32), blocks 11/17 dual-scale + 2048→1024 projection) | ✅ (encoder rel 0.54% vs bf16-autocast ref = the bf16 floor) |
| 16-step gated geometry decoder (TimeGates on attn/ff/output residual terms) | ✅ (gate semantics verified against official Block.forward; dec/readout 9-16% max = bf16 2048-sum accumulation) |
| CameraHead (SVD orthogonalization) / MetricHead (exp scale) | ✅ (host double-precision Jacobi SVD == torch fp32 svd; pose16 max 0.029 gate floor) |
| PointHead ConvPyramid (PixelShuffle c-major + ConfidenceHead) | ✅ (phead rel 5% vs bf16 ref) |
| DepthRefiner: FlexGEMM sparse 3D-conv UNet, 3 iterations | ✅ zero-ggml-patch: host hash-map active sets + neighbor/pool/up index tables + get_rows/mul_mat submconv; REFDIR isolated parity **1e-3** vs torch with identical inputs; dynamic graph-B rebuild on active-set change |
| viewer `pi4_scene_v1` via save_visualization | ✅ export script reuses the OFFICIAL code; scene.json structurally identical to example.py; served viewer verified in-browser (299.5k points, 0 console errors) |
| motion_decoder / tracker / motion_mask (tracking) | ✅ phase 2: converter 1559 tensors (mdec./trk./mmask. 712 tensors / 134.9M); MotionDecoder 8-step + modulation (f32 probe med 0.004 / cos 0.99999); Tracker graph (tracks cos 0.999998 / vis+conf 0.99999, official-formula replay bit-exact); MotionMask 16-block Hiera + FPN (f32 dynamic_mask cos 0.99996 after neg-mod pad / FPN-merge / skip-add-order fixes); lift_tracks host bilinear (tracks_3d cos 0.9984, NaN-mask agree 0.9995); CLI --tracking writes .tracks/.visibility/.track_conf/.dynamic_mask/.tracks_3d/.motion; gate matrix 6/6 shipped (f16/q8_0 x cpu/cuda/vulkan; the 2026-11-28 log reads 9/9 incl. the three f32 cells of the tier retired later that day; thresholds = worst bf16-ref floor x 1.4, flat across quants — see cmp_gate_matrix.py); geometry path bit-exact unchanged (tracking on/off 7/7) |
| Multi-view | ✅ (S=2 gated; decoder alternation is view-count agnostic) |

## 4. mapanything (facebook/map-anything)

| Official feature | Official evidence | C++ status |
|---|---|---|
| DINOv2 encoder + decoder + AAT | `mapanything/models/mapanything/model.py` | ✅ |
| Output heads depth/conf/pts3d/pose/ray_dirs/non_ambiguous_mask/metric scale | same file, `[raydirs(3)\|depth(1)\|conf(1)\|mask(1)]` head | ✅ all emitted (`.mask.bin` sigmoid / `.scale.bin` exp / rays unit-sphere normalized) |
| Geometric input injection (use_pose/use_depth/use_calibration) | `model.py` `_configure_geometric_input_config` + task configs (`calibrated_sfm` rays, `mvs` rays+poses, `registration`/`depth_completion` depth, `pass_through` all); optional input encoders `ray_dirs_encoder` / `depth_encoder` / cam encoders | ✅ **C++ native (2026-12-21)**: converter keeps `ray_dirs_encoder` (18) / `depth_encoder` (18) / `cam_rot_encoder` / `cam_trans_encoder` / `cam_trans_scale_encoder` / `depth_scale_encoder` / `fusion_norm_layer` = 896 tensors; graph adds all optional branches behind `RuntimeOptions::geom_priors` (0 = bit-identical images-only). CLI flags `--rays/--intrinsics/--depth/--depth-z/--poses/--pose-quats/--pose-trans/--is-metric-scale/--ignore-depth-scale/--ignore-pose-scale`; C ABI v5; official output contract written (`.ray_directions.bin`, `.depth_along_ray.bin`, `.depth_z.bin`, `.intrinsics.bin`, `.non_ambiguous_mask*.bin`; `.local_points.bin` = metric `pts3d_cam`, `.depth.bin` = camera-z, `.conf.bin` = 1+exp). Official PyTorch all-priors parity gated 9/9 (f16/q8_0/q5_K x CPU/CUDA/Vulkan); default 50-set arm (rays + depth_along_ray + pose quats/trans + metric scale) AUC@5 98.3 / ATE 0.0092 / pointmaps 0.0489 / depth 0.0433 / scale 0.036 vs images-only ablation 55.4 / 0.0235 / 0.0560 / 0.0458 / 0.163 |
| memory_efficient_inference / minibatch_size | `forward()` | ⚠️ semantically equivalent: the C++ single merged graph + chunked compute differs in memory behavior but outputs match (two-sided gate/bench parity) |
| Multi-resolution / aspect ratio | many-AR configs | ✅ (official 512x336 protocol bench, two-sided parity) |

## 5. dust3r (naver/dust3r)

| Official feature | Official evidence | C++ status |
|---|---|---|
| CroCo ViT-L/16 encoder + 12 cross-attn decoder pairs + dual DPT heads | `dust3r/model.py`, `croco/models/blocks.py`, `dust3r/heads/dpt_head.py` | ✅ Dust3rImpl (gate 12/12) |
| Pair-wise pointmaps (both heads in view1's frame) + conf = 1+exp | `dust3r/heads/postprocess.py` | ✅ |
| 2-view pose recovery | official num_views=2 protocol | ✅ closed-form rigid Procrustes (`assemble_dust3r` shared by both runtimes; 130-set bench two-sided parity < 0.1%) |
| **>2-view global alignment optimizer** | `dust3r/cloud_opt/global_align.py` (PairwiseRelation + pairwise-graph BA, 800+ lines) | ❌ intentionally not ported. Rationale: the pair-wise model's input semantics are exactly 2 views; for >2 views the official paradigm itself was superseded by VGGT/MapAnything (N-view aggregators); porting an out-of-network optimizer adds no network-alignment value. If ever needed, the bench Procrustes extends to pairwise closed-form + a pose-graph backend |
| MASt3R matching head | separate repo (naver/mast3r) | out of scope for this model (components already paved for M6+) |
| demo/Gradio/visualization | `demo_gradio.py`, `visual_util.py` | N/A (demo layer, not core inference) |

## 5a. moge2 (microsoft/MoGe, third_party/moge-src) — MoGe-2 vitl

First **monocular** family in the repo: a DINOv2 ViT-L/14 encoder with taps +
a pure-convolution ConvStack neck/heads and a **host-side** intrinsics
recovery. Output contract family #4 (`.local_points` / `.depth` / `.mask` /
`.intrinsics` / `.scale`, NO pose).

| Official feature | Official location | C++ status |
|---|---|---|
| DINOv2 ViT-L/14 encoder, `get_intermediate_layers(n=[5,11,17,23], norm=True)` | `moge/model/modules/dinov2_encoder.py`, `dinov2/models/vision_transformer.py` | ✅ `encoder_moge()` — taps at block indices 5/11/17/23, each through `bb.norm`, patch rows only (vitl14 has no register tokens), last tap's cls row feeds the scale head |
| `output_projections` 1x1 per tap, **summed** | `dinov2_encoder.py:60` | ✅ `encproj.N` conv1x1 + `ggml_add` |
| ConvStack neck: per-level 1x1 input block -> (+ running x) -> ResidualConvBlocks -> 1x1 output block -> resampler | `moge/model/modules/conv_stack.py` | ✅ `conv_stack()` |
| ResidualConvBlock `[norm, act, conv3x3(replicate), norm, act, conv3x3(replicate)] + skip` | same file | ✅ `res_block_moge()` — `in_norm`/`hidden_norm` come from GGUF metadata (this ckpt: both `none`); replicate pad materialized with views + concat |
| Resampler `conv_transpose` = `Sequential(ConvTranspose2d(k=s=2), Conv2d 3x3 replicate)`; `bilinear` = `Sequential(Upsample(align_corners=False), Conv2d 3x3 replicate)` | same file | ✅ `resampler_moge()` — **both** layers; the second conv3x3 is the one that is easy to miss (the ConvTranspose weight is NOT broadcast after training) |
| uv pyramid `normalized_view_plane_uv(base_w*2^l, base_h*2^l, aspect_ratio)` | `moge/utils/geometry_torch.py:43` | ✅ `fill_uv()` — ggml `{w,h,2}` is **plane-separated** (channel 0 = u over `[0,w*h)`, channel 1 = v over `[w*h,2*w*h)`) |
| points / mask / scale heads | `moge/model/v2.py` | ✅ `phead` / `mhead` ConvStacks + `shead` MLP on the cls token |
| Head-output resize to the ORIGINAL image size | `v2.py` `forward()` (`F.interpolate(..., align_corners=False, antialias=False)`) | ✅ `ggml_interpolate` (pixel-offset 0.5 == torch `align_corners=False`), target overridable with `--out-size h w` (the encoder input is the patch-grid size, which is NOT the original size) |
| `_remap_points` (`exp` / `sinh` / `sinh_exp` / `linear`) | `v2.py` | ✅ host, kind read from GGUF metadata |
| `recover_focal_shift` (64x64 nearest downsample + scipy `least_squares(method='lm', ftol=1e-3, x0=0)`) | `moge/utils/geometry_torch.py`, `geometry_numpy.py` | ✅ host-side C++ damped LM on the same scalar residual vector (`lm_shift()`), with an **ANALYTIC** gradient and Gauss-Newton Hessian (`JᵀJ >= 0` by construction). Matches scipy on 23/23 ETH3D samples (`scripts/diag_moge2_fov.py`, `benchmarks/results/moge2/fov_diag.json`), so the gate's intrinsics floor is input noise, not a solver mismatch. **2026-12-07 fix:** the first version used a finite-difference Hessian of the scalar cost (`h = 1e-6`) floored with `std::max(..., 1e-12)`; the second difference of a cost of order 1 is `~H·1e-12` against `~1e-15` of cost rounding, so on some images the estimate landed `<= 0` and the floor turned it into a `~1e13` step — every trial rejected, `lambda > 1e12`, `shift` left at 0 (cost ~1000x the optimum, `fov_x` off by 15-18 deg). This was the entire `fov_x` tail of the official bench; see `benchmarks/RESULTS.md` §12.4 |
| `fx/fy` + `intrinsics_from_focal_center(fx, fy, 0.5, 0.5)`, `depth = z + shift`, `force_projection`, `x exp(scale)` | `v2.py` `infer()` | ✅ host, same formulas; the official `mask_binary &= points[...,2] > 0` gate is applied for BOTH MoGe-2 and MoGe-3 since the 2026-12-22 final audit (MoGe-2's gate frames contain no depth<=0 pixels, so its archived metrics are unchanged) |
| Optional known horizontal FoV prior (`infer(fov_x=...)`: focal fixed from `fov_x`, `solve_optimal_shift` only) | `moge/model/v2.py` / `v3.py` `infer()`, `moge/utils/geometry_numpy.py:solve_optimal_shift` | ✅ **C++ native (2026-12-22)**: `GeometricInputs::fov_x_deg` + `MoGe2Impl::lm_shift_fixed()` (fixed-focal damped LM; `fx = 0.5/tan(fov_x/2)`, `fy = fx * aspect`); CLI `--fov-x deg` / `fov_x=deg` token; C ABI v5 `mapggml_prior_inputs.fov_x_deg` (field since v3); default 0 estimates focal bit-identically. `tests/test_moge_fov_capi` PASS CPU/CUDA/Vulkan; two-sided `bench_moge_official.py --oracle` ETH3D subset 10 worst \|delta\| f16 / q8_0 = 0.002493 / 0.000560, fov_x deviation/mae delta <= 2.4e-6; default auto-focal gate 6/6 PASS. Evidence: `benchmarks/results/moge2/fov_x_oracle_2026-12-22.txt` |
| `apply_mask` (+inf outside the mask) | `v2.py` `infer()` | ✅ **C++ native (2026-12-22 final audit)**: official default `apply_mask=True` (+inf outside mask for points/depth, normal zeroed outside; per-step masks under `return_per_step`); `--apply-mask 0` (and `mapggml_moge_infer_options.apply_mask`) restores the finite unmasked eval contract (normal kept unmasked like torch). Verified vs official torch `infer(apply_mask=True)` (finite/inf pattern matches; f16 mask edge noise only) |
| `force_projection=False` | `v2.py` `infer()` | ✅ **C++ native (2026-12-22 final audit)**: official default true (points rebuilt from depth + intrinsics); `--force-projection 0` / `mapggml_moge_infer_options.force_projection` emits the affine point map with the z shift and metric scale while depth/intrinsics stay identical (torch parity: depth memcmp equal, points med_rel 4.6e-4 on the gate frame) |
| normal head | `normal_head` | ✅ metadata-driven shared builder (`moge2.has_normal_head` -> `nhead` ConvStack, `.normal.bin`, `VGGTOutputs::normal`; C ABI v5 `mapggml_result.normal`). The shipped `moge-2-vitl` checkpoint has no normal head, so its GGUF carries none and the output is absent; the converter keeps `normal_head.*` + the flag if a `*-normal` checkpoint is converted |
| batch dim B>1 | `v2.py` | ✅ **C++ native (2026-12-22 final audit)**: monocular builder accepts S>=1 (encoder taps/uv/heads/resizer batch dims, per-batch host focal/shift/intrinsics/metric scale; MoGe-3 refiner runs per-batch voxelization with per-batch z-offset/condition slices); CLI `--S n` / equal-size `--images` batch and C ABI `n_views`; CUDA conv_transpose k==s fast path gated to N==1 (patch 0002) so batched resamplers use the correct generic kernel; torch batch parity verified (moge2 S=2 both views med_rel <=1.6e-3; moge3 S=2 2-step refiner both views med_rel ~1.4-1.7e-3) |
| official `infer()` internal preprocessing (`resolution_level`/`num_tokens` grid + antialias=True resize to original shape) | `v2.py`, `dinov2_encoder.py` | ✅ **C++ native (2026-12-22 final audit)**: MoGe `--images` and C ABI `mapggml_run_images*` decode raw images at their original size, compute the official grid (`num_tokens_range`, `resolution_level`/`num_tokens`), resize in-graph with `ggml_interpolate` bilinear `GGML_SCALE_FLAG_ANTIALIAS` (matches torch `F.interpolate(antialias=True)` to 2.4e-7 on CUDA/Vulkan), and output at the original size. CLI `--resolution-level`/`--num-tokens` + C ABI `mapggml_options_set_resolution_level/num_tokens`; the preprocessed `--bin` path stays bit-exact (baseline grid code unchanged). Raw-image 240x320 `--images` vs official torch `infer(resolution_level=1)`: points med_rel 1.46e-4 / depth 3.55e-4 / mask exact / fx rel 2.84e-4 |
| Variable `num_tokens` / `resolution_level` | `v2.py` | ✅ any patch-multiple H/W (pos_embed bicubic + `interpolate_offset=0.1`, `antialias=False`); official `round()` grid formula implemented natively by CLI/C ABI image paths (`moge_official_grid`), and still reproduced in `benchmarks/baselines/mapggml_cpp_moge2.py` |
| fp16 autocast (`infer(use_fp16=...)`) | `v2.py`/`v3.py` `infer()`, `model/utils.py` | ✅ **C++ native flag (2026-12-22 final audit)**: `--use-fp16 0|1` (or `mapggml_moge_infer_options.use_fp16` / `RuntimeOptions::moge_use_fp16`); omitted = auto (GGUF-tier native). 1 = F16 autocast-like graph path (matmul/conv weights staged F16 on CUDA/Vulkan, F16 im2col/refiner kernels on: f32 GGUF weight buffer 1.48 -> 0.74 GB, 266 tensors staged F16); 0 = F32 compute path (F16 GGUF weights widened, F16 conv island/refiner kernels off). CPU backend stays F32 (torch CPU autocast fp16 is unsupported/disabled); quantized tensors keep their quantized weight tier. Verified both modes finite/deterministic on CUDA/Vulkan |

Weight variants: `Ruicheng/moge-2-vitl` converted in f16 / q8_0 (0.70 / 0.41 GB,
576 tensors: 147 quantized Linear + 429 float conv/GN/LN/embeddings).

## 5b. moge3 (Ruicheng/moge-3-vitl) — shipped 3-step refiner (Stage B/C)

Monocular family, added 2026-12-08; Stage B/C (3-step Sparse3DUNet refiner)
completed 2026-12-22. `MoGe3Impl : MoGe2Impl` inherits the whole MoGe-2 graph
and adds:

| Official feature | Official location | C++ status |
|---|---|---|
| `MoGeModel(MoGeModelV2)` override of `forward` (the refine loop) | `moge/model/v3.py` | ✅ **Stage B/C (2026-12-22) + generic metadata-driven builder (final audit)**: `refine_steps=3` shipped default, runtime `--refine-steps N` override; all 86 `refiner.*` tensors converted (`ref.*`, 5-D submanifold kernels flattened to `(Co,27*Ci)`); **every structural constant comes from GGUF metadata**: arbitrary level count >= 2, channels/encoder+decoder block counts (0 allowed), bottleneck blocks (0 allowed), arbitrary downsample factors > 1 whose product equals `encoder_downsample` and matches the points-head grid (upstream Sparse3DUNet assert), `in_channels >= 3` (host zero-pads extra channels), `out_channels == 1` (v3 `_refine_logz` squeeze contract), kernel_volume 27 (upstream fixed 3x3x3), z resolution/norm eps/pool/up/act tags validated. Per-step re-voxelize (z=round(logz*depth_res), actual z-span tables, no 1024 cap) -> Sparse3DUNet (submanifold 3x3x3 = 27-way im2col GEMM, factor^3 mean pool by per-cell count, nearest upsample, encoder_feature concat -> `encoder_fuse` + `fuse_proj`) -> `logz += out_logz`; final bilinear coord resize (align_corners=False, antialias=False) + exp remap. CUDA device-side index build (5-level 2x 8-slot shipped layout; other configs take the generic host path), Vulkan device conv0 + host index build, CPU host index build. Per-step `.logz_in_step{k}` / `.out_logz_step{k}` / `.logz_refined_step{k}` dumps; refiner-only gate 6/6 PASS; end-to-end gate 6/6 PASS; official ETH3D subset10 two-sided parity (f16 worst delta 0.00688, q8_0 0.07103 fov_x); synthetic 3-level / ds=[4,4] / in=4 / bottleneck=0 GGUF builds and runs 2 steps (incl. graph-B capacity rebuild) on CPU/CUDA/Vulkan. Graph-B encoder-condition upload cache is invalidated per inference (same-ctx repeated S=1 `--serve`/C ABI regression covered by `test_moge_fov_capi`). Evidence: `MoGe-3_EVALUATION.md` status update 6, `benchmarks/results/moge3/gate_moge3_refiner_calibration_2026-12-22.txt`, `official_refiner_eth3d_s10_2026-12-22.txt`, `refiner_speed_2026-12-22.txt` |
| normal head (third ConvStack over the same neck outputs) | `moge/model/v3.py` | ✅ built when `moge3.has_normal_head` is set; `.normal.bin` = `F.normalize(dim=-1)` zeroed outside the mask; gate normal med_rel 0.00005-0.00106, cosine >= 0.99997 (refiner leaves mask/normal unchanged) |
| `points[...,2] > 0` folded into the mask | `v3.py` | ✅ `strict_mask_gate()` applies the official gate for MoGe-3 and MoGe-2 (2026-12-22 final audit; MoGe-2's gate frames have no depth<=0 pixels so its archived numbers are unchanged) |
| interpreter / eval shim (`flex_gemm` is imported at module scope; its Triton kernels run at refine_steps>0) | — | ✅ `scripts/moge_env.py` + `scripts/moge_flexgemm_shim.py` (installed by `scripts/moge_official_torch_refiner.py` / spy scripts; repairs the Triton 3.2.0 reverse-cumprod bug at 3-tap collapse, no-op on 3.7.1); gate ref generated with CUDA torch + flex_gemm via `regen_gate_refs.sh` (`/tmp/mapggml/ref/moge3_refin3`) |
| optional known horizontal FoV prior (`infer(fov_x=...)`) | `v3.py` `infer()` (inherits v2 logic) | ✅ inherited from `MoGe2Impl` (`--fov-x` / `fov_x=` / C ABI v5 `fov_x_deg`, field since v3); two-sided `--oracle` ETH3D subset10 worst \|delta\| f16 / q8_0 = 0.000314 / 0.001973, fov_x delta <= 2.4e-6; evidence `benchmarks/results/moge3/fov_x_oracle_2026-12-22.txt` |
| official optional `return_per_step` outputs (`points_per_step` / `depth_per_step` / `intrinsics_per_step`) | `v3.py` `forward()` / `infer()` | ✅ **C++ native (2026-12-22 final audit)**: `RuntimeOptions::return_per_step` + CLI `--return-per-step` writes `.points_per_step{k}.bin` / `.depth_per_step{k}.bin` / `.intrinsics_per_step{k}.bin` for `k=0..refine_steps` (initial + each refinement, step-major; `meta.json` `point_steps`); C ABI v5 `mapggml_options_set_return_per_step` + `mapggml_result::{point_steps, points_per_step, depth_per_step, intrinsics_per_step}`; last entry is bit-identical to the final outputs; validated vs official torch `infer(return_per_step=True)` on the 518 gate frame (f16: points med_rel 3.3-4.3e-4, depth 4.0-5.4e-4, fx rel <=2.2e-4, 4/4 steps) |
| non-default infer flags (`force_projection=False`, `apply_mask=True` inf masking, `use_fp16` autocast, runtime `refine_steps` override, `return_per_step`) | `v3.py` `infer()` | ✅ **all C++ native (2026-12-22 final audit, C ABI v5)**: CLI `--force-projection 0|1`, `--apply-mask 0|1`, `--use-fp16 0|1`, `--refine-steps N`, `--return-per-step`, `--fov-x`, `--resolution-level`, `--num-tokens` (+ same key=value tokens on `--bin-list`/`--serve`); C ABI `mapggml_moge_infer_options` pointer in `mapggml_prior_inputs.moge` (fields force_projection/apply_mask/refine_steps/use_fp16/return_per_step, all -1 = default) and per-call runtime rebuild where needed. `refine_steps` is a true per-call override (graph A builds refiner branches whenever `has_refiner`; 0 disables, N steps re-voxelizes per step; `--refine-steps` at conversion still stamps the metadata default). Official torch parity on the gate frame: force_projection=0 / refine_steps=1 / return_per_step points med_rel 3.8e-4, depth 4.5e-4, normal 1.9e-4, fx 1.7e-4; apply_mask=1 matches +inf/mask pattern (f16 mask edge noise only); `return_per_step` last entry bit-identical to final |
| output surface (CLI + C ABI) | `infer()` return dict | ✅ CLI: `.local_points.bin`, `.depth.bin`, `.mask.bin`, `.intrinsics.bin`, `.scale.bin` (S values), `.normal.bin`, `.meta.json` (+ `--return-per-step` `.points/depth/intrinsics_per_step{k}.bin` + refiner diagnostic step dumps); C ABI v5: `mapggml_result` exposes normal, local_points, depth, mask, scale (S values), intrinsics and optional per-step outputs (`return_per_step` option or `moge.return_per_step`); `mapggml_moge_infer_options` carries all official infer switches; `mapggml_options_set_resolution_level/num_tokens` drive the MoGe image protocol |

Weight variants: `Ruicheng/moge-3-vitl` in f16 / q8_0 (0.79 / 0.47 GB,
700 tensors: 86 refiner tensors, 614 Stage-A tensors; f16 = 180 F16 + 520 F32,
q8_0 = 178 Q8_0 + 522 F32). `--no-refiner` reproduces the historical Stage-A
file byte-for-byte (715,467,904 B, 614 tensors, `refine_steps=0`). A local f32
dev probe (`moge3-f32.gguf`, 700 tensors, not shipped, not on the hub).

## 6. Cross-model metric comparison (TDX-style ETH3D multi-view, 2/4/8/16 views, 50 sets; 130-set 2-view parity reference)

The cross-model accuracy headline is the **TDX-style ETH3D multi-view
default arm** protocol (official MapAnything ETH3DWAI random-walk sampler, seed
777, covisibility 0.025, views 2/4/8/16, 50 sets = 1 per (scene, count) pair,
512x336 patch-16 / 518x336 patch-14, equal weight per view count, C++ f16,
2026-12-21). Default arm: mapanything / pi3x = ALL available official ETH3D GT
priors fed natively in C++ (oracle priors, explicitly labelled; not
same-input); other models images-only (no prior path). Images-only ablation:
mapanything 0.0560 / 0.0458 / 0.0235 / 55.4 / 1.267 / 0.1631, pi3x 0.0354 /
0.0290 / 0.0152 / 71.3 / 0.716 / 0.2567.

| Model | sets | pointmaps_abs_rel | z_depth_abs_rel | ATE RMSE | AUC@5 | rot_err_deg | metric_scale_abs_rel |
|---|---|---|---|---|---|---|---|
| vggt-omega (images-only) | 50 | 0.0252 | 0.0165 | 0.0075 | 82.7 | 0.618 | 0.7694 (proxy) |
| pi4 (images-only) | 50 | 0.0302 | 0.0230 | 0.0102 | 76.6 | 0.782 | 0.2024 |
| pi3x (all priors, oracle) | 50 | **0.0117** | **0.0062** | **0.0043** | 88.5 | 0.407 | 0.2165 |
| mapanything (all priors, oracle) | 50 | 0.0489 | 0.0433 | 0.0092 | **98.3** | **0.236** | **0.0357** |
| pi3 (images-only) | 50 | 0.0558 | 0.0448 | 0.0290 | 61.8 | 1.020 | 0.7348 (proxy) |
| vggt-1b (images-only) | 50 | 0.0436 | 0.0365 | 0.0196 | 61.0 | 1.288 | 0.7856 (proxy) |
| dust3r | — | — (pair-wise, S=2 only: no multi-view point) | — | — | — | — | — |

Conclusions (answering "which model has the best metrics"):
- **vggt-omega is first across the board** on the images-only same-input
  multi-view protocol (pointmaps 0.0252, depth 0.0165, ATE 0.0075, AUC@5 82.7,
  rot 0.62°).
- **pi4 is second on images-only geometry** (0.0302 / 0.0230 / 0.0102 / AUC@5
  76.6) and second on real metric scale (0.202); **pi3x** third on the
  images-only ablation (0.0354 / 0.0290 / 0.0152 / AUC@5 71.3, scale 0.257).
- **Default all-priors arm (2026-12-21; oracle priors, native C++, explicitly
  labelled and not same-input)**: only mapanything and pi3x officially accept
  multimodal geometric conditions; the other five have no prior input path
  and stay images-only. Fed all available official ETH3D GT priors, **pi3x**
  leads dense geometry (pointmaps 0.0117, depth 0.0062, ATE 0.0043, AUC@5
  88.5), and **mapanything** leads AUC@5 98.3, ATE 0.0092, rot 0.24° and
  metric scale 0.036 (rays + depth_along_ray + camera poses + metric scale).
  Images-only ablation for the same checkpoints: mapanything 55.4 / 0.0235 /
  0.0560 / 0.0458 / 0.163, pi3x 71.3 / 0.0152 / 0.0354 / 0.0290 / 0.257.
  Both C++ native prior arms are parity-gated against the official PyTorch
  forward across CPU/CUDA/Vulkan x shipped tiers (18/18 PASS,
  `scripts/test_multimodal_parity.py`) and reproduced on the identical 50
  sets by `scripts/bench_multiview_torch.py --prior all`
  (`benchmarks/results/fleet/README.md`).
- **mapanything images-only root cause**: its low images-only geometry
  (pointmaps 0.0560, depth 0.0458, ATE 0.0235, AUC@5 55.4) is the checkpoint's
  images-only behaviour, not a CLI/evaluator or ray-embedding bug: the 2-view
  slice matches the 130-set parity row (AUC@5 56.9 vs 57.5), official PyTorch
  reproduces all 50 sets, the ray/multi-camera INPUT encoders are inactive in
  images-only mode (max |diff| 0.0 vs official `images_only` config; the C++
  GGUF retains those encoders and selects them via
  `RuntimeOptions::geom_priors`; `--prior auto` enables all of them).
- Paired nested-prefix walks (33 walks, same frames/order, images-only) keep
  mapanything pointmaps/depth flat or improving from 2 to 16 views while
  AUC@5 56.4 -> 51.7 and ATE 0.0160 -> 0.0283: most of the independent-walk
  fleet drop (AUC@5 56.9 -> 46.8, ATE 0.0066 -> 0.0387) is set difficulty
  (`benchmarks/results/fleet/README.md`,
  `benchmarks/results/fleet/mapanything_rootcause.json`).
- **vggt-1b** fourth on images-only geometry (AUC@5 61.0); **pi3** ties
  mapanything on dense geometry but has the worst ATE (0.0290) of the N-view
  models; **dust3r** is pair-wise (S=2 only) and excluded from the multi-view
  ranking.
- The **130-set 2-view official protocol** (2026-11-27, 130 sets, Wx336) is
  kept as the C++↔torch parity evidence: cpp f16 is within 1% of torch on
  pointmaps / depth / ATE for six models and 3.9% for pi3 (cpp better side);
  the two-sided tables live under `benchmarks/results/<model>/` and
  `benchmarks/charts/fleet/fleet_summary.md`. MoGe-2 / MoGe-3 are monocular
  (see §5a/§5b) and are not part of either table.

## 7. Fixes and verifications triggered by this audit

1. **Latency chart pipeline fix**: backend-name normalization in
   `plot_charts_model.py` (the CLI records ggml's native `CUDA0/Vulkan0`
   while the chart loop matched `CUDA/Vulkan` — every model's
   e2e_latency_bar silently showed CPU bars only). All models now render
   the full 3 backends x 4 quantizations.
2. **cpp f32 latency filled in** for pi3/pi3x/vggt-1b/mapanything/dust3r on
   all backends (incl. the newly converted mapanything-f32 GGUF); dust3r
   Vulkan latency added.
3. **omega TextAlignmentHead implemented** (see §1); the 256-text variant
   entered the gate for the first time.
4. **Resolution generalization first-verified**: omega 512 weights @ 256
   input PASS (gates previously covered only the nominal resolution).
5. **vggt-1b point-map output to disk** (found by this audit's second
   pass): fixed and gate-verified.
6. **First S>2 numeric parity**: vggt-1b S=4 (5 outputs) and omega S=4 all
   PASS; `cmp_gate_matrix.py` gained an optional `[S H W]` override.
7. **vggt-omega official bench extended from 10 to 130 sets**:
   `bench_official_eth3d_130set.md`, two-sided deltas all < 1%, pose_auc_5
   79.2 vs the official reference 79.53.
8. **CPU latency exclusivity discipline**: an earlier latency batch ran
   concurrently with a full-core build and was contaminated (pi3 CPU f16
   17609 ms vs the true 10249 ms, 42% off); all CPU rows re-measured
   exclusively, GPU f32 rows re-verified.
9. **CPU quant-tier gate floors fixed at the root (2026-11-28)**: the
   three CPU FAILs of the 2026-11-27 fleet gate (omega q8_0 depth, pi3 q5_K
   and pi3x q6_K local_points) were ggml-cpu quantizing the ACTIVATIONS
   under quantized weights while CUDA/Vulkan run f16/f32 matmuls. The
   builder's `cpu_dequant_prefixes()` hook stages the encoder's quantized
   weights as F32 on the CPU backend only; the full matrix (7 archs incl.
   pi4) is 57/57 PASS with the thresholds unchanged (+ 3/3 for the
   mapanything q5_K tier added later that day) —
   `benchmarks/results/gate_matrix.md` (2026-11-28 section).
10. **Monocular family + two more models (2026-12-08/09, current 2026-12-15; moge3 refiner 2026-12-22; final upstream-alignment audit 2026-12-22)**:
   MoGe-2 (§5a) and MoGe-3 (§5b; Stage A on 12-09, Stage B/C 3-step refiner
   2026-12-22) add the fourth output contract
   (`.local_points/.depth/.mask/.intrinsics/.scale`, plus moge3 `.normal`).
   The fleet gate is **69/69 PASS on 2026-12-15** on the shipped ggml 0.27.0
   binaries (9 archs; 63/63 on 12-08, 69/69 on 12-09) and the shipped moge3
   refiner tier re-gates **6/6 PASS on 2026-12-22** with per-step refiner-only
   rows; final audit (2026-12-22): MoGe-2 strict depth>0 mask gate enabled,
   C ABI v5 added `mapggml_result.normal` and official `return_per_step`
   per-step outputs for MoGe-3; the follow-up alignment closure (2026-12-22)
   adds all remaining official infer flags (`force_projection`, `apply_mask`
   default true, `use_fp16`, runtime `refine_steps`, `return_per_step`) in CLI
   and C ABI v5, monocular batch S>=1, the official raw-image preprocessing
   protocol for `--images`/`mapggml_run_images`, and a fully metadata-driven
   Sparse3DUNet builder (generic levels/downsample factors/channels; patch 0002
   also gates the CUDA conv_transpose k==s 4-GEMM path to N==1);
   Vulkan NV_coopmat2 is
   off by default since 2026-12-10 (RESULTS §14.8); the MoGe CPU gap was
   closed on 2026-12-15 by a direct 3x3 F32 conv + explicit AVX2 SGEMM
   (RESULTS §41); the patch stack is four per-backend patches
   (`0001`-`0004`, `third_party/ggml-patches/README.md`; 0002 gained the
   MoGe refiner standalone conv0 kernel + per-level pool counts on 2026-12-22).

## 8. Known unimplemented list (by priority)

| Item | Model | Estimate | Value |
|---|---|---|---|
| TrackHead + CLI query-point interface | vggt-1b | 2-3 person-days | One of the official four heads (the point-tracking demo's core selling point) |
| >2-view global alignment optimizer | dust3r | 3-5 person-days | Low (see §5 for the reasoning) |
| MASt3R model as a whole | new model, M6 | same scale as M5 | matching/dense-correspondence capability |
