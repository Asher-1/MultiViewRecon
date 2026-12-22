# AGENTS.md — MultiViewRecon multi-model end-to-end inference: extension guide and iron rules

> Audience: AI agents / developers extending this repo with new models
> (the VGGT paradigm: DINOv2-style encoder + globally-attentive decoder +
> multiple output heads) into ggml C++ end-to-end inference.
> This file records only **field-proven** rules; implementation details live
> in `FEATURE_PARITY_AUDIT.md` (alignment status and the
> cross-model metric table), and the per-model `benchmarks/results/*/`
> reports.

---

## 0. Six iron rules (violating any of them means redoing the work)

1. **Every change to third_party/ggml must go through a git patch**
   (`third_party/ggml-patches/NNNN-*.patch`, applied idempotently
   at CMake configure time by `scripts/apply_ggml_patches.sh`).
   Hand-editing the vendored ggml sources is forbidden. Since 2026-12-12 the
   submodule is pinned at ggml **v0.27.0** (`a05c992`; it was v0.24.0
   `456172e` until then). Since 2026-12-15 the stack is **FOUR patches, one
   per backend** — the FILE boundary is the bucket boundary (47 touched files,
   no file is edited from two buckets), so no hunk-level split was needed:
   - `0001-ggml-generic.patch` — `include/ggml.h` + `src/ggml.c` only: the
     core-op API (`ggml_get_rows_typed`, `ggml_pad_ext_replicate`, the third
     `GGML_OP_PAD` mode for REPLICATE rings, pitfall #48);
   - `0002-ggml-cuda.patch` — every CUDA lever: conv_transpose k==s fast path,
     TF32 env knob, `ggml_get_rows_typed` impl + narrow-row grid-stride,
     norm/group-norm F16, GN multi-block + im2col F16 src, cuBLAS direct-F16
     dst, pi4 submconv (custom op + tensor-core + bias), refiner GPU index
     build + fused refiner pool, `pad_replicate` mode, f16-GEMM FP32-accum
     (OPT-IN via `MAPGGML_F16_GEMM_ACC32`, pitfall #49), im2col adjacent-iow
     (BIT-EXACT, pitfall #50), k==s==2 convt-GEMM (NOT bit-exact, pitfall
     #50; gated to N==1 since 2026-12-22 — the 4-GEMM flat layout was wrong
     for batch N>1), the 0.27.0 repoint hunks (pitfall #73), per-node device timestamps
     (`%globaltimer`, instrumentation), standalone refiner level-0 conv0 index
     kernel and optional per-level pool counts (`pool_cnt_lvl`, NULL = legacy
     pi4 shared-count behavior; used by MoGe-3);
   - `0003-ggml-vulkan.patch` — every Vulkan lever: norm/group-norm F16,
     get_rows vec narrow-row, im2col F16 src, the pi4 refiner (conv0 device
     idx, bins, pool chain, fill, fused sync, coopmat2 fused row-gather GEMM,
     subgroup-per-row NORM), `pad.comp` mode 2 (pitfall #55), im2col
     adjacent-ow (BIT-EXACT, pitfall #53), the 0.27.0 repoint hunks, the
     per-node timestamps and every probe/lever (matmul tile / B-type /
     split-k probe, occupancy tile, FA probe + OPT-IN F16 K/V scratch, B-F16
     pre-convert, coopmat1 tile probe, conv probe, GEMV probe, rows-per-
     workgroup knob + launch-bound default, pitfall #93);
   - `0004-ggml-cpu.patch` — every CPU lever: im2col row split (BIT-EXACT,
     pitfall #61), `pad_replicate` mode (BIT-EXACT), per-node wall-clock perf
     logger (`MAPGGML_CPU_PERF_LOGGER`, instrumentation), k==s==2 convt-GEMM
     (NOT bit-exact, pitfall #70), AVX2 gelu-erf, 3x3 interior im2col fast
     path + NT stores, direct 3x3 F32 conv with fused replicate pad + bias
     (`op_params[6]`/`[7]`), explicit AVX2 4x3 F32 SGEMM microkernel
     (bit-exact).
   All four are applied for every build; the split is organisational.
   `scripts/merge_patches_by_backend.sh <out_dir>` regenerates them from the
   patch stack via a TEMP index (HEAD + `git apply --cached` of every
   top-level patch, asserted equal to the live worktree, then `git diff
   --cached` per bucket; `GIT_INDEX_FILE` verified `<unset>` afterwards); the
   merged stack verified `RESULT: PASS` (4/4 applied, zero skipped,
   byte-identical to the live worktree, reverse back to pristine HEAD) and
   the live worktree is byte-for-byte what it was, so no build and no gate
   had to be re-run. The pre-merge 18-patch stack (0001..0018 — the 0.27.0
   port + the 2026-12-14 hardware merge) and the three older archive
   directories are deleted; both stay recoverable from git history (commit
   ids in `ggml-patches/README.md`, which also maps old patch ids and the
   older per-lever ids to the four backend patches). **The vendored sources
   still carry `// mapggml patch 00NN` comments naming the OLD numbers — do
   NOT renumber them** (that would be a hand-edit of the vendored tree);
   resolve them with the table in `ggml-patches/README.md`. A NEW ggml change
   is made in the live ggml worktree and folded into its backend bucket by
   `scripts/merge_patches_by_backend.sh <out_dir>` (copy the four resulting
   files back; the other three buckets stay byte-identical) — the stack stays
   FOUR patches, one per backend. An optional reviewable delta may first be
   extracted as `0005-<cuda|vulkan|cpu|generic>-*.patch` (pitfall #17/#27
   temp-index recipe) and then re-merged. Never hand-edit a patch file.
   Verification:
   the four backend patches are FILE-DISJOINT (no file is edited by two
   buckets, no hunk-level stacking), so inside `third_party/ggml`
   `git apply --check --reverse ../ggml-patches/NNNN-*.patch` succeeds for
   EACH of the four on the live worktree (a re-run of `apply_ggml_patches.sh`
   reports `already applied (reverse-check ok)` for all four; the
   "applied-but-superseded" skip branch it carries is LEGACY from the
   pre-2026-12-15 stacked stack and never fires on the current four). The
   authoritative check is still the REPLAY in
   `bash scripts/verify_ggml_patch_stack.sh` — HEAD export + ascending apply
   of every top-level patch, byte-for-byte `cmp` against the live worktree,
   then descending reverse back to pristine — anchored by ZERO patches
   skipped (a skipped patch's NEW files never appear on a fresh worktree;
   pitfall #40). If a future `0005-...` patch DOES stack on a bucket's lines,
   the replay check is what catches the resulting reverse-context break
   (pitfall #32b). The repo's own code (`src/*.cpp`) is committed normally
   and does not go through patches.
2. **No gate, no "done".** An integration counts as done only when the
   full five-piece suite passes: the gate matrix (quantizations x backends)
   + the official-protocol bench + (if the paper defines one) the paper
   protocol eval + the real-scene reconstruction comparison + the speed
   comparison. Numbers must be measured on both sides (official torch vs
   cpp); quoting one side or upstream prose is forbidden.
3. **The comparison protocol must be aligned item-by-item with the baseline
   implementation** (scale alignment, masks, resolution, sampling window).
   This repo's reconstruction comparisons always use avg_dis scale
   alignment + view0-frame point clouds (the pi3 family takes depth from
   `local_points[...,2]`, the vggt family from its dedicated depth head).
   Skipping the alignment makes even the torch reference "fail" (pi3x once
   showed a bogus AbsRel of 0.52 this way).
4. **Layout first**: before writing any numeric comparison, write both
   sides' tensor memory layouts verbatim in the script docstring (pitfall
   #10: ggml's fastest axis is ne[0]; the numpy equivalent of {W,H,C,S} is
   (S,C,H,W); for square grids the flat torch/cpp bytes coincide, which
   hides axis errors).
5. **Chain of numeric evidence**: every conclusion needs dump/replay/
   identity-probe support; a self-contradiction like "corr ~0 but the final
   corr is 0.9999" means the comparison script's layout is wrong, not the
   model.
6. **`third_party/mapanything-src` is upstream, pinned (`3d10cf7`, upstream
   `main`) and kept PRISTINE**, exactly like the other model submodules
   (`moge-src`, `pi3-src`, `pi4-src`, `vggt-src`, `vggt-omega-src`,
   `dust3r-src`) — it is never hand-edited and carries NO patch stack. The
   former five-file local delta (`third_party/mapanything-patches/`, deleted
   2026-12-15 with its applier) only fixed an upstream
   `np.linalg.linalg.svd` spelling in `align()` — the alias still resolves on
   numpy 1.26/2.2 (numpy 2.x warns it is private; upstream still has the
   typo at `b9e220c`) — plus a `--output_dir` default that no script in this
   repo uses.
   Layout note (2026-12-08): this repo is the former `cpp_ggml/` directory of
   `map-anything-ggml` promoted to the repository root. The python framework
   is no longer part of the repo — it is the `mapanything-src` submodule — so
   in the scripts `REPO` and `CPP` both resolve to THIS root, and every
   `import mapanything` goes through `third_party/mapanything-src` (either an
   explicit `sys.path.insert` or `PYTHONPATH`).

---

## 1. Unified architecture (registry pattern, same as mapanything)

```
src/graph_builder.hpp   IGraphBuilder interface + the unified ModelOutputs struct
src/vggt_graph.cpp      one Impl per model + static RegisterBuilder at the file bottom
src/gguf_loader.cpp     per-architecture metadata branch keyed on general.architecture
src/cli.cpp             arch-agnostic: read inputs -> builder.build -> compute ->
                        write .pose/.depth/.conf/... files per ModelOutputs family
```

- Each builder = `struct XImpl : IGraphBuilder` plus, at the file bottom,
  `static RegisterBuilder g_reg_x("arch_name", []{...});`.
  New models **add** an Impl and a registration; modifying the public
  behavior of existing Impls is forbidden (backward compatibility).
- Output contracts come in **three** families (where cli.cpp writes files);
  within a family the file names are identical:
  - vggt family: `pose.bin` = pose_enc (S,9), `.depth.bin`,
    `.depth_conf.bin` (+ `.points.bin`/`.points_conf.bin` for vggt-1b's
    point head, + `.text_embedding.bin` for the omega text variant);
  - pi3 family: `pose.bin` = row-major c2w 4x4 (translation at flat
    3/7/11!), `.local_points.bin`, `.conf.bin`, `.depth.bin` (= the
    local_points camera-z; the pi3 family has no dedicated depth head and
    the CLI writes it so downstream viz/npz work uniformly),
    `.points.bin`, `.pose_raw.bin` (pi3x/mapanything also write
    `.scale.bin`; mapanything also `.mask.bin`; the multimodal models
    additionally write the official geometric outputs `.ray_directions.bin`,
    `.depth_along_ray.bin`, `.depth_z.bin`, and mapanything also
    `.intrinsics.bin` (recovered pixel K), `.non_ambiguous_mask.bin` (>0.5),
    `.non_ambiguous_mask_logits.bin` — mapanything `.local_points.bin` =
    metric `pts3d_cam = ray * depth_along_ray`, `.depth.bin` = camera-z,
    `.conf.bin` = 1+exp, `.scale.bin` = exp);
  - dust3r family: no pose (pair-wise; both pointmaps in view1's frame),
    `.local_points.bin`, `.conf.bin`, `.depth.bin`, `.points.bin`.
  - moge3 with `refine_steps>0` additionally writes per-step
    `.logz_in_step{k}.bin` / `.out_logz_step{k}.bin` /
    `.logz_refined_step{k}.bin` at the points-head resolution (592x592 for
    518 input), `meta.json` `refine_steps`, and `VGGTOutputs::{refiner_logz_in,
    refiner_out_logz, refiner_logz_refined, refiner_steps, refiner_h,
    refiner_w}`; with `refine_steps==0` nothing is written and the Stage-A file
    set is unchanged. `--return-per-step` (RuntimeOptions::return_per_step +
    VGGTOutputs::{point_steps, points_per_step, depth_per_step,
    intrinsics_per_step}; also in C ABI v5) writes the official
    `infer(return_per_step=True)` initial + per-refinement maps as
    `.points_per_step{k}.bin` / `.depth_per_step{k}.bin` /
    `.intrinsics_per_step{k}.bin` for k=0..refine_steps.
  A new model must fall into one of these families or explicitly extend
  ModelOutputs + the cli write-out branch. Token-consuming models (decoders
  built on top of the backbone tokens, e.g. QuerySplat) do not need a dump
  build: construct the runtime with `RuntimeOptions::expose_tokens = true`
  and read `VGGTOutputs::cached_tokens` (cached layers {2C, Nagg, S} f32
  appended in cached_layer_idx order) plus `patch_token_start` — available
  in every production build.
- Shared components (encoder/rope/decoder/attention_v/block_v) are reused
  through inheritance (Pi3XImpl : Pi3Impl). Changing a shared component
  requires re-running the gates of **all** models.
- **Optional multimodal geometric priors (mapanything / pi3x, 2026-12-21)**:
  the GGUF converters retain every official geometric-encoder tensor
  (mapanything 896 tensors: `ray_dirs_encoder.*`, `depth_encoder.*`,
  `cam_rot_encoder` / `cam_trans_encoder` / `depth_scale_encoder` /
  `cam_trans_scale_encoder`, `fusion_norm_layer.*`; pi3x 2289: `ray_embed.*`,
  `depth_encoder.*`, `depth_emb`, `pose_inject_blk.*`; metadata
  `*.multimodal=1`). `RuntimeOptions::geom_priors` bits select the graph
  branches (`kGeomPriorRays=1`, `kGeomPriorDepth=2`, `kGeomPriorPoses=4`;
  0 = images-only graph, bit-identical to the previous path);
  `GeometricInputs` + `VGGTRuntime::run(images, geom*, out)`. CLI flags
  `--rays/--intrinsics/--depth/--depth-z/--poses/--pose-quats/--pose-trans/
  --is-metric-scale/--ignore-depth-scale/--ignore-pose-scale` (same keys as
  `key=value` tokens on `--bin-list` / `--serve`); C ABI v5
  `mapggml_prior_inputs` (incl. `moge` options pointer),
  `mapggml_run_frames_priors`, `mapggml_run_images_priors` + result extras
  (v1 calls stay images-only; v3 added the MoGe `fov_x_deg` field; v4 added
  `mapggml_result.normal` and `return_per_step` per-step fields / option
  setter; v5 adds `mapggml_moge_infer_options` and the MoGe resolution_level
  / num_tokens image-grid setters).
  MoGe-2/MoGe-3 additionally accept the official optional known horizontal
  FoV: `GeometricInputs::fov_x_deg` (degrees in (0,180)), CLI `--fov-x deg`
  or `fov_x=deg` on `--bin-list`/`--serve` lines, C ABI
  `mapggml_prior_inputs.fov_x_deg`; it fixes focal (`fx = 0.5/tan(fov/2)`,
  `fy = fx * aspect`) and solves only the z shift via `lm_shift_fixed()`;
  default 0 keeps the old focal-estimation path bit-identical. Two-sided
  official `bench_moge_official.py --oracle` (GT intrinsics -> fov_x on both
  sides): worst |delta| 0.00249 (moge2 f16) / 0.00197 (moge3 q8_0) on ETH3D
  subset 10.
  **MoGe official infer() surface (2026-12-22 closure)**: all official infer
  flags are native — `GeometricInputs::moge` / `MoGeInferOptions`
  (force_projection default true; apply_mask default true = +inf outside mask
  for points/depth and normal zeroed outside; refine_steps per-call runtime
  override; use_fp16 graph precision mode -1 auto / 0 F32 / 1 F16
  autocast-like; return_per_step per-call), CLI `--force-projection 0|1`,
  `--apply-mask 0|1`, `--use-fp16 0|1`, `--refine-steps N`,
  `--resolution-level`, `--num-tokens` (+ serve tokens); C ABI
  `mapggml_moge_infer_options`. Monocular batch S>=1 is supported (per-batch
  refiner voxelization; CUDA conv_transpose k==s 4-GEMM gated to N==1 in
  patch 0002); MoGe `--images` / `mapggml_run_images*` implement the official
  raw-image protocol (round() encoder grid + in-graph bilinear antialias=True
  resize + output at original size). Sparse3DUNet builder is metadata-driven
  (levels >=2, arbitrary downsample factors/channels/block counts; shipped
  5-level 2x keeps the device index path). Evaluators use `--apply-mask 0` /
  `apply_mask=0` for the finite infer_for_evaluation contract.
  Default fleet arm feeds mapanything/pi3x ALL available official ETH3D GT
  priors natively in C++ (oracle prior, explicitly labelled); the other five
  models have no prior path and remain images-only; images-only arms for the
  two capable models are kept as the ablation (`--prior auto|none|all|list`
  in the bench scripts). Prior-mode latency is reported separately.

## 2. New-model onboarding (ten steps, each with acceptance)

| Step | Artifact | Acceptance |
|---|---|---|
| 1. Source repo as submodule | `third_party/<model>-src/` | registered in `.gitmodules` + `check_submodules` probes for key source files (an empty leftover directory does not count); never hand-edit submodule content |
| 2. Checkpoint | `models/pytorch/<model>/` | HF/official download, record the source |
| 3. Converter | `scripts/convert_<model>_to_gguf.py` | dry-run enumerates every key; verify the type distribution with gguf.GGUFReader (see §3) |
| 4. Builder | a new Impl in `src/vggt_graph.cpp` | the whole graph runs (518x518 S=2 smoke) |
| 5. Spy reference | `scripts/spy_torch_<model>.py` | hook the official intermediates (leaf modules + counters, see pitfall #8) |
| 6. Gate | `scripts/e2e_gate_matrix.sh <arch>` | the model's quant set (f16/q8_0 + at most ONE measured K tier: q6_K for omega/pi3x/dust3r, q5_K for pi3/mapanything, none for pi4/vggt-1b; no model ships an f32 GGUF) x CPU/CUDA/Vulkan all PASS; thresholds calibrated to that model's noise floor and written into the cmp_gate_matrix.py comments; on the CPU backend the encoder's quantized weights are staged as F32 via `cpu_dequant_prefixes()` in the builder (pitfall #45 — add the prefix for a new arch and A/B it) |
| 7. Official bench | `scripts/bench_official_eth3d.py --arch <arch>` (130-set 2-view parity) + `scripts/bench_multiview_fleet.py --arch <arch>` (TDX-style ETH3D multi-view, views 2/4/8/16, 50 sets — the fleet accuracy headline for N-view models) | two-sided metric-level parity (130 sets, or 10 first) and the multi-view JSON for the fleet chart (`benchmarks/results/fleet/multiview/<arch>_{f16,K}.json`); `scripts/bench_multiview_torch.py --arch <arch>` is the official PyTorch counterpart for a multi-view parity check |
| 8. Paper protocol (if any) | `scripts/eval_pi3_paper_eth3d.py --arch` | two-sided delta < 1e-2; pin the paper numbers when possible |
| 9. Launcher | the `model_info` registry in `run_mapggml.sh` + CKPTS in `scripts/download_pytorch_ckpts.py` | `./run_mapggml.sh demo --models <alias> --dry-run` prints the whole chain; infer/gate/bench pass for the new alias |
| 10. Report | `charts/<model>/` + `results/<model>/` | 3 recon figures + 4 statistical charts + an illustrated report (reuse `compare_reconstruction_pi3x.py --arch` / `compare_reconstruction_vggt.py` / `plot_charts_model.py --arch`) |

Shared tooling (do not reinvent):
`bench_latency.py` (CLI steady-state latency),
`bench_official_eth3d.py --arch <arch>` (130-set 2-view official protocol,
C++<->torch parity evidence),
`bench_multiview_fleet.py --arch <arch>` (TDX-style ETH3D multi-view: views
2/4/8/16, 50 sets = 1 per (scene,count) pair, equal weight per view count,
same official sampler/metric code; the fleet accuracy ranking),
`bench_multiview_torch.py --arch <arch>` (official PyTorch counterpart of the
multi-view protocol — used for the MapAnything root-cause check; both
multi-view scripts force `allow_tf32 = False` inside the metric code because
importing `bench_official_eth3d` imports MapAnything whose `model.py` turns
TF32 on globally — TF32's 10-bit mantissa in `se3_to_relative_pose_error`'s
bmm moved a 2-view rot_err up to 1.3 deg and flipped one 20-point AUC bin;
see `benchmarks/results/fleet/README.md`),
`bench_moge_official.py --arch {moge2,moge3}` (official MoGe harness;
`--oracle` feeds GT intrinsics -> `infer(fov_x=...)` on both sides — the
two-sided check for the optional known-FoV input),
`test_multimodal_parity.py --arch {mapanything,pi3x}` (two-sided prior
parity gate: official PyTorch wrapper vs C++ CLI on identical ETH3D
frames/prior files; thresholds f16 x1 / q8_0 x3 / q6_K x3 / q5_K x6; 18/18
PASS 2026-12-21, log `benchmarks/results/fleet/multimodal_parity_2026-12-21.txt`),
`diag_mapanything_multiview.py` (MapAnything root-cause controls: ray input
config equivalence, GT rays, order/context/pairwise controls, 33 paired
nested-prefix walks -> `benchmarks/results/fleet/mapanything_rootcause.json`),
`bench_torch_pi3x.py --arch {pi3,pi3x,vggt1b,mapanything,dust3r}` (official
torch baseline, incl. --tf32/--device cpu),
`cmp_gate_matrix.py <arch> <prefix> <quant> [ref] [S H W]` (gate
comparison, branching per arch; ref overrides the session cache path),
`eval_cpp_cli.py` (WAI data/metric helper), `make_predictions_npz.py`
(detects the vggt/pi3/dust3r family contract automatically),
`run_mapggml.sh` (one-click launcher; the model registry is the single
source of truth).

## 3. Converter iron rules (already trodden flat by the existing converters)

- Runtime **drift guard** for the `QTYPES` table: query
  `ggml_type_size/ggml_blck_size` from the loaded libggml via ctypes and
  assert (q8_0's tsize was once written as 20 -> undersized buffers ->
  SIGSEGV inside quantize_row_q8_0_ref).
- `_LINEAR_PAT` must list the `.attn.q/.k/.v.weight` tensors **after the
  qkv split** (missing them -> the attention Linears silently stay F32;
  symptom: the f16 and f32 gguf outputs have identical md5).
- `coerce()` must live inside main() (module level cannot see args); f16
  needs an explicit `t.half()` branch; **everything non-Linear stays F32**
  (token/pos_embed/norm weights in F16 break concat types or precision).
- Quantization skip condition: `t.shape[1] % blck_size != 0` (heads with an
  odd row width stay float).
- Fused-qkv splitting and multimodal-weight dropping are listed explicitly
  in the key map. Geometric-encoder weights are **retained** for the
  prior-capable models mapanything (`ray_dirs_encoder` / `depth_encoder` /
  4 global encoders / `fusion_norm_layer`) and pi3x (`ray_embed` /
  `depth_encoder` / `depth_emb` / `pose_inject_blk`); dropping applies only
  to genuinely unused branches (training/track/aux heads with no C++
  consumer).

## 4. High-frequency builder pitfalls (ordered by how often they bit)

> **Patch-number convention (2026-12-15):** the four ACTIVE ggml patches are
> the per-backend buckets `0001-ggml-generic.patch`, `0002-ggml-cuda.patch`,
> `0003-ggml-vulkan.patch`, `0004-ggml-cpu.patch` (iron rule #1). Unless a
> pitfall explicitly names one of those four files, every `patch NNNN` /
> `patches NNNN` cited in §4 and §8 below is a PRE-2026-12-15 number — either
> the old stacked 0001..0018 ids or the older per-lever ids — and resolves to
> a backend bucket through the mapping table in
> `third_party/ggml-patches/README.md` (e.g. old "patch 0004" replicate pad =
> new `0001` generic + `0002` cuda; old "patch 0012" CPU perf logger = new
> `0004` cpu).

1. **`ggml_view_4d` has no nb0** (the innermost axis is implicitly
   contiguous; signature nb1/nb2/nb3/offset, offset last). Bitten four
   times (dpt_vggt, pi3 linear_pts3d, pi3x rep_pad2, the metric kn/kr read).
2. **`ggml_set_input()` only marks, it does not upload data** — every input
   tensor must be `ggml_backend_tensor_set()` in the static upload block
   (pi3x missed the decoder rope tables -> the whole decoder had no
   positions -> rot stuck at 24.85°).
3. **torch GroupNorm defaults to affine=True** — after a GN you must
   mul/add the per-channel weight/bias; broadcasting only works with
   `ne[0]==1`: reshape (C,) into `{1,1,C,1}`; hidden-dim GN is 2C.
4. **Per-head rope tables must be filled looping over the head axis**
   ([row*nh+h]*dh layout; writing only head0 leaves 7/8 of the heads
   position-less). Identity probe: the token at position (0,0) must have
   rope(k)==k — check the identity rows first.
5. **Diff every hand-written static table against the tensor shape formula
   one-to-one** (uv_table once had the channel fastest while the tensor
   expected x fastest, scrambling coordinates with channels).
6. **Row-major c2w translation sits at flat 3/7/11** (last column), not
   12/13/14.
7. **Incremental cmake may reuse stale objects**: verify with
   `strings bin/vggt-cli | grep <new-string>`; `grep -c && cmd` short-circuits
   and skips cmd.
8. **gallocr does not allocate non-main-chain nodes**: a dumped node must be
   set_output AND on the main chain expanded by build_forward_expand; an
   isolated view/cont chain never gets allocated -> all-zero mirages. On
   the torch side, hooks on shared modules (e.g. one RoPE2D serving every
   block) need an incrementing counter, otherwise last-write-wins.
9. **Multiple build directories go stale**: after adding a
   builder/registration, build-cpu/cuda/vulkan/dump must **all** be rebuilt
   (debugging only in build-dump = the other backends throw "unknown
   architecture" at runtime).
10. **Layout reinterpretation**: numpy's C-order last axis is fastest <=>
    ggml's ne[0] is fastest; reinterpreting a dump requires reversing the
    axis order (np.fromfile().reshape((d,c,b,a)) corresponds to ne{a,b,c,d}).
11. **`ggml_permute` axis_i is the DESTINATION of source axis i**
    (`ne[axis_i] = a->ne[i]`, ggml.c) — the inverse of numpy transpose.
    Writing numpy-style axes silently scrambles the cont'd buffer (pi4
    convex-upsample mask: cos 0.62 against the official softmax while the
    input weights were cos 0.9999). Derive every permutation from the
    target flat-index formula, then verify with a value-level probe.
12. **`ggml_reshape_*` reinterprets the flat buffer; it never reorders**.
    Before any reshape, the source's fastest axis must already match the
    target's ne[0] semantics — otherwise permute+cont first. Bitten twice
    in one function (pi4 convex-upsample: mask row views need {Ntot,36}
    n-fastest; the phase acc {2,Ntot} c-fastest fed to reshape_4d
    {Npix,2,1,S} folded the channel into the pixel index). A "self-
    consistent" match between two dumps read with the SAME wrong layout
    proves nothing — always anchor against the official formula replay.
13. **C++ `%` truncates toward zero; Python `%` floors**. Porting
    `-H % win` pad math verbatim gives a NEGATIVE pad in C++
    (-64 % 14 = -8 -> pH 56 instead of 70): the pi4 Hiera window grid
    silently shrank 25->16 windows at every win-14/7 block (blk4-15
    cos 0.65) while the divisible stages looked perfect. Write
    `(win - H % win) % win`. The dump SIZE was the decisive evidence
    (3136 rows vs the expected 4900) — check shapes before values.
14. **Read the official control flow, not the module names**. Two pi4
    MotionMask bugs came from assuming structure: (a) the FPN "top-down
    merge" only fires at index 2 (index 3 has previous=None) — merging
    at index 1 too polluted middle (cos 0.156) while fine stayed
    perfect; (b) the upscaling skip adds come BEFORE the norm/activation
    (`up[1](up[0](x) + s1)`), not after — LN(up0)+s1 vs LN(up0+s1) gave
    cos 0.9914 with every weight correct. When a stage diverges but its
    inputs and weights replay bit-exact, diff the OPERATOR ORDER against
    the official forward line by line.
15. **A replay that disagrees with the spy ref is not automatically a
    cpp bug**. Feed the spy's OWN captured input through the official
    module: if that also disagrees with the spy's captured output, the
    reference side is inconsistent (wrong hook point / stale dump /
    different input than assumed) — pi4 up1 "divergence" was exactly
    this, and the replay-vs-replay probe exposed the skip-add order.
16. **gallocr reuses INPUT-flagged leaf buffers after their last in-graph
    consumer** (ggml-alloc.c: the INPUT flag only orders allocation, it
    does not pin bytes). One compute per upload is safe; a microbench
    that computes the SAME graph N times with ONE upload reads round-1
    outputs as round-2 indices (pi4 submconv bench: get_rows illegal
    access, idx head overwritten by f32 activation bits, tail intact —
    the head/tail readback probe is the decisive discriminator). Fix:
    leaf inputs in a dedicated external buffer
    (ggml_backend_buft_alloc_buffer + ggml_backend_tensor_alloc; gallocr
    skips tensors that already have data). Production never hits this
    when indices are re-uploaded every iteration and weights live in the
    model buffer.
17. **Generating a ggml patch: `git diff` with NO pathspec sweeps in the
    dirty diffs of the whole applied stack** (the worktree carries
    0001..0004 on top of HEAD = 47 touched files). For the per-backend
    layout the canonical way is `scripts/merge_patches_by_backend.sh
    <out_dir>` (temp index = HEAD + `git apply --cached` of the stack,
    asserted equal to the live worktree, then `git diff --cached` per
    bucket). For a standalone delta patch always
    `git add -N <new files> && git diff -- <only-this-patch's-files>`;
    verify the `diff --git` header list before writing the patch file,
    then `bash scripts/verify_ggml_patch_stack.sh` (RESULT: PASS). An
    unscoped `git diff` sweeps the whole four-patch stack into the new
    file.
18. **Gather kernels have two non-bandwidth bottlenecks** (pi4 patch 0004,
    refiner 253→167 ms): (a) a lossless dtype round trip — ggml_get_rows
    hardwires F32 dst, so f16 activations gathered for an f16 mul_mat go
    f16→f32→f16 (bit-exact but 6.9 ms/pass of convert_unary); the CUDA
    kernels already support f16 dst, only the API blocks it
    (ggml_get_rows_typed is the additive fix). (b) block-dispatch bound —
    one-block-per-row gathers at ~1M blocks hit the GigaThread ~0.6
    ns/block launch rate, NOT bandwidth; f16/vectorizing made it SLOWER
    until an i10 grid-stride loop with grid.x capped at 8192 (numerically
    identity when ne10<=cap). Profile with nsys before optimizing: high
    convert_unary share = round trip; ~1M micro-kernels = dispatch bound.
19. **sed on near-duplicate lines silently hits the wrong branch**: an
    A/B restore sed matched the ternary's FALSE arm (same trailing
    comment as the true arm), inverting CUDA/CPU dispatch — it compiled
    fine and only surfaced at runtime. For temporary code swaps use
    whole-file cp backup/restore or exact-context SearchReplace + Read
    back-verification + a two-backend smoke gate; never sed across
    parallel branches differing only in a comment/constant.
20. **`git checkout -- <file>` restores the INDEX, not your pre-work
    state**: the staged vggt_graph.cpp was the pre-fused old version, so
    every checkout-based A/B "v8 baseline" was actually the OLD binary
    (refiner 392 ms) — the whole "baseline drifts with iteration history"
    alarm was a control-identity error. Verify a control binary BEFORE
    measuring: `strings bin | grep <new-kernel-name>` (method symbols may
    predate the change; pick a genuinely NEW symbol like
    ggml_cuda_submconv_fun) + `git show :0:./file | grep -c <symbol>`.
    After a verified closure, `git add` the correct version so the trap
    cannot recur.
21. **Sentinel pre-fill: fill the TAIL, and never trust monotonicity**:
    assign(capacity, sentinel) over the full host index buffers added
    ~8 ms/iter of memset and ate the upload gain; fill only
    [n_alive, capacity) (the OMP loop overwrites the real prefix). An
    incremental watermark assuming n_alive shrinks monotonically within
    a frame SEGFAULTED — measured counterexample: 106170→113423 between
    iterations. Probe the actual trajectory before writing any
    incremental logic that relies on a runtime trend.
22. **Gen-stamped direct-address tables: decouple allocation from the
    addressed domain, and initialize EVERY level's bounds**: shrinking
    the pi4 da_table z domain to the actual bin span is bit-exact and
    cuts the touched set from 512 MB to L3-scale — but re-assigning the
    table on every span change zeroed hundreds of MB per iteration
    (idx_lvl0 1.7→61.8 ms): allocate once at the hard cap, address the
    Hl*Wl*zdom[l] prefix with the runtime domain. And zdom[0] left
    uninitialized (=0) made find_slot(0, …) always reject, silently
    sentinel-ing every level-0 pool member (only depth/points md5
    changed — the 7/7 md5 check caught it, not the gate metrics).
23. **Order-preserving parallelization can be a net loss — measure
    before shipping**: a bit-identical parallel first-touch (atomicMin
    earliest-parent + sort by first-touch order + gen dedup + counting
    pass) ran 53 vs 20 ms — the auxiliary-array reset, CAS traffic and
    touched-sort cost more than the serial loop. After the table fits
    in L3 the serial dependent probe chain is already fast; the real
    win was the domain shrink itself (pi4 §5.7).
24. **ggml's type rules for an F16-activation island** (pi4 --f16-act,
    all crashed or silently wrong before being codified): (a)
    ggml_mul_mat ALWAYS returns F32, even f16xf16 — cast the OUTPUT
    back to f16 (output-sized casts are cheap; the historical
    input-sized per-call cast experiment was SLOWER, 176→189 ms).
    Patch 0022 (CUDA only) is the exception: `ggml_cuda_mul_mat_cublas_impl`
    now writes the dst DIRECTLY when `dst->type == compute_type` — the
    builder's `mul_mat_f16()` retypes the result to F16 BEFORE gallocr sizes
    it (gallocr takes the size from the type at allocation time); a non-F32
    dst with a DIFFERENT compute type aborts, Vulkan/CPU still return F32
    and keep the cast (pi4 lev22b: −8 ms of convert + re-cast kernels);
    (b) ggml_add does NOT type-check — dst dup(a), an f32+f16 mix
    asserts in binbcast.cu (nb10 % sizeof(src1_t)); audit every
    ADD/SUB/MUL/DIV for src-type mixes before computing; (c)
    flash_attn_ext requires F32 Q (fattn-common.cuh assert) while K/V
    run f16 natively; (d) CUDA scale.cu is F32-only — to scale an f16
    tensor, fold the factor into a weight/bias instead (exact for
    powers of two) or scale in F32 before the cast.
25. **F16 activations overflow on DINOv2-style outlier channels — scale
    only the residual highway**: pi4's encoder stream measured
    per-channel max p50 1.3 / p99 4030 / max 129739 (2x the f16 max
    65504) → raw f16 goes inf at block 0, all-NaN by block 1. Fix: run
    the highway at x/s (s=4 power-of-two, exact); every branch starts
    with LayerNorm which is EXACTLY scale-invariant, so all branch math
    (ln weights/biases, rope, flash scale, gelu, residual_scales) stays
    in the true domain; fold 1/s into the branch-final linear's f16
    weight AND bias (w16s). Intermediate LN taps leave the scaled
    domain naturally — no exit rescale. Probe the per-channel max
    distribution on the f32 path FIRST (a CPU probe suffices); a
    global-scale design that also rescales biases/flash/gelu is
    needlessly complex and error-prone.
26. **Gate torch-ref caches live in /tmp and get wiped by tmp cleanup**:
    a full-fleet gate then "fails" with FileNotFoundError, not metric
    regressions — classify FAILs before reacting (39/40 were missing
    refs). scripts/regen_gate_refs.sh regenerates all five family refs
    on the CPU system torch (spy scripts auto-fall back to CPU; frames
    must match e2e_gate_matrix.sh: 518 for N-view families, 512 for
    dust3r/omega). pi4's spy is the exception: its FlexGEMM refiner
    ref requires CUDA torch (MAPGGML_PYTHON). mapanything's uniception
    encoder pulls dinov2 via torch.hub — cache the REPO at
    ~/.cache/torch/hub/facebookresearch_dinov2_main (shallow github
    clone; the GnuTLS TLS error is transient, retry) and let the spy's
    offline guard force pretrained=False (the HF checkpoint carries
    every encoder weight; the multi-GB hub download is redundant).
27. **Patch generation: `git diff` baselines on the INDEX, and a delta
    patch's new hunks must stay out of the buckets' context windows**:
    the ggml submodule index can already be staged to
    HEAD+previous-patches, so a plain `git diff` sweeps them into the
    "new" patch (old 0007 once carried old 0006's whole diff). Generate
    against a TEMP index:
    `GIT_INDEX_FILE=/tmp/pX.index git read-tree HEAD && git apply
    --cached <prior patches> && git add -N <new files> && git diff --
    <only-this-patch's-files>` — exactly what
    `scripts/merge_patches_by_backend.sh` runs before its per-bucket
    `git diff --cached` (and it unsets `GIT_INDEX_FILE` afterwards). An
    optional appended `0005-...` delta must keep its insertion points
    outside the four buckets' 3-line lead/tail context — a hunk touching
    a site another patch uses as context breaks that patch's reverse
    (the old 0006/0008 rms_norm series and the supports_op line were
    such traps); folding into the bucket has no such constraint, because
    a bucket is a single HEAD->final diff. Always finish with
    `bash scripts/verify_ggml_patch_stack.sh` (RESULT: PASS).
28. **A probe flag in a COMMENT never reaches the binary — verify
    control identity behaviorally**: `strings bin | grep P8-PROBE`
    returned 0 for BOTH ctrl and new (the disable flag was commented
    code). When the change adds no new symbol (nm -D unusable), run the
    ctrl binary once and discriminate on OUTPUT: ctrl depth md5 must
    differ from new at exactly the expected rounding scale (mean_rel
    ~1e-2 for an f16 island), and new must reproduce its pre-probe md5.
    An env-var A/B toggle (MAPGGML_SYNC_UPLOAD) avoids the whole
    control-binary problem when the change is branch-local.
29. **Exactly-half-zero output = tile arithmetic vs instruction shape,
    not a race** (pi4 lev7 tc submconv): rel mean EXACTLY 0.5 on every
    Co>=64 shape survived six falsified hypotheses (buf-parity race,
    register spill, guard hoisting, 3D-acc miscompile, atomicAdd,
    B-load form; full SASS audit clean) because the real bug was
    `(Co+63)/64` tiles with a 64-stride while mma m16n8k16 x 4 ntt
    covers only 32 cols — the upper half was never written. The Co=32
    shape "worked" and masked it, and the HALF-WORK faked deep perf
    wins (1.65x/1.25x evaporated after the fix: real 0.87x/0.43x).
    Check the coverage arithmetic against the instruction's N BEFORE
    suspecting races/compiler; and print EVERY variant's rel in a
    multi-variant bench (the broken ones' rel was computed but never
    shown). Related: a summation-order change (mma vs scalar FMA) is
    run-to-run deterministic yet flips chaotic tracks at depth
    discontinuities (105/515k tracks_3d > gate in the f16act tier,
    max 1.77->3.74) — precision tiers whose gate floor was calibrated
    to one summation order keep that order (`!f16a()` guard); the
    default tier's wider floor absorbs the same perturbation.
30. **F16-island reuse and A/B harness traps** (pi4 lev8 dec16):
    (a) reusing a scaled-highway helper (w16s 1/s folding in proj/fc2)
    at s=1 silently attenuates every residual branch 4x — depth med_rel
    0.29 vs the ~1e-2 f16 floor exposed it before any gate; the scale
    domain must be a PARAMETER (highway flag) flipped at every folded
    weight/bias, not just the entry/exit casts. Probe the residual
    per-channel max first: the pi4 decoder stream is tame (global max
    5.74 vs the encoder's 129739) -> s=1, no folding at all. (b) An
    f16-activation perturbation lands on the TIGHTEST-floor tier first:
    default-on dec16 failed ONLY CUDA-f32 tracks_3d (3.49 > 2.6) — the
    fp32-faithful weight tier keeps the F32 path (dtype != "f32" guard),
    f16/q8_0 floors absorb it. (c) `MAPGGML_NO_X=""` still disables —
    getenv != nullptr treats empty-but-set as on; the A/B "on" arm must
    UNSET the variable. (d) `pkill -f bench_latency.py` kills only the
    python child; the parent bash loop survives and launches the next
    iteration, silently overlapping the re-run (on-arm p50 faked to
    ~500 ms) — kill the process group or drain the loop, verify with ps.
31. **Island scope, type-aware dump reads, control identity** (pi4 lev9
    ph16): (a) conv helpers SHARED with other graphs (tracking t0/t1
    reuse conv1x1_p/conv_residual/conv3x3_rep on F32 streams) leak F16
    outputs into F32 downstream (ggml_add type-mix assert) — scope the
    island with a build-time member flag set ONLY while the target
    graph is constructed; grep every helper call site before enabling.
    (b) dump-build read loops must be type-aware (F16 tap: ne*2 bytes +
    ggml_fp16_to_fp32); blind ne*4 reads trip the backend nbytes assert
    — and the pattern existed at TWO sites, fixing one still crashed.
    (c) md5 control identity must MATCH warmup/repeats: the refiner
    capacity history depends on the repeat configuration (warmup1/
    repeats3 depth DIFFed the warmup2/repeats7 archive while pose/conf
    stayed SAME). (d) post-CUDA-graph nsys attribution: host gaps <2 ms
    break gap segmentation — group kernels by graphNodeId>>32 (graph
    ID) and identify each graph by its kernel signature.
32. **Single-block reduction occupancy, stacked-patch verification,
    control-archive knob state** (pi4 lev10 GN-mb + im2col-f16-src):
    (a) a one-block-per-group reduction (group_norm_t) is an OCCUPANCY
    catastrophe at groups=1: pi4 phead {512,512,32} f16 = 1824 us vs a
    ~50 us bandwidth bound; groups=2 on the same shape = 930 us (exact
    halving = linear occupancy proof). Fix = deterministic multi-block
    partials (float2 single-pass E[x^2]-mean^2, f32 accum, thread0
    serial-sum -> normalize, NO atomics -> run-to-run deterministic;
    3 traversals replace 5, no intermediate half rounding so precision
    IMPROVES). Microbench the shape BEFORE integrating (29x here).
    (b) stacked patches (OLD ids, pre-2026-12-15: 0011 edits 0005's
    lines): per-patch `git apply --check --reverse` FAILS for 0005 and
    multi-file --check does NOT simulate sequential application; verify
    via a temp worktree from HEAD + full-stack --3way replay + byte cmp,
    and make the applier skip "reverse-fail AND forward-fail" as
    superseded (else --3way mis-reapplies); the 2026-12-15 per-backend
    buckets are file-disjoint, so this can no longer arise — the
    applier's superseded branch is legacy. (c) a control ARCHIVE's knob state must
    be confirmed before md5 identity: /tmp/p4_ph16_off7 was PH16-OFF
    (lev8), not lev9-default — the new binary needs ALL island knobs
    off (NO_PH16+NO_GNMB+NO_I2C16) to reproduce it 4/4 SAME.
33. **A backbone F16 island can be net-negative through a downstream
    data-dependent sparse refiner — measure END-TO-END, not per-stage**
    (pi4 lev11, reverted): decoupling the encoder F16 island from f16a()
    to default-on (dec16/ph16 pattern) saves stage1 ~5 ms (nsys: the F32
    encoder GEMM cutlass s1688gemm is the main graph's biggest kernel,
    6.58 ms/frame) and passes gate 30/30, BUT the f16 depth perturbation
    (med_rel ~1e-2, points cos 0.997 vs the usual 0.9996) spreads points
    into MORE unique voxels -> n_alive exceeds the persistent gb_caps ->
    graph B REBUILDS every iteration (refiner_build_b 0.54 -> 9.31 ms) +
    bigger submconv (+18..78 ms stage3). Same-load ALTERNATING A/B: net
    geometry +59.79 ms (0.80x), tracking +53.75 ms (0.93x); a quiet run
    still nets +9.5 ms. dec16/ph16 were positive because their
    perturbation is smaller AND they sit downstream of the encoder; the
    encoder's outlier-driven s=4 highway rounding propagates through the
    decoder into the voxel grid. This ALSO unifies the f16act
    net-negative beyond the scalar-refiner guard. REVERTED (enc16 =
    f16a() restored); encoder island stays OPT-IN (--f16-act). A single
    sequential ctrl->on run first misread the +67 ms as load noise —
    alternating arms are mandatory. See §5.17. **SUPERSEDED by lev12-D
    (§5.18, pitfall 34)**: the churn was a property of the then-current
    capacity policy; under the monotonic gb_caps it no longer reproduces
    and the island is net POSITIVE (geo −11.9 ms) — now default-on.
34. **A negative verdict whose mechanism lives in another subsystem
    EXPIRES when that subsystem changes — re-probe with telemetry
    before trusting it** (pi4 lev12-D): lev11 rejected the encoder F16
    island because graph B rebuilt every iteration (pitfall 33). A later
    capacity-policy change (monotonic gb_caps = max(old, alive*1.1+1))
    silently removed that mechanism; the rejection stayed quoted for a
    round, leaving −12 ms on the table. Telemetry-first: two GB_TRACE
    runs (kart + teaser, island on/off) showed ONE rebuild and <0.2%
    n_alive difference — the premise falsified BEFORE any optimization
    was written, and the "stabilization" lever (GB_HEADROOM) turned out
    to have nothing to fix. When reviving a reverted lever, re-measure
    its NEGATIVE mechanism first, not its positive gain.
35. **"Bandwidth-bound, not dispatch" must check per-workgroup LANE
    utilization, not just workgroup COUNT** (pi4 lev12-B, patch 0012):
    Vulkan get_rows.comp maps local_size_x=512 lanes to ne00 columns;
    pi4's refiner gathers have C=32..128, so lvl0 ran 32/512 lanes
    (94% idle, 2 B/lane) while the §5.11 profiling had only verified the
    65535-workgroup cap + grid-stride and concluded "bandwidth-bound".
    Discriminator microbench: a WIDE-row control (C=512, same bytes)
    ran 2.08x faster -> lane waste, not bandwidth. Fix = flat 16B-chunk
    uvec4 mapping (get_rows_vec.comp, aliased buffer views), gated to
    same-type F16/F32 + contiguous + 16B-aligned rows + 2D idx so every
    other gather stays scalar bit-identical: f16 lvl0 2.26x, production
    GET_ROWS 116.2→77.6 ms, A/B geo −35.2 ms / trk −41.6 ms. (GLSL
    `flat` is a reserved interpolation qualifier — name loop vars fid.)
36. **An N-small-uploads "per-call overhead" hypothesis must pass a
    same-bytes 1-call microbench before any batching/pinning work**
    (pi4 lev13 vk-4): 47 tensor_set calls costing 43.96 ms for ~53 MB
    looked like per-call staging+fence overhead (each
    ggml_vk_buffer_write_2d does temporary-context + memcpy + submit +
    waitForFences). A 5-arm microbench (47/1-set x pageable/pinned +
    prefix-only, production-shaped tensors, dedicated device buffer)
    showed ALL arms ~4.9 ms @ 10.8 GB/s — fence round trips cost
    MICROseconds; upload is bandwidth-bound at the PCIe ceiling and the
    43.96 ms was simply 6 uploads. Two planned levers (merge calls,
    pinning) died in one 20-minute bench. The real lever was BYTES:
    b_idx[0] (28.3 MB, 53% of traffic) is a pure integer function of the
    1 MB level-0 z-bin array (dense grid, NO hashmap) — a device probe
    kernel (patch 0014, ggml_vk_refiner_conv0, sync compute submit +
    ggml_vk_sync_buffers barrier, exported-API style like CUDA 0009)
    replaced 28 MB with 1 MB + kernel: 7/7 bit-exact, upload 43.96→27.24
    ms, A/B geo −23.0 ms. Audit which uploaded tensors are DERIVABLE on
    device before optimizing the transfer itself.
37. **Shell A/B comparison harness traps: basename carries the source
    prefix; #ifdef context decides whether new code compiles at all**
    (pi4 lev13 vk-4): (a) `for f in on.*.bin; do cmp $f off.$(basename
    $f)` builds `off.on.<name>` paths — 7/7 false DIFFs on byte-identical
    files; strip with `${f#prefix}` and confirm any surprising DIFF with
    a value-level probe (np.abs max / uint32 ndiff) before reacting.
    (b) A Vulkan-only knob inserted next to a similar CUDA knob landed
    INSIDE the `#ifdef MAP_USE_CUDA` block — the Vulkan build never
    compiled it ("not declared"); check the enclosing conditional, not
    just the anchor line, when inserting backend-gated members.
38. **Driver FMA contraction is CONTEXT-SENSITIVE — cross-shader
    bit-exact needs `precise` on BOTH sides, and benign-data microbenches
    false-negative** (pi4 lev14-vk5, patch 0015): the NV driver contracted
    `s2 += v*v` into FMA in the new subgroup shader but NOT in legacy
    norm.comp's shared-vec2 loop (1 ulp at C=64), and contracted
    `var = s2/N - mean*mean` in legacy but not in the precise subgroup
    version (inv_std 8 ulp on large-mean rows). Fix: GLSL `precise` on
    every accumulator/mean/var/inv_std in BOTH shaders (double pin) —
    never assume the driver treats the same expression identically in
    different shader/loop contexts. The benign [-1,1] uniform microbench
    data (var~0.33, no cancellation) hid the var-form difference through
    every shape probe; only adversarial data (mean=1000/std=0.006,
    mean=1e4) reproduced it. Bit-exact acceptance MUST include
    large-mean/small-variance rows. Shared-component semantic changes
    (norm.comp serves every model) require the FULL fleet gate re-run;
    classify borderline FAILs with a ctrl-switch + temporary-revert A/B
    (whole-file cp backup, md5 restore verification) + cross-backend
    probes before recalibrating thresholds to the measured floors.
39. **A gate-script copy in /tmp silently gates NOTHING**: the matrix
    script's `cd "$(dirname "$0")/.."` resolves to / for a /tmp copy, so
    every `[[ -f models/gguf/... ]]` fails and the loop `continue`s —
    MATRIX 0/0 with no error. Pin an absolute cd when copying launcher
    scripts out of the repo; a 0/0 matrix is a harness failure, not a
    pass.
40. **The ascending `--check --reverse` stack check is order-fragile, and
    the applier's "superseded" skip is LOSSY for new files** (lev14 Gap1
    S1 patch-stack audit; OLD stacked ids, pre-2026-12-15 — the current
    per-backend buckets are file-disjoint so (a)/(b) cannot arise on them,
    but both remain the reason the applier's superseded skip is legacy and
    the REPLAY is the authority): (a) a later patch that edits lines an earlier
    patch ADDED (or a file it created) breaks the earlier patch's reverse
    context, so the ascending --check reports false failures for patches
    that are perfectly applied (old 0005/0006/0012; 0014 once 0016 touched
    its header) — a failed reverse-check on the live worktree is NOT
    evidence of a broken stack. (b) The flip side is real: old 0003 had
    been regenerated as a superset of 0010's .h/.cu hunks, so 0010 failed
    BOTH checks, the applier classified the WHOLE patch as superseded (the
    #32b rule) and skipped it — together with 0010's two NEW files
    (submconv_tc.cu/.cuh), which no other patch carries. A fresh worktree
    then never creates them while ggml-cuda.cu already includes the .cuh:
    every EXISTING build dir passes (incremental builds keep the files);
    only a fresh CUDA build breaks. Rules: the authoritative iron-rule-#1
    check is a REPLAY — `bash scripts/verify_ggml_patch_stack.sh` (archive
    HEAD -> ascending apply with the applier's logic, require N/N applied
    + byte-identical to the worktree -> descending reverse back to
    pristine); run it after EVERY patch-stack change. A patch may be
    regenerated as a superset of another only if that other is DELETED
    from the stack (only relevant if a separate `0005-...` patch is ever
    appended again; the four buckets come from one HEAD->final diff per
    bucket, so they cannot overlap). (c) Replay-harness trap:
    diff the replay against the worktree BEFORE any reverse-apply —
    diffing an already-reversed copy "shows" every file differing (a
    false alarm that cost a round).
41. **A tensor created in a graph context is gallocr-owned and its block
    IS reused after its last in-graph consumer** (pi4 lev20, zbuf): the
    refiner's five sentinel "zero rows" were graph-context tensors that
    no graph node consumes after the fill kernels, so the gallocr freed
    their blocks and the next small tensor landed on them — the "zero"
    row became garbage from a later compute. Symptom: the first compute
    after the build is clean, every later one is stale, so the output
    depends on the RUN INDEX (run 2 vs 1 mean|d| 0.20) and on the
    gallocr plan (an unrelated extra node moved the reuse: local_points
    med_rel 0.017 vs 0.010, gate max 8.2 > 6.8). Pinning them with
    set_output only dodged it by luck. Rule: a tensor that outlives one
    compute (sentinels, scratch, cross-graph state) lives in a
    DEDICATED external context buffer (`ggml_backend_alloc_ctx_tensors`
    with the graph's own ctx), where gallocr skips it (`data != NULL`);
    the acceptance probe is "same frame, run N times in ONE process,
    outputs bit-identical" — a one-shot gate can never see this.
42. **A cross-graph `ggml_view_*` DRAGS the base tensor's history into the
    second graph** (pi4 lev20, graph B reading graph A's a_cond_t —
    lev18a shipped it, all three backends): the visitor follows src[0]
    into the base and expands its producers, so graph B carried the whole
    feature_projector chain (24 nodes f32 / 37 f16) and re-ran it on
    every one of the 6 refiner iterations per frame, writing through
    STALE `->data` pointers into graph A's buffer (gallocr counts
    n_children per graph only; `is_allocated` = `data || buffer || own`).
    In graph A's own plan those blocks had been freed and reused by the
    outputs, so the re-run clobbered graph A's outputs: the 4 MB im2col
    CONT sat exactly over a_rays_ld (f32: local_points med_rel 0.997,
    conf 0.41; f16 missed it by plan luck; dg OFF never saw it because
    it reads the planes BEFORE graph B). Fix: an ALIAS LEAF —
    `ggml_new_tensor` with `data`/`buffer` pointing at the other
    graph's storage (the lazy build runs after the first graph is
    allocated, so the address is final). Detection: list the second
    graph's nodes and flag any whose `buffer` object equals a first-graph
    output's, or simply compare node counts against the nodes you built
    (391 vs the expected 363).
43. **A bench quantity is not the model output it is named after — read the
    metric helper before building a probe on it** (pi4 lev20, metric-scale
    offset hunt, three probe rewrites). `get_all_info_for_metric_computation`
    returns `metric_scale` = pr_metric_norm_factor, the avg-dis norm factor
    of the predicted METRIC points (msf * native avg-dis, mask-dependent),
    NOT the MetricHead output. Raw msf against that factor gave a bogus 35%
    "torch nondeterminism"; `x.reshape(-1).norm()` gave a global Frobenius
    norm sold as avg-dis; `ext / scale` divided the rotation; and a ratio
    table was computed twice from wrong column indices. Every one surfaced
    as a self-contradiction against an earlier measurement (iron rule #5).
    Rules: (a) before comparing, write down for BOTH sides the exact
    definition, scale domain and layout (pi4 cpp `.local_points/.points/
    .pose.bin` are ALL metric = native * scale.bin; scale the translation
    only); (b) a csv column map goes in the script docstring and is used
    through named indices; (c) check the summary against a number the
    probe itself already printed; (d) use a per-pixel quantity
    (median distance) before any mean over a heavy-tailed map. Payoff: raw
    msf cpp vs official torch fp32 = 1.00094 +- 0.00082, and the official
    bf16 autocast itself sits 0.84% below its own fp32 (25/26 sets) — an
    "unexplained cpp bias" was the reference's rounding.
44. **Re-homing model weights after the graphs are built — three allocator
    facts and a self-consistent verify mirage** (pi4 lev22a staged F16
    weights, `finalize_f16_weights`): to drop ~370 per-frame in-graph
    weight casts, the island weights are retyped to F16 and their bytes
    are produced ONCE by a device cast graph after all graphs are built.
    (a) Retype ONLY and keep the tensor's F32 `buffer`/`data` until the
    finalize step. Clearing them made `ggml_gallocr_alloc_graph` (which
    allocates any leaf with `data==NULL && view_src==NULL` into its OWN
    pool, `ggml_gallocr_init_tensor`) park every staged weight in a 101 MB
    gallocr pool; the finalize shadow then had buffer=pool and data=old
    wbuf address, the cast read misaligned bytes (Vulkan `--f16-act`
    pose_raw cos 0.90, EVERY output wrong) while CUDA — whose plan did not
    reuse that pool — stayed bit-exact. (b) An initialized view is never
    rebound: gallocr calls `ggml_backend_view_init` only for views with
    `buffer==NULL`, so once weights move every view node in every built
    graph (residual_scales, register_tokens, ...) still points at the
    freed wbuf → CUDA illegal memory access; skipping the rebind gave
    SIGBUS. Fix: `n->buffer=nullptr; ggml_backend_view_init(n)` over ALL
    nodes. (c) On Vulkan the model buffer is a ggml MULTI-buffer
    (`suballocation_block_size` = 1 GiB cap → `ggml_backend_alloc_ctx_tensors`
    splits >1 GiB and wraps), and `ggml_vk_tensor_subbuffer` dereferences
    `tensor->buffer->context` as a vk buffer context — a shadow/alias tensor
    holding the OUTER multi-buffer SIGSEGVs in `ggml_vk_cpy`; hold the
    weight's OWN sub-buffer (`s->buffer = t->buffer`). CUDA has no
    `get_max_size` override (single buffer), which is why CUDA-only testing
    passed both (a) and (c). (d) A read-back verify whose source and
    destination go through the SAME alias path is self-consistent by
    construction: the first verify reported bad_move=0 / bad_cast=0 on the
    broken build. Anchor against an INDEPENDENT path (a host conversion
    of the pre-move bytes, a wbuf snapshot re-read after the first
    inference) AND print the buffer set the shadows actually hold — the
    101 MB pool in that set was the decisive evidence. (e) Staged bytes
    must come from the DEVICE cast op the graph would have run, never from
    a host `ggml_fp32_to_fp16` (a software bit trick whose tie rounding may
    differ from the device conversion), or "bit-identical" quietly
    becomes "within rounding". Also: the cast graph's nodes must be
    checked for a non-null buffer before compute (the same gallocr rule as
    pitfall #8) — assert, don't infer from a later wrong output. Scope note:
    the staging is CUDA-only — Vulkan's default path has no island, so
    there the lever fires only under `--f16-act`, where it saved 1.3
    ms/frame against ~81 ms of load.
45. **ggml-cpu quantizes ACTIVATIONS under quantized weights — a CPU-only
    quant-tier gate FAIL is an activation-rounding floor, not a backend
    bug and not a threshold problem** (fleet gate 2026-11-27 -> 11-28):
    `ggml_compute_forward_mul_mat` rounds the activations to Q8_0 blocks
    (q8_0 weights) or to one fp16 scale per block of 256 (K-quants) before the
    integer matmul, while CUDA/Vulkan dequantize the weights and run f16/f32
    matmuls. Three CPU cells failed on the teaser frames (omega q8_0 depth
    0.01707 vs thr 0.015, pi3 q5_K lp 0.07286 vs 0.06, pi3x q6_K lp 0.08182
    vs 0.06) with CUDA/Vulkan passing the SAME tier — the backend asymmetry
    is the signature. The 10-17 conv routing and the frames were only the
    trigger. Fix at the root, never by re-calibrating the thresholds: the
    builder's `cpu_dequant_prefixes()` hook makes `stage_weights()` dequantize
    the ENCODER's quantized weights to F32 on the CPU backend only
    (`bb.` / `enc.` / `enc.blocks`), decoder/heads keep native int8; all
    57 cells pass unchanged-threshold. Three facts from that fix: (a) the
    prefix is data-measured, not derived — pi4 `enc.` (incl.
    `enc.projection`) moved lp 0.00645 -> 0.01306 and scale 0.01556 ->
    0.02242 while `enc.blocks` gave 0.00665 / 0.00501, so A/B every prefix
    candidate on a real cell before shipping; (b) the fix is NOT monotone
    — mapanything q8_0 CPU depth 0.00128 -> 0.00778 and vggt-1b 0.00545 ->
    0.01852 ROSE to the CUDA/Vulkan level of their tier (the decoder's native
    quant is the remaining floor; activation rounding had partly masked it),
    so read every cell after the fix, not only the failing ones, and report the
    tight margins (pi3 q5_K 0.05739 vs 0.06); (c) the staged encoder costs
    F32 RAM (302M params -> 1.12 GiB, mapanything 680M -> 2.53 GiB) on q8_0/
    K GGUFs only; `MAPGGML_CPU_NATIVE_QUANT=<non-empty>` restores the old
    path and must never be set for a gate run (e2e_gate_matrix.sh unsets it).
    Rule in one line: when ONE backend fails a tier the others pass, diff
    the backend's kernel path before touching thresholds.
46. **CUDA F32 staging is numerically INERT for every weight consumed through
    an F16-island helper — it is a perf lever, not an accuracy lever**
    (pi4 q8_0 prefix attribution, 2026-12-08): of pi4's 366 quantized tensors,
    **326** are bit-identical whether staged F32 or left in native int8,
    because `w16()`/`w16s()` yields `f16(dequant(q8_0))` either way — staged
    F32 the tensor is retyped at load (`finalize_f16_weights`), left quantized
    it is dequantized+cast by an in-graph node. Staging them only moves the
    cast out of the per-inference graph (245 island weights / 1 MB -> 371 /
    529 MB at load), which is why `none` was the SLOWEST variant (163.98 ms)
    while being bit-identical to `enc.blocks` (155.28 ms). Only `ref.network`
    (geometry), `gdec.` and `shead.` were numerically active, and the metric
    scale was fully determined by `{gdec., shead.}`. Two rules: (a) md5 the
    output before attributing ANY accuracy delta to a staging prefix — an
    inert prefix looks like "no effect" and an active one looks like "the
    fix"; (b) `--f32-accuracy` is the exact-F32 evaluation of the q8_0 model
    (every Q8_0-family weight dequantized per call in `lin()`, TF32 off), so
    it separates ARITHMETIC noise from WEIGHT-quantization error: on these
    frames it was the WORST variant (scale 0.00894 vs 0.00468) while the f32
    weight tier reaches 0.00041 — i.e. the floor was the q8_0 weights, and no
    staging choice can go below it. Also: an "inert" prefix is not free —
    it still costs VRAM, and its real payoff is speed.
47. **An F16-weight exclusion rule that matches a whole module prefix
    silently drops the LARGEST conv** (moge2 F16 im2col, 2026-12-08): the
    first pass excluded every tensor containing `.resamplers.`, which also
    caught the resamplers' `.1.weight` — an ordinary 3x3 conv and the biggest
    im2col in the graph (592x592) — leaving 17 F32 im2cols worth 10.4 ms, so
    the lever measured 52.4 -> 52.5 ms and looked dead. Narrowing the rule to
    `.resamplers.` + `.0.weight` (only the F32-only conv_transpose) took the
    staged set 41 -> 62 weights and the A/B to -9.9% / -8.4%. When a staging
    lever measures nothing, print the STAGED COUNT and re-profile before
    concluding "no gain" — the count (41 vs 62) located the bug faster than
    the timing did. Related: measure a staging A/B with a default-off
    same-binary env knob (`MAPGGML_NO_F16CONV`, `MAPGGML_CUDA_DEQUANT_PREFIXES`)
    and INTERLEAVE the rounds on an idle GPU; the earlier rebuild-based pair
    was taken while the fleet gate occupied the GPU and was only good to ~1%.
48. **A kernel's INSTANCE COUNT in an nsys table is a hypothesis, not an
    attribution — dump the graph and read the shapes** (moge2 concat_cont,
    2026-12-08): `concat_cont` showed 146 instances / 4.83 ms and was first
    blamed on the neck's uv concat, but the source has exactly ONE
    `ggml_concat` on the moge2 path. `vggt-cli --dot` settled it in one command
    — `grep -c 'concat(x, y)'` = 146 and the shape histogram was all pad
    intermediates (`[594,594,64]`, `[594,593,64]`, `[593,592,64]`, ... four per
    conv3x3), i.e. `pad_replicate_moge` built each REPLICATE ring out of four
    FULL-TENSOR concats + four edge conts (ggml's conv2d zero-pads). A ring at
    level 4 is 90 MB, so the chain moved ~720 MB where one kernel moves 180 MB.
    Two consequences worth keeping: (a) before adding an op for a hot helper,
    check whether ggml already has the vehicle with a spare parameter —
    `GGML_OP_PAD` already carried a mode in `op_params[8]` (0 zero, 1 circular),
    so replicate was one more branch in `pad_f32` plus a thin
    `ggml_pad_ext_replicate()` wrapper, no new op enum and no new .cu file
    (patch 0004); (b) a NEW mode on an existing op is only safe on the backends
    that implement it — CPU's pad is a zero/circular template pair and the
    Vulkan shader reads `op_params[8]` as a boolean, so the builder keeps the
    concat chain on both and only CUDA takes the fast path. A pure-gather
    replacement must still be PROVEN equivalent, not assumed: all four outputs
    hashed identically (`443999dc6929` / `02e4124f9eb2` / `9e7174dc51c3` /
    `f80f24887955`), which is why the gate cells did not move at all.
    144 -> 1 kernel, 4.83 ms -> 1.34 ms, q8_0 43.66 -> 40.16 ms (-8.0%).
49. **A widened F16 weight is not a free accuracy choice, and cuBLAS's F16
    GEMM accumulates in FP16** (moge2 f16 tier, 2026-12-08). `stage_weights()`
    widens every GGUF-F16 tensor to F32 so the f16 tier is bit-identical to the
    f32 tier — which silently swaps the F16 tensor-core path for **TF32**
    (`cutlass s1688gemm`, 17.88 ms = 31.7% of moge2's f16 kernel time) and
    rounds the activation to 10 mantissa bits instead of F16's 11. Keeping the
    weights F16 is therefore the *more* precise operand — but it FAILED the gate
    (lp 0.00488, fx 0.002731, scale 0.004778) because ggml pins
    `CUBLAS_COMPUTE_16F` in `batched_mul_mat_traits<GGML_TYPE_F16>`, i.e. F16 x
    F16 accumulates in **FP16**; upstream only escapes that through
    `prefer_f32_output`, which fires on Volta/RDNA4/CDNA and never on SM 8.9.
    Attribution by prefix proves it is the inner-product width, not the tensor
    type: `shead.` alone (a small MLP) got BETTER, `bb.` (24 blocks of
    1024/4096-wide linears) was the whole regression. With patch 0005's FP32
    accumulator the same F16 weights reach lp 0.00016 / scale 0.000099 — **8x
    better than the widened baseline AND faster** (f16 52.12 -> 46.21 ms,
    -11.3%; buffer 1.27 -> 0.67 GB). Three traps inside that fix:
    (a) **FP32 accumulation is NOT universally better — keep it opt-in.** pi4's
    F16 island writes its dst F16 through 0001's `direct_out` path, and the same
    patch moved its metric scale 0.00468 -> 0.01538 (3.3x worse); its gate floor
    is calibrated against the FP16 accumulator. `MAPGGML_F16_GEMM_ACC32` is set
    by `MoGe2Impl::configure_backend_env()` only.
    (b) **`setenv` from the builder cannot reach an `inline static` data
    member.** `static inline const T x = []{ getenv(...) }();` is dynamically
    initialised *before* `main()`, so the opt-in never turns on and the tier
    silently keeps the old numerics — which looks exactly like a FAIL. Use a
    function with a function-local `static`. Related: a dependent
    `traits::compute_type()` will not parse while another traits specialisation
    exposes `compute_type` as a VARIABLE, so all three get a uniform
    `get_compute_type()`.
    (c) **cuBLAS silently downgrades the accumulator when C is F32.** Writing
    the F32 dst directly out of an F16-operand / FP32-accumulate GEMM removes
    the F16 `dst_temp` + `to_fp32_cuda` round trip (1.74 ms over 197 instances)
    but selects `ampere_s1688gemm_fp16_..._tn` — a kernel WITHOUT the `f2f`
    marker, i.e. FP16 accumulation again (lp 0.00016 -> 0.00144);
    `CUBLAS_COMPUTE_32F_PEDANTIC` recovers only part. Read the `f2f` in the
    kernel NAME before believing a cuBLAS compute type.
50. **"At the bandwidth bound" is a claim about BYTES PER SECOND, not about a
    kernel's share of the profile — and a k==s conv_transpose is a GEMM in
    disguise** (moge2 f16 tier, 2026-12-08, patches 0006 + 0007). The
    `im2col<float,__half>` 34.7% share had been read as "already at the
    bandwidth bound, the store is F16". Dividing the dot-traced traffic
    (4330.5 MB over 53 instances) by the measured 15.84 ms gives **273 GB/s**
    on a ~1000 GB/s part — 27% of peak. Two things had to be measured before
    the fix, and both falsified the obvious reading:
    (a) **The store width was NOT the lever.** With `T=half` a warp stores 64 B
    = 2 L2 sectors, so vectorising the store (V dst elements per thread — the
    dst offset is affine in the index, so the V stores are contiguous) looked
    like the fix. It reached only 388 GB/s, and `V=2/TP=2` was **slower** than
    `V=1/TP=4` on every 3x3 shape (880 vs 741 us on the largest). The real
    problem is that one block owns ONE `(iow, ioh)` and gathers 576 elements
    spread over 64 channel planes 1.41 MB apart, so the 9x window reuse never
    reaches L1. Giving a block 4 adjacent `iow` (s0==1 makes their taps
    consecutive in the same cache line) is worth 2.4-2.9x on its own and is
    **bit-exact** (md5 identical with and without `MAPGGML_NO_IM2COL_TP4`).
    Always microbench V and TP independently — the intuition picked the wrong
    one.
    (b) **The k==s conv_transpose is 4 cuBLAS GEMMs, not a kernel.** With
    k==s every output element is fed by exactly one input pixel, so the kernel
    degenerates into a per-output-pixel `c_in` dot product with both operands
    strided by a whole plane: 3.4 TFLOPS, 1/24 of cuBLAS. But
    `oh = 2*ih+kh, ow = 2*iw+kw`, phase `p = kh*2+kw` makes
    `O_p[co, pix] = sum_ci Wp[p][co, ci] * X[ci, pix]` a plain GEMM, and `X` is
    ALREADY `[Cin, NP]` row-major in ggml order; only `W` needs a one-off
    repack (its ne layout interleaves the phase into the fastest axis). 6.9x /
    6.8x / 5.8x on the three moge2 shapes. The rewrite lives INSIDE the op
    (pool buffers, no new ggml op) precisely because a 6-D interleave cannot be
    expressed with ggml's 4-D views.
    (c) **This one is NOT bit-exact and that is a gate decision, not a
    detail.** The GEMM rounds `X` to F16 (the ks kernel kept it F32), so moge2
    f16 CUDA fx moves 0.00027 -> 0.00079 against a 0.001 floor: headroom from
    74% to 21%. Still 6/6 and 63/63 PASS. Do not "improve" it by keeping `X`
    F32 — TF32 has 10 mantissa bits to F16's 11, so the F32-operand GEMM would
    be LESS accurate as well as slower.
    (d) **Alternating A/B runs are only trustworthy on a COLD GPU.** Three
    interleaved rounds read 3.5-4.2 ms of noise on a hot part (53 C, 2730 MHz
    vs 2565 idle); 10 symmetric rounds after a 2-minute cool-down gave a
    0.02 ms spread and matched the microbench to 0.06 ms. Check
    `nvidia-smi --query-gpu=temperature.gpu` before trusting a delta smaller
    than the thermal headroom.

51. **A per-checkpoint noise floor is not an integration bug — prove it by
    ELIMINATING, not by arguing** (moge3, 2026-12-08). moge3's Vulkan f16 gate
    floor came out 3.6x moge2's (0.00683 vs 0.00190) on the SAME build, same
    frames, same graph shape. Three cheap controls settled it in one session:
    (a) a new output branch cannot be the cause if it never feeds the metric —
    binary-patching the GGUF's `has_normal_head` bool to false (ONE byte, every
    tensor kept) reproduced local_points / depth / scale BIT-IDENTICALLY;
    (b) build an f32 GGUF of BOTH checkpoints: moge3 stays at 0.00678 while
    moge2 gives 0.00180, so the backend's f32 shaders are fine and the floor
    tracks the WEIGHTS; (c) if the QUANTIZED tier is MORE accurate than f16/f32
    (Vulkan q8_0 0.00263 vs f16 0.00683), the cause is a shader-path difference
    (quantized matmul vs f32 GEMM), not precision loss. Then calibrate the new
    model its OWN thresholds instead of inheriting a sibling's — and re-check
    any placeholder floor while you are there: moge3's normal gate had been
    `0.050 * scale`, two orders of magnitude too loose to ever catch a
    regression.
    **(SUPERSEDED 2026-12-10: the "floor tracks the weights" conclusion was
    FALSIFIED — the floor was `NV_coopmat2`, which rounds operands to fp16
    regardless of the weight dtype, so the f32-GGUF control hit the same
    shader. With NV_coopmat2 off by default the same Vulkan f16 cell moves
    0.00683 -> 0.00044, below CUDA's 0.00113; RESULTS.md §14.8. The method
    lesson — eliminate by controls, not by argument, and re-check placeholder
    floors — and the "own threshold table" decision both stand.)**

52. **A shared /tmp output prefix turns a "regenerated" chart into a lie —
    verify the dump's PROVENANCE, not its shape** (moge3, 2026-12-09).
    `e2e_gate_matrix.sh` writes EVERY cell to the SAME `/tmp/gate_matrix/out`
    prefix, so a path that held moge2 f16 CUDA an hour ago holds whatever the
    last cell wrote. Regenerating moge2's parity scatter from it produced
    local_points corr 0.97108 and depth corr **-0.44055** — a figure that
    reads as a catastrophic regression and is really a moge3 q8_0 Vulkan dump
    scored against moge2's torch reference. The decisive detail: the two dumps
    are the SAME SIZE (both 1x518x518x3), so `np.fromfile().reshape` raises
    nothing and every downstream size assertion passes. Fix:
    `plot_charts_model.py::check_cpp_prefix` reads the CLI's own
    `<prefix>.meta.json` and refuses a dump whose gguf stem is not this arch,
    or whose quant is not the f16 the scatter's title asserts (a backend
    mismatch only warns, since the panels stay meaningful). Generalize: when
    several producers share one scratch path, the consumer must validate
    provenance — which model, which tier — because size and dtype are not
    identity. Corollary: after a bad regeneration, `git restore <chart>`
    immediately; the wrong figure is otherwise one `git add -A` away from
    being committed as a measured result.

53. **A Vulkan im2col "dispatch bound" story was wrong — build a TWIN shape
    that isolates the READ PATTERN, and measure the device ceiling instead of
    quoting the spec sheet** (moge3/moge2 Vulkan, 2026-12-10, patch 0008).
    Vulkan's IM2COL was the single largest op (74 x 233 us = 26.5% of the
    moge3 profile) and the 0006 CUDA fix did not exist on this backend. Three
    things had to be settled by measurement before writing any shader:
    (a) **"Zero reuse, so it must be bandwidth bound" was FALSIFIED twice.**
    A twin shape with `K=1, p=0` and IC inflated 9x (dst and `CHW` byte-for-byte
    identical to lvl0, taps constructively unable to reuse) ran 6.745 ms against
    lvl0's 1.613 ms — the real kernel is 4.18x FASTER than a no-reuse kernel
    writing the same bytes. Independently, zero reuse would require 1019.1 GB/s,
    above the measured ceiling. A "theoretical" lower bound that a measurement
    contradicts is a wrong bound, not a noisy measurement.
    (b) **The device ceiling is 925.9 GB/s, not the 1008 GB/s spec sheet.**
    Measured with a `ggml_add` 2:1 stream (2x807 MB in, 807 MB out) with a
    readback guard. The first attempt used `ggml_cpy` and reported 51676 GB/s —
    physically impossible, because `ggml_cpy(a, b)`'s dst is a view of an
    unmarked tensor, so the graph was EMPTY. Whenever a rate is physically
    impossible, the graph did not run; always read a value back.
    (c) **A wide-window twin isolates the read pattern exactly.** `24x24 IC1`
    with the same dst (807 MB) and the same `CHW` (576) runs 0.880 ms /
    917.7 GB/s — already AT the measured ceiling — while the moge lvl0 `3x3
    IC64` shape runs 1.584 ms / 509.6 GB/s. Same bytes written, same dispatch
    shape, 1.80x difference: the op was **read-locality bound**, never dispatch
    bound. Porting 0006 (one workgroup owns 4 adjacent `ow`) then gave 1.33-1.48x
    on the moge shapes and 1.081-1.093x end to end (moge2 f16 53.96 -> 49.92 ms,
    moge3 f16 63.80 -> 58.60 ms), bit-exact.
    (d) **In `im2col.comp`, `layout(local_size_x_id = 0)` and
    `layout(constant_id = 0) const uint BLOCK_SIZE = 32` share the SAME
    specialization id**, so the effective `local_size_x` is `BLOCK_SIZE` (32 on
    this device), NOT the 512 the pipeline is created with. The 512-element
    reach per workgroup comes from `BLOCK_SIZE` threads x `NUM_ITER =
    512/BLOCK_SIZE` unrolled steps, and the `delta_ic/delta_rem/delta_ky/
    delta_kx` wrap chain is what makes those steps walk the whole `chw_idx`
    space. Deleting `NUM_ITER` (an earlier 0008 draft) silently wrote only 32 of
    every 512 slots — exactly 64 of 576 dst slots correct (chw 0..31 and
    512..543), with the timing side reporting a physically impossible
    4663 GB/s. The tiling loop goes INSIDE the `NUM_ITER` loop, never instead
    of it.
    (e) **A control arm that changes only the dispatch is not a control arm.**
    Gating on `s0 == 1` inside the shader while `MAPGGML_VK_NO_IM2COL_TP4` only
    shrank the grid made the "OFF" arm run shader-TILE=4 on a 4x-oversized grid,
    which is exactly as fast — the A/B was empty. The tile width must travel as
    a PUSH CONSTANT (`vk_op_im2col_push_constants::tile`) so one env var
    disables BOTH the grid and the shader. Verify the OFF arm reproduces the
    pre-patch numbers (1.613/0.431/0.230/0.089 vs 1.584/0.427/0.229/0.088) before
    trusting the ON arm. And per pitfall #30, `getenv() != nullptr` counts as
    SET: the ON arm must UNSET the variable.
    (f) **Bit-exactness must be proved against the ORIGINAL shader's dumps.**
    Comparing "control" vs "new" when both run the new shader is an empty
    check. Dump the original shader's output first (with `cmp`-verified
    restored sources), then re-apply the patch and `cmp` the two dump sets.

54. **GPU empty-marker atomics have two compounding traps** (pi4 lev6
    GPU index build, patch 0009): (a) `cudaMemsetAsync` fills BYTES —
    `0x7F` gives 0x7F7F7F7F = 2139062143, NOT INT_MAX (2147483647), so a
    `prev == INT_MAX` empty check silently never fires (n_claimed=0 →
    grid-0 invalid launch). Use -1 / memset 0xFF (byte-correct). (b)
    SIGNED `atomicMin(-1, t) = -1` forever (-1 is the smallest signed
    int) — the empty marker is never replaced and EVERY thread claims
    (n_claimed == n_parents). Use UNSIGNED atomicMin: 0xFFFFFFFF =
    UINT_MAX > any t >= 0, and the returned prev reinterpreted as int
    == -1 still detects empty. Decisive evidence was a prev-value dump
    (prev0=2139062143 exposed (a); t0/t1 same cell both prev=-1 exposed
    (b)). Also: a kernel that reads a per-slot coordinate array must
    special-case any level whose coords are IMPLICIT (level 0 slot t ==
    pixel t; only slot_z materialized) — reading the unmaterialized
    slot_r/c gives uninitialized memory (up3 fully wrong while 36 other
    index buffers were bit-exact).

55. **A Vulkan "f32" mul_mat is already F16 at m,n >= 64 — but ONLY under
    `NV_coopmat2`, which production does not run, so the "FREE bit-exact 2.16x"
    this lever first reported was a microbench artefact** (moge3/moge2 Vulkan,
    2026-12-10, patch 0009 + builder; corrected by pitfall #58). Three things
    had to be measured before any of it was believable, and the first two of
    them only hold on the non-production shader path:
    (a) **The dtype is invisible in the profile.** All 2679 moge3 graph nodes
    are f32 on Vulkan, so nothing in the per-op profile hints that an F16 im2col
    dst could matter. The evidence is `is_f16_exact(out)` over the mul_mat dst
    (`fp16_to_fp32(fp32_to_fp16(v)) == v`): 64x64x1024 4096/4096,
    256x256x1024 256/256, 1369x1024x1024 272/272, 350464x32x576 512/512
    f16-exact with a condition-scaled error of 2.5e-3..4.8e-3, while 1x1x1024
    and 8x8x1024 stay true f32 at 4e-9..9e-8. **That table describes
    `NV_coopmat2`** — the path that rounds src0 to F16 itself, which makes
    pre-rounding the im2col dst a numerical NO-OP and the conv BIT-EXACT.
    Production runs `KHR_coopmat` (`BackendOptions::vk_coopmat2 = false` ->
    `GGML_VK_DISABLE_COOPMAT2`), where the same probe reads NO/NO on every
    shape and the conv is NOT bit-exact. A dtype-exactness probe is a property
    of the SHADER PATH, not of the lever — never carry it across one (pitfall
    #58).
    (b) **Measuring the op alone is not measuring the lever.** im2col alone is
    1.54-1.56x with an F16 dst, but the dtype also changes the GEMM's src0, so
    the conv had to be benched end to end. Under the PRODUCTION options that is
    **23.97-24.25 -> 15.90-16.06 ms = 1.49-1.53x, and NOT bit-exact**, 6 rounds,
    win 7.90-8.36 ms, weighted over the real 4/14/14/14 ConvStack shapes. The
    2.16x (31.631 -> 14.618 ms) this pitfall originally carried came from the
    single-round `NV_coopmat2` run and is RETRACTED. The CUDA-parity F16-WEIGHT
    arm is a WASH under production (15.91-16.41 ms, i.e. 1.48-1.52x), so the
    shipped change keeps the weights F32 on Vulkan — as a non-decision, not
    because F16 weights were measured slower.
    (c) **A transposed reference index looks exactly like a broken GEMM.**
    `ggml_mul_mat`'s dst ne is `{a->ne[1], b->ne[1]}` = {m, n}, so element
    (i, j) sits at flat `j*m + i`, NOT `i*n + j`. With the wrong index every
    non-(0,0) element read as catastrophically wrong (cond-rel 2.3) on BOTH
    backends — CPU and Vulkan agreed with each other and disagreed with the
    reference. Two backends agreeing against your reference is the tell that
    the REFERENCE is wrong (pitfall #5), not the kernels.
    Also in the same round, and all bit-exact by md5 / memcmp: the S==1 conv
    tail `cont(permute(r,0,1,3,2))` -> `reshape_4d` (the permute only swaps a
    size-1 axis with the channel axis, so the cont copies nothing), and
    dropping the `ggml_cont` on the pad output (`ggml_cont_impl` has NO
    contiguous early-return, so a cont of an already-contiguous concat/pad
    output is a full-tensor copy of nothing — 46 nodes, 923.7 MB, 36.7% of the
    graph's CONT bytes). `vggt-cli --dot` is what made all three attributions
    possible: the perf logger prints CONCAT/CONT/IM2COL as shape-less rows, and
    the dot graph showed 184 of 186 concats are the pad ring and 46 of 386
    conts are the redundant copy.

56. **A microbench arm whose working set STRADDLES the L2 size is BIMODAL —
    quote the RANGE, and read a rate above the measured DRAM ceiling as a
    cache signal** (moge3/moge2 Vulkan, 2026-12-10, pad chain). The CONCAT
    verdict of this round was published twice from SINGLE runs and the two
    disagreed: 3.74x (chain 8.273 / pad 2.209 ms) in the source comment,
    3.11x (8.241 / 2.650 ms) in the archived record. **Neither of those draws
    is in the archive for the 3.74x** — the ten rounds on disk
    (`vk_ops_microbench_prod` 6 + `_final` 3 + the first single-round run)
    give chain 8.241-8.406 ms against pad_ext 2.283-2.700 ms =
    **3.11x-3.63x, median 3.52x**, and the 3.11x low end is REPRODUCIBLE
    (two of the ten rounds), not a busy-box outlier. The entire spread comes
    from ONE shape: 296x296x64 moves 45 MB, which FITS the 4090's 72 MB L2,
    so it runs 0.034 ms / 1318 GB/s when cache-resident and 0.050-0.060 ms /
    754-900 GB/s when it does not — 1318 GB/s is above the measured
    921.3-925.7 GB/s DRAM ceiling and is only reachable from L2. Rules:
    (a) never publish one draw of a bimodal arm, never let a code comment and
    a record quote different draws, and never quote a draw that is not in an
    archived log — the fix is to cite the FILE and the round count, so any
    reader can recompute the range; (b) an impossible-looking rate has TWO
    candidate causes — the graph did not run (pitfall #53b, always read a value
    back) or the working set is cache-resident — and the discriminator is
    WHICH shapes move: a floor-bound shape keeps its time while a
    cache-resident one jumps; (c) report the shapes that are genuinely
    DRAM-bound (592x592x64, 180 MB) and floor-bound (74x74x256) as "no
    bandwidth headroom, dispatch win only" — they are the stable ones.

57. **A source edit that lands while a build or a gate is in flight silently
    contaminates BOTH — verify binary identity BEHAVIOURALLY before trusting
    any archived number** (moge3/moge2 Vulkan, 2026-12-10). This round shipped
    four changes; `src/vggt_graph.cpp` was last edited at 19:48:40, but
    `build-vulkan`/`build-cpu` had been linked at 19:45/19:46 and `build-cuda`
    at 19:48:56. Consequences: the 19:47 gate log ran a MIX of binaries, and
    the 19:58 end-to-end A/B ran on a Vulkan binary that did not contain two of
    the four changes (the conv-tail reshape and the pad-cont removal), so their
    Vulkan effect had never been measured at all — the round's headline
    1.275x was really 1.315x once they were included. What exposed it was
    `strings bin/vggt-cli | grep -c MAPGGML_NO_CONV_TAIL_RESHAPE`: 0 for
    cpu/vulkan, 1 for cuda. Mtimes alone would NOT have caught it. Rules:
    (a) after any source edit rebuild EVERY build dir and check object mtime >
    source mtime; (b) confirm the lever is IN the binary with a string only the
    new code emits — an env-var control-arm name is ideal (pitfall #28);
    (c) a gate log is valid only if it was produced after the last build, so
    record the binary identity next to it. The re-run gate came out
    byte-identical to the contaminated one (the two structural changes are
    bit-exact at MODEL level, not just in the microbench memcmp), which is
    exactly why the stale log looked plausible and survived a first read.

58. **A tests-only microbench that inits a backend ITSELF does not inherit the
    production backend options — it can measure a shader path production never
    runs** (moge3/moge2 Vulkan, 2026-12-10). `BackendOptions::vk_coopmat2` is
    false by default, so `src/backend.cpp` does
    `setenv("GGML_VK_DISABLE_COOPMAT2", "1", 0)` and the CLI runs **KHR_coopmat**.
    `tests/vk_ops_bench.cpp` calls `ggml_backend_vk_init(0)` directly, so it ran
    **NV_coopmat2** — and every GEMM-touching number of this round was measured
    on a configuration that never ships: the F16-im2col conv read **2.20-2.24x
    and BIT-EXACT** under NV_coopmat2 when production gives **1.49-1.53x and NOT
    bit-exact** under KHR_coopmat, and the F16-weight arm went from "slower" to
    "a wash". The tell is in the device line every run prints:
    `matrix cores: NV_coopmat2` (bench) vs `KHR_coopmat` (CLI profile). Two
    independent checks exposed it: (a) the end-to-end A/B delta was 8.31 ms
    while the bench predicted 17.5 ms, i.e. the microbench and the shipped
    binary disagreed by 2x; (b) the gate's Vulkan cells MOVED, which is
    impossible if the conv were bit-exact. Rules: (a) a bench that inits a
    backend itself must replay the production option set (or read it from
    `BackendOptions`) and must print the device line so the configuration is in
    the record; (b) when a microbench and the end-to-end A/B disagree by more
    than the A/B's own noise, the MICROBENCH is the suspect — reconcile before
    quoting either; (c) a "bit-exact" claim contradicted by a moved gate cell is
    false by construction. The copy-only sections (CONCAT / CONT / im2col-alone)
    were unaffected, which is why only the conv verdict had to be retracted.
59. **A per-op view (microbench OR perf logger) can predict a win the
    end-to-end schedule never delivers — the end-to-end A/B is the only
    arbiter** (moge3 Vulkan flash K/V, 2026-12-10b). The lever: cast K/V to
    F16 before `ggml_flash_attn_ext`, because ggml-vulkan converts F32 K/V to
    F16 internally anyway, so the output is bit-identical and only the
    conversion KERNEL changes. THREE measurements, two of them wrong:
    (a) `tests/vk_ops_bench.cpp` section J, 5 rounds, production KHR_coopmat,
    the whole cast+flash chain in one graph: 0.201-0.204 -> 0.170-0.171 ms per
    attention = **1.173-1.194x**, win 0.713-0.797 ms, max rel 0.00e+00;
    (b) `GGML_VK_PERF_LOGGER` agreed: FLASH_ATTN_EXT 24 x 225.724 -> 24 x
    189.952 us = **-858.5 us**;
    (c) the 5-round alternating end-to-end A/B gave **median +0.040 ms**
    (per-round +0.07 / -0.03 / +0.04 / +0.07 / -0.11), i.e. nothing outside the
    0.1 ms round-to-round noise. The change was reverted.
    Why both per-op views over-predict: the perf logger times every node with
    its own sync, which destroys the command-buffer overlap the production path
    has, so removing 858 us of GPU-busy time can free no wall-clock time at all;
    a microbench that puts N independent copies in one graph has the same blind
    spot from the other side (its N copies overlap far better than the real
    graph's serial chain). Rule: a per-op win is a HYPOTHESIS until the
    end-to-end A/B confirms it, and the A/B's noise floor has to be measured
    (several alternating rounds), not assumed — a single round cannot
    distinguish 0.8 ms from noise.
60. **ggml-vulkan's F16 GEMM accumulates in FP16 BY DEFAULT — reading the
    shader generator's default is not enough** (moge3 Vulkan F16 weights,
    2026-12-10b). `vulkan-shaders-gen.cpp` emits two variants
    (`base_dict["ACC_TYPE"] = f16acc ? "float16_t" : "float"`), so it is
    tempting to conclude FP32 is the default. It is not: the RUNTIME picks the
    variant in `ggml_vk_get_mul_mat_mat_f16acc()`, which for `src0 == F16`
    returns `prec == GGML_PREC_DEFAULT && device->fp16 &&
    !(device->coopmat_support && !device->coopmat_acc_f16_support)` — true on
    this box. Shipping the F16 weights on that assumption cost a 2-cell gate
    FAIL: moge3 f16 Vulkan failed FOUR metrics (local_points 0.00240 > 0.0017,
    mask 0.000205 > 0.00017, intrinsics fx 0.001433 > 0.0005, normal 0.00080 >
    0.00032). The fix is the public API `ggml_prec_set_acc(r, GGML_PREC_F32)`,
    which writes `op_params[0]`, which
    `ggml_vk_get_mul_mat_mat_pipeline_map()` reads as `prec`, so
    `prec == GGML_PREC_DEFAULT` fails and f16acc becomes false — the Vulkan
    equivalent of what ggml patch 0005 (`MAPGGML_F16_GEMM_ACC32`) does for
    CUDA's cuBLAS. With it the gate is 12/12 again AND the Vulkan cells are
    **digit-for-digit identical to the F32-weight run**, i.e. the lever is
    bit-exact: GGUF-F16 weights widen to F32 losslessly, so F16 operands with
    FP32 accumulation compute the same values. The speed cost is real and was
    measured (same binary, arms alternating, min over 3 rounds): moge3 f16
    Vulkan FP16 accumulate 43.01 ms, FP32 accumulate 46.49 ms, F32 weights
    47.64 ms — so the shipped lever is 1.025x, not the 1.108x the FP16 arm
    would have given (moge2: 37.51 / 40.45 / 41.62 ms, 1.029x vs 1.110x).
61. **ggml-cpu's im2col parallelises over IC, so every thread walks the whole
    output space and writes into shared cache lines** (moge3 CPU, 2026-12-10b/c,
    patch `0010-ggml-generic-cpu-im2col-row-split`). The upstream loop is
    `for (ioh) for (iow) for (iic = ith; iic < IC; iic += nth)`: the in/ioh/iow
    nests are serial, so the outer loop overhead is paid `nth` times, and each
    thread's writes land at `dst_data + iic*(KH*KW)` — `nth` runs only
    `KH*KW*4` bytes apart, i.e. false sharing. Splitting the OUTPUT ROWS instead
    (`for (ioh = ith; ioh < OH; ioh += nth)`, inner IC loop whole) gives each
    thread a contiguous dst slice. Measured SAME-PROCESS, arms alternating, 3
    process rounds, on the real moge3 ConvStack shapes at 32 threads:
    **372.37 / 381.81 / 392.38 -> 286.02 / 280.09 / 282.15 ms weighted =
    1.30 / 1.36 / 1.39x**, and end to end **1.050x** (moge3) / **1.041x**
    (moge2). Bit-exact, MEASURED rather than argued: the bench compares the two
    arms' dst bytes and they are IDENTICAL on all four shapes in all three
    rounds, and the 12/12 gate log is byte-identical before and after. The
    per-shape numbers are NOT uniform and must be quoted as such: lvl0 592
    1.55-1.72x, lvl1 296 1.18-1.35x, lvl2 148 1.04-1.19x, **lvl3 74 0.76-0.79x,
    SLOWER** — with OH=74 and nth=32 each thread gets 2-3 rows, so the
    contiguous-slice benefit is smaller than the split granularity costs. The
    weighted win is real; the per-shape regression is real; report both.
    Corollary for attribution: the CPU gap is NOT the GEMMs. On the same shapes
    with the same protocol, ggml-cpu's F32 encoder linears run **930.82-947.63 ms
    weighted against torch's 1159.30-1283.91 ms (1.22-1.38x faster)**, so a
    whole-graph 0.66x says nothing about where the time goes — measure the ops
    before blaming the biggest-looking one. The per-shape result is not uniform
    either: on `fc1 4096->1024` torch is FASTER (9.00-10.93 ms vs 13.56-13.97).

62. **A before/after pair measured across two DIFFERENT binaries is not a
    measurement, and neither is a number from an ad-hoc snippet that was never
    landed** (moge3/moge2 CPU, 2026-12-10c). The first pass of the round shipped
    a CPU im2col pair of `421.40 -> 294.98 ms (1.43x)` and a CPU end-to-end pair
    of `2653.6 -> 2591.7 ms`, plus a torch-side `1302.49 ms` from an inline
    snippet. None of the three can be reproduced from any landed log: patch 0010
    had no control arm, so the two sides were two different binaries, and the
    quoted "after" value matches NONE of the landed rounds (321.74 / 324.54 /
    286.18). The fix is not "re-measure and quote a new number" but to give the
    change its own control arm and land the harness:
    (a) the patch gained `MAPGGML_NO_CPU_IM2COL_ROWSPLIT`, read **per CALL**
    rather than `static const` — a `static` would force process-level arms and
    defeat the same-process A/B; the cost was measured, not assumed (30 ns per
    getenv with a 92-entry environment, 74 im2col nodes x 32 threads = 2368 calls
    per moge inference = 0.071 ms on a 2590 ms CPU run, 0.003%);
    (b) `tests/cpu_ops_bench.cpp` section C alternates the two arms inside ONE
    process and compares the two arms' dst BYTES, so bit-exactness is a
    measurement rather than an argument;
    (c) `tests/torch_cpu_linear_bench.py` is the landed, re-runnable torch twin
    instead of an inline snippet;
    (d) `run_cpu_matched.sh` fixes the CPU RATIO, which until then divided a
    10-rep torch min by a 30-rep cpp min — the exact mismatch the moge2 report
    itself flags as invalid ("more repeats make a GPU min better but a CPU min
    worse"). The corrected ratios are 0.663x (moge3) / 0.670x (moge2).
    Check before quoting: every number in a report must be greppable in a landed
    log, and a superseded number must stay in the record with the reason
    (RESULTS.md §18.9), not be silently overwritten.

63. **A normalisation key that STRIPS a distinguishing token silently drops
    rows when two of them normalise to the same key** (moge3 Vulkan profile
    parser, 2026-12-12). `parse_vk_profiles.py` stripped the src0 dtype from
    the MUL_MAT label so the three arms of an A/B share a key set, then stored
    rows with a plain `block[key] = (cnt, per, tot)`. `MUL_MAT f16 m=1369
    n=1024 k=1024` (3 nodes) and `MUL_MAT f32 m=1369 n=1024 k=1024` (4 nodes)
    therefore collided and the later row OVERWROTE the earlier one: 3 nodes
    (165.9 us) vanished from every arm and the sum-of-per-op-mins was 153.6 us
    too low, with no error and no warning. The fix is to SUM colliding rows
    (cnt and total) — the only lossless merge — and to add an independent
    cross-check: the corrected table's node total is 1052 and
    `dot_op_census.py`'s census of the same graph is also 1052. A parser that
    aggregates by a normalised key must always assert a total it did not
    derive from the same rows.

64. **A microbench arm that ADDS an explicit precision call on top of an
    env-selected compute type is not the production configuration** (moge3
    encoder linears, 2026-12-12). `tests/vk_ops_bench.cpp` section K called
    `ggml_prec_set_acc(r, GGML_PREC_F32)` **and** set
    `MAPGGML_F16_GEMM_ACC32=1`, while production only sets the env (the
    builder's `vk_f16_acc32()` hook is Vulkan-only, so on CUDA the FP32
    accumulate comes from `get_compute_type()` alone). On `1024x1024x1370` the
    two differ by **1.48x**: `prec_set_acc(F32)` + env 0.0628 ms, env only
    0.0424 ms, `prec_set_acc(DEFAULT)` 0.0425 ms, F32 weights 0.0563 ms. The
    first version of K therefore reported "Vulkan 0.826x of CUDA" when the
    production arm says **1.348x the other way** — a 2x error in the sign of
    the round's headline ratio. Rule: when a bench needs a knob production
    does not set, measure the production arm too and print both; "more
    explicit" is not "more correct".

65. **An `n_rep`-copies-per-graph microbench measures L2, not DRAM, whenever
    `n_rep x bytes_per_copy` is under the L2 size — and the Vulkan/CUDA ratio
    FLIPS across that line** (moge3, 2026-12-12). On `ADD
    {1024,1370}+{1024,1370}` (16.8 MB/op) on an RTX 4090 (72 MB L2, 1.008
    TB/s DRAM peak): n_rep=4 (64.2 MB working set) gives vk 0.0086 ms / cu
    0.0055 ms = **1947 / 3074 GB/s**, i.e. 1.9x / 2.9x the DRAM peak, and a
    vk/cu of 1.56x; n_rep>=8 (>=128 MB) gives 0.0206 / 0.0190 ms = 816 / 886
    GB/s and a vk/cu of 1.07x. So the same op, same process, same binary
    reports a 1.46x different ratio depending only on `n_rep`. Two fixes, both
    needed: (a) `run_flushed()` in `tests/vk_ops_bench.cpp` computes a 256 MB
    add (768 MB of traffic) untimed before every timed iteration, control arm
    `MAPGGML_BENCH_NO_L2_FLUSH=1`; (b) decide which cache state MODELS the
    real graph before quoting anything — the real graph's ops consume data the
    previous op just produced, so they are L2-**warm**, and that is verified
    by matching the perf logger: un-flushed reproduces the Vulkan profile
    within 6% per family (encoder linears 12.586 vs 13.43 ms, flash 4.965 vs
    4.320, conv_transpose 1.778 vs 1.810) while flushed does not (7.661 /
    3.637 / 1.487). A number without a stated cache state is not a
    measurement.

66. **A per-op microbench SUM is not an attribution of an end-to-end gap, even
    when every row is individually correct** (moge3 Vulkan, 2026-12-12). The
    L2-warm, production-arm sum of the five op families is vk 44.837 ms / cu
    43.740 ms = **+1.097 ms**, against an end-to-end gap of **+7.34 ms**
    (46.44 vs 39.10). The reason is measurable and one-sided: the microbench's
    CUDA sum (43.740 + ~3 ms for the 28 convs section L does not cover) is
    46.7 ms against nsys's 40.64 ms of kernel time for the same run, a **15%
    over-estimate on CUDA only** (the Vulkan side matches the perf logger
    within 6%). Consequence: the per-family vk/cu RATIOS may be quoted, the
    SUM may not, and the "which family is the gap" question needs a per-node
    GPU-time attribution on BOTH backends with the SAME method — `ggml-cuda`
    has no `GGML_VK_PERF_LOGGER` counterpart, and nsys cannot separate patch
    0007's four conv_transpose cuBLAS GEMMs from the encoder GEMMs by kernel
    name (that mis-attribution is what produced the false "CONV_TRANSPOSE is
    4.92x behind" hypothesis; the microbench shows Vulkan is 2.9x FASTER).
    The CPU side got the missing instrument in the same round: ggml patch 0012
    is a per-node wall-clock logger on the REAL CPU graph, which is what
    turned the CPU attribution from "415 of 804 ms" into a complete table
    (pitfalls #67-#69).

67. **A symbol-level profiler can make an entire op family INVISIBLE** (moge3
    CPU, 2026-12-12). `perf record` attributed ggml's CPU
    `CONV_TRANSPOSE_2D` family to **10.8 ms**; the patch-0012 per-node logger
    measures it at **170.50 ms** per iteration (152.36 ms as per-node mins),
    i.e. 6.4% of the iteration. The cause is mechanical: that op runs no GEMM
    symbol, so perf filed its time under generic loop/memcpy symbols, and the
    round's whole "the gap is conv path + encoder GEMM + GELU" story was built
    on the resulting hole. When an op family is missing from a symbol profile,
    suspect the profiler before the model — and get a per-NODE timer.

68. **A per-node MIN over several iterations sums to LESS than any single
    iteration** (moge3 CPU, 2026-12-12). The patch-0012 logger's per-node min
    over 4 steady blocks sums to 2392.64 ms while the fastest single block
    sums to 2659.54 ms — 11% low, because each node's minimum comes from a
    different iteration. Any comparison against another implementation's
    SINGLE profiled run must use one iteration per side, not a min-sum.

69. **Aggregating a per-node profile by DST shape hides the operand shapes**
    (moge3 CPU, 2026-12-12). The 120 MUL_MAT nodes with dst (1024,1370) are
    96 x src0{1024,1024} (qkv/proj) and 24 x src0{4096,1024} (fc2) — a 4x
    FLOP difference behind one row — and the conv path has the src0/src1 roles
    **inverted** relative to the linears (src0 is the im2col dst there, not the
    weight). The dot label's leading integer IS the node index
    (`ggml_graph_dump_dot` prints the loop variable), so join the profile with
    the dot graph BY NODE INDEX and classify by src shapes; a dst-shape table
    silently averages fc2 into proj.
70. **A GEMM's output layout is `[n][m]` with m FASTEST — reading it as
    `[m][n]` is not a rounding difference, it lands unrelated products in
    every element** (moge3 CPU conv_transpose, patch 0013, 2026-12-12).
    `llamafile_sgemm(params, m, n, k, A, lda, B, ldb, C, ldc, ...)` writes
    `C[ldc*(jj+j) + (ii+i)]`, i.e. ggml's `{m, n}` convention, so a scatter
    that consumes the staged output must index `o[pix*ldc + m]`. The first
    version indexed `o[m*NP + pix]`: it ran 3.5x faster, produced no NaN, no
    crash and a plausible-looking 3.4x speedup — and every value was wrong
    (`max_abs` 36.7, `max_rel` 4e6 against the control arm). A timing-only A/B
    would have shipped it. Two rules follow: (a) any staged-buffer rewrite
    needs a VALUE-level diff against the control arm in the microbench, never
    a timing comparison; (b) a boolean "bytes DIFFERENT" is not a measurement —
    a real layout bug (`max_abs` 36.7) and a legitimate summation-order change
    (`max_abs` 2.3e-5) print identically. Print `max_abs`, `max_abs/max|off|`
    and the median relative error.
71. **A per-element RELATIVE error is meaningless for a cancelling inner
    product** (same round). A 1024-term dot that cancels to ~1e-6 has a
    relative error of 4e6 for a 1e-9 absolute rounding difference, so
    `max_rel` over all elements flags a correct kernel as broken. Report
    `max_abs`, the same `max_abs` normalised by the tensor's own max magnitude,
    and the MEDIAN relative error over the elements that are not ~0 (which is
    the statistic the gate uses anyway).
72. **Choose the GEMM's m ordering to make the CONSUMER's reads contiguous**
    (patch 0013). The four conv_transpose phases can be stacked along m as
    `p*Cout + co` or as `co*4 + p`; both are one GEMM of the same size, but
    with `co*4 + p` the four phases of one output channel are adjacent floats,
    so the phase scatter reads ONE cache line per (pixel, co) instead of four.
    Measured on the 148x148x128 shape: 5.41 -> 4.64 ms for the same arithmetic.
    When a GEMM feeds a scatter, pick the row order from the scatter's access
    pattern, not from the natural loop nesting.

73. **An upstream version bump can change an ASSUMPTION a local patch depends
    on, and the failure only shows up on ONE backend and ONE model** (0.24.0 ->
    0.27.0, patch 0014). ggml 0.27.0 derives the cuBLAS leading dimension as
    `ldc = nb1 / sizeof(float)`, which is right only for an F32 dst; our
    direct-output path (old lever 0022) writes dst in the COMPUTE type, so an
    F16 dst needs `nb1 / sizeof(cuda_t)`. The symptom was
    `cublasGemmEx ... GEMM_EX parameter number 16 had an illegal value` and a
    SIGABRT in **pi4 CUDA only** — CPU, Vulkan, moge2 and moge3 all passed,
    because none of them ever produce an F16 dst. Two lessons: (a) a version
    bump is not a rebase, it is a re-audit of every line the local patches
    READ (here a single `ldc`), and (b) the fleet gate must include the model
    that exercises the unusual path — moge2/moge3 alone would have shipped a
    CUDA build that aborts on pi4. Note also that a wrong `ldc` is only
    REJECTED when it drops below `m`; a shape with `ne0/2 >= ne01` would have
    produced a silently wrong GEMM instead.

74. **A candidate build tree configured with `-DGGML_CUDA=ON` but not
    `-DMAP_GGML_CUDA=ON` gates every GPU cell on the CPU** (0.27.0 candidate,
    2026-12-12). `GGML_*` only builds the backend library; `MAP_GGML_*` is what
    defines `MAP_USE_CUDA` / `MAP_USE_VULKAN` in `src/backend.cpp`, and without
    it `init_backend("auto")` falls through to CPU. The first candidate's
    "12/12 PASS" matrix had CPU, CUDA and Vulkan rows printing IDENTICAL
    numbers to 7 digits — that is the tell. Always read the `backend:` line of a
    GPU gate log (or the `backend` field of the `--timing` JSON) before quoting
    any GPU gate or latency row; a byte-identical CPU/CUDA/Vulkan triple is
    evidence of a mis-wired build, not of a bit-exact port.

75. **A per-node GPU profile is NOT the composition of the production gap —
    the method inflates the two backends by DIFFERENT factors** (2026-12-12,
    `results/gpu_node_attrib_2026-12-12/`). Splitting the graph into
    single-node views (the only way to get per-node times without a ggml patch)
    removes whole-graph CUDA-graph replay AND Vulkan command-buffer batching
    and adds one synchronize per node. Measured on moge3 f16: CUDA
    profiled/production = **1.0413x**, Vulkan = **1.5566x** (per-submitted-node
    overhead 1.52 us vs 24.55 us), so the profiled Vulkan/CUDA gap is +31.89 ms
    against a production gap of +7.66 ms — 4.2x. Two "corrections" (uniform
    inflation; fixed per-node overhead) both reproduce the production total BY
    CONSTRUCTION and disagree about which family carries the gap, which is the
    evidence that neither assumption holds. Report the profiled table as the
    measurement, print the residual, and write **未归因** for the production
    composition unless GPU-side timestamps (CUDA events / Vulkan query pool)
    were added. Related: pitfall #59 (the Vulkan perf logger syncs every node
    and already destroys command-buffer overlap) — the same trap, now quantified.

76. **A post-run SM-clock sample measures the IDLE state, not the run** — this
    box idles at 360-900 MHz between jobs, so sampling `clocks.sm` after an arm
    finishes both rejects good runs and accepts nothing useful. Sample every
    0.25 s WHILE the arm runs and gate on the BUSY samples only (util >= 20%):
    a run also contains model load / graph build / output writes, during which
    the GPU is legitimately downclocked (one CUDA arm's unfiltered median was
    dragged to 795 MHz by 495 MHz idle samples while its busy median was
    2640 MHz). Measured 2026-12-12: 12/12 arms valid on attempt 1 with busy
    medians 2640-2730 of 3105 MHz.

77. **Promoting ONE FILE per backend silently carries the other quant's bar
    from the wrong round** (2026-12-12, `moge_gpu_ab_shipped_2q_2026-12-12/`).
    The v1 promote copied the round holding the **f16** minimum, so the q8_0
    entry inside that file could sit above the session q8_0 minimum — measured
    deviations 0.0000 / 0.3281 / 0.8758 / 0.0000 % across the four cells. The
    real bound is that quant's inter-round spread, NOT a constant (the "up to
    0.9%" wording only held because 0.9 happened to be just above this
    session's spread). Promote PER QUANT and write the provenance into the file
    (`promoted_from`); merging entries across rounds is fine only because every
    entry still comes from the SAME alternating session.

78. **`LD_PRELOAD` interposition of `ggml_backend_graph_compute` gives a
    per-node GPU profile with ZERO source change** — no ggml patch, no `src/`
    edit, shipped binaries stay byte-identical, so no gate has to be re-run for
    a measurement tool (`results/gpu_node_attrib_2026-12-12/node_prof_preload.c`).
    Three practical details: (a) `struct ggml_cgraph` lives in the internal
    `src/ggml-impl.h`, and `ggml_graph_view` is NOT exported by
    `libggml-base.so.0.27.0`, so build the view by hand with designated
    initialisers (`.nodes = graph->nodes + i`, `.n_nodes = 1`, `.uid = 0` —
    uid 0 is what makes ggml-cuda key its graph cache on the node and settle);
    (b) the real function is `async + synchronize`, so every single-node call
    is wall-clock closed; (c) the interposer writes a prof call's NODE lines
    BEFORE its CALL line, so a parser must attach them lazily. Views/no-op
    nodes must be skipped (the backends skip them too) and recorded as 0 us.

79. **A binary's string table is NOT evidence about which source produced it —
    GCC splits literals into 16-byte vector constants** (2026-12-12,
    `results/gpu_node_attrib_2026-12-12/shipped_binary_reproducibility_2026-12-12.txt`).
    When a TU's mtime is newer than the shipped binary, the cheap check ("does
    `strings bin | grep -F <literal>` find every literal of the current
    source?") produces FALSE positives: the operands of vectorized string
    comparisons are emitted as 16-byte constants in `.rodata.cst16`, so
    `"bb.rope_embed.periods"` is stored as `bb.rope_embed.pe` + a separate tail
    chunk and `"gdec.global_gates"` as `gdec.global_gate`. Five production-path
    literals looked "missing" that way and would have been reported as a stale
    binary. The decisive check is a deterministic recompile: rebuild ONLY the
    suspect TU with that build dir's own `flags.make` into a scratch object
    OUTSIDE the build dirs (no build state touched) and `cmp` it against the
    object actually linked into `bin/vggt-cli` — with no `__DATE__`/`__TIME__`
    in the source the result is byte-stable. Measured: build-cpu / build-cuda /
    build-vulkan objects all BYTE-IDENTICAL, i.e. the shipped binaries WERE the
    current source and the newer mtime was a content-neutral write. Corollary:
    `make -n` reporting "would rebuild" is a mtime statement only, never a
    content statement; verify by recompile-and-compare before concluding
    anything about binary/source drift.

80. **A CUDA event recorded during stream capture CANNOT be timed — use a marker
    kernel writing `%globaltimer`, captured INTO the graph** (2026-12-12,
    `results/gpu_ts_attrib_2026-12-12/repro/cugraph_ev{,2,3}.cu`, driver
    580.95.05 / CUDA 13.0 / RTX 4090). `cudaEventQuery` AND
    `cudaEventElapsedTime` both return `cudaErrorInvalidValue` for a
    capture-mode event; with `cudaEventDisableTiming` the query succeeds and the
    elapsed call returns `cudaErrorInvalidResourceHandle`. Explicit
    `cudaGraphAddEventRecordNode` + `cudaGraphAddDependencies` nodes CAN be timed
    (0.003072 ms measured), but a stream-captured graph offers no place to insert
    them at ggml node positions, so "CUDA events" is not an option for a per-node
    timeline. The marker kernel is validated against a spin kernel (10 us →
    11.264 us, 100 us → 101.376 us; quantum 1024 ns). The Vulkan half of the same
    patch must NOT call `ggml_vk_sync_buffers` — that function is a pipeline
    barrier, and it is exactly what the upstream `GGML_VK_PERF_LOGGER` pays
    ~25 us per node for; one `vkCmdWriteTimestamp` into the command buffer that
    already carries the node's work costs ~1.2 us in situ. Both backends emit the
    SAME record format, which is what makes the two sides one method.

81. **A per-node timestamp method must measure its OWN cost in situ, and its
    device total must come from the SAME process as the production reference**
    (2026-12-12, `results/gpu_ts_attrib_2026-12-12/`). A back-to-back calibration
    pair (two markers with no work between them) UNDERSTATES the real cost — it
    misses the "marker behind a heavy kernel" case; measure it with a stride knob
    (`MAPGGML_GPU_TS_STRIDE=N` writes one boundary every N nodes, always keeping
    the first node boundary and the closing one, so the total stays exact) and
    difference stride=1 against stride=1e6. And a global min over processes mixes
    performance modes: moge2's `cuda_tss_r2` holds its PRODUCTION window in the
    medium mode and one INSTRUMENTED call in the fast mode, so "min device total
    over all arms" paired with "min production wall over all arms" produces a
    "% of production gap" that no process ever exhibited (moge2 reported 106% of
    the gap that way). Pair every device total with its OWN process's production
    min, and match the sparse arm by DEVICE total — never by production wall.

82. **`nvidia-smi clocks.sm` is not a trustworthy in-run gate signal on this
    box** (2026-12-12, `results/gpu_ts_attrib_2026-12-12/raw_mode/`). The reading
    was CONSTANT within a process and DIFFERENT across processes — 2730 MHz
    during the main harness, 495 MHz during a probe run, 840 MHz in a later run —
    while `power.draw` stayed physically consistent (340-368 W at 88% util; a
    4090 at 495 MHz cannot draw 368 W). Three query shapes (single field,
    3 fields, 6 fields incl. throttle reasons) agree with each other, so the
    stale value is not a query-shape artifact. The §21.7 busy-filtered gate is
    still applied exactly as specified and every arm passed, but it is weaker
    evidence than it looks: a gate can pass on a stale clock. Record
    `power.draw` alongside it.

83. **One backend can be TRIMODAL while the other is stable, and then the
    "production ratio" is not a number — the mode is the DESKTOP CO-TENANT**
    (2026-12-12, RESULTS.md §22.15). The nine moge2 CUDA arms of ONE session
    (same binary, same GGUF, same frames) landed at 30.62 / 33.24-33.52 /
    36.24-36.49 ms, and the device timeline shows the split is not uniform: it
    lands on conv-GEMM (+40.66 us/node), PAD (+30.86), FLASH_ATTN_EXT (+38.53)
    and linears (+9.40), while im2col / cont / ADD / MUL / NORM / UPSCALE / conv
    ops move by < 0.2 us/node. moge3 shows no such split (0.85% spread).
    Falsified: the sampler (no-sampler runs split the same way), eager-vs-CUDA-
    graph (the marker calibration pair reads 1.024 us in every process and the
    graph decision is deterministic for this graph), thermal (62 °C of 84), power
    (368 W of 450 W), ASLR (`setarch -R` still spreads), a per-call ramp (a
    300-call run never speeds up) and the SM clock — a `%clock64`/`%globaltimer`
    probe reads 2734-2743 MHz during the slow run, i.e. full boost. The cause is
    the co-tenant: `nvidia-smi pmon -s um` during the run shows Xorg 17%,
    gnome-shell 12% and the IDE's GPU process 9% SM (medians) against the
    benchmark's own 44%, and adding ONE trivial CUDA co-tenant (a 1-thread spin
    kernel) doubles moge2 from 36.9 to 70.8 ms. Consequence: a GPU latency row
    measured on a desktop box is a function of (code x co-tenant share); sample
    `pmon` next to every production row, and quote a ratio only against the
    co-tenant state it was measured in. `nvidia-smi -lgc` cannot fix it here
    (root; `sudo` is blocked by `no-new-privileges`).

84. **"The GPU is never idle on this box" is a CLAIM — test it with a poller,
    and make the gate a measurement taken DURING the arm** (2026-12-13,
    RESULTS.md §22.17, `results/gpu_ts_attrib_2026-12-12/watch_gpu_idle_close.sh`
    + `cotenant.py` + `run_gpu_ts_attrib_idle.sh`). I measured a constant
    35-42 % co-tenant SM (gnome-shell 12 / Xorg 9 / QoderCN 9 / Qoder 6.5 on a
    4K@144Hz X11 desktop, `xset q` DPMS timeouts all 0 so the monitor never
    auto-blanks) and concluded a quiet GPU could never happen. The poller
    falsified that 360 s later: with nobody rendering, the co-tenant drops to
    **0-3 % SM** and the moge2 CUDA trimodality collapses from 19.2 %
    (30.62 / 33.42 / 36.49 ms) to **1.45 %** (29.96-30.40 ms) — the §22.15 root
    cause is confirmed with a number, and the per-family split that carried it
    (+40.66 us/node conv-GEMM, +30.86 PAD, +38.53 FA) is now < 0.65 us/node
    everywhere. Three rules this cost: (a) gate the arm BEFORE and verify it
    AFTER from the pmon file with `--only-when-pid <benchmark pid>`, so "quiet"
    is measured over the intervals the benchmark actually ran and not around
    them; (b) a gate must be able to REJECT the arm (3 of 36 arms were
    re-run this way, one of them because a foreign compute context appeared);
    (c) the co-tenant costs CUDA more than Vulkan (moge3 CUDA 38.74 -> 34.88 =
    -4.86 ms vs Vulkan 46.40 -> 42.87 = -3.53 ms), so every ratio measured on a
    busy desktop is biased LOW — the historical moge2 1.2237x / moge3 1.2015x
    are ~2-3 % under the clean-GPU 1.2476x / 1.2308x.

85. **A torch reference can be NONDETERMINISTIC run-to-run — repeat it in the
    SAME environment before blaming the environment** (2026-12-13,
    `logs/close_pi4_determinism.log`). The pi4 ref regenerated after the `/tmp`
    wipe differed from the pre-wipe manifest in 93/121 tensors, and the natural
    story was "this box has torch 2.6.0+cu124 while pi4 pins 2.12.1+cu126".
    Building the EXACT environment (torch 2.12.1+cu126 + triton 3.7.1 +
    flex_gemm) did NOT reproduce it either — 108/121 differ. Two regenerations
    in that same exact environment differ from EACH OTHER in **15/121** tensors
    (`ref_f0_iter{0,1,2}_{logdepth,residual}`, `local_points`, `points`), i.e.
    the reference is a random variable: environment accounts for ~93 tensors,
    run-to-run noise for ~15. Consequences: never quote "the ref is wrong
    because of the torch version" without a same-env repeat, and any gate that
    compares cpp against such a ref carries an irreducible noise floor that
    belongs in the threshold discussion, not in a "the ref changed" excuse.

86. **A GPU-quiet arm can still be disturbed — gate on HOST load too, and check
    whether the arm was GPU-bound at all** (2026-12-13). One arm of the clean
    run, `moge2_vulkan_ctrl_r2`, was 20-50 % slow (calls bimodal 38-57 ms, p50
    43.99) while the GPU co-tenant read 0-2 % SM and 0-1 % MEM for every
    interval the benchmark was present. The discriminator is the benchmark's
    OWN pmon line: its SM% peaked at 31 %, so the arm was NOT GPU-bound and the
    disturbance was host-side. The harness now snapshots `/proc/stat` around
    every arm (`hostload.py`, busy cores over the arm) and gates on it, so the
    next run measures this instead of leaving it unexplained. Generalisation: a
    co-tenant gate covers the GPU only; a Vulkan arm is host-heavy
    (command-buffer recording) and a CUDA-graph arm is not, so a host burst is
    asymmetric between the two backends in exactly the same way the GPU
    co-tenant was.

87. **A per-op microbench CANNOT rank which family carries an end-to-end gap —
    it measures a different physical quantity, and the dependency topology
    alone moves it 7.6x** (2026-12-13, RESULTS.md §23). Nine optimisation
    rounds went to families that the in-situ device timestamps now measure as
    Vulkan-FASTER (im2col −0.560 ms, PAD −0.497 ms, cont −0.577 ms) while
    45 % of the real gap sat in ONE shape (MUL_MAT dst={1024,1370}, 120 nodes)
    that no round ever targeted. The judge was the microbench, and it was
    wrong: on the qkv/proj family the SAME binary gives CUDA 7.80 us/node with
    independent copies, 59.11 us/node chained, and 32 us/node in situ — and the
    Vulkan/CUDA ratio flips from 1.417 to 0.877 on the topology alone, while
    the in-situ value is 1.53x. No protocol reproduces in situ, because the
    microbench's per-op time is the kernel's INDEPENDENT THROUGHPUT (n_rep
    concurrent copies amortised over one graph) whereas the in-situ interval is
    the node's OCCUPANCY inside the production dependency graph (kernel time +
    pipeline bubbles + the wait on its predecessors; 4-way concurrency inside
    a block, none across blocks). Pitfall #65's L2 story is real but
    second-order here (≤ 8 %) next to topology (7.6x). Use the microbench only
    to VERIFY a specific kernel change (same protocol, both arms); rank
    families with in-situ device time (`shape_delta.py`).
    Corollary, same bug class as #64 and #58: a source comment that states a
    conclusion from a superseded number keeps steering the next round —
    `tests/vk_ops_bench.cpp` section L still said the encoder linears "are NOT
    the Vulkan gap (0.896x)", the figure #64 overturned two days earlier. When
    a number is superseded, grep the sources for the conclusion it justified.

88. **A tile-size heuristic that only looks at m and n is not a tile-size
    heuristic — it is a bet that the GPU is always full, and it loses exactly
    when the shape is small** (2026-12-13, RESULTS.md §24, ggml patches
    0017/0018). The coopmat1 matmul selector returns the L config (BM=BN=128)
    for every m,n > 64, which for moge2's `MUL_MAT dst={1024,1370}` is
    `ceil(1024/128) x ceil(1370/128)` = 8 x 11 = **88 workgroups on a 128-SM
    part** — 40 SMs idle, and the shape that carries 45 % of the whole
    Vulkan/CUDA gap. The M tile (BM=BN=64, 352 workgroups) runs the SAME nodes
    **1.88x faster** in situ, and the measurement that makes the rule honest is
    the sibling shapes: `dst={4096,1370}` (L grid 352, already full) is 6 %
    SLOWER on the M tile and `dst={21904,128}` (L grid 172) is 36 % slower, so
    the fix is occupancy (`tiles_l < shader_core_count`), NOT "prefer the
    small tile" — the S tile (1376 workgroups, ~4x the shared-memory traffic)
    is a wash. Three more things this shape taught:
    (a) **grouping by dst `ne` hides k** — that family is 96 GEMMs with k=1024
    and 24 with k=4096, and only the second is 2.19x; split them STRUCTURALLY
    (a `{1024,1370}` MUL_MAT whose previous MUL_MAT is the `{4096,1370}` fc1
    output is that block's fc2) before concluding anything about "the shape";
    (b) **split-k is not the same lever** — it also multiplies the workgroup
    count (1.24x on the shape) but loses end to end because the reduce pass
    costs more than the occupancy win; (c) **the B type is not the lever
    either** — halving the activation traffic with an F16 B buys 0.96x, which
    is what a NON-bandwidth-bound kernel looks like.
    And the judge: min-of-N is only an unbiased estimator when the contention
    is the SAME in both arms. Under a co-tenant that varies INSIDE an arm, the
    base arm's per-call spread was 44.68-52.54 ms against 43.28-45.54 ms for the
    new default, so min-of-N picked a lucky quiet call for one arm and a
    typical call for the other and reported 3.1 % where the device total said
    9.7 % and the median said 10.2 %. Report the per-shape in-situ number (it
    has 120 nodes x 20 calls behind it and separated the arms with no overlap)
    and keep the end-to-end number open until a quiet window exists.
    Trap hit while generating the two patches: the temp-index recipe exports
    `GIT_INDEX_FILE=/tmp/pNN.index`, and the agent shell is REUSED across
    commands, so the variable leaks into every later `git` call — `git status`
    in the parent repo then reads the SUBMODULE's index and dies with
    `fatal: unable to read <sha>` (the object lives in the submodule's object
    DB). It looks like a corrupt repo and is not one. Export it inside a
    subshell (`( export ...; ... )`) or `env -u GIT_INDEX_FILE` the next call.
    `scripts/merge_patches_by_backend.sh` runs the temp-index recipe inside
    one script, unsets the variable itself and prints
    `GIT_INDEX_FILE=[<unset>]` as the check.

89. **A node's total device time cannot separate "slow kernel" from "bubble",
    and "do what the fast backend does" is a hypothesis, not a fix** (2026-12-13,
    RESULTS.md §25, ggml patches 0019/0020). Four things this lever taught:
    (a) **Write the extra boundary instead of arguing from the node total.** The
    `FLASH_ATTN_EXT dst={64,16,1370}` node (24 of them, 26 % of the moge2
    Vulkan/CUDA gap, V/C 2.05x) looks like it could be a pipeline bubble or a
    predecessor wait; one extra patch-0016 timestamp written right after the FA
    dispatch (patch 0019, `MAPGGML_VK_FA_TS_SPLIT=1`) splits the interval into
    **169.984 us dispatch + 1.024 us gap** — 99.4 % is the kernel, and the node
    issues exactly ONE dispatch with zero internal syncs and no submit boundary.
    The two halves sum to exactly the patch-0016 interval, so an A/B may enable
    the split in both arms and stay comparable. Without it, "bubble" and "kernel"
    are indistinguishable and the fix gets aimed at the wrong thing.
    (b) **An upstream predicate can exclude exactly the layout the builder
    produces.** `is_dense_kv_cache()` requires `nb[2] == row_size(ne0)`, i.e. the
    transposed `{ne0, ne2, ne1}` KV-cache layout; a contiguous `{HSK, KV, n_head}`
    K/V has `nb[2] = HSK*KV*4` and NEVER satisfies it. Copying it into a new
    condition keeps the new path permanently OFF — and the first A/B then
    compares two identical arms (same md5s, same `k_eff=f32` in the probe print),
    which reads as "no effect" instead of "the code never ran". **Print the
    configuration the arm ACTUALLY ran and check it before reading any A/B**
    (the probe caught this twice in one session: first the predicate, then an
    OR-ed term that left another factor of the same expression untouched).
    (c) **OR-ing a new term into a multi-factor boolean only works if every
    factor is touched.** Adding `use_f16_kv_scratch` to the first and last factor
    of `use_dequant_kv` still left `is_dense_kv_cache(k) && is_dense_kv_cache(v)`
    in the middle, so the whole expression stayed false. Restructure into
    `upstream_condition || new_condition` (keeping the upstream expression
    verbatim as its own variable) instead of editing factors in place.
    (d) **Mirroring the fast backend's structure is a hypothesis.** CUDA converts
    F32 K/V to F16 ONCE into a scratch buffer (`fattn.cu`: `need_f16_K/V` ->
    `ggml_cuda_flash_attn_ext_get_f16_extra_data`); Vulkan decodes F32 K/V inside
    every workgroup, and with `Br=16` that is 86 re-reads per head (965 MB of K/V
    traffic per node = 5.7 TB/s, i.e. on the L2 roofline). Doing the same
    conversion in the Vulkan backend is bit-exact (same f32->f16 rounding the
    shader already applies; all 5 moge2 outputs hash identically) and it is
    **NEGATIVE**: 170.01 -> 197.55 us/node (+16.2 %), +0.66 ms on the whole graph
    and fully explained by the FA shape (the MUL_MAT / CONT / CONV_TRANSPOSE_2D
    control shapes stay flat), because the conversion pass (2 dispatches + a
    barrier, 11.2 MB read + 5.6 MB write per node) costs more than the F16 kernel
    saves. Both the conversion and the kernel live inside the SAME node interval,
    so the per-shape number reports the net honestly. The builder-side
    `ggml_cast` experiment had already reached "end-to-end wash" (pitfall #59); a
    second independent implementation reproducing the verdict is a result, not a
    duplicate.
    (e) **A closed direction ships as an OPT-IN patch, default OFF.** Keep it in
    the stack so the control arm stays reproducible, and prove the default is
    byte-identical to the pre-patch binary (md5 the outputs) — otherwise "default
    OFF" is an assumption. And when the GPU cannot be made quiet, a SAME-SESSION
    arm pair whose control shapes are flat (0.06 % apart here) is still a usable
    direction signal; label it contaminated and never write it as the conclusion.

90. **A gate that was never satisfied is not a result, and re-arming a stopped
    poller destroys its own record** (2026-12-13, RESULTS.md §25.5/§25.9, the
    `vk_fa_lever2` / `vk_mm_lever1` sessions). Five things the quiet-GPU
    acceptance run taught:
    (a) **Stopping a poller to protect another session leaves a hole — re-arm
    it, and archive before you do.** The lever-1 confirm poller was killed at
    14:07 so it could not contaminate the lever-2 acceptance run; that left
    lever 1 at 0/9 arm-rounds with a single `SKIPPED` row. Re-arming is one
    command, but `run_mm_variant.sh` starts with `printf ... > "$TSV"` and
    `: > "$OUT/idle_wait.log"` — it TRUNCATES its own evidence. Move the
    directory aside first (`raw_confirm` -> `raw_confirm_attempt1`) or the
    "the GPU was never quiet in 3600 s" record is gone and the next reader
    cannot tell a re-run from a first run.
    (b) **Read the quiet session for GATE INTEGRITY, not just for numbers.**
    12/12 arm-rounds valid, but 19 attempts ran: 7 were rejected (host busy
    cores 24.99, co-tenant median 6.0 / 17.5 / 8.5 %, one foreign compute
    context twice) and retried. Report the accepted ranges AND the rejected
    attempts — a bare "12/12" hides the fact that the gate is what made the
    number trustworthy.
    (c) **A closed lever changes the gap COMPOSITION — re-derive the ranking in
    the same session, and never let a cross-session delta pose as an
    attribution.** After patch 0018 shipped the §23.1 ranking is stale:
    `FLASH_ATTN_EXT {64,16,1370}` went from 26 % to **50.8 %** of the net device
    gap and `MUL_MAT dst={1024,1370}` from V/C 1.68x to **1.011**, and the
    whole-graph V/C moved with it (1.2243x in §22.11 -> 1.1337x dev / 1.1118x
    prod here). Those are observations of the CURRENT tree; the attribution is
    the same-session `new` vs `old` arm pair, which is exactly what is still
    open.
    (d) **An instrumentation split costs the same order as the thing it
    measures — read the NO-SPLIT arm for the change's own cost.** The
    `f16kv_on_split` arm carries 24 extra patch-0016 boundaries = +24.6 us
    (~1.02 us each) while the gap it measures is 12.288 us (0.512 us/node).
    The split arm is for the dispatch/gap RATIO only.
    (e) **min-of-per-shape-sums is not min-of-whole-graph-total, and the
    precision evidence must come from the same session's outputs.** The FA
    shape's delta (+583.5 us) and the whole-graph device delta (+561 us) differ
    by construction — state which statistic is which instead of "explaining"
    one by the other. And "bit-exact" here was verified over 9 Vulkan
    arm-rounds (3 arms x 3 rounds) + 3 CUDA arm-rounds of the QUIET session's
    own `.bin` outputs; a claim about an earlier session's outputs is not
    evidence for this one.
91. **A global probe knob is not the patch, and a shape predicate can misfire
    on a compute-bound sibling** (2026-12-13, lever 3 = Vulkan MUL_MAT B-type
    F16, `benchmarks/results/vk_mm350k_lever3_2026-12-13/`). Four things the
    screening taught:
    (a) **Measure the patch's OWN arm, never the probe that inspired it.**
    `MAPGGML_VK_MM_BTYPE=1` (patch 0017) forces an F16 B on EVERY mul_mat;
    patch 0021 fires only when `ceil(m/BM) >= 64` AND the saved traffic is
    `>= 32 MiB`, i.e. on four moge2 shapes. Quoting the probe's numbers as the
    patch's would have overstated it — the probe's per-shape deltas and the
    patch's differ because the probe also converts the small-k nodes the rule
    leaves alone. Every patch gets its own control arm
    (`MAPGGML_NO_MM_B_F16`), and the acceptance table is built from THAT arm.
    (b) **Interleave the arms across rounds AND read the controls per round.**
    With 5 interleaved rounds the per-shape minima converged to the quiet run
    within 0.1-6%, which is what makes a contaminated screening usable at all
    (co-tenancy only ADDS latency, so min-of-N converges — do not skip a
    measurement because the GPU is busy, change the statistic). But the arm
    that always ran FIRST in each round never hit the lowest contention level:
    its FLASH_ATTN_EXT control was +5.4% above the others' while the same
    shape was flat in every other arm. An aggregate control table hides that;
    the per-round one shows it.
    (c) **Identical `m*n*k` and identical B/A traffic ratio do NOT imply the
    same verdict.** `{21904,128}` gained 21.3% and `{87616,64}` LOST 3.1%
    under the same rule — same 3.23e9 FLOPs/node, and `{87616,64}` moves MORE
    memory (325 vs 163 MB), yet it already runs at 38.9 TFLOP/s / 1.96 TB/s and
    is therefore compute-bound, so halving B's traffic buys nothing and only
    the extra `to_fp16` dispatch remains (+2..+13 us on each of its 9 k=576
    nodes). No predicate derivable from the shape separates the two, so the
    cost was RECORDED rather than removed by tightening the threshold — tuning
    a threshold until the regression disappears is sample selection, not a fix.
    (d) **A per-node extra dispatch is a real cost, not a rounding error.**
    The conversion the rule adds is a separate dispatch per node; on a shape
    where the traffic saving does not land it is a pure loss. That is why the
    rule also demands `saved_bytes >= 32 MiB` — the saving has to amortize the
    dispatch, not merely exceed the conversion's own bytes.

92. **A shape you cannot reason about from bytes needs a probe, and a new
    shader variant can cost MORE THAN THE MEASUREMENT IS WORTH** (2026-12-13,
    three new probe patches 0022/0023/0024,
    `benchmarks/results/vk_fa_tile_2026-12-13/` +
    `benchmarks/results/vk_mm350k_lever3_2026-12-13/raw_lever13/`). Five
    things this round taught:
    (a) **The patch-0016 dump is not enough to reason about a MUL_MAT.** It
    records the dst shape and the src OP NAMES, not `ne00`. For
    `dst={350464,3}` / `{350464,1}` (V/C 6.01x / 5.94x, the worst in the graph)
    assuming the sibling `{350464,32}`'s `k=576` gives 403.7 MB / 86 us =
    4.7 TB/s, which no DRAM on the device can do — the tell that the assumption
    was wrong. Patch 0024 printed the truth: `ne00=32`, so A is 22.43 MB and
    fits in L2. **When a byte-count derivation contradicts the roofline, the
    derivation is wrong; write the probe instead of reconciling the arithmetic.**
    (b) **A "one workgroup per row" GEMV is launch-rate bound, not bandwidth
    bound.** `ggml_vk_mul_mat_vec_q_f16` sets `groups_x = ne01`, so those two
    nodes launch 350464 workgroups that each read **64 bytes** of A: 309 GB/s
    against a 1008 GB/s peak, versus CUDA's 1.73 TB/s out of L2, i.e.
    0.245 ns/workgroup — the same class of bottleneck as #18. The fix is a
    rows-per-workgroup loop, not a memory-layout change.
    **SUPERSEDED BY #93**: the conclusion (launch-rate bound, fix = rows per
    workgroup) is right and was confirmed by measurement, but the two numbers
    are wrong — `ggml_vk_dispatch_pipeline` divides by `wg_denoms[0]`, which is
    the `NUM_ROWS` spec constant (2 for F16 src0), so the real grid is 175232
    workgroups and the real rate 0.49 ns/workgroup, not 350464 / 0.245 ns.
    (c) **A backend gap can be a STAGING gate on the other side, not a kernel.**
    `CONV_TRANSPOSE_2D {74,74,256}` (V/C 3.74x) is not a slow shader: patch 0023
    showed Vulkan runs it with `src0=f32` while CUDA runs `src0=f16`, and
    `src/vggt_graph.cpp:1325` gates `f16_weight_prefixes()` on
    `be.name.rfind("CUDA", 0) == 0`. That F16 staging is the ONLY reason patch
    0007's k==s==2 4-GEMM path can fire at all (its condition is
    `kernel->type == GGML_TYPE_F16 && stride == 2 && k == stride`). Before
    blaming a kernel, print the operand TYPES on both backends — a dtype
    asymmetry is invisible in the node-time table.
    (d) **A tile space can be closed by a shared-memory limit you can compute
    before you measure.** `nsg=8` (Bc=128) needs 51552 B against the device's
    `maxComputeSharedMemorySize = 49152`, so
    `ggml_vk_flash_attn_coopmat_shmem_support` SILENTLY demotes it to
    `FA_SCALAR` (`path=scalar Br=8 Bc=32`) — an arm that would have looked like
    a 3x regression if the probe print had not been on. Every arm must print
    the path it actually took (#20/#28) or a demotion reads as a result.
    (e) **ggml-vulkan has NO pipeline-cache persistence, so a new
    spec-constant combination is a multi-minute cold-start stall.** The legal
    `nsg=2` FA config (Bc=32, row_split=2, wg=64) never finished compiling in
    9 min 36 s at 101 % CPU with the GPU at 10 %, and it would be paid on every
    cold start. A probe whose arm needs a new pipeline is a probe whose arm may
    never report; check whether the variant already exists in the driver's
    cache before building a screen around it.

93. **`ggml_vk_dispatch_pipeline`'s argument is ELEMENTS, not workgroups — a
    probe that prints the call-site argument lies about the grid by a factor of
    `wg_denoms`** (2026-12-14, patches 0025/0026,
    `benchmarks/results/vk_mmv_rows_2026-12-14/`). **This CORRECTS #92(b).**
    `ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, bufs, pc, elements)`
    computes `wg0 = CEIL_DIV(elements[0], pipeline->wg_denoms[0])` before it
    submits, so a call site that passes `{ne01, ...}` does NOT launch `ne01`
    workgroups. For every dequant `mul_mat_vec` pipeline `wg_denoms[0]` is the
    SAME number as the `NUM_ROWS` spec constant (`mul_mat_vec.comp`
    `constant_id = 1`; `main()` computes `first_row = NUM_ROWS *
    gl_WorkGroupID.x`), which is 2 for an F16 src0. Patch 0024 printed
    `groups_x=350464` and concluded "EXACTLY ONE WORKGROUP PER OUTPUT ROW" and
    "0.245 ns/workgroup"; the grid actually submitted was
    `CEIL_DIV(350464, 2) = 175232` and the real rate 0.49 ns/workgroup. **A
    probe must print `wg_denoms` AND the post-division grid, never the
    argument.** The same trap applies to every op whose dispatch passes an
    element count — read `ggml_vk_dispatch_pipeline` before trusting any
    `groups_*` variable. Three more things this round taught:
    (a) **A launch-rate hypothesis is falsifiable in ONE number.** `rows=1`
    (350464 workgroups) costs EXACTLY 2x `rows=2` (175232): 167.9 vs 86.0 us
    and 166.9 vs 85.0 us on the two target nodes. Halving the workgroup count
    and halving the time is the signature of a launch-bound node; halving it
    and changing nothing means the node was never launch bound. The
    non-launch-bound `{1024,1}` node (k=1024, all 32 lanes of the subgroup
    busy) moved the OTHER way — +1.0 us at rows=8, +3.1 us at rows=16 — which
    is why the lever ships with a SHAPE GATE (`k <= 128 && m >= 16384`) instead
    of a global default. The fleet really does contain non-quantised GEMV nodes
    with `m` as small as 1 (pi3 f32 k=512 m=3, vggt_omega f32 k=1024 m=9,
    moge2 f16 k=1024 m=1), where a blanket bump leaves one or two workgroups
    for 128 SMs.
    (b) **A per-workgroup tuning knob's optimum can depend on a SECOND spec
    constant, through a PRODUCT.** `mul_mat_vec.comp` accumulates into
    `FLOAT_TYPE temp[NUM_COLS][NUM_ROWS]`, so the register cost is
    `NUM_COLS * NUM_ROWS`. Measured: 24 accumulators is free (`num_cols=3`,
    `rows=8` = 71.7 us, identical to `rows=4`'s 12), 48 is not (`num_cols=3`,
    `rows=16` = 98.3 us, +12.3 us). A single "best rows per workgroup" number
    is therefore wrong by construction — the budget is on the product. Sweep
    the knob against the OTHER constant before picking a default.
    (c) **A `snprintf` probe with one argument too few reads past the argument
    list and still looks plausible.** The first 0025 draft passed 7 arguments
    for 8 conversions: `rows_per_wg` printed correctly (it was the first
    conversion after the string) while `wg_denoms` and `dispatched_wg` were
    shifted by one and the last field was stack garbage. It was caught only
    because the printed `wg_denoms=(1,1,175232)` is impossible for a 3-element
    array. **Count conversions against arguments when adding a field to a
    probe, and sanity-check the SHAPE of what it prints, not just that it
    printed something.** A shifted probe is worse than no probe.

94. **Multimodal priors (mapanything / pi3x) have four field-proven traps**
    (2026-12-21, RESULTS §43). (a) Pi3X `depths` is a **z-depth map**
    (`dataset depthmap = depth_along_ray * ray_z`), NOT `depth_along_ray`
    — passing depth_along_ray degraded pointmaps 0.0064 -> 0.077; C++,
    torch wrappers and bench scripts all pass z-depth. (b) The official
    DINOv2 depth backbone's residuals reach ~5e3; Vulkan's fp16 shader
    profile (`device->fp16`) rounds them and diverges catastrophically
    (prior gate final local_points med_rel ~0.95 / conf ~2.0), while
    `GGML_VK_DISABLE_F16=1` (= the F32-accuracy profile) fixes it to ~6e-4
    — the CLI auto-enables the F32 profile for pi3x depth priors, the C API
    rejects `f32_accuracy=0` for that combination, and
    `BackendOptions::vulkan_f32_accuracy` defaults true. (c) MapAnything
    S=16 f16 all-priors DPT 3x3 conv im2col reached 12,237.8 MiB (pool
    15,068.7 MiB -> OOM on 24 GB); `conv_2d_f32` now chunks a conv's batch
    axis when one im2col exceeds 4 GiB (pool -> 7812.1 MiB, per-view outputs
    bit-identical; `MAPGGML_NO_CONV_CHUNK` restores the old graph). (d) The
    mapanything output contract follows the official pi3-family contract
    (`.local_points.bin` = metric `pts3d_cam`, `.depth.bin` = camera-z; unit
    rays live in `.ray_directions.bin`); parsers that still read
    `.local_points.bin` as unit rays are stale, and a comparison must use
    z-depth on BOTH sides (comparing a depth_along_ray tensor against a
    z-depth reference once gave a bogus AbsRel 0.077 vs the true 0.0186).

95. **MoGe-3 Stage B/C sparse refiner: four field-proven traps** (2026-12-22,
    `MoGe-3_EVALUATION.md` sixth status update). (a) **Do NOT inherit pi4's
    hard 1024-bin z-domain cap**: at the official `resolution_level=9`
    (3600 base tokens) the points-head resolution is 960x960 (~921k voxels)
    and real frames have z spans > 1024 (a 1042-bin span aborted the official
    ETH3D subset with `refiner z span 1042 exceeds the 1024-bin table cap`).
    Size the host direct-address tables to the actual span (`r_da_pitch`
    growth) and grow the CUDA device `da_slot` allocation to the zdom needed
    (host computes the exact nearbyintf(logz*256) extremes before the kernels
    - no >1024 constant); official validation must include the 960-class
    head resolutions. (b) **Pool `mean` divides by the per-cell contributor
    count** (flex_gemm `index_segment_reduce(mean)` = segment length, min 1 /
    max 8), NOT by 8 and NOT by a count shared across levels. Pi4's host
    `pool_cnt` and its CUDA/Vulkan device fill kernels replicate a single
    shared `pool_cnt` overwrite quirk; reusing the device fill blindly gives
    wrong `pool_inv` for MoGe-3. The MoGe host path computes counts per level
    from the 8 member probes; on the CUDA device path 0002-ggml-cuda.patch now
    carries optional `pool_cnt_lvl[4]` (NULL = pi4's legacy shared behavior,
    byte-identical; non-NULL = true per-level counts) and the MoGe refiner's
    device and host index paths were verified BIT-IDENTICAL to each other and
    to the official torch refiner (rel 3e-4, corr 1.000000 when fed identical
    head/feature/logz inputs). (c) **The refiner-only residual gate is
    evaluated on a voxelized input**, so a tier's Stage-A logz difference
    within its own floor flips z-bin boundaries and moves small residual
    clusters (step3 corr 0.93-0.99 on GPU tiers vs 0.9998 on CPU f16) even
    though the refiner graph itself is exact on identical inputs. Calibrate
    the refiner `logz` and `out_logz` floors on the measured worst-cell x1.5
    across all shipped cells (and verify the wrong arms still fail: step1 vs
    step3 corr 0.4457 / med_rel 0.1258; no-op ratio 0), never against a
    guessed constant. (d) **The flex_gemm Triton shim must be installed in
    the official-harness torch process too** (not only in the spy):
    `scripts/moge_official_torch_refiner.py` imports
    `moge_flexgemm_shim` before `baselines.moge` -> `moge.model.v3`, and the
    gate ref regeneration uses a CUDA torch + flex_gemm interpreter even when
    `MAPGGML_REF_DEVICE=cpu` (the torch refiner cannot run on CPU).

## 5. Debugging methodology (proven localization chain)

```
a known-good model (same builder code) as the calibration control ->
f32/f16 gguf md5 discrimination (identical = the converter silently
degraded) -> official-module replay (feed the captured inputs through the
official implementation) -> identity probes (rope (0,0) rows kr==kn etc.)
-> per-operator dumps (layout first, §0-4)
```

GPU resources: when running torch and then the cpp CLI inside one process,
you must `del model; gc.collect(); torch.cuda.empty_cache()`, otherwise the
cpp side's cudaMalloc OOM gets misread as a porting bug. Never run
latency/benchmark measurements concurrently with builds or other GPU/CPU
loads — a concurrent full-core build once contaminated the CPU rows by 42%.

## 6. Gating and measurement principles

- A gate threshold = that model's own noise floor x margin, not a
  cross-model constant (pi3x's floor is 0.015: flash_attn_ext's K/V are
  always f16, so the f16 and f32 weight floors coincide; record q5_K's
  degradation factor honestly and recommend a quant).
- A FAIL is closed by fixing the cause, never by re-calibrating the
  threshold upward (pitfall #45: the three 2026-11-27 CPU quant-tier
  FAILs were ggml-cpu activation quantization; the CPU encoder dequant
  staging fixed them with the thresholds untouched). The gate log must
  record every cell after a fix, including cells that moved toward a
  threshold, and the document must name the tightest margins.
- **The ggml CPU default thread count = GGML_DEFAULT_N_THREADS == 4**! The
  CLI now defaults to `hardware_concurrency` (override with `--threads`;
  thread-count independence verified bit-exactly). Confirm the thread count
  before any CPU comparison (pi3x once yielded the wrong conclusion "torch
  CPU is faster"; after the correction cpp is ahead 1.15-1.35x).
- Latency measurement: CLI `--timing --warmup N --repeats M` (in-process
  steady state + CUDA graph replay); wrap the torch side in
  `torch.cuda.synchronize()`; declare fp32-faithful or TF32 (`--tf32`).
  The timing JSON is a compact format that changes fields with the repeats
  mode — grab one raw output before writing a parser.
- Speed comparisons must have exclusive GPU/CPU (staggered queues + done
  files). A shared desktop GPU counts as load even with NO compute apps:
  gnome-shell/chrome/Xorg compositors showed 12-80% util and inflated pi4
  P50 by ~15% (432 exclusive vs 487-498 loaded), faking an optimization
  regression. Check `nvidia-smi pmon` first; if load is unavoidable, run
  the A/B under the SAME load (rebuild the control binary from its patch
  blob, verify with git hash-object) and archive loaded-day numbers
  separately with the condition noted.
- An A/B is only valid on a tier where the lever actually FIRES. pi4's
  "staged F16 is neutral on Vulkan" (−0.3%) was measured on the default
  path, which has NO island on Vulkan (0 staged weights): both arms ran
  identical code and the delta was desktop noise; the valid `--f16-act`
  measurement gave −0.6% against +81 ms of load. Before measuring,
  confirm the lever engaged BEHAVIORALLY (a log line / counter that only
  the active arm emits, an md5 that changes when it is toggled), not by
  reading the code. Related: never issue a source edit and a build in the
  same parallel batch — build-vulkan compiled the file 2 s before the
  edit landed (object mtime < source mtime) and "succeeded" with the OLD
  code; build in a separate step and check object mtime > source mtime.
- Compare an md5 only under the protocol it was recorded with. pi4's
  graph B capacity follows the iteration history, so warmup 3 / repeats 10
  (`md5run.sh`) and warmup 1 / repeats 2 (`md5all.sh`) give DIFFERENT
  digests for the same binary on CUDA (another cuBLAS kernel at another
  capacity); lev23's first check read "both arms equal but neither equals the
  baseline" as a regression until the protocol was matched.

## 7. Chart and document pipeline (one set per model, into charts/<model>/)

```
latency json(s) + torch baseline json ─┐
gate matrix log ───────────────────────┼─> scripts/plot_charts_model.py --arch <a>
torch/cpp f16 output dumps ────────────┘     -> e2e_latency_bar / pose_error_heatmap
                                             / quant_pareto_3d / parity_scatter
                                             / gate_summary.json
real-scene window (courtyard [5,0]) ───> scripts/compare_reconstruction_{pi3x,vggt}.py
                                             -> recon_{depth,pointcloud,metrics}_comparison.png
                                             + recon_comparison.md
all of the above ──────────────────────> charts/<model>/<model>_report.md (illustrated)
```

## 8. Integrated models and current status (accuracy 2026-11-27 — mapanything latency 2026-11-28; **gate re-run 2026-12-15: 69/69 PASS on the shipped ggml 0.27.0 binaries** — 63/63 on 2026-12-08 with moge2, 69/69 on 2026-12-09 with moge3, thresholds recalibrated 2026-12-10 for moge2/moge3 after Vulkan NV_coopmat2 became default-off; per-row gate text keeps the dated calibration session; per-lever history of pi4 in its row)

> **2026-12-21 multimodal update**: the rows below keep their dated
> calibration sessions. The fleet default arm now feeds mapanything / pi3x
> ALL available official ETH3D GT priors natively in C++ (oracle priors;
> images-only ablation retained): mapanything AUC@5 98.3 / ATE 0.0092 /
> pointmaps 0.0489 / depth 0.0433 / metric scale 0.0357; pi3x AUC@5 88.5 /
> ATE 0.0043 / pointmaps 0.0117 / depth 0.0062 (official PyTorch matches
> within 0.01-2.5% / 0.05-1.9%). Two-sided prior parity gate **18/18 PASS**
> (`scripts/test_multimodal_parity.py`, log
> `benchmarks/results/fleet/multimodal_parity_2026-12-21.txt`); the
> multimodal GGUFs also pass the images-only gate matrix **9/9 PASS each**
> (`benchmarks/results/{mapanything,pi3x}/gate_matrix_2026-12-21.txt`).
> Current GGUF sizes: mapanything 2.64/1.58/1.15 GB (f16/q8_0/q5_K), pi3x
> 2.78/1.53/1.20 GB (f16/q8_0/q6_K). Details: RESULTS §43, MODEL_CARDS
> §1.2b, `benchmarks/results/fleet/README.md`.
>
> **2026-12-22 MoGe-3 Stage B/C update**: the moge3 row below describes the
> Stage-A (`refine_steps=0`) tier. The shipped moge3 GGUFs (f16 0.79 GB, q8_0
> 0.47 GB; 700 tensors, `has_refiner=true`, `refine_steps=3`) now include the
> 3-step Sparse3DUNet refiner: gate **6/6 PASS** including per-step refiner-only
> rows (`gate_matrix_moge3_2026-12-22.txt`; calibration
> `gate_moge3_refiner_calibration_2026-12-22.txt`); same-session speed CUDA
> 91.7 ms f16 / 89.0 ms q8_0 vs 137.65 ms official torch 3-step (**1.50x /
> 1.55x**), Vulkan 179.9 / 178.2 ms, CPU 5.18 / 5.45 s; official ETH3D subset10
> two-sided parity (f16 worst |delta| 0.00688, 32 rows) + 5 native-aspect
> reconstruction comparisons re-run with refine_steps=3 on both sides. Details:
> `MoGe-3_EVALUATION.md` sixth status update, `models/MODEL_CARDS.md` §3.11,
> `benchmarks/results/moge3/{refiner_speed,official_refiner_eth3d_s10}_2026-12-22.txt`.

| Model | gate | official bench | paper protocol | recon/charts | speed vs official |
|---|---|---|---|---|---|
| vggt-omega | 9/9 (2026-11-28, f16/q8_0/q6_K x 3 backends on the teaser frames; q8_0 CPU depth 0.01707 FAIL -> 0.00544 after the CPU encoder dequant staging, thresholds untouched, pitfall #45; q6_K CPU depth 0.02623 < 0.035) + 256-text (cos 1.0); f32 GGUF retired 11-28 | ✅ 130 sets (2026-11-27: AUC@5 78.31 vs official 79.53; 13-set 512/416/256-text matrix re-run, `results/eval_eth3d_matrix.md`) | — (no paper protocol) | ✅ (2026-11-27) | CUDA q8_0 0.88x (strong official baseline; shared desktop load) |
| vggt-1b | 6/6 (f16/q8_0 x 3 backends, 2026-11-28; q8_0 CPU depth 0.01852 vs thr 0.022 = the tightest fleet margin) (+points output); q5_K retired 11-28 (best pointmaps/ATE by 0.02%/6% over f16, worst depth/AUC@5/rotation); q6_K removed 10-01 | ✅ 130 sets (518x336 since 2026-11-27; the 09-20 f16 table was 512x336) | — | ✅ (2026-11-27) | CUDA q8_0 1.63x / Vulkan 1.46x |
| pi3 | 9/9 (f16/q8_0/q5_K, 2026-11-28; q5_K = best pointmaps/ATE/rotation; q5_K CPU local_points 0.07286 FAIL -> 0.05739 after the CPU encoder dequant staging, 4% under the unchanged 0.06 threshold; q6_K removed 10-01) | ✅ 130 sets (518x336 since 2026-11-27, was 518x392) | ✅ 13 scenes pinned (09-24) | ✅ (2026-11-27) | CUDA q8_0 2.06x / Vulkan 2.00x / CPU f16 1.50x (11-28) |
| pi3x | 9/9 (f16/q8_0/q6_K, 2026-11-28; q6_K CPU local_points 0.08182 FAIL -> 0.01886 after the CPU encoder dequant staging, thresholds untouched; q5_K removed 10-01) | ✅ 130 sets (torch column == 10-06 to 1e-6) | ✅ 13 scenes <= 0.0021 (09-22) | ✅ (2026-11-27) | CUDA q8_0 1.39x / Vulkan 1.16x / CPU 1.39x (q8_0, 11-28) |
| pi4 | 6/6 shipped (f16/q8_0; the 2026-11-28 re-gate log reads 9/9 incl. the three f32 cells of the tier retired later that day: only the q8_0 CPU cell moved, pose16 0.01287 -> 0.00750 / lp 0.01306 -> 0.00665 / scale 0.01556 -> 0.00501, the other 8 cells identical to the lev24 archive; **K tier stops at q8_0** — q6_K metric-scale rel 0.12, removed 11-21) + tracking gate 9/9 (tracks/vis/conf/dynamic_mask/tracks_3d, 11-22; geometry bit-exact under --tracking) + f16act tier 3/3; vk16 re-gate kart 9/9 + teaser 9/9 + f16act 3/3 (11-23, outputs BIT-EXACT); p0008 + lev4 re-gate kart 9/9+6/6 + teaser 9/9+6/6 (11-23); lev5 conv16 re-gate kart 9/9+6/6 + teaser 9/9+6/6 = 30/30 (11-23); lev6 GPU-idx re-gate kart 9/9+6/6 = 15/15 (11-24, GPU vs host outputs BIT-EXACT); lev7 tc-submconv re-gate kart 9/9+6/6 = 15/15 (11-24, patch 0010, f16act tier keeps scalar order); lev8 dec16 re-gate kart 9/9+6/6 + teaser 9/9+6/6 = 30/30 (11-24, builder-only, f32 weight tier keeps F32 decoder); lev9 ph16 re-gate kart 9/9+6/6 + teaser 9/9+6/6 = 30/30 (11-24, builder-only, scoped a_ph16 flag); lev10 GN-mb+im2col-f16-src re-gate kart 9/9+6/6 + teaser 9/9+6/6 = 30/30 + pi3x shared 8/9 known frame-sensitive (11-25, patch 0011, f16-only GN multi-block + im2col F16-src, f32 legacy untouched); lev11 encoder-F16-island default-on re-gate kart 9/9+6/6 + teaser 9/9+6/6 = 30/30 but PERF NET NEGATIVE, REVERTED (11-25, builder-only, §5.17); lev12-B Vulkan GET_ROWS vec fleet gate 16/19 (3 FAILs bit-identical under MAPGGML_NO_GET_ROWS_VEC = pre-existing threshold drift, ZERO 0012 effect) + pi4 f16act 6/6 (11-24, patch 0012); lev12-D enc16 default-on re-gate kart 9/9+6/6 + teaser 9/9+6/6 = 30/30 (11-24, builder-only, lev11 verdict REVERSED — churn premise falsified by GB_TRACE, §5.18); lev13 Vulkan series re-gates 30/30 EACH (11-25: vk-1 GN tree builder-only, vk-2 patch 0013 ph16/i2c16 Vulkan f16act tier BIT-EXACT, vk-4 patch 0014 conv0 device idx 7/7 outputs bit-exact); lev14-vk5 patch 0015 subgroup-per-row NORM re-gate kart 9/9+6/6 + teaser 9/9+6/6 = 30/30 + fleet Vulkan 18/18 (precise double-pin on norm.comp+norm_subgroup.comp; vggt/omega borderline depth thresholds recalibrated to measured LCG-frame floors, 11-25); lev21/lev22 re-gate 9/9 + f16act tier 6/6 + fleet Vulkan 21/21 (11-27, outputs BIT-EXACT: 9 md5s incl. the opt-in VK f16act tier + 13 CUDA --tracking files); Vulkan staged-F16 turned OFF (CUDA only) re-gate 9/9 + f16act 6/6 + fleet VK 21/21 (11-27); lev23 refiner aug-concat -> cpy re-gate 9/9 + f16act 6/6 (11-27, builder-only CUDA, bit-exact); lev24 refiner pool-fuse + tc-bias re-gate 9/9 + f16act 6/6 (11-27, patch 0003, CUDA-only, outputs BIT-EXACT incl. 14 tracking files, Vulkan binary md5 unchanged) | ✅ 130 sets (2026-11-27: cpp f16 within 1% of torch on depth / pointmaps / ATE; the metric_scale +2.8% is the official bf16 autocast's own offset; viewer scene.json structurally == example.py) | — (official protocol) | ✅ | CUDA f16 geometry ~203 ms loaded-day (lev12-D enc16 default-on 5-round A/B 214.9->203.0 = -11.9 ms, 0.945x, §5.18; lev10 same-load A/B 260.5->247.6 = -12.9 ms, 1.052x; lev9 229.2->223.3 = -5.9 ms, 1.027x; lev8 244.8->228.8 = -16 ms, 1.07x; lev7 loaded-day 317->267 = -50 ms, 1.19x) / Vulkan ~293 ms stable-loaded-day (lev14-vk5 patch 0015 subgroup NORM geo -21.1/trk -22.8 ms 3/3 stable rounds r4-r6; lev13 series 472.6->320: vk-1 GN tree -55.4 geo/-70.0 trk builder-only + vk-2 patch 0013 phead F16 island -22.6/-20.3 + vk-4 patch 0014 conv0 device idx -23.0/-23.2, each 3/3 rounds; vk-3 encoder island FLAT -0.3 NOT shipped — Vulkan GEMMs ALREADY f16 via NV_coopmat2, lev14 survey falsified the F32 premise; lev12-B GET_ROWS vec -35.2/-41.6, patch 0012) = 0.63x vs torch 183.7 ms (was 0.076x; phase-2 fused submconv + typed-f16 getrows + v8 occupancy split + host/zdom compression + vk16 + p0008 phead GN-f16 island + batched-async upload + lev5 phead conv16 im2col-F16 + lev6 GPU-side refiner index build (patch 0009, host floor ~74 ms eliminated, upload→0, §5.12) + lev7 tensor-core fused gather+GEMM (patch 0010, mma.m16n8k16 warp-autonomous cp.async + split-K, lvl0 12.9x/lvl1 4.0x/lvl2 1.68x microbench, deep lvl3/4 honest negative keep cuBLAS, §5.13) + lev8 geometry-decoder F16 island (builder-only, s=1 probe-verified, qk_norm/grid-rope/TimeGates f16, CUDA f16/q8_0 tiers, stage1 -13 ms, §5.14) + lev9 phead F16 island (builder-only, s=1 probe max 11.55, scoped a_ph16 flag, im2col-boundary casts, stage2 -6 ms, §5.15) + lev10 GN multi-block f16 + im2col F16-src (patch 0011, f16-only GN mb 29x microbench 1824->62.8us, im2col 5/5 BIT-EXACT, f32 legacy untouched so no other-model re-gate, stage2 -24 ms, §5.16) + lev11 encoder F16 island default-on NET NEGATIVE, REVERTED (builder-only, stage1 -5 ms but f16 depth perturbation spreads refiner voxels -> graph B rebuilds every iter + bigger submconv, same-load A/B geometry +59.79 ms 0.80x / tracking +53.75 ms 0.93x, enc16 = f16a() restored stays opt-in, §5.17) + lev12-B Vulkan GET_ROWS vec (patch 0012, narrow-row lane waste 32/512 -> flat 16B uvec4 mapping, f16 lvl0 microbench 2.26x bit-exact, production GET_ROWS 116.2->77.6 ms, §5.18) + lev12-D enc16 default-on REVERSAL (monotonic gb_caps already fixed the lev11 churn — GB_TRACE one rebuild both scenes, stage3 flat, geo -11.9 ms, MAPGGML_NO_ENC16 ctrl, §5.18); lev12-A deep tc co-split grid.z and lev12-C phead fused implicit-gemm HONEST NEGATIVES at microbench (0.50x/0.86x and 0.35x, no production change, lev12_cosplit/ + lev12_phead_fused/); Vulkan fused-submconv prototyped and REVERTED — scalar FMA 3x slower than coopmat im2col, p0007_negative/; remaining gap = Vulkan host idx ~43 + upload ~27 = ~70 ms floor (pooled levels 1-4 still host-built; full GPU hashmap port planned S1-S5 in lev14_gap1_plan/, the hashmap-free conv0 slice shipped as 0014) + refiner im2col GEMM 62.8 ms at 22-60 TFLOPS (lev12-C falsified fused implicit-gemm) + small-op dispatch tax ~49 ms (lev14 survey per-op profile; backbone F32-coopmat premise FALSIFIED — NV_coopmat2 f16 already active, Gap2 closed) + phead finest-conv compute bound, see pi4_report.md §5.5-5.20; **lev15–lev20 (11-26/27, `benchmarks/results/pi4/lev14_gap1_plan/README.md` §5): Vulkan host index gap closed (patches 0016-0020, device bins/pool/fill + coopmat2 fused submconv), CUDA 210 -> ~159 ms and Vulkan 272 -> ~152 ms quiet (same-binary dg A/B); same-scene interleaved x3 with persistent desktop load: torch fp32 187-189 / CUDA 183 / Vulkan 171 ms = CUDA 1.02x, Vulkan 1.09x FASTER than official, parity reached — official bench re-run 11-27 keeps depth/pointmaps/ATE within 0.4% of torch; the remaining metric_scale +2.8% is the official bf16 autocast's OWN offset (cpp == torch fp32 raw msf to 0.09%, `lev20_devglue/README.md` §6.1, AGENTS #43); lev21/lev22 (11-27, `benchmarks/results/pi4/lev21_fastpath/`, bit-exact, AGENTS #44): refiner epilogue into graph B (Vulkan glue 5.77->1.48 ms/frame), load-time staged F16 island weights + patch 0022 cuBLAS direct F16 dst (CUDA e2e 165.6->150.7 ms = -9.0%, stage1 -22%; staged F16 is CUDA-ONLY: on Vulkan it fires only under --f16-act, -0.6% for +81 ms load, turned off 11-27 — the earlier 'neutral on Vulkan' A/B was an EMPTY test on the default path, which has no island, §6), patch 0021 Vulkan refiner sync-point merge (host_idx 3.98->2.04 ms); largest remaining stage = refiner 64 ms**; lev24 (11-27, `benchmarks/results/pi4/lev24_pool_fuse/`, patch 0003, bit-exact): one fused CUDA kernel replaces the refiner's 8x get_rows + 7x add per pool layer (graph B 360->280 nodes) and the tc submconv adds its bias in the epilogue — same-binary interleaved A/B CUDA f16 stage3 68.6->63.3 ms (-5.3 ~ -6.0), e2e 162.0->156.3 ms (-3.5 ~ -4.7%); bias fold is wall-clock neutral (-0.15 +- 0.79 ms) and kept for fewer nodes; the 11-27 bench_latency row is CUDA f16 171.5 ms / Vulkan 189.9 ms (same-load interleaved vs torch 183.7 ms = CUDA 1.07x, Vulkan 0.97x; CPU f16 14.6 s re-measured 11-28, `models/MODEL_CARDS.md` §1.1)** |
| mapanything | 9/9 (f16/q8_0/q5_K x 3 backends, 2026-11-28; q8_0 CPU depth 0.00128 -> 0.00778 with the CPU encoder dequant staging, thr 0.03; q5_K CPU pose_raw 0.00746 / depth 0.05029 / pts3d 0.04564, thr 0.06 / 0.06 / 0.12, a separate 3/3 run appended to the 11-28 log); q6_K retired 11-28 (best on no headline metric of the 11-27 130-set table), q5_K re-added 11-28 as a size tier (0.90 GB = 68% of q8_0; weakest shipped tier on 5 of 6 headline metrics) | ✅ 130 sets (torch column == 10-06 bit-exactly) | — (the official protocol IS its paper protocol) | ✅ (2026-11-27) | CUDA q8_0 1.91x / Vulkan 1.30x / CPU 1.11x (q8_0; all three backends re-measured 11-28 in a heavier shared-load session, f16 control +12% / +23% / +4% vs the fleet rows — compare within the model) |
| dust3r | 9/9 (f16/q8_0/q6_K, 2026-11-28; q6_K CPU lp 0.03234 -> 0.01314 with the CPU encoder dequant staging; f32 GGUF retired 11-28; q5_K removed 10-01, dominated by q6_K) | ✅ 130 sets (pose via closed-form Procrustes) | — (the official protocol is its protocol) | ✅ (2026-11-27) | CUDA q8_0 1.71x / Vulkan 1.73x / CPU 1.35x (q8_0, 11-28) |
| moge2 | 6/6 (f16/q8_0 x 3 backends, 2026-12-11 after patch 0011 + the CPU conv-tail reshape; log `results/gate_matrix_moge_vk0011_final_2026-12-11.log`, 12/12 PASS, and `diff` against `gate_matrix_moge_vk0010c_final_2026-12-10.log` is **0 lines**, so both CPU levers are bit-exact at MODEL level. Re-run 2026-12-12 after the final rebuild of all three build dirs: `results/gate_matrix_moge_vk0011_final_2026-12-12.log`, 12/12 PASS, md5-identical to both previous logs. Re-run 2026-12-12 after **ggml patch 0013** (CPU conv_transpose k==s==2 as ONE tinyBLAS GEMM): `results/gate_matrix_moge_vk0013_final_2026-12-12.log`, **12/12 PASS**, no threshold touched; `diff` vs the vk0012 log is 13 lines = one nohup banner + three CPU cells moving in the LAST printed digit (moge2 q8_0 CPU intrinsics fx/fy 1.2058380 -> 1.2058381), **every med_rel unchanged**, CUDA/Vulkan cells byte-identical. Unlike 0010/0011, patch 0013 is **NOT bit-exact** (rounding level, pitfall #70-#72). The 2026-12-10c run is the same 12/12 with patch 0010 + the Vulkan F16-native staging with FP32 accumulate; an arm WITHOUT the FP32 accumulate FAILED 4 metrics on moge3 f16 Vulkan — pitfall #60). **Re-gated 2026-12-12 on the SHIPPED ggml 0.27.0 binaries: 12/12 PASS** (`results/ggml_upgrade_0270/gate_shipped_fleet_0270.log`, fleet 69/69), split per arch into `results/moge2/gate_matrix_moge2_2026-12-12_0270.txt`; `diff` vs 12-10c = two CPU intrinsics cells moving in the LAST printed digit (1.2025533 -> 1.2025535, 1.2058380 -> 1.2058381), every med_rel unchanged, CUDA/Vulkan cells byte-identical | ✅ 10 benchmarks / 7500 images, two-sided (RESULTS.md §12.2) | — (the official MoGe harness IS its protocol) | ✅ (2026-12-10) | CUDA f16 1.481x / Vulkan f16 1.225x (same-load interleaved, 12-10c) / CPU f16 **0.718x** (torch + cpp shipped + cpp pre-round in ONE session, matched warmup/repeats, 12-11 — **NOT updated after patch 0013**: the torch arm was NOT re-measured, so the two-sided CPU ratio has no patch-0013 value yet; the missing measurement is a matched-protocol torch-vs-cpp re-run on the 0013 binaries). cpp CPU latency after patch 0013 (12-12, min over 2 clock-gated rounds): f16 **2142.45** / q8_0 **2142.35** ms vs vk0011 2237.64 / 2213.81 = **1.0444x / 1.0334x**; same-binary A/B 1.0407x. Vulkan/CUDA is still **1.188x** on the vk0011 final binaries — NOT parity, NOT attributed; this round's GPU rows were NOT re-measured because an unnamed co-tenant pinned the SM clock to 405-480 of 3105 MHz, which the repo's own `clk*2 >= maxclk` predicate refuses (RESULTS.md §21.7). **SUPERSEDED 2026-12-12 by the shipped ggml 0.27.0 measurement**: CUDA f16 **1.5063x** / Vulkan f16 **1.2310x** / CUDA q8_0 **1.6094x** / Vulkan q8_0 **1.2645x** vs the official pytorch-cuda arm (torch fp32 **50.10 ms**) — ONE alternating session, arm order rotated every round, min-of-30 per arm per round then min over 3 rounds, SM clock 2730/3105 MHz sampled after every arm, spread ≤ 2.28% (`results/moge_gpu_ab_shipped_2q_2026-12-12/`); an independent f16-only replicate session gives 1.4850x / 1.2183x (torch 49.51 ms), i.e. the two sessions agree within 1.5%. CPU f16 **0.726x** on the same 0.27.0 binaries (matched one-session 3-arm, torch 1551.05 vs cpp 2136.84 ms, `results/ggml_upgrade_0270/cpu_matched3_0270_2026-12-12.txt`); a SECOND same-session CPU run the same day (warmup 5 / repeats 30, 2 rounds, `results/moge_cpu_ab_shipped_2026-12-12/`) gives **0.7587x** f16 / 0.7616x q8_0 (torch 1570.33 vs cpp 2069.79 / 2061.82 ms) — same verdict, ~4% apart, which is the CPU floor moving with the box's thermal state. The clock-gated GPU session this row was waiting for HAS happened, and §19.6's per-node GPU attribution was MEASURED 2026-12-12 (same LD_PRELOAD method on BOTH backends, one clock-gated session, `results/gpu_node_attrib_2026-12-12/`): production CUDA 33.14 / Vulkan 40.57 ms = **1.2243x**, per-node profiled 35.20 / 65.00 ms with measured method inflation 1.0622x / 1.6021x (pitfall #75) — family table in RESULTS.md §22.11. The **production** gap's family composition stays **未归因**: the method inflates the two backends asymmetrically, so the profiled gap (+29.80 ms) is 4.0x the production gap (+7.43 ms), and closing it needs GPU-side timestamps (CUDA events / Vulkan query pool) = a ggml patch. CPU per-node families re-anchored post-0.27.0 on moge3 (§22.12): logger total 2659.54 -> **2350.22 ms**, of which patch 0013 is **116.34 ms** (same-session control arm); 2026-12-15 fleet re-gate 69/69 PASS (`results/moge2/gate_matrix_moge2_2026-12-15.txt`; CUDA/Vulkan byte-identical to 12-12, CPU last digits only); CPU f16/q8_0 2026-12-15 matched session **1.31x / 1.30x** vs official torch (1212.0 / 1217.9 vs 1583.7 ms, RESULTS §41.3) — supersedes the 0.7x rows above |
| moge3 | 6/6 (same matrix and same logs as moge2, 2026-12-11, the 2026-12-12 re-run after the final rebuild, and the 2026-12-12 re-run after **ggml patch 0013** — 12/12 PASS, three CPU cells moved in the last printed digit, every med_rel unchanged, CUDA/Vulkan byte-identical; the Stage-A refine_steps=0 tier is the shipped one and the builder now REFUSES a refiner-capable GGUF instead of silently running the un-refined graph, RESULTS.md §17). **Re-gated 2026-12-12 on the SHIPPED ggml 0.27.0 binaries: 6/6 PASS** (`results/moge3/gate_matrix_moge3_2026-12-12_0270.txt`, cut from `results/ggml_upgrade_0270/gate_shipped_fleet_0270.log`, fleet 69/69) | ✅ 8 benchmarks / 5462 images, two-sided (RESULTS.md §14.1) | — | ✅ (2026-12-10) | CUDA f16 1.353x / Vulkan f16 1.139x (same-load interleaved, 12-10c) / CPU f16 **0.685x** (same one-session 3-arm protocol as moge2, 12-11 — **NOT updated after patch 0013**, torch arm not re-measured). cpp CPU latency after patch 0013 (12-12): f16 **2380.94** / q8_0 **2382.27** ms vs vk0011 2472.42 / 2489.10 = **1.0384x / 1.0448x**; same-binary A/B 1.0476x. Vulkan/CUDA is still **1.189x** on the vk0011 final binaries — NOT parity, NOT attributed (pitfall #66); the round's GPU rows were NOT installed (SM clock 405-480 of 3105 MHz, RESULTS.md §21.7). **SUPERSEDED 2026-12-12 by the shipped ggml 0.27.0 measurement**: CUDA f16 **1.3901x** / Vulkan f16 **1.1570x** / CUDA q8_0 **1.4765x** / Vulkan q8_0 **1.1847x** vs the official pytorch-cuda arm (torch fp32 **53.95 ms**), the same session as moge2; f16-only replicate 1.3690x / 1.1399x (torch 53.13 ms). CPU f16 **0.705x** on the same 0.27.0 binaries (torch 1676.36 vs cpp 2377.82 ms); the second same-session run gives **0.7418x** f16 / 0.7404x q8_0 (torch 1695.88 vs cpp 2286.16 / 2290.36 ms, `results/moge_cpu_ab_shipped_2026-12-12/`). Vulkan/CUDA gap now **1.2015x** = 46.63 vs 38.81 ms in the §22.9 session; the §19.6 per-node GPU attribution was MEASURED 2026-12-12 (same method on both backends, one clock-gated session, `results/gpu_node_attrib_2026-12-12/`): production CUDA 38.74 / Vulkan 46.40 ms = **1.1977x**, per-node profiled 40.34 / 72.23 ms, method inflation **1.0413x / 1.5566x**, per-submitted-node overhead 1.52 / 24.55 us — RESULTS.md §22.11. The PRODUCTION gap's family composition is **未归因** (pitfall #75; needs GPU-side timestamps = a ggml patch). The post-0.27.0 CPU per-node re-anchor (§22.12) is this model's: logger total 2659.54 -> 2350.22 ms, CONV_TRANSPOSE_2D 170.50 -> 49.57 ms (patch 0013 = 103.85 ms of it, same-session arm), new two-sided gaps conv +322.08 / linears +168.37 / ADD +105.56 / UNARY +77.78 ms; 2026-12-15 fleet re-gate 69/69 PASS (`results/moge3/gate_matrix_moge3_2026-12-15.txt`; CUDA/Vulkan byte-identical to 12-12, CPU last digits only); CPU f16/q8_0 2026-12-15 matched session **1.28x / 1.28x** vs official torch (1365.7 / 1369.6 vs 1748.1 ms, RESULTS §41.3) — supersedes the 0.7x rows above |

Model selection: vggt-omega is the images-only accuracy default; in the
2026-12-21 all-priors default arm pi3x leads dense geometry (pointmaps
0.0117 / depth 0.0062) and mapanything leads AUC@5 98.3 / ATE 0.0092 /
metric scale 0.0357; dust3r for resource-constrained devices or
throughput. See the guide at the top of `run_mapggml.sh`.
