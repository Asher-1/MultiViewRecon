# MoGe-3 integration — evaluation (no code written)

> **STATUS UPDATE (2026-12-08, later the same day): Stage A is DONE and
> shipped.** `convert_moge3_to_gguf.py` + `MoGe3Impl` + the normal head +
> `.normal.bin` are in, the GGUFs are on HuggingFace, and the gate is **6/6
> PASS** (fleet **69/69**). Everything below is the ORIGINAL pre-implementation
> evaluation, kept as written so the reasoning that led to the staging is
> auditable. What changed relative to it:
>
> - §8 item 4 (**checkpoint layout**) is RESOLVED: the v3 `model.pt` has no
>   `remap_output` key at all (v3 hard-codes `'exp'` and does not accept the
>   argument), the normal head is a plain ConvStack identical in shape to
>   `points_head`, and the 86 `refiner.*` tensors are the whole Stage-A drop
>   set. `_LINEAR_PAT` / fused-qkv / `coerce()` needed no v3 entries.
> - §8 item 3 (**z-domain cap**) is moot for Stage A — no refiner runs.
> - A NEW finding the evaluation did not anticipate: moge3's **Vulkan f16
>   floor is 3.6x moge2's** (0.00683 vs 0.00190). It is a checkpoint property,
>   proven by four measurements recorded in `cmp_gate_matrix.py` (the normal
>   head is bit-identically irrelevant; an f32 GGUF shows the same floor; CPU /
>   CUDA are at moge2's level; q8_0 is *more* accurate than f16 on Vulkan).
>   moge3 therefore carries its own threshold table.
> - The normal head costs cpp **+5.3 ms** vs torch's **+1.92 ms** on CUDA, so
>   moge3's CUDA speedup (1.05x) trails moge2's (1.16x). That head is the
>   obvious next optimization, and it is a Stage-A concern, not a Stage-B one.
> - Still open for a COMPLETE integration by the repo's five-piece standard:
>   the official MoGe harness and the real-scene reconstruction comparison have
>   not been run for moge3, and there are no charts under
>   `benchmarks/charts/moge3/`.
>
> Stages B and C below remain UNSTARTED, and the five open questions in §8 that
> concern the refiner still have to be answered before either begins.

> **SECOND STATUS UPDATE (2026-12-09): the five-piece suite is now COMPLETE for
> Stage A.** The three missing pieces above are done:
>
> - **Official MoGe harness** (`--arch moge3`, `--mg moge3`,
>   `configs/eval/moge3.json`, 8 of 9 benchmarks / 5462 images — Synth4K has no
>   local data): 141 metric rows, median |Δ| 7.18e-5, p95 8.16e-3, worst
>   0.06500, and **all 6 rows over 1e-2 are `fov_x`**, the same chaotic-metric
>   family moge2 shows.
> - **Real-scene reconstruction**: 5 geometries x 4 figures including the new
>   normal map; f16 normal cosine >= 0.999997.
> - **Charts + report**: `benchmarks/charts/moge3/` +
>   `scripts/gen_moge3_report.py`.
>
> Two things this evaluation did not anticipate, both now recorded in
> RESULTS.md §14: the reference interpreter problem (v3 imports `flex_gemm` at
> MODULE scope even at `refine_steps=0`, and no interpreter here has CUDA
> torch + `utils3d_moge` + `flex_gemm` — `scripts/moge_env.py` shims the
> pure-python gap), and the fact that the **`normal` metric group is
> structurally unusable in the official harness** (no benchmark in `moge3.json`
> ships a GT normal map, and the official torch baseline never returns
> `pred['normal']`), so normal parity rests on the gate matrix and the
> reconstruction comparison instead.
>
> Stages B and C remain UNSTARTED; §8's refiner questions still gate them.

Date: 2026-12-08. Scope: decide whether and how to add
`Ruicheng/moge-3-vitl` / `Ruicheng/moge-3-vitg` to the registry. This document
changes no code; it records what the upstream actually does, what the existing
ggml stack already covers, and what would have to be built.

Evidence: `third_party/moge-src` @ `74fbce0` ("V3 (#158)"), i.e. the submodule
already carries `moge/model/v3.py`. Every claim below was read out of that tree
or out of this repo's pi4 refiner work — the "open questions" section lists what
was NOT verified.

---

## 1. Verdict

Feasible, and cheaper than pi4's refiner was, because **v3 is v2 plus a
refiner** and because pi4 already put the sparse-convolution kernels into ggml.
It is still a multi-stage project: the refiner is the whole cost, and the
un-refined path is a small, low-risk first stage that can ship on its own.

Recommended order: **stage A (no refiner) → stage B (one refine step) → stage C
(three steps + performance)**. Stage A alone would make the model usable with
`refine_steps=0` — a legitimate inference mode, not a stub.

---

## 2. What v3 actually adds over v2

`moge/model/v3.py` is 381 lines against v2's 340, and it is
`class MoGeModel(MoGeModelV2)`. So the encoder, the ConvStack neck, the
points/mask heads, the CLS-token scale MLP and the host-side intrinsics
recovery are **all inherited unchanged** — i.e. everything `MoGe2Impl` already
builds.

The delta is exactly three things:

| Addition | Lines | What it does |
|---|---|---|
| `_voxelize(point_coord)` | 60–99 | dense `[B,H,W,3]` (x/z, y/z, logz) → sparse `feats (M,3)` + `coords (M,4) int32` with columns `(batch, i, j, z_bin)` + `shape [B,H,W,z_extent,C]` |
| `_refine_logz(point_coord, encoder_feature)` | 101–111 | one `Sparse3DUNet` call, then `refined_logz = logz + out_logz` (a **residual** on log-depth) |
| the refine loop in `forward` | 168–177 | `for _ in range(refine_steps)` (default **3**): re-voxelize, refine, splice the new logz back into `current_coord` while keeping uv |

Plus, at the checkpoint level: **both v3 repos carry a normal head**
(`Ruicheng/moge-3-vitl` 370M, `Ruicheng/moge-3-vitg` 1.25B), which
`moge-2-vitl` does not. The current `MoGe2Impl` has no normal branch and the
CLI writes no `.normal.bin`.

`refiner_depth_resolution` defaults to **256**; `z_bin = round(logz * 256)`, and
`z_extent` is computed at runtime as `z_idx.amax() + 1`.

## 3. Operator inventory vs what ggml already has

The refiner is `Sparse3DUNet` (`moge/model/modules/sparse_unet.py`, 243 lines)
built from `moge/model/modules/flex_sparse_blocks.py` (105 lines). Its
operators, and this repo's existing coverage:

| MoGe-3 operator | Status here | Source |
|---|---|---|
| `SubmanifoldConv3d(k=3)` | **have** | `ggml_cuda_submconv` / `submconv_fun` / `submconv_tc` / `submconv_tc_fun` (patch 0002/0003) + `ggml_vk_submconv_tc_fun` for Vulkan |
| `SparsePool3d(reduce="mean")` | **have, semantics match** | patch 0003's fused pool is documented as "pi4 DepthRefiner sparse pool (**2x2 mean**)" and ships `refiner_pool_sum<__half>` / `<float>` |
| sparse index build (host) | **have** | `build_refiner_indices` / `upload_refiner_indices` in `src/vggt_graph.cpp` |
| sparse index build (device) | **have** | `ggml_cuda_refiner_idx`, `refiner_bins_raw`, `refiner_bins_sub`, `refiner_fill` (patch 0002/0009) |
| `LayerNorm` / `SiLU` / `Linear` | **have** | stock ggml |
| `SparseUpsample3d(mode="nearest")` | **MISSING** | pi4's refiner upsamples with a **convex** (softmax-weighted) mask — a different operator, see pitfall #11 |
| `_voxelize` | **missing** | new host/device code; trivial arithmetic, but see §5 on precision |
| `_sample_encoder_feature` + `encoder_fuse` + `fuse_proj` | **missing** | pi4 has an analogous conditioning tensor (`a_cond`), but the plumbing is v3-specific |
| normal head | **missing** | `MoGe2Impl` has no normal branch; the CLI's monocular contract writes no `.normal.bin` |
| `init_weights` zeroing | **must replicate** | `SparseResBlock3d.init_weights` zeroes `conv2`, and `Sparse3DUNet.init_weights` zeroes `out_proj.weight` — the refiner is an identity at step 0 by construction |

So the genuinely new kernels are **one** upsample variant, plus the voxelizer
and the conditioning plumbing. Everything else is wiring.

## 4. The structural difference from pi4 that matters

pi4's refiner runs 3 iterations over a **monotonically shrinking** active set,
which is what lets it reuse one static graph across iterations. MoGe-3 does not
have that property: each refine step changes `logz`, therefore `z_bin`,
therefore the entire `coords` array. Every step is a **fresh voxelization and a
fresh index build** — 3 voxelizations, 3 index builds, 3 UNet forwards per
image.

Two consequences:

- pi4's "reuse one static graph across iterations" trick does not transfer
  directly. Pitfall #21 already records that `n_alive` is **not** monotonic
  (106170 → 113423 between iterations was measured), so any incremental
  watermark is unsafe here too.
- pi4's `kRefinerZDomain = 1024` hard cap is sized for pi4's z span. MoGe-3's
  `z_extent` is runtime-derived from `round(logz * 256)`. Whether 1024 is enough
  for MoGe-3's logz range is **unverified** — it must be measured on real frames
  before reusing the cap, and the gen-stamped direct-address table design
  (pitfall #22) is the pattern to follow if the domain has to grow.

## 5. Precision constraint: the refiner cannot use the F16 path

`_voxelize` forces fp32 and says why: the z binning is quantized at
`1/refiner_depth_resolution` (1/256), "which is finer than fp16 resolution over
the usual logz range, so binning in fp16 would collapse/jitter voxels".

This rules out the F16 levers that make moge2 fast (`f16_weight_prefixes()`,
patch 0005's FP32 accumulation, patch 0006's F16 im2col) for the refiner
segment. The pi4 F16-island experience transfers as a **negative** lesson here:
pitfall #24 (f16 activations overflow on DINOv2 outlier channels) and #30
(island scope must be a build-time flag) are worth re-reading, but the refiner
wants the opposite default — fp32 end to end. Budget the refiner as a
bandwidth/compute cost that the F16 work does not reduce.

## 6. Model size and tier choice

| | MoGe-2 (shipped) | MoGe-3 vitl | MoGe-3 vitg |
|---|---|---|---|
| params | 326M | **370M** (+13%) | **1.25B** (3.4×) |
| metric scale | yes | yes | yes |
| normal head | no (`moge-2-vitl`) | **yes** | **yes** |
| refiner | no | yes | yes |

Both v3 checkpoints are reachable (`model.pt` present in each HF repo, verified
via the hub API on 2026-12-08). Start with **vitl**: it is the size the existing
moge2 gate/bench/recon tooling was calibrated near, and vitg's 1.25B would make
the q8_0 / f16 tiers and the CPU cells a separate problem.

## 7. Staged path

**Stage A — v3 without the refiner** (`refine_steps=0`)
Converter + `MoGe3Impl : MoGe2Impl` + the normal head + a `.normal.bin` CLI
branch. Gate, spy reference, official harness. This exercises the new checkpoint
layout and the normal head with zero sparse-convolution risk, and it ships a
usable model. Note that `refine_steps=0` is a legitimate mode upstream supports,
not a degraded one — but the fine-detail gain that motivates v3 is absent, so
the report must say so.

**Stage B — one refine step**
`_voxelize` + `Sparse3DUNet` wired to pi4's submconv / pool kernels, plus the
new nearest upsample and the conditioning plumbing. Gate on a single step before
touching the loop.

**Stage C — three steps, then performance**
The loop, the per-step index rebuild, then optimization. The pi4 lever history
(lev1–lev24) is the map for what tends to pay off: gather kernels are
dispatch-bound rather than bandwidth-bound (pitfall #18), a gen-stamped
direct-address table beats reallocating per span change (pitfall #22), and
order-preserving parallelization of the index build was a **net loss** (pitfall
#23) — measure before shipping any of it.

## 8. Open questions (not verified — do not assume)

1. **Nearest upsample**: whether pi4's convex-upsample path can be re-parameterized
   to nearest, or whether a new ggml op + CUDA/Vulkan kernel is required. The
   upstream call is `SparseUpsample3d(scale_factor=factor, mode="nearest")` with
   explicit `output_coords` / `output_shape` / `neighbor_cache`.
2. **`masked_implicit_gemm` vs `implicit_gemm`**: v3 picks by channel width
   (`max(in,out) >= 128` → masked). Which variant pi4's `submconv` implements,
   and whether the choice is observable in the numerics, was not checked. Note
   that pi4 lev12-C **falsified** a fused implicit-gemm approach, so the
   index-GEMM path is the one with a track record here.
3. **z-domain cap**: whether `kRefinerZDomain = 1024` covers MoGe-3's runtime
   `z_extent` on real frames.
4. **Checkpoint layout**: the exact tensor names/prefixes of a v3 `model.pt`
   (not downloaded). The converter's `_LINEAR_PAT`, the fused-qkv split and the
   `coerce()` rules may all need v3 entries.
5. **`neighbor_cache` / `down_cache` / `up_cache` reuse across the 3 steps**:
   upstream threads caches through the UNet; whether they survive a
   re-voxelization (they cannot, by §4) and what that costs is unmeasured.

## 9. Related pitfalls to re-read before starting

`AGENTS.md` #11 (`ggml_permute` axis semantics — pi4's convex upsample was
scrambled by it), #16 (gallocr reuses INPUT-flagged leaf buffers), #18 (gather
kernels: dispatch-bound), #21 (no monotonic watermark), #22 (gen-stamped tables,
initialize every level's bounds), #23 (order-preserving parallelism can lose),
#29 (exactly-half-zero output = tile arithmetic, not a race), #32 (stacked-patch
verification).
