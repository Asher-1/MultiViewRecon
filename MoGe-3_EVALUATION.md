# MoGe-3 integration — evaluation

> Patch numbers cited below are pre-2026-12-15 ids; they resolve through
> `third_party/ggml-patches/README.md`. Current state (2026-12-22): **Stage A
> and Stage B/C are both DONE and shipped** — the 3-step Sparse3DUNet refiner
> is implemented in C++ (CUDA device index build, Vulkan device conv0 + host
> index build, CPU host), converted into the default GGUFs (700 tensors,
> `has_refiner=true`, `refine_steps=3`), gated 6/6 PASS including per-step
> refiner-only rows, verified two-sided on the official ETH3D subset 10 and
> the 5 native-aspect reconstruction comparisons; see the sixth status update
> below and `models/MODEL_CARDS.md` §3.11 for current numbers.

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
>   **CORRECTION (2026-12-10): this is FALSIFIED.** The floor was
>   `NV_coopmat2`, not the checkpoint: disabling it moves the same cell from
>   0.00683 to 0.00034 (20x, below CUDA's 0.00113) and makes it FASTER too.
>   The "f32 GGUF shows the same floor" argument does not discriminate, because
>   coopmat2 rounds operands to fp16 regardless of the weight dtype. The
>   threshold table is recalibrated accordingly. RESULTS.md 14.8 / 14.8e.
> - The normal head costs cpp **+5.3 ms** vs torch's **+1.92 ms** on CUDA, so
>   moge3's CUDA speedup (1.05x) trails moge2's (1.16x). That head is the
>   obvious next optimization, and it is a Stage-A concern, not a Stage-B one.
>   **(SUPERSEDED 2026-12-12: the shipped-0.27.0 same-session run reads moge3
>   CUDA 1.41x / 1.49x vs moge2 1.53x / 1.66x; the CPU gap was closed on
>   2026-12-15 at 1.28x / 1.28x vs official torch — RESULTS §41.3.)**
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
>   **CORRECTION (2026-12-09):** `fov_x` was attributed to f16 weight precision
>   (cpp depth systematically 0.167% small) and that attribution is **falsified**.
>   The dominant term was **TF32**, which `ggml-cuda` applies to F32 GEMMs unless
>   `GGML_CUDA_DISABLE_TF32` is set; it is now off by default at **no measured
>   latency cost** (moge3-f16 p50 43.81 ms on vs 43.59 ms off) and buys 1.7-5.5x
>   on the gate metrics. What remains is a one-signed ~-0.10% CUDA depth bias
>   that the weights do not explain — `-use_fast_math` is the unmeasured
>   candidate. Full decomposition: RESULTS.md §14.6 / §14.6a / §14.6b.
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
> (**Superseded** — §8 is answered in the third update, the weights are
> converted and the gate is measured insufficient in the fourth.)

> **THIRD STATUS UPDATE (2026-12-09): the torch refiner REFERENCE was broken, and
> every refiner number measured so far described the bug, not the model.**
> §8's five questions are now answered — but only after fixing the reference
> side, which is the single most important finding of the Stage-B investigation.
>
> ### The bug
>
> `flex_gemm` derives mixed-radix strides on-device with
> `tl.cumprod(vec, 0, reverse=True) // vec` at three call sites
> (`neighbor_cache/neighbor_map.py:103`, `neighbor_cache/output_coords.py:867`,
> `kernels/triton/utils.py:255`). On **Triton 3.2.0 that reverse scan is
> broken**: it broadcasts the TOTAL product into every lane. Measured on a
> 4-lane `(1,3,3,3)`: forward `[1,3,9,27]` (correct), reverse `[27,27,27,27]`
> instead of `[27,27,9,3]`.
>
> The consequence is not a small numeric drift. `kernel_stride_vec` becomes
> `(27,9,9,9)` instead of `(27,9,3,1)`, so the **27 submanifold taps collapse to
> 3 distinct offsets**: every tap in `v in [0,9)` reads `delta(-1,-1,-1)`, every
> tap in `[9,18)` reads `delta(0,0,0)`, every tap in `[18,27)` reads
> `delta(1,1,1)`. The sparse convolution silently computes a 3-tap convolution.
> Against an independent pure-pytorch reference on a 192-voxel grid:
> `rel(mean) = 1.411` with the bug (no correlation at all) vs `1.805e-7` with
> the repair.
>
> ### The repair is not the textbook one
>
> `scripts/moge_flexgemm_shim.py` patches `tl.cumprod`. Four formulations were
> measured and **three of them are also broken on this Triton, each differently**:
>
> | formulation | result |
> |---|---|
> | `flip(cumprod(flip(x)))` | correct at N=4, wrong at N=8/16 (outer `flip` of a scan result = total product in the upper half); `tl.debug_barrier()` does not help |
> | `tl.associative_scan(..., reverse=True)` | broken identically |
> | `max(fwd_incl) // (fwd_incl // x)` | stored vector correct at EVERY N, but **silently wrong once broadcast**: `idx[:,None] // rev[None,:]` reads `fwd_incl` instead of `rev` |
> | triangular D×D forward scan + masked sum of the last column | **correct at N=1/2/4/8/16/32/64**, both stored and broadcast |
>
> The bug is also **not monotone in N** — raw reverse cumprod is wrong at
> N=4/8/16 and right at N=32 — so the shim's self-check probes five lengths and
> verifies the **broadcast**, not just the stored vector. A self-check that only
> reads the stored vector would have passed the third row and shipped a broken
> refiner. `apply()` raises rather than run against a wrong neighbor map.
>
> ### Scope: what was and was not affected
>
> - **Affected**: `SubmanifoldConv3d` (all three GEMM algorithms), and any
>   upsample that builds its own cache.
> - **NOT affected**: `SparsePool3d` (its reduction runs off already-materialised
>   CSR segments — `rel = 1.4e-8` both with and without the shim), and the real
>   MoGe-3 upsample path (it consumes `down_cache.T`).
> - **INERT at `refine_steps=0`**: no Triton kernel is compiled, so Stage A's
>   6/6 gate, the 141-row official harness, the reconstruction comparison and
>   every chart are unaffected. This is why the bug survived until Stage B.
>
> ### What it cost, measured
>
> Same frame, same weights, `refine_steps=1`, `SPCONV_ALLOW_TF32=False`,
> broken vs repaired neighbor map:
>
> | output | difference |
> |---|---|
> | `points` | **rel(mean) = 1.292e-1**, `max|d| = 8.48e-1`; NOT a scale shift (best-fit scale 0.9394 still leaves rel 1.090e-1) |
> | `mask`, `normal`, `metric_scale` | **bit-identical** (Stage-A heads, refiner never touches them) |
>
> ### §8 re-answered with the correct neighbor map
>
> | # | question | answer (measured) |
> |---|---|---|
> | 1 | nearest upsample | **plain gather.** `parents/out` min=1 max=1 `dup_edges=0` across all 12 transitions of a 3-step run, and `parent == (batch, floor(i/2), floor(j/2), floor(z/2))` holds exactly. So it is `ggml_get_rows` on the pool's inverse map — no new ggml kernel. |
> | 2 | masked vs implicit | **pure perf knob.** Real weights, `refine_steps=1`: `rel(mean) = 7.43e-7` between the two algorithms, i.e. fp32 rounding. The previously measured `7.59e-3` was an artifact of the broken map. On the synthetic 256-channel conv the two are **bit-identical** at both TF32 settings. |
> | 3 | z-domain cap | `z_extent` on the 518x518 gate frame is **197 → 195 → 195** over three steps; the broken map reported **321 → 477**. `kRefinerZDomain = 1024` is ample. |
> | 4 | checkpoint layout | already resolved in the first status update. |
> | 5 | cache reuse | **per step**: 10 `SparseResBlock3d` calls of which **5 reuse a cache**, 4 pool + 4 upsample transitions. Caches do not survive re-voxelization, as §4 predicted. |
> | — | pool `mean` semantics | divides by the **per-cell contributor count**, not by the kernel volume 8: measured `min=1 max=4..8 mean=3.13..3.93`, with **zero empty cells**. |
> | — | TF32 sensitivity | `default` vs `SPCONV_ALLOW_TF32=False`: `rel(mean) = 3.79e-5` (was reported as `7.65e-3` under the broken map). A Stage-B gate reference must still pin TF32 off. |
>
> Stages B and C remain UNSTARTED in `src/`; what is done is the reference side
> being trustworthy, which is the precondition for both.

> **FOURTH STATUS UPDATE (2026-12-09): the refiner WEIGHTS now ship, and the
> Stage-B gate design problem is measured rather than assumed.**
>
> ### The converter ships both tiers
>
> `scripts/convert_moge3_to_gguf.py` now converts all 86 `refiner.*` tensors to
> `ref.*` and stamps `moge3.has_refiner=true` / `moge3.refine_steps=3`.
> `--no-refiner` reproduces the published Stage-A file, and that was verified
> rather than asserted: a regenerated `--no-refiner` f16 file is **`cmp`
> byte-identical** to `models/gguf/moge3-f16.gguf` (715467904 bytes), and
> independently has the same 614 tensor names, the same shapes and dtypes, and
> an identical KV set (values AND types).
>
> The 5-D submanifold kernels `(Co,3,3,3,Ci)` cannot go into a GGUF
> (`GGML_MAX_DIMS = 4`), so they are written as 2-D `(Co, 27*Ci)` and gguf-py
> reverses that to `ne = (27*Ci, Co)`:
>
> ```
> ggml_flat(ci, v, co) = ci + v*Ci + co*(27*Ci)
> v = t0*9 + t1*3 + t2      delta(v) = (t0-1, t1-1, t2-1)
> ```
>
> which is exactly flex_gemm's own `weight.flatten(1, -2)`, so a gathered
> neighbour tensor laid out `ne = (Ci, 27, M)` reshapes to `(27*Ci, M)` and
> feeds ONE `ggml_mul_mat`. Read back through `GGUFReader` and compared with
> `w[co, t0, t1, t2, ci]` on four `(co, v, ci)` triples per tensor: **exact**.
> Every `Ci` is a multiple of 32, so a q8_0 block along `ne0` never straddles
> two taps; the converter asserts that instead of trusting it.
>
> ### Q6: which refiner tensors may follow `--outtype` (measured, not default)
>
> moge2's `_LINEAR_PAT` matches NO refiner tensor, so inheriting it verbatim
> would have shipped all 39.4M refiner parameters in f32 out of an f16 GGUF.
> Rounding the weights through f16 / q8_0 in torch (TF32 pinned off, shim on,
> 518x518 gate frame) and comparing the point map against all-f32 weights:
>
> | storage | conv only (20 kernels) | linear only (13) | all | all @ 3 steps |
> |---|---|---|---|---|
> | f16 | **5.66e-07** | 1.98e-06 | 2.12e-06 | **8.91e-05** |
> | q8_0 | 1.73e-05 | 7.04e-05 | 7.45e-05 | 3.33e-04 |
>
> The f16 conv figure is BELOW the implicit-vs-masked fp32 rounding floor
> (7.4e-07) measured in the third update. Against moge3's own gate floors of
> 0.0105 (local_points) / 0.0095 (depth) both are two to four orders of
> magnitude inside the budget, so the refiner's conv kernels and Linears follow
> `--outtype`; its 1-D biases and LayerNorm affine parameters stay f32.
> `--refiner-f32` is the escape hatch.
>
> ### Q7: the existing gate cannot see a missing refiner
>
> The refiner residual is small: `out_logz` absmean **1.026e-02** at step 1 and
> **4.66e-03** at step 3, against `logz` absmean 0.677 -- i.e. ~1.5% / 0.7% of
> log-depth. So the question is whether the EXISTING moge3 thresholds would
> notice a refiner that never ran. Same protocol as `spy_torch_moge2.py`
> (`infer`, `apply_mask=False`, `force_projection=True`), same metric as
> `cmp_gate_matrix.py`'s `rep_rel` (median of `|a-b| / max(|b|, 0.05)`):
>
> | cpp arm vs torch ref arm | points med_rel | gate 0.0105 | depth med_rel | gate 0.0095 | intrinsics rel | gate 0.0015 |
> |---|---|---|---|---|---|---|
> | steps=0 vs steps=1 (**refiner absent**) | **0.007125** | **would PASS** | 0.006953 | would PASS | 0.000992 | would PASS |
> | steps=0 vs steps=3 | 0.012481 | WOULD FAIL | 0.011733 | WOULD FAIL | 0.001986 | WOULD FAIL |
> | steps=1 vs steps=3 (**1 step, not 3**) | **0.006806** | **would PASS** | 0.006420 | would PASS | 0.000995 | would PASS |
>
> Read that table as a Stage-B requirement, not a curiosity:
>
> * a Stage-B implementation whose refiner silently no-ops **passes every row**
>   at `refine_steps=1`, which is exactly the tier Stage B is defined to ship;
> * even at three steps the margin is only **1.19x** on points, and the Vulkan
>   f16 floor is already 0.00683 of the 0.0105 budget;
> * implementing one step instead of three is likewise invisible.
>
> A gate that cannot fail is not a gate. Stage B therefore needs a
> **refiner-only metric** -- the natural one is `out_logz` itself, whose effect
> size is 100% of the refiner rather than 1.5% of the point map -- dumped from
> both sides. The end-to-end rows stay as they are; they are a necessary
> condition, not a sufficient one.
>
> ### The builder refuses rather than pretends
>
> Because the converter now emits the refiner tier by default, `MoGe3Impl::init`
> hard-fails on `moge3.refine_steps > 0` instead of running the un-refined
> graph under refined metadata. Verified: the refiner GGUF exits 1 with the
> explanation, the shipped Stage-A GGUF still writes all six outputs, and
> `cmp_gate_matrix.py moge3 <prefix> f16` on CPU still reads **PASS** with the
> exact calibration-table numbers (lp 0.00033 / depth 0.00035 / mask 0.000019 /
> fx 0.000041 / scale 0.000235 / normal 0.00004).
>
> Stages B and C remain UNSTARTED in `src/`. What is done is the reference side
> being trustworthy, the weights being convertible, and the gate being known to
> be insufficient -- three preconditions, none of them the graph itself.

> **FIFTH STATUS UPDATE (2026-12-10): the refiner-only gate now exists, on both
> sides, and it can fail.**
>
> The fourth update ended with "the gate being known to be insufficient". That
> is now fixed, and the fix is measured rather than asserted.
>
> - **Reference** — `scripts/spy_torch_moge3_refiner.py` (new) runs the real
>   `moge/model/v3.py` with the refiner enabled, flex_gemm shim on, and BOTH
>   TF32 knobs off (`pin_fp32` for torch matmul, and
>   `flex_gemm.config.SPCONV_ALLOW_TF32 = False` — the refiner output moves
>   rel(mean) 3.79e-05 between those two settings). It wraps
>   `MoGeModel._refine_logz` rather than guessing at module names, and then
>   checks ITSELF: `logz_in + out_logz == refined_logz` holds with
>   `max|d| = 0.0` on every step, and `logz_in_step2`'s md5 equals
>   `logz_refined_step1`'s.
> - **Geometry** — the refiner runs at the **points-head** resolution
>   `592 x 592` (37 base tokens x 16), NOT at the 518x518 output, with
>   `M = 350464 = 592^2` active voxels and `z_extent` 197 -> 195 -> 195. The
>   per-step residual absmeans are 1.026222e-02 / 6.089162e-03 / 4.657686e-03,
>   reproducing the fourth update's 1.026e-02 and 4.66e-03.
> - **Gate rows** — `cmp_gate_matrix.py`'s moge3 branch gains a step-count row
>   plus per-step `logz_in` / `out_logz` / `logz_refined` rows, active only when
>   the reference directory carries `refiner_meta.json`. `out_logz` is judged on
>   correlation AND absmean ratio AND med_rel at once.
> - **cpp plumbing** — `VGGTOutputs::{refiner_logz_in, refiner_out_logz,
>   refiner_logz_refined, refiner_steps, refiner_h, refiner_w}` + `cli.cpp`
>   write-out + `"refine_steps"` in `meta.json`. `refiner_steps` is the count
>   actually RUN, so a no-op refiner cannot reach the numeric rows. The
>   Stage-A GGUF writes `refine_steps: 0` and no `*_step*.bin`, so the existing
>   output contract is unchanged.
> - **Measured power** (four synthetic cpp arms, recalibrated f16 thresholds):
>   a second torch run PASSES; a missing refiner FAILS; one-step-vs-three FAILS
>   on the step count; and a refined-outputs arm whose residual is zeroed
>   **passes every end-to-end row at 0.00000 and fails only the refiner row**
>   (corr nan, ratio 0.0000, med_rel 0.152503). Full numbers: RESULTS.md 14.9.
>
> One more correction to the FIRST status update above: its claim that moge3's
> Vulkan f16 floor is "a checkpoint property, proven by four measurements" is
> **FALSIFIED**. Disabling `NV_coopmat2` moves that cell from 0.00683 to
> 0.00034 — 20x, and below CUDA's 0.00113. All four supporting measurements are
> equally consistent with a shader-path difference, and the f32-GGUF one does
> not discriminate at all, because coopmat2 rounds its operands to fp16
> whatever the weight dtype is. RESULTS.md 14.8.
>
> Stages B and C remain UNSTARTED in `src/`. What is done is the reference
> being trustworthy, the weights being convertible, the gate being able to
> fail, and the dump contract existing on both sides — four preconditions,
> none of them the graph itself.

> **SIXTH STATUS UPDATE (2026-12-22): Stage B/C is DONE and shipped.**
>
> - **Converter / GGUFs** — `convert_moge3_to_gguf.py` (already refiner-capable)
>   now ships the default tier: 86 `refiner.*` -> `ref.*` tensors (20 5-D
>   submanifold kernels flattened `(Co,27*Ci)`), 700 tensors, `has_refiner=true`,
>   `refine_steps=3`, all Sparse3DUNet structural constants in `moge3.refiner.*`;
>   `models/gguf/moge3-{f16,q8_0}.gguf` are 0.79 / 0.47 GB (f16 = 180 F16 +
>   520 F32; q8_0 = 178 Q8_0 + 522 F32). `--no-refiner` reproduces the old
>   Stage-A file byte-for-byte (715,467,904 B, 614 tensors).
> - **C++ runtime (`src/vggt_graph.cpp`, `MoGe2Impl` with `MoGe3Impl` gate)** —
>   metadata-driven refiner at the points-head resolution: graph A exposes
>   `out_points_head` {rW,rH,3,1} and `out_ref_feat` (slot-major transpose of
>   the 1026ch encoder feature concat uv); each of the 3 steps voxelizes
>   `z=round(logz*256)` (actual span; no 1024-bin cap — official
>   `resolution_level=9` runs 960x960 head with spans >1024), runs the
>   Sparse3DUNet graph B (submanifold conv as 27-way im2col GEMM, residual
>   blocks silu(LN)->conv->silu->conv+x, mean pool with per-cell count,
>   nearest-upsample, encoder_feature -> encoder_fuse -> fuse_proj, out_proj)
>   and adds the residual to logz; a tiny resize graph bilinearly resizes the
>   final coords to (Wo,Ho) before the existing remap/host pipeline. New
>   `VGGTOutputs` dumps are written by the CLI. Stage-A (`refine_steps=0`)
>   takes none of this code path.
> - **Device/backend paths** — CUDA uses the patch-0009 device index build
>   (bins -> deterministic first-touch pool -> fill all graph-B inputs and
>   features; per-level pool counts added to `0002-ggml-cuda.patch` as an
>   optional `pool_cnt_lvl` field, NULL preserves pi4's legacy shared-count
>   behavior) with pinned host fallback (`MAPGGML_NO_GPU_IDX=1`) — the two
>   index paths are bit-identical; Vulkan uses the existing patch-0014 conv0
>   kernel plus host index build; CPU uses host build. f16 refiner weights stay
>   F16 on GPU (`f16_native_prefixes`), q8_0 refiner weights are dequantized to
>   F32 at load on CUDA/CPU/Vulkan.
> - **Gate** — `bash scripts/e2e_gate_matrix.sh moge3 "f16 q8_0"` against
>   `/tmp/mapggml/ref/moge3_refin3` (3-step torch refiner ref): **6/6 PASS**,
>   end-to-end + step-count + per-step `logz_in/out_logz/logz_refined` rows.
>   Placeholder thresholds recalibrated to measured worst-cell x1.5: logz med
>   0.0028/0.018, out_logz med_rel 0.032/0.042, corr 0.85, |ratio-1| 0.12
>   (worst cells: logz 0.00177 f16 vk / 0.01187 q8 cuda; out_logz med 0.02007
>   f16 cuda / 0.02773 q8 cuda; corr 0.9312 f16 vk / 0.9019 q8 cuda; ratio dev
>   0.0684 q8 vk). Wrong arms still fail (1-step GGUF fails step count +
>   end-to-end; zero residual fails ratio/corr; torch step1-vs-step3 corr
>   0.4457 / med_rel 0.1258). With identical inputs (cpp head + cpp feature +
>   cpp logz) the CUDA/Vulkan refiner graphs match official torch to rel
>   2.8-3.8e-4, corr 1.000000 — the gate residual differences are the input
>   logz voxel-boundary sensitivity, bounded by the logz rows. Evidence:
>   `benchmarks/results/moge3/gate_moge3_refiner_calibration_2026-12-22.txt`.
> - **Official harness** — `--refine_steps 3` now the arch protocol;
>   `scripts/moge_official_torch_refiner.py` installs the flex_gemm Triton shim
>   for the torch arm. Two-sided ETH3D subset10 parity (960x960 head): f16
>   worst |delta| 0.00688 (32 rows; median 4.82e-5), q8_0 worst 0.07103
>   (fov_x deviation; depth_metric delta1 0.88346 vs 0.88091). Evidence:
>   `benchmarks/results/moge3/official_refiner_eth3d_s10_2026-12-22.txt`.
> - **Reconstruction** — 5 native-aspect comparisons re-run with
>   `refine_steps=3` on both sides (triton shim + SPCONV TF32 pin; C++ CUDA +
>   Vulkan arms): f16 depth
>   med_rel 0.00023-0.00319, q8_0 0.00045-0.02322 (teaser q8_0 unchanged from
>   Stage-A). Figures/tables in `benchmarks/charts/moge3/recon_comparison*.md`.
> - **Speed** (same session, 518x518, warmup/repeats in
>   `benchmarks/results/moge3/refiner_speed_2026-12-22.txt`): CUDA f16
>   91.7 ms / q8_0 89.0 ms vs torch ref3 137.65 ms = **1.50x / 1.55x** (torch
>   refiner adds ~87 ms; C++ refiner_total 52.7/54.5 ms: graph_b 41.2/45.5,
>   device index build 3.8 ms, resize 2-3 ms); Vulkan 179.9/178.2 ms (graph_b
>   ~85 ms; no coopmat2 fused submconv under production options); CPU
>   5.18/5.45 s (host index + F32 SGEMM graph_b; ~2x faster q8_0 after load-time
>   dequant staging).
> - **Docs/tests** — `MoGe-3_EVALUATION.md` (this update), `models/MODEL_CARDS.md`
>   §3.11, `README.md`, `FEATURE_PARITY_AUDIT.md`, `AGENTS.md` (pitfall #95),
>   report/charts regenerated.
> - **Final upstream-alignment audit (2026-12-22)** — MoGe-2 now also applies
>   the official `mask_binary &= points[...,2] > 0` gate (gate frames have no
>   depth<=0 pixels so archived metrics stand); C ABI v4 added
>   `mapggml_result.normal` and official `return_per_step` per-step outputs
>   (CLI `--return-per-step` + ABI option/fields; last step == final, matched
>   to torch per-step at med_rel 3.3-4.3e-4 points / 4.0-5.4e-4 depth).

> **SEVENTH STATUS UPDATE (2026-12-22, alignment closure): all remaining
> infer-flag / batch / image-preprocessing / Sparse3DUNet gaps are closed
> (C ABI v5).**
>
> - **Official infer() flags** — `force_projection` (`--force-projection 0|1`,
>   default 1), `apply_mask` (`--apply-mask 0|1`, default 1: +inf outside mask
>   for points/depth, normal zeroed outside; 0 = finite `infer_for_evaluation`
>   contract), `use_fp16` (`--use-fp16 0|1`; omitted = GGUF-tier native; 1 =
>   F16 autocast-like compute path staging matmul/conv weights F16 on
>   CUDA/Vulkan + F16 islands, 0 = F32 compute path), runtime `refine_steps`
>   override (`--refine-steps N`, true per-call; graph A builds refiner branches
>   whenever `has_refiner`; 0 disables) and per-call `return_per_step` are all
>   native in CLI + C ABI v5 `mapggml_moge_infer_options` (pointer in
>   `mapggml_prior_inputs.moge`) + `key=value` serve tokens. Torch parity on
>   the 518 gate frame (`force_projection=0`, `refine_steps=1`,
>   `return_per_step=True`): points med_rel 3.8e-4 / depth 4.5e-4 / normal
>   1.9e-4 / fx 1.7e-4; `apply_mask=1` inf/mask pattern matches (f16 mask edge
>   noise only).
> - **Monocular batch S>=1** — builder no longer rejects S!=1; encoder
>   taps/uv/heads/resizer batch dims, per-batch refiner voxelization
>   (z-offset/condition per batch), per-batch host focal/shift/intrinsics/
>   masks/scale. CLI `--S`/equal-size `--images`, C ABI `n_views`; torch batch
>   parity moge3 S=2 2-step: depth med_rel 0.00174 / 0.00070, mask disagree
>   0.00012 / 0.00022, K rel 5.0e-4 / 3.8e-4. CUDA `conv_transpose_2d` k==s
>   4-GEMM fast path gated to N==1 in `0002-ggml-cuda.patch` (its flat layout
>   was wrong for N>1); batched resamplers take the correct generic kernel.
> - **Official image protocol** — MoGe `--images` / `mapggml_run_images*`
>   decode raw images at original size, compute the official round() grid
>   (`num_tokens_range`, `--resolution-level`/`--num-tokens`,
>   `mapggml_options_set_resolution_level/num_tokens`), resize in-graph with
>   bilinear `GGML_SCALE_FLAG_ANTIALIAS` and emit original-size outputs. Raw
>   240x320 `--images` vs official torch `infer(resolution_level=1)`: points
>   med_rel 1.46e-4 / depth 3.55e-4 / mask exact / fx rel 2.84e-4; ggml
>   antialias op matches torch F.interpolate to 2.4e-7 on CUDA/Vulkan (3.4e-5
>   CPU).
> - **Generic Sparse3DUNet builder** — arbitrary levels >=2, downsample
>   factors >1 whose product equals encoder_downsample (must match the points
>   head grid like the upstream assert), channels/block counts (0 allowed),
>   bottleneck 0, in_channels >=3 zero-padded, out_channels==1 (v3 squeeze),
>   kernel_volume 27 (upstream fixed). CUDA device index path and the pinned
>   fast-upload path stay on the shipped 5-level/2x config; others use the
>   generic host path; F16 custom conv kernels gated to 32-wide channels.
>   Pinned host buffers are unregistered before any graph-B rebuild
>   reallocation (fixes a generic-config step-2 CUDA crash from overlapping
>   page registrations). Verified synthetic 3-level ds=[4,4] in=4
>   bottleneck=0 GGUF with 2 steps (incl. graph-B rebuild) on CPU/CUDA/Vulkan.
> - **Repeated-inference regression fix** — graph-B encoder-condition upload
>   cache is reset per inference (previously `--serve`/C ABI same-ctx S=1
>   second runs reused run 1's encoder feature when graph B was not rebuilt);
>   `test_moge_fov_capi` adds use_fp16=1 smoke and same-ctx A->B vs fresh-ctx
>   bit-level regression; `VGGTOutputs::refiner_h/w` stay 0 at refine_steps=0.
> - **Gates/evals** — `e2e_gate_matrix.sh` and baseline serve lines now pass
>   `apply_mask=0` for the finite eval contract; gate normal comparison masks
>   both sides with the reference mask; MoGe-2 6/6 and MoGe-3 6/6 PASS
>   (updated normal rows in `gate_matrix_moge3_2026-12-22.txt`). Patch stack
>   re-verified `RESULT: PASS`.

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

> **ANSWERED 2026-12-09 — see the third status update at the top of this file.**
> All five are measured there, on a neighbor map that was itself repaired first
> (the torch reference was computing a 3-tap sparse convolution). The answers
> below are kept verbatim as the pre-implementation reasoning.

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
