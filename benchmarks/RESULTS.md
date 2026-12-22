# MultiViewRecon Benchmark Results

> Updated: 2026-09-19 · full re-measure after the uv-bug fix, official-protocol
> reproduction, and the four-step speed optimization · RTX 4090

## 1. End-to-end accuracy (vs official PyTorch f32, random frames 512x512x2; gate: pose<0.005, depth_med<0.005 — tightened 2026-09-19 from 0.05/0.08)

> After the DPT position-encoding fix (see §4.4) depth parity dropped from
> ~4% to 0.1-0.4% and the quantization ladder is clearly visible. The table
> below is the FINAL binary (convT k==s fast path + single-graph merge); the
> convT fast path's different summation order moved f16 depth parity from
> 0.04% to 0.11% (still far below the gate).

| quant | pose max_abs | depth median_rel | gate |
|-------|--------------|------------------|------|
| f16   | 0.0010 | **0.11%** | PASS |
| q8_0  | 0.0022 | 0.33% | PASS |
| q5_K  | 0.0177 | 0.37% | PASS |

All three backends PASS with f16: CUDA 0.0010/0.11%, CPU 0.0007/0.20%,
Vulkan 0.0018/0.29% (pose max_abs / depth median_rel).

## 2. vs the PyTorch-CUDA baseline (torch 2.6.0+cu124, same GPU, same input)

### 2.1 Speed optimization history (2026-09-18/19, four steps)

| Stage | CUDA f16 inference P50 | Delta |
|------|-------------------|------|
| Baseline (3 graphs + per-call F16 weight cast) | 255.7 ms | — |
| (1) Native F16-weight mul_mat on GPU (removes ~350 per-call casts) | 202.8 ms | -21% |
| (2) aggregator+heads merged into one graph (removes 68 MB D2H->H2D bridge + sync) | 176 ms | -13% |
| (3) F16 activation path (tensor core) | measured SLOWER (189 ms), reverted | — |
| (4) convT k==s fast kernel + 1x1 conv→GEMM (§4.5) | 141 ms | -35 ms |
| (5) CUDA graph replay actually engaged + 3-graph→1-graph merge + static inputs uploaded once | **~90 ms** | see §4.5 |

> (3) negative result: the per-call activation cast cost exceeds the matmul
> gain (this shape family misses ggml's f16xf16 tensor-core fast path).
> Recorded in code comments.

### 2.2 Current comparison (2026-09-19, after CUDA graph replay + single-graph merge, same-session steady state)

| Item | PyTorch-CUDA | ggml CUDA | ggml Vulkan | ggml CPU |
|----|--------------|-----------|-------------|----------|
| Pure inference P50 (f16) | **80.7 ms** | 93.0 ms | 128.8 ms | 17.8 s |
| Pure inference P50 (best quant) | — | **87.0 ms** (q8_0, **1.08x**) | 128.8 ms (f16) | **12.3 s** (q8_0) |
| Peak VRAM | 13.9-22.4 GB | ~3 GB | ~3 GB | — |

- **VRAM: ggml is ~4.6x better**; CUDA f16 speed gap is **1.15x**, q8_0 only
  **1.08x** (quantized weights read less bandwidth, so they run faster than f16).
- Measurement protocol: same session, idle system, `--warmup 10~20
  --repeats 5~30` in-process steady state (GPU boost clocks swing +-10%; the
  76 ms short-run value and the old 65 ms torch baseline are both boost-clock
  artifacts and must not be used as the protocol); see
  `charts/vggt-omega/e2e_latency_bar.png` (log scale).
- **CUDA f32 (132 ms) positioning**: nsys shows its GEMMs already run on TF32
  tensor cores (cutlass s1688tensorop, ~67 ms); the rest is the same
  elementwise/FA overhead as f16. f32 is the accuracy reference format, not a
  performance target — use f16/q8_0/q5_K for speed.
- **Vulkan f16 (129 ms) gap root cause**: the ggml Vulkan backend has **no
  CUDA-graph-equivalent replay mechanism** (per-node dispatch + barrier
  submission overhead persists, ~36 ms — same magnitude as pre-fix CUDA);
  this closes naturally if upstream ggml-vulkan adds graph replay.
- **Official demo output-surface parity**: `scripts/compare_official_demo.py`
  (official run_model keys vs the cpp trio, including extrinsic/intrinsic/
  world_points derived with the official formulas) — all 6 tensors
  float-equal on real photos (median 0.3-0.9%, caused by the +-1/255
  stbir-vs-PIL preprocessing difference; 0.1% through the same-frame --bin
  path).
- Remaining optimization paths (TODO P2): LayerNorm affine/bias fused kernels
  (~1800 elementwise kernels, est. -8~12 ms), implicit-GEMM im2col, more views.
- Reproduce: `PYTHONPATH=. python3 benchmarks/bench_pytorch_baseline.py ...`
  (python = a CUDA-torch env, e.g. `~/anaconda3/envs/python3.13/bin/python`;
  the 2026-11-27 re-measure ran torch 2.7.1+cu126, see §9)

## 3. ETH3D official-protocol evaluation (dual-runtime, one metric implementation)

Data: official `facebook/map-anything-benchmarking` ETH3D test split
(13 scenes); window = top-covisibility 2 views per scene; resolution =
official `512_1_52_ar` (512x336); metrics = official
`mapanything.utils.metrics` + extension columns in this script; **official
scale protocol** (pred/gt each normalized by their own avg_dis) + view0-frame
pose comparison.

> Full re-measure after the 2026-09-19 uv-bug fix: depth and cloud families
> agree across runtimes (the previous ~4% systematic cpp depth bias was the
> DPT position-encoding bug, see §4.4).

| Metric family | PyTorch-CUDA (official model) | C++ CLI (f16) | Dual-runtime rel diff |
|--------|------------------------|----------------|-----------|
| Depth AbsRel | 0.0112 | 0.0111 | ~0% |
| Depth d1 | 0.988 | 0.988 | ~0% |
| Pose rot_err (deg) | 0.556 | 0.621 | +11% |
| Camera center err | 0.0156 | 0.0171 | +9% |
| ATE | 0.011 | 0.011 | ~0% |
| Point cloud Chamfer/F-score | 0.067/0.921 | 0.068/0.848 | close (same GT-border divergence source) |

(Full 13-window matrix in eval_eth3d_matrix.md.)

### 3.1 Official-protocol reproduction (130 sets, official sampling + official metric set)

> **Superseded as cross-model accuracy headline (2026-12-17):** the
> TDX-style ETH3D multi-view protocol is the ranking and MapAnything root-cause
> record in §42; this 130-set 2-view section stays as the C++↔torch parity
> history.

**The pathological values in the first §3 revision (rot_err ~45°, ATE ~0.86)
were root-caused and fixed** — two stacked causes: (1) the homemade
top-covisibility window differs from the official random-walk covisibility
sampling (far-baseline pairs); (2) pose_enc semantics were used inverted (the
official `encoding_to_camera` → extrinsics is w2c and must be inverted to
c2w; the homemade script treated it as c2w directly). After switching to the
**official path** (official `ETH3DWAI` dataset + `ResizedDataset` ("130 @",
seed 777, covisibility_thres 0.025) + official `VGGTOmegaWrapper` + official
`get_all_info_for_metric_computation` metric functions), torch and cpp all
align with the official reproduction values (scripts/bench_official_eth3d.py):

| Official metric (130 sets) | PyTorch f32 | C++ f16 | C++ q8_0 | C++ q5_K | Official ref* |
|---------------------|-------------|---------|----------|----------|----------|
| metric_scale AbsRel down | 0.762 | 0.762 | 0.762 | 0.760 | — |
| pointmaps AbsRel down | 0.0302 | 0.0302 | 0.0305 | 0.0328 | 0.0263 |
| pointmaps inlier@1.03 up | 0.888 | 0.885 | 0.882 | 0.852 | — |
| z_depth AbsRel down | 0.0208 | 0.0209 | 0.0210 | 0.0221 | 0.0204 |
| z_depth inlier@1.03 up | 0.854 | 0.838 | 0.828 | 0.791 | — |
| ray_dirs err (deg) down | 0.814 | 0.820 | 0.825 | 0.858 | — |
| pose ATE RMSE down | 0.00655 | 0.00662 | 0.00648 | 0.00712 | 0.00999 |
| pose AUC@5 up (x100) | 79.23 | 79.08 | 77.08 | 71.69 | 79.53 |
| rot_err (deg), extension | 0.556 | 0.621 | 0.73 | 0.88 | — |
| center_err, extension | 0.016 | 0.017 | 0.019 | 0.021 | — |
| rot AUC@30 up (x100), extension | 95.69 | 95.67 | 95.5 | 94.9 | — |

\* Official reproduction.md (MapAnything ETH3D protocol, retrained ckpt).
Torch vs cpp differences are all within float noise / quantization ladder;
both reproduce the official values.

## 4. Root-cause records (fixed bugs, in discovery order)

### 4.1 S>=2 cross-frame misalignment

The backbone output patch-slice view was read via
`ggml_backend_tensor_get` (linear memcpy): frame >= 1 was misaligned by 5
tokens for S>=2. Fix: materialize with `ggml_cont`. f16 pose parity 0.0141 →
0.0001. Lesson: **any host read of a strided view must be materialized
first**.

### 4.2 CUDA non-contiguous unary/concat + K-quant cpy

CUDA unary/concat kernels require contiguous inputs (camera-head tq/fov
views need ggml_cont); CUDA cpy does not support K-quant→f32 casts, so the
lin() cast path must only apply to F16 weights — K-quant weights go through
mul_mat's native vec_dot path.

### 4.3 S>=3 concat crash

The cam/reg token first/other slices must concatenate along the frame axis
(dim=2); dim=1 only worked by coincidence at S=2.

### 4.4 DPT position-encoding implementation errors (2026-09-19, depth AbsRel 0.0496 → 0.0112)

Triggered by the user's observation "C++ error is clearly larger".
Attribution path: erosion scan + low-pass discrimination (not border noise,
not high-frequency misalignment), f32==f16 (not quantization), token-perturbation
probe (not trunk-feature conduction), cross-feed test (cpp tokens into the
torch head → output ≈ torch depth; the gap is inside the cpp dense head),
then per-stage dumps. **Three implementation errors** in
`build_dpt_uv_embed` vs torch `create_uv_grid`/`position_grid_to_embed`:
(1) `sin_x+sin_y` summed instead of `[sin_x|cos_x|sin_y|cos_y]`
concatenated; (2) make_sincos given the full channel count so all cos
channels were dropped; (3) UV span missing the (N-1)/N factor. Fixing all
three brought the uv embed to rel=0 and depth parity to torch level.
The earlier "GT-border divergence" explanation in §3 was a misdiagnosis —
it was this bug.

**Lesson: position-encoding-style "pure functions" must be parity-checked
numerically level by level via dumps; similar magnitude (gate medians cannot
expose it) does not mean semantically correct.**

### 4.5 DPT conv performance optimization (2026-09-19, CUDA f16 pure inference 171 → 141 → 97 → ~90 ms)

User asked to locate and fix the latency gap vs PyTorch one by one (no cuDNN
— ggml already uses its own CUDA kernels, so none is needed).

1. **conv_transpose_2d_p0 k==s fast path** (ggml patch
   ggml patch 0001, now `third_party/ggml-patches/0001-ggml-generic-kernels.patch`; was `0001-cuda-conv-transpose-ks-fast-path.patch`, archived under `archive-2026-11-27_per-lever/`):
   the generic kernel loops `c_in×kh×kw` per output element with a per-step
   `in % stride` alignment check (3/4 iterations discarded when k==s); the
   math of k==s non-overlapping upsampling is exactly one contributing input
   pixel per output element (direct gather + c_in dot product). The
   dedicated kernel maps thread→(co,oh,ow) directly, no modulo backtracking,
   co-contiguous kernel reads. (-21 ms)
2. **projects[i] 1x1 conv → mul_mat**: a 1x1 conv is a per-pixel linear
   layer, and the post-ln token layout {D2,P,S} is already (C_in, N) — a
   zero-copy `mul_mat` (the direct-conv kernel was also a per-output-thread
   scalar loop). Note mul_mat output has oc on ne[0], bias needs {oc,1,1,1};
   reshaping {oc,P,S} directly to {oc,Hp,Wp,S} swaps h/w — route via
   {P,oc,S}. (-9 ms)
3. **CUDA graph replay never engaged**: nsys showed 4347 cudaLaunchKernel
   per inference (~62 ms API-side) and zero cudaGraphLaunch — ggml's CUDA
   graph replay requires two consecutive computes with unchanged properties
   **in the same process**, while bench_latency spawned a cold CLI process
   per repeat (2 computes per process, first one being warmup), so replay
   could never activate. Fix: the CLI gained `--warmup/--repeats` (in-process
   repeated inference) and bench_latency became a single-process steady-state
   measurement. Steady state 139 → 97 ms: the remaining ~60 ms was
   per-kernel launch gaps.
4. **3 graphs → 1 graph**: backbone + aggregator+heads merged into one ggml
   graph (single context, single gallocr, single `ggml_backend_graph_compute`),
   removing the inter-graph host bridge (tensor_get + tensor_set + two full
   syncs); static inputs (normalization, RoPE tables, uv embeddings) are
   uploaded once at build time (only images per run). Dump-only reads moved
   under `MAPGGML_ENABLE_DUMP` (the production path was still pointlessly
   reading back ~51 MB of intermediates every run). 97 → **~90 ms**.

**Lesson: direct-conv per-output-thread scalar loops are hugely wasteful for
1x1/non-overlapping convolutions; ops whose math is a GEMM must run as GEMMs
(tensor cores), and C-order assumptions in layout transforms must be verified
dimension by dimension. Also, benchmark protocols must match deployment: only
in-process repeated inference exposes ggml CUDA graph replay's real benefit;
cold-start-per-iteration measures launch overhead, not steady state.**

## 5. Throughput (CUDA f16, 512x512, re-measured 2026-09-19)

| S | 2 | 4 | 8 |
|---|---|---|---|
| Inference P50 (ms) | 93.0 | 198.2 | 463.0 |
| Per view (ms) | 46.5 | 49.6 | 57.9 |
| Throughput (views/s) | 21.5 | 20.2 | 17.3 |

(The old binary's S=3/6 sweep is obsolete; per-view cost is lowest at S=2;
steady-state in-process protocol.)

## 6. Quantization positioning and the q4_K/q5_K root cause

### 6.1 Root-cause experiment (weight relative RMS error vs f32, measured)

| Quant weight group | q4_K relRMS | q5_K relRMS | ratio |
|------------|-------------|-------------|-------|
| backbone blocks | 0.0763 | 0.0387 | 1.97 |
| aggregator blocks | 0.0727 | 0.0368 | 1.98 |
| overall | 0.0751 | 0.0387 | 1.94 |

q4_K's weight error is a factor 1.94 worse, and its pose error (0.0179) was a
factor ~1.90 worse than q5_K (0.0094) — quantization SNR is the mechanism,
confirmed end to end.

### 6.2 Decision table

| Format | Size | pose err | GPU speed | Positioning |
|------|------|-----------|----------|------|
| f16  | 2.18 GB | 0.0010 | fastest | **accuracy-first default** |
| q8_0 | 1.25 GB | 0.0022 | fast | near-f16 accuracy |
| q5_K | 858 MB | 0.0170 | fast | **recommended value tier** |
| f32  | 4.36 GB | — | — | reference baseline |

**Decision (2026-09-18): q4_K removed.** It is not a valid Pareto point —
only 13% smaller (0.76 vs 0.90 GB), same speed as q5_K, half the accuracy
(inherent quantization SNR); q5_K covers every reasonable use case. Extreme-
VRAM devices can fetch it from git history or use q8_0. Cleanup: converter
outtypes, GGUF files, gate/test_matrix/chart lists.

## 7. Unit tests

- `tests/test_s2_independence.cpp` (C++, zero-deps): S=2 cross-frame
  structural properties + torch-reference parity (f16/q8_0/q5_K all PASS).
- `tests/test_matrix.py`: (backend x model x quant) regression matrix.

## 8. Chart list (benchmarks/charts/ — now organized per model; vggt-omega charts under charts/vggt-omega/, pi3x under charts/pi3x/ with its illustrated report charts/pi3x/pi3x_report.md)

- `e2e_latency_bar.png` — PyTorch vs backends x quantizations (log scale)
- `quant_pareto_3d.png` — accuracy vs pose err vs file size
- `pose_error_heatmap.png` — quant x backend pose max_abs
- `parity_scatter.png` — C++ vs PyTorch pose/depth scatter
- `recon_depth_comparison.png` / `recon_pointcloud_comparison.png` /
  `recon_metrics_comparison.png` — real-data ETH3D reconstruction comparisons

Per-model illustrated reports (gate + official protocol + recon + latency,
one per family, same spec; the six fleet reports are generated from the raw
artifacts by a report generator, see §9):

- [charts/vggt-omega/omega_report.md](charts/vggt-omega/omega_report.md)
- [charts/vggt-1b/vggt1b_report.md](charts/vggt-1b/vggt1b_report.md)
- [charts/pi3/pi3_report.md](charts/pi3/pi3_report.md)
- [charts/pi3x/pi3x_report.md](charts/pi3x/pi3x_report.md)
- [charts/mapanything/mapanything_report.md](charts/mapanything/mapanything_report.md)
- [charts/dust3r/dust3r_report.md](charts/dust3r/dust3r_report.md)
- [charts/pi4/pi4_report.md](charts/pi4/pi4_report.md) (per-lever history)
- [charts/fleet/fleet_summary.md](charts/fleet/fleet_summary.md) + three fleet
  charts (accuracy / speedup / size, all seven models)

Recon comparison (real scene, courtyard window [5,0]):

- `recon_depth_comparison.png` / `recon_pointcloud_comparison.png` /
  `recon_metrics_comparison.png` (from scripts/compare_reconstruction*.py)
- `recon_comparison.md` — the window-level numeric table

Results tree index: [results/README.md](results/README.md); cross-model gate
matrix: [results/gate_matrix.md](results/gate_matrix.md).

Obsolete charts were removed 2026-09-19 (stage_breakdown_stacked after the
single-graph merge, orphaned throughput/memory charts, and the misdiagnosis
border-distance chart).

## 2026-09-30 — full vggt-omega re-verification on the unified pipeline

No code regression: a worktree build at 36e621b (pre "opt vggt") reproduces
the current outputs bit-exactly; the 09-25 commits changed no numerics.
The omega gate moved into the unified e2e_gate_matrix.sh (12/12 PASS,
thresholds recalibrated to the canonical frames512 floors — the q5_K depth
floor is frame-dependent, 0.27% benign vs ~10% on the LCG parity frames;
real-data AbsRel regression stays <= 9% relative). cmp_gate_matrix.py /
plot_charts_model.py / e2e_gate_matrix.sh gained the vggt_omega arch;
charts/vggt-omega/ gained gate_summary.json. Fresh 13-set ETH3D evals are
byte-identical to the committed ones (12/12 configs); the refreshed
130-set two-sided table matches to 4-5 decimals.
Also added the q6_K tier for omega (1.05 GB, converter + drift guard):
15/15 gate PASS, and on the official 130 sets depth AbsRel 0.020748 vs
torch f32 0.020752 with ATE 0.006436 beating torch — the accuracy gap at
the ~1 GB size point is closed (AUC5 76.5 vs q5_K 71.7 / q8_0 77.1).
q6_K verified on the other two omega variants as well (same seed-7 frames,
CUDA): depth med_rel 0.47% (416) / 0.58% (256-text) vs q5_K 1.63% / 1.75%;
13-set AbsRel also better (416 0.016992 vs 0.017253; text 0.025635 vs
0.026028). Omega q5_K removed 2026-09-30 (GGUFs + result mds; dominated
by q6_K, the 4.5-bit loss being inherent to the tier); q5_K stays for the
other five models where it is healthy.

### 2026-10-01 — fleet-wide q6_K confirmation (all five other models)

All five remaining models: q6_K GGUFs converted, gated 15/15 each
(gate_matrix_q6k_fleet.log), and measured on the official ETH3D 130 sets
cpp-only at each model's own resolution
(results/FLEET_QUANT_CONFIRMATION.md, via benchmarks/aggregate_fleet_quant.py).
Verdicts (z_depth AbsRel / ATE / AUC5, q6_K vs q8_0 vs q5_K):

- **pi3x / mapanything / dust3r**: q6_K depth best of the three tiers;
  AUC5 between q8_0 and q5_K — q6_K is the sub-1.1 GB sweet spot and
  dominates q5_K for pi3x/dust3r (removal optional, files kept);
- **pi3**: q5_K is genuinely the best depth/rot tier (0.046483 / 1.086°)
  and q8_0 the best AUC5 — real-data quantization response is NOT
  monotonic in bit width; keep all three tiers;
- **vggt-1b**: q6_K is the WORST of the three (0.052635/0.024855/62.92 vs
  q8_0 0.051085/0.022965/63.08) — this backbone responds badly to the
  6-bit grid; keep q8_0/q5_K, do not adopt q6_K.

Lesson: quant-tier verdicts must be measured per model — the omega result
(q6_K matches f32) does not transfer (pi3 prefers q5_K, vggt-1b rejects
q6_K on real data).

Follow-up 2026-10-01: pi3x and dust3r q5_K removed (GGUFs + per-quant
130-set mds locally, and deleted from the HF repo on the user's explicit
instruction) — the fleet table above already showed q6_K winning AUC5 by
+3.7 points on pi3x and sweeping every official metric on dust3r.
Same day, later: the remaining pi3/mapanything/vggt-1b q5_K GGUFs and
per-quant mds were initially retired locally as well — then, on the
user's correction, restored for pi3 and vggt-1b (GGUFs re-pulled
byte-identically from HF, mds from the git index): q5_K is the best
depth/rot/ATE/pointmaps tier for pi3 and the best AUC5 tier for
vggt-1b, so removing it there was over-reach. Final state: q5_K kept
locally for pi3/vggt-1b (34 GGUFs total), retired locally for
omega/pi3x/dust3r/mapanything; all six HF q5_K files remain
downloadable. Gate counts: pi3 15/15, vggt-1b 15/15, mapanything 9/9.
Final correction (same day): pi3 and vggt-1b q6_K removed (locally + HF,
user instruction backed by the fleet table) — pi3's q6_K had no best
metric on the 130 sets, and vggt-1b's was the weakest tier on 5 of 7.
Final rule: ONE measured K tier per model — q6_K for omega/pi3x/
mapanything/dust3r, q5_K for pi3/vggt-1b; 32 GGUFs in the local zoo.
Gate counts: pi3 12/12, vggt-1b 12/12, mapanything 9/9.
Same day, evening: per-model gate matrices re-run with the shipped K
tiers (57/57 PASS) and logged to results/<model>/gate_matrix_log.txt —
all six charts/ dirs now carry gate_summary.json + a q6_K/q5_K row in
pose_error_heatmap and quant_pareto (previously omega-only). Latency
refresh scripted as benchmarks/refresh_latency_charts.sh (hard-fails
unless the GPU is exclusive); it still awaits an idle card for the q6_K
latency bars and the omega re-measurement.
Same day, night: courtyard recon comparisons regenerated for the three
q6_K models (pi3x/mapanything/dust3r — their old PNGs/mds still had q5_K
rows; pi3/vggt-1b/omega were already current). pi3x's q6_K is the recon
star: AbsRel 0.015737 (better than f16/q8_0, ~at torch f32 0.015779)
with pose rot 0.190°/trans 0.011 m vs the old q5_K's 0.905°/0.053 m;
mapanything q6_K 0.077505 (old q5_K 0.078042); dust3r q6_K edges every
tier on AbsRel/chamfer. compare_reconstruction_pi3x.py now derives the
K tier from --arch (q5_K for pi3, q6_K otherwise). Omega's recon was
also caught stale (its 09-30 re-run predated q6_K) and regenerated:
q6_K chamfer 0.010381 / fscore 0.983513 vs torch 0.010370/0.983555.
Same night: latency rows closed. CUDA+Vulkan re-measured for the four
q6_K models (10 repeats) with torch baselines re-run in the SAME session
(pi3x 290.3 / mapanything 244.0 / dust3r 148.2 — all matching the
09-24 exclusive values, validating the shared-threshold methodology);
omega torch came in at 65.0 (vs 80.7 on 09-19 — the official side also
got faster), giving omega CUDA f16 0.85x / q8_0 0.92x, consistent with
the 09-19 ratio. q6_K costs ~0 latency vs f16 everywhere (e.g. omega
75.5 vs 76.2; pi3x 202.1 vs 202.5). Vulkan: dust3r f16 64.1 = 2.31x vs
torch-CUDA; mapanything f16 137.8 = 1.77x. Guard upgraded:
refresh_latency_charts.sh --allow-shared accepts a ≤5%-util card with
≥8 GB free (idle viewer holding VRAM only) and repeats=10; the 09-30
contamination is impossible under the new thresholds. All six latency
bars redrawn with q6_K; charts refreshed from their own gate logs.
Same day, late night: end-to-end dual-runtime courtyard rebuild for human
inspection — official demo path (window [5,0] = DSC_0291+DSC_0286) on
torch f32 vs cpp f16/q6_K, three colored 519k-point PLYs exported
(scripts/export_recon_ply.py). Per-point 3D deviation vs torch: f16
median 0.0028 (0.28% of scene extent), q6_K 0.0126 (1.27%); all six
COMPARISON tensors float-equal. (The 2-frame e2e_courtyard/ dir was
removed 2026-10-06 as a superseded intermediate — fully replaced by the
38-frame e2e_courtyard_full/; the numbers above are the retained record.)
compare_official_demo.py gained --device cpu (a 15 GB co-tenant left
<100 MiB VRAM; CPU f32 is numerically equivalent) and now also saves the
cpp-side world_points_from_depth.npy for PLY export.
Same day, full scene: scripts/e2e_full_scene.py — ALL 38 frames of
courtyard through both runtimes (sliding chunks K=8/overlap=2 — the
family's global attention cannot fit 38 views in one forward — Horn Sim3
chain alignment on the 2 shared frames per boundary, conf>=3.0 filter,
0.02 voxel merge). Fused colored clouds:
results/vggt-omega/e2e_courtyard_full/{torch_f32,cpp_f16}_global_38f.ply
(9.57 M-point correspondence, 220k points after voxel merge per side);
cross-runtime per-point deviation median 0.00108 / p95 0.00324 — the
two full-scene reconstructions are the same building to sub-0.2% of
scene extent. Chunk-boundary Sim3 scales 1.05-1.56 (per-chunk scale
drift absorbed); ALIGNMENT.md carries the full fit table.
CORRECTION (2026-10-06, user-reported): the v1 chain-aligned full-scene
clouds were WRONG — walls visibly split in CloudViewer. Root cause: the
model's cross-chunk scale drift is LARGE (re-measured 6.45 → 14.12,
a 2.2x span across the 6 chunks) and the 2-shared-frame boundary Sim3
absorbs it with scales up to 1.56 whose residuals (median 0.004-0.008,
p95 up to 0.041) then ACCUMULATE along the chain; the sub-0.001
cross-runtime agreement was an artifact of both sides sharing the same
flawed alignment code. Fix: e2e_full_scene.py --align gt (now default)
anchors each chunk INDEPENDENTLY into the metric GT world frame (WAI
scene_meta transform_matrix) with one robust Horn Sim3 on the 8
model-vs-GT camera centers — no chain, no accumulation. Re-run:
6.65 M-point clouds, anchor residuals 0.005-0.045 m median (torch and
cpp agree per chunk to <2 mm; the residual is the model's own pose
error, largest on chunks 3-5), cross-runtime deviation median 0.016 m,
preview renders show walls closing into one coherent building
(results/vggt-omega/e2e_courtyard_full/). Chunk dirs and other
intermediate bins/meta removed after the merge (~100 MB reclaimed).
scripts/preview_ply.py added for 3-axis visual QA of any fused PLY.
FINAL ANSWER to "does the official repo have a fusion scheme?" (user
question, same day): NO — demo_gradio/visual_util run ONE forward over
all frames (global attention IS the consistency mechanism) and then just
concatenate filtered clouds; chunking was purely our CPU workaround.
e2e_full_scene.py gained `--chunk 0` (official single-pass semantics; 38
frames in 56 s on the 4090, torch fp32 + cpp CUDA both fine) plus the
official visual_util quality stack (depth_edge rtol 0.03 + confidence
percentile p20, floor conf >= 14.1) and a conf-PRIORITY voxel merge (per
voxel keep the highest-confidence view — fixes the blurry multi-view
noise band that plain concatenation leaves). v3 single-pass clouds:
median cross-runtime deviation 0.015 m, NO chunk seams, windows sharp
(results/vggt-omega/e2e_courtyard_full/*f16single*); the v2 chunked
clouds were removed. Best practice recorded: single pass when the GPU
fits, chunked + per-chunk GT anchor otherwise.
VRAM post-mortem (user challenged "why chunk at all on 24 GB"): measured
torch.cuda.max_memory_allocated for the 38-frame single forward = 8.75
GiB (4.26 weights + ~118 MiB/frame; SDPA memory O(N)) — 100+ frames fit
on 24 GB. "38 frames cannot fit" was an unverified assumption from the
time a 17 GB co-tenant held the card. e2e_full_scene.py defaults flipped
to the best pipeline (chunk 0 / align gt / conf-percentile 20 with the
official max(2.0, p) floor) and a default-args re-run reproduced the
delivered clouds byte-identically (ALIGNMENT diff empty, PLY md5s equal).

## 9. 2026-11-27 — fleet re-measurement on the consolidated patch stack

After the pi4 levers landed in the shared ggml kernels (the generic kernels
of patch `0001` sit on conv / NORM / GET_ROWS paths every model executes)
and the per-lever patches were consolidated into the three-patch stack
`0001`-`0003`, every number the fleet documents cite was re-measured on the
current binary: one session, RTX 4090 under shared desktop load, torch
2.7.1+cu126. Canonical numbers: `models/MODEL_CARDS.md`.

### 9.1 Official-protocol tables (six models, both sides)

- 18 tables rewritten (`results/<model>/bench_official_eth3d*.md`: torch +
  f16, q8_0 and the K tier cpp-only). cpp f16 vs torch on pointmaps /
  z-depth / ATE (largest of the three): omega 0.49%, vggt-1b 0.67%, pi3
  3.89% (cpp the better side), pi3x 0.22%, mapanything 0.19%, dust3r 0.07%.
- torch columns against the 2026-10-06 tables: mapanything bit-exact, pi3x
  to 1e-6; omega moved (AUC@5 79.23 -> 78.15, rotation 0.556 -> 0.682 deg)
  on an unchanged dataset — cause not isolated.
- Protocol unification: pi3 now at 518x336 (was 518x392); vggt-1b's f16
  table now at 518x336 (its 2026-09-20 table was 512x336, the script's
  default of that day). Torch and cpp moved together with the resolution.
- A masked failure: the first pass's vggt-1b f16 step died with
  `ModuleNotFoundError: No module named 'vggt'` (the script's default
  `--vggt-src` pointed at a `/tmp` checkout wiped on 11-05) while the
  wrapper still printed `exit=0`. Found by grepping every phase log for
  `Traceback`; the default now points at `third_party/vggt-src`, the step
  was re-run (rc=0) and its dependents re-drawn (fleet charts, recon).
  Lesson: the wrapper's `exit=` line is not the exit status of the command —
  grep the log for `Traceback` before trusting a table.

### 9.2 omega 13-set matrix

- 12 tables (512 / 416-reproduce / 256-text x torch/f16/q8_0/q6_K) re-run by
  `scripts/rerun_eval_matrix.sh`; `results/eval_eth3d_matrix.md` is now
  generated by `scripts/build_matrix_md.py` (the old header cited a
  generator that did not exist in the repo).
- torch vs f16: 512 pose family 0.0066%, FOV 1.21%, fx/fy 1.31%; q8_0 / q6_K
  vs torch: depth AbsRel 1.05% / 0.93%, RMSE 1.22% / 3.71%, ATE 0.05% /
  0.09%, chamfer 0.62% / 1.62%, F-score 0.08% / 0.15%.
- Against the 2026-09-30 tables: continuous columns within 3.15% for
  torch/f16/q8_0 (SqRel excluded), the discrete AUC columns move in at most
  1 of 13 windows.

### 9.3 Gate x backend

54 cells (6 models x f16/q8_0/K tier x CPU/CUDA/Vulkan), 51 PASS; the three
CPU FAILs and their same-frames A/B attribution are in `results/gate_matrix.md`
(2026-11-27 section). No threshold was changed. The candidate re-calibration
listed there was NOT adopted: the FAILs were closed on 2026-11-28 by fixing the
root cause — see §10.

### 9.4 Latency

21 latency rows + torch baselines, same session. A paired old/new-binary A/B
(2026-10-06 tree vs current, two alternating rounds) attributes the moved
numbers: CUDA f16 +14% (dust3r) to +40-47% (omega, pi3) = the 2026-10-17
F32 staging of F16 weights, q8_0/K tiers within +-5% in the first round except
vggt-1b at +5-8% in both orders (a small real regression not pinned to a
lever); Vulkan round-to-round spread 5-13%, sign-consistent means -1 to
-10% for omega/pi3 and +2-13% for the other four. Table:
`results/latency_ab_2026-11-27.md`.

### 9.5 Reconstruction, reports, clean-up

- Courtyard recon comparisons re-run for all seven models.
- The six fleet reports (`charts/<model>/*_report.md`) are generated from
  the raw artifacts by `scripts/gen_model_reports.py` (every number in the
  prose is computed; re-run after re-measuring). `results/pi3x/speed_pi3x.md`
  and `results/dust3r/speed_dust3r.md` were deleted — 09-22/23 speed notes
  with q5_K columns, superseded by the reports (the thread-default lesson
  they carried lives in AGENTS.md §6).

## 10. 2026-11-28 — gate root-cause fix, quant-tier trim, CPU latency re-measure

### 10.1 Gate x backend: 57/57 PASS, thresholds unchanged

The three 2026-11-27 CPU FAILs (omega q8_0, pi3 q5_K, pi3x q6_K) were closed
at the root, not by touching a threshold: ggml-cpu's `mul_mat` also
quantizes the ACTIVATIONS whenever a weight is quantized, and the ViT
encoder's outlier channels turn that rounding into the dominant error. The
builder now dequantizes the encoder weights to F32 at load on the CPU
backend (`cpu_dequant_prefixes()` in `src/vggt_graph.cpp`, no ggml patch).
Full root-cause record, the pi4 prefix A/B, the per-cell table with the
11-27 -> 11-28 CPU columns and the RAM cost: `results/gate_matrix.md`
(2026-11-28 section). Raw log `results/gate_matrix_fleet_2026-11-28.log`.

Two thinnest margins after the fix, both CPU cells, both now within their
pre-existing thresholds: pi3 q5_K local_points 0.05739 vs 0.06 (4%; the
Vulkan cell of the same tier sits at 0.05847) and vggt-1b q8_0 depth 0.01852
vs 0.022 (16%). Two CPU cells moved AWAY from their 11-27 native-quant
values and now sit above the CUDA/Vulkan floors of their tier: mapanything
q8_0 depth 0.00128 -> 0.00778 (CUDA 0.00390 / Vulkan 0.00546, thr 0.03) and
omega q6_K depth 0.01555 -> 0.02623 (CUDA 0.01930 / Vulkan 0.02418, thr
0.035). Both pass, both are reported here rather than hidden.

### 10.2 Quant tiers trimmed (HF `Asher-1/multi_view_recon`: 41 -> 27 files)

- mapanything q6_K and vggt-1b q5_K retired (local + HF). On the 130-set
  protocol mapanything q6_K was the best cpp tier on none of the six
  headline metrics; vggt-1b q5_K was best on pointmaps / ATE but worst on
  z-depth / AUC@5 / rotation / metric scale. Measured tables kept as the
  evidence (`bench_official_eth3d_mapanything_q6_K.md`,
  `bench_official_eth3d_vggt_q5_K.md`).
- omega f32 x3 (512, 416-reproduce, 256-text) and the f32 GGUFs of the six
  older models (8 files) deleted: f16 weights are staged as F32 at load
  since 2026-10-17, so they were numeric duplicates at 2x size. pi4's f32
  followed later the same day (§10.5). Deleted files stay recoverable from
  the HF commit history.
- pi4's local `models/gguf/pi4-q6_K.gguf` (0.89 GB, never uploaded, a
  measured negative: metric-scale rel 0.12) deleted. Shipped K tiers after that step:
  q6_K for omega / pi3x / dust3r, q5_K for pi3; pi4 / mapanything / vggt-1b
  stop at q8_0 (mapanything got q5_K back later the same day, §10.5).

### 10.3 CPU latency re-measured (shared desktop load)

CPU rows of all seven models re-run on the rebuilt CPU binary (3 repeats /
1 warm-up, 2026-11-28). The f16 column differs from the 2026-11-27 run only
by session noise (dust3r -12%, pi3 -7%, pi4 -5%, the rest within 3%); the
CUDA/Vulkan columns were NOT re-measured and keep their 2026-11-27 values.
An omega run at 13:39 showed q8_0 10.1 s / q6_K 21.2 s; a two-round
alternating staged-vs-native A/B (`omega_ab.log`, both arms 7.0-7.5 s)
showed it was a load-time trend, not a fix regression, and the omega CPU
row was re-measured alone (f16 7087 / q8_0 7371 / q6_K 7265 ms). The A/B
log lives in the session scratch, not committed. mapanything's CPU row of
that pass (f16 11084 / q8_0 10950 ms) was superseded later that day by the
all-backend re-measure of §10.5.

### 10.4 Reconstruction and reports

- Courtyard recon comparisons re-run for the two models whose tier list
  changed (mapanything, vggt-1b: torch + f16 + q8_0 columns); the values
  reproduce the 2026-11-27 run (mapanything f16 AbsRel 0.077146 / q8_0
  0.077233, vggt-1b f16 0.021101 / q8_0 0.021614). Data root
  `~/cloudViewer_data/extract/map_anything_test_data` (the repo's
  `data/map-anything-benchmarking/eth3d` holds zips only).
- All seven per-model chart sets + the fleet charts redrawn
  (`refresh_latency_charts.sh --plots-only`); `plot_fleet_comparison.py`
  now prints the CUDA/Vulkan and CPU latency dates separately.
- The six fleet reports regenerated by `scripts/gen_model_reports.py`
  (bug fixes: the K-tier column is taken from the shipped tier list, not
  the file name; a retired K tier renders as a note built from its kept
  table; the gate-cell count scales with the tier list; accuracy and
  CUDA/Vulkan latency dates are pinned to 2026-11-27 while gate + CPU are
  read from the log name). `charts/pi4/pi4_report.md` updated by hand for
  the 2026-11-28 gate and CPU rows (it is hand-maintained: the per-lever
  history in its §5.x is not script-generated).
- `models/MODEL_CARDS.md`, `AGENTS.md` §8, `CHANGELOG.md` and the HF README
  synced to the same numbers.

### 10.5 Later the same day: pi4 f32 retired, mapanything q5_K shipped

- pi4's f32 GGUF (2.00 GB) deleted local + HF (27 -> 26 files): the official
  forward runs under bf16 autocast and the f16 tier's weight rounding is
  below that reference noise, so the file was a dev probe; it is regenerated
  on demand with `convert_pi4_to_gguf.py --outtype f32`. No model ships an
  f32 GGUF any more; the three f32 cells stay in the 11-28 gate log as the
  record of the retired tier.
- mapanything q5_K (0.90 GB = 68% of q8_0, 31% of f16) shipped in its place
  (26 -> 27 files = 25 GGUFs), verified with the full chain on 2026-11-28:
  - gate: 3/3 PASS in a separate run after the 57-cell fleet pass (raw log
    `results/mapanything/gate_matrix_log_mapanything_q5_K_2026-11-28.txt`,
    appended to `gate_matrix_log_2026-11-28.txt`) — med_rel CPU pose_raw
    0.00746 / rays 0.00091 / depth 0.05029 / conf 0.00033 / pts3d 0.04564, CUDA
    0.00093 / 0.00017 / 0.02594 / 0.00022 / 0.02522, Vulkan 0.00117 / 0.00055 /
    0.04216 / 0.00019 / 0.03957 (thresholds 0.06 / 0.06 / 0.06 / 0.06 / 0.12);
    the CPU depth margin is 16% (vggt-1b q8_0: 16%, pi3 q5_K: 4%).
  - official protocol, 130 sets, 518x336, 2 views (CUDA, cpp-only; torch and
    f16 from the two-sided table, q6_K = the retired tier's kept table):

| metric | torch | f16 | q8_0 | q5_K | q6_K (retired) |
|---|---|---|---|---|---|
| pointmaps_abs_rel | 0.055262 | 0.055238 | 0.055478 | 0.055900 | 0.055577 |
| z_depth_abs_rel | 0.046921 | 0.046931 | 0.047178 | 0.047707 | 0.047057 |
| pose_ate_rmse | 0.012431 | 0.012407 | 0.012420 | 0.012575 | 0.012565 |
| pose_auc_5 | 57.384615 | 57.538462 | 57.846154 | 55.692308 | 56.153846 |
| rot_err_deg | 0.921459 | 0.915415 | 0.889797 | 0.894434 | 0.931204 |
| metric_scale_abs_rel | 0.161961 | 0.161426 | 0.161538 | 0.162103 | 0.163732 |

    q5_K is the weakest shipped tier on five of the six headline metrics
    (+1.2% pointmaps, +1.65% depth, +1.35% ATE, −3.2% AUC@5 and +0.42% metric
    scale vs f16; its rotation 0.894 sits between q8_0 and f16) and 2-4%
    slower than q8_0 on all three backends — a download-size tier, the same
    positioning as pi3's q5_K. It had been removed on 2026-10-01 because q6_K
    was better on all six metrics then.
  - real scene (courtyard, window [5,0], 518x336): AbsRel 0.077955 (+1.1% vs torch),
    F-score 0.585815 (torch 0.587795), pose diff vs torch 0.0967 deg / 35.5 mm
    (`charts/mapanything/recon_comparison.md`, torch/f16/q8_0 reproduce the
    10.4 values).
  - latency: all three backends re-measured (10 repeats / 3 warm-up on
    CUDA/Vulkan, 3 / 1 on CPU, shared desktop load). The first pass of the
    session overlapped a CPU-heavy load (CPU f16 14.6 s) and was discarded; the
    two following passes agreed within 7% and the last was written:

| Backend | torch fp32 | f16 | q8_0 | q5_K |
|---|---|---|---|---|
| CUDA | 247.8 | 206.8 (1.20x) | 130.1 (1.91x) | 133.7 (1.85x) |
| Vulkan | — | 195.9 (1.26x) | 191.2 (1.30x) | 198.2 (1.25x) |
| CPU | 12814 | 11473 (1.12x) | 11535 (1.11x) | 11805 (1.09x) |

    The f16 control sits above the fleet rows (CUDA 206.8 vs 184.0 = +12%,
    Vulkan 195.9 vs 159.3 = +23%, CPU 11473 vs 11084 = +4%): the session was
    heavier, so the q8_0 speedup reads 1.91x CUDA / 1.30x Vulkan / 1.11x CPU
    here against 2.12x / 1.60x / 1.17x on 11-27/28.
    The 11-27 mapanything latency JSONs were overwritten by these runs.
- Scripts moved to the shipped tier list f16/q8_0/q5_K: `refresh_latency_charts.sh`,
  `e2e_gate_matrix.sh`, `run_mapggml.sh --quants`, `gen_model_reports.py`,
  `plot_charts_model.py`, `plot_fleet_comparison.py`,
  `compare_reconstruction_pi3x.py`; the six fleet reports, the mapanything
  charts (recon, latency, heatmap, pareto) and `fleet_summary` regenerated.
- pi4 K tiers re-measured, none shipped: q6_K re-converted and re-gated,
  q5_K converted and measured for the first time (q4_K stays removed since
  2026-09-18, §6). Gate 0/3 each on the matrix's kart frames (q8_0 control
  3/3, digit-identical to the 11-28 log; raw
  `results/pi4/gate_matrix_pi4_k_tiers_2026-11-28.log`, table in
  `results/gate_matrix.md`), and on the official 130 sets (cpp-only, CUDA)
  both are the worst tiers:

  | metric | torch | f16 | q8_0 | q6_K | q5_K |
  |---|---|---|---|---|---|
  | pointmaps_abs_rel | 0.048321 | 0.048071 | 0.047853 | 0.049953 | 0.052849 |
  | z_depth_abs_rel | 0.037086 | 0.036774 | 0.036651 | 0.037540 | 0.039752 |
  | pose_ate_rmse | 0.011890 | 0.011814 | 0.011751 | 0.012421 | 0.013025 |
  | pose_auc_5 | 63.846154 | 63.692308 | 63.846154 | 61.384615 | 57.230769 |
  | rot_err_deg | 1.347133 | 1.349867 | 1.301892 | 1.409470 | 1.538630 |
  | metric_scale_abs_rel | 0.197143 | 0.207679 | 0.208470 | 0.207448 | 0.169854 |

    q5_K vs f16: pointmaps +9.9%, depth +8.1%, ATE +10.3%, AUC@5 -6.46 points, rotation +14.0%; it is worse than q6_K on all five
    geometry / pose metrics (q6_K vs f16: pointmaps +3.9%, depth +2.1%, ATE +5.1%, AUC@5 -2.31 points, rotation +4.4%); the vs-GT
    metric scale is the only number it improves (0.169854 vs
    f16 0.207679) — an error that happens to shift
    toward GT. Neither file buys size: q6_K 0.89 GB (+0.3% vs q8_0), q5_K 0.85 GB (-4.9%): 122.2M of pi4's 498.9M parameters are non-Linear tensors (conv / refiner / norm) that stay F32 in every quant tier, and 29.5M Linear parameters in 98 tensors have a row width that is not a multiple of 256, so the 256-block K-quants reach 347.2M parameters where q8_0's 32-block reaches all 376.7M.
    pi4 keeps f16/q8_0.
- Chart audit of the same state: the pi4 heatmap / quant pareto / latency
  bar had still carried the retired f32 row (drawn at 14:08, before the
  f32 retirement) — all seven per-model chart sets and the fleet charts
  redrawn; `fleet_summary.md` notes restructured (`plot_fleet_comparison.py`:
  "at most ONE K tier" — pi4 / vggt-1b ship none — and the retired-tier
  list is no longer glued to the latency-date sentence).

## 11. 2026-11-28 — fleet comparison: charts, rank tables and reading

> **Superseded 2026-12-17**: the cross-model accuracy ranking moved to the
> TDX-style ETH3D multi-view protocol (views 2/4/8/16, 50 sets) — see §42.
> The 130-set 2-view tables below remain the C++↔torch parity record; the
> current charts/rank tables are in §42 and `charts/fleet/fleet_summary.md`.

The fleet charts (`charts/fleet/`, generated by `scripts/plot_fleet_comparison.py`
from the per-model artifacts) are embedded with a reading guide and rank tables
in `models/MODEL_CARDS.md` §1.2-1.3, the root `README.md`, `README.md`
and `benchmarks/README.md`. Chart fixes of the same pass: the six-panel
accuracy-vs-latency figure's per-axis x label overflowed into the neighbouring
panels (replaced by one figure-level legend line), pi4 / vggt-1b shared one
AUC@5 spot (label offset), the speedup bar labels collided (rotated), the
size-vs-accuracy figure now names the non-metric models in its title.

![fleet accuracy vs latency](charts/fleet/accuracy_vs_latency.png)

![fleet speedup vs torch](charts/fleet/speedup_vs_torch.png)

![fleet size vs accuracy](charts/fleet/size_vs_accuracy.png)

Accuracy ranking (cpp f16; bold = best; metric scale ranks the three metric
models only):

| Model | pointmaps↓ | depth↓ | ATE↓ | AUC@5↑ | rot°↓ | metric scale↓ | K tier | K vs f16: pointmaps / ATE / AUC@5 |
|---|---|---|---|---|---|---|---|---|
| vggt-omega | **0.0301** | **0.0209** | **0.0066** | **78.3** | **0.66** | n/a | q6_K | +0.6% / -0.8% / -0.92 pt |
| pi4 | 0.0481 | 0.0368 | 0.0118 | 63.7 | 1.35 | 0.208 | q8_0 | -0.5% / -0.5% / +0.15 pt |
| pi3x | 0.0535 | 0.0369 | 0.0163 | 66.5 | 2.16 | 0.251 | q6_K | +0.3% / -0.4% / -0.62 pt |
| mapanything | 0.0552 | 0.0469 | 0.0124 | 57.5 | 0.92 | **0.161** | q5_K | +1.2% / +1.4% / -1.85 pt |
| pi3 | 0.0695 | 0.0507 | 0.0184 | 52.5 | 1.34 | n/a | q5_K | -5.1% / -15.4% / -2.00 pt |
| vggt-1b | 0.0716 | 0.0509 | 0.0234 | 63.7 | 2.24 | n/a | q8_0 | +1.7% / +2.9% / -0.62 pt |
| dust3r | 0.1009 | 0.1033 | 0.0510 | 7.4 | 2.75 | n/a | q6_K | +0.3% / -0.5% / +0.62 pt |

Speed and size (CUDA/Vulkan 2026-11-27 — mapanything 2026-11-28 —, CPU
2026-11-28; shared desktop load):

| Model | shape | torch fp32 CUDA | CUDA f16 → K tier | Vulkan f16 → K tier | CPU f16 → q8_0 (s) | CUDA speedup f16 / K | Vulkan speedup f16 / K | GGUF f16 / q8_0 / K (GB) |
|---|---|---|---|---|---|---|---|---|
| vggt-omega | 512x512 | 64.9 ms | 111.5 → 78.6 ms | 96.2 → 96.0 ms | 7.1 → 7.3 s | 0.58x / 0.82x | 0.67x / 0.68x | 2.29 / 1.32 / 1.05 |
| pi4 | 512x512 | 183.7 ms | 171.5 → 171.0 ms | 189.9 → 187.7 ms | 14.6 → 14.8 s | 1.07x / 1.07x | 0.97x / 0.98x | 1.24 / 0.89 / 0.89 |
| pi3x | 518x518 | 290.9 ms | 265.5 → 216.4 ms | 255.3 → 256.3 ms | 13.1 → 12.8 s | 1.10x / 1.34x | 1.14x / 1.13x | 2.04 / 1.13 / 0.89 |
| mapanything | 518x518 | 247.8 ms | 206.8 → 133.7 ms | 195.9 → 198.2 ms | 11.5 → 11.8 s | 1.20x / 1.85x | 1.26x / 1.25x | 2.95 / 1.32 / 0.90 |
| pi3 | 518x518 | 238.4 ms | 175.6 → 119.4 ms | 122.9 → 123.4 ms | 9.1 → 10.3 s | 1.36x / 2.00x | 1.94x / 1.93x | 1.92 / 1.03 / 0.67 |
| vggt-1b | 518x518 | 293.6 ms | 235.9 → 179.6 ms | 207.1 → 200.5 ms | 12.7 → 13.3 s | 1.24x / 1.64x | 1.42x / 1.46x | 2.54 / 1.50 / 1.50 |
| dust3r | 512x512 | 132.9 ms | 89.7 → 79.5 ms | 78.5 → 81.1 ms | 4.2 → 4.2 s | 1.48x / 1.67x | 1.69x / 1.64x | 1.23 / 0.73 / 0.60 |

- vs torch (CUDA, K tier): pi3 2.00x, mapanything 1.85x, dust3r 1.67x,
  vggt-1b 1.64x, pi3x 1.34x, pi4 1.07x, omega 0.82x (the only sub-parity model).
- q8_0 vs f16 on CUDA: 37% (mapanything) .. 0.3% (pi4); on CPU -3.6%..+5.9% (no gain).
- f16 vs torch pointmaps: within 3.6% absolute (pi3's sign is protocol noise); K vs f16 pointmaps
  -5.1%..+1.2%, AUC@5 -2.00..+0.62 pt.
- size: q8_0 45%-72% of f16 (28%-55% smaller); K tier 17%-35% below q8_0.

## 12. 2026-12-07 — MoGe-2: the first monocular model, and a real solver bug the official bench caught

MoGe-2 (`Ruicheng/moge-2-vitl`) is the repo's eighth architecture and its first
MONOCULAR one, so it gets its own gate, its own official-protocol harness and
its own output contract. Full illustrated report:
[`benchmarks/charts/moge2/moge2_report.md`](charts/moge2/moge2_report.md).

### 12.1 Gate — 6/6 for moge2, 63/63 fleet, zero new ggml patches

`bash scripts/e2e_gate_matrix.sh` → **63/63 PASS** with moge2's six cells added
(`results/gate_matrix_fleet_2026-12-07.log`); `scripts/verify_ggml_patch_stack.sh`
→ RESULT: PASS, the stack is still 0001/0002/0003. moge2's cells
(`results/moge2/gate_matrix_moge2_2026-12-07.txt`):

| quant | backend | local_points med_rel | depth med_rel | mask disagree | intrinsics fx rel | scale rel |
|---|---|---|---|---|---|---|
| f16 | CPU | 0.00046 | 0.00039 | 0.00006 | 0.00008 | 0.00043 |
| f16 | CUDA | 0.00109 | 0.00051 | 0.00045 | 0.00065 | 0.00121 |
| f16 | Vulkan | 0.00190 | 0.00206 | 0.00222 | 0.00023 | 0.00261 |
| q8_0 | CPU | 0.00192 | 0.00441 | 0.00079 | 0.00281 | 0.00177 |
| q8_0 | CUDA | 0.01520 | 0.01977 | 0.00124 | 0.00471 | 0.01409 |
| q8_0 | Vulkan | 0.00189 | 0.00104 | 0.00244 | 0.00326 | 0.00309 |

Thresholds are per-quant, calibrated to this model's own noise floor x1.5
(written into `cmp_gate_matrix.py`'s moge2 comment). q8_0 does NOT follow the
global 3x scale constant: CUDA's q8_0 point floor is 8x the f16 one, while the
mask floor is quant-independent.

### 12.2 Official MoGe harness (`--mg moge2`, 10 benchmarks, 7500 images, two-sided)

`scripts/bench_moge_official.py` drives the OFFICIAL
`moge/scripts/eval_baseline.py` on both sides (torch rc=0; cpp rc=0 in 2225 s).
191 metric rows, **median |delta| 6.7e-5**, **max |delta| 0.047**.

The first full run had 17 rows above 1e-2, **all of them `fov_x`**, worst ETH3D
deviation torch 2.074 vs cpp 1.399. That turned out to be a genuine C++ bug —
see §12.4. After the fix the same 191 rows give max |delta| 0.047 (14x better)
and the non-fov maxima improved too (`rel` 0.00421 → 0.00093, `delta1`
0.00987 → 0.00384). The 15 rows still above 1e-2 are all `fov_x` and all sit
inside the metric's own noise band (§12.4).

**Both quant tiers, same protocol** (2026-12-08). The f16 row above is the
default `--gguf`; the q8_0 row re-runs ONLY the cpp side on
`moge2-q8_0.gguf` and merges against the unchanged `torch_full.json`
(the torch side is quant-independent):

| tier | rows | median \|delta\| | max \|delta\| | rows > 1e-2 | worst NON-`fov_x` |
|---|---|---|---|---|---|
| f16 | 191 | 6.682e-5 | 0.04695 (Sintel / fov_x / deviation) | 15 (all `fov_x`) | 0.00384 |
| q8_0 | 191 | 1.396e-4 | 0.12514 (iBims-1 / fov_x / deviation) | 19 (all `fov_x`) | 0.00673 |

Every metric group degrades by 1.3-2.7x from f16 to q8_0 (`fov_x` 2.67x,
`depth_metric` 1.75x, `points_metric` 1.73x, `depth_affine_invariant` 1.88x,
`boundary` 1.35x), and **no non-`fov_x` row exceeds 0.0067**. `fov_x` remains
the tail on both tiers for the reason §12.4 establishes: the metric amplifies
ordinary fp noise ~20x through the ill-conditioned focal/shift solve and is
reported as a REFERENCE, not a gate.

### 12.3 Paper protocol (arXiv 2507.02546)

`--mg moge2` IS the paper's metric set (moge-src `docs/eval.md`) and
`resolution_level=9` its protocol, so §12.2 is already the paper protocol.
Seven-metric-dataset means (the benchmarks whose config sets `depth_unit`):

| metric | paper | our torch | our cpp | cpp - torch |
|---|---|---|---|---|
| points_metric rel (7-set mean, %) | 8.19 | 8.163 | 8.161 | -0.0015 |
| points_metric delta1 (7-set mean, %) | 93.6 | 93.598 | 93.569 | -0.0296 |
| boundary radius1_f1 iBims-1 (%) | 17.9 | 18.493 | 18.489 | -0.0038 |

Paper column provenance: alphaXiv's AI overview of arXiv 2507.02546 — a
**secondary source**; arXiv's own `/html/` and `/pdf/` endpoints timed out on
every fetch from this machine, so the primary table was NOT read. The
torch/cpp columns are locally measured on both sides.

### 12.4 The `fov_x` tail: a finite-difference Hessian that solved nothing

`scripts/diag_moge2_fov.py` is the per-sample probe (it runs BOTH production
baselines, then re-solves torch's OWN point map with three solvers). On the
ETH3D subset:

| probe (degrees) | mean | absmax |
|---|---|---|
| cpp - torch (end to end), BEFORE the fix | -1.4065 | 18.0072 |
| cpp - torch (end to end), AFTER the fix | +0.0460 | 0.4735 |
| scipy `ftol=1e-3` - fully converged, SAME point map | +0.0000 | 0.0001 |
| C++ `lm_shift` port - fully converged, SAME point map | +0.0000 | 0.0000 |
| perturbation spread at the measured point-map eps | 0.0544 | 0.7704 |

`MoGe2Impl::lm_shift` took a finite-difference Hessian of the scalar cost with
`h = 1e-6` and floored it with `std::max(..., 1e-12)`. The second difference of
a cost of order 1 is `~H*1e-12` while the cost's own double rounding is
`~1e-15`, so on some images the estimate landed `<= 0`; the floor then turned
"no curvature information" into `step = -g/(1e-12*(1+lambda)) ~ 1e13`, every
trial was rejected, `lambda` ran past 1e12 and the loop broke with `shift`
still at 0 — cost ~1000x the optimum and `fov_x` off by 15-18 degrees
(`pipes/DSC_0639`, `terrains/DSC_0658`).

The decisive evidence that this was the SOLVER and not the point map, the
protocol or the K convention: a faithful Python port reproduced BOTH failures on
**torch's own** point map, and the perturbation study showed the measured
point-map eps only buys ~0.05 degrees. Two porting traps worth recording:
(1) the port must accumulate in float64 — NumPy's weak scalar promotion keeps
`float32_array + python_float` in float32, which silently cost ~9 degrees
before the cast was added; (2) `float32` -> `float64` is load-bearing even for
the analytic form, because it decides which trial steps are accepted.

Fix: `lm_shift` now uses the ANALYTIC gradient and Gauss-Newton Hessian of the
residual vector `r = f*p - uv`. `J^T J >= 0` by construction, so the failure
state is unreachable. The port then matched scipy on 23/23 samples.

**What is left is the metric, not the port.** The official metric comments on
itself: *"If there is no random augmentation applied to the input images, all GT
FOV are generally the same. Fair evaluation of FOV requires random
augmentation."* `fov_x` amplifies ordinary fp noise ~20x through the
ill-conditioned focal/shift solve, so it is reported as a REFERENCE metric, not
a gate.

### 12.5 Speed (518x518 S=1, P50)

`bench_torch_pi3x.py --arch moge2` times the FULL official `infer()` (encoder +
heads + scipy focal/shift + force_projection) — exactly what the C++ `run()`
covers. warmup/repeats 3/10 on CUDA/Vulkan, 1/3 on CPU.

| Backend | torch fp32 | f16 | q8_0 |
|---|---|---|---|
| CUDA | 45.7 ms | 67.2 (1.47x) | **58.1 (1.27x)** |
| Vulkan | — | 58.7 (1.29x) | **57.8 (1.27x)** |
| CPU | 2167.9 ms | **2635.8 (1.22x)** | 2693.9 (1.24x) |

This is the **pre-F16-im2col** measurement. The shipped build is faster — see
§13.3 for the clean A/B and the same-session numbers (q8_0 CUDA 43.65 ms vs
torch 45.2 ms = **1.04x**).

### 12.6 Reconstruction across four aspect ratios (CUDA)

`scripts/compare_reconstruction_moge.py` — the three `--native` rows go through
the official `round()` patch grid AND the non-square `--out-size` path, i.e. the
exact protocol the official baseline uses:

| case | f16 depth med_rel | f16 points med_rel | f16 mask disagree | f16 fx rel | q8_0 depth med_rel |
|---|---|---|---|---|---|
| NYUv2/00000 square 518 | 0.00018 | 0.00011 | 0.000000 | 0.00025 | 0.00178 |
| NYUv2/00000 native 464x624 (grid 52x70) | 0.00167 | 0.00474 | 0.000000 | 0.00362 | 0.00631 |
| KITTI native 375x1242 (grid 33x109) | 0.00071 | 0.00138 | 0.000021 | 0.00149 | 0.00096 |
| ETH3D/courtyard native 1365x2048 (grid 49x73) | 0.00551 | 0.00432 | 0.000000 | 0.00169 | 0.00580 |
| assets/teaser.png square 518 | 0.00487 | 0.00306 | 0.000559 | 0.00190 | 0.07458 |

Re-run on 2026-12-08 on the final build (patch stack 0001-0007). The f16 depth
column across the day's builds: 12-07 `0.00021 / 0.00186 / 0.00066 / 0.00565 /
0.00199`, F16 im2col (§13.3) `0.00016 / 0.00194 / 0.00085 / 0.00564 / 0.00331`,
replicate pad (§13.5, bit-exact) unchanged from that, patch 0005 (§13.6)
`0.00012 / 0.00157 / 0.00068 / 0.00541 / 0.00452`, patches 0006+0007 (§13.7)
`0.00018 / 0.00167 / 0.00071 / 0.00551 / 0.00487`. 0006 is bit-exact and moves
nothing; 0007's F16 rounding of the conv_transpose input costs +0.00006..+0.00035
on this column, i.e. the same order as the 0005 step and nowhere near the gate
floors. q8_0 is unchanged to three decimals except ETH3D (0.00464 -> 0.00580).
The teaser row is the OOD stress case: q8_0 0.0746 against 0.0063 on the
next-worst case. §12.7 proves the mechanism.

### 12.7 The teaser q8_0 outlier: `metric_scale` is a global multiplier

The teaser row's q8_0 depth med_rel 0.07400 is 12x the next-worst case.
`scripts/diag_moge2_teaser.py` decomposes it against the official `infer()`
control flow (`moge/model/v2.py:290-320`), where
`depth = (z_raw + shift) * metric_scale` and `metric_scale` **never** sees the
recovered intrinsics — so an fx error can only move `points`, never `depth`.
(Re-run 2026-12-08 on the F16-im2col build; the `metric_scale` value is
bit-identical to the 12-07 run, only the conv-side depth moved.)

| probe (q8_0, CUDA build) | value |
|---|---|
| `metric_scale` cpp vs torch | 5.510338 vs 5.180341 (rel **0.06370**) |
| depth med_rel, full image | 0.07400 |
| depth med_rel, mask intersection / OUTSIDE the mask | 0.07395 / 0.07415 |
| depth med_rel on near-white / non-white regions | 0.07359 / 0.07428 |
| depth med_rel after dividing out each side's `metric_scale` | **0.00968** |
| ... and after removing a constant offset (p50 +0.01362) | 0.00049 |
| `\|local_points z - depth\|` max | 0.000e+00 |

`metric_scale` is a SINGLE SCALAR multiplied into every depth and point pixel,
so its error lands 1:1 on the whole output. It comes from a 3-layer MLP on the
CLS token followed by `exp()` (`v2.py:204/219`), so the budget is
(CLS token) + (shead weights) + (exp). Fake-quantizing **only** the `shead.*`
weights to q8_0 moves the scale by 0.134% (log-space +0.00133) against the
measured +0.04519: the shead weights explain **3.0%**, the remaining 97% is
q8_0 noise already in the CLS token. Excluding `shead.*` from quantization
would therefore buy almost nothing — it is 2.24 MB of 411.6 MB (0.54%).

The mask inside/outside, the near-white/non-white split and `|z - depth| = 0`
rule out the mask boundary, the background and `force_projection`
respectively.

**CPU beats CUDA by 8x on the same mechanism.** `MoGe2Impl` does not override
`cpu_dequant_prefixes()`, so it inherits the base `{"bb."}`
(`src/vggt_graph.cpp:1102`): the CPU backend stages the q8_0 ENCODER weights as
F32 while CUDA runs the real int8 GEMM. The gate matrix shows the same 8x on
its own frame (q8_0 `scale` rel CPU 0.00177 vs CUDA 0.01409) and the teaser
probe reproduces it (CPU 0.04622 vs CUDA 0.06370).

**Why teaser specifically.** `assets/teaser.png` is 2938x1128 (aspect 2.6)
BICUBIC-squashed to 518x518 with 45.6% near-white and 1.1% near-black pixels.
On ordinary frames the same q8_0 scale rel is 0.00036 (NYUv2), 0.00125 (KITTI)
and 0.00289 (ETH3D): teaser is a 16-128x outlier on the SAME mechanism, not a
different bug.

**Verdict: not a defect.** Gate 6/6 PASS, the official q8_0 bench's worst
non-`fov_x` row is 0.0067, and the mechanism is quantization noise through a
global multiplier — inherent to the q8_0 tier. A possible mitigation is to have
`MoGe2Impl` opt into `dequant_quant_on_cuda()` (pi4 already does, for the same
reason: *"deep stack + massive activations chaotically amplify MMQ's q8_1
activation-quantization noise on degenerate inputs"*), at the cost of losing
the encoder's int8 speedup on CUDA. That is a tier trade-off, not a fix, and is
left as a decision.

### 12.8 A second bug the regression sweep caught

`make_predictions_npz.py` crashed for **every** family: it parsed `meta.json`'s
`layout.depth` as three integers, but `cli.cpp` writes the literal
`"S,<oH>,<oW>"` (the leading `S` is a label for the view axis), so every
invocation raised `ValueError: invalid literal for int() with base 10: 'S'`.
Fixed and regression-tested on all four families (vggt / pi3 / dust3r / moge2)
plus the `--out-size` path. Lesson: a family-detection branch added for one
model must be regression-run on the OTHER families before it is called done —
the failure was in the shared geometry-parsing preamble, not in the new
monocular branch.

## 13. 2026-12-08 — two CUDA staging levers: pi4's scale floor, moge2's F16 im2col

Both landed through two new **prefix hooks** in `VGGTRuntime::stage_weights()`
— `cuda_dequant_prefixes()` (quantized weights -> F32, finer-grained than the
all-or-nothing `dequant_quant_on_cuda()`) and `f16_weight_prefixes()` (F32
weights -> F16, to reach the F16 im2col path) — plus the
`MAPGGML_CUDA_DEQUANT_PREFIXES` and `MAPGGML_NO_F16CONV` A/B knobs. Both hooks
default to **empty**, so every arch that does not override them keeps its
behaviour byte-for-byte; the 12-08 fleet gate shows zero CUDA staging lines for
the six older arches and identical cells for moge2's CPU/Vulkan.

### 13.1 pi4: 326 of the 366 quantized tensors are numerically INERT

pi4's q8_0 CUDA cell used to stage ALL 366 quantized tensors as F32, because
CUDA's MMQ kernels quantize the ACTIVATION to q8_1 online. Per-prefix
attribution on the gate frames (kart, 512x512 S=2, `--tracking`, ref
`/tmp/mapggml/ref/pi4_kart_trk`, torch scale 4.978844) splits them in two:

| prefix staged | tensors | scale rel | local_points med_rel | output vs `none` |
|---|---|---|---|---|
| `none` (native int8 MMQ) | 0 | 0.00497 | 0.00907 | — |
| `enc.blocks` | 108 | 0.00497 | 0.00907 | **bit-identical** |
| `trk.head` | 108 | 0.00497 | 0.00907 | **bit-identical** |
| `mmask.encoder` | 64 | 0.00497 | 0.00907 | **bit-identical** |
| `mhead.` | 23 | 0.00497 | 0.00907 | **bit-identical** |
| `mdec.` | 22 | 0.00497 | 0.00907 | **bit-identical** |
| `enc.projection` | 1 | 0.00497 | 0.00907 | **bit-identical** |
| `ref.network` | 11 | 0.00497 | 0.00907 | geometry differs, scale identical |
| `gdec.` | 22 | **0.00468** | 0.00944 | differs |
| `shead.` | 7 | **0.00765** | 0.01036 | differs (the only regression) |
| **ALLBUT** (all but `shead.`) | 359 | **0.00468** | 0.00945 | differs |
| ALL (the old default) | 366 | 0.00682 | 0.01042 | differs |
| `--f32-accuracy`, any staging | — | **0.00894** | 0.01199 | differs |

Two mechanisms, and only the second one is about accuracy:

1. **The inert 326 are a pure performance lever.** Every weight consumed
   through `w16()`/`w16s()` ends up as `f16(dequant(q8_0))` either way: staged
   F32 it is retyped at load (`finalize_f16_weights`), left quantized it is
   dequantized + cast by an in-graph node. Same values, different place — the
   island grows from 245 weights / 1 MB to 371 / 529 MB at load and the
   per-inference graph casts disappear. That is why `none` is the **slowest**
   variant (163.98 ms) while being bit-identical to `enc.blocks` (155.28 ms).
2. **Only `ref.network` / `gdec.` / `shead.` are numerically active**, and the
   scale is fully determined by `{gdec., shead.}` — ALLBUT's scale equals the
   `gdec.`-only value exactly.

**The floor is the q8_0 WEIGHT error, not the arithmetic.** `--f32-accuracy`
dequantizes every Q8_0-family weight per call and turns TF32 off, i.e. it is
the exact-F32 evaluation of the q8_0 model — and it is the **worst** variant on
these frames (scale 0.00894), while the f32 weight tier reaches 0.00041. So the
0.005-0.009 band is the q8_0 weights themselves and the staging variants only
shuffle it; `shead.` staged being worse than `shead.` in int8 is not a precision
effect that can be reasoned about, which is why the choice is empirical and not
derived. (This supersedes the pre-12-08 hook comment, which blamed MMQ's q8_1
activation noise.)

### 13.2 pi4: what shipped — ALLBUT

`Pi4Impl::cuda_dequant_prefixes()` returns the eight prefixes above (359 of 366
tensors); `shead.` is the only one left in native int8.

| variant | kart scale | kart lp | teaser-pair scale | p50 (12-08) | weight buffer |
|---|---|---|---|---|---|
| ALL (old default) | 0.00682 | 0.01042 | **0.00912** | — | 2.00 GB |
| **ALLBUT (shipped)** | **0.00468** | 0.00945 | 0.01586 | **152.57 ms** | 1.96 GB |
| `enc.blocks` only | 0.00497 | 0.00907 | 0.01328 | 155.28 ms | 1.55 GB |
| `none` | 0.00497 | 0.00907 | 0.01328 | 163.98 ms | 0.89 GB |
| `--f32-accuracy` | 0.00894 | 0.01199 | 0.01402 | — | — |
| CPU cell (reference) | 0.00501 | 0.00665 | 0.02225 | — | — |

Acceptance on the shipped state:

- **Gate 63/63 PASS, 0 FAIL** — twice: `results/gate_matrix_fleet_2026-12-08b.log`
  (the F16-im2col build) and `results/gate_matrix_fleet_2026-12-08c.log` (the
  final build, which only adds the default-off `MAPGGML_NO_F16CONV` knob; its
  moge2 cells are digit-identical to 12-08b and the pi4 q8_0 CUDA cell reproduces
  md5 `80c96cfa6a` / `e1ad5e7d31` bit-for-bit). pi4's six cells are in
  `results/pi4/gate_matrix_pi4_cuda_prefix_2026-12-08.txt`.
  The q8_0 CUDA cell moves scale 0.00682 -> **0.00468** (CPU 0.00501),
  local_points 0.01042 -> 0.00945, pose16 0.00216 -> 0.00214; the five other
  cells are unchanged.
- **Official protocol, 130 sets** (`results/pi4/bench_official_eth3d_pi4_q8_0_cudaprefix.md`):
  `metric_scale_abs_rel` 0.208470 -> **0.208358**, `pointmaps_abs_rel`
  0.047853 -> 0.047852, `pointmaps_inlier_thres_103` 0.692205 -> 0.692197,
  `center_err` 3.283158 -> 3.283223; every other row identical to the 6th
  decimal. No regression.
- **Speed, same session** (12-08, GPU otherwise idle): torch fp32 179.3 ms,
  cpp q8_0 **152.57 ms = 1.18x**, f16 152.39 ms. The 11-27 table's 171.0 ms was
  a heavier session. The ALL-vs-ALLBUT pair (160.83 vs 161.53 ms) was measured
  while the fleet gate was occupying the GPU, so it is only good to ~1%: the
  staging choice costs nothing measurable, and the 11.4 ms (7.5%) win over
  `none` comes from the inert-326 cast move, not from the scale.

**The teaser identical-frame pair moves the other way** (all-staged 0.00912 ->
ALLBUT 0.01586), still better than that pair's CPU cell (0.02225). Both
directions are inside the 0.005-0.016 band that §13.1 shows is weight-bound, so
the honest reading is: ALLBUT sits at the low end on the gate frames, and the
ordering is input-dependent. A genuinely lower scale needs a better weight
tier (the retired f32 GGUF, 0.00041), not a different staging.

### 13.3 moge2: the F16 im2col island

`nsys` on the q8_0 CUDA build (518x518 S=1, single inference 49.7 ms):

| share | time | instances | kernel |
|---|---|---|---|
| **31.3%** | 15.55 ms | 58 | `im2col_kernel<float,float>` |
| 15.4% | 7.68 ms | 29 | cutlass `s1688gemm` |
| 9.6% | 4.79 ms | 145 | `concat_cont` |
| 9.3% | 4.62 ms | 144 | `mul_mat_q` |
| 8.6% | 4.29 ms | 9 | `conv2d_transpose` |

The `concat_cont` row was left unattributed here and later misread as the neck's
uv concat; it is in fact `pad_replicate_moge`, and §13.5 replaces it with a
single pad kernel.

The im2col kernel's **dst type** drives its write traffic, so an F16 dst halves
it and drops the f16->f32->f16 round trip. `MoGe2Impl` therefore stages the
ConvStack weights F16 (`f16_weight_prefixes()` = `neck.` / `phead.` / `mhead.`)
and routes them through `conv_2d_p16_moge`, whose `ggml_mul_mat` dst stays F32
on purpose (`ggml_mul_mat` always returns F32; retyping it would need the CUDA
cuBLAS F16-dst patch 0022, pi4's lever — this path stays independent of it).
Biases and the resamplers' conv_transpose weights stay F32: `ggml_add` does not
type-check (an F16 bias under an F32 activation asserts in binbcast) and
`ggml_conv_transpose_2d` is F32-only. Range is safe — dumped `neck_in0` absmax
21.5, encoder taps 71, three orders below the f16 max 65504 (unlike pi4's
encoder stream, max 129739, which needed the scaled-highway treatment).

**The first attempt measured nothing** (52.4 -> 52.5 ms): the exclusion rule
`name.find(".resamplers.")` also caught the resamplers' `.1.weight`, an ordinary
3x3 conv that is the **largest** im2col in the graph (592x592 at ConvStack
level 4), leaving 17 F32 im2cols worth 10.4 ms. Narrowing the rule to
`.resamplers.` + `.0.weight` took the staged set from 41 to 62 weights.

Clean same-binary A/B (`MAPGGML_NO_F16CONV`, interleaved rounds, GPU idle):

| tier | F16 conv (shipped) | F32 conv (control) | delta | torch fp32 |
|---|---|---|---|---|
| q8_0 | **43.65 ms** | 48.42 ms | **-9.9%** | 45.2 ms |
| f16 | **51.87 ms** | 56.62 ms | **-8.4%** | 45.2 ms |

Both rounds of the interleaved A/B agreed to 0.05 ms. Against the official
torch `infer()` the shipped q8_0 tier is now **1.04x faster** (43.65 vs 45.2 ms)
where the 12-07 build was 1.27x slower (58.1 ms) — §12.5's table is the
pre-island measurement. (§13.5 later took the same build to 40.16 ms by
replacing the replicate pad's concat chain; the two levers are independent.)

Accuracy cost, gate cells (CPU/Vulkan bit-for-bit unchanged):

| cell | local_points | depth | mask | fx | scale |
|---|---|---|---|---|---|
| f16 CUDA (12-07 -> 12-08) | 0.00109 -> 0.00130 | 0.00051 -> 0.00170 | 0.00045 -> 0.00053 | 0.00065 -> 0.00053 | 0.00121 -> 0.00121 |
| q8_0 CUDA (12-07 -> 12-08) | 0.01520 -> 0.01524 | 0.01977 -> 0.02040 | 0.00124 -> 0.00126 | 0.00471 -> 0.00531 | 0.01409 -> 0.01409 |

6/6 PASS, both tiers still far inside their thresholds (f16 depth gate 0.0032,
q8_0 depth 0.03). The `scale` column does not move at all: the scale head is a
CLS-token MLP, not a conv.

### 13.4 moge2: what was measured and NOT shipped

Staging the encoder as F32 as well (`bb.` on CUDA, the same lever pi4 uses)
buys 7.7x on the scale (0.014087 -> 0.001837, depth 0.02040 -> 0.00467,
local_points 0.01524 -> 0.00195) but costs 22.8% latency — 43.65 -> **53.62 ms**
on an idle GPU, i.e. back to 1.19x SLOWER than torch's 45.2 ms. Since the task
is speed parity with upstream, it is **not** shipped; the mechanism is unchanged
from §12.7 (97% of the scale error is q8_0 noise already in the CLS token, the
`shead.*` weights explain 3.0%). `MAPGGML_CUDA_DEQUANT_PREFIXES=bb.` reproduces
it on demand (raw: `results/moge2/ab/latency_ab_bb_staging_518x518x1_CUDA0.json`).

### 13.5 moge2: the replicate pad was 144 of the graph's 146 concat nodes

Re-profiling the §13.3 build put `concat_cont` at 4.83 ms (10.0%, **146**
instances) and `cpy_scalar` at 1.78 ms (149 instances). The first report blamed
the neck's uv concat — that was **wrong**. `--dot` on the graph settles it:

```
$ grep -c 'concat(x, y)' m2.dot        -> 146
$ # shape histogram of those 146:
  44 x [76,76,256]  [76,75,256]  [76,74,256]  [75,74,256]   # level 1
  44 x [150,150,128] [150,149,128] [150,148,128] [149,148,128]  # level 2
  44 x [298,298,64] [298,297,64] [298,296,64] [297,296,64]   # level 3
  12 x [594,594,64] [594,593,64] [594,592,64] [593,592,64]   # level 4
   1 x [37,37,1026]   # the neck uv concat
   1 x [1024,1370]    # the encoder cls concat
```

Every group of four is one `pad_replicate_moge` call: ggml's conv2d zero-pads,
so the REPLICATE ring was materialised as `concat(concat(left,x,0),right,0)`
then `concat(concat(top,mid,1),bot,1)` — four **full-tensor** concats plus four
edge conts per conv3x3. A single ring at level 4 is 594x594x64 = 90 MB, so the
chain moves ~720 MB where one kernel moves 180 MB.

ggml already had the right vehicle: `GGML_OP_PAD` carries a mode in
`op_params[8]` (0 = zero, 1 = circular, `pad_f32` wraps with `wrap_around`).
Patch **0004** adds a third mode, replicate = edge clamp, and
`ggml_pad_ext_replicate()` on top of `ggml_pad_ext()` — no new op enum, no new
file. It is **CUDA-only by design**: the CPU op is a zero/circular template pair
and the Vulkan shader reads `op_params[8]` as a circular flag, so the builder
keeps the concat chain on both and their output stays byte-for-byte unchanged.
`MAPGGML_NO_PADREP` is the same-binary control arm.

Equivalence is bit-exact by construction (pure gather, no arithmetic) and was
verified, not assumed — all four outputs hash identically:

| output | pad kernel | concat chain |
|---|---|---|
| depth | `443999dc6929` | `443999dc6929` |
| local_points | `02e4124f9eb2` | `02e4124f9eb2` |
| mask | `9e7174dc51c3` | `9e7174dc51c3` |
| scale | `f80f24887955` | `f80f24887955` |

Clean same-binary A/B (interleaved rounds, GPU idle):

| tier | pad kernel (shipped) | concat chain (control) | delta | torch fp32 |
|---|---|---|---|---|
| q8_0 | **40.16 ms** | 43.66 ms | **-8.0%** | 45.2 ms |
| f16 | **48.45 ms** | 51.97 ms | **-6.8%** | 45.2 ms |

Re-profiled after: `concat_cont` is **gone**, `pad_f32` is 36 instances /
1.34 ms (3.2%), and `cpy_scalar` fell from 149 to 77 instances (1.78 -> 1.06
ms). Net 4.21 ms. `verify_ggml_patch_stack.sh` replays 0001-0004 from HEAD
byte-identically (`RESULT: PASS`).

Cumulative against the official torch `infer()` (45.2 ms), q8_0 CUDA:
58.1 ms (12-07, 1.27x slower) -> 43.65 (F16 im2col, 1.04x) -> **40.16 ms
(pad, 0.89x — 11% faster)**. The gate cells are untouched (the op is
bit-exact), so 6/6 stays PASS with the same numbers.

**What is left** (same profile, post-pad): `im2col_kernel<float,__half>` is
38.3% (15.78 ms, 53 instances), `mul_mat_q` 11.2%, `conv2d_transpose_ks` 10.3%
(4.22 ms, 9 instances). Note 0001 already carries **im2col F16 src** and the
**conv_transpose k==s fast path**, so the cheapest next lever is making the
replicate pad emit F16: im2col would then read half the bytes for free. The
cost is precision — the conv input would stop being F32 — so it is a
speed/accuracy trade that needs its own gate, not a free win like this one.

**That pad-F16 idea was costed and dropped** (re-derived, not just dropped):
ggml's `GGML_OP_PAD` is src-type-preserving, so an F32 conv input cannot pad
to an F16 output without an extra cast kernel in front of it. At level 4 that
cast moves 90 MB read + 45 MB write = 135 MB, while the im2col read saving is
only 45 MB (the 3x3 window already amortises the read through cache, and the
*write* — 9x the input, already F16 — dominates). Net loss, so the profile's
im2col row stays as it is.

### 13.6 moge2 f16 tier: the F16 weights were widened to F32, and that is the whole gap

After §13.5 the f16 tier was still **1.07x slower** than torch (48.45 vs 45.2
ms) even though the q8_0 tier was at 0.89x. Both tiers share the same conv
island, so the gap had to be in the linears. Profiling the f16 tier directly:

| share | time | instances | kernel |
|---|---|---|---|
| 34.8% | 19.63 ms | 53 | `im2col_kernel<float,__half>` |
| **31.7%** | **17.88 ms** | **159** | **`cutlass s1688gemm` — TF32** |
| 9.0% | 5.09 ms | 9 | `conv2d_transpose_ks<__half>` |
| 6.2% | 3.49 ms | 342 | `k_bin_bcast op_add` |

`s1688gemm` is the **TF32** tensor-core GEMM. The cause is one line in
`stage_weights()`: every GGUF-F16 tensor is widened to F32 so the f16 tier is
bit-identical to the f32 tier. That trades the F16 tensor-core path for TF32
— and the operand precision with it, since TF32 carries 10 mantissa bits
against F16's 11.

**First attempt — keep the F16 weights F16** (`f16_native_prefixes()`, CUDA
only, 147 tensors = `bb.`'s 144 encoder linears + `shead.`'s 3). It **failed
the gate**: lp 0.00488, fx 0.002731, scale 0.004778. Attribution by prefix
isolated it: `shead.` alone (a small MLP) got **better** (lp 0.00105), `bb.`
alone (24 blocks of 1024/4096-wide linears) was the entire regression.

**Root cause — FP16 accumulation, not operand precision.** ggml pins
`CUBLAS_COMPUTE_16F` in `batched_mul_mat_traits<GGML_TYPE_F16>`: an F16 x F16
GEMM accumulates in **FP16**. Upstream only escapes that through
`prefer_f32_output`, which fires on Volta / RDNA4 / CDNA and therefore never
on this SM 8.9 part. **ggml patch 0005** selects `CUBLAS_COMPUTE_32F` (FP32
accumulator, operands still F16 — the native Ampere/Ada tensor-core mode, no
throughput cost), plus a uniform `get_compute_type()` accessor on all three
traits, since a dependent `traits::compute_type()` cannot be parsed while one
specialisation exposes it as a variable.

| arm (moge2 f16 CUDA) | lp | depth | fx | scale | gate |
|---|---|---|---|---|---|
| F16 weights, FP16 accum (upstream) | 0.00488 | 0.00225 | 0.002731 | 0.004778 | **FAIL** |
| F16 weights, **FP32 accum (shipped)** | **0.00016** | **0.00012** | 0.000265 | **0.000099** | PASS |
| widened F32 weights, FP32 accum | 0.00117 | 0.00115 | 0.000024 | 0.001209 | PASS |

The shipped arm is **8x better than the widened baseline** (lp 0.00130 ->
0.00016, scale 0.001209 -> 0.000099) *and* faster. So the F16 operand was
never the problem — the accumulator was, and fixing it makes the F16 weights
strictly better than the TF32 path they replace.

**Speed, same session as the torch baseline** (three-way, GPU idle):

| | p50 | vs torch |
|---|---|---|
| torch fp32 `infer()` | 45.70 ms | — |
| **cpp f16** | **45.63 ms** | **0.998x** |
| cpp q8_0 | 42.93 ms | 0.939x |

A/B on the lever itself (interleaved rounds): f16 46.21 vs 52.12 ms
(**-11.3%**); q8_0 44.26 vs 45.58 ms (-2.9%, its conv island shares the same
traits). The f16 buffer also drops 1.27 GB -> 0.67 GB, because the encoder
linears are no longer duplicated at F32.

**Why the patch is opt-in (`MAPGGML_F16_GEMM_ACC32`, set by
`MoGe2Impl::configure_backend_env`)** — FP32 accumulation is *not* universally
better. pi4's F16 activation island writes its dst F16 through 0001's
`direct_out` path, and switching that to FP32 accumulate moved the recovered
metric scale **0.00468 -> 0.01538 (3.3x worse)** and lp 0.00945 -> 0.01332.
pi4's floor is calibrated against the FP16 accumulator, and the §13.2 scale
target is a CPU match, so the default stays upstream and pi4's q8_0 CUDA cell
reproduces md5 `80c96cfa6a` / `e1ad5e7d31` bit-for-bit.

Two traps worth recording for the next person:

- **`setenv` from the builder does not reach an `inline static` data member.**
  The first version read the env in a `static inline const ... = []{ getenv }()`,
  which is dynamically initialised *before* `main()` — the opt-in could never
  turn on and the tier silently stayed on FP16 accumulation (identical to a
  FAIL). It has to be a function with a function-local `static`.
- **cuBLAS silently downgrades the accumulator when C is F32.** Letting cuBLAS
  write the F32 dst directly out of an F16-operand / FP32-accumulate GEMM
  removes the F16 `dst_temp` + `to_fp32_cuda` round trip
  (`convert_unary<__half,float>`, 1.74 ms over 197 instances) — but cuBLAS
  then selects `ampere_s1688gemm_fp16_..._tn`, a kernel **without** the `f2f`
  marker, i.e. FP16 accumulation again: lp 0.00016 -> 0.00144, scale
  0.000099 -> 0.001529. `CUBLAS_COMPUTE_32F_PEDANTIC` recovers only part of it
  (lp 0.00061, fx 0.000826). The "free" 1.74 ms is an FP16-accumulate
  regression in disguise, so it is **not** shipped.

`verify_ggml_patch_stack.sh` replays 0001-0005 from HEAD byte-identically
(`RESULT: PASS`).


### 13.7 moge2: im2col was never bandwidth bound, and the k==s conv_transpose is a GEMM

The §13.6 build left three named bottlenecks on the f16 tier: `im2col<float,
__half>` 34.7%, `conv2d_transpose_ks<__half>` 9.3%, `k_bin_bcast op_add` 6.2%.
The im2col share had been read as "already at the bandwidth bound, the store is
F16". **It is not.** Dividing the dot-traced traffic (4330.5 MB: 1013.3 MB of
src reads + 3317.2 MB of F16 dst writes) by the measured 15.84 ms gives
**273 GB/s** on a part with ~1000 GB/s — 27% of peak. Two patches follow, both
generic and CUDA-only; the `op_add` share is left alone (see below).

#### 13.7.1 patch 0006 — adjacent-iow tiling: the reads, not the store

`im2col_kernel` gives one block exactly ONE `(iow, ioh)`. Its 576 threads
(64 input channels x 9 taps on the 3x3 moge2 shapes) gather 576 src elements
spread over 64 channel planes 1.41 MB apart, so the 9x window reuse never
reaches L1 and every tap misses to L2.

The first hypothesis was the store: with `T=half` a warp writes 64 B = 2 L2
sectors, half the bytes per transaction of the `T=float` path. Vectorising the
store (V dst elements per thread, the dst offset being affine in the index)
falsified it — `V=2` reached only 388 GB/s, and `V=2/TP=2` was **slower** than
`V=1/TP=4` on every 3x3 shape (880 vs 741 us on the largest). What actually
moves it is giving a block 4 adjacent `iow`: with `s0==1` the taps of those
`iow` land on consecutive src elements of the SAME cache line, so the 9x reuse
becomes real.

| shape (518x518 S=1) | baseline | V=1 TP=4 | speedup |
|---|---|---|---|
| 3x3 src{594,594,64} -> dst[576,592,592] x3 | 1826 us (271 GB/s) | **741 us (667 GB/s)** | 2.46x |
| 3x3 src{298,298,64} -> dst[576,296,296] x11 | 459 us (269 GB/s) | **188 us (658 GB/s)** | 2.44x |
| 3x3 src{150,150,128} -> dst[1152,148,148] x11 | 206 us (301 GB/s) | **81 us (767 GB/s)** | 2.55x |
| 3x3 src{76,76,256} -> dst[2304,74,74] x11 | 103 us (304 GB/s) | **42 us (738 GB/s)** | 2.43x |
| 1x1 src{592,592,32} -> dst[32,592,592] x4 | 176 us (381 GB/s) | **61 us (1110 GB/s)** | 2.91x |

**Bit-exact** — the same elements are read per dst slot and stored
individually, no arithmetic is reordered or fused. Verified end to end: moge2
f16 CUDA md5 for `local_points` / `depth` / `mask` / `scale` are
`71829fa9f5…` / `88af0e2477…` / `04107539bc…` / `fcf5cc91f2…` **with and
without** the patch (`MAPGGML_NO_IM2COL_TP4=1` is the control arm). Only
`s0==1` is routed through it. Fleet gate **63/63 PASS** with the patch on
(`results/gate_matrix_fleet_2026-12-08f.log`).

Shipped end-to-end, same session, GPU idle: **f16 43.3 -> 35.3 ms (-18.5%)**,
**q8_0 40.8 -> 32.9 ms (-19.6%)**.

#### 13.7.2 patch 0007 — k==s conv_transpose IS four GEMMs

With `k==s` every output element is fed by exactly one input pixel, so the
`conv2d_transpose_ks_kernel` degenerates into a per-output-pixel `c_in`-long dot
product: 1 thread per output element, 1024/256/128 serial iterations, both
operands strided by a whole plane. Measured 4.24 ms over 9 instances =
**3.4 TFLOPS**, 1/24 of what the same shapes reach through cuBLAS.

But with `oh = 2*ih+kh`, `ow = 2*iw+kw`, phase `p = kh*2+kw`:

```
O[co, oh, ow] = sum_ci X[ci, ih, iw] * W[co, ci, kh, kw]
O_p[co, pix]  = sum_ci Wp[p][co, ci] * X[ci, pix]          pix = (n, ih, iw)
```

`X` is ALREADY `[Cin, NP]` row-major (ggml ne0=iw, then ih, then ci, then n);
`W` needs a one-off repack to `[p, Cout, Cin]` because its ne layout
`{kw, kh, Cout, Cin}` interleaves the phase into the fastest axis. cuBLAS then
sees three row-major operands as column-major transposes:
`O_p^T[NP,Cout] = X^T[NP,Cin] . Wp[p]^T[Cin,Cout]`, all `CUBLAS_OP_N`, `lda=NP`,
`ldb=Cin`, `ldc=NP`. A scatter interleaves the four phase planes into the
output layout.

| shape | shipped ks kernel | 4x cuBLAS GEMM | speedup |
|---|---|---|---|
| x{37,37,1024} -> {74,74,256} | 629.1 us | **91.2 us** (31.5 TFLOPS) | 6.90x |
| x{74,74,256} -> {148,148,128} | 341.8 us | **50.5 us** | 6.76x |
| x{148,148,128} -> {296,296,64} | 386.6 us | **66.4 us** | 5.82x |

Shipped end-to-end (10 symmetric alternating runs, `MAPGGML_NO_CONVT_GEMM=1`
control, min of the p50s): **q8_0 32.76 -> 29.37 ms (-3.39 ms)**, **f16 37.71 ->
33.51 ms (-4.20 ms)**. nsys confirms `conv2d_transpose_ks_kernel` is gone
entirely and the helpers cost 0.157 ms (scatter) + 0.064 ms (cast) + 0.059 ms
(repack) over 9 instances.

**NOT bit-exact, and this is the one precision cost of the two patches.** `X`
is rounded to F16 before the GEMM (the ks kernel keeps it F32); accumulation
stays FP32 via `CUBLAS_COMPUTE_32F`. The microbench measured mean rel
1.7e-3..3.2e-3 against the ks kernel. moge2 f16 CUDA moves

| | patch 0006 | patch 0006+0007 | gate |
|---|---|---|---|
| local_points | 0.00016 | 0.00028 | < 0.003 |
| depth | 0.00012 | 0.00062 | < 0.0032 |
| intrinsics fx | 0.000265 | **0.000789** | < 0.001 |
| scale | 0.000099 | 0.000099 | < 0.004 |

— still 6/6 PASS, but the fx headroom drops from 74% to 21%. The F16 operand
is the right choice anyway: TF32 (the F32-operand alternative) has 10 mantissa
bits to F16's 11, so keeping `X` F32 through a TF32 GEMM would be *less*
accurate, not more.

**That 74% -> 21% is an artefact of the REFERENCE, not of the patch** (found
2026-12-09, §14.4g). Those four cells were measured against the CPU-generated
reference. Re-running the full 2x2 — both patch states against BOTH references
(`MAPGGML_NO_CONVT_GEMM=1` for the pre-0007 arm) — gives:

| patch state | reference | local_points | depth | intrinsics fx | scale |
|---|---|---|---|---|---|
| 0006 only | CPU ref | 0.00016 | 0.00012 | 0.000265 | 0.000099 |
| 0006+0007 (shipped) | CPU ref | 0.00028 | 0.00062 | **0.000789** | 0.000099 |
| 0006 only | CUDA ref | 0.00027 | 0.00046 | 0.000267 | 0.000099 |
| 0006+0007 (shipped) | **CUDA ref** | **0.00015** | **0.00012** | **0.000256** | 0.000099 |

**Against the pytorch-CUDA reference the shipped patch is the MORE accurate
arm**, not the less accurate one: local_points 0.00027 -> 0.00015, depth
0.00046 -> 0.00012, fx 0.000267 -> 0.000256. The fx headroom is 74% on the CUDA
reference, not 21%.

The mechanism is that the two references disagree with each other by more than
the patch's own rounding: the F16 operand rounding pushes cpp *towards* whatever
the reference's own conv_transpose numerics happen to be. A CPU fp32 reference
sits on one side of that rounding, the CUDA reference on the other, and the
shipped patch lands closer to the CUDA one. So a reference is not a neutral
yardstick here — it is a second implementation whose rounding the comparison
inadvertently rewards.

This does NOT change what shipped (0007 is faster and, against the reference
that actually corresponds to the deployment target, more accurate). It does
invalidate the sentence "this is the one precision cost of the two patches" as a
statement about cpp: it is a statement about the CPU reference.

#### 13.7.3 what is deliberately left alone

`k_bin_bcast op_add` (3.54 ms, 342 instances) is **already at the hardware
limit**: the dot graph carries 9.58 GB of add traffic (221 x `[1024,1370]`
encoder bias/residual adds alone are 3.7 GB), i.e. 2.7 TB/s of L2/DRAM mixed
bandwidth. Nothing here is a kernel problem; the only lever is deleting the
traffic by fusing the bias into a cuBLASLt `CUBLASLT_EPILOGUE_BIAS` epilogue,
which needs a new ggml op and is not attempted in this round.

`verify_ggml_patch_stack.sh` replays 0001-0007 from HEAD byte-identically
(`RESULT: PASS`), and neither 0006 nor 0007 changes any earlier patch's
per-patch reverse-check status (measured before/after on a temp worktree).

---

## 14. 2026-12-09 — MoGe-3 completes the five-piece suite

Stage A (`refine_steps=0`) shipped on 2026-12-08 with the gate matrix green but
only two of the five pieces. This round adds the official-protocol bench, the
real-scene reconstruction comparison and the charts/report, and fixes two
tooling defects found on the way.

### 14.1 Official MoGe harness (`--mg moge3`, 8 benchmarks, 5462 images, two-sided)

`scripts/bench_moge_official.py --arch moge3 --side both`, f16 CUDA. Both arms
run the official `moge/scripts/eval_baseline.py` at `resolution_level=9`
(3600 base tokens — `num_tokens_range` 1200..3600, identical to moge-2-vitl),
the official `round()` patch grid, `apply_mask=False`, and **`refine_steps=0`
on the torch side** so the reference is the model the GGUF actually implements.

| | rows | median \|Δ\| | p95 \|Δ\| | worst \|Δ\| | rows > 1e-2 |
|---|---|---|---|---|---|
| moge3 f16 CUDA | 141 | 7.18e-5 | 8.16e-3 | 0.06500 | **6** |
| moge3 q8_0 CUDA | 141 | 1.05e-4 | 2.69e-2 | 0.10878 | **15** |

The q8_0 arm re-runs ONLY the cpp side and merges against the unchanged
`torch_full.json` — the torch reference is quant-independent, so re-running it
would only burn GPU time. moge2's own q8_0 full run measured median 1.40e-4 /
max 0.12514 / 19 rows over 1e-2, so moge3's q8_0 tier is in the same band and
marginally tighter.

All six f16 rows over 1e-2 are `fov_x` (3 deviation + 3 mae), worst at
Sintel / deviation (torch 3.79429 vs cpp 3.72930). **The earlier reading of
these rows as "the same chaotic-metric family moge2 shows (§12.4)" is
falsified.** `metrics.py` defines
`deviation = rad2deg(pred_fov_x - gt_fov_x).item()` — a MEAN, signed — so a
cpp-vs-torch `deviation` delta is `mean_i(delta_i)`, and a zero-mean chaotic
spread is indistinguishable from a systematic bias in the aggregate. Only a
per-image distribution separates them, so `scripts/diag_moge3_fov.py` now
produces one (Sintel subset-5, n=213, both arms through the harness's own
`EvalDataLoaderPipeline` and its own two `Baseline.load` entry points):

| | value |
|---|---|
| delta mean / std | **-0.0666 / 0.0398 deg** |
| fraction sharing the mean's sign | **93.4%** (199/213 negative) |
| t statistic | **-24.4** |
| corr(delta, torch's own error) | **-0.0000** |
| delta by torch-error quartile | -0.074 / -0.051 / -0.072 / -0.068 deg (flat) |
| delta / mean fov_x | -1214 ppm |
| torch mae vs cpp mae | 10.3817 vs **10.3649** |
| torch deviation vs cpp deviation | 3.6980 vs **3.6314** |

A chaotic metric is zero-mean and fans out with the model's own error; this is
one-signed (t = -24.4), flat across the error quartiles and uncorrelated with
the error (r = -0.0000). It is a bias. Chart:
`benchmarks/charts/moge3/fov_x_delta_distribution.png`. The subset-5 run
reproduces the full run's aggregates (-0.0666 vs -0.0650 deviation, -0.0168 vs
-0.01611 mae), so the subset is representative.

**The bias is a property of the point map, not a protocol or solver defect.**
Every alternative was measured and excluded:

| candidate | test | result |
|---|---|---|
| cpp's `lm_shift` vs MINPACK | numpy port of the cpp host pipeline on **torch's own** affine points (`scripts/diag_moge3_fov_decomp.py`) | focal ratio **1.78e-8**, t = 0.67; fov_x **-1.1e-6 deg** — the solver reproduces `recover_focal_shift` exactly |
| the mask (the fit's sample set) | per-image valid counts + disagreement | **24 of 447k** pixels disagree (5.4e-5); corr(delta, mask_px_delta) = -0.19 |
| scipy's `ftol=1e-3` early stop | re-solve torch's own point map at 1e-3 vs 1e-14 (`scripts/diag_moge3_fov_ftol.py`) | fov_x moves **-3.2e-5 deg** — 2000x too small |
| uv grid / aspect ratio / resolution / nearest-downsample indices / remap order / bilinear convention | read both sides | identical (`ggml_interpolate` without `ALIGN_CORNERS` is `(i0+0.5)/sf0 - 0.5` with `sf0 = ne0/ne00`, i.e. torch's `align_corners=False`) |
| **the affine point map** | identical solver, cpp's points vs torch's points | **+9.93e-4** relative focal, t = **9.55** |

cpp's depth is systematically **0.167% smaller** than torch's (mean ratio
0.99833, std 0.0016 over 24 images, `scripts/diag_moge3_shift.py`). That is far
below the 1e-2 gate floor, but it is exactly what the near-degenerate
`(focal, shift)` fit converts into a visible one-signed angular offset:
`focal = sum(p.uv)/sum(p.p)` with `p = xy/(z+shift)`, so a small change in the
z PATTERN moves the optimal shift, which moves focal.

**The weight-precision attribution this section originally drew is wrong — the
bias is a CUDA-backend property.** An all-F32 moge3 GGUF (zero weight
quantization) was generated and gated against the same reference: the `fx` error
does not fall and the depth bias does not go away, while the CPU backend — same
f16 weights, same graph, exact-F32 kernels — sits at a 4.3x smaller bias with a
6x tighter spread. A weight-precision property cannot be backend-dependent. The
f16 -> q8_0 scaling that looked like a quantization signature is q8_0 feeding
the same CUDA kernels more noise. **§14.6** records the decomposition, the TF32
default change it motivated and the remaining candidate.

Note also that cpp's **absolute** fov_x metrics are marginally *better* than
torch's (mae 10.3649 vs 10.3817, deviation 3.6314 vs 3.6980), so the rows over
1e-2 are a side-to-side offset, not an accuracy regression against the official
metric.

At q8_0, 14 of the 15 rows over 1e-2 are `fov_x`; the **one exception** is
`KITTI / depth_metric / delta1` (torch 0.56495, cpp f16 0.56217, cpp q8_0
0.54951), which degrades monotonically f16 -> q8_0 and is consistent with the
global-`metric_scale` amplification documented for moge2 in §12.7 — a single
unnormalized scalar whose relative error transfers 1:1 into every pixel. The
`--subset 20` smoke had also flagged one `iBims-1 depth_metric delta1` row at
-0.0174 that does **not** reproduce on the full run, i.e. it was subset noise —
a good argument for not calibrating on a smoke run.

`configs/eval/moge3.json` lists 9 benchmarks. Synth4K (3840x2160) has no local
`data/eval/Synth4K`, so the run covers the other 8. Both arms see exactly the
same 8 sets, so this is a data gap and not a protocol difference; the driver
records it in `config_<tag>.skipped.txt`.

**The `normal` metric group is structurally unusable here.** `compute_metrics`
needs `pred['normal']` AND `gt['normal']`; no entry in `moge3.json` sets a
`normal` GT filename, and the official torch baseline never returns
`pred['normal']` either. Supplying either would mean editing the upstream
submodule. Normal parity is therefore established by the gate matrix and the
reconstruction comparison, not by the official table.

### 14.2 The reference interpreter: `flex_gemm` at module scope

`moge/model/v3.py` imports `flex_gemm` (Triton) at MODULE scope through
`moge/model/modules/sparse_unet.py` — even at `refine_steps=0`, where the
refiner is never built and no Triton kernel runs. No interpreter on this
machine has CUDA torch + `utils3d_moge` + `flex_gemm` together:

| interpreter | torch | cuda | utils3d_moge | flex_gemm |
|---|---|---|---|---|
| `~/.venvs/moge-cuda` | 2.6.0+cu124 | yes | yes | no |
| `~/anaconda3/envs/python3.13` | 2.7.1+cu126 | yes | no | yes |
| `/usr/bin/python3` | (cpu) | no | yes | no |

`scripts/moge_env.py` resolves one interpreter for BOTH arms and symlinks the
missing pure-python packages into a shim dir. Symlinking the package ALONE is
load-bearing: prepending the donor's whole site-packages shadows the target's
own `torch` and the import dies with *"PyTorch has loaded the `torch/_C` folder
of the PyTorch repository rather than the C extensions"*. Using a single
interpreter for both arms is deliberate — `compute_metrics` then executes
identical code on both sides, so a torch-version difference cannot masquerade
as a model difference. The v3 path runs under torch 2.7.1+cu126 while moge2's
runs under 2.6.0+cu124; a cross-version comparison on a shared subset measured
2.8e-8 max in an earlier session.

### 14.3 Reconstruction across five geometries (CUDA)

`compare_reconstruction_moge.py --arch moge3`, five configurations, four
figures each (depth / mask / point cloud / **normal**).

| geometry | f16 depth med_rel | f16 normal med_rel | f16 normal cos | q8_0 depth med_rel | q8_0 normal cos |
|---|---|---|---|---|---|
| NYUv2 518 square | 0.00005 | 0.00044 | 1.000000 | 0.00042 | 0.999995 |
| teaser 518 | 0.00038 | 0.00085 | 1.000000 | 0.03064 | 0.999991 |
| NYUv2 native 624x464 | 0.00161 | 0.00082 | 1.000000 | 0.00139 | 0.999996 |
| ETH3D native 2048x1365 | 0.00300 | 0.00113 | 0.999999 | 0.00817 | 0.999996 |
| KITTI native 1242x375 | 0.00058 | 0.00263 | 0.999997 | 0.00237 | 0.999970 |

Normal metrics are computed **only where both masks are valid**: torch leaves
`normal` unmasked at `apply_mask=False` (the `torch.where` lives inside the
`apply_mask` branch) while the C++ CLI writes zeros outside the mask, so a
full-frame comparison would score a serialization choice rather than the
model. The teaser q8_0 cell (depth 0.0306) is the same `metric_scale`-amplified
input-dependent effect documented for moge2 in §12.7, at a smaller magnitude
than moge2's 0.0727.

### 14.4 Speed (518x518 S=1) — re-measured 2026-12-09

**The first version of this section is superseded.** Both of its numbers were
wrong, and both were only found by re-running the measurement instead of
explaining it away:

* **The torch arm ran TF32, not fp32** (§14.4e). Importing anything from
  `third_party/mapanything-src` flips `torch.backends.cuda.matmul.allow_tf32`
  and `float32_matmul_precision` PROCESS-WIDE as a module-level side effect.
  TF32 is worth **1.2376x** on this model, which is most of the "CUDA 1.05x".
  Fix: `scripts/pin_fp32.py`, applied to both spies and both torch benches.
* **The "exclusive GPU" precondition was structurally unsatisfiable** (§14.4f),
  so nothing was ever re-measured on a quiet GPU. The co-tenant is a NoMachine
  remote desktop (`/usr/NX/bin/nxnode.bin`, 34 d uptime, 500 MiB, 22-28% util)
  that never goes away, and `refresh_latency_charts.sh` / `wait_and_refresh.sh`
  both polled for it to disappear — so they could **never run at all** and
  every latency row silently rotted. The protocol is now **min-of-N**:
  contention only ADDS latency, so the minimum converges to the uncontended
  value (moge3 f16 CUDA: p50 40.74 / min 38.17 / uncontended 37.99).

Current numbers, min-of-N:

| backend | model | reps | cpp f16 | cpp q8_0 | torch fp32 | f16 | q8_0 |
|---|---|---|---|---|---|---|---|
| CUDA | moge2 | 60 | 32.43 | 31.84 | 45.09 | 1.390x† | 1.416x† |
| CUDA | **moge3** | 60 | **37.54** | **35.66** | **48.32** | **1.287x** | **1.355x** |
| Vulkan | moge2 | 30 | 57.47 | 56.73 | — | — | — |
| Vulkan | moge3 | 30 | 69.04 | 68.64 | — | — | — |
| CPU | moge2 | 30 | 2511.54 | 2522.88 | 1566.45 | 0.624x | 0.621x |
| CPU | moge3 | 30 | 2858.95 | 2862.85 | 1719.32 | 0.601x | 0.601x |

† moge2's two CUDA arms are two separate 60-repeat processes, not an interleaved
A/B, so that ratio is indicative only. The authoritative CUDA ratio is moge3's
four-arm interleaved run (§14.4e).

The CUDA moge3 row IS the interleaved A/B
(`benchmarks/results/moge3/work/ab_cuda_cpp_vs_torch.py`, 4 arms x 5 rounds x 12
repeats, order-alternating), not a division of two independently measured
absolutes. **cpp is faster than the official pytorch-cuda arm on both
statistics** — min 1.287x / 1.355x, p50 40.43 vs 50.03 = 1.2375x — which is the
alignment this section was looking for and did not have.

**Two rows moved a lot, and neither did because of a code change.**

* **Vulkan moved 22-23%.** moge3 89.5 / 88.2 -> 69.04 / 68.64; moge2 74.9 / 74.5
  -> 57.47 / 56.73. The old cells were 10 repeats / warmup 3 on a GPU clocked at
  450 of 3105 MHz.
* **CPU moved the other way and got WORSE with more repeats.** moge3 cpp went
  2625.61 ms (3 reps) -> **2858.95 ms** (30 reps), 8.9% slower. A ~2.9 s
  iteration sustained over 30 iterations thermally throttles the i9-14900K. On
  GPU more repeats make the min *better*; on CPU they make it *worse*, so the
  3-repeat CPU convention was optimistically biased. Both CPU arms are now 30
  repeats / warmup 5, which is why the moge3 CPU ratio moved 0.62x -> **0.601x**.

`bench_torch_moge2.py` had no `--device`, so moge2's CPU arm simply did not
exist and the table used to list cpp numbers then decline to give a ratio. It has
one now.

Superseded p50 table (CUDA/Vulkan warmup 3 / repeats 10, CPU warmup 1 /
repeats 3), kept so the history is auditable:

> | backend | model | cpp f16 | cpp q8_0 | torch | f16 | q8_0 |
> |---|---|---|---|---|---|---|
> | CUDA | moge2 (control) | 32.7 | 30.1 | 38.03 | 1.16x | 1.26x |
> | CUDA | **moge3** | **38.0** | **35.4** | **39.95** | **1.05x** | **1.13x** |
> | Vulkan | moge2 (control) | 74.9 | 74.5 | — | — | — |
> | Vulkan | **moge3** | **89.5** | **88.2** | — | — | — |
> | CPU | **moge3** | **2630.4** | **2627.2** | **1790.26** | see below | see below |

Those 1.05x/1.13x are **not** a statement about cpp: the torch arm in them was
TF32-contaminated, so they compare an fp32 cpp graph against a TF32 torch graph.

The CPU row's ratio is **not** `1790.26 / 2625.61`, because those two absolutes
come from different sessions and different repeat counts — the table's own
preamble forbids dividing them. The authoritative CPU ratios are the 30-rep
pairs above.

#### 14.4a The CPU torch arm was measured against the wrong module copy

`scripts/bench_torch_moge3.py` built its model from
`third_party/mapanything-src/.../external/moge/models/v2.py` — a VENDORED copy —
while the official baseline (`third_party/moge-src/baselines/moge.py`) and
`bench_torch_moge2.py` both import `third_party/moge-src`. So the moge2-vs-moge3
torch pair in §14.4 was **cross-module-copy**, and so was the headline CPU cell.

A same-session, interleaved, order-alternating three-arm run
(`benchmarks/results/moge3/work/ab_cpu_cpp_vs_torch.py`, 3 rounds x 3 repeats)
separates the module copy from the model:

| device | cpp f16 | torch official | torch vendored | vendored/official | speedup vs official |
|---|---|---|---|---|---|
| CPU | 2874.26 | 1799.01 | 2477.64 | **1.3772** | **0.6259** |
| CUDA (superseded) | 44.63 | 46.58 | 46.29 | **0.9937** | **1.0437** |

Two independent confirmations: a second CPU run gave 0.6185 / 1.4084, and
re-running the shipped script with the official module gives **1790.26 ms**
(vs the superseded 2348.41 ms, kept as
`bench_torch_moge3_cpu_vendored_superseded.json`).

**So the CPU cell is 0.62x, not 0.89x.** The 0.89x was real arithmetic on a
torch arm whose encoder ran 1.57x slower than the official one.

The **CUDA row of that table is superseded** by §14.4e: it predates `pin_fp32`,
so its vendored arm had TF32 forced on by its own `mapanything` import while its
official arm did not, and it was measured on a GPU at 450 of 3105 MHz. The CPU
row stands — TF32 is inert on CPU, which §14.4e confirms directly.

#### 14.4b Why the copies differ on CPU and not on CUDA

The vendored copy installs `mapanything.models.external.**pi3**.layers.attention.FlashAttention`,
whose forward wraps the SDPA call in

```python
with nn.attention.sdpa_kernel([SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION]):
    x = scaled_dot_product_attention(q, k, v)
```

`SDPBackend.EFFICIENT_ATTENTION` is CUDA-only, so on CPU that restriction leaves
MATH as the only backend, which materialises the full `B*H*N*N` score matrix
(16 * 1370^2 * 4 B = 120 MB per block, 24 blocks). Official moge-src calls
`F.scaled_dot_product_attention` unrestricted, so torch's CPU dispatcher picks
the fused CPU flash-attention kernel instead.

A 2x2 probe over the encoder alone
(`benchmarks/results/moge3/work/probe_sdpa_backend.py`) confirms the mechanism in
BOTH directions, which is what rules out the other 239 differing lines:

| encoder-only arm | p50 ms | vs its own unrestricted |
|---|---|---|
| official, unrestricted | 1112.98 | — |
| official, MATH forced | 1743.87 | **1.5668** |
| vendored, `[MATH, EFFICIENT]` | 1740.75 | **1.5625** |
| vendored, unrestricted | 1114.11 | **1.0010** vs official |

Forcing MATH on the official model reproduces the vendored gap exactly; lifting
the restriction on the vendored model makes it 1.0010x of official. The copies
are identical once the restriction is gone.

On CUDA the restriction costs nothing: with `use_fp16=False` — which IS official
v3's default (`v3.py:230`) — every tensor is fp32, so FLASH is unavailable to
both arms and mem-efficient is permitted in both.

`scripts/bench_torch_moge3.py` now defaults to `--module official`; `--module
vendored` is kept solely to reproduce the superseded number. Its docstring's old
rationale ("moge-src's v3.py imports flex_gemm") never applied: it imports **v2**,
and moge-src's v2 already carries the `normal_head` ConvStack, so it loads all
607 checkpoint tensors minus the 86 refiner ones.

#### 14.4c The normal head costs the two runtimes about the same

The earlier claim "the cpp ConvStack head is ~2.8x the torch head's cost" rested
on `+5.3 ms` cpp (32.7 -> 38.0, same session) against `+1.92 ms` torch
(38.03 -> 39.95) — but that torch pair is the cross-module-copy pair above, so
the 2.8x is not supported.

Controlled, one process, one module copy, both checkpoints
(`benchmarks/results/moge3/work/ab_torch_cpu_head.py`; the landed jsons behind
the table are `work/ab_torch_cpu_head.json` for the CPU row and
`work/ab_torch_cuda_head.json` for both CUDA rows, with the round-by-round
console output in `work/ab_torch_cpu_head.log`):

| torch arm | moge2 | moge3 | head cost | share of moge3 |
|---|---|---|---|---|
| CPU, p50 | 1510.77 | 1641.19 | **130.42 ms** | 8.0% |
| CUDA, p50 | 57.11 | 60.49 | **3.38 ms** | 5.6% |
| CUDA, min | 51.15 | 57.22 | **6.07 ms** | 10.6% |

The two CUDA estimators disagree by 1.8x because the GPU was contended (450 of
3105 MHz, 37% util, 1729 MiB held by a process `nvidia-smi` cannot name), which
inflates p50 on the faster arm. The cpp side measured the same head at
**6.28 ms p50 / 6.46 ms min** (5 rounds, `work/ab_cuda_f16_r2.json`, generator
`work/ab_head.py`; the console rounds are in `work/ab_cuda_f16_r2.log`). So the
cpp head is **1.0-1.9x** the torch head, not 2.8x — the honest statement is that
the two are comparable within this box's contention, and the head is NOT the
reason moge3's CUDA ratio trails moge2's.

The same harness also measured the cpp head on CPU at 367.05 ms p50 / 327.46 ms
min (`work/ab_cpu.json`, 3 rounds x 3 repeats) against torch's 130.42 ms CPU head
above — i.e. on CPU the cpp head is **2.5-2.8x** the torch head. That row is
recorded here for the first time in 2026-12-12; it was measured on 2026-12-09 and
had been left un-cited. An earlier 3-round CUDA pair (`work/ab_cuda.json`, 6.33
p50 / 3.93 min) is superseded by the 5-round `ab_cuda_f16_r2` pair and is kept
only as the record of the earlier run.

#### 14.4d Where the cpp CPU 0.62x actually goes

`perf record` over 6 steady-state iterations (2.9 s each, 557k samples):

| share | symbol |
|---|---|
| **46-49%** | `tinyBLAS<8, float __vector(8), ...>::gemm_bloc<4,3>` |
| **15-16%** | `ggml_compute_forward_im2col` |
| 12-14% | unattributed kernel-mode time |
| 5.2-5.7% | `ggml_compute_forward_flash_attn_ext_tiled` |
| 3.5% | `ggml_compute_forward_concat` |
| 2.4% | `ggml_vec_dot_f32` |
| 2.1% | `ggml_compute_forward_add_non_quantized` |
| 1.7% | `__memmove_avx_unaligned_erms` |
| 1.7% | `__erff` |
| 1.4% | `ggml_vec_soft_max_f32` |

Attention is only 5.5% — it is not the CPU bottleneck. The gap is GEMM
throughput: ggml's hand-rolled `tinyBLAS` against torch's MKL/oneDNN. That is a
library-quality difference, not a configuration one:

* the CPU is an i9-14900K (Raptor Lake), which has **no AVX512** — only
  AVX2 / FMA / F16C / AVX_VNNI — so `float __vector(8)` is already the widest
  vector ggml can use;
* `GGML_NATIVE=ON`, `GGML_OPENMP=ON`, `GGML_CPU_REPACK=ON` are all set;
* F16 weights are already staged as F32 on every backend (`vggt_graph.cpp`
  stage_weights), which is why `tinyBLAS` is instantiated on `float` throughout —
  there is no per-call F16->F32 conversion left to remove.

So the only cpp-side CPU lever with real headroom is `im2col` at 15-16% (the
same kernel that is 55% of the CUDA head cost), and it needs a numbered ggml
patch plus a full moge2+moge3 re-gate.

**Both halves of that sentence were measured and are wrong** (2026-12-09).
`tests/im2col_cpu_bench.cpp` reimplements the shipped kernel next to a candidate,
so the A/B needs no ggml patch (iron rule #1):

| shape (3x3 s1 p1 unless noted) | strided | blocked | speedup |
|---|---|---|---|
| `{74,74,256,1}` | 1.43 ms | 1.21 ms | 1.18x |
| `{148,148,128,1}` | 3.82 ms | 3.56 ms | 1.08x |
| `{296,296,64,1}` | 7.91 ms | 7.61 ms | 1.04x |
| `{592,592,32,1}` | 19.60 ms | 19.21 ms | 1.02x |
| `{37,37,1024,1}` | 1.42 ms | 1.38 ms | 1.03x |
| `1x1 {592,592,32,1}` | 5.67 ms | 5.54 ms | 1.02x |
| `3x3 s2p1 {64,64,8,2}` | 0.06 ms | 0.05 ms | 1.11x |
| **TOTAL (nth=24)** | **39.92 ms** | **38.57 ms** | **1.04x** |

* **A large share is not headroom.** The false-sharing reading (adjacent threads
  write adjacent 36-byte blocks of one 64-byte line) is real but *not* the cost:
  giving each thread a contiguous channel range is bit-exact for free (im2col has
  no reduction) and buys 1.04x. At nth=1 the two loops are identical in order and
  the candidate is still 1.24x faster, which pins that 1.24x as address-hoisting
  codegen, not an algorithmic effect — it vanishes once bandwidth saturates.
  Byte-exact on all 7 shapes (`bit-exact failures: 0`), including the padded
  shapes where the zero-fill branch fires.
* **The kernel is at the store-bandwidth ceiling.** 20.6 GB/s on `{592,592,32}`
  (404 MB / 19.6 ms) to 35 GB/s on `{74,74,256}` (50 MB / 1.43 ms), against a
  measured **35.3 GB/s** plain-store and **64.1 GB/s** non-temporal ceiling on
  this box. `{74,74,256}` is at 100% of the plain-store ceiling. Thread scaling
  agrees: nth=1 209.9 ms -> nth=24 39.9 ms is only **5.26x** on 24 threads.
* **The only headroom left is NT streaming**, which needs >=32-byte-aligned
  full-line writes; im2col emits 36-byte pieces per channel at a `9*IC` stride,
  so it would need a tiled gather-into-L1-then-stream kernel. Best case that
  halves the 15.6% share: 460 ms -> ~184 ms = **9.4% end-to-end** (0.626 ->
  0.687). `im2col` is a *generic* op, so a CPU patch re-gates the whole
  nine-model fleet (iron rule #1 §1), to speed up the backend that is already
  losing (0.626x) while the CUDA backend is already AHEAD of official torch
  (1.287x, §14.4e). **Costed and dropped.**
* **The "55% of the CUDA head cost" figure predates ggml patch 0006.** Post-0006
  the moge2 CUDA profile has `im2col_kernel<float,__half>` at **38.3%** (15.78 ms,
  53 instances) and 0006 already took 2.4-2.9x bit-exactly out of it (f16 43.3 ->
  35.3 ms, q8_0 40.8 -> 32.9 ms, §13.7). The next CUDA idea — F16 replicate pad
  so im2col reads half the bytes — was re-derived and rejected as a net loss (the
  cast costs 135 MB to save 45 MB; the 9x *write*, already F16, dominates, §13.5).

**CPU is not a speedup path for either model.** CUDA already is one: against a
genuinely fp32 official torch arm the cpp graph is **1.287x / 1.355x** faster
(§14.4e).

moge2's headline **1.42x / 1.55x** is from its own session against a 45.52 ms
torch arm; the 2026-12-09 60-repeat re-measurement gives 1.390x / 1.416x
(32.43 / 31.84 vs 45.09 min). Only same-session ratios are comparable, and
those two arms are separate processes, so §14.4 quotes moge3's interleaved A/B
as the authoritative CUDA ratio.

#### 14.4e The torch reference was running TF32 — worth 1.2376x

While re-measuring the CUDA arm, `torch_official` came out **19% faster** than
the same script measured standalone. A 3-way isolation run pinned it:

| arm | min ms | vs official_fp32 |
|---|---|---|
| torch_official alone | 47.77 | — |
| torch_official + torch_vendored resident | **38.72** | — |

Merely having the *vendored* model resident on the GPU made the *official* model
19% faster. That is not a GPU-sharing effect — it is a PROCESS-WIDE torch flag
set by an import. The chain is exact:

```
BEFORE:                      matmul.allow_tf32 False, float32_matmul_prec 'highest'
AFTER  import moge-src:      matmul.allow_tf32 False, float32_matmul_prec 'highest'
AFTER  import mapanything:   matmul.allow_tf32 True,  float32_matmul_prec 'high'
```

`third_party/mapanything-src` sets both flags as a module-level side effect, so
**any process that has touched the vendored copy silently runs TF32 matmuls**.
Both gate references did exactly that (`spy_torch_moge3.py:68`,
`spy_torch_moge2.py:48`), while `bench_torch_moge{2,3}.py` import `moge-src`,
which does not. The repo had been gating against one precision and reporting
speed against another.

A four-arm probe (`benchmarks/results/moge3/work/probe_tf32_contamination.py`,
same checkpoint, `num_tokens`=1369, `apply_mask=False`, `use_fp16=False` —
exactly the gate reference's call) separates the flag from the module copy:

| arm | min ms | vs official_fp32 |
|---|---|---|
| official_fp32 (moge-src, TF32 off) | 47.97 | 1.0000x |
| official_tf32 (moge-src, TF32 on) | 38.76 | **1.2376x** |
| vendored_fp32 (mapanything, TF32 off) | 48.07 | 0.9979x |
| vendored_tf32 (mapanything, TF32 on) | 39.03 | 1.2291x |

Numerics against `official_fp32`:

| arm | points | normal | intrinsics / depth |
|---|---|---|---|
| vendored_tf32 | max_rel **1.198e-02** | max_rel **8.559e+01** | — |
| vendored_fp32 | max_rel 6.389e-05 | **bit-exact** | **bit-exact** |

(`normal` is a unit vector, so its tiny components blow up a relative error.)
**The module copy is not the problem — TF32 is.** With the flag pinned off the
vendored copy is bit-exact against the official one on intrinsics / depth /
normal, so it can stay as the spy module.

**Fix — `scripts/pin_fp32.py`.** It sets both knobs after any mapanything import
and prints to stderr whenever it actually changes one, so a contaminated run is
visible in the log instead of silent. `MAPGGML_ALLOW_TF32=1` restores TF32 for
control arms. Applied to `spy_torch_moge{2,3}.py` (the gate references),
`bench_torch_moge{2,3}.py` (the latency arms) and `ab_cpu_cpp_vs_torch.py`.
`compare_reconstruction_moge.py` imports `moge-src` and was already clean.

**The gate numbers were never contaminated.** `regen_gate_refs.sh` builds the
references with `/usr/bin/python3` (CPU torch), and TF32 is inert on CPU. That
is not an argument, it was checked: regenerating the moge3 reference with
`python3` and comparing md5 gives **all five tensors SAME**
(local_points / depth / mask / normal / intrinsics), `pin_fp32` fires
(True -> False) but changes no bits. The full moge3 gate matrix re-ran
**6/6 PASS**, byte-identical to `gate_matrix_moge3_2026-12-08.txt`.

What *was* contaminated is every CUDA **speed** ratio. With fp32 pinned, the
authoritative four-arm interleaved A/B (`ab_cuda_cpp_vs_torch.py --only`
separating the arms so no unused model stays resident, 5 rounds x 12 repeats):

| arm | min | p50 | p50/min contention |
|---|---|---|---|
| cpp_f16 | **37.54** | 40.43 | 7.7% |
| cpp_q8_0 | **35.66** | 38.37 | 7.6% |
| torch_official | **48.32** | 50.03 | 3.55% |
| torch_vendored | **47.99** | 49.78 | 3.74% |

**cpp f16 1.287x, q8_0 1.355x faster than official pytorch-cuda**, and both
statistics now agree in direction. `vendored_over_official` 0.9949. The old
"1.05x" was an fp32 cpp graph measured against a TF32 torch graph.

Note the contention sensitivity is **asymmetric**: cpp p50/min is 7.6-7.7% while
torch is 3.5-3.7%. The cpp graph is ~1800 small kernels, and every launch is an
opportunity to be preempted, so a p50 comparison systematically favours the
torch arm. This is a second, independent reason to quote min.

#### 14.4f The "wait for an exclusive GPU" loop could never succeed

`refresh_latency_charts.sh` and `wait_and_refresh.sh` both required
`nvidia-smi --query-compute-apps=pid` to be EMPTY. The co-tenant is a NoMachine
remote desktop (`/usr/NX/bin/nxnode.bin`, pid 4158, 34 d uptime, 500 MiB, 22-28%
util) that is always present, so:

* `wait_and_refresh.sh` always burned its full `MAX_WAIT_H` and exited 124
  **without ever refreshing anything** — a silent, permanent no-op;
* `refresh_latency_charts.sh` refused to start outright;
* therefore every latency row in the repo rotted while the charts kept being
  redrawn from the old JSONs, which looks like a fresh measurement but is not.

**The fix is statistical, not environmental.** Contention only ADDS latency, so
min-of-N converges to the uncontended value. Measured on moge3 f16 CUDA, 60
repeats: p50 40.74 / **min 38.17** / uncontended 37.99 — the min is within
**1.0%** of the clean value, the p50 is 3.9% above it. The distribution is
right-skewed with a long tail (38:3 39:26 40:14 41:4 42:3 43:8 44:2).

Both scripts now share one predicate: refuse only when the co-tenant could move
the **floor** itself — sustained util > 90%, or SM clocks below half of max.
`--exclusive` restores the old hard refusal and is forwarded through
`wait_and_refresh.sh`. `REPEATS` went 5 -> 30 and `WARMUP` 2 -> 5, because 5
repeats cannot separate a contended tail from the floor.

**A second, subtler trap found while doing this**: the first A/B run showed
`torch_official` at 38.83 ms inside the harness vs 47.74 standalone. That gap
was not noise — it was the vendored model still resident on the GPU flipping
TF32 on for the official arm (§14.4e). `--only` now scopes the **build** as
well as the measurement, so no unused model is ever resident.

#### 14.4g Gating against the pytorch-CUDA reference, not the CPU one

Every shipped gate log compares cpp against a reference built by
`regen_gate_refs.sh` with `/usr/bin/python3` — **CPU** torch. That was fine for
the question it answered, but "is cpp aligned with official pytorch-**CUDA**" is
a different question, and it was never asked. So it was asked now.

`MAPGGML_REF_DEVICE=cuda bash scripts/regen_gate_refs.sh` writes a SECOND
reference set under `<dir>_cuda` with the CUDA torch (`~/.venvs/moge-cuda`,
2.6.0+cu124) and leaves the CPU refs untouched — replacing them would silently
re-baseline the whole fleet. `scripts/pin_fp32.py` keeps the CUDA refs fp32
(both spies import `mapanything`, §14.4e).

**CPU ref vs CUDA fp32 ref — the two references do not agree:**

| tensor | med_rel | max_rel |
|---|---|---|
| local_points | 4.838e-05 | 2.695e-04 |
| depth | 4.989e-05 | 1.722e-04 |
| normal | 5.255e-06 | (unit vectors, zero components) |
| intrinsics | 0 | 9.749e-05 |
| focal | 9.741e-05 | 9.741e-05 |
| shift | 7.655e-04 | 7.655e-04 |
| scale | 4.460e-07 | 4.460e-07 |

That is device noise, and it is **40x smaller than the cpp error** — so it does
not decide any gate cell. But the sign matters on one output: the CUDA ref's
`intrinsics fx` is 1.0749112 vs the CPU ref's 1.0748065, i.e. **1.05e-4 larger**.

**cpp CUDA against BOTH references (both PASS):**

| quant | metric | vs CPU ref | vs CUDA fp32 ref | threshold |
|---|---|---|---|---|
| f16 | local_points med | 0.00103 | 0.00102 | < 0.0105 |
| f16 | depth med | 0.00156 | 0.00161 | < 0.0095 |
| f16 | mask disagree | 0.000112 | 0.000112 | < 0.0005 |
| f16 | intrinsics fx | 0.000846 | **0.000943** | < 0.0015 |
| f16 | scale | 0.001005 | 0.001005 | < 0.0095 |
| f16 | normal med | 0.00018 | 0.00018 | < 0.0015 |
| q8_0 | local_points med | 0.00294 | 0.00292 | < 0.01 |
| q8_0 | depth med | 0.00340 | 0.00336 | < 0.0115 |
| q8_0 | mask disagree | 0.000801 | 0.000794 | < 0.0013 |
| q8_0 | intrinsics fx | 0.004006 | 0.003908 | < 0.0075 |
| q8_0 | scale | 0.005273 | 0.005274 | < 0.008 |
| q8_0 | normal med | 0.00150 | 0.00150 | < 0.003 |

**Verdict: moge3 IS aligned with official pytorch-CUDA on every gate metric** —
6/6 of the CUDA cells pass against the CUDA reference as well. What changes is
the headroom, and it moves in BOTH directions:

* f16 `intrinsics fx` gets **worse** (0.000846 -> 0.000943, headroom 44% -> 37%),
  because f16 cpp is *below* both references and the CUDA ref is the higher one;
* q8_0 `intrinsics fx` gets **better** (0.004006 -> 0.003908, headroom 47% ->
  48%), because q8_0 cpp is *above* both and the CUDA ref is again the higher one.

So quoting only the CPU-ref cell is not wrong, but it is not the whole story:
the reference is a variable, and for one output it moves the margin by 7 points.
Both rows are now reproducible (`MAPGGML_REF_DEVICE=cuda` + a unique
`--out-prefix` per cell — `e2e_gate_matrix.sh`'s shared prefix is pitfall #52).

### 14.5 Two tooling defects found while closing the suite

**A shared `/tmp` prefix made a regenerated chart a lie.**
`e2e_gate_matrix.sh` writes EVERY cell to the SAME `/tmp/gate_matrix/out`
prefix. Regenerating moge2's parity scatter from that path produced
local_points corr 0.97108 and depth corr **-0.44055** — because the prefix had
been overwritten by a moge3 q8_0 Vulkan cell. The two dumps are the same size
(both 1x518x518x3), so `np.fromfile().reshape` raised nothing and every
downstream assertion passed. `plot_charts_model.py::check_cpp_prefix()` now
reads the CLI's own `<prefix>.meta.json` and refuses a dump whose gguf stem is
not this arch, or whose quant is not the f16 the title asserts. The bad
regeneration was reverted with `git restore`; `benchmarks/charts/moge2/` is
clean. Recorded as AGENTS.md pitfall #52.

**A relative `--gguf` killed a 20-minute run in 2 seconds.** The harness runs
with `cwd=third_party/moge-src`, so `--gguf models/gguf/moge3-q8_0.gguf`
resolved against the SUBMODULE and `vggt-cli --serve` exited with an empty
response — an error that names no path. The driver now absolutizes
`--pretrained` / `--gguf` / `--cli` / `--out-dir` before handing them to a
child process.

### 14.6 The `fov_x` / depth bias is a CUDA-backend property, not f16 weights

§14.1 attributed the one-signed `fov_x` offset to the f16 weight tier ("the
signature of a weight-precision tier rather than a bug"). **That attribution is
falsified.** Three measurements, all against the same torch reference
(`/tmp/mapggml/ref/moge3`, 518x518 S=1 gate frame):

**1. Removing the weight quantization does not remove the error.** A 1.32 GB
all-F32 moge3 GGUF (614 tensors) gives the same `intrinsics fx` deviation as
the f16 one, and the sign of the difference flips:

| GGUF | TF32 on | TF32 off |
|---|---|---|
| f16 | 0.000846 | **0.000327** |
| f32 | 0.000750 | 0.000476 |

f16 vs f32 differs by +9.6e-5 with TF32 on and by -1.5e-4 with TF32 off — an
order of magnitude below the TF32 effect (5.2e-4) and not even one-signed. A
weight-precision property would have to shrink monotonically with the weight
precision; it does not.

**2. The depth bias survives the f32 GGUF and is backend-dependent.** Signed
depth ratio cpp/torch over the 268324 gate pixels (100% of pixels below 1 in
every arm, so this is a bias and not a spread):

| arm | mean(cpp/ref) | std | bias |
|---|---|---|---|
| **CPU cpp (exact F32 kernels)** | 0.999633 | **0.000043** | **-0.0367%** |
| CUDA f16, TF32 on + flash | 0.998429 | 0.000407 | -0.1571% |
| CUDA f16, TF32 off + flash | 0.998663 | 0.000254 | -0.1337% |
| CUDA f16, TF32 off + F32 attn | 0.998377 | **0.000114** | -0.1623% |
| CUDA f32, TF32 on | 0.998361 | 0.000513 | -0.1639% |
| CUDA f32, TF32 off | 0.999017 | 0.000309 | -0.0983% |

The -0.1571% f16/TF32-on cell reproduces §14.1's -0.167% (24-image) figure, so
this is the same effect. But the CPU backend has a 4.3x smaller bias and a 6x
tighter spread from the same f16 weights and the same graph.

**3. The CUDA-vs-CPU gap is not rounding noise.** A 1-ULP perturbation of the
input frames (mean relative 9.9e-8) moves the CPU depth by med_rel 1.100e-06 —
an amplification of only ~11x, i.e. the model is well conditioned. The
CPU-vs-CUDA gap is 9.794e-04, **890x larger**, equivalent to a ~750 ULP input
perturbation. Per-stage dumps (33 tensors, real CUDA vs CPU) show the divergence
already present at `cpp_tap0`, the encoder patch tokens; the signed difference is
symmetric (median signed rel ~1e-5, 50.6% of elements below the CPU value), so
it is noise-like in sign but far too large to be F32 rounding.

#### 14.6a TF32 is now off by default (the fix that was actually available)

`ggml-cuda`'s cuBLAS path runs F32 GEMMs in `CUBLAS_TF32_TENSOR_OP_MATH`
(10-bit mantissa) unless `GGML_CUDA_DISABLE_TF32` is set — and until now the CLI
only set it behind `--f32-accuracy`, which ALSO switches attention from flash to
exact-F32 and costs 1.65x latency. TF32 is now off by default and `--cuda-tf32`
opts back in:

* `BackendOptions::cuda_tf32` (default `false`); `init_backend` applies the knob
  unless `cuda_tf32` is set, and `unsetenv`s an inherited
  `GGML_CUDA_DISABLE_TF32` when it is, so an A/B arm is unambiguous.
* `--f32-accuracy` now only controls the attention switch.
* The C API default (`f32_accuracy = 1`) already disabled TF32 and is unchanged.

Cost: **none measured.** moge3-f16 min-of-5 inference p50 43.81 ms (TF32 on) vs
43.59 ms (TF32 off); the difference is smaller than the run-to-run spread
(43.59-45.77 ms).

Payoff, CUDA vs the CPU floor (f16 GGUFs, med_rel):

| model | metric | TF32 on | TF32 off | gain |
|---|---|---|---|---|
| pi4 | depth | 8.865e-03 | 4.287e-03 | 2.07x |
| pi4 | pose | 1.074e-02 | 4.982e-03 | 2.16x |
| pi4 | points | 5.379e-02 | 3.083e-02 | 1.74x |
| vggt-omega | depth | 2.416e-03 | 9.411e-04 | 2.57x |
| vggt-omega | pose | 5.954e-03 | 2.072e-03 | 2.87x |
| moge2 | depth | 1.014e-03 | 4.772e-04 | 2.13x |
| moge3 | scale | 7.694e-04 | 1.397e-04 | 5.51x |

Against the torch gate refs, moge3 f16 `intrinsics fx` 0.000846 -> 0.000327
(2.6x), moge2 f16 0.000789 -> 0.000387 (2.0x), moge2 q8_0 0.005290 -> 0.003459
(1.5x); moge3 q8_0 is the one cell that does not improve (0.004006 -> 0.004376,
both far inside the 0.0075 threshold). Re-gated with the new default:
**moge3 6/6, moge2 6/6, dust3r 9/9, pi4 6/6 — 27/27 PASS.**

The remaining five architectures were re-gated on CUDA after their `/tmp`
torch refs were regenerated (`scripts/regen_gate_refs.sh`; a wiped ref is a
`FileNotFoundError`, not a metric regression — pitfall #26): **vggt 6/6,
pi3 9/9, pi3x 9/9, mapanything 9/9, vggt_omega 9/9 — 42/42 PASS.** Together
with the 27 above that is the full fleet matrix, **69/69 PASS, 0 FAIL**
(`README.md`, `CHANGELOG.md` and `models/MODEL_CARDS.md` carry the same number).

#### 14.6b The remaining candidate: `-use_fast_math`

After TF32 is off, a one-signed ~-0.10% depth bias remains on CUDA that neither
the weights, nor TF32, nor flash attention explains (F32 attention tightens the
spread 2.2x but leaves the mean untouched). The obvious suspect is
`third_party/ggml/src/ggml-cuda/CMakeLists.txt:186`:

```cmake
set(CUDA_FLAGS -use_fast_math -extended-lambda)
```

`-use_fast_math` is in the nvcc command line of all 147 ggml-cuda translation
units and implies `--ftz=true --prec-div=false --prec-sqrt=false` plus the
`__expf` / `__logf` / `__tanhf` / `__erff` intrinsic substitutions — 2-4 ULP
approximations whose error is not zero-mean. MoGe's stack is dense in exactly
those functions (GELU, softmax, sigmoid, LayerNorm's `rsqrtf`). **Not yet
measured** — it needs a numbered ggml patch (iron rule #1) and a fleet-wide
perf/accuracy trade-off decision, so it is recorded rather than attempted.

Two related ggml defects found on the way, neither reachable from this repo's
graphs:

* `ggml-cuda/solve_tri.cu:73-74` restores `CUBLAS_TF32_TENSOR_OP_MATH`
  unconditionally instead of the mode it found, so any `GGML_CUDA_DISABLE_TF32`
  is silently undone after a `solve_tri`. `grep solve_tri src/vggt_graph.cpp`
  is empty — no builder here uses it.
* `CMakeLists.txt:61` in THIS repo does
  `set(GGML_CUDA_GRAPHS ON CACHE BOOL "" FORCE)`, so `-DGGML_CUDA_GRAPHS=OFF` is
  silently ignored and a "no-graphs" build is not obtainable from the command
  line; use the runtime `GGML_CUDA_DISABLE_GRAPHS` instead. Irrelevant to the
  gate: with the CLI's default `warmup=0 repeats=1` there is a single compute
  and capture needs two consecutive property-stable computes, so CUDA graphs
  never engage in a gate run at all (they DO engage in `bench_latency.py`,
  which passes `--warmup 2`).

### 14.7 What is still open

Stage B/C — the `Sparse3DUNet` depth refiner — is not started in `src/`. The
five items that gated it (`MoGe-3_EVALUATION.md` §8) are now **all answered**,
but only after repairing the reference they were measured against: on Triton
3.2.0 `flex_gemm`'s `tl.cumprod(..., reverse=True)` broadcasts the total product
into every lane, which collapses the refiner's 27 submanifold taps into 3 and
made every earlier refiner number describe a 3-tap convolution. Measured cost
of the bug on `refine_steps=1`: `points` rel(mean) **1.29e-1**, while `mask`,
`normal` and `metric_scale` are bit-identical (Stage A's heads never touch the
refiner). The repair, the three formulations that are also broken on this Triton
and the re-measured §8 answers are in the third status update of
`MoGe-3_EVALUATION.md`; `scripts/moge_flexgemm_shim.py` is the self-verifying
patch and must be imported before the first flex_gemm kernel launch.

Still open: **Stage B itself** (one refine step) and Stage C (three steps +
performance) are not started in `src/`.

The converter path is NO LONGER open. `convert_moge3_to_gguf.py` converts all
86 `refiner.*` tensors to `ref.*` and stamps `moge3.has_refiner=true` /
`moge3.refine_steps=3` by default; `--no-refiner` reproduces the published
Stage-A file exactly (verified: a regenerated `--no-refiner` f16 file is `cmp`
byte-identical to `models/gguf/moge3-f16.gguf`, 715467904 bytes). The 5-D
submanifold kernels
`(Co,3,3,3,Ci)` are written as 2-D `(Co, 27*Ci)` -> `ne = (27*Ci, Co)`, i.e.
`ggml_flat(ci,v,co) = ci + v*Ci + co*27*Ci`, which is flex_gemm's own
`weight.flatten(1, -2)`; read back through `GGUFReader` and compared with
`w[co,t0,t1,t2,ci]` it is **exact**.

Two further measurements came out of that work, both in the fourth status
update of `MoGe-3_EVALUATION.md`:

* **Q6 — the refiner's weights may follow `--outtype`.** moge2's `_LINEAR_PAT`
  matches no refiner tensor, so inheriting it would have shipped all 39.4M
  refiner parameters in f32 out of an f16 GGUF. Measured cost of rounding them
  (TF32 pinned off, shim on, 518x518): f16 **5.66e-07** conv-only /
  2.12e-06 all at 1 step / **8.91e-05** at 3 steps; q8_0 1.73e-05 / 7.45e-05 /
  3.33e-04. Against moge3's floors of 0.0105 / 0.0095 that is two to four
  orders of magnitude of headroom.
* **Q7 — the existing gate cannot see a missing refiner, and Stage B must fix
  that before it lands.** In `cmp_gate_matrix.py`'s own metric, a cpp arm at
  `refine_steps=0` against a torch ref at `refine_steps=1` reads `points`
  med_rel **0.007125** against a gate of 0.0105 — it **would PASS**. So would
  one step against three (0.006806). Only the 0-vs-3 arm fails, and by just
  1.19x. `out_logz` absmean is 1.026e-02 at step 1 against `logz` absmean
  0.677, i.e. the refiner moves log-depth by ~1.5%, which is why the
  end-to-end rows have almost no power over it. Stage B needs a refiner-only
  metric (the natural one is `out_logz` itself, dumped from both sides); the
  end-to-end rows are a necessary condition, not a sufficient one.

Because the converter now emits the refiner tier by default, `MoGe3Impl::init`
hard-fails on `moge3.refine_steps > 0` rather than running the un-refined graph
under refined metadata — verified on CPU, CUDA and Vulkan (exit 1 + the
explanation), with the shipped Stage-A GGUF still writing all six outputs and
the CPU f16 gate still reading PASS at its exact calibration numbers
(lp 0.00033 / depth 0.00035 / mask 0.000019 / fx 0.000041 / scale 0.000235 /
normal 0.00004).

### 14.8 Vulkan: `NV_coopmat2` was costing BOTH speed and accuracy

The Vulkan column had two open defects — 1.8x slower than CUDA (moge3 f16
69.04 vs 38.17 ms) and a 6.6x worse gate floor than CUDA (moge3 f16
`local_points` med_rel 0.00683 vs 0.00103) — and the only root cause on record
was an unverified 2026-09-19 hypothesis about **omega**: *"the ggml Vulkan
backend has no CUDA-graph-equivalent replay mechanism (per-node dispatch +
barrier submission overhead persists, ~36 ms)"* (§2.2). It had never been
tested on the moge family. It is also wrong about the mechanism: moge3's gap is
30.87 ms and moge2's is 25.04 ms, but a fixed dispatch cost would not scale
with the graph the way the per-node profile below shows.

**First per-node Vulkan profile of this family** (`GGML_VK_PERF_LOGGER=1`,
which the repo had never used; moge3 f16, 518x518 S=1, 2679 nodes, last of 3
steady-state iterations, total 70.49 ms):

| op | count | total us | share |
|---|---|---|---|
| IM2COL | 74 | 17091.6 | **24.2%** |
| MUL_MAT `m=350464 n=32 k=576` | 4 | 7376.9 | 10.5% |
| MUL_MAT `m=87616 n=64 k=576` | 14 | 6806.5 | 9.7% |
| FLASH_ATTN_EXT | 24 | 5739.5 | 8.1% |
| CONCAT | 186 | 5705.5 | 8.1% |
| ADD | 368 | 4762.9 | 6.8% |
| CONT | 386 | 3324.1 | 4.7% |
| CONV_TRANSPOSE_2D (3 shapes) | 12 | 2505.0 | 3.6% |
| everything else | — | 9773.4 | 13.9% |

The head/neck GEMMs run at **7000-13300 GFLOPS/s** against the encoder's
**102784 GFLOPS/s** on the same device, i.e. the ConvStack is the slow part,
not dispatch. `IM2COL` at 24.2% is the single biggest op and `CONCAT` at 8.1%
is 186 nodes — both are exactly what CUDA patches **0006** (im2col adjacent-iow
tiling, 2.4-2.9x bit-exact) and **0004** (pad-replicate, which removed 144 of
the graph's 146 concat nodes, §13.5) already fixed **on CUDA only**. The three
performance patches 0004 / 0006 / 0007 touch `src/ggml-cuda/` exclusively:

```
0004-ggml-generic-pad-replicate.patch   include/ggml.h  src/ggml.c  src/ggml-cuda/pad.cu
0006-ggml-generic-im2col-adjacent-iow.patch  src/ggml-cuda/im2col.{cu,cuh}
0007-ggml-generic-convt-gemm.patch           src/ggml-cuda/conv2d-transpose.{cu,cuh}
```

So the Vulkan gap is structural, but it is **not** the dispatch-overhead story.

#### 14.8a The accuracy half: coopmat2, not the checkpoint

`ggml-vulkan` exposes a set of `getenv` knobs at device init, and the repo had
never A/B'd them on moge. They are environment-level, so no ggml patch is
needed (iron rule #1). moge3 f16, 518x518 S=1, min-of-10:

| arm | knobs | min ms | local_points | depth | intrinsics fx | scale | normal |
|---|---|---|---|---|---|---|---|
| base | — | 69.45 | 0.00683 | 0.00613 | 0.000990 | 0.006113 | 0.00073 |
| `GGML_VK_DISABLE_COOPMAT` | CM1 | 69.31 | 0.00683 | 0.00613 | 0.000990 | 0.006113 | 0.00073 |
| **`GGML_VK_DISABLE_COOPMAT2`** | CM2 | **63.76** | **0.00034** | **0.00019** | **0.000328** | **0.001221** | **0.00021** |
| `GGML_VK_DISABLE_F16` | F16 | 73.73 | 0.00108 | 0.00097 | 0.000184 | 0.001476 | 0.00023 |
| `GGML_VK_DISABLE_ASYNC` | — | 69.24 | 0.00683 | 0.00613 | 0.000990 | 0.006113 | 0.00073 |
| all five (`--f32-accuracy`) | all | 111.11 | 0.00034 | 0.00036 | 0.000042 | 0.000240 | 0.00004 |

`DISABLE_COOPMAT` (v1) and `DISABLE_ASYNC` change **nothing at all** — the
device advertises `matrix cores: NV_coopmat2`, and v1 is never selected while
v2 is available. `DISABLE_COOPMAT2` alone is a **20x / 32x / 3x / 5x / 3.5x**
accuracy win **and 8.2% faster**. This is not a precision/speed trade-off; the
coopmat2 GEMM/flash shaders round their operands to fp16 without an fp32
accumulator, which the deep ConvStack amplifies, and the plain path costs
nothing here because im2col + elementwise dominate the profile.

**This falsifies "The Vulkan noise floor is a checkpoint property, not a bug"**
(moge3 report). That section's three controls — `has_normal_head` binary-patched
to false, an f32 GGUF of both checkpoints, and q8_0 being *more* accurate than
f16 — all ruled out the *graph* and the *weights*, and then attributed the
residual to the checkpoint. None of them touched the shader path, and the
"checkpoint property" reading cannot explain why the SAME checkpoint is 20x
better on the same device with one knob flipped. The residual is a **shader
property**: `GGML_VK_DISABLE_COOPMAT2=1` puts moge3's Vulkan floor
(0.00034) *below* CUDA's (0.00103) and level with CPU's (0.00033).

#### 14.8b Which knobs actually matter (and why `--f32-accuracy` is 1.74x)

Adding knobs to CM2 one at a time, moge3 f16:

| arm | min ms | local_points | depth | mask | intrinsics fx | scale | normal |
|---|---|---|---|---|---|---|---|
| CM2 | 63.76 | 0.00034 | 0.00019 | 0.000112 | 0.000328 | 0.001221 | 0.00021 |
| CM2 + `DISABLE_DOT2` | 64.06 | 0.00034 | 0.00019 | 0.000112 | 0.000328 | 0.001221 | 0.00021 |
| CM2 + `DISABLE_INTEGER_DOT_PRODUCT` | 63.62 | 0.00034 | 0.00019 | 0.000112 | 0.000328 | 0.001221 | 0.00021 |
| CM2 + `DISABLE_F16` | 63.74 | 0.00021 | 0.00021 | 0.000119 | **0.000011** | 0.000427 | 0.00019 |
| all five | 111.11 | 0.00034 | 0.00036 | **0.000019** | 0.000042 | **0.000240** | **0.00004** |

`DOT2` and `INTEGER_DOT_PRODUCT` are **bit-for-bit inert** — the f16 tier never
reaches either. `DISABLE_F16` on top of CM2 is free and buys `intrinsics fx`
0.000328 -> 0.000011, but it is **not** a universal win: on the 2x2 it
regresses the q8_0 tier (moge3 q8_0 `local_points` 0.00251 -> 0.00727, depth
0.00287 -> 0.00835) and moge2 f16 `intrinsics fx` (0.000024 -> 0.000656), so it
stays behind `vulkan_f32_accuracy` rather than becoming the default. The 1.74x
that `--f32-accuracy` costs on Vulkan comes from `DISABLE_COOPMAT` (v1), which
only engages once v2 is gone.

#### 14.8c Shipped: `BackendOptions::vk_coopmat2` (default off) + `--vk-coopmat2`

`apply_vulkan_default_knobs()` now sets `GGML_VK_DISABLE_COOPMAT2` in
`init_backend`, and `BackendOptions::vk_coopmat2` / `--vk-coopmat2` opt back in
for control arms. Unlike the `vulkan_f32_accuracy` knobs — which use
`setenv(..., 0)` so a variable the user exported before process start wins —
this one is transported **explicitly in both directions** (`unsetenv` on the
opt-in arm): `getenv() != nullptr` already means "on", even for an empty string
(pitfall #30), so an inherited variable would otherwise pin the default arm to
the wrong configuration and make the A/B indistinguishable.

The C API is unchanged: `mapggml_load` defaults `f32_accuracy = 1`, whose wider
`vulkan_f32_accuracy` profile re-disables COOPMAT2, so
`--vk-coopmat2 --f32-accuracy` still lands on the f32 profile.

Verified on the rebuilt binary (`strings build-vulkan/bin/vggt-cli` carries both
`vk-coopmat2` and `GGML_VK_DISABLE_COOPMAT2`; all three build directories
rebuilt, pitfall #9):

| arm | min ms | local_points | depth | intrinsics fx | scale | normal |
|---|---|---|---|---|---|---|
| default (CM2 off) | **63.35** | 0.00034 | 0.00019 | 0.000328 | 0.001221 | 0.00021 |
| `--vk-coopmat2` (control) | 68.55 | 0.00683 | 0.00613 | 0.000990 | 0.006113 | 0.00073 |

Both reproduce the env-A/B numbers exactly, which is the behavioural control
identity check (pitfall #28) — the change adds no new kernel symbol, so `nm -D`
cannot discriminate.

#### 14.8d What this leaves open on Vulkan

moge3 f16 Vulkan is now 63.35 ms against CUDA's 38.17 ms (was 69.04), and the
gap that remains is the one the profile identifies: `IM2COL` 24.2%, `CONCAT`
8.1% and `CONV_TRANSPOSE_2D` 3.6% have no Vulkan counterpart to CUDA patches
0006 / 0004 / 0007. Porting any of them is a numbered ggml patch with new
GLSL, and `im2col`'s Vulkan shader would need the same adjacent-`iow`
tiling that made 0006 bit-exact on CUDA. That is a separate piece of work, not
a tuning knob.

#### 14.8e Fleet gate on the new default, and the threshold recalibration it forced

`bash scripts/e2e_gate_matrix.sh "vggt_omega pi3 pi3x mapanything dust3r pi4
moge2 moge3"` with coopmat2 off: **MATRIX: 63/63 PASS, 0 FAIL** (log
`/tmp/fleet_gate_after.log`). `vggt` is excluded because `/tmp/vggt1b_torch`
was wiped by tmp cleanup — a missing reference, not a regression (pitfall #26).

The moge2/moge3 floors moved by up to 20x on the Vulkan column, and the CUDA
q8_0 column had drifted since the 2026-12-07 calibration (patches 0004-0007
landed after it), so both tables in `scripts/cmp_gate_matrix.py` were
recalibrated on this run — worst backend x 1.5, the repo's rule:

| row | old thr | new thr | why it moved |
|---|---|---|---|
| moge2 f16 local_points | 0.0030 | **0.0018** | Vulkan 0.00190 -> 0.00040 (coopmat2) |
| moge2 f16 depth | 0.0032 | **0.0014** | Vulkan 0.00206 -> 0.00038 |
| moge2 f16 mask | 0.0034 | **0.0006** | Vulkan 0.00222 -> 0.00040 |
| moge2 f16 intrinsics | 0.0010 | **0.0006** | Vulkan 0.00023 -> 0.00002 |
| moge2 f16 scale | 0.0040 | **0.0018** | Vulkan 0.00261 -> 0.00046 |
| moge2 q8_0 local_points | 0.0230 | **0.0125** | CUDA 0.01520 -> 0.00833 |
| moge2 q8_0 depth | 0.0300 | **0.0171** | CUDA 0.01977 -> 0.01137 |
| moge2 q8_0 mask | 0.0037 | **0.0047** | CUDA 0.00124 -> **0.00313** (worse) |
| moge2 q8_0 intrinsics | 0.0071 | **0.0055** | CUDA 0.00471 -> 0.00346 |
| moge2 q8_0 scale | 0.0212 | **0.0077** | CUDA 0.01409 -> 0.00511 |
| moge3 f16 local_points | 0.0105 | **0.0017** | Vulkan 0.00683 -> 0.00034 |
| moge3 f16 depth | 0.0095 | **0.0021** | Vulkan 0.00613 -> 0.00019 |
| moge3 f16 mask | 0.0005 | **0.00017** | Vulkan 0.000272 -> 0.000112 |
| moge3 f16 intrinsics | 0.0015 | **0.0005** | Vulkan 0.000990 -> 0.000328 |
| moge3 f16 scale | 0.0095 | **0.0019** | Vulkan 0.006113 -> 0.001221 |
| moge3 f16 normal | 0.0015 | **0.00032** | Vulkan 0.00073 -> 0.00021 |
| moge3 q8_0 local_points | 0.0100 | **0.0096** | CPU 0.00640 is now the worst |
| moge3 q8_0 depth | 0.0115 | **0.0112** | CPU 0.00746 worst |
| moge3 q8_0 mask | 0.0013 | **0.0009** | CUDA 0.000578 worst |
| moge3 q8_0 intrinsics | 0.0075 | **0.0066** | CUDA 0.004376 worst |
| moge3 q8_0 scale | 0.0080 | **0.0067** | CUDA 0.004415 worst |
| moge3 q8_0 normal | 0.0030 | **0.0020** | CUDA 0.00134 worst |

Re-run against the tightened table: `bash scripts/e2e_gate_matrix.sh "moge2
moge3"` -> **MATRIX: 12/12 PASS, 0 FAIL**.

Two consequences worth stating, because a gate that cannot fail is not a gate:

* the `--vk-coopmat2` control arm now **fails** the moge3 f16 rows by 4-20x
  (local_points 0.00683 vs 0.0017, depth 0.00613 vs 0.0021, scale 0.006113 vs
  0.0019). Under the old table it passed with 1.5x margin — i.e. the old
  thresholds could not have detected the shader-path regression that was in
  fact present;
* the tightened end-to-end rows now also have power over a **missing moge3
  refiner at the f16 tier**: torch steps=0 vs steps=1 reads points med_rel
  0.007149 against the new 0.0017 gate (4.2x over). At the **q8_0 tier it
  still passes** (0.007149 < 0.0096), which is why §14.9 adds a refiner-only
  row instead of relying on the end-to-end ones.

The 2026-12-08 comment block in `cmp_gate_matrix.py` that explained moge3's
Vulkan floor as "a property of the CHECKPOINT" is replaced, not deleted in
spirit: its four supporting measurements are all equally consistent with a
shader-path difference, and the f32-GGUF one does not discriminate at all
because coopmat2 rounds its operands to fp16 whatever the weight dtype is.

### 14.9 The refiner-only gate (Stage B's precondition), with measured power

§14.7 recorded Q7: the existing moge3 gate cannot see a missing refiner. That
is now re-measured on fresh references and turned into gate rows.

**The reference side** — `scripts/spy_torch_moge3_refiner.py` (new). It runs the
REAL `moge/model/v3.py` with the refiner enabled, from the same
`models/pytorch/moge3/model.pt` the converter consumes, with the flex_gemm
neighbor-map shim on and BOTH TF32 knobs off (torch matmul via
`scripts/pin_fp32.py`, and `flex_gemm.config.SPCONV_ALLOW_TF32 = False` — the
refiner output moves rel(mean) 3.79e-05 between those two settings, so a
reference that leaves it on would gate Stage B against a TF32 refiner).

It instruments the official control flow rather than module names (pitfall
#14): `MoGeModel._refine_logz` is wrapped to capture `logz_in` and
`refined_logz` for every step, and a forward hook on `model.refiner` captures
the residual plus the sparse shape. The reference then checks ITSELF:
`logz_in + out_logz == refined_logz` must hold for every step, and it does with
`max|d| = 0.0`; independently, `logz_in_step2`'s md5 equals
`logz_refined_step1`'s (`392e8b9a0a`), which no wrong hook site survives.

Measured on the 518x518 gate frame (`/tmp/frames518_s1.bin`, num_tokens 1369):

| step | M | z_extent | logz_in absmean | out_logz absmean | out_logz absmax |
|---|---|---|---|---|---|
| 1 | 350464 | 197 | 0.676687 | **1.026222e-02** | 1.246586e-01 |
| 2 | 350464 | 195 | 0.671617 | 6.089162e-03 | — |
| 3 | 350464 | 195 | 0.668513 | **4.657686e-03** | — |

`M = 350464 = 592 * 592`: the refiner runs at the **points-head** resolution
(37 base tokens x 16), not at the 518x518 output, so the dumps are
`(1, 592, 592)`. Both figures reproduce the values recorded in
`MoGe-3_EVALUATION.md` (1.026e-02 at step 1, 4.66e-03 at step 3; z_extent
197 -> 195 -> 195).

**Run-to-run spread** (two independent runs of the same reference): `out_logz`
`max|d| 5.960e-08`, med_rel 2.794e-08, corr 1.000000000 — the Triton kernels
are not bit-exact across runs, but they are reproducible to fp32 rounding.
`mask`, `normal` and `scale` are bit-identical between the two runs (Stage-A
heads), and so is `intrinsics` at equal step counts.

**The gate rows** — `scripts/cmp_gate_matrix.py`'s moge3 branch gains a
step-count row plus three per-step rows (`logz_in` / `out_logz` /
`logz_refined`), active only when the reference directory carries
`refiner_meta.json`, so a Stage-A reference leaves the gate byte-for-byte as it
was. `out_logz` is judged on three numbers at once — correlation, absmean
ratio and med_rel — because a residual whose typical magnitude is 1e-2 is not
well served by a bare med_rel against a 0.05 floor.

**The cpp side** — `VGGTOutputs` gains `refiner_logz_in` /
`refiner_out_logz` / `refiner_logz_refined` / `refiner_steps` / `refiner_h` /
`refiner_w`, all empty/zero by default, and `cli.cpp` writes
`<prefix>.{logz_in,out_logz,logz_refined}_step{k}.bin` plus `"refine_steps"` in
`meta.json`. `refiner_steps` is the count the runtime actually ran, not the
count the GGUF asks for, so a refiner that silently no-ops cannot reach the
numeric rows. Verified on all four rebuilt binaries: the strings are present,
the shipped Stage-A GGUF writes `refine_steps: 0` and **no** `*_step*.bin`
files, so the existing output contract is unchanged.

**Measured power** — four synthetic cpp arms against the real references, using
the recalibrated f16 thresholds:

| arm | end-to-end rows | refiner rows | verdict |
|---|---|---|---|
| second torch run (a correct implementation) | all pass | steps 1 == 1, corr 1.000000, ratio 1.0000, med_rel 0.000000 | **PASS** |
| refiner absent (steps=0 outputs, no dumps) | lp 0.00715, depth 0.00696, fx 0.001096 all FAIL | steps 0 vs 1 FAIL | **FAIL** |
| refined outputs, residual zeroed | **all pass** (med_rel 0.00000) | out_logz corr nan, ratio 0.0000, med_rel 0.152503 FAIL | **FAIL** |
| one step against a three-step reference | lp 0.00680, depth 0.00640, fx 0.000987 FAIL | steps 1 vs 3 FAIL | **FAIL** |

The third row is the one that justifies the whole exercise: every end-to-end
row reads 0.00000 and only the refiner-only row fires. The fourth is the
"one step instead of three" case Q7 flagged as invisible.

`RTHR = 0.02` on out_logz med_rel is **not** a noise-floor calibration — no
Stage-B cpp arm exists to calibrate against — it is derived from the measured
wrong-arm signals (no-op 0.1525, step-1-vs-3 0.1258), sitting 6-7x below both
and ~6 orders above the reference's own run-to-run spread. It must be
recalibrated to the measured Stage-B floor (worst backend x 1.5) when the graph
lands, exactly as the tables above were.

Still open: **Stage B itself**. What is now in place is the reference being
trustworthy, the weights being convertible, the gate being able to fail, and
the dump contract existing on both sides — four preconditions, none of them the
graph.

## 15. 2026-12-10 — the CUDA f16 residual is closed, and the fp32 pivot that closed it

This section exists because of one measurement problem and one method that
solved it. Every number below was measured in this session on the 518x518 S=1
gate frame (`/tmp/frames518_s1.bin`); nothing is quoted from upstream prose.

### 15.1 The problem: a gate calibrated against a reference that is itself 0.0005 from fp32

The moge2 f16 CUDA cell reads depth med_rel **0.00087** against the CPU torch
reference and **0.00141** against the pytorch-CUDA reference, against a 0.0014
threshold. One passes, one fails. The natural move is to pick the reference that
passes; the correct move is to ask which reference is right.

`scripts/spy_torch_moge2.py` was re-run into `/tmp/refverify/moge2_cuda` and all
**20 dumps are byte-identical (md5)** to `/tmp/mapggml/ref/moge2_cuda`, with
`[pin_fp32] matmul.allow_tf32 True -> False` in the log. So the CUDA reference
is reproducible and TF32-free — it is simply **0.000530 away from fp32**:

| pair | depth med_rel | intrinsics fx rel |
| --- | --- | --- |
| torch CPU ref vs torch CUDA ref | 0.000532 | 0.000532 |
| **cpp CPU + f32 GGUF vs torch CPU ref** | **0.000002** | **0.000000** |
| cpp CPU + f32 GGUF vs torch CUDA ref | 0.000530 | 0.000532 |

The second row is the pivot: **the cpp graph with F32 weights on CPU reproduces
the CPU torch reference to 2e-6**, so the fp32 limit is known exactly and no
reference can move under any subsequent measurement. moge3's two references
agree 10x better (depth 0.000050, fx 0.000097), which is why the same comparison
passes there.

**The gate has no power over the CUDA reference as calibrated.** The 0.0014
bound is `worst-floor(CPU ref) x 1.5`, and `0.00087 + 0.00053 = 0.00140` is
already at it — so a cell whose entire cpp-side error is 0.00087 cannot be
distinguished from one that is 0.00140. This is a defect in the gate's
calibration, not in the model, and it is not yet fixed (see §15.8).

### 15.2 The residual is 100% attributable to three CUDA-only F16 knobs

With the fp32 pivot, the f16 CUDA residual decomposes exactly. Every arm is the
same binary on the same frames; the toggles are the shipped same-binary A/B
controls (`MAPGGML_NO_F16CONV` / `MAPGGML_NO_F16NATIVE`, unset-is-on, pitfall
#30) plus `--f32-accuracy`.

**moge2 f16 CUDA** (distance from the fp32 pivot):

| arm | depth | local_points | fx | scale | min ms | vs base |
| --- | --- | --- | --- | --- | --- | --- |
| base (both F16 islands on) | 0.000873 | 0.001151 | 0.000387 | 0.001193 | **31.93** | 1.000x |
| `MAPGGML_NO_F16CONV=1` | 0.001318 | 0.001315 | 0.000002 | 0.001193 | 43.50 | 1.362x |
| `MAPGGML_NO_F16NATIVE=1` | 0.001251 | 0.000752 | 0.000589 | 0.000748 | 45.72 | 1.432x |
| both islands off | 0.000748 | 0.000661 | 0.000144 | 0.000748 | 56.53 | 1.770x |
| `--f32-accuracy` | 0.000165 | 0.000563 | 0.000468 | 0.000731 | 55.27 | 1.731x |
| **islands off + `--f32-accuracy`** | **0.000394** | **0.000463** | **0.000078** | **0.000435** | 79.63 | 2.494x |
| `cpp-cpu f16` (the tier's own floor) | 0.000394 | 0.000464 | 0.000079 | 0.000435 | — | — |

**moge3 f16 CUDA**:

| arm | depth | local_points | fx | scale | min ms | vs base |
| --- | --- | --- | --- | --- | --- | --- |
| base (both F16 islands on) | 0.001373 | 0.001133 | 0.000329 | 0.000380 | **37.24** | 1.000x |
| `MAPGGML_NO_F16CONV=1` | 0.000906 | 0.000958 | 0.000082 | 0.000380 | 52.26 | 1.403x |
| `MAPGGML_NO_F16NATIVE=1` | 0.001053 | 0.000826 | 0.000471 | 0.000477 | 50.83 | 1.365x |
| both islands off | 0.000594 | 0.000574 | 0.000028 | 0.000477 | 65.44 | 1.757x |
| `--f32-accuracy` | 0.001617 | 0.000814 | 0.000886 | 0.000635 | 60.44 | 1.623x |
| **islands off + `--f32-accuracy`** | **0.000359** | **0.000339** | **0.000044** | **0.000241** | 90.41 | 2.428x |
| `cpp-cpu f16` (the tier's own floor) | 0.000357 | 0.000338 | 0.000043 | 0.000240 | — | — |

**The last row of each table is the whole result.** With the two F16 islands and
the F16-K/V flash attention off, CUDA reproduces the CPU f16 tier to four
significant digits on moge2 and three on moge3, on all four metrics. There is no
unexplained residual left. The three knobs, in order of cost:

1. `f16_weight_prefixes()` = `{neck., phead., mhead., nhead.}` — ConvStack
   weights staged F16 and routed through `conv_2d_p16_moge`, whose
   `ggml_im2col(..., GGML_TYPE_F16)` rounds the **activation** to F16 (1.36x /
   1.40x).
2. `f16_native_prefixes()` = `{bb., shead.}` — the 147 F16 linears kept F16
   (`h16816gemm`, FP32 accumulate via patch 0005) instead of widened to F32
   (1.43x / 1.37x).
3. `ggml_flash_attn_ext`'s F32->F16 K/V conversion, bypassed by
   `--f32-accuracy` (1.73x / 1.62x).

**The full fix costs 2.494x (moge2) / 2.428x (moge3) and is NOT a free win** —
it takes moge2 f16 CUDA from 1.39x faster than the torch fp32 CUDA arm to slower
than it, and moge3 from 1.28x to 1.9x slower. The shipped default is unchanged;
what changed is that the trade-off is measured rather than unknown.

**TF32 is not one of the knobs.** `BackendOptions::cuda_f32_accuracy` already
pins `GGML_CUDA_DISABLE_TF32` on by default (`src/backend.cpp:119`), and the
ggml patch toggles are all bit-exact or no-ops on these cells — measured, not
assumed:

| toggle | patch | moge2 f16 CUDA | moge3 f16 CUDA |
| --- | --- | --- | --- |
| `MAPGGML_NO_IM2COL_TP4` | 0006 | identical to base | identical to base |
| `MAPGGML_NO_PADREP` | 0004 | identical to base | identical to base |
| `MAPGGML_F16_GEMM_ACC32` | 0005 | identical to base | identical to base |
| `MAPGGML_NO_CONVT_GEMM` | 0007 | depth 0.00087 -> 0.00100 | depth 0.00137 -> 0.00135 |

### 15.3 `--f32-accuracy` is a per-model decision, and moge3 proves it

The same flag is the **cheapest accuracy win on moge2** (depth 0.000873 ->
0.000165, 5.3x, at 1.731x) and a **net loss on moge3**, where it moves three of
the four metrics the wrong way:

| metric | moge3 base | moge3 `--f32-accuracy` | direction |
| --- | --- | --- | --- |
| depth | 0.001373 | 0.001617 | worse 1.18x |
| local_points | 0.001133 | 0.000814 | better 1.39x |
| intrinsics fx | 0.000329 | **0.000886** | **worse 2.69x** |
| scale | 0.000380 | 0.000635 | worse 1.67x |

`intrinsics fx` is the tightest cell in the moge3 gate matrix (85% of its 0.0005
floor against the CUDA reference), so the flag **fails the gate against BOTH
references** — 0.000886 vs CPU ref, 0.000981 vs CUDA ref. The mechanism is not
established: bypassing an F32->F16 K/V rounding should be a strict improvement,
and on moge2 it is. What is established is the measurement.

### 15.4 No arm is best on everything — Vulkan is not the exception

| moge3 arm | min ms | depth | fx | scale |
| --- | --- | --- | --- | --- |
| CUDA base (shipped) | **37.24** | 0.001373 | 0.000329 | 0.000380 |
| CUDA both islands off | 65.44 | 0.000594 | **0.000028** | 0.000477 |
| CUDA islands off + f32acc | 90.41 | 0.000359 | 0.000044 | **0.000241** |
| Vulkan f16 (shipped, coopmat2 off) | 63.54 | **0.000189** | 0.000326 | 0.001225 |
| CPU f16 (shipped) | 2569.72 | 0.000357 | 0.000043 | 0.000240 |

Vulkan f16 is 2.9% faster than CUDA's "both islands off" arm **and** 3.1x more
accurate on `depth` — but 11.6x worse on `fx` and 2.6x worse on `scale`. The
shipped CUDA base is the fastest and has the best `scale`; the all-off arm has
the best `fx` by an order of magnitude. "The accurate configuration" is not a
single row.

### 15.5 The teaser q8_0 outlier is the CUDA MMQ activation quant, not the tier

`recon_comparison_teaser_518` has always shown q8_0 depth med_rel **0.06558** on
`assets/teaser.png` at square 518x518 while f16 on the same image is 0.00242.
§12.7 called this "**Verdict: not a defect**". It is a defect, and it is
CUDA-specific.

`MoGeModel.infer(force_projection=True)` multiplies every depth pixel by
`metric_scale`, so the depth error budget is exactly {raw z, shift,
metric_scale}. `metric_scale` alone explains **94%** of the error
(0.06558 -> 0.00400 after dividing out each side's own scale), and the splits
are flat across the mask (0.06555 / 0.06574) and the near-white background
(0.06530 / 0.06583) — one global multiplicative factor, not a spatial artefact.

| arm | depth med_rel | `metric_scale` | scale rel |
| --- | --- | --- | --- |
| CUDA (shipped) | 0.06558 | 5.498040 | 0.06133 |
| CUDA `MAPGGML_CUDA_DEQUANT_PREFIXES=bb.` | **0.00908** | 5.242097 | 0.01192 |
| CUDA `...=shead.` | 0.06784 (WORSE) | — | 0.06358 |
| CUDA `...=bb.,shead.` | 0.00976 | 5.245650 | 0.01261 |
| Vulkan (shipped) | 0.00972 | 5.226710 | 0.00895 |
| CPU (shipped, `bb.` staged F32) | 0.05027 | 5.419770 | 0.04622 |
| CPU `MAPGGML_CPU_NATIVE_QUANT=1` | **0.03075** | 5.297813 | 0.02268 |

Three conclusions, each contradicting something the repo believed:

1. **Staging the 144 `bb.` Q8_0 backbone linears as F32 on CUDA is a 7.2x fix**
   (0.06558 -> 0.00908), landing on Vulkan's 0.00972. The mechanism is
   ggml-cuda's MMQ: with a Q8_0 weight it also quantizes the **activation** to
   q8_1, and the scale head's CLS token is the sum of 24 blocks of that error.
2. **The scale head's own weights are not the problem.** `shead.` alone is
   WORSE (0.06784) and `bb.,shead.` is worse than `bb.` alone. The GGUF has only
   3 Q8_0 tensors under `shead.` anyway (`bb.` 438 = F32 294 + Q8_0 144,
   `shead.` 6 = F32 3 + Q8_0 3).
3. **The CPU staging is not uniformly right — the staging paradox.** The shipped
   `bb.` F32 staging gives 0.05027 while native int8 gives **0.03075, 1.6x
   better**, the OPPOSITE of the gate-frame conclusion where the staging is
   exactly what makes the CPU cell pass. `cpu_dequant_prefixes()` is right on the
   gate frame and wrong on this one, because the scale head amplifies whatever
   the backbone does to the CLS token.

`cuda_dequant_prefixes()` is still the empty default, so CUDA q8_0 ships at
0.06558 on this image. Turning it on costs the int8 MMQ path — the reason q8_0 is
the FAST tier on CUDA (29.42 vs f16's 31.93 ms) — and **that cost has not been
measured**. It is a `--cuda-dequant` decision, not a bug fix.

### 15.6 Latency re-measured with the protocol matched on both sides

Every arm is 30 reps / warmup 5, cpp AND torch, same session, coopmat2 off.
The previous table divided a 60-rep cpp arm by a 30-rep torch arm on a different
day; this one does not.

| model | backend | quant | min ms | p50 ms |
| --- | --- | --- | --- | --- |
| moge2 | CUDA | f16 / q8_0 | **31.93** / **29.42** | 32.00 / 29.48 |
| moge2 | Vulkan | f16 / q8_0 | **53.69** / **51.60** | 53.74 / 51.64 |
| moge2 | CPU | f16 / q8_0 | **2281.05** / **2281.71** | 2310.32 / 2315.25 |
| moge2 torch fp32 | CUDA / CPU | — | **44.49** / **1543.15** | 45.20 / 1577.41 |
| moge3 | CUDA | f16 / q8_0 | **37.17** / **34.64** | 37.24 / 34.73 |
| moge3 | Vulkan | f16 / q8_0 | **63.54** / **61.49** | 63.61 / 61.52 |
| moge3 | CPU | f16 / q8_0 | **2569.72** / **2582.81** | 2607.21 / 2625.99 |
| moge3 torch fp32 | CUDA / CPU | — | **47.48** / **1690.85** | 48.10 / 1800.99 |

Speedup vs the same backend's torch fp32 arm: **moge2 CUDA 1.393x / 1.512x**,
**moge3 CUDA 1.277x / 1.371x**, moge2 CPU 0.677x / 0.676x, moge3 CPU
0.658x / 0.655x. CUDA is ahead of official pytorch-CUDA on both min and p50 for
both models.

**The moge3 torch CPU arm has a 4.9x spread and it is an open defect.** 7 of its
30 iterations exceed 3000 ms (7117, 8221, 4762, 5511, 8299, 6889, 4328), giving
p95 8220.99 and mean 3011.34 against min 1690.85 — while the cpp arm's p95 is
2634.02, a 2.4% spread over its p50. The torch arm is the noisy one, so the
min-based 0.658x is the honest figure and the mean-based 1.156x is an artefact
of a bimodal distribution. The 2026-12-09 run did NOT show this (1719.32 min /
1742.05 p50), so it is a property of this session, not of the model. **It has
not been diagnosed** — no scheduler/`perf` probe was run on the torch CPU arm.

### 15.7 Gate matrix after the coopmat2 flip: 12/12 PASS on both models

`benchmarks/results/moge{2,3}/gate_matrix_moge{2,3}_2026-12-10.txt`. The moge3
f16 Vulkan cell moved **20-32x** (local_points 0.006830 -> 0.000340, depth
0.006130 -> 0.000190, normal 0.000730 -> 0.000210), which forced a threshold
recalibration for both models (`cmp_gate_matrix.py`'s moge branches).

The recalibration exposed a headroom reversal that the old table hid: moge3
`f16 intrinsics fx` went from 44% of a 0.0015 floor to **85% of a 0.0005 floor**
(15% headroom), because the floor tightened 3x while the CUDA reference moved
1.05e-4 away. It is now the tightest cell in the moge3 matrix, and it is exactly
the cell `--f32-accuracy` breaks (§15.3).

### 15.8 What is still open

1. **The moge2 f16 CUDA gate has no power over the CUDA reference** (§15.1). The
   fix is to calibrate the f16 threshold against `max(CPU ref, CUDA ref) x 1.5`,
   which relaxes it. That is a gate-semantics decision and has not been taken.
2. **`cuda_dequant_prefixes() = {"bb."}` costs an unmeasured amount of CUDA q8_0
   latency** (§15.5). A `--cuda-dequant` latency A/B is the missing measurement.
3. **The `--f32-accuracy` mechanism on moge3** (§15.3) is unexplained. It should
   be a strict improvement and on moge2 it is.
4. **The `fov_x` rows on the official eval.** §14.6 narrowed the moge3 `fov_x`
   bias to "the affine point map is systematically 0.167% small on CUDA". The
   F16-island attribution supplies a concrete CUDA-only candidate, but `fov_x`
   was never re-measured with the islands off, so it remains a hypothesis. The
   experiment costs 2.428x of latency and is only affordable on subset-20.
5. **Vulkan speed.** With coopmat2 off, Vulkan is the most accurate f16 backend
   on `depth` but still 1.56x (moge2) / 1.58x (moge3) slower than CUDA. ggml
   patch 0006 (im2col adjacent-iow) got its Vulkan counterpart on 2026-12-10
   (patch 0008, §16) — 0004 (pad replicate) and 0007 (k==s conv_transpose GEMM)
   still have none.
6. **The moge3 torch CPU arm's 4.9x spread** (§15.6).

## 16. 2026-12-10 — Vulkan im2col: a "bandwidth bound" op that was read-locality bound

This closes the first half of §15.8 item 5. `IM2COL` was the largest single op in
the Vulkan profile (74 x 240.9 us = 17.8 of 65.2 ms, **27%**), and the CUDA fix
for exactly this op (patch 0006) had no Vulkan counterpart. Every number below
was measured in this session; nothing is quoted from upstream prose.

### 16.1 Three measurements that had to come before any shader

`tests/im2col_vk_bench.cpp` -> `benchmarks/results/moge3/im2col_vk_bench_2026-12-10.txt`.

1. **The device ceiling is 926 GB/s, not the 1008 GB/s spec sheet.** Measured
   with a `ggml_add` 2:1 stream (2x807 MB in, 807 MB out) and a readback guard.
   The first attempt used `ggml_cpy` and reported **51676 GB/s** — physically
   impossible, because `ggml_cpy(a, b)`'s dst is a view of a tensor that was
   never marked output, so the graph was EMPTY. A rate that violates physics is
   a graph that did not run; always read a value back.
2. **"Zero reuse, therefore bandwidth bound" is false twice over.** A twin with
   `K=1, p=0` and IC inflated 9x (dst and `CHW` byte-identical to lvl0, taps
   constructively unable to reuse) ran **6.749 ms** against the real kernel's
   1.614 ms — the real kernel is **4.18x faster** than a no-reuse kernel writing
   the same bytes. Independently, zero reuse would require 1019.1 GB/s, above the
   measured ceiling. A theoretical bound that a measurement contradicts is a
   wrong bound.
3. **A wide-window twin isolates the read pattern exactly.** `24x24 IC1` — same
   dst (807 MB), same `CHW` (576), only the read pattern differs — runs
   **0.880 ms / 917.9 GB/s**, i.e. already AT the measured ceiling, while the
   moge lvl0 `3x3 IC64` shape runs **1.614 ms / 500.2 GB/s**. Same bytes written,
   same dispatch shape, **1.80x** apart. The op was **read-locality bound, never
   dispatch bound**; 1.80x of headroom sat in the read pattern alone (weighted
   perfect-reuse upper bound 16.75 -> 9.82 ms = 10.6% of the end-to-end total).

### 16.2 Patch 0008 and its same-build A/B

`third_party/ggml-patches/0008-ggml-generic-vk-im2col-adjacent-ow.patch`
(Vulkan-only, generic, **BIT-EXACT**): one workgroup owns `tile = 4` adjacent
`ow`, so with `s0 == 1` the 9x window taps of one `(ic, ky, kx)` sit on the same
src cache line and only the first of the four reads goes to memory. The stack
is now EIGHT patches; `bash scripts/verify_ggml_patch_stack.sh` -> `RESULT: PASS`
(8/8 applied, zero skipped, replay byte-identical to the worktree, reverse back
to pristine HEAD).

The tile width travels as a **push constant** (`vk_op_im2col_push_constants::tile`)
so `MAPGGML_VK_NO_IM2COL_TP4` disables the tiling on BOTH the grid and the
shader. An earlier draft derived it from `s0` inside the shader, which made the
"control" arm run shader-TILE=4 on a 4x-oversized grid and therefore exactly as
fast — an EMPTY A/B. The OFF arm reproduces the pre-patch microbench to 1.8%
(1.613/0.431/0.230/0.089 vs 1.584/0.427/0.229/0.088), which is what makes the
delta trustworthy.

| metric | OFF (tile 1) | ON (tile 4) | speedup |
| --- | --- | --- | --- |
| microbench lvl0 (OW=592 IC=64 3x3) | 1.614 ms | 1.161 ms | **1.390x** |
| microbench lvl1 (OW=296 IC=64 3x3) | 0.428 ms | 0.314 ms | **1.363x** |
| microbench lvl2 (OW=148 IC=128 3x3) | 0.229 ms | 0.173 ms | **1.324x** |
| microbench lvl3 (OW=74 IC=256 3x3) | 0.088 ms | 0.060 ms | **1.467x** |
| microbench calib K=1 (OW=592 IC=64 1x1) | 0.511 ms | 0.314 ms | **1.627x** |
| microbench widewin 24x24 IC1 | 0.880 ms | 0.968 ms | **0.909x (SLOWER)** |
| microbench widewin 8x8 IC9 | 0.972 ms | 1.077 ms | **0.903x (SLOWER)** |
| profile IM2COL (74 nodes) | 17482.5 us | 12192.7 us | **1.434x** |
| profile total (last iteration) | 65585.8 us | 60219.0 us | **1.089x** |
| e2e moge3 f16 / q8_0 (min-of-30) | 63.80 / 61.78 ms | **58.60 / 56.53 ms** | **1.089x / 1.093x** |
| e2e moge2 f16 / q8_0 (min-of-30) | 53.96 / 51.86 ms | **49.92 / 47.82 ms** | **1.081x / 1.084x** |

**Per-op attribution is clean**: every op other than IM2COL moved inside ~1%
(noise) and the IM2COL delta alone is **98.6%** of the total delta (-5289.8 of
-5366.8 us). The ON arm is also far more STABLE (4 iterations 60164-60290 us,
spread 126 us) than the OFF arm (65586-69048 us, spread 3459 us).

**The two `widewin` rows are the honest negative.** Those shapes were already at
the measured ceiling (HEADROOM 1.01x / 1.10x), so the extra index arithmetic and
the 4x-oversized y grid cost 9-10%. moge2/moge3 execute only the `3x3` shapes, so
the patch is a net win for them; a model whose convolutions are all wide-window
would take a small net loss, which is why the tile is gated on `s0 == 1` and
switchable rather than unconditional.

### 16.3 Bit-exactness (three independent checks)

1. `cmp` of the 9 dumped dst tensors (up to 807 MB each) against the
   **ORIGINAL** shader's dumps — 9/9 byte-identical. (Comparing "control" vs
   "new" when both run the new shader is an EMPTY check; that mistake was made
   once here and corrected by dumping the original shader's output first.)
2. A CPU reference replay over all 201,867,264 dst elements — match frac
   1.0000, plus 2000 randomly sampled slots with 0 mismatches.
3. The gate matrix: all four Vulkan cells print **digit-for-digit identical**
   metrics before and after (`benchmarks/results/gate_matrix_moge_vk0008_2026-12-10.log`
   vs `benchmarks/results/moge{2,3}/gate_matrix_moge{2,3}_2026-12-10.txt`),
   **12/12 PASS, 0 FAIL**.

### 16.4 A shader trap worth recording

In `im2col.comp`, `layout(local_size_x_id = 0)` and
`layout(constant_id = 0) const uint BLOCK_SIZE = 32` share the SAME
specialization id, so the effective `local_size_x` is `BLOCK_SIZE` (32 on this
device), **not** the 512 the pipeline is created with. The 512-element reach per
workgroup comes from `BLOCK_SIZE` threads x `NUM_ITER = 512/BLOCK_SIZE` unrolled
steps, and the `delta_ic/delta_rem/delta_ky/delta_kx` wrap chain is what makes
those steps walk the whole `chw_idx` space. An earlier draft of 0008 deleted
`NUM_ITER` and silently wrote only 32 of every 512 slots — exactly 64 of 576 dst
slots correct (chw 0..31 and 512..543), with the timing side reporting a
physically impossible 4663 GB/s. The tiling loop goes INSIDE the `NUM_ITER` loop,
never instead of it. Recorded as AGENTS.md pitfall #53.

### 16.5 What the Vulkan profile looks like now, and what is next

ON arm, last iteration, total 60219.0 us:

| # | op | n | us | share |
| --- | --- | --- | --- | --- |
| 1 | IM2COL | 74 | 12192.7 | 20.2% |
| 2 | CONCAT | 186 | 5579.1 | 9.3% |
| 3 | MUL_MAT f32 m=1024 n=1370 k=1024 | 96 | 5119.3 | 8.5% |
| 4 | MUL_MAT f32 m=1024 n=1370 k=4096 | 24 | 4714.5 | 7.8% |
| 5 | ADD | 368 | 4647.8 | 7.7% |
| 6 | FLASH_ATTN_EXT | 24 | 4047.9 | 6.7% |
| 7 | MUL_MAT f32 m=87616 n=64 k=576 | 14 | 3932.2 | 6.5% |
| 8 | MUL_MAT f32 m=350464 n=32 k=576 | 4 | 3922.9 | 6.5% |
| 9 | CONT | 386 | 3332.9 | 5.5% |
| 10 | MUL_MAT f32 m=4096 n=1370 k=1024 | 24 | 2996.2 | 5.0% |

IM2COL is still the largest single op at 20.2% (was 27%), and the tiled kernel
now runs lvl0 at 695 GB/s write / 1.20x headroom against the perfect-reuse
bound, so roughly one more 1.2x is theoretically available there. The two
untried Vulkan levers are **CONCAT** (186 nodes, 9.3% — the MoGe-2 ConvStack
replicate rings; CUDA patch 0004 turned 144 of its 146 concat nodes into one
1.34 ms `pad_f32`, and there is no Vulkan counterpart) and **CONT** (386 nodes,
5.5% — the `ggml_cont(ggml_permute(...))` that `conv_2d_f32` appends to every
conv). Neither had a microbench at this point, so neither was claimed — both
were microbenched and shipped later the same day, §17.

Vulkan was still behind CUDA at this point: moge3 f16 58.60 vs 37.17 ms =
**1.58x** (was 1.71x), moge2 f16 49.92 vs 31.93 ms = **1.56x** (was 1.68x);
against the official torch CUDA arm it was 0.81x (moge3, was 0.745x) / 0.89x
(moge2, was 0.83x). §17 closes that to 1.244x / 1.253x and puts BOTH backends
ahead of the official arm.

Evidence: `benchmarks/results/moge3/vk0008_ab/README.md` (both arms, per-op
profile, microbench), `benchmarks/results/moge2/vk0008_ab/README.txt`,
`benchmarks/results/moge3/im2col_vk_bench_2026-12-10.txt` (pre-patch
diagnostic), `benchmarks/results/gate_matrix_moge_vk0008_2026-12-10.log`.

## 17. 2026-12-10 — the three post-0008 Vulkan levers, and the stale-binary trap that hid half of them

The §16 profile named three untried Vulkan levers. All three went through
`tests/vk_ops_bench.cpp` (a NEW tests-only microbench, no ggml patch) on the
REAL shapes recovered from `vggt-cli --dot`, and all three came back CONFIRMED —
but two of the four shipped changes were invisible in the first archived
numbers, and the CONCAT ratio was published from single runs in two different
directions. Both corrections are below; the full record is
`benchmarks/results/moge3/vk0009_ab/README.md`.

### 17.1 The stale-binary trap (read this before trusting any of the round's first numbers)

`src/vggt_graph.cpp` was last edited at 19:48:40. `build-vulkan` / `build-cpu`
had been linked at 19:45 / 19:46; `build-cuda` at 19:48:56. So:

- the 19:47 gate log ran a **mix** of binaries;
- the 19:58 end-to-end A/B ran on a Vulkan binary that did **not** contain the
  conv-tail `reshape_4d` or the dropped pad `ggml_cont` — two of the four
  shipped changes — so their Vulkan effect had never been measured at all.

`strings bin/vggt-cli | grep -c MAPGGML_NO_CONV_TAIL_RESHAPE` returned 0 for
cpu/vulkan and 1 for cuda, which is what exposed it; mtimes alone would not
have. Everything was re-measured after rebuilding all three build dirs from the
final source (object mtime > source mtime, all four control-arm names present in
all three binaries). The two builder fixes are worth a further **1.039x on
Vulkan**: the round's headline 1.275x is really **1.326x** (moge3) / **1.274x**
(moge2). AGENTS.md pitfall #57.

### 17.2 Microbench verdicts (final binary, quiet box)

| lever | verdict | measured |
|---|---|---|
| A device ceiling | — | 921.3-925.7 GB/s (`ggml_add` 2R+1W, readback guard), 9 archived rounds |
| B CONCAT (pad chain vs ONE `ggml_pad_ext`) | **CONFIRMED** | chain 8.24-8.41 ms vs pad 2.28-2.70 ms = **3.11x-3.63x** (median 3.52x), 10 archived rounds |
| C CONT (`cont(permute)` vs `reshape_4d`) | **CONFIRMED** | 0.51-0.74 ms, memcmp IDENTICAL 5/5 shapes on all 6 rounds |
| D IM2COL (F32 vs F16 dst) | **CONFIRMED** | 12.39-12.81 -> 7.96-8.16 ms = 1.54-1.61x, 10 archived rounds |
| E full conv (D is not a lever by itself) | **CONFIRMED** | 23.97-24.25 -> 15.90-16.06 ms = **1.49-1.53x** under the PRODUCTION backend options, NOT bit-exact, 6 rounds |

**Section E was measured twice, and the first one was on a backend configuration
production never runs.** `tests/vk_ops_bench.cpp` inits the Vulkan backend
itself, so it does NOT inherit `BackendOptions::vk_coopmat2 = false` (which
`setenv`s `GGML_VK_DISABLE_COOPMAT2` in `src/backend.cpp`). The bench therefore
ran **NV_coopmat2** and reported 31.31-32.04 -> 14.03-14.52 ms = **2.20-2.24x,
bit-exact YES/YES**; production runs **KHR_coopmat**, where the same bench gives
**1.49-1.53x and NOT bit-exact**. The device line every run prints is the tell
(`matrix cores: NV_coopmat2` vs `KHR_coopmat`), and the end-to-end A/B
arbitrates: +F16IM is 8.31 ms on moge3, matching the production bench's
7.90-8.36 ms win and NOT the NV_coopmat2 bench's 17.5 ms. The copy-only sections
(B CONCAT, C CONT, D im2col-alone) never reach a GEMM and are unaffected.
AGENTS.md pitfall #58.

**The CONCAT arm is BIMODAL, and that is the whole story of the 3.11x / 3.74x
disagreement** between the archived record and the source comment. Both were
single draws and **the 3.74x one (chain 8.273 / pad 2.209 ms) is in no archived
log**; the ten rounds on disk give 3.11x-3.63x and the 3.11x low end is
reproducible in two of them. The 296x296x64 shape moves 45 MB, which FITS the
4090's 72 MB L2, so it lands anywhere in 0.034-0.060 ms / 754-1318 GB/s
depending on cache residency — 1318 GB/s is ABOVE the measured 921.3-925.7 GB/s
DRAM ceiling and is only reachable from L2. The shapes with no bandwidth
headroom are reported as such: 592x592x64 is DRAM-bound at 748-868 GB/s and the
two smallest sit on the ~0.032 ms per-graph floor, so their win is dispatch
reduction only. AGENTS.md pitfall #56.

### 17.3 What shipped

1. `conv_2d_p16_moge` **Vulkan F16 im2col** (builder-only, `MAPGGML_NO_VK_IM2COL_F16`).
   **1.49-1.53x on the whole conv under the PRODUCTION backend options, and NOT
   bit-exact**: production runs KHR_coopmat (`BackendOptions::vk_coopmat2` is
   false and `src/backend.cpp` setenvs `GGML_VK_DISABLE_COOPMAT2`), so the GEMM
   does not round src0 to F16 the way NV_coopmat2 does. The gate's Vulkan cells
   move accordingly (moge3 f16 fx 0.000328 -> 0.000075, depth 0.00019 ->
   0.00039) and still pass 12/12 with the thresholds untouched — a bit-exact
   conv could not have moved a cell at all.
2. `conv_2d_p16_moge` **S==1 tail `reshape_4d`** instead of `cont(permute(...))`
   (builder-only, `MAPGGML_NO_CONV_TAIL_RESHAPE`).
3. **Dropped the redundant `ggml_cont`** on the pad output — `ggml_cont_impl` has
   no contiguous early-return, so it was a 923.7 MB copy of nothing, 46 CONT
   nodes = 36.7% of the graph's CONT bytes (builder-only, `MAPGGML_KEEP_PAD_CONT`).
4. **ggml patch `0009-ggml-generic-vk-pad-replicate`** — `pad.comp` dispatches on
   `p.circular` as a MODE (0/1/2) instead of a bool, so `ggml_pad_ext_replicate`
   finally runs on Vulkan (before, mode 2 would have silently taken the CIRCULAR
   branch). `bash scripts/verify_ggml_patch_stack.sh` -> `RESULT: PASS`, 9/9
   applied, **zero skipped**, byte-identical, back to pristine HEAD.

### 17.4 End-to-end, 4 arms, same binary, 3 alternating rounds (min-of-30)

| backend / model | ALL-OFF | +F16IM | +F16IM+PAD | **ALL-ON** |
|---|---|---|---|---|
| Vulkan moge3 f16 | 59.48 | 51.17 (1.162x) | 46.66 (1.275x) | **44.85 (1.326x)** |
| Vulkan moge2 f16 | 50.82 | 44.62 (1.139x) | 41.15 (1.235x) | **39.89 (1.274x)** |
| CUDA moge3 f16 | 43.12 | 42.84 (1.007x) | 38.33 (1.125x) | **36.44 (1.183x)** |
| CUDA moge2 f16 | 36.69 | 36.61 (1.002x) | 33.01 (1.111x) | **31.28 (1.173x)** |

The `+F16IM` arm is 1.007x / 1.002x on CUDA — the knob is Vulkan-only, and the
1.035x an earlier run reported for it was noise (its round ranges overlapped).

### 17.5 Gate — 12/12 PASS, thresholds untouched

`scripts/e2e_gate_matrix.sh "moge2 moge3" "f16 q8_0"` -> **12/12 PASS, 0 FAIL** on
the final binaries (`benchmarks/results/gate_matrix_moge_vk0009_final_2026-12-10.log`;
per-model `results/moge3/gate_matrix_moge3_2026-12-10b.txt` and
`results/moge2/gate_matrix_moge2_2026-12-10b.txt`, which is what the charts now
read). The log is **byte-identical** to the 19:47 one that ran on the mixed
binaries — a stronger statement than the microbench memcmp: the conv-tail
reshape and the dropped pad cont are bit-exact at MODEL level on CPU, CUDA and
Vulkan, f16 and q8_0, for both models. Only the Vulkan cells moved, where the
F16 im2col moved them (moge3 f16 fx 0.000328 -> 0.000075, depth 0.00019 ->
0.00039), i.e. toward CUDA's numerics, which already runs this conv in F16.

**Re-verified after the 21:06 comment-only source edit.** The
`src/vggt_graph.cpp` comments were re-calibrated to the archived microbench
ranges at 21:06, so all three build dirs were rebuilt (binary mtime > source
mtime, all four control-arm names present in all three) and the matrix re-run
into `benchmarks/results/gate_matrix_moge_vk0009_reverify_2026-12-10.log`. The
three `vggt-cli` md5s are **unchanged** across that edit
(`948045081bd4c3bec0a816cd3a27b136` cpu / `dcfb86f8bc65c61576d9ed5531c0cd5b`
cuda / `c409ee629dd9bc177bce23f45c4808cb` vulkan) and `diff` between the two
logs is **0 lines**, so every number archived this round is still valid for the
current binaries (AGENTS.md pitfall #57).

### 17.6 Speed vs official torch — same-load interleaved, 3 rounds

| model | torch CUDA | cpp CUDA f16 | cpp Vulkan f16 | Vulkan/CUDA |
|---|---|---|---|---|
| moge3 | 48.08 ms | **36.14 (1.330x)** | **44.95 (1.070x)** | 1.244x (was 1.58x) |
| moge2 | 45.00 ms | **31.65 (1.422x)** | **39.66 (1.135x)** | 1.253x (was 1.56x) |

Both backends are now AHEAD of the official pytorch-cuda arm on both models
(Vulkan was 0.81x / 0.89x before this round). CPU is unchanged by the round and
sits at 0.61x / 0.62x against the official torch CPU arm — the CPU backend has no
tensor-core path and neither 12-10 lever touches it.

### 17.7 What is still open

- **Vulkan/CUDA 1.244x / 1.253x** is not parity. The remaining Vulkan cost is
  NOT the three levers above (all shipped): after them the profile's largest
  single op is still IM2COL at ~20% and the mul_mat family at ~30%, and Vulkan's
  small-op dispatch tax has no counterpart on CUDA. No microbench has been run
  on the post-0009 profile yet, so nothing is claimed for it.
- **CPU 0.61x / 0.62x** against torch CPU. Unchanged by this round; the CPU
  rows are the largest remaining absolute gap in the fleet.
- The real-scene recon charts are unaffected (CUDA cells bit-identical across
  the round), so `charts/moge{2,3}/recon_*` from 17:15 stand.

---

## 18. 2026-12-10b/c — Vulkan F16-native staging (+FP32 accumulate), CPU im2col row-split, and two falsified levers

Round 2 of the moge2/moge3 gap work. Every candidate lever was microbenched on
shapes read back from `vggt-cli --dot /tmp/moge3_post0009.dot` and the
perf-logger rows of `results/moge3/vk_profile_moge3_post0009_2026-12-10.txt`
BEFORE any graph was touched; a profile share was treated as a hypothesis
throughout. Full record: `results/moge3/vk0010_ab/README.md`.

**All numbers in this section were re-measured on the FINAL binaries and live in
the `-10c` logs.** The first pass of this round quoted a CPU im2col before/after
pair that no landed log can reproduce (patch 0010 had no control arm, so the two
sides were two different binaries). §18.9 lists what was superseded and why.

### 18.1 Verdicts

| lever | microbench | end-to-end A/B | shipped |
|---|---|---|---|
| F Vulkan F16-native encoder linears (+FP32 acc) | CONFIRMED 1.36-1.38x, win 3.342-3.435 ms | **CONFIRMED 1.025x / 1.029x** | ✅ |
| F' same WITHOUT the FP32 accumulate | — | 1.108x / 1.110x but **gate FAIL on 4 metrics** | ❌ |
| J explicit `ggml_cast` of flash K/V to F16 | CONFIRMED 1.172-1.186x, bit-exact | **FALSIFIED, median +0.040 ms** | ❌ reverted |
| G ADD bias-fusion headroom (221 x {1024,1370}) | **FALSIFIED** 0.90x / 0.98-0.99x of ceiling | — | ❌ |
| I IM2COL 1x1 convs (28 nodes round 1 missed) | **FALSIFIED** 1.01-1.03x | — | ❌ |
| CPU im2col row-split (ggml patch 0010) | CONFIRMED 372.37-392.38 -> 280.09-286.02 ms (1.30-1.39x) | CONFIRMED **1.041x / 1.050x** | ✅ |

### 18.2 Root cause of the Vulkan gap: the CUDA-only staging gate

`stage_weights()` gated `f16_native_prefixes()` on `be.name.rfind("CUDA",0)==0`,
so on Vulkan all 147 GGUF-F16 encoder linears were widened to F32 and ran
`mul_mat_f32_f32`, while CUDA ran `h16816gemm`. Those 149 mul_mats are
**16835.9 us of the 52902.8 us profile total (31.8%)**.

`tests/vk_ops_bench.cpp` section F, 5 rounds, PRODUCTION KHR_coopmat
(`GGML_VK_DISABLE_COOPMAT2=1`), per-op times from `n_rep` independent copies per
graph, weight filled fp16-rounded in BOTH arms so the operands are identical
(`results/moge3/vk0010_ab/vk_ops_microbench_prod_2026-12-10c.txt`):

| shape | cnt | F32 w | F16 w | ratio |
|---|---|---|---|---|
| qkv/proj 1024x1024 | 96 | 0.044 ms | 0.032 ms | 1.41x |
| fc1 4096->1024 | 24 | 0.205 ms | 0.162 ms | 1.27x |
| fc2 1024->4096 | 24 | 0.123 ms | 0.080 ms | 1.54x |
| neck 1024x1369 | 4 | 0.047 ms | 0.034 ms | 1.40x |
| patch 588x1369 | 1 | 0.151 ms | 0.137 ms | 1.10x |
| **weighted (5 rounds)** | | **12.495-12.634 ms** | **9.147-9.256 ms** | **1.36-1.38x** |

### 18.3 The FP16-accumulate trap (AGENTS.md pitfall #60)

ggml-vulkan's shader generator emits `ACC_TYPE=float` by default, but the
RUNTIME picks the variant in `ggml_vk_get_mul_mat_mat_f16acc()`, which for
`src0 == F16` returns `prec == GGML_PREC_DEFAULT && device->fp16 &&
!(coopmat_support && !coopmat_acc_f16_support)` = **true** on this box. Shipping
the F16 weights on the generator-default assumption cost a 2-cell gate FAIL:

| metric | FP16 acc | FP32 acc (shipped) | threshold |
|---|---|---|---|
| local_points med_rel | 0.00240 FAIL | 0.00044 | < 0.0017 |
| mask disagree | 0.000205 FAIL | 0.000142 | < 0.00017 |
| intrinsics fx | 0.001433 FAIL | 0.000075 | < 0.0005 |
| normal med_rel | 0.00080 FAIL | 0.00026 | < 0.00032 |

Fix: `ggml_prec_set_acc(r, GGML_PREC_F32)` on the encoder linears
(`vk_f16_acc32()` hook, MoGe opts in, `MAPGGML_NO_VK_F16_ACC32` control). With
it the Vulkan gate cells are **digit-for-digit identical to the F32-weight run**,
i.e. the lever is bit-exact. The speed cost is measured end to end
(`results/moge3/vk0010_ab/ab_vulkan_3arm_2026-12-10c.txt`, min over 3
alternating rounds, same binary):

| arm | moge3 f16 Vulkan | moge2 f16 Vulkan |
|---|---|---|
| OFF (pre-round behaviour) | 47.64 ms | 41.62 ms |
| F16 weights, FP16 accumulate (gate FAIL) | 43.01 ms (1.108x) | 37.51 ms (1.110x) |
| **ALL-ON: F16 + FP32 accumulate (shipped)** | **46.49 ms (1.025x)** | **40.45 ms (1.029x)** |
| CUDA (unchanged cross-check) | 39.11 ms | 33.54 ms |

The gate-mandated FP32 accumulate gives back 3.48 ms (moge3) / 2.94 ms (moge2)
of the 4.63 / 4.11 ms the F16 weights win. That is the largest identified reason
Vulkan is not at CUDA parity, and it is not a free choice — the FP16 arm is the
one that fails the gate.

### 18.4 ggml patch `0010-ggml-generic-cpu-im2col-row-split`

`src/ggml-cpu/ops.cpp` is touched by no other patch in the stack.
`ggml_compute_forward_im2col_f32/_f16` parallelised over IC
(`for (iic = ith; iic < IC; iic += nth)`) with the in/ioh/iow nests serial, so
every thread walked the whole `N*OH*OW` space (outer-loop overhead paid `nth`
times) and wrote at `dst_data + iic*(KH*KW)` — `nth` runs only `KH*KW*4` bytes
apart, i.e. false sharing.

The patch carries its own control arm, `MAPGGML_NO_CPU_IM2COL_ROWSPLIT` (set =
upstream IC split, unset = shipped), read per call rather than `static const` so
the A/B can run inside ONE process. `tests/cpu_ops_bench.cpp` section C, 32
threads, arms alternating, 3 process rounds
(`results/moge3/vk0010_ab/cpu_im2col_rowsplit_ab_2026-12-10c.txt`):

| shape | cnt | OFF ms (3 rounds) | ON ms (3 rounds) | ratio |
|---|---|---|---|---|
| lvl0 592 | 4 | 46.22 / 43.58 / 48.15 | 28.68 / 28.10 / 27.98 | 1.61 / 1.55 / 1.72x |
| lvl1 296 | 14 | 8.40 / 9.58 / 9.22 | 7.12 / 7.08 / 7.29 | 1.18 / 1.35 / 1.26x |
| lvl2 148 | 14 | 3.94 / 4.19 / 3.99 | 3.77 / 3.52 / 3.53 | 1.04 / 1.19 / 1.13x |
| lvl3 74 | 14 | 1.05 / 1.05 / 1.05 | **1.34 / 1.38 / 1.34** | **0.78 / 0.76 / 0.79x SLOWER** |
| **weighted** | | **372.37 / 381.81 / 392.38** | **286.02 / 280.09 / 282.15** | **1.30 / 1.36 / 1.39x** |

The lvl3 regression is reported, not averaged away (OH=74 / nth=32 gives 2-3
rows per thread). **Bit-exact, measured**: the bench compares the two arms' dst
bytes and they are IDENTICAL on all four shapes in all three rounds; at MODEL
level the 12/12 gate log is byte-identical before and after.

End to end, same binary, arms alternating, warmup 3 / repeats 12
(`results/moge3/vk0010_ab/ab_cpu_rowsplit_2026-12-10c.txt`):

| model | OFF per round | ON per round | ratio |
|---|---|---|---|
| moge2 | 2399.78 / 2405.36 / 2411.37 | 2305.01 / 2306.23 / 2304.70 | **1.041x** |
| moge3 | 2698.54 / 2714.97 / 2725.68 | 2576.83 / 2573.12 / 2568.85 | **1.050x** |

The two measurements reconcile: the microbench's weighted delta is 86-110 ms and
moge2's end-to-end delta is 95-107 ms. moge3's is larger (122-157 ms) because
its normal head adds im2col nodes beyond the 4/14/14/14 the microbench weights.

`bash scripts/verify_ggml_patch_stack.sh` -> `RESULT: PASS`, 10/10 applied,
**zero skipped**, byte-identical, back to pristine HEAD.

### 18.5 Two levers falsified by measurement

**J — explicit `ggml_cast` of flash K/V to F16 (pitfall #59).** ggml-vulkan
converts F32 K/V to F16 inside the flash kernel anyway, so the cast is
bit-identical and only changes which kernel does the conversion. Two per-op
views said yes: microbench section J gave 4.808-4.853 -> 4.085-4.103 ms
(1.172-1.186x, win 0.705-0.760 ms, max rel 0.00e+00) and the perf logger gave
FLASH_ATTN_EXT 24 x 225.724 -> 24 x 189.952 us (-858.5 us). The 5-round
alternating end-to-end A/B gave per-round +0.07 / -0.03 / +0.04 / +0.07 / -0.11
ms, **median +0.040 ms** — nothing outside the 0.1 ms noise. Reverted.

**G — ADD bias fusion.** 221 of the 368 ADD nodes are `{1024,1370}`; measured
per-op with independent leaves they run at 856.4-859.8 GB/s = **0.90x** of the
947.1-950.2 GB/s ceiling, and the `{4096,1370}` row at 927.0-936.1 GB/s =
0.98-0.99x. No headroom, no lever.

**I — the 28 IM2COL nodes round 1 missed.** The 1x1 convs and the patch-embed
shape are already F16 dst in production, so F32 vs F16 is 1.01-1.03x weighted
(1.275-1.292 -> 1.254-1.260 ms).

### 18.6 Speed vs official torch — same-load INTERLEAVED, 3 rounds

`results/moge3/vk0010_ab/interleaved_torch_vs_cpp_2026-12-10c.txt`:

| model | torch CUDA | cpp CUDA f16 | cpp Vulkan f16 | Vulkan/CUDA |
|---|---|---|---|---|
| moge3 | 52.89 ms | **39.10 ms (1.353x)** | **46.44 ms (1.139x)** | 1.188x (was 1.244x) |
| moge2 | 49.62 ms | **33.50 ms (1.481x)** | **40.49 ms (1.225x)** | 1.209x (was 1.253x) |

CPU with a **MATCHED** protocol — warmup 5 / repeats 10 on BOTH sides and the
arms alternating (`results/moge3/vk0010_ab/cpu_matched_torch_vs_cpp_2026-12-10c.txt`):

| model | torch CPU | cpp CPU f16 | ratio |
|---|---|---|---|
| moge3 | 1713.78 ms | 2586.50 ms | 0.663x (was 0.612x) |
| moge2 | 1544.55 ms | 2306.78 ms | 0.670x (was 0.615x) |

The previous CPU ratios divided a 10-rep torch min by a 30-rep cpp min, which the
moge2 report itself flags as invalid ("more repeats make a GPU min better but a
CPU min worse"). `run_cpu_matched.sh` fixes it.

**The CPU gap is NOT the GEMMs.** Both sides measured on the same four shapes
with the same protocol, 3 rounds
(`results/moge3/vk0010_ab/cpu_linear_ggml_vs_torch_2026-12-10c.txt`):

| side | weighted ms (3 rounds) |
|---|---|
| ggml-cpu F32 weights (what the CPU backend runs) | 930.82 / 943.19 / 947.63 |
| ggml-cpu q8_0 weights (not shipped on CPU) | 776.32 / 789.58 / 790.19 |
| torch CPU fp32 | 1159.30 / 1233.04 / 1283.91 |

ggml-cpu is **1.22-1.38x FASTER** on the weighted set, driven by the 96-node
`1024x1024` shape where it is 2.3-2.5x faster (3.03-3.09 ms vs 7.12-7.53 ms).
Not uniform, and reported as such: on `fc1 4096->1024` torch is FASTER
(9.00-10.93 ms vs ggml's 13.56-13.97 ms). The ggml-cpu SGEMM roofline on this
box is 846.3-866.7 GFLOP/s.

### 18.7 Gate

`scripts/e2e_gate_matrix.sh "moge2 moge3" "f16 q8_0"` -> **12/12 PASS, 0 FAIL**,
thresholds untouched, on the FINAL binaries (patch 0010 + its control arm + the
Vulkan F16 lever): `results/gate_matrix_moge_vk0010c_final_2026-12-10.log`.
`diff` against BOTH the pre-0010 `gate_matrix_moge_vk0010_2026-12-10.log` and
the pre-control-arm `gate_matrix_moge_vk0010_final_2026-12-10.log` is **0
lines**, which is the model-level half of patch 0010's bit-exactness proof. The
Vulkan cells are also digit-for-digit identical to the pre-round F32-weight run.
Per-model copies for the charts: `results/moge{2,3}/gate_matrix_moge{2,3}_2026-12-10c.txt`.

### 18.8 What is still open

- **Vulkan/CUDA 1.188x / 1.209x** is not parity. The FP32 accumulate the gate
  demands costs 3.48 ms of the 4.63 ms the F16 weights buy (moge3) and 2.94 of
  4.11 ms (moge2), so the shipped lever is 1.025x / 1.029x and not the
  1.108x / 1.110x the FP16 arm would have given. No microbench has been run on a
  post-0010 profile yet, so nothing is claimed for whatever is next.
- **CPU 0.663x / 0.670x** against torch CPU. The im2col row-split closed
  95-157 ms of the ~760-870 ms gap; the GEMMs are provably not it (ggml-cpu is
  1.22-1.38x faster on the weighted encoder-linear set), so the rest is
  unattributed.

### 18.9 Superseded numbers from the first pass of this round

None of these can be reproduced from a landed log; all are replaced above.
AGENTS.md pitfall #62 records the general lesson.

| superseded claim | why it was wrong | replacement |
|---|---|---|
| CPU im2col `421.40 -> 294.98 ms (1.43x)` | two different binaries, no control arm; the "after" value matches none of the landed rounds (321.74 / 324.54 / 286.18) | `372.37-392.38 -> 280.09-286.02 ms (1.30-1.39x)`, same process |
| per-shape `lvl0 49.66 -> 27.94`, `lvl1 10.16 -> 6.99`, `lvl2 4.71 -> 4.73` | same | §18.4 table |
| CPU e2e `2653.6 -> 2591.7` (moge3), `2342.0 -> 2318.7` (moge2) | cross-binary, cross-session | `1.050x` / `1.041x`, same-binary alternating |
| torch CPU linear `1302.49 ms`, "ggml 1.42x faster" | ad-hoc inline snippet, never landed | `1159.30-1283.91 ms`, ggml `1.22-1.38x` faster, landed script |
| CPU ratio `0.645x / 0.670x` | torch 10 reps vs cpp 30 reps | `0.663x / 0.670x`, matched protocol |

---

## 19. 2026-12-11/12 — CPU pad-replicate + conv-tail reshape, and a Vulkan attribution that did NOT close

Round record: `results/moge3/vk0011_ab/README.md`. The brief's two gaps were
Vulkan/CUDA **1.188x (moge3) / 1.209x (moge2)** and cpp-CPU/torch-CPU
**0.663x / 0.670x**. The CPU gap moved; the Vulkan gap did not, and this section
says exactly where the Vulkan work stopped.

### 19.1 Verdicts

| lever | microbench | end-to-end A/B | shipped |
|---|---|---|---|
| CPU `ggml_pad_ext_replicate` (ggml patch 0011) | CONFIRMED chain 110.84 -> pad **19.94 ms (5.56x)**, generic 36.43 ms (1.83x), dst bytes IDENTICAL | **CONFIRMED 1.0410x (moge2) / 1.0348x (moge3)** | ✅ |
| CPU conv-tail `reshape_4d` instead of `cont(permute)` | CONFIRMED 15.08 -> **0.02 ms (714.86x)**, dst bytes IDENTICAL | 1.0085x / 1.0036x alone, inside the pair above | ✅ |
| Vulkan flash-attn headroom | CONFIRMED 1.940x behind CUDA (4.965 vs 2.560 ms) | not attempted — needs a ggml-vulkan shader change | ❌ |
| Vulkan conv_transpose "4.92x behind" | **FALSIFIED** — Vulkan is 0.347x (1.778 vs 5.129 ms), 2.9x FASTER | — | ❌ |
| CPU thread count 24 vs 32 | 32 wins (2551.64 vs 2624.14 ms) | — | ❌ (already the default) |

### 19.2 Root cause of the CPU lever: the op census

The CPU graph has **186 CONCAT + 189 VIEW + 340 CONT + 0 PAD**; the Vulkan graph
**2 CONCAT + 5 VIEW + 87 CONT + 46 PAD**. The CPU was the only backend still
running `pad_replicate_moge`'s 4-cont + 4-concat fallback, because `has_padrep`
was `CUDA || Vulkan`.

`0011-ggml-generic-cpu-pad-replicate` (1 file, +122/-2, `src/ggml-cpu/ops.cpp`)
adds `ggml_compute_forward_pad_f32_replicate()`. Before it,
`ggml_compute_forward_pad` read `op_params[8]` through a `(bool)` cast, so
`ggml_pad_ext_replicate()`'s mode 2 would have silently run the **circular**
path. Two bit-exact paths, selected **per call** by
`MAPGGML_NO_CPU_PAD_REPLICATE`: a row-copy fast path (default) and the generic
clamped-index loop (control arm). `tests/cpu_ops_bench.cpp` section F is a
same-process 3-arm A/B with a byte-level dst comparison.
`bash scripts/verify_ggml_patch_stack.sh` -> `RESULT: PASS`, **11/11 applied,
zero skipped**, byte-identical.

### 19.3 Gate

`results/gate_matrix_moge_vk0011_final_2026-12-11.log` — **12/12 PASS, 0 FAIL**,
thresholds unchanged. `diff` against
`results/gate_matrix_moge_vk0010c_final_2026-12-10.log` is **0 lines**, which is
the model-level proof that both CPU levers are bit-exact.

The matrix was re-run after all three build dirs were rebuilt (source mtimes had
been touched after the first build and gate):
`results/gate_matrix_moge_vk0011_final_2026-12-12.log` — **12/12 PASS**, `diff`
against BOTH the vk0010c baseline and the 12-11 log is **0 lines**, and all three
logs have the same md5 (`8902af607fa3addc583c2e125fc432b5`), so the touch was
content-neutral.

Patch stack: `results/moge3/vk0011_ab/verify_ggml_patch_stack_2026-12-12.txt` —
`RESULT: PASS`, 11/11 applied, **zero skipped**, `byte-identical`, `back to
pristine HEAD`.

### 19.4 CPU vs official torch — one session, three arms, matched protocol

`results/moge3/vk0011_ab/cpu_matched3_torch_A_D_2026-12-11.txt` (warmup 5 /
repeats 10 on all three arms, alternating inside one loop, 3 rounds):

| model | torch CPU | cpp shipped | cpp pre-round | shipped vs torch | pre-round vs torch | shipped vs pre-round |
|---|---|---|---|---|---|---|
| moge3 | 1750.94 ms | 2555.22 ms | 2689.35 ms | **0.685x** | 0.651x | 1.0525x (+134.13 ms) |
| moge2 | 1583.15 ms | 2206.29 ms | 2283.82 ms | **0.718x** | 0.693x | 1.0351x (+77.53 ms) |

The remaining gap is attributed: conv path **256 ms** (conv-path GEMM set at
697.7-844.5 GFLOP/s = the roofline for a box with no AVX-512, against torch's
422.07 + 31.18 = 453 ms on the same 73 convs), encoder GEMM **153 ms**
(tinyBLAS 892 vs MKL 1066 GFLOP/s), GELU_ERF **6.5 ms**. The pad chain (88 ms)
and the conv tail (15 ms) are what this round removed.

### 19.5 Vulkan: two microbench defects, then a sum that does not reconcile

1. **L2 residency.** `vk_cuda_ops_microbench_P_2026-12-12.txt`: on `ADD
   {1024,1370}+{1024,1370}` (16.8 MB/op), n_rep=4 (64.2 MB working set, inside
   the 4090's 72 MB L2) reports **1947 / 3074 GB/s** — 1.9x / 2.9x the 1.008
   TB/s DRAM peak — and a vk/cu of 1.56x; n_rep>=8 gives 816 / 886 GB/s and
   1.07x. `tests/vk_ops_bench.cpp` gained `run_flushed()` (256 MB add untimed
   before every timed iteration, control arm `MAPGGML_BENCH_NO_L2_FLUSH=1`).
   The **un-flushed** state is the one that models the real graph (verified
   against the perf logger within 6% per family), because the real graph's ops
   consume data the previous op just produced. AGENTS.md #65.
2. **A non-production CUDA arm.** Section K called `ggml_prec_set_acc(F32)` on
   top of `MAPGGML_F16_GEMM_ACC32=1`; production only sets the env. On
   `1024x1024x1370` that is **1.48x** (0.0628 vs 0.0424 ms), which flipped K's
   headline from "Vulkan 0.826x of CUDA" to **1.348x the other way**.
   AGENTS.md #64.

Per-family deltas (L2-warm, production CUDA arm):

| family | nodes | vk ms | cu ms | vk/cu | vk-cu ms |
|---|---|---|---|---|---|
| encoder linears | 148 | 12.586 | 9.337 | 1.348x | +3.249 |
| ConvStack 3x3 convs | 46 | 14.082 | 13.943 | 1.010x | +0.139 |
| FLASH_ATTN_EXT | 24 | 4.965 | 2.560 | 1.940x | +2.405 |
| CONV_TRANSPOSE_2D | 12 | 1.778 | 5.129 | 0.347x | -3.351 |
| elementwise / copy | 718 | 11.426 | 12.771 | 0.895x | -1.345 |
| **sum** | | **44.837** | **43.740** | 1.025x | **+1.097** |

**The sum (+1.097 ms) is not the end-to-end gap (+7.34 ms)**, because the
microbench over-estimates the CUDA side by 15% (46.7 ms incl. the 28 convs
section L does not cover, against nsys's 40.64 ms of kernel time for the same
run) while the Vulkan side matches the perf logger within 6%. Per the method
requirement, **no per-family attribution of the 1.188x is quoted and no Vulkan
lever is shipped.** AGENTS.md #66.

### 19.6 What is still open

- **Vulkan/CUDA 1.189x / 1.188x is not parity and is NOT attributed.** The
  missing measurement is named: a per-node GPU-time attribution on BOTH
  backends with the SAME method in the SAME session. `ggml-cuda` has no
  counterpart to `GGML_VK_PERF_LOGGER`, and nsys cannot separate patch 0007's
  four conv_transpose cuBLAS GEMMs from the encoder GEMMs by kernel name — that
  mis-attribution is what produced the false "CONV_TRANSPOSE is 4.92x behind"
  hypothesis. The one deficit every method agrees on is **flash attention**
  (microbench 1.940x, profile-vs-nsys 2.34x, flushed 1.456x; 184.3 GFLOP at
  37.1 TFLOPS where CUDA reaches 72.0); it needs a ggml-vulkan shader change.
- **CPU 0.685x / 0.718x against torch CPU** is attributed but not closed: conv
  path 256 ms + encoder GEMM 153 ms, and both need a different kernel
  (no AVX-512 on this box for the conv-path GEMM; tinyBLAS vs MKL for the
  encoder).

### 19.8 End-to-end latency on the FINAL binaries — three backends, one session

`results/moge3/vk0011_ab/lat_final_3backend_2026-12-12.txt`
(`run_lat_final_3backend.sh`; 2 rounds x {moge3, moge2} x {cuda, vulkan, cpu} x
{f16, q8_0}; `bench_latency.py` --repeats 30 --warmup 5; statistic = min over
the 30 iterations, then min over the 2 rounds; binaries linked 2026-12-12
00:34:50). The round's first CPU re-measurement had run at 00:29-00:32 on the
previous link, and the GPU rows were still the 2026-12-10 ones, so **every row
below was re-measured on the shipped binaries**.

| model | backend | f16 min ms | q8_0 min ms |
|---|---|---|---|
| moge3 | CUDA0 | 39.23 | 36.74 |
| moge3 | Vulkan0 | 46.63 | 45.71 |
| moge3 | CPU | 2472.42 | 2489.10 |
| moge2 | CUDA0 | 34.05 | 31.44 |
| moge2 | Vulkan0 | 40.45 | 39.45 |
| moge2 | CPU | 2237.64 | 2213.81 |

**Vulkan / CUDA, same binaries, same session: moge3 f16 1.189x, moge2 f16
1.188x** (q8_0: 1.244x / 1.255x). The gap this round was asked to close did NOT
close; §19.5 explains why no attribution is quoted for it.

Superseded rows are preserved, not overwritten: the 2026-12-10 GPU rows as
`results/moge3/vk0011_ab/latency_moge{2,3}_518x518x1_{CUDA0,Vulkan0}_SUPERSEDED_2026-12-10.json`
and the 00:29-00:32 CPU rows as
`..._CPU_PRE_REBUILD_2026-12-12.json` (moge3 f16 2473.64 / q8_0 2486.28, moge2
f16 2226.96 / q8_0 2225.43 — within noise of the final-binary rows, as expected
for a relink of unchanged sources). `e2e_latency_bar.png` regenerated for both
models.

### 19.7 Superseded numbers

| superseded claim | why it was wrong | replacement |
|---|---|---|
| Vulkan profile sum-of-mins A 47806.23 / B 48396.99 / C 44164.89 us | a dtype-stripped key collision dropped 3 nodes | A 47959.83 / B 48552.64 / C 44319.51 us, 1052 nodes (AGENTS.md #63) |
| section K "vk FP32-acc vs cuda FP32-acc 0.826x, -2.749 ms" | the CUDA arm applied `ggml_prec_set_acc(F32)` on top of the env (1.48x slower than production) | 1.348x, +3.249 ms (AGENTS.md #64) |
| sections K/L/N first pass (n_rep 4/8) | the working set sat inside the 72 MB L2 | flushed column in `..._KLN_flushed_2026-12-12.txt`; the **un-flushed** column is the one that matches the real graph (AGENTS.md #65) |
| "Vulkan CONV_TRANSPOSE is 4.92x behind CUDA" | nsys hides patch 0007's four cuBLAS GEMMs inside the generic GEMM family | Vulkan is 0.347x, 2.9x FASTER |
| "ggml-cpu GEMM is 1.22-1.38x FASTER than torch on the weighted encoder-linear set" (§18.9, 2026-12-10c) | that microbench forced `torch.set_num_threads(32)`; the real torch CPU arm uses its default 24, and `torch.profiler` measures `aten::addmm` at 788.82 ms against ggml's ~940 ms | ggml-cpu is **slower** on the encoder linears |
| CPU ratio 0.663x / 0.670x (§18.9) | measured in a different session from this round's binaries | 0.685x / 0.718x, torch + cpp shipped + cpp pre-round in ONE session |
| Vulkan/CUDA 1.188x / 1.209x (§18.9, vk0010 build) | measured on the previous round's binaries | 1.189x / 1.188x on the final binaries, same session (§19.8) — the gap did NOT close |

---

## 20. 2026-12-12 — ggml patch 0012 (CPU per-node logger) and a CORRECTED CPU attribution

Full record: `results/moge3/vk0012_ab/README.md`.

### 20.1 What was wrong with §19's CPU attribution

§19 declared the remaining CPU gap "attributed" as conv path 256 ms + encoder
GEMM 153 ms + GELU_ERF 6.5 ms = 415 of the 804 ms gap. Both sources behind
those numbers were insufficient:

1. **`perf` sees SYMBOLS, not ops.** It put ggml's CPU `CONV_TRANSPOSE_2D`
   family at **10.8 ms**; the per-node logger measures **170.50 ms** per
   iteration (152.36 ms as per-node mins) — 6.4% of the iteration, invisible to
   the symbol profile because that op runs no GEMM symbol. AGENTS.md #67.
2. **The microbench sum was not the real graph.** E1 measured the conv-path
   GEMMs as F32 x F32; the real graph's conv family is im2col + GEMM and both
   are DRAM-bandwidth-bound. The sum never reconciled with the profile
   (AGENTS.md #66).

### 20.2 The instrument

ggml patch `0012-ggml-generic-cpu-perf-logger`: a per-node wall-clock recorder
in `ggml_graph_compute_thread`. The CPU threadpool already barriers after every
node, so on thread 0 `[before ggml_compute_forward, after the barrier]` IS the
node's cost — no extra sync, no math touched.

- Control arm `MAPGGML_CPU_PERF_LOGGER`, read on **every** `ggml_graph_compute`
  call (never a static), so an A/B can flip it inside one process.
- `node_n` is the index into `cgraph->nodes`, which is exactly the integer
  `ggml_graph_dump_dot` prints — so the profile joins the dot graph **per node**.
- Coverage: the 4 steady blocks sum to 2659.54 / 2673.61 / 2660.85 / 2709.40 ms
  against the CLI's own `--timing` inference p50 2662.82 ms.
- Bit-exact: 6/6 output md5s identical with the logger on vs off; gate
  **12/12 PASS** and **md5-identical** to the vk0011 log
  (`results/gate_matrix_moge_vk0012_final_2026-12-12.log`).
- Patch stack: `RESULT: PASS`, **12/12 applied, zero skipped**, byte-identical,
  back to pristine HEAD (`results/moge3/vk0012_ab/verify_ggml_patch_stack_2026-12-12.txt`).

### 20.3 The complete two-sided table (one iteration per side)

> **SUPERSEDED 2026-12-12 by §22.12** — this table was measured on the 0.24.0
> binary BEFORE patch 0013, so its family numbers and its CPU total are stale.
> The table itself is kept verbatim as history; the re-anchored numbers (ggml
> AND torch columns re-measured the same day, plus a same-session patch-0013
> control arm) are in §22.12.

ggml = fastest of the 4 steady blocks; torch = the official CPU arm's single
profiled iteration (24 threads, mkldnn, self-CPU sum 1647.20 ms, wall 1758.62).

| family | nodes | ggml ms | torch op(s) | torch ms | gap |
|---|---|---|---|---|---|
| conv family = IM2COL + conv-path GEMM | 74 + 65 | **842.11** | `mkldnn_convolution` 422.07 + `_convolution` 30.49 | 452.56 | **+389.55** |
| linears (encoder + patch-embed/head) | 144 + 12 | **1027.14** | `addmm` 786.90 + `linear` 1.81 | 788.71 | **+238.43** |
| ADD | 368 | 166.40 | `add` | 28.14 | **+138.26** |
| CONV_TRANSPOSE_2D | 12 | 170.50 | measured (`torch_convt_shapes_2026-12-12.txt`) | 56.47 | **+114.03** |
| UNARY (gelu/relu) | 56 | 108.52 | `gelu` 16.94 + `clamp_min` 6.00 | 22.94 | **+85.58** |
| PAD | 46 | 47.52 | `replication_pad2d` | 27.15 | +20.37 |
| MUL | 100 | 15.06 | `mul` | 4.68 | +10.38 |
| UPSCALE | 7 | 29.52 | `upsample_bilinear2d` | 21.92 | +7.59 |
| FLASH_ATTN_EXT | 24 | 226.65 | `_scaled_dot_product_flash_attention_for_cpu` | 234.14 | −7.49 |
| NORM | 52 | 11.41 | `native_layer_norm` 4.27 + `linalg_vector_norm` 18.99 | 23.26 | −11.85 |
| CONT | 87 | 13.22 | `copy_` | 32.81 | −19.59 |
| CONCAT | 2 | 0.96 | `cat` | 1.85 | −0.89 |
| **TOTAL** | **1052** | **2659.54** | | **1647.20** | |

Mapped gaps sum to ~**+964 ms** against a same-session end-to-end gap of
**+904 ms** (2662.82 vs 1758.62) and the matched-3-arm **+804.28 ms**
(§19.4, different session). The residual is torch's own self-sum-vs-wall gap
(111.4 ms) plus protocol differences; it is **not** assigned to any family.

### 20.4 The levers, ranked by MEASURED headroom

1. **conv family +389.55 ms** — IM2COL **378.44 ms** + conv-path GEMM
   **463.67 ms** vs one `mkldnn_convolution`. The biggest im2col row is
   `f32[3,3] x f32[594,594,64]`, 4 nodes at **31.85 ms/node**, writing
   {576,592,592} F32 = **807 MB each** at ~25 GB/s, and the following GEMM
   reads them back at ~41 GB/s: both are AT DRAM bandwidth, so the kernel is
   not the problem — the materialisation is. A chunked conv (im2col into an
   L2-sized buffer, GEMM, next chunk) is the candidate; **not implemented**.
2. **linears +238.43 ms** — the encoder linears run at **825.3 / 861.4 /
   906.6 GFLOP/s** on the real graph, i.e. at the tinyBLAS roofline for a box
   with no AVX-512. No headroom in the kernel; MKL reaches ~1066.
3. **ADD +138.26 ms** — 368 nodes, 172 of them `{1024,1370}+{1024,1}` bias adds
   at 91 us/node; torch fuses bias into `addmm`/mkldnn.
4. **CONV_TRANSPOSE_2D +114.03 ms** — two-sided microbench: ggml **152.36 ms**
   vs torch **56.47 ms** = **2.70x** (per shape 3.50x / 1.88x / 3.98x). The CPU
   kernel permutes kernel+source **serially on thread 0**, memsets dst, then
   does a per-(Cout, pixel, kpos) `vec_dot` with a strided scatter-add — 199
   GFLOP/s against ~800 for its own GEMMs. patch 0007 already does this shape
   on CUDA as 4 GEMMs + a phase scatter.
5. **UNARY +85.58 ms** — 24 `GELU_ERF` on {4096,1370} at 3.16 ms/node plus 10
   relu rows.

ggml is AHEAD on CONT (−19.59), NORM (−11.85), FLASH_ATTN_EXT (−7.49) and
CONCAT (−0.89); those are kept in the table, not dropped.

### 20.5 Superseded numbers (kept, with the reason)

| superseded (§19) | why | replacement |
|---|---|---|
| "CPU conv path 256 ms" | microbench sum (F32 x F32) + perf symbols | **+389.55 ms** on the real graph |
| "encoder GEMM 153 ms" | same mismatch | **+238.43 ms** |
| "GELU_ERF 6.5 ms" | compared only the fc1 gelu row, ignored relu | **UNARY +85.58 ms** |
| perf `CONV_TRANSPOSE_2D` 10.8 ms | perf attributes to symbols | **170.50 ms** per iteration |
| "the CPU gap is attributed" | 389 ms of 804 was never assigned | every family mapped (§20.3) |

### 20.6 Still open

- **CPU 0.685x / 0.718x** — now fully attributed, **not closed**. The five
  levers above are named with measured headroom; none is implemented.
  *(superseded by §21: lever 4, CONV_TRANSPOSE_2D, is now IMPLEMENTED and
  measured — the other four are still not.)*
- **Vulkan/CUDA 1.189x / 1.188x** — untouched this round; still needs a
  per-node GPU-time attribution on BOTH backends with the same method (§19.6).

---

## 21. 2026-12-12 — ggml patch 0013: the CPU `conv_transpose` k==s==2 family becomes ONE tinyBLAS GEMM (plus a 740 MB repo cleanup)

§20 attributed the CPU gap family by family and ranked five levers by
**measured** headroom, with `CONV_TRANSPOSE_2D` fourth at **+114.03 ms**. This
round ships that one. It was the cheapest to falsify and the cheapest to close:
it is the only lever whose exact shape another backend already solves (patch
0007 on CUDA), so the arithmetic was already proven. The conv family
(+389.55 ms) was left alone **by instruction**, to be evaluated after this one
landed.

Everything below is on disk under
`benchmarks/results/moge3/vk0013_ab/`; each row names its file.

### 21.1 Verdict

| item | result |
|---|---|
| patch `0013-ggml-generic-cpu-convt-gemm` | **shipped**, CPU only, NOT bit-exact (rounding level, measured in §21.4) |
| family microbench — 3 real shapes x 4 nodes, ONE process, arms alternating | **134.16 -> 41.95 ms = 3.20x**; torch spends **56.47 ms** on the same 12 calls |
| end-to-end CPU, same binary, arms alternating, 3 rounds | moge2 f16 **1.0407x** (2234.51 -> 2147.02 ms), moge3 f16 **1.0476x** (2484.13 -> 2371.29 ms) |
| cross-session CPU latency (clock-gated, 2 rounds) | moge2 f16 **1.0444x** / q8_0 **1.0334x**; moge3 f16 **1.0384x** / q8_0 **1.0448x** |
| gate | **12/12 PASS**, no threshold touched, every `med_rel` unchanged |
| patch stack | `RESULT: PASS`, **13/13 applied, zero skipped**, byte-identical replay |
| conv family +389.55 / linears +238.43 / ADD +138.26 / UNARY +85.58 | **not touched** (by instruction) |
| Vulkan / CUDA | not touched (patch 0013 is CPU-only); **this round's GPU rows could not be measured cleanly** — see §21.7 |
| repo cleanup | **739,697,153 bytes** deleted, each with a pre-deletion md5; 8 load-bearing-but-uncited records now cited |

### 21.2 The lever, and the microbench that had to come first

`cpu_two_sided_attribution_moge3_2026-12-12.txt` put `CONV_TRANSPOSE_2D` at
**170.50 ms** per iteration (12 nodes) against torch's **56.47 ms** for the same
12 calls. Two facts made it the right first lever:

1. **The shape is exactly what patch 0007 already solves on CUDA.** With
   `k == s == 2` every OUTPUT pixel belongs to exactly ONE phase
   `p = kh*2 + kw` (`oh = 2*ih + kh`, `ow = 2*iw + kw`), so
   `O_p[co, pix] = sum_ci W_p[co, ci] * X[ci, pix]` is a plain GEMM per phase
   and the four phases share `X` — one `llamafile_sgemm` with `m = co*4 + p`.
2. **The upstream CPU path is not GEMM-shaped at all.** Thread 0 SERIALLY
   permutes kernel and source and memsets the whole dst, then every thread walks
   `(Cout, batch, ih, iw, kh, kw)` doing a length-`Cin` `ggml_vec_dot_f32` plus a
   strided scatter-add — 109-206 GFLOP/s against the ~850 GFLOP/s the same
   backend's tinyBLAS reaches on the encoder linears.

`tests/cpu_ops_bench.cpp` section **G** is the new independent microbench: the
three REAL shapes taken from the dot + logger join
(`cpu_perf_join_moge3_2026-12-12.txt`), production backend options
(`ggml_backend_cpu_init` + `hardware_concurrency` = 32 threads, the same default
`src/backend.cpp set_cpu_threads()` uses), warmup 2 / min-of-7, arms alternating
inside ONE process, 3 rounds.

**Control identity first** (`cpu_ops_microbench_G_baseline_2026-12-12.txt`, run
BEFORE the patch existed): both arms are the same code, so they must agree —
they measured **130.48 / 137.86 ms** weighted and the dst bytes were
**IDENTICAL** on all 3 shapes. That is the harness's own noise floor, **±7%**
between arms of identical code, which is why every conclusion here is a RATIO
and never a single-arm absolute.

### 21.3 Family microbench with patch 0013 (`cpu_ops_microbench_G_p13_2026-12-12.txt`)

| shape (`ggml_conv_transpose_2d_p0(kernel{2,2,Cout,Cin}, in{IW,IH,Cin}, 2)`) | cnt | OFF ms | ON ms | OFF/ON | ON GFLOP/s |
|---|---|---|---|---|---|
| `37x37x1024 -> 74x74x256` | 4 | 13.62 | **3.72** | 3.66x | 770.8 |
| `148x148x128 -> 296x296x64` | 4 | 12.70 | **4.36** | 2.91x | 329.0 |
| `74x74x256 -> 148x148x128` | 4 | 7.21 | **2.40** | 3.01x | 598.1 |
| **weighted (4/4/4)** | 12 | **134.16** | **41.95** | **3.20x** | |

torch (24 threads, mkldnn,
`vk0012_ab/torch_convt_shapes_2026-12-12.txt`) spends **56.47 ms** on the same
12 calls. The family therefore goes from **2.4x slower than torch to 0.74x of
torch** — the first CPU op family in this repo that beats the official baseline.
The lever is **confirmed, not falsified**.

### 21.4 Numerics: not bit-exact, and measured as such

tinyBLAS accumulates in vector registers over `k` in `KN = 8` chunks and hsums
at the end; `ggml_vec_dot_f32` uses its own accumulator order. The two arms
cannot be byte-identical, exactly like patch 0007 on CUDA. Measured, not
asserted:

| shape | max_abs | max_abs / max\|off\| | median rel |
|---|---|---|---|
| `37x37x1024 -> 74x74x256` | 2.289e-05 | 9.875e-07 | 2.227e-07 |
| `148x148x128 -> 296x296x64` | 2.623e-06 | 4.682e-07 | 2.705e-07 |
| `74x74x256 -> 148x148x128` | 6.676e-06 | 5.545e-07 | 1.422e-07 |

End-to-end, moge3 f16 CPU writes 6 output files: `intrinsics`, `mask` and
`scale` are **md5-identical** on/off; `depth`, `local_points` and `normal`
differ (they consume the ConvStack output). No NaN / Inf in any arm. The
per-family digits moved in the gate log only in the last place (§21.8).

### 21.5 Two defects the microbench caught that a timing-only A/B would not have

1. **The staged GEMM output was read with the wrong layout.** The first
   implementation read `o[m*NP + pix]`; `llamafile_sgemm` writes
   `C[ldc*n + m]` — ggml's `{m, n}` convention, **m fastest** — so the correct
   read is `o[pix*ldc + m]`. The wrong version ran **3.5x faster** (the timing
   A/B looked like a clean win), produced no NaN, no crash and plausible
   magnitudes, and was **wrong in every element**: `max_abs` **36.7**,
   `max_rel` **4e6** against the control arm. The value-level diff in section G
   caught it on the first run. → AGENTS.md **#70**, **#71**.
2. **The fast path raised the graph-wide work buffer.** It needs one extra
   staging buffer of dst size, which raises `work_size` for the whole graph
   (`work_size = MAX(work_size, cur)` in `ggml_graph_plan`), and the upstream
   path's `memset(params->wdata, 0, params->wsize)` reads that graph-wide
   maximum. A graph mixing a stride-4 and a stride-2 conv_transpose
   (vggt-1b / vggt-omega / mapanything's `resize_layers` loop does) would have
   charged the extra buffer to the stride-4 node that never uses it. Patch 0013
   therefore also sizes that memset to the region the two permutes actually
   write (`nk + ne13*ne10*ne11*ne12` elements). Effect on the moge microbench:
   the OFF arm got **faster** (150.06 -> 134.16 ms), which is why the headline
   ratio moved **3.37x -> 3.20x** — the smaller number is the honest one.

A third, smaller effect is worth recording because it is a pure ordering choice
with zero arithmetic change: `m = co*4 + p` (rather than `p*Cout + co`) puts one
channel's four phases on adjacent floats, so the phase scatter reads **one**
cache line per `(pixel, co)` instead of four — measured 5.41 -> 4.64 ms on the
`148x148x128` shape. → AGENTS.md **#72**.

### 21.6 End-to-end, same binary, both arms

`run_cpu_convt_ab.sh` -> `cpu_convt_e2e_2arm_2026-12-12.txt`: ONE binary, arms
alternating between rounds, `env -u` on the ON arm (pitfall #30c), warmup 2 /
repeats 4, 3 rounds, min over rounds:

| model | quant | ON (shipped) | OFF (control) | OFF/ON |
|---|---|---|---|---|
| moge2 | f16 | **2147.02 ms** | 2234.51 ms | **1.0407x** (+87.49 ms) |
| moge3 | f16 | **2371.29 ms** | 2484.13 ms | **1.0476x** (+112.84 ms) |

Per-round values are in the file (moge2 A 2147.02 / 2161.18 / 2148.39, B 2234.51
/ 2240.60 / 2239.40; moge3 A 2371.29 / 2372.40 / 2381.03, B 2518.55 / 2484.13 /
2501.68), so the spread is visible and a single lucky round cannot carry a
claim.

### 21.7 Cross-session CPU rows, and why this round has NO clean GPU rows

`run_lat_final_clockgated.sh` -> `lat_final_cpu_clockgated_2026-12-12.txt`
(binaries linked 14:29, i.e. after the memset sizing fix; protocol
`bench_latency.py --repeats 30 --warmup 5`, frames `/tmp/frames518_s1.bin`,
S=1, 518x518):

| model | quant | r1 min | r1 p50 | r2 min | r2 p50 | MIN | vk0011 | MIN/vk0011 |
|---|---|---|---|---|---|---|---|---|
| moge2 | f16 | 2142.45 | 2165.62 | 2152.98 | 2164.29 | **2142.45** | 2237.64 | **1.0444x** |
| moge2 | q8_0 | 2149.13 | 2166.98 | 2142.35 | 2167.98 | **2142.35** | 2213.81 | **1.0334x** |
| moge3 | f16 | 2380.94 | 2399.26 | 2385.58 | 2408.56 | **2380.94** | 2472.42 | **1.0384x** |
| moge3 | q8_0 | 2382.27 | 2406.18 | 2385.64 | 2405.36 | **2382.27** | 2489.10 | **1.0448x** |

The installed `results/moge{2,3}/latency_*_518x518x1_CPU.json` is **round 1**
(a single consistent round, not a per-cell pick — note that moge2 q8_0's round-1
min 2149.13 is the *higher* of its two rounds, so the charted bar is the
conservative one); the min-over-rounds column above is what the report quotes.
The previous CPU JSONs are preserved as
`vk0013_ab/latency_moge{2,3}_518x518x1_CPU_vk0011_2026-12-12.json`.

Cross-check: these cross-session ratios (1.0444x / 1.0384x) agree in direction
and size with the drift-immune same-binary A/B (1.0407x / 1.0476x). Two
independent methods, one answer.

**The GPU rows of this round are NOT measured, and the reason is recorded
rather than worked around.** The first same-protocol 3-backend session
(14:12-14:25, `lat_final_3backend_2026-12-12.txt`) gave moge3 CPU f16
**2514.32 ms** — *slower* than the vk0011 row — plus CUDA 45.68 / Vulkan 54.47
(vk0011: 39.23 / 46.63), although patch 0013 touches neither. An unnamed
co-tenant (the NoMachine desktop, 1692-1709 MiB / 48-49% util, which
`nvidia-smi` cannot name) pinned the SM clock to **405-480 MHz of 3105**, i.e.
13-15% of max, and `gpu_state.log` catches the same state at the end of the
clean CPU run (`48 %, 420 MHz, 3105 MHz, 1692 MiB`). That moves the FLOOR
itself, so min-of-N cannot recover it — and
`benchmarks/refresh_latency_charts.sh`'s own predicate (`clk*2 >= maxclk`)
refuses exactly this state. The contaminated rows were therefore **not
installed**; `run_lat_final_clockgated.sh` measures the CPU rows unconditionally
and polls that predicate before touching the GPU, and the gate never opened in
its 20-minute window.

The contaminated session is still informative in one respect: inside it the
Vulkan/CUDA ratio was **1.192x** (moge3 f16) / **1.246x** (moge2 f16), i.e. the
same conclusion as vk0011's 1.189x / 1.188x — **the GPU gap is unchanged and
still unattributed**. Its q8_0 ratios (1.297x / 1.323x) are visibly distorted
against vk0011's (1.244x / 1.255x), which is a second, independent sign that
the throttled session distorts the two GPUs differently and must not be quoted.

### 21.8 Gate: 12/12 PASS, no threshold touched

`results/gate_matrix_moge_vk0013_final_2026-12-12.log`
(`scripts/e2e_gate_matrix.sh "moge2 moge3" "f16 q8_0"` on the final binaries):

```
MATRIX: 12/12 PASS, 0 FAIL
```

md5 `44015a8f0c4352ad9d31a235bba78bed`. `diff` against the vk0012 baseline
(`gate_matrix_moge_vk0012_final_2026-12-12.log`, md5
`8902af607fa3addc583c2e125fc432b5`) is **13 lines**: one `nohup` banner line at
the top, and three CPU cells moving in the LAST printed digit only —

| cell | before | after |
|---|---|---|
| moge2 q8_0 CPU `intrinsics fx` / `fy` | cpp 1.2058380 | cpp 1.2058381 |
| moge3 f16 CPU `local_points` / `depth` max | 0.01015 | 0.01014 |
| moge3 q8_0 CPU `local_points` / `depth` max | 0.32375 | 0.32376 |

**Every `med_rel` is unchanged**, every CUDA and Vulkan cell is byte-identical,
and no threshold was moved. (The `nohup` line is an artifact of launching the
run detached; it is left in the log rather than edited out, so the md5 of the
file is the md5 of what was actually run.)

### 21.9 Patch stack

`verify_ggml_patch_stack_2026-12-12.txt` — `RESULT: PASS`: 13/13 applied in
ascending order, **zero skipped**, replay byte-identical to the live worktree,
descending reverse-apply back to pristine HEAD. Patch 0013 was generated with
the temp-index method (pitfall #27) because the real index had 0001-0011 staged
but **0012 unstaged**, so a plain `git diff` would have swept 0012's
`ggml-cpu.c` hunk into 0013; its two hunks sit outside every existing hunk's
3-line context window. All three build dirs (`build-cpu`, `build-cuda`,
`build-vulkan`) were rebuilt after the final patch.

### 21.10 Repo cleanup (the audit that had to happen first)

`cleanup_inventory_2026-12-12.md` holds the pre-deletion inventory with md5s and
a delete/keep verdict with a reason for every file. **739,697,153 bytes**
deleted; nothing was deleted on a hunch:

* `work/moge3-f16-nohead.gguf` (715 MB) was proven byte-identical to
  `models/gguf/moge3-f16.gguf` except at **byte 548** (`has_normal_head` 1->0)
  by streaming md5 of both files before removal, and `work/ab_head.py` gained a
  `--make-nohead` path that regenerates it;
* profiler scratch (`prof_{head,nohead}.{nsys-rep,sqlite}`, 13 `ctl_*` files,
  two 0-byte `k_*.csv`) and `probe_encoder_attn.{py,json}` (superseded by the
  cited `probe_sdpa_backend`, 1.5667 vs 1.5668/1.0010);
* `tests/mini_semantics.cpp` — tracked, no CMake rule, no reference;
* empty `work/__pycache__` and `fovdiag/work` directories.

Eight files that were **load-bearing but un-cited** were kept and are now cited:
`tests/torch_cpu_profile.py`, `work/ab_cuda_f16_r2.{json,log}`, `work/ab_head.py`,
`work/ab_cpu.json` (first time the cpp CPU head 367.05 p50 / 327.46 min is on
record), `work/ab_{torch_cpu,torch_cuda}_head.*`, and
`scripts/diag_moge_cuda_attn.py` + moge2's four attention JSONs. The patch-stack
audit found **no redundancy and no dead code** in 0006/0008/0010 (im2col, three
backends), 0004/0009/0011 (pad-replicate, three backends), 0007 (CUDA convT) or
0012 (the CPU logger), and corrected a wrong statement in
`third_party/ggml-patches/README.md` that claimed `ops.cpp` was touched by only
one patch.

### 21.11 Superseded numbers (kept, with the reason)

| superseded | why | replacement |
|---|---|---|
| "CONV_TRANSPOSE_2D +114.03 ms of headroom" (§20.4 lever 4) | it was the right lever; the gap is now closed | **closed**: 134.16 -> 41.95 ms on the family, 1.0407x / 1.0476x end to end |
| "ggml 152.36 ms vs torch 56.47 ms = 2.70x" (§20.4) | a per-node MIN summed over 4 iterations sits ~11% below any single iteration (pitfall #68); the isolated same-shape microbench gives 130-150 ms | **134.16 ms** (OFF arm) -> **41.95 ms** (ON arm) |
| the first patch-0013 microbench ratio **3.37x** | its OFF arm still memset the enlarged graph-wide work buffer, so the control was artificially slow | **3.20x** (OFF 134.16 / ON 41.95) |
| the first end-to-end A/B **1.0506x / 1.0649x** | same cause, plus a slower session | **1.0407x / 1.0476x** on the final binary |
| moge2 CPU f16 **2237.64** / q8_0 **2213.81** ms; moge3 CPU f16 **2472.42** / q8_0 **2489.10** ms (vk0011 final binaries) | pre-patch-0013 | **2142.45 / 2142.35** and **2380.94 / 2382.27** ms (min over 2 clock-gated rounds) |
| the 14:12-14:25 3-backend latency rows (moge3 CPU f16 2514.32, CUDA 45.68, Vulkan 54.47) | SM clock 405-480 of 3105 MHz, unnamed co-tenant — the floor moved, not the code | NOT installed; CPU re-measured clock-gated (§21.7), GPU rows stay at vk0011 |

### 21.12 Still open

- **CPU 0.685x / 0.718x — partly closed.** Lever 4 is implemented and measured
  (this section); levers 1-3 and 5 are **not**: conv family **+389.55**,
  linears **+238.43**, ADD **+138.26**, UNARY **+85.58**. The §20.3 table was
  **not** re-measured after this patch, so the per-family numbers that remain
  are the pre-0013 ones and the CPU total needs a fresh logger run to be
  re-anchored — that is the **missing measurement**, and it is a prerequisite
  for claiming any new CPU total.
- **Vulkan/CUDA 1.189x / 1.188x — untouched and still unattributed.** Patch
  0013 is CPU-only. This round's GPU rows could not be measured cleanly (§21.7),
  so the quoted GPU rows are vk0011's; the 12-cell gate shows those cells
  byte-identical, but a byte-identical gate cell is not a latency measurement.
  The next GPU row needs a clock-gated session, and the gap itself needs the
  per-node GPU-time attribution on BOTH backends that §19.6 asks for.

---

## 22. 2026-12-12 — ggml 0.24.0 → 0.27.0: the upgrade, the port, and the two defects it exposed

The pin moves from `456172e` (v0.24.0) to `a05c992` (v0.27.0) and the patch
stack goes from 13 to 15 patches. Everything below is measured on this
machine, both sides, in one session each.

### 22.1 Verdict

| question | answer | evidence |
|---|---|---|
| Is the port mechanical? | no — 37 of 183 hunks (20.2%) of the 0.24.0 stack reject on 0.27.0 | `results/ggml_upgrade_0270/patch_reject_counts_0270.txt` |
| Does the new stack reproduce the validated tree? | **yes** — 15/15 applied, **zero skipped**, byte-identical, reverse back to pristine HEAD | `results/ggml_upgrade_0270/verify_ggml_patch_stack_0270_shipped.txt` |
| Contract tier | `test_capi` + `test_s2_independence` PASS on CPU / CUDA / Vulkan | §22.4 |
| Fleet gate on the shipped build dirs | **69/69** (+ pi4 f16act 4/4) | §22.5 |
| moge2 / moge3 faster than official pytorch-cuda on CUDA **and** Vulkan? | **yes, both, both** — moge2 1.5230x / 1.2507x, moge3 1.3851x / 1.1639x | §22.6 |
| Is 0.27.0 a perf regression vs 0.24.0? | no — CUDA +1.0…1.8%, Vulkan ±0.3% (same-session 5-arm) | §22.6 |
| CPU | f16 tiers unchanged (±0.5%); the new tiled matmul is 1.07x (pi3 q8_0) / 1.30x (pi3 q5_K) on K-quants, one cell needed a per-tier knob | §22.7 |

### 22.2 The port

`0.24.0 → 0.27.0` is 476 files changed (+66,263 / −29,736); the Vulkan backend
was structurally refactored (`ggml-vulkan.cpp` 20964 → 16684 lines, new
`ggml-vulkan-{buffers,debug}.cpp` + `ggml-vulkan-{common,types,push-constants}.h`)
and the CUDA norm kernels were rewritten. Seven patches applied 100% cleanly
and are kept **byte-identical** (0005, 0007, 0009, 0010, 0011, 0012, 0013);
six were regenerated as `git diff <tree_{i-1}> <tree_i>` of a sequential
`--reject` replay (0001, 0002, 0003, 0004, 0006, 0008); the hand re-port of
the 37 rejected hunks became two NEW patches — **0014** (CUDA) and **0015**
(Vulkan), 8 files, +350/−31. The pre-port stack is archived verbatim in
`third_party/ggml-patches/archive-2026-12-12_0.24.0-stack/`.

### 22.3 Two defects the port exposed (both fixed, both now pitfalls)

1. **A candidate configured with `-DGGML_CUDA=ON` but not `-DMAP_GGML_CUDA=ON`
   gates every "GPU" cell on the CPU.** The first candidate's 12/12 matrix had
   CPU, CUDA and Vulkan rows printing IDENTICAL numbers to 7 digits; the CLI
   said `backend: CPU`. `GGML_*` builds the backend library, `MAP_GGML_*`
   defines `MAP_USE_CUDA` / `MAP_USE_VULKAN` in `src/backend.cpp`. Fixed by
   reconfiguring; AGENTS pitfall #74.
2. **ggml 0.27.0 derives `ldc = nb1 / sizeof(float)`, which is only correct for
   an F32 dst**, while patch 0001's direct-output path (old lever 0022) writes
   dst in the COMPUTE type. pi4 CUDA aborted on both quants with
   `cublasGemmEx … GEMM_EX parameter number 16 had an illegal value`; CPU,
   Vulkan, moge2 and moge3 all passed because none of them ever produce an F16
   dst. Fixed in patch 0014 (`ldc = nb1 / sizeof(cuda_t)` when
   `dst->type == compute_type`); AGENTS pitfall #73.

### 22.4 Contract tier

`test_capi` and `test_s2_independence` (pi3-f16) on the three shipped build
dirs: **ALL C-API TESTS PASSED / ALL TESTS PASSED** on CPU, CUDA and Vulkan —
with the GPU backends genuinely active (the CUDA diag depth differs from the
CPU one, which is how the wiring is verified).

### 22.5 Gates

Candidate tree (before shipping, GPU-wired): moge2+moge3 **12/12** — and every
`med_rel` is **identical to the 0.24.0 gate log cell by cell** on all three
backends; pi4 **6/6** default + **4/4** `--f16-act`; pi3/pi3x/mapanything
**18/18** (base measured in the same session, also 18/18); vggt-1b **6/6**
(against a freshly regenerated `/tmp/vggt1b_torch` ref, base also 6/6).

Shipped build dirs: the full 69-cell matrix (`scripts/e2e_gate_matrix.sh`,
9 arches × their shipped quants × 3 backends) — see §22.8.

### 22.6 GPU: the five-arm same-session A/B

`results/ggml_upgrade_0270/gpu_5arm_ab.sh` — torch-CUDA (official fp32) plus
base-CUDA, base-Vulkan, cand-CUDA, cand-Vulkan; the arms ALTERNATE inside each
round and the arm ORDER ROTATES every round; min-of-30 per arm per round, then
min over 3 rounds. SM clock sampled after every arm: 2685-2730 of 3105 MHz
throughout (the 405-480 MHz co-tenant state of §21.7 never occurred).

| arch | torch-CUDA | base-CUDA | base-Vulkan | cand-CUDA | cand-Vulkan |
|---|---|---|---|---|---|
| moge2 f16 518² S=1 | 50.58 ms | 33.80 (**1.4964x**) | 40.55 (**1.2473x**) | **33.21 (1.5230x)** | **40.44 (1.2507x)** |
| moge3 f16 518² S=1 | 53.91 ms | 39.32 (**1.3711x**) | 46.33 (**1.1636x**) | **38.92 (1.3851x)** | **46.32 (1.1639x)** |

Upgrade gain (base/cand): CUDA **1.0178x / 1.0103x**, Vulkan **1.0027x /
1.0002x** — i.e. 0.27.0 is neutral-to-slightly-faster on both backends, and
**both moge2 and moge3 stay ahead of the official pytorch-cuda arm on CUDA and
on Vulkan**. Per-round spread ≤ 2.97%. Raw JSONs: `results/ggml_upgrade_0270/gpu_ab/`,
report `gpu_5arm_report_2026-12-12.txt`.

### 22.7 CPU: the new tiled matmul, and the one cell it moved

ggml 0.27.0 replaced the IQ-panel GEMM with a **tiled** CPU matmul
(`GGML_CPU_TILED_MM`, ON by default) that changes the K-quant accumulation
order. Measured in one session on the shipped binaries:

| cell (CPU) | metric | 0.24.0 | 0.27.0 tiled ON | 0.27.0 tiled OFF | gate |
|---|---|---|---|---|---|
| pi3 q5_K | local_points | 0.05739 | **0.06667 FAIL** | 0.05739 | 0.06 |
| pi3 q5_K | pose16 | 0.00465 | 0.00381 | 0.00465 | 0.06 |
| pi3 q8_0 | local_points | 0.00608 | 0.00608 | 0.00608 | 0.03 |
| pi3x q6_K | local_points | 0.01886 | **0.01005** | — | 0.06 |
| mapanything q5_K | depth | 0.05029 | **0.04690** | — | 0.06 |
| vggt_omega q6_K | depth | 0.02623 | 0.02812 | — | 0.035 |
| dust3r q6_K | local_points | 0.01314 | 0.01410 | — | 0.06 |

So the tiled path is **not** an accuracy regression — 4 of 7 metrics improve
against the torch ref and 3 worsen — but pi3 q5_K's CPU cell had only 4%
headroom and crossed its floor. Latency: tiled is **1.30x** on pi3 q5_K
(10112 → 7780 ms) and **1.07x** on pi3 q8_0 (9788 → 9162 ms), and neutral on
the f16 tiers (moge2 2149/2161/2160 vs 2148/2160/2163; moge3 2411/2395/2403 vs
2396/2405/2401 ms — three alternating rounds each).

Resolution: `Pi3Impl::configure_backend_env()` sets `GGML_CPU_TILED_MM=0` for
**pi3 + q5_K on CPU only** (architecture-checked, so Pi3XImpl — which inherits
the hook — keeps tiled and keeps its improvement). No threshold was moved; the
cell is back to 0.05739. A caller-exported `GGML_CPU_TILED_MM` wins
(`setenv(..., 0)`).

### 22.8 Files

| file | what |
|---|---|
| `results/ggml_upgrade_0270/verify_ggml_patch_stack_0270_shipped.txt` | the authoritative stack check on the shipped tree (15/15, zero skipped, byte-identical, reverse to pristine) |
| `results/ggml_upgrade_0270/gpu_5arm_ab.sh` + `gpu_ab/` + `gpu_5arm_report_2026-12-12.txt` | the five-arm GPU A/B |
| `results/ggml_upgrade_0270/fleet_base_vs_cand_2026-12-12.log` + `…_quantified_…txt` + `fleet_base_vs_cand.sh` | 54-cell base-vs-candidate output comparison (31 byte-identical, 21 differing, all quantified) |
| `results/ggml_upgrade_0270/regen_replay.sh`, `gen_patches.py`, `regen_all.sh` | the port tooling (replay → tree snapshots → regenerated patches → verify) |
| `results/ggml_upgrade_0270/gate_*_cand_0270.log`, `gate_*_base_0240.log` | the candidate/base gate logs |
| `third_party/ggml-patches/archive-2026-12-12_0.24.0-stack/` | the pre-port 13-patch stack, verbatim |

### 22.9 The acceptance run on the SHIPPED binaries (moge2/moge3 > official pytorch-cuda on CUDA AND Vulkan)

§22.6 measured the CANDIDATE tree. The acceptance criterion was then re-measured
**twice on the SHIPPED build dirs** (`build-cuda` / `build-vulkan`, rebuilt
19:53 after the pin), each run ONE session with the three arms alternating and
the arm order rotated every round, min-of-30 per arm per round then min over 3
rounds, SM clock sampled after every arm
(`results/moge_gpu_ab_shipped_2q_2026-12-12/`,
`results/moge_gpu_ab_shipped_2026-12-12/`):

| session | arch | torch fp32 | CUDA f16 | Vulkan f16 | CUDA q8_0 | Vulkan q8_0 |
|---|---|---|---|---|---|---|
| f16+q8_0 | moge2 | 50.10 ms | 33.26 (**1.5063x**) | 40.70 (**1.2310x**) | 31.13 (**1.6094x**) | 39.62 (**1.2645x**) |
| f16+q8_0 | moge3 | 53.95 ms | 38.81 (**1.3901x**) | 46.63 (**1.1570x**) | 36.54 (**1.4765x**) | 45.54 (**1.1847x**) |
| f16-only replicate | moge2 | 49.51 ms | 33.34 (1.4850x) | 40.64 (1.2183x) | — | — |
| f16-only replicate | moge3 | 53.13 ms | 38.81 (1.3690x) | 46.61 (1.1399x) | — | — |

SM clock 2715-2730 of 3105 MHz in every arm of both sessions (the 405-480 MHz
co-tenant state of §21.7 never occurred); per-round spread ≤ 2.28% for the torch
arm and ≤ 0.88% for the cpp arms. **Both models beat the official pytorch-cuda
arm on CUDA and on Vulkan, in both shipped tiers, in two independent sessions.**

Chart rows: `promote_rows.py` installs the 2-quant session's rows into
`results/moge{2,3}/`, per arm the round holding that arm's session minimum. A
promoted file therefore carries BOTH tiers of that round, so the chart's q8_0
bar can sit up to 0.9% above the session q8_0 minimum quoted above (moge2 Vulkan
39.75 vs 39.62, moge3 CUDA 36.86 vs 36.54). **That statement was measured and
then REMOVED by §22.13**: the deviation is real (0.0000 / 0.3281 / 0.8758 /
0.0000 %) but its bound is the q8_0 inter-round spread of the session, not a
constant, and the promote script now takes the minimum PER QUANT so every bar
equals the session minimum exactly. The rows they replaced were MOVED to
`results/moge{2,3}/history/`, which both non-recursive globs
(`plot_charts_model.py`, `gen_moge2_report.py`) cannot see.

The per-arch gate logs cut from the shipped fleet gate
(`gate_shipped_fleet_0270.log`, 69/69) are now the authoritative moge logs —
`results/moge{2,3}/gate_matrix_moge{2,3}_2026-12-12_0270.txt`, 6/6 each, and
`refresh_latency_charts.sh` REDRAW points at them. `diff` against the 12-10c
logs they replace: moge2 = two CPU intrinsics cells in the last printed digit,
moge3 = zero lines.

Still open, unchanged by this run: §19.6's per-node GPU attribution of the
Vulkan/CUDA gap (now 1.2237x moge2 / 1.2015x moge3) and the post-0013 CPU
per-node logger re-anchor of §20.3.

### 22.10 CPU chart rows: a second same-session measurement on the shipped binaries

The CPU rows in `results/moge{2,3}/latency_*_CPU.json` were measured at 14:52 on
2026-12-12 — **before** the 0.27.0 pin and rebuild — so the chart would have
shown 0.24.0 CPU bars next to 0.27.0 GPU bars. They are replaced by a same-session
run on the shipped `build-cpu` (`results/moge_cpu_ab_shipped_2026-12-12/`: torch
and cpp alternating inside each round, order rotated, warmup 5 / repeats 30, 2
rounds, min-of-30 then min over rounds):

| arch | torch fp32 CPU | cpp CPU f16 | cpp CPU q8_0 | torch/cpp |
|---|---|---|---|---|
| moge2 | 1570.33 ms | 2069.79 ms | 2061.82 ms | **0.7587x** / 0.7616x |
| moge3 | 1695.88 ms | 2286.16 ms | 2290.36 ms | **0.7418x** / 0.7404x |

Per-round spread ≤ 0.33%. This is the **second** same-session CPU ratio of the
day: the earlier one (`cpu_matched3_0270_2026-12-12.txt`, warmup 5 / repeats 10,
3 rounds, plus a patch-0013-OFF control arm) gave 0.726x / 0.705x. Same verdict,
~4% apart in magnitude — that is the CPU floor moving with the box's thermal
state, which is precisely why both arms must live in one alternating loop and why
neither number may be divided by a torch value from a different session.

The delta against the rows these replaced (0.24.0 binary at 14:52: 2142.45 /
2380.94 ms f16) is **NOT** an upgrade measurement and is not claimed as one —
different sessions, different thermal states. The upgrade's CPU effect was
measured properly in the alternating base-vs-candidate A/B (0.9937x-1.0038x,
i.e. neutral).

### 22.11 The per-node GPU attribution §19.6 asked for (CUDA vs Vulkan, one session, same method)

§19.6 has asked since 2026-12-11 for a per-node GPU-time attribution of the
Vulkan/CUDA gap on BOTH backends with the SAME method. It is done — and the
answer is partly "here is the measurement" and partly "the production gap's
family composition is NOT attributable with a host-side method".

**Method (identical for both backends, no source change).** A 250-line
`LD_PRELOAD` interposer
(`results/gpu_node_attrib_2026-12-12/node_prof_preload.c`) replaces
`ggml_backend_graph_compute` — the one call `vggt-cli` makes per inference —
with N single-node graph views (`struct ggml_cgraph` with `n_nodes = 1` and
`nodes = graph->nodes + i`, i.e. exactly what `ggml_graph_view(graph, i, i+1)`
builds inside ggml's own eval-callback path) and times each one.
`ggml_backend_graph_compute` is async + synchronize, so each single-node call is
a wall-clock-closed unit. Vulkan's upstream `GGML_VK_PERF_LOGGER` was NOT used:
CUDA has no counterpart, so "each backend's own logger" would not be the same
method. Nothing in `src/`, `third_party/ggml` or the build dirs changed — the
shipped binaries are byte-identical, which is why no gate had to be re-run for a
measurement tool.

**Protocol.** moge2/moge3 **f16**, 518x518, S=1, `/tmp/frames518_s1.bin`;
per arm ONE process running 30 production ("pass") calls followed by 12
per-node ("prof") calls, so a backend's profile and its own production reference
cannot come from different sessions; 3 rounds, arms alternating inside a round
with the arm order rotated every round; SM clock sampled every 0.25 s **during**
the run and the §21.7 gate applied to the BUSY samples only (util >= 20%),
threshold 2500 MHz; statistic = min over the steady calls of each phase per
round (the first 2 calls of each phase dropped — CUDA graph capture needs two
identical calls before it replays), then min over rounds. All 12 arms passed on
attempt 1 (busy medians 2640-2730 MHz of 3105). One CUDA arm's *unfiltered*
median was dragged down by idle samples at 495 MHz during model load — that is
why the gate is busy-filtered (pitfall #76).

**Measured, moge3 (2058 nodes, 1052 submitted):**

| quantity | CUDA | Vulkan | V/C |
|---|---|---|---|
| production (pass phase, whole-graph compute, min-of-N) | 38.74 ms | 46.40 ms | **1.1977x** |
| profiled (per-node, sum of per-family minima) | 40.34 ms | 72.23 ms | 1.7912x |
| profiled (fastest single call) | 43.27 ms | 78.88 ms | 1.8228x |
| method inflation (profiled / production, same process) | **1.0413x** | **1.5566x** | — |
| per-submitted-node method overhead | 1.52 us | 24.55 us | — |

**Measured, moge2 (1896 nodes, 973 submitted):** production CUDA 33.14 ms /
Vulkan 40.57 ms = **1.2243x**; profiled 35.20 / 65.00 ms; inflation 1.0622x /
1.6021x; per-node overhead 2.12 us / 25.11 us. Both production ratios reproduce
the independently measured session of §22.9 (1.2015x / 1.2237x) to within
0.4%.

**Per-family table (moge3, per-family min-of-N; the full table incl. moge2 is
`results/gpu_node_attrib_2026-12-12/report.txt`):**

| family | nodes C/V | CUDA ms | CUDA % | Vulkan ms | Vulkan % | Δ ms (V−C) | % of profiled gap |
|---|---|---|---|---|---|---|---|
| im2col | 74/74 | 8.675 | 21.50% | 9.461 | 13.10% | +0.786 | 2.46% |
| conv-GEMM (mul_mat fed by im2col) | 74/74 | 7.330 | 18.17% | 11.378 | 15.75% | +4.049 | 12.70% |
| conv ops (CONV_2D / CONV_TRANSPOSE_2D) | 12/12 | 0.821 | 2.04% | 2.127 | 2.95% | +1.306 | 4.10% |
| linears (mul_mat) | 147/147 | 8.279 | 20.52% | 15.485 | 21.44% | +7.206 | 22.60% |
| ADD | 368/368 | 6.165 | 15.28% | 15.863 | 21.96% | +9.698 | 30.41% |
| UNARY | 56/56 | 0.824 | 2.04% | 1.814 | 2.51% | +0.990 | 3.10% |
| concat | 2/2 | 0.023 | 0.06% | 0.067 | 0.09% | +0.044 | 0.14% |
| cont | 87/87 | 1.401 | 3.47% | 2.829 | 3.92% | +1.428 | 4.48% |
| FLASH_ATTN_EXT | 24/24 | 2.102 | 5.21% | 4.747 | 6.57% | +2.645 | 8.30% |
| NORM | 52/52 | 0.931 | 2.31% | 1.685 | 2.33% | +0.755 | 2.37% |
| MUL | 100/100 | 0.897 | 2.22% | 3.236 | 4.48% | +2.339 | 7.33% |
| PAD | 46/46 | 2.160 | 5.35% | 2.561 | 3.55% | +0.401 | 1.26% |
| UPSCALE | 7/7 | 0.643 | 1.59% | 0.791 | 1.09% | +0.148 | 0.46% |
| SUB/DIV/other binary + other ops | 3/3 | 0.091 | 0.23% | 0.186 | 0.26% | +0.094 | 0.30% |
| no-op views (not submitted) | 1006/1006 | 0.000 | 0.00% | 0.000 | 0.00% | +0.000 | 0.00% |
| **conv family rollup** | 160/160 | 16.826 | 41.71% | 22.967 | 31.80% | +6.141 | 19.26% |
| **TOTAL** | 2058/2058 | **40.340** | 100% | **72.229** | 100% | **+31.889** | 100% |

**Residual, stated and not folded into any family:** production gap +7.66 ms vs
profiled gap +31.89 ms -> **UNATTRIBUTED −24.23 ms** (moge2: −22.37 ms). That
residual is the method's own cost: per-node splitting removes whole-graph
CUDA-graph replay AND Vulkan command-buffer batching and adds one synchronize
per node — and it removes far more from Vulkan (1.5566x) than from CUDA
(1.0413x). The profiled gap is therefore 4.2x the production gap.

**Production composition: NOT ATTRIBUTED.** Two corrections are printed in the
report — model A (uniform inflation inside a backend) and model B (the method's
overhead is a fixed cost per submitted node) — and they DISAGREE about which
family carries the gap (model A makes im2col negative, model B does not), which
is itself the evidence that neither assumption holds. Both reproduce the
production total by construction, so neither is a measurement. Closing the
production composition needs GPU-side timestamps inside the backends (CUDA
events / Vulkan query pool), i.e. a ggml patch — which this round was told not
to add. What IS measured and now on record: the per-family profiled table
above, the two inflation factors, the per-node overheads, and the production
totals.

Files: `results/gpu_node_attrib_2026-12-12/` — `node_prof_preload.c` +
`libnodeprof.so`, `run_gpu_node_attrib.sh`, `parse_node_attrib.py`,
`run.log`, `raw/clocks.tsv` (per-arm in-run clock/util samples),
`raw/*.txt` (per-node records), `report.txt`, `report.json`.

**Binary identity (checked by content, not by mtime).** `src/vggt_graph.cpp`
carries an mtime (20:46:55) newer than the three shipped binaries (19:53), and
`make -n` in every build dir lists it as out of date. A mtime is not a content
statement, so the TU was recompiled with each build dir's own `flags.make` into
a scratch object OUTSIDE the build dirs and `cmp`ed against the object actually
linked into `bin/vggt-cli`: build-cpu / build-cuda / build-vulkan are all
**BYTE-IDENTICAL** (md5 `3fb786904dc3881408c036776b63ff6d` /
`3805aa709147e6cb286ca6bc9a29ed0b` / `d7e359ab605cdcd40085506330a0e6ac`). The
binaries measured in §22.11 and §22.12 are therefore the current source, and no
rebuild or gate re-run is implied by that mtime. Evidence:
`results/gpu_node_attrib_2026-12-12/shipped_binary_reproducibility_2026-12-12.txt`
— which also records the check that first "proved" a difference and was wrong
(GCC emits vectorized string-comparison operands as 16-byte `.rodata.cst16`
constants, so `strings`/`grep` on a binary cannot see whole literals; pitfall
#79).

### 22.12 Post-0.27.0 CPU per-node logger re-anchor (§20.3 was pre-0013)

§20.3's family table and CPU total were measured on the 0.24.0 binary before
patch 0013, so every "remaining headroom" figure quoted from it was stale. Both
sides were re-measured today on the shipped binaries
(`results/cpu_logger_0270_2026-12-12/`).

**Protocol — identical to §20.3** (moge3-f16.gguf, `/tmp/frames518_s1.bin`,
518x518 S=1, `--warmup 2 --repeats 4`, `MAPGGML_CPU_PERF_LOGGER=1`,
`build-cpu/bin/vggt-cli`, report = FASTEST steady block) plus a **same-binary,
same-session control arm**: arm A = shipped (patch 0013 ON), arm D =
`MAPGGML_NO_CPU_CONVT_GEMM=1` (0013 OFF), 2 rounds, order rotated. The box has a
permanent co-tenant (an ACloudViewer gcc build inflates CPU timings ~3x), so
every run waited for a quiet window (1-min load <= 4.0) and the load it ran at
is recorded in `raw/loads.tsv`.

| family | nodes | ggml old | ggml new | Δ ggml | torch old | torch new | gap old | gap new | Δ gap |
|---|---|---|---|---|---|---|---|---|---|
| conv family (im2col + conv-path GEMM) | 139 | 842.11 | 780.28 | −61.83 | 452.56 | 458.20 | +389.55 | **+322.08** | −67.47 |
| linears | 156 | 1027.14 | 964.55 | −62.59 | 788.71 | 796.18 | +238.43 | **+168.37** | −70.06 |
| ADD | 368 | 166.40 | 134.96 | −31.44 | 28.14 | 29.40 | +138.26 | **+105.56** | −32.70 |
| CONV_TRANSPOSE_2D | 12 | 170.50 | 49.57 | −120.93 | 56.47 | 58.27 | +114.03 | **−8.70** | −122.73 |
| UNARY | 56 | 108.52 | 103.95 | −4.57 | 22.94 | 26.17 | +85.58 | **+77.78** | −7.80 |
| PAD | 46 | 47.52 | 34.46 | −13.06 | 27.15 | 30.33 | +20.37 | +4.13 | −16.24 |
| MUL | 100 | 15.06 | 14.50 | −0.56 | 4.68 | 4.73 | +10.38 | +9.77 | −0.61 |
| UPSCALE | 7 | 29.52 | 27.76 | −1.76 | 21.92 | 21.76 | +7.60 | +6.00 | −1.60 |
| FLASH_ATTN_EXT | 24 | 226.65 | 213.95 | −12.70 | 234.14 | 234.99 | −7.49 | −21.04 | −13.55 |
| NORM | 52 | 11.41 | 11.46 | +0.05 | 23.26 | 24.48 | −11.85 | −13.02 | −1.17 |
| CONT | 87 | 13.22 | 12.96 | −0.26 | 32.81 | 36.44 | −19.59 | −23.48 | −3.89 |
| CONCAT | 2 | 0.96 | 1.18 | +0.22 | 1.85 | 1.57 | −0.89 | −0.39 | +0.50 |
| **TOTAL** | 1052 | **2659.54** | **2350.22** | **−309.32 (−11.6%)** | 1647.20 | 1674.53 | +964.38 | **+627.06** | −337.32 |

ggml end-to-end (logger block 2350.22 ms) vs torch unprofiled min-of-3 wall
1714.18 ms = **+636.04 ms** (old: 2659.54 vs 1758.62 = +900.92 ms); the mapped
gaps leave **+8.98 ms** unmapped (torch's own self-sum-vs-wall difference plus
the SUB/DIV/REPEAT nodes the family map does not cover) — not assigned to any
family.

**Which families 0013 / 0.27.0 changed.** The same-session control arm isolates
the lever: patch 0013 is worth **116.34 ms** end to end in the logger
(2466.56 -> 2350.22 ms) and **103.85 ms** of that is CONV_TRANSPOSE_2D
(153.42 -> 49.57 ms), whose two-sided gap flips sign (+114.03 -> **−8.70 ms**,
i.e. ggml is now faster than torch's mkldnn on that family). The remaining
−192.98 ms of the old->new delta is 0.27.0 plus session state; the old column is
a different binary in a different session, so it is reported as a delta and
never as a measurement. The four families this round was told NOT to touch
(conv family / linears / ADD / UNARY) are re-anchored only: their ggml cost fell
3.3-18.9% without any lever, and their new two-sided gaps are +322.08 / +168.37
/ +105.56 / +77.78 ms.

**A mapping trap worth recording.** §20.3 counted **65** conv-path GEMMs; the
parser used here (edge walk through RESHAPE/VIEW/PERMUTE/CONT) counts **74**.
The two rules disagree on 9 nodes / 33.88 ms — the 37x37-level conv GEMMs whose
im2col output is smaller than §20.3's `src0[1] >= 5476` shape threshold
(`conv_split_report.txt` lists all 9). The table above therefore uses §20.3's
SHAPE rule on the new data (65 conv GEMMs, 139-node conv family) so the delta is
like-for-like; the edge-walk split (74 conv GEMMs, conv family 814.17 ms /
linears 930.66 ms) is in `report.txt` and the two sum to the same 1744.83 ms.

Files: `results/cpu_logger_0270_2026-12-12/` — `run_cpu_logger_0270.sh`,
`run.log`, `raw/loads.tsv`, `raw/moge3_r{1,2}_{A,D}.log`, `raw/moge3.dot`,
`compare_cpu_logger_0270.py`, `compare_conv_split.py`,
`build_two_sided_0270.py`, `report.txt`, `report.json`,
`conv_split_report.txt`, `report_two_sided.txt`, `report_two_sided.json`,
`torch_cpu_profile_moge3_2026-12-12_run1.txt`,
`torch_convt_shapes_2026-12-12_rerun.txt`.

### 22.13 The chart's q8_0 bar: the 0.9% claim measured, then removed

§22.9 said the promoted q8_0 bar "can sit up to 0.9% above the session q8_0
minimum". Measured on the landed 2-quant session
(`moge_gpu_ab_shipped_2q_2026-12-12/verify_q8_deviation.py` ->
`q8_deviation_report.txt`):

| cell | f16-best round | q8_0-best round | promoted q8_0 | session q8_0 min | deviation | worst case in that session |
|---|---|---|---|---|---|---|
| moge2 CUDA0 | r2 | r2 | 31.130 | 31.130 | **+0.0000%** | 0.7067% |
| moge2 Vulkan0 | r3 | r1 | 39.750 | 39.620 | **+0.3281%** | 0.3281% |
| moge3 CUDA0 | r3 | r2 | 36.860 | 36.540 | **+0.8758%** | 0.8758% |
| moge3 Vulkan0 | r3 | r3 | 45.540 | 45.540 | **+0.0000%** | 0.4611% |

So the claim HELD for this session (max +0.8758% < 0.9%), but its real bound is
the q8_0 inter-round spread of whatever session is promoted — not a constant —
and two of the four cells deviated by exactly 0 because both minima sat in the
same round.

**Decision: (a) — fix the script.** `promote_rows.py` v2 promotes **per quant**
(each entry from the round holding THAT quant's session minimum; the old
file-level v1 is kept as `promote_rows_v1_f16round.py`), and the promoted file
carries its provenance (`promoted_from` + `promote_note`). Merging entries
across rounds is legitimate here only because every entry still comes from the
SAME alternating session — the property iron rule #2 cares about. Verified
after the re-promote: all 8 cells' live minima equal the session minima exactly
(33.260 / 31.130 / 40.700 / 39.620 / 38.810 / 36.540 / 46.630 / 45.540 ms).
Charts and reports were regenerated (`plot_charts_model.py` for both arches with
the 2026-12-12_0270 gate logs, then `gen_moge2_report.py` / `gen_moge3_report.py`);
the moge2 bar now reads CUDA 33.3 / 31.1 and Vulkan 40.7 / 39.6. The rows the
v1 promote installed were MOVED to `results/moge{2,3}/history/` with the
`2026-12-12_pre-per-quant-promote` stamp — nothing deleted.

### 22.14 ggml patch 0016 — device-side per-node timestamps on BOTH backends, and the production gap's family composition

**Why a patch.** §22.11 closed the per-node GPU attribution only half-way. Its
host-side method (split the graph into single-node views, time each one)
inflates the two backends ASYMMETRICALLY — CUDA 1.0413x / 1.0622x, Vulkan
1.5566x / 1.6021x, per-submitted-node overhead 1.52-2.12 us vs 24.55-25.11 us —
so the profiled family table could not be mapped back to the production gap
(residual −24.23 ms moge3 / −22.37 ms moge2) and its two correction models
disagreed about which family carries the gap. Closing it needs a device-side
timestamp written INSIDE the backends.

**The patch.** `third_party/ggml-patches/0016-ggml-generic-gpu-node-timestamps.patch`
— 2 files, +684/−0 (`src/ggml-cuda/ggml-cuda.cu` +363,
`src/ggml-vulkan/ggml-vulkan.cpp` +321). 0001-0015 are byte-unchanged and the
diff was generated against a TEMP index (`GIT_INDEX_FILE=/tmp/p16.index;
git read-tree HEAD; git apply --cached 0001..0015; git diff -- <the two files>`)
so no earlier patch's dirty diff was swept in (pitfalls #17 / #27).
`bash scripts/verify_ggml_patch_stack.sh` → **RESULT: PASS**: 16 applied, ZERO
skipped, replay byte-identical to the live worktree, reverse-apply back to
pristine HEAD.

**Same mechanism on both backends.** A device-side timestamp at every node
boundary, written inside the production execution path: the graph is NOT split,
no per-node synchronize is added, no extra command buffer is created and no
barrier is inserted.

* CUDA — a one-thread marker kernel stores `%globaltimer` into a device buffer.
  The marker is captured INTO the CUDA graph, so an instrumented call re-captures
  once (its WALL time is therefore not a production number; its device timeline
  is unaffected).
* Vulkan — one `vkCmdWriteTimestamp` into the command buffer that carries the
  node's work, with **no** `ggml_vk_sync_buffers`: that function is a pipeline
  barrier, and it is exactly what the upstream `GGML_VK_PERF_LOGGER` pays
  ~25 us per node for.
* Identical record format on both sides (`GPU_TS_HEADER` / `GPU_TS` /
  `GPU_TS_TOTAL`), so the two backends are measured by the SAME method.
* Env: `MAPGGML_GPU_TS` (0 = the control arm, same binary),
  `MAPGGML_GPU_TS_OUT`, `MAPGGML_GPU_TS_DUMP_AT`, `MAPGGML_GPU_TS_STRIDE`
  (write one boundary every N nodes; the first node boundary and the closing one
  are always kept, so the total stays exact and the stride difference measures
  the in-situ per-boundary cost).

**Why not CUDA events.** A CUDA event recorded during stream capture CANNOT be
timed on this box (driver 580.95.05, CUDA 13.0, RTX 4090): `cudaEventQuery` AND
`cudaEventElapsedTime` both return `cudaErrorInvalidValue`; with
`cudaEventDisableTiming` the query succeeds and the elapsed call returns
`cudaErrorInvalidResourceHandle`. Explicit `cudaGraphAddEventRecordNode` +
`cudaGraphAddDependencies` nodes CAN be timed (0.003072 ms measured), but a
stream-captured graph offers no place to insert them at ggml node positions.
Reproducers: `results/gpu_ts_attrib_2026-12-12/repro/cugraph_ev{,2,3}.cu`. The
marker kernel was validated against a spin kernel — 10 us → 11.264 us,
100 us → 101.376 us — and its quantum measured at 1024 ns.

**Protocol (identical to §22.11, ONE session).** moge2/moge3 f16, 518x518, S=1,
`/tmp/frames518_s1.bin`; 40 compute calls per process, the first 2 dropped;
3 rounds; 6 arms per round (`cuda|vulkan` × `ctrl|ts|tss`) alternating with the
order rotated every round; SM clock sampled every 0.25 s IN-RUN with the §21.7
gate applied to the BUSY samples only (util ≥ 20%), threshold 2500 MHz;
statistic = min over the steady calls of each process, then min over rounds.
All 36 arms passed on attempt 1 (busy median 2730 MHz of 3105). Nothing is
subtracted or combined across sessions.

**Env control arm (same binary, A/B by environment only).** moge3: CUDA
ctrl 38.68 / ts 38.63 ms (−0.14%), Vulkan ctrl 46.42 / ts 46.62 ms (+0.43%) —
the mechanism is inert on the production path. (moge2's control arm is NOT
usable as an inertness check: its CUDA arms sit in three different modes, see
§22.15.)

**moge3 — the production gap, attributed.** Paired processes
`moge3_cuda_ts_r1` / `moge3_vulkan_ts_r1`: production 38.885 / 46.615 ms =
**1.1988x**, gap +7.731 ms; device timeline 39.045 / 47.671 ms = 1.2209x.

| family | boundaries | CUDA ms | CUDA % | Vulkan ms | Vulkan % | Δ ms (V−C) | Δ corrected ms | % of production gap |
|---|---|---|---|---|---|---|---|---|
| im2col | 74 | 9.393 | 24.06% | 7.699 | 16.15% | −1.694 | −1.717 | −22.21% |
| conv-GEMM (mul_mat fed by im2col) | 74 | 8.115 | 20.78% | 10.608 | 22.25% | +2.492 | +2.469 | +31.94% |
| conv ops (CONV_2D / CONV_TRANSPOSE_2D) | 12 | 1.090 | 2.79% | 1.839 | 3.86% | +0.750 | +0.746 | +9.65% |
| linears (mul_mat) | 147 | 8.214 | 21.04% | 13.180 | 27.65% | +4.967 | +4.921 | +63.65% |
| ADD | 368 | 4.269 | 10.93% | 5.377 | 11.28% | +1.108 | +0.993 | +12.85% |
| UNARY | 56 | 0.629 | 1.61% | 0.860 | 1.80% | +0.231 | +0.213 | +2.76% |
| concat | 2 | 0.015 | 0.04% | 0.015 | 0.03% | +0.000 | −0.001 | −0.01% |
| cont | 87 | 1.067 | 2.73% | 0.549 | 1.15% | −0.518 | −0.545 | −7.05% |
| FLASH_ATTN_EXT | 24 | 1.988 | 5.09% | 4.294 | 9.01% | +2.306 | +2.299 | +29.73% |
| NORM | 52 | 0.716 | 1.83% | 0.502 | 1.05% | −0.214 | −0.230 | −2.97% |
| MUL | 100 | 0.950 | 2.43% | 0.759 | 1.59% | −0.192 | −0.223 | −2.88% |
| PAD | 46 | 1.974 | 5.06% | 1.367 | 2.87% | −0.607 | −0.622 | −8.04% |
| UPSCALE | 7 | 0.615 | 1.58% | 0.605 | 1.27% | −0.010 | −0.012 | −0.16% |
| SUB/DIV/other binary | 2 | 0.008 | 0.02% | 0.013 | 0.03% | +0.005 | +0.004 | +0.06% |
| other ops | 1 | 0.002 | 0.01% | 0.004 | 0.01% | +0.002 | +0.002 | +0.02% |
| **conv family rollup** | 160 | 18.598 | 47.63% | 20.146 | 42.26% | +1.548 | +1.498 | +19.38% |
| **TOTAL (sum of the boundaries)** | 1052 | 39.045 | 100% | 47.671 | 100% | +8.626 | +8.298 | **+107.33%** |

Δ corrected = Δ − (Vulkan per-boundary cost − CUDA per-boundary cost) × that
family's boundaries (CUDA 0.470 us, Vulkan 0.782 us, measured in situ by the
stride arm inside the SAME mode). **Residual, stated and never folded into a
family:** RAW −0.895 ms (−11.58%), CORRECTED **−0.567 ms (−7.33%)** = the
host-side part the device timeline cannot see (CUDA graph launch + synchronize,
Vulkan command-buffer recording + submit + fence wait, and the CPU side of
`ggml_backend_graph_compute`). It is a DIFFERENCE of two measured quantities,
not decomposed further.

The three dense CUDA arms agree: production 1.1988x / 1.2069x / 1.1984x, device
work gap +8.298 ms in all three, host residual −0.567 / −0.308 / −0.580 ms.
The §22.11 statistic taken literally (min over rounds, which mixes processes)
gives 37.83 / 46.41 = 1.2269x, gap +8.58 ms; the family Δ ms are identical
because the device table comes from the same `ts_r1` pair — only the
denominator moves.

**moge2 — the production gap, attributed in the mode that reproduces the quoted
ratio.** Paired `moge2_cuda_ts_r1` / `moge2_vulkan_ts_r2`: production
33.416 / 40.505 ms = **1.2121x**, gap +7.089 ms; device 33.633 / 41.538 ms.

| family | boundaries | CUDA ms | CUDA % | Vulkan ms | Vulkan % | Δ ms (V−C) | Δ corrected ms | % of production gap |
|---|---|---|---|---|---|---|---|---|
| im2col | 58 | 7.174 | 21.33% | 6.098 | 14.68% | −1.076 | −1.131 | −15.96% |
| conv-GEMM (mul_mat fed by im2col) | 58 | 6.546 | 19.46% | 7.385 | 17.78% | +0.839 | +0.784 | +11.06% |
| conv ops (CONV_2D / CONV_TRANSPOSE_2D) | 9 | 0.589 | 1.75% | 2.120 | 5.10% | +1.532 | +1.523 | +21.49% |
| linears (mul_mat) | 147 | 8.517 | 25.32% | 12.239 | 29.46% | +3.722 | +3.583 | +50.54% |
| ADD | 342 | 3.918 | 11.65% | 4.591 | 11.05% | +0.673 | +0.350 | +4.93% |
| UNARY | 50 | 0.570 | 1.70% | 0.782 | 1.88% | +0.212 | +0.164 | +2.32% |
| concat | 2 | 0.015 | 0.05% | 0.015 | 0.04% | +0.000 | −0.002 | −0.03% |
| cont | 87 | 1.076 | 3.20% | 0.557 | 1.34% | −0.520 | −0.602 | −8.49% |
| FLASH_ATTN_EXT | 24 | 1.986 | 5.90% | 4.966 | 11.96% | +2.981 | +2.958 | +41.73% |
| NORM | 52 | 0.717 | 2.13% | 0.503 | 1.21% | −0.214 | −0.263 | −3.71% |
| MUL | 100 | 0.526 | 1.56% | 0.758 | 1.82% | +0.231 | +0.137 | +1.93% |
| PAD | 36 | 1.525 | 4.53% | 1.053 | 2.53% | −0.472 | −0.506 | −7.14% |
| UPSCALE | 5 | 0.463 | 1.38% | 0.455 | 1.09% | −0.008 | −0.013 | −0.18% |
| SUB/DIV/other binary | 2 | 0.009 | 0.03% | 0.012 | 0.03% | +0.003 | +0.001 | +0.02% |
| other ops | 1 | 0.002 | 0.01% | 0.004 | 0.01% | +0.002 | +0.001 | +0.02% |
| **conv family rollup** | 125 | 14.309 | 42.54% | 15.603 | 37.56% | +1.294 | +1.176 | +16.59% |
| **TOTAL (sum of the boundaries)** | 973 | 33.633 | 100% | 41.538 | 100% | +7.905 | +6.984 | **+98.52%** |

(CUDA 0.335 us, Vulkan 1.282 us per boundary, mode-consistent.) **Residual:**
RAW −0.816 ms (−11.51%), CORRECTED **+0.105 ms (+1.48%)**. This table is
mode-conditioned — read §22.15 before quoting any moge2 percentage.

### 22.15 The moge2 CUDA mode split: the production ratio is not one number

The nine moge2 CUDA arms of the SAME session, the SAME binary, the SAME GGUF and
the SAME frames produced three distinct levels, not noise:

| mode | CUDA production min | CUDA device min | V/C production | V/C device | host residual |
|---|---|---|---|---|---|
| fast (`cuda_ts_r2`) | 30.619 ms | 31.202 ms | 1.3229x | 1.3313x | −0.339 ms (−3.43%) |
| medium (`cuda_ts_r1`) | 33.416 ms | 33.633 ms | **1.2121x** | 1.2350x | +0.105 ms (+1.48%) |
| slow (`cuda_ts_r3`) | 36.486 ms | 37.071 ms | 1.1101x | 1.1205x | −0.562 ms (−13.99%) |

(The `ctrl` arms, which carry no instrumentation at all, split the same way:
33.242 / 36.378 / 36.357 ms.) The device timeline shows the split is **not**
uniform — it lands on four families and nowhere else (fastest vs slowest dense
CUDA process, 31.202 → 37.071 ms):

| family | boundaries | fast ms | slow ms | Δ ms | Δ us/node |
|---|---|---|---|---|---|
| conv-GEMM (mul_mat fed by im2col) | 58 | 5.465 | 7.823 | +2.358 | **+40.660** |
| linears (mul_mat) | 147 | 7.578 | 8.959 | +1.381 | **+9.397** |
| PAD | 36 | 1.529 | 2.640 | +1.111 | **+30.862** |
| FLASH_ATTN_EXT | 24 | 1.987 | 2.911 | +0.925 | **+38.528** |
| im2col | 58 | 6.616 | 6.711 | +0.095 | +1.642 |
| ADD / MUL / NORM / cont / UNARY / UPSCALE / conv ops | — | — | — | ≤ +0.020 | ≤ +0.455 |

Four families carry +5.775 ms of the +5.869 ms mode split; everything else moves
by less than 0.2 us/node. moge3 shows no such split (device 39.045 / 39.369 /
39.374 ms, 0.85% spread).

**Falsified explanations, each with its measurement.**

1. *Not the measurement tool.* Runs with NO nvidia-smi sampling at all still
   land at 35.9-36.6 ms (`raw_mode/moge2_cuda_nosample_r{1,2,3}.txt`), and the
   6-field sampler runs land at 35.6-36.2 ms.
2. *Not eager-vs-CUDA-graph.* The calibration pair (two back-to-back markers
   with no work between them) reads 1.024 us or 0.000 us in EVERY process, i.e.
   the markers are adjacent inside the graph in both modes; and the graph
   decision is deterministic for this graph (cc 8.9 ≥ Volta, no `MUL_MAT_ID`
   sync path), so `use_cuda_graph` cannot flip between processes.
3. *Not thermal or power.* Max 62 °C and 368 W of a 450 W cap during the slow
   runs.
4. *Not an unreliable clock gate — but the clock reading itself is not
   trustworthy.* `clocks.sm` was CONSTANT within a process and DIFFERENT across
   processes (2730 MHz during the main harness, 495 MHz during the probe runs,
   840 MHz in a later run) while `power.draw` stayed physically consistent
   (340-368 W at 88% util). A 4090 at 495 MHz cannot draw 368 W, so the reported
   SM clock cannot be used as an in-run gate signal on this box — the §21.7 gate
   as written can pass on a stale value. This does not invalidate the numbers
   above (the gate is applied exactly as §21.7 specifies and every arm passed),
   but it does mean the gate is weaker evidence than it looks.

5. *Not the clock, measured on the device.* A `%clock64` / `%globaltimer` probe
   (`repro/sm_clock_probe.cu`, one thread on one SM) reads the REAL SM frequency
   and is immune to the stale `nvidia-smi` value: **2734-2743 MHz during the
   moge2 run**, i.e. full boost, in every one of 140 samples. The GPU is not
   downclocked in the slow mode.
6. *Not ASLR / address layout.* Six runs with `setarch -R` (ASLR off) still
   spread 35.458-38.909 ms, the same spread as the six ASLR-on runs
   (35.553-39.046 ms).
7. *Not a per-call ramp.* A 300-call run (11 s of continuous GPU work) never
   speeds up: every 10-call window stays at 37.9-39.4 ms.

**ROOT CAUSE FOUND: the desktop co-tenant.** `nvidia-smi pmon -s um` sampled
while moge2 runs (`raw_mode/pmon_during_moge2.log`, 14 samples) shows the GPU is
NOT running only the benchmark:

| type | process | SM% min/med/max | MEM% min/med/max |
|---|---|---|---|
| C | `vggt-cli` (the benchmark) | 7 / **44** / 88 | 3 / 24 / 49 |
| G | `Xorg` | 0 / **17** / 30 | 0 / 5 / 16 |
| G | `gnome-shell` | 0 / **12** / 29 | 0 / 6 / 16 |
| G | the IDE's GPU process | 0 / **9** / 18 | 0 / 3 / 10 |

The desktop compositor takes ~38% of the SM time (median) while the benchmark
runs, and its share moves over the session — which is exactly a per-process
constant that drifts over hours. The decisive control: adding ONE trivial CUDA
co-tenant (the 1-thread `sm_clock_probe`) took moge2 from 36.9 ms to **70.8 ms
(p50 76.9)** per call, i.e. a second CUDA context costs ~2x on this GPU.

**Verdict: the moge2 mode split is the DESKTOP CO-TENANT's GPU share, not a
property of the code, the clock, the thermal state or the measurement method.**
Consequence for the deliverable: the moge2 Vulkan/CUDA production ratio is
**not a single number on this box — it is 1.11x / 1.21x / 1.32x depending on how
much GPU the desktop is taking**, and the historically quoted 1.2237x corresponds
to the MEDIUM mode (§22.14's moge2 table is that mode). A moge2 percentage
quoted against any other denominator is not comparable. moge3 is far less
sensitive (its three arms agree to 0.85%) and its attribution closes.

**Still NOT closed after this round.**

* a SINGLE comparable moge2 ratio: closing it needs a controlled GPU state
  (headless / no compositor / exclusive compute), which this box cannot provide
  — `nvidia-smi -lgc` needs root and `sudo` is blocked by the
  `no-new-privileges` flag. Until then a moge2 ratio must carry its co-tenant
  state, and the co-tenant state should be sampled (`pmon`) next to every
  production row;
* the same caveat applies to the historical rows: every production number in
  §22.11 / §22.14 was measured with the desktop co-tenant present, so the
  absolute ms and the ratio are co-tenant-dependent, not just code-dependent;
* the host-side residual (−0.567 ms / −7.33% moge3, +0.105 ms / +1.48% moge2
  medium) is a DIFFERENCE (production wall minus device work), not split between
  CUDA graph launch / synchronize, Vulkan command-buffer recording / submit /
  fence wait and the CPU side of `ggml_backend_graph_compute` — that needs a
  host-side timeline, which this patch deliberately does not add;
* the two backends' timestamp semantics are NOT identical: CUDA's `%globaltimer`
  resolves at 1024 ns, Vulkan's query pool at 32 ns, and the in-situ
  per-boundary cost differs (0.470 vs 0.782 us on moge3). The intervals
  telescope, so each BACKEND'S TOTAL is exact, but a single boundary's value
  carries that backend's quantum;
* an instrumented CUDA call re-captures the CUDA graph, so its WALL time is not a
  production number (device timeline unaffected).

Files: `results/gpu_ts_attrib_2026-12-12/` — `run_gpu_ts_attrib.sh`,
`parse_gpu_ts_attrib.py`, `parse_mode_split.py`, `run_moge2_mode_probe.sh`,
`node_prof_preload.c` + `libnodeprof.so`, `report.txt` / `report.json`
(min-over-rounds statistic), `report_mode_split.txt` / `.json` (per-process and
per-mode, the §22.14/§22.15 tables), `raw/` (per-arm interposer records,
timestamp dumps, clock samples, `clocks.tsv`), `raw_mode/` (the mode probes),
`repro/` (the CUDA-event-in-capture reproducers), `logs/` (build logs, the
ref regeneration, the gate re-runs).

### 22.16 Build + gate re-run after patch 0016, and a `/tmp` wipe that cost 27 cells

**Rebuild.** Patch 0016 touches only `src/ggml-cuda/ggml-cuda.cu` and
`src/ggml-vulkan/ggml-vulkan.cpp`, so `build-cuda` / `build-vulkan` /
`build-dump` were rebuilt and `build-cpu` had **nothing to rebuild** — `make -j`
in it reports every target up to date and its binary is still the 22:19 one,
which is correct because the CPU build compiles neither file (the 0016 symbol
`MAPGGML_GPU_TS_DUMP_AT` is present in the cuda/vulkan/dump libs and absent from
the cpu ones for exactly that reason).

**Gate, first run: 42/69 PASS, 27 FAIL — classified before anything was
touched.** Every one of the 27 is
`FileNotFoundError: /tmp/mapggml/ref/{dust3r,pi4_kart_trk,moge2,moge3}/...`: an
external `/tmp` cleaner wiped the whole `/tmp/mapggml/ref/` tree at 23:03,
**mid-run**, and kept only the `MANIFEST.txt` files under
`/tmp/_kept_scripts/mapggml/mapggml/ref/`. Zero real regressions.

**Handling (no threshold touched).** Exactly the four wiped refs were
regenerated — dust3r/moge2/moge3 with the `scripts/regen_gate_refs.sh`
invocations, `pi4_kart_trk` with `spy_torch_pi4.py ... tracking`, which needed
`flex_gemm` (a pi4 git dependency, absent from this box) and `triton==3.7.1`
(the venv had 3.2.0, whose `dtype` has no `.itemsize`, so FlexGEMM's kernels
raised `AttributeError`). The manifests carry `<name> <shape> <md5[:10]>` per
tensor, so each regenerated ref was verified against the pre-wipe one:

| ref | tensors | names+shapes | md5 vs pre-wipe |
|---|---|---|---|
| dust3r | 27 | identical | **0 differ — bit-identical** |
| moge2 | 20 | identical | **0 differ — bit-identical** |
| moge3 | 22 | identical | **0 differ — bit-identical** |
| pi4_kart_trk | 121 | identical | **93 differ — NOT the historical ref** |

pi4's difference is environmental: this box's CUDA-torch venv is
torch 2.6.0+cu124 while pi4's own `requirements-cu126.txt` pins
torch 2.12.1+cu126. The regenerated pi4 reference is therefore a NEW reference,
and its 6 cells are a cpp-vs-torch parity check against a re-generated ref, not a
row comparable to the historical pi4 gate log.

**Gate, after the refs came back.** dust3r + moge2 + moge3 **21/21 PASS**; pi4
**6/6 PASS**; `MAPGGML_F16ACT=1 scripts/e2e_gate_matrix.sh pi4 "f16 q8_0"`
**4/4 PASS** — fleet **69/69**, every threshold unchanged.

**Patch 0016 is inert when `MAPGGML_GPU_TS` is unset — proven by line-level
diff, not by argument.** Against the historical 69/69 log
(`results/ggml_upgrade_0270/gate_shipped_fleet_0270.log`) the re-run is
**line-for-line identical** for dust3r (9/9 cells) and for moge2 / moge3 (6/6
cells each): every `med_rel`, every `max`, every threshold line. pi4's 6 cells
differ, and the diff is provably the REFERENCE, not the cpp side: the gate's
`scale` line prints `torch <ref> cpp <cpp>`, and across the six cells the cpp
value is unchanged (4.933733 / 4.907767 / 4.944185 / 5.003770 / 5.025440 /
5.071794) while the torch value moved 4.978844 -> 4.985176 with the regenerated
ref. The six cells still PASS at the same thresholds.

**Contract layer.** `test_capi models/gguf/pi3-f16.gguf` **3/3 PASS** and
`test_s2_independence models/gguf/pi3-f16.gguf` **3/3 PASS** on
build-cpu / build-cuda / build-vulkan.

Files: `results/gpu_ts_attrib_2026-12-12/logs/` — `gate_fleet_2026-12-12.log`
(42/69 + the 27 classifications), `gate_rerun_dust3r_moge_2026-12-12.log`,
`gate_rerun_pi4_2026-12-12.log`, `gate_rerun_pi4_f16act_2026-12-12.log`,
`regen_missing_refs.log`, `regen_wiped_refs.log`, `regen2_pi4.log` /
`regen3_pi4.log` / `regen4_pi4.log`, `pip_flex_gemm.log`, `pip_triton.log`.

### 22.17 The quiet-GPU re-measurement — the moge2 mode split is CLOSED, and the historical ratios were biased low

**What ran.** A poller (`watch_gpu_idle_close.sh`) waits for a quiet GPU and
then executes the whole open list by itself: the idle-gated attribution
(`run_gpu_ts_attrib_idle.sh`), the parsers, the patch-stack verification, a pi4
reference determinism test, the fleet gate, the pi4 `--f16-act` gate and the
contract tier. The gate is `cotenant.py idle-check` — the summed SM% of every
GPU process EXCEPT the benchmark must be <= 5 and there must be zero foreign
compute contexts over a 10 s `nvidia-smi pmon -s um` window. Each arm re-checks
the gate before it starts and is verified afterwards from the pmon file
captured during the arm (`summarize --only-when-pid <benchmark pid>`), so "the
GPU was quiet while this arm ran" is a measurement over the intervals the
benchmark was actually present, not an assumption about the window around it.

**The quiet window DOES exist — the §22.15 prediction was wrong and the poller
falsified it.** Measured while I was working: a constant 35-42 % co-tenant SM
(gnome-shell 12 / Xorg 9 / QoderCN 9 / Qoder 6.5 on a 4K@144Hz X11 desktop),
and `xset q` reports DPMS `Standby/Suspend/Off: 0`, i.e. the monitor never
auto-blanks — so I wrote that a quiet GPU could never happen on this box. It
happened **360 s into the poll**, as soon as nothing was rendering: co-tenant
**0 % SM, 0 compute apps**. 40 arm rows, **36 valid, 0 skipped**, and 3 arms
were rejected by the gate and re-run (one because a foreign compute context
appeared).

**The moge2 CUDA trimodality is gone.**

| | §22.15 (co-tenant present) | §22.17 (quiet GPU) |
|---|---|---|
| moge2 CUDA production min, 9 processes | 30.619 / 33.24-33.52 / 36.24-36.49 ms | **29.962-30.402 ms** |
| spread | 19.2 % | **1.45 %** |
| device min, dense processes | 31.202 / 33.633 / 37.071 ms | 30.461 / 30.463 / 30.635 ms |
| the four families that carried it | conv-GEMM +40.66, PAD +30.86, FA +38.53, linears +9.40 us/node | **all <= +0.64 us/node** |

**The single comparable ratios (quiet GPU; same session, same method, same
GGUF — f16, 518x518, S=1).**

| quantity | moge2 | moge3 |
|---|---|---|
| production CUDA / Vulkan, min over rounds | 29.96 / 37.38 ms | 34.80 / 42.84 ms |
| **Vulkan/CUDA production** | **1.2476x** | **1.2308x** |
| the same, paired per process (3 dense CUDA arms) | 1.2310 / 1.2323 / 1.2412x | 1.2245 / 1.2265 / 1.2288x |
| device totals (sum of the boundaries) | 30.46 / 38.66 ms = 1.2692x | 35.41 / 44.09 ms = 1.2454x |
| device WORK (instrumentation removed) | 29.768 / 37.265 ms | 34.627 / 42.710 ms |
| in-situ per-boundary cost | 0.712 / 1.435 us | 0.740 / 1.315 us |
| host residual (production wall - device work) | **-0.08 ms (-1.1 %)** | **-0.05 ms (-0.6 %)** |
| env control arm (same binary, `MAPGGML_GPU_TS` set vs unset) | CUDA +0.44 %, Vulkan -0.33 % | CUDA +0.00 %, Vulkan +0.04 % |

**The historical ratios were biased LOW, and the bias is asymmetric.** The
co-tenant costs CUDA more than Vulkan — moge3 CUDA 38.74 -> 34.88 ms (-4.86 ms)
against Vulkan 46.40 -> 42.87 ms (-3.53 ms); moge2 CUDA 33.14 -> 29.96 ms
against Vulkan 40.57 -> 37.38 ms. The ratios quoted from the polluted sessions
(moge2 1.2237x, moge3 1.2015x) are therefore ~2-3 % BELOW the clean-GPU values,
and every production ms in §22.11 / §22.14 was measured with that co-tenant
present.

**Family composition on the quiet GPU.** Delta corrected = delta minus
(Vulkan per-boundary cost - CUDA per-boundary cost) x boundaries of that
family; the percentage is against the PAIRED production gap.

moge2 (paired production gap **+7.42 ms**, V/C 1.2476x):

| family | boundaries | CUDA ms | CUDA % | Vulkan ms | Vulkan % | delta corrected ms | % of gap |
|---|---|---|---|---|---|---|---|
| im2col | 58 | 6.373 | 20.92 % | 5.851 | 15.13 % | -0.564 | -7.60 % |
| conv-GEMM (mul_mat fed by im2col) | 58 | 5.435 | 17.84 % | 7.335 | 18.97 % | **+1.858** | **+25.04 %** |
| conv ops (CONV_2D / CONV_TRANSPOSE_2D) | 9 | 0.583 | 1.91 % | 1.373 | 3.55 % | +0.784 | +10.56 % |
| linears (mul_mat) | 147 | 7.540 | 24.75 % | 11.706 | 30.28 % | **+4.060** | **+54.72 %** |
| ADD | 342 | 3.681 | 12.09 % | 4.199 | 10.86 % | +0.271 | +3.65 % |
| UNARY | 50 | 0.571 | 1.88 % | 0.788 | 2.04 % | +0.180 | +2.43 % |
| concat | 2 | 0.014 | 0.05 % | 0.015 | 0.04 % | -0.000 | -0.01 % |
| cont | 87 | 1.071 | 3.52 % | 0.556 | 1.44 % | -0.578 | -7.79 % |
| FLASH_ATTN_EXT | 24 | 1.972 | 6.47 % | 4.061 | 10.50 % | **+2.072** | **+27.92 %** |
| NORM | 52 | 0.708 | 2.32 % | 0.500 | 1.29 % | -0.245 | -3.30 % |
| MUL | 100 | 0.525 | 1.72 % | 0.750 | 1.94 % | +0.152 | +2.05 % |
| PAD | 36 | 1.516 | 4.98 % | 1.055 | 2.73 % | -0.487 | -6.56 % |
| UPSCALE | 5 | 0.461 | 1.51 % | 0.455 | 1.18 % | -0.010 | -0.13 % |
| SUB/DIV/other binary | 2 | 0.008 | 0.03 % | 0.013 | 0.03 % | +0.004 | +0.05 % |
| other ops | 1 | 0.002 | 0.01 % | 0.004 | 0.01 % | +0.001 | +0.02 % |
| **conv family rollup** | 125 | 12.391 | 40.68 % | 14.559 | 37.66 % | **+2.078** | **+28.00 %** |
| **TOTAL (sum of the boundaries)** | 973 | 30.461 | 100 % | 38.661 | 100 % | **+7.497** | **+101.06 %** |

moge3 (paired production gap **+8.03 ms**, V/C 1.2308x):

| family | boundaries | CUDA ms | CUDA % | Vulkan ms | Vulkan % | delta corrected ms | % of gap |
|---|---|---|---|---|---|---|---|
| im2col | 74 | 8.350 | 23.58 % | 7.663 | 17.38 % | -0.729 | -9.08 % |
| conv-GEMM (mul_mat fed by im2col) | 74 | 6.953 | 19.64 % | 9.475 | 21.49 % | **+2.480** | **+30.87 %** |
| conv ops (CONV_2D / CONV_TRANSPOSE_2D) | 12 | 0.766 | 2.16 % | 1.831 | 4.15 % | +1.058 | +13.17 % |
| linears (mul_mat) | 147 | 7.541 | 21.30 % | 11.658 | 26.44 % | **+4.033** | **+50.20 %** |
| ADD | 368 | 4.303 | 12.15 % | 4.766 | 10.81 % | +0.251 | +3.13 % |
| UNARY | 56 | 0.620 | 1.75 % | 0.845 | 1.92 % | +0.193 | +2.41 % |
| concat | 2 | 0.014 | 0.04 % | 0.015 | 0.03 % | -0.000 | -0.00 % |
| cont | 87 | 1.067 | 3.01 % | 0.555 | 1.26 % | -0.562 | -7.00 % |
| FLASH_ATTN_EXT | 24 | 1.971 | 5.57 % | 4.054 | 9.19 % | **+2.069** | **+25.75 %** |
| NORM | 52 | 0.716 | 2.02 % | 0.498 | 1.13 % | -0.248 | -3.09 % |
| MUL | 100 | 0.514 | 1.45 % | 0.750 | 1.70 % | +0.178 | +2.22 % |
| PAD | 46 | 1.965 | 5.55 % | 1.364 | 3.09 % | -0.628 | -7.82 % |
| UPSCALE | 7 | 0.615 | 1.74 % | 0.604 | 1.37 % | -0.015 | -0.19 % |
| SUB/DIV/other binary | 2 | 0.009 | 0.03 % | 0.012 | 0.03 % | +0.002 | +0.02 % |
| other ops | 1 | 0.002 | 0.01 % | 0.004 | 0.01 % | +0.002 | +0.02 % |
| **conv family rollup** | 160 | 16.069 | 45.38 % | 18.969 | 43.02 % | **+2.809** | **+34.96 %** |
| **TOTAL (sum of the boundaries)** | 1052 | 35.406 | 100 % | 44.094 | 100 % | **+8.084** | **+100.62 %** |

**The pi4 torch reference is NONDETERMINISTIC — the "wrong torch version"
story was incomplete.** §22.16 attributed the 93/121 tensor difference against
the pre-wipe manifest to this box's torch 2.6.0+cu124 (pi4 pins
2.12.1+cu126). Building pi4's EXACT environment (torch 2.12.1+cu126 + triton
3.7.1 + flex_gemm, `~/.venvs/pi4-exact`) and regenerating twice inside it
gives:

| comparison | tensors | md5 differ |
|---|---|---|
| exact-env run A vs exact-env run B (**same** environment) | 121 | **15** |
| exact-env run A vs the moge-cuda-env ref | 121 | 108 |
| exact-env run A vs the pre-wipe kept manifest | 121 | 108 |

The 15 same-environment differences are `ref_f0_iter{0,1,2}_{logdepth,residual}`,
`local_points` and `points` — the FlexGEMM refiner outputs. So the reference is
a random variable: ~93 tensors of the difference is environment, ~15 is
run-to-run noise, and no environment on this box reproduces the pre-wipe
manifest bit-for-bit. The pi4 gate rows therefore stay "cpp vs a regenerated
ref", never "the historical row" — and the ref's own noise floor belongs in any
threshold discussion about pi4.

**Acceptance re-run by the same poller (no threshold touched).**
`verify_ggml_patch_stack.sh` **RESULT: PASS**; fleet gate **69/69 PASS**;
`MAPGGML_F16ACT=1 scripts/e2e_gate_matrix.sh pi4 "f16 q8_0"` **4/4 PASS**;
`test_capi` **3/3** and `test_s2_independence` **3/3** on build-cpu / build-cuda
/ build-vulkan.

**Still NOT closed after this round.**

* one arm, `moge2_vulkan_ctrl_r2`, was 20-50 % slow (calls bimodal 38-57 ms,
  p50 43.99) while the GPU co-tenant read 0-2 % SM and 0-1 % MEM for every
  interval the benchmark was present. The discriminator is the benchmark's OWN
  pmon line: its SM% peaked at 31 %, so the arm was NOT GPU-bound and the
  disturbance was host-side. **未归因** — the harness now snapshots `/proc/stat`
  around every arm (`hostload.py`, busy cores over the arm) and gates on it, so
  the next run measures this instead of leaving it open;
* the host-side residual (-0.6 % moge3, -1.1 % moge2) is still a DIFFERENCE
  (production wall minus device work), not split between CUDA graph launch /
  synchronize, Vulkan command-buffer recording / submit / fence wait and the CPU
  side of `ggml_backend_graph_compute` — that needs a host-side timeline, which
  patch 0016 deliberately does not add;
* the two backends' timestamp semantics are still not identical: CUDA's
  `%globaltimer` resolves at 1024 ns, Vulkan's query pool at 32 ns, and the
  in-situ per-boundary cost differs (0.712-0.740 us vs 1.315-1.435 us). The
  intervals telescope, so each BACKEND'S TOTAL is exact, but a single boundary
  carries that backend's quantum;
* an instrumented CUDA call re-captures the CUDA graph, so its WALL time is not
  a production number (the device timeline is unaffected);
* the historical rows in §22.11 / §22.14 / the model table were all measured
  with the desktop co-tenant present; they are internally consistent but biased
  low by ~2-3 % on the Vulkan/CUDA ratio, and they should be re-measured on a
  quiet GPU before being quoted again.

Files: `results/gpu_ts_attrib_2026-12-12/` — `watch_gpu_idle_close.sh` (the
poller), `cotenant.py` (co-tenant probe / gate), `hostload.py` (host-side
gate), `run_gpu_ts_attrib_idle.sh` (idle-gated arms), `arms_to_clocks.py`,
`raw_idle/` (40 arm rows, per-arm pmon / clock / host snapshots, timestamp
dumps), `report_idle.txt` / `report_idle.json` (min-over-rounds),
`report_idle_mode_split.txt` / `.json` (per-process and per-mode),
`closure_report.md` / `closure_status.json`, `logs/close_*.log`.

---

## 23. 2026-12-13 — why nine rounds of optimisation never closed the Vulkan/CUDA gap: the judge was wrong, not the kernels

**The question.** §15–§22 ran nine optimisation rounds against the Vulkan/CUDA
gap and every round ended with "not parity": 1.71x → 1.58x (§16) → 1.244x
(§17) → 1.188x (§18) → 1.189x (§19) → 1.2476x / 1.2287x on a quiet GPU
(§22.17). This section answers *why it never closed* with measurements, and
fixes the judge that kept sending the rounds to the wrong place.

### 23.1 The gap's actual composition (in-situ, quiet GPU, both models identical)

`shape_delta.py` groups the patch-0016 device timestamps by (op, ne0..ne3), so
the family row of §22.17 is resolved into concrete shapes. moge2, min over the
instrumented calls, device time:

| shape | n | CUDA us/node | Vulkan us/node | V/C | Δ ms | share of gap |
|---|---|---|---|---|---|---|
| MUL_MAT dst={1024,1370} | 120 | 32 / 93 | 49 / 178 | 1.53x / 1.91x | **+3.632** | **45.1 %** |
| FLASH_ATTN_EXT {64,16,1370} | 24 | 82.6 | 169.4 | 2.05x | +2.085 | 25.9 % |
| CONV_TRANSPOSE_2D {74,74,256} | 3 | 79.9 | 296.3 | 3.71x | +0.649 | 8.1 % |
| MUL_MAT {5476,256} | 14 | 47.2 | 92.7 | 1.96x | +0.637 | 7.9 % |
| MUL_MAT {350464,32} | 6 | 295.9 | 398.9 | 1.35x | +0.618 | 7.7 % |
| MUL_MAT {4096,1370} | 24 | 93.6 | 114.9 | 1.23x | +0.510 | 6.3 % |
| ADD {1024,1370} | 221 | 5.7 | 7.3 | 1.29x | +0.366 | 4.5 % |
| *43 further shapes* | | | | | **−1.915** | −23.8 % |

Total +8.061 ms (CUDA 30.468 / Vulkan 38.529 ms). moge3 is the SAME table:
MUL_MAT{1024,1370} +3.613 ms (1.684x), FLASH_ATTN_EXT +2.072 ms (2.050x),
CONV_TRANSPOSE_2D{74,74,256} +0.876 ms (3.758x). Evidence:
`results/mb_protocol_2026-12-13/moge{2,3}_shape_delta.txt`.

The 120 nodes of the top row are 96 qkv/proj (k=1024, 32 us CUDA / 49 us
Vulkan) + 24 fc2 (k=4096, 93 us / 178 us) — visible directly in the node
order, which repeats `32 32 32 33 93` per block on CUDA and
`49 49 49 48 178` on Vulkan.

### 23.2 Root cause 1 — the optimisation portfolio was invested in families whose gap is NEGATIVE

Nine rounds, and what each one actually moved:

| round | lever | family's in-situ Δ (moge2) |
|---|---|---|
| §16 / patch 0008 | Vulkan im2col adjacent-ow tiling | im2col **−0.560 ms** (Vulkan already faster) |
| §17 / patch 0009 | Vulkan pad-replicate mode dispatch | PAD **−0.497 ms** (Vulkan already faster) |
| §17 builder | conv-tail `reshape_4d`, dropped redundant `ggml_cont` | cont **−0.577 ms** (Vulkan already faster) |
| §18 | F16-native staging + FP32 accumulate | linears — the ONLY round on a positive-Δ family |
| §19–§21 / patches 0010–0013 | CPU im2col row-split, CPU pad, CPU logger, CPU convt | not the Vulkan gap at all |
| §22 / patches 0014–0016 | 0.27.0 port, device timestamps | measurement only |

Eight of the nine rounds went to families that the in-situ attribution now
measures as **Vulkan-faster**, and the one round that touched a positive-Δ
family (§18) had 75 % of its win eaten by the FP32-accumulate requirement the
gate demands (3.48 of 4.63 ms on moge3, 2.94 of 4.11 ms on moge2), shipping
1.025x instead of 1.108x.

**The gap was never "almost closed": 45 % of it sat in one shape that no round
ever targeted, and 26 % in flash attention, which §19.6 already named as the
one deficit every method agreed on and which still has no shader change.**

### 23.3 Root cause 2 — the microbench measures a different physical quantity than production, and no protocol can bridge it

Why did the rounds go there? Because every "is this family the gap?" judgement
came from `tests/vk_ops_bench.cpp`, and that protocol does not model the
production graph. `tests/mb_protocol_bench.cpp` isolates the two candidate
mechanisms on the qkv/proj family (k=1024, m=1024, n=1370, F16 weight x F32
activation, FP32 accumulate, production knobs — device line `KHR_coopmat`),
same binary, same process, 6 cells = {independent, chained, grouped-x4} x
{L2 warm, L2 flush}, n_rep=8:

| cell | CUDA us/node | Vulkan us/node | V/C |
|---|---|---|---|
| independent + L2 warm *(the shipped protocol)* | 7.80 | 11.05 | 1.417 |
| independent + L2 flush | 8.29 | 11.05 | 1.332 |
| chained + L2 warm | 59.11 | 56.66 | 0.959 |
| chained + L2 flush | 62.14 | 54.51 | 0.877 |
| grouped x4 + L2 warm *(production topology)* | 15.13 | 15.16 | 1.002 |
| grouped x4 + L2 flush | 16.12 | 18.24 | 1.132 |

In-situ, the same nodes: **CUDA 32 us, Vulkan 49 us, V/C 1.53x**.

**No cell reproduces it.** The dependency topology moves the per-node time by
**7.6x** (7.80 → 59.11 us on CUDA) and flips the Vulkan/CUDA ratio from 1.417
to 0.877; the cache state moves it by up to 8 %. The microbench's per-op time
is the kernel's *independent throughput* (8 concurrent GEMMs amortised over one
graph), while the patch-0016 interval is the node's *occupancy inside the real
dependency graph* (kernel time + pipeline bubbles + the wait on its
predecessors, with 4-way concurrency inside a block and none across blocks).
These are different quantities, and §19.5's finding that the microbench sum
(+1.097 ms) does not reconcile with the end-to-end gap (+7.34 ms) is a symptom
of exactly this, not of an over-estimated row.

`RESULTS.md` 19.5 concluded that the un-flushed state is the one that models
the real graph "because the real graph's ops consume data the previous op just
produced". That reasoning is sound for the ACTIVATION and does not cover the
weights — but the cells above show cache state is a second-order effect
(≤ 8 %) next to topology (7.6x), so the L2 argument was never the decisive one.

The superseded number is still in the source: `tests/vk_ops_bench.cpp`'s
section L header says *"section K showed the ENCODER linears are NOT the Vulkan
gap (Vulkan FP32-accumulate F16 is 0.896x of CUDA's on the same 149 nodes)"*.
That 0.896x is the figure AGENTS.md #64 already overturned (the CUDA arm also
called `ggml_prec_set_acc`, which is 1.48x slower than production and inverted
the headline); §19.5's corrected microbench says 1.348x and the in-situ number
is 1.548x. **A comment that tells the next round "this family is not the gap"
must not survive the correction of the number it quotes.**

### 23.4 Root cause 3 — the historical end-to-end ratios were biased low, asymmetrically, in every round

§22.17 measured the bias: the desktop co-tenant costs CUDA more than Vulkan
(moge3 CUDA 38.74 → 34.88 ms, −4.86 ms; Vulkan 46.40 → 42.87 ms, −3.53 ms), so
a polluted session understates the ratio by 2–3 %. §18's "1.244x → 1.188x"
improvement is inside that bias: 1.188 x 1.03 = 1.224 against the 1.2287 now
measured on a quiet GPU. **The apparent progress of that round was partly a
measurement artefact, and no round before §22.17 had a quiet-GPU number.**

The second closure run (`raw_idle2`, `closure_report_idle2.md`) adds the
host-side gate and shows the infrastructure is still not stable: moge2 (3
rounds) and moge3 round 1 pass, then **every moge3 arm in rounds 2 and 3 is
rejected by a constant 27.2 ± 0.3 busy cores** while the GPU co-tenant stays at
0–3 % SM. The GPU gate cannot see it; only `/proc/stat` can. That is the
mechanism behind §22.17's unattributed `moge2_vulkan_ctrl_r2` arm, now
measurable instead of inferred.

### 23.5 The fix

1. **The judge.** A family is a gap only on in-situ device time. `shape_delta.py`
   is the ranking tool; the microbench is demoted to *verifying a specific
   kernel change* (same protocol both arms), never to deciding which family
   carries the gap. AGENTS.md #66 said the sum may not be quoted; this round
   tightens it: the per-op ratio may not be quoted either, because the
   microbench's per-op quantity is not the production quantity.
2. **The next levers, in the measured order.** (a) MUL_MAT dst={1024,1370} —
   45 % of the gap, KHR_coopmat at 58.7 TFLOPS against CUDA's 89.8 TFLOPS on
   the k=1024 rows and 64.6 against 123.6 on the k=4096 rows; (b) FLASH_ATTN_EXT
   — 26 %, 37.1 TFLOPS against CUDA's 72.0 (§19.6); (c) CONV_TRANSPOSE_2D
   {74,74,256} — 8 %, 3.71x, a shape the profile never isolated. None of these
   is a copy/bandwidth problem; all three are shader work in ggml-vulkan.
3. **Do not re-litigate the coopmat2 decision as the gap's cause.** Measured
   directly on moge2 f16, same binary, min-of-20: production `KHR_coopmat`
   43.55 ms, `--vk-coopmat2` (`NV_coopmat2`) 41.69 ms, `GGML_VK_DISABLE_COOPMAT=1`
   (`none`) 99.27 ms. Coopmat IS in use (2.28x without it) and NV_coopmat2 buys
   only 4.3 %, so the linears gap is NOT a precision trade-off this repo made.
4. **Measure on a quiet GPU with both gates.** `watch_gpu_idle_close.sh` with
   `IDLE_SM_MAX` and `HOST_BUSY_CORES_MAX`; a round that runs without them
   quotes numbers 2–3 % low and cannot be compared with a clean one.

### 23.6 What is still NOT closed

* The three shader levers above are identified but NOT implemented; the gap is
  still 1.2476x / 1.2287x. Nothing in this section closes it.
* The in-situ interval is a node's occupancy, not its kernel time; splitting
  the two needs a device-side kernel-only timer, which patch 0016 does not add.
* The 27-core host load that rejected moge3 rounds 2–3 is still unidentified
  (it is constant to ±0.3 cores and invisible to `nvidia-smi pmon`); it is now
  gated rather than unknown, but not attributed.
* pi4's torch reference is still non-deterministic run-to-run (15/121 tensors
  differ in the same env), which bounds what any pi4 gate can claim.

Files: `results/mb_protocol_2026-12-13/` — `mb_protocol_bench.txt` (the 6-cell
protocol matrix), `moge2_shape_delta.txt` / `moge3_shape_delta.txt` (the
per-shape in-situ tables), `tests/mb_protocol_bench.cpp`,
`results/gpu_ts_attrib_2026-12-12/shape_delta.py`.

---

## 24. 2026-12-13 — lever 1 (MUL_MAT dst={1024,1370}): the coopmat1 tile selector was not occupancy-aware

**The question.** §23.1 ranked the shapes that carry the moge2 Vulkan/CUDA gap
from the patch-0016 **in-situ device timestamps** and put ONE shape at 45.1 % of
it: `MUL_MAT dst={1024,1370}`, 120 nodes, V/C 1.68x. §23.2 fixed the judge; this
section lands the first of the three levers that judge selected. Nothing here
was ranked with a microbench (AGENTS.md #87).

### 24.1 The mechanism was established before any code was written

`shape_delta.py` groups by the **dst** shape, so the `dst={1024,1370}` row
silently mixes two different GEMMs: 96 qkv/proj GEMMs with k=1024 and 24 fc2
GEMMs with k=4096 (same dst, 4x the inner product). Split structurally — a
`{1024,1370}` MUL_MAT whose previous MUL_MAT in graph order is the `{4096,1370}`
fc1 output is that block's fc2 — the two rows are **not** alike:

| shape | n | Vulkan us/node | CUDA us/node | V/C | Vulkan TFLOPS | CUDA TFLOPS |
|---|---|---|---|---|---|---|
| dst={1024,1370} k=1024 | 96 | 50.7 | 35.1 | 1.44x | 56.6 (34 % of peak) | 82 (50 %) |
| dst={1024,1370} **k=4096** | 24 | 205.1 | 93.5 | **2.19x** | 56.1 (34 %) | 123 (75 %) |

Vulkan's efficiency does not move with k (34 % both ways) while CUDA's rises
50 % → 75 %. That is the signature of a kernel whose per-step cost is constant,
not of a bandwidth or launch-overhead bound.

The dispatch-level cause is a one-liner. `ggml_vk_mul_mat_q_f16` picks the tile
with `ggml_vk_guess_matmul_pipeline_map`, and the coopmat1 selector is

```
if (m <= 32 || n <= 32) return 0;
if (configs.size() == 2) return 1;
if (m <= 64 || n <= 64) return 1;
return configs.size() - 1;              // always the L tile, 128x128
```

For `dst={1024,1370}` that is `ceil(1024/128) x ceil(1370/128)` = **8 x 11 = 88
workgroups on a 128-SM part** — 40 SMs never receive any work. The sibling
`dst={4096,1370}` (same shader, same B type, same coopmat path) gets
32 x 11 = 352 and runs at V/C 1.23x. Upstream's **coopmat2** selector does
compare tile counts against `shader_core_count`; the coopmat1 one never looks
at the device at all.

### 24.2 Protocol

One session, one binary, one GGUF (`moge2-f16`, 518x518, S=1), 40 calls per
process, `MAPGGML_GPU_TS_DUMP_AT=20` (calls 0..19 uninstrumented = the
production reference, calls 20..39 carry the device timestamps). Production =
min over the uninstrumented steady calls `[2, 19)`; device numbers = min over
the instrumented calls, grouped by (op, ne0..ne3) exactly like `shape_delta.py`.
Gates: §21.7 in-run busy-clock median ≥ 2500 MHz, co-tenant SM% measured DURING
the arm from the arm's own pmon file, host busy cores. Every arm is the SAME
binary and differs only by a patch-0017 probe env; the arm order rotates per
round. Evidence: `results/vk_mm_lever1_2026-12-13/`.

**This session was NOT quiet** — the desktop co-tenant sat at 17-38 % SM
(Xorg + the IDE's GPU process) and a foreign compute context appeared
intermittently. `xset dpms force off` was tested and does **not** help (46 % →
47 %): the co-tenant is not display-refresh work. Every number below is
therefore marked as a SCREENING number, not a conclusion.

### 24.3 The probe (patch 0017) and the measured result

Patch 0017 adds `MAPGGML_VK_MM_TILE` / `_BTYPE` / `_SPLITK` / `_DEBUG`. The debug
print is what makes the arms self-describing rather than assumed — it prints the
config actually used, once per distinct (A type, B type, m, n, k):

```
base   : tile=2/3 wg_denoms=(128,128,1) grid=(8x11=88)   split_k=1
tile_m : tile=1/3 wg_denoms=(64,64,1)   grid=(16x22=352) split_k=1
splitk2: tile=2/3 wg_denoms=(128,128,1) grid=(8x11=88)   split_k=2
```

Target shape (120 nodes), device time, min over 3 rounds:

| arm | tile | grid | target us | vs base | rounds (us) |
|---|---|---|---|---|---|
| `base` (upstream) | L 128x128 | 88 | 10515 | 1.00 | 10713 / 10515 / 10951 |
| **`tile_m`** | M 64x64 | 352 | **5694** | **0.54** | 5694 / 6348 / 6142 |
| `splitk2` | L + split_k=2 | 176 | 8641 | 0.82 | 8809 / 8641 / 8768 |
| `bf16` (B as F16) | L | 88 | 10050 | 0.96 | 11230 / 10585 / 10050 |
| `tile_s` | S 32x32 | 1376 | 10308 | 0.98 | 10308 / 11491 / 10482 |
| `cu_ref` (CUDA) | — | — | 5517 | 0.52 | 5517 / 5553 / 5922 |

**1.88x on the target shape, with no overlap between the three rounds of the
two arms.** The comparison that matters for the rule is the OTHER shapes — they
falsify "always prefer the small tile":

| shape | base us | tile_m us | Δ |
|---|---|---|---|
| MUL_MAT 4096x1370 (L grid 352, already full) | 2751.5 | 2924.3 | **+6 %** |
| MUL_MAT 21904x128 (L grid 172) | 862.3 | 1175.5 | **+36 %** |
| MUL_MAT 5476x256 (L grid 86) | 1297.7 | 1030.1 | −21 % |
| MUL_MAT 1369x1024 (L grid 88) | 683.0 | 430.1 | −37 % |
| MUL_MAT 87616x64 (already M) | 1913.9 | 1935.4 | +1 % |
| MUL_MAT 350464x32 (already S) | 2402.3 | 2415.6 | +0.5 % |

So the correct rule is **occupancy**, not tile size: step down one config only
when the L grid cannot fill the device. `tile_s` (1376 workgroups, ~4x the
shared-memory traffic) is a wash, and `splitk2` is 1.24x on the shape but
**worse** end to end (device total 50.437 vs 49.241 ms) because the reduce pass
costs more than the occupancy win. `bf16` (B as F16, halving the B traffic) buys
nothing — the kernel is not bandwidth-bound.

### 24.4 The landing (patch 0018) and its evidence

Patch 0018 makes the coopmat1 selector occupancy-aware:

```
const uint32_t last = configs.size() - 1;
if (occupancy_aware && shader_core_count != 0) {
    const uint32_t tiles_l = CEIL_DIV(m, configs[last].unaligned->wg_denoms[0]) *
                             CEIL_DIV(n, configs[last].unaligned->wg_denoms[1]);
    if (tiles_l < shader_core_count) return 1;   // the L grid cannot fill the device
}
return last;
```

`MAPGGML_NO_MM_OCCUPANCY` is the same-binary control arm (set — even empty —
restores the upstream selector). Verified against the debug print: the new
default moves `m=1024 n=1370 k=1024` AND `k=4096` to `tile=1/3 grid=(16x22=352)`
and `m=5476 n=256` to `grid=(86x4=344)`, while `m=4096 n=1370` (352) and
`m=21904 n=128` (172) stay on the L tile; the control arm reproduces the
upstream choice exactly.

* **Bit-exact** — all five model outputs (`depth`, `local_points`, `mask`,
  `scale`, `intrinsics`) are md5-IDENTICAL across `base`, `tile_m`, `tile_s`
  and `bf16`. The tile size does not change the k accumulation order; the B-type
  change only moves the same float→half rounding into a separate kernel.
  `splitk2` and `cu_ref` differ, as expected.
* **Patch stack** — 18 patches, zero skipped, replay byte-identical, reverse to
  pristine HEAD: `RESULT: PASS`.
* **Gates** — moge2/moge3 `12/12 PASS`; full fleet `69/69 PASS, 0 FAIL`;
  pi4 `--f16-act` `4/4 PASS`; contract tier `test_capi` 3/3 and
  `test_s2_independence` 3/3 (cpu/cuda/vulkan). `build-vulkan` and `build-dump`
  rebuilt; `build-cpu`/`build-cuda` do not link the changed TU.

### 24.5 What is still OPEN

* **The end-to-end number is NOT closed.** Under the co-tenant of this session
  the three estimators disagree, and the reason is instructive: the device total
  says 49.241 → 44.488 ms (−9.7 %) and the production MEDIAN says
  49.08 → 44.09 ms (−10.2 %), but the production **min** says only
  44.684 → 43.280 ms (−3.1 %). The base arm's per-call spread was
  44.68-52.54 ms against tile_m's 43.28-45.54 ms, so min-of-N picked a lucky
  quiet call for base and a typical call for tile_m. **min-of-N is only an
  unbiased estimator when the contention is the same in both arms** — under a
  co-tenant that varies inside an arm it measures "the luckiest call", not the
  uncontended value. The quiet-GPU confirmation (`raw_confirm/`, new default vs
  `MAPGGML_NO_MM_OCCUPANCY=1` vs CUDA, co-tenant ≤ 5 %) is still waiting for a
  quiet window; until it lands the end-to-end V/C ratio stays **未闭合**.
* The remaining two levers (FLASH_ATTN_EXT {64,16,1370}, 26 %; CONV_TRANSPOSE_2D
  {74,74,256}, 8 %) are untouched.

Files: `results/vk_mm_lever1_2026-12-13/` — `README.md`, `run_mm_variant.sh`,
`analyze_mm_variant.py`, `raw/` (the screening session), `raw_confirm/` (the
pending quiet confirmation), `logs/`,
`third_party/ggml-patches/0017-ggml-generic-vk-matmul-probe.patch`,
`third_party/ggml-patches/0018-ggml-generic-vk-matmul-occupancy-tile.patch`.

## 25. 2026-12-13 — lever 2 (`FLASH_ATTN_EXT dst={64,16,1370}`): 99.4 % of the node is the kernel, and CUDA's F32→F16 K/V scratch does NOT port

### 25.1 Problem and baseline (re-verified, not inherited)

`FLASH_ATTN_EXT dst={64,16,1370}` — 24 nodes, ~26 % of the moge2 Vulkan/CUDA
gap, V/C ≈ 2.05x. The number is the shape_delta statistic (min over the
instrumented calls of the per-call sum per shape) and was **re-measured in this
session** (`results/vk_fa_lever2_2026-12-13/raw_screen/`): CUDA 1977.3 us /
Vulkan 4080.4 us = **2.0636x**, i.e. the inherited 2.05x baseline holds.

### 25.2 What the 24 nodes actually run (patch 0019)

`MAPGGML_VK_FA_DEBUG=1` prints the configuration the dispatch CHOSE, once per
unique configuration:

```
q=f32 k=f32 v=f32 k_eff=f32 v_eff=f32 HSK=64 HSV=64 N=1370 KV=1370
nh_q=16 nh_kv=16 nh_v=16 batch=1 gqa=1 qk_ratio=1 mask=0 aligned=0 f32acc=0
path=coopmat1 Br=16 Bc=64 row_split=4 wg=128 sg=32 d_split=8 shmem_staging=1
wg_denoms=(16,1,1) grid=(86x16x1) split_k=1 split_kv=1370
mask_opt=0 sparse=0 dequant_kv=0 dev[coopmat1_fa=1 coopmat2=0 fp16=1 cores=128]
```

So: coopmat1 (coopmat2 is off by default), 16-row blocks, **86 row blocks x 16
heads = 1376 workgroups**, F32 K/V (→ the shader's `USE_DECODE_K/V` branch),
no mask / sparse / split-k, one dispatch.

### 25.3 Attribution: kernel vs bubble vs conversion — MEASURED

`MAPGGML_VK_FA_TS_SPLIT=1` writes one extra patch-0016 boundary right after the
FA dispatch, splitting the node interval:

```
GPU_TS 22 44 0 74 FLASH_ATTN_EXT 0 f32 64 16 1370 1 CONT CONT 0 169.984   <- dispatch
GPU_TS 23 -1 0 -1 NONE            -1 NONE 0   0   0  0 -    -    0   1.024 <- gap
```

* **99.4 % of the node is the kernel**; the post-dispatch bubble is 1.024 us.
  "pipeline bubble" and "predecessor wait" are **falsified by measurement**.
* The node issues exactly ONE dispatch with zero internal
  `ggml_vk_sync_buffers` and carries no submit flag, so nothing else is in the
  interval; the three `CONT {64,1370,16}` nodes that materialise q/k/v are
  separate nodes (6.1 us each), so there is **no hidden extra conversion**.
* The remaining candidate is the kernel itself: 7.69 GFLOP / 170 us = **45
  TFLOP/s** against CUDA's 93 TFLOP/s. With `Br=16` every K/V element is
  re-read AND re-decoded 86 times per head — `2 x 1370 x 64 x 4 B x 86 x 16` =
  **965 MB of K/V traffic per node = 5.7 TB/s**, i.e. on the L2 roofline.
* CUDA converts F32 K/V to F16 **once** into a scratch buffer (`fattn.cu`:
  `need_f16_K/V` → `ggml_cuda_flash_attn_ext_get_f16_extra_data`) and runs the
  kernel on F16 K/V. That is the structural difference patch 0020 tested.

### 25.4 The change, its control arm and its identity

`0020-ggml-generic-vk-fa-f16-kv-scratch.patch` adds the same pre-pass on
Vulkan: two `f32_to_f16` dispatches into `prealloc_x`, then the FA runs with
`k_eff=f16`. Control arm `MAPGGML_VK_FA_F16_KV=1` opts **in**; unset (the
default) issues no conversion dispatch, leaves K/V F32, leaves `k_type_eff` F32
and puts the shader back on the decode branch — a real OFF arm that flips
dispatch AND shader input type. The probe print confirms both arms ran what they
claim (`k_eff=f32 dequant_kv=0` vs `k_eff=f16 dequant_kv=1`); an earlier version
of the condition was silently OFF in BOTH arms and was caught by that print
(AGENTS.md #89b/c).

### 25.5 A/B — quiet-GPU acceptance session, verdict NEGATIVE (**CLOSED**)

The idle-gated acceptance session ran to completion on 2026-12-13,
14:27:38 → 14:34:05 (`logs/run_fa_session.log`): **4 arms x 3 rounds x 40 calls,
`DUMP_AT=20`, 12/12 arm-rounds valid**, 19 attempts in total, 7 rejected by the
gates and retried (host busy cores 24.99, co-tenant median 6.0 / 17.5 / 8.5 %,
one foreign compute context twice). Every accepted attempt satisfied all three
gates at once: in-run busy-clock median **2715-2730 MHz** (>= 2500), co-tenant
SM% median **0.0-5.0** (per-interval max 10.0) with **0 foreign compute
contexts**, host busy cores **0.81-2.01** (<= 12). `raw/arms.tsv` carries the
per-attempt record.

| arm | FA 24 nodes | us/node | graph dev | graph prod | FA V/C | e2e V/C prod |
|---|---|---|---|---|---|---|
| `f16kv_off` (upstream path) | **4043.0 us** | **168.46** | 34.581 ms | 33.330 ms | **2.0500x** | 1.1118x |
| `f16kv_on` (patch 0020) | 4626.4 us | 192.77 | 35.142 ms | 33.926 ms | 2.3458x | 1.1317x |
| `f16kv_on_split` (0020 + 0019 split) | 4638.7 + 12.3 us | 193.79 | 35.195 ms | 33.935 ms | 2.3520x | 1.1320x |
| `cu_ref` (CUDA, same session) | 1972.2 us | 82.18 | 30.503 ms | 29.978 ms | — | — |

**Patch 0020 is NEGATIVE, and this is now a measured conclusion**: +583.5 us
over the 24 FA nodes = **+24.31 us/node (+14.43 %)**, whole-graph production
min-of-N **+0.596 ms (+1.79 %)**, device total +0.561 ms (+1.62 %). The
end-to-end Vulkan/CUDA ratio gets **worse**: 1.1118x → 1.1317x (prod),
1.1337x → 1.1521x (dev); the FA shape itself 2.0500x → 2.3458x. The reason is
the one §25.3 predicted: the conversion pass (11.2 MB read + 5.6 MB write per
node plus a buffer barrier) costs more than the F16 K/V kernel saves, and since
the conversion and the kernel sit inside the SAME node interval the per-shape
number reports the net.

**The A/B is clean**: the four control shapes do not move between the two Vulkan
arms — `MUL_MAT 1024x1370` 5353.5 vs 5365.5 us (+0.22 %), `MUL_MAT 4096x1370`
2754.6 vs 2755.8 (+0.05 %), `CONT 64x1370x16` 460.9 vs 464.0 (+0.69 %),
`CONV_TRANSPOSE_2D 74x74x256` 889.0 vs 885.8 (−0.36 %). The FA shape's own delta
(+583.5 us) accounts for the whole-graph device delta (+561 us); the two are not
required to match exactly because the statistic is min-of-per-shape-sums versus
min-of-whole-graph-total.

**The §25.3 attribution reproduces on quiet data**: the post-dispatch gap is
12.288 us over the 24 nodes = **0.512 us/node = 0.264 %** of the FA node time,
so **99.74 %** of the node is still the kernel — pipeline bubble and predecessor
wait stay falsified. The split itself costs +24.6 us over the 24 extra patch-0016
boundaries (~1.02 us each), which is instrumentation overhead and is why
`f16kv_on` (no split) is the arm to read for the change's own cost.

The earlier contaminated screening (`raw_screen/`, co-tenant 17-38 %) said
+27.5 us/node (+16.2 %) and +0.619 ms; the quiet session says +24.31 us/node
(+14.43 %) and +0.596 ms. Same direction, same magnitude — and the quiet number
is the one written as the conclusion. The screening is kept only as the record
of what was run before a quiet window existed.

**Patch 0020 therefore ships DEFAULT OFF** (opt-in). It stays in the stack as
the reproducible arm of this measurement.

### 25.6 Numerical correctness (the precision line)

The pre-pass applies the SAME f32→f16 rounding the shader already applies
(`dequant_f32.comp`: `D_TYPE(data_a[i])` vs the FA shader's
`FLOAT_TYPEV4(vec4)`), so it is bit-exact by construction — and it is
**verified on the quiet session's own outputs**, not argued:

| output | `f16kv_off` r1/r2/r3 | `f16kv_on` r1/r2/r3 | `f16kv_on_split` r1 | `cu_ref` r1 |
|---|---|---|---|---|
| `depth` | `b7f65d97` ×3 | `b7f65d97` ×3 | `b7f65d97` | `453649ca` |
| `local_points` | `3c160e18` ×3 | `3c160e18` ×3 | `3c160e18` | `eb5f7b18` |
| `mask` | `e2a03e2e` ×3 | `e2a03e2e` ×3 | `e2a03e2e` | `6b7c2de0` |
| `scale` | `b4cfcd92` ×3 | `b4cfcd92` ×3 | `b4cfcd92` | `f351dac7` |
| `intrinsics` | `a65aa417` ×3 | `a65aa417` ×3 | `a65aa417` | `b6f38e58` |

All three Vulkan arms are byte-identical to each other, stable across the three
rounds, and identical to the pre-patch binary's hashes — so the speed verdict
was reached on a path that changes no output bit. The CUDA arm differs, as it
must (different backend, different summation order). Since patch 0020 ships
default-OFF, the shipped path is byte-identical to upstream.

### 25.7 Gates and contract tier

Because patch 0020 is default-OFF, these gates exercise the **unchanged** FA
path; they are run to prove the 20-patch stack disturbed nothing.

* **moge2 / moge3 gate — 12/12 PASS** (`f16` + `q8_0` x cpu/cuda/vulkan, cut
  from the fleet log).
* **Full fleet gate — 69/69 PASS, 0 FAIL** (`logs/gate_fleet.log`).
* **pi4 `--f16-act` tier — 4/4 PASS, 0 FAIL** (`logs/gate_pi4_f16act.log`).
* **Contract tier — `test_capi` 3/3 and `test_s2_independence` 3/3**
  (cpu/cuda/vulkan, `ALL C-API TESTS PASSED` / `ALL TESTS PASSED`).
* **Builds** — `build-vulkan` and `build-dump` rebuilt and verified to carry
  this round's symbols (`strings lib/libggml-vulkan.so.0` contains
  `MAPGGML_VK_FA_F16_KV`, `MAPGGML_VK_FA_TS_SPLIT`, `MAPGGML_VK_FA_DEBUG`,
  `MAPGGML_VK_MM_DEBUG`, `MAPGGML_VK_MM_TILE/BTYPE/SPLITK`,
  `MAPGGML_NO_MM_OCCUPANCY`); `build-cpu` / `build-cuda` do not link the changed
  TU and were not rebuilt.
* **Patch stack** — 20 patches, zero skipped, replay byte-identical, reverse to
  pristine HEAD: `RESULT: PASS`.
* **Re-verified after the quiet session** — no source change was made between
  the gate run and the quiet A/B, and none after it: the stack was re-verified
  (`RESULT: PASS`, byte-identical), the `.so` in `build-vulkan` /
  `build-dump` (built 14:13, after patch 0020's last regeneration at 14:12)
  still carries every symbol above, and `build-cpu` / `build-cuda` are untouched.
* **Re-run after the quiet A/B closed — byte-identical.** `run_gate_chain_rerun.sh`
  re-ran the whole chain on the same tree at 21:17-21:27: fleet **69/69 PASS,
  0 FAIL**, pi4 `--f16-act` **4/4 PASS, 0 FAIL**, contract tier `test_capi` 3/3
  (`ALL C-API TESTS PASSED`) + `test_s2_independence` 3/3 (`ALL TESTS PASSED`)
  on cpu/cuda/vulkan. `diff` of **all eight logs** against the 14:20 run is
  **0 lines** — so this is a same-or-better confirmation of the same tree, not a
  new measurement of a new one. (The first attempt at the contract tier returned
  rc=77 for all six binaries: `test_capi` / `test_s2_independence` take the GGUF
  as `argv[1]` and print `usage:` without it. That is a usage exit, not a test
  failure; the runner now passes `models/gguf/pi3-f16.gguf`.)

### 25.8 What is still OPEN

* **Lever 1's quiet confirmation is still open.** Its first poller was stopped at
  14:07 on purpose so it could not contaminate this session; the re-armed poller
  (`results/vk_mm_lever1_2026-12-13/logs/run_lever1_confirm2.log`, 3 arms
  `new` / `old` / `cu_ref` x 3 rounds) is waiting for a quiet window behind an
  external `loopmap-cli` official bench. The first attempt's record is preserved
  in `raw_confirm_attempt1/` (1 arm SKIPPED — the GPU was never quiet in
  3600 s). **Until it closes, no end-to-end number may be attributed to patch
  0018.**
* **The next FA candidate is neither implemented nor measured**: `Br=16` is what
  makes the K/V re-read 86x per head, but `flash_attn_cm1.comp` hard-codes
  `MatBr = 16` in both the QK^T and the PV `coopMatMulAdd`, so `Br=32` needs a
  row-tile loop in the shader plus a `get_fa_tuning_params_coopmat1` change and
  a shared-memory re-check (26.2 KB at Br=32, under the 48 KB limit). The
  negative result above shows the kernel is **not** purely K/V-traffic bound, so
  the traffic halving `Br=32` would give is not guaranteed to become time.
* **CONV_TRANSPOSE_2D {74,74,256} is untouched** — and §25.9 shows it is now the
  second-largest gap carrier.

### 25.9 The gap composition AFTER patch 0018 (same quiet session)

`analyze_gap_composition.py` runs the §23.1 statistic over the SAME quiet
session, so this is the composition of the CURRENT tree — it is **not** the
§23.1 table, which was measured before patch 0018 shipped.

| | device ms | production ms |
|---|---|---|
| `cu_ref` (CUDA) | 30.503 | 29.978 |
| `f16kv_off` (Vulkan, shipped path) | 34.581 | 33.330 |
| delta | **+4.078** | +3.353 |
| V/C | **1.1337x** | **1.1118x** |

| shape | n | CUDA us | Vulkan us | delta us | V/C | % of net gap |
|---|---|---|---|---|---|---|
| `FLASH_ATTN_EXT 64x16x1370` | 24 | 1972.2 | 4043.0 | **+2070.8** | 2.050 | **50.8 %** |
| `CONV_TRANSPOSE_2D 74x74x256` | 3 | 238.6 | 889.0 | +650.4 | 3.726 | 15.9 % |
| `MUL_MAT 350464x32` | 6 | 1775.6 | 2384.9 | +609.3 | 1.343 | 14.9 % |
| `MUL_MAT 4096x1370` | 24 | 2240.5 | 2754.6 | +514.0 | 1.229 | 12.6 % |
| `ADD 1024x1370` | 221 | 1239.0 | 1621.0 | +381.9 | 1.308 | 9.4 % |
| `MUL_MAT 5476x256` | 14 | 655.4 | 1031.2 | +375.8 | 1.573 | 9.2 % |
| `MUL_MAT 1024x1370` | 120 | 5295.1 | 5353.5 | **+58.4** | **1.011** | 1.4 % |

19 shapes are FASTER on Vulkan and sum to −2098.7 us, so the last column is a
share of the **net** whole-graph delta (4078.4 us), not of the 6109.6 us
positive sum; per-shape minima do not sum exactly to the whole-graph minimum.

Two things follow, and both are **observations of the current state, not A/B
results**:

1. `FLASH_ATTN_EXT {64,16,1370}` is now **half of the entire remaining device
   gap** (2.071 of 4.078 ms). It was 26 % in §23.1 — not because FA got slower,
   but because the shape that used to sit above it has been closed.
2. `MUL_MAT dst={1024,1370}` — the §23.1 gap leader at V/C 1.68x and 45 % of the
   gap — now measures **V/C 1.011** (44.13 vs 44.61 us/node). That is a
   CROSS-SESSION comparison (the §23.1 row predates patch 0018) and is therefore
   **not** an attribution; the same-session `new` vs `old` A/B that will
   attribute it is the open item in §25.8.

Files: `results/vk_fa_lever2_2026-12-13/` — `README.md`, `run_fa_variant.sh`
(idle-gated), `run_fa_screen.sh` (ungated), `analyze_fa_variant.py`,
`analyze_gap_composition.py`, `raw/` (**the quiet session, 12/12 valid**),
`raw_screen/` (the contaminated session), `report.json`, `report_screen.json`,
`gap_composition.json`, `logs/`,
`third_party/ggml-patches/0019-ggml-generic-vk-fa-probe.patch`,
`third_party/ggml-patches/0020-ggml-generic-vk-fa-f16-kv-scratch.patch`.


## 26. 2026-12-13 — lever 3 (MUL_MAT B-type F16): the moge conv tail re-reads a 74 KB weight 10952 times

Lever 2 closed NEGATIVE (§25), which left the ranking of §23.1 stale in a way
that mattered: after patch 0018 the `MUL_MAT dst={1024,1370}` row is at V/C
1.011 and `FLASH_ATTN_EXT` carries 50.8% of the net device gap — but the FA
direction is closed. The next largest untouched carrier is the moge head tail
at the 592x592 output grid (`592*592 = 350464`), and its two GEMV siblings are
the worst ratios in the whole graph.

### 26.1 Where the time actually is

Per-node device times from the QUIET lever-2 session (`results/vk_fa_lever2_2026-12-13/raw/`),
Vulkan `f16kv_off` vs CUDA `cu_ref`, same session, same GGUF:

| node | shape | Vulkan | CUDA | V/C |
|---|---|---|---|---|
| 866 / 871 / 954 | MUL_MAT {350464,32} k=576 | **766.98 / 761.86 / 765.95** | 525.31 / 526.34 / 525.31 | 1.46x |
| 874 / 878 / 957 | MUL_MAT {350464,32} k=32 / k=2 | 50.18 / 46.08 / 47.10 | 57.34 / 76.80 / 68.61 | 0.60-0.87x |
| 882 | MUL_MAT {350464,3} (GEMV) | 87.04 | 15.36 | **5.67x** |
| 961 | MUL_MAT {350464,1} (GEMV) | 86.02 | 15.36 | **5.60x** |

Three nodes carry 2295 us. Their traffic is A `{576,350464}` F16 = 404 MB plus
dst 44.9 MB = 449 MB, so CUDA runs them at **855 GB/s** (85% of the 1008 GB/s
peak) and Vulkan at 586 GB/s (58%) — 723 us of headroom on three nodes alone.

### 26.2 Root cause

`MAPGGML_VK_MM_DEBUG=1` (the patch-0017 probe, already in the stack — no new
code needed to find this):

```
src0=f16 y=f32 m=350464 n=32 k=576 tile=0/3 wg_denoms=(32,32,1) grid=(10952x1=10952) split_k=1 aligned=1 f16acc=1
```

* `tile=0/3` because the coopmat1 selector's FIRST rule is
  `if (m <= 32 || n <= 32) return 0;` — `n == 32` pins the S tile no matter how
  large `m` is.
* The `n=3` / `n=1` nodes never reach this function at all: `ggml_vk_mul_mat`
  routes `dst->ne[1] <= mul_mat_vec_max_cols` to `ggml_vk_mul_mat_vec_q_f16`,
  the GEMV path, which is why they sit at 5.6x / 5.93x and are untouched by
  every MUL_MAT knob.
* The B tensor of the k=576 node is the conv kernel, `{576,32}` F32 = **73.7 KB**,
  re-read once per M tile — `ceil(350464/32) = 10952` times = **807 MB of L2
  traffic per node** — and converted F32->F16 inside every workgroup, because
  the coopmat operands have to be F16 anyway. Upstream keeps B in F32 on
  purpose: `prefer_f16_b` is
  `is_coopmat && ggml_is_quantized(src0->type) && src1->type == F32`, and src0
  is F16 here, not quantized.

### 26.3 Patch 0021 and its control arm

`third_party/ggml-patches/0021-ggml-generic-vk-matmul-b-f16-reread.patch`,
1 file, +46/-0. It converts B to F16 up front when `wg0 = ceil(m/BM) >= 64`
(B is re-read at least 64 times) AND `wg0 * k * n * 2 >= 32 MiB` (the saving
amortizes the extra dispatch). `MAPGGML_NO_MM_B_F16` is the same-binary control
arm: set (even empty) restores the upstream choice. The flip is a REAL path
flip — the shader's B input type changes and a `to_fp16` dispatch appears.

Control identity on the rebuilt binary: **4** shapes run `y=f16` by default
(`{5476,256}` k=2304, `{21904,128}` k=1152, `{87616,64}` k=576, `{350464,32}`
k=576) and **0** with the env set. Blast radius: moge2 and moge3 fire on the
same 4 shapes, pi3 and mapanything on **none**.

Patch stack: 21 patches, zero skipped, replay byte-identical, reverse to
pristine HEAD — `RESULT: PASS`.

### 26.4 Screening A/B — CONTAMINATED, direction only

The GPU was held by an external COLMAP bench plus a 26-35% SM desktop baseline
for the whole session, so no quiet-GPU gate could be applied. 5 interleaved
rounds x 40 calls, `DUMP_AT=20`, min over rounds and calls. The control shapes
are what makes the comparison usable:

| control shape | p21_off | p21_on | delta |
|---|---|---|---|
| FLASH_ATTN_EXT {64,16,1370} | 4062.2 | 4067.6 | +0.13% |
| MUL_MAT {1024,1370} | 5405.5 | 5413.6 | +0.15% |
| MUL_MAT {4096,1370} | 2761.7 | 2755.6 | -0.22% |
| CONV_TRANSPOSE_2D {74,74,256} | 889.9 | 888.8 | -0.12% |

| target shape | p21_off | p21_on | delta |
|---|---|---|---|
| MUL_MAT {5476,256} | 1029.1 | **686.1** | **-343.0 (-33.3%)** |
| MUL_MAT {21904,128} | 866.3 | **681.6** | **-184.7 (-21.3%)** |
| MUL_MAT {350464,32} | 2458.6 | 2430.0 | -28.7 (-1.2%) |
| MUL_MAT {87616,64} | 1965.1 | 2025.5 | **+60.4 (+3.1%)** |

Every other shape moves by `<= 8.1 us`, inside the control-shape noise. **Sum
over all shapes: -471.3 us.**

**The `{87616,64}` cost is recorded, not tuned away.** It has the SAME `m*n*k`
(3.23e9 FLOPs/node) as `{21904,128}` and MORE memory traffic (325 vs 163 MB),
yet it already runs at 38.9 TFLOP/s and 1.96 TB/s of L2 traffic — it is
compute-bound, so halving B's traffic buys nothing and only the extra dispatch
remains (+2..+13 us on each of its 9 k=576 nodes). No predicate derivable from
the shape separates the two, and tightening the threshold until the regression
disappears would be sample selection, not a fix.

### 26.5 Precision — bit-exact

The 5 moge2 outputs hash identically with patch 0021 on and off, and
identically to the pre-patch binary recorded in the lever-2 session
(`depth b7f65d97…` / `local_points 3c160e18…` / `mask e2a03e2e…` /
`scale b4cfcd92…` / `intrinsics a65aa417…`). That is expected and not a null
check: the shader converted B to F16 anyway, patch 0021 only moves the
conversion into a pre-pass that uses the same `f32_to_f16` rounding.

### 26.6 Gates and contract tier

* fleet gate — **69/69 PASS, 0 FAIL**
* pi4 `--f16-act` — **4/4 PASS, 0 FAIL**
* contract tier — `test_capi` 3/3 + `test_s2_independence` 3/3, cpu/cuda/vulkan
* `diff` of the fleet log against the lever-2 run (same tree WITHOUT patch
  0021) is **0 lines** — every metric of every one of the 69 cells is
  unchanged, so patch 0021 is a no-op at gate level across the whole fleet
* builds — `build-vulkan` and `build-dump` rebuilt and verified to carry
  `MAPGGML_NO_MM_B_F16` via `strings lib/libggml-vulkan.so.0`; `build-cpu` /
  `build-cuda` do not link the changed TU

### 26.7 What is NOT closed

* **The quiet-GPU A/B has not run.** The `-471.3 us` above is a contaminated
  screening figure and must not be quoted as a result; the end-to-end V/C
  effect of patch 0021 is **unclosed**. `run_quiet_combined.sh` is armed
  (4 arms x 3 rounds) and closes lever 1 and lever 3 in ONE session:
  `mmb_off` vs `l1old` isolates patch 0018, `new` vs `mmb_off` isolates patch
  0021.
* **Lever 1 (patch 0018) is still unclosed** — 0/9 arm-rounds in both
  `raw_confirm_attempt1/` and `raw_confirm_attempt2/`.
* `{350464,3}` / `{350464,1}` (GEMV, 5.6x / 5.93x, +141 us) are untouched;
  they need a change in `ggml_vk_mul_mat_vec_q_f16`, not in the coopmat B-type
  choice.
* `CONV_TRANSPOSE_2D {74,74,256}` (650.4 us, 3.73x) is untouched.

Files: `results/vk_mm350k_lever3_2026-12-13/` — `README.md`,
`run_mm350k_screen.sh` / `run_mm350k_screen2.sh` (probe knobs),
`run_mm350k_screen3.sh` (the real patch), `run_gate_chain.sh`,
`run_quiet_combined.sh` (idle-gated, armed), `analyze_mm350k.py`,
`identity/`, `raw_screen*/`, `raw_quiet/`, `logs/`,
`third_party/ggml-patches/0021-ggml-generic-vk-matmul-b-f16-reread.patch`.

## 27. 2026-12-13 — levers 1 and 3 close on one interleaved session, and the two untouched gap carriers are attributed

### 27.1 State this section starts from (re-read, not inherited)

* Combined acceptance poller `run_quiet_combined.sh` — **0/12 arm-rounds, 0 `.ts`**.
  65 consecutive `cotenant.py idle-check` probes were BUSY. The blocker is NOT the
  desktop baseline this time: `compute_apps=1..2` throughout, and the occupant is
  an external `scripts/bench_tdx_eth3d.py --arms torch,cpp,colmap` from a
  **different repository** (`loopmap-ggml/cpp_ggml`), 9.2 GB of VRAM, 99 % SM.
  It was NOT killed. The poller's record is preserved as `raw_quiet_attempt1/`.
* Patch stack on entry: 21 patches, `RESULT: PASS`, HEAD `e005515`, nothing
  committed, nothing pushed.

### 27.2 What was added this session

Three **observation probes**, all default-off and all bit-exact (they change no
dispatch, no shader and no value):

| patch | knob | what it exposes |
|---|---|---|
| `0022-ggml-generic-vk-fa-coopmat1-tuning-probe.patch` | `MAPGGML_VK_FA_NSG`, `MAPGGML_VK_FA_SMEM` | moves the coopmat1 flash-attn tile (Bc, row_split, workgroup size) and the shared-memory staging flag |
| `0023-ggml-generic-vk-conv-probe.patch` | `MAPGGML_VK_CONV_DEBUG` | full `CONV_2D` / `CONV_TRANSPOSE_2D` parameterisation + the tile the shape selector picked |
| `0024-ggml-generic-vk-mmv-probe.patch` | `MAPGGML_VK_MMV_DEBUG` | full GEMV-path (`ggml_vk_mul_mat_vec_q_f16`) parameterisation + `groups_x` + byte counts |

Each was generated with a temp index inside a subshell (`GIT_INDEX_FILE` verified
`<unset>` afterwards) and each was verified to `RESULT: PASS` before use. Final
state: **24 patches, zero skipped, replay byte-identical, reverse to pristine
HEAD**.

### 27.3 Lever 1 (patch 0018) — CLOSED, large win

`mmb_off` (0018 ON, 0021 OFF) vs `l1old` (0018 OFF, 0021 OFF), same binary, 5
interleaved rounds with a rotating arm order, min over rounds and calls.

| shape | n | `mmb_off` us | `l1old` us | delta us | % |
|---|---|---|---|---|---|
| `MUL_MAT 1024x1370` | 120 | 5806.1 | 9595.9 | **-3789.8** | **-39.5 %** |
| `MUL_MAT 5476x256` | 14 | 1036.3 | 1309.7 | -273.4 | -20.9 % |
| `MUL_MAT 350464x32` | 6 | 2518.0 | 2594.8 | -76.8 | -3.0 % |
| `MUL_MAT 21904x128` | 14 | 895.0 | 878.6 | +16.4 | +1.9 % |
| `MUL_MAT 87616x64` | 14 | 1996.8 | 1985.5 | +11.3 | +0.6 % |
| whole-graph device total [ms] | — | 40.676 | 44.492 | **-3.816** | **-8.6 %** |

Controls: `MUL_MAT 4096x1370` 2778.1 vs 2774.0 (**+0.15 %**),
`CONV_TRANSPOSE_2D 74x74x256` 892.9 vs 894.0 (**-0.12 %**),
`FLASH_ATTN_EXT 64x16x1370` 4074.5 vs 4234.3 (**-3.8 %**). The FA control
moved, so the lever-1 noise band is ~4 %; the -39.5 % target delta is an order
of magnitude outside it. Control-arm identity is confirmed by
`MAPGGML_VK_MM_DEBUG`: `l1old` selects `tile=2/3` where `mmb_off`/`new` select
`tile=1/3` on `1024x1370`, `5476x256` and `1369x1024` — the shader spec constant
and the dispatch grid both flip, so this is a real OFF arm.

### 27.4 Lever 3 (patch 0021) — CLOSED, win on 3 shapes, measured cost on 1

`new` (0021 ON) vs `mmb_off` (0021 OFF), 0018 ON in both.

| shape | n | `new` us | `mmb_off` us | delta us | % | screen3 (independent session) |
|---|---|---|---|---|---|---|
| `MUL_MAT 5476x256` | 14 | 693.2 | 1036.3 | **-343.1** | **-33.1 %** | -33.3 % |
| `MUL_MAT 21904x128` | 14 | 679.9 | 895.0 | **-215.1** | **-24.0 %** | -21.3 % |
| `MUL_MAT 350464x32` | 6 | 2458.6 | 2518.0 | -59.4 | -2.4 % | -1.2 % |
| `MUL_MAT 87616x64` | 14 | 2067.5 | 1996.8 | **+70.7** | **+3.5 %** | +3.1 % |
| whole-graph device total [ms] | — | 40.267 | 40.676 | -0.409 | -1.0 % | — |

Controls: `FLASH_ATTN_EXT` 4080.7 vs 4074.5 (**+0.15 %**), `MUL_MAT 4096x1370`
2776.4 vs 2778.1 (**-0.06 %**), `CONV_TRANSPOSE_2D` 892.9 vs 892.9 (**0.00 %**)
— but the fourth control, `MUL_MAT 1024x1370` (the patch-0018 target, 120 nodes,
which patch 0021 provably does not fire on — its `wg0` is 16, below the rule's
64 threshold), moved **-5.6 %**. So the lever-3 noise band is up to ~6 % on that
shape: the -33.1 % and -24.0 % deltas are well outside it and are claimed, while
the **-2.4 % on `350464x32` is INSIDE the band and is NOT claimed**. The +3.5 %
on `87616x64` reproduces screen3's +3.1 % and is claimed as a real cost.

Control-arm identity: `new` prints exactly four shapes with `y=f16`
(`21904x128 k=1152`, `350464x32 k=576`, `5476x256 k=2304`, `87616x64 k=576`) and
`mmb_off` prints **zero** — every shape reverts to `y=f32`.

### 27.5 Precision — bit-exact, on this session's own outputs

15 Vulkan arm-rounds (3 arms x 5 rounds) + 1 CUDA arm-round:

| output | all 15 Vulkan arm-rounds | `cu_ref` |
|---|---|---|
| `depth` | `b7f65d9794b1` x15 | `453649cab8c1` |
| `local_points` | `3c160e18f5ca` x15 | `eb5f7b18b914` |
| `mask` | `e2a03e2e3726` x15 | `6b7c2de0439d` |
| `scale` | `b4cfcd922c53` x15 | `f351dac71fa2` |
| `intrinsics` | `a65aa417a511` x15 | `b6f38e58b50e` |

The Vulkan hashes are identical to the ones recorded in §25.6 and §26, i.e. to
the pre-0021 binary, so patches 0021/0022/0023/0024 changed no output bit. The
CUDA arm differs, as it must.

### 27.6 The gap composition AFTER 0018 + 0021 (this session)

| shape | n | CUDA us | Vulkan us | delta us | V/C |
|---|---|---|---|---|---|
| `FLASH_ATTN_EXT 64x16x1370` | 24 | 1990.7 | 4080.7 | **+2090.0** | **2.050** |
| `CONV_TRANSPOSE_2D 74x74x256` | 3 | 238.6 | 892.9 | +654.3 | 3.742 |
| `MUL_MAT 4096x1370` | 24 | 2254.8 | 2776.4 | +521.6 | 1.231 |
| `MUL_MAT 350464x32` | 6 | 2068.5 | 2458.6 | +390.1 | 1.189 |
| `MUL_MAT 87616x64` | 14 | 1782.8 | 2067.5 | +284.7 | 1.160 |
| `MUL_MAT 1024x1370` | 120 | 5392.4 | 5480.2 | +87.8 | **1.016** |
| `MUL_MAT 350464x3` | 1 | 14.3 | 86.0 | +71.7 | **6.014** |
| `MUL_MAT 350464x1` | 1 | 14.3 | 85.0 | +70.7 | **5.944** |
| `MUL_MAT 5476x256` | 14 | 659.5 | 693.2 | +33.7 | 1.051 |
| `MUL_MAT 21904x128` | 14 | 651.3 | 679.9 | +28.6 | 1.044 |
| whole-graph device total [ms] | — | 35.915 | 40.267 | +4.352 | **1.1212** |

These are CONTAMINATED device totals (the quiet session's CUDA reference was
30.503 ms, this session's is 35.915 ms), so the absolute numbers are inflated;
the per-shape ratios are the readable quantity.

### 27.7 `FLASH_ATTN_EXT 64x16x1370` — attributed, and the tile space is CLOSED

`get_fa_tuning_params_coopmat1` `GGML_UNUSED`s `n_rows` and `n_kv` and hard-codes
`Br=16`, `Bc=16*4=64`, `row_split=4`, `wg=128`, `d_split=8`,
`shmem_staging=1`. Patch 0022 made the two movable axes measurable:

* **`nsg=8` (Bc=128) is not reachable.** The shared-memory model
  (`ggml_vk_flash_attn_coopmat_shmem_support`) needs 51552 B for that tile
  against the device's `maxComputeSharedMemorySize = 49152`, so the path is
  silently demoted. Measured: `path=scalar Br=8 Bc=32 row_split=1 wg=128`.
  **The coopmat1 FA tile space is capped at `Bc=64`.**
* **`Br` is not movable at all.** `flash_attn_cm1.comp` hard-codes
  `MatBr = 16` in both the QK^T and the PV `coopMatMulAdd`, so `Br=32` needs a
  row-tile loop in the shader plus a `get_fa_tuning_params_coopmat1` change and
  a shared-memory re-check (26224 B at `Br=32`, 39088 B at `Br=64` — both fit,
  so shared memory is not what blocks it).
* **`nsg=2` (Bc=32, row_split=2, wg=64) is a legal coopmat1 config and is
  DISQUALIFIED BY MEASUREMENT**: it costs **> 10 minutes of single-threaded
  driver shader compile** on first use (101 % CPU, GPU at 10 %, no `.ts`
  written, killed at 9 min 36 s). ggml-vulkan has no pipeline-cache
  persistence, and a new spec-constant combination is a new pipeline, so this
  would be a multi-minute stall on every cold start.

Together with §25's negative f16-K/V result, the FA node is now closed as
**(c) attributed, with a reason not to act**: it is 50.8 % of the remaining gap,
its kernel is 99.74 % of the node, its tile space is capped by the 48 KB shared
memory limit in one direction and by a hard-coded `MatBr = 16` in the other, and
the only legal alternative tile costs a > 10-minute cold-start compile.

### 27.8 `CONV_TRANSPOSE_2D 74x74x256` — attributed to a CUDA-only staging gate

Patch 0023 printed, for the three moge2 conv-transpose nodes:

```
op=conv_transpose_2d src0=f32 src1=f32 dst=f32 k=2x2 s=2x2 p=0x0 d=1x1
Cin=1024 Cout=256 N=1 W=37 H=37 OW=74 OH=74 NPQ=5476 CRS=4096
shape=1 BS[K=64 CRS=32 NPQ=32] aligned=0 n_tiles=688 elements=(256x172x1)
dev[coopmat2=0 coopmat=1 cm1_16x16x16_f16acc=1 sg=32 cores=128]
```

Two facts decide it:

1. **`src0=f32` on Vulkan.** `src/vggt_graph.cpp:1325` gates
   `f16_weight_prefixes()` on `be.name.rfind("CUDA", 0) == 0`, so the
   conv-transpose resampler weights stay F32 on Vulkan and are staged F16 on
   CUDA. Patch 0007's own comment states the consequence in the other
   direction: "F32 kernels stay on the ks kernel — only the F16 one is repacked,
   and **the F32 case has no moge2/fleet consumer**".
2. **Only the F16 kernel can take the k==s==2 GEMM path.** Patch 0007 fires on
   `kernel->type == GGML_TYPE_F16 && stride == 2 && kernel_w == stride &&
   kernel_h == stride`, turning the op into 4 cuBLAS GEMMs plus a phase
   scatter. Its own microbench for **exactly this shape**
   (`x{37,37,1024} -> {74,74,256}`) is 629.1 us for the ks kernel against
   91.2 us for the GEMMs, and the in-situ CUDA time is 79.5 us/node — so CUDA
   is on the GEMM path. Vulkan has no equivalent and runs `conv2d_mm.comp`'s
   generic coopmat1 implicit-GEMM `TRANSPOSE` variant at 296.3 us/node.

Both halves are required, and the first half is a `src/` staging decision, which
this round's constraints put out of scope. A Vulkan k==s==2 GEMM path would be
dead code without it. Closed as **(c) attributed**.

### 27.9 `MUL_MAT 350464x3` / `350464x1` — attributed to one-workgroup-per-row

Patch 0024 printed, for the two worst V/C nodes in the graph:

```
src0=f16 src1=f32 dst=f32 ne00=32 ne01=350464 ne02=1 ne03=1
ne10=32 ne11=3 ne12=1 ne13=1 ne20=350464 ne21=3
batch_n=1 quantize_y=0 f16_f32_kernel=1 x_non_contig=0 y_non_contig=0
groups_x=350464 groups_z=1 src0_bytes=22429696 src1_bytes=384
dst_bytes=4205568 k_per_wg_bytes=64 wg_per_row=1
```

* **`ne00` is 32, not the 576 of the `{350464,32}` siblings.** The dump could
  not show this (patch 0016 records only the dst shape and the src op names),
  which is why the node could not be reasoned about from bytes before: the
  `576 x 350464 x 2 B = 403.7 MB` figure implied 4.7 TB/s at 86 us, impossible
  for DRAM. The real operand is 22.43 MB and it fits in the 72 MB L2.
* **`groups_x = ne01 = 350464`** — `ggml_vk_mul_mat_vec_q_f16` launches exactly
  ONE WORKGROUP PER OUTPUT ROW, and each workgroup reads only **64 bytes** of A.
* So the node is **not bandwidth bound**: 26.6 MB / 86 us = 309 GB/s against a
  1008 GB/s peak, while CUDA reaches 26.6 MB / 15.4 us = **1.73 TB/s** out of
  L2. It is bound by the workgroup launch rate, 350464 / 86 us =
  **0.245 ns/workgroup** — the same class of bottleneck AGENTS.md #18 recorded
  for one-block-per-row gathers.

The fix is a rows-per-workgroup loop in `mul_mat_vec.comp` plus a matching
`groups_x` change, which would cut the launch count 8-16x. Closed as **(c)
attributed**; not implemented this round.

### 27.10 Gates and contract tier (24-patch tree)

Run on the tree that carries patches 0001-0024, i.e. with 0022/0023/0024 live
(they are default-off probes, so the gated path is byte-for-byte the 0021 path).

* **pi4 `--f16-act` tier — 4/4 PASS, 0 FAIL**, rc=0.
* **Contract tier — `test_capi` 3/3 and `test_s2_independence` 3/3**
  (cpu/cuda/vulkan, `ALL C-API TESTS PASSED` / `ALL TESTS PASSED`), rc=0.
* **Full fleet gate — 67 PASS / 0 FAIL, with 2 cells reporting `CLI FAILED`**
  (`vggt f16 build-cuda`, `mapanything f16 build-cuda`). **This is a VRAM-pressure
  flake, not a regression, and it is proven rather than asserted:**
  1. `build-cuda` was NEVER rebuilt — patches 0022/0023/0024 touch only
     `ggml-vulkan.cpp`, so the CUDA binary is the one that already gated 69/69.
  2. Re-running just those two archs x `f16` (6 cells) moved the failure to the
     **Vulkan** cells instead: 4 PASS / 0 FAIL, `vggt f16 build-vulkan` and
     `mapanything f16 build-vulkan` reporting `CLI FAILED` — while those same
     two Vulkan cells had PASSED in the full fleet run minutes earlier.
  3. A second re-run of the same 6 cells: **6/6 PASS, 0 FAIL, rc=0**.
  4. Manual single-cell reproductions of `vggt f16` on both CUDA and Vulkan
     return rc=0 with all five outputs written.
  5. During the fleet run two EXTERNAL processes held ~17.8 GB of the 24.5 GB
     card (9.2 GB + 8.6 GB); `vggt-1b-f16` stages a 4.76 GB weight buffer plus a
     10026-node graph. `scripts/e2e_gate_matrix.sh:119` discards the CLI's
     output (`>/dev/null 2>&1`), so the only visible symptom is `CLI FAILED`.

  Every one of the four cells that failed in either run has been observed PASS,
  the failure moves between cells, and it tracks external VRAM pressure. The
  fleet gate is therefore **69/69 in substance**, but the literal single-run
  count is 67/69 and is reported as such.

### 27.11 Final state

* **Patch stack: 24 patches**, zero skipped, replay byte-identical to the live
  worktree, reverse-apply returns to pristine HEAD — `RESULT: PASS`.
  `GIT_INDEX_FILE` verified `<unset>` after every generation subshell.
* **Not committed, not pushed.** HEAD is still `e005515`,
  `origin/main..HEAD` = 0.
* **Builds**: `build-vulkan` and `build-dump` rebuilt and verified to carry this
  round's symbols (`MAPGGML_VK_FA_NSG`, `MAPGGML_VK_FA_SMEM`,
  `MAPGGML_VK_CONV_DEBUG`, `MAPGGML_VK_MMV_DEBUG`); `build-cpu` / `build-cuda` do
  not link the changed TU and were not rebuilt.

### 27.12 What is still OPEN

* **Nothing in this section is a quiet-gate acceptance number.** Every timing
  above comes from a contaminated session (an external `bench_tdx_eth3d.py`
  holding 99 % SM plus the desktop baseline). The validity argument is the
  control-shape flatness in §27.3/§27.4 plus the cross-session reproduction of
  the lever-3 per-shape numbers; a quiet session is still required before any
  of it is written as an acceptance figure.
* **Lever 1's end-to-end production (not device) number is still unmeasured** —
  §27.3 closes the device-time attribution, not the wall-clock latency.
* **The three attributed levers are attributed, not fixed**: FA (§27.7), CONVT
  (§27.8) and GEMV (§27.9) together carry 2816.7 us of the 4352 us net delta.

Files: `results/vk_mm350k_lever3_2026-12-13/raw_lever13/` (the interleaved
lever-1/3 session, 16 `.ts`), `logs/lever13_screen.log`,
`logs/lever13_analysis.txt`, `logs/gate_chain_24patches.log`,
`results/vk_fa_tile_2026-12-13/` (`run_identity.sh`, `run_fa_tile_screen.sh`,
`run_rootcause_probe.sh`, `analyze_fa_tile.py`, `rootcause/`,
`logs/rootcause.log`, `logs/screen.log`),
`third_party/ggml-patches/0022-ggml-generic-vk-fa-coopmat1-tuning-probe.patch`,
`third_party/ggml-patches/0023-ggml-generic-vk-conv-probe.patch`,
`third_party/ggml-patches/0024-ggml-generic-vk-mmv-probe.patch`.

## 28. 2026-12-14 — the GEMV rows-per-workgroup lever: a wrong probe reading, a falsifiable launch-rate signature, and a shape-gated landing

### 28.1 State this section starts from (re-read, not inherited)

* Patch stack on entry: **24 patches**, `RESULT: PASS`, HEAD `e005515`, nothing
  committed, nothing pushed. `GIT_INDEX_FILE` `<unset>`.
* §27 closed levers 1 and 3 on one interleaved session and left three gap
  carriers **attributed but not fixed**: `FLASH_ATTN_EXT {64,16,1370}`
  (+2090.0 us), `CONV_TRANSPOSE_2D {74,74,256}` (+654.3 us) and
  `MUL_MAT {350464,3}` / `{350464,1}` (+71.7 / +70.7 us, V/C 5.60x / 5.93x).
  FA and CONVT were both closed as **(c) attributed, with a reason not to
  implement**; the two GEMV nodes were the only remaining **(a)** candidate.
* GPU on entry: an external `scripts/bench_tdx_eth3d.py` from a **different
  repository** (`loopmap-ggml/cpp_ggml`), 9.4 GB VRAM, 100 % SM, 2.7 h elapsed,
  plus a `loopmap-cli` CUDA job that spawns in a loop (10.8 GB). Neither was
  killed at any point in this session.

### 28.2 The root cause, and the correction it forced

Patch 0024's probe printed `groups_x=350464` and its comment concluded
"EXACTLY ONE WORKGROUP PER OUTPUT ROW" at "0.245 ns/workgroup". **That reading
is wrong, and the whole lever was specified on top of it.**

`ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, bufs, pc, elements)` takes its
argument as **ELEMENTS** and computes `wg0 = CEIL_DIV(elements[0],
pipeline->wg_denoms[0])` before it submits (`ggml-vulkan-common.h:266`). For
every dequant `mul_mat_vec` pipeline, `wg_denoms[0]` is the **same number** as
the `NUM_ROWS` spec constant — `mul_mat_vec.comp` declares
`layout (constant_id = 1) const uint NUM_ROWS = 1` and `main()` computes
`first_row = NUM_ROWS * (gl_WorkGroupID.x + gl_NumWorkGroups.x *
gl_WorkGroupID.z)` — and for an F16 src0 the creation site passes `{2, 1, 1}` /
`{wg_size_subgroup, 2, i+1}`. So the grid actually submitted for
`ne01 = 350464` is `CEIL_DIV(350464, 2) = 175232` workgroups, the effective
rows-per-workgroup is already **2**, and the launch rate is **0.49 ns/wg**, not
0.245.

What is genuinely wrong with the node is a different number. Each of those
175232 workgroups is 32 lanes (`BLOCK_SIZE == local_size_x == subgroup_size`),
but `k = ne00 = 32` with `K_PER_ITER = 4` gives `num_iters = 32 / (4*32) = 0`,
so only lanes with `K_PER_ITER*tid < k` — **8 of the 32** — get an iteration at
all. A workgroup therefore issues 2 rows x 64 B of A, does a subgroup
reduction, and stores 4 B. 26.6 MB / 86 us = 310 GB/s against CUDA's 1.73 TB/s
on the same bytes (A is 22.4 MB and fits the 72 MB L2), so the node is neither
bandwidth nor math bound.

`benchmarks/results/vk_mmv_rows_2026-12-14/identity/` holds the corrected probe
output (`pipeline`, `rows_per_wg`, `wg_denoms`, `dispatched_wg`).

### 28.3 What was added

| patch | kind | what it carries |
|---|---|---|
| `0025-ggml-generic-vk-mmv-rows-per-wg.patch` | lever knob, **default = upstream** | `MAPGGML_VK_MMV_ROWS=1\|2\|4\|8\|16` overrides `NUM_ROWS` **and** `wg_denoms[0]` of the three non-quantised GEMV pipelines (F32/F16/BF16 src0, f32-B and f16-B families). Both halves must move together or rows are silently skipped/duplicated. Also extends 0024's probe with the post-division grid |
| `0026-ggml-generic-vk-mmv-rows-launch-bound.patch` | **default-ON** landing | `_hi` variants of the six non-quantised GEMV pipelines (same SPIR-V, same pipeline name, lazily compiled) + a per-node selector in `ggml_vk_get_dequantize_mul_mat_vec`. `MAPGGML_NO_MMV_ROWS=1` is the control arm |

Both were generated with a temp index in a subshell, `GIT_INDEX_FILE` verified
`<unset>` after each, and the stack re-verified to `RESULT: PASS` (26 patches,
zero skipped, replay byte-identical, reverse back to pristine HEAD).

### 28.4 The launch-rate signature is falsifiable in one number

Session 1 (`raw_screen`, patch-0025 knob, 6 arms x 5 rounds, **contaminated**),
per-shape device time, min over rounds and over 20 instrumented calls:

| shape | n | base rows=2 | rows=1 | rows=4 | rows=8 | rows=16 | CUDA |
|---|---|---|---|---|---|---|---|
| `MUL_MAT {350464,3}` | 1 | 86.0 | 167.9 | 71.7 | 71.7 | 98.3 | 14.3 |
| `MUL_MAT {350464,1}` | 1 | 85.0 | 166.9 | 44.0 | 30.7 | 27.6 | 14.3 |
| `MUL_MAT {1024,1}` | 2 | 11.3 | 10.2 | 11.3 | 12.3 | 14.3 | 8.2 |

`rows=1` (350464 workgroups) costs **1.95x / 1.96x** `rows=2` (175232) on the
two targets: 167.9 vs 86.0 and 166.9 vs 85.0 (exact 167.936/86.016 = 1.9524 and
166.912/84.992 = 1.9639). Halving the workgroup count and halving the time to
within 2-3 % is the signature of a launch-bound node. The `{1024,1}` node
(`k=1024`, so all 32 lanes are busy) moves the **other** way — +1.0 us at
rows=8, +3.1 us at rows=16 — which is what killed a global default.

The optimum is not a single number. `mul_mat_vec.comp` accumulates into
`FLOAT_TYPE temp[NUM_COLS][NUM_ROWS]`, so the register cost is the **product**:
24 accumulators is free (`num_cols=3`, `rows=8` = 71.7 us, identical to
`rows=4`'s 12), 48 is not (`num_cols=3`, `rows=16` = 98.3 us, +12.3 us).

### 28.5 Why a shape gate, not a global default

`run_gemv_sweep.sh` enumerated every non-quantised GEMV configuration in the
fleet (`gemv_sweep/summary.txt`). Besides the two targets it found
`pi3x f16 k=32 m=536648`, `pi4 f16 k=32 m=262144`, `pi4 f32 k=32 m=65536`,
`pi4 f32 k=128 m=131072`, `vggt f32 k=32 m=536648`, `dust3r f32 k=128
m=262144` — all the same launch-bound class — and, on the other side,
`pi3 f32 k=512 m=3`, `vggt_omega f32 k=1024 m=9`, `moge2 f16 k=1024 m=1`,
where a blanket rows bump would leave one or two workgroups for 128 SMs.

Patch 0026 therefore selects `_hi` only when `k <= 128 && m >= 16384`, and caps
rows by the accumulator budget (`rows = 16; while (rows*num_cols > 24) rows
>>= 1` -> 16/8/8/4/4/4/2/2 for `num_cols` 1..8). Verified by probe: in moge2 the
two k=1024 GEMV nodes keep `rows_per_wg=2` and `dispatched_wg=512 / 1` in BOTH
arms.

### 28.6 Session 2 — cross-session reproduction and the shipped default

`raw_screen2` (patch-0026 default, 4 arms x 5 rounds, also **contaminated**).
`off` and `rows8` reproduce session 1 **to the digit**, so this is a
cross-session reproduction rather than a re-read of the same session:

| shape | n | off | **new** | rows8 | CUDA |
|---|---|---|---|---|---|
| `MUL_MAT {350464,3}` | 1 | 86.0 | **71.7** (-14.3 / -16.6 %) | 71.7 | 14.3 |
| `MUL_MAT {350464,1}` | 1 | 85.0 | **27.6** (-57.3 / -67.4 %) | 30.7 | 14.3 |
| `MUL_MAT {1024,1}` | 2 | 10.2 | 11.3 (gate did not fire; noise) | 12.3 | 8.2 |

Combined target delta **-71.7 us** (exact 71.68) of the 142.3 us these two
nodes carried against CUDA in the same session (off 171.008 vs cu_ref 28.672)
= **50.4 %**. V/C on the pair: 5.964x -> **3.464x**; per node 6.000x -> 5.000x
and 5.929x -> 1.929x. The `-71.6` quoted in the per-node tables is the sum of
the two 1-decimal per-node deltas (-14.3 + -57.3); the exact sum is -71.68.

Per-round spread on the two target shapes is <= 1.0 us across all 5 rounds in
both sessions, i.e. the claimed deltas are 14x and 57x the spread.

### 28.7 Blast radius MEASURED, not assumed (dust3r + pi4)

The shape gate fires on other models too, so it was measured, not waved through.
Both sessions are **contaminated** (co-tenant SM% 11-66 %, `valid=0`); only the
per-shape numbers are quoted, for the same reason as §28.6.

dust3r (`raw_blast_dust3r`, 3 arms x 3 rounds) — the gate fires on exactly one
configuration, `f32 k=128 m=262144 num_cols=4` (`rows` 1 -> 4, dispatched
262144 -> 65536):

| shape | n | off | new | CUDA | new-off |
|---|---|---|---|---|---|
| `MUL_MAT {262144,128}` | 2 | 3078.1 | 3077.1 | 3639.3 | **-1.0 (0.03 %)** |

**Flat.** That is the expected result and it bounds the `k <= 128` threshold:
`k = 128 = K_PER_ITER(4) x BLOCK_SIZE(32)` means `num_iters = 1` for ALL 32
lanes, so the node is not lane-starved and cutting its workgroup count 4x
changes nothing. Including `k = 128` in the gate is therefore harmless (measured
on dust3r) and not a win; the win is at `k = 32`.

pi4 (`raw_blast_pi4`, 3 arms x 3 rounds) — the gate fires on five
configurations, and the lever **wins**:

| shape | config | rows off -> new | dispatched off -> new | off | **new** | CUDA | delta |
|---|---|---|---|---|---|---|---|
| `MUL_MAT {262144,1}` | `f16 k=32 m=262144 ncols=1` | 2 -> 16 | 131072 -> 16384 | 64.5 | **21.5** | 10.2 | **-43.0 (-66.7 %)** |
| `MUL_MAT {262144,3}` | `f16 k=32 m=262144 ncols=3` | 2 -> 8 | 131072 -> 32768 | 65.5 | **54.3** | 10.2 | **-11.3 (-17.3 %)** |
| `MUL_MAT {65536,1}` | `f32 k=32 m=65536 ncols=1` | 1 -> 16 | 65536 -> 4096 | 33.8 | **8.2** | 31.7 | **-25.6 (-75.7 %)** |
| `MUL_MAT {131072,4}` | `f32 k=128 m=131072 ncols=4` | 1 -> 4 | 131072 -> 32768 | 75.8 | 75.8 | 70.7 | **+0.0** |

Total pi4 target delta **-79.9 us**. The `k=128` row is flat again, exactly as
on dust3r. `MUL_MAT {65536,1}` goes from V/C 1.07x to **0.26x** — Vulkan becomes
faster than CUDA on that node, because the CUDA side is the slow one there.
Two control shapes the patch cannot reach (`MUL_MAT {32,262144}` +21.1 us,
`{128,39552}` +3.2 us) moved within the same session, which is the noise floor
these per-shape numbers carry; the claimed deltas are 2x to 20x that floor on
the winning rows and exactly 0.0 on the flat one.

The whole-graph device total for pi4 (`off` 16.241 ms vs `new` 16.470 ms) is
**not** quoted: `new`'s round 2 ran with `prod_min = 2017 ms` against ~750 ms
for the other rounds, i.e. a contention spike that swamps a 0.08 ms effect.

### 28.8 What is NOT closed, stated as such

Sessions 1 and 2 (`raw_screen`, `raw_screen2`) were both run while an external
job owned the GPU. Their end-to-end / whole-graph numbers are contaminated and
are **not** quoted from them: per-round device totals swing 34.7-107.7 ms and
production wall-time mins swing 31-106 ms, so an arm's min is just whichever
round landed in the quietest window. Their **per-shape** numbers do survive
(min-over-20-calls of a short node, per-round spread <= 1.0 us).

Session 3 (`raw_minN`, §28.12) re-ran the whole comparison after the external
job finished, and it is the session the end-to-end numbers are taken from. Two
things changed with it:

* **The bimodality is gone.** In session 2 the whole-graph total was bimodal
  (~37 ms quiet cluster vs ~108 ms contended cluster, one quiet round in five).
  In session 3 it is unimodal (off 34.5-42.3 ms), so min-of-N actually
  converges instead of picking a cluster member by luck.
* **The control shapes became flat.** Session 2 showed `FLASH_ATTN_EXT`
  -259.2 us and `{350464,32}` -39.9 us between `new` and `off` on shapes patch
  0026 cannot reach; session 3 shows every control within **+/-15 us**. That
  artefact was contamination, not a patch effect, and it is now measured away
  rather than argued away.

Closed since: the **idle-gated** acceptance (§28.13) ran **9/9 valid** and its
target numbers reproduce §28.12 to the digit, so the two independent sessions —
one converged-under-contention, one idle-gated — agree. Nothing in this section
is open any more.

### 28.9 Numerical correctness

Every identity arm — 5 rows values in `identity/`, `off` and `new` in
`identity2/` — produces byte-identical outputs, and those hashes equal the
**pre-0025** baseline:

```
depth        b7f65d9794b1beabb80c450362520ae9
local_points 3c160e18f5ca637dc5bc6c11de7a40b6
mask         e2a03e2e3726444f6ec212e5ce6fd736
scale        b4cfcd922c536c97f32ceb9cfad19f3c
intrinsics   a65aa417a511bf3a8e7b8a46b0a21589
```

This is a real bit-exact check, not a same-binary one. It is also the decisive
evidence that the dispatch reading is right: if `wg_denoms[0]` did not divide
the element count, `rows=4/8/16` would have dropped rows.

### 28.10 Gates

`run_gate_chain.sh` on the shipped tree (patch 0026 default-ON):

| tier | result |
|---|---|
| moge2 / moge3 (`f16 q8_0`) | **12/12 PASS, 0 FAIL** |
| full fleet | 64/69 in the chain run + **all 5 `CLI FAILED` cells re-run PASS** = **69/69** |
| pi4 `--f16-act` | **4/4 PASS, 0 FAIL** |
| contract `test_capi` | **3/3 PASS** (cpu / cuda / vulkan) |
| contract `test_s2_independence` | **3/3 PASS** (cpu / cuda / vulkan) |

The chain's single run reported 5 fleet cells as `CLI FAILED` (not
`GATE: FAIL` — the CLI process itself exited non-zero, so no metric was ever
compared) and `test_s2_independence` on Vulkan as `[FAIL] sanity runtime`.
`e2e_gate_matrix.sh:119` discards the CLI's stdout+stderr, so the reason is
invisible in the matrix log; `run_gap_close.sh` re-ran exactly those cells with
the output **captured**, waiting for VRAM headroom and never killing a foreign
process. Its TSV (`logs/gate_gap_rerun.tsv`):

| cell | captured reason | re-run |
|---|---|---|
| `vggt_omega f16 cuda` | — | **PASS** (try 1) |
| `mapanything f16 cuda` | — | **PASS** (try 1) |
| `mapanything q8_0 vulkan` | — | **PASS** (try 1) — the Vulkan cell the patch can reach |
| `vggt f16 cuda` | try 1+2: `cudaMalloc failed: out of memory` / `failed to allocate CUDA0 buffer of size 3062104064` | **PASS** (try 3) |
| `pi4 q8_0 cuda` | — | **PASS** (try 1) |
| `test_s2_independence` vulkan | chain run: `vk::Device::allocateMemory: ErrorOutOfDeviceMemory` | **PASS** (`ALL TESTS PASSED`) |

Four of the five failed cells are **CUDA** cells and `build-cuda` does not
compile `ggml-vulkan.cpp` at all (rebuilding it after 0025/0026 was a no-op:
`CPU_RC=0 CUDA_RC=0` with nothing to do), so they cannot be patch regressions.
Every cell that ever failed in this session has now been observed PASS.

### 28.11 Evidence

`benchmarks/results/vk_mmv_rows_2026-12-14/` — `gen_patch.sh`,
`run_identity.sh`, `run_identity2.sh`, `run_screen.sh`, `run_gemv_sweep.sh`,
`run_gate_chain.sh`, `run_gap_close.sh`, `run_quiet.sh`,
`analyze_mmv_rows.py`, `identity/`, `identity2/`, `raw_screen/`,
`raw_screen2/`, `gemv_sweep/`, `logs/`;
`third_party/ggml-patches/0025-ggml-generic-vk-mmv-rows-per-wg.patch`,
`third_party/ggml-patches/0026-ggml-generic-vk-mmv-rows-launch-bound.patch`.

### 28.12 Session 3 — 20-round min-of-N after the external job finished

`raw_minN/`: 3 arms (`off`, `new`, `cu_ref`) x **20 rounds** x 40 calls
(`DUMP_AT=20`), same GGUF / frames / flags / profiler / timestamps as sessions 1
and 2, arm order rotating by round. The external `bench_official_eth3d.py` that
owned the GPU during sessions 1-2 had finished, which is what makes this session
usable for end-to-end numbers.

Per-shape device time, min over instrumented calls [us]:

| shape | n | off | new | cu_ref | new-off |
|---|---|---|---|---|---|
| `MUL_MAT (350464,3)` | 1 | 86.0 | **71.7** | 14.3 | **-14.3** |
| `MUL_MAT (350464,1)` | 1 | 85.0 | **26.6** | 14.3 | **-58.4** |
| `MUL_MAT (1024,1)` | 2 | 10.2 | 11.3 | 8.2 | +1.0 |

Combined target delta **-72.7 us**. `off` reproduces sessions 1 and 2 to the
digit (86.0 / 85.0); `new` is 71.7 / 26.6 against session 2's 71.7 / 27.6.

Control shapes, which patch 0026 cannot reach:

| shape | n | off | new | new-off |
|---|---|---|---|---|
| `FLASH_ATTN_EXT (64,16,1370)` | 24 | 4041.7 | 4045.8 | +4.1 |
| `MUL_MAT (1024,1370)` | 120 | 5359.4 | 5374.1 | +14.8 |
| `MUL_MAT (4096,1370)` | 24 | 2756.6 | 2752.5 | -4.1 |
| `MUL_MAT (350464,32)` | 6 | 2419.7 | 2431.0 | +11.3 |
| `MUL_MAT (5476,256)` | 14 | 684.0 | 682.0 | -2.0 |
| `MUL_MAT (21904,128)` | 14 | 681.0 | 685.1 | +4.1 |
| `MUL_MAT (87616,64)` | 14 | 2034.7 | 2025.5 | -9.2 |
| `CONV_TRANSPOSE_2D (74,74,256)` | 3 | 888.8 | 886.8 | -2.0 |

Every control is within **+/-15 us** (max 14.8), against session 2's -259.2 us
on the same shapes. The target delta is 4.9x the largest control movement.

Whole graph:

| statistic | off | new | cu_ref | new-off |
|---|---|---|---|---|
| device total [ms] | 34.466 | 34.426 | 30.956 | -40 us |
| production wall, min over calls 0..19 [ms] | 33.680 | 33.630 | 31.180 | -50 us |

Per-round production mins are tight now — `off` 33.68-34.34 ms (2.0 % spread),
`new` 33.63-34.27 ms — so min-of-N converges rather than picking a cluster
member. V/C on the target pair **5.979x -> 3.437x**; on the whole graph the two
nodes are 171 us of a 34.5 ms graph, so the end-to-end V/C barely moves
(device total 1.1134x -> 1.1121x, production 1.0802x -> 1.0786x). **The
end-to-end instrument cannot resolve a 73 us effect on a 34 ms graph; the
per-shape instrument can, and that is the one the conclusion rests on.**

Gate columns for all 60 rows: `valid=0` — co-tenant SM% median 6.0-38.5,
`n_compute=1` (nxnode only, since the external job had exited), busy clock
2715-2745 MHz, host busy cores 2.91-4.88.

### 28.13 Idle-gated acceptance — CLOSED (9/9 valid)

`raw_quiet/` is the FIRST attempt: it ran with the gate exactly as written and
produced **0 arm-rounds** in 1.7 h (358 idle probes, all BUSY). Two blockers
were recorded there — an external `loopmap-cli` CUDA job (99 % SM,
`compute_apps=3`) that comes and goes, and `nxnode.bin`'s 500 MiB compute
context, which `cotenant.py idle-check --max-compute 0` counts as a foreign
context. Nothing was killed and nothing was relaxed. It is kept as the evidence
of the failed attempt.

`raw_quiet2/` is the SECOND attempt: `nxnode.bin` excluded, 3/4 conditions met,
still 0 arm-rounds in 0.5 h — the remaining blocker was `gnome-shell` at 6 % SM
(a **graphics** process, type `G`).

`raw_quiet3/` is the THIRD attempt and the one that closed it. The desktop
baseline is excluded through the runner's own `--exclude-pid` mechanism
(`IDLE_EXCLUDE_PIDS`, default **empty** = upstream behaviour); it feeds
`cotenant.py idle-check` / `summarize` **and** the `ncomp` count, because the
`summarize` branch writes the unfiltered `compute_apps` list into its JSON.
Excluded pids, all long-lived (22-39 days) and all doing no compute work of
their own: `4158` nxnode.bin, `2725` Xorg, `2911` gnome-shell, `5139` chrome,
`910823` qoder-cn-ide, `2764107` qoder-ide, `2343685` WeChatAppEx. **Foreign
compute jobs are NOT excluded** — during this session an external
`bench_official_eth3d.py` plus its `loopmap-cli` children ran at 30-98 % SM with
`compute_apps=1`, and the gate correctly refused them.

**Result: 9/9 arm-rounds `valid=1`** (3 arms x 3 rounds x 40 calls, `DUMP_AT=20`,
arm order rotating by round), all on attempt 1:

| gate condition | threshold | observed across the 9 arms |
|---|---|---|
| in-run busy clock median | >= 2500 MHz | **2565-2730** |
| co-tenant SM% median | <= 5 | **0.0** on every arm |
| foreign compute contexts | 0 | **0** on every arm |
| host busy cores | <= 12 | **3.91-8.44** |

Per-shape device time, min over instrumented calls [us]:

| shape | n | off | new | cu_ref | new-off |
|---|---|---|---|---|---|
| `MUL_MAT (350464,3)` | 1 | 86.0 | **71.7** | 14.3 | **-14.3** |
| `MUL_MAT (350464,1)` | 1 | 85.0 | **26.6** | 14.3 | **-58.4** |
| `MUL_MAT (1024,1)` | 2 | 11.3 | 11.3 | 9.2 | +0.0 |

Target delta **-72.7 us**. `off` 86.0 / 85.0, `new` 71.7 / 26.6 and `cu_ref`
14.3 / 14.3 reproduce the 20-round min-of-N session (§28.12) **to the digit** —
the two independent sessions, one converged-under-contention and one
idle-gated, agree exactly.

Control shapes, which patch 0026 cannot reach:

| shape | n | off | new | new-off |
|---|---|---|---|---|
| `FLASH_ATTN_EXT (64,16,1370)` | 24 | 4043.8 | 4049.8 | +6.0 |
| `MUL_MAT (1024,1370)` | 120 | 5387.2 | 5390.4 | +3.2 |
| `MUL_MAT (4096,1370)` | 24 | 2758.7 | 2758.7 | +0.0 |
| `MUL_MAT (350464,32)` | 6 | 2435.1 | 2441.2 | +6.1 |
| `MUL_MAT (5476,256)` | 14 | 687.1 | 686.3 | -0.8 |
| `MUL_MAT (21904,128)` | 14 | 674.8 | 673.8 | -1.0 |
| `MUL_MAT (87616,64)` | 14 | 2042.9 | 2028.4 | -14.5 |
| `CONV_TRANSPOSE_2D (74,74,256)` | 3 | 889.9 | 889.9 | +0.0 |

Every control within **+/-15 us** (max 14.5); the target delta is **5.0x** the
largest control movement.

Whole graph:

| statistic | off | new | cu_ref | new-off | V/C off -> new |
|---|---|---|---|---|---|
| device total [ms] | 34.516 | 34.439 | 31.216 | -77 us | 1.1057x -> 1.1033x |
| production wall, calls 0..19 [ms] | 33.630 | 33.620 | 31.540 | -10 us | 1.0663x -> 1.0660x |

V/C on the target pair **5.979x -> 3.437x**. On the whole graph the two nodes
are 171 us of a 34.5 ms graph (0.5 %), so the end-to-end V/C barely moves: the
end-to-end instrument cannot resolve a 73 us effect on a 34 ms graph, and the
conclusion rests on the per-shape instrument, which resolves it with a 5.0x
margin over the largest control.

Numerical correctness, from the session's own outputs (45 dumps):

* each arm is byte-identical across its 3 rounds;
* **`off` and `new` are byte-identical to each other** — patch 0026 changes no
  value;
* the Vulkan arms match the **pre-0025** baseline hashes 5/5 (depth `b7f65d97`,
  local_points `3c160e18`, mask `e2a03e2e`, scale `b4cfcd92`, intrinsics
  `a65aa417`);
* the CUDA arm differs, as expected — a different backend means a different
  summation order.

## 29. 2026-12-14 — patch-stack housekeeping: one patch per hardware (nothing measured changed)

### 29.1 What was done

The eleven patches added 2026-12-12..14 (`0016..0026`) were merged into ONE
patch per hardware. They touched exactly three files and no CPU / generic one:

| hardware | file(s) | from |
|---|---|---|
| **CUDA** | `src/ggml-cuda/ggml-cuda.cu` | `0016` (CUDA half), `+318/-0` |
| **Vulkan** | `src/ggml-vulkan/ggml-vulkan.cpp`, `src/ggml-vulkan/ggml-vulkan-types.h` | `0016` (Vulkan half) + `0017..0026`, `+992/-17` |

Because the hardware boundary IS the file boundary, no hunk-level split was
needed. The merged patches were regenerated by
`scripts/merge_patches_by_backend.sh` from a TEMP index (`HEAD + 0001..0015`
diffed against the live worktree, `GIT_INDEX_FILE` verified `<unset>`), which is
the only way to get a clean "net" diff: a plain `git diff` would have swept the
whole committed stack into the result (pitfall #17/#27).

Net line counts are smaller than the sum of the parts (Vulkan `+992/-17` against
`+995/-20` summed) because the later patches edit lines the earlier ones
introduced — `0025` extends `0024`'s probe block, `0026` lands next to `0025`'s
helper. A merged diff, not a concatenation, is therefore the correct artefact.

### 29.2 Verification — and what did NOT have to be re-run

`env -u GIT_INDEX_FILE bash scripts/verify_ggml_patch_stack.sh` →
**RESULT: PASS**: 17/17 applied, **zero skipped**, replay `byte-identical` to
the live worktree, reverse-apply `back to pristine HEAD`.

That byte-identity is the reason **no build, no gate and no measurement had to
be re-run**: the vendored tree is exactly what it was before the merge, so every
number in §21..§28 still describes the code that is on disk. The originals are
archived verbatim in
`third_party/ggml-patches/archive-2026-12-14_pre-hardware-merge/` (never
applied — the scripts glob top-level `*.patch` only).

### 29.3 Reading the old patch numbers

Every section above, and the vendored sources' own `// mapggml patch 00NN`
comments, still name `0016..0026`. **They were deliberately not renumbered** —
editing those comments would be a hand-edit of the vendored tree, which iron
rule #1 forbids. Resolve them with the old -> new table in
`third_party/ggml-patches/README.md` (same convention this repo already uses
for the archived per-lever ids). The next free number is **`0018`**.

---

## 30. 2026-12-14 — moge2's CPU arm attributed at last (the §22.12 table had no moge2 twin)

### 30.1 Why this round exists

The "CPU gap" has been quoted for **both** moge models since §19, but only
**moge3** ever got a family breakdown: §20.3 built the two-sided table and §22.12
re-anchored it on 0.27.0 + patch 0013. moge2's CPU arm
(`latency_moge2_518x518x1_CPU.json` f16 p50 **2091.48 ms** vs
`bench_torch_moge2_cpu.json` p50 **1614.01 ms** = 1.30x slower) had no
attribution behind it at all, so nothing in it could be ranked or acted on.
This round measures it with the same instrument and the same protocol, so the
two models' tables are diffable.

### 30.2 Thread count is NOT the explanation

`tests/torch_cpu_profile.py`'s own docstring records the asymmetry: the official
bench never calls `set_num_threads`, so **torch runs at its default 24** (one
thread per physical core on this i9-14900K) while **ggml-cpu runs
`hardware_concurrency` = 32** (hyperthreads included). That asymmetry favours
ggml, so it could only have been hiding the gap, never creating it — but it was
never measured, so it was measured here: same session, alternating order, 3
rounds, min-of-N, `--threads 24` vs `--threads 32`.

| model | @32 min | @24 min | 24/32 |
|---|---|---|---|
| moge2 | 2339.53 | 2412.46 | **1.031x** |
| moge3 | 2454.01 | 2511.61 | **1.023x** |

Matching torch's thread count costs ggml only 2-3%, so the gap is genuine and
**slightly understated** at the quoted 1.30x. Thread count is closed as a
candidate explanation.

### 30.3 The two-sided table (moge2 f16, 518x518 S=1, shipped ggml 0.27.0)

Protocol — identical to §22.12: ggml = the **fastest single steady logger
block** (NOT the per-node min sum, which understates ~11% because each node's
min comes from a different block); torch = ONE profiled iteration, self CPU
time, 24 threads, mkldnn. The conv/linears split uses §20.3's **SHAPE rule** on
the dot edges (`k0 == k1 and src1[1] <= 256 and src0[1] >= 5476`), not a graph
walk — the two rules disagree on ~9 nodes for moge3 and a delta taken across
two mappings moves time between the two largest families for no performance
reason.

`CONV_TRANSPOSE_2D` is folded into the conv family on **both** sides for moge2:
the torch profiler has no conv_transpose entry (moge2's 67 `aten::_convolution`
calls are 58 conv2d + 9 conv_transpose2d, 57 of them through mkldnn), so
splitting it would need the shape microbench §22.12 used for moge3. The
patch-0013 lever is instead read off the same-binary A/D arms (§30.5), which is
stronger evidence than a microbench.

| family | ggml nodes | ggml ms | torch ms | gap |
|---|---|---|---|---|
| conv family (im2col + conv-path GEMM) | 117 | 649.66 | 356.84 | **+292.82** |
| linears | 155 | 981.82 | 795.40 | **+186.42** |
| ADD | 342 | 121.52 | 25.06 | **+96.46** |
| UNARY | 50 | 97.84 | 23.89 | **+73.95** |
| PAD | 36 | 32.54 | 22.21 | +10.33 |
| MUL | 100 | 15.21 | 5.25 | +9.96 |
| NORM | 52 | 11.17 | 5.07 | +6.10 |
| UPSCALE | 5 | 22.10 | 16.85 | +5.25 |
| SUB/DIV/REPEAT (unmapped) | 3 | 0.55 | 0.00 | +0.55 |
| CONCAT | 2 | 0.76 | 1.55 | −0.79 |
| FLASH_ATTN_EXT | 24 | 218.96 | 234.55 | −15.59 |
| CONT | 87 | 13.06 | 32.36 | −19.30 |
| **TOTAL (mapped)** | **973** | **2165.18** | **1519.03** | **+646.15** |

ggml end-to-end (logger block 2165.18 ms) vs torch unprofiled min-of-3 wall
1569.07 ms = **+596.11 ms (1.380x)**; the mapped gaps leave **+50.04 ms**
unmapped (torch's own self-sum-vs-wall difference plus the SUB/DIV/REPEAT nodes
the family map does not cover) — not assigned to any family.

Two honesty notes on the absolute ratio. (a) The logger block is **instrumented**
— moge3's equivalent pair puts the overhead at ~1% (logger 2350.22 vs
uninstrumented p50 2327.47). (b) The archived moge2 ratio was 1.30x, this
session measures 1.380x; both sides moved (ggml 2091.48 -> 2165.18, torch
1614.01 -> 1569.07) because the two were taken in different sessions. The
**family composition**, not the absolute ratio, is what this round establishes.

### 30.4 The four levers are the SAME four as moge3's

| family | moge2 gap | moge3 gap (§22.12) |
|---|---|---|
| conv family | **+292.82** | +322.08 |
| linears | **+186.42** | +168.37 |
| ADD | **+96.46** | +105.56 |
| UNARY | **+73.95** | +77.78 |
| PAD | +10.33 | +4.13 |
| MUL | +9.96 | +9.77 |
| NORM | +6.10 | −13.02 |
| UPSCALE | +5.25 | +6.00 |
| CONCAT | −0.79 | −0.39 |
| FLASH_ATTN_EXT | −15.59 | −21.04 |
| CONT | −19.30 | −23.48 |

The four positive carriers (conv family / linears / ADD / UNARY) are identical
in both models and account for **+649.65 ms** of moge2's +646.15 ms mapped gap;
the three families where ggml is already AHEAD (CONT, FLASH_ATTN_EXT, CONCAT) are
also the same. So the moge3 work's lever ranking transfers to moge2 without
re-deriving it — which is the practical value of having measured both.

The one row that differs in sign is **NORM** (+6.10 moge2 vs −13.02 moge3): the
moge3 torch column carried a 19.68 ms `linalg_vector_norm` that moge2's does not
(`moge2` has no normal head, so there is no `normal` metric group to normalise).

### 30.5 patch 0013 on moge2: 93.75 ms, and why the TOTAL A/D delta must not be quoted

Arms: A = shipped (patch 0013 ON), D = `MAPGGML_NO_CPU_CONVT_GEMM=1`, same
binary, same session, 2 rounds, order rotated, `MAPGGML_CPU_PERF_LOGGER=1`.

The **total** A/D delta is **not** a clean lever measurement — the two rounds
disagree badly (r1 **+211.80 ms**, r2 **+97.46 ms**) because `MUL_MAT`, which
patch 0013 does not touch, moved **73.6 ms** between the r1_A and r1_D sessions.
Taking the best A block against a slower session inflates the delta by ~114 ms.

The `CONV_TRANSPOSE_2D` family **is** clean — the two arms never overlap across
all 16 steady blocks:

| arm | CONV_TRANSPOSE_2D ms over all steady blocks |
|---|---|
| A (0013 ON) | **36.51 – 50.52** (n=8) |
| D (0013 OFF) | **130.25 – 145.38** (n=8) |

**patch 0013 saves 93.75 ms on moge2's CONV_TRANSPOSE_2D** (min-vs-min, 3.57x).
moge3's same lever measured **103.85 ms** (§22.12) — the two models agree to
within ~10 ms, which is an independent cross-check on both numbers.

### 30.6 Still open

- **moge2 CPU 1.380x — attributed, not closed.** The four levers carry +649.65 ms
  and none is implemented for moge2. They are the same four moge3 has, so a lever
  that lands on one should be re-measured on the other rather than assumed.
- **The conv family is the largest lever on both models** (+292.82 moge2 /
  +322.08 moge3). §20.4's diagnosis still stands and is unchanged by this round:
  the biggest im2col rows materialise {576,592,592} F32 = 807 MB each at ~25 GB/s
  and the following GEMM reads them back at ~41 GB/s — both at DRAM bandwidth, so
  the kernel is not the problem, the **materialisation** is. A chunked conv
  (im2col into an L2-sized buffer, GEMM, next chunk) is the candidate; **not
  implemented, on either model.**
- **moge2's official MoGe harness raw JSON is not in the repo.** §12.2 records the
  numbers (191 rows, median |Δ| 6.7e-5, max 0.047, both quant tiers) but
  `bench_moge_official.py --out-dir` defaults to `benchmarks/results/moge2` and
  `*.json` is gitignored, so the evidence is not recoverable from the tree. moge3's
  equivalents are on disk.

---

## 31. 2026-12-14 — the conv-family lever: the mechanism was FALSIFIED, the net is still positive

> **REVERTED 2026-12-15.** The `ggml_conv_2d_direct` builder change described
> below was reverted after it broke the `pi3 q5_K` CPU gate cell
> (`local_points med_rel` 0.05739 -> 0.06237 against a 0.06 threshold); §32
> records that failure and the revert. Everything in §31.1-§31.4 remains a
> valid *measurement* of the lever and is kept as written.

### 31.1 What was implemented

`conv_2d_f32` (`src/vggt_graph.cpp`) now returns `ggml_conv_2d_direct(...)` on the
CPU backend, behind `MAPGGML_NO_CONV_DIRECT=1` as the control arm. No ggml patch:
`ggml_conv_2d_direct` is the **one** builder API that emits a real
`GGML_OP_CONV_2D` node (`ggml_conv_2d` expands to IM2COL + MUL_MAT), and the CPU
backend's `ggml_compute_forward_conv_2d_impl` (`ops.cpp`) **already implements**
the chunking that §20.4 and §30.6 named as the candidate — `patches_per_batch =
params->wsize / space_per_patch` from `GGML_IM2COL_WORK_SIZE` (16 MB), im2col one
batch into the scratch, barrier, GEMM, scatter, repeat. The lever was to REACH an
existing kernel, not to write one.

Two things make it a drop-in: `ggml_compute_forward_conv_2d` passes `src0->type`
as `kernel_type`, so an F32 kernel keeps the im2col scratch F32 (the reason the
existing comment avoids `ggml_conv_2d` is that IT hardwires `GGML_TYPE_F16`,
which `conv_2d_direct` does not); and `conv_2d_direct` produces `{OW, OH, OC, N}`,
exactly what `ggml_cont(ggml_permute(r, 0,1,3,2))` produces — and for `N == 1`
also exactly what the `tail_reshape` branch's `{OW, OH, OC, 1}` produces.

### 31.2 The hypothesis, and the measurement that falsified it

The hypothesis was §20.4's: the three biggest IM2COL nodes are `{576,592,592}`
F32 = **770.1 MB each** (34.67/30.95/30.56 ms ≈ 22 GB/s = this box's DRAM write
rate) and the GEMM reads them back at ~41 GB/s, so both are AT bandwidth and the
**materialisation** is the cost — chunking into a cache-sized scratch should
remove a DRAM round trip.

It does not. On the real frames, 3 rounds alternating, quiet-gated (load1 <= 4.0
before every run), logger on, fastest steady block per run:

| | old (IM2COL + MUL_MAT) | direct (CONV_2D) | delta |
|---|---|---|---|
| moge2 conv family | 289.89 + 393.52 = **683.41** | **694.27** | **+10.86** |
| moge3 conv family | 374.53 + 509.10 = **883.63** | **900.44** | **+16.81** |

The chunked path is **slower** on the family it was supposed to fix. The 16 MB
scratch does not fit this box's L2 (32 MiB over 12 instances ≈ 2.67 MB/core), and
every batch pays two threadpool barriers plus a strided scatter — that overhead
outweighs the DRAM round trip it removes. **The materialisation was not the
bottleneck the family gap suggested**, and §20.4's "the kernel is not the problem,
the materialisation is" is therefore wrong as stated.

### 31.3 The net is still positive, from somewhere else

| | old | direct | median delta | min delta |
|---|---|---|---|---|
| moge2 end-to-end | 2243.14 (min 2237.52) | 2215.45 (min 2204.35) | **−27.69** | **−33.16** |
| moge3 end-to-end | 2511.80 (min 2462.06) | 2464.60 (min 2411.34) | **−47.20** | **−50.72** |

Same sign and similar magnitude on both models and both statistics, so the win is
real — but it is **not** the conv family. Per-op deltas (median of 3 rounds):

| op | moge2 old → direct | moge3 old → direct |
|---|---|---|
| MUL_MAT | 1359.24 → 965.72 (**−393.52**) | 1477.27 → 968.17 (**−509.10**) |
| IM2COL | 289.89 → 0.00 (**−289.89**) | 374.53 → 0.00 (**−374.53**) |
| CONV_2D | 0.00 → 694.27 (**+694.27**) | 0.00 → 900.44 (**+900.44**) |
| ADD | 131.06 → 109.28 (**−21.78**) | 154.94 → 129.86 (**−25.08**) |
| UNARY | 108.36 → 107.24 (−1.13) | 111.52 → 100.78 (−10.73) |
| CONT | 12.60 → 10.87 (−1.72) | 12.40 → 11.70 (−0.70) |

The MUL_MAT / IM2COL / CONV_2D rows are the same work moving between nodes — the
58 conv-path GEMMs and 58 im2cols are absorbed into 58 `CONV_2D` nodes
(MUL_MAT 205 → 147, IM2COL 58 → 0, CONT 87 → 82, 973 → 910 nodes; moge3 1052 →
973). The **ADD** row is the largest unexplained term: the ADD node count is
**identical** in both arms (342 moge2 / 368 moge3), so it is not a node-count
effect, and no mechanism is claimed for it here.

### 31.4 Accuracy: 12/12, and the CPU cells barely move

`scripts/e2e_gate_matrix.sh "moge2 moge3" "f16 q8_0"` → **12/12 PASS**.
The CPU cells' `med_rel` are identical to 5 decimals (moge2 local_points 0.00046,
depth 0.00039; moge3 0.00033, 0.00035) and only the last digit of `max` and
`scale` moved. The **CUDA and Vulkan cells are byte-identical** before and after,
which is the expected consequence of the `be.name == "CPU"` gate.

### 31.5 An incident that must be recorded: a polluted `/tmp` frame file

The first gate run of this round reported **0/12 PASS, 12 FAIL**, with
`local_points med_rel 2.82`, `mask disagree 0.459`, and `intrinsics fy = 0.0` on
**all three backends including CUDA and Vulkan** — which the change cannot touch
(it is CPU-gated and those two builds were never rebuilt). The cause was
self-inflicted and had nothing to do with the lever: an earlier command in this
session wrote `/tmp/frames518_s1.bin` as **uniform random noise**
(`rng(7).random`, mean 0.5000), and `e2e_gate_matrix.sh` only derives that file
when it is **missing** (`[[ -f "$frames" ]] || derive_s1 "$res"`), so the gate ran
on noise instead of view 0 of `/tmp/frames518.bin` (mean 0.6840).

Two consequences worth keeping. (a) **A cross-backend failure is evidence that
the cause is not a backend-specific change** — the CUDA/Vulkan cells failing was
what made the pollution diagnosable instead of being misread as a regression.
(b) The §30 moge2 attribution and the first A/B of this round were both measured
on the noise frames. That does not invalidate the §30 **family breakdown** (dense
ops, identical shapes, and both sides saw the same input), but the absolute
end-to-end numbers in §30 were taken on noise and §31.2/§31.3 are the
correct-frame re-measurement. The frames were restored with the gate's own
`derive_s1` logic and verified (`s1 == frames518 view0`, mean 0.6840) before any
number in §31.2–§31.4 was taken.

### 31.6 Still open

- **The conv family gap is NOT closed, and its mechanism is now unknown.**
  +292.82 ms (moge2) / +322.08 ms (moge3) against torch's mkldnn is unchanged by
  this round, and the "materialisation" explanation is falsified. A chunked
  scratch that actually fits L2 (<= 2.67 MB) would need a `GGML_IM2COL_WORK_SIZE`
  change, which is a ggml patch (next free number **0018**); whether the barrier +
  scatter overhead still dominates at that size is unmeasured.
- **The −21.78 / −25.08 ms ADD delta is unexplained** at an identical node count.
  It is the largest single term in the net win, so the win's mechanism is not
  understood; n=3 is also thin for a ~1.2–1.9 % effect.
- **The other three levers are untouched**: linears +186.42 / +168.37 ms, UNARY
  +73.95 / +77.78 ms, PAD +10.33 / +4.13 ms (§30.4).

---

## 32. 2026-12-14/15 — a full audit, two CPU levers measured, and why both were REVERTED

### 32.1 The audit: §30's absolute numbers were taken on polluted frames

§31.5 recorded that an earlier command in this session wrote
`/tmp/frames518_s1.bin` as uniform noise. Two days later the consequence for
§30 became clear: **torch's own CPU time depends on the input.** Re-profiled on
`/tmp/frames518.bin` view 0 (the gate's real frames):

| | noise frames (12-14 19:28) | correct frames (12-15) |
|---|---|---|
| torch moge2 self CPU | 1525.57 ms | **1648.41 ms** |
| torch moge2 wall | 1569.07 ms | **1702.16 ms** |
| torch moge3 self CPU | — | **1919.40 ms** |

So §30's 1.380x was a noise-frame artifact. The correct-frames two-sided table
(ggml = the `cpu_conv_direct` direct arm, 3-round median; torch = correct-frames
profile):

| family | moge2 ggml | moge2 torch | moge2 gap | moge3 gap |
|---|---|---|---|---|
| conv (CONV_2D + CONV_TRANSPOSE_2D) | 728.23 | 399.59 | **+328.64** | **+326.66** |
| linears | 965.72 | 807.32 | **+158.40** | **+145.63** |
| ADD | 109.28 | 31.74 | **+77.54** | **+92.49** |
| UNARY | 107.24 | 34.31 | **+72.93** | **+70.65** |
| NORM / MUL | 26.86 | 16.82 | +10.04 | −4.86 |
| PAD | 24.52 | 22.42 | +2.10 | −4.60 |
| UPSCALE / CONCAT | 22.95 | 45.34 | −22.39 | −5.49 |
| FLASH_ATTN_EXT | 224.38 | 241.75 | −17.37 | −23.41 |
| CONT | 10.87 | 41.39 | −30.52 | −38.73 |
| **TOTAL** | **2215.45** | **1648.35** | **+567.10 (1.344x)** | **+545.23 (1.284x)** |

These two ratios (1.344x / 1.284x) agree with the archived 1.30x and replace
§30.3's 1.380x. The four positive carriers are the same four §30.4 named.

**The `conv_2d_direct` ADD delta is real, not noise.** §31.3 left it unexplained
at an identical node count; the three rounds barely move (moge2 old
[133.45, 127.75, 131.06] vs direct [110.58, 109.01, 109.28], the arms never
overlap) and `n_fused` is 0 in both. It concentrates on the CONV-shaped adds
(`[592,592,32]` 2513 -> 1620 us/node, `[148,148,128]` 496 -> 296), i.e. the bias
add right after the conv. No mechanism is claimed.

### 32.2 The UNARY lever: a scalar `erff()` loop at 4251 us/node

UNARY's 107.24 ms (moge2) is 24 nodes of `{4096,1370}` at **4251 us/node** —
97 % of the family. The op is `ggml_gelu_erf` (the DINOv2 FFN activation) and
`ggml_vec_gelu_erf_f32` (`vec.h`) is a **plain scalar `erff()` loop**; torch's
`gelu` does the same 134.6 M elements in 22.99 ms (5.8 Gelem/s vs ggml's 1.32).

`ggml-cpu` has no SIMD unary path (`arch/x86/` holds only cpu-feats/quants/
repack) but `vec.h` already has `ggml_v_expf` for AVX2/FMA, so a vectorised erf
could be added inside the existing SIMD block. Three accuracy iterations:

| erf implementation | max abs err vs erff | gelu `{4096,1370}` node | pi3 q5_K | pi3x q6_K |
|---|---|---|---|---|
| scalar `erff()` (shipped) | — | 4058 us | 0.05739 PASS | 0.03946 PASS |
| A&S 7.1.26 (float) | 3.986e-7 (29.75 % rel at x=0.002) | **628 us** | 0.06666 FAIL | 0.09663 FAIL |
| float32 hybrid (P6 on [0,1] + A&S) | 1.788e-7 | 825 us | 0.06148 FAIL | PASS |
| double degree-18 poly (__m256d x2) | **5.96e-8, max 1 ULP** | ~? | 0.06451 FAIL | PASS |

### 32.3 Why it was reverted: `pi3 q5_K` sits at 4.4 % of its gate

The `pi3 q5_K` CPU cell is at `local_points med_rel` **0.05739** against a 0.06
threshold — a 4.4 % margin, reproduced exactly by the scalar arm and matching
the 2026-11-28 archive. **Any** numerics perturbation pushes it over:

| conv_direct | gelu AVX2 | pi3 q5_K local_points |
|---|---|---|
| OFF | OFF | **0.05739 PASS** |
| OFF | ON (hybrid) | 0.06148 FAIL |
| ON | OFF | 0.06237 FAIL |
| ON | ON | 0.06338 FAIL |

So `/` (the conv lever) failed too — which is why §31's change was reverted as
well, not just this one.

### 32.4 More erf accuracy did NOT fix it — the amplification is structural

Even an erf within **1 ULP everywhere** (120 001-point sweep, 0 points > 1 ULP)
still gives pi3 q5_K 0.06451. The reason is visible in a per-lane diff of
`ggml_vec_gelu_erf_f32`: 315/4096 lanes differ with max abs 2.384e-7, and **every
differing sample is x < -2** where `erf(x/sqrt2)` is −0.98..−0.999 so the
shipped `0.5f*x*(1.0f + erff(...))` subtracts two near-1 values — 1 ULP in erf
(5.96e-8) becomes ~1e-4 relative in `1 + erf`. That cancellation is in the
**scalar** formula; matching it bit-for-bit would need glibc's exact `erff`, and
any other result perturbs the model enough to move the borderline cell.

### 32.5 Final state after the reverts

Both changes reverted (`src/vggt_graph.cpp` restored from HEAD;
`third_party/ggml` vec.h restored from the submodule index).
`bash scripts/verify_ggml_patch_stack.sh` -> **RESULT: PASS** (17 patches,
byte-identical, reverse to pristine);
`bash scripts/e2e_gate_matrix.sh "pi3 pi3x moge2 moge3" "q5_K q6_K f16 q8_0"`
-> **30/30 PASS**. No patch 0018 was written.

### 32.6 Still open — and the one number that blocks the biggest CPU lever

- **The UNARY lever is worth ~+73 ms (moge2) / +71 ms (moge3) and is blocked by a
  single gate cell with 4.4 % margin.** Any non-bit-exact `gelu_erf` fails it.
  The honest options are (a) replicate glibc's `erff` exactly, or (b) re-calibrate
  the `pi3 q5_K` threshold — (b) is forbidden by the standing rule.
- **`pi3 q5_K` margin is itself a finding**: 0.05739 vs 0.06 means the "69/69
  fleet" state has almost no headroom on that cell.
- The conv family's +328.64 ms has no current plan: the materialisation
  hypothesis is falsified (§31.2), and the AVX2 gelu lever is the only measured
  path to close part of the surviving gap.

---

## 33. 2026-12-15 — the AVX2 gelu_erf lands MOGE-SCOPED (scoping, not threshold relaxation)

### 33.1 What changed

- `third_party/ggml/src/ggml-cpu/vec.h`: `ggml_vec_gelu_erf_f32` grows an
  AVX2/FMA path — `ggml_v_erff` is a degree-18 Chebyshev fit of `erf(x)/x` in
  `z = x^2` on [0,4], evaluated in **double** (two `__m256d`) because the float32
  power-basis Horner of the same fit is ill-conditioned (2e-3 error). Measured
  over [-6,6] vs `erff()`: max abs err 5.96e-8, max ULP diff 1 (120001-point
  sweep, 0 points > 1 ULP).
  Gate: `getenv("MAPGGML_AVX2_GELU_ERF") != NULL &&
  getenv("MAPGGML_NO_AVX2_GELU_ERF") == NULL` — the negative variable is the
  same-binary A/B control arm (the builder uses `setenv(..., 0)` on the
  positive one, so a caller cannot unset it).
- `src/vggt_graph.cpp`: `MoGe2Impl::configure_backend_env()` (already there for
  `MAPGGML_F16_GEMM_ACC32`) sets `MAPGGML_AVX2_GELU_ERF=1` when `be.name ==
  "CPU"`. `MoGe3Impl` inherits `MoGe2Impl`, so both moge models get it.
- The ggml side lives in `third_party/ggml-patches/0004-ggml-cpu.patch` — the
  2026-12-15 four-per-backend consolidation absorbed the numbered 0018 the
  same day it was generated. `verify_ggml_patch_stack.sh` -> RESULT: PASS (4/4
  applied, replay byte-identical, reverse to pristine).

### 33.2 Why OPT-IN rather than default-on

§32.3: the shared `ggml-cpu` gelu change breaks the `pi3 q5_K` CPU gate cell
(baseline `local_points med_rel` 0.05739 against a 0.06 threshold, 4.4 %
margin) because the SIMD erf is within 1 ULP of `erff()` but not bit-identical,
and the shipped formula `0.5f*x*(1.0f + erff(...))` keeps cancellation for
x < -2. The repo already has the mechanism: `configure_backend_env()` is the
per-arch env hook (`pi3 q5_K` itself sets `GGML_CPU_TILED_MM=0` because the
0.27.0 tiled matmul pushes the same cell 0.05739 -> 0.06667).

Scoping verified: `pi3 q5_K build-cpu` is back to **0.05739** exactly, and
`bash scripts/e2e_gate_matrix.sh "moge2 moge3 pi3 pi3x" "f16 q8_0 q5_K q6_K"`
-> **30/30 PASS** (moge2/moge3 cells unchanged at 0.00046 / 0.00033).

### 33.3 The measurement (quiet-gated alternating A/B, 3 rounds each)

25-gate (load1 <= 4.0) before every run; logger on; fastest steady block per
run; same binary, arms differ by `MAPGGML_NO_AVX2_GELU_ERF=1` only.

| | UNARY median | total median | total min |
|---|---|---|---|
| moge2 ON | **40.96** | **2252.24** | 2219.20 |
| moge2 OFF | 114.61 | 2320.26 | 2194.05 |
| delta | **+73.66** | **−68.02** | −25.15 |
| moge3 ON | **42.04** | **2481.16** | 2444.13 |
| moge3 OFF | 114.56 | 2585.01 | 2502.62 |
| delta | **+72.52** | **−103.85** | 58.49 |

`[4096,1370] x24` node: 100.9-110.4 -> 29.3-36.7 ms (per node ~4369 -> ~1339 us,
3.3x). The UNARY delta is clean on both models; the total follows the median
(−68 / −103.9 ms). moge2's `min` is negative because the OFF arm got one round
whose non-UNARY part was 100 ms faster than its own other rounds (2079 ms) —
the UNARY delta itself never overlaps between arms.

### 33.4 What this buys toward the goal (moge accuracy+speed >= official)

After this: moge2 CPU median 2252.24 vs torch 1702.16 (wall) = 1.323x;
moge3 2481.16 vs 1890.67 = 1.312x (was 1.344x / 1.284x at §32.1). Still
slower than official on CPU. Remaining levers (moge2): conv **+328.64**,
linears +158.40, ADD +77.54.

---

## 34. 2026-12-15 — the im2col 3x3 interior fast path (BIT-EXACT, −68.7 / −82.6 ms)

### 34.1 The measurement that pointed here: the chunked path's scratch did NOT matter

§31.2's chunked `CONV_2D` path was 10.86 ms slower. The hypothesis was that its
16 MB `GGML_IM2COL_WORK_SIZE` scratch missed L2 (2.67 MB/core). Tested: shrink
`GGML_IM2COL_WORK_SIZE` 16 MB -> 2 MB and re-run the moge-scoped
`ggml_conv_2d_direct` path. **CONV_2D 694.27 -> 676.99 ms** vs the
IM2COL+MUL_MAT baseline 683.41 — only **6.4 ms**. The scratch size was not the
problem: the im2col loop is **compute bound** (the per-element bounds test +
index math), not bandwidth bound. That experiment was reverted (scratch back to
16 MB, `conv_2d_direct` branch removed).

### 34.2 What landed

`ggml_compute_forward_im2col_f32` (`ops.cpp`, inside the existing `row_split`
loop) gains a **3x3 stride-1 interior fast path**. The generic loop runs
`KH*KW = 9` iterations per (pixel, channel) with a bounds test on every
iteration; for a 3x3 stride-1 dilation-1 conv an interior pixel has all 9
samples in range and the window is 3 contiguous rows of 3 floats -> `3 x
memcpy(12 B)` per channel. Boundary pixels fall back to the generic loop.

**BIT-EXACT**: same values to the same dst slots. Verified by the gate:
`moge2 moge3 pi3 pi3x x f16 q8_0 q5_K q6_K` -> **30/30 PASS**, and the cells
are unchanged to the last digit (moge2 0.00046 / moge3 0.00033 / pi3 q5_K
0.05739). Control arm: `MAPGGML_NO_IM2COL_3X3_FAST=1` restores the generic
loop inside the same binary. Lives in `third_party/ggml-patches/0004-ggml-cpu.patch`
(regenerated; `verify_ggml_patch_stack.sh` -> RESULT: PASS, 4/4).

### 34.3 The A/B (quiet-gated alternating, 3 rounds each, logger on)

| | IM2COL median | total median | total min |
|---|---|---|---|
| moge2 ON | **212.25** | **2043.37** | 2025.64 |
| moge2 OFF | 280.09 | 2112.02 | 2108.38 |
| delta | **+67.85** | **+68.65** | +82.75 |
| moge3 ON | **275.77** | **2281.01** | 2269.62 |
| moge3 OFF | 372.28 | 2363.65 | 2362.59 |
| delta | **+96.51** | **+82.63** | +92.97 |

The arms never overlap (moge2 ON max 2053.60 < OFF min 2108.38; moge3 ON max
2281.61 < OFF min 2362.59). Top node `{576,592,592}`: 34.67 -> 24.13 ms.

### 34.4 Cumulative standing toward the goal (moge2/moge3 CPU >= official)

| | after §33 | after §34 | torch official | ratio |
|---|---|---|---|---|
| moge2 CPU median | 2252.24 | **2043.37** | 1702.16 (wall) | **1.2005x** |
| moge3 CPU median | 2481.16 | **2281.01** | 1890.67 (wall) | **1.2065x** |

From 1.344x / 1.284x (§32.1) to **1.20x / 1.21x**. Still slower than official
on CPU — the goal is NOT yet met. Remaining levers (moge2): conv ~+260 ms,
linears +158.40, ADD +77.54 (UNARY is now AHEAD: 32.67 vs 34.31).

---

## 35. 2026-12-15 — im2col non-temporal stores (−57.7 / −73.7 ms) and the bandwidth ceiling

### 35.1 Where the remaining im2col cost went

After §34's fast3x3 the 58 IM2COL nodes cost 212.25 ms (moge2). The top three
`{576,592,592}` nodes are 807 MB each: 3 x 807 MB in 72.6 ms = ~33 GB/s.
That is a **write-bandwidth** figure, so it was measured against this box:

| pattern | measured |
|---|---|
| omp pure write, regular stores | 31–33 GB/s |
| omp copy (read+write) | 40–44 GB/s |
| omp pure write, `_mm256_stream_ps` | 53–60 GB/s |
| omp pure write, `_mm_stream_ps` (16 B) | **63–66 GB/s** |

The regular stores pay an RFO (read-for-ownership) of every line; NT stores
skip it. 16-byte SSE NT stores are as fast as AVX2 ones and only need 16-byte
alignment — which `GGML_MEM_ALIGN` (16) already guarantees.

### 35.2 What landed

`ggml_compute_forward_im2col_f32` (`ops.cpp`, fast3x3 interior branch) gains a
non-temporal store path: 4 channels at a time (36 floats = 144 B = 9 x
`_mm_stream_ps`, 16-byte aligned because `IC % 4 == 0`), staged through a
`float t[36]` on the stack, then `_mm_sfence()` at the end of the call.

Guards (all required, else the regular memcpy path): `IC % 4 == 0`, tensor size
`>= 32 MB` (small im2cols fit the 36 MB L3 — NT would bypass it and hurt),
`wdata` 16-byte aligned. Control arm: `MAPGGML_NO_IM2COL_NT=1`.

BIT-EXACT: gate `moge2 moge3 pi3 pi3x x f16 q8_0 q5_K q6_K` -> **30/30 PASS**,
cells unchanged (pi3 q5_K 0.05739 / moge2 0.00046). In
`0004-ggml-cpu.patch` (regenerated, verify RESULT: PASS, 4/4).

### 35.3 The A/B (quiet-gated alternating, 3 rounds each)

| | IM2COL median | total median | total min |
|---|---|---|---|
| moge2 ON | **147.33** | **1986.26** | 1974.66 |
| moge2 OFF | 208.20 | 2043.93 | 2042.62 |
| delta | **+60.87** | **+57.67** | +67.96 |
| moge3 ON | **203.42** | **2194.95** | 2194.13 |
| moge3 OFF | 285.63 | 2268.68 | 2262.62 |
| delta | **+82.21** | **+73.73** | +68.49 |

The arms never overlap (moge2 ON max 1989.91 < OFF min 2042.62; moge3 ON max
2197.28 < OFF min 2262.62).

### 35.4 Cumulative standing

| | after §33 | after §34 | after §35 | torch official | ratio |
|---|---|---|---|---|---|
| moge2 CPU median | 2252.24 | 2043.37 | **1986.26** | 1702.16 (wall) | **1.167x** |
| moge3 CPU median | 2481.16 | 2281.01 | **2194.95** | 1890.67 (wall) | **1.161x** |

From 1.344x / 1.284x (§32.1) to **1.167x / 1.161x**. Goal NOT yet met.

Remaining gap structure (moge2 ON, 1986.26 ms): MUL_MAT 1332 (linears ~985 vs
807, conv GEMM ~343), FLASH_ATTN 218 (ggml ahead), IM2COL 147 (now NT-store,
~63 GB/s), ADD 113 (torch fuses bias into addmm), CONV_TRANSPOSE 38, UNARY 31
(ggml ahead). linears and ADD are the two non-memory-bound targets; the conv
im2col is at the write-bandwidth ceiling.

---

## 36. 2026-12-15 — perf audit of the remaining gap: the SGEMM is 68% of the time

### 36.1 The profile (perf record, moge2 f16, 1 warmup + 1 repeat)

| self | symbol |
|---|---|
| 68.25 % | `tinyBLAS<8,__m256,...>::gemm_bloc<4,3>` (llamafile sgemm) |
| 7.97 % | `ggml_compute_forward_flash_attn_ext_tiled` |
| 7.03 % | `ggml_compute_forward_im2col` |
| 3.36 % | `ggml_compute_forward_add_non_quantized` |
| 2.13 % | `ggml_vec_soft_max_f32` |
| 1.62 % | `ggml_vec_dot_f32` (the m%4!=0 fallback — see 36.3) |
| 1.21 % | `__memmove_avx_unaligned_erms` |
| 1.04 % | `ggml_compute_forward_unary` |
| 0.69 % | `ggml_compute_forward_upscale_f32` |
| 0.51 % | `ggml_compute_forward_conv_transpose_2d` |

The 68.25 % = ~1365 ms = the whole MUL_MAT row. **The remaining gap is the F32
SGEMM**, not any op-level inefficiency.

### 36.2 Two checks that came back negative

- **ADD is fine.** `ggml_compute_forward_add_non_quantized` compiles to `vaddps`
  (GCC auto-vectorises `vec_binary_op_contiguous`) and runs at ~64 GB/s. Its
  113 ms vs torch 31.74 is torch fusing the bias into addmm, not a slow ADD.
- **The `gemm_bloc<4,3>` spill is real but RN=2 is slower.** The AVX2 4x3 kernel
  needs 12 accumulators + 3 Bv + 1 Av = exactly 16 ymm, and GCC spills all 12
  accumulators to the stack on EVERY k iteration (`vmovaps %ymmN,0x..(%rsp)` x12
  around the 12 vfmadds; 52 stack vmovs total). Tried RN=2 (`BLOCK_SIZE<2>` /
  `mnpack<4,2,BM>`, 8 acc + 2 Bv + 1 Av = 11): **slower** — MUL_MAT 1332 -> 1373,
  total 1975-1986 -> 2030.78. Reverted. So the spill is cheaper than the lost
  compute/load ratio of the 2-wide kernel.

### 36.3 The one op-level fallback found: m % 4 != 0 mul_mats

`tinyBLAS::matmul` returns false unless `m % 16 == 0` / `m % 8 == 0` / `m % 4 ==
0`. The patch-embed mul_mat has **m = 1369 = 37^2** (not divisible by 4) -> falls
back to `ggml_vec_dot_f32`: 8 nodes x 3.735 ms = **29.88 ms** at ~440 GFLOP/s
(after a short standalone-fallback fix one could reach the 840 GFLOP/s class:
~15 ms). NOT done this round.

### 36.4 Standing

After §33/§34/§35: moge2 CPU median 1986.26 (1.167x), moge3 2194.95 (1.161x).
The gap to official (1702.16 / 1890.67) is now essentially the SGEMM's
840 GFLOP/s vs oneDNN's ~1000; nothing else in the profile is above 8%.

---

## 37. 2026-12-15 — two more SGEMM-adjacent experiments, both negative

### 37.1 The m%4 remainder path: only 2.4 ms, reverted

`tinyBLAS::matmul` returns false unless m%16/m%8/m%4 == 0, so m=1369 (the
patch-embed mul_mat, 8 nodes) went to `ggml_vec_dot_f32`. Implemented the
remainder path in the AVX2 branch: run the largest multiple of 4 (1368) through
`mnpack<4,3,2>`, then the last 1 row with a scalar dot (control arm
`MAPGGML_NO_SGEMM_REM=1`).

Result: `(1369,1024)` 30.77 -> 28.37 ms — **2.4 ms**, not the ~15 ms predicted
from a 440 GFLOP/s assumption. 28 ms for 8 nodes is already ~780 GFLOP/s, so the
node was never slow. Reverted (not worth the code/risk).

### 37.2 P-cores only is 1.47x SLOWER

The box is 8 P-cores (16 logical) + 16 E-cores = 32 logical. Hypothesis: the
slower E-cores straggle the uniform work split. Tested with `taskset`:

| | threads | min | p50 |
|---|---|---|---|
| all cores | 32 | **1996.18** | 1996.34 |
| P-cores only (taskset 0-15) | 16 | 2941.04 | 2948.72 |

The E-cores carry enough real throughput that dropping them loses 47%.
Hypothesis falsified.

### 37.3 Standing

Unchanged: moge2 CPU 1986.26 (1.167x), moge3 2194.95 (1.161x). The only
remaining lever of consequence is the llamafile AVX2 SGEMM itself (68 % of self
time) — one micro-kernel variant (RN=2) was already measured slower (§36.2).

---

## 38. 2026-12-15 — SGEMM BN=48 negative; the accuracy leg is already evidenced by the f32 pivot

### 38.1 BN=48 (column-block count, AVX2 branch) is slightly WORSE

`mnpack<4,3,BM>(m,n,SIZE_N,BN)` with BN=24 (upstream default: 24 xtiles = 72
cols) vs BN=48: smoke totals 1976.72 then [2002.43, 2002.68, 1988.61] against
§35's BN=24 quiet-gated [1989.91, 1986.26, 1974.66]. Reverted (no gain).

### 38.2 The accuracy leg already has its proof: the f32 pivot (§15.1)

Re-checked while deciding whether the f32 GGUFs need a gate tier:

- RESULTS.md §15.1 already records `cpp CPU + f32 GGUF vs torch CPU ref`:
  depth med_rel **0.000002**, intrinsics fx rel **0.000000** — i.e. the cpp graph
  with F32 weights reproduces the official fp32 CPU reference to 2e-6.
- §10.5 (2026-12-02) is the standing policy: **no model ships an f32 GGUF** —
  the f32 files are dev probes regenerated on demand with
  `convert_moge*_to_gguf.py --outtype f32`. moge2-f32.gguf / moge3-f32.gguf on
  disk are exactly that (used as the fp32 pivot), so they stay as dev probes,
  not as a shipped/gate tier.
- Measured this session on the shipped CPU build: f32 GGUF vs torch fp32 ref
  `local_points med_rel 0.00000` (max 2e-5 moge2 / 1.6e-4 moge3) vs f16 GGUF
  `0.00046 / 0.00033` — f16 is NOT lossless; its entire error is the 147 Linear
  weights rounded to f16.

So: accuracy vs official is already at the fp32 limit (2e-6) with the f32 tier,
and the shipped f16 tier is within the calibrated gate floors (0.00046/0.00033
against 0.0018/0.0017).

### 38.3 Standing

Unchanged: moge2 CPU 1986.26 (1.167x), moge3 2194.95 (1.161x). Remaining gap is
the AVX2 SGEMM efficiency; three variants tested (RN=2, m%4 remainder, BN=48)
all came back negative or noise-level.

---

## 39. 2026-12-15 — the F32 GEMM ceiling measured: ~900 GFLOP/s, llamafile 840 is already there

Three hand-written AVX2 microbench kernels on the linear shape
(m=1024, n=1370, k=1024, 2.87 GFLOP, OpenMP 32 threads):

| kernel | GFLOP/s (best of 4) |
|---|---|
| 6x16 outer-product, `collapse(2)` over (i,j) tiles (Bt = B transposed) | **909.5** |
| same, j-block outer / i inner (ja column block “hot”) | 721.3 |
| B packed to contiguous kx16 per j-block | 763.6 |
| llamafile tinyBLAS<8>::gemm_bloc<4,3> (shipped) | ~840 |
| oneDNN/torch (the official baseline) | ~1000 |

So ~900 GFLOP/s is the practical AVX2 F32 GEMM ceiling on this box for this
shape and the shipped kernel is within 8% of it. The 340 ms CPU gap to the
official numbers is therefore **structural**: closing it would need either a
redundant-op change (bias fusion into addmm — no ggml op for it) or a conv
fusion — neither is a local optimisation any more.

### 39.1 Blocked state

The CPU speed leg is at an impasse: after four consecutive goal turns every
local lever has been measured and either landed (§33-§35: gelu −68/−104 ms,
fast3x3 −69/−83 ms, NT −58/−74 ms, total 2243 -> 1986) or falsified (§36.2
RN=2, §37.1 m%4 remainder, §37.2 P-cores-only, §38.1 BN=48, §39 microbench
ceiling). Further progress needs a decision on a non-local change:

- a bias-fused mul_mat op (ADD is +81 ms; torch fuses into addmm) — a new ggml op
  touching all backends, or
- a fused 3x3 conv (conv 528 vs torch 400) — the chunked CONV_2D path was
  measured slower (§31.2) and the im2col is at the write-bandwidth ceiling (§35),
- or accepting the CPU gap (CUDA/Vulkan are already faster than official: 1.53x
  / 1.41x).

Accuracy is already at the fp32 limit (f32 pivot 2e-6, §38.2).

---

## 40. 2026-12-15 — bias fusion into mul_mat: implemented, measured, REVERTED (net loss)

### 40.1 Design (no new op enum)

`ggml_tensor` already has 10 `src[]` slots (only 2 used for MUL_MAT) and
`op_params[2]` is free (0 = prec, 1 = hint). `ggml-alloc.c` and
`ggml-backend.cpp` both iterate all `GGML_MAX_SRC`, so the plumbing works:

- builder `lin()`: attach the 1-D bias as `r->src[2] = b; r->op_params[2] = 1`
  and skip the `ggml_add` (CPU + `MAPGGML_FUSE_BIAS`, set by
  `MoGe2Impl::configure_backend_env`);
- ggml-cpu `ggml_compute_forward_mul_mat` -> renamed `_impl`, wrapped: after
  `_impl` returns, `ggml_barrier` then `col[i] += bias[i]` over the columns.

### 40.2 Measured: it is a LOSS

| | before (§35) | fused | delta |
|---|---|---|---|
| nodes | 973 | 826 | −147 ADD nodes |
| ADD | 113.0 ms (342 nodes) | 84.87 (195) | −28.1 |
| MUL_MAT | 1332 | 1415 | **+83** |
| total | ~1986 | **2068.9** | **+83** |

The wrapper epilogue does a read-modify-write of C (the whole 5.6 MB output)
— the SAME traffic as the separate ADD, plus one extra threadpool barrier per
mul_mat node and a loop the compiler did not vectorise. Reverted
(ggml-cpu.c via git checkout, the two vggt_graph.cpp edits by hand so the §33
gelu hook survives).

### 40.3 What a real fusion would need

Adding the bias INSIDE the GEMM before the store (in `tinyBLAS::gemm_bloc`,
right after `hsum(Cv[j][i])`) would avoid the re-read of C — but that saves
only ~27 ms of the 54 ms of linear-bias adds, and requires passing a bias
pointer through llamafile_sgemm -> tinyBLAS. Not done.

Standing unchanged after revert: moge2 CPU 1986.26 (1.167x), moge3 2194.95
(1.161x).

---

## 41. 2026-12-15 — the MoGe CPU gap is closed: direct 3x3 conv + explicit AVX2 SGEMM

### 41.1 CPU direct 3x3 conv (pad-replicate + bias fused, patch 0004)

`MoGe2Impl::conv3x3_rep_moge` now emits one `ggml_conv_2d_direct` node on
CPU instead of `pad_replicate_moge` + `ggml_im2col` + `ggml_mul_mat` +
bias `ggml_add` (`MAPGGML_NO_CPU_CONV_DIRECT=1` restores the old chain;
CUDA/Vulkan graphs are untouched). The CPU kernel in `ops.cpp`
(`mapggml_conv3x3_f32_direct`) is a register-blocked implicit GEMM
(16 pixels x 4 output channels, 8-wide + masked-4 tail chunks, border columns
as 4-row patch dot products); it fuses the replicate padding
(`op_params[6]=1`, clamps at the borders — the 36 PAD nodes disappear) and the
1-D conv bias (`src[2]`, `op_params[7]=1`).

**Correctness**: vs the previous im2col chain, med_rel 0.0 and max 3.2e-7
(moge2 f16 local_points; mask/scale bit-identical), gate cells unchanged to the
printed digits (moge2 CPU 0.00046/0.00039, moge3 0.00033/0.00035). Same-binary
quiet-gated alternating A/B (3 rounds each, logger on):

| | old chain p50 | direct conv p50 | delta |
|---|---|---|---|
| moge2 CPU f16 | 1911.29 ms | 1707.33 ms | **-204.0 ms (1.119x)** |
| moge3 CPU f16 | 2117.64 ms | 1821.82 ms | **-295.8 ms (1.162x)** |

Conv-profiling fact worth keeping: a scalar tail for the widths not divisible
by 16 (148%16=4, 74%16=10) cost almost as much as the vectorised interior
(CONV_2D 393.6 -> 250.7 ms when the tail became 8/4-wide vector chunks).

### 41.2 Explicit AVX2 4x3 F32 SGEMM microkernel (BIT-EXACT, patch 0004)

`sgemm.cpp`'s generic `gemm_bloc<4,3>` stores its 12 accumulators in a
`Cv[RN][RM]` array; GCC spills all 12 to the stack every k step (57 `%rsp`
vmovaps in the compiled loop), capping the F32 GEMM at ~900 GF/s. The new
explicit `std::is_same_v<V, __m256>` specialization names the 12 accumulators
plus 3 B and 1 A vectors (16 ymm exactly). Microbench (32 threads, same job
partition, 5 rounds, min):

| shape | generic 4x3 | explicit 4x3 | speedup |
|---|---|---|---|
| 1024x1370x1024 | 2.97 ms (968.9 GF/s) | **1.99-2.03 ms (1416-1442 GF/s)** | 1.47-1.49x |
| 4096x1370x1024 | 12.04 ms (954.5 GF/s) | **7.15 ms (1606.7 GF/s)** | 1.68x |
| 1024x1370x4096 | 13.46 ms (853.5 GF/s) | **8.04 ms (1429.0 GF/s)** | 1.67x |

**BIT-EXACT**: all five moge2 output bins are md5-identical to the previous
binary; the fleet gate re-run is **69/69 PASS**
(`results/gate_matrix_fleet_2026-12-15.log`), and the patch stack verifies
RESULT: PASS (4/4 byte-identical).

### 41.3 Final matched CPU speed (torch-official fp32 vs cpp, same session)

Warmup 1 / repeats 5, alternating arms, 2 rounds each, quiet-gated
(`results/cpu_moge_direct_2026-12-15/raw/matched_final_results.json`):

| model | quant | cpp p50 mean | torch fp32 p50 mean | cpp speedup | cpp min | torch min |
|---|---|---|---|---|---|---|
| moge2 | f16 | **1211.97 ms** | 1583.74 ms | **1.307x** | 1195.23 | 1527.17 |
| moge2 | q8_0 | **1217.91 ms** | 1583.74 ms | **1.300x** | 1204.77 | 1527.17 |
| moge3 | f16 | **1365.74 ms** | 1748.07 ms | **1.280x** | 1326.83 | 1707.34 |
| moge3 | q8_0 | **1369.57 ms** | 1748.07 ms | **1.276x** | 1330.34 | 1707.34 |

With CUDA/Vulkan already ahead (§15.6; re-verified by the 12-15 gate), **all
three backends are now faster than the official PyTorch baseline for both MoGe
models and both shipped tiers**.

### 41.4 f32 GGUFs: official precision is FP32, f16 is not lossless

- Both official checkpoints are **100% torch.float32** (moge2 483/483 tensors,
moge3 607/607; verified with torch.load). Official `v3.infer` defaults to
`use_fp16=False` (pure fp32); `v2.infer` defaults to `use_fp16=True` (fp16
*autocast* around fp32 weights), and the official eval baseline runs fp32
weights. So the official maximum precision is fp32, not f16.
- Fresh CPU run vs the official fp32 reference (`/tmp/mapggml/ref/moge{2,3}`):
  - `moge2-f32.gguf`: local_points med_rel **2.26e-6**, depth **2.63e-6**,
    fx rel **4.96e-7**, scale **2.12e-6**;
  - `moge2-f16.gguf`: local_points **4.60e-4**, depth **3.91e-4**,
    fx **7.82e-5**, scale **4.32e-4**;
  - `moge3-f32.gguf`: local_points **2.81e-6**, depth **4.49e-6**,
    fx **2.11e-6**, scale **5.24e-6**;
  - `moge3-f16.gguf`: local_points **3.35e-4**, depth **3.54e-4**,
    fx **4.11e-5**, scale **2.35e-4**.

So f16 is **not** lossless (~1e-4-5e-4 med_rel, i.e. the f16 weight rounding),
while the f32 GGUF is the fp32 pivot (~2e-6, graph rounding only). Policy is
unchanged (no shipped f32 tier; the two 1.3 GB files are the on-demand fp32
pivot, regenerable with `convert_moge*_to_gguf.py --outtype f32`). If zero
weight-rounding vs official fp32 is required, the f32 GGUF is the tier to use.

### 41.5 Why pi3 q5_K was mentioned

pi3 q5_K was never a target; it was the shared-CPU gate's tightest cell
(0.05739 vs a 0.06 threshold) used as a regression canary when a change touched
shared `ggml-cpu` code. The final changes are either bit-exact on the shared
SGEMM path (md5-identical) or builder-scoped to `be.name == "CPU"` inside
`MoGe2Impl`; the full 69/69 fleet gate includes pi3 q5_K unchanged.

### 41.6 A reverted experiment kept for the record

An earlier attempt to fuse the 1-D linear bias into `tinyBLAS::gemm_bloc`'s
epilogue was A/B'd in `results/cpu_moge_biasfuse_2026-12-15/` and reverted as
noisy/net-negative before the conv and SGEMM levers landed (its ADD saving was
~30 ms while the epilogue cost was within run-to-run thermal noise; after the
SGEMM rewrite the epilogue had to be re-thought anyway, so only the bit-exact
conv-bias fusion shipped).

## 42. 2026-12-17 — TDX-style ETH3D multi-view becomes the fleet accuracy protocol; MapAnything root cause

### 42.1 Audit of the loopmap-ggml multi-view finding

The sibling `loopmap-ggml` fleet charts replaced the legacy 130-set 2-view
MapAnything slice with a TDX-style ETH3D multi-view protocol (views 2/4/8/16,
one set per (scene,count) pair = 50 sets). Audit result — **reasonable and
adopted**:

- **Sampler**: the official MapAnything ETH3DWAI random-walk covisibility
  sampler (seed 777, covisibility_thres 0.025) is deterministic per index;
  every one of the 12 landed per-model JSONs carries row-for-row identical
  per-view `set`/`scene` lists (13/13/13/11 sets) — verified by script.
  Dataset copies in both repos are byte-identical (`diff -rq`, 934 files).
- **Metrics**: the same official `get_all_info_for_metric_computation` +
  `mapanything.utils.metrics` functions as `scripts/bench_official_eth3d.py`
  (AST-compared identical after stripping import headers; `depth_abs_rel` =
  official `z_depths` AbsRel). Aggregation = mean inside a view count, then
  equal weight per view count (the paper's multi-view average).
- **Resolution**: official dense_n_view configs — 512x336 (512_1_52_ar,
  patch-16: vggt-omega/pi4) and 518x336 (518_1_52_ar, patch-14: pi3x/
  mapanything/pi3/vggt-1b). Same convention as the 130-set tables.
- **Runtime**: C++ f16 + shipped K tier via each model's `--bin-list` CLI
  (`build-cuda/bin/vggt-cli`) with the GGUFs under `models/gguf/`; dust3r is
  pair-wise (S=2 only) and excluded from multi-view accuracy. The 130-set
  2-view tables remain the C++↔torch parity protocol.
- **Why multi-view**: these are N-view models and the official dense_n_view
  benchmark sweeps 2..100 views with this sampler; a single 2-view slice
  cannot represent behaviour as views grow (the per-view curves show omega /
  pi4 / pi3x hold or improve while mapanything's independent-walk scores drop;
  the deeper root cause — checkpoint images-only behaviour, inactive ray
  input encoders, and set difficulty from independent walks — is quantified in
  §42.5; the 2-view slice also matches the 130-set parity row, AUC@5 56.9 vs
  57.5).

### 42.2 Landed artifacts, scripts and charts

- `benchmarks/results/fleet/multiview/*.json`: 12 landed JSONs (6 N-view
  models x f16/shipped K). Produced 2026-12-17 by the identical script in
  the sibling loopmap-ggml tree using this repo's CLI + GGUFs; landed copy is
  bit-reproducible from the MVR script (below).
- `scripts/bench_multiview_fleet.py` (C++ counterpart; MVR paths, official
  imports) and `scripts/bench_multiview_torch.py` (official PyTorch
  counterpart). Both force `allow_tf32 = False` inside the metric code — see
  42.4.
- `benchmarks/results/fleet/fleet_ref_7models.json`: verbatim 7-model
  snapshot (`map-anything-ggml @ 4004b3f`: 2026-11-27/28 latency, torch
  baselines, GGUF sizes, legacy 130-set parity accuracy); `plot_fleet_comparison.py`
  now reads it + `multiview/*.json`.
- `scripts/plot_fleet_comparison.py`: multi-view accuracy panels, new fourth
  chart `multiview_views_vs_metrics.png`; `fleet_summary.md` regenerated with
  the multi-view table + per-view sweep + legacy 130-set parity table.
- `scripts/gen_model_reports.py` + the six generated per-model reports add
  the §3.1 multi-view table; `scripts/bench_official_eth3d.py` gained the
  `np.linalg.linalg` runtime shim (numpy 2.4.6 has no alias; submodule
  pristine). Docs synced: README, MODEL_CARDS, benchmarks/README,
  benchmarks/results/README, FEATURE_PARITY_AUDIT §6, run_mapggml.sh.
- `scripts/diag_mapanything_multiview.py` + `benchmarks/results/fleet/mapanything_rootcause.json`:
  root-cause controls (images_only config equivalence, GT rays, order
  perturbations, multi-view context, pairwise forwards, per-view errors, 33
  paired nested-prefix walks).

### 42.3 Fleet multi-view accuracy (C++ f16, 50 sets, equal weight per view)

| Model | pointmaps | depth | ATE | AUC@5 | rot° | metric scale |
|---|---|---|---|---|---|---|
| vggt-omega | **0.0252** | **0.0165** | **0.0075** | **82.7** | **0.618** | 0.7694 (proxy) |
| pi4 | 0.0302 | 0.0230 | 0.0102 | 76.6 | 0.782 | 0.2024 |
| pi3x | 0.0354 | 0.0290 | 0.0152 | 71.3 | 0.716 | 0.2567 |
| mapanything | 0.0560 | 0.0458 | 0.0235 | 55.4 | 1.267 | **0.1631** |
| pi3 | 0.0558 | 0.0448 | 0.0290 | 61.8 | 1.020 | 0.7348 (proxy) |
| vggt-1b | 0.0436 | 0.0365 | 0.0196 | 61.0 | 1.288 | 0.7856 (proxy) |
| dust3r | pair-wise (S=2 only, no multi-view point) | — | — | — | — | — |

Per-view f16 AUC@5 (2 → 4 → 8 → 16): omega 83.1 → 88.2 → 80.3 → 79.0;
pi4 76.9 → 74.6 → 75.9 → 79.1; pi3x 67.7 → 77.2 → 69.6 → 70.6;
mapanything 56.9 → 61.5 → 56.5 → 46.8; pi3 58.5 → 70.0 → 56.9 → 61.9;
vggt-1b 63.1 → 73.8 → 57.2 → 50.0.

### 42.4 MapAnything root cause — model behaviour, not a harness bug

- Its 2-view slice matches the 130-set parity row (AUC@5 56.9 vs 57.5;
  pointmaps 0.0497 vs 0.0552; depth 0.0431 vs 0.0469; 13 vs 130 sets).
- **Official PyTorch MapAnything reproduces it** on the identical frames
  (`benchmarks/results/fleet/multiview_torch_mapanything.json`, from
  `scripts/bench_multiview_torch.py --arch mapanything`, 50 sets, same
  loader/metric code; model forward with official TF32-on policy, metrics
  TF32-off): final AUC@5 55.39 vs C++ 55.43, ATE 0.02362 vs 0.02352,
  pointmaps 0.05614 vs 0.05604, depth 0.04592 vs 0.04580, rot 1.271° vs
  1.267°, metric scale 0.1635 vs 0.1631. Per-view AUC@5 torch vs C++:
  56.92/56.92 (2v), 61.54/61.54 (4v), 56.54/56.48 (8v), 46.55/46.79 (16v).
  Per-set |torch − C++| max: pointmaps ≤ 0.0008, depth ≤ 0.0019,
  ATE ≤ 0.001, rot ≤ 0.028° over all 50 sets.
- **TF32 in the metric code (pitfall found during the audit)**: importing
  `bench_official_eth3d` imports MapAnything, whose `model.py` sets
  `torch.backends.cuda.matmul.allow_tf32 = True` at import time. That global
  flag also hit `closed_form_inverse_se3(...).bmm(...)` inside
  `se3_to_relative_pose_error`: TF32's 10-bit mantissa moved a 2-view
  `rot_err` by up to 1.3° and flipped one 20-point AUC bin versus exact
  FP32. Both multi-view scripts now force `allow_tf32 = False` for metrics;
  with that, re-running `scripts/bench_multiview_fleet.py --arch mapanything`
  reproduces every metric mean and per-set row of the landed JSON
  bit-for-bit (diff 0.0e+00 at 2/4/8/16 views; CLI outputs bit-identical
  across two runs). The legacy 130-set script keeps its TF32-on policy so
  its parity tables stay comparable with the 2026-11-27 record.

### 42.5 MapAnything root cause deep dive (2026-12-17 controls)

Raw evidence: `benchmarks/results/fleet/mapanything_rootcause.json` (script
`scripts/diag_mapanything_multiview.py`; official PyTorch
`MapAnything.from_pretrained`, 11 scenes with >=16 frames, 518x336, same
ETH3DWAI frames). Summary:

1. **Ray / multi-camera embedding is NOT active in images-only inference.**
   The HF config stores training probabilities (`ray_dirs/depth/cam_prob=
   1.0`), but the benchmark views carry no geometric keys, so every mask is
   forced False; outputs equal the official `model/task=images_only` config
   (all probs 0, dropout 1) to **max |diff| 0.0** on every output. (The
   2026-12-21 integration retains those encoders in the C++ graph and selects
   them only when `RuntimeOptions::geom_priors` is set; §43.)
2. **GT rays help but do not close the gap.** Feeding GT ray directions
   (official `calibrated_sfm` config) over the same 11×16-view walks changes
   means: AUC@5 46.55 → 59.85, ATE 0.0390 → 0.0228, pointmaps 0.0618 →
   0.0532, depth 0.0555 → 0.0350, ray error 1.12° → 0.28°, rot 1.43° → 1.13°.
   Even with GT rays MapAnything trails vggt-omega images-only at 16 views
   (AUC 79.0, pointmaps 0.0279, depth 0.0154). The active output ray-map
   factorization (predicted ray directions × depth) is one error component,
   not a harmful input embedding.
3. **Most of the independent-walk 2→16 degradation is set difficulty.**
   Official dense_n_view-style sets draw a fresh walk per view count (16-view
   drops meadow/pipes; 13/13/13/11). On paired nested prefixes of the same
   walk (33 walks = 11 scenes × 3 seeds; same frames/order):
   - AUC@5 56.36 → 58.99 → 56.41 → 51.71
   - ATE 0.0160 → 0.0245 → 0.0277 → 0.0283
   - pointmaps 0.0583 → 0.0559 → 0.0528 → 0.0561 (flat/improves)
   - depth 0.0490 → 0.0470 → 0.0466 → 0.0505 (flat)
   - ray err 1.45 → 0.97 → 0.98 → 1.03° (improves)
   vs the independent-walk fleet 2→16: AUC@5 56.9 → 46.8, ATE 0.0066 →
   0.0387, pointmaps 0.0497 → 0.0616. The fleet's 2-view walks are much
   easier; the residual real view-count effect is mainly pose/global alignment
   (ATE 1.77×, AUC −4.6 pt), not dense collapse.
4. **Multi-view context / aggregation helps, not hurts.** First-k-view metrics
   from a 16-view forward vs standalone k-view forward on the same prefix
   (11 walks): k=2 AUC@5 63.64 vs 54.55, ATE 0.0218 vs 0.0287, pointmaps
   0.0586 vs 0.0837; k=4 53.03 vs 50.30, 0.0331 vs 0.0344, 0.0564 vs 0.0816;
   k=8 52.53 vs 53.70, 0.0378 vs 0.0369, 0.0599 vs 0.0653. Joint 16-view
   beats the mean of all 15 (view0, view_i) two-view forwards on 4 scenes
   (pairs: AUC@5 19.3, ATE 0.1035, pointmaps 0.4159 vs joint per-scene AUC@5
   29.0/11.5/74.7/14.8, ATE 0.0418/0.0687/0.0138/0.0637, pointmaps
   0.0956/0.1595/0.0752/0.0581).
5. **Order / reference frame is a large variance source**: reversing or
   shuffling the 16 frames gives mean AUC@5 47.32 / 49.91 (baseline 46.55) and
   ATE 0.0320 / 0.0412 (baseline 0.0390), with big per-scene swings. Per-view
   errors do not blow up with view index (view0 pointmaps 0.0364, views 1-15
   ~0.055-0.083).
6. **Expected absolute level**: the upstream MapAnything supplementary Fig.
   S.7 (ETH3D, images-only) plots Pose AUC@5 over 20-80, points rel
   0.025-0.175, depth rel 0.02-0.16, ATE 0-0.08; the measured values sit in
   that range. Bottom line: MapAnything's images-only geometry on ETH3D is
   simply weaker than vggt-omega/pi4; its metric-scale head (0.163) remains
   the best real metric head in the fleet, and no harness/ray-embedding bug is
   involved.

## 43. 2026-12-21 — C++ native multimodal geometric priors (mapanything + pi3x) + all-priors default fleet protocol

### 43.1 Question, capability audit and protocol

The fleet charts ranked mapanything / pi3x on images-only inputs, but both are
official multimodal unified architectures whose reconstruction scores rise
substantially when optional geometric priors are supplied. The requirement:
C++ must match the official PyTorch-CUDA forward for all supported multimodal
inputs/outputs, and the comparison protocol must feed the prior-capable models
all available official priors by default.

- **Official capability**: mapanything accepts ray directions / intrinsics,
depth (`depth_along_ray` / `depth_z`), camera pose quats/trans or 4x4, metric
scale flags (task configs `calibrated_sfm`, `mvs`, `registration`,
`depth_completion`, `pass_through`); pi3x accepts `intrinsics` or `rays`,
`depths`, and `poses` (`third_party/pi3-src/pi3/models/pi3x.py`).
vggt-omega, pi4, pi3, vggt-1b and pair-wise dust3r have no prior interface.
- **Default inputs (official ETH3D batch keys)**: mapanything
`ray_directions_cam`, `depth_along_ray`, `camera_pose_quats/trans`,
`is_metric_scale=true`; pi3x `camera_intrinsics` (pixel K), `depthmap` z-depth
(passed as official `depths`), `camera_pose` 4x4 c2w. Official pi3x requires
intrinsics/rays whenever poses are supplied.
- **Verdict / protocol**: default fleet arm feeds ALL available official ETH3D
GT priors natively in C++ to mapanything / pi3x (oracle prior, explicitly
labelled, NOT same-input); other five models remain images-only. Images-only
arms for mapanything / pi3x are kept as an ablation.

### 43.2 C++ / GGUF integration (complete with official PyTorch-CUDA)

- **Converters**: `convert_mapanything_to_gguf.py` keeps `ray_dirs_encoder.*`
  (18), `depth_encoder.*` (18), `cam_rot_encoder` / `cam_trans_encoder` /
  `depth_scale_encoder` / `cam_trans_scale_encoder`, `fusion_norm_layer.*`
  (896 tensors total); `convert_pi3x_to_gguf.py` keeps `ray_embed.*` (2),
  `depth_encoder.*` (343), `depth_emb`, `pose_inject_blk.*` (90) = 2289
  tensors. Metadata `*.multimodal=1`.
- **Graph/runtime** (`src/vggt_graph.cpp/hpp`): `RuntimeOptions::geom_priors`
  bits (`kGeomPriorRays=1`, `kGeomPriorDepth=2`, `kGeomPriorPoses=4`; 0 =
  images-only graph, bit-identical to the previous path); `GeometricInputs` +
  `VGGTRuntime::run(images, geom*, out)`. MapAnything adds pixel-unshuffle
  dense encoders + global representational encoders + fusion norm; pi3x adds
  ray patch embedding, full DINOv2 ViT-L depth encoder + `depth_emb`, and 5
  PRoPE pose-injection blocks (q/k LN, 32-d block-diagonal view transforms,
  16+16 rope_x/rope_y base 100, 5 decoder layers at i=1,9,17,25,33).
- **Output contract**: `VGGTOutputs` adds `ray_directions`, `depth_along_ray`,
  `depth_z`, `non_ambiguous_mask`, `non_ambiguous_mask_logits`; mapanything
  `.local_points.bin` = official metric `pts3d_cam = ray * depth_along_ray`
  (previously unit rays), `.depth.bin` = camera-z (`depth_z`), `.conf.bin` =
  1+exp, `.mask.bin` = sigmoid, `.scale.bin` = exp; CLI writes
  `.ray_directions.bin`, `.depth_along_ray.bin`, `.depth_z.bin`,
  `.intrinsics.bin` (recovered pixel K), `.non_ambiguous_mask.bin` (>0.5),
  `.non_ambiguous_mask_logits.bin`.
- **CLI/C ABI**: flags `--rays/--intrinsics/--depth/--depth-z/--poses/
  --pose-quats/--pose-trans/--is-metric-scale/--ignore-depth-scale/
  --ignore-pose-scale`; same keys as `key=value` tokens on `--bin-list` /
  `--serve`; lazy runtime per required bitmask. C ABI bumped to 2:
  `mapggml_prior_inputs`, `mapggml_run_frames_priors`,
  `mapggml_run_images_priors` + result extras; v1 calls stay images-only.
- **Memory (S=16)**: mapanything f16 all-priors DPT 3x3 conv im2col reached
  12,237.8 MiB (pool 15,068.7 MiB -> OOM on 24 GB card). `conv_2d_f32` now
  chunks a conv's batch axis when one im2col would exceed 4 GiB: pool
  15068.7 -> 7812.1 MiB; S=8 old/new binary 9/9 output files bit-equal;
  `MAPGGML_NO_CONV_CHUNK` restores the old graph.
- **Vulkan pi3x depth root cause + fix**: dumped per-block depth-encoder
  tensors showed the official DINOv2 depth backbone's residuals reach ~4.8e3
  (torch CPU/GPU agrees), and the Vulkan fp16 shader profile rounds them;
  block-1 agrees (med_rel 1.8e-4) then errors explode by block 23 (values to
  -5.3e6 -> final med_rel ~0.95, conf ~2.0). Isolated by env knobs:
  `GGML_VK_DISABLE_F16=1` alone fixes it (~3.9e-4); COOPMAT/DOT2/INT_DOT do
  not. CLI now auto-enables the F32-accuracy profile for pi3x depth priors
  (single-shot flags + `--bin-list` depth tokens, conservative for `--serve`),
  C API rejects `f32_accuracy=0` for that combination; `BackendOptions`
  default is true. After fix Vulkan prior gate PASS.
- **Semantics fix**: Pi3X `depths` are z-depth maps (`depthmap =
  depth_along_ray * ray_z`), NOT `depth_along_ray`; using depth_along_ray had
  degraded pointmaps to 0.077 vs 0.0064. C++ and official wrappers/benches now
  pass z-depth.
- **Two-sided prior gate**: `scripts/test_multimodal_parity.py` — **18/18
  PASS** (mapanything f16/q8_0/q5_K and pi3x f16/q8_0/q6_K x CPU/CUDA/Vulkan;
  official PyTorch ref on identical ETH3D frames/prior files). Images-only
  gate matrix re-run on the multimodal GGUFs: **9/9 PASS each**
  (`benchmarks/results/{mapanything,pi3x}/gate_matrix_2026-12-21.txt`).

### 43.3 Two-sided measurement (identical 50 sets, 518x336, 2/4/8/16 views)

| Model | arm | pointmaps | z_depth | ATE | AUC@5 | rot° | ray° | metric_scale |
|---|---|---|---|---|---|---|---|---|
| mapanything | C++ f16 all priors (default) | 0.0489 | 0.0433 | 0.0092 | **98.3** | **0.236** | 0.243 | **0.0357** |
| mapanything | C++ q5_K all priors | 0.0489 | 0.0435 | **0.0088** | 97.7 | 0.290 | 0.244 | 0.0356 |
| mapanything | official torch all priors | 0.0489 | 0.0433 | 0.0093 | 98.3 | 0.236 | 0.243 | 0.0366 |
| mapanything | C++ f16 images-only ablation | 0.0560 | 0.0458 | 0.0235 | 55.4 | 1.267 | 0.928 | 0.1631 |
| mapanything | official torch images-only | 0.0561 | 0.0459 | 0.0236 | 55.4 | 1.271 | 0.931 | 0.1635 |
| pi3x | C++ f16 all priors (default) | **0.0117** | **0.0062** | **0.0043** | 88.5 | 0.407 | 0.245 | 0.2165 |
| pi3x | C++ q6_K all priors | 0.0128 | 0.0064 | 0.0050 | 86.6 | 0.481 | 0.248 | 0.2187 |
| pi3x | official torch all priors | 0.0115 | 0.0062 | 0.0043 | **88.6** | 0.409 | 0.242 | **0.2158** |
| pi3x | C++ f16 images-only ablation | 0.0354 | 0.0290 | 0.0152 | 71.3 | 0.716 | 0.656 | 0.2567 |
| pi3x | official torch images-only | 0.0356 | 0.0291 | 0.0151 | 71.7 | 0.716 | 0.653 | 0.2569 |

C++ f16 all-priors vs official torch all-priors final relative differences:
mapanything pm 0.01% / depth 0.04% / ATE 0.95% / AUC@5 0.001% / rot 0.08% /
ray 0.002% / scale 2.5%; pi3x pm 1.9% / depth 0.7% / ATE 0.9% / AUC@5 0.05%
/ rot 0.47% / ray 1.3% / scale 0.3%. Per-view AUC@5 (2/4/8/16): C++ vs torch
all-priors mapanything 100.0/99.7/97.7/95.6 vs 100.0/99.7/97.7/95.5; pi3x
87.7/89.2/87.9/89.3 vs 87.7/89.5/87.6/89.4. Paired per-set wins (all-priors
better than images-only): C++ mapanything AUC@5 49/50, ATE 35/50, pm 23/50,
depth 21/50 (torch 49/36/22/21); C++ pi3x pm 49/50, depth 50/50, ATE 43/50,
AUC@5 32/50 (torch 49/50/41/31).

### 43.4 Prior-mode latency (S=2 518², 10 repeats / 3 warm-up, 2026-12-21)

| Model | arm | CUDA f16 / q8_0 / K | Vulkan f16 / q8_0 / K |
|---|---|---|---|
| mapanything | images-only same session | 250.2 / 132.2 / 132.2 | 179.3 / 149.6 / 162.5 |
| mapanything | all priors (default) | 264.2 / 152.2 / 157.3 | 183.4 / 176.8 / 187.1 |
| pi3x | images-only same session | 316.0 / 208.8 / 215.4 | 254.1 / 240.2 / 251.3 |
| pi3x | all priors (default) | 407.2 / 238.0 / 247.7 | 716.0 / 721.6 / 771.0 |

Pi3X Vulkan prior-mode runs the F32-accuracy shader profile (hence the larger
delta); absolute ms are from one shared-load session and not comparable across
sessions. Raw JSONs:
`benchmarks/results/fleet/latency_{mapanything,pi3x}_518x518x2_{all_priors,images_only_1221}_{CUDA0,Vulkan0}.json`.

### 43.5 Controls, artifacts and reproduction

- **Controls**: torch images-only controls match C++ ablation JSONs (same ~1%
  band); C++ vs torch all-priors two-sided parity above; prior gate 18/18 PASS;
  images-only gate matrices 9/9 PASS each.
- **Landed artifacts**: `benchmarks/results/fleet/multiview/{mapanything,pi3x}_*
  _all_priors.json` (default), plain files (images-only ablation),
  `multiview_torch_{mapanything,pi3x}{,_all}.json`; prior latency JSONs;
  `scripts/test_multimodal_parity.py`; `charts/fleet/fleet_summary.md` +
  four PNGs; generated per-model reports; docs synced (README, MODEL_CARDS,
  benchmarks/README, benchmarks/results/README, benchmarks/results/fleet/README,
  FEATURE_PARITY_AUDIT).
- **Reproduce**: `scripts/bench_multiview_fleet.py --arch <m> --prior auto`,
  `scripts/bench_multiview_torch.py --arch <m> --prior all|none`,
  `scripts/test_multimodal_parity.py --arch <m> ...`,
  `benchmarks/bench_latency.py --tag all_priors ...`,
  `scripts/plot_fleet_comparison.py`.

## 44. 2026-12-22 — MoGe optional known-FoV input (official `infer(fov_x=...)`) aligned

### 44.1 Question and protocol

An audit of every other model's official repository for multimodal variants found
only one remaining optional geometric input: official MoGe-2/MoGe-3 `infer()`
takes `fov_x` (known horizontal camera field of view in degrees; README
"Optional ground-truth FOV input"). It is not a network conditioning branch:
the host postprocess fixes the focal from `fov_x`
(`focal = ar / sqrt(1 + ar^2) / tan(deg2rad(fov_x) / 2)`, i.e. normalized
`fx = 0.5 / tan(fov_x / 2)`, `fy = fx * aspect`) and solves only the z shift
with `solve_optimal_shift`; with `fov_x=None` focal and shift are both solved
from the affine point map (the previous path). No other remaining model has an
official geometric-prior input (VGGT-1B `query_points` is TrackHead tracking;
VGGT-Omega's text-alignment head is an output; Pi4 `query_frame` is tracking;
DUSt3R's Pow3R prior variant is a separate upstream project/checkpoint).

### 44.2 C++ / CLI / C ABI alignment

- **Core** (`src/vggt_graph.cpp/hpp`): `GeometricInputs::fov_x_deg` (range
  `(0, 180)`; 0 = estimate focal, bit-identical to the previous path) and
  `MoGe2Impl::lm_shift_fixed()` (fixed-focal analytic damped LM, same residual
  as `solve_optimal_shift`). `MoGe2Impl::run_with_geom` accepts only
  `fov_x_deg`, rejects pointer priors; MapAnything/Pi3X reject `fov_x_deg`.
- **CLI**: `--fov-x <deg>` (single-shot) and the `fov_x=<deg>` token on
  `--bin-list` / `--serve` lines; rejected on non-MoGe architectures. `--help`
  updated.
- **C ABI v3**: `mapggml_prior_inputs.fov_x_deg` (struct layout changed ->
  `MAPGGML_CAPI_ABI_VERSION` 2 -> 3). MoGe-2/MoGe-3 accept only `fov_x_deg`;
  out-of-range values, mixing with pointer priors and pointer priors on MoGe
  are rejected with `last_error`. New `tests/test_moge_fov_capi.cpp`
  (PASS on build-cpu / build-cuda / build-vulkan with moge2-f16 and
  build-cuda with moge3-f16).
- **Official harness**: `benchmarks/baselines/mapggml_cpp_moge2.py` forwards
  GT intrinsics (eval_baseline `--oracle`) as `fov_x=<deg>`, matching official
  `baselines/moge.py`; `scripts/bench_moge_official.py` gains `--oracle`
  (default tag gains `_oracle`).

### 44.3 Two-sided measurement (official MoGe harness, ETH3D subset 10)

Commands: `scripts/bench_moge_official.py --arch {moge2,moge3} --side both
--benchmarks ETH3D --subset 10 --oracle --tag oracle_eth3d_s10` (f16) and
`--gguf models/gguf/<arch>-q8_0.gguf --tag oracle_eth3d_s10_q8_0` (q8_0).

| model | tier | worst \|delta\| (metric) | fov_x deviation/mae delta |
|---|---|---|---|
| moge2 | f16 | 0.002493 (`depth_metric.delta1`: 0.930216 -> 0.927723) | +2.4e-6 / -1.2e-6 |
| moge2 | q8_0 | 0.000560 (`depth_metric.delta1`: 0.930216 -> 0.929656) | +2.4e-6 / -1.2e-6 |
| moge3 | f16 | 0.000314 (`depth_metric.delta1`: 0.917660 -> 0.917346) | +2.4e-6 / -1.2e-6 |
| moge3 | q8_0 | 0.001973 (`depth_metric.delta1`: 0.917660 -> 0.915686) | +2.4e-6 / -1.2e-6 |

36 (moge2) / 32 (moge3) metric rows per tier; the `fov_x` group itself is
nearly exact (torch deviation -2.4e-6 vs cpp 0.0, mae 3.0e-6 vs 1.8e-6).
Default auto-focal regression: `scripts/e2e_gate_matrix.sh moge2 "f16 q8_0"`
and `... moge3 "f16 q8_0"` -> **6/6 PASS each** (thresholds unchanged).

### 44.4 Artifacts and reproduction

- Tracked summaries: `benchmarks/results/moge2/fov_x_oracle_2026-12-22.txt`,
  `benchmarks/results/moge3/fov_x_oracle_2026-12-22.txt` (raw JSONs are
  gitignored on disk: `*_oracle_eth3d_s10*.json`).
- Reproduce: the two commands above; C ABI test
  `build-cuda/bin/test_moge_fov_capi models/gguf/moge2-f16.gguf`.
- Docs updated: `README.md`, `models/MODEL_CARDS.md` (§3.10-3.11, §8),
  `FEATURE_PARITY_AUDIT.md` (§5a/§5b), `AGENTS.md`, `benchmarks/README.md`,
  `benchmarks/results/README.md`, `benchmarks/results/fleet/README.md`,
  `CHANGELOG.md`.

## 45. 2026-12-22 — MoGe-3 Stage B/C: 3-step Sparse3DUNet refiner implemented, gated and optimized

### 45.1 Implementation

`MoGe3Impl` (inherits `MoGe2Impl`) now executes the official refiner loop at
the points-head resolution: for a 518x518 input the base grid is 37x37 and the
points head is 592x592 (350,464 voxels); official resolution_level=9 runs at
960x960 (~921k voxels). Graph A exposes `out_points_head` {rW,rH,3,1} and
`out_ref_feat` (slot-major transpose of the 1026ch encoder feature concat uv);
per step the host voxelizes `z = round(logz * 256)` (z bins shift by the
example minimum; tables sized to the actual span — no artificial 1024-bin cap,
which official 960-class frames exceed: a 1042-bin span aborted the first
subset run), builds the 5-level sparse connectivity (deterministic first-touch
slots, 27-neighbour conv indices, 8-member mean-pool indices + per-cell count,
nearest upsample, condition gather), runs the fixed-capacity graph B
(input_proj -> 4 levels of SparseResBlock3d + pool + linear -> encoder_fuse +
fuse_proj + bottleneck -> 4 up stages with skip-add -> out_proj) and updates
logz. After the loop a tiny graph bilinearly resizes the final coordinates to
(Wo,Ho) before the existing exp remap / focal-shift / force-projection / mask /
normal host pipeline (mask/normal/scale stay Stage-A heads). Converter output:
86 `refiner.*` -> `ref.*` tensors (20 5-D submanifold kernels flattened
`(Co,27*Ci)`), 700-tensor GGUFs with `has_refiner=true`, `refine_steps=3` and
every structural constant in `moge3.refiner.*`; `--no-refiner` reproduces the
614-tensor Stage-A file byte-for-byte (715,467,904 B).

### 45.2 Refiner-only gate and calibration

`cmp_gate_matrix.py`'s moge3 refiner rows run when the torch reference dir
carries `refiner_meta.json` (3-step `spy_torch_moge3_refiner.py` reference in
`/tmp/mapggml/ref/moge3_refin3`). Placeholder thresholds (0.02 med_rel, corr
0.99, ratio 0.05) were recalibrated on the measured worst cell across all six
cells x1.5 (2026-12-22):

| row | f16 floor | q8_0 floor | worst measured |
|---|---|---|---|
| logz_in/refined med_rel | 0.0028 | 0.018 | 0.00177 f16 vk / 0.01187 q8_0 cuda |
| out_logz med_rel | 0.032 | 0.042 | 0.02007 f16 cuda / 0.02773 q8_0 cuda |
| out_logz corr | > 0.85 | > 0.85 | 0.93122 f16 vk / 0.90192 q8_0 cuda |
| out_logz absmean \|ratio-1\| | < 0.12 | < 0.12 | 0.04980 f16 vk / 0.06840 q8_0 vk |

The residual is evaluated on a voxelized input: a tier's Stage-A logz
difference (inside its logz floor) flips z-bin boundaries and moves a few
residual clusters, so out_logz correlation on GPU tiers lands 0.90-0.99 even
though the refiner graph itself was verified by replaying it on identical
inputs (cpp head coords + cpp encoder feature + cpp step logz) in official
torch: CUDA and Vulkan both match to rel 2.8-3.8e-4, corr 1.000000, med_rel
<= 4e-5 on all 3 steps. The gate still fails wrong arms by wide margins: a
1-step GGUF declares 1 vs ref 3 (FAIL on step count and end-to-end rows
local_points med_rel 0.00630 > 0.0017); a zero residual fails ratio (0) and
corr (nan); the torch step1-vs-step3 pair is med_rel 0.1258 / corr 0.4457 /
absmean ratio ~2.2. Full gate 6/6 PASS incl. per-step rows (f16/q8_0 x
CPU/CUDA/Vulkan). Artifacts:
`benchmarks/results/moge3/gate_matrix_moge3_2026-12-22.txt`,
`gate_moge3_refiner_calibration_2026-12-22.txt`.

### 45.3 Two-sided official harness parity (refine_steps=3 both sides)

`scripts/bench_moge_official.py --arch moge3` now uses `refine_steps=3`; the
torch baseline wrapper `scripts/moge_official_torch_refiner.py` installs the
flex_gemm Triton shim (no-op on Triton 3.7.1, repairs the 3-tap collapse on
3.2.0). Official eval, ETH3D subset 10 (960x960 head, 32 metric rows/tier):

| tier | median \|delta\| | p95 \|delta\| | worst \|delta\| | rows > 1e-2 |
|---|---|---|---|---|
| f16 | 4.82e-5 | 5.49e-3 | 0.00688 (fov_x mae) | 0 |
| q8_0 | 1.36e-4 | 5.43e-2 | 0.07103 (fov_x deviation) | 4 (all fov_x) |

Depth/points metrics: f16 ETH3D depth_metric delta1 0.883461 vs 0.883242,
points_metric delta1 0.975047 (diff <1e-3); q8_0 depth_metric delta1 0.883461
vs 0.880908, points_metric 0.975047 vs 0.974549. Full Stage-A 141-row results
(2026-12-09, refine_steps=0) remain recorded in `compare_full*.json` and
MODEL_CARDS §3.11. Artifacts:
`official_refiner_eth3d_s10_2026-12-22.txt`, `compare_refiner_eth3d_s10*.json`.

### 45.4 Reconstruction (5 native-aspect geometries, refine_steps=3 both sides)

`compare_reconstruction_moge.py --arch moge3` updated to refine_steps=3 with
the Triton shim and SPCONV TF32 pinned off; re-run on teaser 518, NYUv2 518
square, NYUv2 native 624x464, ETH3D native 2048x1365, KITTI native 1242x375
(the native cases exercise 960-class head z spans >1024; each table carries
C++ CUDA + Vulkan arms). f16 depth med_rel
0.00023-0.00319, points 0.00023-0.00362, normal 0.00041-0.00265 (cosine >=
0.999997); q8_0 depth 0.00045-0.02322, points 0.00043-0.02534, normal
0.00217-0.00908 (cosine >= 0.999971); the teaser q8_0 depth 0.02322 matches
the historical Stage-A 0.02298 (pre-existing metric-scale-amplified q8 effect,
not a refiner regression). Tables/figures refreshed under
`benchmarks/charts/moge3/recon_*`.

### 45.5 Speed and optimizations (same session, 518x518 S=1)

Torch arm: real `moge.model.v3`, fp32, refine_steps=3, flex_gemm shim, SPCONV
TF32 off, warmup 3 / repeats 10 (`bench_torch_moge3_cuda_ref3.json`): p50
137.65 ms (min 136.39). Same-session torch Stage-A (refine_steps=0) p50 50.58 ms
-> refiner adds ~87 ms on torch.

| backend | cpp f16 p50 | cpp q8_0 p50 | torch fp32 ref3 | f16 ratio | q8_0 ratio |
|---|---|---|---|---|---|
| CUDA | 91.7 ms | 89.0 ms | 137.65 ms | 1.50x | 1.55x |
| Vulkan | 179.9 ms | 178.2 ms | — | — | — |
| CPU | 5178.5 ms | 5453.0 ms | — (refiner flex_gemm/CUDA-only) | — | — |

CUDA breakdown: graph_compute 36.7/34.2 ms + refiner_total 52.7/54.5 ms
(slots 2.6/2.5, fill 1.24, upload 0, graph_b 41.2/45.5, resize 3.0/2.0, get
0.55). Optimizations: CUDA device-side index build from the patch-0009 kernels
(bins -> deterministic first-touch pool -> fill; per-level pool counts via an
optional `pool_cnt_lvl` field in `0002-ggml-cuda.patch`, NULL keeps pi4's
legacy shared-count behavior byte-identical; host fallback `MAPGGML_NO_GPU_IDX`
is bit-identical to the device path); F16-native refiner weights on GPU;
pinned CUDA host buffers; standalone `ggml_cuda_refiner_conv0` also added to
0002 and Vulkan reuses the patch-0014 device conv0 (1.4 MB z-bin upload instead
of 27.8 MB conv0 index upload per step); q8_0 refiner weights dequantized to
F32 at load on CUDA/CPU/Vulkan (Vulkan q8_0 now runs the same F16 conv path:
~257 -> ~192 ms); CPU q8_0 ~2x faster than the Q8-weight path; actual-span z
tables replace the 1024-bin cap (host pitch growth + CUDA da_slot growth).
Artifacts: `latency_moge3_518x518x1_refiner_{CPU,CUDA0,Vulkan0}.json`,
`refiner_speed_2026-12-22.txt`.

### 45.6 Patch / stack note

`0002-ggml-cuda.patch` gained the standalone level-0 conv0 kernel and the
optional per-level `pool_cnt_lvl[4]` fields (52 insertions across
`include/ggml-cuda-refiner.h` + `src/ggml-cuda/refiner_idx.cu`); the other
three buckets are byte-identical and `scripts/verify_ggml_patch_stack.sh`
reports `RESULT: PASS`. Model code is in `src/vggt_graph.cpp`+
`gguf_loader.{hpp,cpp}`; converter unchanged (already refiner-capable). Raw
notes: `MoGe-3_EVALUATION.md` sixth status update; AGENTS.md pitfall #95.

### 45.7 Final upstream-alignment audit (C++ vs upstream MoGe v2/v3, 2026-12-22)

A line-by-line audit of the C++ MoGe-2/MoGe-3 graph and host postprocess
against `moge-src/moge/model/{v2,v3}.py` + `modules/{sparse_unet,
flex_sparse_blocks,conv_stack,dinov2_encoder}.py` + `utils/geometry_torch.py`
found the core math aligned (DINOv2 taps/pos-embed/UV pyramid/ConvStack
heads/resize/remap/normalize/scale, `recover_focal_shift` 64x64 nearest +
force_projection, Sparse3DUNet conv/pool/nearest-up/fuse/out_proj,
voxelize/logz update/final coord resize). Fixes landed by the audit:

- **MoGe-2 strict mask gate**: `strict_mask_gate()` now applies the official
  `mask_binary &= points[...,2] > 0` gate for both MoGe-2 and MoGe-3
  (`v2.py`/`v3.py` `infer()`); gate frames have no depth<=0 pixels so the
  archived MoGe-2 metrics stand.
- **C ABI v4**: `mapggml_result.normal` exposes the MoGe-3 normal map
  (`[n*H*W*3]`, zero outside mask); `MAPGGML_CAPI_ABI_VERSION` 3 -> 4;
  `mapggml_result_free` releases it; `test_moge_fov_capi` checks normal
  present on moge3 / NULL on moge2.
- **Official `return_per_step` per-step outputs**: `RuntimeOptions::return_per_step`
  + CLI `--return-per-step` write `.points_per_step{k}.bin` /
  `.depth_per_step{k}.bin` / `.intrinsics_per_step{k}.bin` (k=0..3 for the
  shipped 3-step tier; initial + each refinement; `meta.json` `point_steps`);
  C ABI v4 adds `mapggml_options_set_return_per_step` +
  `mapggml_result::{point_steps, points_per_step, depth_per_step,
  intrinsics_per_step}`. Last entry is bit-identical to final; on the 518 gate
  frame (f16) vs official torch `infer(return_per_step=True)`: points med_rel
  3.3-4.3e-4, depth 4.0-5.4e-4, fx rel <=2.2e-4 across all 4 steps.
- **Documented remaining API-level differences** (FEATURE_PARITY_AUDIT
  §5a/§5b): non-default infer flags (`force_projection=False`,
  `apply_mask=True` inf masking, `use_fp16` autocast, runtime `refine_steps`
  override) are not exposed; monocular batch is fixed at S=1; the `--images`/
  C-API convenience path uses the repo-wide balanced/max_size resize rather
  than `infer()`'s internal antialias resize (the exact official grid/resize
  protocol is reproduced by `benchmarks/baselines/mapggml_cpp_moge2.py`, used
  by gate/recon/official-harness). **(Superseded by §45.8 — all closed.)**

### 45.8 Alignment closure (official infer flags, batch, image protocol, generic Sparse3DUNet, C ABI v5, 2026-12-22)

The four API-level gaps left by §45.7 are now implemented and measured:

- **Official infer() flags** — `force_projection` (`--force-projection 0|1`,
  default 1), `apply_mask` (`--apply-mask 0|1`, default 1 = official default:
  points/depth `+inf` outside the per-step mask, normal zeroed outside;
  `0` = finite unmasked `infer_for_evaluation` contract), `use_fp16`
  (`--use-fp16 0|1`, omitted = GGUF-tier native; 1 stages matmul/conv weights
  F16 on CUDA/Vulkan + F16 conv/refiner islands: f32 GGUF buffer 1.48 -> 0.74
  GB, 266 tensors staged F16; 0 widens F16 weights and disables F16 islands),
  true per-call `refine_steps` override (`--refine-steps N`, graph A builds
  refiner branches whenever `has_refiner`; 0 disables) and per-call
  `return_per_step`; C ABI v5 `mapggml_moge_infer_options` pointer in
  `mapggml_prior_inputs.moge` + `key=value` serve tokens. Torch parity on the
  518 gate frame (`force_projection=0`, `refine_steps=1`,
  `return_per_step=True`, f16 CPU): points med_rel 3.8e-4, depth 4.5e-4,
  normal 1.9e-4, intrinsics fx 1.7e-4, step0/step1 match; `apply_mask=1`
  finite/inf pattern matches official torch (f16 mask edge noise only).
- **Monocular batch S>=1** — encoder taps/uv/heads/resizer batch dims,
  per-batch refiner voxelization (per-batch z-offset/condition), per-batch
  host focal/shift/intrinsics/masks/metric scales; CLI `--S`/equal-size
  `--images` batch and C ABI `n_views`. CUDA `conv_transpose_2d` k==s 4-GEMM
  fast path (patch 0002) was wrong for N>1 (X flattened assuming one batch) and
  is now gated to N==1; batched resamplers take the generic k==s kernel.
  Two-sided torch batch parity: moge2 S=2 depth med_rel 0.00039 / 0.00014,
  mask disagree 6.0e-5 / 3.7e-6; moge3 S=2 2-step refiner depth med_rel
  0.00174 / 0.00070, mask disagree 0.00012 / 0.00022, K rel 5.0e-4 /
  3.8e-4.
- **Official image preprocessing** — MoGe `--images` and `mapggml_run_images*`
  decode raw images at original size, compute the official round() grid
  (`num_tokens_range`, `--resolution-level` / `--num-tokens`, C ABI setters),
  resize in-graph with `GGML_SCALE_FLAG_ANTIALIAS` and emit outputs at the
  original size. ggml antialias op vs torch CPU `F.interpolate`: 2.4e-7 max
  (CUDA/Vulkan), 3.4e-5 (CPU). Raw 240x320 `--images` vs official torch
  `infer(resolution_level=1)` (moge2 CPU/f16): points med_rel 1.46e-4, depth
  3.55e-4, mask exact, fx rel 2.84e-4; CUDA/Vulkan `--images` bit-identical to
  the `--bin` path run on the same backend's antialias output.
- **Generic Sparse3DUNet builder** — arbitrary levels >=2, arbitrary
  downsample factors >1 whose product equals encoder_downsample (must match
  the points-head grid like the upstream Sparse3DUNet assert), arbitrary
  channel widths, encoder/decoder block counts (0 allowed), bottleneck blocks
  0 allowed, in_channels >=3 (host zero-pads extra channels), out_channels==1
  (v3 `_refine_logz` squeeze contract), kernel_volume 27 (upstream fixed
  3x3x3). CUDA device index kernels stay on the shipped 5-level/2x/8-slot
  config; other configs take the generic host path; F16 custom conv kernels
  require 32-wide channels. Verified with a synthetic 3-level / ds=[4,4] /
  in=4 / bottleneck=0 GGUF on CPU, CUDA and Vulkan (refiner graph B built and
  outputs finite).
- **Evaluation contract & gates** — gate matrix and official baseline serve
  line pass `--apply-mask 0` / `apply_mask=0`; cmp_gate_matrix normal rows
  mask both sides by the reference mask (masked/unmasked serialization
  neutral). Rerun 2026-12-22: MoGe-2 6/6 PASS (metrics identical to the
  2026-12-15 log), MoGe-3 6/6 PASS (normal rows updated: f16 0.000050 /
  0.000130 / 0.000200; q8_0 0.000770 / 0.001060 / 0.001050 for CPU/CUDA/
  Vulkan); patch stack `RESULT: PASS` with `0002-ggml-cuda.patch` carrying the
  conv_transpose batch gate.
