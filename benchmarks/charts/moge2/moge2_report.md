# MoGe-2 (Ruicheng/moge-2-vitl) — MultiViewRecon model report

Monocular family: DINOv2 ViT-L/14 encoder + ConvStack neck/heads +
host-side intrinsics recovery. Output contract has **no pose**.

## The `teaser_518` q8_0 outlier: `metric_scale` is a global multiplier

`recon_comparison_teaser_518.md` reports a q8_0 depth med_rel of **0.06558** on `assets/teaser.png` while every other recon case stays <= 0.0064 and f16 on the SAME image is 0.00242 — a 27x amplification. `scripts/diag_moge2_teaser.py` decomposes it; the probe reads the official `infer()` control flow (moge/model/v2.py:290-320), where `depth = (z_raw + shift) * metric_scale` and `metric_scale` NEVER sees the recovered intrinsics — so an fx error can only move `points`, never `depth`.

| probe (q8_0, CUDA build) | value |
| --- | --- |
| `metric_scale` cpp vs torch | 5.498040 vs 5.180327 (rel **0.06133**) |
| depth med_rel, full image | 0.06558 |
| depth med_rel, mask intersection | 0.06555 |
| depth med_rel, OUTSIDE the mask | 0.06574 |
| depth med_rel after dividing out each side's `metric_scale` | **0.00397** |
| ... and after removing a constant offset (p50 +0.00562) | 0.00047 |
| depth med_rel on the near-white background | 0.06530 |
| depth med_rel on the rest of the image | 0.06583 |
| `|local_points z - depth|` max | 0.000e+00 |

**Root cause.** `metric_scale` is a SINGLE SCALAR that the official `infer()` multiplies into every depth and point pixel, so any error in it lands 1:1 on the whole output. It comes from a 3-layer MLP on the CLS token followed by `exp()` (v2.py:204/219), so the error budget is (CLS token) + (shead weights) + (exp). The probe separates them: fake-quantizing ONLY the `shead.*` weights to q8_0 moves the scale by 0.134% (log-space +0.00133) against the measured +0.04519 — i.e. the shead weights explain **3.0%** and the remaining 97% is q8_0 noise already present in the CLS token. Excluding `shead.*` from quantization would therefore buy almost nothing (it is 2.24 MB of 411.6 MB, 0.54%).

**Not the mask, not the background, not the projection.** The mask inside/outside med_rel agree to 4 decimals, the near-white and non-white regions agree to 3, and `|z - depth|` is exactly 0, so `force_projection` and the host-side intrinsics are bit-consistent.

**Why CPU reads better on q8_0.** `MoGe2Impl` does NOT override `cpu_dequant_prefixes()`, so it inherits the base `{"bb."}` (src/vggt_graph.cpp:1102): on the CPU backend the q8_0 ENCODER weights are staged as F32, while CUDA runs the real int8 GEMM. On the gate frame the q8_0 `scale` rel reads 0.001772 (CPU) vs 0.005113 (CUDA), and the arm probe `cuda_attn_teaser_q8_cpu.json` reproduces the split on teaser (CPU 0.04622 vs the CUDA value in the table above). The 2026-12-08 gate table read 0.00177 vs 0.01409 — an 8x gap before the 2026-12-10/12 binary changes; the mechanism is unchanged.

**Why teaser specifically.** `assets/teaser.png` is 2938x1128 (aspect 2.6) BICUBIC-squashed to 518x518 with 45.6% near-white and 1.1% near-black pixels — far outside the training distribution, which pushes the CLS token into a region where the encoder's quantization noise is amplified. On ordinary frames the same q8_0 scale rel is 0.00036 (NYUv2), 0.00125 (KITTI) and 0.00289 (ETH3D), i.e. teaser is a 16-128x outlier on the SAME mechanism, not a different bug.

**Verdict: not a defect.** The gate matrix is 6/6 PASS, the official q8_0 bench's worst non-`fov_x` row is 0.0067, and the mechanism is quantization noise through a global multiplier — inherent to the q8_0 tier, not a porting error. A possible mitigation is to have `MoGe2Impl` opt into `dequant_quant_on_cuda()` (pi4 already does, for the same reason: "deep stack + massive activations chaotically amplify MMQ's q8_1 activation-quantization noise on degenerate inputs"), at the cost of losing the encoder's int8 speedup on CUDA. That is a tier trade-off, not a fix, and is left as a decision.

## Gate matrix (`gate_matrix_moge2_2026-12-15.txt`, f16 / q8_0 x CPU / CUDA / Vulkan)

Command: `scripts/e2e_gate_matrix.sh moge2 "f16 q8_0"`. Reference: `scripts/spy_torch_moge2.py` (fp32, vendored `MoGeModel`, 518x518 S=1).

| quant | backend | depth med_rel | intrinsics cx rel | intrinsics cy rel | intrinsics fx rel | intrinsics fy rel | local_points med_rel | mask disagree | scale rel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| f16 | cpu | 0.00039 | 0.00000 | 0.00000 | 0.00008 | 0.00008 | 0.00046 | 0.00006 | 0.00043 |
| f16 | cuda | 0.00087 | 0.00000 | 0.00000 | 0.00039 | 0.00039 | 0.00115 | 0.00021 | 0.00119 |
| f16 | vulkan | 0.00031 | 0.00000 | 0.00000 | 0.00011 | 0.00011 | 0.00038 | 0.00039 | 0.00046 |
| q8_0 | cpu | 0.00441 | 0.00000 | 0.00000 | 0.00281 | 0.00281 | 0.00192 | 0.00079 | 0.00177 |
| q8_0 | cuda | 0.01137 | 0.00000 | 0.00000 | 0.00346 | 0.00346 | 0.00833 | 0.00313 | 0.00511 |
| q8_0 | vulkan | 0.00172 | 0.00000 | 0.00000 | 0.00350 | 0.00350 | 0.00174 | 0.00139 | 0.00297 |

## Latency

518x518 S=1. `scripts/bench_torch_moge2.py` times the FULL official `infer()` (encoder + heads + scipy focal/shift + force_projection), which is exactly what the C++ `run()` covers, so the two columns measure the same work. The rows below come from the 2026-12-12 shipped-binary (ggml 0.27.0) sessions: warmup 5 / repeats 30 on every arm, torch and cpp alternating inside each round. This table quotes p50; the latency BAR quotes min-of-30, because this box has a permanent co-tenant and contention only ADDS latency (RESULTS.md §21.7).

| harness | tier | HxW | S | p50 ms | p95 ms |
| --- | --- | --- | --- | --- | --- |
| torch cpu | fp32 | 518x518 | 1 | 1614.0 | 1649.4 |
| torch cuda | fp32 | 518x518 | 1 | 52.3 | 54.1 |
| cpp CPU | f16 | 518x518 | 1 | 2091.5 | 2121.0 |
| cpp CPU | q8_0 | 518x518 | 1 | 2089.2 | 2135.5 |
| cpp CUDA | f16 | 518x518 | 1 | 34.1 | 34.5 |
| cpp CUDA | q8_0 | 518x518 | 1 | 31.5 | 32.4 |
| cpp Vulkan | f16 | 518x518 | 1 | 41.3 | 41.5 |
| cpp Vulkan | q8_0 | 518x518 | 1 | 40.2 | 40.4 |

Ratios below are cpp time / torch time, so **lower is faster**; the READMEs and MODEL_CARDS quote the reciprocal (torch/cpp) as a speedup — 0.70x here is the 1.42x there.

| cpp backend | tier | cpp / torch of the SAME device class (lower = faster) |
| --- | --- | --- |
| CPU | f16 | 1.30x |
| CPU | q8_0 | 1.29x |
| CUDA | f16 | 0.65x |
| CUDA | q8_0 | 0.60x |
| Vulkan | f16 | 0.79x |
| Vulkan | q8_0 | 0.77x |


**CPU closure (2026-12-15, matched session).** The CPU rows above predate two CPU levers in `0004-ggml-cpu.patch` — a direct 3x3 F32 conv with fused replicate pad + bias (`ggml_conv_2d_direct`, -204.0 ms on moge2 f16) and an explicit AVX2 4x3 F32 SGEMM microkernel (**bit-exact**) — which close the CPU gap (RESULTS.md §41; raw `benchmarks/results/cpu_moge_direct_2026-12-15/raw/matched_final_results.json`, warmup 1 / repeats 5, alternating arms, 2 rounds):

| cpp CPU vs torch fp32 CPU (p50 mean of the 2 rounds) | ms | speedup |
| --- | --- | --- |
| torch fp32 | 1583.74 | — |
| cpp f16 | 1211.97 | 1.31x |
| cpp q8_0 | 1217.91 | 1.30x |

## im2col adjacent-iow tiling + k==s conv_transpose GEMM (CUDA, old patches 0006 + 0007 — now in `0002-ggml-cuda.patch`)

The `im2col<float,__half>` 34.7% share had been read as "already at the bandwidth bound, the store is F16". It is not: the `--dot` traffic (4330.5 MB over 53 instances) divided by the measured 15.84 ms is **273 GB/s** on a ~1000 GB/s part. Two microbenchs settled the mechanism:

- **The store width is not the lever.** Vectorising the store (V dst elements per thread; the dst offset is affine in the index) reached only 388 GB/s, and `V=2/TP=2` was *slower* than `V=1/TP=4` on every 3x3 shape (880 vs 741 us on the largest).

- **The reads are.** Upstream gives one block ONE `(iow, ioh)` and gathers 576 elements spread over 64 channel planes 1.41 MB apart, so the 9x window reuse never reaches L1. Giving a block 4 adjacent `iow` (s0==1 makes their taps consecutive in the same cache line) is worth 2.4-2.9x **bit-exactly** — moge2 f16 CUDA md5 for `local_points`/`depth`/`mask`/`scale` are `71829fa9f5` / `88af0e2477` / `04107539bc` / `fcf5cc91f2` with and without `MAPGGML_NO_IM2COL_TP4=1`. Shipped: **f16 43.3 -> 35.3 ms (-18.5%)**, **q8_0 40.8 -> 32.9 ms (-19.6%)**.

With `k==s` every output element is fed by exactly one input pixel, so `conv2d_transpose_ks_kernel` degenerates into a per-output-pixel `c_in` dot product with both operands strided by a whole plane: **3.4 TFLOPS**, 1/24 of cuBLAS. But `oh = 2*ih+kh`, `ow = 2*iw+kw`, phase `p = kh*2+kw` makes `O_p[co, pix] = sum_ci Wp[p][co, ci] * X[ci, pix]` a plain GEMM, and `X` is already `[Cin, NP]` row-major in ggml order — only `W` needs a one-off repack (its ne layout interleaves the phase into the fastest axis). Microbench 6.9x / 6.8x / 5.8x; shipped **q8_0 32.76 -> 29.37 ms (-3.39)**, **f16 37.71 -> 33.51 ms (-4.20)**, 10 symmetric alternating rounds, `MAPGGML_NO_CONVT_GEMM=1` control. nsys confirms `conv2d_transpose_ks_kernel` is gone entirely.

**This one is NOT bit-exact** — the GEMM rounds `X` to F16 (the ks kernel kept it F32). The moge2 f16 CUDA cell moves lp 0.00016 -> 0.00028, depth 0.00012 -> 0.00062, fx 0.00027 -> **0.00079** against the 12-08 0.001 floor (headroom 74% -> 21%); under the recalibrated 2026-12-10 thresholds the shipped fx cell reads 0.000387 against a 0.0006 floor (35% headroom); scale is unchanged. Keeping `X` F32 through a TF32 GEMM would be worse, not better (10 vs 11 mantissa bits).

Deliberately left alone: `k_bin_bcast op_add` (3.54 ms, 342 instances) is already at the hardware limit — 9.58 GB of add traffic at 2.7 TB/s of mixed L2/DRAM bandwidth. The only lever is fusing the bias into a `CUBLASLT_EPILOGUE_BIAS` epilogue, which needs a new ggml op.

## Reconstruction comparison

- image: `/home/asher/develop/code/dl/MultiViewRecon/data/eval/NYUv2/00000/image.jpg`
- geometry: square 518x518 (S=1)
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- cli (vulkan arm): `/home/asher/develop/code/dl/MultiViewRecon/build-vulkan/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.83797 | 0.00000 | 268324 |
| f16 | 0.00009 | 0.00024 | 0.000000 | 0.83779 | 0.00021 | 268324 |
| f16 (vulkan) | 0.00006 | 0.00006 | 0.000000 | 0.83799 | 0.00003 | 268324 |
| q8_0 | 0.00162 | 0.00158 | 0.000000 | 0.83531 | 0.00317 | 268324 |
| q8_0 (vulkan) | 0.00265 | 0.00077 | 0.000000 | 0.83535 | 0.00312 | 268324 |

Figures: `recon_depth_comparison.png`, `recon_mask_comparison.png`, `recon_pointcloud_comparison.png`.

## Reconstruction comparison (`recon_comparison_eth3d_2048x1365`)

- image: `/home/asher/develop/code/dl/MultiViewRecon/data/eval/ETH3D/courtyard/DSC_0286/image.jpg`
- geometry: native 1365x2048, official grid 49x73 (num_tokens=3600) -> encoder 686x1022, --out-size 1365 2048
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- cli (vulkan arm): `/home/asher/develop/code/dl/MultiViewRecon/build-vulkan/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.55171 | 0.00000 | 2795520 |
| f16 | 0.00540 | 0.00409 | 0.000000 | 0.55078 | 0.00168 | 2795520 |
| f16 (vulkan) | 0.00010 | 0.00014 | 0.000000 | 0.55164 | 0.00014 | 2795520 |
| q8_0 | 0.00165 | 0.00259 | 0.000000 | 0.55243 | 0.00131 | 2795520 |
| q8_0 (vulkan) | 0.00328 | 0.00329 | 0.000000 | 0.55172 | 0.00002 | 2795520 |

Figures: `recon_depth_comparison_eth3d_2048x1365.png`, `recon_mask_comparison_eth3d_2048x1365.png`, `recon_pointcloud_comparison_eth3d_2048x1365.png`.

## Reconstruction comparison (`recon_comparison_kitti_1242x375`)

- image: `/home/asher/develop/code/dl/MultiViewRecon/data/eval/KITTI/2011_09_26_drive_0002/image_02/0000000006/image.jpg`
- geometry: native 375x1242, official grid 33x109 (num_tokens=3600) -> encoder 462x1526, --out-size 375 1242
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- cli (vulkan arm): `/home/asher/develop/code/dl/MultiViewRecon/build-vulkan/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.51583 | 0.00000 | 413415 |
| f16 | 0.00069 | 0.00128 | 0.000019 | 0.51644 | 0.00118 | 413408 |
| f16 (vulkan) | 0.00023 | 0.00034 | 0.000011 | 0.51597 | 0.00028 | 413414 |
| q8_0 | 0.00299 | 0.00417 | 0.000047 | 0.51669 | 0.00168 | 413417 |
| q8_0 (vulkan) | 0.00208 | 0.00176 | 0.000030 | 0.51545 | 0.00073 | 413423 |

Figures: `recon_depth_comparison_kitti_1242x375.png`, `recon_mask_comparison_kitti_1242x375.png`, `recon_pointcloud_comparison_kitti_1242x375.png`.

## Reconstruction comparison (`recon_comparison_nyuv2_624x464`)

- image: `/home/asher/develop/code/dl/MultiViewRecon/data/eval/NYUv2/00000/image.jpg`
- geometry: native 464x624, official grid 52x70 (num_tokens=3600) -> encoder 728x980, --out-size 464 624
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- cli (vulkan arm): `/home/asher/develop/code/dl/MultiViewRecon/build-vulkan/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.77238 | 0.00000 | 289536 |
| f16 | 0.00202 | 0.00497 | 0.000000 | 0.76966 | 0.00352 | 289536 |
| f16 (vulkan) | 0.00009 | 0.00013 | 0.000000 | 0.77245 | 0.00009 | 289536 |
| q8_0 | 0.00183 | 0.00566 | 0.000000 | 0.76593 | 0.00836 | 289536 |
| q8_0 (vulkan) | 0.00404 | 0.00336 | 0.000000 | 0.76683 | 0.00719 | 289536 |

Figures: `recon_depth_comparison_nyuv2_624x464.png`, `recon_mask_comparison_nyuv2_624x464.png`, `recon_pointcloud_comparison_nyuv2_624x464.png`.

## Reconstruction comparison (`recon_comparison_teaser_518`)

- image: `/home/asher/develop/code/dl/MultiViewRecon/third_party/mapanything-src/assets/teaser.png`
- geometry: square 518x518 (S=1)
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- cli (vulkan arm): `/home/asher/develop/code/dl/MultiViewRecon/build-vulkan/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 1.32641 | 0.00000 | 229428 |
| f16 | 0.00242 | 0.00148 | 0.000321 | 1.32780 | 0.00105 | 229458 |
| f16 (vulkan) | 0.00060 | 0.00197 | 0.000522 | 1.32828 | 0.00141 | 229294 |
| q8_0 | 0.06558 | 0.05950 | 0.003630 | 1.33475 | 0.00629 | 230310 |
| q8_0 (vulkan) | 0.00972 | 0.00883 | 0.000779 | 1.32777 | 0.00103 | 229313 |

Figures: `recon_depth_comparison_teaser_518.png`, `recon_mask_comparison_teaser_518.png`, `recon_pointcloud_comparison_teaser_518.png`.

