# MoGe-2 (Ruicheng/moge-2-vitl) — MultiViewRecon model report

Monocular family: DINOv2 ViT-L/14 encoder + ConvStack neck/heads +
host-side intrinsics recovery. Output contract has **no pose**.

## Gate matrix (f16 / q8_0 x CPU / CUDA / Vulkan)

Command: `scripts/e2e_gate_matrix.sh moge2 "f16 q8_0"`. Reference: `scripts/spy_torch_moge2.py` (fp32, vendored `MoGeModel`, 518x518 S=1).

| quant | backend | depth med_rel | intrinsics cx rel | intrinsics cy rel | intrinsics fx rel | intrinsics fy rel | local_points med_rel | mask disagree | scale rel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| f16 | cpu | 0.00039 | 0.00000 | 0.00000 | 0.00008 | 0.00008 | 0.00046 | 0.00006 | 0.00043 |
| f16 | cuda | 0.00062 | 0.00000 | 0.00000 | 0.00079 | 0.00079 | 0.00028 | 0.00038 | 0.00010 |
| f16 | vulkan | 0.00206 | 0.00000 | 0.00000 | 0.00023 | 0.00023 | 0.00190 | 0.00222 | 0.00261 |
| q8_0 | cpu | 0.00441 | 0.00000 | 0.00000 | 0.00281 | 0.00281 | 0.00192 | 0.00079 | 0.00177 |
| q8_0 | cuda | 0.02040 | 0.00000 | 0.00000 | 0.00529 | 0.00529 | 0.01526 | 0.00127 | 0.01409 |
| q8_0 | vulkan | 0.00104 | 0.00000 | 0.00000 | 0.00326 | 0.00326 | 0.00189 | 0.00244 | 0.00309 |

## im2col adjacent-iow tiling + k==s conv_transpose GEMM (CUDA, ggml patches 0006 + 0007)

The `im2col<float,__half>` 34.7% share had been read as "already at the bandwidth bound, the store is F16". It is not: the `--dot` traffic (4330.5 MB over 53 instances) divided by the measured 15.84 ms is **273 GB/s** on a ~1000 GB/s part. Two microbenchs settled the mechanism:

- **The store width is not the lever.** Vectorising the store (V dst elements per thread; the dst offset is affine in the index) reached only 388 GB/s, and `V=2/TP=2` was *slower* than `V=1/TP=4` on every 3x3 shape (880 vs 741 us on the largest).

- **The reads are.** Upstream gives one block ONE `(iow, ioh)` and gathers 576 elements spread over 64 channel planes 1.41 MB apart, so the 9x window reuse never reaches L1. Giving a block 4 adjacent `iow` (s0==1 makes their taps consecutive in the same cache line) is worth 2.4-2.9x **bit-exactly** — moge2 f16 CUDA md5 for `local_points`/`depth`/`mask`/`scale` are `71829fa9f5` / `88af0e2477` / `04107539bc` / `fcf5cc91f2` with and without `MAPGGML_NO_IM2COL_TP4=1`. Shipped: **f16 43.3 -> 35.3 ms (-18.5%)**, **q8_0 40.8 -> 32.9 ms (-19.6%)**.

With `k==s` every output element is fed by exactly one input pixel, so `conv2d_transpose_ks_kernel` degenerates into a per-output-pixel `c_in` dot product with both operands strided by a whole plane: **3.4 TFLOPS**, 1/24 of cuBLAS. But `oh = 2*ih+kh`, `ow = 2*iw+kw`, phase `p = kh*2+kw` makes `O_p[co, pix] = sum_ci Wp[p][co, ci] * X[ci, pix]` a plain GEMM, and `X` is already `[Cin, NP]` row-major in ggml order — only `W` needs a one-off repack (its ne layout interleaves the phase into the fastest axis). Microbench 6.9x / 6.8x / 5.8x; shipped **q8_0 32.76 -> 29.37 ms (-3.39)**, **f16 37.71 -> 33.51 ms (-4.20)**, 10 symmetric alternating rounds, `MAPGGML_NO_CONVT_GEMM=1` control. nsys confirms `conv2d_transpose_ks_kernel` is gone entirely.

**This one is NOT bit-exact** — the GEMM rounds `X` to F16 (the ks kernel kept it F32). The moge2 f16 CUDA cell moves lp 0.00016 -> 0.00028, depth 0.00012 -> 0.00062, fx 0.00027 -> **0.00079** against a 0.001 floor (headroom 74% -> 21%); scale is unchanged. Keeping `X` F32 through a TF32 GEMM would be worse, not better (10 vs 11 mantissa bits).

Deliberately left alone: `k_bin_bcast op_add` (3.54 ms, 342 instances) is already at the hardware limit — 9.58 GB of add traffic at 2.7 TB/s of mixed L2/DRAM bandwidth. The only lever is fusing the bias into a `CUBLASLT_EPILOGUE_BIAS` epilogue, which needs a new ggml op.

## Reconstruction comparison

- image: `../data/eval/NYUv2/00000/image.jpg`
- geometry: square 518x518 (S=1)
- cli: `/home/asher/develop/code/dl/map-anything-ggml/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.83797 | 0.00000 | 268324 |
| f16 | 0.00018 | 0.00011 | 0.000000 | 0.83817 | 0.00025 | 268324 |
| q8_0 | 0.00178 | 0.00137 | 0.000000 | 0.83556 | 0.00287 | 268324 |

Figures: `recon_depth_comparison.png`, `recon_mask_comparison.png`, `recon_pointcloud_comparison.png`.

## Reconstruction comparison (`recon_comparison_eth3d_2048x1365`)

- image: `../data/eval/ETH3D/courtyard/DSC_0286/image.jpg`
- geometry: native 1365x2048, official grid 49x73 (num_tokens=3600) -> encoder 686x1022, --out-size 1365 2048
- cli: `/home/asher/develop/code/dl/map-anything-ggml/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.55171 | 0.00000 | 2795520 |
| f16 | 0.00551 | 0.00432 | 0.000000 | 0.55078 | 0.00169 | 2795520 |
| q8_0 | 0.00580 | 0.00573 | 0.000000 | 0.55165 | 0.00010 | 2795520 |

Figures: `recon_depth_comparison_eth3d_2048x1365.png`, `recon_mask_comparison_eth3d_2048x1365.png`, `recon_pointcloud_comparison_eth3d_2048x1365.png`.

## Reconstruction comparison (`recon_comparison_kitti_1242x375`)

- image: `../data/eval/KITTI/2011_09_26_drive_0002/image_02/0000000006/image.jpg`
- geometry: native 375x1242, official grid 33x109 (num_tokens=3600) -> encoder 462x1526, --out-size 375 1242
- cli: `/home/asher/develop/code/dl/map-anything-ggml/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.51583 | 0.00000 | 413415 |
| f16 | 0.00071 | 0.00138 | 0.000021 | 0.51659 | 0.00149 | 413407 |
| q8_0 | 0.00096 | 0.00219 | 0.000041 | 0.51726 | 0.00278 | 413414 |

Figures: `recon_depth_comparison_kitti_1242x375.png`, `recon_mask_comparison_kitti_1242x375.png`, `recon_pointcloud_comparison_kitti_1242x375.png`.

## Reconstruction comparison (`recon_comparison_nyuv2_624x464`)

- image: `../data/eval/NYUv2/00000/image.jpg`
- geometry: native 464x624, official grid 52x70 (num_tokens=3600) -> encoder 728x980, --out-size 464 624
- cli: `/home/asher/develop/code/dl/map-anything-ggml/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.77238 | 0.00000 | 289536 |
| f16 | 0.00167 | 0.00474 | 0.000000 | 0.76958 | 0.00362 | 289536 |
| q8_0 | 0.00631 | 0.00283 | 0.000000 | 0.76574 | 0.00860 | 289536 |

Figures: `recon_depth_comparison_nyuv2_624x464.png`, `recon_mask_comparison_nyuv2_624x464.png`, `recon_pointcloud_comparison_nyuv2_624x464.png`.

## Reconstruction comparison (`recon_comparison_teaser_518`)

- image: `../assets/teaser.png`
- geometry: square 518x518 (S=1)
- cli: `/home/asher/develop/code/dl/map-anything-ggml/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 1.32641 | 0.00000 | 229428 |
| f16 | 0.00487 | 0.00306 | 0.000559 | 1.32893 | 0.00190 | 229286 |
| q8_0 | 0.07458 | 0.05957 | 0.003153 | 1.34584 | 0.01465 | 230160 |

Figures: `recon_depth_comparison_teaser_518.png`, `recon_mask_comparison_teaser_518.png`, `recon_pointcloud_comparison_teaser_518.png`.

