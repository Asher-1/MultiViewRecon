# MoGe-3 (Ruicheng/moge-3-vitl) — MultiViewRecon model report

Monocular family: the DINOv2 ViT-L/14 encoder + ConvStack neck/heads + host-side intrinsics recovery of MoGe-2, **plus the normal head** and the **3-step Sparse3DUNet sparse-3D refiner** (Stage B/C, shipped: `refine_steps=3`, 86 `ref.*` tensors in the GGUF, 700 tensors total). Output contract has **no pose**.

> **Stage B/C is implemented and aligned (2026-12-22).** The refiner runs at the points-head resolution (592x592 for a 518x518 input, z-binned at 1/256 log-depth) in CUDA (device-side index build), Vulkan (device conv0 + host index build) and CPU (host); it is verified by the per-step refiner-only gate rows (6/6 PASS), a two-sided ETH3D official-harness parity check, the updated native-aspect reconstruction comparisons, and the same-session speed comparison. Details: `MoGe-3_EVALUATION.md` sixth status update, `benchmarks/results/moge3/refiner_speed_2026-12-22.txt`, `gate_moge3_refiner_calibration_2026-12-22.txt`, `official_refiner_eth3d_s10_2026-12-22.txt`.

## Official MoGe eval (`--mg moge3`, tag `refiner_eth3d_s10`)

Driver: `scripts/bench_moge_official.py --arch moge3 --side both --subset 10 --benchmarks ETH3D --tag refiner_eth3d_s10` (torch baseline wrapper `scripts/moge_official_torch_refiner.py` installs the flex_gemm Triton shim).

Both sides run the official `moge/scripts/eval_baseline.py` on the same protocol: `resolution_level=9` (3600 base tokens, `num_tokens_range` 1200..3600 — identical to moge-2-vitl), the official `round()` patch grid, `apply_mask=False`, and `refine_steps=3` on BOTH sides (torch runs the real `moge.model.v3` with the flex_gemm Triton shim and SPCONV TF32 pinned off; the C++ GGUF carries the 86 refiner tensors, 700 tensors / has_refiner=true / refine_steps=3). The torch side is quant-independent, so a `_q8_0` tag re-runs only the cpp arm.

> **The normal head is NOT covered here, and cannot be.** The `normal` metric group needs `pred['normal']` AND `gt['normal']`; no entry in `configs/eval/moge3.json` sets a `normal` GT filename, and the official torch baseline (`moge-src/baselines/moge.py`) never returns `pred['normal']` either. Adding it would mean editing the upstream submodule, which is forbidden. Normal parity is therefore established by the gate matrix and the reconstruction comparison instead.

- metric rows compared: **32**
- median |delta|: **4.975e-05**
- worst |delta|: **0.00688** (ETH3D / fov_x / mae: torch 3.37868 vs cpp 3.38556)
- rows with |delta| > 1e-2: **0**

Per-benchmark worst |delta|:

| benchmark | metric rows | worst |delta| | where |
| --- | --- | --- | --- |
| ETH3D | 16 | 0.00688 | fov_x / mae |
| mean | 16 | 0.00688 | fov_x / mae |

## Official MoGe eval (`--mg moge3`, tag `refiner_eth3d_s10_q8_0`)

Driver: `scripts/bench_moge_official.py --arch moge3 --side cpp --subset 10 --benchmarks ETH3D --gguf models/gguf/moge3-q8_0.gguf --tag refiner_eth3d_s10_q8_0`, then `--merge-only` against the copied torch arm (torch is quant-independent).

Both sides run the official `moge/scripts/eval_baseline.py` on the same protocol: `resolution_level=9` (3600 base tokens, `num_tokens_range` 1200..3600 — identical to moge-2-vitl), the official `round()` patch grid, `apply_mask=False`, and `refine_steps=3` on BOTH sides (torch runs the real `moge.model.v3` with the flex_gemm Triton shim and SPCONV TF32 pinned off; the C++ GGUF carries the 86 refiner tensors, 700 tensors / has_refiner=true / refine_steps=3). The torch side is quant-independent, so a `_q8_0` tag re-runs only the cpp arm.

> **The normal head is NOT covered here, and cannot be.** The `normal` metric group needs `pred['normal']` AND `gt['normal']`; no entry in `configs/eval/moge3.json` sets a `normal` GT filename, and the official torch baseline (`moge-src/baselines/moge.py`) never returns `pred['normal']` either. Adding it would mean editing the upstream submodule, which is forbidden. Normal parity is therefore established by the gate matrix and the reconstruction comparison instead.

- metric rows compared: **32**
- median |delta|: **1.384e-04**
- worst |delta|: **0.07103** (ETH3D / fov_x / deviation: torch 2.78826 vs cpp 2.71723)
- rows with |delta| > 1e-2: **4**

Rows over 1e-2:

| benchmark | group | metric | torch | cpp | delta |
| --- | --- | --- | --- | --- | --- |
| ETH3D | fov_x | deviation | 2.78826 | 2.71723 | -0.07103 |
| mean | fov_x | deviation | 2.78826 | 2.71723 | -0.07103 |
| ETH3D | fov_x | mae | 3.37868 | 3.33808 | -0.04060 |
| mean | fov_x | mae | 3.37868 | 3.33808 | -0.04060 |

Per-benchmark worst |delta|:

| benchmark | metric rows | worst |delta| | where |
| --- | --- | --- | --- |
| ETH3D | 16 | 0.07103 | fov_x / deviation |
| mean | 16 | 0.07103 | fov_x / deviation |

## Official MoGe eval (`--mg moge3`, tag `full`)

Driver: `scripts/bench_moge_official.py --arch moge3 --side both`.

Both sides run the official `moge/scripts/eval_baseline.py` on the same protocol: `resolution_level=9` (3600 base tokens, `num_tokens_range` 1200..3600 — identical to moge-2-vitl), the official `round()` patch grid, `apply_mask=False`, and `refine_steps=0` (historical Stage-A tier: refiner not yet in the GGUF). The torch side is quant-independent, so a `_q8_0` tag re-runs only the cpp arm.

> **The normal head is NOT covered here, and cannot be.** The `normal` metric group needs `pred['normal']` AND `gt['normal']`; no entry in `configs/eval/moge3.json` sets a `normal` GT filename, and the official torch baseline (`moge-src/baselines/moge.py`) never returns `pred['normal']` either. Adding it would mean editing the upstream submodule, which is forbidden. Normal parity is therefore established by the gate matrix and the reconstruction comparison instead.

- metric rows compared: **141**
- median |delta|: **7.182e-05**
- worst |delta|: **0.06500** (Sintel / fov_x / deviation: torch 3.79429 vs cpp 3.72930)
- rows with |delta| > 1e-2: **6**

Rows over 1e-2:

| benchmark | group | metric | torch | cpp | delta |
| --- | --- | --- | --- | --- | --- |
| Sintel | fov_x | deviation | 3.79429 | 3.72930 | -0.06500 |
| Spring | fov_x | deviation | 25.26321 | 25.21148 | -0.05173 |
| Spring | fov_x | mae | 25.28165 | 25.23005 | -0.05160 |
| iBims-1 | fov_x | deviation | 5.08543 | 5.12377 | +0.03834 |
| iBims-1 | fov_x | mae | 5.53823 | 5.56364 | +0.02541 |
| Sintel | fov_x | mae | 10.44111 | 10.42500 | -0.01611 |

Per-benchmark worst |delta|:

| benchmark | metric rows | worst |delta| | where |
| --- | --- | --- | --- |
| DIODE | 16 | 0.00423 | fov_x / deviation |
| ETH3D | 16 | 0.00487 | fov_x / deviation |
| HAMMER | 17 | 0.00179 | depth_metric / delta1 |
| KITTI | 16 | 0.00816 | fov_x / deviation |
| NYUv2 | 16 | 0.00742 | fov_x / deviation |
| Sintel | 13 | 0.06500 | fov_x / deviation |
| Spring | 13 | 0.05173 | fov_x / deviation |
| iBims-1 | 17 | 0.03834 | fov_x / deviation |
| mean | 17 | 0.00779 | fov_x / deviation |

## Official MoGe eval (`--mg moge3`, tag `full_q8_0`)

Driver: `scripts/bench_moge_official.py --arch moge3 --side cpp --gguf models/gguf/moge3-q8_0.gguf --tag full_q8_0`, then `--merge-only --tag full_q8_0` against the UNCHANGED `torch_full.json` (copied to `torch_full_q8_0.json`) — the torch arm is quant-independent, so re-running it would only burn GPU time.

Both sides run the official `moge/scripts/eval_baseline.py` on the same protocol: `resolution_level=9` (3600 base tokens, `num_tokens_range` 1200..3600 — identical to moge-2-vitl), the official `round()` patch grid, `apply_mask=False`, and `refine_steps=0` (historical Stage-A tier: refiner not yet in the GGUF). The torch side is quant-independent, so a `_q8_0` tag re-runs only the cpp arm.

> **The normal head is NOT covered here, and cannot be.** The `normal` metric group needs `pred['normal']` AND `gt['normal']`; no entry in `configs/eval/moge3.json` sets a `normal` GT filename, and the official torch baseline (`moge-src/baselines/moge.py`) never returns `pred['normal']` either. Adding it would mean editing the upstream submodule, which is forbidden. Normal parity is therefore established by the gate matrix and the reconstruction comparison instead.

- metric rows compared: **141**
- median |delta|: **1.050e-04**
- worst |delta|: **0.10878** (Spring / fov_x / deviation: torch 25.26321 vs cpp 25.15443)
- rows with |delta| > 1e-2: **15**

Rows over 1e-2:

| benchmark | group | metric | torch | cpp | delta |
| --- | --- | --- | --- | --- | --- |
| Spring | fov_x | deviation | 25.26321 | 25.15443 | -0.10878 |
| Spring | fov_x | mae | 25.28165 | 25.17381 | -0.10783 |
| Sintel | fov_x | deviation | 3.79429 | 3.70650 | -0.08779 |
| ETH3D | fov_x | deviation | 3.07025 | 3.00904 | -0.06120 |
| HAMMER | fov_x | deviation | 13.77009 | 13.80181 | +0.03172 |
| HAMMER | fov_x | mae | 13.77009 | 13.80181 | +0.03172 |
| ETH3D | fov_x | mae | 4.02713 | 3.99997 | -0.02715 |
| mean | fov_x | deviation | 8.87968 | 8.85275 | -0.02693 |
| DIODE | fov_x | deviation | 7.60841 | 7.58250 | -0.02591 |
| DIODE | fov_x | mae | 7.72645 | 7.70088 | -0.02557 |
| NYUv2 | fov_x | deviation | 0.42172 | 0.44385 | +0.02213 |
| iBims-1 | fov_x | mae | 5.53823 | 5.55374 | +0.01551 |
| KITTI | depth_metric | delta1 | 0.56495 | 0.54951 | -0.01544 |
| iBims-1 | fov_x | deviation | 5.08543 | 5.09989 | +0.01446 |
| mean | fov_x | mae | 10.05247 | 10.03897 | -0.01350 |

Per-benchmark worst |delta|:

| benchmark | metric rows | worst |delta| | where |
| --- | --- | --- | --- |
| DIODE | 16 | 0.02591 | fov_x / deviation |
| ETH3D | 16 | 0.06120 | fov_x / deviation |
| HAMMER | 17 | 0.03172 | fov_x / deviation |
| KITTI | 16 | 0.01544 | depth_metric / delta1 |
| NYUv2 | 16 | 0.02213 | fov_x / deviation |
| Sintel | 13 | 0.08779 | fov_x / deviation |
| Spring | 13 | 0.10878 | fov_x / deviation |
| iBims-1 | 17 | 0.01551 | fov_x / mae |
| mean | 17 | 0.02693 | fov_x / deviation |

## Gate matrix (`gate_matrix_moge3_2026-12-22.txt`)

Thresholds are calibrated to moge3's OWN noise floor (worst measured cell x1.5), not inherited from moge2 — see the Vulkan note below.

| quant | backend | local_points med_rel | depth med_rel | mask disagree | scale rel | normal med_rel |
| --- | --- | --- | --- | --- | --- | --- |
| f16 | cpu | 0.000430 / 0.0017 | 0.000540 / 0.0021 | 0.000026 / 0.00017 | 0.000236 / 0.0019 | 0.000060 / 0.00032 |
| f16 | cuda | 0.001310 / 0.0017 | 0.001550 / 0.0021 | 0.000060 / 0.00017 | 0.000376 / 0.0019 | 0.000160 / 0.00032 |
| f16 | vulkan | 0.001140 / 0.0017 | 0.001240 / 0.0021 | 0.000142 / 0.00017 | 0.001221 / 0.0019 | 0.000260 / 0.00032 |
| q8_0 | cpu | 0.005740 / 0.0096 | 0.007010 / 0.0112 | 0.000347 / 0.0009 | 0.002130 / 0.0067 | 0.000950 / 0.002 |
| q8_0 | cuda | 0.003260 / 0.0096 | 0.002410 / 0.0112 | 0.000578 / 0.0009 | 0.004415 / 0.0067 | 0.001340 / 0.002 |
| q8_0 | vulkan | 0.002640 / 0.0096 | 0.002580 / 0.0112 | 0.000581 / 0.0009 | 0.002857 / 0.0067 | 0.001340 / 0.002 |

Cells read `measured / threshold`, both taken from the gate log's own output; every cell is PASS.

Refiner-only rows (per-step `out_logz`, worst over the 3 steps; `logz` = worst `logz_in`/`logz_refined` med_rel):

| quant | backend | steps | logz med_rel | out_logz med_rel | corr min | max |ratio-1| |
| --- | --- | --- | --- | --- | --- | --- |
| f16 | cpu | 3 | 0.00044 | 0.00570 | 0.991201 | 0.01350 |
| f16 | cuda | 3 | 0.00158 | 0.02007 | 0.946738 | 0.02740 |
| f16 | vulkan | 3 | 0.00177 | 0.01734 | 0.931215 | 0.04980 |
| q8_0 | cpu | 3 | 0.00778 | 0.02429 | 0.924390 | 0.04670 |
| q8_0 | cuda | 3 | 0.01187 | 0.02773 | 0.901923 | 0.00490 |
| q8_0 | vulkan | 3 | 0.00676 | 0.02448 | 0.917379 | 0.06840 |

Calibration / wrong-arm rejection: `benchmarks/results/moge3/gate_moge3_refiner_calibration_2026-12-22.txt`.

## Latency (same session, 518x518 S=1)

The `moge3` rows come from the shipped 3-step refiner tier (`latency_moge3_*_refiner_*.json`; warmup 5 / repeats 20 on GPU, warmup 2 / repeats 5 on CPU) with the same-session torch arm `bench_torch_moge3_cuda_ref3.json` (real v3, refine_steps=3, warmup 3 / repeats 10). `inference_total` covers Stage-A graph + 3-step refiner + final coordinate resize. The official torch refiner is flex_gemm/CUDA-only, so no torch CPU arm exists for the refiner tier (the CPU rows are cpp-only).

The `moge2` rows are same-session controls from `benchmarks/results/moge3/ab/` (see its README), NOT moge2's shipped numbers — they exist so the moge2-vs-moge3 delta here is like-for-like.

| model | backend | quant | p50 ms |
| --- | --- | --- | --- |
| moge3 | CPU | f16 | 5178.5 |
| moge3 | CPU | q8_0 | 5453.0 |
| moge3 | CUDA | f16 | 91.7 |
| moge3 | CUDA | q8_0 | 89.0 |
| moge3 | Vulkan | f16 | 179.9 |
| moge3 | Vulkan | q8_0 | 178.2 |
| moge2 | CPU | f16 | 2292.8 |
| moge2 | CPU | q8_0 | 2287.3 |
| moge2 | CUDA | f16 | 32.7 |
| moge2 | CUDA | q8_0 | 30.1 |
| moge2 | Vulkan | f16 | 74.9 |
| moge2 | Vulkan | q8_0 | 74.5 |
| moge3 torch fp32 CUDA | 370.3M params | fp32 | 137.65 |

Speedup vs the same model + same backend torch arm (higher is faster):

| model | backend | f16 | q8_0 |
| --- | --- | --- | --- |
| moge3 | CUDA | 1.50x | 1.55x |

No ratio for: moge2/CPU, moge2/CUDA, moge2/Vulkan, moge3/CPU, moge3/Vulkan (no persisted torch arm for that model+backend).


**Stage-A CPU closure (2026-12-15, matched session, historical refine_steps=0 arm).** These CPU rows predate the 3-step refiner tier and two CPU levers in `0004-ggml-cpu.patch` — a direct 3x3 F32 conv with fused replicate pad + bias and an explicit AVX2 4x3 F32 SGEMM microkernel (bit-exact) (RESULTS.md §41; raw `benchmarks/results/cpu_moge_direct_2026-12-15/raw/matched_final_results.json`):

| cpp CPU vs torch fp32 CPU (p50 mean of the 2 rounds) | ms | speedup |
| --- | --- | --- |
| torch fp32 | 1748.07 | — |
| cpp f16 | 1365.74 | 1.28x |
| cpp q8_0 | 1369.57 | 1.28x |

## Real-scene reconstruction comparison

### `recon_comparison.md`


- image: `data/eval/NYUv2/00000/image.jpg`
- geometry: square 518x518 (S=1)
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- cli (vulkan arm): `/home/asher/develop/code/dl/MultiViewRecon/build-vulkan/bin/vggt-cli`
- torch: official `moge.model.v3.MoGeModel` (fp32, apply_mask=False, refine_steps=3)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe3Impl`)
- all deltas are vs the torch reference

- normal metrics are computed ONLY where both masks are valid (the C++ writes zeros outside its mask, torch leaves real unit vectors there — see the script docstring)

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px | normal med_rel | normal cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.85554 | 0.00000 | 268324 | 0.00000 | 1.000000 |
| f16 | 0.00023 | 0.00023 | 0.000000 | 0.85541 | 0.00015 | 268324 | 0.00041 | 1.000000 |
| f16 (vulkan) | 0.00042 | 0.00033 | 0.000000 | 0.85570 | 0.00019 | 268324 | 0.00080 | 1.000000 |
| q8_0 | 0.00045 | 0.00043 | 0.000000 | 0.85549 | 0.00005 | 268324 | 0.00217 | 0.999994 |
| q8_0 (vulkan) | 0.00236 | 0.00165 | 0.000000 | 0.85475 | 0.00092 | 268324 | 0.00221 | 0.999998 |

### `recon_comparison_eth3d_2048x1365.md`


- image: `data/eval/ETH3D/courtyard/DSC_0286/image.jpg`
- geometry: native 1365x2048, official grid 49x73 (num_tokens=3600) -> encoder 686x1022, --out-size 1365 2048
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- cli (vulkan arm): `/home/asher/develop/code/dl/MultiViewRecon/build-vulkan/bin/vggt-cli`
- torch: official `moge.model.v3.MoGeModel` (fp32, apply_mask=False, refine_steps=3)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe3Impl`)
- all deltas are vs the torch reference

- normal metrics are computed ONLY where both masks are valid (the C++ writes zeros outside its mask, torch leaves real unit vectors there — see the script docstring)

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px | normal med_rel | normal cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.51035 | 0.00000 | 2795520 | 0.00000 | 1.000000 |
| f16 | 0.00317 | 0.00270 | 0.000000 | 0.50996 | 0.00076 | 2795520 | 0.00110 | 1.000000 |
| f16 (vulkan) | 0.00034 | 0.00045 | 0.000000 | 0.51066 | 0.00061 | 2795520 | 0.00124 | 1.000000 |
| q8_0 | 0.00622 | 0.00596 | 0.000000 | 0.51016 | 0.00038 | 2795520 | 0.00325 | 0.999996 |
| q8_0 (vulkan) | 0.00204 | 0.00166 | 0.000000 | 0.51211 | 0.00345 | 2795520 | 0.00315 | 0.999999 |

### `recon_comparison_kitti_1242x375.md`


- image: `data/eval/KITTI/2011_09_26_drive_0002/image_02/0000000006/image.jpg`
- geometry: native 375x1242, official grid 33x109 (num_tokens=3600) -> encoder 462x1526, --out-size 375 1242
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- cli (vulkan arm): `/home/asher/develop/code/dl/MultiViewRecon/build-vulkan/bin/vggt-cli`
- torch: official `moge.model.v3.MoGeModel` (fp32, apply_mask=False, refine_steps=3)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe3Impl`)
- all deltas are vs the torch reference

- normal metrics are computed ONLY where both masks are valid (the C++ writes zeros outside its mask, torch leaves real unit vectors there — see the script docstring)

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px | normal med_rel | normal cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.53047 | 0.00000 | 413488 | 0.00000 | 1.000000 |
| f16 | 0.00098 | 0.00142 | 0.000021 | 0.53089 | 0.00079 | 413478 | 0.00265 | 0.999997 |
| f16 (vulkan) | 0.00060 | 0.00049 | 0.000017 | 0.53072 | 0.00047 | 413484 | 0.00154 | 0.999999 |
| q8_0 | 0.00172 | 0.00287 | 0.000039 | 0.53144 | 0.00183 | 413478 | 0.00908 | 0.999971 |
| q8_0 (vulkan) | 0.00128 | 0.00143 | 0.000024 | 0.53064 | 0.00031 | 413487 | 0.00445 | 0.999990 |

### `recon_comparison_nyuv2_624x464.md`


- image: `data/eval/NYUv2/00000/image.jpg`
- geometry: native 464x624, official grid 52x70 (num_tokens=3600) -> encoder 728x980, --out-size 464 624
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- cli (vulkan arm): `/home/asher/develop/code/dl/MultiViewRecon/build-vulkan/bin/vggt-cli`
- torch: official `moge.model.v3.MoGeModel` (fp32, apply_mask=False, refine_steps=3)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe3Impl`)
- all deltas are vs the torch reference

- normal metrics are computed ONLY where both masks are valid (the C++ writes zeros outside its mask, torch leaves real unit vectors there — see the script docstring)

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px | normal med_rel | normal cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.80519 | 0.00000 | 289536 | 0.00000 | 1.000000 |
| f16 | 0.00145 | 0.00120 | 0.000000 | 0.80490 | 0.00036 | 289536 | 0.00087 | 1.000000 |
| f16 (vulkan) | 0.00043 | 0.00024 | 0.000000 | 0.80545 | 0.00033 | 289536 | 0.00072 | 1.000000 |
| q8_0 | 0.00087 | 0.00154 | 0.000000 | 0.80604 | 0.00107 | 289536 | 0.00333 | 0.999997 |
| q8_0 (vulkan) | 0.00106 | 0.00108 | 0.000000 | 0.80521 | 0.00003 | 289536 | 0.00238 | 0.999998 |

### `recon_comparison_teaser_518.md`


- image: `third_party/mapanything-src/assets/teaser.png`
- geometry: square 518x518 (S=1)
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- cli (vulkan arm): `/home/asher/develop/code/dl/MultiViewRecon/build-vulkan/bin/vggt-cli`
- torch: official `moge.model.v3.MoGeModel` (fp32, apply_mask=False, refine_steps=3)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe3Impl`)
- all deltas are vs the torch reference

- normal metrics are computed ONLY where both masks are valid (the C++ writes zeros outside its mask, torch leaves real unit vectors there — see the script docstring)

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px | normal med_rel | normal cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 1.03625 | 0.00000 | 139605 | 0.00000 | 1.000000 |
| f16 | 0.00319 | 0.00362 | 0.000112 | 1.03554 | 0.00069 | 139609 | 0.00098 | 0.999999 |
| f16 (vulkan) | 0.00236 | 0.00249 | 0.000194 | 1.03605 | 0.00019 | 139625 | 0.00079 | 1.000000 |
| q8_0 | 0.02322 | 0.02534 | 0.001129 | 1.03342 | 0.00273 | 139402 | 0.00579 | 0.999981 |
| q8_0 (vulkan) | 0.00911 | 0.00992 | 0.000563 | 1.03505 | 0.00115 | 139658 | 0.00487 | 0.999987 |

## Coverage caveats

- `config_full.skipped.txt`: skipped (no local data/eval/<name>): Synth4K
- `config_full_q8_0.skipped.txt`: skipped (no local data/eval/<name>): Synth4K
- `config_refiner_eth3d_s10.skipped.txt`: skipped (no local data/eval/<name>): Synth4K
- `config_refiner_eth3d_s10_q8_0.skipped.txt`: skipped (no local data/eval/<name>): Synth4K
- `config_subset20.skipped.txt`: skipped (no local data/eval/<name>): Synth4K

`configs/eval/moge3.json` lists 9 benchmarks; Synth4K (3840x2160) has no local `data/eval/Synth4K`, so the run covers the other 8 (5462 images). This is a data gap, not a protocol difference — both sides see exactly the same 8 sets.

## Vulkan accuracy: NV_coopmat2 was the floor (2026-12-10)

The 2026-12-08 report concluded that moge3's Vulkan f16 floor was a checkpoint property (3.6x moge2's, local_points 0.00683 vs 0.00190). **That conclusion was FALSIFIED on 2026-12-10** (RESULTS.md §14.8): `NV_coopmat2` rounds its operands to fp16 regardless of the weight dtype — the f32-GGUF control hit the same shader and did not discriminate. NV_coopmat2 is off by default since 2026-12-10 (`BackendOptions::vk_coopmat2` / `--vk-coopmat2` opts back in): the same Vulkan f16 cell moves 0.00683 -> 0.00044 (15x, below CUDA's 0.00113) and the run is FASTER too (69.45 -> 63.35 ms in the §14.8 probe).

The gate thresholds were recalibrated on 2026-12-10 to the worst cell x1.5 (f16 0.0017 / 0.0021 / 0.00017 / 0.0005 / 0.0019, normal 0.00032; q8_0 0.0096 / 0.0112 / 0.0009 / 0.0066 / 0.0067, normal 0.0020). They now have power over the shader path: a `--vk-coopmat2` control arm fails the f16 rows by 4-20x (lp 0.00683 vs 0.0017, depth 0.00613 vs 0.0021, scale 0.006113 vs 0.0019), while the shipped default passes with >= 1.5x margin. moge3 keeps its own threshold table rather than inheriting moge2's.

## Not done

- **A paper-protocol eval.** MoGe defines no protocol beyond the official harness used above, so there is nothing extra to run.
- **An `f32` shipped tier.** No model in this repo ships an f32 GGUF; f32 was used only as a diagnostic.
- **A torch CPU arm for the refiner tier.** The official refiner is flex_gemm (Triton/CUDA), so the CPU rows are cpp-only.

