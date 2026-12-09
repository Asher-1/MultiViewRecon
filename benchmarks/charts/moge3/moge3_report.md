# MoGe-3 (Ruicheng/moge-3-vitl) — MultiViewRecon model report

Monocular family, **Stage A**: the DINOv2 ViT-L/14 encoder + ConvStack neck/heads + host-side intrinsics recovery of MoGe-2, **plus the normal head**, at `refine_steps=0`. Output contract has **no pose**.

> **The refiner is not in this model.** `convert_moge3_to_gguf.py` drops all 86 `refiner.*` tensors and writes `moge3.refine_steps = 0`, so the point map is the UN-refined one. `refine_steps=0` is a legitimate upstream inference mode, but the fine-detail gain that motivates MoGe-3 is absent. See `MoGe-3_EVALUATION.md` for the stage B/C path and the five items that gate it.

## Official MoGe eval (`--mg moge3`, tag `full`)

Driver: `scripts/bench_moge_official.py --arch moge3 --side both`.

Both sides run the official `moge/scripts/eval_baseline.py` on the same protocol: `resolution_level=9` (3600 base tokens, `num_tokens_range` 1200..3600 — identical to moge-2-vitl), the official `round()` patch grid, `apply_mask=False`, and `refine_steps=0` on the torch side so the reference is the same model the GGUF implements. The torch side is quant-independent, so a `full_q8_0` tag re-runs only the cpp arm.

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

Both sides run the official `moge/scripts/eval_baseline.py` on the same protocol: `resolution_level=9` (3600 base tokens, `num_tokens_range` 1200..3600 — identical to moge-2-vitl), the official `round()` patch grid, `apply_mask=False`, and `refine_steps=0` on the torch side so the reference is the same model the GGUF implements. The torch side is quant-independent, so a `full_q8_0` tag re-runs only the cpp arm.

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

## Gate matrix (`gate_matrix_moge3_2026-12-08.txt`)

Thresholds are calibrated to moge3's OWN noise floor (worst measured cell x1.5), not inherited from moge2 — see the Vulkan note below.

| quant | backend | local_points med_rel | depth med_rel | mask disagree | scale rel | normal med_rel |
| --- | --- | --- | --- | --- | --- | --- |
| f16 | cpu | 0.000330 / 0.0105 | 0.000350 / 0.0095 | 0.000019 / 0.0005 | 0.000235 / 0.0095 | 0.000040 / 0.0015 |
| f16 | cuda | 0.001030 / 0.0105 | 0.001560 / 0.0095 | 0.000112 / 0.0005 | 0.001005 / 0.0095 | 0.000180 / 0.0015 |
| f16 | vulkan | 0.006830 / 0.0105 | 0.006130 / 0.0095 | 0.000272 / 0.0005 | 0.006113 / 0.0095 | 0.000730 / 0.0015 |
| q8_0 | cpu | 0.006400 / 0.01 | 0.007460 / 0.0115 | 0.000347 / 0.0013 | 0.002130 / 0.008 | 0.000940 / 0.003 |
| q8_0 | cuda | 0.002940 / 0.01 | 0.003400 / 0.0115 | 0.000801 / 0.0013 | 0.005273 / 0.008 | 0.001500 / 0.003 |
| q8_0 | vulkan | 0.002630 / 0.01 | 0.004030 / 0.0115 | 0.000641 / 0.0013 | 0.001315 / 0.008 | 0.001290 / 0.003 |

Cells read `measured / threshold`, both taken from the gate log's own output; every cell is PASS.

## Latency (same session, 518x518 S=1)

CUDA/Vulkan warmup 3 / repeats 10, CPU warmup 1 / repeats 3 — the repo-wide convention. Only ratios measured in the SAME session are meaningful; absolute milliseconds are not comparable across sessions.

The `moge2` rows are same-session controls from `benchmarks/results/moge3/ab/` (see its README), NOT moge2's shipped numbers — they exist so the moge2-vs-moge3 delta here is like-for-like.

| model | backend | quant | p50 ms |
| --- | --- | --- | --- |
| moge3 | CPU | f16 | 2630.4 |
| moge3 | CPU | q8_0 | 2627.2 |
| moge3 | CUDA | f16 | 38.0 |
| moge3 | CUDA | q8_0 | 35.4 |
| moge3 | Vulkan | f16 | 89.5 |
| moge3 | Vulkan | q8_0 | 88.2 |
| moge2 | CPU | f16 | 2292.8 |
| moge2 | CPU | q8_0 | 2287.3 |
| moge2 | CUDA | f16 | 32.7 |
| moge2 | CUDA | q8_0 | 30.1 |
| moge2 | Vulkan | f16 | 74.9 |
| moge2 | Vulkan | q8_0 | 74.5 |
| moge3 torch fp32 CPU | 330.9M params | fp32 | 2348.41 |
| moge3 torch fp32 CUDA | 330.9M params | fp32 | 39.95 |

Speedup vs the same model + same backend torch arm (higher is faster):

| model | backend | f16 | q8_0 |
| --- | --- | --- | --- |
| moge3 | CPU | 0.89x | 0.89x |
| moge3 | CUDA | 1.05x | 1.13x |

No ratio for: moge2/CPU, moge2/CUDA, moge2/Vulkan, moge3/Vulkan (no persisted torch arm for that model+backend).

## Real-scene reconstruction comparison

### `recon_comparison.md`


- image: `data/eval/NYUv2/00000/image.jpg`
- geometry: square 518x518 (S=1)
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v3.MoGeModel` (fp32, apply_mask=False, refine_steps=0)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe3Impl`)
- all deltas are vs the torch reference

- normal metrics are computed ONLY where both masks are valid (the C++ writes zeros outside its mask, torch leaves real unit vectors there — see the script docstring)

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px | normal med_rel | normal cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.85554 | 0.00000 | 268324 | 0.00000 | 1.000000 |
| f16 | 0.00005 | 0.00007 | 0.000000 | 0.85548 | 0.00008 | 268324 | 0.00044 | 1.000000 |
| q8_0 | 0.00042 | 0.00032 | 0.000000 | 0.85506 | 0.00057 | 268324 | 0.00219 | 0.999995 |

### `recon_comparison_eth3d_2048x1365.md`


- image: `data/eval/ETH3D/courtyard/DSC_0286/image.jpg`
- geometry: native 1365x2048, official grid 49x73 (num_tokens=3600) -> encoder 686x1022, --out-size 1365 2048
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v3.MoGeModel` (fp32, apply_mask=False, refine_steps=0)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe3Impl`)
- all deltas are vs the torch reference

- normal metrics are computed ONLY where both masks are valid (the C++ writes zeros outside its mask, torch leaves real unit vectors there — see the script docstring)

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px | normal med_rel | normal cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.51017 | 0.00000 | 2795520 | 0.00000 | 1.000000 |
| f16 | 0.00300 | 0.00273 | 0.000000 | 0.50983 | 0.00067 | 2795520 | 0.00113 | 0.999999 |
| q8_0 | 0.00817 | 0.00723 | 0.000000 | 0.50937 | 0.00157 | 2795520 | 0.00335 | 0.999996 |

### `recon_comparison_kitti_1242x375.md`


- image: `data/eval/KITTI/2011_09_26_drive_0002/image_02/0000000006/image.jpg`
- geometry: native 375x1242, official grid 33x109 (num_tokens=3600) -> encoder 462x1526, --out-size 375 1242
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v3.MoGeModel` (fp32, apply_mask=False, refine_steps=0)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe3Impl`)
- all deltas are vs the torch reference

- normal metrics are computed ONLY where both masks are valid (the C++ writes zeros outside its mask, torch leaves real unit vectors there — see the script docstring)

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px | normal med_rel | normal cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.53045 | 0.00000 | 413488 | 0.00000 | 1.000000 |
| f16 | 0.00058 | 0.00113 | 0.000021 | 0.53094 | 0.00092 | 413478 | 0.00263 | 0.999997 |
| q8_0 | 0.00237 | 0.00344 | 0.000037 | 0.53145 | 0.00188 | 413483 | 0.00933 | 0.999970 |

### `recon_comparison_nyuv2_624x464.md`


- image: `data/eval/NYUv2/00000/image.jpg`
- geometry: native 464x624, official grid 52x70 (num_tokens=3600) -> encoder 728x980, --out-size 464 624
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v3.MoGeModel` (fp32, apply_mask=False, refine_steps=0)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe3Impl`)
- all deltas are vs the torch reference

- normal metrics are computed ONLY where both masks are valid (the C++ writes zeros outside its mask, torch leaves real unit vectors there — see the script docstring)

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px | normal med_rel | normal cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.80524 | 0.00000 | 289536 | 0.00000 | 1.000000 |
| f16 | 0.00161 | 0.00127 | 0.000000 | 0.80490 | 0.00043 | 289536 | 0.00082 | 1.000000 |
| q8_0 | 0.00139 | 0.00247 | 0.000000 | 0.80637 | 0.00140 | 289536 | 0.00320 | 0.999996 |

### `recon_comparison_teaser_518.md`


- image: `/home/asher/develop/code/dl/MultiViewRecon/third_party/mapanything-src/assets/teaser.png`
- geometry: square 518x518 (S=1)
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v3.MoGeModel` (fp32, apply_mask=False, refine_steps=0)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe3Impl`)
- all deltas are vs the torch reference

- normal metrics are computed ONLY where both masks are valid (the C++ writes zeros outside its mask, torch leaves real unit vectors there — see the script docstring)

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px | normal med_rel | normal cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 1.03910 | 0.00000 | 139603 | 0.00000 | 1.000000 |
| f16 | 0.00038 | 0.00163 | 0.000280 | 1.03740 | 0.00164 | 139672 | 0.00085 | 1.000000 |
| q8_0 | 0.03064 | 0.02767 | 0.001047 | 1.04271 | 0.00347 | 139450 | 0.00409 | 0.999991 |

## Coverage caveats

- `config_full.skipped.txt`: skipped (no local data/eval/<name>): Synth4K
- `config_full_q8_0.skipped.txt`: skipped (no local data/eval/<name>): Synth4K
- `config_subset20.skipped.txt`: skipped (no local data/eval/<name>): Synth4K

`configs/eval/moge3.json` lists 9 benchmarks; Synth4K (3840x2160) has no local `data/eval/Synth4K`, so the run covers the other 8 (5462 images). This is a data gap, not a protocol difference — both sides see exactly the same 8 sets.

## The Vulkan noise floor is a checkpoint property, not a bug

moge3's Vulkan f16 gate floor is 3.6x moge2's (local_points med_rel 0.00683 vs 0.00190) on the same build, same frames, same graph shape. Three controls settled it (AGENTS.md pitfall #51):

1. **The new branch is not the cause.** Binary-patching the GGUF's `has_normal_head` bool to false — one byte, every tensor kept — reproduced local_points / depth / scale bit-identically.
2. **It is not an f16 problem.** An f32 GGUF of BOTH checkpoints gives moge3 0.00678 and moge2 0.00180, so the backend's f32 shaders are fine and the floor is in the weights.
3. **The quantized tier is MORE accurate than f16 on Vulkan** (q8_0 0.00263 vs f16 0.00683), which is a shader-path difference, not a precision loss.

Hence moge3 has its own threshold table rather than inheriting moge2's.

## Not done

- **Stage B/C (the Sparse3DUNet refiner).** Not started; the five open questions in `MoGe-3_EVALUATION.md` §8 must be answered first.
- **A paper-protocol eval.** MoGe defines no protocol beyond the official harness used above, so there is nothing extra to run.
- **An `f32` shipped tier.** No model in this repo ships an f32 GGUF; f32 was used only as a diagnostic.

