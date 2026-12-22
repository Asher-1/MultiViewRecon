# moge3 reconstruction comparison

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
