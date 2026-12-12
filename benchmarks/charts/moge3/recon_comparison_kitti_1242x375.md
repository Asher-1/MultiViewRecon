# moge3 reconstruction comparison

- image: `/home/asher/develop/code/dl/MultiViewRecon/data/eval/KITTI/2011_09_26_drive_0002/image_02/0000000006/image.jpg`
- geometry: native 375x1242, official grid 33x109 (num_tokens=3600) -> encoder 462x1526, --out-size 375 1242
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- cli (vulkan arm): `/home/asher/develop/code/dl/MultiViewRecon/build-vulkan/bin/vggt-cli`
- torch: official `moge.model.v3.MoGeModel` (fp32, apply_mask=False, refine_steps=0)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe3Impl`)
- all deltas are vs the torch reference

- normal metrics are computed ONLY where both masks are valid (the C++ writes zeros outside its mask, torch leaves real unit vectors there — see the script docstring)

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px | normal med_rel | normal cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.53045 | 0.00000 | 413488 | 0.00000 | 1.000000 |
| f16 | 0.00089 | 0.00136 | 0.000021 | 0.53085 | 0.00075 | 413478 | 0.00266 | 0.999997 |
| f16 (vulkan) | 0.00031 | 0.00024 | 0.000011 | 0.53065 | 0.00038 | 413485 | 0.00106 | 0.999999 |
| q8_0 | 0.00151 | 0.00256 | 0.000039 | 0.53140 | 0.00180 | 413478 | 0.00908 | 0.999971 |
| q8_0 (vulkan) | 0.00125 | 0.00135 | 0.000026 | 0.53057 | 0.00022 | 413488 | 0.00411 | 0.999990 |
