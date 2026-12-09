# moge3 reconstruction comparison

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
