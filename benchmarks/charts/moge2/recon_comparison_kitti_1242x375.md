# moge2 reconstruction comparison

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
