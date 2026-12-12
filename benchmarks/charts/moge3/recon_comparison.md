# moge3 reconstruction comparison

- image: `/home/asher/develop/code/dl/MultiViewRecon/data/eval/NYUv2/00000/image.jpg`
- geometry: square 518x518 (S=1)
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- cli (vulkan arm): `/home/asher/develop/code/dl/MultiViewRecon/build-vulkan/bin/vggt-cli`
- torch: official `moge.model.v3.MoGeModel` (fp32, apply_mask=False, refine_steps=0)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe3Impl`)
- all deltas are vs the torch reference

- normal metrics are computed ONLY where both masks are valid (the C++ writes zeros outside its mask, torch leaves real unit vectors there — see the script docstring)

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px | normal med_rel | normal cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.85554 | 0.00000 | 268324 | 0.00000 | 1.000000 |
| f16 | 0.00017 | 0.00010 | 0.000000 | 0.85535 | 0.00022 | 268324 | 0.00041 | 1.000000 |
| f16 (vulkan) | 0.00019 | 0.00018 | 0.000000 | 0.85555 | 0.00001 | 268324 | 0.00048 | 1.000000 |
| q8_0 | 0.00029 | 0.00023 | 0.000000 | 0.85544 | 0.00013 | 268324 | 0.00216 | 0.999994 |
| q8_0 (vulkan) | 0.00231 | 0.00141 | 0.000000 | 0.85463 | 0.00106 | 268324 | 0.00212 | 0.999998 |
