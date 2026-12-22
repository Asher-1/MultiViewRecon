# moge3 reconstruction comparison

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
