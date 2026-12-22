# moge3 reconstruction comparison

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
