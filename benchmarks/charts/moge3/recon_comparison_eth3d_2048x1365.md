# moge3 reconstruction comparison

- image: `/home/asher/develop/code/dl/MultiViewRecon/data/eval/ETH3D/courtyard/DSC_0286/image.jpg`
- geometry: native 1365x2048, official grid 49x73 (num_tokens=3600) -> encoder 686x1022, --out-size 1365 2048
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- cli (vulkan arm): `/home/asher/develop/code/dl/MultiViewRecon/build-vulkan/bin/vggt-cli`
- torch: official `moge.model.v3.MoGeModel` (fp32, apply_mask=False, refine_steps=0)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe3Impl`)
- all deltas are vs the torch reference

- normal metrics are computed ONLY where both masks are valid (the C++ writes zeros outside its mask, torch leaves real unit vectors there — see the script docstring)

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px | normal med_rel | normal cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.51017 | 0.00000 | 2795520 | 0.00000 | 1.000000 |
| f16 | 0.00303 | 0.00270 | 0.000000 | 0.50980 | 0.00072 | 2795520 | 0.00111 | 1.000000 |
| f16 (vulkan) | 0.00009 | 0.00048 | 0.000000 | 0.51047 | 0.00060 | 2795520 | 0.00073 | 1.000000 |
| q8_0 | 0.00607 | 0.00580 | 0.000000 | 0.50999 | 0.00036 | 2795520 | 0.00326 | 0.999996 |
| q8_0 (vulkan) | 0.00217 | 0.00160 | 0.000000 | 0.51193 | 0.00346 | 2795520 | 0.00293 | 0.999998 |
