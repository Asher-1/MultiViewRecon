# moge2 reconstruction comparison

- image: `/home/asher/develop/code/dl/MultiViewRecon/data/eval/ETH3D/courtyard/DSC_0286/image.jpg`
- geometry: native 1365x2048, official grid 49x73 (num_tokens=3600) -> encoder 686x1022, --out-size 1365 2048
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- cli (vulkan arm): `/home/asher/develop/code/dl/MultiViewRecon/build-vulkan/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.55171 | 0.00000 | 2795520 |
| f16 | 0.00540 | 0.00409 | 0.000000 | 0.55078 | 0.00168 | 2795520 |
| f16 (vulkan) | 0.00010 | 0.00014 | 0.000000 | 0.55164 | 0.00014 | 2795520 |
| q8_0 | 0.00165 | 0.00259 | 0.000000 | 0.55243 | 0.00131 | 2795520 |
| q8_0 (vulkan) | 0.00328 | 0.00329 | 0.000000 | 0.55172 | 0.00002 | 2795520 |
