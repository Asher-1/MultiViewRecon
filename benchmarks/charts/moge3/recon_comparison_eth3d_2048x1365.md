# moge3 reconstruction comparison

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
