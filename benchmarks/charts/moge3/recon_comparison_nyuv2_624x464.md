# moge3 reconstruction comparison

- image: `/home/asher/develop/code/dl/MultiViewRecon/data/eval/NYUv2/00000/image.jpg`
- geometry: native 464x624, official grid 52x70 (num_tokens=3600) -> encoder 728x980, --out-size 464 624
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- cli (vulkan arm): `/home/asher/develop/code/dl/MultiViewRecon/build-vulkan/bin/vggt-cli`
- torch: official `moge.model.v3.MoGeModel` (fp32, apply_mask=False, refine_steps=0)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe3Impl`)
- all deltas are vs the torch reference

- normal metrics are computed ONLY where both masks are valid (the C++ writes zeros outside its mask, torch leaves real unit vectors there — see the script docstring)

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px | normal med_rel | normal cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.80524 | 0.00000 | 289536 | 0.00000 | 1.000000 |
| f16 | 0.00152 | 0.00118 | 0.000000 | 0.80490 | 0.00043 | 289536 | 0.00087 | 1.000000 |
| f16 (vulkan) | 0.00028 | 0.00017 | 0.000000 | 0.80543 | 0.00023 | 289536 | 0.00042 | 1.000000 |
| q8_0 | 0.00072 | 0.00131 | 0.000000 | 0.80605 | 0.00100 | 289536 | 0.00333 | 0.999997 |
| q8_0 (vulkan) | 0.00100 | 0.00094 | 0.000000 | 0.80518 | 0.00008 | 289536 | 0.00229 | 0.999998 |
