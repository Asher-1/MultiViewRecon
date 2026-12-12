# moge3 reconstruction comparison

- image: `/home/asher/develop/code/dl/MultiViewRecon/third_party/mapanything-src/assets/teaser.png`
- geometry: square 518x518 (S=1)
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- cli (vulkan arm): `/home/asher/develop/code/dl/MultiViewRecon/build-vulkan/bin/vggt-cli`
- torch: official `moge.model.v3.MoGeModel` (fp32, apply_mask=False, refine_steps=0)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe3Impl`)
- all deltas are vs the torch reference

- normal metrics are computed ONLY where both masks are valid (the C++ writes zeros outside its mask, torch leaves real unit vectors there — see the script docstring)

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px | normal med_rel | normal cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 1.03910 | 0.00000 | 139603 | 0.00000 | 1.000000 |
| f16 | 0.00299 | 0.00345 | 0.000119 | 1.03826 | 0.00081 | 139609 | 0.00098 | 0.999999 |
| f16 (vulkan) | 0.00219 | 0.00239 | 0.000157 | 1.03873 | 0.00036 | 139629 | 0.00064 | 1.000000 |
| q8_0 | 0.02298 | 0.02533 | 0.001122 | 1.03592 | 0.00307 | 139402 | 0.00579 | 0.999981 |
| q8_0 (vulkan) | 0.00927 | 0.00990 | 0.000566 | 1.03780 | 0.00126 | 139659 | 0.00477 | 0.999988 |
