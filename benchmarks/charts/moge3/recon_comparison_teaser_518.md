# moge3 reconstruction comparison

- image: `third_party/mapanything-src/assets/teaser.png`
- geometry: square 518x518 (S=1)
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- cli (vulkan arm): `/home/asher/develop/code/dl/MultiViewRecon/build-vulkan/bin/vggt-cli`
- torch: official `moge.model.v3.MoGeModel` (fp32, apply_mask=False, refine_steps=3)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe3Impl`)
- all deltas are vs the torch reference

- normal metrics are computed ONLY where both masks are valid (the C++ writes zeros outside its mask, torch leaves real unit vectors there — see the script docstring)

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px | normal med_rel | normal cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 1.03625 | 0.00000 | 139605 | 0.00000 | 1.000000 |
| f16 | 0.00319 | 0.00362 | 0.000112 | 1.03554 | 0.00069 | 139609 | 0.00098 | 0.999999 |
| f16 (vulkan) | 0.00236 | 0.00249 | 0.000194 | 1.03605 | 0.00019 | 139625 | 0.00079 | 1.000000 |
| q8_0 | 0.02322 | 0.02534 | 0.001129 | 1.03342 | 0.00273 | 139402 | 0.00579 | 0.999981 |
| q8_0 (vulkan) | 0.00911 | 0.00992 | 0.000563 | 1.03505 | 0.00115 | 139658 | 0.00487 | 0.999987 |
