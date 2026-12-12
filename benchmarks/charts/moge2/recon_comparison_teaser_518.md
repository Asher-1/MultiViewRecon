# moge2 reconstruction comparison

- image: `/home/asher/develop/code/dl/MultiViewRecon/third_party/mapanything-src/assets/teaser.png`
- geometry: square 518x518 (S=1)
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- cli (vulkan arm): `/home/asher/develop/code/dl/MultiViewRecon/build-vulkan/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 1.32641 | 0.00000 | 229428 |
| f16 | 0.00242 | 0.00148 | 0.000321 | 1.32780 | 0.00105 | 229458 |
| f16 (vulkan) | 0.00060 | 0.00197 | 0.000522 | 1.32828 | 0.00141 | 229294 |
| q8_0 | 0.06558 | 0.05950 | 0.003630 | 1.33475 | 0.00629 | 230310 |
| q8_0 (vulkan) | 0.00972 | 0.00883 | 0.000779 | 1.32777 | 0.00103 | 229313 |
