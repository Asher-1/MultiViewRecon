# moge2 reconstruction comparison

- image: `/home/asher/develop/code/dl/MultiViewRecon/data/eval/NYUv2/00000/image.jpg`
- geometry: square 518x518 (S=1)
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- cli (vulkan arm): `/home/asher/develop/code/dl/MultiViewRecon/build-vulkan/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.83797 | 0.00000 | 268324 |
| f16 | 0.00009 | 0.00024 | 0.000000 | 0.83779 | 0.00021 | 268324 |
| f16 (vulkan) | 0.00006 | 0.00006 | 0.000000 | 0.83799 | 0.00003 | 268324 |
| q8_0 | 0.00162 | 0.00158 | 0.000000 | 0.83531 | 0.00317 | 268324 |
| q8_0 (vulkan) | 0.00265 | 0.00077 | 0.000000 | 0.83535 | 0.00312 | 268324 |
