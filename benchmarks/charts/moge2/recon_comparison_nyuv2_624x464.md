# moge2 reconstruction comparison

- image: `/home/asher/develop/code/dl/MultiViewRecon/data/eval/NYUv2/00000/image.jpg`
- geometry: native 464x624, official grid 52x70 (num_tokens=3600) -> encoder 728x980, --out-size 464 624
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- cli (vulkan arm): `/home/asher/develop/code/dl/MultiViewRecon/build-vulkan/bin/vggt-cli`
- torch: official `moge.model.v2.MoGeModel` (fp32, apply_mask=False)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe2Impl`)
- all deltas are vs the torch reference

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px |
| --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.77238 | 0.00000 | 289536 |
| f16 | 0.00202 | 0.00497 | 0.000000 | 0.76966 | 0.00352 | 289536 |
| f16 (vulkan) | 0.00009 | 0.00013 | 0.000000 | 0.77245 | 0.00009 | 289536 |
| q8_0 | 0.00183 | 0.00566 | 0.000000 | 0.76593 | 0.00836 | 289536 |
| q8_0 (vulkan) | 0.00404 | 0.00336 | 0.000000 | 0.76683 | 0.00719 | 289536 |
