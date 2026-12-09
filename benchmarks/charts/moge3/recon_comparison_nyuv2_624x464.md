# moge3 reconstruction comparison

- image: `data/eval/NYUv2/00000/image.jpg`
- geometry: native 464x624, official grid 52x70 (num_tokens=3600) -> encoder 728x980, --out-size 464 624
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v3.MoGeModel` (fp32, apply_mask=False, refine_steps=0)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe3Impl`)
- all deltas are vs the torch reference

- normal metrics are computed ONLY where both masks are valid (the C++ writes zeros outside its mask, torch leaves real unit vectors there — see the script docstring)

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px | normal med_rel | normal cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 0.80524 | 0.00000 | 289536 | 0.00000 | 1.000000 |
| f16 | 0.00161 | 0.00127 | 0.000000 | 0.80490 | 0.00043 | 289536 | 0.00082 | 1.000000 |
| q8_0 | 0.00139 | 0.00247 | 0.000000 | 0.80637 | 0.00140 | 289536 | 0.00320 | 0.999996 |
