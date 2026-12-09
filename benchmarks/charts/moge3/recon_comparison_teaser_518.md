# moge3 reconstruction comparison

- image: `/home/asher/develop/code/dl/MultiViewRecon/third_party/mapanything-src/assets/teaser.png`
- geometry: square 518x518 (S=1)
- cli: `/home/asher/develop/code/dl/MultiViewRecon/build-cuda/bin/vggt-cli`
- torch: official `moge.model.v3.MoGeModel` (fp32, apply_mask=False, refine_steps=0)
- cpp: `vggt-cli` (`src/vggt_graph.cpp::MoGe3Impl`)
- all deltas are vs the torch reference

- normal metrics are computed ONLY where both masks are valid (the C++ writes zeros outside its mask, torch leaves real unit vectors there — see the script docstring)

| run | depth med_rel | points med_rel | mask disagree | fx | fx rel | mask px | normal med_rel | normal cos |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch | 0.00000 | 0.00000 | 0.000000 | 1.03910 | 0.00000 | 139603 | 0.00000 | 1.000000 |
| f16 | 0.00038 | 0.00163 | 0.000280 | 1.03740 | 0.00164 | 139672 | 0.00085 | 1.000000 |
| q8_0 | 0.03064 | 0.02767 | 0.001047 | 1.04271 | 0.00347 | 139450 | 0.00409 | 0.999991 |
