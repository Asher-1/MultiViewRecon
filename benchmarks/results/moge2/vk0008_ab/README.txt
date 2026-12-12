ggml patch 0008 (Vulkan im2col adjacent-ow) — moge2 A/B latency arm
==========================================================================
518x518, S=1, warmup 5 / repeats 30, build-vulkan built 2026-12-10 18:06.
Same binary, same session; the only difference is MAPGGML_VK_NO_IM2COL_TP4
(OFF = tile 1 = upstream, ON = tile 4 = shipped). The ON arm UNSETS the var
(pitfall #30: getenv() != nullptr counts as SET).

model  quant    OFF p50   ON p50   OFF min   ON min   speedup(min)
moge2  f16        54.03    49.99     53.96    49.92   1.081x
moge2  q8_0       51.90    47.86     51.86    47.82   1.084x

Per-op profile, microbench and bit-exactness evidence are moge3's (the
moge2 and moge3 conv stacks execute the same 3x3 im2col shapes, and the
microbench shapes are named after the moge levels):
  benchmarks/results/moge3/vk0008_ab/README.md
  benchmarks/results/moge3/vk0008_ab/im2col_microbench_{off,on}_2026-12-10.txt
  benchmarks/results/moge3/vk0008_ab/vk_profile_moge3_{off,on}_2026-12-10.txt

Gate: benchmarks/results/gate_matrix_moge_vk0008_2026-12-10.log — 12/12 PASS,
and both moge2 Vulkan cells print digit-for-digit identical metrics to the
pre-patch benchmarks/results/moge2/gate_matrix_moge2_2026-12-10.txt.
