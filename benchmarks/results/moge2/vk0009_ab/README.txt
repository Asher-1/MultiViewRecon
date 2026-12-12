2026-12-10 — moge2 Vulkan levers (same session as moge3)

Full record: ../../moge3/vk0009_ab/README.md   (read its §0 first: the first
archived gate/A-B of this round ran on binaries that were missing two of the
four shipped changes, and the CONCAT ratio was quoted from single runs)
Microbench: ../../moge3/vk0009_ab/vk_ops_microbench_prod_2026-12-10.txt
             (PRODUCTION backend options; the _final file ran NV_coopmat2 and
             only its conv section is superseded — CONCAT/CONT/im2col-alone
             are not)
A/B raw:    ../../moge3/vk0009_ab/ab_moge2_vulkan_4arm_2026-12-10.txt
            ../../moge3/vk0009_ab/ab_moge2_cuda_4arm_2026-12-10.txt
Interleave: ../../moge3/vk0009_ab/interleaved_moge2_torch_vs_cpp_2026-12-10.txt
Gate:       ../../gate_matrix_moge_vk0009_final_2026-12-10.log     (12/12 PASS)
            ../../gate_matrix_moge_vk0009_reverify_2026-12-10.log  (re-run after
            the 21:06 comment-only edit; diff vs the line above = 0 lines)
            ../gate_matrix_moge2_2026-12-10b.txt                   (6/6, charts)

moge2 is the same ConvStack minus the normal head, so the four pad shapes, the
five conv-tail shapes and the four im2col shapes are identical to moge3's; only
the node counts differ (no nhead).

End-to-end A/B, FINAL binary, warmup 5 / repeats 30, 3 ALTERNATING rounds:

  moge2 f16 Vulkan 518x518 S=1
    ALL-OFF (post-0008)              50.82 ms
    + Vulkan F16 im2col              44.62 ms   1.139x
    + F16 im2col + pad-replicate     41.15 ms   1.235x
    ALL-ON (+ conv-tail reshape
            + dropped pad cont)      39.89 ms   1.274x

  moge2 f16 CUDA (same harness)
    ALL-OFF                          36.69 ms
    + F16 im2col (Vulkan-only knob)  36.61 ms   1.002x  <- no-op, as expected
    + pad-replicate                  33.01 ms   1.111x
    ALL-ON                           31.28 ms   1.173x

Same-load INTERLEAVED vs official torch (3 rounds, min-of-30):

  torch CUDA 45.00 | cpp CUDA f16 31.65 (1.422x) | cpp Vulkan f16 39.66 (1.135x)
  Vulkan/CUDA 1.253x   (was 1.56x before this round; vs torch it was 0.89x)

Same-session absolute table (min / p50, quiet box, warmup 5 / repeats 30;
torch CPU 3/10):

  CUDA   f16 31.83 / 33.28   q8_0 30.29 / 32.43
  Vulkan f16 39.83 / 41.80   q8_0 37.37 / 40.93
  CPU    f16 2533.48 / 2560.78   q8_0 2532.47 / 2566.83
  torch CUDA 44.96 / 46.30   torch CPU 1558.68 / 1595.93

CPU is 0.62x against the official torch CPU arm; the two 12-10 Vulkan levers do
not touch the CPU backend. The real-scene recon charts are unaffected (the CUDA
cells are bit-identical across this round).
