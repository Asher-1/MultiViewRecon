# ggml patch 0008 — Vulkan im2col adjacent-ow: same-build A/B record

`third_party/ggml-patches/0008-ggml-generic-vk-im2col-adjacent-ow.patch`
(Vulkan-only, generic, **BIT-EXACT**). The Vulkan mirror of CUDA patch 0006:
one workgroup owns `tile = 4` adjacent `ow` instead of 1, so with `s0 == 1`
the 9x window taps of one `(ic, ky, kx)` sit on the same src cache line and
only the first of the four reads goes to memory.

Both arms below were produced by the SAME binary (`build-vulkan`, built
2026-12-10 18:06) in the SAME session; the only difference is the env var
`MAPGGML_VK_NO_IM2COL_TP4`, which pushes `tile = 1` instead of `4` through
`vk_op_im2col_push_constants::tile` and shrinks the grid accordingly.
Per pitfall #30 `getenv() != nullptr` counts as SET, so the ON arm UNSETS it.

| file | what |
|---|---|
| `off/latency_moge3_518x518x1_Vulkan0.json` | control arm (tile = 1 = upstream behaviour) |
| `on/latency_moge3_518x518x1_Vulkan0.json` | shipped arm (tile = 4) |
| `im2col_microbench_off_2026-12-10.txt` | `tests/im2col_vk_bench.cpp`, tile = 1 |
| `im2col_microbench_on_2026-12-10.txt` | same bench, tile = 4 |
| `vk_profile_moge3_off_2026-12-10.txt` | `GGML_VK_PERF_LOGGER=1`, 4 iterations, tile = 1 |
| `vk_profile_moge3_on_2026-12-10.txt` | same, tile = 4 |

## 1. End-to-end latency (518x518, S=1, warmup 5 / repeats 30, min-of-N)

| model | quant | OFF p50 | ON p50 | OFF min | ON min | speedup (min) |
|---|---|---|---|---|---|---|
| moge3 | f16 | 63.88 | 58.65 | 63.80 | 58.60 | **1.089x** |
| moge3 | q8_0 | 61.84 | 56.56 | 61.78 | 56.53 | **1.093x** |
| moge2 | f16 | 54.03 | 49.99 | 53.96 | 49.92 | **1.081x** |
| moge2 | q8_0 | 51.90 | 47.86 | 51.86 | 47.82 | **1.084x** |

Spread inside each arm is tight (moge3 f16 ON: 58.60-58.96 over 30 samples), so
the 4-5 ms delta is far outside the noise. The moge2 rows live in
`benchmarks/results/moge2/vk0008_ab/`.

## 2. Per-op attribution (moge3 f16, last profile iteration)

| op | n | OFF us | ON us | delta | speedup |
|---|---|---|---|---|---|
| **IM2COL** | 74 | 17482.5 | 12192.7 | **-5289.8** | **1.434x** |
| MUL_MAT f32 m=1024 n=1370 k=4096 | 24 | 4850.7 | 4714.5 | -136.2 | 1.029x |
| CONCAT | 186 | 5602.9 | 5579.1 | -23.8 | 1.004x |
| FLASH_ATTN_EXT | 24 | 4065.3 | 4047.9 | -17.4 | 1.004x |
| ADD | 368 | 4664.4 | 4647.8 | -16.5 | 1.004x |
| MUL_MAT f32 m=1024 n=1370 k=1024 | 96 | 5132.4 | 5119.3 | -13.1 | 1.003x |
| **total** | | **65585.8** | **60219.0** | **-5366.8** | **1.089x** |

Every op other than IM2COL is inside ~1% (noise). The IM2COL delta alone is
**98.6%** of the total delta, so the end-to-end win is fully attributed to the
one lever — no unexplained residue. The ON arm is also far more STABLE
(4 iterations: 60164-60290 us, spread 126 us) than the OFF arm (65586-69048 us,
spread 3459 us).

## 3. Microbench (`tests/im2col_vk_bench.cpp`, min-of-20, f32 dst)

| shape | OFF ms | ON ms | speedup |
|---|---|---|---|
| calib K=1 592 (OW=592 IC=64 1x1) | 0.511 | 0.314 | **1.627x** |
| moge lvl0 (OW=592 IC=64 3x3) | 1.614 | 1.161 | **1.390x** |
| moge lvl1 (OW=296 IC=64 3x3) | 0.428 | 0.314 | **1.363x** |
| moge lvl2 (OW=148 IC=128 3x3) | 0.229 | 0.173 | **1.324x** |
| moge lvl3 (OW=74 IC=256 3x3) | 0.088 | 0.060 | **1.467x** |
| twin lvl0 noreuse (OW=592 IC=576 1x1) | 6.745 | 4.177 | 1.615x |
| twin lvl1 noreuse (OW=296 IC=576 1x1) | 1.697 | 1.020 | 1.664x |
| widewin 8x8 IC9 (OW=592) | 0.972 | 1.077 | **0.903x (SLOWER)** |
| widewin 24x24 IC1 (OW=592) | 0.880 | 0.968 | **0.909x (SLOWER)** |
| control 8x1024 (OW=8 IC=1024 3x3) | 0.032 | 0.032 | 1.000x |

The two `widewin` rows are the honest negative: those shapes were ALREADY at the
measured device ceiling (HEADROOM 1.01x / 1.10x against the 926 GB/s
`ggml_add` ceiling), so the extra index arithmetic and the 4x-oversized y grid
cost 9-10%. moge2/moge3 execute only the `3x3` shapes, so the shipped patch is a
net win for them; a hypothetical model whose convolutions are all wide-window
would be a small net loss, which is why the tile is gated on `s0 == 1` and
switchable rather than unconditional.

## 4. Bit-exactness

Three independent checks, all against the ORIGINAL shader's output (not against
another run of the patched shader):

1. `cmp` of the 9 dumped dst tensors (up to 807 MB each) — 9/9 byte-identical.
2. A CPU reference replay over all 201,867,264 dst elements — match frac
   1.0000, and 2000 randomly sampled slots with 0 mismatches.
3. The gate matrix: all four Vulkan cells (moge2/moge3 x f16/q8_0) print
   **digit-for-digit identical** metrics before and after the patch
   (`benchmarks/results/gate_matrix_moge_vk0008_2026-12-10.log` vs
   `benchmarks/results/moge{2,3}/gate_matrix_moge{2,3}_2026-12-10.txt`),
   12/12 PASS.

## 5. Root cause (why this was the right lever)

`benchmarks/results/moge3/im2col_vk_bench_2026-12-10.txt` is the PRE-patch
diagnostic run. It established that the op was **read-locality bound, not
dispatch bound**:

* `widewin 24x24 IC1` — same dst (807 MB), same `CHW` (576), only the read
  pattern differs — runs 0.880 ms / 917.9 GB/s, i.e. AT the measured device
  ceiling (926.6 GB/s from a readback-verified `ggml_add` 2:1 stream; NOT the
  1008 GB/s spec sheet). The moge lvl0 `3x3 IC64` shape runs 1.614 ms /
  500.2 GB/s. Same bytes written, same dispatch shape, **1.80x** apart.
* The "zero reuse, therefore bandwidth bound" reading was FALSIFIED twice: the
  no-reuse twin is 4.18x SLOWER than the real kernel writing the same bytes, and
  zero reuse would need 1019.1 GB/s, above the measured ceiling.

## 6. Two traps this patch had to survive

* `layout(local_size_x_id = 0)` and `layout(constant_id = 0) const uint
  BLOCK_SIZE = 32` share the SAME specialization id, so the effective
  `local_size_x` is `BLOCK_SIZE` (32), not the 512 the pipeline is created
  with. The 512-element reach comes from `BLOCK_SIZE` threads x
  `NUM_ITER = 512/BLOCK_SIZE` unrolled steps; an earlier draft deleted
  `NUM_ITER` and wrote only 32 of every 512 `chw_idx` (exactly 64 of 576 dst
  slots correct, and a physically impossible 4663 GB/s on the timing side).
* The first A/B was EMPTY: gating on `s0 == 1` inside the shader while the env
  var only shrank the grid made the "control" arm run shader-TILE=4 on a
  4x-oversized grid, exactly as fast as the tiled arm. Hence the push constant.
