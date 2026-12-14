# ggml patch stack

Every change to the vendored ggml (`third_party/ggml`, pinned @ `a05c992`,
v0.27.0 since 2026-12-12) travels as a git patch in this directory.
`scripts/apply_ggml_patches.sh` applies
`*.patch` (top level only, sorted order, idempotent) at CMake configure time;
`scripts/verify_ggml_patch_stack.sh` is the authoritative iron-rule check (replay
from HEAD must be byte-identical to the live worktree, reverse must return to
pristine HEAD, zero patches skipped).

## Active stack (2026-12-14): seventeen patches on v0.27.0

The stack was ported from v0.24.0 (`456172e`) to v0.27.0 (`a05c992`) on
2026-12-12. The pre-port 13-patch stack is kept verbatim in
[`archive-2026-12-12_0.24.0-stack/`](archive-2026-12-12_0.24.0-stack/) — NOT
applied (the scripts glob `*.patch` at the top level only). Seven patches are
BYTE-IDENTICAL to the 0.24.0 stack (0005, 0007, 0009, 0010, 0011, 0012, 0013 —
they applied 100% cleanly on the new base). Six were REGENERATED (0001, 0002,
0003, 0004, 0006, 0008): each now carries exactly the hunks the mechanical
replay applied, re-diffed against the 0.27.0 tree. The 37 hunks (of 183) that
the replay rejected were re-ported by hand and live in the two NEW patches
0014 (CUDA) and 0015 (Vulkan) — see "The 0.27.0 port" below.

| file | scope | what it carries |
|---|---|---|
| `0001-ggml-generic-kernels.patch` | **generic** — kernels/op changes every model may execute | conv_transpose k==s fast path, TF32 env knob, `ggml_get_rows_typed` (+ narrow-row grid-stride), CUDA norm / group-norm F16, CUDA GN multi-block + im2col F16 src, cuBLAS direct-F16 dst; Vulkan norm / group-norm F16, get_rows vec narrow-row, im2col F16 src |
| `0002-ggml-pi4-refiner-and-submconv.patch` | **pi4 only** | CUDA submconv custom op (+ tensor-core variant) and refiner index build; Vulkan refiner (conv0 device idx, bins, pool chain, fill, fused sync), coopmat2 fused row-gather GEMM, narrow-row subgroup NORM |
| `0003-ggml-pi4-refiner-pool-and-tc-bias.patch` | **pi4 only** (CUDA) | fused refiner pool kernel (`ggml_cuda_refiner_pool_fun`: 8 gathers + 7 adds -> one kernel, F32 accumulation in the graph's own order, bit-exact) and optional in-kernel bias for the non-split-K submconv tensor-core kernel (`ggml_cuda_submconv_tc_bias_foldable`, src[3]) |
| `0004-ggml-generic-pad-replicate.patch` | **generic** (CUDA only; Vulkan half is 0009) | `ggml_pad_ext_replicate` — a third `GGML_OP_PAD` mode (`op_params[8] == 2`, edge clamp) so a REPLICATE ring costs one kernel instead of four full-tensor `ggml_concat` + four edge conts. MoGe-2's ConvStack is the consumer (2026-12-08: 144 of its 146 concat nodes, 4.83 ms = 10.0% of CUDA kernel time -> one 1.34 ms `pad_f32`). CPU is a zero/circular template pair so it keeps the concat chain in the builder — its behaviour is unchanged byte-for-byte |
| `0005-ggml-generic-f16-gemm-fp32-accum.patch` | **generic** (CUDA only), **OPT-IN** | `CUBLAS_COMPUTE_32F` instead of `CUBLAS_COMPUTE_16F` for F16 x F16 GEMMs, gated on `MAPGGML_F16_GEMM_ACC32` (default = upstream FP16 accumulation). Upstream only reaches FP32 compute (and F32 *operands*, losing the F16 bandwidth win) through `prefer_f32_output`, which never fires on SM 8.9. The uniform `get_compute_type()` accessor is added to the F32/BF16 traits too — a dependent `traits::compute_type()` cannot be parsed while one specialisation exposes it as a variable. MoGe-2 opts in (`MoGe2Impl::configure_backend_env`); pi4 does NOT, because its F16 island writes its dst F16 through 0001's direct_out path and gets **3.3x worse** on the metric scale under FP32 accumulate (0.00468 -> 0.01538) |
| `0006-ggml-generic-im2col-adjacent-iow.patch` | **generic** (CUDA only), **BIT-EXACT** | one block owns 4 adjacent `iow` instead of 1, so with `s0==1` the 9x window taps land on consecutive elements of the same src cache line and the reuse reaches L1. Upstream gives a block ONE `(iow, ioh)` and gathers 576 elements spread over 64 channel planes 1.41 MB apart, so every tap misses to L2: measured 273 GB/s on a ~1000 GB/s part, i.e. the 34.7% im2col share was never bandwidth bound. Microbench 2.4-2.9x on the moge2 shapes; f16 43.3 -> 35.3 ms, q8_0 40.8 -> 32.9 ms end to end; all four moge2 outputs hash identically with and without `MAPGGML_NO_IM2COL_TP4`. The four `(src, dst)` type pairs are declared in `im2col.cuh` so the template dispatch inside `im2col_cuda()` stays clear of 0001's hunks |
| `0007-ggml-generic-convt-gemm.patch` | **generic** (CUDA only), **NOT bit-exact** | the `k==s==2` conv_transpose as four cuBLAS GEMMs plus a phase scatter. `oh = 2*ih+kh, ow = 2*iw+kw`, phase `p = kh*2+kw` turns `O_p[co, pix] = sum_ci Wp[p][co, ci] * X[ci, pix]` into a plain GEMM; `X` is already `[Cin, NP]` row-major in ggml order and only `W` needs a one-off repack (its ne layout interleaves the phase into the fastest axis). 6.9x / 6.8x / 5.8x on the three moge2 shapes (3.4 TFLOPS -> 31.5). The rewrite lives inside the op with pool buffers, precisely because a 6-D interleave cannot be expressed with ggml's 4-D views. The GEMM rounds `X` to F16, so moge2 f16 CUDA fx moves 0.00027 -> 0.00079 against a 0.001 floor (headroom 74% -> 21%, still 6/6 and 63/63 PASS); `MAPGGML_NO_CONVT_GEMM` is the control arm |
| `0008-ggml-generic-vk-im2col-adjacent-ow.patch` | **generic** (Vulkan only), **BIT-EXACT** | the Vulkan mirror of 0006: one workgroup owns `tile = 4` adjacent `ow` instead of 1, so with `s0 == 1` the 9x window taps of one `(ic, ky, kx)` sit on the same src cache line and only the first of the four reads goes to memory. Root cause was established by a twin microbench (`tests/im2col_vk_bench.cpp`): a `24x24 IC1` window with the SAME dst (807 MB) and SAME `CHW` (576) runs at 0.880 ms / 917.7 GB/s — i.e. it already hits the **measured** device ceiling of 925.9 GB/s (`ggml_add` 2:1 stream, readback-verified; NOT the 1008 GB/s spec sheet) — while the moge lvl0 `3x3 IC64` shape runs 1.584 ms / 509.6 GB/s. The op was **read-locality bound, not dispatch bound**, with 1.80x of headroom in the read pattern alone. Same-build same-process A/B (min-of-20): lvl0 1.613 -> 1.161 ms (1.39x), lvl1 0.431 -> 0.314 (1.37x), lvl2 0.230 -> 0.173 (1.33x), lvl3 0.089 -> 0.060 (1.48x), `K=1` calibration 0.511 -> 0.314 (1.63x). End to end on Vulkan (min-of-30): moge2 f16 53.96 -> 49.92 ms (1.081x), q8_0 51.86 -> 47.82 (1.084x); moge3 f16 63.80 -> 58.60 (1.089x), q8_0 61.78 -> 56.53 (1.093x). moge3 profile: IM2COL 17252.6 -> 12183.5 us (1.416x), total 65172.3 -> 60731.4 us (1.073x). `tile` is a PUSH CONSTANT (`vk_op_im2col_push_constants::tile`), not derived from `s0` inside the shader: the A/B control arm `MAPGGML_VK_NO_IM2COL_TP4` must disable the tiling on BOTH the grid and the shader, otherwise the "control" measures shader-TILE=4 on a 4x-oversized grid and is as fast as the tiled arm. Bit-exactness was proved against the ORIGINAL shader's dumps (9/9 shapes byte-identical, plus a full 201,867,264-element CPU replay at match frac 1.0000). `tile` was swept 2/4/8 on the moge3 profile (IM2COL 12574.5 / 12183.5 / 12970.2 us) — 4 matches CUDA 0006 |
| `0009-ggml-generic-vk-pad-replicate.patch` | **generic** (Vulkan only), **BIT-EXACT** | the Vulkan half of 0004: `pad.comp` dispatches on `p.circular` as a MODE (`0` zero / `1` circular / `2` replicate) instead of a bool, so `ggml_pad_ext_replicate` finally runs on Vulkan. Before this, mode 2 would have silently taken the CIRCULAR branch — the Vulkan builder could not enable the single-kernel path at all. `tests/vk_ops_bench.cpp` section B, 10 ARCHIVED ROUNDS, measures the concat chain it replaces at 8.24-8.41 ms against 2.28-2.70 ms for ONE `ggml_pad_ext` of the same dst shape (3.11x-3.63x, median 3.52x, weighted over the real 4/14/14/14 moge pad shapes — the pad arm is BIMODAL because the 296x296x64 shape's 45 MB working set fits the 4090's 72 MB L2, so it runs anywhere in 0.034-0.060 ms / 754-1318 GB/s; never quote a single draw of it, and note that the 3.74x an earlier note carried is in no archived log while the 3.11x low end is reproducible in two of the ten rounds), and the pad values are proved identical by readback (0 of 1,478,656 elements differ on 74x74x256). End to end (same binary, 3 alternating rounds, min-of-30) the pad alone is worth 51.17 -> 46.66 ms on moge3 f16 Vulkan (1.097x) and 44.62 -> 41.15 ms on moge2 (1.084x); `MAPGGML_NO_PADREP` is the control arm |
| `0010-ggml-generic-cpu-im2col-row-split.patch` | **generic** (CPU only), **BIT-EXACT** | `ggml_compute_forward_im2col_f32` / `_f16` parallelise over the OUTPUT ROWS instead of over IC. Upstream is `for (ioh) for (iow) for (iic = ith; iic < IC; iic += nth)`: the in/ioh/iow nests stay serial, so every thread walks the whole `N*OH*OW` space and pays the outer loop overhead `nth` times, and each thread's writes land at `dst_data + iic*(KH*KW)` — `nth` runs only `KH*KW*4` bytes apart, i.e. false sharing. **`MAPGGML_NO_CPU_IM2COL_ROWSPLIT` is the control arm** (set = upstream IC split, unset = shipped), read per CALL rather than `static const` so the A/B can run inside ONE process — a `static` would force process-level arms; the read costs 30 ns per call with a 92-entry environment, 74 im2col nodes x 32 threads = 2368 calls per moge inference = 0.071 ms on a 2590 ms CPU run (0.003%). `tests/cpu_ops_bench.cpp` section C, 32 threads, the real moge3 ConvStack shapes, **same process, arms alternating, 3 process rounds**: **372.37 / 381.81 / 392.38 -> 286.02 / 280.09 / 282.15 ms weighted = 1.30 / 1.36 / 1.39x** over the real 4/14/14/14 counts; per shape lvl0 592 1.55-1.72x, lvl1 296 1.18-1.35x, lvl2 148 1.04-1.19x and **lvl3 74 0.76-0.79x SLOWER** — with OH=74 and nth=32 each thread gets 2-3 rows, so the split granularity costs more than the contiguous-slice benefit. The weighted win is real and so is the per-shape regression; both are in the record. Bit-exact **MEASURED**: the bench compares the two arms' dst bytes and they are IDENTICAL on all four shapes in all three rounds, and at MODEL level the 12/12 gate log is byte-identical before and after. End to end, same binary and alternating: moge3 CPU f16 **1.050x** (2698.54 / 2714.97 / 2725.68 -> 2576.83 / 2573.12 / 2568.85 ms), moge2 **1.041x** (2399.78 / 2405.36 / 2411.37 -> 2305.01 / 2306.23 / 2304.70 ms). `src/ggml-cpu/ops.cpp` is touched by 0010 (im2col, hunks at 6530 / 6606) **and by 0011** (pad, hunk at 8357) — the hunks do not overlap and neither sits in the other's 3-line context window, so the per-patch reverse check is still meaningful; it is no longer the case that ops.cpp belongs to a single patch |
| `0011-ggml-generic-cpu-pad-replicate.patch` | **generic** (CPU only), **BIT-EXACT** | the CPU half of 0004/0009: `ggml_compute_forward_pad_f32_replicate` implements `op_params[8] == 2`, which upstream CPU did not have — `ggml_compute_forward_pad` read the parameter through a `(bool)` cast, so mode 2 would have silently run the CIRCULAR path. Two bit-exact implementations behind ONE per-call env read (`MAPGGML_NO_CPU_PAD_REPLICATE`, unset = row-copy with a `memcpy` interior, set = the generic clamped-index loop shaped like the zero/circular ones). Before it, `pad_replicate_moge()` kept the CPU on the 4-cont + 4-concat ring (46 sites; the CPU dot census had 186 concat + 189 view + 340 cont nodes against Vulkan's 2 + 5 + 87, and `ggml_compute_forward_concat` alone was 3.88% = 102 ms of a 2631 ms iteration). `tests/cpu_ops_bench.cpp` section E2 measures the chain at 115-122 ms against 42-44 ms for ONE pad kernel of the same dst traffic, weighted over the real 4/14/14/14 pad sites. Wired in at `src/vggt_graph.cpp` `pad_replicate_moge()`, whose `has_padrep` now includes `CPU` |
| `0012-ggml-generic-cpu-perf-logger.patch` | **generic** (CPU only), **BIT-EXACT**, instrumentation | a per-node wall-clock recorder in `ggml_graph_compute_thread`. The CPU threadpool already barriers after every node, so on thread 0 the interval `[before ggml_compute_forward, after that barrier]` IS the node's cost: no extra synchronization, no math touched. Output is one `CPU_PERF <node_n> <n_fused> <op> <type> <n_dims> ne0..ne3 <us>` line per node plus `CPU_PERF_TOTAL <n> nodes`; `node_n` is the index into `cgraph->nodes`, which is exactly the integer `ggml_graph_dump_dot` prints in the dot label, so the profile joins the dot graph PER NODE. Switch is `MAPGGML_CPU_PERF_LOGGER`, read on EVERY `ggml_graph_compute` call (never a static), so an A/B can flip it inside one process. Coverage: 4 steady blocks sum to 2659.54 / 2673.61 / 2660.85 / 2709.40 ms against a CLI `--timing` inference p50 of 2662.82 ms; 1052 nodes; 6/6 output md5s IDENTICAL on vs off. It exists because a symbol-level profiler hid a whole op family (pitfall #67): `perf` put `CONV_TRANSPOSE_2D` at 10.8 ms, the logger at 170.50 ms |
| `0013-ggml-generic-cpu-convt-gemm.patch` | **generic** (CPU only), **NOT bit-exact** | the CPU half of 0007. With `k == s == 2` every output pixel belongs to exactly ONE phase `p = kh*2 + kw` (`oh = 2*ih + kh`, `ow = 2*iw + kw`), so the op is `O_p[co, pix] = sum_ci W_p[co, ci] * X[ci, pix]` — four GEMMs that all share `X`, stacked along M into ONE `llamafile_sgemm` call with `m = co*4 + p`. Upstream instead has thread 0 SERIALLY permute the kernel and the source and memset the whole dst, then every thread walks `(Cout, batch, ih, iw, kh, kw)` doing a length-Cin `vec_dot` plus a strided scatter-add: **109-206 GFLOP/s** on the three real moge3 shapes at 32 threads, against the ~850 GFLOP/s the same backend's tinyBLAS reaches on the encoder linears, and 2.3x (isolated microbench) to 3.0x (in-graph, patch 0012 logger) slower than torch's mkldnn on the same 12 calls. The repack + transpose are parallel over `Cout` / `Cin`, the GEMM is the collective call, and a phase scatter writes every dst element exactly once — so the upstream `memset(dst)` is not needed. The work buffer grows by exactly dst size for the matching shape (`ggml-cpu.c`'s `GGML_OP_CONV_TRANSPOSE_2D` case), because the plan is built once while the control variable is read per call. **`MAPGGML_NO_CPU_CONVT_GEMM` is the control arm**, read per CALL; a `false` return from `llamafile_sgemm` (k % 8, m % 4, n < 2 …) falls through to the upstream path, which rebuilds both permutes itself. `tests/cpu_ops_bench.cpp` section G, same process, arms alternating, 3 rounds, min-of-7: **150.06 -> 44.58 ms weighted = 3.37x** (per shape 15.26 -> 3.97 / 13.88 -> 4.64 / 8.37 -> 2.53 ms), against torch's 56.47 ms for the same 12 calls. End to end, same binary, 3 alternating rounds: moge2 CPU f16 **1.0506x** (2428.84 -> 2311.83 ms), moge3 **1.0649x** (2709.06 -> 2544.06 ms). NOT bit-exact by construction (tinyBLAS accumulates in vector registers over k in KN=8 chunks and hsums, `ggml_vec_dot_f32` does not): the microbench measures `max_abs` 2.3e-5 / 2.6e-6 / 6.7e-6, `max_abs/max|off|` ~5e-7, median rel ~2e-7, and the 12-cell gate is 12/12 with every `med_rel` UNCHANGED and only last-digit CPU movement (pitfalls #70-#72) |

| `0014-ggml-0270-cuda-repoint.patch` | **0.27.0 port** (CUDA) | the hand re-port of the CUDA hunks the 0.24→0.27 replay rejected (12 of 48/77/16/8/3 hunks in 0001/0002/0003/0004/0006): `norm.cu`'s F16 norm / group-norm re-implemented on upstream's NEW `norm_f32(nchannels, nsamples, stride_row, stride_channel, stride_sample)` signature (the old templated signature no longer exists), `im2col.cu`'s kernel re-diffed against the new `int64_t N` parameter (0001 + 0006), `pad.cu`'s replicate mode on the rewritten pad kernel, and `ggml-cuda.cu`'s `GGML_OP_CUSTOM` `supports_op` case — 0.27.0's switch has **no** `GGML_OP_CUSTOM` case at all, so without it the scheduler refuses every tagged submconv / refiner-pool node. It also carries the one BEHAVIOURAL fix the port needed: 0.27.0 computes `ldc = nb1 / sizeof(float)`, which is only right for an F32 dst, while 0001's direct-output path (old lever 0022) writes dst in the COMPUTE type — so the port divides by `sizeof(cuda_t)` when `dst->type == compute_type`. Without it every F16-dst GEMM dies inside cuBLAS with `GEMM_EX parameter number 16 had an illegal value` (pi4 CUDA aborted on both quants while CPU/Vulkan passed) |
| `0015-ggml-0270-vulkan-repoint.patch` | **0.27.0 port** (Vulkan) | the hand re-port of the Vulkan hunks: upstream shrank `ggml-vulkan.cpp` from 20964 to 16684 lines and extracted `ggml-vulkan-{buffers,debug}.cpp` + `ggml-vulkan-{common,types,push-constants}.h`, so every pipeline DECLARATION and push-constant struct our patches added (`pipeline_refiner_*`, `pipeline_norm_f16`, `pipeline_get_rows_vec_*`, the refiner push constants, …) had to move into `ggml-vulkan-types.h` / `ggml-vulkan-push-constants.h`; this patch re-adds them there, plus the refiner dispatch/sync sites in the rewritten `ggml-vulkan.cpp` and the 0008 tile loop in the new `im2col.comp` |

| `0016-ggml-cuda-gpu-node-timestamps.patch` | **CUDA hardware**, instrumentation | the CUDA half of the per-node device timestamps (was the `src/ggml-cuda/ggml-cuda.cu` part of the old `0016-ggml-generic-gpu-node-timestamps.patch`): `%globaltimer` written by a one-thread marker kernel at every node boundary, because events cannot be timed inside a stream-captured graph. It shares the record format AND the env (`MAPGGML_GPU_TS`, `MAPGGML_GPU_TS_OUT`, `MAPGGML_GPU_TS_DUMP_AT`, `MAPGGML_GPU_TS_STRIDE`) with the Vulkan half in 0017, so both backends are still measured by the same method. Default (unset) = upstream behaviour, zero cost |
| `0017-ggml-vulkan-timestamps-probes-and-levers.patch` | **Vulkan hardware** | the Vulkan half of the timestamps PLUS every Vulkan probe/lever added 2026-12-12..14 — the union of the old 0016 (Vulkan half) and 0017..0026, see "Hardware merge" below for the map and the archived rows for each one's own rationale. Env surface, all still present and unchanged: `MAPGGML_GPU_TS*` (timestamps), `MAPGGML_VK_MM_TILE` / `_BTYPE` / `_SPLITK` / `_DEBUG` (matmul probe), `MAPGGML_NO_MM_OCCUPANCY` (occupancy tile control), `MAPGGML_VK_FA_DEBUG` / `_TS_SPLIT` (FA probe), `MAPGGML_VK_FA_F16_KV` (OPT-IN, measured NEGATIVE), `MAPGGML_NO_MM_B_F16` (B-F16 control), `MAPGGML_VK_FA_NSG` / `_SMEM` (coopmat1 tile probe), `MAPGGML_VK_CONV_DEBUG` (conv probe), `MAPGGML_VK_MMV_DEBUG` (GEMV probe), `MAPGGML_VK_MMV_ROWS` (rows-per-workgroup knob) and `MAPGGML_NO_MMV_ROWS` (the shipped launch-bound default's control arm) |

All seventeen are applied for every build (all 9 models). The split is organisational:
the pi3 / vggt / dust3r / mapanything / moge2 builders execute nothing from
0002/0003, so a reader can see at a glance which ggml changes a non-pi4 model
depends on. Upstream rebase therefore has one generic conflict surface and one
pi4 one.

Adding a change: append a NEW numbered patch on top (`0018-<cuda|vulkan|cpu|generic|pi4>-*.patch`)
following pitfall #17 (`git add -N <new files> && git diff -- <only-this-patch's-files>`,
then `bash scripts/verify_ggml_patch_stack.sh`). Do not hand-edit 0001/0002/
0003/0004/0005/0006/0007/0008/0009/0010/0011/0012/0013/0014/0015/0016/0017.

A NEW patch should carry its own env-var control arm from the start (pitfall
#62): 0010 shipped without one and its before/after pair had to be retracted
because it had been measured across two different binaries.
0003 is the worked example of that rule (`RESULT: PASS` on 2026-11-27); 0004
(`RESULT: PASS` on 2026-12-08), 0005 (`RESULT: PASS` on 2026-12-08), 0008
(`RESULT: PASS` on 2026-12-10, 8/8 applied, zero skipped) and 0009
(`RESULT: PASS` on 2026-12-10, 9/9 applied, zero skipped) replay clean on top of it.
The 15-patch 0.27.0 stack re-verified `RESULT: PASS` (15/15 applied, zero
skipped, byte-identical to the live worktree, reverse back to pristine HEAD) on
2026-12-12 (`benchmarks/results/ggml_upgrade_0270/verify_ggml_patch_stack_0270_shipped.txt`);
the pre-port 13-patch 0.24.0 stack verified the same way the same day
(`benchmarks/results/moge3/vk0013_ab/verify_ggml_patch_stack_2026-12-12.txt`).

## The 0.27.0 port (2026-12-12) — how the stack was rebuilt

`0.24.0 → 0.27.0` is 476 files changed (+66,263 / −29,736). A sequential
`git apply --reject` replay of the 13-patch stack on `a05c992` rejected **37 of
183 hunks (20.2%)** in 6 patches; the other 7 applied 100% cleanly. The
regenerated stack is mechanical, not a hand merge:

1. a scratch worktree at `a05c992` replayed the 13 ORIGINAL patches in order
   with `git apply --reject`, snapshotting the index after each one
   (`git write-tree`, no commits needed);
2. each regenerated patch is `git diff <tree_{i-1}> <tree_i>` — i.e. exactly
   the hunks that applied, re-contextualised against 0.27.0. 0005/0007/0009/
   0010/0011/0012/0013 are kept BYTE-IDENTICAL to the 0.24.0 files because
   they applied cleanly;
3. the delta between that auto-replayed state and the hand-fixed candidate tree
   became 0014 (CUDA) + 0015 (Vulkan) — 8 files, +350/−31;
4. verified three ways: fresh worktree + `--3way` replay = **15/15 applied,
   zero skipped**, byte-identical to the validated candidate; re-running the
   applier on the applied tree skips all 15 (0001/0002 as "superseded", since
   0014/0015 edit their lines — the documented behaviour for this stack); and
   `scripts/verify_ggml_patch_stack.sh` (plain-apply replay from HEAD, no
   `--3way` fallback allowed) → `RESULT: PASS`.

Two traps this port exposed, both recorded as pitfalls in AGENTS.md:

* **`ldc` vs the direct-F16-dst path** (see 0014 above): a silently wrong
  stride is rejected by cuBLAS only when it drops below `m`; a shape where
  `ne0/2 >= ne01` would instead have produced a silently wrong GEMM.
* **a candidate build tree must be configured with `-DMAP_GGML_CUDA=ON` /
  `-DMAP_GGML_VULKAN=ON`, not just `-DGGML_CUDA=ON`**: `GGML_*` only builds
  the backend library, while `MAP_GGML_*` is what defines `MAP_USE_CUDA` /
  `MAP_USE_VULKAN` in `src/backend.cpp`. Without it `init_backend("auto")`
  falls through to CPU, the CLI prints `backend: CPU`, and a whole
  "CUDA + Vulkan" gate matrix passes while running every cell on the CPU —
  the 12/12 of the first candidate attempt was exactly that. Always check the
  `backend:` line of a GPU gate log before quoting it.

0009 carries one trap worth remembering before touching `pad.comp` again: the
push-constant field is still named `circular` and the host still fills it from
`dst->op_params[8]`, which is a MODE, not a flag. A `!= 0u` test silently turns
mode 2 into circular padding, and the result still looks plausible (a replicate
ring and a circular ring differ only in the outermost row/column). The only
reliable guard is a readback comparison against the concat chain, which is what
`tests/vk_ops_bench.cpp` and the 0009 A/B record do.

0008 carries one shader-level trap worth remembering before touching
`im2col.comp` again: `layout(local_size_x_id = 0)` and
`layout(constant_id = 0) const uint BLOCK_SIZE = 32` share the SAME
specialization id, so the effective `local_size_x` is `BLOCK_SIZE` (32 on this
device), **not** the 512 the pipeline is created with. The 512-element reach per
workgroup comes from `BLOCK_SIZE` threads x `NUM_ITER = 512/BLOCK_SIZE` unrolled
steps. An earlier draft of 0008 deleted `NUM_ITER` and silently wrote only 32 of
every 512 `chw_idx` — measured as exactly 64 of 576 correct dst slots (chw
0..31 and 512..543), with the timing side reporting a physically impossible
4663 GB/s. `NUM_ITER` and the `delta_ic`/`delta_rem`/`delta_ky`/`delta_kx` wrap
chain are load-bearing; the `TILE` loop goes INSIDE them, not instead of them.

Build note: `src/ggml-cuda/CMakeLists.txt` collects sources with a
configure-time `file(GLOB *.cu)`, so a patch that ADDS a `.cu` file (0003 adds
`refiner_pool.cu`) is invisible to an existing build tree. Re-run the configure
step once after pulling it (`cmake -S <repo> -B <build>` for the CUDA / dump
builds); a fresh worktree configures anyway. CPU / Vulkan builds do not compile
`ggml-cuda` and need nothing.
When the stack has grown again, re-consolidate with the line-level splitter
described below instead of merging by hand (it is a template, not turnkey:
its `GEN` set and its input directory are hard-wired to the archived 21-patch
stack and must be re-pointed at the then-active per-patch files).

## Old per-lever ids -> new patch (mapping)

Until 2026-11-27 the stack was 21 per-lever patches (0001-0006, 0008-0022).
They are kept verbatim in
[`archive-2026-11-27_per-lever/`](archive-2026-11-27_per-lever/) — NOT applied
(the scripts glob `*.patch` at the top level only). This directory is the ONLY
per-lever record: the submodule history stops at the pristine upstream pin (the
patches are applied to the worktree, never committed), so the lever-level diff
exists nowhere else. Code comments (~27 sites in `src/` + `scripts/`), benchmark
reports and AGENTS.md quote these ids as *lever ids*; every such reference
resolves to the archived file of the same number. Do not delete.

| old id | now in | lever | consumers |
|---|---|---|---|
| 0001 | 0001 generic | CUDA conv_transpose k==s fast path | all (CUDA) |
| 0002 | 0001 generic | TF32 disable env knob | all (CUDA) |
| 0003 | 0002 pi4 | CUDA fused submconv custom op (`ggml_cuda_submconv_fun`) | pi4 |
| 0004 | 0001 generic | `ggml_get_rows_typed` API + narrow-row grid-stride | all (CUDA), pi4 heavy user |
| 0005 | 0001 generic | CUDA norm / group-norm F16 in/out | all (CUDA) |
| 0006 | 0001 generic | Vulkan norm F16 | all (Vulkan) |
| 0008 | 0001 generic | Vulkan group-norm F16 | all (Vulkan) |
| 0009 | 0002 pi4 | CUDA refiner GPU index build | pi4 |
| 0010 | 0002 pi4 | CUDA submconv tensor-core fused (`ggml_cuda_submconv_tc_fun`) | pi4 |
| 0011 | 0001 generic | CUDA GN multi-block + im2col F16 src | all (CUDA) |
| 0012 | 0001 generic | Vulkan get_rows vec narrow-row | all (Vulkan) |
| 0013 | 0001 generic | Vulkan im2col F16 src | all (Vulkan) |
| 0014 | 0002 pi4 | Vulkan refiner conv0 device idx | pi4 |
| 0015 | 0002 pi4 | Vulkan subgroup-per-row NORM for contiguous rows with ne00 <= 64 (generic op, added for the pi4 refiner LN; bit-exact by contract) | pi4 on Vulkan (reachable by any model) |
| 0016 | 0002 pi4 | Vulkan refiner bins on device | pi4 |
| 0017 | 0002 pi4 | Vulkan refiner pool on device | pi4 |
| 0018 | 0002 pi4 | Vulkan refiner pool chain | pi4 |
| 0019 | 0002 pi4 | Vulkan refiner fill on device | pi4 |
| 0020 | 0002 pi4 | Vulkan coopmat2 fused row-gather GEMM (submconv tc) | pi4 |
| 0021 | 0002 pi4 | Vulkan refiner fused sync point | pi4 |
| 0022 | 0001 generic | CUDA mul_mat direct F16 dst (cuBLAS) | all (CUDA) |
| 0007 | — | negative result (Vulkan fused submconv), never active; kept in `benchmarks/results/pi4/p0007_negative/` | — |

(0007 was retired before this consolidation and is not part of the archive.)

## How the two patches were derived (and how to redo it)

The split is mechanical, not a hand merge — `0001 + 0002` applied to pristine
HEAD is **byte-identical** to the worktree that the 21-patch stack produced
(0003 came later, see above):

1. `archive-2026-11-27_per-lever/split_stack.py` replays the 21 patches one by
   one in a scratch clone, labels every line of every touched file with the
   patch that introduced its *current* content (a later edit relabels the
   line), then classifies each MINIMAL (`-U0`) hunk of `diff(HEAD, final)` as
   generic or pi4 by the labels of its `+` lines (and of its `-` lines, via
   the modifier of the HEAD line).
2. Four `-U0` insertion blocks held generic and pi4 lines side by side
   (`ggml-vulkan.cpp` 1036/5801, `vulkan-shaders-gen.cpp` 841/847); they were
   split by hand at line granularity (the `OVERRIDE` table in the script).
3. `archive-2026-11-27_per-lever/build_two_patch_stack.py` applies the
   generic-only zero-context patch to a pristine clone (tree A), then takes
   `0001 = diff(HEAD, A)` and `0002 = diff(A, final)` — two ordinary
   `git diff`s, so no hand-written hunk headers.
4. Verified on a third clone: `pristine -> 0001 -> 0002` byte-identical to
   the live worktree; `-R 0002` gives tree A, `-R 0001` gives pristine.
   `bash scripts/verify_ggml_patch_stack.sh` repeats exactly that on the real
   worktree and printed `RESULT: PASS` on 2026-11-27 (re-printed after 0003
   was appended).

One attribution caveat: `git diff` aligns a line that was moved with an old
line, so one inserted line (`#include "convert.cuh"` in `norm.cu`, from 0005)
fell through with an EMPTY label set (the code treats that as generic;
confirmed by eye — it is the `norm.cu` F16 include from 0005).

## Hardware merge (2026-12-14): one patch per backend

`0016..0026` (the eleven patches added 2026-12-12..14) were merged into ONE
patch per hardware, because they only ever touched three files and the split
is exactly the hardware boundary:

| old patch | merged into |
|---|---|
| `0016-ggml-generic-gpu-node-timestamps.patch` — CUDA half (`src/ggml-cuda/ggml-cuda.cu`) | `0016-ggml-cuda-gpu-node-timestamps.patch` |
| `0016-ggml-generic-gpu-node-timestamps.patch` — Vulkan half (`src/ggml-vulkan/ggml-vulkan.cpp`) | `0017-ggml-vulkan-timestamps-probes-and-levers.patch` |
| `0017-ggml-generic-vk-matmul-probe.patch` | `0017-ggml-vulkan-timestamps-probes-and-levers.patch` |
| `0018-ggml-generic-vk-matmul-occupancy-tile.patch` | `0017-ggml-vulkan-timestamps-probes-and-levers.patch` |
| `0019-ggml-generic-vk-fa-probe.patch` | `0017-ggml-vulkan-timestamps-probes-and-levers.patch` |
| `0020-ggml-generic-vk-fa-f16-kv-scratch.patch` | `0017-ggml-vulkan-timestamps-probes-and-levers.patch` |
| `0021-ggml-generic-vk-matmul-b-f16-reread.patch` | `0017-ggml-vulkan-timestamps-probes-and-levers.patch` |
| `0022-ggml-generic-vk-fa-coopmat1-tuning-probe.patch` | `0017-ggml-vulkan-timestamps-probes-and-levers.patch` |
| `0023-ggml-generic-vk-conv-probe.patch` | `0017-ggml-vulkan-timestamps-probes-and-levers.patch` |
| `0024-ggml-generic-vk-mmv-probe.patch` | `0017-ggml-vulkan-timestamps-probes-and-levers.patch` |
| `0025-ggml-generic-vk-mmv-rows-per-wg.patch` | `0017-ggml-vulkan-timestamps-probes-and-levers.patch` |
| `0026-ggml-generic-vk-mmv-rows-launch-bound.patch` | `0017-ggml-vulkan-timestamps-probes-and-levers.patch` |

There was no CPU or generic (`ggml.c`, `include/ggml.h`, `src/ggml-cpu/*`)
content in 0016..0026, so no hunk-level splitting was needed — the CUDA and
Vulkan halves touch disjoint files. The merged patches were regenerated with
`scripts/merge_patches_by_backend.sh` (temp index = HEAD + 0001..0015, diffed
against the live worktree, `GIT_INDEX_FILE` verified `<unset>` afterwards), and
the resulting stack re-verified **RESULT: PASS** — 17/17 applied, zero skipped,
replay byte-identical to the live worktree, reverse back to pristine HEAD. The
vendored sources were NOT hand-edited and the live worktree is byte-for-byte
what it was before the merge, so no build or gate had to be re-run.

Net line counts are smaller than the sum of the parts (Vulkan +992/-17 against
+995/-20 summed) because the later patches edit lines the earlier ones
introduced — 0025 extends 0024's probe block, 0026 lands next to 0025's helper.
That is precisely why a merged diff, and not a concatenation, is the correct
artefact.

**The vendored sources still carry `// mapggml patch 00NN` comments naming the
old numbers** — the same convention this file already uses for the archived
per-lever ids (code comments, reports and AGENTS.md keep citing them). Use the
table above to resolve them; do not renumber the comments, that would be a
hand-edit of the vendored tree.

### Archived originals of the hardware merge (NOT applied)

The eleven originals are archived verbatim in
[`archive-2026-12-14_pre-hardware-merge/`](archive-2026-12-14_pre-hardware-merge/)
— the scripts glob top-level `*.patch` only, so they are never applied. Their
rows are kept unchanged below, because each one carries its own measurements,
control arm and known costs.

| `0016-ggml-generic-gpu-node-timestamps.patch` | **generic**, instrumentation | device-side per-node timestamps on BOTH backends: CUDA writes `%globaltimer` from a one-thread marker kernel at every node boundary (events cannot be timed inside a stream-captured graph), Vulkan writes one timestamp query into the very command buffer that carries the node's work, with NO `ggml_vk_sync_buffers` barrier (the upstream perf logger's barrier costs ~25 us/node). Both emit the SAME record format, so the two backends are measured by the same method. Env: `MAPGGML_GPU_TS`, `MAPGGML_GPU_TS_OUT`, `MAPGGML_GPU_TS_DUMP_AT` (every call from this one on is instrumented, so device time and production min-of-N are comparable), `MAPGGML_GPU_TS_STRIDE` (sparse arm = the in-situ per-boundary cost) |
| `0017-ggml-generic-vk-matmul-probe.patch` | **generic** (Vulkan only), instrumentation | the PROBE knobs that measured lever 1 in situ: `MAPGGML_VK_MM_TILE` forces the matmul tile-config index, `MAPGGML_VK_MM_BTYPE` forces the B (activation) kernel type, `MAPGGML_VK_MM_SPLITK` forces the split-k count, `MAPGGML_VK_MM_DEBUG` prints the config ACTUALLY used once per distinct (A type, B type, m, n, k) — without that print every A/B arm is only ASSUMED to run what its env asked for (AGENTS.md #20/#28). The tile index helper is shared by the pipeline picker AND the alignment picker on purpose: the aligned pipeline variant is only valid when k is padded to the align value of the SAME config. Default (all unset) = upstream behaviour, zero cost |
| `0018-ggml-generic-vk-matmul-occupancy-tile.patch` | **generic** (Vulkan only), **BIT-EXACT** | the coopmat1 matmul tile selector becomes occupancy-aware: once m and n both exceed 64 it no longer unconditionally returns the L config (BM=BN=128), it first checks whether that grid can FILL the device (`tiles_l < shader_core_count`) and steps down to the M tile (BM=BN=64) when it cannot. Upstream's coopmat2 selector already compares tile counts against `shader_core_count`; the coopmat1 one only looks at m and n. Measured in situ on moge2 (patch-0016 device timestamps, same session, same binary): the 120 `MUL_MAT dst={1024,1370}` nodes run on an 8x11 = 88-workgroup grid on a 128-SM part and get **1.88x faster** on the M tile, while `dst={4096,1370}` (L grid 32x11 = 352, already full) is 6% SLOWER on the M tile — so the rule has to be occupancy, not "always prefer the small tile". `MAPGGML_NO_MM_OCCUPANCY` is the same-binary control arm (set, even empty, restores the upstream selector) |

| `0019-ggml-generic-vk-fa-probe.patch` | **generic** (Vulkan only), instrumentation, **BIT-EXACT** | the PROBE knobs that measured lever 2 (FLASH_ATTN_EXT) in situ: `MAPGGML_VK_FA_DEBUG` prints the config the FA dispatch ACTUALLY chose (path, Br/Bc, row_split, workgroup/subgroup size, d_split, shmem_staging, grid, split_k, k_eff/v_eff, mask_opt/sparse/dequant_kv, device caps) once per unique configuration, and `MAPGGML_VK_FA_TS_SPLIT` adds ONE extra patch-0016 boundary right after the FA dispatch so the node interval splits into `[dispatch]` + `[gap]` (the two halves sum to exactly the patch-0016 interval, so an A/B that enables it in both arms stays comparable). Without the print, an FA A/B arm is only ASSUMED to run what it asked for; without the split, "the kernel is slow" and "there is a bubble after it" are indistinguishable from the node total alone. Default (both unset) = upstream behaviour, zero cost |
| `0020-ggml-generic-vk-fa-f16-kv-scratch.patch` | **generic** (Vulkan only), **OPT-IN**, **BIT-EXACT**, **NEGATIVE RESULT** | an F32 K/V -> F16 scratch pre-pass for the flash-attn node, the structural mirror of what CUDA does (`fattn.cu`: `need_f16_K/V` -> `ggml_cuda_flash_attn_ext_get_f16_extra_data`). With F32 K/V the coopmat1 shader takes the `USE_DECODE_K/V` branch, so each of the `ceil(1370/16)=86` row blocks per head re-reads and re-decodes the whole K/V of its head (965 MB of K/V traffic per node = 5.7 TB/s at the measured 170 us, i.e. on the L2 roofline). The pre-pass converts once into `prealloc_x` and runs the kernel with `k_eff=f16`. **Measured NEGATIVE**: 170.01 -> 197.55 us/node (+16.2%) and +0.66 ms on the whole graph, fully explained by the FA shape (MUL_MAT/CONT/CONVT control shapes flat), because the conversion pass costs more than the F16 kernel saves — the same conclusion the builder-side `ggml_cast` experiment reached end-to-end. Hence **default OFF**: `MAPGGML_VK_FA_F16_KV=1` opts in, unset is byte-for-byte the upstream path (verified: the 5 moge2 outputs hash identically with and without the env, and identically to the pre-patch binary). The patch stays in the stack as the reproducible arm of that measurement |
| `0021-ggml-generic-vk-matmul-b-f16-reread.patch` | **generic** (Vulkan only), **BIT-EXACT** | pre-convert B to F16 when the matmul grid re-reads it many times. Upstream's `prefer_f16_b` only fires when src0 is QUANTIZED, so with an F16 src0 and an F32 src1 the B tensor stays F32 and EVERY workgroup converts it to F16 inside the shader (the coopmat operands have to be F16 anyway) — a conversion repeated `ceil(m/BM)` times. The rule converts once up front when B is re-read >= 64 times AND the saved traffic is >= 32 MiB, which is what it takes to amortize the extra dispatch. Measured in situ on moge2 (patch-0016 device timestamps, 5 interleaved rounds, min over rounds and calls, control shapes flat within 0.25%): `dst={5476,256}` 1029.1 -> 686.1 us (-33.3%), `dst={21904,128}` 866.3 -> 681.6 us (-21.3%), `dst={350464,32}` 2458.6 -> 2430.0 us (-1.2%), sum over all shapes **-471.3 us**. Known cost: `dst={87616,64}` gets **+60.4 us (+3.1%)** — it has the SAME m*n*k as `{21904,128}` but already runs at 38.9 TFLOP/s, i.e. compute-bound, so halving B traffic buys nothing and only the extra dispatch remains. No shape-derived predicate separates the two, so the trade-off is recorded rather than tuned away. `MAPGGML_NO_MM_B_F16` is the same-binary control arm (set, even empty, restores the upstream choice); the 5 moge2 outputs hash identically with and without it |

| `0022-ggml-generic-vk-fa-coopmat1-tuning-probe.patch` | **generic** (Vulkan only), instrumentation, **BIT-EXACT** | the PROBE knobs that make the coopmat1 flash-attn TILE space measurable in situ: `MAPGGML_VK_FA_NSG=2\|4\|8` overrides `num_subgroups` (which implies `Bc = 16*nsg` and `wg = nsg*sg`) and `MAPGGML_VK_FA_SMEM=0\|1` overrides `shmem_staging`. Needed because `get_fa_tuning_params_coopmat1` hard-codes Br=16/Bc=64/row_split=4 and `GGML_UNUSED`s `n_rows`/`n_kv` entirely, and patch 0020 already falsified "the FA kernel is K/V-traffic bound" — so the remaining candidates (mma issue vs load issue vs staging vs occupancy) cannot be separated without moving the tile. Both knobs feed shader spec constants AND the dispatch grid. **Findings**: (a) `nsg=8` (Bc=128) needs 51552 B of shared memory against the device's 49152 B limit, so `ggml_vk_flash_attn_coopmat_shmem_support` silently demotes it to `FA_SCALAR` (`path=scalar Br=8 Bc=32 row_split=1`) — the tile space is CAPPED at Bc=64; (b) `Br` is not movable at all because `flash_attn_cm1.comp` hard-codes `MatBr = 16` in both `coopMatMulAdd`s; (c) `nsg=2` (Bc=32, row_split=2, wg=64) is a legal coopmat1 config but costs **> 10 minutes of single-threaded driver shader compile** on first use (ggml-vulkan has NO pipeline-cache persistence, and a new spec-constant combination is a new pipeline), which disqualifies it as a shippable configuration on its own. Default (both unset) = upstream behaviour, zero cost |
| `0023-ggml-generic-vk-conv-probe.patch` | **generic** (Vulkan only), instrumentation, **BIT-EXACT** | `MAPGGML_VK_CONV_DEBUG=1` prints, once per unique configuration, the full `CONV_2D` / `CONV_TRANSPOSE_2D` parameterisation: src0/src1/dst types, k/s/p/d, Cin/Cout/N/W/H/OW/OH, NPQ, CRS, the tile `ggml_vk_conv_select_shape` picked, its `BS[K,CRS,NPQ]`, the `aligned` flag, the tile count, the dispatch `elements`, and the device coopmat caps. This is what attributed the `dst={74,74,256}` gap: **Vulkan runs `src0=f32`** (`k=2x2 s=2x2 p=0x0 Cin=1024 Cout=256 W=H=37 OW=OH=74 NPQ=5476 CRS=4096 shape=1 BS[K=64 CRS=32 NPQ=32] n_tiles=688`, coopmat1) while CUDA runs the same node with `src0=f16`, which is the only reason patch 0007's k==s==2 4-GEMM path fires there. The root cause is `f16_weight_prefixes()` being **CUDA-gated** at `src/vggt_graph.cpp:1325`. Default (unset) = upstream behaviour, zero cost |
| `0024-ggml-generic-vk-mmv-probe.patch` | **generic** (Vulkan only), instrumentation, **BIT-EXACT** | `MAPGGML_VK_MMV_DEBUG=1` prints, once per unique configuration, the GEMV-path (`ggml_vk_mul_mat_vec_q_f16`) parameterisation: ne00..ne03 / ne10..ne13 / ne20..ne21, the src/dst types, `batch_n`, `quantize_y`, `f16_f32_kernel`, the contiguity/dequant flags, `groups_x`/`groups_z`/`max_groups_x`, and the byte counts of all three tensors plus the per-workgroup A bytes. This is what resolved the two worst V/C nodes in the graph (`MUL_MAT dst={350464,3}` 5.60x and `{350464,1}` 5.93x): their `ne00` is **32, not the 576 of their `{350464,32}` siblings**, so the node cannot be bandwidth bound (26.6 MB / 86 us = 309 GB/s against a 1008 GB/s peak, while CUDA reaches 1.73 TB/s out of L2). **CORRECTION (2026-12-14, patch 0025)**: this patch's own comment and its `wg_per_row=1` field claim "ONE WORKGROUP PER OUTPUT ROW" and a "0.245 ns/workgroup launch rate". Both are WRONG. `ggml_vk_dispatch_pipeline()` takes its argument as ELEMENTS and divides by `pipeline->wg_denoms`, and for every dequant mul_mat_vec pipeline `wg_denoms[0]` is the same number as the `NUM_ROWS` spec constant — 2 for an F16 src0. The grid actually submitted for `ne01 = 350464` is therefore `CEIL_DIV(350464, 2) = 175232` workgroups, i.e. **2 rows per workgroup**, and the launch rate is 0.49 ns/workgroup. 0025 extended the probe with `pipeline`, `rows_per_wg`, `wg_denoms` and the post-division `dispatched_wg`; read those, not `groups_x`. Default (unset) = upstream behaviour, zero cost |
| `0025-ggml-generic-vk-mmv-rows-per-wg.patch` | **generic** (Vulkan only), **BIT-EXACT**, lever knob (default = upstream) | `MAPGGML_VK_MMV_ROWS=1\|2\|4\|8\|16` overrides the `NUM_ROWS` spec constant (constant_id 1) **and** `wg_denoms[0]` of the three non-quantised GEMV pipelines (F32/F16/BF16 src0, both the f32-B and f16-B families). Both halves have to move together — the shader computes `first_row = NUM_ROWS * gl_WorkGroupID.x` while the dispatch computes `CEIL_DIV(elements, wg_denoms[0])`, so changing only one silently skips or duplicates rows. Quantised src0 keeps its upstream `rm_*` value and the q8_1 integer-dot family is untouched. Measured in situ on moge2 f16 518x518 S=1 (patch-0016 device timestamps, 5 rounds x 20 instrumented calls, min over rounds and calls, reproduced to the digit in a second session): `dst={350464,3}` 86.0 us at rows=2 -> 167.9 / 71.7 / 71.7 / 98.3 at rows=1/4/8/16, `dst={350464,1}` 85.0 -> 166.9 / 44.0 / 30.7 / 27.6, CUDA 14.3 both. rows=1 costs **1.95x / 1.96x** rows=2 (exact 167.936/86.016 and 166.912/84.992), which is the signature of a workgroup-launch bound node. The five moge2 outputs hash identically at every rows value and identically to the pre-0025 binary. Default (unset) = upstream exactly, which is also the control arm |
| `0026-ggml-generic-vk-mmv-rows-launch-bound.patch` | **generic** (Vulkan only), **BIT-EXACT**, default-ON | the shape-gated landing of 0025's lever. Adds `_hi` variants of the six non-quantised GEMV pipelines (same SPIR-V, same pipeline name, only `NUM_ROWS` + `wg_denoms[0]` differ, compiled lazily) and selects one in `ggml_vk_get_dequantize_mul_mat_vec` when the node is **workgroup-launch bound**: `k <= 128 && m >= 16384`. The rows value is capped by an ACCUMULATOR BUDGET, not a constant: `mul_mat_vec.comp` accumulates into `FLOAT_TYPE temp[NUM_COLS][NUM_ROWS]`, so the register cost is the PRODUCT — measured 24 accumulators is free (`num_cols=3, rows=8` 71.7 us, identical to `rows=4`'s 12), 48 is not (`num_cols=3, rows=16` 98.3 us, +12.3 us). Hence `rows = 16; while (rows*num_cols > 24) rows >>= 1`, giving 16/8/8/4/4/4/2/2 for `num_cols` 1..8. A global default was rejected on evidence: the fleet has non-quantised GEMV nodes with `m` as small as 1 (pi3 f32 k=512 m=3, vggt_omega f32 k=1024 m=9, moge2 f16 k=1024 m=1), where a blanket rows bump leaves one or two workgroups for 128 SMs, and the `{1024,1}` node in moge2 itself already measures +1.0 us at rows=8 and +3.1 us at rows=16. `MAPGGML_NO_MMV_ROWS=1` restores the upstream pipeline AND the upstream grid for every node — that is the control arm. Measured: `dst={350464,3}` 86.0 -> 71.7 us (-16.6%), `dst={350464,1}` 85.0 -> 27.6 us (-67.4%), **-71.7 us combined** (exact 71.68), i.e. 50.4% of the 142.3 us gap measured in the same session (171.008 vs 28.672 us); the two k=1024 GEMV nodes are untouched (probe-verified `rows_per_wg=2` in both arms) and the five moge2 outputs are byte-identical to the pre-0025 hashes |
