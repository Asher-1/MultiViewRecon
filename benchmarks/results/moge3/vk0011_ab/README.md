# 2026-12-11/12 — CPU pad-replicate (ggml patch 0011) + conv-tail reshape, and a Vulkan attribution that did NOT close

Round 3 of the moge2/moge3 gap work. The brief named two gaps: Vulkan vs CUDA
**1.188x (moge3) / 1.209x (moge2)** and cpp-CPU vs official torch-CPU
**0.663x / 0.670x**. Both were attacked root-cause first: the first measured
act of the round was the post-0010 profile (Vulkan 3 arms + CPU perf + a
`torch.profiler` arm), compared item by item with post-0009, and **no graph was
touched before that profile existed**.

**One of the two gaps moved; the other did not, and this file says exactly
where it stopped.** The CPU side shipped two bit-exact levers. The Vulkan side
produced a *methodology* result (the n_rep microbench was measuring L2, not
DRAM) and then failed to reconcile with the end-to-end, so **no Vulkan lever is
shipped and no Vulkan number is quoted as an attribution**.

**Where both gaps stand on the FINAL binaries (2026-12-12, one session, all
three backends re-measured — `lat_final_3backend_2026-12-12.txt`, §2.8):**

| gap | brief (2026-12-10) | now | status |
|---|---|---|---|
| Vulkan / CUDA, moge3 f16 | 1.188x | **1.189x** | **still open, not attributed** |
| Vulkan / CUDA, moge2 f16 | 1.209x | **1.188x** | **still open, not attributed** |
| cpp CPU / torch CPU, moge3 | 0.663x | **0.685x** (matched 3-arm session, §2.6) | improved, attributed, **not closed** |
| cpp CPU / torch CPU, moge2 | 0.670x | **0.718x** (matched 3-arm session, §2.6) | improved, attributed, **not closed** |

---

## 0. Verdict table

| lever | microbench | end-to-end A/B | shipped |
|---|---|---|---|
| **CPU** `ggml_pad_ext_replicate` (ggml patch 0011) | CONFIRMED chain 110.84 -> pad 19.94 ms (**5.56x**), generic 36.43 ms (1.83x), dst bytes IDENTICAL | **CONFIRMED 1.0410x / 1.0348x** (4 arms, same binary, 3 alternating rounds) | ✅ |
| **CPU** conv-tail `reshape_4d` instead of `cont(permute)` | CONFIRMED 15.08 -> 0.02 ms (**714.86x**), dst bytes IDENTICAL | 1.0085x / 1.0036x alone; **inside** the 1.0410x / 1.0348x pair | ✅ |
| **Vulkan** flash-attn headroom | CONFIRMED 1.940x slower than CUDA (4.965 vs 2.560 ms, 24 nodes) | **not attempted** — needs a ggml-vulkan flash shader change | ❌ |
| **Vulkan** conv_transpose "4.92x behind" | **FALSIFIED** — Vulkan is 0.347x (1.778 vs 5.129 ms), i.e. 2.9x FASTER | — | ❌ |
| **Vulkan** encoder linears | 1.348x behind CUDA (12.586 vs 9.337 ms) — of which 2.487 ms is the gate-mandated FP32 accumulate | — | ❌ (gate forbids the fix) |
| **Vulkan** ADD bias fusion / 1x1-conv F16 im2col / flash K/V cast / FP16 accumulate | re-confirmed falsified, not re-argued | — | ❌ |
| **CPU** thread count 24 vs 32 | 32 wins (2551.64 vs 2624.14 ms) | — | ❌ (already the default) |

---

## 1. Files

| file | what |
|---|---|
| `vk_profile_arms_raw_2026-12-11.txt` | `run_vk_profile_arms.sh`, 2 rounds x 3 arms x (warmup 2 + repeats 4), `GGML_VK_PERF_LOGGER=1`, same binary, arms alternating |
| `vk_profile_arms_2026-12-12.txt` | the corrected parse (see §5.1) |
| `vk_profile_arms_2026-12-11_SUPERSEDED.txt` | the first parse, kept verbatim: it dropped 3 nodes |
| `parse_vk_profiles.py` | the parser, with the correction in its docstring |
| `dot_op_census.py`, `dot_op_census_moge3_vk0011_2026-12-12.txt`, `dot_op_census_edges_moge3_vk0011_2026-12-12.txt` | per-(op, dst shape, src shapes) census of `vggt-cli --dot`; its node total **1052** equals the perf logger's **1052** |
| `cpu_perf_profile_moge3_2026-12-11.txt`, `parse_cpu_perf.py` | `perf record` CPU attribution (hybrid P/E core samples summed) |
| `torch_cpu_profile_moge3_2026-12-11.txt`, `tests/torch_cpu_profile.py` | `torch.profiler` op-level attribution of the OFFICIAL moge3 CPU arm (the script is the generator; it was un-cited by name until the 2026-12-12 audit) |
| `cpu_ops_microbench_E_2026-12-11.txt` | conv-path GEMM / pad-chain bound / GELU_ERF / conv-tail, `tests/cpu_ops_bench.cpp` section E |
| `cpu_ops_microbench_F_2026-12-11.txt` | patch 0011 **same-process** 3-arm A/B + byte compare |
| `cpu_padrep_e2e_4arm_2026-12-11.txt` | end-to-end CPU, 4 arms, same binary, alternating |
| `cpu_matched3_torch_A_D_2026-12-11.txt` | official torch CPU vs cpp shipped vs cpp pre-round, **one session**, matched warmup/repeats |
| `cpu_threads_sweep_moge3_2026-12-11.txt` | 8 / 16 / 24 / 32 thread sweep |
| `latency_moge{2,3}_518x518x1_CPU_SUPERSEDED_2026-12-10.json` | the pre-round CPU latency rows, kept so the chart refresh is auditable |
| `vk_cuda_ops_microbench_KLM_2026-12-12.txt` | sections K/L/M, **un-flushed**, first pass — SUPERSEDED, see §5.2 |
| `vk_cuda_ops_microbench_N_2026-12-12.txt` | section N un-flushed, first pass (crashed in N4) — SUPERSEDED |
| `vk_cuda_ops_microbench_P_2026-12-12.txt` | **the L2-residency sweep** (un-flushed vs flushed, n_rep 1..64) |
| `vk_cuda_ops_microbench_Q_2026-12-12.txt` | **why K's CUDA arm disagreed with nsys** (`prec_set_acc` on top of the env = 1.48x) |
| `vk_cuda_ops_microbench_K_prodcu_2026-12-12.txt` | section K, production CUDA arm, L2 **flushed** |
| `vk_cuda_ops_microbench_K_prodcu_noflush_2026-12-12.txt` | section K, production CUDA arm, L2 **warm** — the configuration that matches the real graph |
| `vk_cuda_ops_microbench_KLN_flushed_2026-12-12.txt` | K/L/N with the L2 flush |
| `vk_cuda_ops_microbench_N_l2warm_2026-12-12.txt` | section N complete (N1-N4), L2 warm |
| `run_vk_profile_arms.sh`, `run_cpu_padrep_ab.sh`, `run_cpu_matched3.sh`, `run_cpu_threads_ab.sh` | the harnesses, verbatim |
| `../gate_matrix_moge_vk0011_final_2026-12-11.log` | 12/12 PASS; `diff` against `../gate_matrix_moge_vk0010c_final_2026-12-10.log` is **0 lines** |
| `../gate_matrix_moge_vk0011_final_2026-12-12.log` | the SAME matrix re-run after all three build dirs were rebuilt (the source mtimes had been touched at 23:42, after the 23:30 build, so the mtime ordering was re-established rather than argued about). 12/12 PASS; `diff` against BOTH the vk0010c baseline and the 12-11 log is **0 lines** |
| `lat_final_3backend_2026-12-12.txt` | **the FINAL-binary, same-session 3-backend latency** (2 rounds x {moge3,moge2} x {cuda,vulkan,cpu} x {f16,q8_0}); the Vulkan/CUDA ratio of the open gap is taken from HERE |
| `run_lat_final_3backend.sh`, `parse_lat_final.py`, `lat_final_3backend_raw_2026-12-12/` | the harness, the parser and both rounds' raw jsons, verbatim |
| `latency_moge{2,3}_518x518x1_CPU_PRE_REBUILD_2026-12-12.json` | the 00:29-00:32 CPU rows, measured on the PREVIOUS link of the same sources |
| `latency_moge{2,3}_518x518x1_{CUDA0,Vulkan0}_SUPERSEDED_2026-12-10.json` | the 2026-12-10 GPU rows (vk0010 build), replaced by the 12-12 final-binary rows |
| `verify_ggml_patch_stack_2026-12-12.txt` | the FINAL stack verification, re-run after the rebuild: `RESULT: PASS`, **11/11 applied, zero skipped**, `byte-identical`, `back to pristine HEAD` |

---

## 2. The CPU side: what shipped

### 2.1 Root cause, from measurement

The first act was the profile. `cpu_perf_profile_moge3_2026-12-11.txt`
(`perf record -F 499`, 8 inferences, iterations 2597.6-2695.1 ms) attributes
the CPU compute phase to:

| family | share | ms/iter |
|---|---|---|
| MUL_MAT (tinyBLAS SGEMM) | 62.01% | 1631.9 |
| IM2COL | 12.12% | 319.1 |
| FLASH_ATTN_EXT | 8.40% | 221.1 |
| CONCAT | 3.88% | 102.1 |
| MUL_MAT (vec_dot / glue) | 3.15% | 83.0 |
| GELU / RELU / unary | 3.01% | 79.3 |
| ADD | 2.57% | 67.5 |
| memcpy / memmove | 1.32% | 34.7 |
| UPSCALE | 0.81% | 21.4 |
| CONV_TRANSPOSE_2D | 0.41% | 10.8 |

The `torch.profiler` arm of the OFFICIAL model
(`torch_cpu_profile_moge3_2026-12-11.txt`, 24 threads, mkldnn on) gives the
other side: `addmm/mm/linear` **788.82 ms**, `mkldnn_convolution` **422.07 ms**,
`_scaled_dot_product_flash_attention_for_cpu` **234.14 ms**,
`replication_pad2d` **27.15 ms**, `upsample_bilinear2d` **21.92 ms**.

**The CPU graph's op census is what named the lever.** Comparing the dot graphs
of the two backends: the CPU graph has **186 CONCAT + 189 VIEW + 340 CONT + 0
PAD**, the Vulkan graph **2 CONCAT + 5 VIEW + 87 CONT + 46 PAD**. The CPU was
the only backend still running the builder's `pad_replicate_moge` fallback (4
`cont` + 4 `concat` per padded side) because `has_padrep` was
`CUDA || Vulkan`.

### 2.2 ggml patch `0011-ggml-generic-cpu-pad-replicate`

`src/ggml-cpu/ops.cpp` is touched by no other patch in the stack. Before it,
`ggml_compute_forward_pad` read `op_params[8]` through a `(bool)` cast, so
`ggml_pad_ext_replicate()`'s mode 2 would have silently run the **circular**
path. The patch adds `ggml_compute_forward_pad_f32_replicate()` with two
bit-exact paths selected **per call** by `MAPGGML_NO_CPU_PAD_REPLICATE`
(`getenv() != nullptr` counts as SET even for an empty string, so the control
arm must UNSET it — pitfall #30c):

- unset (default): row copy — `memcpy` the interior of every source row and
  write the two clamped edge elements;
- set: the generic clamped-index loop, shaped like the zero/circular loops.

`tests/cpu_ops_bench.cpp` section F, 32 threads, real ConvStack shapes,
**same process, arms alternating**
(`cpu_ops_microbench_F_2026-12-11.txt`):

| src {W,H,C} | cnt | chain ms | pad ms | generic ms | chain/pad | dst bytes |
|---|---|---|---|---|---|---|
| 592x592x64 | 4 | 16.65 | 3.91 | 4.58 | 4.26x | IDENT |
| 296x296x64 | 14 | 2.29 | 0.16 | 0.70 | 14.36x | IDENT |
| 148x148x128 | 14 | 0.54 | 0.08 | 0.36 | 6.52x | IDENT |
| 74x74x256 | 14 | 0.33 | 0.07 | 0.23 | 5.10x | IDENT |
| **weighted (4/14/14/14)** | | **110.84** | **19.94** | **36.43** | **5.56x** | **IDENTICAL** |

The generic arm is reported, not hidden: it is **1.83x slower** than the row
copy, which is why the fast path is the default and the generic loop is only
the control arm.

`bash scripts/verify_ggml_patch_stack.sh` -> `RESULT: PASS`, **11/11 applied,
zero skipped**, byte-identical, back to pristine HEAD (landed verbatim as
`verify_ggml_patch_stack_2026-12-12.txt`, re-run after the final rebuild). The patch was generated
against a TEMP index (`GIT_INDEX_FILE=/tmp/p11.index git read-tree HEAD && git
apply --cached 0010 && git diff -- src/ggml-cpu/ops.cpp`) because a plain
`git diff` after `git add` returned empty — pitfall #27.

### 2.3 Conv-tail reshape (builder only, no ggml change)

`conv_2d_f32` grew a `bool tail_reshape` parameter; on CPU,
`conv_2d_p16_moge`'s F32 fallback returns `ggml_reshape_4d(r, OW, OH, Cout, 1)`
instead of `ggml_cont(ggml_permute(r, 0, 1, 3, 2))`. For S == 1 the permuted
view's flat layout is identical to the cont's output, so the reshape is
zero-copy. Control arm: `MAPGGML_NO_CONV_TAIL_RESHAPE`.
`cpu_ops_microbench_E_2026-12-11.txt` section E4: weighted **15.08 -> 0.02 ms
(714.86x)**, dst bytes IDENTICAL on all five shapes.

### 2.4 End to end, four arms, same binary, alternating

`cpu_padrep_e2e_4arm_2026-12-11.txt` (`run_cpu_padrep_ab.sh`, warmup 2 /
repeats 4, 3 rounds, order `A B C D` / `D C B A`):

| model | A (shipped) | B (pad off) | C (tail off) | D (both off = pre-round) | A vs D | pad alone | tail alone |
|---|---|---|---|---|---|---|---|
| moge2 | 2277.90 | 2360.97 | 2297.19 | 2371.23 | **1.0410x** (+93.33 ms) | 1.0365x | 1.0085x |
| moge3 | 2475.60 | 2548.68 | 2484.51 | 2561.65 | **1.0348x** (+86.05 ms) | 1.0295x | 1.0036x |

Per-round paired D-A: moge2 95.18 / 80.21 / 78.94 ms, moge3 86.05 / 152.81 /
116.69 ms. The moge3 spread is the i9-14900K thermal state, which is why the
same pair was re-measured in the matched 3-way run below.

### 2.5 Gate, and the bit-exactness it proves

`scripts/e2e_gate_matrix.sh "moge2 moge3" "f16 q8_0"` ->
`../gate_matrix_moge_vk0011_final_2026-12-11.log`, **12/12 PASS, 0 FAIL**.
`diff` against the previous round's 12/12 log
(`../gate_matrix_moge_vk0010c_final_2026-12-10.log`) is **0 lines** — every
threshold is unchanged and every metric is digit-for-digit identical, which is
the model-level proof that both CPU levers are bit-exact.

### 2.6 CPU vs official torch, one session, matched protocol

`cpu_matched3_torch_A_D_2026-12-11.txt` (`run_cpu_matched3.sh`, warmup 5 /
repeats 10 on **all three** arms, alternating inside one loop, 3 rounds):

| model | torch CPU | cpp A (shipped) | cpp D (pre-round) | A vs torch | D vs torch | A vs D |
|---|---|---|---|---|---|---|
| moge2 | 1583.15 ms | 2206.29 ms | 2283.82 ms | **0.718x** | 0.693x | 1.0351x (+77.53 ms) |
| moge3 | 1750.94 ms | 2555.22 ms | 2689.35 ms | **0.685x** | 0.651x | 1.0525x (+134.13 ms) |

Per-round paired D-A: moge2 76.03 / 86.01 / 37.51 ms, moge3 121.82 / 131.41 /
134.13 ms.

**The gap is still there and is now attributed.** `cpu_ops_microbench_E`
section E1 measures the conv-path GEMM set (the CPU conv = im2col + this GEMM)
at **420.21 ms / 697.7-844.5 GFLOP/s** — that is the roofline for this box
(no AVX-512: `/proc/cpuinfo` has avx/avx2/avx_vnni/f16c/fma and
`gcc -march=native` resolves to alderlake with `-mavx512f [disabled]`), and
torch spends **422.07 + 31.18 = 453 ms** on the same 73 convs. So the conv path
is **256 ms** of the gap and has **no headroom** in the GEMM. The encoder GEMM
set is the other **153 ms** (tinyBLAS 892 vs MKL 1066 GFLOP/s) and needs a
different kernel. E3 says GELU_ERF is only **6.5 ms** (cpp 23.51 vs torch
17.02). The pad chain was **88 ms** and the conv tail **15 ms** — those are the
two this round removed.

### 2.7 Negative results, recorded

- **Thread count.** `cpu_threads_sweep_moge3_2026-12-11.txt`: 8 -> 4010.91,
  16 -> 3250.94, 24 -> 2624.14, **32 -> 2551.64 ms**. 32 (the
  `hardware_concurrency` default) is already the best; the "torch uses 24
  threads so cpp should too" hypothesis is falsified in cpp's favour.
- **E2's pad bound.** A CPU replicate-pad kernel could remove at most
  **79.40 ms** per inference (chain 122.15 minus one kernel of the same traffic
  42.75). The shipped row-copy path removed 90.9 ms of the 110.84 ms weighted
  chain, i.e. it is *better* than the zero-mode bound, because the zero-mode
  comparison kernel writes the same dst bytes but reads the same src bytes.

### 2.8 End-to-end latency on the FINAL binaries — three backends, one session

The first CPU re-measurement of this round ran at **00:29-00:32**, i.e. on the
previous link of the same sources; the final rebuild is **00:34:50**. The
Vulkan/CUDA ratio is one of the two gaps this round is about, so it was
re-measured rather than inherited from the 2026-12-10 log:
`lat_final_3backend_2026-12-12.txt` (`run_lat_final_3backend.sh`, 2 rounds x
{moge3, moge2} x {cuda, vulkan, cpu} x {f16, q8_0}, `bench_latency.py`
--repeats 30 --warmup 5, one process per cell, frames `/tmp/frames518_s1.bin`;
statistic = min over the 30 iterations, then min over the 2 rounds, with the
per-round p50 printed as the spread).

| model | backend | quant | r1 min | r2 min | **MIN** |
|---|---|---|---|---|---|
| moge3 | CUDA0 | f16 | 39.54 | 39.23 | **39.23** |
| moge3 | CUDA0 | q8_0 | 36.74 | 36.95 | **36.74** |
| moge3 | Vulkan0 | f16 | 46.67 | 46.63 | **46.63** |
| moge3 | Vulkan0 | q8_0 | 45.88 | 45.71 | **45.71** |
| moge3 | CPU | f16 | 2472.42 | 2489.43 | **2472.42** |
| moge3 | CPU | q8_0 | 2489.10 | 2489.22 | **2489.10** |
| moge2 | CUDA0 | f16 | 34.05 | 34.07 | **34.05** |
| moge2 | CUDA0 | q8_0 | 31.44 | 31.51 | **31.44** |
| moge2 | Vulkan0 | f16 | 40.70 | 40.45 | **40.45** |
| moge2 | Vulkan0 | q8_0 | 39.45 | 39.58 | **39.45** |
| moge2 | CPU | f16 | 2237.64 | 2238.47 | **2237.64** |
| moge2 | CPU | q8_0 | 2213.81 | 2231.79 | **2213.81** |

**The Vulkan gap did not close.** Same binaries, same session:

| model | quant | CUDA ms | Vulkan ms | Vulkan/CUDA |
|---|---|---|---|---|
| moge3 | f16 | 39.23 | 46.63 | **1.189x** (was 1.188x on 2026-12-10) |
| moge3 | q8_0 | 36.74 | 45.71 | 1.244x |
| moge2 | f16 | 34.05 | 40.45 | **1.188x** (was 1.209x on 2026-12-10) |
| moge2 | q8_0 | 31.44 | 39.45 | 1.255x |

The superseded rows are kept, not overwritten: the 2026-12-10 GPU rows as
`latency_moge{2,3}_518x518x1_{CUDA0,Vulkan0}_SUPERSEDED_2026-12-10.json` and
the 00:29-00:32 CPU rows as
`latency_moge{2,3}_518x518x1_CPU_PRE_REBUILD_2026-12-12.json` (they read f16
2473.64 / 2486.28 for moge3 and 2226.96 / 2225.43 for moge2 — within noise of
the final-binary rows, which is the expected result for a relink of unchanged
sources). `e2e_latency_bar.png` was regenerated for both models
(`scripts/plot_charts_model.py --arch {moge2,moge3} --stat min` ->
`refreshed: ['e2e_latency_bar.png']`); the gate-driven charts were left alone
because their input (`gate_summary.json`) is unchanged.

---

## 3. The Vulkan side: what was measured, and where it stopped

### 3.1 The post-0010 profile, and why it cannot be compared with post-0009

`vk_profile_arms_2026-12-12.txt` §0. Arm B is the post-0009 code path (F32
weights) and measures **57.45 ms** today against the landed **52.90 ms**. Ops
whose code did **not** change:

| op | post-0009 | today arm B (min) | delta |
|---|---|---|---|
| IM2COL | 110.743 | 127.290 | +14.9% |
| CONV_TRANSPOSE_2D Cout=256 | 319.495 | 298.495 | -6.6% |
| MUL_MAT m=87616 n=64 k=576 | 173.495 | 168.941 | -2.6% |
| ADD | 16.457 | 14.323 | -13.0% |
| NORM | 10.177 | 9.583 | -5.8% |

A cross-session per-op delta therefore measures the GPU/display state, not a
lever. Everything in this round is same-session and same-binary.

Arms (same binary, alternating): **A** shipped 56186.5 us block min / 47959.8
us sum-of-per-op-mins; **B** `MAPGGML_NO_F16NATIVE=1` 57449.5 / 48552.6; **C**
`MAPGGML_NO_VK_F16_ACC32=1` 50377.7 / 44319.5. A vs B = 1.012x, C vs B =
1.096x — the same lever the previous round shipped, re-measured.

### 3.2 A parser bug that silently dropped 3 nodes

`parse_vk_profiles.py` stripped the src0 dtype from the MUL_MAT label so the
three arms share a key set, but then stored rows with a **plain dict
assignment**. `MUL_MAT f16 m=1369 n=1024 k=1024` (3 nodes) and
`MUL_MAT f32 m=1369 n=1024 k=1024` (4 nodes) therefore collided and the later
row overwrote the earlier one: **3 nodes (165.9 us) vanished from every arm**,
and the sum-of-mins was 153.6 us too low. Rows that normalise to the same key
are now SUMMED. Cross-check: the corrected table's node total is **1052**, and
the independent `dot_op_census.py` census of the dot graph is also **1052**.
The superseded table is kept verbatim as
`vk_profile_arms_2026-12-11_SUPERSEDED.txt`.

### 3.3 The microbench was measuring L2, not DRAM

`vk_cuda_ops_microbench_P_2026-12-12.txt` sweeps `n_rep` on
`ADD {1024,1370}+{1024,1370}` (16.8 MB/op):

| n_rep | working set | vk ms/op | cu ms/op | vk GB/s | cu GB/s |
|---|---|---|---|---|---|
| 1 | 16.1 MB | 0.0320 | 0.0078 | 526 | 2152 |
| 2 | 32.1 MB | 0.0165 | 0.0063 | 1021 | 2679 |
| 4 | 64.2 MB | 0.0086 | 0.0055 | **1947** | **3074** |
| 8 | 128.4 MB | 0.0224 | 0.0193 | 751 | 873 |
| 16 | 256.9 MB | 0.0206 | 0.0190 | 816 | 886 |
| 64 | 1027.5 MB | 0.0201 | 0.0188 | 839 | 893 |

The RTX 4090's L2 is 72 MB and its DRAM peak is 1.008 TB/s, so the n_rep=4 row
is **1.9x / 2.9x above the DRAM peak** — physically impossible for DRAM — and
the Vulkan/CUDA ratio is 1.56x there against 1.07x once the working set passes
L2. The first pass of sections K/L/N used n_rep = 4 / 8 and is therefore
contaminated below the L2 line.

`tests/vk_ops_bench.cpp` now has `run_flushed()` (a 256 MB add = 768 MB of
traffic, computed untimed before every timed iteration, control arm
`MAPGGML_BENCH_NO_L2_FLUSH=1`) and `vk_cuda_ops_microbench_P_2026-12-12.txt`
shows the flushed column converging to the large-`n_rep` values
(n_rep=4: 0.0235 vs 0.0203 ms).

**Which cache state is the right model?** The real graph's ops consume data the
immediately preceding op just produced, so they are L2-**warm**. That is
verified, not assumed: with the flush OFF the microbench reproduces the
Vulkan perf logger's per-family times — encoder linears 12.586 ms vs the
profile's 13.43 ms (6%), flash 4.965 vs 4.320, conv_transpose 1.778 vs 1.810,
elementwise/copy 11.426 vs 10.064 — and the whole-graph sum 44.84 ms plus the
~3.1 ms of the 28 convs section L does not cover equals the profile's 47.96 ms.
With the flush ON the same rows read 7.661 / 3.637 / 1.487 / 12.108 ms and do
**not** match. **So the un-flushed (L2-warm) configuration is the one that
reproduces the real graph, and every number quoted below is un-flushed.**

### 3.4 A bench defect that overstated the CUDA arm by 1.48x

`vk_cuda_ops_microbench_Q_2026-12-12.txt`. Section K's CUDA arm called
`ggml_prec_set_acc(r, GGML_PREC_F32)` **on top of** `MAPGGML_F16_GEMM_ACC32=1`.
Production only sets the env (the builder's `vk_f16_acc32()` hook is
Vulkan-only). On `1024x1024x1370`:

| arm | un-flushed | flushed |
|---|---|---|
| F16 w + `prec_set_acc(F32)` [K's first arm] | 0.0628 ms | 0.0633 ms |
| F16 w, env only (**production**) | **0.0424 ms** | **0.0430 ms** |
| F16 w + `prec_set_acc(DEFAULT)` | 0.0425 ms | 0.0430 ms |
| F32 w | 0.0563 ms | 0.0565 ms |

So the first version of K overstated CUDA by 1.48x and reported
"vk 0.826x of cuda"; with the production arm it is **1.348x the other way**.
This is pitfall #64.

### 3.5 The measured per-family deltas (L2-warm, production CUDA arm)

| family | nodes | vk ms | cu ms | vk/cu | vk-cu ms |
|---|---|---|---|---|---|
| encoder linears | 148 | 12.586 | 9.337 | **1.348x** | **+3.249** |
| ConvStack 3x3 convs | 46 | 14.082 | 13.943 | 1.010x | +0.139 |
| FLASH_ATTN_EXT | 24 | 4.965 | 2.560 | **1.940x** | **+2.405** |
| CONV_TRANSPOSE_2D | 12 | 1.778 | 5.129 | **0.347x** | **-3.351** |
| elementwise / copy (ADD 368, MUL 100, NORM 52, GELU 24, RELU 32, PAD 46, UPSCALE 7, CONT 87, CONCAT 2) | 718 | 11.426 | 12.771 | 0.895x | -1.345 |
| **sum** | | **44.837** | **43.740** | 1.025x | **+1.097** |

Three things follow, and only these three:

1. **The conv_transpose hypothesis is FALSIFIED.** The profile-vs-nsys
   comparison suggested Vulkan's CONV_TRANSPOSE was 4.92x behind CUDA
   (1810.4 vs 368.3 us). That was an attribution artifact: nsys's
   `convt_gemm_scatter/repack/cast` kernels are only 368.3 us because the four
   cuBLAS GEMMs patch 0007 uses are **indistinguishable by kernel name** from
   the encoder GEMMs and were counted in the GEMM family. The microbench, which
   builds the op directly, puts CUDA's 12 conv_transposes at **5.129 ms** and
   Vulkan's at **1.778 ms** — Vulkan is 2.9x **faster**.
2. **Flash attention is the one deficit every method agrees on.** microbench
   1.940x (4.965 vs 2.560 ms), profile-vs-nsys 2.34x (4320.2 vs 1849.1 us),
   flushed microbench 1.456x (3.637 vs 2.498 ms). At 4.965 ms the 24 nodes run
   184.3 GFLOP at 37.1 TFLOPS; CUDA reaches 72.0 TFLOPS on the same shapes in
   the same process. Headroom is real and measured; **it is not captured this
   round** because the lever is a ggml-vulkan flash-attn shader change.
3. **The encoder-linear deficit is 3.249 ms, of which 2.487 ms is the
   gate-mandated FP32 accumulate.** The microbench's
   "FP32 accumulate costs vk 2.487 ms of the 3.136 ms the FP16-accumulate arm
   would save (79.3%)" matches the previous round's end-to-end measurement
   (3.48 of 4.63 ms, 75%) — two independent methods, same conclusion, and the
   FP16-accumulate arm is the one that fails the gate.

### 3.6 Where it stopped

**The microbench sum does not reproduce the end-to-end gap.** The per-family
deltas above sum to **+1.097 ms**; the end-to-end gap is **+7.34 ms**
(46.44 vs 39.10). The reason is measurable: the microbench's CUDA sum
(43.740 ms plus ~3 ms for the 28 convs section L does not cover) is **46.7 ms**
against nsys's **40.64 ms** of kernel time for the same run — a **15%
over-estimate on the CUDA side only** (the Vulkan side matches the perf logger
within 6%). Per the method requirement ("when the microbench and the end-to-end
A/B differ by more than the A/B's own noise, suspect the microbench; reconcile
before quoting any number"), **no per-family attribution of the 1.188x is
quoted**, and no Vulkan lever is shipped.

The missing measurement is named: **a per-node GPU-time attribution on BOTH
backends with the SAME method in the SAME session.** `ggml-cuda` has no
counterpart to `GGML_VK_PERF_LOGGER`, and nsys cannot separate the
conv_transpose GEMMs from the encoder GEMMs by kernel name (§3.5 item 1). A
CUDA per-node logger would be a ggml patch (0012) and is out of this round's
scope.

---

## 4. Binary identity

All three build dirs were rebuilt after every source edit, and the final state
is a **rebuild at 2026-12-12 00:34:50** (the source mtimes had been touched at
2026-12-11 23:42:41, i.e. AFTER the 23:30 build and AFTER the 23:38 gate, so the
mtime ordering was re-established by rebuilding rather than argued about; the
re-run gate `../gate_matrix_moge_vk0011_final_2026-12-12.log` is 12/12 PASS and
`diff`s to **0 lines** against both the vk0010c baseline and the 12-11 log, so
the touch was content-neutral).
`strings build-*/lib/libggml-cpu.so.0.24.0 | grep -c
MAPGGML_NO_CPU_PAD_REPLICATE` is **1** in all three (it lives in the ggml-cpu
shared object, not in `vggt-cli`; a `strings bin/vggt-cli` check returns 0 and
proves nothing), and `strings build-*/bin/vggt-cli | grep -c
MAPGGML_NO_CONV_TAIL_RESHAPE` is **1** in all three. The 2026-12-12 changes to
`tests/vk_ops_bench.cpp` are tests-only and are compiled standalone into
`/tmp/xdev_ops_bench`; no `src/` or `third_party/ggml` file changed after the
rebuild.

---

## 5. Superseded numbers (kept, not silently overwritten)

| superseded claim | why it was wrong | replacement |
|---|---|---|
| Vulkan profile sum-of-mins A 47806.23 / B 48396.99 / C 44164.89 us | the dtype-stripped key collision dropped 3 nodes | A 47959.83 / B 48552.64 / C 44319.51 us, 1052 nodes |
| section K "vk FP32-acc vs cuda FP32-acc 0.826x, -2.749 ms" | the CUDA arm applied `ggml_prec_set_acc(F32)` on top of the env (1.48x slower than production) | 1.348x, +3.249 ms (`vk_cuda_ops_microbench_K_prodcu_noflush_2026-12-12.txt`) |
| sections K/L/N first pass (n_rep 4/8, un-flushed) | the working set sat inside the 72 MB L2, so the "bandwidth" was 1.9-2.9x the DRAM peak | `..._KLN_flushed_2026-12-12.txt` for the flushed column; §3.3 shows the **un-flushed** column is the one that matches the real graph |
| section N first pass | crashed in N4 (the context pool was sized for N tensors, mode 1 allocates 2N+1) | `vk_cuda_ops_microbench_N_l2warm_2026-12-12.txt`, complete N1-N4 |
| "Vulkan CONV_TRANSPOSE is 4.92x behind CUDA" | nsys hides patch 0007's four cuBLAS GEMMs inside the generic GEMM family | Vulkan is 0.347x, i.e. 2.9x FASTER (§3.5 item 1) |
| "ggml-cpu GEMM is 1.22-1.38x FASTER than torch on the weighted encoder-linear set" (landed 2026-12-10c) | that microbench forced `torch.set_num_threads(32)`; the real torch CPU arm uses its default 24, and `torch.profiler` measures `aten::addmm` at 788.82 ms against ggml's ~940 ms | ggml-cpu is **slower** on the encoder linears; the CPU gap is conv path 256 ms + encoder GEMM 153 ms (§2.6) |
| CPU ratio 0.663x / 0.670x (2026-12-10c) | measured in a different session from this round's binaries | 0.685x / 0.718x, torch + cpp shipped + cpp pre-round in ONE session (§2.6) |
| Vulkan/CUDA 1.188x / 1.209x (2026-12-10, vk0010 build) | measured on the previous round's binaries | **1.189x / 1.188x** on the final binaries, same session (`lat_final_3backend_2026-12-12.txt`) — the gap did NOT close |

---

## 6. New AGENTS.md pitfalls

- **#63** — a dtype-stripped normalisation key in a profile parser silently
  drops nodes when two rows normalise to the same key; sum them, and
  cross-check the node total against an independent census.
- **#64** — a microbench arm that adds `ggml_prec_set_acc` on top of an
  env-selected compute type is NOT the production configuration; measure the
  production arm, not the "more explicit" one.
- **#65** — an `n_rep`-per-graph microbench measures L2 when
  `n_rep x bytes_per_copy` is under the L2 size; state which cache state the
  number models and check it against the real graph's profile before quoting a
  Vulkan/CUDA ratio.
- **#66** — a per-op microbench SUM is not an attribution of an end-to-end gap
  even when every row is individually correct (here +1.097 ms vs the measured
  +7.34 ms, because the CUDA side alone is over-estimated by 15%); the per-row
  RATIOS may be quoted, the SUM may not, and the "which family is the gap"
  question needs a per-node GPU-time attribution on BOTH backends with the SAME
  method.
