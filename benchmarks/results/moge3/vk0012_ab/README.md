# 2026-12-12 — ggml patch 0012 (CPU per-node logger) + a corrected CPU attribution

Continuation of the moge2/moge3 gap work. The previous round (vk0011) closed
two CPU levers and then declared the remaining CPU gap "attributed": conv path
256 ms + encoder GEMM 153 ms + GELU_ERF 6.5 ms. **That attribution was
incomplete and partly wrong**, and this round's first act was to build the
measurement that was missing: a per-node wall-clock logger on the REAL CPU
graph (ggml patch 0012). With it, every op family is accounted for, one
iteration per side, and two families the previous round never saw show up.

---

## 0. Verdict

| item | result |
|---|---|
| ggml patch `0012-ggml-generic-cpu-perf-logger` | **shipped** — instrumentation only, env-gated, outputs bit-identical (6/6 md5), gate 12/12 PASS and **md5-identical** to the vk0011 log |
| patch stack | `RESULT: PASS`, **12/12 applied, zero skipped**, byte-identical, back to pristine HEAD |
| CPU gap attribution | **now complete**: 2659.54 ms (ggml, one block) vs 1647.20 ms (torch self) / 1758.62 (torch wall) |
| previous round's "attributed" claim | **superseded** — see §4 |
| new levers named with measured headroom | conv family **+389.55 ms**, linears **+238.43 ms**, ADD **+138.26 ms**, conv_transpose **+114.03 ms**, UNARY **+85.58 ms** |
| Vulkan gap | untouched this round (still 1.189x / 1.188x, still unattributed) |

---

## 1. Why a logger was needed

The previous round's CPU attribution came from two indirect sources, and both
turned out to be insufficient:

1. **`perf record` sees SYMBOLS, not ops.** It reported `CONV_TRANSPOSE_2D` at
   **10.8 ms**. The logger measures that family at **170.50 ms** (one block).
   ggml's CPU conv_transpose does not run a GEMM symbol, so perf filed its time
   under generic loop/memcpy symbols. An entire op family — 6.4% of the
   iteration — was invisible.
2. **A microbench sum is not the real graph.** The E1 microbench measured the
   conv-path GEMMs as F32 x F32 and the encoder linears at F32, and its sum did
   not reconcile with the profile (pitfall #66). The logger measures the real
   nodes with the real dtype/layout.

Patch 0012 adds a per-node wall-clock recorder to `ggml_graph_compute_thread`.
The CPU threadpool already synchronizes on a barrier after every node, so on
thread 0 the interval `[before ggml_compute_forward, after that barrier]` **is**
the node's cost: no extra synchronization, no math touched.

- Control arm: `MAPGGML_CPU_PERF_LOGGER`, read on **every**
  `ggml_graph_compute` call (never cached in a static), so an A/B can flip it
  inside one process. `getenv() != nullptr` counts as SET even for an empty
  string (pitfall #30c) — the "off" arm must UNSET it.
- Output: one `CPU_PERF <node_n> <n_fused> <op> <type> <n_dims> ne0..ne3 <us>`
  line per node per compute, plus `CPU_PERF_TOTAL <n> nodes`. `node_n` is the
  index into `cgraph->nodes`, which is exactly the integer
  `ggml_graph_dump_dot` prints in the dot label — so the logger joins with the
  dot graph **per node**.
- Coverage check (the reconcile step): the 4 steady blocks sum to
  2659.54 / 2673.61 / 2660.85 / 2709.40 ms and the CLI's own `--timing`
  inference p50 is 2662.82 ms — the logger accounts for the whole compute
  phase.
- Bit-exactness: 6/6 output files (local_points / depth / mask / normal /
  intrinsics / scale) are md5-IDENTICAL with the logger on vs off.
- Node count: **1052** compute nodes, equal to the Vulkan graph's node count.

## 2. Files

| file | what |
|---|---|
| `cpu_perf_nodes_raw_moge3_2026-12-12.txt` | the raw logger output, `--warmup 2 --repeats 4` (6 computes) |
| `parse_cpu_perf_nodes.py` → `cpu_perf_nodes_moge3_2026-12-12.txt` | per-node min over the 4 steady blocks, aggregated by op and by (op, shape) |
| `join_cpu_perf_dot.py` → `cpu_perf_join_moge3_2026-12-12.txt` | the same, **joined with `/tmp/moge3_cpu_post0011.dot` by node index**, so MUL_MAT is split by src0/src1 shape |
| `cpu_perf_block_families.py` → `cpu_perf_block_families_moge3_2026-12-12.txt` | one steady block (the fair single-iteration basis) |
| `cpu_two_sided_attribution.py` → `cpu_two_sided_attribution_moge3_2026-12-12.txt` | **the two-sided table**, ggml vs the landed torch profile |
| `torch_convt_shapes.py` → `torch_convt_shapes_2026-12-12.txt` | torch-side microbench of the 12 conv_transpose shapes (torch 2.6.0+cu124, its own 24 threads, mkldnn) |
| `verify_ggml_patch_stack_2026-12-12.txt` | `RESULT: PASS`, 12/12, zero skipped |
| `../gate_matrix_moge_vk0012_final_2026-12-12.log` | 12/12 PASS, **md5-identical** to `gate_matrix_moge_vk0011_final_2026-12-12.log` |

## 3. The corrected two-sided attribution

One iteration per side. ggml = fastest of the 4 steady blocks; torch = the
single profiled iteration of the official CPU arm (24 threads, mkldnn).

| family | nodes | ggml ms | torch op(s) | torch ms | gap |
|---|---|---|---|---|---|
| conv family = IM2COL + conv-path GEMM | 74 + 65 | **842.11** | `mkldnn_convolution` 422.07 + `_convolution` 30.49 | **452.56** | **+389.55** |
| linears (encoder + patch-embed/head) | 144 + 12 | **1027.14** | `addmm` 786.90 + `linear` 1.81 | **788.71** | **+238.43** |
| ADD | 368 | 166.40 | `add` | 28.14 | **+138.26** |
| CONV_TRANSPOSE_2D | 12 | 170.50 | measured (`torch_convt_shapes`) | 56.47 | **+114.03** |
| UNARY (gelu/relu) | 56 | 108.52 | `gelu` 16.94 + `clamp_min` 6.00 | 22.94 | **+85.58** |
| PAD | 46 | 47.52 | `replication_pad2d` | 27.15 | +20.37 |
| MUL | 100 | 15.06 | `mul` | 4.68 | +10.38 |
| UPSCALE | 7 | 29.52 | `upsample_bilinear2d` | 21.92 | +7.59 |
| FLASH_ATTN_EXT | 24 | 226.65 | `_scaled_dot_product_flash_attention_for_cpu` | 234.14 | −7.49 |
| NORM | 52 | 11.41 | `native_layer_norm` 4.27 + `linalg_vector_norm` 18.99 | 23.26 | −11.85 |
| CONT | 87 | 13.22 | `copy_` | 32.81 | −19.59 |
| CONCAT | 2 | 0.96 | `cat` | 1.85 | −0.89 |
| **TOTAL** | **1052** | **2659.54** | | **1647.20** | |

Sum of the mapped gaps ≈ **+964 ms** against a same-session end-to-end gap of
**+904 ms** (ggml inference 2662.82 vs torch wall 1758.62) and a matched-3-arm
gap of **+804.28 ms** (2555.22 vs 1750.94, different session). The ~60 ms
difference is torch's own self-sum-vs-wall gap (111.4 ms) and the protocol
differences between a profiled iteration and a steady-state block; it is **not**
attributed to any family and is not guessed.

### 3.1 The five levers, ranked by measured headroom

1. **conv family +389.55 ms.** ggml pays `IM2COL` **378.44 ms** plus a
   conv-path GEMM **463.67 ms** where torch pays one `mkldnn_convolution`. The
   im2col materialisation is pure overhead: the biggest row is
   `f32[3,3] x f32[594,594,64]`, 4 nodes at **31.85 ms/node** writing
   {576,592,592} F32 = **807 MB each** at ~25 GB/s, and the following GEMM
   reads those 807 MB back at ~41 GB/s. Both are at DRAM bandwidth, so the
   kernel is not the problem — the *materialisation* is. A chunked conv (im2col
   into an L2-sized buffer, GEMM, next chunk) is the candidate; it is NOT
   implemented or measured this round.
2. **linears +238.43 ms.** The encoder linears run at **825.3 / 861.4 /
   906.6 GFLOP/s** on the real graph (qkv/proj 96 x 3335.4 us, fc1 24 x
   12676.2 us, fc2 24 x 13925.5 us), i.e. **at the tinyBLAS roofline** for a box
   with no AVX-512. No headroom in the kernel; torch's MKL reaches ~1066.
3. **ADD +138.26 ms.** 368 ADD nodes; 172 of them are `{1024,1370}+{1024,1}`
   bias adds at 91 us/node. torch fuses bias into `addmm` / mkldnn, so its
   `add` is only 28.14 ms. Fusing the bias into the GEMM/conv epilogue on CPU
   is the candidate (the Vulkan side already measured that ADD is at 0.90x of
   its bandwidth ceiling — the CPU numbers are a different question).
4. **CONV_TRANSPOSE_2D +114.03 ms.** Two-sided microbench on the same shapes:
   ggml **152.36 ms** vs torch **56.47 ms** = **2.70x** (per shape 3.50x /
   1.88x / 3.98x). ggml's CPU kernel permutes the kernel and the source
   **serially on thread 0**, memsets dst, then does a per-(Cout, pixel, kpos)
   `vec_dot` with a strided scatter-add — 199 GFLOP/s against ~800 for its own
   GEMMs. patch 0007 already does this shape on CUDA as 4 cuBLAS GEMMs + a
   phase scatter; a CPU equivalent is the candidate.
5. **UNARY +85.58 ms.** 24 `GELU_ERF` on {4096,1370} at 3.16 ms/node plus 10
   relu rows; torch's gelu is 16.94 ms for the same 24 calls.

### 3.2 Where ggml is AHEAD (kept, not hidden)

`CONT` −19.59 ms, `NORM` −11.85 ms, `FLASH_ATTN_EXT` −7.49 ms,
`CONCAT` −0.89 ms.

## 4. Superseded numbers (kept, with the reason)

| superseded claim (vk0011, 2026-12-11) | why it was wrong | replacement |
|---|---|---|
| "CPU conv path 256 ms" | derived from a microbench sum (F32 x F32) plus perf symbols; the real graph's conv family is im2col + GEMM and both are DRAM-bound | **+389.55 ms**, per node on the real graph (`cpu_two_sided_attribution_moge3_2026-12-12.txt`) |
| "encoder GEMM 153 ms" | the same microbench-vs-graph mismatch | **+238.43 ms** (encoder linears 991.12 + patch-embed/head 36.02 vs addmm 788.71) |
| "GELU_ERF 6.5 ms" | compared only the fc1 gelu row (23.51 vs 17.02) and ignored the relu rows | **UNARY +85.58 ms** (108.52 vs gelu 16.94 + clamp_min 6.00) |
| perf: `CONV_TRANSPOSE_2D` 10.8 ms | perf attributes to SYMBOLS; ggml's CPU conv_transpose runs no GEMM symbol, so its time was filed elsewhere | **170.50 ms** per block (152.36 ms as per-node mins) |
| "the CPU gap is attributed" (conv 256 + encoder 153 + gelu 6.5 = 415 of 804 ms) | 389 ms of the gap was never assigned to anything | every family is now mapped; the mapped gaps sum to ~+964 ms against a same-session +904 ms |

## 5. New AGENTS.md pitfalls

- **#67** — a symbol-level profiler (`perf`) can make an entire op family
  invisible: ggml's CPU `CONV_TRANSPOSE_2D` measured 10.8 ms in perf and
  170.50 ms with a per-node logger, because it runs no GEMM symbol. When a
  family is missing from a symbol profile, suspect the profiler, not the model.
- **#68** — a per-node MIN over several iterations sums to less than any single
  iteration (2392.64 ms vs the fastest block's 2659.54 ms, ~11% low), because
  each node's minimum comes from a different iteration. Use one iteration per
  side when comparing against another implementation's single profiled run.
- **#69** — aggregating a per-node profile by **dst shape** hides the operand
  shapes: the 120 MUL_MAT nodes with dst (1024,1370) are 96 x src0{1024,1024}
  and 24 x src0{4096,1024} (a 4x FLOP difference), and the conv path has the
  src0/src1 roles **inverted** relative to the linears. Join the profile with
  the dot graph by node index (the dot label's leading integer IS the node
  index) and classify by src shapes.
