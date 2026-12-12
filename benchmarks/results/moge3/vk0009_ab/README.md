# 2026-12-10 — three Vulkan levers + two builder fixes, microbenched then shipped

All three candidate levers from the post-0008 profile were first measured with
`tests/vk_ops_bench.cpp` (a NEW tests-only microbench, no ggml patch) on the
REAL shapes recovered from `vggt-cli --dot /tmp/moge3.dot`, then implemented.
A profile share is a hypothesis, not a lever (AGENTS.md pitfall #50).

## 0. Read this first — two corrections to the first archived version

**(a) The first gate + A/B of this round were measured on the WRONG binaries.**
`src/vggt_graph.cpp` was last edited at 19:48:40, but `build-vulkan` /
`build-cpu` had been linked at 19:45 / 19:46 and `build-cuda` at 19:48:56. The
19:47 gate log therefore ran a MIX of binaries, and the 19:58 end-to-end A/B ran
on a Vulkan binary that did **not** contain two of the four shipped changes (the
conv-tail `reshape_4d` and the dropped pad `ggml_cont`). What exposed it:

```
strings build-cpu/bin/vggt-cli    | grep -c MAPGGML_NO_CONV_TAIL_RESHAPE   -> 0
strings build-vulkan/bin/vggt-cli | grep -c MAPGGML_NO_CONV_TAIL_RESHAPE   -> 0
strings build-cuda/bin/vggt-cli   | grep -c MAPGGML_NO_CONV_TAIL_RESHAPE   -> 1
```

Mtimes alone would not have caught it. Everything below was re-measured after
rebuilding all three build dirs from the final source (object mtime > source
mtime, all four control-arm names present in all three binaries). The two
builder fixes turned out to be worth a further **1.039x on Vulkan** that the
first record had never measured: the round's headline 1.275x is really **1.326x**
(moge3) / **1.274x** (moge2).

**(b) The CONCAT ratio was published twice from single runs, and the two
disagreed** — 3.74x in the source comment, 3.11x in the archived record. The
ten rounds archived HERE give **3.11x-3.63x (median 3.52x)**; the 3.74x draw
(chain 8.273 / pad 2.209 ms) is in NO log in this directory, so it is not
quotable. The spread is a real bimodality (L2 residency), not noise. See §2B.

**(c) The conv microbench was run on a backend configuration production never
uses.** `tests/vk_ops_bench.cpp` calls `ggml_backend_vk_init(0)` directly, so it
does NOT inherit `BackendOptions::vk_coopmat2 = false`, which `setenv`s
`GGML_VK_DISABLE_COOPMAT2` in `src/backend.cpp`. The bench therefore ran
**NV_coopmat2** and reported the F16-im2col conv at 2.20-2.24x and BIT-EXACT;
production runs **KHR_coopmat**, where the same bench gives **1.49-1.53x and NOT
bit-exact**. The copy-only sections (CONCAT / CONT / im2col-alone) are unaffected
because they never reach a GEMM. See §2E and §3; AGENTS.md pitfall #58.

## 1. Files

| file | what |
|---|---|
| `vk_ops_microbench_prod_2026-12-10.txt` | sections A-E, 6 rounds, **PRODUCTION backend options** (`GGML_VK_DISABLE_COOPMAT2=1`) — the authoritative microbench |
| `vk_ops_microbench_final_2026-12-10.txt` | sections A-E, 3 rounds, FINAL binary, but NV_coopmat2 — superseded for section E |
| `vk_ops_microbench_2026-12-10.txt` | the first (single-round) run — superseded, kept as evidence |
| `ab_moge3_vulkan_4arm_2026-12-10.txt` | 4-arm same-binary A/B, 3 alternating rounds, Vulkan |
| `ab_moge2_vulkan_4arm_2026-12-10.txt` | same, moge2 |
| `ab_moge3_cuda_4arm_2026-12-10.txt` | same harness on CUDA (shows the F16-im2col knob is Vulkan-only) |
| `ab_moge2_cuda_4arm_2026-12-10.txt` | same, moge2 |
| `interleaved_moge3_torch_vs_cpp_2026-12-10.txt` | same-load INTERLEAVED torch vs cpp, 3 rounds |
| `interleaved_moge2_torch_vs_cpp_2026-12-10.txt` | same, moge2 |
| `vk_latency_ab_2026-12-10.txt` | the FIRST A/B (pre-correction binary) — superseded |
| `../../gate_matrix_moge_vk0009_final_2026-12-10.log` | 12/12 PASS, final binaries, thresholds untouched |
| `../../gate_matrix_moge_vk0009_reverify_2026-12-10.log` | the SAME matrix re-run after the 21:06 comment-only source edit + full three-dir rebuild; `diff` against the line above is **0 lines** and all three `vggt-cli` md5s are unchanged, so every number in this directory still describes the current binaries |
| `../gate_matrix_moge3_2026-12-10b.txt` | the same run, moge3 only (6/6) — what the charts read |
| `../../moge2/gate_matrix_moge2_2026-12-10b.txt` | the same run, moge2 only (6/6) |

## 2. Verdicts (all three CONFIRMED, none falsified)

### A — device ceiling
`ggml_add` over 807 MB, 2R+1W, readback guard: **921.3-925.7 GB/s** over the 9
archived rounds.

### B — CONCAT: the pad chain vs ONE `ggml_pad_ext`
The chain is 4 edge conts + 4 full-tensor concats + an outer `ggml_cont`; a
single pad kernel moves the same dst bytes. The border VALUE differs (zero vs
replicate) but the TRAFFIC is identical, so the ratio bounds what a replicate
shader can win.

| shape | chain | chain-nocont | pad_ext | chain/pad | traffic |
|---|---|---|---|---|---|
| 592x592x64 (x4) | 1.015-1.022 ms | 0.817-0.836 ms | 0.208-0.241 ms | 4.24-4.91x | 180 MB, 748-868 GB/s |
| 296x296x64 (x14) | 0.154-0.162 ms | 0.128-0.143 ms | **0.034-0.060 ms** | 2.71-4.72x | 45 MB, **754-1318 GB/s** |
| 148x148x128 (x14) | 0.084-0.086 ms | 0.077-0.078 ms | 0.032-0.034 ms | 2.55-2.72x | 23 MB, 677-719 GB/s |
| 74x74x256 (x14) | 0.061-0.063 ms | 0.056-0.063 ms | 0.032-0.040 ms | 1.59-1.96x | 12 MB, 344-375 GB/s |
| **weighted (10 archived rounds)** | **8.24-8.41 ms** | 6.93-7.18 ms | **2.28-2.70 ms** | **3.11-3.63x** | |

**The pad arm is BIMODAL, and that is the whole story of the 3.11x / 3.74x
disagreement.** The 296x296x64 shape moves 45 MB, which FITS the 4090's 72 MB
L2, so it lands anywhere between 0.034 ms (1318 GB/s) and 0.060 ms (754 GB/s)
depending on cache residency. 1318 GB/s is ABOVE the measured 921.3-925.7 GB/s
DRAM ceiling and is only reachable from L2 — which is also how you tell this
apart from the "the graph did not run" failure of pitfall #53b: here the OTHER
shapes keep their times and only the cache-resident one jumps. The 3.74x draw
is NOT in any log in this directory; the 3.11x low end IS, twice, so both ends
of the archived 3.11x-3.63x range are reproducible.

The shapes with no bandwidth headroom are reported as such: 592x592x64 is
DRAM-bound at 748-868 GB/s against the 921.3-925.7 GB/s ceiling, and the two
smallest shapes sit on the ~0.032 ms per-graph floor — their win is dispatch
reduction only, not bandwidth. The outer `ggml_cont` costs 1.15-1.41 ms
(median 1.32) on its own.

### C — CONT: `cont(permute(r,0,1,3,2))` vs `reshape_4d`
For S == 1 (moge is monocular, the builder hard-fails S != 1) the permute only
swaps a size-1 axis with the channel axis, so the permuted view's FLAT layout
already equals the cont's output. **memcmp IDENTICAL on all five real shapes on
every one of 6 rounds**, 0.51-0.74 ms weighted win. Only the 592x592x32 row is
above the ~0.032 ms per-graph floor (0.088-0.117 vs 0.031-0.046 ms); the other
four are indistinguishable from it, which is why the honest number is the
measured win and not the 1153.8 MB the conts move.

### D — IM2COL: F32 dst (Vulkan today) vs F16 dst
| shape | f32 | f16 | ratio |
|---|---|---|---|
| lvl0 592 | 1.172-1.190 ms | 0.676-0.706 ms | 1.68-1.75x |
| lvl1 296 | 0.314-0.326 ms | 0.201-0.209 ms | 1.53-1.56x |
| lvl2 148 | 0.173-0.179 ms | 0.096-0.123 ms | 1.46-1.80x |
| lvl3 74 | 0.063-0.088 ms | 0.060-0.064 ms | 1.00-1.47x (at the floor) |
| **weighted (10 archived rounds)** | **12.39-12.81 ms** | **7.96-8.16 ms** | **1.54-1.61x** |

### E — the whole conv, because D alone is not a lever
The F16 dst also changes the GEMM's src0 dtype, so the conv could get slower
overall. It does not (6 rounds, **PRODUCTION** backend options):

| arm | weighted | vs f32 | bit-exact |
|---|---|---|---|
| F32 im2col + F32 w (Vulkan before) | 23.97-24.25 ms | — | — |
| F16 im2col + F32 w | 15.90-16.06 ms | **1.49-1.53x** | **NO** |
| F16 im2col + F16 w (CUDA parity) | 15.91-16.41 ms | 1.48-1.52x | NO |

F16 weights are a WASH here (15.91-16.41 vs 15.90-16.06 ms — the ranges overlap
on every round), so the shipped change keeps the weights F32 on Vulkan as the
default, not as a speed decision.

**This section was measured twice and the first one was on the wrong backend
configuration.** The bench inits the Vulkan backend itself, so it ran
NV_coopmat2 and reported 31.31-32.04 -> 14.03-14.52 ms = **2.20-2.24x, bit-exact
YES/YES** — a shader path production never runs. Re-run with
`GGML_VK_DISABLE_COOPMAT2=1` (production, KHR_coopmat) the same bench gives the
table above. The device line every run prints is the tell: `matrix cores:
NV_coopmat2` vs `KHR_coopmat`. The end-to-end A/B arbitrates: +F16IM is 8.31 ms
on moge3, matching the production bench's 7.90-8.36 ms win and NOT the
NV_coopmat2 bench's 17.5 ms. Raw: `vk_ops_microbench_final_2026-12-10.txt`
(NV_coopmat2, superseded) and `vk_ops_microbench_prod_2026-12-10.txt`
(production).

## 3. Why the F16 im2col is NOT bit-exact in production

Under NV_coopmat2 the GEMM rounds src0 to F16 itself, so pre-rounding the im2col
dst is a numerical no-op and the conv output is bit-exact — that is what the
`is_f16_exact(out)` probe measured (`fp16_to_fp32(fp32_to_fp16(v)) == v` over the
mul_mat dst):

| shape | f16-exact | condition-scaled error |
|---|---|---|
| 1x1x1024 (vec path) | 0/1 | 4.1e-09 |
| 8x8x1024 | 0/64 | 8.8e-08 |
| 64x64x1024 | **4096/4096** | 4.8e-03 |
| 256x256x1024 | **256/256** | 3.0e-03 |
| 1369x1024x1024 | **272/272** | 4.2e-03 |
| 350464x32x576 (conv) | **512/512** | 2.5e-03 |

**That table describes NV_coopmat2, which production does not run.** Under the
production KHR_coopmat path the conv output is NOT bit-exact (section E:
`bit-exact NO/NO` on every shape, every round), and the gate agrees — the Vulkan
cells MOVED (moge3 f16 fx 0.000328 -> 0.000075, depth 0.00019 -> 0.00039), which
a bit-exact conv cannot do. The change is still a good one: 12/12 passes with
the thresholds untouched, and the F16 im2col moves Vulkan's numerics toward
CUDA's, which already runs this conv in F16.

(Measurement trap worth recording: `ggml_mul_mat`'s dst ne is
`{a->ne[1], b->ne[1]}` = {m, n}, so the flat index of element (i, j) is
`j*m + i`, NOT `i*n + j`. A transposed reference index made every non-(0,0)
element look catastrophically wrong on BOTH backends — CPU and Vulkan agreed
with each other and disagreed with the reference, which is what exposed the
reference bug rather than a GEMM bug.)

## 4. What shipped

1. **`conv_2d_p16_moge` Vulkan F16 im2col** (builder-only, no patch).
   `MAPGGML_NO_VK_IM2COL_F16` is the same-binary control arm.
2. **`conv_2d_p16_moge` S==1 tail `reshape_4d`** instead of
   `cont(permute(...))` (builder-only). `MAPGGML_NO_CONV_TAIL_RESHAPE` control.
3. **Dropped the redundant `ggml_cont` on the pad output** (builder-only).
   `MAPGGML_KEEP_PAD_CONT` control.
4. **ggml patch `0009-ggml-generic-vk-pad-replicate`** — `pad.comp` now
   dispatches on `p.circular` as a MODE (0 zero / 1 circular / 2 replicate)
   instead of a bool, mirroring CUDA patch 0004. Before this, mode 2 would have
   silently taken the CIRCULAR branch. `bash scripts/verify_ggml_patch_stack.sh`
   -> `RESULT: PASS`, 9/9 applied, **zero skipped**, byte-identical, back to
   pristine HEAD. `pad_replicate_moge` now enables the single-kernel path on
   Vulkan as well as CUDA (`MAPGGML_NO_PADREP` control); CPU keeps the chain.

## 5. End-to-end A/B — 4 arms, same binary, 3 ALTERNATING rounds

Vulkan 518x518 S=1, `--timing --warmup 5 --repeats 30`, min-of-30:

| model | ALL-OFF | +F16IM | +F16IM+PAD | **ALL-ON** |
|---|---|---|---|---|
| moge3 f16 | 59.48 ms | 51.17 (1.162x) | 46.66 (1.275x) | **44.85 (1.326x)** |
| moge2 f16 | 50.82 ms | 44.62 (1.139x) | 41.15 (1.235x) | **39.89 (1.274x)** |

CUDA, same harness (the F16-im2col knob is Vulkan-only, so arm 2 must equal
arm 1 — it does, to 1.007x / 1.002x, which also shows the 1.035x an earlier run
reported for that arm was noise):

| model | ALL-OFF | +F16IM | +F16IM+PAD | **ALL-ON** |
|---|---|---|---|---|
| moge3 f16 | 43.12 ms | 42.84 (1.007x) | 38.33 (1.125x) | **36.44 (1.183x)** |
| moge2 f16 | 36.69 ms | 36.61 (1.002x) | 33.01 (1.111x) | **31.28 (1.173x)** |

The two builder fixes (arms 3 -> 4) are worth 1.039x / 1.047x on Vulkan and
1.052x / 1.047x on CUDA.

## 6. Bit-exactness of the two structural changes

`local_points / depth / mask / intrinsics / scale / normal` md5s, moge3 f16
Vulkan:

- dropping the pad `ggml_cont`: **6/6 IDENTICAL**
- pad-replicate ON vs `MAPGGML_NO_PADREP=1`: **6/6 IDENTICAL**
- `ggml_pad_ext_replicate` vs the concat chain, element-wise readback on
  74x74x256: **0 of 1478656 elements differ**

The F16 im2col is NOT bit-exact end-to-end (the GEMM is f16 for the big shapes
but genuinely f32 for the small ones), and it does not need to be — see §7.

## 7. Gate

`scripts/e2e_gate_matrix.sh "moge2 moge3" "f16 q8_0"` -> **12/12 PASS, 0 FAIL**,
thresholds untouched, on the FINAL binaries:
`../../gate_matrix_moge_vk0009_final_2026-12-10.log` (per-model:
`../gate_matrix_moge3_2026-12-10b.txt`, `../../moge2/gate_matrix_moge2_2026-12-10b.txt`).

The log is **byte-identical** to the 19:47 one that ran on the mixed binaries.
That is a stronger statement than the microbench memcmp: the conv-tail reshape
and the dropped pad cont are bit-exact at MODEL level on CPU, CUDA and Vulkan,
f16 and q8_0, for both models. The Vulkan cells moved only where the F16 im2col
moved them (moge3 f16 fx 0.000328 -> 0.000075, depth 0.00019 -> 0.00039;
moge2 f16 fx 0.000024 -> 0.000107, lp 0.00040 -> 0.00038) — the F16 im2col moves
Vulkan's numerics toward CUDA's, which already runs this conv in F16.

## 8. Speed vs official torch — same-load INTERLEAVED, 3 rounds

`torch CUDA` / `cpp CUDA f16` / `cpp Vulkan f16` alternate inside one loop, so a
co-tenant burst hits all three arms (AGENTS.md §6). min-of-30 each:

| model | torch CUDA | cpp CUDA f16 | cpp Vulkan f16 | Vulkan/CUDA |
|---|---|---|---|---|
| moge3 | 48.08 ms | **36.14 ms (1.330x)** | **44.95 ms (1.070x)** | 1.244x |
| moge2 | 45.00 ms | **31.65 ms (1.422x)** | **39.66 ms (1.135x)** | 1.253x |

Before this round the same comparison read Vulkan/CUDA 1.58x (moge3) / 1.56x
(moge2) and Vulkan vs official torch 0.81x / 0.89x. Both backends are now AHEAD
of the official pytorch-cuda arm on both models.

## 9. Same-session absolute table (all arms re-measured 2026-12-10, quiet box)

min / p50, warmup 5 / repeats 30 (torch CPU 3/10):

| model | backend | f16 | q8_0 |
|---|---|---|---|
| moge3 | CUDA | 36.52 / 39.16 | 33.35 / 35.46 |
| moge3 | Vulkan | 45.03 / 47.78 | 43.18 / 44.82 |
| moge3 | CPU | 2857.52 / 2906.90 | 2862.51 / 2897.67 |
| moge3 | torch CUDA | 47.69 / 50.27 | — |
| moge3 | torch CPU | 1748.86 / 1794.50 | — |
| moge2 | CUDA | 31.83 / 33.28 | 30.29 / 32.43 |
| moge2 | Vulkan | 39.83 / 41.80 | 37.37 / 40.93 |
| moge2 | CPU | 2533.48 / 2560.78 | 2532.47 / 2566.83 |
| moge2 | torch CUDA | 44.96 / 46.30 | — |
| moge2 | torch CPU | 1558.68 / 1595.93 | — |

The CPU rows are 0.61x (moge3) / 0.62x (moge2) against the official torch CPU
arm — the CPU backend has no tensor-core path and the two 12-10 Vulkan levers do
not touch it. The real-scene recon charts are NOT affected by this round: the
CUDA cells are bit-identical across it (§7), so the 17:15 recon figures stand.
