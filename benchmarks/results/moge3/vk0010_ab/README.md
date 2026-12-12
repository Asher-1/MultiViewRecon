# 2026-12-10b/c — Vulkan F16-native staging (+FP32 accumulate) and CPU im2col row-split

Round 2 of the moge2/moge3 gap work. Both gaps named in the brief were attacked
root-cause first: every candidate lever went through an independent microbench
on shapes read back from `vggt-cli --dot /tmp/moge3_post0009.dot` and the
perf-logger rows of `../vk_profile_moge3_post0009_2026-12-10.txt` BEFORE any
graph was touched. A profile share was treated as a hypothesis throughout.

**Everything below was re-measured on the FINAL binaries (`-10c` files).** The
first pass of this round shipped a CPU im2col before/after pair that could not
be reproduced from any landed log, because patch 0010 had no control arm and the
two sides were measured on two different binaries. That is corrected here: patch
0010 now carries `MAPGGML_NO_CPU_IM2COL_ROWSPLIT`, and both the microbench and
the end-to-end A/B run as a SAME-BINARY, ALTERNATING, in-process two-arm
comparison. The superseded numbers are listed in §7 so the correction is
auditable rather than silent.

## 0. Verdict table

| lever | microbench | end-to-end A/B | shipped |
|---|---|---|---|
| **F** Vulkan F16-native encoder linears (with FP32 accumulate) | CONFIRMED 1.36-1.38x, win 3.342-3.435 ms | **CONFIRMED 1.025x / 1.029x** | ✅ |
| **F'** same WITHOUT the FP32 accumulate | — | 1.108x / 1.110x but **gate FAIL 4 metrics** | ❌ (pitfall #60) |
| **J** explicit `ggml_cast` of flash K/V to F16 | CONFIRMED 1.172-1.186x, bit-exact | **FALSIFIED, median +0.040 ms** | ❌ reverted (pitfall #59) |
| **G** ADD bias-fusion headroom (221 x {1024,1370}) | **FALSIFIED** 0.90x / 0.98-0.99x of ceiling | — | ❌ not attempted |
| **I** IM2COL 1x1 convs (28 nodes round 1 missed) | **FALSIFIED** 1.01-1.03x | — | ❌ not attempted |
| **CPU im2col row-split** (ggml patch 0010) | CONFIRMED 372.37-392.38 -> 280.09-286.02 ms (1.30-1.39x) | CONFIRMED **1.041x / 1.050x** | ✅ |

## 1. Files

| file | what |
|---|---|
| `vk_ops_microbench_prod_2026-12-10c.txt` | sections A-J, **5 rounds, PRODUCTION backend options** (`GGML_VK_DISABLE_COOPMAT2=1` -> `matrix cores: KHR_coopmat`, device line echoed by `main()`), final libs |
| `cpu_im2col_rowsplit_ab_2026-12-10c.txt` | `tests/cpu_ops_bench.cpp` section C as a **SAME-PROCESS** two-arm A/B on `MAPGGML_NO_CPU_IM2COL_ROWSPLIT`, 3 process rounds, plus a byte-level dst comparison |
| `cpu_linear_ggml_vs_torch_2026-12-10c.txt` | `tests/cpu_ops_bench.cpp` A/B/D vs `tests/torch_cpu_linear_bench.py`, 3 rounds, arms alternating |
| `ab_vulkan_3arm_2026-12-10c.txt` | 3 arms x 3 alternating rounds + CUDA cross-check, both models, final binaries |
| `ab_cpu_rowsplit_2026-12-10c.txt` | end-to-end CPU A/B for patch 0010, same binary, alternating, 3 rounds |
| `cpu_matched_torch_vs_cpp_2026-12-10c.txt` | official torch CPU vs cpp CPU with a **MATCHED** protocol (warmup 5 / repeats 10 on BOTH sides, alternating) |
| `interleaved_torch_vs_cpp_2026-12-10c.txt` | same-load INTERLEAVED torch CUDA / cpp CUDA / cpp Vulkan, 3 rounds |
| `torch_cpu_moge{2,3}_2026-12-10c.json` | the raw torch CPU jsons behind the matched run |
| `run_ab.sh`, `run_cpu_ab.sh`, `run_cpu_matched.sh`, `run_interleaved.sh` | the harnesses, verbatim |
| `../gate_matrix_moge_vk0010_2026-12-10.log` | 12/12 PASS, pre-patch-0010 (Vulkan F16 lever already in) |
| `../gate_matrix_moge_vk0010_final_2026-12-10.log` | 12/12 PASS, post-patch-0010 |
| `../gate_matrix_moge_vk0010c_final_2026-12-10.log` | 12/12 PASS on the **FINAL** binaries (patch 0010 + its control arm). `diff` against EITHER of the two lines above is **0 lines** |

## 2. The two shipped changes

### 2.1 Vulkan F16-native encoder linears + FP32 accumulate (builder only)

Root cause of the Vulkan/CUDA gap: `stage_weights()` gated `f16_native_prefixes()`
on `be.name.rfind("CUDA", 0) == 0`, so on Vulkan all 147 GGUF-F16 linears were
widened to F32 and ran `mul_mat_f32_f32`, while CUDA ran `h16816gemm`. Those 149
mul_mats are **16835.9 us of the 52902.8 us profile total (31.8%)**.

Microbench section F (5 rounds, production KHR_coopmat, PER-OP times from
`n_rep` independent copies per graph, weight filled fp16-rounded in BOTH arms so
the two arms see identical numbers):

| shape | cnt | F32 w | F16 w | ratio |
|---|---|---|---|---|
| qkv/proj 1024x1024 | 96 | 0.044 ms | 0.032 ms | 1.41x |
| fc1 4096->1024 | 24 | 0.205 ms | 0.162 ms | 1.27x |
| fc2 1024->4096 | 24 | 0.123 ms | 0.080 ms | 1.54x |
| neck 1024x1369 | 4 | 0.047 ms | 0.034 ms | 1.40x |
| patch 588x1369 | 1 | 0.151 ms | 0.137 ms | 1.10x |
| **weighted (5 rounds)** | | **12.495-12.634 ms** | **9.147-9.256 ms** | **1.36-1.38x** |

**The first attempt shipped a 2-cell gate FAIL.** ggml-vulkan's shader generator
emits `ACC_TYPE=float` by default, which makes it easy to assume FP32
accumulation — but the RUNTIME selects the variant in
`ggml_vk_get_mul_mat_mat_f16acc()`, which for `src0 == F16` returns
`prec == GGML_PREC_DEFAULT && device->fp16 && !(coopmat_support && !coopmat_acc_f16_support)`
= **true** on this box. The FP16-accumulate arm failed four metrics on
moge3 f16 Vulkan:

| metric | FP16 acc | FP32 acc (shipped) | threshold |
|---|---|---|---|
| local_points med_rel | 0.00240 FAIL | 0.00044 | < 0.0017 |
| mask disagree | 0.000205 FAIL | 0.000142 | < 0.00017 |
| intrinsics fx | 0.001433 FAIL | 0.000075 | < 0.0005 |
| normal med_rel | 0.00080 FAIL | 0.00026 | < 0.00032 |

The fix is the public API `ggml_prec_set_acc(r, GGML_PREC_F32)` on the encoder
linears (`vk_f16_acc32()` hook, MoGe opts in, `MAPGGML_NO_VK_F16_ACC32` is the
control arm). With it the Vulkan gate cells are **digit-for-digit identical to
the F32-weight run** — the lever is bit-exact, because GGUF-F16 weights widen to
F32 losslessly and F16 operands with FP32 accumulation compute the same values.

The speed cost of FP32 accumulation is real and measured end to end
(`ab_vulkan_3arm_2026-12-10c.txt`, min over 3 alternating rounds):

| arm | moge3 f16 Vulkan | moge2 f16 Vulkan |
|---|---|---|
| OFF (pre-round behaviour) | 47.64 ms | 41.62 ms |
| F16 weights, **FP16** accumulate (gate FAIL) | 43.01 ms (1.108x) | 37.51 ms (1.110x) |
| **ALL-ON: F16 weights + FP32 accumulate (shipped)** | **46.49 ms (1.025x)** | **40.45 ms (1.029x)** |
| CUDA (unchanged, cross-check) | 39.11 ms | 33.54 ms |

So the gate-mandated FP32 accumulate gives back 3.48 ms (moge3) / 2.94 ms
(moge2) of the 4.63 / 4.11 ms the F16 weights win. That is the single largest
identified reason Vulkan is not at CUDA parity, and it is not a free choice —
the FP16-accumulate arm is the one that fails the gate.

### 2.2 ggml patch `0010-ggml-generic-cpu-im2col-row-split`

`src/ggml-cpu/ops.cpp` is touched by no other patch in the stack.
`ggml_compute_forward_im2col_f32/_f16` parallelised over **IC**
(`for (iic = ith; iic < IC; iic += nth)`) while leaving the in/ioh/iow nests
serial, so every thread walked the whole `N*OH*OW` space (outer-loop overhead
paid `nth` times) and wrote at `dst_data + iic*(KH*KW)` — `nth` runs only
`KH*KW*4` bytes apart, i.e. false sharing.

`tests/cpu_ops_bench.cpp` section C, 32 threads, real ConvStack shapes, **same
process, arms alternating, 3 process rounds**
(`cpu_im2col_rowsplit_ab_2026-12-10c.txt`):

| shape | cnt | OFF ms (3 rounds) | ON ms (3 rounds) | ratio |
|---|---|---|---|---|
| lvl0 592 | 4 | 46.22 / 43.58 / 48.15 | 28.68 / 28.10 / 27.98 | 1.61 / 1.55 / 1.72x |
| lvl1 296 | 14 | 8.40 / 9.58 / 9.22 | 7.12 / 7.08 / 7.29 | 1.18 / 1.35 / 1.26x |
| lvl2 148 | 14 | 3.94 / 4.19 / 3.99 | 3.77 / 3.52 / 3.53 | 1.04 / 1.19 / 1.13x |
| lvl3 74 | 14 | 1.05 / 1.05 / 1.05 | **1.34 / 1.38 / 1.34** | **0.78 / 0.76 / 0.79x SLOWER** |
| **weighted** | | **372.37 / 381.81 / 392.38** | **286.02 / 280.09 / 282.15** | **1.30 / 1.36 / 1.39x** |

The lvl3 regression is real and is reported, not averaged away: with OH=74 and
nth=32 each thread gets 2-3 rows, so the split granularity costs more than the
contiguous-slice benefit. **Bit-exact, measured not argued**: the dst bytes of
the two arms are compared inside the bench and are IDENTICAL on all four shapes
in all three process rounds. Confirmed at MODEL level too — the 12/12 gate log
is byte-identical before and after.

End to end, same binary, arms alternating, warmup 3 / repeats 12
(`ab_cpu_rowsplit_2026-12-10c.txt`):

| model | OFF per round | ON per round | ratio |
|---|---|---|---|
| moge2 | 2399.78 / 2405.36 / 2411.37 | 2305.01 / 2306.23 / 2304.70 | **1.041x** |
| moge3 | 2698.54 / 2714.97 / 2725.68 | 2576.83 / 2573.12 / 2568.85 | **1.050x** |

The two measurements reconcile: the microbench's weighted delta is 86-110 ms and
moge2's end-to-end delta is 95-107 ms. moge3's is larger (122-157 ms) because
its normal head adds im2col nodes beyond the 4/14/14/14 the microbench weights.

`bash scripts/verify_ggml_patch_stack.sh` -> `RESULT: PASS`, **10/10 applied,
zero skipped**, byte-identical, back to pristine HEAD.

## 3. The falsified levers (recorded, not buried)

### 3.1 J — explicit `ggml_cast` of flash K/V to F16

ggml-vulkan's flash path converts F32 K/V to F16 internally, so casting them
explicitly is bit-identical and only changes which kernel does the conversion.
**Two per-op views said yes, the end-to-end A/B said no.**

- microbench section J (5 rounds, production KHR_coopmat, whole cast+flash chain
  in one graph): 4.808-4.853 -> 4.085-4.103 ms = **1.172-1.186x**, win
  0.705-0.760 ms, max rel **0.00e+00** on every round;
- `GGML_VK_PERF_LOGGER`: FLASH_ATTN_EXT 24 x 225.724 -> 24 x 189.952 us =
  **-858.5 us**;
- 5-round alternating end-to-end A/B: per-round delta +0.07 / -0.03 / +0.04 /
  +0.07 / -0.11 ms, **median +0.040 ms** — nothing outside the 0.1 ms
  round-to-round noise.

Reverted. The mechanism: the perf logger syncs every node, which destroys the
command-buffer overlap the production path has, so removing 858 us of GPU-busy
time can free no wall-clock time at all; a microbench with N independent copies
in one graph has the same blind spot from the other side. AGENTS.md pitfall #59.

### 3.2 G — ADD bias-fusion headroom

221 of the 368 ADD nodes are `{1024,1370}` (2R+1W = 16.8 MB). Measured per-op
with independent leaves, they run at **856.4-859.8 GB/s = 0.90x** of the
947.1-950.2 GB/s measured ceiling; the `{4096,1370}` row is at 927.0-936.1 GB/s
= 0.98-0.99x. There is no bandwidth headroom, so no bias-fusion lever was
attempted. (An earlier shared-leaf version of this bench reported 2259 GB/s =
2.38x the ceiling — a measurement artefact, see the independent-leaf note in
`tests/vk_ops_bench.cpp`.)

### 3.3 I — the 28 IM2COL nodes round 1 did not cover

The 1x1 convs and the patch-embed shape are **already F16 dst** in production
(the round-1 F16-im2col lever covers them), so F32 vs F16 measures 1.01-1.03x
weighted over those 27 nodes (1.275-1.292 -> 1.254-1.260 ms, win 0.017-0.037 ms
of the 8195 us IM2COL total). No lever.

## 4. Speed vs official torch — same-load INTERLEAVED, 3 rounds

`torch CUDA` / `cpp CUDA` / `cpp Vulkan` alternate inside one loop, min-of-30 each
(`interleaved_torch_vs_cpp_2026-12-10c.txt`):

| model | torch CUDA | cpp CUDA f16 | cpp Vulkan f16 | Vulkan/CUDA |
|---|---|---|---|---|
| moge3 | 52.89 ms | **39.10 ms (1.353x)** | **46.44 ms (1.139x)** | 1.188x (was 1.244x) |
| moge2 | 49.62 ms | **33.50 ms (1.481x)** | **40.49 ms (1.225x)** | 1.209x (was 1.253x) |

CPU, with a **MATCHED** protocol — warmup 5 / repeats 10 on BOTH sides and the
two arms alternating (`cpu_matched_torch_vs_cpp_2026-12-10c.txt`):

| model | torch CPU | cpp CPU f16 | ratio |
|---|---|---|---|
| moge3 | 1713.78 ms | 2586.50 ms | 0.663x (was 0.612x) |
| moge2 | 1544.55 ms | 2306.78 ms | 0.670x (was 0.615x) |

The previous CPU ratios divided a 10-rep torch min by a 30-rep cpp min, which the
moge2 report itself flags as invalid ("more repeats make a GPU min better but a
CPU min worse"). `run_cpu_matched.sh` fixes it.

**The CPU gap is NOT the GEMMs.** `cpu_linear_ggml_vs_torch_2026-12-10c.txt`
measures both sides on the same four shapes with the same protocol, 3 rounds:

| side | weighted ms (3 rounds) |
|---|---|
| ggml-cpu F32 weights (what the CPU backend runs) | 930.82 / 943.19 / 947.63 |
| ggml-cpu q8_0 weights (not shipped on CPU) | 776.32 / 789.58 / 790.19 |
| torch CPU fp32 | 1159.30 / 1233.04 / 1283.91 |

ggml-cpu is **1.22-1.38x FASTER** on the weighted set, driven by the 96-node
`1024x1024` shape where it is 2.3-2.5x faster (3.03-3.09 ms vs 7.12-7.53 ms).
The result is not uniform and is reported as such: on `fc1 4096->1024` torch is
FASTER (9.00-10.93 ms vs ggml's 13.56-13.97 ms). The ggml-cpu SGEMM roofline on
this box is 846.3-866.7 GFLOP/s.

## 5. Same-session absolute table (30 reps / warmup 5, both sides)

| model | backend | quant | min | p50 |
|---|---|---|---|---|
| moge3 | CUDA | f16 / q8_0 | 39.07 / 36.58 | 39.65 / 36.89 |
| moge3 | Vulkan | f16 / q8_0 | 46.51 / 45.51 | 46.84 / 45.77 |
| moge3 | CPU | f16 / q8_0 | 2592.10 / 2596.60 | 2614.73 / 2618.02 |
| moge2 | CUDA | f16 / q8_0 | 33.66 / 31.15 | 34.29 / 31.69 |
| moge2 | Vulkan | f16 / q8_0 | 40.58 / 39.56 | 41.09 / 40.08 |
| moge2 | CPU | f16 / q8_0 | 2305.32 / 2304.24 | 2327.07 / 2330.44 |

(`benchmarks/results/moge{2,3}/latency_*_518x518x1_*.json`)

## 6. Binary identity

All three build dirs were rebuilt after every source edit. At the final state
(23:1x): `third_party/ggml/src/ggml-cpu/ops.cpp` mtime 22:53:29 <
`build-{cpu,cuda,vulkan}/lib/libggml-cpu.so.0.24.0` and `bin/vggt-cli` mtime
22:54:02-22:54:03; `strings lib/libggml-cpu.so.0.24.0 | grep -c
MAPGGML_NO_CPU_IM2COL_ROWSPLIT` is **1** in all three (it lives in the ggml-cpu
shared object, not in `vggt-cli` — a `strings bin/vggt-cli` check returns 0 and
proves nothing). `MAPGGML_NO_VK_FLASH_KV_F16` is **0** in all three, which is
the proof the reverted K/V lever really is out of the binaries.

## 7. Corrected (superseded) numbers

The first pass of this round quoted these; none of them can be reproduced from a
landed log and all are replaced by the `-10c` measurements above:

| superseded claim | why it was wrong | replacement |
|---|---|---|
| CPU im2col `421.40 -> 294.98 ms (1.43x)` | two different binaries, no control arm; the "after" value matches none of the landed rounds (321.74 / 324.54 / 286.18) | `372.37-392.38 -> 280.09-286.02 ms (1.30-1.39x)`, same process |
| per-shape `lvl0 49.66 -> 27.94`, `lvl1 10.16 -> 6.99`, `lvl2 4.71 -> 4.73` | same | see the §2.2 table |
| CPU e2e `2653.6 -> 2591.7` (moge3), `2342.0 -> 2318.7` (moge2) | cross-binary, cross-session | `1.050x` / `1.041x` same-binary alternating |
| torch CPU linear `1302.49 ms`, "ggml 1.42x faster" | ad-hoc inline snippet, never landed | `1159.30-1283.91 ms`, ggml `1.22-1.38x` faster, landed script |
| CPU ratio `0.645x / 0.670x` | torch 10 reps vs cpp 30 reps | `0.663x / 0.670x`, matched protocol |

AGENTS.md pitfall #62 records the general lesson.
