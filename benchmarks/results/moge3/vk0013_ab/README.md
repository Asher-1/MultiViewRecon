# 2026-12-12 — ggml patch 0013 (CPU conv_transpose k==s==2 as one tinyBLAS GEMM) + a repo cleanup

Continuation of the moge2/moge3 gap work. The previous round (vk0012) built the
per-node CPU logger and produced a complete two-sided attribution, naming five
levers by measured headroom. This round ships the one the previous round
recommended first — **CONV_TRANSPOSE_2D, +114.03 ms of measured gap** — and
starts by cleaning the repo, because the round could not be audited while 740 MB
of scratch and a dozen un-cited logs sat in `benchmarks/results/`.

---

## 0. Verdict

| item | result |
|---|---|
| ggml patch `0013-ggml-generic-cpu-convt-gemm` | **shipped** — CPU only, NOT bit-exact (rounding-level), gate 12/12 |
| patch stack | `RESULT: PASS`, **13/13 applied, zero skipped**, byte-identical, back to pristine HEAD |
| family microbench (same process, arms alternating) | **134.16 -> 41.95 ms = 3.20x** over the real 4/4/4 node counts; torch spends 56.47 ms on the same 12 calls |
| end-to-end CPU (same binary, 3 alternating rounds) | moge2 f16 **1.0407x** (2234.51 -> 2147.02 ms), moge3 f16 **1.0476x** (2484.13 -> 2371.29 ms) |
| gate | 12/12 PASS; vs the vk0012 baseline only last-digit CPU movement, **every `med_rel` unchanged**, CUDA / Vulkan cells byte-identical |
| the lever the previous round called "conv family +389.55 ms" | **not touched** (im2col materialisation), by the user's instruction |
| Vulkan gap | untouched (patch 0013 is CPU-only) |
| repo cleanup | 739.7 MB deleted, 8 un-cited-but-load-bearing records now cited, `ggml-patches/README.md` brought to the full 13-patch stack |

---

## 1. Why this lever, and the microbench that had to come first

`cpu_two_sided_attribution_moge3_2026-12-12.txt` put `CONV_TRANSPOSE_2D` at
**170.50 ms** per iteration (12 nodes) against torch's **56.47 ms** for the same
12 calls. Two facts made it the cheapest lever to try first:

1. **The shape is exactly the one patch 0007 already solved on CUDA.** With
   `k == s == 2` every OUTPUT pixel belongs to exactly ONE phase
   `p = kh*2 + kw` (`oh = 2*ih + kh`, `ow = 2*iw + kw`), so
   `O_p[co, pix] = sum_ci W_p[co, ci] * X[ci, pix]` is a plain GEMM per phase,
   and the four phases share `X`.
2. **The upstream CPU path is not GEMM-shaped at all.** Thread 0 SERIALLY
   permutes the kernel and the source and memsets the whole dst, then every
   thread walks `(Cout, batch, ih, iw, kh, kw)` doing a length-Cin `vec_dot`
   plus a strided scatter-add — 109-206 GFLOP/s against the ~850 GFLOP/s the
   same backend's tinyBLAS reaches on the encoder linears.

`tests/cpu_ops_bench.cpp` section **G** is the new independent microbench, on
the three REAL shapes taken from the dot + logger join
(`cpu_perf_join_moge3_2026-12-12.txt`), production backend options
(`ggml_backend_cpu_init` + `hardware_concurrency` = 32 threads, the same
default `src/backend.cpp set_cpu_threads()` uses), warmup 2 / min-of-7, arms
alternating inside ONE process, 3 rounds:

**Control identity first** (`cpu_ops_microbench_G_baseline_2026-12-12.txt`,
run BEFORE the patch existed): both arms are the same code, so they must agree —
they measured 130.48 / 137.86 ms weighted and the dst bytes were **IDENTICAL**
on all 3 shapes. That is the harness's own noise floor: **±7%** between arms of
identical code, which is why every conclusion below is a RATIO.

**With patch 0013** (`cpu_ops_microbench_G_p13_2026-12-12.txt`):

| shape | cnt | OFF ms | ON ms | OFF/ON | ON GFLOP/s |
|---|---|---|---|---|---|
| `37x37x1024 -> 74x74x256` | 4 | 13.62 | **3.72** | 3.66x | 770.8 |
| `148x148x128 -> 296x296x64` | 4 | 12.70 | **4.36** | 2.91x | 329.0 |
| `74x74x256 -> 148x148x128` | 4 | 7.21 | **2.40** | 3.01x | 598.1 |
| **weighted (4/4/4)** | 12 | **134.16** | **41.95** | **3.20x** | |

torch (24 threads, mkldnn, `vk0012_ab/torch_convt_shapes_2026-12-12.txt`) spends
**56.47 ms** on the same 12 calls. So the family goes from **2.4x slower than
torch to 0.74x of torch** — the first CPU op family in this repo that beats the
official baseline.

## 2. Numerics: not bit-exact, and measured as such

tinyBLAS accumulates in vector registers over `k` in `KN=8` chunks and hsums at
the end; `ggml_vec_dot_f32` uses its own accumulator order. The two arms
therefore cannot be byte-identical, exactly like patch 0007 on CUDA. Measured,
not asserted:

| shape | max_abs | max_abs / max\|off\| | median rel |
|---|---|---|---|
| `37x37x1024` | 2.289e-05 | 9.875e-07 | 2.227e-07 |
| `148x148x128` | 2.623e-06 | 4.682e-07 | 2.705e-07 |
| `74x74x256` | 6.676e-06 | 5.545e-07 | 1.422e-07 |

The end-to-end 6 output files of moge3 f16 CPU: `intrinsics`, `mask` and
`scale` are **md5-identical** on/off; `depth`, `local_points` and `normal`
differ (they consume the ConvStack output). No NaN / Inf in any arm.

## 3. The bug this microbench caught (and a timing-only A/B would not have)

The first implementation read the staged GEMM output as `o[m*NP + pix]`.
`llamafile_sgemm` writes `C[ldc*n + m]` — ggml's `{m, n}` convention, **m
fastest** — so that is `o[pix*ldc + m]`. The wrong version:

* ran **3.5x faster** (the timing A/B looked like a clean win),
* produced no NaN, no crash, plausible magnitudes,
* and was **wrong in every element**: `max_abs` **36.7**, `max_rel` **4e6**
  against the control arm.

The value-level diff in section G caught it on the first run. Two pitfalls were
written down from it (AGENTS.md **#70**, **#71**): a staged-buffer rewrite needs
a value diff, never a timing comparison; and a boolean "bytes DIFFERENT" is not
a measurement, because a layout bug (`max_abs` 36.7) and a legitimate
summation-order change (`max_abs` 2.3e-5) print identically.

A second, subtler defect was found by reading the consumer side: the fast path
needs one extra staging buffer of dst size, which raises the **graph-wide**
`work_size`, and the upstream path's `memset(params->wdata, 0, params->wsize)`
reads that graph-wide maximum. A graph that mixes a stride-4 and a stride-2
conv_transpose (vggt-1b / vggt-omega / mapanything's `resize_layers` loop does)
would have charged the extra buffer to the stride-4 node, which does not use
it. Patch 0013 therefore also sizes that memset to the region the two permutes
actually write (`nk + ne13*ne10*ne11*ne12` elements). Effect on the moge
microbench: the OFF arm got **faster** (150.06 -> 134.16 ms), which is why the
headline ratio moved from 3.37x to 3.20x — the smaller number is the honest one.

## 4. End-to-end, same binary, both sides

`run_cpu_convt_ab.sh` -> `cpu_convt_e2e_2arm_2026-12-12.txt`: one binary, arms
alternating between rounds, `env -u` on the ON arm (pitfall #30c), warmup 2 /
repeats 4, 3 rounds, min over rounds:

| model | quant | ON (shipped) | OFF (control) | OFF/ON |
|---|---|---|---|---|
| moge2 | f16 | **2147.02 ms** | 2234.51 ms | **1.0407x** (+87.49 ms) |
| moge3 | f16 | **2371.29 ms** | 2484.13 ms | **1.0476x** (+112.84 ms) |

The control arm here measures 2484.13 ms on moge3, against the vk0011
final-binary row of 2472.42 ms measured in a clean session — i.e. this session's
CPU is within 0.5% of that one, so the **cross-session** CPU comparison is also
valid this round: 2472.42 -> 2371.29 ms = 1.0427x, consistent with the A/B.

## 5. The 3-backend latency session is CONTAMINATED, and was not installed

The first same-protocol 3-backend run of this round (14:12-14:25,
`lat_final_3backend_2026-12-12.txt`) measured the CPU at 2514.32 ms — SLOWER
than the vk0011 row — and CUDA / Vulkan 13-16% slower as well, although patch
0013 touches neither. The cause is not the patch: an unnamed co-tenant (the
NoMachine desktop, 1709 MiB / 49% util, which `nvidia-smi` cannot name) pinned
the SM clock to **405-480 MHz of 3105**, i.e. 13-15% of max, which moves the
floor itself. `benchmarks/refresh_latency_charts.sh` refuses exactly this state
(`clk * 2 >= maxclk`), and min-of-N cannot recover a moved floor.

So the contaminated rows were **not installed**. `run_lat_final_clockgated.sh`
measures the CPU rows unconditionally (patch 0013 is CPU-only) and polls the
repo's own predicate before measuring CUDA / Vulkan.

**What it found** (`lat_final_cpu_clockgated_2026-12-12.txt`, binaries linked
14:29 i.e. after the memset sizing fix; `bench_latency.py --repeats 30
--warmup 5`, frames `/tmp/frames518_s1.bin`, S=1, 518x518):

| model | quant | r1 min | r1 p50 | r2 min | r2 p50 | MIN | vk0011 | MIN/vk0011 |
|-------|-------|--------|--------|--------|--------|-----|--------|------------|
| moge2 | f16 | 2142.45 | 2165.62 | 2152.98 | 2164.29 | **2142.45** | 2237.64 | **1.0444x** |
| moge2 | q8_0 | 2149.13 | 2166.98 | 2142.35 | 2167.98 | **2142.35** | 2213.81 | **1.0334x** |
| moge3 | f16 | 2380.94 | 2399.26 | 2385.58 | 2408.56 | **2380.94** | 2472.42 | **1.0384x** |
| moge3 | q8_0 | 2382.27 | 2406.18 | 2385.64 | 2405.36 | **2382.27** | 2489.10 | **1.0448x** |

**The clock gate never opened in its 20-minute window**, so this round has **no
clean GPU rows**: `gpu_state.log` reads `48 %, 420 MHz, 3105 MHz, 1692 MiB` at
the end of the CPU run. The CUDA / Vulkan rows therefore stay at the vk0011
final-binary values (unchanged code; the 12-cell gate cells are
byte-identical) and every table that quotes them says so.

The installed `results/moge{2,3}/latency_*_518x518x1_CPU.json` is **round 1**
of the two rounds, for both tiers of both models, so a per-cell pick cannot
hide (note that moge2 q8_0's round-1 min 2149.13 is the *worse* of its two
rounds, so the charted bar is the conservative one). The previous CPU JSONs are
archived here as `latency_moge{2,3}_518x518x1_CPU_vk0011_2026-12-12.json`.

Within the contaminated session the Vulkan/CUDA ratio was 1.192x / 1.246x
(moge3 / moge2 f16), i.e. the same conclusion as vk0011's 1.189x / 1.188x: the
GPU gap is unchanged and still unattributed. Its q8_0 ratios (1.297x / 1.323x)
are visibly distorted against vk0011's (1.244x / 1.255x) — a second, independent
sign that a throttled session distorts the two GPUs differently and must not be
quoted at all.

## 6. Files

| file | what |
|---|---|
| `cleanup_inventory_2026-12-12.md` | the cleanup: pre-deletion inventory with md5s, the delete/keep verdicts with reasons, and the patch-stack audit |
| `cpu_ops_microbench_G_baseline_2026-12-12.txt` | section G BEFORE patch 0013 — the control-identity run (both arms = same code, bytes IDENTICAL) |
| `cpu_ops_microbench_G_p13_2026-12-12.txt` | section G with patch 0013: the 3.20x and the value-level diff |
| `cpu_convt_e2e_2arm_2026-12-12.txt`, `run_cpu_convt_ab.sh` | the same-binary end-to-end A/B |
| `lat_final_3backend_2026-12-12.txt`, `run_lat_final_3backend.sh`, `parse_lat_final.py` | the CONTAMINATED 3-backend session (SM clock 405-480 MHz) — recorded, not installed |
| `lat_final_cpu_clockgated_2026-12-12.txt`, `run_lat_final_clockgated.sh`, `gpu_state.log` | the clock-gated re-measurement: CPU rows measured, the GPU gate never opened |
| `latency_moge{2,3}_518x518x1_CPU_vk0011_2026-12-12.json` | the pre-0013 CPU rows, archived when the round-1 clock-gated JSONs were installed into `results/moge{2,3}/` |
| `verify_ggml_patch_stack_2026-12-12.txt` | `RESULT: PASS`, 13/13, zero skipped |
| `../gate_matrix_moge_vk0013_final_2026-12-12.log` | 12/12 PASS on the final binaries |

Not in this directory, because they are the shipped rows:
`results/moge{2,3}/latency_moge{2,3}_518x518x1_CPU.json` (round 1, this round),
`results/moge{2,3}/latency_moge{2,3}_518x518x1_{CUDA0,Vulkan0}.json`
(**vk0011 values, not re-measured this round** — see §5).

## 7. Superseded numbers (kept, with the reason)

| superseded | why | replacement |
|---|---|---|
| "CONV_TRANSPOSE_2D +114.03 ms of headroom" (vk0012) | it was the right lever but the gap is now closed | **closed**: 134.16 -> 41.95 ms on the family, 1.0407x / 1.0476x end to end |
| "ggml 152.36 ms vs torch 56.47 ms = 2.70x" (vk0012, per-node min sum) | a per-node MIN over 4 iterations is ~11% below any single iteration (pitfall #68); the isolated microbench on the same shapes gives 130-150 ms | 134.16 ms (OFF arm, same-process microbench) -> 41.95 ms (ON) |
| the first patch-0013 microbench ratio **3.37x** | measured on a version whose OFF arm still memset the enlarged graph-wide work buffer, so the control was artificially slow | **3.20x** (OFF 134.16 / ON 41.95) |
| the first end-to-end A/B **1.0506x / 1.0649x** | same reason as above, plus a slower session | **1.0407x / 1.0476x** on the final binary |
| the 14:12-14:25 3-backend latency rows (moge3 CPU f16 2514.32, CUDA 45.68, Vulkan 54.47) | SM clock 405-480 of 3105 MHz (unnamed co-tenant) — the floor moved, not the code | see §5; the rows are kept in the file and were not installed |
| moge2 CPU f16 **2237.64** / q8_0 **2213.81** ms and moge3 CPU f16 **2472.42** / q8_0 **2489.10** ms (vk0011 final binaries) | pre-patch-0013 | **2142.45 / 2142.35** and **2380.94 / 2382.27** ms (min over 2 clock-gated rounds) |
| the two-sided CPU ratios **0.685x / 0.718x** | they come from a matched-protocol ONE-session three-arm run on 2026-12-11 and the torch arm was NOT re-measured this round | **not superseded, and not updated** — dividing the new cpp number by the old torch number would mix sessions. The missing measurement is a matched-protocol torch-vs-cpp re-run on the 0013 binaries |
| the §20.3 per-family CPU table | it was NOT re-measured after patch 0013, so its remaining rows are pre-0013 and its total is stale | **not superseded, flagged** — a fresh CPU logger run is needed before any new CPU total is quoted |

## 8. New AGENTS.md pitfalls

- **#70** — a GEMM's output is `[n][m]` with m fastest; reading it as `[m][n]`
  is not a rounding difference, it lands unrelated products in every element
  (3.5x "faster", no NaN, `max_abs` 36.7). Any staged-buffer rewrite needs a
  VALUE diff against the control arm, never a timing comparison; and a boolean
  "bytes DIFFERENT" is not a measurement.
- **#71** — a per-element RELATIVE error is meaningless for a cancelling inner
  product (a 1024-term dot cancelling to ~1e-6 shows `rel` 4e6 for a 1e-9
  rounding difference). Report `max_abs`, `max_abs/max|off|` and the median rel.
- **#72** — choose the GEMM's m ordering from the CONSUMER's access pattern:
  `m = co*4 + p` puts the four conv_transpose phases of one channel on adjacent
  floats, so the phase scatter reads one cache line per (pixel, co) instead of
  four (measured 5.41 -> 4.64 ms on the 148x148x128 shape for the same
  arithmetic).
