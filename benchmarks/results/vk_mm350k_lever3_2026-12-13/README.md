# Lever 3 — Vulkan MUL_MAT B-type F16 pre-conversion (`patch 0021`)

Target: the moge2 head tail at the 592x592 output grid, i.e. the MUL_MAT nodes
whose `m` is the flattened pixel count `592*592 = 350464` (and its two sibling
resolutions `21904` / `5476` / `87616`).

Everything here was measured with the patch-0016 device timestamps
(`MAPGGML_GPU_TS`) plus the same LD_PRELOAD node profiler the lever-1 and
lever-2 sessions used. Nothing is ranked by a microbench (AGENTS.md #87).

## 1. Why this lever, and not another

Same-session quiet gap composition of moge2 f16 518x518 S=1
(`../vk_fa_lever2_2026-12-13/gap_composition.json`, net device delta
**4078.4 us**), re-read after patch 0018 shipped:

| shape | n | Vulkan | CUDA | delta | V/C |
|---|---|---|---|---|---|
| FLASH_ATTN_EXT {64,16,1370} | 24 | 4043.0 | 1972.2 | **+2070.8** | 2.05x |
| MUL_MAT {350464,32} | 6 | 2384.9 | 1775.6 | +609.3 | 1.34x |
| MUL_MAT {350464,3} | 1 | 86.0 | 15.4 | +70.7 | **5.60x** |
| MUL_MAT {350464,1} | 1 | 85.0 | 14.3 | +70.7 | **5.93x** |
| CONV_TRANSPOSE_2D {74,74,256} | 3 | 889.0 | 238.6 | +650.4 | 3.73x |
| MUL_MAT {4096,1370} | 24 | 2754.6 | 2240.5 | +514.0 | 1.23x |

FLASH_ATTN_EXT is the biggest carrier but its f16-K/V direction is already
closed NEGATIVE (patch 0020, §25 of `benchmarks/RESULTS.md`). The
`M=350464` family is the largest untouched carrier, and its per-node detail
from the quiet dump shows where the time actually is:

| node | shape | Vulkan | CUDA | V/C |
|---|---|---|---|---|
| 866 / 871 / 954 | {350464,32} k=576 | **766.98 / 761.86 / 765.95** | 525.31 / 526.34 / 525.31 | 1.46x |
| 874 / 878 / 957 | {350464,32} k=32 / k=2 | 50.18 / 46.08 / 47.10 | 57.34 / 76.80 / 68.61 | 0.60-0.87x |
| 882 | {350464,3} (GEMV) | 87.04 | 15.36 | **5.67x** |
| 961 | {350464,1} (GEMV) | 86.02 | 15.36 | **5.60x** |

Three nodes carry 2295 us. CUDA runs them at **855 GB/s** (85% of the 1008
GB/s peak), Vulkan at 586 GB/s (58%) — 723 us of headroom on three nodes.

## 2. Root cause

`MAPGGML_VK_MM_DEBUG=1` (patch 0017 probe, already in the stack) on the
current binary:

```
src0=f16 y=f32 m=350464 n=32 k=576 tile=0/3 wg_denoms=(32,32,1) grid=(10952x1=10952) split_k=1 aligned=1 f16acc=1
```

`tile=0/3` because the coopmat1 selector's first rule is
`if (m <= 32 || n <= 32) return 0;` — `n == 32` forces the S tile regardless of
`m`. The `n=3` / `n=1` nodes never reach this function at all: `ggml_vk_mul_mat`
routes `dst->ne[1] <= mul_mat_vec_max_cols` to `ggml_vk_mul_mat_vec_q_f16`
(the GEMV path), which is why they are 5.6x/5.93x and untouched by every MUL_MAT
knob.

The B tensor of the k=576 node is the conv kernel, `{576,32}` F32 = **73.7 KB**,
and it is re-read once per M tile — `ceil(350464/32) = 10952` times, i.e.
**807 MB of L2 traffic per node**, plus an F32->F16 conversion inside every
workgroup because the coopmat operands have to be F16 anyway. Upstream keeps B
in F32 on purpose: `prefer_f16_b` is
`is_coopmat && ggml_is_quantized(src0->type) && src1->type == F32`, and src0 is
F16 here, not quantized.

## 3. Patch 0021 and its control arm

`third_party/ggml-patches/0021-ggml-generic-vk-matmul-b-f16-reread.patch`,
1 file, +46/-0. It converts B to F16 up front when

* `wg0 = ceil(m / BM) >= 64` (B is re-read at least 64 times), and
* `wg0 * k * n * 2 >= 32 MiB` (the saved traffic amortizes the extra dispatch).

`MAPGGML_NO_MM_B_F16` is the same-binary control arm: set (even empty) restores
the upstream choice. The flip is a REAL path flip — the shader's B input type
changes and a `to_fp16` dispatch appears — not a dispatch-only knob.

Control identity, verified on the rebuilt binary (`identity/`):

| arm | shapes with `y=f16` |
|---|---|
| default (patch on) | **4** — `{5476,256}` k=2304, `{21904,128}` k=1152, `{87616,64}` k=576, `{350464,32}` k=576 |
| `MAPGGML_NO_MM_B_F16=1` | **0** |

## 4. Screening A/B (`raw_screen3/`, CONTAMINATED — direction only)

5 interleaved rounds x 40 calls, `DUMP_AT=20`, min over rounds and calls.
**This is NOT an acceptance run**: the GPU was held by an external COLMAP bench
plus a 26-35% SM desktop baseline, so no quiet-GPU gate was applied. The control
shapes are what makes the comparison usable:

| control shape | p21_off | p21_on | delta |
|---|---|---|---|
| FLASH_ATTN_EXT {64,16,1370} | 4062.2 | 4067.6 | +0.13% |
| MUL_MAT {1024,1370} | 5405.5 | 5413.6 | +0.15% |
| MUL_MAT {4096,1370} | 2761.7 | 2755.6 | -0.22% |
| CONV_TRANSPOSE_2D {74,74,256} | 889.9 | 888.8 | -0.12% |

| target shape | p21_off | p21_on | delta |
|---|---|---|---|
| MUL_MAT {5476,256} | 1029.1 | **686.1** | **-343.0 (-33.3%)** |
| MUL_MAT {21904,128} | 866.3 | **681.6** | **-184.7 (-21.3%)** |
| MUL_MAT {350464,32} | 2458.6 | 2430.0 | -28.7 (-1.2%) |
| MUL_MAT {87616,64} | 1965.1 | 2025.5 | **+60.4 (+3.1%)** |

Every other shape moves by `<= 8.1 us`, i.e. inside the control-shape noise.
**Sum over all shapes: -471.3 us.** Graph device total (a different statistic —
min of the total, not the sum of the per-shape minima): 37.523 -> 37.237 ms.

### The `{87616,64}` trade-off — recorded, not tuned away

`{87616,64}` has the SAME `m*n*k` (3.23e9) as `{21904,128}` and MORE memory
traffic (325 MB vs 163 MB per node), yet it already runs at 38.9 TFLOP/s and
1.96 TB/s of L2 traffic — it is compute-bound, so halving B's traffic buys
nothing and only the extra dispatch remains (+2..+13 us on each of its 9 k=576
nodes). No predicate derivable from the shape separates it from `{21904,128}`
(identical B/A traffic ratio, identical re-read factor ordering, identical
`m*n*k`), so the cost is accepted and written down instead of being hidden by
tightening the threshold.

## 5. Precision — bit-exact

`identity/`: the 5 moge2 outputs hash identically with patch 0021 on and off,
and identically to the pre-patch binary recorded in the lever-2 session:

```
depth          b7f65d9794b1   local_points  3c160e18f5ca
mask           e2a03e2e3726   scale         b4cfcd922c53
intrinsics     a65aa417a511
```

That is expected and not a null check: the shader converted B to F16 anyway
(coopmat operands are F16), patch 0021 only moves the conversion out of the
kernel into a pre-pass that uses the same `f32_to_f16` rounding.

## 6. What is NOT closed

* **The quiet-GPU A/B has not run.** The screening above is contaminated; the
  end-to-end V/C effect of patch 0021 is therefore **unclosed**, and the
  `-471.3 us` figure must not be quoted as a result.
* **Lever 1 (patch 0018) is still unclosed** — its poller never got a quiet
  window (`../vk_mm_lever1_2026-12-13/raw_confirm_attempt1/`,
  `raw_confirm_attempt2/`, 0/9 arm-rounds in both).
* `{350464,3}` / `{350464,1}` (the GEMV path, 5.6x / 5.93x, +141 us) are
  untouched — they need a change in `ggml_vk_mul_mat_vec_q_f16`, not in the
  coopmat B-type choice.
* `CONV_TRANSPOSE_2D {74,74,256}` (650.4 us, 3.73x) is untouched.

## 7. Files

| file | what |
|---|---|
| `run_mm350k_screen.sh` | first single-round screening of the probe knobs (base / btype1 / tile1 / tile2 / splitk2 / cu_ref) |
| `run_mm350k_screen2.sh` | 5-round interleaved screening of the same knobs |
| `run_mm350k_screen3.sh` | 5-round interleaved screening of the REAL patch 0021 (p21_off vs p21_on) |
| `analyze_mm350k.py` | per-shape / per-node in-situ device times, min over rounds and calls |
| `run_gate_chain.sh` | fleet gate + pi4 `--f16-act` + contract tier on cpu/cuda/vulkan |
| `identity/` | ON/OFF probe logs and the md5 evidence |
| `raw_screen/`, `raw_screen2/`, `raw_screen3/` | raw `.ts` / `.log` / outputs of the three screenings |
| `logs/` | screening logs, analysis output, gate logs |

---

## 2026-12-13 (later session): `raw_lever13/` — levers 1 AND 3 closed together

Added after the first version of this README. Full numbers: RESULTS.md **§27.3 /
§27.4 / §27.5 / §27.6**.

### What it is

`run_lever13_screen.sh` — one interleaved session, **same binary for every arm**,
5 rounds with a **rotating arm order** (round 1 `l1old/mmb_off/new`, round 2
`mmb_off/new/l1old`, round 3 `new/l1old/mmb_off`, …) so no arm is always the
first — and therefore the most contended — arm of a round (AGENTS.md #91b).

| arm | env | patch 0018 | patch 0021 |
|---|---|---|---|
| `new` | — | ON | ON |
| `mmb_off` | `MAPGGML_NO_MM_B_F16=1` | ON | **OFF** |
| `l1old` | `MAPGGML_NO_MM_OCCUPANCY=1 MAPGGML_NO_MM_B_F16=1` | **OFF** | **OFF** |
| `cu_ref` | — (CUDA) | n/a | n/a |

So **lever 1 = `mmb_off` vs `l1old`** and **lever 3 = `new` vs `mmb_off`**, and
each lever's OFF arm is isolated from the other patch. No arm compiles a new
shader variant, which is why this session completes in ~80 s while the FA tile
screen in `../vk_fa_tile_2026-12-13/` stalled for > 10 min on one.

### Control-arm identity (verified, not assumed)

`MAPGGML_VK_MM_DEBUG=1` is on in every arm:

* `new` prints **exactly four** shapes with `y=f16` — `21904x128 k=1152`,
  `350464x32 k=576`, `5476x256 k=2304`, `87616x64 k=576`.
* `mmb_off` prints **zero** `y=f16` shapes; everything reverts to `y=f32`.
* `l1old` prints zero `y=f16` shapes **and** `tile=2/3` where `new`/`mmb_off`
  print `tile=1/3` on `1024x1370`, `5476x256` and `1369x1024`.

So both OFF arms flip the shader spec constants *and* the dispatch grid — they
are real OFF arms, not dispatch-only flips (AGENTS.md #62).

### Precision

15 Vulkan arm-rounds (3 arms x 5 rounds) produce **identical** md5 for all five
outputs, and those hashes are the ones recorded in §25.6/§26, i.e. the
pre-0021 binary. Patches 0021/0022/0023/0024 changed no output bit.

### Contamination

This session is CONTAMINATED (external `bench_tdx_eth3d.py` at 99 % SM, plus
the desktop baseline) and was never quiet-gated. The comparability argument is
the control flatness — `MUL_MAT 4096x1370` +0.15 %, `CONV_TRANSPOSE_2D`
-0.12 %, `FLASH_ATTN_EXT` +0.15 % for lever 1 / +0.15 % / -0.06 % / 0.00 % for
lever 3 — plus the fact that the lever-3 per-shape deltas reproduce the
independent `raw_screen3/` session (-33.3 % / -21.3 % / +3.1 %) to within
2 points. **No number here is an acceptance number.**

### Files

* `raw_lever13/` — 16 `.ts` (3 arms x 5 rounds + `cu_ref`)
* `logs/lever13_screen.log` — runner log with per-arm `inference_p50`
* `logs/lever13_analysis.txt` — the `analyze_mm350k.py` output
* `logs/gate_chain_24patches.log` + `logs/gate_fleet.log`,
  `logs/gate_pi4_f16act.log`, `logs/contract_*.log` — the gate chain on the
  24-patch tree
* `raw_quiet_attempt1/` — the combined acceptance poller's record: **65 BUSY
  probes, 0 arm-rounds, 0 `.ts`**. The blocker was an external
  `bench_tdx_eth3d.py` from `loopmap-ggml/cpp_ggml` holding 99 % SM; it was NOT
  killed.
