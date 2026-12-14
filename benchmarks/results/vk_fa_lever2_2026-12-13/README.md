# Lever 2 — Vulkan `FLASH_ATTN_EXT dst={64,16,1370}` (2026-12-13)

Target shape: 24 nodes, **V/C = 2.0500x** re-measured in this session's QUIET
acceptance run (`cu_ref` 1972.2 us vs `f16kv_off` 4043.0 us, 82.18 vs 168.46
us/node) — the inherited ~2.05x baseline holds exactly. It was 26 % of the moge2
Vulkan/CUDA gap when §23.1 was written; after patch 0018 shipped it is
**50.8 %** of the current gap (see §5).

Everything below that is a TIMING number was measured with the patch-0016
device timestamps (`MAPGGML_GPU_TS`) plus the same LD_PRELOAD node profiler the
lever-1 session used; nothing here is ranked by a microbench (AGENTS.md #87).

## 1. Root cause, measured

**The configuration the FA dispatch actually chooses** (patch 0019,
`MAPGGML_VK_FA_DEBUG=1`, printed once per unique config):

```
q=f32 k=f32 v=f32 k_eff=f32 v_eff=f32 HSK=64 HSV=64 N=1370 KV=1370
nh_q=16 nh_kv=16 nh_v=16 batch=1 gqa=1 qk_ratio=1 mask=0
aligned=0 f32acc=0 path=coopmat1 Br=16 Bc=64 row_split=4 wg=128 sg=32
d_split=8 shmem_staging=1 limit_occ=0 wg_denoms=(16,1,1) grid=(86x16x1)
split_k=1 split_kv=1370 mask_opt=0 sparse=0 dequant_kv=0
dev[coopmat1_fa=1 coopmat2=0 fp16=1 sg_dev=32 cores=128]
```

**Where the time goes** (patch 0019 `MAPGGML_VK_FA_TS_SPLIT=1`, one extra
boundary written right after the FA dispatch):

```
GPU_TS 22 44 0 74 FLASH_ATTN_EXT 0 f32 64 16 1370 1 CONT CONT 0 169.984   <- dispatch
GPU_TS 23 -1 0 -1 NONE            -1 NONE 0   0   0  0 -    -    0   1.024 <- gap
```

* **99.4 % of the node is the kernel itself**; the bubble after the dispatch is
  1.024 us. "pipeline bubble" and "predecessor wait" are therefore **falsified
  by measurement**, not by argument. The quiet acceptance session reproduces
  this on 24 nodes: gap 12.288 us = **0.512 us/node = 0.264 %**, i.e. **99.74 %**
  kernel (§3).
* The node issues **exactly one dispatch** with zero internal
  `ggml_vk_sync_buffers` (no mask, no sparse, no dequant, `split_k=1`, no
  xe_fa) and carries **no submit flag**, so nothing else can be hiding in the
  interval.
* No "extra conversion" is hidden either: the three `CONT {64,1370,16}` nodes
  that materialise q/k/v are separate nodes (6.1 us each) counted outside FA.

**The mechanism.** With `Br=16` and `N=1370` there are `ceil(1370/16) = 86` row
blocks per head x 16 heads = **1376 workgroups**, and each one reads the ENTIRE
K/V of its head. K/V are **F32**, so the shader takes the `USE_DECODE_K/V`
branch (`#define USE_DECODE_K (FaTypeK != GGML_TYPE_F16)`) and every element is
re-read AND re-decoded 86 times:

```
2 x 1370 x 64 x 4 B (K+V of one head) x 86 row blocks x 16 heads = 965 MB / node
965 MB / 170 us = 5.7 TB/s      <- the L2 roofline of this part
7.69 GFLOP / 170 us = 45 TFLOP/s  (CUDA: 93 TFLOP/s)
```

CUDA does the same F32->F16 conversion **once** into a scratch buffer
(`src/ggml-cuda/fattn.cu`: `need_f16_K` / `need_f16_V` ->
`ggml_cuda_flash_attn_ext_get_f16_extra_data`) and then runs the kernel on F16
K/V. That structural difference is the hypothesis patch 0020 tested.

## 2. The change (patch 0020) and its control arm

`0020-ggml-generic-vk-fa-f16-kv-scratch.patch` adds an F32 -> F16 scratch
pre-pass inside `ggml_vk_flash_attn` (2 dispatches of the existing
`f32_to_f16` pipeline into `prealloc_x`, then the FA runs with `k_eff=f16`).

* **Control arm: `MAPGGML_VK_FA_F16_KV=1` opts IN; unset (the default) issues
  no conversion dispatch, leaves K/V F32, leaves `k_type_eff` F32 and puts the
  shader back on the decode branch.** It flips dispatch AND shader input type —
  not a dispatch-only toggle.
* **Bit-exact by construction** (`dequant_f32.comp` does `D_TYPE(data_a[i])`,
  the FA shader does `FLOAT_TYPEV4(vec4)` — the same f32->f16 rounding) and
  **verified**: the 5 moge2 outputs (`depth`, `local_points`, `mask`, `scale`,
  `intrinsics`) hash identically with the env set and unset, and identically to
  the pre-patch binary.

## 3. Quiet-GPU A/B — **THE CONCLUSION** (`raw/`, 2026-12-13 14:27:38 → 14:34:05)

Idle-gated acceptance session, **4 arms x 3 rounds x 40 calls, `DUMP_AT=20`,
12/12 arm-rounds VALID**, 19 attempts in total, 7 rejected by the gates and
retried. Every accepted attempt satisfied all three gates at once:

| gate | accepted range | threshold |
|---|---|---|
| in-run busy-clock median | **2715 / 2730 MHz** | >= 2500 |
| co-tenant SM% median (per-interval max) | **0.0 – 5.0** (max 10.0) | <= 5 |
| foreign compute contexts | **0** | 0 |
| host busy cores | **0.81 – 2.01** | <= 12 |

Rejected attempts, for the record: host busy cores 24.99 (r2), co-tenant median
6.0 / 17.5 / 8.5 % (r2 / r3 / r3), one foreign compute context twice (r2). None
of them is used for any number below.

| arm | FA 24 nodes | us/node | graph dev | graph prod | FA V/C | e2e V/C prod |
|---|---|---|---|---|---|---|
| `f16kv_off` (upstream path) | **4043.0 us** | **168.46** | 34.581 ms | 33.330 ms | **2.0500x** | 1.1118x |
| `f16kv_on` (patch 0020) | 4626.4 us | 192.77 | 35.142 ms | 33.926 ms | 2.3458x | 1.1317x |
| `f16kv_on_split` (0020 + 0019 split) | 4638.7 + 12.3 us | 193.79 | 35.195 ms | 33.935 ms | 2.3520x | 1.1320x |
| `cu_ref` (CUDA, same session) | 1972.2 us | 82.18 | 30.503 ms | 29.978 ms | — | — |

**Verdict: patch 0020 is NEGATIVE.** +583.5 us over the 24 FA nodes =
**+24.31 us/node (+14.43 %)**, whole-graph production min-of-N **+0.596 ms
(+1.79 %)**, device total +0.561 ms (+1.62 %). The end-to-end Vulkan/CUDA ratio
gets **worse**: 1.1118x -> 1.1317x (prod), 1.1337x -> 1.1521x (dev); the FA
shape itself 2.0500x -> 2.3458x. The conversion pass (11.2 MB read + 5.6 MB write
per node plus a buffer barrier) costs more than the F16 K/V kernel saves, and
because conversion and kernel sit inside the SAME node interval the per-shape
number reports the net.

**The A/B is clean** — the four control shapes do not move between the two
Vulkan arms: `MUL_MAT 1024x1370` 5353.5 vs 5365.5 us (+0.22 %), `MUL_MAT
4096x1370` 2754.6 vs 2755.8 (+0.05 %), `CONT 64x1370x16` 460.9 vs 464.0
(+0.69 %), `CONV_TRANSPOSE_2D 74x74x256` 889.0 vs 885.8 (-0.36 %). The FA
shape's own delta (+583.5 us) accounts for the whole-graph device delta
(+561 us); the two need not match exactly because the statistic is
min-of-per-shape-sums versus min-of-whole-graph-total.

**The §1 attribution reproduces on quiet data**: the post-dispatch gap is
12.288 us over 24 nodes = **0.512 us/node = 0.264 %** of the FA node time, so
**99.74 %** of the node is still the kernel. The split itself costs +24.6 us
over the 24 extra patch-0016 boundaries (~1.02 us each) — instrumentation
overhead, which is why `f16kv_on` (no split) is the arm to read for the change's
own cost.

**Patch 0020 therefore ships DEFAULT OFF** (opt-in), so the shipped path is
byte-for-byte upstream. It stays in the stack as the reproducible arm of this
measurement.

### 3.1 The superseded contaminated screening (`raw_screen/`)

4 arms x 1 round x 40 calls, same GGUF / frames / profiler / `DUMP_AT=20`, but
the GPU was NOT quiet: an external `loopmap-cli` official bench
(`bench_official_eth3d.py`, 130 sets) held it for the whole session. The two
Vulkan arms that mattered carried **equal contamination** (control shapes flat,
`MUL_MAT 1024x1370` 5427.7 vs 5424.2 us = 0.06 % apart), which made the
direction usable but not the magnitude:

| arm | FA 24 nodes | us/node | whole-graph dev | FA vs cu_ref |
|---|---|---|---|---|
| `f16kv_off` | 4080.4 us | 170.01 | 38.042 ms | 2.0636x |
| `f16kv_on_split` | 4727.8 + 13.3 us | 197.55 | 38.661 ms | 2.3910x |
| `cu_ref` | 1977.3 us | 82.39 | 33.289 ms | — |

Screening said +27.5 us/node (+16.2 %) / +0.619 ms; the quiet session says
+24.31 us/node (+14.43 %) / +0.596 ms. Same direction, same magnitude, and the
quiet number is the conclusion. (`f16kv_on` without the split ran FIRST in the
screening session and was 2.4x slower on EVERY shape — 81.0 ms whole graph — i.e.
polluted by the external bench, not by the change; it is reported only so the
record is complete and is used for no comparison.)

## 4. Precision: numerical correctness of the quiet session's own outputs

All three Vulkan arms are byte-identical to each other, stable across all three
rounds, and identical to the pre-patch binary's hashes. Reproduce with
`bash md5_outputs.sh` (writes `logs/md5_outputs.txt`).

| output | `f16kv_off` r1/r2/r3 | `f16kv_on` r1/r2/r3 | `f16kv_on_split` r1 | `cu_ref` r1 |
|---|---|---|---|---|
| `depth` | `b7f65d97` x3 | `b7f65d97` x3 | `b7f65d97` | `453649ca` |
| `local_points` | `3c160e18` x3 | `3c160e18` x3 | `3c160e18` | `eb5f7b18` |
| `mask` | `e2a03e2e` x3 | `e2a03e2e` x3 | `e2a03e2e` | `6b7c2de0` |
| `scale` | `b4cfcd92` x3 | `b4cfcd92` x3 | `b4cfcd92` | `f351dac7` |
| `intrinsics` | `a65aa417` x3 | `a65aa417` x3 | `a65aa417` | `b6f38e58` |

The speed verdict was therefore reached on a path that changes no output bit.
The CUDA arm differs, as it must (different backend, different summation order).

## 5. The gap composition of the CURRENT tree (same quiet session)

`analyze_gap_composition.py` runs the §23.1 statistic over the same session, so
this is the composition AFTER patch 0018 — not the §23.1 table, which predates
it. `cu_ref` 30.503 dev / 29.978 prod ms, `f16kv_off` 34.581 / 33.330 ms,
delta **+4.078 / +3.353 ms**, V/C **1.1337x / 1.1118x**.

| shape | n | CUDA us | Vulkan us | delta us | V/C | % of net gap |
|---|---|---|---|---|---|---|
| `FLASH_ATTN_EXT 64x16x1370` | 24 | 1972.2 | 4043.0 | **+2070.8** | 2.050 | **50.8 %** |
| `CONV_TRANSPOSE_2D 74x74x256` | 3 | 238.6 | 889.0 | +650.4 | 3.726 | 15.9 % |
| `MUL_MAT 350464x32` | 6 | 1775.6 | 2384.9 | +609.3 | 1.343 | 14.9 % |
| `MUL_MAT 4096x1370` | 24 | 2240.5 | 2754.6 | +514.0 | 1.229 | 12.6 % |
| `ADD 1024x1370` | 221 | 1239.0 | 1621.0 | +381.9 | 1.308 | 9.4 % |
| `MUL_MAT 5476x256` | 14 | 655.4 | 1031.2 | +375.8 | 1.573 | 9.2 % |
| `MUL_MAT 1024x1370` | 120 | 5295.1 | 5353.5 | **+58.4** | **1.011** | 1.4 % |

19 shapes are FASTER on Vulkan and sum to -2098.7 us, so the last column is a
share of the **net** whole-graph delta (4078.4 us), not of the 6109.6 us
positive sum. Two observations of the CURRENT state, **not** A/B results:

1. `FLASH_ATTN_EXT {64,16,1370}` is now **half of the entire remaining device
   gap** (2.071 of 4.078 ms). It was 26 % in §23.1 — not because FA got slower,
   but because the shape above it has been closed.
2. `MUL_MAT dst={1024,1370}` — the §23.1 gap leader at V/C 1.68x and 45 % of the
   gap — now measures **V/C 1.011**. That is a CROSS-SESSION comparison and is
   therefore NOT an attribution; the same-session `new` vs `old` A/B that will
   attribute it is the open item in §7.

## 6. Gates, contract tier and patch stack

Patch 0020 is default-OFF, so the gates exercise the **unchanged** FA path.

* moge2/moge3 gate — **12/12 PASS** (f16 + q8_0 x cpu/cuda/vulkan)
* full fleet gate — **69/69 PASS, 0 FAIL** (`logs/gate_fleet.log`)
* pi4 `--f16-act` tier — **4/4 PASS, 0 FAIL** (`logs/gate_pi4_f16act.log`)
* contract tier — `test_capi` **3/3** (`ALL C-API TESTS PASSED`) and
  `test_s2_independence` **3/3** (`ALL TESTS PASSED`), cpu/cuda/vulkan
* patch stack — 20 patches, zero skipped, replay byte-identical, reverse to
  pristine HEAD: `RESULT: PASS` (re-verified after the quiet session)
* builds — `build-vulkan` and `build-dump` rebuilt and verified to carry this
  round's symbols via `strings lib/libggml-vulkan.so.0`; `build-cpu` /
  `build-cuda` do not link the changed TU

### 6.1 Re-run after the quiet A/B closed — byte-identical

`run_gate_chain_rerun.sh` re-ran the whole chain on the SAME tree (no source
change, no rebuild) at 21:17-21:27: fleet **69/69 PASS, 0 FAIL**, pi4
`--f16-act` **4/4 PASS, 0 FAIL**, contract tier `test_capi` 3/3 +
`test_s2_independence` 3/3 on cpu/cuda/vulkan.

`diff` of **all eight logs** against the 14:20 run is **0 lines**:

| log | diff lines vs the 14:20 run |
|---|---|
| `gate_fleet_rerun.log` | 0 |
| `gate_pi4_f16act_rerun.log` | 0 |
| `contract_capi_{cpu,cuda,vulkan}_rerun.log` | 0 / 0 / 0 |
| `contract_s2_{cpu,cuda,vulkan}_rerun.log` | 0 / 0 / 0 |

(The first attempt at the contract tier returned rc=77 for all six binaries:
`test_capi` / `test_s2_independence` take the GGUF as `argv[1]` and print
`usage:` without it — a usage exit, not a test failure. The runner now passes
`models/gguf/pi3-f16.gguf`.)

## 7. Files

| file | what |
|---|---|
| `run_fa_variant.sh` | the idle-gated acceptance runner (3 rounds x 40 calls, DUMP_AT=20, clock / co-tenant / host gates), arms `f16kv_off` / `f16kv_on` / `f16kv_on_split` / `cu_ref` |
| `run_fa_screen.sh` | the ungated screening runner (the contaminated session) |
| `analyze_fa_variant.py` | per-shape in-situ attribution + FA dispatch/gap split + production min-of-N + V/C |
| `analyze_gap_composition.py` | whole-graph Vulkan/CUDA gap composition of the same quiet session |
| `md5_outputs.sh` | precision evidence: md5 of every arm/round output -> `logs/md5_outputs.txt` |
| `raw/` | **the quiet acceptance session** — 12/12 valid, `.ts` timestamps, `.txt` node-profiler records, `.log`, `.clk`, `.pmon`, `.cotenant.json`, `.host0/1`, output `.bin`, `arms.tsv`, `idle_wait.log`, `cotenant.log` |
| `raw_screen/` | the superseded contaminated screening session |
| `report.json` | parsed quiet-session numbers |
| `report_screen.json` | parsed screening numbers |
| `gap_composition.json` | parsed gap composition |
| `logs/` | `gate_fleet.log`, `gate_pi4_f16act.log`, `contract_*.log` (the 14:20 chain) and their `*_rerun.log` counterparts (byte-identical), `gate_chain.log` / `gate_chain_rerun.log`, `run_fa_session.log`, `analyze_quiet.log`, `gap_composition.log`, `md5_outputs.txt` |
| `run_gate_chain_rerun.sh` | the gate chain re-run (fleet + pi4 f16act + contract tier on 3 backends) |

## 8. What is still OPEN

* **Lever 1's quiet confirmation is still open.** Its first poller was stopped at
  14:07 on purpose so it could not contaminate this session; the re-armed poller
  (`../vk_mm_lever1_2026-12-13/logs/run_lever1_confirm2.log`, 3 arms
  `new` / `old` / `cu_ref` x 3 rounds) is waiting for a quiet window. The first
  attempt is preserved in `../vk_mm_lever1_2026-12-13/raw_confirm_attempt1/`
  (1 arm SKIPPED — the GPU was never quiet in 3600 s). **Until it closes, no
  end-to-end number may be attributed to patch 0018.**
* **The next FA candidate is NOT implemented and NOT measured**: the `Br=16` row
  block is what makes the K/V re-read 86x per head, but the coopmat1 shader
  hard-codes `MatBr = 16` in both the QK^T and the PV `coopMatMulAdd`, so a
  `Br=32` variant needs a row-tile loop in `flash_attn_cm1.comp` plus the
  `get_fa_tuning_params_coopmat1` block-rows change and a shared-memory
  re-check (26.2 KB at Br=32, still under the 48 KB limit). Whether it wins is
  unknown: the F16 K/V result above shows the kernel is **not** purely
  K/V-traffic bound, so the traffic halving that `Br=32` would give is not
  guaranteed to convert into time.
* **CONV_TRANSPOSE_2D {74,74,256} is untouched** — and §5 shows it is now the
  second-largest gap carrier (650.4 us, V/C 3.726x).
