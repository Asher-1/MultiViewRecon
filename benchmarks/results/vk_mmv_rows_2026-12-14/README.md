# Vulkan GEMV rows-per-workgroup (patches 0025 + 0026) — 2026-12-14

Target: `MUL_MAT dst={350464,3}` and `dst={350464,1}` in moge2 f16 518x518 S=1 —
the two worst V/C ratios left in the graph (6.000x / 5.929x, +142.3 us combined).
Both are routed to `ggml_vk_mul_mat_vec_q_f16` because `dst->ne[1] <=
mul_mat_vec_max_cols`, so no MUL_MAT knob (0017 tile, 0018 occupancy, 0021
B-type) can reach them.

## What is here

| path | what it is |
|---|---|
| `gen_patch.sh` | temp-index numbered-patch generator (AGENTS.md #17/#27); `GIT_INDEX_FILE` is verified `<unset>` after every run |
| `run_identity.sh` | control-arm identity for **patch 0025** (the env knob): which `NUM_ROWS` / dispatch grid each arm really executes, plus md5 of the five outputs |
| `run_identity2.sh` | control-arm identity for **patch 0026** (the shape-gated default): `off` vs `new`, plus md5 |
| `run_screen.sh` | CONTAMINATED interleaved screen (gates recorded, not enforced); arm order rotates by round |
| `run_gemv_sweep.sh` | blast-radius bound: every `(src0 type, k, m, num_cols)` GEMV configuration that exists in the fleet |
| `run_gate_chain.sh` | moge2/moge3 gate + full fleet gate + pi4 `--f16-act` + contract tier on three backends |
| `run_gap_close.sh` | re-runs the cells the chain reported as `CLI FAILED`, with the CLI output CAPTURED, waiting for VRAM headroom; never kills a foreign process |
| `run_quiet.sh` | idle-gated acceptance session (delegates to the repo's `run_mm_variant.sh`) |
| `analyze_mmv_rows.py` | per-shape device time (min of per-shape sums) + production wall time (min of whole-graph totals); the two statistics are never mixed |
| `identity/`, `identity2/` | probe logs + the five output dumps of every identity arm |
| `raw_screen/`, `raw_screen2/` | two independent contaminated sessions (6 arms x 5 rounds, then 4 arms x 5 rounds) |
| `gemv_sweep/` | per-arch GEMV configurations (`summary.txt`) |
| `logs/` | gate logs, the gap-close log/TSV, screen logs |

## Root cause (and the correction it forced)

Patch 0024's probe printed `groups_x=350464` and concluded "exactly one workgroup
per output row" at "0.245 ns/workgroup". **That reading is wrong.**
`ggml_vk_dispatch_pipeline()` takes its argument as ELEMENTS and divides by
`pipeline->wg_denoms`; for every dequant `mul_mat_vec` pipeline `wg_denoms[0]`
is the same number as the `NUM_ROWS` spec constant (`mul_mat_vec.comp`
`constant_id = 1`, `main()` computes `first_row = NUM_ROWS *
gl_WorkGroupID.x`), which is **2** for an F16 src0. The grid actually submitted
is `CEIL_DIV(350464, 2) = 175232` workgroups and the real rate is 0.49 ns/wg.
Patch 0025 extended the probe with `pipeline`, `rows_per_wg`, `wg_denoms` and
the post-division `dispatched_wg`; read those, not `groups_x`.

What is actually wrong with the node is that each of those 175232 workgroups is
32 lanes, but `k = ne00 = 32` with `K_PER_ITER = 4` gives `num_iters =
32/(4*32) = 0`, so only lanes with `4*tid < 32` — **8 of the 32** — get an
iteration at all. A workgroup issues 2 rows x 64 B of A, reduces, stores 4 B.
26.6 MB / 86 us = 310 GB/s against CUDA's 1.73 TB/s on the same bytes (A is
22.4 MB and fits the 72 MB L2), so it is neither bandwidth nor math bound.

## Measured (per-shape device time, min over 5 rounds x 20 instrumented calls)

Session 1 (`raw_screen`, patch-0025 knob, 6 arms x 5 rounds):

| shape | n | base rows=2 | rows=1 | rows=4 | rows=8 | rows=16 | CUDA |
|---|---|---|---|---|---|---|---|
| `MUL_MAT {350464,3}` | 1 | 86.0 | 167.9 | 71.7 | 71.7 | 98.3 | 14.3 |
| `MUL_MAT {350464,1}` | 1 | 85.0 | 166.9 | 44.0 | 30.7 | 27.6 | 14.3 |
| `MUL_MAT {1024,1}` | 2 | 11.3 | 10.2 | 11.3 | 12.3 | 14.3 | 8.2 |

`rows=1` costs **1.95x / 1.96x** `rows=2` on the two targets (exact 167.936 /
86.016 and 166.912 / 84.992) — halving the workgroup count halves the time to
within 2-3 %, which is the signature of a launch-bound node. The
`{1024,1}` node (k=1024, all 32 lanes busy) moves the other way, which is why
0026 ships a shape gate rather than a global default.

Session 2 (`raw_screen2`, patch-0026 default, 4 arms x 5 rounds) — `off` and
`rows8` reproduce session 1 **to the digit**, so this is a cross-session
reproduction, not a re-measurement of the same session:

| shape | n | off | **new** | rows8 | CUDA |
|---|---|---|---|---|---|
| `MUL_MAT {350464,3}` | 1 | 86.0 | **71.7** (-14.3 / -16.6%) | 71.7 | 14.3 |
| `MUL_MAT {350464,1}` | 1 | 85.0 | **27.6** (-57.3 / -67.4%) | 30.7 | 14.3 |
| `MUL_MAT {1024,1}` | 2 | 10.2 | 11.3 (shape gate did NOT fire; noise) | 12.3 | 8.2 |

Combined target delta **-71.7 us** (exact 71.68) of the 142.3 us these two
nodes carried against CUDA in the same session (off 171.008 vs cu_ref 28.672)
= **50.4%**. V/C on the pair: 5.964x -> 3.464x; per node 6.000x -> 5.000x and
5.929x -> 1.929x.

## What is NOT closed

Sessions 1 and 2 were both run while an external job owned the GPU, so their
end-to-end / whole-graph numbers are contaminated and are **not** quoted from
them (per-round device totals 34.7-107.7 ms, production mins 31-106 ms). Their
**per-shape** numbers do survive: min-over-20-calls of a short node, per-round
spread <= 1.0 us.

**Session 3 (`raw_minN/`, 3 arms x 20 rounds) re-ran the comparison after the
external job finished, and it is the session the end-to-end numbers come from.**
Two things changed:

* the whole-graph total stopped being **bimodal** (session 2: a ~37 ms quiet
  cluster and a ~108 ms contended cluster, one quiet round in five) and became
  unimodal (off 34.5-42.3 ms), so min-of-N converges instead of picking a
  cluster member by luck;
* the **control shapes became flat** — every one within +/-15 us (max 14.8),
  against session 2's -259.2 us on `FLASH_ATTN_EXT`. That artefact was
  contamination, and it is now measured away rather than argued away.

| statistic | off | new | cu_ref | new-off |
|---|---|---|---|---|
| `MUL_MAT (350464,3)` [us] | 86.0 | **71.7** | 14.3 | **-14.3** |
| `MUL_MAT (350464,1)` [us] | 85.0 | **26.6** | 14.3 | **-58.4** |
| device total [ms] | 34.466 | 34.426 | 30.956 | -40 us |
| production wall, calls 0..19 [ms] | 33.680 | 33.630 | 31.180 | -50 us |

Target delta **-72.7 us** against a largest control movement of 14.8 us.
V/C on the pair **5.979x -> 3.437x**. On the whole graph the two nodes are 171 us
of a 34.5 ms graph, so the end-to-end V/C barely moves (device total
1.1134x -> 1.1121x, production 1.0802x -> 1.0786x): **the end-to-end instrument
cannot resolve a 73 us effect on a 34 ms graph, and the conclusion rests on the
per-shape instrument instead.**

Closed since: the idle-gated acceptance ran **9/9 valid** and its target
numbers reproduce this session to the digit, so the converged-under-contention
session and the idle-gated session agree. Nothing in this directory is open.

## Numerical correctness

Every identity arm (5 rows values in `identity/`, `off` and `new` in
`identity2/`) produces byte-identical outputs, and those hashes equal the
**pre-0025** baseline recorded in RESULTS.md:

```
depth        b7f65d9794b1beabb80c450362520ae9
local_points 3c160e18f5ca637dc5bc6c11de7a40b6
mask         e2a03e2e3726444f6ec212e5ce6fd736
scale        b4cfcd922c536c97f32ceb9cfad19f3c
intrinsics   a65aa417a511bf3a8e7b8a46b0a21589
```

This is a real bit-exact check, not a same-binary one: the comparison is against
hashes produced before patches 0025/0026 existed. It is also the decisive
evidence that the dispatch reading is right — if `wg_denoms[0]` did not divide
the element count, `rows=4/8/16` would have dropped rows.

## Blast radius measured, not assumed

The shape gate fires on other models, so it was measured (`raw_blast_dust3r/`,
`raw_blast_pi4/`, 3 arms x 3 rounds each, also contaminated):

| model | shape | config | rows off -> new | off | **new** | CUDA | delta |
|---|---|---|---|---|---|---|---|
| dust3r | `MUL_MAT {262144,128}` | `f32 k=128 m=262144 ncols=4` | 1 -> 4 | 3078.1 | 3077.1 | 3639.3 | **-1.0 (0.03 %)** |
| pi4 | `MUL_MAT {262144,1}` | `f16 k=32 m=262144 ncols=1` | 2 -> 16 | 64.5 | **21.5** | 10.2 | **-43.0 (-66.7 %)** |
| pi4 | `MUL_MAT {262144,3}` | `f16 k=32 m=262144 ncols=3` | 2 -> 8 | 65.5 | **54.3** | 10.2 | **-11.3 (-17.3 %)** |
| pi4 | `MUL_MAT {65536,1}` | `f32 k=32 m=65536 ncols=1` | 1 -> 16 | 33.8 | **8.2** | 31.7 | **-25.6 (-75.7 %)** |
| pi4 | `MUL_MAT {131072,4}` | `f32 k=128 m=131072 ncols=4` | 1 -> 4 | 75.8 | 75.8 | 70.7 | **+0.0** |

pi4 total **-79.9 us**; `MUL_MAT {65536,1}` goes from V/C 1.07x to **0.26x**.
Both `k=128` rows are flat, which bounds the `k <= 128` threshold: at
`k = K_PER_ITER(4) x BLOCK_SIZE(32) = 128` every lane gets an iteration, so the
node is not lane-starved and cutting its workgroup count changes nothing.
Including `k=128` is harmless (measured twice) and not a win.

## Gates — all closed

| tier | result |
|---|---|
| moge2 / moge3 (`f16 q8_0`) | **12/12 PASS, 0 FAIL** |
| full fleet | 64/69 in the chain run + all 5 `CLI FAILED` cells re-run PASS = **69/69** |
| pi4 `--f16-act` | **4/4 PASS, 0 FAIL** |
| contract `test_capi` | **3/3 PASS** (cpu / cuda / vulkan) |
| contract `test_s2_independence` | **3/3 PASS** (cpu / cuda / vulkan) |

The chain's single run reported 5 fleet cells as `CLI FAILED` (not
`GATE: FAIL` — no metric was ever compared) and `test_s2_independence` on
Vulkan as `[FAIL] sanity runtime`. `e2e_gate_matrix.sh:119` discards the CLI's
output, so the reason is invisible in the matrix log; `run_gap_close.sh` re-ran
exactly those cells with the output **captured** (`logs/gate_gap_rerun.tsv`),
waiting for VRAM headroom and never killing a foreign process. Four of the five
were CUDA cells and `build-cuda` does not compile `ggml-vulkan.cpp` at all
(rebuilding it after 0025/0026 was a no-op), so they cannot be patch
regressions; the one Vulkan cell in the set (`mapanything q8_0`) re-ran PASS.
Every cell that ever failed in this session has now been observed PASS.

## Quiet acceptance — CLOSED (9/9 valid)

Three attempts, all kept:

| dir | gate | result |
|---|---|---|
| `raw_quiet/` | exactly as written | **0 arm-rounds** in 1.7 h (358 probes, all BUSY) |
| `raw_quiet2/` | nxnode excluded | **0 arm-rounds** in 0.5 h — `gnome-shell` at 6 % SM |
| `raw_quiet3/` | desktop baseline excluded | **9/9 arm-rounds `valid=1`** |

The first attempt's blockers were an external `loopmap-cli` CUDA job (99 % SM,
`compute_apps=3`) that comes and goes, and `nxnode.bin`'s 500 MiB compute
context, which `cotenant.py idle-check --max-compute 0` counts as a foreign
context. Nothing was killed and nothing was relaxed.

The third attempt excludes the desktop baseline through the runner's own
`--exclude-pid` mechanism (`IDLE_EXCLUDE_PIDS`, default **empty** = upstream
behaviour). It feeds `cotenant.py idle-check` / `summarize` **and** the `ncomp`
count, because the `summarize` branch writes the unfiltered `compute_apps` list
into its JSON. Excluded pids, all long-lived (22-39 days), none doing compute
work of its own: `4158` nxnode.bin, `2725` Xorg, `2911` gnome-shell, `5139`
chrome, `910823` qoder-cn-ide, `2764107` qoder-ide, `2343685` WeChatAppEx.
**Foreign compute jobs are NOT excluded** — an external `bench_official_eth3d.py`
plus its `loopmap-cli` children ran at 30-98 % SM with `compute_apps=1` during
this session, and the gate correctly refused them.

**9/9 valid**, all on attempt 1, arm order rotating by round:

| gate condition | threshold | observed |
|---|---|---|
| in-run busy clock median | >= 2500 MHz | **2565-2730** |
| co-tenant SM% median | <= 5 | **0.0** on every arm |
| foreign compute contexts | 0 | **0** on every arm |
| host busy cores | <= 12 | **3.91-8.44** |

| statistic | off | new | cu_ref | new-off |
|---|---|---|---|---|
| `MUL_MAT (350464,3)` [us] | 86.0 | **71.7** | 14.3 | **-14.3** |
| `MUL_MAT (350464,1)` [us] | 85.0 | **26.6** | 14.3 | **-58.4** |
| device total [ms] | 34.516 | 34.439 | 31.216 | -77 us |
| production wall [ms] | 33.630 | 33.620 | 31.540 | -10 us |

Target delta **-72.7 us**; every control within +/-15 us (max 14.5), so the
target delta is **5.0x** the largest control movement. `off` 86.0 / 85.0,
`new` 71.7 / 26.6 and `cu_ref` 14.3 / 14.3 reproduce the 20-round min-of-N
session **to the digit** — the converged-under-contention session and the
idle-gated session agree exactly. V/C on the pair **5.979x -> 3.437x**.

Numerical correctness, from the session's own 45 dumps: each arm is
byte-identical across its 3 rounds; **`off` and `new` are byte-identical to each
other**; the Vulkan arms match the **pre-0025** baseline 5/5; the CUDA arm
differs, as expected for a different backend's summation order.


### The strict gate IS attainable — today is machine state, not a broken gate

Three earlier sessions on this box satisfied the SAME strict gate (co-tenant
SM% <= 5, **0** foreign compute contexts, host busy cores <= 12, in-run
busy-clock median >= 2500 MHz), read back with header-mapped columns:

| session | valid arms | `n_compute` on valid rows | co-tenant SM% median on valid rows |
|---|---|---|---|
| 2026-12-12 `gpu_ts_attrib/raw_idle` | 36 / 40 | 0 | 0.0 - 3.0 % |
| 2026-12-12 `gpu_ts_attrib/raw_idle2` | 27 / 56 | 0 | 0.0 - 3.5 % |
| 2026-12-13 `vk_fa_lever2/raw` | 12 / 18 | 0 | 0.0 - 5.0 % |

Every one of those valid rows carries `n_compute=0`, i.e. `nxnode.bin` was NOT
holding a compute context then; today it holds 500 MiB and `--max-compute 0`
counts it. One caveat recorded so it is not misread later:
`vk_mm_lever1_2026-12-13/raw` has 18/20 `valid=1` rows whose co-tenant medians
are 17.5-38.5 %, but that run declared `co-tenant SM% <= 45`
(`logs/run_lever1_screen.log`) — it is evidence for the SCREEN gate only and
must never be cited as a strict-gate pass.
