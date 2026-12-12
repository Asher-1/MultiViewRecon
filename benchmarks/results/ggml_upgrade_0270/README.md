> **UPDATE 2026-12-12 (later the same day) — SHIPPED.** The verdict below
> ("should we upgrade? NO, not now") is the state at 15:23, when only the CPU
> path had been ported and the CUDA/Vulkan stacks had not been attempted. The
> port was then completed and the upgrade shipped: `third_party/ggml` is pinned
> at **v0.27.0 (`a05c992`)** with a **15-patch** stack (0001/0002/0003/0004/0006/
> 0008 regenerated, 0005/0007/0009/0010/0011/0012/0013 byte-identical, plus the
> two port overlays 0014 CUDA / 0015 Vulkan). The two defects the port exposed
> (a candidate build wired to CPU only, and the `ldc` / direct-F16-dst
> interaction) are fixed and recorded as AGENTS pitfalls #73 / #74. Measured
> evidence: `RESULTS.md` §22, `verify_ggml_patch_stack_0270_shipped.txt`,
> `gpu_5arm_report_2026-12-12.txt`, `fleet_base_vs_cand_2026-12-12.log`.
> The two "cheaper, higher-value items" the old verdict recommended were also
> done first (the contract tier was fixed, and the CPU line was re-anchored
> with a matched-protocol torch re-run and a post-0013 logger A/B).
>
> **UPDATE 2026-12-12 (acceptance run, SHIPPED binaries).** The acceptance
> criterion — moge2 and moge3 faster than the official pytorch-cuda arm on BOTH
> CUDA and Vulkan — was measured twice, each time in ONE alternating session on
> the shipped build dirs (min-of-30 per arm per round, min over 3 rounds, SM
> clock 2715-2730/3105 MHz sampled after every arm):
>
> | session | arch | torch fp32 | CUDA f16 | Vulkan f16 | CUDA q8_0 | Vulkan q8_0 |
> |---|---|---|---|---|---|---|
> | `../moge_gpu_ab_shipped_2q_2026-12-12/` | moge2 | 50.10 ms | **1.5063x** | **1.2310x** | **1.6094x** | **1.2645x** |
> | `../moge_gpu_ab_shipped_2q_2026-12-12/` | moge3 | 53.95 ms | **1.3901x** | **1.1570x** | **1.4765x** | **1.1847x** |
> | `../moge_gpu_ab_shipped_2026-12-12/` (f16-only replicate) | moge2 | 49.51 ms | 1.4850x | 1.2183x | — | — |
> | `../moge_gpu_ab_shipped_2026-12-12/` (f16-only replicate) | moge3 | 53.13 ms | 1.3690x | 1.1399x | — | — |
>
> The shipped fleet gate is `gate_shipped_fleet_0270.log` (69/69), cut per arch
> into `../moge2/gate_matrix_moge2_2026-12-12_0270.txt` and
> `../moge3/gate_matrix_moge3_2026-12-12_0270.txt` (6/6 each).

# 2026-12-12 — ggml 0.24.0 → 0.27.0 upgrade attempt: NOT SHIPPED (at 15:23), and here is the measured reason — SUPERSEDED, see the UPDATE above

Scope: the user asked to *try* upgrading the pinned `third_party/ggml`
submodule from **0.24.0** (`456172e`) to **0.27.0** (`a05c992`).

**The shipped pin is NOT changed.** `third_party/ggml` still sits at `456172e`
with the verified 13-patch stack, the three build dirs are untouched, and the
vk0013 gate log / CPU latency rows remain the shipped state. Every experiment
below ran in `/tmp` worktrees.

Method: the five-stage fail-stop pipeline (research → experimental tree +
patch chain → contract tier → parity tier → performance A/B), mapped onto this
repo's own tooling.

---

## 0. Verdict

| question | answer | evidence |
|---|---|---|
| Does `v0.27.0` exist upstream? | yes — tag `957b4b08`, commit `a05c9922` ("ggml : bump version to 0.27.0 (#1659)") | `git ls-remote --tags` |
| Does the 13-patch stack apply on 0.27.0? | **NO** — 6 of 13 patches conflict; **37 of 183 hunks (20.2%) reject** | `patch_replay_0270.txt`, `patch_reject_counts_0270.txt` |
| Is that a context drift (mechanical rebase) or a real port? | **real port.** The Vulkan backend was structurally refactored and the CUDA norm kernels were rewritten | §2 |
| Does the CPU path survive untouched? | **YES** — all four CPU patches (0010/0011/0012/0013) land 100%, and every rejected hunk is in `.cu` / `.comp` / `ggml-vulkan.cpp`, which a CPU build does not compile | §3 |
| Does a 0.27.0 CPU candidate build? | **YES**, clean, `ggml version: 0.27.0`, `a05c992-dirty` | `cand_configure.log`, `cand_build.log` |
| Is the CPU backend a gain or a regression? | **neither** — 4 cells within ±0.7%, i.e. inside the noise floor | `perf_ab_cpu_report.txt` |
| Is the CPU accuracy a regression? | **no** — 9/9 models PASS on both trees in one session; 6 of 9 are **line-for-line identical**, the rest differ only in the last printed digit | `gate_cpu_fleet_ab_both_trees.log` |
| Should we upgrade? | **NO, not now.** It buys nothing measurable on the one backend that ports for free, and costs a full re-port + full re-gate of the CUDA and Vulkan stacks | §5 |

---

## 1. Research (stage 1)

`v0.27.0` exists. `0.24.0 → 0.27.0` is **476 files changed, +66,263 / −29,736**.

Churn on the files our 13 patches touch:

| file | 0.24.0 → 0.27.0 |
|---|---|
| `src/ggml-vulkan/ggml-vulkan.cpp` | **+1415 / −5695** (20964 → 16684 lines) |
| `src/ggml-cuda/ggml-cuda.cu` | +485 / −118 |
| `src/ggml-cuda/norm.cu` | +179 / −119 |
| `src/ggml-cpu/ops.cpp` | +424 / −76 |
| `src/ggml-cuda/pad.cu` | +41 / −38 |
| `src/ggml-cuda/im2col.cu` | +38 / −35 |
| `src/ggml.c` | +68 / −17 |
| `src/ggml-cpu/ggml-cpu.c` | +46 / −40 |
| `include/ggml.h` | +16 / −0 |
| `src/ggml-cuda/conv2d-transpose.cu` / `.cuh`, `src/ggml-cuda/im2col.cuh`, `include/ggml-cuda.h`, `include/ggml-vulkan.h` | unchanged |

`include/ggml-cuda-refiner.h` and `include/ggml-vk-refiner.h` exist in neither
upstream commit — they are created by our patch 0002, not deleted by the
upgrade.

Upstream did **not** absorb any of our levers: `git grep -i replicate` over
`include/ggml.h` + `src/ggml.c` returns nothing in 0.27.0, exactly as in 0.24.0,
so the third `GGML_OP_PAD` mode (patches 0004 / 0009 / 0011) is still ours to
carry.

---

## 2. Patch chain (stage 2) — the blocker

### 2.1 The harness is validated by a control arm first

`patch_replay_0240_CONTROL.txt` replays the same stack on the CURRENT base
`456172e`: **13/13 applied, 0 not applicable**. Without that control a failure
on 0.27.0 could have been the harness's fault.

### 2.2 The result on 0.27.0

`patch_replay_0270.txt` (plain apply, both a fail-stop pass and a
continue-past-failures pass) and `seq_3way.sh` (sequential `--3way`, the
production applier's merge mode) both give **7 applied, 6 conflicted**:

| patch | hunks | rejected | rejected files |
|---|---|---|---|
| `0001-ggml-generic-kernels` | 48 | **12** | `ggml-vulkan.cpp`, `vulkan-shaders-gen.cpp`, `ggml-cuda/im2col.cu`, `ggml-cuda/norm.cu` |
| `0002-ggml-pi4-refiner-and-submconv` | 77 | **18** | `ggml-vulkan.cpp`, `vulkan-shaders-gen.cpp`, `ggml-cuda.cu` |
| `0003-ggml-pi4-refiner-pool-and-tc-bias` | 16 | **1** | `ggml-cuda.cu` |
| `0004-ggml-generic-pad-replicate` | 8 | **3** | `ggml-cuda/pad.cu` |
| `0005-ggml-generic-f16-gemm-fp32-accum` | 4 | 0 | — |
| `0006-ggml-generic-im2col-adjacent-iow` | 3 | **1** | `ggml-cuda/im2col.cu` |
| `0007-ggml-generic-convt-gemm` | 3 | 0 | — |
| `0008-ggml-generic-vk-im2col-adjacent-ow` | 9 | **2** | `ggml-vulkan.cpp`, `vulkan-shaders/im2col.comp` |
| `0009-ggml-generic-vk-pad-replicate` | 2 | 0 | — |
| `0010-ggml-generic-cpu-im2col-row-split` | 2 | 0 | — |
| `0011-ggml-generic-cpu-pad-replicate` | 1 | 0 | — |
| `0012-ggml-generic-cpu-perf-logger` | 7 | 0 | — |
| `0013-ggml-generic-cpu-convt-gemm` | 3 | 0 | — |
| **TOTAL** | **183** | **37 (20.2%)** | |

Two measurement traps were hit and are recorded so the numbers are not
misread:

* **`--3way` is not a rescue.** `apply_ggml_patches.sh` gates on
  `git apply --check` FIRST and only then calls `--3way`, so a patch that
  survives only via 3-way would still be classified "superseded" and SKIPPED —
  which silently drops its NEW files (AGENTS pitfall #40). The patch FILES
  must be regenerated regardless.
* **An isolated per-patch `--3way` test is pessimistic for 0002/0003**,
  because it deletes the new files 0001/0002 created. The sequential replay in
  `seq_3way.sh` resets after each conflict for the same reason, so the
  authoritative counts are the `reject_count.sh` ones, which do NOT reset and
  therefore keep the prerequisites alive.

### 2.3 Conflict classification — this is a port, not a rebase

* **`ggml-vulkan.cpp` (0001, 0002, 0008) — SEMANTIC / STRUCTURAL.** Upstream
  shrank the file by 20% and extracted `ggml-vulkan-buffers.cpp`,
  `ggml-vulkan-debug.cpp`, `ggml-vulkan-common.h`, `ggml-vulkan-types.h` and
  `ggml-vulkan-push-constants.h`. Two of 0001's rejected hunks sit at source
  lines 20322 / 20491, i.e. beyond the new file's 16684 lines — their target
  code no longer exists at that location. `ggml_vk_im2col`, `ggml_vk_pad` and
  `ggml_vk_get_rows` still exist (lines 11756 / 10656 / 9828), so the ops are
  there but the surrounding structure moved.
* **`src/ggml-cuda/norm.cu` (0001, 4 rejected hunks) — SEMANTIC.** Upstream
  rewrote `norm_f32`: it now takes `nchannels` / `nsamples`, loops over
  `sample` / `channel` with grid clamping and uses per-row `xc` / `dstc`
  pointers. Our hunk templates the OLD signature, so the F16 norm /
  group_norm lever (a measured pi4 lever) has to be **re-implemented** against
  the new kernel, not re-diffed.
* **`src/ggml-cuda/im2col.cu` (0001, 0006) — SIGNATURE DRIFT.** Upstream added
  an `int64_t N` parameter to `im2col_kernel`; the patch context carries the
  old signature. Small and mechanical.
* **`src/ggml-cuda/pad.cu` (0004), `src/ggml-cuda/ggml-cuda.cu` (0003)** —
  context drift.

`0002` alone is **3978 lines / 26 files** (the whole pi4 CUDA + Vulkan refiner
stack: 9 new `refiner_*.comp` shaders, `refiner_idx.cu`, `submconv*.cu`,
`refiner_pool.cu`, plus `mul_mm_cm2.comp` / `norm.comp` / `norm_subgroup.comp`),
and `0003` is 401 more. Re-porting those two is the bulk of the work, and
`0001` is the foundation everything else builds on.

---

## 3. Contract tier (stage 3) — a pre-existing defect, not a regression

`build-cpu/bin/test_capi` and `build-cpu/bin/test_s2_independence` were run on
both trees with the same GGUF:

* with `moge2-f16.gguf` both trees fail identically (the tests hardcode `S=2`,
  moge2 is monocular and the builder refuses) — not a usable probe;
* with `pi3-f16.gguf` both trees **SIGSEGV at the same point** (after
  `graph built: 8810 nodes`), exit 139.

So the two contract binaries are broken on BOTH bases. Per the pipeline's hard
rule this is a **known pre-existing defect**, not an upgrade regression, and it
is recorded here rather than counted against 0.27.0
(`contract_test_{capi,s2}_pi3_{BASE,CAND}.log` — the two logs are the same
failure).

**The contract tier therefore has no usable signal in this repo today**, and
that is itself a finding: an upgrade would have no C-API-level regression net
until `test_capi` is fixed.

---

## 4. Parity tier (stage 4) — 0.27.0's CPU path is numerically equivalent

### 4.1 moge2 / moge3 × f16 / q8_0, CPU only

`gate_cpu_moge2_moge3_cand_0270.log` — the 0.27.0 candidate, CPU backend only:
**`MATRIX: 4/4 PASS, 0 FAIL`**, thresholds untouched.

Line-by-line against the vk0013 baseline (`gate_matrix_moge_vk0013_final_2026-12-12.log`),
**6 of 40 lines differ**, all in the last printed digit:

| cell | metric | 0.24.0 | 0.27.0 |
|---|---|---|---|
| moge2 f16 | `intrinsics fx` / `fy` | cpp 1.2025533 | cpp 1.2025535 |
| moge3 f16 | `local_points` / `depth` max | 0.01014 | 0.01015 |
| moge3 q8_0 | `local_points` / `depth` max | 0.32376 | 0.32375 |

**Every `med_rel`, every `rel`, every `mask disagree` and every `scale` is
identical.** That is the same magnitude as the patch-0012 → patch-0013 delta.

### 4.2 All nine models, CPU f16, both trees, ONE session

`gate_cpu_fleet_ab_both_trees.log` (`cpu_fleet_ab.sh` alternates the two trees
per arch so no session drift can favour one):

| arch | base 0.24.0 | cand 0.27.0 | differing lines |
|---|---|---|---|
| vggt-omega | PASS | PASS | **0** |
| pi3 | PASS | PASS | **0** |
| pi3x | PASS | PASS | **0** |
| mapanything | PASS | PASS | **0** |
| vggt-1b | PASS | PASS | **0** |
| dust3r | PASS | PASS | **0** |
| pi4 | PASS | PASS | 5 (all `max`/`mean`, gates far away) |
| moge2 | PASS | PASS | 2 (last digit) |
| moge3 | PASS | PASS | 2 (last digit) |

**9/9 PASS on both trees; 6 of 9 are line-for-line identical.** pi4's five
moved rows are `local_points` max 0.60612 → 0.60814 (gate 0.047 on `med_rel`,
which is unchanged at 0.00502), `points` max 0.62948 → 0.67749 (`med_rel`
0.03455 → 0.03461, gate 0.49), `tracks_3d` mean 0.050419 → 0.051262 (gate
0.15) — consistent with the chaotic-refiner behaviour AGENTS pitfall #29
describes, and nowhere near a threshold.

---

## 5. Performance A/B (stage 5) — the CPU backend is a wash

`perf_ab_cpu_report.txt` / `ggml_base_ab.sh`: `bench_latency.py --repeats 12
--warmup 3`, frames `/tmp/frames518_s1.bin` (S=1, 518x518), arms **alternating
inside each round with the arm order flipped every round**, min over the
per-iteration times then min over 3 rounds.

| model | quant | 0.24.0 ms | 0.27.0 ms | delta | ratio |
|---|---|---|---|---|---|
| moge2 | f16 | 2127.56 | 2140.95 | +13.39 | **0.9937x** |
| moge2 | q8_0 | 2139.91 | 2140.98 | +1.07 | **0.9995x** |
| moge3 | f16 | 2375.36 | 2370.17 | −5.19 | **1.0022x** |
| moge3 | q8_0 | 2381.76 | 2372.68 | −9.08 | **1.0038x** |

**Verdict: NO REGRESSION, and NO GAIN.** Every cell is within ±0.7%, i.e.
inside the run-to-run spread visible in the per-round column (moge2 base alone
spans 2127.56 / 2147.76 / 2145.18). The pipeline's threshold is +5% with a 3%
noise floor; nothing here is close to either.

The two arms differ **only in the ggml base version**: the candidate carries
the same CPU-path patch content (0010/0011/0012/0013 land clean, and the
`ggml.h` / `ggml.c` hunks of 0001 and 0004 — which declare
`ggml_get_rows_typed` and `ggml_pad_ext_replicate`, both hard-required by
`src/vggt_graph.cpp` — also land).

---

## 6. Why the answer is "not now"

1. **Zero measured benefit on the backend that ports for free.** CPU is
   ±0.7% (noise) and numerically equivalent across all nine models.
2. **The CUDA and Vulkan stacks are the entire value of this repo's ggml
   work, and they are the part that breaks.** 37 rejected hunks, including a
   structural Vulkan refactor and a rewritten CUDA norm kernel. The levers that
   would need re-porting are exactly the measured ones: CUDA im2col adjacent-iow
   (0006), CUDA/Vulkan pad-replicate (0004/0009), Vulkan im2col adjacent-ow
   (0008), CUDA F16 norm/group_norm + `get_rows_vec` (0001), and pi4's whole
   refiner/submconv stack (0002/0003).
3. **The re-validation cost is the five-piece suite for every affected model**
   (AGENTS iron rule #2), not just a re-gate: pi4 alone is kart 9/9 + teaser
   9/9 + f16act 3/3 + tracking 9/9 + the fleet Vulkan set, and every other
   model shares `ggml.c` / `ggml-cpu.c` / `ops.cpp` / `ggml-cuda.cu` /
   `ggml-vulkan.cpp`.
4. **There is no contract-tier safety net today** (§3) — `test_capi` and
   `test_s2_independence` segfault on both bases.

### What would have to happen for a real 0.27.0 upgrade

| step | work |
|---|---|
| 1 | Re-port `0001` against 0.27.0: the CUDA F16 norm/group_norm kernels must be **re-implemented** on the new `norm_f32` (nchannels/nsamples + grid clamping), the `im2col_kernel` template re-diffed against the new `int64_t N` signature, and the 5 `ggml-vulkan.cpp` hunks relocated into the split files |
| 2 | Re-port `0002` + `0003` (4379 lines, 32 files) — pi4's CUDA + Vulkan refiner; then re-run pi4's full gate set and re-measure its latency |
| 3 | Re-diff `0004` (CUDA pad-replicate), `0006` (CUDA im2col tiling), `0008` (Vulkan im2col tiling) and re-measure each lever's microbench, because a re-ported lever is not the lever that was measured |
| 4 | Regenerate every patch file with the temp-index method and require `verify_ggml_patch_stack.sh` → `RESULT: PASS` with zero skipped |
| 5 | Rebuild all three build dirs, then the full five-piece suite for all nine models, and diff every gate log against the vk0013 baseline |
| 6 | Fix `test_capi` / `test_s2_independence` first so there is a contract-tier net at all |

### Recommended sequence

Do **not** open the upgrade as one task. Two cheaper, higher-value items come
first:

1. **Fix the contract tier.** `test_capi` segfaults on both bases; until it
   runs, no ggml change of any kind has a C-API-level regression net.
2. **Keep the CPU line moving**, where the measured headroom is
   (RESULTS.md §21.12: conv family +389.55, linears +238.43, ADD +138.26,
   UNARY +85.58 still open, plus the missing matched-protocol torch re-run and
   the missing post-0013 CPU logger re-anchor).

---

## 7. Files

| file | what |
|---|---|
| `try_upgrade_replay.sh` | plain-apply replay of the stack on an arbitrary base, fail-stop + continue passes |
| `patch_replay_0240_CONTROL.txt` | the CONTROL arm: 13/13 applied on the current base `456172e` |
| `patch_replay_0270.txt` | the same replay on `a05c992`: 7 applied, 6 not applicable |
| `probe_3way.sh`, `seq_3way.sh` | isolated and sequential `--3way` probes |
| `reject_count.sh`, `patch_reject_counts_0270.txt` | sequential `--reject` replay with prerequisites preserved; per-file and per-hunk reject counts + conflict classification |
| `cand_configure.log`, `cand_build.log` | the 0.27.0 CPU candidate tree (`/tmp/mvr027`) configuring and building clean |
| `contract_test_{capi,s2}_pi3_{BASE,CAND}.log` | stage 3 — identical segfault on both bases (pre-existing defect) |
| `gate_cpu_moge2_moge3_cand_0270.log` | stage 4 — 4/4 PASS on the candidate |
| `cpu_fleet_ab.sh`, `gate_cpu_fleet_ab_both_trees.log` | stage 4 — all nine models, CPU f16, both trees, one session |
| `ggml_base_ab.sh`, `parse_base_ab.py`, `perf_ab_cpu_report.txt`, `perf_ab_cpu_run.log` | stage 5 — the CPU base-version A/B |
| `verify_ggml_patch_stack_0270_shipped.txt` | the authoritative stack check on the SHIPPED tree (15/15, zero skipped, byte-identical, reverse to pristine) |
| `gate_shipped_fleet_0270.log`, `gate_shipped_pi4_f16act_0270.log` | the full-fleet gate on the shipped 0.27.0 binaries (69/69) and pi4's `--f16-act` tier (4/4) |
| `contract_shipped/` | the contract tier re-run on the SHIPPED binaries: `test_capi` + `test_s2_independence` x CPU/CUDA/Vulkan with `pi3-f16.gguf` (the model that segfaulted before the fix) — all PASS |
| `verify_ggml_patch_stack_0270_shipped_final.txt` | the stack check re-run at the end of the acceptance session (15/15, byte-identical, reverse to pristine, RESULT: PASS) |
| `gpu_5arm_ab.sh`, `gpu_ab/`, `gpu_5arm_report_2026-12-12.txt` | the five-arm (torch / base / cand × CUDA / Vulkan) same-session A/B on the CANDIDATE tree |
| `../moge_gpu_ab_shipped_2q_2026-12-12/`, `../moge_gpu_ab_shipped_2026-12-12/` | the two acceptance sessions on the SHIPPED binaries (f16+q8_0, and the f16-only replicate) |
