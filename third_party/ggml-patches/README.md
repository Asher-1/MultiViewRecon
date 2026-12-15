# ggml patch stack

Every change to the vendored ggml (`third_party/ggml`, pinned @ `a05c992`,
v0.27.0 since 2026-12-12) travels as a git patch in this directory.
`scripts/apply_ggml_patches.sh` applies `*.patch` (top level only, sorted order,
idempotent) at CMake configure time; `scripts/verify_ggml_patch_stack.sh` is
the authoritative iron-rule check (replay from HEAD must be byte-identical to
the live worktree, reverse must return to pristine HEAD, zero patches skipped).

## Active stack (2026-12-15): FOUR patches — one per backend — on v0.27.0

The 18 numbered patches that had accumulated on v0.27.0 (the 0.24->0.27 ported
stack 0001..0015 + the 2026-12-14 hardware merge 0016/0017 + 0018) were
consolidated into ONE patch per backend. The split is the FILE boundary, not a
hunk split: all 47 files the stack touches belong to exactly one bucket and no
file is edited from two buckets, so `git diff --cached` per bucket reproduces
the worktree byte-for-byte. Verified `RESULT: PASS` — 4/4 applied, zero
skipped, replay byte-identical to the live worktree, reverse back to pristine
HEAD; the live worktree is byte-for-byte what it was before the merge, so no
build or gate had to be re-run.

| file | files | +/- | what it carries |
|---|---|---|---|
| `0001-ggml-generic.patch` | `include/ggml.h`, `src/ggml.c` (2) | +59 / -5 | core-op API only: `ggml_get_rows_typed` (explicit result type) and `ggml_pad_ext_replicate` (`GGML_OP_PAD` mode 2, edge clamp) |
| `0002-ggml-cuda.patch` | `include/ggml-cuda*.h`, `src/ggml-cuda/*` (18) | +2376 / -74 | every CUDA lever: conv_transpose k==s fast path, TF32 env knob, `ggml_get_rows_typed` CUDA impl (+ narrow-row grid-stride), norm/group-norm F16, GN multi-block + im2col F16 src, cuBLAS direct-F16 dst, pi4 submconv (custom op + tensor-core + bias), refiner GPU index build + fused refiner pool, `pad_replicate` mode, f16-GEMM FP32-accum (opt-in), im2col adjacent-iow, k==s==2 convt-GEMM, 0.27.0 repoint hunks, per-node device timestamps (`%globaltimer`) |
| `0003-ggml-vulkan.patch` | `include/ggml-vulkan.h`, `include/ggml-vk-refiner.h`, `src/ggml-vulkan/*` (23) | +3423 / -70 | every Vulkan lever: norm/group-norm F16, get_rows vec narrow-row, im2col F16 src, pi4 refiner (conv0 device idx, bins, pool chain, fill, fused sync; coopmat2 fused row-gather GEMM; subgroup-per-row NORM), `pad.comp` mode 2, im2col adjacent-ow, 0.27.0 repoint hunks, per-node timestamps + every probe/lever (matmul tile/B-type/split-k probe, occupancy tile, FA probe + opt-in F16 K/V scratch, B-F16 pre-convert, coopmat1 tile probe, conv probe, GEMV probe, rows-per-workgroup knob + launch-bound default) |
| `0004-ggml-cpu.patch` | `src/ggml-cpu/*` (4) | +1156 / -50 | every CPU lever: im2col row split, `pad_replicate` mode, per-node wall-clock perf logger, k==s==2 convt-GEMM, AVX2 gelu-erf, 3x3 interior im2col fast path + NT stores, direct 3x3 F32 conv with fused replicate pad + bias (`op_params[6]`/`[7]`), explicit AVX2 4x3 F32 SGEMM microkernel (bit-exact) |

All four are applied for every build (all 9 models); the split is
organisational — a reader can see at a glance which ggml changes a given
backend depends on. Upstream rebase therefore has one conflict surface per
backend.

**Env control arms** (each lever carries its own same-binary control, pitfall
#62; the measured numbers and known costs live in `benchmarks/RESULTS.md`):
CUDA — `MAPGGML_F16_GEMM_ACC32`, `MAPGGML_NO_IM2COL_TP4`, `MAPGGML_NO_CONVT_GEMM`,
`MAPGGML_NO_GNMB`, `MAPGGML_GPU_TS`/`_OUT`/`_DUMP_AT`/`_STRIDE` and the
`MAPGGML_NO_*` arms for the pi4 paths. Vulkan — `MAPGGML_VK_NO_IM2COL_TP4`,
`MAPGGML_NO_PADREP`, `MAPGGML_NO_NORM_SG`, `MAPGGML_NO_GET_ROWS_VEC`,
`MAPGGML_VK_MM_TILE`/`_BTYPE`/`_SPLITK`/`_DEBUG`, `MAPGGML_NO_MM_OCCUPANCY`,
`MAPGGML_VK_FA_DEBUG`/`_TS_SPLIT`, `MAPGGML_VK_FA_F16_KV` (opt-in, measured
NEGATIVE), `MAPGGML_NO_MM_B_F16`, `MAPGGML_VK_FA_NSG`/`_SMEM`,
`MAPGGML_VK_CONV_DEBUG`, `MAPGGML_VK_MMV_DEBUG`, `MAPGGML_VK_MMV_ROWS`,
`MAPGGML_NO_MMV_ROWS`. CPU — `MAPGGML_NO_CPU_IM2COL_ROWSPLIT`,
`MAPGGML_NO_CPU_PAD_REPLICATE`, `MAPGGML_CPU_PERF_LOGGER`,
`MAPGGML_NO_CPU_CONVT_GEMM`, `MAPGGML_NO_AVX2_GELU_ERF`,
`MAPGGML_NO_IM2COL_3X3_FAST`, `MAPGGML_NO_IM2COL_NT`,
`MAPGGML_NO_CPU_CONV_DIRECT`.

## Old number -> backend patch (mapping)

The vendored sources still carry `// mapggml patch 00NN` comments naming the
OLD numbers (91 sites), and reports / `RESULTS.md` / `AGENTS.md` quote the old
patch ids and the older lever ids. **Do NOT renumber the comments** (that would
be a hand-edit of the vendored tree); resolve them with the tables below.

### The 18-patch 0.27.0 stack (2026-12-14) -> new bucket

| old patch | now in |
|---|---|
| `0001-ggml-generic-kernels` | `0001` generic (`ggml.h`/`ggml.c`) + `0002` cuda + `0003` vulkan |
| `0002-ggml-pi4-refiner-and-submconv` | `0002` cuda + `0003` vulkan |
| `0003-ggml-pi4-refiner-pool-and-tc-bias` | `0002` cuda |
| `0004-ggml-generic-pad-replicate` | `0001` generic + `0002` cuda |
| `0005-ggml-generic-f16-gemm-fp32-accum` | `0002` cuda |
| `0006-ggml-generic-im2col-adjacent-iow` | `0002` cuda |
| `0007-ggml-generic-convt-gemm` | `0002` cuda |
| `0008-ggml-generic-vk-im2col-adjacent-ow` | `0003` vulkan |
| `0009-ggml-generic-vk-pad-replicate` | `0003` vulkan |
| `0010-ggml-generic-cpu-im2col-row-split` | `0004` cpu |
| `0011-ggml-generic-cpu-pad-replicate` | `0004` cpu |
| `0012-ggml-generic-cpu-perf-logger` | `0004` cpu |
| `0013-ggml-generic-cpu-convt-gemm` | `0004` cpu |
| `0014-ggml-0270-cuda-repoint` | `0002` cuda |
| `0015-ggml-0270-vulkan-repoint` | `0003` vulkan |
| `0016-ggml-cuda-gpu-node-timestamps` | `0002` cuda |
| `0017-ggml-vulkan-timestamps-probes-and-levers` | `0003` vulkan |
| `0018-ggml-generic-cpu-avx2-gelu-erf` | `0004` cpu |

### The 21 per-lever ids (pre-2026-11-27) -> new bucket

| old lever id | lever | now in |
|---|---|---|
| 0001 | CUDA conv_transpose k==s fast path | `0002` cuda |
| 0002 | TF32 disable env knob | `0002` cuda |
| 0003 | CUDA fused submconv custom op (`ggml_cuda_submconv_fun`) | `0002` cuda |
| 0004 | `ggml_get_rows_typed` API + narrow-row grid-stride | `0001` generic + `0002` cuda |
| 0005 | CUDA norm / group-norm F16 in/out | `0002` cuda |
| 0006 | Vulkan norm F16 | `0003` vulkan |
| 0008 | Vulkan group-norm F16 | `0003` vulkan |
| 0009 | CUDA refiner GPU index build | `0002` cuda |
| 0010 | CUDA submconv tensor-core fused (`ggml_cuda_submconv_tc_fun`) | `0002` cuda |
| 0011 | CUDA GN multi-block + im2col F16 src | `0002` cuda |
| 0012 | Vulkan get_rows vec narrow-row | `0003` vulkan |
| 0013 | Vulkan im2col F16 src | `0003` vulkan |
| 0014 | Vulkan refiner conv0 device idx | `0003` vulkan |
| 0015 | Vulkan subgroup-per-row NORM (ne00 <= 64) | `0003` vulkan |
| 0016 | Vulkan refiner bins on device | `0003` vulkan |
| 0017 | Vulkan refiner pool on device | `0003` vulkan |
| 0018 | Vulkan refiner pool chain | `0003` vulkan |
| 0019 | Vulkan refiner fill on device | `0003` vulkan |
| 0020 | Vulkan coopmat2 fused row-gather GEMM | `0003` vulkan |
| 0021 | Vulkan refiner fused sync point | `0003` vulkan |
| 0022 | CUDA mul_mat direct F16 dst (cuBLAS) | `0002` cuda |
| 0007 | negative result (Vulkan fused submconv), never active; see `benchmarks/results/pi4/p0007_negative/` | — |

### Removed archives (2026-12-15)

Three historical archive directories were deleted: they were superseded text of
the same lines (never applied — the scripts glob top-level `*.patch` only) and
had no remaining functional role. They stay recoverable from git history:

```
git show f1b26d3:third_party/ggml-patches/archive-2026-11-27_per-lever/<file>
git show 3f26f78:third_party/ggml-patches/archive-2026-12-12_0.24.0-stack/<file>
git show 38680eb:third_party/ggml-patches/archive-2026-12-14_pre-hardware-merge/<file>
```

## Regenerating / adding a change

`bash scripts/merge_patches_by_backend.sh <out_dir>` regenerates the four
bucket patches from the live worktree via a TEMP index (HEAD + `git apply
--cached` of every top-level patch, then `git diff --cached -- <bucket
paths>`; `GIT_INDEX_FILE` verified `<unset>` afterwards). To add a change:
edit the ggml worktree, extract it as a new numbered patch following pitfall
#17 if you want a reviewable delta, then re-merge; or re-merge directly. Never
hand-edit a bucket patch file. Afterwards `bash
scripts/verify_ggml_patch_stack.sh` must print `RESULT: PASS`.

Build note: `src/ggml-cuda/CMakeLists.txt` collects sources with a
configure-time `file(GLOB *.cu)`, so a patch that ADDS a `.cu` file requires
re-running the configure step once (`cmake -S <repo> -B <build>`); CPU / Vulkan
builds do not compile `ggml-cuda` and need nothing.

## Traps worth remembering (all still in force inside the buckets)

* `numpy`-style reshape vs ggml permute, and the other pitfalls live in
  AGENTS.md §4 — the ones that bit THIS stack:
  * `ldc = nb1 / sizeof(float)` is only right for an F32 dst; the
    direct-F16-dst path needs `sizeof(cuda_t)` (0.27.0 port, now in `0002`).
  * `pad.comp` dispatches on `p.circular` as a MODE (0/zero, 1/circular,
    2/replicate), not a bool — a `!= 0u` test silently turns mode 2 into
    circular padding (`0003`).
  * `im2col.comp` shares specialization id 0 between
    `layout(local_size_x_id = 0)` and `constant_id = 0 BLOCK_SIZE` — the
    effective `local_size_x` is `BLOCK_SIZE` (32), not 512; `NUM_ITER` and the
    wrap chain are load-bearing (`0003`).
  * 0.27.0's `GGML_OP_CUSTOM` `supports_op` case did not exist upstream; the
    scheduler refuses every tagged submconv / refiner-pool node without it
    (`0002`).
