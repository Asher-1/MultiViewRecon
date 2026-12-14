# `vk_fa_tile_2026-12-13` — FA tile-space closure + CONVT/GEMV root-cause probes

This directory holds the evidence for RESULTS.md **§27.7 / §27.8 / §27.9**: the
closure of the coopmat1 flash-attn tile space, and the in-situ root-cause
attribution of the two gap carriers that had never been investigated.

Three new **observation probes** were added for it (patches `0022`, `0023`,
`0024`). All three are default-off and change no dispatch, no shader and no
value, so they are bit-exact by construction — and that is verified, not argued
(§27.5: all 15 Vulkan arm-rounds of the lever-1/3 session hash identically to
the pre-0021 binary).

## What each probe answers

| probe | knob | question it answers |
|---|---|---|
| `0022` | `MAPGGML_VK_FA_NSG`, `MAPGGML_VK_FA_SMEM` | can the coopmat1 FA tile move at all, and does moving it help? |
| `0023` | `MAPGGML_VK_CONV_DEBUG` | what does `CONV_TRANSPOSE_2D {74,74,256}` actually run, with which operand types? |
| `0024` | `MAPGGML_VK_MMV_DEBUG` | what is `ne00` for the two worst-V/C MUL_MAT nodes, and how many workgroups do they launch? |

## Answers (short form; full numbers in RESULTS.md §27)

1. **FA tile space is CLOSED.** `nsg=8` (Bc=128) needs 51552 B of shared memory
   against the device's 49152 B, so `ggml_vk_flash_attn_coopmat_shmem_support`
   silently demotes it to `FA_SCALAR` — measured, not inferred:
   `path=scalar Br=8 Bc=32 row_split=1 wg=128`. `Br` is immovable because
   `flash_attn_cm1.comp` hard-codes `MatBr = 16` in both `coopMatMulAdd`s.
   `nsg=2` (Bc=32, row_split=2, wg=64) is legal but costs **> 10 min of
   single-threaded driver shader compile** on first use (ggml-vulkan has no
   pipeline-cache persistence), so it is disqualified on its own.
2. **`CONV_TRANSPOSE_2D` runs `src0=f32` on Vulkan and `src0=f16` on CUDA.**
   `src/vggt_graph.cpp:1325` gates `f16_weight_prefixes()` on the backend name
   being `CUDA*`, and patch 0007's k==s==2 4-GEMM path can only fire on an F16
   kernel. That is the whole 3.74x.
3. **`MUL_MAT {350464,3}` / `{350464,1}` have `ne00 = 32`, not 576**, and
   `groups_x = ne01 = 350464` means one workgroup per output row reading
   64 bytes of A. 309 GB/s against a 1008 GB/s peak → launch-rate bound at
   0.245 ns/workgroup, not bandwidth bound.

## Files

| file | what it is |
|---|---|
| `run_identity.sh` | prints the FA configuration each arm actually selects |
| `run_fa_tile_screen.sh` | the interleaved FA tile A/B (see the note below) |
| `run_rootcause_probe.sh` | one run that prints CONV + GEMV + FA configurations |
| `analyze_fa_tile.py` | per-shape / per-node / **per-round** device-time parser |
| `rootcause/` | the `run_rootcause_probe.sh` logs — the decisive evidence |
| `identity/` | the `run_identity.sh` logs |
| `raw_screen/` | the FA tile screening (3 `.ts`: `nsg8`, `cu_ref`, `base`) |
| `logs/identity.log`, `logs/screen.log`, `logs/rootcause.log` | runner logs |

## Reading `raw_screen/` honestly

Only three `.ts` files exist: `nsg8`, `cu_ref`, `base`. The `nsg2` arm was
**killed at 9 min 36 s** while still inside the driver shader compile (101 %
CPU, GPU at 10 %, no `.ts` written). `smem0` was never reached. So:

* `nsg8` is a **config** result (`path=scalar`), not a timing result — it is
  read only for the demotion, and its device times must NOT be compared with
  `base` because it ran a completely different shader.
* `base` and `cu_ref` are the same binary/config as the lever-1/3 session and
  are consistent with it (`base` FA 4080.7 us in `raw_lever13`, same tree).
* The screening is CONTAMINATED (an external `bench_tdx_eth3d.py` from another
  repository held 99 % SM for the whole session) and was never gated. No number
  in this directory is an acceptance number.

## The per-round table exists on purpose

`analyze_fa_tile.py --per-round` prints the control shapes **per round**, not
just the aggregate minimum. A fixed arm order inside a round makes the first arm
systematically the most contended one, and an aggregate table hides that
(AGENTS.md #91b). The lever-1/3 runner in `../vk_mm350k_lever3_2026-12-13/`
rotates the arm order across rounds for the same reason.
