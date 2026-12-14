# Lever 1 — MUL_MAT dst={1024,1370}: the Vulkan GEMM/coopmat path

RESULTS.md §23.1 ranked the shapes that carry the moge2 Vulkan/CUDA gap from the
patch-0016 **in-situ device timestamps** and put ONE shape at ~45 % of it:

| shape | n | CUDA us/node | Vulkan us/node | V/C | Δ ms | share of gap |
|---|---|---|---|---|---|---|
| MUL_MAT dst={1024,1370} | 120 | 44.31 | 74.57 | 1.68x | +3.632 | 45.1 % |

This directory holds the evidence for the lever that closes it.

## What was measured, and with which judge

* **Judge** — patch-0016 device timestamps only, grouped by (op, ne0..ne3) with
  the same min-over-instrumented-calls statistic `shape_delta.py` uses for
  §23.1. A per-op microbench is NOT used to rank anything (AGENTS.md #87).
* **Protocol** — one session, one binary, one GGUF (`moge2-f16`, 518x518, S=1),
  40 calls per process, `MAPGGML_GPU_TS_DUMP_AT=20` so calls 0..19 are
  uninstrumented production calls and 20..39 carry the timestamps. The
  production reference is the min over the uninstrumented steady calls
  `[2, 19)`; the device numbers are the min over the instrumented ones.
* **Gates** — §21.7 in-run busy-clock median ≥ 2500 MHz, co-tenant SM% ≤
  `IDLE_SM_MAX` with 0 foreign compute contexts (measured DURING the arm from
  the arm's own pmon file, restricted to the intervals in which the benchmark
  pid existed), host busy cores ≤ `HOST_BUSY_CORES_MAX`. An arm that never gets
  a quiet GPU is SKIPPED, never run polluted.
* **Arms** — every arm is the SAME binary; the only difference is the
  patch-0017 probe env (and, for the final A/B, patch 0018's control arm).
  The order rotates per round so a drift cannot be attributed to one arm.

## Files

| file | what |
|---|---|
| `run_mm_variant.sh` | the idle-gated arm runner (protocol copied from `run_gpu_ts_attrib_idle.sh`) |
| `analyze_mm_variant.py` | per-shape in-situ attribution per arm + production min-of-N |
| `raw/` | the **screening** session — 6 arms x 3 rounds, co-tenant 17-38 %, NOT a conclusion |
| `raw_confirm/` | the quiet-GPU confirmation session (new default vs `MAPGGML_NO_MM_OCCUPANCY=1` vs CUDA) |
| `logs/` | runner logs, gate logs |
| `report_screen.json` | machine-readable screening result |

## The k split (why the §23.1 row is really two rows)

The record format carries the dst `ne` only, but `dst={1024,1370}` is 96
qkv/proj GEMMs (k=1024) plus 24 fc2 GEMMs (k=4096) — same dst shape, 4x the
inner product. `analyze_mm_variant.py` splits them STRUCTURALLY, not
statistically: a `{1024,1370}` MUL_MAT whose previous MUL_MAT in graph order is
the `{4096,1370}` fc1 output is that block's fc2 (fc1 -> GELU -> fc2).

## The finding (screening, polluted — see `raw/arms.tsv` for the co-tenant)

Target shape, device time, min over 3 rounds, at the co-tenant of the round that
produced the minimum:

| arm | tile | grid | target us (120 nodes) | vs base |
|---|---|---|---|---|
| `base` (upstream) | L 128x128 | 8x11 = **88** | 10515 | 1.00 |
| `tile_m` | M 64x64 | 16x22 = **352** | **5694** | **0.54** |
| `tile_s` | S 32x32 | 32x43 = 1376 | 10308 | 0.98 |
| `splitk2` | L + split_k=2 | 176 | 8641 | 0.82 |
| `bf16` | L, B as F16 | 88 | 10050 | 0.96 |
| `cu_ref` (CUDA) | — | — | 5517 | 0.52 |

The rule cannot be "always prefer the small tile": `dst={4096,1370}` (L grid
32x11 = 352, already full) is 6 % SLOWER on the M tile, and the S tile is a
wash at ~4x the shared-memory traffic. It is occupancy — which is exactly what
patch 0018 encodes.

**Bit-exactness** — all five model outputs of `base`, `tile_m`, `tile_s` and
`bf16` are md5-identical (the tile size does not change the k accumulation
order; the B-type change moves the same float→half rounding into a separate
kernel). `splitk2` and `cu_ref` differ, as expected.
