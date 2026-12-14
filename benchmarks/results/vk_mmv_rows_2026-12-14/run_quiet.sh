#!/usr/bin/env bash
# run_quiet.sh — IDLE-GATED acceptance session for patches 0025 + 0026.
#
# Delegates to benchmarks/results/vk_mm_lever1_2026-12-13/run_mm_variant.sh,
# which is the repo's established idle-gated arm runner: it waits for a quiet
# GPU (co-tenant SM% <= IDLE_SM_MAX AND 0 foreign compute contexts), runs the
# arm, and then RE-CHECKS the three gates from the data it collected DURING the
# arm (in-run busy-clock median >= GATE_MHZ, co-tenant SM% + foreign compute,
# host busy cores <= HOST_BUSY_CORES_MAX). An arm that never gets a quiet GPU is
# SKIPPED, never run polluted; an attempt that fails a gate is retried up to
# MAX_RETRY times. The arm order rotates by round.
#
# Because patch 0026 is DEFAULT-ON, the control arm is MAPGGML_NO_MMV_ROWS=1,
# which restores BOTH the upstream NUM_ROWS spec constant and the upstream
# dispatch grid (verified in identity2/).
#
# Nothing here kills a foreign process. If the GPU never frees up, every arm is
# skipped and this session reports that honestly.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/vk_mmv_rows_2026-12-14
RUNNER=$REPO/benchmarks/results/vk_mm_lever1_2026-12-13/run_mm_variant.sh
mkdir -p "$HERE/logs"

OUT=$HERE/raw_quiet \
ROUNDS=${ROUNDS:-3} CALLS=${CALLS:-40} DUMP_AT=${DUMP_AT:-20} \
IDLE_SM_MAX=${IDLE_SM_MAX:-5} HOST_BUSY_CORES_MAX=${HOST_BUSY_CORES_MAX:-12} \
GATE_MHZ=${GATE_MHZ:-2500} \
MAX_RETRY=${MAX_RETRY:-3} ARM_IDLE_WAIT_S=${ARM_IDLE_WAIT_S:-7200} \
ARMS=${ARMS:-$'off|vulkan|MAPGGML_NO_MMV_ROWS=1 MAPGGML_VK_MMV_DEBUG=1\nnew|vulkan|MAPGGML_VK_MMV_DEBUG=1\ncu_ref|cuda|MAPGGML_VK_MMV_DEBUG=1'} \
    exec bash "$RUNNER"
