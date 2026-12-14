#!/usr/bin/env bash
# run_quiet_combined.sh — idle-gated acceptance session that closes BOTH
# lever 1 (patch 0018) and lever 3 (patch 0021) in ONE session.
#
# Patch 0021 is default-ON, so lever 1's `new` arm would otherwise carry it and
# the two levers would be confounded. The arm set below isolates them:
#
#   new     = default                      -> patch 0018 ON  + patch 0021 ON
#   mmb_off = MAPGGML_NO_MM_B_F16=1        -> patch 0018 ON  + patch 0021 OFF
#   l1old   = NO_MM_OCCUPANCY + NO_MM_B_F16 -> patch 0018 OFF + patch 0021 OFF
#   cu_ref  = CUDA reference
#
#   lever 1 = mmb_off vs l1old   (0018 on/off, 0021 off in BOTH)
#   lever 3 = new     vs mmb_off (0021 on/off, 0018 on  in BOTH)
#
# Everything else is the lever-1/lever-2 protocol verbatim: same GGUF, same
# frames, same LD_PRELOAD node profiler, same patch-0016 device timestamps,
# same DUMP_AT=20 / CALLS=40 split, same three gates. An arm that never gets a
# quiet GPU is SKIPPED, never run polluted.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/vk_mm350k_lever3_2026-12-13
RUNNER=$REPO/benchmarks/results/vk_mm_lever1_2026-12-13/run_mm_variant.sh
mkdir -p "$HERE/logs"

OUT=$HERE/raw_quiet \
ROUNDS=${ROUNDS:-3} CALLS=${CALLS:-40} DUMP_AT=${DUMP_AT:-20} \
IDLE_SM_MAX=${IDLE_SM_MAX:-5} HOST_BUSY_CORES_MAX=${HOST_BUSY_CORES_MAX:-12} \
MAX_RETRY=${MAX_RETRY:-3} ARM_IDLE_WAIT_S=${ARM_IDLE_WAIT_S:-3600} \
ARMS=$'new|vulkan|\nmmb_off|vulkan|MAPGGML_NO_MM_B_F16=1\nl1old|vulkan|MAPGGML_NO_MM_OCCUPANCY=1 MAPGGML_NO_MM_B_F16=1\ncu_ref|cuda|' \
    exec bash "$RUNNER"
