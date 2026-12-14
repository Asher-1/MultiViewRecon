#!/usr/bin/env bash
# run_mm350k_screen.sh — POLLUTED screening A/B for lever 3 (MUL_MAT M=350464).
#
# NOT the acceptance run: it does NOT gate on a quiet GPU, so every number it
# produces is contaminated by whatever else holds the device. It exists only to
# give the DIRECTION of each candidate knob before a patch is written.
#
# What is being screened: the moge2 head tail at the 592x592 output grid.
# MUL_MAT dst={350464,32} (3 nodes at k=576, ~766 us each in the quiet run vs
# 525 us on CUDA) and the two GEMV nodes dst={350464,3} / {350464,1} (87 / 86 us
# vs 15.4 us). Every knob used here ALREADY EXISTS in the stack (patch 0017),
# so no source change and no rebuild is involved.
#
# Everything else is identical to the lever-1/lever-2 runners: same GGUF, same
# frames, same LD_PRELOAD node profiler, same patch-0016 device timestamps,
# same DUMP_AT=20 / CALLS=40 split between production and instrumented calls.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/vk_mm350k_lever3_2026-12-13
TOOLS=$REPO/benchmarks/results/gpu_ts_attrib_2026-12-12
LIB=$TOOLS/libnodeprof.so
OUT=${OUT:-$HERE/raw_screen}
CALLS=${CALLS:-40}
DUMP_AT=${DUMP_AT:-20}
FRAMES=${FRAMES:-/tmp/frames518_s1.bin}
mkdir -p "$OUT"

run_arm() {  # $1 arm, $2 backend, $3 env
    local arm=$1 be=$2 xenv=$3
    local cli="$REPO/build-$be/bin/vggt-cli"
    local tag="moge2_${arm}_r1"
    local envs=(); [ -n "$xenv" ] && envs=( $xenv )
    rm -f "$OUT/${tag}.ts" "$OUT/${tag}.txt"
    echo "[$(date '+%T')] screen arm=$arm be=$be env='$xenv'"
    env LD_PRELOAD=$LIB \
        MAPGGML_NODE_PROF_OUT="$OUT/${tag}.txt" \
        MAPGGML_NODE_PROF_PLAN="pass=$CALLS,prof=0" \
        MAPGGML_NODE_PROF_TAG="$tag" \
        MAPGGML_GPU_TS=1 MAPGGML_GPU_TS_OUT="$OUT/${tag}.ts" \
        MAPGGML_GPU_TS_DUMP_AT="$DUMP_AT" MAPGGML_GPU_TS_STRIDE=1 \
        MAPGGML_VK_MM_DEBUG=1 \
        "${envs[@]}" \
        "$cli" --model models/gguf/moge2-f16.gguf --bin "$FRAMES" \
            --H 518 --W 518 --S 1 --out-prefix "$OUT/${tag}_out" --timing \
            --warmup 0 --repeats "$CALLS" > "$OUT/${tag}.log" 2>&1
    echo "  rc=$? $(grep -o 'inference_p50":[0-9.]*' "$OUT/${tag}.log" | head -1)"
}

# base is run FIRST and LAST so drift from the co-tenant can be seen directly.
run_arm base         vulkan ""
run_arm btype1       vulkan "MAPGGML_VK_MM_BTYPE=1"
run_arm tile1        vulkan "MAPGGML_VK_MM_TILE=1"
run_arm tile2        vulkan "MAPGGML_VK_MM_TILE=2"
run_arm btype1_tile1 vulkan "MAPGGML_VK_MM_BTYPE=1 MAPGGML_VK_MM_TILE=1"
run_arm splitk2      vulkan "MAPGGML_VK_MM_SPLITK=2"
run_arm base2        vulkan ""
run_arm cu_ref       cuda   ""
echo "raw: $OUT"
