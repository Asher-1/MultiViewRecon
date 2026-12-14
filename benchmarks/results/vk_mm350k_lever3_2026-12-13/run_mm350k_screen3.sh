#!/usr/bin/env bash
# run_mm350k_screen3.sh — screening A/B of the REAL patch 0021.
#
# The earlier screening used MAPGGML_VK_MM_BTYPE=1, which forces an F16 B on
# EVERY mul_mat. Patch 0021 is scoped: it fires only when B is re-read at least
# 64 times AND the saved traffic is at least 32 MiB, which on moge2 is exactly
# four shapes. So the patch's effect is NOT the probe's effect and has to be
# measured with the patch's own control arm.
#
#   p21_on  = default (patch 0021 enabled)
#   p21_off = MAPGGML_NO_MM_B_F16=1 (same binary, upstream B-type choice)
#
# Still CONTAMINATED (no quiet-GPU gate); 5 interleaved rounds, min over rounds
# and calls, control shapes used to judge comparability.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/vk_mm350k_lever3_2026-12-13
TOOLS=$REPO/benchmarks/results/gpu_ts_attrib_2026-12-12
LIB=$TOOLS/libnodeprof.so
OUT=${OUT:-$HERE/raw_screen3}
CALLS=${CALLS:-40}
DUMP_AT=${DUMP_AT:-20}
ROUNDS=${ROUNDS:-5}
FRAMES=${FRAMES:-/tmp/frames518_s1.bin}
mkdir -p "$OUT"

run_arm() {  # $1 arm, $2 round, $3 backend, $4 env
    local arm=$1 r=$2 be=$3 xenv=$4
    local cli="$REPO/build-$be/bin/vggt-cli"
    local tag="moge2_${arm}_r${r}"
    local envs=(); [ -n "$xenv" ] && envs=( $xenv )
    rm -f "$OUT/${tag}.ts" "$OUT/${tag}.txt"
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
    echo "[$(date '+%T')] r$r arm=$arm rc=$? $(grep -o 'inference_p50":[0-9.]*' "$OUT/${tag}.log" | head -1)"
}

for r in $(seq 1 "$ROUNDS"); do
    run_arm p21_off "$r" vulkan "MAPGGML_NO_MM_B_F16=1"
    run_arm p21_on  "$r" vulkan ""
done
run_arm cu_ref 1 cuda ""
echo "raw: $OUT"
