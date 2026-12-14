#!/usr/bin/env bash
# run_fa_screen.sh — POLLUTED screening A/B for lever 2.
#
# This is NOT the acceptance run: it does not gate on a quiet GPU, so its
# numbers are contaminated by whatever else is on the device (on 2026-12-13 an
# external loopmap-cli official bench held the GPU). It exists only to give the
# DIRECTION of the patch-0020 change before the idle-gated session runs.
# Everything else is identical to run_fa_variant.sh: same GGUF, same frames,
# same LD_PRELOAD node profiler, same patch-0016 device timestamps, same
# DUMP_AT=20 / CALLS=40 split between production and instrumented calls.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/vk_fa_lever2_2026-12-13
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
        MAPGGML_VK_FA_DEBUG=1 \
        "${envs[@]}" \
        "$cli" --model models/gguf/moge2-f16.gguf --bin "$FRAMES" \
            --H 518 --W 518 --S 1 --out-prefix "$OUT/${tag}_out" --timing \
            --warmup 0 --repeats "$CALLS" > "$OUT/${tag}.log" 2>&1
    echo "  rc=$? $(grep -o 'inference_p50":[0-9.]*' "$OUT/${tag}.log" | head -1)"
}

run_arm f16kv_on   vulkan ""
run_arm f16kv_off  vulkan "MAPGGML_NO_FA_F16_KV=1"
run_arm f16kv_on_split vulkan "MAPGGML_VK_FA_TS_SPLIT=1"
run_arm cu_ref     cuda   ""
echo "raw: $OUT"
