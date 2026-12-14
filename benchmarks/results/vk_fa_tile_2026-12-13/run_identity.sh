#!/usr/bin/env bash
# run_identity.sh — which FA configuration does each arm ACTUALLY select?
# MAPGGML_VK_FA_DEBUG=1 (patch 0019) prints the chosen path/Br/Bc/row_split/
# wg/sg/d_split/shmem_staging/grid once per unique configuration. An arm whose
# override does not fit in maxComputeSharedMemorySize is silently demoted to
# FA_SCALAR, so every arm must be read before any timing is interpreted.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/vk_fa_tile_2026-12-13
OUT=$HERE/identity
FRAMES=${FRAMES:-/tmp/frames518_s1.bin}
mkdir -p "$OUT"

run_arm() {  # $1 arm, $2 backend, $3 env
    local arm=$1 be=$2 xenv=$3
    local cli="$REPO/build-$be/bin/vggt-cli"
    local envs=(); [ -n "$xenv" ] && envs=( $xenv )
    env LD_PRELOAD=$REPO/benchmarks/results/gpu_ts_attrib_2026-12-12/libnodeprof.so \
        MAPGGML_NODE_PROF_PLAN="pass=2,prof=0" MAPGGML_NODE_PROF_TAG="$arm" \
        MAPGGML_VK_FA_DEBUG=1 \
        "${envs[@]}" \
        "$cli" --model models/gguf/moge2-f16.gguf --bin "$FRAMES" \
            --H 518 --W 518 --S 1 --out-prefix "$OUT/${arm}_out" \
            --warmup 0 --repeats 2 > "$OUT/${arm}.log" 2>&1
    echo "=== arm=$arm backend=$be env='${xenv}' rc=$? ==="
    grep -E "^path=|^q=" "$OUT/${arm}.log" | sort -u | head -6
    echo
}

run_arm base        vulkan ""
run_arm nsg2        vulkan "MAPGGML_VK_FA_NSG=2"
run_arm nsg8        vulkan "MAPGGML_VK_FA_NSG=8"
run_arm smem0       vulkan "MAPGGML_VK_FA_SMEM=0"
run_arm nsg2_smem0  vulkan "MAPGGML_VK_FA_NSG=2 MAPGGML_VK_FA_SMEM=0"
run_arm f16kv       vulkan "MAPGGML_VK_FA_F16_KV=1"
run_arm f16kv_smem0 vulkan "MAPGGML_VK_FA_F16_KV=1 MAPGGML_VK_FA_SMEM=0"
run_arm cu_ref      cuda   ""
