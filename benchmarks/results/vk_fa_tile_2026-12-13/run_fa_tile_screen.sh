#!/usr/bin/env bash
# run_fa_tile_screen.sh — in-situ A/B of the coopmat1 flash-attn TILE space
# (patch 0022 knobs MAPGGML_VK_FA_NSG / MAPGGML_VK_FA_SMEM).
#
# WHY: patch 0020 falsified "the FA kernel is K/V-traffic bound" (halving the
# K/V bytes made it 14.4 % SLOWER). What is left is: mma issue, K/V load issue,
# shared-memory staging, or occupancy — and none of those can be separated
# without moving the tile. Br is NOT movable (flash_attn_cm1.comp hard-codes
# MatBr = 16), so the movable axes are num_subgroups (=> Bc = 16*nsg, wg =
# nsg*sg) and shmem_staging.
#
# MAPGGML_VK_FA_DEBUG=1 is on in EVERY arm, so each arm's own log records the
# path/Br/Bc/row_split/wg/shmem_staging/grid it actually selected. An override
# that does not fit in maxComputeSharedMemorySize (49152 on this device) is
# silently demoted to FA_SCALAR by ggml_vk_flash_attn_coopmat_shmem_support, so
# an arm MUST be identity-checked before its timing is read.
#
# CONTAMINATED SCREENING (no quiet-GPU gate): 5 interleaved rounds, min over
# rounds and calls, and four control shapes (MUL_MAT 1024x1370, MUL_MAT
# 4096x1370, CONV_TRANSPOSE_2D 74x74x256, CONT 64x1370x16) that no FA knob can
# touch are used to judge whether the arms are comparable at all.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/vk_fa_tile_2026-12-13
TOOLS=$REPO/benchmarks/results/gpu_ts_attrib_2026-12-12
LIB=$TOOLS/libnodeprof.so
OUT=${OUT:-$HERE/raw_screen}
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
        MAPGGML_VK_FA_DEBUG=1 \
        "${envs[@]}" \
        "$cli" --model models/gguf/moge2-f16.gguf --bin "$FRAMES" \
            --H 518 --W 518 --S 1 --out-prefix "$OUT/${tag}_out" --timing \
            --warmup 0 --repeats "$CALLS" > "$OUT/${tag}.log" 2>&1
    local rc=$?
    local cfg
    cfg=$(grep -o "path=[a-z0-9]* Br=[0-9]* Bc=[0-9]* row_split=[0-9]* wg=[0-9]* sg=[0-9]* d_split=[0-9]* shmem_staging=[0-9]*" "$OUT/${tag}.log" | sort -u | head -1)
    echo "[$(date '+%T')] r$r arm=$arm rc=$rc | ${cfg:-<no FA config line>}"
}

# one-off: confirm nsg=8 (Bc=128) really is demoted by the 48 KB shmem cap
run_arm nsg8 1 vulkan "MAPGGML_VK_FA_NSG=8"
run_arm cu_ref 1 cuda ""

for r in $(seq 1 "$ROUNDS"); do
    run_arm base  "$r" vulkan ""
    run_arm nsg2  "$r" vulkan "MAPGGML_VK_FA_NSG=2"
    run_arm smem0 "$r" vulkan "MAPGGML_VK_FA_SMEM=0"
    run_arm f16kv "$r" vulkan "MAPGGML_VK_FA_F16_KV=1"
done
echo "raw: $OUT"
