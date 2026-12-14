#!/usr/bin/env bash
# run_lever13_screen.sh — interleaved screening A/B that closes BOTH open
# same-binary confirmations in one session:
#
#   lever 1 (patch 0018) = mmb_off vs l1old   (0018 on/off, 0021 OFF in both)
#   lever 3 (patch 0021) = new     vs mmb_off (0021 on/off, 0018 ON  in both)
#
# Every arm is the SAME binary; the env vars are the patches' own control arms,
# and both the shader spec constants and the dispatch grid flip (patch 0018
# changes the coopmat tile index, patch 0021 changes the B kernel type), so
# these are real OFF arms and not dispatch-only flips.
#
# NO new shader variant is compiled by any arm, so this screen does not pay the
# multi-minute driver compile that the FA tile probe did.
#
# CONTAMINATED (no quiet-GPU gate): 5 interleaved rounds, min over rounds and
# calls, and per-round control shapes to detect the fixed-arm-order contention
# bias (the first arm of each round is systematically the most contended).
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/vk_mm350k_lever3_2026-12-13
TOOLS=$REPO/benchmarks/results/gpu_ts_attrib_2026-12-12
LIB=$TOOLS/libnodeprof.so
OUT=${OUT:-$HERE/raw_lever13}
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
    local rc=$?
    local p50
    p50=$(grep -o 'inference_p50":[0-9.]*' "$OUT/${tag}.log" | head -1)
    echo "[$(date '+%T')] r$r arm=$arm rc=$rc $p50"
}

run_arm cu_ref 1 cuda ""

for r in $(seq 1 "$ROUNDS"); do
    # order rotates so no arm is always first in a round
    case $((r % 3)) in
        0) run_arm l1old   "$r" vulkan "MAPGGML_NO_MM_OCCUPANCY=1 MAPGGML_NO_MM_B_F16=1"
           run_arm mmb_off "$r" vulkan "MAPGGML_NO_MM_B_F16=1"
           run_arm new     "$r" vulkan "" ;;
        1) run_arm mmb_off "$r" vulkan "MAPGGML_NO_MM_B_F16=1"
           run_arm new     "$r" vulkan ""
           run_arm l1old   "$r" vulkan "MAPGGML_NO_MM_OCCUPANCY=1 MAPGGML_NO_MM_B_F16=1" ;;
        2) run_arm new     "$r" vulkan ""
           run_arm l1old   "$r" vulkan "MAPGGML_NO_MM_OCCUPANCY=1 MAPGGML_NO_MM_B_F16=1"
           run_arm mmb_off "$r" vulkan "MAPGGML_NO_MM_B_F16=1" ;;
    esac
done
echo "raw: $OUT"
