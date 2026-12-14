#!/usr/bin/env bash
# run_identity.sh — control-arm IDENTITY for patch 0025 (GEMV rows-per-wg).
#
# This is NOT a timing run. It answers one question per arm: which NUM_ROWS
# spec constant and which dispatch grid does this arm ACTUALLY execute?
# Both halves matter (AGENTS.md: a control arm that only flips the dispatch is
# not a control arm), so the probe prints BOTH:
#   rows_per_wg   = pipeline->wg_denoms[0] == the NUM_ROWS spec constant
#   dispatched_wg = CEIL_DIV(elements, wg_denoms) -- the grid that is really
#                   submitted, not the `groups_x` argument the probe used to
#                   print (patch 0024's `wg_per_row=1` claim was wrong).
#
# Expected, for MUL_MAT dst={350464,3} / {350464,1} with ne01 = 350464:
#   base   (env unset)              rows_per_wg=2  dispatched_wg0=175232
#   rows1  MAPGGML_VK_MMV_ROWS=1    rows_per_wg=1  dispatched_wg0=350464
#   rows4  MAPGGML_VK_MMV_ROWS=4    rows_per_wg=4  dispatched_wg0=87616
#   rows8  MAPGGML_VK_MMV_ROWS=8    rows_per_wg=8  dispatched_wg0=43808
#   rows16 MAPGGML_VK_MMV_ROWS=16   rows_per_wg=16 dispatched_wg0=21904
#
# The run is deliberately tiny (1 repeat) -- it only has to build the graph
# once. GPU contention does not matter here; only correctness of the printed
# configuration does.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/vk_mmv_rows_2026-12-14
OUT=$HERE/identity
FRAMES=${FRAMES:-/tmp/frames518_s1.bin}
mkdir -p "$OUT"

run_arm() {  # $1 arm, $2 env
    local arm=$1 xenv=$2
    local cli="$REPO/build-vulkan/bin/vggt-cli"
    local tag="ident_${arm}"
    local t0=$SECONDS
    env MAPGGML_VK_MMV_DEBUG=1 MAPGGML_VK_MM_DEBUG=0 $xenv \
        "$cli" --model models/gguf/moge2-f16.gguf --bin "$FRAMES" \
            --H 518 --W 518 --S 1 --out-prefix "$OUT/${tag}_out" --timing \
            --warmup 0 --repeats 1 > "$OUT/${tag}.log" 2>&1
    local rc=$?
    local dt=$((SECONDS - t0))
    echo "[$(date '+%T')] arm=$arm rc=$rc wall=${dt}s env='${xenv:-<unset>}'"
    grep -o 'MAPGGML_VK_MMV .*' "$OUT/${tag}.log" | sed 's/^/    /'
    echo
}

run_arm base   ""
run_arm rows1  "MAPGGML_VK_MMV_ROWS=1"
run_arm rows4  "MAPGGML_VK_MMV_ROWS=4"
run_arm rows8  "MAPGGML_VK_MMV_ROWS=8"
run_arm rows16 "MAPGGML_VK_MMV_ROWS=16"

echo "== summary: (pipeline, rows_per_wg, dispatched_wg) for the two target nodes =="
for arm in base rows1 rows4 rows8 rows16; do
    echo "--- $arm ---"
    grep -o 'MAPGGML_VK_MMV .*' "$OUT/ident_${arm}.log" \
      | grep -E 'ne01=350464 ' \
      | sed -E 's/.*(ne20=[0-9]+ ne21=[0-9]+).*(pipeline=[a-z0-9_]+) (rows_per_wg=[0-9]+) (wg_denoms=\([0-9,]+\)) (dispatched_wg=\([0-9,]+\)).*/  \1 \2 \3 \4 \5/'
done
echo "raw: $OUT"
