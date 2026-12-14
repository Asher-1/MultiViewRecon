#!/usr/bin/env bash
# run_identity2.sh — control-arm IDENTITY for patch 0026 (shape-gated default).
#
# Patch 0026 adds _hi pipeline variants and selects them per node when the node
# is workgroup-launch bound (k <= 128 && m >= 16384) and the accumulator budget
# NUM_COLS*NUM_ROWS <= 24 allows a bigger NUM_ROWS than upstream.
#
# Expected for moge2 f16 (ne01 = 350464, k = 32):
#   off  MAPGGML_NO_MMV_ROWS=1  -> rows_per_wg=2  dispatched_wg0=175232  (upstream)
#   new  (default)              -> num_cols=3: rows_per_wg=8  dispatched 43808
#                                  num_cols=1: rows_per_wg=16 dispatched 21904
#   the two k=1024 nodes are NOT launch bound and must stay at rows_per_wg=2.
#
# Nothing is timed here; GPU contention is irrelevant.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/vk_mmv_rows_2026-12-14
OUT=$HERE/identity2
FRAMES=${FRAMES:-/tmp/frames518_s1.bin}
mkdir -p "$OUT"

run_arm() {  # $1 arm, $2 env
    local arm=$1 xenv=$2
    local cli="$REPO/build-vulkan/bin/vggt-cli"
    local tag="ident2_${arm}"
    local t0=$SECONDS
    env MAPGGML_VK_MMV_DEBUG=1 $xenv \
        "$cli" --model models/gguf/moge2-f16.gguf --bin "$FRAMES" \
            --H 518 --W 518 --S 1 --out-prefix "$OUT/${tag}_out" --timing \
            --warmup 0 --repeats 1 > "$OUT/${tag}.log" 2>&1
    local rc=$?
    echo "[$(date '+%T')] arm=$arm rc=$rc wall=$((SECONDS - t0))s env='${xenv:-<unset>}'"
}

run_arm off "MAPGGML_NO_MMV_ROWS=1"
run_arm new ""

echo
echo "== per-node rows_per_wg / dispatched_wg =="
printf '%-8s %-28s %-10s %-14s %-14s %s\n' arm ne20/ne21 k rows_per_wg dispatched_wg pipeline
for arm in off new; do
    grep -o 'MAPGGML_VK_MMV .*' "$OUT/ident2_${arm}.log" \
      | sed -E 's/.*ne00=([0-9]+) .*ne20=([0-9]+) ne21=([0-9]+).*pipeline=([a-z0-9_]+) rows_per_wg=([0-9]+).*dispatched_wg=\(([0-9]+),.*/\1 \2\/\3 \4 \5 \6/' \
      | while read -r k ne rpw dwg pipe; do
            printf '%-8s %-28s %-10s %-14s %-14s %s\n' "$arm" "$ne" "$k" "$rpw" "$dwg" "$pipe"
        done
done

echo
echo "== md5 of the five numeric outputs (must be identical across arms AND equal"
echo "   to the pre-0025 hashes b7f65d9794b1 / 3c160e18f5ca / e2a03e2e3726 /"
echo "   b4cfcd922c53 / a65aa417a511 recorded in RESULTS.md) =="
md5sum "$OUT"/ident2_*_out.{depth,local_points,mask,scale,intrinsics}.bin | sort
echo "raw: $OUT"
