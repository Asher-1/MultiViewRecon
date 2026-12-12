#!/usr/bin/env bash
# run_cpu_logger_0270.sh — re-anchor the §20.3 CPU per-node family table on the
# SHIPPED ggml 0.27.0 binaries.
#
# Why: RESULTS.md §20.3's family numbers were measured on the 0.24.0 binary
# BEFORE patch 0013 (CPU conv_transpose k==s==2 as one tinyBLAS GEMM) landed.
# Both the family table and the CPU total are therefore stale, and every
# "remaining headroom" figure quoted from it is a pre-0013 number.
#
# Protocol — identical to §20.3's (benchmarks/results/moge3/vk0012_ab/
# cpu_perf_nodes_raw_moge3_2026-12-12.txt):
#   model     models/gguf/moge3-f16.gguf
#   frames    /tmp/frames518_s1.bin (numpy rng(7), 1x3x518x518 f32)
#   shape     518x518, S=1
#   iterations --warmup 2 --repeats 4  (6 blocks, 4 steady, report = FASTEST
#              steady block, the same statistic §20.3 used)
#   logger    MAPGGML_CPU_PERF_LOGGER=1 (ggml patch 0012, bit-exact)
#   binary    build-cpu/bin/vggt-cli (shipped, ggml 0.27.0)
#
# Two arms, SAME BINARY, alternating, so the patch-0013 lever can be separated
# from the 0.24.0 -> 0.27.0 change and from session drift:
#   A  MAPGGML_NO_CPU_CONVT_GEMM UNSET   (patch 0013 shipped)
#   D  MAPGGML_NO_CPU_CONVT_GEMM=1       (patch 0013 OFF)
# env discipline (AGENTS pitfall #30c): getenv() != NULL counts as SET even for
# an empty string, so the ON arm must UNSET it.
#
# This box has a permanent co-tenant (an ACloudViewer build runs gcc for hours
# and inflates CPU timings ~3x). A CPU measurement taken through it would not
# be a measurement, so each run waits for a quiet window (1-min load average
# below LOAD_GATE) and records the load it actually ran at.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/cpu_logger_0270_2026-12-12
OUT=${OUT:-$HERE/raw}
MODEL=${MODEL:-moge3}
WARMUP=${WARMUP:-2}
REPEATS=${REPEATS:-4}
ROUNDS=${ROUNDS:-2}
LOAD_GATE=${LOAD_GATE:-4.0}
WAIT_MAX=${WAIT_MAX:-1800}       # seconds to wait for a quiet window per run
FRAMES=${FRAMES:-/tmp/frames518_s1.bin}
mkdir -p "$OUT"
[[ -f $FRAMES ]] || python3 -c "import numpy as np; np.random.default_rng(7).random((1,3,518,518),dtype=np.float32).tofile('$FRAMES')"

test -x "$REPO/build-cpu/bin/vggt-cli" || { echo "FATAL: no build-cpu/bin/vggt-cli"; exit 1; }

LOADS=$OUT/loads.tsv
printf 'model\tarm\tround\tload1_before\tload1_after\twaited_s\trc\n' > "$LOADS"

wait_quiet() {
    local waited=0 l
    while :; do
        l=$(cut -d' ' -f1 /proc/loadavg)
        if awk -v l="$l" -v g="$LOAD_GATE" 'BEGIN{exit !(l<=g)}'; then
            echo "$l $waited"
            return 0
        fi
        if [ "$waited" -ge "$WAIT_MAX" ]; then
            echo "$l $waited"
            return 1
        fi
        sleep 20
        waited=$((waited + 20))
    done
}

# the .dot is arm-independent at graph level (patch 0013 is a kernel change)
"$REPO/build-cpu/bin/vggt-cli" --model "models/gguf/$MODEL-f16.gguf" \
    --bin "$FRAMES" --H 518 --W 518 --S 1 --out-prefix "$OUT/dot_$MODEL" \
    --dot "$OUT/$MODEL.dot" --warmup 0 --repeats 1 > "$OUT/dot_$MODEL.log" 2>&1

one() {  # $1 arm, $2 round
    local arm=$1
    local r=$2
    local lbl="${MODEL}_r${r}_${arm}"
    local before waited rc
    read -r before waited <<< "$(wait_quiet)"
    if [ "$arm" = "D" ]; then
        env -u MAPGGML_NO_CPU_CONVT_GEMM MAPGGML_NO_CPU_CONVT_GEMM=1 \
            MAPGGML_CPU_PERF_LOGGER=1 \
            "$REPO/build-cpu/bin/vggt-cli" --model "models/gguf/$MODEL-f16.gguf" \
            --bin "$FRAMES" --H 518 --W 518 --S 1 --out-prefix "$OUT/$lbl" \
            --timing --warmup "$WARMUP" --repeats "$REPEATS" \
            > "$OUT/$lbl.log" 2>&1
    else
        env -u MAPGGML_NO_CPU_CONVT_GEMM MAPGGML_CPU_PERF_LOGGER=1 \
            "$REPO/build-cpu/bin/vggt-cli" --model "models/gguf/$MODEL-f16.gguf" \
            --bin "$FRAMES" --H 518 --W 518 --S 1 --out-prefix "$OUT/$lbl" \
            --timing --warmup "$WARMUP" --repeats "$REPEATS" \
            > "$OUT/$lbl.log" 2>&1
    fi
    rc=$?
    local after
    after=$(cut -d' ' -f1 /proc/loadavg)
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$MODEL" "$arm" "$r" "$before" "$after" "$waited" "$rc" >> "$LOADS"
    echo "  $lbl rc=$rc load ${before}->${after} (waited ${waited}s)"
}

echo "cpu logger re-anchor start $(date '+%F %T')  gate load1<=${LOAD_GATE} rounds=$ROUNDS"
for r in $(seq 1 "$ROUNDS"); do
    if [ $((r % 2)) -eq 1 ]; then order="A D"; else order="D A"; fi
    for a in $order; do one "$a" "$r"; done
done
echo "cpu logger re-anchor end   $(date '+%F %T')"
echo "raw: $OUT"
