#!/usr/bin/env bash
# run_gpu_node_attrib.sh — per-node GPU attribution, CUDA vs Vulkan, ONE session.
#
# RESULTS.md §19.6 has asked for this since 2026-12-11 and it was never done.
# Requirements this harness implements:
#   * SAME method on both backends: one LD_PRELOAD interposer
#     (node_prof_preload.c) splits the graph into single-node views and times
#     each one. Vulkan's upstream GGML_VK_PERF_LOGGER is NOT used because CUDA
#     has no counterpart, so "each backend's own logger" would not be the same
#     method.
#   * SAME session: arms alternate inside a round and the arm order rotates
#     every round, so no drift can favour one backend.
#   * SAME asset: one GGUF per model (f16), 518x518, S=1, one frames file.
#   * §21.7 clock gate: the SM clock is sampled EVERY 0.25 s WHILE THE ARM RUNS
#     (not after it — this box idles at 360-900 MHz between jobs, so a post-run
#     sample measures the idle state, not the run), and the gate is applied to
#     the BUSY samples only (util >= 20%): a run also contains model load /
#     graph build / output writes, during which the GPU is idle and legitimately
#     downclocked. An arm whose median BUSY clock is below GATE_MHZ is
#     discarded and retried; the parser drops rounds that never reached a valid
#     attempt.
#   * min-of-N: the parser takes, per round, the min over the steady calls of
#     each phase, and then the min over rounds.
#
# Nothing here touches the shipped binaries or ggml: the interposer is loaded
# with LD_PRELOAD, so build-cuda/build-vulkan stay byte-identical and no gate
# has to be re-run for a measurement tool.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/gpu_node_attrib_2026-12-12
LIB=$HERE/libnodeprof.so
OUT=${OUT:-$HERE/raw}
MODELS=${MODELS:-"moge3 moge2"}
ROUNDS=${ROUNDS:-3}
PASS=${PASS:-30}
PROF=${PROF:-12}
GATE_MHZ=${GATE_MHZ:-2500}
MAX_RETRY=${MAX_RETRY:-3}
FRAMES=${FRAMES:-/tmp/frames518_s1.bin}
REPEATS=$((PASS + PROF))

test -f "$LIB" || { echo "FATAL: build libnodeprof.so first"; exit 1; }
mkdir -p "$OUT"
[[ -f $FRAMES ]] || python3 -c "import numpy as np; np.random.default_rng(7).random((1,3,518,518),dtype=np.float32).tofile('$FRAMES')"

CLK=$OUT/clocks.tsv
printf 'model\tround\tarm\tattempt\tn_samples\tclk_median\tclk_min\tclk_max\tclk_median_busy\tn_busy\tutil_median\tutil_max\tmem_max\trc\tvalid\n' > "$CLK"

stats_of() {  # $1 = sample file; prints med min max busy_med n_busy util_med util_max mem_max
    python3 - "$1" <<'PYEOF'
import statistics
import sys

rows = [l.split() for l in open(sys.argv[1]) if l.strip()]
if not rows:
    print("0 0 0 0 0 0 0 0")
    raise SystemExit
c = [float(r[0]) for r in rows]
u = [float(r[1]) for r in rows]
m = [float(r[2]) for r in rows]
busy = [x for x, y in zip(c, u) if y >= 20.0]
print(f"{statistics.median(c):.0f} {min(c):.0f} {max(c):.0f} "
      f"{statistics.median(busy) if busy else statistics.median(c):.0f} "
      f"{len(busy)} {statistics.median(u):.0f} {max(u):.0f} {max(m):.0f}")
PYEOF
}

run_arm() {  # $1 model, $2 round, $3 arm (cuda|vulkan)
    local m=$1 r=$2 arm=$3 attempt=0 valid=0 rc=0
    local cli="$REPO/build-$arm/bin/vggt-cli"
    local tag="${m}_${arm}_r${r}"
    local rec="$OUT/${tag}.txt"
    local samples="$OUT/${tag}.clk"
    while [ $attempt -lt $MAX_RETRY ] && [ $valid -eq 0 ]; do
        attempt=$((attempt + 1))
        : > "$samples"
        LD_PRELOAD=$LIB \
        MAPGGML_NODE_PROF_OUT="$rec" \
        MAPGGML_NODE_PROF_PLAN="pass=$PASS,prof=$PROF" \
        MAPGGML_NODE_PROF_TAG="$tag" \
        timeout 1800 "$cli" --model "models/gguf/$m-f16.gguf" \
            --bin "$FRAMES" --H 518 --W 518 --S 1 \
            --out-prefix "$OUT/${tag}_out" --timing \
            --warmup 0 --repeats "$REPEATS" \
            > "$OUT/${tag}.log" 2>&1 &
        local pid=$!
        while kill -0 "$pid" 2>/dev/null; do
            nvidia-smi --query-gpu=clocks.sm,utilization.gpu,memory.used \
                --format=csv,noheader,nounits | tr ',' ' ' >> "$samples"
            sleep 0.25
        done
        wait "$pid"; rc=$?
        local n med mn mx medb nb umed umax mmem
        n=$(wc -l < "$samples")
        read -r med mn mx medb nb umed umax mmem <<< "$(stats_of "$samples")"
        if [ "$rc" -eq 0 ] && [ "${medb%.*}" -ge "$GATE_MHZ" ]; then
            valid=1
        fi
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$m" "$r" "$arm" "$attempt" "$n" "$med" "$mn" "$mx" "$medb" "$nb" \
            "$umed" "$umax" "$mmem" "$rc" "$valid" >> "$CLK"
        echo "  $m r$r $arm attempt$attempt rc=$rc in-run clk median=${med} (min ${mn}/max ${mx}) busy-median=${medb} over ${nb}/${n} samples, util median=${umed}% max=${umax}% valid=$valid"
        if [ $valid -eq 0 ] && [ -f "$rec" ] && [ $attempt -lt $MAX_RETRY ]; then
            mv "$rec" "$OUT/${tag}.attempt${attempt}.invalid"
        fi
    done
    if [ $valid -eq 0 ]; then
        echo "  !! $m r$r $arm never reached a valid (clock-gated) attempt"
        [ -f "$rec" ] && mv "$rec" "$OUT/${tag}.invalid"
    fi
}

echo "session start $(date '+%F %T')  gate=in-run BUSY median clk>=${GATE_MHZ}MHz pass=$PASS prof=$PROF rounds=$ROUNDS"
for M in $MODELS; do
    for r in $(seq 1 "$ROUNDS"); do
        if [ $((r % 2)) -eq 1 ]; then order="cuda vulkan"; else order="vulkan cuda"; fi
        for a in $order; do
            run_arm "$M" "$r" "$a"
        done
    done
done
echo "session end   $(date '+%F %T')"
echo "raw: $OUT"
