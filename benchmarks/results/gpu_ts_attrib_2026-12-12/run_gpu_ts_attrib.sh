#!/usr/bin/env bash
# run_gpu_ts_attrib.sh — DEVICE-SIDE per-node GPU attribution, CUDA vs Vulkan,
# ONE session. Closes the §22.11 "production composition NOT ATTRIBUTED" item.
#
# Method (identical on both backends, see ggml patch
# 0016-ggml-generic-gpu-node-timestamps.patch):
#   * a device-side timestamp is written at every node boundary INSIDE the
#     production execution path — the graph is NOT split, no per-node
#     synchronize is added, no extra command buffer is created;
#   * CUDA: a one-thread marker kernel storing %globaltimer (an event recorded
#     during stream capture cannot be timed on this driver — see the patch);
#   * Vulkan: one timestamp query written into the command buffer that carries
#     the node's work, with NO ggml_vk_sync_buffers barrier (the upstream
#     GGML_VK_PERF_LOGGER barrier is what cost ~25 us per node);
#   * both backends emit the SAME record format, so the two sides are measured
#     by the same method;
#   * only ONE compute call per process is instrumented
#     (MAPGGML_GPU_TS_DUMP_AT), the other calls run untouched — that is the env
#     control arm: the SAME binary, A/B'd by the environment only.
#
# Production reference: the LD_PRELOAD interposer (node_prof_preload.c) times
# every ggml_backend_graph_compute call in "pass" mode. It is the SAME
# interposer §22.11 used, so the production numbers are directly comparable.
#
# §21.7 clock gate: the SM clock is sampled EVERY 0.25 s WHILE THE ARM RUNS and
# the gate is applied to the BUSY samples only (util >= 20%): a run also
# contains model load / graph build / output writes, during which the GPU is
# idle and legitimately downclocked. An arm whose median BUSY clock is below
# GATE_MHZ is discarded and retried.
#
# min-of-N: the parser takes, per round, the min over the steady calls, then the
# min over the clock-gated valid rounds. Nothing is ever subtracted or combined
# across sessions.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/gpu_ts_attrib_2026-12-12
LIB=$HERE/libnodeprof.so
OUT=${OUT:-$HERE/raw}
MODELS=${MODELS:-"moge3 moge2"}
ROUNDS=${ROUNDS:-3}
CALLS=${CALLS:-40}
DUMP_AT=${DUMP_AT:-20}
GATE_MHZ=${GATE_MHZ:-2500}
MAX_RETRY=${MAX_RETRY:-3}
FRAMES=${FRAMES:-/tmp/frames518_s1.bin}

test -f "$LIB" || { echo "FATAL: build libnodeprof.so first (see README.md)"; exit 1; }
mkdir -p "$OUT"
[[ -f $FRAMES ]] || python3 -c "import numpy as np; np.random.default_rng(7).random((1,3,518,518),dtype=np.float32).tofile('$FRAMES')"

CLK=$OUT/clocks.tsv
printf 'model\tround\tarm\tmode\tattempt\tn_samples\tclk_median\tclk_min\tclk_max\tclk_median_busy\tn_busy\tutil_median\tutil_max\tmem_max\trc\tvalid\n' > "$CLK"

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

run_arm() {  # $1 model, $2 round, $3 backend (cuda|vulkan), $4 mode (ctrl|ts|tss)
    local m=$1 r=$2 arm=$3 mode=$4 attempt=0 valid=0 rc=0
    local cli="$REPO/build-$arm/bin/vggt-cli"
    local tag="${m}_${arm}_${mode}_r${r}"
    local rec="$OUT/${tag}.txt"
    local tsfile="$OUT/${tag}.ts"
    local samples="$OUT/${tag}.clk"
    local stride=1
    [ "$mode" = "tss" ] && stride=1000000
    while [ $attempt -lt $MAX_RETRY ] && [ $valid -eq 0 ]; do
        attempt=$((attempt + 1))
        : > "$samples"
        rm -f "$rec" "$tsfile"
        if [ "$mode" = "ctrl" ]; then
            env LD_PRELOAD=$LIB \
                MAPGGML_NODE_PROF_OUT="$rec" \
                MAPGGML_NODE_PROF_PLAN="pass=$CALLS,prof=0" \
                MAPGGML_NODE_PROF_TAG="$tag" \
                timeout 1800 "$cli" --model "models/gguf/$m-f16.gguf" \
                    --bin "$FRAMES" --H 518 --W 518 --S 1 \
                    --out-prefix "$OUT/${tag}_out" --timing \
                    --warmup 0 --repeats "$CALLS" \
                    > "$OUT/${tag}.log" 2>&1 &
        else
            env LD_PRELOAD=$LIB \
                MAPGGML_NODE_PROF_OUT="$rec" \
                MAPGGML_NODE_PROF_PLAN="pass=$CALLS,prof=0" \
                MAPGGML_NODE_PROF_TAG="$tag" \
                MAPGGML_GPU_TS=1 \
                MAPGGML_GPU_TS_OUT="$tsfile" \
                MAPGGML_GPU_TS_DUMP_AT="$DUMP_AT" \
                MAPGGML_GPU_TS_STRIDE="$stride" \
                timeout 1800 "$cli" --model "models/gguf/$m-f16.gguf" \
                    --bin "$FRAMES" --H 518 --W 518 --S 1 \
                    --out-prefix "$OUT/${tag}_out" --timing \
                    --warmup 0 --repeats "$CALLS" \
                    > "$OUT/${tag}.log" 2>&1 &
        fi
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
        local have_ts=1
        [ "$mode" != "ctrl" ] && { [ -s "$tsfile" ] || have_ts=0; }
        if [ "$rc" -eq 0 ] && [ "${medb%.*}" -ge "$GATE_MHZ" ] && [ $have_ts -eq 1 ]; then
            valid=1
        fi
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$m" "$r" "$arm" "$mode" "$attempt" "$n" "$med" "$mn" "$mx" "$medb" "$nb" \
            "$umed" "$umax" "$mmem" "$rc" "$valid" >> "$CLK"
        echo "  $m r$r $arm $mode attempt$attempt rc=$rc in-run clk median=${med} (min ${mn}/max ${mx}) busy-median=${medb} over ${nb}/${n} samples, util median=${umed}% max=${umax}% valid=$valid"
        if [ $valid -eq 0 ] && [ $attempt -lt $MAX_RETRY ]; then
            [ -f "$rec" ]    && mv "$rec"    "$OUT/${tag}.attempt${attempt}.invalid"
            [ -f "$tsfile" ] && mv "$tsfile" "$OUT/${tag}.attempt${attempt}.invalid.ts"
        fi
    done
    if [ $valid -eq 0 ]; then
        echo "  !! $m r$r $arm $mode never reached a valid (clock-gated) attempt"
        [ -f "$rec" ]    && mv "$rec"    "$OUT/${tag}.invalid"
        [ -f "$tsfile" ] && mv "$tsfile" "$OUT/${tag}.invalid.ts"
    fi
}

echo "session start $(date '+%F %T')  gate=in-run BUSY median clk>=${GATE_MHZ}MHz calls=$CALLS instrumented_from=$DUMP_AT rounds=$ROUNDS"
for M in $MODELS; do
    for r in $(seq 1 "$ROUNDS"); do
        # rotate the 6-arm order every round so no drift can favour one arm
        case $((r % 3)) in
            1) order="cuda:ctrl cuda:ts cuda:tss vulkan:ctrl vulkan:ts vulkan:tss" ;;
            2) order="vulkan:tss vulkan:ts vulkan:ctrl cuda:tss cuda:ts cuda:ctrl" ;;
            0) order="cuda:ts vulkan:ctrl vulkan:tss cuda:ctrl cuda:tss vulkan:ts" ;;
        esac
        for a in $order; do
            run_arm "$M" "$r" "${a%%:*}" "${a##*:}"
        done
    done
done
echo "session end   $(date '+%F %T')"
echo "raw: $OUT"
