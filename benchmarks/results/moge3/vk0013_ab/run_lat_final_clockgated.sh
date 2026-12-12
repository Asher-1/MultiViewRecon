#!/usr/bin/env bash
# run_lat_final_clockgated.sh (vk0013)
#
# The 14:12-14:25 3-backend session of this round is NOT usable for the GPU
# rows: an unnamed co-tenant (the NoMachine desktop, now 1709 MiB / 49% util)
# pinned the SM clock to 405-480 MHz of 3105, i.e. 13-15% of max, which moves
# the FLOOR itself -- min-of-N cannot recover it (that is exactly what
# benchmarks/refresh_latency_charts.sh's predicate refuses: sustained util
# <= 90% AND sm clock >= max/2). Patch 0013 is CPU-only, so this script:
#
#   1. measures the CPU rows unconditionally (2 rounds x 2 models x f16/q8_0),
#   2. then polls the SM clock for up to WAIT_MIN minutes and, only if the
#      repo's predicate passes twice in a row (30 s apart), measures CUDA and
#      Vulkan as well.
#
# If the gate never opens, the GPU rows stay at the vk0011 final-binary values
# (unchanged code, gate cells byte-identical) and the README says so with the
# clock evidence.
set -uo pipefail

cd /home/asher/develop/code/dl/MultiViewRecon
OUT=/tmp/vk0013_lat_final2
FR=/tmp/frames518_s1.bin
WAIT_MIN=${WAIT_MIN:-20}
mkdir -p "$OUT"

if [[ ! -f "$FR" ]]; then
    echo "missing frames file $FR" >&2
    exit 1
fi

stamp() { date '+%F %T'; }

measure() {  # $1 = round, $2 = model, $3 = backend
    local cli="build-$3/bin/vggt-cli"
    echo "########## round $1 $2 $3  ($(stamp)) ##########"
    python3 benchmarks/bench_latency.py \
        --cli "$cli" --models-dir models/gguf \
        --model "$2" --quants "f16 q8_0" \
        --frames "$FR" --H 518 --W 518 --S 1 \
        --repeats 30 --warmup 5 \
        --out "$OUT/r$1_$2_$3" || echo "FAILED $1 $2 $3"
}

echo "== gpu state at start ($(stamp)) =="
nvidia-smi --query-gpu=utilization.gpu,clocks.sm,clocks.max.sm,memory.used \
    --format=csv,noheader | tee -a "$OUT/gpu_state.log"

for round in 1 2; do
    for m in moge3 moge2; do
        measure "$round" "$m" cpu
    done
done
echo "CPU ROWS DONE ($(stamp))"

# ---- clock gate for the GPU rows (the repo's own predicate) ----
usable() {
    local st util clk maxclk
    st=$(nvidia-smi --query-gpu=utilization.gpu,clocks.sm,clocks.max.sm \
        --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | head -n1)
    [[ -z "$st" ]] && return 1
    IFS=',' read -r util clk maxclk <<< "$st"
    util=${util:-0}; clk=${clk:-0}; maxclk=${maxclk:-1}
    echo "  probe $(stamp): util=${util}% sm=${clk}/${maxclk}MHz"
    (( util <= 90 )) && (( clk * 2 >= maxclk ))
}

deadline=$(( $(date +%s) + WAIT_MIN * 60 ))
opened=0
while [ "$(date +%s)" -lt "$deadline" ]; do
    if usable; then
        sleep 30   # confirmation gap: reject a momentary window
        if usable; then
            opened=1
            break
        fi
        echo "  window closed again; keep polling"
    fi
    sleep 60
done

if [[ $opened -eq 1 ]]; then
    echo "GPU CLOCK GATE OPEN ($(stamp)) -- measuring CUDA + Vulkan"
    for round in 1 2; do
        for m in moge3 moge2; do
            for be in cuda vulkan; do
                measure "$round" "$m" "$be"
            done
        done
    done
    echo "ALL DONE ($(stamp))"
else
    echo "GPU CLOCK GATE NEVER OPENED in ${WAIT_MIN} min ($(stamp));"
    echo "GPU rows are NOT measured in this round."
fi

echo "== gpu state at end ($(stamp)) =="
nvidia-smi --query-gpu=utilization.gpu,clocks.sm,clocks.max.sm,memory.used \
    --format=csv,noheader | tee -a "$OUT/gpu_state.log"
