#!/usr/bin/env bash
# run_lat_final_3backend.sh
#
# End-to-end latency of BOTH models on ALL THREE backends, measured on the
# FINAL rebuilt binaries (2026-12-12 00:34:50) in ONE session.
#
# Why: the round's CPU latency rows were measured at 00:29-00:32, i.e. BEFORE
# the final rebuild, and the CUDA/Vulkan rows were still the 2026-12-10 ones
# (vk0010 build). The end-to-end Vulkan/CUDA ratio is one of the two gaps this
# round is about, so it has to be re-measured on the shipped binaries rather
# than inherited from a previous round's log.
#
# Protocol: identical to the landed rows -- bench_latency.py, --repeats 30
# --warmup 5, one process per (model, backend, quant), frames
# /tmp/frames518_s1.bin (exactly 3*518*518 f32), quants "f16 q8_0".
# Statistic: per (model, backend, quant) the MIN over the per-iteration
# iterations_ms of the better of the 2 rounds (min-of-N is the contention-
# robust statistic this repo uses; the box has a permanent display co-tenant).
#
# Output: /tmp/vk0011_lat_final/r<round>_<model>_<backend>/latency_*.json
#         stdout -> /tmp/vk0011_lat_final/run.log
set -uo pipefail

cd /home/asher/develop/code/dl/MultiViewRecon
OUT=/tmp/vk0011_lat_final
FR=/tmp/frames518_s1.bin
mkdir -p "$OUT"

if [[ ! -f "$FR" ]]; then
    echo "missing frames file $FR" >&2
    exit 1
fi

for round in 1 2; do
    for m in moge3 moge2; do
        for be in cuda vulkan cpu; do
            cli="build-${be}/bin/vggt-cli"
            echo "########## round ${round} ${m} ${be} ##########"
            python3 benchmarks/bench_latency.py \
                --cli "$cli" --models-dir models/gguf \
                --model "$m" --quants "f16 q8_0" \
                --frames "$FR" --H 518 --W 518 --S 1 \
                --repeats 30 --warmup 5 \
                --out "$OUT/r${round}_${m}_${be}" || echo "FAILED ${round} ${m} ${be}"
        done
    done
done
echo "ALL DONE"
