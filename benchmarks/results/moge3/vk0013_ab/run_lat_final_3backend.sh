#!/usr/bin/env bash
# run_lat_final_3backend.sh (vk0013)
#
# End-to-end latency of BOTH models on ALL THREE backends, measured on the
# FINAL rebuilt binaries of the patch-0013 round (2026-12-12 14:07) in ONE
# session.
#
# Why: patch 0013 changes only ggml-cpu, and the 12-cell gate log shows the
# CUDA / Vulkan cells byte-identical to the vk0012 baseline -- but the CPU rows
# moved, so the shipped CPU latency json has to be re-measured rather than
# inherited. All three build dirs were rebuilt, so all three rows are re-measured
# on the same binaries.
#
# Protocol: identical to the landed rows -- bench_latency.py, --repeats 30
# --warmup 5, one process per (model, backend, quant), frames
# /tmp/frames518_s1.bin (exactly 3*518*518 f32), quants "f16 q8_0".
# Statistic: per (model, backend, quant) the MIN over the per-iteration
# iterations_ms of the better of the 2 rounds (min-of-N is the contention-robust
# statistic this repo uses; the box has a permanent display co-tenant).
#
# Output: /tmp/vk0013_lat_final/r<round>_<model>_<backend>/latency_*.json
#         stdout -> /tmp/vk0013_lat_final/run.log
set -uo pipefail

cd /home/asher/develop/code/dl/MultiViewRecon
OUT=/tmp/vk0013_lat_final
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
