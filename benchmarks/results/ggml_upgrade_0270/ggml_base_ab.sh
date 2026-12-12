#!/usr/bin/env bash
# ggml_base_ab.sh — Stage 5 perf A/B for the ggml 0.24.0 -> 0.27.0 base.
#
# Arms:
#   BASE = /home/asher/develop/code/dl/MultiViewRecon/build-cpu/bin/vggt-cli
#          (0.24.0 + the full 13-patch stack, the shipped binary)
#   CAND = /tmp/mvr027/build-cpu/bin/vggt-cli
#          (0.27.0 + the SAME CPU-path patch content: 0010/0011/0012/0013 land
#           clean, and 0001/0004's ggml.h+ggml.c hunks land; the 7 rejected
#           hunks are all in .cu / .comp / ggml-vulkan.cpp, which a CPU build
#           does not compile)
# So the only difference between the arms is the ggml BASE VERSION.
#
# Protocol: bench_latency.py --repeats 12 --warmup 3, one process per
# (model, quant), frames /tmp/frames518_s1.bin (S=1, 518x518); arms ALTERNATE
# inside each round so a session drift hits both equally. Statistic is the min
# over the per-iteration times (contention only adds latency), then the min over
# the rounds; the per-round p50 is printed as the spread.
set -uo pipefail

BASE=/home/asher/develop/code/dl/MultiViewRecon/build-cpu/bin/vggt-cli
CAND=/tmp/mvr027/build-cpu/bin/vggt-cli
MODELS=/home/asher/develop/code/dl/MultiViewRecon/models/gguf
FR=/tmp/frames518_s1.bin
OUT=/tmp/ggml_base_ab
ROUNDS=${ROUNDS:-3}
REPEATS=${REPEATS:-12}
WARMUP=${WARMUP:-3}

rm -rf "$OUT"; mkdir -p "$OUT"
[[ -f "$FR" ]] || { echo "missing frames $FR" >&2; exit 1; }

stamp() { date '+%F %T'; }

run() {  # $1=round $2=arm $3=model
    local cli="$BASE"; [[ "$2" == "cand" ]] && cli="$CAND"
    echo "##### round $1 arm=$2 model=$3 ($(stamp))"
    python3 /home/asher/develop/code/dl/MultiViewRecon/benchmarks/bench_latency.py \
        --cli "$cli" --models-dir "$MODELS" \
        --model "$3" --quants "f16 q8_0" \
        --frames "$FR" --H 518 --W 518 --S 1 \
        --repeats "$REPEATS" --warmup "$WARMUP" \
        --out "$OUT/r$1_$2_$3" || echo "FAILED r$1 $2 $3"
}

for r in $(seq 1 "$ROUNDS"); do
    for m in moge2 moge3; do
        # alternate the arm order every round so a systematic first-mover
        # advantage (page cache, thermal) cannot bias one arm
        if (( r % 2 == 1 )); then
            run "$r" base "$m"; run "$r" cand "$m"
        else
            run "$r" cand "$m"; run "$r" base "$m"
        fi
    done
done
echo "ALL DONE ($(stamp))"
