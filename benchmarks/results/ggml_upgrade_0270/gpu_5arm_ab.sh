#!/usr/bin/env bash
# gpu_5arm_ab.sh — matched-protocol, ONE-session, five-arm GPU A/B:
#   torch-CUDA (official fp32)  |  cpp-CUDA 0.24.0  |  cpp-Vulkan 0.24.0
#                               |  cpp-CUDA 0.27.0  |  cpp-Vulkan 0.27.0
#
# Two questions in one session, because a ratio whose numerator and denominator
# come from different sessions is not a measurement:
#   1. does the 0.27.0 candidate beat the OFFICIAL pytorch-cuda arm?
#   2. does it beat the 0.24.0 base it would replace (the upgrade's own gain)?
#
# The arms ALTERNATE inside each round and the arm ORDER IS ROTATED every
# round, so no session drift (thermal, co-tenant, clock ramp) can favour one
# arm. Per arm per round we take min-of-N over the iterations — contention only
# ADDS latency, so the min converges to the uncontended floor — then min over
# rounds. A GPU clock/util sample is taken after EVERY arm so a contaminated
# session is visible instead of silently averaged in. An IDLE GPU sits at a low
# SM clock, so the pre-flight `clk*2 >= maxclk` predicate in
# refresh_latency_charts.sh refuses even a clean box; sampling DURING the run
# is the honest check.
set -u
BASE=${BASE:-/home/asher/develop/code/dl/MultiViewRecon}
CAND=${CAND:-/tmp/mvr027b}
OUT=${OUT:-$BASE/benchmarks/results/ggml_upgrade_0270/gpu_ab}
TORCH_PY=${TORCH_PY:-$HOME/.venvs/moge-cuda/bin/python}
REPEATS=${REPEATS:-30}
WARMUP=${WARMUP:-5}
ROUNDS=${ROUNDS:-3}
ARCHES=${ARCHES:-"moge2 moge3"}
QUANT=${QUANT:-f16}
FRAMES=/tmp/frames518_s1.bin

mkdir -p "$OUT"
[[ -f $FRAMES ]] || python3 -c "import numpy as np; np.random.default_rng(7).random((1,3,518,518),dtype=np.float32).tofile('$FRAMES')"

clock_sample() {
  nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,utilization.gpu,temperature.gpu,power.draw \
    --format=csv,noheader,nounits 2>/dev/null
}

run_torch() {  # $1=arch $2=round
  local arch=$1 r=$2
  if [[ $arch == moge3 ]]; then
    "$TORCH_PY" "$BASE/scripts/bench_torch_moge3.py" --device cuda \
      --repeats "$REPEATS" --warmup "$WARMUP" \
      "$OUT/r${r}/torch_${arch}_cuda.json" \
      > "$OUT/r${r}/torch_${arch}_cuda.log" 2>&1
  else
    "$TORCH_PY" "$BASE/scripts/bench_torch_${arch}.py" --device cuda \
      --repeats "$REPEATS" --warmup "$WARMUP" \
      --out "$OUT/r${r}/torch_${arch}_cuda.json" \
      > "$OUT/r${r}/torch_${arch}_cuda.log" 2>&1
  fi
  local rc=$?
  echo "  [r$r] torch-$arch-cuda rc=$rc clk=$(clock_sample)"
  return $rc
}

run_cpp() {  # $1=arch $2=round $3=tree(BASE|CAND) $4=backend(cuda|vulkan)
  local arch=$1 r=$2 tree=$3 be=$4
  local root tag
  if [[ $tree == BASE ]]; then root=$BASE; tag=base024; else root=$CAND; tag=cand027; fi
  python3 "$BASE/benchmarks/bench_latency.py" --cli "$root/build-${be}/bin/vggt-cli" \
    --models-dir "$BASE/models/gguf" --model "$arch" --quants "$QUANT" \
    --frames "$FRAMES" --H 518 --W 518 --S 1 \
    --repeats "$REPEATS" --warmup "$WARMUP" \
    --out "$OUT/r${r}/${tag}_${be}" > "$OUT/r${r}/${tag}_${be}_${arch}.log" 2>&1
  local rc=$?
  echo "  [r$r] $tag-$arch-$be rc=$rc clk=$(clock_sample)"
  return $rc
}

echo "GPU 5-arm A/B  out=$OUT  repeats=$REPEATS warmup=$WARMUP rounds=$ROUNDS"
echo "quant=$QUANT frames=$FRAMES  start clk=$(clock_sample)"

for arch in $ARCHES; do
  for r in $(seq 1 "$ROUNDS"); do
    mkdir -p "$OUT/r${r}/base024_cuda" "$OUT/r${r}/base024_vulkan" \
             "$OUT/r${r}/cand027_cuda" "$OUT/r${r}/cand027_vulkan"
    echo "=== $arch round $r ==="
    if (( r % 2 == 1 )); then
      run_torch "$arch" "$r"
      run_cpp "$arch" "$r" BASE cuda
      run_cpp "$arch" "$r" CAND cuda
      run_cpp "$arch" "$r" BASE vulkan
      run_cpp "$arch" "$r" CAND vulkan
    else
      run_cpp "$arch" "$r" CAND vulkan
      run_cpp "$arch" "$r" BASE vulkan
      run_cpp "$arch" "$r" CAND cuda
      run_cpp "$arch" "$r" BASE cuda
      run_torch "$arch" "$r"
    fi
  done
done

echo "DONE  end clk=$(clock_sample)"
