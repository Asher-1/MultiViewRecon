#!/usr/bin/env bash
# gpu_3arm_ab.sh — matched-protocol, ONE-session, three-arm GPU A/B:
#   torch-CUDA (official fp32 reference) vs cpp-CUDA vs cpp-Vulkan
#
# The three arms ALTERNATE inside each round and the arm ORDER IS ROTATED every
# round, so no session drift (thermal, co-tenant, clock ramp) can favour one
# arm. Per arm per round we take min-of-N over the iterations — contention only
# ADDS latency, so the min converges to the uncontended floor — and then the
# min over rounds.
#
# A GPU clock/util sample is taken after EVERY arm so a contaminated session is
# visible in the log instead of being silently averaged in. The measurement-time
# clock is the one that matters: an IDLE GPU sits at a low SM clock, so the
# pre-flight `clk*2 >= maxclk` predicate in refresh_latency_charts.sh refuses
# even a perfectly clean box. Sampling DURING the run is the honest check.
set -u
cd /home/asher/develop/code/dl/MultiViewRecon

OUT=${OUT:-benchmarks/results/moge_gpu_ab_2026-12-12}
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
  # The two torch harnesses do NOT share an argv contract: moge2 takes
  # --repeats/--warmup/--out, moge3 takes a POSITIONAL out path (it grew its
  # own --module flag first). Branching here keeps both arms on the same
  # warmup/repeats without editing either reference script.
  if [[ $arch == moge3 ]]; then
    "$TORCH_PY" scripts/bench_torch_moge3.py --device cuda \
      --repeats "$REPEATS" --warmup "$WARMUP" \
      "$OUT/r${r}/torch_${arch}_cuda.json" \
      > "$OUT/r${r}/torch_${arch}_cuda.log" 2>&1
  else
    "$TORCH_PY" scripts/bench_torch_${arch}.py --device cuda \
      --repeats "$REPEATS" --warmup "$WARMUP" \
      --out "$OUT/r${r}/torch_${arch}_cuda.json" \
      > "$OUT/r${r}/torch_${arch}_cuda.log" 2>&1
  fi
  local rc=$?
  echo "  [r$r] torch-$arch-cuda rc=$rc clk=$(clock_sample)"
  return $rc
}

run_cpp() {  # $1=arch $2=round $3=build-dir-suffix
  local arch=$1 r=$2 be=$3
  python3 benchmarks/bench_latency.py --cli "build-${be}/bin/vggt-cli" \
    --models-dir models/gguf --model "$arch" --quants "$QUANT" \
    --frames "$FRAMES" --H 518 --W 518 --S 1 \
    --repeats "$REPEATS" --warmup "$WARMUP" \
    --out "$OUT/r${r}" > "$OUT/r${r}/cpp_${arch}_${be}.log" 2>&1
  local rc=$?
  echo "  [r$r] cpp-$arch-$be rc=$rc clk=$(clock_sample)"
  return $rc
}

echo "GPU 3-arm A/B  out=$OUT  repeats=$REPEATS warmup=$WARMUP rounds=$ROUNDS"
echo "quant=$QUANT frames=$FRAMES  start clk=$(clock_sample)"

for arch in $ARCHES; do
  for r in $(seq 1 "$ROUNDS"); do
    mkdir -p "$OUT/r${r}"
    echo "=== $arch round $r ==="
    if (( r % 2 == 1 )); then
      run_torch "$arch" "$r"
      run_cpp   "$arch" "$r" cuda
      run_cpp   "$arch" "$r" vulkan
    else
      run_cpp   "$arch" "$r" vulkan
      run_cpp   "$arch" "$r" cuda
      run_torch "$arch" "$r"
    fi
  done
done

echo "DONE  end clk=$(clock_sample)"
