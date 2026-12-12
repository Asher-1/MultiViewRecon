#!/usr/bin/env bash
# cpu_3arm_shipped.sh — MATCHED-protocol CPU session on the SHIPPED ggml 0.27.0
# binaries, for the moge2/moge3 chart rows.
#
# Why: the CPU rows in benchmarks/results/moge{2,3}/latency_*_CPU.json were
# measured at 14:52 on 2026-12-12, i.e. BEFORE the 0.27.0 pin + rebuild
# (19:23/19:53), so the chart's CPU bars would show 0.24.0 numbers next to
# 0.27.0 GPU bars. The two-sided CPU ratio itself already has a matched-session
# value on the shipped binaries (results/ggml_upgrade_0270/
# cpu_matched3_0270_2026-12-12.txt: 0.726x / 0.705x); this run exists to make
# the CHART rows come from one session as well — torch and cpp alternate inside
# each round and the order rotates, so no thermal drift can favour one arm.
#
# Statistic: min-of-30 per arm per round, then min over rounds (contention and
# thermal state only ADD latency). The CPU floor moves with the box's thermal
# state — the same shipped binary measured 2277.90 ms at warmup 2 / repeats 4
# and 2358.64 ms at warmup 5 / repeats 10 — which is exactly why both arms must
# live in one loop with identical warmup/repeats.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
OUT=${OUT:-$REPO/benchmarks/results/moge_cpu_ab_shipped_2026-12-12}
PY=${TORCH_PY:-$HOME/.venvs/moge-cuda/bin/python}
FRAMES=/tmp/frames518_s1.bin
REPEATS=${REPEATS:-30}
WARMUP=${WARMUP:-5}
ROUNDS=${ROUNDS:-2}
ARCHES=${ARCHES:-"moge2 moge3"}
QUANT=${QUANT:-"f16 q8_0"}

mkdir -p "$OUT"
[[ -f $FRAMES ]] || python3 -c "import numpy as np; np.random.default_rng(7).random((1,3,518,518),dtype=np.float32).tofile('$FRAMES')"

probe() { echo "load=$(cut -d' ' -f1-3 /proc/loadavg)"; }

run_torch() {  # $1=arch $2=round
  local arch=$1 r=$2
  if [[ $arch == moge3 ]]; then
    "$PY" scripts/bench_torch_moge3.py "$OUT/r${r}/torch_${arch}_cpu.json" \
      --device cpu --warmup "$WARMUP" --repeats "$REPEATS" \
      > "$OUT/r${r}/torch_${arch}_cpu.log" 2>&1
  else
    "$PY" scripts/bench_torch_moge2.py --device cpu \
      --warmup "$WARMUP" --repeats "$REPEATS" \
      --out "$OUT/r${r}/torch_${arch}_cpu.json" \
      > "$OUT/r${r}/torch_${arch}_cpu.log" 2>&1
  fi
  local rc=$?
  echo "  [r$r] torch-$arch-cpu rc=$rc $(probe)"
  return $rc
}

run_cpp() {  # $1=arch $2=round
  local arch=$1 r=$2
  python3 benchmarks/bench_latency.py --cli build-cpu/bin/vggt-cli \
    --models-dir models/gguf --model "$arch" --quants "$QUANT" \
    --frames "$FRAMES" --H 518 --W 518 --S 1 \
    --repeats "$REPEATS" --warmup "$WARMUP" \
    --out "$OUT/r${r}" > "$OUT/r${r}/cpp_${arch}_cpu.log" 2>&1
  local rc=$?
  echo "  [r$r] cpp-$arch-cpu rc=$rc $(probe)"
  return $rc
}

echo "CPU matched session  out=$OUT  repeats=$REPEATS warmup=$WARMUP rounds=$ROUNDS"
echo "quants=$QUANT frames=$FRAMES  start $(probe)"

for arch in $ARCHES; do
  for r in $(seq 1 "$ROUNDS"); do
    mkdir -p "$OUT/r${r}"
    echo "=== $arch round $r ==="
    if (( r % 2 == 1 )); then
      run_torch "$arch" "$r"
      run_cpp   "$arch" "$r"
    else
      run_cpp   "$arch" "$r"
      run_torch "$arch" "$r"
    fi
  done
done

echo "DONE  end $(probe)"
