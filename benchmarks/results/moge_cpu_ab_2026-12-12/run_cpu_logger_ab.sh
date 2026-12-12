#!/usr/bin/env bash
# Same-session per-node logger A/B for ggml patch 0013 (CPU conv_transpose
# k==s==2 as one llamafile_sgemm).
#
# WHY a same-session A/B and not a diff against RESULTS.md 20.3: that table was
# measured on the pre-0013 binary in a DIFFERENT session, and its total
# (2659.54 ms) is ~163 ms above what patch 0013 alone accounts for
# (the end-to-end same-session A/B is +124.57 ms on moge3). A per-family delta
# taken across sessions therefore mixes the lever with session drift, and the
# drift is larger than several of the family deltas. So the two arms alternate
# here with the SAME warmup/repeats and the per-family delta is read off the
# paired rounds.
#
#   arm A  MAPGGML_NO_CPU_CONVT_GEMM UNSET  (patch 0013 shipped)
#   arm D  MAPGGML_NO_CPU_CONVT_GEMM=1      (patch 0013 OFF)
#
# env discipline (AGENTS pitfall #30c): getenv() != NULL counts as SET even for
# an empty string, so the "on" arm must UNSET the variable.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
test -x "$REPO/build-cpu/bin/vggt-cli" || { echo "FATAL: no build-cpu/bin/vggt-cli"; exit 1; }
FRAMES=/tmp/frames518_s1.bin
OUT=${OUT:-/tmp/cpu_logger_ab}
WARMUP=${WARMUP:-2}
REPEATS=${REPEATS:-6}
ROUNDS=${ROUNDS:-2}
mkdir -p "$OUT"
[[ -f $FRAMES ]] || python3 -c "import numpy as np; np.random.default_rng(7).random((1,3,518,518),dtype=np.float32).tofile('$FRAMES')"

one() {  # $1 = model, $2 = arm, $3 = label
    local m=$1 arm=$2 lbl=$3
    if [ "$arm" = "D" ]; then
        env -u MAPGGML_NO_PADREP -u MAPGGML_NO_CONV_TAIL_RESHAPE \
            -u MAPGGML_NO_CPU_CONVT_GEMM MAPGGML_NO_CPU_CONVT_GEMM=1 \
            MAPGGML_CPU_PERF_LOGGER=1 \
            "$REPO/build-cpu/bin/vggt-cli" --model "models/gguf/$m-f16.gguf" \
            --bin "$FRAMES" --H 518 --W 518 --S 1 --out-prefix "$OUT/${m}_${lbl}" \
            --timing --warmup "$WARMUP" --repeats "$REPEATS" \
            > "$OUT/${m}_${lbl}.log" 2>&1
    else
        env -u MAPGGML_NO_PADREP -u MAPGGML_NO_CONV_TAIL_RESHAPE \
            -u MAPGGML_NO_CPU_CONVT_GEMM \
            MAPGGML_CPU_PERF_LOGGER=1 \
            "$REPO/build-cpu/bin/vggt-cli" --model "models/gguf/$m-f16.gguf" \
            --bin "$FRAMES" --H 518 --W 518 --S 1 --out-prefix "$OUT/${m}_${lbl}" \
            --timing --warmup "$WARMUP" --repeats "$REPEATS" \
            > "$OUT/${m}_${lbl}.log" 2>&1
    fi
    echo "$m round $lbl done (rc=$?)"
}

for M in ${MODELS:-moge3 moge2}; do
  # the graph .dot is arm-independent (patch 0013 is bit-exact at graph level)
  "$REPO/build-cpu/bin/vggt-cli" --model "models/gguf/$M-f16.gguf" \
      --bin "$FRAMES" --H 518 --W 518 --S 1 --out-prefix "$OUT/dot_$M" \
      --dot "$OUT/$M.dot" --warmup 0 --repeats 1 > "$OUT/dot_$M.log" 2>&1
  for r in $(seq 1 "$ROUNDS"); do
    if [ $((r % 2)) -eq 1 ]; then order="A D"; else order="D A"; fi
    for a in $order; do one "$M" "$a" "r${r}_${a}"; done
  done
done
echo "raw: $OUT"
