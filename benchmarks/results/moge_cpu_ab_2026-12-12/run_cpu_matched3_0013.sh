#!/usr/bin/env bash
# MATCHED-protocol CPU comparison, 2026-12-12, on the PATCH-0013 binaries.
#
# WHY this run exists: the two-sided CPU ratios 0.685x (moge3) / 0.718x (moge2)
# in RESULTS.md come from a ONE-session three-arm run on 2026-12-11 whose cpp arm
# was the PATCH-0011 binary. Patch 0013 (CPU conv_transpose k==s==2 as one
# llamafile_sgemm) landed afterwards and the torch arm was never re-measured, so
# those ratios have no patch-0013 value. Dividing the new cpp number by the old
# torch number would mix sessions and produce a number that looks like a
# measurement and is not one (the CPU min moves with the thermal state of the
# box: the same shipped binary measured 2277.90 ms at warmup 2 / repeats 4 and
# 2358.64 ms at warmup 5 / repeats 10).
#
# So all three arms live in ONE alternating loop with the SAME warmup/repeats:
#   torch  scripts/bench_torch_moge{2,3}.py --device cpu (fp32, official module)
#   cpp A  build-cpu/bin/vggt-cli                      (patch 0013 shipped)
#   cpp D  same binary, MAPGGML_NO_CPU_CONVT_GEMM=1    (patch 0013 OFF)
#
# D is the same-binary control arm, so the A-vs-D delta is a same-session
# measurement of lever 0013 and the T-vs-A ratio is the patch-0013 two-sided
# CPU ratio this round owes.
#
# env-var discipline (AGENTS pitfall #30c): getenv() != NULL counts as SET even
# for an empty string, so the "on" arm must UNSET the variable and the "off" arm
# must set it to a non-empty value. Every arm explicitly clears all three CPU
# levers so no stale shell export can leak into an arm.
set -uo pipefail
# this script lives in benchmarks/results/<dir>/ — three levels below the repo
# root (a two-level cd silently ran every arm against benchmarks/build-cpu and
# produced 113-byte "no such file" logs that still exited 0).
cd "$(dirname "$0")/../../.."
REPO=$PWD
test -x "$REPO/build-cpu/bin/vggt-cli" || { echo "FATAL: no build-cpu/bin/vggt-cli under $REPO"; exit 1; }
PY=$HOME/.venvs/moge-cuda/bin/python
FRAMES=/tmp/frames518_s1.bin
OUT=${OUT:-/tmp/cpu_matched3_0013}
WARMUP=${WARMUP:-5}
REPEATS=${REPEATS:-10}
ROUNDS=${ROUNDS:-3}
mkdir -p "$OUT"
[[ -f $FRAMES ]] || python3 -c "import numpy as np; np.random.default_rng(7).random((1,3,518,518),dtype=np.float32).tofile('$FRAMES')"

cpp() {  # $1 = model, $2 = arm, $3 = label
    if [ "$2" = "D" ]; then
        env -u MAPGGML_NO_PADREP -u MAPGGML_NO_CONV_TAIL_RESHAPE \
            -u MAPGGML_NO_CPU_CONVT_GEMM \
            MAPGGML_NO_CPU_CONVT_GEMM=1 \
            "$REPO/build-cpu/bin/vggt-cli" --model "models/gguf/$1-f16.gguf" \
            --bin "$FRAMES" --H 518 --W 518 --S 1 --out-prefix "$OUT/$1_$3" \
            --timing --warmup "$WARMUP" --repeats "$REPEATS" > "$OUT/$1_$3.log" 2>&1
    else
        env -u MAPGGML_NO_PADREP -u MAPGGML_NO_CONV_TAIL_RESHAPE \
            -u MAPGGML_NO_CPU_CONVT_GEMM \
            "$REPO/build-cpu/bin/vggt-cli" --model "models/gguf/$1-f16.gguf" \
            --bin "$FRAMES" --H 518 --W 518 --S 1 --out-prefix "$OUT/$1_$3" \
            --timing --warmup "$WARMUP" --repeats "$REPEATS" > "$OUT/$1_$3.log" 2>&1
    fi
}

torch_cpu() {  # $1 = model, $2 = label
    if [ "$1" = "moge2" ]; then
        $PY scripts/bench_torch_moge2.py --device cpu --warmup "$WARMUP" \
            --repeats "$REPEATS" --out "$OUT/$1_$2.json" > /dev/null 2>&1
    else
        $PY scripts/bench_torch_moge3.py "$OUT/$1_$2.json" --device cpu \
            --warmup "$WARMUP" --repeats "$REPEATS" > /dev/null 2>&1
    fi
}

for M in ${MODELS:-moge3 moge2}; do
  [ "${PARSE_ONLY:-0}" = "1" ] && break
  for r in $(seq 1 "$ROUNDS"); do
    if [ $((r % 2)) -eq 1 ]; then order="T A D"; else order="D A T"; fi
    for a in $order; do
        if [ "$a" = "T" ]; then torch_cpu "$M" "r${r}_T"; else cpp "$M" "$a" "r${r}_${a}"; fi
        echo "$M round $r arm $a done"
    done
  done
done

python3 - "$OUT" <<'PY'
import collections, glob, json, os, sys
out = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(out, "*_r*_*"))):
    if f.endswith(".meta.json") or f.endswith(".bin"):
        continue
    if f.endswith(".log"):
        name = os.path.basename(f)[:-4]
        txt = open(f).read()
        js = [l for l in txt.splitlines() if l.startswith("{")]
        if not js:
            continue
        t = json.loads(js[-1])["timing_ms"]
        rows.append((name, "cpp", min(t["iterations_ms"]), t["inference_p50"], len(t["iterations_ms"])))
    elif f.endswith(".json"):
        name = os.path.basename(f)[:-5]
        d = json.load(open(f))
        rows.append((name, "torch", d["infer_ms_min"], d["infer_ms_p50"], d["repeats"]))
print("# %-20s %-6s %10s %10s %6s" % ("label", "side", "min_ms", "p50_ms", "reps"))
for r in rows:
    print("  %-20s %-6s %10.2f %10.2f %6d" % r)
by = collections.defaultdict(lambda: collections.defaultdict(list))
for name, side, mn, p50, n in rows:
    model, rnd, arm = name.split("_")
    by[model][arm].append(mn)
print()
for model in sorted(by):
    t = min(by[model]["T"]); a = min(by[model]["A"]); d = min(by[model]["D"])
    print("# %s  (min over %d rounds, each round min-of-N with MATCHED N)"
          % (model, len(by[model]["A"])))
    print("   torch      %9.2f ms   per-round %s"
          % (t, ", ".join("%.2f" % v for v in by[model]["T"])))
    print("   cpp A      %9.2f ms   per-round %s"
          % (a, ", ".join("%.2f" % v for v in by[model]["A"])))
    print("   cpp D      %9.2f ms   per-round %s"
          % (d, ", ".join("%.2f" % v for v in by[model]["D"])))
    print("   ratio vs torch:  A (patch 0013) %.3fx    D (0013 OFF) %.3fx"
          % (t / a, t / d))
    print("   A vs D (same session)          %.4fx   (%+.2f ms)"
          % (d / a, d - a))
    pairs = list(zip(by[model]["A"], by[model]["D"]))
    print("   per-round paired D-A           %s ms"
          % ", ".join("%.2f" % (dd - aa) for aa, dd in pairs))
    print("   per-round paired D/A           %s"
          % ", ".join("%.4fx" % (dd / aa) for aa, dd in pairs))
    print()
PY
echo "raw: $OUT"
