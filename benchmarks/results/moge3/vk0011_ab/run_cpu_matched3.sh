#!/usr/bin/env bash
# MATCHED-protocol CPU comparison with the pre-round control arm IN THE SAME
# SESSION, 2026-12-11.
#
# WHY a third arm: the 2026-12-10c ratio (moge3 0.663x, moge2 0.670x) and today's
# (moge3 0.677x, moge2 0.671x) were measured in DIFFERENT sessions. A CPU min
# moves with the thermal state of the box -- the same shipped binary measures
# 2277.90 ms at warmup 2 / repeats 4 and 2358.64 ms at warmup 5 / repeats 10 --
# so a cross-session ratio change is not evidence of a lever. This harness puts
# torch, cpp-shipped and cpp-pre-round in ONE alternating loop with the same
# warmup/repeats on all three, so the ratio change is a same-session measurement.
#
#   torch   scripts/bench_torch_moge{2,3}.py --device cpu (fp32, official module)
#   cpp A   build-cpu/bin/vggt-cli                     (patch 0011 + tail reshape)
#   cpp D   same binary, MAPGGML_NO_PADREP=1 MAPGGML_NO_CONV_TAIL_RESHAPE=1
#           = the pre-round CPU graph (the 4-cont + 4-concat pad chain and the
#             permute+cont conv tail)
set -uo pipefail
cd "$(dirname "$0")/../../../.."
REPO=$PWD
PY=$HOME/.venvs/moge-cuda/bin/python
FRAMES=/tmp/frames518_s1.bin
OUT=${OUT:-/tmp/vk0011_cpu_matched3}
WARMUP=${WARMUP:-5}
REPEATS=${REPEATS:-10}
ROUNDS=${ROUNDS:-3}
mkdir -p "$OUT"

cpp() {  # $1 = model, $2 = arm, $3 = label
    if [ "$2" = "D" ]; then
        env -u MAPGGML_NO_PADREP -u MAPGGML_NO_CONV_TAIL_RESHAPE \
            MAPGGML_NO_PADREP=1 MAPGGML_NO_CONV_TAIL_RESHAPE=1 \
            "$REPO/build-cpu/bin/vggt-cli" --model "models/gguf/$1-f16.gguf" \
            --bin "$FRAMES" --H 518 --W 518 --S 1 --out-prefix "$OUT/$1_$3" \
            --timing --warmup "$WARMUP" --repeats "$REPEATS" > "$OUT/$1_$3.log" 2>&1
    else
        env -u MAPGGML_NO_PADREP -u MAPGGML_NO_CONV_TAIL_RESHAPE \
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
    print("   ratio vs torch:  A (shipped) %.3fx    D (pre-round) %.3fx"
          % (t / a, t / d))
    print("   A vs D (same session)          %.4fx   (%+.2f ms)"
          % (d / a, d - a))
    # paired per-round deltas, robust to the thermal drift
    pairs = list(zip(by[model]["A"], by[model]["D"]))
    print("   per-round paired D-A           %s ms"
          % ", ".join("%.2f" % (dd - aa) for aa, dd in pairs))
    print("   per-round paired D/A           %s"
          % ", ".join("%.4fx" % (dd / aa) for aa, dd in pairs))
    print()
PY
echo "raw: $OUT"
