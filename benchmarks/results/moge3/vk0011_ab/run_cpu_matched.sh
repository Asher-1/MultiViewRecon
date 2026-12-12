#!/usr/bin/env bash
# MATCHED-protocol CPU comparison: official torch CPU vs cpp CPU, 2026-12-11 (patch 0011 + conv-tail reshape).
#
# The moge2/moge3 reports both say the CPU protocol must be MATCHED on both
# arms — more repeats make a GPU min BETTER but a CPU min WORSE (a 2.4 s
# iteration thermally throttles the i9-14900K), so a 10-rep cell must never be
# divided by a 30-rep one. The CPU ratios quoted until now did exactly that
# (torch 10 reps vs cpp 30 reps). This harness fixes it: identical
# warmup/repeats on both sides AND the two arms alternate inside one loop.
#
#   torch : scripts/bench_torch_moge{2,3}.py --device cpu (fp32, official module)
#   cpp   : build-cpu/bin/vggt-cli --timing (f16 GGUF; the CPU backend stages
#           the encoder as F32, which is the shipped CPU configuration)
set -uo pipefail
cd "$(dirname "$0")/../../../.."
REPO=$PWD
PY=$HOME/.venvs/moge-cuda/bin/python
FRAMES=/tmp/frames518_s1.bin
OUT=/tmp/vk0011_cpu_matched
WARMUP=${WARMUP:-5}
REPEATS=${REPEATS:-10}
ROUNDS=${ROUNDS:-3}
mkdir -p "$OUT"

cpp() {  # $1 = model, $2 = label
    "$REPO/build-cpu/bin/vggt-cli" --model "models/gguf/$1-f16.gguf" \
        --bin "$FRAMES" --H 518 --W 518 --S 1 \
        --out-prefix "$OUT/$1_$2" \
        --timing --warmup "$WARMUP" --repeats "$REPEATS" > /dev/null 2>"$OUT/$1_$2.err"
}

torch_cpu() {  # $1 = model, $2 = label
    if [ "$1" = "moge2" ]; then
        $PY scripts/bench_torch_moge2.py --device cpu \
            --warmup "$WARMUP" --repeats "$REPEATS" \
            --out "$OUT/$1_$2.json" > /dev/null 2>&1
    else
        $PY scripts/bench_torch_moge3.py "$OUT/$1_$2.json" \
            --device cpu --warmup "$WARMUP" --repeats "$REPEATS" > /dev/null 2>&1
    fi
}

for M in ${MODELS:-moge3 moge2}; do
  for r in $(seq 1 "$ROUNDS"); do
    torch_cpu "$M" "r${r}_torch"
    cpp        "$M" "r${r}_cpp"
  done
done

python3 - "$OUT" <<'PY'
import collections, glob, json, os, sys
out = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(out, "*.json"))):
    name = os.path.basename(f)[:-5].replace(".meta", "")
    d = json.load(open(f))
    if "timing_ms" in d:
        t = d["timing_ms"]; it = t["iterations_ms"]
        rows.append((name, "cpp-CPU", min(it), t["inference_p50"], len(it)))
    else:
        rows.append((name, "torch-CPU", d["infer_ms_min"], d["infer_ms_p50"],
                     d["repeats"]))
print("# %-22s %-10s %10s %10s %6s" % ("label", "side", "min_ms", "p50_ms", "reps"))
for r in rows:
    print("  %-22s %-10s %10.2f %10.2f %6d" % r)
by = collections.defaultdict(lambda: collections.defaultdict(list))
for name, side, mn, p50, n in rows:
    model, rnd, arm = name.split("_")
    by[model][arm].append(mn)
print()
print("# min over the rounds (each round is itself min-of-N with MATCHED N)")
for model in sorted(by):
    t = min(by[model]["torch"]); c = min(by[model]["cpp"])
    print("  %-6s torch %9.2f ms   cpp %9.2f ms   ratio %.3fx"
          % (model, t, c, t / c))
    print("         per-round torch %s" % ", ".join("%.2f" % v for v in by[model]["torch"]))
    print("         per-round cpp   %s" % ", ".join("%.2f" % v for v in by[model]["cpp"]))
PY
echo "raw: $OUT"
