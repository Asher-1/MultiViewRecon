#!/usr/bin/env bash
# End-to-end CPU A/B for ggml patch 0010 (im2col output-row split), 2026-12-10c.
#
# SAME BINARY, alternating arms inside one loop, so a thermal/co-tenant drift
# hits both arms equally. The arm is the patch's own control variable:
#   OFF  MAPGGML_NO_CPU_IM2COL_ROWSPLIT=1  -> upstream IC split
#   ON   variable UNSET                    -> shipped output-row split
# (pitfall #30c: getenv() != nullptr counts as SET even for an empty string, so
# the ON arm must UNSET it, not clear it.)
#
# CPU protocol: a CPU min gets WORSE with more repeats (a 2.4 s iteration
# thermally throttles the i9-14900K), so BOTH arms use the same small repeat
# count and are interleaved rather than run back to back.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
REPO=$PWD
FRAMES=/tmp/frames518_s1.bin
OUT=/tmp/vk0010_cpu_ab
ROUNDS=${ROUNDS:-3}
WARMUP=${WARMUP:-3}
REPEATS=${REPEATS:-12}
mkdir -p "$OUT"

cli() {  # $1 = model, $2 = label
    "$REPO/build-cpu/bin/vggt-cli" --model "models/gguf/$1-f16.gguf" \
        --bin "$FRAMES" --H 518 --W 518 --S 1 \
        --out-prefix "$OUT/$1_$2" \
        --timing --warmup "$WARMUP" --repeats "$REPEATS" > /dev/null 2>"$OUT/$1_$2.err"
}

printf '# CPU e2e A/B patch 0010 — %s, warmup %s / repeats %s, alternating arms\n' \
    "$(date +%F)" "$WARMUP" "$REPEATS"
printf '# %-26s %-8s %10s %10s %6s\n' label backend min_ms p50_ms reps

for M in ${MODELS:-moge3 moge2}; do
  for r in $(seq 1 "$ROUNDS"); do
    ( export MAPGGML_NO_CPU_IM2COL_ROWSPLIT=1
      cli "$M" "r${r}_OFF" )
    ( unset MAPGGML_NO_CPU_IM2COL_ROWSPLIT
      cli "$M" "r${r}_ON" )
  done
done

python3 - "$OUT" <<'PY'
import glob, json, os, sys
out = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(out, "*.meta.json"))):
    name = os.path.basename(f)[:-len(".meta.json")]
    d = json.load(open(f))
    e = d["entries"]["f16"]
    it = e["iterations_ms"]
    rows.append((name, e["backend"], min(it), e["inference_ms"]["p50"], len(it)))
for r in rows:
    print("  %-26s %-8s %10.2f %10.2f %6d" % r)

# per-model summary
import collections
by = collections.defaultdict(lambda: {"OFF": [], "ON": []})
for name, be, mn, p50, n in rows:
    model, arm = name.split("_")[0], ("OFF" if name.endswith("_OFF") else "ON")
    by[model][arm].append(mn)
print()
for model, arms in sorted(by.items()):
    off, on = arms["OFF"], arms["ON"]
    if not off or not on:
        continue
    mo, mn = min(off), min(on)
    print("  %-6s OFF min-of-rounds %9.2f ms   ON min-of-rounds %9.2f ms   %.3fx"
          % (model, mo, mn, mo / mn))
PY
echo "raw meta jsons: $OUT"
