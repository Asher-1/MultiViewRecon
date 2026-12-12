#!/usr/bin/env bash
# End-to-end CPU A/B for the two 2026-12-11 CPU levers (ggml patch 0011's
# replicate pad, and the opt-in conv-tail reshape), same binary, four arms,
# alternating order between rounds.
#
#   A  default                                   both levers ON (shipped)
#   B  MAPGGML_NO_PADREP=1                       pad OFF  -> the 4-cont + 4-concat chain
#   C  MAPGGML_NO_CONV_TAIL_RESHAPE=1            tail OFF -> the permute+cont copy
#   D  both variables set                        = the pre-round state
#
# MAPGGML_NO_PADREP is read at graph-build time, so this cannot be a
# same-PROCESS A/B; it is same-BINARY with the arms alternating inside one
# loop, 3 rounds, min-of-N inside each run. The in-kernel arm of patch 0011
# (MAPGGML_NO_CPU_PAD_REPLICATE) IS same-process and is measured in
# tests/cpu_ops_bench.cpp section F.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
REPO=$PWD
FRAMES=/tmp/frames518_s1.bin
OUT=${OUT:-/tmp/vk0011_cpu_e2e}
WARMUP=${WARMUP:-2}
REPEATS=${REPEATS:-4}
ROUNDS=${ROUNDS:-3}
mkdir -p "$OUT"

run_one() {  # $1 = model, $2 = arm, $3 = label
    local env_args=()
    case "$2" in
        A) ;;
        B) env_args=(MAPGGML_NO_PADREP=1) ;;
        C) env_args=(MAPGGML_NO_CONV_TAIL_RESHAPE=1) ;;
        D) env_args=(MAPGGML_NO_PADREP=1 MAPGGML_NO_CONV_TAIL_RESHAPE=1) ;;
    esac
    env -u MAPGGML_NO_PADREP -u MAPGGML_NO_CONV_TAIL_RESHAPE \
        "${env_args[@]}" \
        "$REPO/build-cpu/bin/vggt-cli" --model "models/gguf/$1-f16.gguf" \
        --bin "$FRAMES" --H 518 --W 518 --S 1 \
        --out-prefix "$OUT/$1_$3" \
        --timing --warmup "$WARMUP" --repeats "$REPEATS" \
        > "$OUT/$1_$3.log" 2>&1
}

for M in ${MODELS:-moge3 moge2}; do
  for r in $(seq 1 "$ROUNDS"); do
    if [ $((r % 2)) -eq 1 ]; then order="A B C D"; else order="D C B A"; fi
    for a in $order; do
        run_one "$M" "$a" "r${r}_${a}"
        echo "$M round $r arm $a done"
    done
  done
done

python3 - "$OUT" <<'PY'
import collections, glob, json, os, sys
out = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(out, "*_r*_*.log"))):
    name = os.path.basename(f)[:-4]
    txt = open(f).read()
    js = [l for l in txt.splitlines() if l.startswith("{")]
    if not js:
        continue
    d = json.loads(js[-1])["timing_ms"]
    rows.append((name, min(d["iterations_ms"]), d["iterations_ms"]))
print("# end-to-end CPU, four arms, same binary, alternating order between rounds")
print(f"# {'run':<18s} {'min ms':>10s}  iterations")
for name, mn, it in rows:
    print(f"  {name:<18s} {mn:>10.2f}  " + ", ".join("%.0f" % v for v in it))
by = collections.defaultdict(lambda: collections.defaultdict(list))
for name, mn, it in rows:
    model, rnd, arm = name.split("_")
    by[model][arm].append(mn)
print()
for model in sorted(by):
    print(f"# {model}: min over {len(by[model]['A'])} rounds")
    for arm in sorted(by[model]):
        print(f"    arm {arm}: {min(by[model][arm]):9.2f} ms   per-round "
              + ", ".join("%.2f" % v for v in by[model][arm]))
    a = min(by[model]['A']); d = min(by[model]['D'])
    b = min(by[model]['B']); c = min(by[model]['C'])
    print(f"    A (shipped) vs D (pre-round)  = {d/a:.4f}x   ({d-a:+.2f} ms)")
    print(f"    pad lever alone  (B/A)        = {b/a:.4f}x   ({b-a:+.2f} ms)")
    print(f"    tail lever alone (C/A)        = {c/a:.4f}x   ({c-a:+.2f} ms)")
    print()
PY
echo "raw: $OUT"
