#!/usr/bin/env bash
# End-to-end CPU A/B for ggml patch 0013 (conv_transpose k==s==2 as one
# tinyBLAS GEMM + phase scatter), SAME BINARY, arms alternating between
# rounds so a thermal / co-tenant drift hits both arms equally.
#
#   A  default                            patch 0013 ON  (shipped)
#   B  MAPGGML_NO_CPU_CONVT_GEMM=1        patch 0013 OFF (upstream permute +
#                                         vec_dot + scatter-add)
#
# The variable is read per CALL inside the op, so this is a same-binary A/B;
# the arms are still separate PROCESSES (the CLI is one model per process), and
# `env -u` guarantees the ON arm really unsets it (pitfall #30c: getenv() !=
# nullptr counts as SET even for an empty string).
#
# min-of-N inside each run; 3 rounds; the reported number is the min over the
# rounds' mins.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
REPO=$PWD
FRAMES=/tmp/frames518_s1.bin
OUT=${OUT:-/tmp/vk0013_cpu_e2e}
WARMUP=${WARMUP:-2}
REPEATS=${REPEATS:-4}
ROUNDS=${ROUNDS:-3}
mkdir -p "$OUT"

run_one() {  # $1 = model, $2 = quant, $3 = arm, $4 = label
    local env_args=()
    case "$3" in
        A) ;;
        B) env_args=(MAPGGML_NO_CPU_CONVT_GEMM=1) ;;
    esac
    env -u MAPGGML_NO_CPU_CONVT_GEMM "${env_args[@]}" \
        "$REPO/build-cpu/bin/vggt-cli" --model "models/gguf/$1-$2.gguf" \
        --bin "$FRAMES" --H 518 --W 518 --S 1 \
        --out-prefix "$OUT/$1_$2_$4" \
        --timing --warmup "$WARMUP" --repeats "$REPEATS" \
        > "$OUT/$1_$2_$4.log" 2>&1
}

for spec in ${SPECS:-"moge3 f16" "moge2 f16"}; do
  set -- $spec
  M=$1; Q=$2
  for r in $(seq 1 "$ROUNDS"); do
    if [ $((r % 2)) -eq 1 ]; then order="A B"; else order="B A"; fi
    for a in $order; do
        run_one "$M" "$Q" "$a" "r${r}_${a}"
        echo "$M $Q round $r arm $a done"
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
print("# end-to-end CPU, patch 0013 ON (A) vs OFF (B), same binary, alternating")
print(f"# {'run':<26s} {'min ms':>10s}  iterations")
for name, mn, it in rows:
    print(f"  {name:<26s} {mn:>10.2f}  " + ", ".join("%.0f" % v for v in it))
by = collections.defaultdict(lambda: collections.defaultdict(list))
for name, mn, it in rows:
    model, quant, rnd, arm = name.split("_")
    by[(model, quant)][arm].append(mn)
print()
for key in sorted(by):
    print(f"# {key[0]} {key[1]}: min over {len(by[key]['A'])} rounds")
    for arm in sorted(by[key]):
        print(f"    arm {arm}: {min(by[key][arm]):9.2f} ms   per-round "
              + ", ".join("%.2f" % v for v in by[key][arm]))
    a = min(by[key]['A']); b = min(by[key]['B'])
    print(f"    OFF/ON = {b/a:.4f}x   ({b-a:+.2f} ms)")
    print()
PY
echo "raw: $OUT"
