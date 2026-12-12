#!/usr/bin/env bash
# CPU thread-count sweep for the moge2/moge3 CPU arm (2026-12-11).
#
# WHY: the official torch CPU arm (scripts/bench_torch_moge{2,3}.py --device cpu)
# never calls torch.set_num_threads, so it runs at torch's DEFAULT = 24 on this
# i9-14900K (24 physical cores: 8 P + 16 E, 32 logical). ggml-cpu runs
# hardware_concurrency = 32 unless --threads says otherwise, i.e. the two sides
# of the "0.663x" ratio have been running at DIFFERENT thread counts. This
# sweep measures the cpp arm at 8 / 16 / 24 / 32 so the ratio can be stated on a
# like-for-like basis, and so the oversubscription question is answered with a
# measurement instead of an assumption.
#
# Same binary, alternating order between rounds (round 1 ascending, round 2
# descending) so a thermal/co-tenant drift hits every thread count equally.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
REPO=$PWD
FRAMES=/tmp/frames518_s1.bin
OUT=${OUT:-/tmp/vk0011_cpu_threads}
WARMUP=${WARMUP:-2}
REPEATS=${REPEATS:-4}
ROUNDS=${ROUNDS:-2}
THREADS=${THREADS:-"8 16 24 32"}
MODEL=${MODEL:-moge3}
mkdir -p "$OUT"

run_one() {  # $1 = threads, $2 = label
    "$REPO/build-cpu/bin/vggt-cli" --model "models/gguf/$MODEL-f16.gguf" \
        --bin "$FRAMES" --H 518 --W 518 --S 1 \
        --out-prefix "$OUT/${MODEL}_$2" --threads "$1" \
        --timing --warmup "$WARMUP" --repeats "$REPEATS" \
        > "$OUT/${MODEL}_$2.log" 2>&1
}

for r in $(seq 1 "$ROUNDS"); do
    if [ $((r % 2)) -eq 1 ]; then order="$THREADS"; else order="$(echo $THREADS | tr ' ' '\n' | tac | tr '\n' ' ')"; fi
    for t in $order; do
        run_one "$t" "r${r}_t${t}"
        echo "round $r threads $t done"
    done
done

python3 - "$OUT" "$MODEL" <<'PY'
import collections, glob, json, os, sys
out, model = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(os.path.join(out, f"{model}_r*_t*.log"))):
    name = os.path.basename(f)[:-4]
    txt = open(f).read()
    js = [l for l in txt.splitlines() if l.startswith("{")]
    if not js:
        continue
    d = json.loads(js[-1])["timing_ms"]
    rows.append((name, min(d["iterations_ms"]), d["iterations_ms"], d["load_model"], d["build_graphs"]))
print(f"# {model}: CPU thread sweep, warmup/repeats per run, min-of-N inside a run")
print(f"# {'run':<18s} {'min ms':>10s}  iterations")
for name, mn, it, ld, bd in rows:
    print(f"  {name:<18s} {mn:>10.2f}  " + ", ".join("%.0f" % v for v in it))
by = collections.defaultdict(list)
for name, mn, it, ld, bd in rows:
    t = name.split("_t")[-1]
    by[int(t)].append(mn)
print()
print(f"# {'threads':>8s} {'min over rounds':>16s}  per-round")
for t in sorted(by):
    print(f"  {t:>8d} {min(by[t]):>16.2f}  " + ", ".join("%.2f" % v for v in by[t]))
best = min(by, key=lambda k: min(by[k]))
print()
print(f"# best thread count: {best} ({min(by[best]):.2f} ms) vs 32 ({min(by[32]):.2f} ms)"
      f"  -> {min(by[32])/min(by[best]):.3f}x")
PY
echo "raw: $OUT"
