#!/usr/bin/env bash
# run_moge2_mode_probe.sh — diagnose the moge2 CUDA process-level mode split.
#
# Observation that motivated this probe (same session, same binary, same GGUF):
#   moge2 CUDA whole-graph min-of-17 lands in THREE distinct levels across
#   processes — ~30.6 ms / ~33.3 ms / ~36.4 ms — while moge3 CUDA does not
#   (39.05 / 39.37 / 39.37). The device timeline shows the SAME split, and the
#   extra time is NOT spread evenly: it lands on mul_mat / PAD / FLASH_ATTN_EXT
#   only (linears +18.2 us/node, PAD +30.9 us/node, FA +38.5 us/node), while
#   im2col / cont / NORM / MUL / ADD are unchanged to within 0.2 us/node.
#
# So this is a device-side mode, not host launch gaps. This probe samples the
# FULL clock/power/throttle state in-run (not just clocks.sm) to find what
# state variable tracks it.
#
# Same harness contract as run_gpu_ts_attrib.sh: LD_PRELOAD interposer in
# "pass" mode, 40 calls, first 2 dropped, min-of-N; §21.7 gate on the BUSY
# median. Nothing is compared across sessions.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/gpu_ts_attrib_2026-12-12
LIB=$HERE/libnodeprof.so
OUT=$HERE/raw_mode
MODEL=${MODEL:-moge2}
ARM=${ARM:-cuda}
RUNS=${RUNS:-6}
CALLS=${CALLS:-40}
FRAMES=${FRAMES:-/tmp/frames518_s1.bin}

mkdir -p "$OUT"
[[ -f $FRAMES ]] || python3 -c "import numpy as np; np.random.default_rng(7).random((1,3,518,518),dtype=np.float32).tofile('$FRAMES')"
printf 'run\tattempt\tn_samples\tclk_sm_med\tclk_sm_min\tclk_mem_med\tclk_mem_min\tpwr_med\tpwr_max\ttemp_max\tutil_med\tthrottle_any\trc\tprod_min_ms\tprod_p50_ms\n' > "$OUT/mode.tsv"

for i in $(seq 1 "$RUNS"); do
    tag="${MODEL}_${ARM}_probe_r${i}"
    rec="$OUT/${tag}.txt"
    samples="$OUT/${tag}.clk"
    : > "$samples"
    env LD_PRELOAD=$LIB \
        MAPGGML_NODE_PROF_OUT="$rec" \
        MAPGGML_NODE_PROF_PLAN="pass=$CALLS,prof=0" \
        MAPGGML_NODE_PROF_TAG="$tag" \
        timeout 1800 "$REPO/build-$ARM/bin/vggt-cli" --model "models/gguf/$MODEL-f16.gguf" \
            --bin "$FRAMES" --H 518 --W 518 --S 1 \
            --out-prefix "$OUT/${tag}_out" --timing \
            --warmup 0 --repeats "$CALLS" > "$OUT/${tag}.log" 2>&1 &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active \
            --format=csv,noheader,nounits | tr ',' '\t' >> "$samples"
        sleep 0.2
    done
    wait "$pid"; rc=$?
    python3 - "$i" "$rc" "$samples" "$rec" >> "$OUT/mode.tsv" <<'PYEOF'
import re, statistics, sys
run, rc, samples, rec = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
rows = [l.rstrip("\n").split("\t") for l in open(samples) if l.strip()]
def col(i):
    out = []
    for r in rows:
        try: out.append(float(r[i]))
        except Exception: pass
    return out
sm, mem, pwr, temp, util = col(0), col(1), col(2), col(3), col(4)
busy = [s for s, u in zip(sm, util) if u >= 20.0]
throttle = ",".join(sorted({r[5] for r in rows if len(r) > 5 and r[5] not in ("0x0000000000000000", "None", "")})) or "none"
vals = []
for line in open(rec):
    m = re.search(r"CALL\b.*?([0-9]+\.[0-9]+)", line)
    if m: vals.append(float(m.group(1)) / 1000.0)
prod = vals[2:19] if len(vals) >= 19 else vals
print("\t".join([
    run, "1", str(len(rows)),
    f"{statistics.median(sm):.0f}" if sm else "0",
    f"{min(sm):.0f}" if sm else "0",
    f"{statistics.median(mem):.0f}" if mem else "0",
    f"{min(mem):.0f}" if mem else "0",
    f"{statistics.median(pwr):.0f}" if pwr else "0",
    f"{max(pwr):.0f}" if pwr else "0",
    f"{max(temp):.0f}" if temp else "0",
    f"{statistics.median(util):.0f}" if util else "0",
    throttle, rc,
    f"{min(prod):.3f}" if prod else "nan",
    f"{statistics.median(prod):.3f}" if prod else "nan",
]))
PYEOF
    echo "  probe run $i done (rc=$rc)"
done
echo "raw: $OUT"
column -t -s $'\t' "$OUT/mode.tsv"
