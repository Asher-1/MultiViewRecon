#!/usr/bin/env bash
# run_gpu_ts_attrib_idle.sh — the §22.14 / §22.15 harness, IDLE-GATED.
#
# Same arms, same protocol, same GGUF (f16, 518x518, S=1), same interposer and
# the same patch-0016 device timestamps as run_gpu_ts_attrib.sh. The ONLY
# difference is that every arm is
#   (a) preceded by a co-tenant gate (cotenant.py idle-check: the summed SM% of
#       every GPU process that is NOT the benchmark must be <= IDLE_SM_MAX and
#       there must be no foreign compute context), and
#   (b) verified AFTERWARDS from the pmon file captured DURING the arm
#       (summarize --only-when-pid), so "the GPU was quiet while this arm ran"
#       is a measurement, not an assumption.
#
# §22.15 concluded the moge2 CUDA mode split is the desktop co-tenant. This
# script is the experiment that can confirm or falsify it: if the split survives
# a quiet GPU, the co-tenant explanation is wrong.
#
# An arm that never finds a quiet GPU is SKIPPED (never run polluted) and is
# recorded as such; the report then says "not closed" instead of quietly
# mixing a polluted number into the table.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/gpu_ts_attrib_2026-12-12
LIB=$HERE/libnodeprof.so
OUT=${OUT:-$HERE/raw_idle}
MODELS=${MODELS:-"moge2 moge3"}
ROUNDS=${ROUNDS:-3}
CALLS=${CALLS:-40}
DUMP_AT=${DUMP_AT:-20}
GATE_MHZ=${GATE_MHZ:-2500}
IDLE_SM_MAX=${IDLE_SM_MAX:-5}
MAX_RETRY=${MAX_RETRY:-3}
ARM_IDLE_WAIT_S=${ARM_IDLE_WAIT_S:-900}
HOST_BUSY_CORES_MAX=${HOST_BUSY_CORES_MAX:-12}
FRAMES=${FRAMES:-/tmp/frames518_s1.bin}

test -f "$LIB" || { echo "FATAL: build libnodeprof.so first (see README.md)"; exit 1; }
mkdir -p "$OUT"
[[ -f $FRAMES ]] || python3 -c "import numpy as np; np.random.default_rng(7).random((1,3,518,518),dtype=np.float32).tofile('$FRAMES')"

TSV=$OUT/arms.tsv
printf 'model\tround\tarm\tmode\tattempt\trc\tn_samples\tclk_med\tclk_med_busy\tn_busy\tutil_med\tcotenant_sm_med\tcotenant_sm_min\tcotenant_sm_max\tn_compute\tclock_ok\tcotenant_ok\tvalid\tskipped\thost_busy_cores\thost_ok\n' > "$TSV"
: > "$OUT/idle_wait.log"

log() { echo "[$(date '+%T')] $*"; }

jget() { python3 -c "
import json,sys
d=json.load(open(sys.argv[1])); v=d.get(sys.argv[2])
print('nan' if v is None else v)" "$1" "$2"; }

stats_of() {  # $1 = clock sample file; prints med min max busy_med n_busy util_med util_max mem_max
    python3 - "$1" <<'PYEOF'
import statistics
import sys

rows = [l.split() for l in open(sys.argv[1]) if l.strip()]
if not rows:
    print("0 0 0 0 0 0 0 0")
    raise SystemExit
c = [float(r[0]) for r in rows]
u = [float(r[1]) for r in rows]
m = [float(r[2]) for r in rows]
busy = [x for x, y in zip(c, u) if y >= 20.0]
print(f"{statistics.median(c):.0f} {min(c):.0f} {max(c):.0f} "
      f"{statistics.median(busy) if busy else statistics.median(c):.0f} "
      f"{len(busy)} {statistics.median(u):.0f} {max(u):.0f} {max(m):.0f}")
PYEOF
}

wait_for_idle() {  # $1 label -> 0 quiet / 1 budget exhausted
    local label=$1 t0=$SECONDS
    while true; do
        if python3 "$HERE/cotenant.py" idle-check --seconds 10 \
                --sm-max "$IDLE_SM_MAX" --max-compute 0 \
                --file "$OUT/idle_probe.pmon" --json "$OUT/idle_probe.json" \
                >> "$OUT/idle_wait.log" 2>&1; then
            log "  [idle] $label: GPU quiet after $((SECONDS - t0))s"
            return 0
        fi
        if [ $((SECONDS - t0)) -ge "$ARM_IDLE_WAIT_S" ]; then
            log "  [idle] $label: GPU NEVER quiet within ${ARM_IDLE_WAIT_S}s -> arm SKIPPED"
            return 1
        fi
        sleep 5
    done
}

run_arm() {  # $1 model, $2 round, $3 backend, $4 mode
    local m=$1 r=$2 arm=$3 mode=$4
    local cli="$REPO/build-$arm/bin/vggt-cli"
    local tag="${m}_${arm}_${mode}_r${r}"
    local rec="$OUT/${tag}.txt"
    local tsfile="$OUT/${tag}.ts"
    local samples="$OUT/${tag}.clk"
    local pmonf="$OUT/${tag}.pmon"
    local stride=1
    [ "$mode" = "tss" ] && stride=1000000

    if ! wait_for_idle "$m r$r $arm $mode"; then
        printf '%s\t%s\t%s\t%s\t0\t-1\t0\t0\t0\t0\t0\t-\t-\t-\t-\t0\t0\t0\t1\t-\t0\n' \
            "$m" "$r" "$arm" "$mode" >> "$TSV"
        return 1
    fi

    local attempt=0 valid=0 rc=0
    while [ $attempt -lt $MAX_RETRY ] && [ $valid -eq 0 ]; do
        attempt=$((attempt + 1))
        : > "$samples"
        rm -f "$rec" "$tsfile" "$pmonf"

        # pmon runs for the whole arm; the co-tenant is then measured only over
        # the intervals in which the benchmark pid was actually present.
        nvidia-smi pmon -s um -c 3600 -d 1 > "$pmonf" 2>&1 &
        local pmon_pid=$!
        python3 "$HERE/hostload.py" snap --out "$OUT/${tag}.host0"

        if [ "$mode" = "ctrl" ]; then
            timeout 1800 env LD_PRELOAD=$LIB \
                MAPGGML_NODE_PROF_OUT="$rec" \
                MAPGGML_NODE_PROF_PLAN="pass=$CALLS,prof=0" \
                MAPGGML_NODE_PROF_TAG="$tag" \
                "$cli" --model "models/gguf/$m-f16.gguf" \
                    --bin "$FRAMES" --H 518 --W 518 --S 1 \
                    --out-prefix "$OUT/${tag}_out" --timing \
                    --warmup 0 --repeats "$CALLS" \
                    > "$OUT/${tag}.log" 2>&1 &
        else
            timeout 1800 env LD_PRELOAD=$LIB \
                MAPGGML_NODE_PROF_OUT="$rec" \
                MAPGGML_NODE_PROF_PLAN="pass=$CALLS,prof=0" \
                MAPGGML_NODE_PROF_TAG="$tag" \
                MAPGGML_GPU_TS=1 \
                MAPGGML_GPU_TS_OUT="$tsfile" \
                MAPGGML_GPU_TS_DUMP_AT="$DUMP_AT" \
                MAPGGML_GPU_TS_STRIDE="$stride" \
                "$cli" --model "models/gguf/$m-f16.gguf" \
                    --bin "$FRAMES" --H 518 --W 518 --S 1 \
                    --out-prefix "$OUT/${tag}_out" --timing \
                    --warmup 0 --repeats "$CALLS" \
                    > "$OUT/${tag}.log" 2>&1 &
        fi
        local wrap=$!
        local pid=""
        for _ in $(seq 20); do
            pid=$(pgrep -P "$wrap" 2>/dev/null | head -1)
            [ -n "$pid" ] && break
            sleep 0.2
        done
        [ -z "$pid" ] && pid=$wrap

        while kill -0 "$wrap" 2>/dev/null; do
            nvidia-smi --query-gpu=clocks.sm,utilization.gpu,memory.used \
                --format=csv,noheader,nounits | tr ',' ' ' >> "$samples"
            sleep 0.25
        done
        wait "$wrap"; rc=$?
        kill "$pmon_pid" 2>/dev/null; wait "$pmon_pid" 2>/dev/null
        python3 "$HERE/hostload.py" snap --out "$OUT/${tag}.host1"
        local hostcores
        hostcores=$(python3 "$HERE/hostload.py" delta --a "$OUT/${tag}.host0" \
            --b "$OUT/${tag}.host1" 2>/dev/null || echo nan)
        [ -n "$hostcores" ] || hostcores=nan

        python3 "$HERE/cotenant.py" summarize --file "$pmonf" \
            --only-when-pid "$pid" --exclude-pid "$pid" \
            --json "$OUT/${tag}.cotenant.json" >> "$OUT/cotenant.log" 2>&1

        local n med mn mx medb nb umed umax mmem
        n=$(wc -l < "$samples")
        read -r med mn mx medb nb umed umax mmem <<< "$(stats_of "$samples")"

        local cmed cmin cmax ncomp
        cmed=$(jget "$OUT/${tag}.cotenant.json" cotenant_sm_med 2>/dev/null || echo nan)
        cmin=$(jget "$OUT/${tag}.cotenant.json" cotenant_sm_min 2>/dev/null || echo nan)
        cmax=$(jget "$OUT/${tag}.cotenant.json" cotenant_sm_max 2>/dev/null || echo nan)
        [ -n "$cmed" ] || cmed=nan
        [ -n "$cmin" ] || cmin=nan
        [ -n "$cmax" ] || cmax=nan
        ncomp=$(python3 -c "
import json,sys
try:
    d=json.load(open(sys.argv[1]))
    print(len([p for p in d.get('compute_apps',[]) if p != int(sys.argv[2])]))
except Exception:
    print(99)" \
            "$OUT/${tag}.cotenant.json" "$pid" 2>/dev/null || echo 99)
        [ -n "$ncomp" ] || ncomp=99

        local have_ts=1
        [ "$mode" != "ctrl" ] && { [ -s "$tsfile" ] || have_ts=0; }

        local clock_ok=0 cotenant_ok=0 host_ok=0
        [ "$rc" -eq 0 ] && [ "${medb%.*}" -ge "$GATE_MHZ" ] && [ $have_ts -eq 1 ] && clock_ok=1
        python3 -c "
import sys
sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) and int(sys.argv[3]) == 0 else 1)" \
            "$cmed" "$IDLE_SM_MAX" "$ncomp" 2>/dev/null && cotenant_ok=1
        python3 -c "
import sys
sys.exit(0 if float(sys.argv[1]) <= float(sys.argv[2]) else 1)" \
            "$hostcores" "$HOST_BUSY_CORES_MAX" 2>/dev/null && host_ok=1
        [ $clock_ok -eq 1 ] && [ $cotenant_ok -eq 1 ] && [ $host_ok -eq 1 ] && valid=1

        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t0\t%s\t%s\n' \
            "$m" "$r" "$arm" "$mode" "$attempt" "$rc" "$n" "$med" "$medb" "$nb" "$umed" \
            "$cmed" "$cmin" "$cmax" "$ncomp" "$clock_ok" "$cotenant_ok" "$valid" \
            "$hostcores" "$host_ok" >> "$TSV"

        log "  $m r$r $arm $mode attempt$attempt rc=$rc busy-clk=${medb} co-tenant med=${cmed} (min ${cmin}/max ${cmax}) compute=${ncomp} host=${hostcores} cores clock_ok=$clock_ok cotenant_ok=$cotenant_ok host_ok=$host_ok valid=$valid"
        if [ $valid -eq 0 ] && [ $attempt -lt $MAX_RETRY ]; then
            [ -f "$rec" ]    && mv "$rec"    "$OUT/${tag}.attempt${attempt}.invalid"
            [ -f "$tsfile" ] && mv "$tsfile" "$OUT/${tag}.attempt${attempt}.invalid.ts"
            wait_for_idle "$m r$r $arm $mode retry" || return 1
        fi
    done
    if [ $valid -eq 0 ]; then
        log "  !! $m r$r $arm $mode never produced a valid (clock + co-tenant gated) attempt"
        [ -f "$rec" ]    && mv "$rec"    "$OUT/${tag}.invalid"
        [ -f "$tsfile" ] && mv "$tsfile" "$OUT/${tag}.invalid.ts"
        return 1
    fi
    return 0
}

log "session start  models='$MODELS' rounds=$ROUNDS calls=$CALLS instrumented_from=$DUMP_AT"
log "gates: in-run BUSY median clk >= ${GATE_MHZ} MHz AND co-tenant SM% <= ${IDLE_SM_MAX} AND 0 foreign compute contexts AND host busy cores <= ${HOST_BUSY_CORES_MAX}"
for M in $MODELS; do
    for r in $(seq 1 "$ROUNDS"); do
        case $((r % 3)) in
            1) order="cuda:ctrl cuda:ts cuda:tss vulkan:ctrl vulkan:ts vulkan:tss" ;;
            2) order="vulkan:tss vulkan:ts vulkan:ctrl cuda:tss cuda:ts cuda:ctrl" ;;
            0) order="cuda:ts vulkan:ctrl vulkan:tss cuda:ctrl cuda:tss vulkan:ts" ;;
        esac
        for a in $order; do
            run_arm "$M" "$r" "${a%%:*}" "${a##*:}"
        done
    done
done
log "session end"
echo "raw: $OUT"
