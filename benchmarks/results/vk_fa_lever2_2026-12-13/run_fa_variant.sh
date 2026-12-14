#!/usr/bin/env bash
# run_fa_variant.sh — lever 2 (FLASH_ATTN_EXT dst={64,16,1370}, ~26 % of the
# moge2 Vulkan/CUDA gap) measured IN SITU, one arm per patch-0020 knob.
#
# Arms differ by ONE knob only:
#   f16kv_off      patch 0020 DEFAULT (opt-in env unset): no pre-pass, K/V stay
#                  F32, the shader takes the USE_DECODE_K/V branch — this is the
#                  shipped/upstream path and the real control arm
#   f16kv_on       MAPGGML_VK_FA_F16_KV=1: F32 K/V -> F16 scratch pre-pass, the
#                  FA shader runs with k_eff=f16 (no decode branch)
#   f16kv_on_split same as f16kv_on plus MAPGGML_VK_FA_TS_SPLIT=1, which splits
#                  the node interval into [dispatch] + [gap] (patch 0019)
#   cu_ref         CUDA reference, same session / same GGUF / same frames
#
# WHY a separate runner instead of run_gpu_ts_attrib_idle.sh: that harness
# fixes the arm set to {cuda,vulkan} x {ctrl,ts,tss} per model, which cannot
# express "the SAME backend with a different ggml patch-0017 probe knob".
# Everything that defines the protocol is copied verbatim from it, so the
# numbers stay comparable with RESULTS.md §22.17 / §23.1:
#   * same GGUF (f16), same frames (518x518, S=1), same CLI flags;
#   * same LD_PRELOAD node profiler in pass mode -> production min-of-N;
#   * same patch-0016 device timestamps, DUMP_AT=20 -> calls 0..19 are
#     uninstrumented production calls, calls 20.. are instrumented;
#   * same three gates: §21.7 in-run busy-clock median >= GATE_MHZ, co-tenant
#     SM% <= IDLE_SM_MAX with 0 foreign compute contexts (measured DURING the
#     arm from the pmon file, restricted to the intervals in which the
#     benchmark pid existed), host busy cores <= HOST_BUSY_CORES_MAX.
#
# An arm that never gets a quiet GPU is SKIPPED, never run polluted.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/vk_fa_lever2_2026-12-13
TOOLS=$REPO/benchmarks/results/gpu_ts_attrib_2026-12-12
LIB=$TOOLS/libnodeprof.so
OUT=${OUT:-$HERE/raw}
MODEL=${MODEL:-moge2}
ROUNDS=${ROUNDS:-3}
CALLS=${CALLS:-40}
DUMP_AT=${DUMP_AT:-20}
GATE_MHZ=${GATE_MHZ:-2500}
IDLE_SM_MAX=${IDLE_SM_MAX:-5}
MAX_RETRY=${MAX_RETRY:-3}
ARM_IDLE_WAIT_S=${ARM_IDLE_WAIT_S:-900}
HOST_BUSY_CORES_MAX=${HOST_BUSY_CORES_MAX:-12}
FRAMES=${FRAMES:-/tmp/frames518_s1.bin}

# name|backend|extra env (space separated KEY=VALUE). The CUDA arm is the
# reference; every Vulkan arm differs from `base` by ONE knob only, so a
# difference is attributable to that knob and nothing else.
ARMS=${ARMS:-"f16kv_off|vulkan|
f16kv_on|vulkan|MAPGGML_VK_FA_F16_KV=1
f16kv_on_split|vulkan|MAPGGML_VK_FA_F16_KV=1 MAPGGML_VK_FA_TS_SPLIT=1
cu_ref|cuda|"}

test -f "$LIB" || { echo "FATAL: $LIB missing"; exit 1; }
mkdir -p "$OUT"
[[ -f $FRAMES ]] || python3 -c "import numpy as np; np.random.default_rng(7).random((1,3,518,518),dtype=np.float32).tofile('$FRAMES')"

TSV=$OUT/arms.tsv
printf 'model\tround\tarm\tbackend\tenv\tattempt\trc\tn_samples\tclk_med_busy\tn_busy\tutil_med\tcotenant_sm_med\tcotenant_sm_min\tcotenant_sm_max\tn_compute\tclock_ok\tcotenant_ok\thost_busy_cores\thost_ok\tvalid\tskipped\n' > "$TSV"
: > "$OUT/idle_wait.log"

log() { echo "[$(date '+%T')] $*"; }

jget() { python3 -c "
import json,sys
d=json.load(open(sys.argv[1])); v=d.get(sys.argv[2])
print('nan' if v is None else v)" "$1" "$2"; }

stats_of() {  # $1 = clock sample file; prints med busy_med n_busy util_med
    python3 - "$1" <<'PYEOF'
import statistics
import sys

rows = [l.split() for l in open(sys.argv[1]) if l.strip()]
if not rows:
    print("0 0 0 0")
    raise SystemExit
c = [float(r[0]) for r in rows]
u = [float(r[1]) for r in rows]
busy = [x for x, y in zip(c, u) if y >= 20.0]
print(f"{statistics.median(c):.0f} "
      f"{statistics.median(busy) if busy else statistics.median(c):.0f} "
      f"{len(busy)} {statistics.median(u):.0f}")
PYEOF
}

wait_for_idle() {  # $1 label -> 0 quiet / 1 budget exhausted
    local label=$1 t0=$SECONDS
    while true; do
        if python3 "$TOOLS/cotenant.py" idle-check --seconds 10 \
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

run_arm() {  # $1 model, $2 round, $3 arm name, $4 backend, $5 env
    local m=$1 r=$2 arm=$3 be=$4 xenv=$5
    local cli="$REPO/build-$be/bin/vggt-cli"
    local tag="${m}_${arm}_r${r}"
    local rec="$OUT/${tag}.txt"
    local tsfile="$OUT/${tag}.ts"
    local samples="$OUT/${tag}.clk"
    local pmonf="$OUT/${tag}.pmon"
    local envs=()
    # shellcheck disable=SC2206
    [ -n "$xenv" ] && envs=( $xenv )

    if ! wait_for_idle "$m r$r $arm"; then
        printf '%s\t%s\t%s\t%s\t%s\t0\t-1\t0\t0\t0\t0\t-\t-\t-\t-\t0\t0\t-\t0\t0\t1\n' \
            "$m" "$r" "$arm" "$be" "$xenv" >> "$TSV"
        return 1
    fi

    local attempt=0 valid=0 rc=0
    while [ $attempt -lt $MAX_RETRY ] && [ $valid -eq 0 ]; do
        attempt=$((attempt + 1))
        : > "$samples"
        rm -f "$rec" "$tsfile" "$pmonf"

        nvidia-smi pmon -s um -c 3600 -d 1 > "$pmonf" 2>&1 &
        local pmon_pid=$!
        python3 "$TOOLS/hostload.py" snap --out "$OUT/${tag}.host0"

        timeout 1800 env LD_PRELOAD=$LIB \
            MAPGGML_NODE_PROF_OUT="$rec" \
            MAPGGML_NODE_PROF_PLAN="pass=$CALLS,prof=0" \
            MAPGGML_NODE_PROF_TAG="$tag" \
            MAPGGML_GPU_TS=1 \
            MAPGGML_GPU_TS_OUT="$tsfile" \
            MAPGGML_GPU_TS_DUMP_AT="$DUMP_AT" \
            MAPGGML_GPU_TS_STRIDE=1 \
            MAPGGML_VK_FA_DEBUG=1 \
            "${envs[@]}" \
            "$cli" --model "models/gguf/$m-f16.gguf" \
                --bin "$FRAMES" --H 518 --W 518 --S 1 \
                --out-prefix "$OUT/${tag}_out" --timing \
                --warmup 0 --repeats "$CALLS" \
                > "$OUT/${tag}.log" 2>&1 &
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
        python3 "$TOOLS/hostload.py" snap --out "$OUT/${tag}.host1"
        local hostcores
        hostcores=$(python3 "$TOOLS/hostload.py" delta --a "$OUT/${tag}.host0" \
            --b "$OUT/${tag}.host1" 2>/dev/null || echo nan)
        [ -n "$hostcores" ] || hostcores=nan

        python3 "$TOOLS/cotenant.py" summarize --file "$pmonf" \
            --only-when-pid "$pid" --exclude-pid "$pid" \
            --json "$OUT/${tag}.cotenant.json" >> "$OUT/cotenant.log" 2>&1

        local n med medb nb umed
        n=$(wc -l < "$samples")
        read -r med medb nb umed <<< "$(stats_of "$samples")"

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
        [ -s "$tsfile" ] || have_ts=0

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

        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t0\n' \
            "$m" "$r" "$arm" "$be" "$xenv" "$attempt" "$rc" "$n" "$medb" "$nb" "$umed" \
            "$cmed" "$cmin" "$cmax" "$ncomp" "$clock_ok" "$cotenant_ok" \
            "$hostcores" "$host_ok" "$valid" >> "$TSV"

        log "  $m r$r $arm ($be) attempt$attempt rc=$rc busy-clk=${medb} co-tenant med=${cmed} (${cmin}/${cmax}) compute=${ncomp} host=${hostcores} cores ok=$clock_ok/$cotenant_ok/$host_ok valid=$valid"
        if [ $valid -eq 0 ] && [ $attempt -lt $MAX_RETRY ]; then
            [ -f "$rec" ]    && mv "$rec"    "$OUT/${tag}.attempt${attempt}.invalid"
            [ -f "$tsfile" ] && mv "$tsfile" "$OUT/${tag}.attempt${attempt}.invalid.ts"
            wait_for_idle "$m r$r $arm retry" || return 1
        fi
    done
    if [ $valid -eq 0 ]; then
        log "  !! $m r$r $arm never produced a valid attempt"
        [ -f "$rec" ]    && mv "$rec"    "$OUT/${tag}.invalid"
        [ -f "$tsfile" ] && mv "$tsfile" "$OUT/${tag}.invalid.ts"
        return 1
    fi
    return 0
}

log "session start  model=$MODEL rounds=$ROUNDS calls=$CALLS instrumented_from=$DUMP_AT"
log "gates: busy clk median >= ${GATE_MHZ} MHz AND co-tenant SM% <= ${IDLE_SM_MAX} AND 0 foreign compute AND host busy cores <= ${HOST_BUSY_CORES_MAX}"
for r in $(seq 1 "$ROUNDS"); do
    # rotate the arm order so a slow drift cannot be attributed to one arm
    mapfile -t ARMLIST < <(printf '%s\n' "$ARMS" | grep -v '^$')
    n=${#ARMLIST[@]}
    for i in $(seq 0 $((n - 1))); do
        idx=$(( (i + r) % n ))
        line=${ARMLIST[$idx]}
        IFS='|' read -r aname abe aenv <<< "$line"
        run_arm "$MODEL" "$r" "$aname" "$abe" "$aenv"
    done
done
log "session end"
echo "raw: $OUT"
