#!/usr/bin/env bash
# run_screen.sh — CONTAMINATED interleaved screen for patch 0025 (GEMV
# rows-per-workgroup). Direction + magnitude only; NOT an acceptance number.
#
# Measurement block is copied verbatim from
# benchmarks/results/vk_mm_lever1_2026-12-13/run_mm_variant.sh so the numbers
# stay comparable with RESULTS.md §22/§23/§25/§26/§27:
#   * same GGUF (moge2 f16), same frames (518x518, S=1), same CLI flags;
#   * same LD_PRELOAD node profiler in pass mode;
#   * same patch-0016 device timestamps, DUMP_AT=20 -> calls 0..19 are
#     uninstrumented production calls, calls 20.. are instrumented;
#   * pmon / co-tenant / host-load / SM-clock samples are still collected and
#     written to arms.tsv, but the three quiet gates are RECORDED, NOT
#     ENFORCED -- an external job owns the GPU, and this screen must not
#     destroy its own data by retrying forever. Every row therefore carries
#     valid=0/1 so a later reader can tell contaminated rows from quiet ones.
#
# The arm order rotates by round so that no arm is systematically first (the
# first arm of a round is systematically the most contended).
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/vk_mmv_rows_2026-12-14
TOOLS=$REPO/benchmarks/results/gpu_ts_attrib_2026-12-12
LIB=$TOOLS/libnodeprof.so
OUT=${OUT:-$HERE/raw_screen}
MODEL=${MODEL:-moge2}
RES=${RES:-518}
VIEWS=${VIEWS:-1}
GGUF=${GGUF:-models/gguf/$MODEL-f16.gguf}
EXTRA=${EXTRA:-}
ROUNDS=${ROUNDS:-5}
CALLS=${CALLS:-40}
DUMP_AT=${DUMP_AT:-20}
GATE_MHZ=${GATE_MHZ:-2500}
IDLE_SM_MAX=${IDLE_SM_MAX:-5}
HOST_BUSY_CORES_MAX=${HOST_BUSY_CORES_MAX:-12}
FRAMES=${FRAMES:-/tmp/frames518_s1.bin}

# name|backend|extra env. `base` is the TRUE control arm: MAPGGML_VK_MMV_ROWS
# unset reproduces the upstream NUM_ROWS spec constant AND the upstream grid.
ARMS=${ARMS:-"base|vulkan|MAPGGML_VK_MMV_DEBUG=1
rows1|vulkan|MAPGGML_VK_MMV_ROWS=1 MAPGGML_VK_MMV_DEBUG=1
rows4|vulkan|MAPGGML_VK_MMV_ROWS=4 MAPGGML_VK_MMV_DEBUG=1
rows8|vulkan|MAPGGML_VK_MMV_ROWS=8 MAPGGML_VK_MMV_DEBUG=1
rows16|vulkan|MAPGGML_VK_MMV_ROWS=16 MAPGGML_VK_MMV_DEBUG=1
cu_ref|cuda|MAPGGML_VK_MMV_DEBUG=1"}

test -f "$LIB" || { echo "FATAL: $LIB missing"; exit 1; }
mkdir -p "$OUT"
TSV=$OUT/arms.tsv
printf 'model\tround\tarm\tbackend\tenv\trc\tn_samples\tclk_med_busy\tn_busy\tutil_med\tcotenant_sm_med\tcotenant_sm_min\tcotenant_sm_max\tn_compute\tclock_ok\tcotenant_ok\thost_busy_cores\thost_ok\tvalid\tprod_min_ms\n' > "$TSV"

log() { echo "[$(date '+%T')] $*"; }

jget() { python3 -c "
import json,sys
d=json.load(open(sys.argv[1])); v=d.get(sys.argv[2])
print('nan' if v is None else v)" "$1" "$2"; }

stats_of() {
    python3 - "$1" <<'PYEOF'
import statistics, sys
rows = [l.split() for l in open(sys.argv[1]) if l.strip()]
if not rows:
    print("0 0 0 0"); raise SystemExit
c = [float(r[0]) for r in rows]
u = [float(r[1]) for r in rows]
busy = [x for x, y in zip(c, u) if y >= 20.0]
print(f"{statistics.median(c):.0f} "
      f"{statistics.median(busy) if busy else statistics.median(c):.0f} "
      f"{len(busy)} {statistics.median(u):.0f}")
PYEOF
}

prod_min() {  # $1 log file -> min over the UNINSTRUMENTED calls [ms]
    python3 - "$1" "$DUMP_AT" <<'PYEOF'
import json, sys
txt = open(sys.argv[1], errors="replace").read().splitlines()
dump_at = int(sys.argv[2])
for ln in txt:
    if ln.startswith("{") and '"timing_ms"' in ln:
        try:
            d = json.loads(ln)
        except json.JSONDecodeError:
            break
        it = d["timing_ms"].get("iterations_ms") or []
        prod = it[:dump_at]
        print(f"{min(prod):.3f}" if prod else "nan")
        break
else:
    print("nan")
PYEOF
}

run_arm() {  # $1 round, $2 arm, $3 backend, $4 env
    local r=$1 arm=$2 be=$3 xenv=$4
    local cli="$REPO/build-$be/bin/vggt-cli"
    local tag="${MODEL}_${arm}_r${r}"
    local rec="$OUT/${tag}.txt"
    local tsfile="$OUT/${tag}.ts"
    local samples="$OUT/${tag}.clk"
    local pmonf="$OUT/${tag}.pmon"
    local envs=()
    # shellcheck disable=SC2206
    [ -n "$xenv" ] && envs=( $xenv )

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
        MAPGGML_VK_MM_DEBUG=1 \
        "${envs[@]}" \
        "$cli" --model "$GGUF" \
            --bin "$FRAMES" --H "$RES" --W "$RES" --S "$VIEWS" $EXTRA \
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
    wait "$wrap"; local rc=$?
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

    local clock_ok=0 cotenant_ok=0 host_ok=0 valid=0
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

    local pmin
    pmin=$(prod_min "$OUT/${tag}.log")

    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$MODEL" "$r" "$arm" "$be" "$xenv" "$rc" "$n" "$medb" "$nb" "$umed" \
        "$cmed" "$cmin" "$cmax" "$ncomp" "$clock_ok" "$cotenant_ok" \
        "$hostcores" "$host_ok" "$valid" "$pmin" >> "$TSV"

    log "  r$r $arm ($be) rc=$rc busy-clk=${medb} co-tenant med=${cmed} (${cmin}/${cmax}) compute=${ncomp} host=${hostcores} ok=$clock_ok/$cotenant_ok/$host_ok valid=$valid prod_min=${pmin}ms"
}

log "CONTAMINATED screen start  model=$MODEL rounds=$ROUNDS calls=$CALLS instrumented_from=$DUMP_AT"
log "gates are RECORDED ONLY (not enforced); every row with valid=0 is contaminated"
mapfile -t ARMLIST < <(printf '%s\n' "$ARMS" | grep -v '^$')
n=${#ARMLIST[@]}
for r in $(seq 1 "$ROUNDS"); do
    for i in $(seq 0 $((n - 1))); do
        idx=$(( (i + r) % n ))
        line=${ARMLIST[$idx]}
        IFS='|' read -r aname abe aenv <<< "$line"
        run_arm "$r" "$aname" "$abe" "$aenv"
    done
done
log "CONTAMINATED screen end"
echo "raw: $OUT"
