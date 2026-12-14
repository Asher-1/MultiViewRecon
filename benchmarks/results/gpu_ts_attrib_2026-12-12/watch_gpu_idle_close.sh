#!/usr/bin/env bash
# watch_gpu_idle_close.sh — poll for a QUIET GPU, then run every acceptance
# action that is still open.
#
# What is open (RESULTS.md §22.15 / §22.16):
#   T1  a single comparable moge2 Vulkan/CUDA production ratio. §22.15 traced the
#       three modes (30.6 / 33.3 / 36.4 ms) to the DESKTOP CO-TENANT; closing it
#       needs the attribution re-measured on a quiet GPU. -> idle-gated.
#   C1  patch 0016 stack verification (no GPU needed).
#   C2  whether the pi4 torch reference is reproducible at all. The ref
#       regenerated after the /tmp wipe differs from the pre-wipe manifest in
#       93/121 tensors, and the pi4-EXACT environment (torch 2.12.1+cu126 +
#       triton 3.7.1 + flex_gemm) differs in 108/121 — so the "wrong torch
#       version" explanation is not sufficient. Two regenerations in the SAME
#       environment decide determinism vs environment. -> no idle needed.
#   C3  fleet gate 69/69, pi4 --f16-act 4/4, contract tier 3+3. -> no idle needed.
#
# Order matters: the timing phase needs a quiet GPU, and every other phase
# BURNS the GPU, so the idle wait happens first and nothing else runs until the
# timing phase is over (or the grace period expires).
#
# Idle mode is re-read from control/idle_mode on every poll:
#   none  (default)  only wait for a naturally quiet GPU
#   dpms             additionally switch the monitor off (xset dpms force off)
#                    while waiting/measuring, and restore it on exit
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/gpu_ts_attrib_2026-12-12
LOGD=$HERE/logs
CONTROL=$HERE/control
OUT=${OUT:-$HERE/raw_idle}
TAG=${TAG:-idle}
mkdir -p "$LOGD" "$CONTROL" "$OUT"

IDLE_MODE_FILE=$CONTROL/idle_mode
[ -f "$IDLE_MODE_FILE" ] || echo none > "$IDLE_MODE_FILE"

GRACE_S=${GRACE_S:-1800}          # how long to wait for a quiet GPU
POLL_S=${POLL_S:-10}
IDLE_SM_MAX=${IDLE_SM_MAX:-5}
SKIP_TIMING=${SKIP_TIMING:-0}
SKIP_CHAIN=${SKIP_CHAIN:-0}

STATUS=$HERE/closure_status_${TAG}.json
REPORT=$HERE/closure_report_${TAG}.md
log() { echo "[$(date '+%F %T')] $*"; }

dpms_off=0
restore_dpms() {
    if [ $dpms_off -eq 1 ]; then
        log "restoring the display (xset dpms force on)"
        xset dpms force on 2>/dev/null || true
        dpms_off=0
    fi
}
trap restore_dpms EXIT INT TERM

# ---------------------------------------------------------------- P0 preflight
log "P0 preflight"
for b in cpu cuda vulkan dump; do
    [ -x "build-$b/bin/vggt-cli" ] || log "  !! build-$b/bin/vggt-cli missing"
done
[ -f "$HERE/libnodeprof.so" ] || log "  !! libnodeprof.so missing"
for f in /tmp/frames518_s1.bin /tmp/frames518.bin /tmp/frames512.bin; do
    [ -f "$f" ] || log "  !! $f missing (the harness/derive_s1 will recreate 518_s1)"
done
for r in /tmp/mapggml/ref/moge2 /tmp/mapggml/ref/moge3 /tmp/mapggml/ref/dust3r /tmp/mapggml/ref/pi4_kart_trk; do
    [ -e "$r" ] || log "  !! gate ref $r MISSING (a fleet gate would FAIL on FileNotFoundError)"
done

log "P0 verify_ggml_patch_stack.sh"
bash scripts/verify_ggml_patch_stack.sh > "$LOGD/close_verify_patch_stack.log" 2>&1
verify_rc=$?
log "  verify rc=$verify_rc  $(tail -1 "$LOGD/close_verify_patch_stack.log")"

# ------------------------------------------------------------- P1 wait for idle
idle_found=0
waited=0
if [ "$SKIP_TIMING" = "1" ]; then
    log "P1 SKIP_TIMING=1 -> timing phase skipped by request"
else
    log "P1 waiting for a quiet GPU (co-tenant SM% <= $IDLE_SM_MAX, 0 foreign compute contexts), grace ${GRACE_S}s"
    log "   idle mode file: $IDLE_MODE_FILE (currently '$(cat "$IDLE_MODE_FILE")')"
    while [ $waited -lt "$GRACE_S" ]; do
        mode=$(cat "$IDLE_MODE_FILE" 2>/dev/null || echo none)
        if [ "$mode" = "dpms" ] && [ $dpms_off -eq 0 ]; then
            log "   idle mode -> dpms: switching the monitor off"
            xset dpms force off 2>/dev/null && dpms_off=1 || log "   !! xset failed"
        elif [ "$mode" != "dpms" ] && [ $dpms_off -eq 1 ]; then
            restore_dpms
        fi
        if python3 "$HERE/cotenant.py" idle-check --seconds "$POLL_S" \
                --sm-max "$IDLE_SM_MAX" --max-compute 0 \
                --file "$OUT/idle_poll.pmon" --json "$OUT/idle_poll.json" \
                >> "$LOGD/close_idle_poll.log" 2>&1; then
            idle_found=1
            log "   GPU QUIET after ${waited}s"
            break
        fi
        waited=$((waited + POLL_S + 2))
        if [ $((waited % 120)) -lt $((POLL_S + 2)) ]; then
            log "   still busy after ${waited}s: $(tail -1 "$LOGD/close_idle_poll.log")"
        fi
        sleep 2
    done
    [ $idle_found -eq 0 ] && log "   GPU NEVER quiet within ${GRACE_S}s"
fi

# --------------------------------------------------------------- P2 timing phase
timing_ran=0
if [ $idle_found -eq 1 ]; then
    log "P2 idle-gated attribution (run_gpu_ts_attrib_idle.sh)"
    OUT="$OUT" IDLE_SM_MAX="$IDLE_SM_MAX" \
        bash "$HERE/run_gpu_ts_attrib_idle.sh" > "$LOGD/close_timing_idle.log" 2>&1
    timing_rc=$?
    timing_ran=1
    log "  timing rc=$timing_rc"
    tail -5 "$LOGD/close_timing_idle.log"
else
    log "P2 timing phase NOT run (no quiet GPU)"
fi
restore_dpms

# --------------------------------------------------------------------- P3 parse
if [ $timing_ran -eq 1 ] && [ -s "$OUT/arms.tsv" ]; then
    log "P3 parsing the idle-gated raw data"
    python3 "$HERE/arms_to_clocks.py" "$OUT" >> "$LOGD/close_parse_${TAG}.log" 2>&1
    python3 "$HERE/parse_gpu_ts_attrib.py" --raw "$OUT" \
        --out "$HERE/report_${TAG}.txt" --json "$HERE/report_${TAG}.json" \
        > "$LOGD/close_parse_${TAG}.log" 2>&1 || log "  !! parse_gpu_ts_attrib.py failed"
    python3 "$HERE/parse_mode_split.py" --raw "$OUT" \
        --out "$HERE/report_${TAG}_mode_split.txt" \
        --json "$HERE/report_${TAG}_mode_split.json" \
        > "$LOGD/close_parse_${TAG}_mode.log" 2>&1 || log "  !! parse_mode_split.py failed"
else
    log "P3 nothing to parse"
fi

# --------------------------------------------------------------------- P4 chain
if [ "$SKIP_CHAIN" = "1" ]; then
    log "P4 SKIP_CHAIN=1"
else
    log "P4a pi4 reference determinism (two regenerations, SAME pi4-exact env)"
    PI4PY="$HOME/.venvs/pi4-exact/bin/python3"
    if [ -x "$PI4PY" ] && [ -f /tmp/frames512.bin ]; then
        for tag in det_a det_b; do
            d=/tmp/mapggml/ref/pi4_kart_trk_$tag
            rm -rf "$d"
            PYTHONPATH="$REPO/third_party/mapanything-src" "$PI4PY" \
                scripts/spy_torch_pi4.py /tmp/frames512.bin 512 512 2 "$d" tracking \
                > "$LOGD/close_pi4_$tag.log" 2>&1
            rc=$?
            log "   $tag rc=$rc files=$(ls "$d" 2>/dev/null | wc -l)"
        done
        python3 - > "$LOGD/close_pi4_determinism.log" 2>&1 <<'PY'
import pathlib
def load(p):
    d = {}
    for l in pathlib.Path(p).read_text().splitlines():
        if not l.strip():
            continue
        parts = l.split()
        d[parts[0]] = (tuple(parts[1:-1]), parts[-1])
    return d
paths = {
    "det_a vs det_b (SAME env)": ("/tmp/mapggml/ref/pi4_kart_trk_det_a/MANIFEST.txt",
                                  "/tmp/mapggml/ref/pi4_kart_trk_det_b/MANIFEST.txt"),
    "det_a vs moge-cuda-env ref": ("/tmp/mapggml/ref/pi4_kart_trk_det_a/MANIFEST.txt",
                                   "/tmp/mapggml/ref/pi4_kart_trk/MANIFEST.txt"),
    "det_a vs pre-wipe kept manifest": ("/tmp/mapggml/ref/pi4_kart_trk_det_a/MANIFEST.txt",
                                        "/tmp/_kept_scripts/mapggml/mapggml/ref/pi4_kart_trk/MANIFEST.txt"),
}
for name, (a, b) in paths.items():
    try:
        da, db = load(a), load(b)
    except Exception as e:
        print(f"{name}: UNAVAILABLE ({e})")
        continue
    common = set(da) & set(db)
    diff = [k for k in common if da[k] != db[k]]
    print(f"{name}: tensors {len(da)}/{len(db)}, common {len(common)}, md5 differ {len(diff)}")
    for k in sorted(diff)[:8]:
        print(f"    {k}: {da[k][1]} vs {db[k][1]}")
PY
        cat "$LOGD/close_pi4_determinism.log"
    else
        log "   !! pi4-exact python or /tmp/frames512.bin missing — determinism test skipped"
    fi

    log "P4b fleet gate (69 cells)"
    bash scripts/e2e_gate_matrix.sh > "$LOGD/close_gate_fleet.log" 2>&1
    log "   rc=$?  $(grep '^MATRIX:' "$LOGD/close_gate_fleet.log" | tail -1)"

    log "P4c pi4 --f16-act gate (4 cells)"
    MAPGGML_F16ACT=1 bash scripts/e2e_gate_matrix.sh pi4 "f16 q8_0" \
        > "$LOGD/close_gate_pi4_f16act.log" 2>&1
    log "   rc=$?  $(grep '^MATRIX:' "$LOGD/close_gate_pi4_f16act.log" | tail -1)"

    log "P4d contract tier"
    for b in cpu cuda vulkan; do
        build-$b/bin/test_capi models/gguf/pi3-f16.gguf > "$LOGD/close_capi_$b.log" 2>&1
        log "   test_capi $b rc=$?"
    done
    for b in cpu cuda vulkan; do
        build-$b/bin/test_s2_independence models/gguf/pi3-f16.gguf > "$LOGD/close_s2_$b.log" 2>&1
        log "   test_s2_independence $b rc=$?"
    done
fi

# -------------------------------------------------------------------- P5 report
log "P5 writing $REPORT"
{
    echo "# Closure run $(date '+%F %T')"
    echo
    echo "## idle gate"
    echo "- waited: ${waited}s of a ${GRACE_S}s grace, threshold co-tenant SM% <= ${IDLE_SM_MAX}"
    echo "- quiet GPU found: **$([ $idle_found -eq 1 ] && echo yes || echo NO)**"
    echo "- idle mode file: $(cat "$IDLE_MODE_FILE" 2>/dev/null)"
    echo "- last poll: $(tail -1 "$LOGD/close_idle_poll.log" 2>/dev/null)"
    echo
    echo "## T1 idle-gated moge2/moge3 attribution"
    if [ $timing_ran -eq 1 ]; then
        echo "- ran: yes, see report_${TAG}.txt / report_${TAG}_mode_split.txt"
        awk -F'\t' 'NR==1{next} {n++; if($18==1) ok++; if($19==1) sk++} END{printf "- arms: %d rows, %d valid (clock+co-tenant gated), %d skipped for no quiet GPU\n", n, ok, sk}' "$OUT/arms.tsv"
    else
        echo "- ran: **NO** — the GPU never became quiet, so the moge2 single-ratio item is still NOT closed"
    fi
    echo
    echo "## C1 patch stack"
    echo "- verify_ggml_patch_stack.sh rc=$verify_rc — $(tail -1 "$LOGD/close_verify_patch_stack.log")"
    echo
    echo "## C2 pi4 reference determinism"
    echo '```'
    cat "$LOGD/close_pi4_determinism.log" 2>/dev/null || echo "(not run)"
    echo '```'
    echo
    echo "## C3 gates / contract"
    echo "- fleet: $(grep '^MATRIX:' "$LOGD/close_gate_fleet.log" 2>/dev/null | tail -1)"
    echo "- pi4 f16act: $(grep '^MATRIX:' "$LOGD/close_gate_pi4_f16act.log" 2>/dev/null | tail -1)"
    for b in cpu cuda vulkan; do
        echo "- test_capi $b: $([ -f "$LOGD/close_capi_$b.log" ] && echo "log present" || echo missing)"
    done
} > "$REPORT"

cat > "$STATUS" <<EOF
{
  "idle_found": $idle_found,
  "waited_s": $waited,
  "grace_s": $GRACE_S,
  "idle_sm_max": $IDLE_SM_MAX,
  "timing_ran": $timing_ran,
  "verify_patch_stack_rc": $verify_rc,
  "fleet": "$(grep '^MATRIX:' "$LOGD/close_gate_fleet.log" 2>/dev/null | tail -1)",
  "pi4_f16act": "$(grep '^MATRIX:' "$LOGD/close_gate_pi4_f16act.log" 2>/dev/null | tail -1)"
}
EOF
log "DONE — report: $REPORT"
