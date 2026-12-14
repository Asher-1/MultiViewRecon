#!/usr/bin/env bash
# run_gate_chain.sh — acceptance gate chain for patches 0025 + 0026.
#
# Patch 0026 changes the GEMV pipeline selected for launch-bound non-quantised
# nodes, which every model in the fleet can execute (moge2/moge3 targets, plus
# pi3x f16 k=32 m=536648, pi4 f16 k=32 m=262144, pi4 f32 k=32 m=65536 and
# k=128 m=131072, vggt f32 k=32 m=536648, dust3r f32 k=128 m=262144 -- see
# gemv_sweep/summary.txt). So the FULL chain is required: fleet gate, pi4
# --f16-act tier, and the contract tier on all three backends.
#
# test_capi / test_s2_independence take the GGUF as argv[1] and SKIP (rc=77)
# without it -- a usage exit, not a test failure.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/vk_mmv_rows_2026-12-14
L=$HERE/logs
mkdir -p "$L"
log() { echo "[$(date '+%T')] $*"; }

log "moge2/moge3 gate start"
bash scripts/e2e_gate_matrix.sh "moge2 moge3" "f16 q8_0" > "$L/gate_moge.log" 2>&1
log "moge2/moge3 rc=$?"

log "fleet gate start"
bash scripts/e2e_gate_matrix.sh > "$L/gate_fleet.log" 2>&1
log "fleet rc=$?"

log "pi4 f16act start"
MAPGGML_F16ACT=1 bash scripts/e2e_gate_matrix.sh pi4 "f16 q8_0" \
    > "$L/gate_pi4_f16act.log" 2>&1
log "pi4 f16act rc=$?"

log "contract tier"
MODEL=models/gguf/pi3-f16.gguf
crc=0
for be in cpu cuda vulkan; do
    "$REPO/build-$be/bin/test_capi" "$MODEL" > "$L/contract_capi_${be}.log" 2>&1
    r=$?; crc=$((crc + r))
    echo "  capi $be rc=$r  $(tail -1 "$L/contract_capi_${be}.log")"
    "$REPO/build-$be/bin/test_s2_independence" "$MODEL" > "$L/contract_s2_${be}.log" 2>&1
    r=$?; crc=$((crc + r))
    echo "  s2   $be rc=$r  $(tail -1 "$L/contract_s2_${be}.log")"
done
log "contract rc=$crc"
log "DONE"
