#!/usr/bin/env bash
# run_gate_chain.sh — acceptance gate chain for lever 3 (patch 0021).
#
# Patch 0021 touches ggml-vulkan.cpp's mul_mat B-type choice, which every model
# executes, so the FULL chain is required: fleet gate, pi4 --f16-act tier and
# the contract tier on all three backends.
#
# test_capi / test_s2_independence take the GGUF as argv[1] and SKIP (rc=77)
# without it — a usage exit, not a test failure (recorded once in
# vk_fa_lever2_2026-12-13/logs/).
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/vk_mm350k_lever3_2026-12-13
L=$HERE/logs
mkdir -p "$L"
log() { echo "[$(date '+%T')] $*"; }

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
