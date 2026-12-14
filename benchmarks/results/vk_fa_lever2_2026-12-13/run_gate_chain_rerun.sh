#!/usr/bin/env bash
# Re-run of the lever-2 acceptance gate chain on the CURRENT tree.
#
# Identical to the chain that produced logs/gate_chain.log at 14:14-14:22, run
# again after the quiet-GPU A/B closed. The tree is byte-identical to the one
# that was gated (scripts/verify_ggml_patch_stack.sh -> RESULT: PASS, 20
# patches, zero skipped) and no build was rebuilt, so this is a
# "same-or-better" confirmation, not a new measurement of a new tree.
#
# Logs go to *_rerun.log so the 14:20 evidence is preserved.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/vk_fa_lever2_2026-12-13
L=$HERE/logs

log() { echo "[$(date '+%T')] $*"; }

log "fleet gate start"
bash scripts/e2e_gate_matrix.sh > "$L/gate_fleet_rerun.log" 2>&1
frc=$?
log "fleet rc=$frc"

log "pi4 f16act start"
MAPGGML_F16ACT=1 bash scripts/e2e_gate_matrix.sh pi4 "f16 q8_0" \
    > "$L/gate_pi4_f16act_rerun.log" 2>&1
prc=$?
log "f16act rc=$prc"

log "contract tier"
# test_capi / test_s2_independence take the GGUF as argv[1] and SKIP (rc=77)
# without it — a usage exit, not a test failure.
MODEL=models/gguf/pi3-f16.gguf
crc=0
for be in cpu cuda vulkan; do
    "$REPO/build-$be/bin/test_capi" "$MODEL" \
        > "$L/contract_capi_${be}_rerun.log" 2>&1
    r=$?; crc=$((crc + r))
    echo "  capi $be rc=$r"
    "$REPO/build-$be/bin/test_s2_independence" "$MODEL" \
        > "$L/contract_s2_${be}_rerun.log" 2>&1
    r=$?; crc=$((crc + r))
    echo "  s2 $be rc=$r"
done
log "contract rc=$crc"

echo "GATES_DONE fleet=$frc f16act=$prc contract=$crc"
