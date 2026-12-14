#!/usr/bin/env bash
# run_gap_close.sh — close the two gate gaps this session's chain left open.
#
# The chain reported:
#   * fleet 64/69 PASS, 5 cells "CLI FAILED" (NOT "GATE: FAIL" -- the CLI
#     process itself exited non-zero, so no metric was ever compared)
#   * contract tier: test_s2_independence on Vulkan rc=1, "[FAIL] sanity
#     runtime", log shows `ErrorOutOfDeviceMemory`
#
# e2e_gate_matrix.sh:119 discards the CLI's stdout+stderr, so the reason is
# invisible in the matrix log. This script re-runs exactly those cells with the
# CLI output CAPTURED, so the diagnosis is evidence and not an assumption, and
# it keeps retrying while the GPU is short of memory.
#
# It NEVER kills a foreign process. It waits for VRAM headroom.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/vk_mmv_rows_2026-12-14
L=$HERE/logs
mkdir -p "$L"
OUT=/tmp/gate_matrix/out
mkdir -p /tmp/gate_matrix

MIN_FREE_MIB=${MIN_FREE_MIB:-9000}
MAX_TRIES=${MAX_TRIES:-60}
SLEEP_S=${SLEEP_S:-60}
S=2

declare -A GGUF=(
  [vggt_omega_f16]=models/gguf/vggt-omega-1b-512-f16.gguf
  [mapanything_f16]=models/gguf/mapanything-f16.gguf
  [mapanything_q8_0]=models/gguf/mapanything-q8_0.gguf
  [vggt_f16]=models/gguf/vggt-1b-f16.gguf
  [pi4_q8_0]=models/gguf/pi4-q8_0.gguf
)
declare -A RES=([vggt_omega]=512 [pi4]=512)
declare -A REFS=([pi4]=/tmp/mapggml/ref/pi4_kart_trk)

# arch|quant|backend
CELLS=(
  "vggt_omega|f16|cuda"
  "mapanything|f16|cuda"
  "mapanything|q8_0|vulkan"
  "vggt|f16|cuda"
  "pi4|q8_0|cuda"
)

log() { echo "[$(date '+%T')] $*"; }

free_mib() {
    nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits \
      | awk -F', ' '{print $1-$2}'
}

wait_for_vram() {  # $1 label
    local label=$1 t=0
    while [ "$t" -lt "$MAX_TRIES" ]; do
        local f; f=$(free_mib)
        if [ "$f" -ge "$MIN_FREE_MIB" ]; then
            log "  [vram] $label: ${f} MiB free (>= ${MIN_FREE_MIB})"
            return 0
        fi
        log "  [vram] $label: only ${f} MiB free, waiting ${SLEEP_S}s"
        sleep "$SLEEP_S"; t=$((t + 1))
    done
    log "  [vram] $label: NEVER got ${MIN_FREE_MIB} MiB free"
    return 1
}

: > "$L/gate_gap_rerun.tsv"
printf 'cell\ttry\trc\treason\tgate\n' >> "$L/gate_gap_rerun.tsv"

for cell in "${CELLS[@]}"; do
    IFS='|' read -r arch q be <<< "$cell"
    gguf="${GGUF[${arch}_${q}]}"
    res="${RES[$arch]:-518}"
    frames=/tmp/frames${res}.bin
    extra=(); [[ "$arch" == "pi4" ]] && extra+=(--tracking)
    ok=0
    for try in $(seq 1 3); do
        wait_for_vram "$arch $q $be try$try" || break
        logf="$L/gap_${arch}_${q}_${be}.log"
        "$REPO/build-$be/bin/vggt-cli" --model "$gguf" --bin "$frames" \
            --H "$res" --W "$res" --S "$S" "${extra[@]}" \
            --out-prefix "$OUT" > "$logf" 2>&1
        rc=$?
        reason="-"
        [ "$rc" -ne 0 ] && reason=$(grep -o 'ErrorOutOfDeviceMemory\|failed to allocate.*' "$logf" | head -1)
        if [ "$rc" -ne 0 ]; then
            printf '%s\t%s\t%s\t%s\t%s\n' "$cell" "$try" "$rc" "$reason" "CLI_FAILED" >> "$L/gate_gap_rerun.tsv"
            log "  $arch $q $be try$try rc=$rc reason=${reason}"
            continue
        fi
        if python3 scripts/cmp_gate_matrix.py "$arch" "$OUT" "$q" \
               "${REFS[$arch]:-}" "$S" "$res" "$res" >> "$logf" 2>&1; then
            printf '%s\t%s\t%s\t%s\t%s\n' "$cell" "$try" "$rc" "$reason" "PASS" >> "$L/gate_gap_rerun.tsv"
            log "  $arch $q $be try$try PASS"
            ok=1; break
        else
            printf '%s\t%s\t%s\t%s\t%s\n' "$cell" "$try" "$rc" "$reason" "GATE_FAIL" >> "$L/gate_gap_rerun.tsv"
            log "  $arch $q $be try$try GATE FAIL (real metric failure!)"
        fi
    done
    [ "$ok" -eq 0 ] && log "  !! $arch $q $be never passed"
done

log "contract tier: test_s2_independence on Vulkan"
for try in $(seq 1 3); do
    wait_for_vram "s2 vulkan try$try" || break
    "$REPO/build-vulkan/bin/test_s2_independence" models/gguf/pi3-f16.gguf \
        > "$L/contract_s2_vulkan_rerun.log" 2>&1
    rc=$?
    log "  s2 vulkan try$try rc=$rc  $(tail -1 "$L/contract_s2_vulkan_rerun.log")"
    printf 's2_vulkan\t%s\t%s\t%s\t%s\n' "$try" "$rc" "-" \
        "$([ "$rc" -eq 0 ] && echo PASS || echo FAIL)" >> "$L/gate_gap_rerun.tsv"
    [ "$rc" -eq 0 ] && break
done

log "DONE"
echo "tsv: $L/gate_gap_rerun.tsv"
