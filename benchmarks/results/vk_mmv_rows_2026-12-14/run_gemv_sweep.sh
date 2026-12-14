#!/usr/bin/env bash
# run_gemv_sweep.sh — blast-radius bound for a GEMV rows-per-workgroup default.
#
# Patch 0025/0026 change NUM_ROWS (and therefore the dispatch grid) for the
# NON-QUANTISED GEMV pipelines. Before that can be a default, we need to know
# which (src0 type, ne00=k, ne01=m, ne11=num_cols) GEMV configurations exist in
# EVERY model of the fleet -- a default that silently changes a shape nobody
# measured is exactly the scope violation this repo forbids.
#
# This runs the real CLI once per arch x quant with the patch-0024 probe on and
# collects the deduped MAPGGML_VK_MMV lines. It measures nothing.
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/vk_mmv_rows_2026-12-14
OUT=$HERE/gemv_sweep
mkdir -p "$OUT"

declare -A GGUF=(
  [vggt_omega_f16]=models/gguf/vggt-omega-1b-512-f16.gguf
  [vggt_omega_q8_0]=models/gguf/vggt-omega-1b-512-q8_0.gguf
  [pi3_f16]=models/gguf/pi3-f16.gguf
  [pi3_q8_0]=models/gguf/pi3-q8_0.gguf
  [pi3x_f16]=models/gguf/pi3x-f16.gguf
  [pi3x_q8_0]=models/gguf/pi3x-q8_0.gguf
  [mapanything_f16]=models/gguf/mapanything-f16.gguf
  [mapanything_q8_0]=models/gguf/mapanything-q8_0.gguf
  [vggt_f16]=models/gguf/vggt-1b-f16.gguf
  [vggt_q8_0]=models/gguf/vggt-1b-q8_0.gguf
  [dust3r_f16]=models/gguf/dust3r-f16.gguf
  [dust3r_q8_0]=models/gguf/dust3r-q8_0.gguf
  [pi4_f16]=models/gguf/pi4-f16.gguf
  [pi4_q8_0]=models/gguf/pi4-q8_0.gguf
  [moge2_f16]=models/gguf/moge2-f16.gguf
  [moge2_q8_0]=models/gguf/moge2-q8_0.gguf
  [moge3_f16]=models/gguf/moge3-f16.gguf
  [moge3_q8_0]=models/gguf/moge3-q8_0.gguf
)
declare -A RES=([dust3r]=512 [vggt_omega]=512 [pi4]=512 [moge2]=518 [moge3]=518)
declare -A VIEWS=([moge2]=1 [moge3]=1)
S=2

: > "$OUT/summary.txt"
for key in $(printf '%s\n' "${!GGUF[@]}" | sort); do
    gguf="${GGUF[$key]}"
    [[ -f "$gguf" ]] || { echo "  (missing $gguf, skipped)"; continue; }
    arch="${key%_f16}"; arch="${arch%_q8_0}"
    res="${RES[$arch]:-518}"
    s="${VIEWS[$arch]:-$S}"
    frames=/tmp/frames${res}.bin
    [[ "$s" == "1" ]] && frames=/tmp/frames${res}_s1.bin
    if [[ ! -f "$frames" ]]; then
        echo "  (missing $frames for $key, skipped)"
        continue
    fi
    extra=(); [[ "$arch" == "pi4" ]] && extra+=(--tracking)
    log="$OUT/${key}.log"
    env MAPGGML_VK_MMV_DEBUG=1 \
        "$REPO/build-vulkan/bin/vggt-cli" --model "$gguf" --bin "$frames" \
            --H "$res" --W "$res" --S "$s" "${extra[@]}" \
            --out-prefix "$OUT/${key}_out" > "$log" 2>&1
    rc=$?
    n=$(grep -c 'MAPGGML_VK_MMV ' "$log" 2>/dev/null || echo 0)
    echo "== $key (res=$res S=$s) rc=$rc  gemv_configs=$n"
    {
        echo "== $key (res=$res S=$s) rc=$rc"
        grep -o 'MAPGGML_VK_MMV .*' "$log" 2>/dev/null \
          | sed -E 's/^MAPGGML_VK_MMV //' \
          | awk '{ for (i=1;i<=NF;i++) { split($i,a,"="); if (a[1]=="src0"||a[1]=="ne00"||a[1]=="ne01"||a[1]=="ne11"||a[1]=="ne20"||a[1]=="ne21"||a[1]=="pipeline"||a[1]=="rows_per_wg"||a[1]=="dispatched_wg") printf "%s ", $i } print "" }'
    } >> "$OUT/summary.txt"
done
echo "raw: $OUT"
echo "summary: $OUT/summary.txt"
