#!/usr/bin/env bash
# run_rootcause_probe.sh — one run that prints the CONV_TRANSPOSE_2D and GEMV
# dispatch configurations (patches 0023 / 0024) plus the FA configuration
# (patch 0019). Pure observation: no timing is read from it, and no dispatch,
# shader or value is changed.
#
# MAPGGML_VK_CONV_DEBUG=1  -> CONV_2D / CONV_TRANSPOSE_2D full parameterisation
# MAPGGML_VK_MMV_DEBUG=1   -> GEMV-path (ggml_vk_mul_mat_vec_q_f16) parameterisation
# MAPGGML_VK_FA_DEBUG=1    -> flash-attn configuration
set -uo pipefail
cd "$(dirname "$0")/../../.."
REPO=$PWD
HERE=$REPO/benchmarks/results/vk_fa_tile_2026-12-13
OUT=$HERE/rootcause
FRAMES=${FRAMES:-/tmp/frames518_s1.bin}
mkdir -p "$OUT"

for be in vulkan cuda; do
    cli="$REPO/build-$be/bin/vggt-cli"
    env MAPGGML_VK_CONV_DEBUG=1 MAPGGML_VK_MMV_DEBUG=1 MAPGGML_VK_FA_DEBUG=1 \
        "$cli" --model models/gguf/moge2-f16.gguf --bin "$FRAMES" \
            --H 518 --W 518 --S 1 --out-prefix "$OUT/${be}_out" \
            --warmup 0 --repeats 2 > "$OUT/${be}.log" 2>&1
    echo "=== $be rc=$? ==="
done

echo
echo "########## CONV_TRANSPOSE_2D (patch 0023) ##########"
grep -h "MAPGGML_VK_CONV .*conv_transpose_2d" "$OUT"/*.log | sort -u
echo
echo "########## GEMV path (patch 0024) ##########"
grep -h "MAPGGML_VK_MMV" "$OUT"/*.log | sort -u
echo
echo "########## flash-attn (patch 0019) ##########"
grep -h "MAPGGML_VK_FA " "$OUT"/*.log | sort -u
