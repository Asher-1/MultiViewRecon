#!/usr/bin/env bash
# Same-session, same-binary GGML_VK_PERF_LOGGER profiles for the three arms of
# the Vulkan F16-native encoder-linear lever.
#
# WHY same-session: the landed post-0009 profile
# (../vk_profile_moge3_post0009_2026-12-10.txt) cannot be compared item by item
# with a profile taken today. Ops whose code did NOT change between the two
# moved by +24% (IM2COL 110.743 -> 137.64 us/node) to +95%
# (CONV_TRANSPOSE_2D Cout=256 319.496 -> 624.384 us/node), so a cross-session
# per-op delta measures the GPU/display state, not the lever. See
# vk_profile_arms_2026-12-11.txt section 0.
#
# Arms (all three exist in ONE binary, selected by env):
#   A  shipped        (default)                       F16 weights + FP32 accumulate
#   B  ctrl_f32w      MAPGGML_NO_F16NATIVE=1          F32 weights = post-0009 behaviour
#   C  ctrl_f16acc    MAPGGML_NO_VK_F16_ACC32=1       F16 weights + FP16 accumulate (gate FAIL)
#
# The arms alternate inside ONE loop so drift hits all three equally.
set -u
REPO=/home/asher/develop/code/dl/MultiViewRecon
OUT=$REPO/benchmarks/results/moge3/vk0011_ab
ROUNDS=${ROUNDS:-2}
WARMUP=${WARMUP:-2}
REPEATS=${REPEATS:-4}
MODEL=$REPO/models/gguf/moge3-f16.gguf
BIN=$REPO/build-vulkan/bin/vggt-cli

cd "$REPO"
: > "$OUT/vk_profile_arms_raw_2026-12-11.txt"
for r in $(seq 1 "$ROUNDS"); do
    for arm in A B C; do
        case $arm in
            A) export MAPGGML_NO_F16NATIVE=; unset MAPGGML_NO_F16NATIVE; unset MAPGGML_NO_VK_F16_ACC32 ;;
            B) export MAPGGML_NO_F16NATIVE=1; unset MAPGGML_NO_VK_F16_ACC32 ;;
            C) unset MAPGGML_NO_F16NATIVE; export MAPGGML_NO_VK_F16_ACC32=1 ;;
        esac
        {
            echo "########## round $r arm $arm ##########"
            echo "# MAPGGML_NO_F16NATIVE=${MAPGGML_NO_F16NATIVE-<unset>} MAPGGML_NO_VK_F16_ACC32=${MAPGGML_NO_VK_F16_ACC32-<unset>}"
            GGML_VK_PERF_LOGGER=1 "$BIN" --model "$MODEL" --bin /tmp/frames518_s1.bin \
                --H 518 --W 518 --S 1 --out-prefix /tmp/prof_arm_$arm \
                --warmup "$WARMUP" --repeats "$REPEATS" 2>&1
        } >> "$OUT/vk_profile_arms_raw_2026-12-11.txt"
        echo "round $r arm $arm done"
    done
done
unset MAPGGML_NO_F16NATIVE MAPGGML_NO_VK_F16_ACC32
echo "wrote $OUT/vk_profile_arms_raw_2026-12-11.txt"
