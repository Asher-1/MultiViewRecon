#!/usr/bin/env bash
# Same-binary, alternating A/B for the 2026-12-10b Vulkan levers.
#
# Arms (Vulkan only — the CUDA staging gate is UNCHANGED by this round, so CUDA
# is run once per round purely as a cross-check that it did not move):
#   OFF      MAPGGML_NO_F16NATIVE=1 MAPGGML_NO_VK_F16_ACC32=1
#              -> reproduces the pre-round binaries (control arm)
#   +F16N    MAPGGML_NO_VK_F16_ACC32=1
#              -> F16 weights WITHOUT the FP32-accumulate fix: this is the arm
#                 that FAILED the gate (moge3 f16 Vulkan 0/4 metrics), so it is
#                 measured for speed only and is NOT a shippable configuration
#   ALL-ON   both UNSET -> shipped
#
# pitfall #30c: getenv()!=nullptr counts as SET even for an empty string, so the
# "on" arms must UNSET the variable rather than clear it.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
REPO=$PWD
MODEL=${MODEL:-moge3}
GGUF=models/gguf/${MODEL}-f16.gguf
FRAMES=/tmp/frames518_s1.bin
OUT=/tmp/vk0010_ab/$MODEL
ROUNDS=${ROUNDS:-3}
mkdir -p "$OUT"

cli() {  # $1 = build dir, $2 = label
    "$REPO/$1/bin/vggt-cli" --model "$GGUF" --bin "$FRAMES" \
        --H 518 --W 518 --S 1 --out-prefix "$OUT/$2" \
        --timing --warmup 5 --repeats 30 > /dev/null 2>"$OUT/$2.err"
}

for r in $(seq 1 "$ROUNDS"); do
    echo "########## ROUND $r ##########"
    ( unset MAPGGML_NO_F16NATIVE MAPGGML_NO_VK_F16_ACC32
      export MAPGGML_NO_F16NATIVE=1 MAPGGML_NO_VK_F16_ACC32=1
      cli build-vulkan "r${r}_vulkan_OFF" )
    ( unset MAPGGML_NO_F16NATIVE MAPGGML_NO_VK_F16_ACC32
      export MAPGGML_NO_VK_F16_ACC32=1
      cli build-vulkan "r${r}_vulkan_F16N_NOACC32" )
    ( unset MAPGGML_NO_F16NATIVE MAPGGML_NO_VK_F16_ACC32
      cli build-vulkan "r${r}_vulkan_ALLON" )
    ( unset MAPGGML_NO_F16NATIVE MAPGGML_NO_VK_F16_ACC32
      cli build-cuda "r${r}_cuda_ALLON" )
done
echo "raw meta jsons: $OUT"
