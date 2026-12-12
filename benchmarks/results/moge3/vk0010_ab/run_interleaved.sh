#!/usr/bin/env bash
# Same-load INTERLEAVED torch-vs-cpp comparison for 2026-12-10b.
#
# torch CUDA / cpp CUDA / cpp Vulkan alternate inside one loop, so a co-tenant
# burst hits all three arms equally (AGENTS.md §6). 3 rounds, min-of-30 each.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
REPO=$PWD
PY=$HOME/.venvs/moge-cuda/bin/python
OUT=/tmp/vk0010_interleave
mkdir -p "$OUT"
ROUNDS=${ROUNDS:-3}

for M in ${MODELS:-moge3 moge2}; do
  for r in $(seq 1 "$ROUNDS"); do
    echo "########## $M ROUND $r ##########"
    if [ "$M" = "moge2" ]; then
      $PY scripts/bench_torch_moge2.py --device cuda --warmup 5 --repeats 30 \
          --out "$OUT/${M}_r${r}_torch.json" 2>/dev/null | tail -1
    else
      $PY scripts/bench_torch_moge3.py "$OUT/${M}_r${r}_torch.json" \
          --device cuda --warmup 5 --repeats 30 2>/dev/null | tail -1
    fi
    $REPO/build-cuda/bin/vggt-cli --model models/gguf/${M}-f16.gguf \
        --bin /tmp/frames518_s1.bin --H 518 --W 518 --S 1 \
        --out-prefix "$OUT/${M}_r${r}_cuda" --timing --warmup 5 --repeats 30 \
        > /dev/null 2>&1
    $REPO/build-vulkan/bin/vggt-cli --model models/gguf/${M}-f16.gguf \
        --bin /tmp/frames518_s1.bin --H 518 --W 518 --S 1 \
        --out-prefix "$OUT/${M}_r${r}_vulkan" --timing --warmup 5 --repeats 30 \
        > /dev/null 2>&1
  done
done
echo "raw: $OUT"
