#!/usr/bin/env bash
# merge_patches_by_backend.sh
#
# Regenerate the 0016..0026 hardware split as ONE patch per backend, using a
# TEMP index (AGENTS.md pitfall #17/#27 — a plain `git diff` would sweep the
# already-applied 0001..0015 stack into the "new" patch, and a leaked
# GIT_INDEX_FILE would silently poison every later git call).
#
# It does NOT touch the live worktree. It builds an index that is
# HEAD + 0001..0015 (the committed stack) and diffs THAT index against the
# live worktree (HEAD + 0001..0026), restricted to each backend's files. The
# two resulting diffs are therefore exactly the union of 0016..0026's effect,
# split by HARDWARE — no hand-editing of the vendored sources.
#
# The split is clean because 0016..0026 touch only three files and no CPU /
# generic one:
#   CUDA   : src/ggml-cuda/ggml-cuda.cu            (0016 only)
#   Vulkan : src/ggml-vulkan/ggml-vulkan.cpp       (0016 + 0017..0026)
#            src/ggml-vulkan/ggml-vulkan-types.h   (0026)
#
# Usage: bash scripts/merge_patches_by_backend.sh <out_dir>
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GGML="$REPO/third_party/ggml"
PD="$REPO/third_party/ggml-patches"
OUT="${1:?usage: $0 <out_dir>}"
mkdir -p "$OUT"

# The committed base stack: 0001..0015 only (0016..0026 are the ones being
# merged, so they must NOT be staged into the index).
BASE=("$PD"/000[1-9]-*.patch "$PD"/001[0-5]-*.patch)
echo "base stack: ${#BASE[@]} patches"

export GIT_INDEX_FILE="/tmp/merge-by-backend.index"
rm -f "$GIT_INDEX_FILE"
git -C "$GGML" read-tree HEAD
for p in "${BASE[@]}"; do
    git -C "$GGML" apply --cached --whitespace=nowarn "$p" \
        || { echo "FAILED to stage $(basename "$p")" >&2; exit 1; }
done

git -C "$GGML" diff -- src/ggml-cuda/ggml-cuda.cu \
    > "$OUT/0016-ggml-cuda-gpu-node-timestamps.patch"
git -C "$GGML" diff -- src/ggml-vulkan/ggml-vulkan.cpp \
                     src/ggml-vulkan/ggml-vulkan-types.h \
    > "$OUT/0017-ggml-vulkan-timestamps-probes-and-levers.patch"

unset GIT_INDEX_FILE
echo "GIT_INDEX_FILE=[${GIT_INDEX_FILE:-<unset>}]"

for f in "$OUT"/*.patch; do
    echo "== $(basename "$f")  lines=$(wc -l < "$f")"
    grep '^diff --git' "$f" | sed 's/^/    /'
done
