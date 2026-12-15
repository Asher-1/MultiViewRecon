#!/usr/bin/env bash
# merge_patches_by_backend.sh
#
# Regenerate the per-backend patch stack — ONE patch per backend — from the
# ggml patch stack, using a TEMP index (AGENTS.md pitfall #17/#27: never let a
# plain `git diff` pick up the wrong baseline, and never leave GIT_INDEX_FILE
# set — it would silently poison every later git call).
#
# It does NOT touch the live worktree. It builds an index that is HEAD +
# `git apply --cached` of every top-level patch currently in
# third_party/ggml-patches (sorted), checks that this index equals the live
# worktree, then diffs HEAD -> index per backend bucket:
#   generic : include/ggml.h  src/ggml.c
#   cuda    : include/ggml-cuda.h  include/ggml-cuda-refiner.h  src/ggml-cuda
#   vulkan  : include/ggml-vulkan.h  include/ggml-vk-refiner.h  src/ggml-vulkan
#   cpu     : src/ggml-cpu
# The buckets are disjoint at the FILE level (no file is edited from two
# buckets), so the four diffs are exactly the union of the stack and no
# hunk-level split is needed. The script fails loudly if a touched file is not
# covered by any bucket.
#
# Usage: bash scripts/merge_patches_by_backend.sh <out_dir>
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GGML="$REPO/third_party/ggml"
PD="$REPO/third_party/ggml-patches"
OUT="${1:?usage: $0 <out_dir>}"
mkdir -p "$OUT"

shopt -s nullglob
PATCHES=("$PD"/[0-9][0-9][0-9][0-9]-*.patch)
shopt -u nullglob
if [[ ${#PATCHES[@]} -eq 0 ]]; then
    echo "no ggml patches found in $PD" >&2
    exit 1
fi
echo "stack: ${#PATCHES[@]} patches"

export GIT_INDEX_FILE="/tmp/merge-by-backend.index"
rm -f "$GIT_INDEX_FILE"
git -C "$GGML" read-tree HEAD
for p in "${PATCHES[@]}"; do
    git -C "$GGML" apply --cached --whitespace=nowarn "$p" \
        || { echo "FAILED to stage $(basename "$p")" >&2; unset GIT_INDEX_FILE; exit 1; }
done
echo "temp index = HEAD + ${#PATCHES[@]} patches"

# The stack must reproduce the live worktree exactly, otherwise the merged
# patches would not describe what is actually built.
if ! git -C "$GGML" diff --quiet; then
    echo "error: live worktree differs from HEAD + patch stack; refusing to merge" >&2
    git -C "$GGML" diff --stat | head -20 >&2
    unset GIT_INDEX_FILE
    exit 1
fi

GENERIC_FILES=(include/ggml.h src/ggml.c)
CUDA_FILES=(include/ggml-cuda.h include/ggml-cuda-refiner.h src/ggml-cuda)
VULKAN_FILES=(include/ggml-vulkan.h include/ggml-vk-refiner.h src/ggml-vulkan)
CPU_FILES=(src/ggml-cpu)

# Every touched file must belong to exactly one bucket.
git -C "$GGML" diff --cached --name-only | sort > /tmp/merge-by-backend.all
git -C "$GGML" diff --cached --name-only -- "${GENERIC_FILES[@]}" "${CUDA_FILES[@]}" \
    "${VULKAN_FILES[@]}" "${CPU_FILES[@]}" | sort > /tmp/merge-by-backend.covered
if ! diff -q /tmp/merge-by-backend.all /tmp/merge-by-backend.covered >/dev/null; then
    echo "error: files not covered by any backend bucket:" >&2
    comm -23 /tmp/merge-by-backend.all /tmp/merge-by-backend.covered >&2
    unset GIT_INDEX_FILE
    exit 1
fi

git -C "$GGML" diff --cached -- "${GENERIC_FILES[@]}" \
    > "$OUT/0001-ggml-generic.patch"
git -C "$GGML" diff --cached -- "${CUDA_FILES[@]}" \
    > "$OUT/0002-ggml-cuda.patch"
git -C "$GGML" diff --cached -- "${VULKAN_FILES[@]}" \
    > "$OUT/0003-ggml-vulkan.patch"
git -C "$GGML" diff --cached -- "${CPU_FILES[@]}" \
    > "$OUT/0004-ggml-cpu.patch"

unset GIT_INDEX_FILE
echo "GIT_INDEX_FILE=[${GIT_INDEX_FILE:-<unset>}]"

for f in "$OUT"/*.patch; do
    echo "== $(basename "$f")  lines=$(wc -l < "$f")"
    git -C "$GGML" apply --stat "$f" | tail -1
done
