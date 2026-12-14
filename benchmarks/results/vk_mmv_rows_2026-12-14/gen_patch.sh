#!/usr/bin/env bash
# Generate a numbered ggml patch against a TEMP index so that no previously
# applied patch's dirty diff can leak into the new patch (AGENTS.md #17/#27).
#
# Usage: bash gen_patch.sh <NNNN> <slug> [file ...]
#   e.g. bash gen_patch.sh 0025 ggml-generic-vk-mmv-rows-per-wg \
#           src/ggml-vulkan/ggml-vulkan.cpp
set -euo pipefail

NUM="$1"; shift
SLUG="$1"; shift
FILES=("$@")

REPO=/home/asher/develop/code/dl/MultiViewRecon
GGML="${REPO}/third_party/ggml"
PATCH_DIR="${REPO}/third_party/ggml-patches"
OUT="${PATCH_DIR}/${NUM}-${SLUG}.patch"

export GIT_INDEX_FILE="/tmp/p${NUM}.index"
rm -f "${GIT_INDEX_FILE}"
git -C "${GGML}" read-tree HEAD

# Replay every EXISTING patch into the temp index, in ascending order.
shopt -s nullglob
for p in "${PATCH_DIR}"/*.patch; do
    base="$(basename "$p")"
    if [[ "${base}" == "${NUM}-"* ]]; then
        echo "  (skipping the patch being generated: ${base})"
        continue
    fi
    git -C "${GGML}" apply --cached --whitespace=nowarn "$p"
    echo "  staged: ${base}"
done
shopt -u nullglob

git -C "${GGML}" add -N -- "${FILES[@]}" 2>/dev/null || true
git -C "${GGML}" diff -- "${FILES[@]}" > "${OUT}"

echo "== wrote ${OUT} =="
echo "-- diff --git header list (must be ONLY this patch's files) --"
grep '^diff --git' "${OUT}"
echo "-- stat --"
git -C "${GGML}" diff --stat -- "${FILES[@]}"
echo "-- lines --"
wc -l "${OUT}"
