#!/usr/bin/env bash
# apply_mapanything_patches.sh
#
# Apply the local delta on top of the pinned third_party/mapanything-src
# submodule (upstream facebookresearch/map-anything). Idempotent: a patch whose
# result is already present (`git apply --check --reverse` succeeds) is
# treated as applied and skipped. Zero patches is a valid configuration. Only
# top-level *.patch files are applied. See ../mapanything-patches/README.md.
#
# Usage:
#   bash scripts/apply_mapanything_patches.sh
#
# Exits 0 on success, non-zero on any failure. The submodule is a shallow clone
# (--depth 1 at the pinned commit), which `git apply` handles fine — the delta
# never touches history, only the worktree.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SRC_DIR="${PROJECT_ROOT}/third_party/mapanything-src"
PATCH_DIR="${PROJECT_ROOT}/third_party/mapanything-patches"

if [[ ! -d "${SRC_DIR}" ]]; then
    echo "error: mapanything-src submodule not found at ${SRC_DIR}" >&2
    echo "       did you forget 'git submodule update --init --recursive'?" >&2
    exit 1
fi

if [[ ! -d "${PATCH_DIR}" ]]; then
    echo "no mapanything patch directory (${PATCH_DIR}); nothing to apply"
    exit 0
fi

shopt -s nullglob
PATCHES=("${PATCH_DIR}"/*.patch)
shopt -u nullglob

if [[ ${#PATCHES[@]} -eq 0 ]]; then
    echo "no mapanything patches found; nothing to apply"
    exit 0
fi

cd "${SRC_DIR}"

for PATCH in "${PATCHES[@]}"; do
    PATCH_NAME="$(basename "${PATCH}")"
    if git apply --check --reverse "${PATCH}" >/dev/null 2>&1; then
        echo "patch already applied (reverse-check ok): ${PATCH_NAME}"
        continue
    fi
    # Unlike the ggml stack, these patches never edit each other's lines, so
    # "neither direction applies" means the submodule is at the wrong commit
    # rather than "applied but superseded" — fail loudly instead of skipping.
    if ! git apply --check "${PATCH}" >/dev/null 2>&1; then
        echo "error: ${PATCH_NAME} does not apply and is not already applied" >&2
        echo "       the submodule is probably not at the pinned commit" >&2
        echo "       (git submodule status third_party/mapanything-src)" >&2
        exit 1
    fi
    if git apply "${PATCH}"; then
        echo "applied: ${PATCH_NAME}"
    else
        echo "error: failed to apply ${PATCH_NAME}" >&2
        exit 1
    fi
done

echo "mapanything patches: ${#PATCHES[@]} processed"
exit 0
