#!/usr/bin/env bash
# try_upgrade_replay.sh  (ggml 0.24.0 -> 0.27.0 feasibility probe)
#
# Stage 2 of the upgrade pipeline: export the CANDIDATE base (v0.27.0) into a
# scratch tree and replay the 13-patch stack with apply_ggml_patches.sh's
# per-patch logic. The live third_party/ggml worktree and its index are NOT
# touched.
#
# Two passes:
#   1. fail-stop  -- what the canonical applier would do (it exits 1 on the
#                    first hard failure)
#   2. continue   -- keep going past failures so the FULL list of patches that
#                    cannot land on 0.27.0 is enumerated in one run
set -uo pipefail

REPO=/home/asher/develop/code/dl/MultiViewRecon
PATCH_DIR="${REPO}/third_party/ggml-patches"
GGML_DIR="${REPO}/third_party/ggml"
BASE="${1:?usage: try_upgrade_replay.sh <base-commit> [label]}"
LABEL="${2:-cand}"

WORK="$(mktemp -d /tmp/ggml-upgrade-${LABEL}.XXXXXX)"
PRISTINE="${WORK}/pristine"
REPLAY="${WORK}/replay"
mkdir -p "${PRISTINE}" "${REPLAY}"
git -C "${GGML_DIR}" archive "${BASE}" | tar -x -C "${PRISTINE}"
cp -a "${PRISTINE}/." "${REPLAY}/"

shopt -s nullglob
PATCHES=("${PATCH_DIR}"/*.patch)
shopt -u nullglob

echo "=== base ${BASE} ($(git -C "${GGML_DIR}" log -1 --format=%s "${BASE}" 2>/dev/null)) ==="
echo "=== tree: ${REPLAY} ==="
echo
echo "== PASS 1: fail-stop (canonical applier semantics) =="
for PATCH in "${PATCHES[@]}"; do
    NAME="$(basename "${PATCH}")"
    if git -C "${REPLAY}" apply --check --reverse "${PATCH}" >/dev/null 2>&1; then
        echo "  ALREADY-APPLIED: ${NAME}"
        break
    elif git -C "${REPLAY}" apply --check "${PATCH}" >/dev/null 2>&1; then
        if git -C "${REPLAY}" apply --whitespace=nowarn "${PATCH}" 2>"${WORK}/err.txt"; then
            echo "  applied: ${NAME}"
        else
            echo "  APPLY FAILED: ${NAME}"
            sed 's/^/      /' "${WORK}/err.txt" | head -n 20
            echo "  >>> FAIL-STOP here (canonical applier exits 1)"
            break
        fi
    else
        echo "  SKIPPED (fwd+rev checks fail): ${NAME}"
        echo "      fwd-check rejects:"
        git -C "${REPLAY}" apply --check "${PATCH}" 2>&1 | sed 's/^/      /' | head -n 15
        echo "  >>> FAIL-STOP here (a skipped patch never creates its new files)"
        break
    fi
done

# ---- pass 2: fresh tree, keep going, enumerate everything -----------------
rm -rf "${REPLAY}"
mkdir -p "${REPLAY}"
cp -a "${PRISTINE}/." "${REPLAY}/"
echo
echo "== PASS 2: continue past failures (full enumeration) =="
ok=0; bad=0
for PATCH in "${PATCHES[@]}"; do
    NAME="$(basename "${PATCH}")"
    if git -C "${REPLAY}" apply --check --reverse "${PATCH}" >/dev/null 2>&1; then
        echo "  ALREADY-APPLIED (unexpected): ${NAME}"; bad=$((bad+1)); continue
    fi
    if git -C "${REPLAY}" apply --check "${PATCH}" >/dev/null 2>&1; then
        if git -C "${REPLAY}" apply --whitespace=nowarn "${PATCH}" 2>"${WORK}/e2.txt"; then
            echo "  applied : ${NAME}"; ok=$((ok+1))
        else
            echo "  FAILED  : ${NAME}"; sed 's/^/      /' "${WORK}/e2.txt" | head -n 12; bad=$((bad+1))
        fi
    else
        echo "  SKIPPED : ${NAME}"
        git -C "${REPLAY}" apply --check "${PATCH}" 2>&1 | sed 's/^/      /' | head -n 12
        bad=$((bad+1))
    fi
done
echo
echo "  --> ${ok} applied, ${bad} not applicable on ${BASE}"
echo "  work dir kept for inspection: ${WORK}"
