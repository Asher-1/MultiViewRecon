#!/usr/bin/env bash
# probe_3way.sh — for each of the 13 patches, test --3way apply in ISOLATION on a
# pristine v0.27.0 worktree. This separates the two failure classes:
#   3-way OK   -> context drift only; the patch can be REGENERATED against the
#                 new base mechanically (re-diff the same logical change)
#   3-way FAIL -> semantic conflict; upstream rewrote the code the patch edits,
#                 so it must be hand-ported and re-measured
# Note: apply_ggml_patches.sh gates on `git apply --check` FIRST, so a patch that
# only survives via --3way would still be SKIPPED by the production applier
# (pitfall #40) -- the patch file itself must be regenerated either way.
set -uo pipefail

REPO=/home/asher/develop/code/dl/MultiViewRecon
PATCH_DIR="${REPO}/third_party/ggml-patches"
SRC="${REPO}/third_party/ggml"
BASE=a05c9922613c6a2230dbb1d0de679519ecafb4f0
WT=/tmp/ggml027probe

git -C "${SRC}" worktree remove --force "${WT}" 2>/dev/null
git -C "${SRC}" worktree add --detach "${WT}" "${BASE}" >/dev/null 2>&1 || { echo "worktree add failed"; exit 1; }

printf '%-46s %-10s %s\n' PATCH "3-WAY" DETAIL
printf '%-46s %-10s %s\n' "----------------------------------------------" "---------" "------"
for P in "${PATCH_DIR}"/*.patch; do
    N="$(basename "${P}")"
    git -C "${WT}" reset --hard "${BASE}" >/dev/null 2>&1
    git -C "${WT}" clean -fdq >/dev/null 2>&1
    out="$(git -C "${WT}" apply --3way "${P}" 2>&1)"
    if [[ $? -eq 0 ]]; then
        printf '%-46s %-10s %s\n' "$N" "OK" "-"
    else
        det="$(echo "$out" | grep -E 'error:|CONFLICT|patch failed' | head -n 4 | tr '\n' ' | ')"
        printf '%-46s %-10s %s\n' "$N" "FAIL" "$det"
    fi
done
git -C "${WT}" reset --hard "${BASE}" >/dev/null 2>&1
git -C "${WT}" clean -fdq >/dev/null 2>&1
echo
echo "worktree kept: ${WT}"
