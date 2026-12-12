#!/usr/bin/env bash
# reject_count.sh — sequential `git apply --reject` replay of the 13-patch stack
# on a pristine v0.27.0 worktree, WITHOUT resetting between patches, so the
# prerequisite files created by earlier patches exist for later ones. This is
# the state a human porter would actually face, and it yields an exact
# per-patch "hunks that do not land" count (the .rej files).
set -uo pipefail

REPO=/home/asher/develop/code/dl/MultiViewRecon
PATCH_DIR="${REPO}/third_party/ggml-patches"
SRC="${REPO}/third_party/ggml"
BASE=a05c9922613c6a2230dbb1d0de679519ecafb4f0
WT=/tmp/ggml027rej

git -C "${SRC}" worktree remove --force "${WT}" 2>/dev/null
git -C "${SRC}" worktree add --detach "${WT}" "${BASE}" >/dev/null 2>&1 || { echo "worktree add failed"; exit 1; }

printf '%-46s %8s %8s %s\n' PATCH HUNKS REJECT "REJECTED FILES"
printf '%-46s %8s %8s %s\n' "----------------------------------------------" "--------" "--------" "-------------"
tot_h=0; tot_r=0
for P in "${PATCH_DIR}"/*.patch; do
    N="$(basename "${P}")"
    H=$(grep -c '^@@' "$P")
    # reject files from THIS patch only
    find "${WT}" -name '*.rej' -delete 2>/dev/null
    git -C "${WT}" apply --reject --whitespace=nowarn "$P" >/dev/null 2>&1
    R=$(find "${WT}" -name '*.rej' 2>/dev/null | wc -l)
    RF=$(find "${WT}" -name '*.rej' -printf '%P ' 2>/dev/null | sed 's/\.rej//g')
    printf '%-46s %8s %8s %s\n' "$N" "$H" "$R" "${RF:--}"
    tot_h=$((tot_h+H)); tot_r=$((tot_r+R))
done
echo
echo "TOTAL: ${tot_r} rejected hunk-files out of ${tot_h} hunks in the stack"
echo
echo "== .rej files left (per file, hunk count) =="
find "${WT}" -name '*.rej' 2>/dev/null | sort | while read -r r; do
    printf '  %-62s hunks=%s\n' "${r#${WT}/}" "$(grep -c '^@@' "$r")"
done
echo "worktree: ${WT}"
