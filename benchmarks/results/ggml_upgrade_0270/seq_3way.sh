#!/usr/bin/env bash
# seq_3way.sh — SEQUENTIAL --3way replay of the 13-patch stack on a pristine
# v0.27.0 worktree, i.e. the production applier's merge mode but WITHOUT its
# `git apply --check` pre-gate, so we can see how far the stack can actually be
# carried and what the real conflicts are.
set -uo pipefail

REPO=/home/asher/develop/code/dl/MultiViewRecon
PATCH_DIR="${REPO}/third_party/ggml-patches"
SRC="${REPO}/third_party/ggml"
BASE=a05c9922613c6a2230dbb1d0de679519ecafb4f0
WT=/tmp/ggml027seq
LOG=/tmp/ggml027seq.log

git -C "${SRC}" worktree remove --force "${WT}" 2>/dev/null
git -C "${SRC}" worktree add --detach "${WT}" "${BASE}" >/dev/null 2>&1 || { echo "worktree add failed"; exit 1; }
: > "${LOG}"

ok=0; bad=0
for P in "${PATCH_DIR}"/*.patch; do
    N="$(basename "${P}")"
    out="$(git -C "${WT}" apply --3way "${P}" 2>&1)"; rc=$?
    {
        echo "################ ${N}  (rc=${rc}) ################"
        echo "${out}"
        echo
    } >> "${LOG}"
    if [[ $rc -eq 0 ]]; then
        echo "applied : ${N}"; ok=$((ok+1))
    else
        echo "CONFLICT: ${N}"
        echo "${out}" | sed 's/^/           /' | head -n 12
        # keep the worktree in a consistent state so the next patch is tested on
        # top of whatever actually landed (and unresolved .rej files removed)
        git -C "${WT}" checkout -- . >/dev/null 2>&1
        find "${WT}" -name '*.rej' -delete 2>/dev/null
        git -C "${WT}" clean -fdq >/dev/null 2>&1
        bad=$((bad+1))
    fi
done
echo
echo "--> sequential --3way: ${ok} applied, ${bad} conflicted"
echo "full log: ${LOG}"
echo "worktree: ${WT}"
echo
echo "== files with conflict markers left in the worktree =="
grep -rl '^<<<<<<<\|^>>>>>>>' "${WT}" --include='*.c' --include='*.cpp' --include='*.h' \
    --include='*.cu' --include='*.cuh' --include='*.comp' --include='*.py' 2>/dev/null | head -n 20 || echo "  (none)"
