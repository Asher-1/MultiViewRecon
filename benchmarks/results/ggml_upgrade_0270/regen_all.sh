#!/usr/bin/env bash
set -euo pipefail
ORIG=/home/asher/develop/code/dl/MultiViewRecon/third_party/ggml-patches
# 1. resync the candidate into the regen worktree and recompute TREE_C
cd /tmp/regen027
rsync -a --delete --exclude='.git' --exclude='.pi' /tmp/g027/ /tmp/regen027/
git add -A
# 2. regenerate the per-patch diffs + overlays from the stored trees
python3 /tmp/gen_patches.py
# 3. compose the final stack
FINAL=/tmp/finalpatches
rm -rf $FINAL && mkdir -p $FINAL
for n in 0001 0002 0003 0004 0006 0008; do cp /tmp/newpatches/${n}-*.patch $FINAL/; done
for n in 0005 0007 0009 0010 0011 0012 0013; do cp $ORIG/${n}-*.patch $FINAL/; done
cp /tmp/newpatches/0014-*.patch /tmp/newpatches/0015-*.patch $FINAL/
ls $FINAL
# 4. verify from a pristine worktree
cd /tmp/g027
git worktree remove --force /tmp/verify027 2>/dev/null || true
git worktree add --detach /tmp/verify027 a05c992 >/dev/null 2>&1
cd /tmp/verify027
skipped=0
for p in $FINAL/*.patch; do
  name=$(basename "$p")
  if git apply --check --reverse "$p" >/dev/null 2>&1; then echo "SKIP: $name"; skipped=$((skipped+1)); continue; fi
  if git apply --3way "$p" > "/tmp/verify_apply_$name.log" 2>&1; then echo "applied: $name"; else echo "FAILED: $name"; tail -5 "/tmp/verify_apply_$name.log"; exit 1; fi
done
echo "skipped=$skipped"
if diff -rq --exclude=.git --exclude=.pi /tmp/g027 /tmp/verify027 > /tmp/verify_diff.txt 2>&1; then
  echo "RESULT: PASS (byte-identical to the validated candidate)"
else
  echo "RESULT: FAIL"; cat /tmp/verify_diff.txt
fi
