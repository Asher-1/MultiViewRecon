#!/usr/bin/env bash
set -uo pipefail
PATCHDIR=/home/asher/develop/code/dl/MultiViewRecon/third_party/ggml-patches
cd /tmp/regen027
rm -rf /tmp/regen_states /tmp/regen_rej
mkdir -p /tmp/regen_states /tmp/regen_rej
git add -A
prev=$(git write-tree)
echo "BASE $prev" > /tmp/regen_states/trees.txt
for p in "$PATCHDIR"/*.patch; do
  name=$(basename "$p")
  git apply --reject --whitespace=nowarn "$p" > "/tmp/regen_states/apply_$name.log" 2>&1
  rc=$?
  nrej=0
  while IFS= read -r -d '' f; do
    mkdir -p "/tmp/regen_rej/$name/$(dirname "$f")"
    mv "$f" "/tmp/regen_rej/$name/$f"
    nrej=$((nrej+1))
  done < <(find . -name '*.rej' -not -path './.git/*' -print0)
  git add -A
  t=$(git write-tree)
  echo "$name rc=$rc rejfiles=$nrej tree=$t" | tee -a /tmp/regen_states/trees.txt
done
