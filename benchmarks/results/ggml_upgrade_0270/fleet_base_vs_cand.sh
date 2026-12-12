#!/usr/bin/env bash
# base(0.24.0+13 patches) vs candidate(0.27.0+15 patches): per-model, per-backend
# OUTPUT equivalence. Both trees run the same frames/quant/flags; every produced
# .bin is md5-compared. This is the "does the upgrade change any model's
# numerics" question, independent of torch refs.
set -uo pipefail
shopt -s nullglob
BASE=/home/asher/develop/code/dl/MultiViewRecon
CAND=/tmp/mvr027b
OUT=/tmp/fleet_ab
rm -rf "$OUT"; mkdir -p "$OUT"

ARCHES=${ARCHES:-"vggt_omega pi3 pi3x mapanything vggt dust3r pi4 moge2 moge3"}
BACKENDS=${BACKENDS:-"cpu cuda vulkan"}

declare -A GGUF=(
  [vggt_omega_f16]=vggt-omega-1b-512-f16.gguf
  [vggt_omega_q8_0]=vggt-omega-1b-512-q8_0.gguf
  [pi3_f16]=pi3-f16.gguf
  [pi3_q8_0]=pi3-q8_0.gguf
  [pi3x_f16]=pi3x-f16.gguf
  [pi3x_q8_0]=pi3x-q8_0.gguf
  [mapanything_f16]=mapanything-f16.gguf
  [mapanything_q8_0]=mapanything-q8_0.gguf
  [vggt_f16]=vggt-1b-f16.gguf
  [vggt_q8_0]=vggt-1b-q8_0.gguf
  [dust3r_f16]=dust3r-f16.gguf
  [dust3r_q8_0]=dust3r-q8_0.gguf
  [pi4_f16]=pi4-f16.gguf
  [pi4_q8_0]=pi4-q8_0.gguf
  [moge2_f16]=moge2-f16.gguf
  [moge2_q8_0]=moge2-q8_0.gguf
  [moge3_f16]=moge3-f16.gguf
  [moge3_q8_0]=moge3-q8_0.gguf
)
declare -A RES=([dust3r]=512 [vggt_omega]=512 [pi4]=512)
declare -A VIEWS=([moge2]=1 [moge3]=1)

run_one() { # $1=tree root $2=tag $3=arch $4=quant $5=backend
  local root=$1 tag=$2 arch=$3 q=$4 be=$5
  local gguf="${BASE}/models/gguf/${GGUF[${arch}_${q}]}"
  [[ -f "$gguf" ]] || { echo "  SKIP ${arch} ${q}: no gguf"; return 0; }
  local res=${RES[$arch]:-518}
  local s=${VIEWS[$arch]:-2}
  local frames=/tmp/frames${res}.bin
  [[ "$s" == "1" ]] && frames=/tmp/frames${res}_s1.bin
  local extra=(); [[ "$arch" == "pi4" ]] && extra+=(--tracking)
  local prefix="$OUT/${arch}_${q}_${be}_${tag}"
  if ! "$root/build-${be}/bin/vggt-cli" --model "$gguf" --bin "$frames" \
        --H "$res" --W "$res" --S "$s" "${extra[@]}" --out-prefix "$prefix" \
        > "$prefix.log" 2>&1; then
    echo "  FAIL ${arch} ${q} ${be} ${tag} (rc=$?)"; return 1
  fi
  return 0
}

for arch in $ARCHES; do
  for q in f16 q8_0; do
    for be in $BACKENDS; do
      echo "== ${arch} ${q} ${be} =="
      run_one "$BASE" base "$arch" "$q" "$be" || continue
      run_one "$CAND" cand "$arch" "$q" "$be" || continue
      # md5 compare every produced .bin
      same=1; detail=""
      for f in "$OUT/${arch}_${q}_${be}_base".*.bin; do
        b=$(basename "$f"); c="$OUT/${arch}_${q}_${be}_cand${b#${arch}_${q}_${be}_base}"
        if [[ ! -f "$c" ]]; then same=0; detail="$detail MISSING:${b}"; continue; fi
        if ! cmp -s "$f" "$c"; then same=0; detail="$detail DIFF:${b}"; fi
      done
      if [[ $same == 1 ]]; then echo "  IDENTICAL"; else echo "  DIFFERS:$detail"; fi
    done
  done
done
echo DONE
