#!/usr/bin/env bash
# cpu_fleet_ab.sh — same-session CPU-only f16 gate cells on BOTH ggml bases, to
# check that the 0.27.0 base does not break any other model's CPU path.
#
# BASE tree = the repo (0.24.0 + 13 patches), CAND tree = /tmp/mvr027 (0.27.0 +
# the same CPU-path patch content). Only the build-cpu CLI of each tree is used,
# so the two arms differ ONLY in the ggml base version. Arms alternate per arch.
set -uo pipefail

REPO=/home/asher/develop/code/dl/MultiViewRecon
CAND=/tmp/mvr027
OUT=/tmp/cpu_fleet_ab
mkdir -p "$OUT"
S=2
declare -A RES=([dust3r]=512 [vggt_omega]=512 [pi4]=512 [moge2]=518 [moge3]=518)
declare -A VIEWS=([moge2]=1 [moge3]=1)
declare -A REFS=([pi4]=/tmp/mapggml/ref/pi4_kart_trk [moge2]=/tmp/mapggml/ref/moge2 [moge3]=/tmp/mapggml/ref/moge3)
declare -A GGUF=(
  [vggt_omega_f16]=models/gguf/vggt-omega-1b-512-f16.gguf
  [pi3_f16]=models/gguf/pi3-f16.gguf
  [pi3x_f16]=models/gguf/pi3x-f16.gguf
  [mapanything_f16]=models/gguf/mapanything-f16.gguf
  [vggt_f16]=models/gguf/vggt-1b-f16.gguf
  [dust3r_f16]=models/gguf/dust3r-f16.gguf
  [pi4_f16]=models/gguf/pi4-f16.gguf
  [moge2_f16]=models/gguf/moge2-f16.gguf
  [moge3_f16]=models/gguf/moge3-f16.gguf
)
ARCHS="vggt_omega pi3 pi3x mapanything vggt dust3r pi4 moge2 moge3"

derive_s1() {
  python3 -c '
import sys, numpy as np
r = int(sys.argv[1]); n = 3 * r * r
a = np.fromfile(f"/tmp/frames{r}.bin", dtype=np.float32)
assert a.size == 2 * n
a[:n].tofile(f"/tmp/frames{r}_s1.bin")
' "$1"
}

one() {  # $1=arch $2=tree-root $3=label
  local arch="$1" root="$2" lbl="$3"
  local gguf="${GGUF[${arch}_f16]}"
  local res="${RES[$arch]:-518}" s="${VIEWS[$arch]:-$S}"
  local frames=/tmp/frames${res}.bin
  if [[ "$s" == "1" ]]; then
      frames=/tmp/frames${res}_s1.bin
      [[ -f "$frames" ]] || derive_s1 "$res"
  fi
  local extra=(); [[ "$arch" == "pi4" ]] && extra+=(--tracking)
  local out="${OUT}/${lbl}_${arch}"
  mkdir -p "$out"
  echo "########## $lbl $arch (res=$res S=$s) ##########"
  if ! (cd "$root" && ./build-cpu/bin/vggt-cli --model "$gguf" --bin "$frames" \
        --H "$res" --W "$res" --S "$s" "${extra[@]}" --out-prefix "$out" \
        >/dev/null 2>&1); then
      echo "  CLI FAILED"
      return 1
  fi
  (cd "$root" && python3 scripts/cmp_gate_matrix.py "$arch" "$out" f16 \
      "${REFS[$arch]:-}" "$s" "$res" "$res")
}

for arch in $ARCHS; do
  one "$arch" "$REPO" base
  one "$arch" "$CAND" cand
done
echo "ALL DONE ($(date '+%F %T'))"
