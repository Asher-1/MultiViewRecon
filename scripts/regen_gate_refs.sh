#!/usr/bin/env bash
# Regenerate the gate-matrix torch reference caches wiped by /tmp cleanup
# (p9b full-fleet regression, 2026-11-23). CPU system torch (2.13.0+cpu) —
# the spy scripts auto-fall back to CPU; the launcher gate has historically
# passed with CPU-generated refs. Frames MUST match e2e_gate_matrix.sh:
# N-view families /tmp/frames518.bin, dust3r/omega /tmp/frames512.bin,
# moge2 / moge3 /tmp/frames518_s1.bin (view 0 of /tmp/frames518.bin — derived
# here exactly the way the matrix derives it).
# mapanything additionally needs the dinov2 hub REPO cached at
# ~/.cache/torch/hub/facebookresearch_dinov2_main (git clone --depth 1
# https://github.com/facebookresearch/dinov2; the spy forces
# pretrained=False — the HF checkpoint carries every encoder weight).
#
# MAPGGML_REF_DEVICE=cuda (added 2026-12-09) generates a SECOND set of references
# under `<dir>_cuda` with the CUDA torch and leaves the historical CPU refs
# untouched, so the CUDA-fp32 reference — the one that actually answers "is cpp
# aligned with official pytorch-CUDA" — is reproducible instead of a one-off
# hand-run in /tmp. Why both are kept:
#
#   * the CPU refs are what every shipped gate log was produced against, so
#     replacing them would silently re-baseline the whole fleet;
#   * but CPU-vs-CUDA torch disagree by more than the cpp error on some outputs.
#     moge3 f16 intrinsics fx: cpp vs CPU ref 0.000846, cpp vs CUDA ref 0.000943
#     (the CUDA ref's fx is 1.05e-4 LARGER, i.e. the CPU ref happens to sit
#     closer to cpp). Both PASS under the same 0.0015 threshold, but the CUDA
#     ref leaves 37% headroom instead of 44%, so quoting only the CPU-ref cell
#     overstates the margin. See RESULTS.md §14.4g.
#
#   MAPGGML_REF_DEVICE=cuda bash scripts/regen_gate_refs.sh
#   # then gate against it, e.g.
#   python3 scripts/cmp_gate_matrix.py moge3 <prefix> f16 \
#       /tmp/mapggml/ref/moge3_cuda 1 518 518
#
# The CUDA refs MUST be fp32: spy_torch_moge{2,3}.py import
# third_party/mapanything-src, whose import sets matmul.allow_tf32 / 
# float32_matmul_precision PROCESS-WIDE (worth 1.2376x, RESULTS.md §14.4e).
# scripts/pin_fp32.py pins that off and prints when it does.
set -uo pipefail
cd "$(dirname "$0")/.."
# mapanything lives in the third_party/mapanything-src submodule (the launcher
# uses "." for the same purpose), pinned pristine upstream like the other
# model submodules.
export PYTHONPATH="$PWD/third_party/mapanything-src${MAPGGML_PYTHONPATH:+:$MAPGGML_PYTHONPATH}"
log() { echo "== $* =="; }

if [[ "${MAPGGML_REF_DEVICE:-cpu}" == "cuda" ]]; then
  PY="${MAPGGML_PYTHON:-$HOME/.venvs/moge-cuda/bin/python3}"
  [[ -x "$PY" ]] || { echo "MAPGGML_REF_DEVICE=cuda but no CUDA torch at $PY"; exit 1; }
  SUF="_cuda"
  echo "CUDA refs: interpreter=$PY suffix=$SUF (CPU refs untouched)"
else
  PY=python3
  SUF=""
fi

log "pi3 (${PY##*/})"
"$PY" scripts/spy_torch_pi3.py /tmp/frames518.bin 518 518 2 "/tmp/pi3_spy2${SUF}" \
  > "/tmp/regen_pi3${SUF}.log" 2>&1 && echo PI3_OK || echo PI3_FAIL

log "mapanything"
"$PY" scripts/spy_torch_mapanything.py /tmp/frames518.bin 518 518 2 "/tmp/ma_spy${SUF}" \
  > "/tmp/regen_ma${SUF}.log" 2>&1 && echo MA_OK || echo MA_FAIL

log "vggt1b"
"$PY" scripts/dump_torch_vggt.py /tmp/frames518.bin 518 518 2 "/tmp/vggt1b_torch${SUF}" \
  > "/tmp/regen_vggt${SUF}.log" 2>&1 && echo VGGT_OK || echo VGGT_FAIL

log "dust3r"
"$PY" scripts/spy_torch_dust3r.py /tmp/frames512.bin 512 512 2 "/tmp/mapggml/ref/dust3r${SUF}" \
  > "/tmp/regen_dust3r${SUF}.log" 2>&1 && echo DUST3R_OK || echo DUST3R_FAIL

log "omega"
"$PY" scripts/dump_torch_stages.py models/pytorch/vggt-omega/vggt_omega_1b_512.pt \
  /tmp/frames512.bin 512 512 2 "/tmp/vggt_stages_512${SUF}" \
  > "/tmp/regen_omega${SUF}.log" 2>&1 && echo OMEGA_OK || echo OMEGA_FAIL

log moge2
python3 -c '
import numpy as np
r = 518; n = 3 * r * r
a = np.fromfile("/tmp/frames518.bin", dtype=np.float32)
assert a.size == 2 * n, a.size
a[:n].tofile("/tmp/frames518_s1.bin")
' && "$PY" scripts/spy_torch_moge2.py /tmp/frames518_s1.bin 518 518 1 \
  "/tmp/mapggml/ref/moge2${SUF}" > "/tmp/regen_moge2${SUF}.log" 2>&1 \
  && echo MOGE2_OK || echo MOGE2_FAIL

log moge3
"$PY" scripts/spy_torch_moge3.py /tmp/frames518_s1.bin 518 518 1 \
  "/tmp/mapggml/ref/moge3${SUF}" > "/tmp/regen_moge3${SUF}.log" 2>&1 \
  && echo MOGE3_OK || echo MOGE3_FAIL

# MoGe-3 refiner reference (the shipped tier: 3 refinement steps). This
# CANNOT run on the CPU system torch: the real moge/model/v3.py refiner is a
# flex_gemm (Triton, CUDA) graph. Use the CUDA interpreter with flex_gemm
# regardless of MAPGGML_REF_DEVICE; spy_torch_moge3_refiner.py applies the
# Triton reverse-cumprod shim and writes refiner_meta.json, which switches on
# the per-step refiner rows in cmp_gate_matrix.py. e2e_gate_matrix.sh points
# REFS[moge3] at this directory.
REFPY="${MAPGGML_MOGE_PY:-${MAPGGML_PYTHON:-$HOME/.venvs/moge-cuda/bin/python3}}"
if [[ -x "$REFPY" ]]; then
  log "moge3 refiner (3 steps, flex_gemm CUDA)"
  PYTHONPATH="$PWD/third_party/moge-src:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}" \
    "$REFPY" scripts/spy_torch_moge3_refiner.py /tmp/frames518_s1.bin 518 518 1 \
    "/tmp/mapggml/ref/moge3_refin3${SUF}" 3 \
    > "/tmp/regen_moge3_refin3${SUF}.log" 2>&1 \
    && echo MOGE3_REFIN3_OK || echo MOGE3_REFIN3_FAIL
else
  echo MOGE3_REFIN3_SKIP "(no CUDA torch+flex_gemm interpreter at $REFPY)"
fi
echo "REGEN_DONE (device=${MAPGGML_REF_DEVICE:-cpu} suffix='${SUF}')"
# A CUDA run writes the refs but does NOT re-gate anything. Gate against them
# explicitly, e.g. for moge3:
#   build-cuda/bin/vggt-cli --model models/gguf/moge3-f16.gguf \
#     --bin /tmp/frames518_s1.bin --H 518 --W 518 --S 1 --out-prefix /tmp/g/cell
#   python3 scripts/cmp_gate_matrix.py moge3 /tmp/g/cell f16 \
#     /tmp/mapggml/ref/moge3_cuda 1 518 518
# Use a UNIQUE --out-prefix per cell: e2e_gate_matrix.sh writes every cell to
# the same prefix, and two same-sized dumps from different models/quant silently
# compare as if they were one (AGENTS.md pitfall #52).