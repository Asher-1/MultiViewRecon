#!/usr/bin/env python3
"""Refiner-aware MoGe-3 reference: per-step `out_logz` + the refined outputs.

WHY THIS FILE EXISTS (MoGe-3_EVALUATION.md Q7, RESULTS.md 14.7)
---------------------------------------------------------------
The Stage-A spy (`spy_torch_moge3.py`) runs the VENDORED v2 module at
`refine_steps=0`, so it cannot produce a single number that depends on the
refiner. Q7 measured what that costs: in `cmp_gate_matrix.py`'s own metric a
cpp arm at `refine_steps=0` against a torch ref at `refine_steps=1` reads
`points` med_rel 0.007125 against a gate of 0.0105 -- it **would PASS**, and so
would one step against three (0.006806). The refiner residual is only ~1.5% of
log-depth (`out_logz` absmean 1.026e-02 vs `logz` absmean 0.677), which is why
the end-to-end rows have almost no power over it.

Stage B therefore needs a metric whose effect size is 100% refiner. The natural
one is `out_logz` itself, dumped from BOTH sides; this script is the torch
side, and `cmp_gate_matrix.py`'s moge3 branch grows the matching rows.

USAGE (flex_gemm is a Triton extension, so this needs the CUDA interpreter):
  PYTHONPATH=/tmp/flexgemm $HOME/.venvs/moge-cuda/bin/python3 \
    scripts/spy_torch_moge3_refiner.py /tmp/frames518_s1.bin 518 518 1 \
    /tmp/mapggml/ref/moge3_ref1 1

  argv: <frames.bin> <H> <W> <S> <out_dir> [refine_steps=1] [num_tokens]
  S >= 1 is supported (monocular batch; per-step dumps carry the full S axis).

WHAT IS DUMPED
--------------
Per refinement step k = 1..N, at the POINTS-HEAD resolution (Hp, Wp) -- i.e.
BEFORE the output resize to the input H x W, which is where the refiner lives:

  logz_in_step{k}.bin       (S,Hp,Wp)  logz fed into step k
  out_logz_step{k}.bin      (S,Hp,Wp)  the Sparse3DUNet residual
  logz_refined_step{k}.bin  (S,Hp,Wp)  logz_in + out_logz (== next step's input)

Plus the end-to-end contract at refine_steps=N, byte-for-byte the same file
names and layouts as `spy_torch_moge3.py` writes, so the EXISTING gate rows can
be pointed at this directory unchanged:

  local_points.bin (S,H,W,3) | depth.bin (S,H,W) | mask.bin (S,H,W)
  normal.bin (S,H,W,3) | intrinsics.bin (S,3,3) | scale.bin (1,)
  focal.bin / shift.bin (host-side solver internals, debug only)

and `refiner_meta.json` carrying the step count, the head geometry and the
per-step active-set size / z extent, which is what the gate uses to decide
whether a cpp arm ran the same number of steps.

LAYOUT CONTRACT (numpy C-order last axis is fastest <=> ggml ne[0] is fastest)
-----------------------------------------------------------------------------
`(S,Hp,Wp)` here is numpy C-order over (batch, row, col). The refiner's voxel
order is `torch.stack([batch, i, j, z_idx], -1).reshape(-1, 4)` with `i` the
ROW index, so `feats.reshape(S, Hp, Wp)` recovers (batch, row, col) directly --
no permutation. A cpp builder that stores `{Wp, Hp, 1, S}` (ggml ne0 = column)
must write its dump as numpy (S, Hp, Wp) to match.

REFERENCE SEMANTICS
-------------------
The REAL `moge/model/v3.py` with the refiner enabled, constructed from the same
`models/pytorch/moge3/model.pt` the converter consumes, fp32 (`use_fp16=False`)
and with BOTH TF32 knobs off:
  * torch matmul TF32   -- `scripts/pin_fp32.py`
  * flex_gemm's `SPCONV_ALLOW_TF32` -- forced False here
The second one matters: MoGe-3_EVALUATION.md measured `default` vs
`SPCONV_ALLOW_TF32=False` at rel(mean) 3.79e-05 on the refiner output, so a
reference that leaves it on would gate Stage B against a TF32 refiner.

The flex_gemm neighbor-map shim (`scripts/moge_flexgemm_shim.py`) MUST be
imported before the first kernel launch: on Triton 3.2.0 `tl.cumprod(...,
reverse=True)` broadcasts the total product into every lane, which collapses
the refiner's 27 submanifold taps into 3 and made every earlier refiner number
describe a 3-tap convolution. The shim self-checks and raises rather than run
against a wrong neighbor map; `MOGE_FLEXGEMM_SHIM=0` is the control arm and is
recorded in `refiner_meta.json`.
"""
import json
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

# flex_gemm is not installed; it lives in a checkout that must be on PYTHONPATH.
# Fail loudly instead of importing moge.model.v3 and discovering it in a
# Triton kernel launch.
try:
    import flex_gemm  # noqa: F401
    import flex_gemm.config as fgcfg
except ImportError as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        "flex_gemm is not importable ("
        f"{exc}). This reference needs the CUDA interpreter and the flex_gemm "
        "checkout on PYTHONPATH, e.g.\n"
        "  PYTHONPATH=/tmp/flexgemm $HOME/.venvs/moge-cuda/bin/python3 "
        "scripts/spy_torch_moge3_refiner.py ..."
    )

# MUST precede the first flex_gemm kernel launch, and Triton's in-process cache
# is keyed on the kernel source, so a late import is a silent no-op.
SHIM = os.environ.get("MOGE_FLEXGEMM_SHIM", "1") != "0"
if SHIM:
    import moge_flexgemm_shim  # noqa: E402,F401  (side-effect import)

from pin_fp32 import pin_fp32  # noqa: E402

pin_fp32("spy_torch_moge3_refiner: the refiner gate reference must be fp32")
# flex_gemm's own TF32 switch: default True. See the module docstring.
fgcfg.SPCONV_ALLOW_TF32 = False

sys.path.insert(0, str(REPO / "third_party" / "moge-src"))
from moge.model.v3 import MoGeModel  # noqa: E402
from moge.utils.geometry_torch import recover_focal_shift  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"

frames_bin, H, W, S, out_dir = (sys.argv[1], int(sys.argv[2]), int(sys.argv[3]),
                                int(sys.argv[4]), sys.argv[5])
STEPS = int(sys.argv[6]) if len(sys.argv) > 6 else 1
NUM_TOKENS = int(sys.argv[7]) if len(sys.argv) > 7 else None
assert S >= 1, f"MoGe-3 batch must be >= 1, got {S}"
assert STEPS >= 1, ("this reference exists to dump the refiner residual; "
                    f"refine_steps must be >= 1, got {STEPS} "
                    "(use spy_torch_moge3.py for the Stage-A steps=0 ref)")
outdir = Path(out_dir)
outdir.mkdir(parents=True, exist_ok=True)

manifest = []


def save(name, arr):
    arr = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
    arr.tofile(outdir / f"{name}.bin")
    md5 = hashlib.md5((outdir / f"{name}.bin").read_bytes()).hexdigest()[:10]
    manifest.append(f"{name} {arr.shape} {md5}")
    print(f"  {name} {arr.shape} {md5}", flush=True)


frames = np.fromfile(frames_bin, dtype=np.float32).reshape(S, 3, H, W)
image = torch.from_numpy(frames).to(DEV).float()

# The v3 checkpoint's model_config carries the refiner; construct explicitly
# (as probe_moge3_refiner.py does) rather than through from_pretrained, and
# require a FULL state_dict match -- a silently missing refiner tensor would
# produce a reference that is wrong in exactly the place this file exists to
# measure.
ckpt_path = REPO / "models" / "pytorch" / "moge3" / "model.pt"
ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
model = MoGeModel(**ckpt["model_config"]).to(DEV).eval()
missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
assert not missing, f"checkpoint is missing weights the model needs: {missing}"
assert not unexpected, f"unexpected keys (refiner tier incomplete?): {unexpected}"
assert hasattr(model, "refiner"), "model has no refiner: refine_steps>=1 impossible"
print(f"loaded {ckpt_path.name}: refiner_depth_resolution="
      f"{model.refiner_depth_resolution}, refine_steps={STEPS}, shim={SHIM}, "
      f"SPCONV_ALLOW_TF32={fgcfg.SPCONV_ALLOW_TF32}")

# ---- instrument the OFFICIAL control flow, not module names (pitfall #14) ----
# `_refine_logz` is the single place the residual is applied:
#     out_logz = refiner(...).float().squeeze(-1).reshape(B, H, W)
#     refined_logz = logz + out_logz
# Wrapping it captures logz_in and refined_logz for EVERY step (including the
# last, which no later voxelization would reveal); a forward hook on
# `model.refiner` captures the residual itself plus the sparse shape.
steps = []


def _refine_logz(self, point_coord, encoder_feature):
    # Append BEFORE calling through: the refiner forward hook fires inside
    # _orig_refine and fills in the residual / sparse shape on steps[-1].
    rec = dict(logz_in=point_coord[..., 2].detach().float().clone())
    steps.append(rec)
    refined = _orig_refine(self, point_coord, encoder_feature)
    rec["refined"] = refined.detach().float().clone()
    return refined


_orig_refine = MoGeModel._refine_logz
MoGeModel._refine_logz = _refine_logz


def _refiner_hook(mod, inp, out):
    feats, coords, shape, _enc = inp
    b, hp, wp = int(shape[0]), int(shape[1]), int(shape[2])
    assert out.shape[-1] == 1, f"refiner out_channels must be 1, got {out.shape}"
    steps[-1].update(
        out_logz=out.detach().float().squeeze(-1).reshape(b, hp, wp).clone(),
        hp=hp, wp=wp, M=int(coords.shape[0]), z_extent=int(shape[3]),
        zmin=int(coords[:, 3].min()), zmax=int(coords[:, 3].max()))


model.refiner.register_forward_hook(_refiner_hook)

num_tokens = NUM_TOKENS if NUM_TOKENS is not None else (H // 14) * (W // 14)
with torch.no_grad():
    out = model.infer(image, num_tokens=num_tokens, resolution_level=9,
                      force_projection=True, apply_mask=False,
                      refine_steps=STEPS, use_fp16=False)

assert len(steps) == STEPS, (
    f"expected {STEPS} refiner calls, captured {len(steps)} -- the hook is on "
    "the wrong site or forward() ran the loop a different number of times")

# ---- per-step dumps + the reference's own self-consistency check ----
# refined == logz_in + out_logz must hold for EVERY step. This is the check
# that a wrong hook site cannot survive (pitfall #15: a reference that
# disagrees with itself is a reference bug, not a model bug).
meta_steps = []
hp = wp = 0
for k, st in enumerate(steps, start=1):
    hp, wp = st["hp"], st["wp"]
    resid = st["out_logz"]
    recon = st["logz_in"] + resid
    err = float((recon - st["refined"]).abs().max())
    assert err <= 1e-6, (
        f"step {k}: logz_in + out_logz != refined_logz (max|d| = {err:.3e}) -- "
        "the refiner hook and the _refine_logz wrapper disagree, so one of "
        "them is not measuring what the official forward computes")
    save(f"logz_in_step{k}", st["logz_in"].cpu().numpy())
    save(f"out_logz_step{k}", resid.cpu().numpy())
    save(f"logz_refined_step{k}", st["refined"].cpu().numpy())
    meta_steps.append(dict(
        step=k, M=st["M"], z_extent=st["z_extent"], zmin=st["zmin"],
        zmax=st["zmax"],
        logz_in_absmean=float(st["logz_in"].abs().mean()),
        out_logz_absmean=float(resid.abs().mean()),
        out_logz_absmax=float(resid.abs().max()),
        residual_identity_maxabs=err))
    print(f"  step {k}: M={st['M']} z_extent={st['z_extent']} "
          f"logz_in absmean {float(st['logz_in'].abs().mean()):.6f} "
          f"out_logz absmean {float(resid.abs().mean()):.6e} "
          f"(identity max|d| {err:.2e})", flush=True)

# ---- end-to-end contract at refine_steps=STEPS ----
save("local_points", out["points"].cpu().numpy())        # (S,H,W,3)
save("depth", out["depth"].cpu().numpy())                # (S,H,W)
save("mask", out["mask"].cpu().numpy().astype(np.float32))

# Same convention as spy_torch_moge3.py: the official infer() zeroes the normal
# outside mask_binary only under apply_mask=True (which would also turn
# points/depth into inf), so the masked normal is produced explicitly from
# forward()'s L2-normalized normal and infer()'s mask_binary.
MoGeModel._refine_logz = _orig_refine          # stop recording; keep it cheap
with torch.no_grad():
    fwd = model.forward(image, num_tokens=num_tokens, refine_steps=STEPS)
mask_b = out["mask"] > 0.5
normal = torch.where(mask_b[..., None], fwd["normal"],
                     torch.zeros_like(fwd["normal"]))
save("normal", normal.cpu().numpy())                     # (S,H,W,3)
save("intrinsics", out["intrinsics"].cpu().numpy())      # (S,3,3)
# v3's infer() does NOT return metric_scale (it only folds it into points /
# depth); forward() does, as scale_head(cls_token).squeeze(1).exp() -- the same
# quantity spy_torch_moge3.py dumps through a scale_head hook.
save("scale", np.asarray(fwd["metric_scale"].detach().float().cpu(),
                      dtype=np.float32).reshape(-1))

# host-side solver internals (not part of the gate).
with torch.no_grad():
    pts_raw = model.forward(image, num_tokens=num_tokens, refine_steps=STEPS)
    mask_raw = pts_raw["mask"] > 0.5
    focal, shift = recover_focal_shift(pts_raw["points"].float(), mask_raw)
save("focal", focal.reshape(-1).cpu().numpy())
save("shift", shift.reshape(-1).cpu().numpy())

(outdir / "refiner_meta.json").write_text(json.dumps(dict(
    refine_steps=STEPS, hp=hp, wp=wp, num_tokens=num_tokens,
    H=H, W=W, S=S, device=DEV,
    shim=SHIM, spconv_allow_tf32=bool(fgcfg.SPCONV_ALLOW_TF32),
    refiner_depth_resolution=float(model.refiner_depth_resolution),
    steps=meta_steps), indent=2) + "\n")
(outdir / "manifest.txt").write_text("\n".join(manifest) + "\n")
print(f"wrote {len(manifest)} dumps + refiner_meta.json to {outdir}")
