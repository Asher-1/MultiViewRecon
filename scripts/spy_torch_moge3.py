#!/usr/bin/env python3
"""Dump MoGe-3 (Ruicheng/moge-3-vitl) stage tensors + final outputs for parity
debugging against the C++ MoGe3Impl builder.

Usage:
  python3 scripts/spy_torch_moge3.py <frames.bin> <H> <W> <S> <out_dir> [num_tokens]

frames.bin holds f32 in [0,1], torch (S,3,H,W) order -- the same funnel contract
every other spy uses. S >= 1 (MoGe-3 is monocular; the runtime supports batch
S>=1 and the spy dumps the full S axis for the final outputs while the stage
taps dump batch 0). The optional
num_tokens overrides the default (H//14)*(W//14).

WHY THE REFERENCE IS THE VENDORED v2 MODULE, NOT moge-src's v3.py: v3.py
imports `flex_gemm` (Triton) at module scope through
`moge/model/modules/sparse_unet.py`, which is irrelevant at refine_steps=0 and
unavailable on macOS. The vendored
`mapanything/models/external/moge/models/v2.py` builds every module v3
inherits, and the two forwards are equivalent at refine_steps=0:

  v2:  points_head(feat)[-1] -> F.interpolate -> permute -> _remap_points
  v3:  points_head(feat)[-1] -> permute -> .float() -> resize -> _remap_points
  F.interpolate is per-channel, so permuting before or after it is immaterial,
  and v3's extra `.float()` is a no-op in this fp32 reference. The normal head
  follows the same sequence in both (resize, permute, F.normalize).

The one real difference is the CONSTRUCTOR: v3 passes `remap_output='exp'` to
MoGeModelV2 unconditionally and does not accept the argument itself (it lands
in `**deprecated_kwargs`), which is why the v3 checkpoint's `model_config` has
NO `remap_output` key. The ref must therefore construct the model explicitly
rather than call `from_pretrained`, or it would silently run v2's 'linear'.

Reference semantics (gate refs are produced with use_fp16=False, i.e. fp32):
  model.infer(image, num_tokens=(H//14)*(W//14), apply_mask=False,
              force_projection=True, use_fp16=False)
plus the masked normal, which the official infer() only produces under
apply_mask=True -- see the note at the normal dump below.

LAYOUT CONTRACT (numpy C-order last axis is fastest <=> ggml ne[0] is fastest):
  cpp file                     | torch tensor      | numpy written
  -----------------------------+-------------------+--------------------------
  cpp_tap{i}.bin   {C,P,1}     | (B,P,C) patch tok | (P,C)
  cpp_encproj.bin  {Wp,Hp,Do,1}| (B,Do,Hp,Wp)      | (Hp,Wp,Do)
  cpp_neck{l}.bin  {w,h,C,1}   | (B,C,h,w)         | (h,w,C)
  cpp_phead_raw.bin{w,h,3,1}   | (B,3,h,w)         | (h,w,3)
  cpp_mhead_raw.bin{w,h,1,1}   | (B,1,h,w)         | (h,w,1)
  cpp_nhead_raw.bin{w,h,3,1}   | (B,3,h,w)         | (h,w,3)
  <prefix>.local_points.bin    | (S,H,W,3)         | (S,H,W,3)   (= (H,W,3) S=1)
  <prefix>.depth.bin           | (S,H,W)           | (S,H,W)
  <prefix>.mask.bin            | (S,H,W)           | (S,H,W)     binary 0/1
  <prefix>.normal.bin          | (S,H,W,3)         | (S,H,W,3)   L2-normalized
  <prefix>.intrinsics.bin      | (S,3,3)           | (S,3,3)     normalized
  <prefix>.scale.bin           | scalar            | (1,)
  extra (host-side solver): focal.bin / shift.bin -- scalar debug dumps.

The vendored wrapper under mapanything/models/external/moge is the reference
implementation for the gate; it loads the SAME HF checkpoint the converter
consumes, so the weights are bit-identical on both sides.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "third_party" / "mapanything-src"))
from mapanything.models.external.moge.models.v2 import MoGeModel  # noqa: E402

# The mapanything import above flips matmul.allow_tf32 True and
# float32_matmul_precision to "high" PROCESS-WIDE. The cpp side runs true fp32 and
# this file IS the gate reference, so leaving TF32 on would gate moge3 against a
# reference that is not the official fp32 one. Measured 2026-12-09: TF32 is worth
# 1.2376x on speed and shifts the reference by points max_rel 1.198e-02 /
# normal max_rel 8.559e+01 against moge-src fp32. With TF32 pinned off, the
# vendored copy is BIT-EXACT to moge-src on intrinsics/depth/normal and
# points max_rel 6.389e-05. See scripts/pin_fp32.py.
sys.path.insert(0, str(REPO / "scripts"))
from pin_fp32 import pin_fp32  # noqa: E402
pin_fp32("spy_torch_moge3: gate reference must be fp32")

frames_bin, H, W, S, out_dir = (sys.argv[1], int(sys.argv[2]), int(sys.argv[3]),
                                int(sys.argv[4]), sys.argv[5])
NUM_TOKENS = int(sys.argv[6]) if len(sys.argv) > 6 else None
assert S >= 1, f"MoGe-3 batch must be >= 1, got {S}"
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

# Construct explicitly: the v3 checkpoint's model_config carries NO
# remap_output (v3 hard-codes 'exp' and does not accept the argument), and its
# refiner blocks are v3-only and unused at refine_steps=0.
ckpt_path = REPO / "models/pytorch/moge3/model.pt"
ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
mc = dict(ckpt["model_config"])
mc.pop("refiner", None)
mc.pop("refiner_depth_resolution", None)
mc["remap_output"] = "exp"
model = MoGeModel(**mc)
missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
assert not missing, f"checkpoint is missing weights the model needs: {missing}"
# Everything unexpected must be refiner.* -- the Stage-A drop set. Anything
# else would mean the converter dropped a tensor the graph actually uses.
assert all(k.startswith("refiner.") for k in unexpected), \
    f"unexpected non-refiner keys: {[k for k in unexpected if not k.startswith('refiner.')]}"
print(f"loaded {ckpt_path.name}: {len(unexpected)} refiner.* keys ignored "
      f"(Stage A: refine_steps=0)")
model = model.eval().to(DEV).float()

# ---- stage hooks (leaf modules; every tapped module runs exactly once, so
# no shared-module counter is needed) ----
taps = {}
hooks = []
tap_inputs = {}


def hook_output(name, pick=None):
    def fn(mod, inp, out):
        taps[name] = pick(out) if pick else out
    return fn


def hook_input(name):
    def fn(mod, inp):
        tap_inputs[name] = inp[0]
    return fn


for i, proj in enumerate(model.encoder.output_projections):
    hooks.append(proj.register_forward_pre_hook(hook_input(f"tap{i}")))
# get_intermediate_layers(norm=True) applies backbone.norm once per tap, so
# the norm module is the tap site (a shared module -> counter list; calling
# backbone.get_intermediate_layers directly would NOT fire a forward hook).
norm_outs = []
hooks.append(model.encoder.backbone.norm.register_forward_hook(
    lambda mod, inp, out: norm_outs.append(out)))    # (B, 1+P, C) per tap
hooks.append(model.encoder.register_forward_hook(
    hook_output("encproj", lambda o: o[0])))           # (B, dim_out, Hp, Wp)
hooks.append(model.neck.register_forward_hook(
    hook_output("neck", lambda o: list(o))))           # list of 5 (B,C,h,w)
hooks.append(model.points_head.register_forward_hook(
    hook_output("phead", lambda o: list(o))))
hooks.append(model.mask_head.register_forward_hook(
    hook_output("mhead", lambda o: list(o))))
hooks.append(model.normal_head.register_forward_hook(
    hook_output("nhead", lambda o: list(o))))
hooks.append(model.scale_head.register_forward_hook(
    hook_output("shead", lambda o: o)))

num_tokens = NUM_TOKENS if NUM_TOKENS is not None else (H // 14) * (W // 14)
with torch.no_grad():
    out = model.infer(image, num_tokens=num_tokens, resolution_level=9,
                      force_projection=True, apply_mask=False, use_fp16=False)

# ---- stage dumps (numpy layouts per the docstring table) ----
# taps = the norm outputs' patch rows (get_intermediate_layers drops the cls
# row and any register tokens: dinov2_vitl14 has none).
for i in range(len(model.encoder.output_projections)):
    save(f"tap{i}", norm_outs[i][0][1:].cpu().numpy())   # (P, C)
save("encproj", taps["encproj"][0].permute(1, 2, 0).cpu().numpy())
for l, f in enumerate(taps["neck"]):
    save(f"neck{l}", f[0].permute(1, 2, 0).cpu().numpy())
save("phead_raw", taps["phead"][-1][0].permute(1, 2, 0).cpu().numpy())
save("mhead_raw", taps["mhead"][-1][0].permute(1, 2, 0).cpu().numpy())
save("nhead_raw", taps["nhead"][-1][0].permute(1, 2, 0).cpu().numpy())
save("shead", taps["shead"].reshape(-1).cpu().numpy())

# ---- final outputs (the gate contract) ----
save("local_points", out["points"].cpu().numpy())        # (S,H,W,3)
save("depth", out["depth"].cpu().numpy())                # (S,H,W)
save("mask", out["mask"].cpu().numpy().astype(np.float32))

# The official infer() zeroes the normal outside mask_binary ONLY under
# apply_mask=True, which would also turn points/depth into inf and make them
# incomparable to the C++ outputs (the builder never masks those). So the
# masked normal is produced here explicitly from forward()'s already
# L2-normalized normal and infer()'s mask_binary -- which at apply_mask=False
# still carries the `points[...,2] > 0` gate the C++ strict_mask_gate() applies.
with torch.no_grad():
    fwd = model.forward(image, num_tokens=num_tokens)
mask_b = out["mask"] > 0.5
normal = torch.where(mask_b[..., None], fwd["normal"],
                     torch.zeros_like(fwd["normal"]))
save("normal", normal.cpu().numpy())                     # (S,H,W,3)
save("intrinsics", out["intrinsics"].cpu().numpy())      # (S,3,3)

# host-side solver internals (not part of the gate, useful when focal/shift
# disagree): recompute them the same way the official infer does.
from mapanything.models.external.moge.models.utils import (  # noqa: E402
    recover_focal_shift,
)
with torch.no_grad():
    pts_raw = model.forward(image, num_tokens=num_tokens)
    mask_raw = pts_raw["mask"] > 0.5
    focal, shift = recover_focal_shift(pts_raw["points"].float(), mask_raw)
save("focal", focal.reshape(-1).cpu().numpy())
save("shift", shift.reshape(-1).cpu().numpy())
save("scale", np.asarray(torch.exp(taps["shead"].reshape(S, -1)[:, 0]).cpu(),
                      dtype=np.float32))

(outdir / "manifest.txt").write_text("\n".join(manifest) + "\n")
print(f"wrote {len(manifest)} dumps to {outdir}")
