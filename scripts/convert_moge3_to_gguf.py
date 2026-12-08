#!/usr/bin/env python3
"""Convert the MoGe-3 checkpoint (Ruicheng/moge-3-vitl, model.pt) to GGUF for
the mapggml C++ runtime.

MoGe-3 = "MoGe-3" (Wang et al., 2026): MoGeModelV2 plus a Sparse3DUNet depth
refiner that re-voxelizes the point map every step. Upstream
`moge/model/v3.py` is `class MoGeModel(MoGeModelV2)` and overrides `forward`
only to insert the refine loop, so with `refine_steps=0` the graph is exactly
MoGe-2's -- plus the NORMAL head that `moge-2-vitl` does not carry.

THIS CONVERTER SHIPS THE STAGE-A TIER (refine_steps=0). The `refiner.*`
weights are therefore DROPPED (counted in the summary), not converted, and
`moge3.refine_steps` is written as 0 so the C++ builder can refuse to pretend
otherwise. See MoGe-3_EVALUATION.md for the stage B/C path and the five
unverified items that gate it.

Why the reference for Stage A is the vendored v2 module, not v3.py: v3.py
imports `flex_gemm` (Triton) at module scope through
`moge/model/modules/sparse_unet.py`, which is irrelevant at refine_steps=0 and
unavailable on macOS. The vendored `mapanything/models/external/moge/models/
v2.py` builds every module v3 inherits, and its `forward` is equivalent:

  v2:  points_head(feat)[-1] -> F.interpolate -> permute -> _remap_points
  v3:  points_head(feat)[-1] -> permute -> .float() -> resize -> _remap_points
       (v3's `resize(..., channel_last=True)` movedims BHW3->B3HW, interpolates
        and movedims back; F.interpolate is per-channel, so the permute order
        is immaterial, and the `.float()` is a no-op in an fp32 reference)
  normal: v2 interpolates then permutes then normalizes, v3 resizes then
       permutes then normalizes -- the same sequence.
The one real difference is the constructor: v3 hard-codes `remap_output='exp'`
and does NOT accept the argument (it falls into `**deprecated_kwargs`), which
is why the v3 checkpoint's `model_config` has NO `remap_output` key at all.

Key mapping (torch -> mapggml GGUF) -- identical to convert_moge2_to_gguf.py:
  encoder.backbone.*           -> bb.*
  encoder.output_projections.N -> encproj.N
  neck.*                       -> neck.*
  points_head.*                -> phead.*
  mask_head.*                  -> mhead.*
  normal_head.*                -> nhead.*    (PRESENT here, absent in moge-2)
  scale_head.*                 -> shead.*

Dropped (counted): encoder.image_mean / encoder.image_std (written into the
metadata instead), encoder.backbone.mask_token (MAE training only), and every
`refiner.*` tensor (Stage A).

Coercion / quantization rules are inherited verbatim from the moge2 converter
(2-D Linear weights follow the outtype; conv kernels, norms, tokens and
pos_embed stay f32), because both checkpoints share one architecture.

Usage:
  python3 scripts/convert_moge3_to_gguf.py \
      models/pytorch/moge3/model.pt models/gguf/moge3-f16.gguf --outtype f16
"""
import argparse
import re
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFWriter

# Every layout/quantization helper is shared with the moge2 converter on
# purpose: both checkpoints are the same architecture, so a second copy of the
# QTYPE drift guard or the im2col/GEMM layout contract would only be a second
# thing to keep in sync.
from convert_moge2_to_gguf import (  # noqa: F401
    FILE_TYPE,
    NORM_ENUM,
    QTYPES,
    RESAMPLER_ENUM,
    _stack_meta as _stack_meta_moge2,
    is_linear_weight,
    load_ggml_lib,
    quantize_k,
)

ARCH = "moge3"

_PREFIX_MAP = [
    ("encoder.backbone.", "bb."),
    ("encoder.output_projections.", "encproj."),
    ("points_head.", "phead."),
    ("mask_head.", "mhead."),
    ("normal_head.", "nhead."),
    ("scale_head.", "shead."),
    ("neck.", "neck."),
]

_DROP = ("encoder.image_mean", "encoder.image_std",
         "encoder.backbone.mask_token")

# Stage A: the refiner is not converted. Matched as a PREFIX, and counted, so
# a future stage-B converter can diff the dropped set against the checkpoint.
_DROP_PREFIX = ("refiner.",)

# v3's __init__ passes remap_output='exp' to MoGeModelV2 unconditionally and
# does not accept the argument itself, so the v3 model_config carries NO
# remap_output key (verified on Ruicheng/moge-3-vitl). Reading
# mc["remap_output"] would KeyError, and defaulting to v2's 'linear' would
# silently ship the wrong point map -- hard-code what the model actually does.
REMAP_OUTPUT = "exp"


def rename_key(k: str) -> str:
    for a, b in _PREFIX_MAP:
        if k.startswith(a):
            return b + k[len(a):]
    return k


def stack_meta(mc: dict, name: str, out: dict) -> None:
    """Reuse the moge2 ConvStack metadata writer, re-keyed to moge3.*.

    `_stack_meta` is imported rather than copied so the ConvStack metadata
    contract has exactly one implementation; the only thing that differs
    between the two architectures is the key prefix.
    """
    tmp = {}
    _stack_meta_moge2(mc, name, tmp)
    for k, v in tmp.items():
        out[k.replace("moge2.", f"{ARCH}.", 1)] = v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("output")
    ap.add_argument("--outtype", default="f16",
                    choices=["f32", "f16", "q8_0", "q6_K", "q5_K"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.outtype in ("q8_0", "q6_K", "q5_K"):
        ctypes_lib = load_ggml_lib()
    else:
        ctypes_lib = None

    print(f"loading {args.checkpoint} ...")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    assert isinstance(ck, dict) and "model" in ck and "model_config" in ck, \
        "unexpected checkpoint format (expected {'model', 'model_config'})"
    sd, mc = ck["model"], ck["model_config"]

    mapped, dropped = {}, []
    n_refiner = 0
    for k, t in sd.items():
        if k in _DROP:
            dropped.append(k)
            continue
        if any(k.startswith(p) for p in _DROP_PREFIX):
            n_refiner += 1
            continue
        nk = rename_key(k)
        # "neck." maps onto itself, so the guard checks the PREFIX SET, not a
        # name change: an unknown prefix must fail loudly, never be written
        # under its raw torch name.
        assert any(k.startswith(p) for p, _ in _PREFIX_MAP), \
            f"unmapped key: {k}"
        assert len(nk) < 64, f"name exceeds ggml GGML_MAX_NAME: {nk}"
        # split the fused qkv (the C++ attention consumes separate q/k/v)
        if nk.endswith(".attn.qkv.weight") and t.ndim == 2:
            rows = t.shape[0] // 3
            base = nk[: -len(".attn.qkv.weight")]
            for j, nm in enumerate(("q", "k", "v")):
                mapped[f"{base}.attn.{nm}.weight"] = t[j * rows:(j + 1) * rows, :]
            continue
        if nk.endswith(".attn.qkv.bias") and t.ndim == 1:
            rows = t.shape[0] // 3
            base = nk[: -len(".attn.qkv.bias")]
            for j, nm in enumerate(("q", "k", "v")):
                mapped[f"{base}.attn.{nm}.bias"] = t[j * rows:(j + 1) * rows]
            continue
        mapped[nk] = t

    # Same ConvTranspose2d sanity as moge2: the checkpoint must carry a real
    # 2x2 kernel, never the constructor's broadcast shortcut.
    n_ct = 0
    for k, t in mapped.items():
        if re.search(r"\.resamplers\.\d+\.0\.weight$", k):
            n_ct += 1
            assert t.shape[2:] == (2, 2), (k, tuple(t.shape))
            if torch.equal(t, t[:, :, :1, :1].expand_as(t)):
                print(f"  note: {k} is still broadcast (untrained resampler)")
    print(f"tensors: {len(mapped)} mapped, {len(dropped)} dropped "
          f"({', '.join(dropped)}), {n_refiner} refiner.* dropped (Stage A: "
          f"refine_steps=0); {n_ct} ConvTranspose2d kernels (2x2, verbatim)")
    assert "normal_head" in mc, \
        "moge3 checkpoint without a normal head: this converter targets " \
        "Ruicheng/moge-3-vitl, whose value over moge-2 IS the normal head"

    enc = mc["encoder"]
    meta = {
        # general.architecture is written by GGUFWriter(path, ARCH) itself;
        # adding it here would duplicate the key.
        "general.name": ARCH,
        f"{ARCH}.dtype": args.outtype,
        f"{ARCH}.patch_size": 14,
        f"{ARCH}.embed_dim": int(sd["encoder.backbone.cls_token"].shape[-1]),
        f"{ARCH}.num_heads": 16,
        f"{ARCH}.enc_depth": len({k.split(".")[2] for k in mapped
                                  if k.startswith("bb.blocks.")}),
        f"{ARCH}.intermediate_layers": [int(v) for v in enc["intermediate_layers"]],
        f"{ARCH}.dim_out": int(enc["dim_out"]),
        f"{ARCH}.scale_head.dims": [int(v) for v in mc["scale_head"]["dims"]],
        f"{ARCH}.remap_output": REMAP_OUTPUT,
        f"{ARCH}.num_tokens_range": [int(v) for v in mc["num_tokens_range"]],
        f"{ARCH}.has_normal_head": "normal_head" in mc,
        # Stage marker: the builder must be able to tell a Stage-A GGUF from a
        # refiner-capable one without guessing from tensor presence.
        f"{ARCH}.refine_steps": 0,
        f"{ARCH}.has_refiner": False,
        f"{ARCH}.refiner_depth_resolution": int(
            mc.get("refiner_depth_resolution", 0)),
        f"{ARCH}.img_mean": [float(v) for v in sd["encoder.image_mean"].flatten()],
        f"{ARCH}.img_std": [float(v) for v in sd["encoder.image_std"].flatten()],
        f"{ARCH}.notes": "monocular: points/normal/mask come from the ConvStack "
                         "heads, the cls-token MLP head gives exp(metric_scale); "
                         "focal and z-shift are recovered HOST-side (LM over a "
                         "64x64 nearest-downsampled point map) then the point "
                         "map is reprojected (force_projection). STAGE A: the "
                         "Sparse3DUNet refiner is NOT converted -- this file is "
                         "the refine_steps=0 tier.",
    }
    for stack in ("neck", "points_head", "mask_head", "normal_head"):
        stack_meta(mc, stack, meta)

    if args.dry_run:
        for k, v in meta.items():
            print(f"  {k} = {v}")
        print("  --- mapped tensors ---")
        for k in sorted(mapped):
            print(f"  {k:52s} {tuple(mapped[k].shape)}"
                  f"{'  [quant]' if is_linear_weight(k) and mapped[k].ndim == 2 else ''}")
        print(f"would write {len(mapped)} tensors to {args.output}")
        return

    out = GGUFWriter(args.output, ARCH)
    for k, v in meta.items():
        if isinstance(v, list):
            out.add_array(k, list(v))
        elif isinstance(v, bool):
            out.add_bool(k, v)
        elif isinstance(v, int):
            out.add_uint32(k, v)
        else:
            out.add_string(k, str(v))
    out.add_uint32("general.file_type", FILE_TYPE[args.outtype])

    def coerce(t: torch.Tensor, name: str):
        t = t.detach().float()
        if args.outtype == "f16" and is_linear_weight(name) and t.ndim == 2:
            t = t.half()
        return t.cpu().contiguous().numpy()

    for i, (k, t) in enumerate(mapped.items()):
        # Block quantization groups along ggml's FASTEST axis ne0 = the torch
        # LAST dim (gguf-py reverses the shape on write). Skip when ne0 is not
        # block-aligned or the total element count is not a multiple of the
        # block size (K-quant super-blocks span rows).
        ne0 = t.shape[-1]
        nel = int(t.numel())
        if (ctypes_lib is not None and is_linear_weight(k) and t.ndim == 2
                and ne0 % QTYPES[args.outtype][1] == 0
                and nel % QTYPES[args.outtype][1] == 0):
            q, dtype = quantize_k(ctypes_lib, t.detach().float(), args.outtype)
            out.add_tensor(k, q, raw_dtype=dtype)
        else:
            out.add_tensor(k, coerce(t, k))
        if (i + 1) % 300 == 0:
            print(f"  {i + 1}/{len(mapped)}")

    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()
    size = Path(args.output).stat().st_size / 1e9
    print(f"wrote {args.output} ({size:.2f} GB, {len(mapped)} tensors)")

    # type distribution check (AGENTS.md §2 step 3)
    from gguf import GGUFReader
    r = GGUFReader(args.output)
    dist = {}
    for t in r.tensors:
        dist[str(t.tensor_type)] = dist.get(str(t.tensor_type), 0) + 1
    print("type distribution:", ", ".join(f"{k}={v}" for k, v in sorted(dist.items())))


if __name__ == "__main__":
    main()
