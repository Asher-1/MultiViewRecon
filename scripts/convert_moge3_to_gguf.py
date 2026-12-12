#!/usr/bin/env python3
"""Convert the MoGe-3 checkpoint (Ruicheng/moge-3-vitl, model.pt) to GGUF for
the mapggml C++ runtime.

MoGe-3 = "MoGe-3" (Wang et al., 2026): MoGeModelV2 plus a Sparse3DUNet depth
refiner that re-voxelizes the point map every step. Upstream
`moge/model/v3.py` is `class MoGeModel(MoGeModelV2)` and overrides `forward`
only to insert the refine loop, so with `refine_steps=0` the graph is exactly
MoGe-2's -- plus the NORMAL head that `moge-2-vitl` does not carry.

THIS CONVERTER SHIPS BOTH TIERS. By default it converts the 86 `refiner.*`
tensors as well and stamps `moge3.has_refiner = true`; `--no-refiner` reproduces
the Stage-A file BYTE-FOR-BYTE (verified: `cmp models/gguf/moge3-f16.gguf`
against a regenerated `--no-refiner` f16 file is identical) -- refiner dropped
and counted, `refine_steps = 0`, `has_refiner = false` -- so the published
Stage-A GGUFs stay reproducible.

REFINER WEIGHT LAYOUT (the contract a Stage-B builder must match -- write it
down BEFORE any numeric comparison, AGENTS.md pitfall #4):
  `SubmanifoldConv3d` stores `weight` as `(Co, K1, K2, K3, Ci)` (5-D), which
  ggml cannot hold (GGML_MAX_DIMS = 4). It is written as the 2-D torch tensor
  `(Co, K1*K2*K3*Ci)` = `(Co, 27*Ci)`, which gguf-py reverses to
  `ne = (27*Ci, Co)`. The flat order is therefore
      ggml_flat(ci, v, co) = ci + v*Ci + co*(27*Ci)
  with `v = t0*9 + t1*3 + t2` the submanifold tap index and
  `delta(v) = (t0-1, t1-1, t2-1)`. That is exactly flex_gemm's own
  `weight.flatten(1, -2)` -> `(Co, V, Ci)` with Ci FASTEST, so a gathered
  neighbour tensor laid out `ne = (Ci, 27, M)` (flat `ci + v*Ci + m*Ci*27`)
  reshapes to `(27*Ci, M)` and feeds ONE `ggml_mul_mat` against this weight.
  Because every Ci here is a multiple of 32 and 27 is odd, a 32-element block
  along ne0 never straddles two taps; the converter asserts it rather than
  trusting it.

COERCION: the refiner's conv kernels and Linears follow `--outtype` (like every
other 2-D weight); its 1-D biases and LayerNorm affine parameters stay f32.
This is a MEASURED decision, not a default -- moge2's `_LINEAR_PAT` matches no
refiner tensor, so inheriting it verbatim would have shipped all 39.4M refiner
parameters in f32 out of an f16 GGUF. Q6 of `scripts/probe_moge3_refiner.py`
(TF32 pinned off, 518x518 gate frame, shim on) measured the cost of not doing
that, as rel(mean) on the point map against all-f32 weights:

  f16   conv 5.66e-07 / linear 1.98e-06 / all 2.12e-06   (refine_steps=1)
        all 8.91e-05                                     (refine_steps=3)
  q8_0  conv 1.73e-05 / linear 7.04e-05 / all 7.45e-05   (refine_steps=1)
        all 3.33e-04                                     (refine_steps=3)

against moge3's own gate floors of 0.0105 (local_points) / 0.0095 (depth), i.e.
two to four orders of magnitude of headroom. `--refiner-f32` is the escape hatch
if a future gate disagrees.

See MoGe-3_EVALUATION.md for the stage B/C path.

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
  refiner.*                    -> ref.*      (86 tensors; --no-refiner drops them)

Dropped (counted): encoder.image_mean / encoder.image_std (written into the
metadata instead) and encoder.backbone.mask_token (MAE training only).

Coercion / quantization rules are inherited from the moge2 converter (2-D
Linear weights follow the outtype; conv kernels, norms, tokens and pos_embed
stay f32), because both checkpoints share one backbone architecture -- with ONE
deliberate exception: the refiner's own weights follow the outtype too, on the
evidence recorded above. The two converters still share one implementation of
the QTYPES drift guard and the ConvStack metadata writer.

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
    ("refiner.", "ref."),
]

_DROP = ("encoder.image_mean", "encoder.image_std",
         "encoder.backbone.mask_token")

# The Stage-A drop set. Only consulted under --no-refiner; with the refiner on,
# the same prefix is in _PREFIX_MAP and nothing is dropped.
_DROP_PREFIX = ("refiner.",)

# 86 = 2 (input_proj) + 2 (encoder_fuse) + 4 (fuse_proj.0/.2) + 2 (out_proj)
#      + 5 down_stages x 6 + 1 bottleneck x 6 + 4 up_stages x 6
#      + 4 downsample_blocks x 2 + 4 upsample_blocks x 2
# A checkpoint that does not match this exactly has changed shape and the
# converter must fail loudly rather than write a half-converted refiner.
N_REFINER = 86

# moge2's `_LINEAR_PAT` matches NO refiner tensor, so on its own the refiner
# would ship in f32 out of an f16 GGUF -- see the COERCION note in the module
# docstring for the measurement that says it does not need to.
# The bottleneck is keyed `bottleneck_stage.<b>.conv{1,2}` (ONE numeric field,
# because the stage itself is a bare ModuleList) while the down/up stages are
# `<stage>.<level>.<b>.conv{1,2}` -- an earlier single alternation that assumed
# two numeric fields silently left both bottleneck kernels in f32.
_REFINER_QUANT_PAT = re.compile(
    r"^ref\.(input_proj|encoder_fuse|out_proj|fuse_proj\.\d+|"
    r"(down|up)sample_blocks\.\d+\.linear|"
    r"((down|up)_stages\.\d+\.\d+|bottleneck_stage\.\d+)\.conv[12])\.weight$")


def is_quantizable(key: str) -> bool:
    """2-D weights that follow --outtype (f16 / block-quantized)."""
    return is_linear_weight(key) or bool(_REFINER_QUANT_PAT.match(key))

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


def refiner_meta(mc: dict, out: dict) -> None:
    """Write every structural constant of the Sparse3DUNet.

    Two of these are NOT in `model_config`: `Sparse3DUNet._resolve_blocks_per_level`
    accepts an int or a list (the checkpoint uses ints, so resolve them here --
    the C++ builder must never reproduce that branch), and the res-block / pool /
    upsample details are hard-coded in `moge/model/modules/flex_sparse_blocks.py`.
    They are written out for the same reason the ConvStack metadata exists: the
    builder must not hard-code a structural constant.
    """
    rc = mc["refiner"]
    n_lv = len(rc["model_channels"])

    def resolve(v, n):
        return [int(v)] * n if isinstance(v, int) else [int(x) for x in v]

    out[f"{ARCH}.refiner.in_channels"] = int(rc["in_channels"])
    out[f"{ARCH}.refiner.out_channels"] = int(rc["out_channels"])
    out[f"{ARCH}.refiner.encoder_channels"] = int(rc["encoder_channels"])
    out[f"{ARCH}.refiner.encoder_downsample"] = int(rc["encoder_downsample"])
    out[f"{ARCH}.refiner.model_channels"] = [int(v) for v in rc["model_channels"]]
    out[f"{ARCH}.refiner.downsample_factors"] = \
        [int(v) for v in rc["downsample_factors"]]
    out[f"{ARCH}.refiner.encoder_blocks_per_level"] = \
        resolve(rc["encoder_blocks_per_level"], n_lv)
    out[f"{ARCH}.refiner.decoder_blocks_per_level"] = \
        resolve(rc["decoder_blocks_per_level"], n_lv - 1)
    out[f"{ARCH}.refiner.bottleneck_blocks"] = int(rc["bottleneck_blocks"])
    # flex_sparse_blocks.py / sparse_unet.py constants.
    out[f"{ARCH}.refiner.kernel_volume"] = 27         # 3x3x3 submanifold taps
    out[f"{ARCH}.refiner.norm_eps"] = 1e-6            # SparseResBlock3d.norm1
    out[f"{ARCH}.refiner.pool_reduce"] = "mean"       # PoolDown
    out[f"{ARCH}.refiner.upsample_mode"] = "nearest"  # NearestUp
    # SparseResBlock3d has ONE LayerNorm (norm1) and an nn.Identity skip, and
    # its forward order is silu(norm1(x)) -> conv1 -> silu -> conv2 -> + x.
    # The 86-tensor state dict confirms it: there is no norm2 and no skip weight.
    out[f"{ARCH}.refiner.resblock_norms"] = 1
    out[f"{ARCH}.refiner.resblock_skip"] = "identity"
    out[f"{ARCH}.refiner.fuse_activation"] = "silu"   # fuse_proj[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("output")
    ap.add_argument("--outtype", default="f16",
                    choices=["f32", "f16", "q8_0", "q6_K", "q5_K"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-refiner", action="store_true",
                    help="Stage A: drop the 86 refiner.* tensors and stamp "
                         "has_refiner=false / refine_steps=0")
    ap.add_argument("--refiner-f32", action="store_true",
                    help="keep the refiner weights in f32 whatever --outtype "
                         "says (the escape hatch if a gate ever disagrees with "
                         "the Q6 measurement)")
    ap.add_argument("--refine-steps", type=int, default=3,
                    help="value stamped into moge3.refine_steps; upstream "
                         "MoGeModel.infer defaults to 3")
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
    n_conv5 = 0
    for k, t in sd.items():
        if k in _DROP:
            dropped.append(k)
            continue
        if any(k.startswith(p) for p in _DROP_PREFIX):
            n_refiner += 1
            if args.no_refiner:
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
        # SubmanifoldConv3d's 5-D (Co,3,3,3,Ci) kernel -> 2-D (Co, 27*Ci). See
        # the REFINER WEIGHT LAYOUT note in the module docstring; this is the
        # single most consequential line of the refiner path, so every
        # assumption it makes is asserted rather than assumed.
        if t.ndim == 5:
            assert nk.startswith("ref.") and nk.endswith(".weight"), nk
            co, k1, k2, k3, ci = t.shape
            assert (k1, k2, k3) == (3, 3, 3), (nk, tuple(t.shape))
            # SparseResBlock3d is constructed as SparseResBlock3d(channels), so
            # out_channels defaults to channels and Co == Ci always; the skip
            # connection is nn.Identity and there is no norm2 (flex_sparse_blocks.py).
            assert co == ci, (nk, tuple(t.shape))
            if ctypes_lib is not None:
                blck = QTYPES[args.outtype][1]
                # ne0 = 27*Ci, so a block of `blck` consecutive ne0 entries stays
                # inside one tap iff blck divides Ci. 27 is odd, so for the
                # power-of-two block sizes this follows from the ne0 guard
                # anyway -- assert it so a future non-power-of-two block size
                # cannot silently straddle two taps.
                assert ci % blck == 0, (
                    f"{nk}: Ci={ci} is not a multiple of the {blck}-element "
                    f"block, so quantized blocks would straddle taps v and v+1")
            t = t.flatten(1, -2).reshape(co, k1 * k2 * k3 * ci)
            n_conv5 += 1
        mapped[nk] = t

    if args.no_refiner:
        assert n_refiner == N_REFINER, (
            f"expected {N_REFINER} refiner.* tensors to drop, found {n_refiner}")
    else:
        assert n_refiner == N_REFINER, (
            f"expected {N_REFINER} refiner.* tensors, found {n_refiner}; the "
            f"checkpoint's refiner shape changed -- refusing to write a "
            f"half-converted refiner")
        assert n_conv5 == 20, (
            f"expected 20 submanifold conv kernels (2 per SparseResBlock3d x "
            f"10 blocks), found {n_conv5}")
        assert "refiner" in mc, "refiner.* tensors present but no refiner config"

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
          f"({', '.join(dropped)}), {n_refiner} refiner.* "
          f"{'dropped (--no-refiner: Stage A, refine_steps=0)' if args.no_refiner else f'converted ({n_conv5} 5-D conv kernels flattened to (Co,27*Ci))'}"
          f"; {n_ct} ConvTranspose2d kernels (2x2, verbatim)")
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
        f"{ARCH}.refine_steps": 0 if args.no_refiner else int(args.refine_steps),
        f"{ARCH}.has_refiner": not args.no_refiner,
        f"{ARCH}.refiner_depth_resolution": int(
            mc.get("refiner_depth_resolution", 0)),
        f"{ARCH}.img_mean": [float(v) for v in sd["encoder.image_mean"].flatten()],
        f"{ARCH}.img_std": [float(v) for v in sd["encoder.image_std"].flatten()],
        f"{ARCH}.notes": "monocular: points/normal/mask come from the ConvStack "
                         "heads, the cls-token MLP head gives exp(metric_scale); "
                         "focal and z-shift are recovered HOST-side (LM over a "
                         "64x64 nearest-downsampled point map) then the point "
                         "map is reprojected (force_projection)."
                         + ("" if args.no_refiner else
                            " REFINER: the Sparse3DUNet is converted (see "
                            "moge3.refiner.* metadata); the 5-D submanifold conv "
                            "kernels are flattened to (Co, 27*Ci) so that ne0 = "
                            "27*Ci and ggml_flat(ci,v,co) = ci + v*Ci + co*27*Ci.")
                         + (" STAGE A: the Sparse3DUNet refiner is NOT converted "
                            "-- this file is the refine_steps=0 tier."
                            if args.no_refiner else ""),
    }
    if not args.no_refiner:
        refiner_meta(mc, meta)
    for stack in ("neck", "points_head", "mask_head", "normal_head"):
        stack_meta(mc, stack, meta)

    if args.dry_run:
        for k, v in meta.items():
            print(f"  {k} = {v}")
        print("  --- mapped tensors ---")
        for k in sorted(mapped):
            q = (is_quantizable(k) and mapped[k].ndim == 2
                 and not (args.refiner_f32 and k.startswith("ref.")))
            print(f"  {k:52s} {tuple(mapped[k].shape)}"
                  f"{'  [quant]' if q else ''}")
        print(f"would write {len(mapped)} tensors to {args.output}")
        return

    out = GGUFWriter(args.output, ARCH)
    for k, v in meta.items():
        if isinstance(v, list):
            out.add_array(k, list(v))
        elif isinstance(v, bool):      # MUST precede int: bool is an int
            out.add_bool(k, v)
        elif isinstance(v, int):
            out.add_uint32(k, v)
        elif isinstance(v, float):
            # moge3.refiner.norm_eps is the only float; without this branch it
            # would fall through to add_string and the C++ reader would have to
            # parse a decimal string to recover a LayerNorm epsilon.
            out.add_float32(k, v)
        else:
            out.add_string(k, str(v))
    out.add_uint32("general.file_type", FILE_TYPE[args.outtype])

    def coerce(t: torch.Tensor, name: str):
        t = t.detach().float()
        if (args.outtype == "f16" and t.ndim == 2 and is_quantizable(name)
                and not (args.refiner_f32 and name.startswith("ref."))):
            t = t.half()
        return t.cpu().contiguous().numpy()

    for i, (k, t) in enumerate(mapped.items()):
        # Block quantization groups along ggml's FASTEST axis ne0 = the torch
        # LAST dim (gguf-py reverses the shape on write). Skip when ne0 is not
        # block-aligned or the total element count is not a multiple of the
        # block size (K-quant super-blocks span rows).
        ne0 = t.shape[-1]
        nel = int(t.numel())
        if (ctypes_lib is not None and is_quantizable(k) and t.ndim == 2
                and not (args.refiner_f32 and k.startswith("ref."))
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
