#!/usr/bin/env python3
"""Answer MoGe-3_EVALUATION.md §8's refiner questions with measurements.

Runs the REAL `moge/model/v3.py` (not the vendored v2 the gate spy uses) with
`refine_steps` 1 and 3 on the gate frame, and records what a C++ Stage-B
implementation has to reproduce:

  Q1 nearest upsample  -- does every output voxel have exactly ONE parent, so
                          the op is a plain gather (index_select_add over the
                          transposed pool cache)?
  Q2 masked vs implicit -- `_pick_spconv_algorithm` switches at
                          max(in,out) >= 128. Is the choice observable in the
                          numerics, or is it a pure perf knob?
  Q3 z-domain cap       -- is pi4's `kRefinerZDomain = 1024` enough for
                          MoGe-3's runtime `z_extent = amax(z_idx) + 1`?
  Q5 cache reuse        -- per-level active counts / shapes, and how many
                          neighbor caches a single UNet call builds.

USAGE (flex_gemm is a Triton extension, so this needs the CUDA interpreter):
  PYTHONPATH=/tmp/flexgemm:$PWD/third_party/moge-src \
    $HOME/.venvs/moge-cuda/bin/python3 scripts/probe_moge3_refiner.py \
    /tmp/frames518_s1.bin 518 518 1

LAYOUT (numpy C-order last axis fastest <=> ggml ne[0] fastest; this probe
writes no dumps, it only prints, but the shapes below are the contract a
Stage-B builder must match):
  feats   (M, C)            -- channel-last, M = active voxels
  coords  (M, 4) int32      -- columns (batch, i, j, z_bin)
  shape   (B, H, W, Z, C)   -- sparse_shape = (B, H, W, Z), dense = (C,)
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

# MUST precede the first flex_gemm kernel launch, and Triton's in-process cache
# is keyed on the kernel source, so a late import is a silent no-op. See
# scripts/moge_flexgemm_shim.py: without it, flex_gemm's submanifold neighbor
# map collapses 27 taps into 3 on Triton 3.2.0, and every conv-related number
# this probe prints would describe a broken reference.
if os.environ.get("MOGE_FLEXGEMM_SHIM", "1") == "1":
    import moge_flexgemm_shim  # noqa: E402,F401  (side-effect import)

from pin_fp32 import pin_fp32  # noqa: E402  (the reference must be fp32)

pin_fp32()

from moge.model.v3 import MoGeModel  # noqa: E402
from moge.model.modules.flex_sparse_blocks import (  # noqa: E402
    SparseResBlock3d,
    PoolDown,
    NearestUp,
)

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_frames(path, h, w, s):
    a = np.fromfile(path, dtype=np.float32)
    assert a.size == s * 3 * h * w, (a.size, s * 3 * h * w)
    return torch.from_numpy(a.reshape(s, 3, h, w)).to(DEV)


def main():
    frames, H, W, S = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    force_algo = sys.argv[5] if len(sys.argv) > 5 else "auto"
    import moge.model.modules.flex_sparse_blocks as fsb
    import flex_gemm.config as fgcfg
    _orig_pick = fsb._pick_spconv_algorithm
    if force_algo != "auto":
        fsb._pick_spconv_algorithm = lambda i, o: force_algo
        print(f"FORCED algorithm: {force_algo} (overrides max(in,out)>=128)")
    print(f"device: {torch.cuda.get_device_name(0) if DEV == 'cuda' else 'cpu'}")
    ckpt = REPO / "models" / "pytorch" / "moge3" / "model.pt"
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    model = MoGeModel(**ck["model_config"]).to(DEV).eval()
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    print(f"refiner cfg: {ck['model_config']['refiner']}")
    print(f"refiner_depth_resolution: {model.refiner_depth_resolution}")

    # ---- instrument -------------------------------------------------------
    rec = {"vox": [], "levels": [], "conv": [], "up": []}

    orig_vox = MoGeModel._voxelize

    def vox(self, point_coord):
        feats, coords, shape, logz = orig_vox(self, point_coord)
        rec["vox"].append(dict(M=int(coords.shape[0]), shape=tuple(shape),
                               z_extent=int(shape[3]),
                               zmin=int(coords[:, 3].min()),
                               zmax=int(coords[:, 3].max()),
                               logz_min=float(logz.min()),
                               logz_max=float(logz.max())))
        return feats, coords, shape, logz

    MoGeModel._voxelize = vox

    for name, mod in model.refiner.named_modules():
        if isinstance(mod, SparseResBlock3d):
            def mk(nm):
                def f(self, feats, coords, shape, neighbor_cache=None):
                    out, nc = SparseResBlock3d.forward(self, feats, coords, shape,
                                                       neighbor_cache)
                    rec["conv"].append(dict(name=nm, M=int(coords.shape[0]),
                                            C=int(feats.shape[-1]),
                                            shape=tuple(shape),
                                            cache_none=neighbor_cache is None))
                    return out, nc
                return f
            mod.forward = mk(name).__get__(mod, type(mod))
        elif isinstance(mod, PoolDown):
            def mpd(self, feats, coords, shape):
                out = PoolDown.forward(self, feats, coords, shape)
                dc = out[3]
                cnt = torch.bincount(dc.edge_out.to(torch.int64),
                                     minlength=int(dc.num_output_coords))
                rec["levels"].append(dict(kind="pool", M_in=int(coords.shape[0]),
                                          M_out=int(out[1].shape[0]),
                                          shape_in=tuple(shape),
                                          shape_out=tuple(out[2]),
                                          cnt_min=int(cnt.min()),
                                          cnt_max=int(cnt.max()),
                                          cnt_mean=cnt.float().mean().item(),
                                          edges=int(dc.edge_in.numel())))
                return out
            mod.forward = mpd.__get__(mod, type(mod))
        elif isinstance(mod, NearestUp):
            def mnu(self, feats, coords, shape, target_coords, target_shape,
                    up_cache=None):
                out = NearestUp.forward(self, feats, coords, shape,
                                        target_coords, target_shape, up_cache)
                if up_cache is not None:
                    n_out = int(up_cache.num_output_coords)
                    cnt = torch.bincount(up_cache.edge_out.to(torch.int64),
                                         minlength=n_out)
                    # duplicate (in,out) edge pairs would make index_select_add
                    # add the same parent twice -- a silent value error
                    pair = torch.stack([up_cache.edge_in.to(torch.int64),
                                        up_cache.edge_out.to(torch.int64)],
                                       dim=-1)
                    n_uniq = int(torch.unique(pair, dim=0).shape[0])
                    rec["up"].append(dict(M_in=int(coords.shape[0]),
                                          M_out=int(out[1].shape[0]),
                                          shape_in=tuple(shape),
                                          shape_out=tuple(out[2]),
                                          cache_given=True,
                                          n_out=n_out,
                                          edges=int(up_cache.edge_in.numel()),
                                          par_min=int(cnt.min()),
                                          par_max=int(cnt.max()),
                                          par_mean=cnt.float().mean().item(),
                                          dup_edges=int(up_cache.edge_in.numel())
                                          - n_uniq))
                else:
                    rec["up"].append(dict(M_in=int(coords.shape[0]),
                                          M_out=int(out[1].shape[0]),
                                          shape_in=tuple(shape),
                                          shape_out=tuple(out[2]),
                                          cache_given=False))
                return out
            mod.forward = mnu.__get__(mod, type(mod))

    image = load_frames(frames, H, W, S)
    num_tokens = (H // 14) * (W // 14)

    out_logz = {}
    for steps in (1, 3):
        rec["vox"].clear(); rec["levels"].clear()
        rec["conv"].clear(); rec["up"].clear()
        try:
            with torch.no_grad():
                model.forward(image, num_tokens=num_tokens, refine_steps=steps,
                              return_per_step=True)
        except Exception as e:  # noqa: BLE001 -- report, do not abort the probe
            print(f"\n===== refine_steps={steps}: FAILED =====")
            print(f"  {type(e).__name__}: {e}")
            print("  -> the torch reference itself is not robust here; see the "
                  "algo= override argument")
            continue
        print(f"\n===== refine_steps={steps} =====")
        for i, v in enumerate(rec["vox"]):
            print(f"  voxelize[{i}]: M={v['M']} shape={v['shape']} "
                  f"z_extent={v['z_extent']} zbin=[{v['zmin']},{v['zmax']}] "
                  f"logz=[{v['logz_min']:.4f},{v['logz_max']:.4f}]")
        print(f"  -- pool transitions ({len(rec['levels'])}) --")
        for lv in rec["levels"]:
            print(f"    M {lv['M_in']} -> {lv['M_out']}  "
                  f"shape {lv['shape_in']} -> {lv['shape_out']}  "
                  f"contributors/cell min={lv['cnt_min']} max={lv['cnt_max']} "
                  f"mean={lv['cnt_mean']:.3f} edges={lv['edges']}")
        print(f"  -- upsample transitions ({len(rec['up'])}) --")
        for up in rec["up"]:
            if up["cache_given"]:
                print(f"    M {up['M_in']} -> {up['M_out']}  "
                      f"shape {up['shape_in']} -> {up['shape_out']}  "
                      f"parents/out min={up['par_min']} max={up['par_max']} "
                      f"mean={up['par_mean']:.4f} edges={up['edges']} "
                      f"dup_edges={up['dup_edges']}")
            else:
                print(f"    M {up['M_in']} -> {up['M_out']}  "
                      f"shape {up['shape_in']} -> {up['shape_out']} "
                      f"cache_given=False")
        print(f"  -- res blocks: {len(rec['conv'])} calls, "
              f"cache_reused={sum(1 for c in rec['conv'] if not c['cache_none'])}")
        out_logz[steps] = rec["vox"][-1]["z_extent"]

    # ---- Q2a/Q2b: the SAME real step under algorithm / TF32 swaps ---------
    if force_algo == "auto":
        print("\n===== Q2a/Q2b real-weight swaps (refine_steps=1) =====")
        from flex_gemm.nn import SubmanifoldConv3d
        convs = [m for m in model.refiner.modules()
                 if isinstance(m, SubmanifoldConv3d)]
        print(f"  {len(convs)} convs; default algorithms: "
              f"{sorted({m.algorithm for m in convs})}")
        print(f"  conv allow_tf32={sorted({m.allow_tf32 for m in convs})} "
              f"flex_gemm.SPCONV_ALLOW_TF32={fgcfg.SPCONV_ALLOW_TF32} "
              f"torch matmul.allow_tf32={torch.backends.cuda.matmul.allow_tf32}")
        raw = {}

        def run(tag):
            try:
                with torch.no_grad():
                    pred = model.forward(image, num_tokens=num_tokens,
                                         refine_steps=1, return_per_step=True)
                raw[tag] = pred["points"].float().clone()
                print(f"  {tag}: absmean={raw[tag].abs().mean().item():.8e}")
                dump = os.environ.get("MOGE_PROBE_DUMP")
                if dump:
                    # Cross-process A/B: the shim is a process-level switch, so
                    # the broken-vs-correct comparison has to go through disk.
                    np.savez(dump, points=raw[tag].cpu().numpy(),
                             **{k: v.float().cpu().numpy()
                                for k, v in pred.items()
                                if torch.is_tensor(v) and k != "points"})
            except Exception as e:  # noqa: BLE001
                print(f"  {tag}: FAILED {type(e).__name__}: {e}")

        run("default")
        for algo in ("implicit_gemm", "masked_implicit_gemm"):
            for m in convs:
                m.algorithm = algo
            run(algo)
        for m in convs:
            m.algorithm = _orig_pick(m.in_channels, m.out_channels)
        fgcfg.SPCONV_ALLOW_TF32 = False
        for m in convs:
            m.allow_tf32 = False
        run("default_tf32off")
        fgcfg.SPCONV_ALLOW_TF32 = True
        for m in convs:
            m.allow_tf32 = None

        def cmp(a_tag, b_tag):
            if a_tag not in raw or b_tag not in raw:
                return
            a, b = raw[a_tag], raw[b_tag]
            d = (a - b).abs()
            sc = a.abs().mean().clamp_min(1e-12)
            print(f"  {a_tag} vs {b_tag}: max|diff|={d.max().item():.6e} "
                  f"mean|diff|={d.mean().item():.6e} "
                  f"rel(mean)={(d.mean() / sc).item():.6e}")

        cmp("default", "implicit_gemm")
        cmp("default", "masked_implicit_gemm")
        cmp("implicit_gemm", "masked_implicit_gemm")
        cmp("default", "default_tf32off")
        print("  -> Q2a: if the two algorithms agree at fp32 rounding scale, ONE "
              "cpp kernel suffices and the choice is a perf knob only")
        print("  -> Q2b: the default-vs-tf32off gap is the refiner's TF32 "
              "sensitivity; a Stage-B gate reference MUST pin it off")

    # ---- Q2: masked vs implicit gemm on a synthetic refiner-shaped conv ----
    print("\n===== Q2 masked_implicit_gemm vs implicit_gemm (synthetic) =====")
    from flex_gemm.nn import SubmanifoldConv3d
    torch.manual_seed(0)
    C = 256
    coords = torch.unique(torch.stack([
        torch.zeros(4096, dtype=torch.int32, device=DEV),
        torch.randint(0, 64, (4096,), dtype=torch.int32, device=DEV),
        torch.randint(0, 64, (4096,), dtype=torch.int32, device=DEV),
        torch.randint(0, 64, (4096,), dtype=torch.int32, device=DEV),
    ], dim=-1), dim=0).contiguous()
    M = coords.shape[0]
    feats = torch.randn(M, C, device=DEV)
    shape = torch.Size([1, 64, 64, 64, C])
    w = torch.randn(C, 3, 3, 3, C, device=DEV) * 0.05
    b = torch.randn(C, device=DEV) * 0.05
    outs = {}
    for algo in ("implicit_gemm", "masked_implicit_gemm"):
        for tf32 in (True, False):
            conv = SubmanifoldConv3d(C, C, 3, algorithm=algo,
                                     allow_tf32=tf32).to(DEV)
            with torch.no_grad():
                conv.weight.copy_(w)
                conv.bias.copy_(b)
                try:
                    o, _ = conv(feats, coords, shape)
                except Exception as e:  # noqa: BLE001
                    print(f"  {algo} tf32={tf32}: FAILED "
                          f"{type(e).__name__}: {e}")
                    continue
            outs[(algo, tf32)] = o.float()
            print(f"  {algo} tf32={tf32}: M={M} out {tuple(o.shape)} "
                  f"absmean={o.abs().mean().item():.6e}")

    def cmp2(k1, k2):
        if k1 not in outs or k2 not in outs:
            return
        d = (outs[k1] - outs[k2]).abs()
        sc = outs[k1].abs().mean().clamp_min(1e-12)
        print(f"  {k1} vs {k2}: max|diff|={d.max().item():.6e} "
              f"mean|diff|={d.mean().item():.6e} "
              f"rel(mean)={(d.mean() / sc).item():.6e}")

    cmp2(("implicit_gemm", False), ("masked_implicit_gemm", False))
    cmp2(("implicit_gemm", True), ("masked_implicit_gemm", True))
    cmp2(("masked_implicit_gemm", True), ("masked_implicit_gemm", False))
    print("  -> the tf32=False pair is the one that answers 'is the algorithm a "
          "perf knob only'; the tf32=True pair is dominated by TF32 itself")

    # ---- Q1: nearest upsample parent uniqueness ---------------------------
    print("\n===== Q1 nearest upsample parent relation =====")
    from flex_gemm.ops.neighbor_cache import build_neighbor_cache
    import flex_gemm.config as fgcfg
    print(f"  flex_gemm SPCONV_ALLOW_TF32={fgcfg.SPCONV_ALLOW_TF32} "
          f"AUTOTUNE_MODE={fgcfg.AUTOTUNE_MODE} "
          f"ADAPTIVE_THRESHOLD={fgcfg.AUTOTUNE_ADAPTIVE_THRESHOLD}")
    factor = (2, 2, 2)
    # Build the pair the way PoolDown/NearestUp really do: the coarse level is
    # the pool image of the fine level, so every fine voxel has exactly one
    # parent. (An independent random pair would leave most outputs parentless
    # and prove nothing.)
    hi_coords = torch.unique(torch.stack([
        torch.zeros(20000, dtype=torch.int32, device=DEV),
        torch.randint(0, 64, (20000,), dtype=torch.int32, device=DEV),
        torch.randint(0, 64, (20000,), dtype=torch.int32, device=DEV),
        torch.randint(0, 64, (20000,), dtype=torch.int32, device=DEV),
    ], dim=-1), dim=0).contiguous()
    lo_coords = torch.unique(
        torch.cat([hi_coords[:, :1], hi_coords[:, 1:] // 2], dim=-1),
        dim=0).contiguous()
    hi_shape = torch.Size([1, 64, 64, 64, 8])
    lo_shape = torch.Size([1, 32, 32, 32, 8])
    print(f"  fine M={hi_coords.shape[0]}  coarse M={lo_coords.shape[0]}")
    nc = build_neighbor_cache(lo_coords, hi_coords, submanifold=False,
                              kernel_size=factor, stride=factor,
                              padding=(0, 0, 0),
                              input_sparse_shape=lo_shape[:4],
                              output_sparse_shape=hi_shape[:4],
                              transpose=True)
    n_out = int(nc.num_output_coords)
    cnt = torch.bincount(nc.edge_out.to(torch.int64), minlength=n_out)
    print(f"  num_output_coords={n_out} edges={int(nc.edge_in.numel())}")
    print(f"  parents per output: min={int(cnt.min())} max={int(cnt.max())} "
          f"mean={cnt.float().mean().item():.4f}")
    # verify the parent is exactly floor(c / 2) per spatial dim
    eo = nc.edge_out.to(torch.int64)
    ei = nc.edge_in.to(torch.int64)
    oc = nc.output_coords[eo].to(torch.int64)
    ic = lo_coords[ei].to(torch.int64)
    ok = torch.all(oc[:, 1:] // 2 == ic[:, 1:]).item() and \
        torch.all(oc[:, 0] == ic[:, 0]).item()
    print(f"  parent == (batch, floor(i/2), floor(j/2), floor(z/2)): {ok}")
    print("  -> parents-per-output == 1 and the floor relation holding means "
          "nearest upsample is a plain gather over the pooled level, i.e. "
          "ggml_get_rows on the pool's inverse map -- no new ggml kernel")

    # ---- Q6: which refiner tensors may follow the GGUF outtype? -----------
    # convert_moge3_to_gguf.py inherits moge2's `_LINEAR_PAT`, which matches NO
    # refiner tensor -- so a naive Stage-B converter would ship all 86 refiner
    # tensors in f32 even from an f16 GGUF. Whether that is the right default is
    # a measurement, not a guess: round the weights through f16 (exactly what an
    # f16 GGUF stores; ggml keeps the accumulation in f32 either way) and see
    # what it does to the point map.
    if os.environ.get("MOGE_PROBE_F16", "1") == "1":
        print("\n===== Q6 f16-weight sensitivity of the refiner (converter) =====")
        ref = model.refiner
        orig = {k: v.detach().clone() for k, v in ref.state_dict().items()}

        def classify(k, t):
            if t.ndim == 5:
                return "conv"      # (Co,3,3,3,Ci) submanifold kernels
            if t.ndim == 2:
                return "linear"    # nn.Linear weights
            return "other"        # 1-D bias / LayerNorm affine: never coerced

        groups = {}
        for k, t in orig.items():
            groups.setdefault(classify(k, t), []).append(k)
        for g, ks in sorted(groups.items()):
            nel = sum(int(orig[k].numel()) for k in ks)
            print(f"  group {g:7s}: {len(ks):3d} tensors, {nel:>10d} elements")
        oz = {}
        orig_refine = MoGeModel._refine_logz

        def rl(self, point_coord, encoder_feature):
            out = orig_refine(self, point_coord, encoder_feature)
            logz = point_coord[..., 2].float()
            oz["logz"] = logz.clone()
            oz["out"] = (out.float() - logz).clone()
            return out

        MoGeModel._refine_logz = rl

        # Pin TF32 off so the measurement isolates f16 STORAGE. The Q2a block
        # above leaves it on; with it on, the TF32 GEMM noise (rel 3.79e-5) would
        # sit on top of whatever f16 rounding costs and could hide it.
        from flex_gemm.nn import SubmanifoldConv3d as _SMC
        _convs = [m for m in ref.modules() if isinstance(m, _SMC)]
        _tf32 = [(m, m.allow_tf32) for m in _convs]
        fgcfg.SPCONV_ALLOW_TF32 = False
        for m in _convs:
            m.allow_tf32 = False

        def set_weights(sel, mode="f16"):
            sd = ref.state_dict()
            for k, t in orig.items():
                g = classify(k, t)
                if g not in sel:
                    sd[k].copy_(t)
                elif mode == "f16":
                    sd[k].copy_(t.half().float())
                elif block_aligned(t):
                    sd[k].copy_(q8_0_roundtrip(t))
                else:
                    # The converter's guard is `ne0 % blck == 0 and nel % blck
                    # == 0`, so a tensor it would leave in f32 must stay f32
                    # here too -- otherwise this arm measures a GGUF nobody can
                    # produce (input_proj.weight is (32,3): ne0=3).
                    sd[k].copy_(t)

        def block_aligned(t, blck=32):
            return t.shape[-1] % blck == 0 and int(t.numel()) % blck == 0

        def q8_0_roundtrip(t):
            """ggml q8_0 storage, replayed in torch.

            One fp16 scale per 32-element block along the FASTEST axis, int8
            codes in [-127,127]. torch is row-major so the last axis IS ggml's
            ne0 -- which is exactly the axis the converter's block-quantization
            guard checks, so this is a faithful simulation of the GGUF, not of
            some other 8-bit scheme. (ggml itself divides by `1/d` and rounds;
            the fp16 round trip on `d` is the part that matters.)
            """
            x = t.detach().float().reshape(-1, 32)
            d = (x.abs().amax(dim=1, keepdim=True) / 127.0).half().float()
            d = torch.where(d == 0, torch.ones_like(d), d)
            q = torch.clamp(torch.round(x / d), -127, 127)
            return (q * d).reshape(t.shape)

        res = {}
        for tag, sel, mode, steps in (
                ("f32", (), "f16", 1),
                ("conv_f16", ("conv",), "f16", 1),
                ("linear_f16", ("linear",), "f16", 1),
                ("all_f16", ("conv", "linear"), "f16", 1),
                ("conv_q8", ("conv",), "q8", 1),
                ("linear_q8", ("linear",), "q8", 1),
                ("all_q8", ("conv", "linear"), "q8", 1),
                ("f32_s3", (), "f16", 3),
                ("all_f16_s3", ("conv", "linear"), "f16", 3),
                ("all_q8_s3", ("conv", "linear"), "q8", 3)):
            set_weights(sel, mode)
            with torch.no_grad():
                pred = model.forward(image, num_tokens=num_tokens,
                                     refine_steps=steps, return_per_step=True)
            res[tag] = pred["points"].float().clone()
            print(f"  {tag:12s} steps={steps} {mode:3s}: points absmean="
                  f"{res[tag].abs().mean().item():.8e}  "
                  f"logz absmean={oz['logz'].abs().mean().item():.6e}  "
                  f"out_logz absmean={oz['out'].abs().mean().item():.6e} "
                  f"max={oz['out'].abs().max().item():.6e}")
        set_weights(())
        MoGeModel._refine_logz = orig_refine
        fgcfg.SPCONV_ALLOW_TF32 = True
        for m, a in _tf32:
            m.allow_tf32 = a

        def cmp3(a_tag, b_tag):
            a, b = res[a_tag], res[b_tag]
            d = (a - b).abs()
            sc = a.abs().mean().clamp_min(1e-12)
            print(f"  {a_tag} vs {b_tag}: max|diff|={d.max().item():.6e} "
                  f"mean|diff|={d.mean().item():.6e} "
                  f"rel(mean)={(d.mean() / sc).item():.6e}")

        cmp3("f32", "conv_f16")
        cmp3("f32", "linear_f16")
        cmp3("f32", "all_f16")
        cmp3("f32", "conv_q8")
        cmp3("f32", "linear_q8")
        cmp3("f32", "all_q8")
        cmp3("f32_s3", "all_f16_s3")
        cmp3("f32_s3", "all_q8_s3")
        print("  -> compare against the moge3 f16 gate floors in "
              "cmp_gate_matrix.py; if conv_f16 lands inside them the converter "
              "may coerce the 5-D kernels too, otherwise they stay f32")

    # ---- Q7: the refiner's TOTAL effect size, in the gate's own metric ----
    # A gate that cannot fail is not a gate. Q6 shows the refiner residual is
    # ~1.5% of logz, so before Stage B exists the question is whether the
    # EXISTING moge3 thresholds would even notice a refiner that never ran.
    # Protocol = spy_torch_moge2.py (infer, apply_mask=False,
    # force_projection=True, use_fp16=False); metric = cmp_gate_matrix.py's
    # `rep_rel`, median of |a-b| / max(|b|, 0.05).
    if os.environ.get("MOGE_PROBE_GATE", "1") == "1":
        print("\n===== Q7 refiner effect size in the gate's metric =====")
        outs = {}
        for steps in (0, 1, 3):
            with torch.no_grad():
                o = model.infer(image, num_tokens=num_tokens,
                                resolution_level=9, refine_steps=steps,
                                force_projection=True, apply_mask=False,
                                use_fp16=False)
            outs[steps] = {k: v.float().cpu().numpy() for k, v in o.items()
                           if torch.is_tensor(v)}
            print(f"  steps={steps}: {sorted(outs[steps])}")

        def gate_med(a, b, floor=0.05):
            d = np.abs(a - b)
            return float(np.median(d / np.maximum(np.abs(b), floor))), \
                float(d.max())

        # moge3's f16 table from scripts/cmp_gate_matrix.py
        THR = {"points": 0.0105, "depth": 0.0095, "mask": 0.0005,
               "intr": 0.0015}
        for a, b in ((0, 1), (0, 3), (1, 3)):
            print(f"  -- cpp at steps={a} vs torch ref at steps={b} --")
            for name in ("points", "depth"):
                m, mx = gate_med(outs[a][name], outs[b][name])
                thr = THR[name]
                print(f"    {name:10s} med_rel {m:.6f}  max {mx:.6f}  "
                      f"(moge3 f16 gate {thr:g})  "
                      f"{'<-- WOULD FAIL' if m >= thr else 'would PASS'}")
            mk = float((outs[a]["mask"] != outs[b]["mask"]).mean())
            print(f"    {'mask':10s} disagree {mk:.6f}  "
                  f"(moge3 f16 gate {THR['mask']:g})  "
                  f"{'<-- WOULD FAIL' if mk >= THR['mask'] else 'would PASS'}")
            for nm, idx in (("intrinsics fx", (0, 0, 0)),
                            ("intrinsics fy", (0, 1, 1))):
                va = float(outs[a]["intrinsics"][idx])
                vb = float(outs[b]["intrinsics"][idx])
                r = abs(va - vb) / max(abs(vb), 1e-12)
                print(f"    {nm:14s} steps{a} {va:.7f}  steps{b} {vb:.7f}  "
                      f"rel {r:.6f}  (moge3 f16 gate {THR['intr']:g})  "
                      f"{'<-- WOULD FAIL' if r >= THR['intr'] else 'would PASS'}")
        print("  -> if a MISSING refiner (cpp steps=0 vs ref steps=3) PASSES "
              "every row, the Stage-B gate needs refiner-specific thresholds "
              "or a dedicated refiner-only metric -- otherwise Stage B could "
              "ship a no-op and the matrix would still read 6/6")


if __name__ == "__main__":
    main()
