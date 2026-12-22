#!/usr/bin/env python3
"""Is the CUDA f16 accuracy gap the flash-attention F32->F16 K/V conversion?

WHY THIS FILE EXISTS (2026-12-10)
---------------------------------
Adding a Vulkan arm to `compare_reconstruction_moge.py` (the charts were
CUDA-only) made a fact visible that no gate row could show, because the gate
runs at 518x518 S=1 where the effect is small:

    moge2 f16 depth med_rel vs the official torch reference
    case                 CUDA       Vulkan     CUDA/Vulkan
    square 518 NYUv2     0.00009    0.00006   1.5x
    teaser 518           0.00242    0.00060   4.0x
    kitti 1242x375       0.00069    0.00023   3.0x
    nyuv2 624x464        0.00202    0.00009   22x
    eth3d 2048x1365      0.00540    0.00010   54x

The ratio grows with the ENCODER TOKEN COUNT (1369 at 518x518, 3577 on the
eth3d grid), which is the signature of an error that accumulates per attention
call rather than one that sits in a weight tier. `src/vggt_graph.cpp:97-101`
already names a candidate: ggml's CUDA flash kernels convert F32 K/V to F16
(~5e-4 relative per call) while CPU and Vulkan flash are F32-exact, and
`RuntimeOptions::f32_accuracy` routes to an exact-F32 attention instead. It is
opt-in (`--f32-accuracy`) because it was measured at ~1.65x latency.

This probe is the A/B that decides whether that is the cause, on the SAME
frames / SAME weights / SAME graph, with only the attention path changing.
It is deliberately NOT a gate: the gate's 518x518 cell is exactly where the
effect is weakest, so a passing gate says nothing about it.

The second question it answers is the `teaser_518` q8_0 outlier, which the
moge2 report calls "not a defect, inherent to the q8_0 tier". The Vulkan arm
contradicts that: teaser q8_0 depth med_rel is 0.06558 on CUDA but 0.00972 on
Vulkan, same weights, same frames. If `--f32-accuracy` closes it, the outlier
is a CUDA kernel-path artifact; if it does not, the remaining suspect is the
int8 MMQ activation quantization and the fix is `cuda_dequant_prefixes()`.

USAGE
-----
  python3 scripts/diag_moge_cuda_attn.py --arch moge2 \
      --image data/eval/ETH3D/courtyard/DSC_0286/image.jpg --native
  python3 scripts/diag_moge_cuda_attn.py --arch moge2 \
      --image third_party/mapanything-src/assets/teaser.png --res 518

`--native` uses the image's own size + the official `round()` patch grid and
the `--out-size` head path, exactly as `compare_reconstruction_moge.py` does.

WHAT IS COMPARED
----------------
Every arm is the SAME GGUF on the SAME encoder input; only the CLI binary
and/or an extra CLI flag differ. Metrics are relative to ONE torch reference
(official `MoGeModel`, fp32, `apply_mask=False`, `refine_steps=0` for moge3).

LAYOUT CONTRACT (iron rule 4)
-----------------------------
Identical to `compare_reconstruction_moge.py`: the C++ writes (S,Ho,Wo,C)
float32, i.e. `np.fromfile(...).reshape(1, Ho, Wo, C)`, which is the same
convention as torch's (H,W,C) C-order tensors. `.scale.bin` is a single
float (`cli.cpp` writes `{o.metric_scale}`).
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "third_party" / "moge-src"))

import compare_reconstruction_moge as crm  # noqa: E402


def run_cpp(cli, gguf, image, res, out_size=None, extra=(), env=None):
    """`compare_reconstruction_moge.run_cpp` plus arbitrary extra CLI flags."""
    import os
    e = dict(os.environ)
    if env:
        e.update(env)
    with tempfile.TemporaryDirectory() as td:
        frames = Path(td) / "frames.bin"
        image.numpy().astype(np.float32).tofile(frames)
        prefix = str(Path(td) / "out")
        cmd = [cli, "--model", gguf, "--bin", str(frames),
               "--H", str(image.shape[-2]), "--W", str(image.shape[-1]),
               "--S", "1", "--apply-mask", "0", "--out-prefix", prefix, *extra]
        if out_size is not None:
            cmd += ["--out-size", str(out_size[0]), str(out_size[1])]
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", env=e)
        if proc.returncode != 0:
            raise RuntimeError(f"{cli} {extra} failed:\n" + proc.stderr[-800:])
        oh, ow = out_size if out_size is not None else (res, res)
        g = lambda s, sh: np.fromfile(prefix + s, dtype=np.float32).reshape(sh)
        pts = g(".local_points.bin", (1, oh, ow, 3))
        dep = g(".depth.bin", (1, oh, ow))
        msk = g(".mask.bin", (1, oh, ow)) > 0.5
        kn = g(".intrinsics.bin", (1, 3, 3))
        sc = g(".scale.bin", (1,)) if Path(prefix + ".scale.bin").exists() \
            else np.array([np.nan], dtype=np.float32)
    return pts, dep, msk, kn, sc


def run_torch_full(image, arch, num_tokens):
    """Official reference PLUS `metric_scale`, which `crm.run_torch` drops.

    `metric_scale` is the single scalar the official `infer()` multiplies into
    every depth/point pixel (v2.py:316-320), so it is the whole story behind
    the teaser q8_0 outlier; reading it needs `forward()` because `infer()`
    folds it into the outputs and does not return it (same reason
    `spy_torch_moge3_refiner.py` reads `fwd["metric_scale"]`).
    """
    if arch == "moge3":
        # v3 imports flex_gemm at MODULE scope, so importing it for a moge2 run
        # would fail on an interpreter that has no reason to have it.
        from moge.model.v3 import MoGeModel as cls
    else:
        from moge.model.v2 import MoGeModel as cls
    ckpt = REPO / "models" / "pytorch" / arch / "model.pt"
    m = cls.from_pretrained(str(ckpt)).eval().float()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = m.to(dev)
    fwd_kwargs = dict(num_tokens=num_tokens)
    infer_kwargs = dict(num_tokens=num_tokens, resolution_level=9,
                        force_projection=True, apply_mask=False,
                        use_fp16=False)
    if arch == "moge3":
        # Stage A: the refiner is not in the GGUF, so the reference must not
        # use it either (same rule as compare_reconstruction_moge.py).
        fwd_kwargs["refine_steps"] = 0
        infer_kwargs["refine_steps"] = 0
    with torch.no_grad():
        fwd = m.forward(image.to(dev), **fwd_kwargs)
        out = m.infer(image.to(dev), **infer_kwargs)
    scale = fwd.get("metric_scale")
    return (out["points"].float().cpu().numpy(),
            out["depth"].float().cpu().numpy(),
            out["mask"].cpu().numpy(),
            out["intrinsics"].float().cpu().numpy(),
            None if scale is None else float(scale.reshape(-1)[0]))


def rel(a, b, floor=1e-6):
    return float(np.median(np.abs(a - b) / np.maximum(np.abs(b), floor)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="moge2", choices=["moge2", "moge3"])
    ap.add_argument("--image", required=True)
    ap.add_argument("--res", type=int, default=518)
    ap.add_argument("--native", action="store_true")
    ap.add_argument("--num-tokens", type=int, default=3600)
    ap.add_argument("--quants", default="f16,q8_0")
    ap.add_argument("--with-cpu", action="store_true",
                    help="add the build-cpu arm (slow: ~2.5 s/iter at 518)")
    ap.add_argument("--cuda-dequant-prefixes", default="",
                    help="comma-separated MAPGGML_CUDA_DEQUANT_PREFIXES "
                         "values; one extra CUDA arm per value. This is the "
                         "prefix-attribution sweep pi4 used to find its scale "
                         "head: the CUDA quantized GEMMs also quantize the "
                         "ACTIVATION (MMQ -> q8_1), so which prefix is staged "
                         "as F32 decides the q8_0 tier's accuracy.")
    ap.add_argument("--cuda-dequant-only", action="store_true",
                    help="drop the plain cuda / --f32-accuracy / vulkan arms "
                         "and run ONLY the --cuda-dequant-prefixes sweep")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    crm.ensure_interpreter(args.arch)

    if args.native:
        image = crm.load_image_native(args.image)
        out_h, out_w = image.shape[-2:]
        base_h, base_w = crm.official_grid(args.num_tokens, out_h, out_w)
        enc_h, enc_w = base_h * 14, base_w * 14
        cpp_in = F.interpolate(image, (enc_h, enc_w), mode="bilinear",
                               align_corners=False, antialias=True)
        cpp_res, cpp_out = enc_h, (out_h, out_w)
        geometry = (f"native {out_h}x{out_w}, official grid {base_h}x{base_w} "
                    f"(num_tokens={args.num_tokens}) -> encoder {enc_h}x{enc_w}")
        tokens = args.num_tokens
    else:
        image = crm.load_image(args.image, args.res)
        cpp_in, cpp_res, cpp_out = image, args.res, None
        geometry = f"square {args.res}x{args.res}"
        tokens = (args.res // 14) * (args.res // 14)

    print(f"geometry: {geometry}   encoder tokens: {tokens}", flush=True)
    tpts, tdep, tmsk, tkn, tscale = run_torch_full(image, args.arch, tokens)
    print(f"torch: fx {float(tkn[0, 0, 0]):.7f}  scale {tscale:.7f}  "
          f"mask px {int(tmsk.sum())}", flush=True)

    arms = []
    if not args.cuda_dequant_only:
        arms += [("cuda", REPO / "build-cuda/bin/vggt-cli", (), None),
                 ("cuda --f32-accuracy", REPO / "build-cuda/bin/vggt-cli",
                  ("--f32-accuracy",), None),
                 ("vulkan", REPO / "build-vulkan/bin/vggt-cli", (), None)]
        if args.with_cpu:
            arms.append(("cpu", REPO / "build-cpu/bin/vggt-cli", (), None))
    for p in [x for x in args.cuda_dequant_prefixes.split(";") if x]:
        arms.append((f"cuda dq[{p}]", REPO / "build-cuda/bin/vggt-cli", (),
                     {"MAPGGML_CUDA_DEQUANT_PREFIXES": p}))

    rows = []
    for q in args.quants.split(","):
        gguf = REPO / "models" / "gguf" / f"{args.arch}-{q}.gguf"
        if not gguf.exists():
            print(f"skip {q}: {gguf} missing")
            continue
        for label, cli, extra, env in arms:
            if not Path(cli).exists():
                print(f"skip {label}: {cli} missing")
                continue
            pts, dep, msk, kn, sc = run_cpp(str(cli), str(gguf), cpp_in,
                                            cpp_res, out_size=cpp_out,
                                            extra=extra, env=env)
            rows.append(dict(
                quant=q, arm=label,
                depth_med_rel=rel(dep, tdep),
                points_med_rel=rel(pts, tpts),
                mask_disagree=float((msk != tmsk).mean()),
                fx_rel=abs(float(kn[0, 0, 0]) - float(tkn[0, 0, 0]))
                / float(tkn[0, 0, 0]),
                scale=float(sc[0]),
                scale_rel=(abs(float(sc[0]) - tscale) / tscale
                           if tscale else float("nan")),
                mask_px=int(msk.sum())))
            print(f"  {q:5s} {label:22s} depth {rows[-1]['depth_med_rel']:.5f}"
                  f"  points {rows[-1]['points_med_rel']:.5f}"
                  f"  fx_rel {rows[-1]['fx_rel']:.5f}"
                  f"  mask {rows[-1]['mask_disagree']:.6f}"
                  f"  scale_rel {rows[-1]['scale_rel']:.5f}", flush=True)

    if not rows:
        raise SystemExit("no arm produced a row")

    hdr = ("| quant | arm | depth med_rel | points med_rel | mask disagree "
           "| fx rel | scale rel |")
    print("\n" + hdr)
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        print(f"| {r['quant']} | {r['arm']} | {r['depth_med_rel']:.5f} | "
              f"{r['points_med_rel']:.5f} | {r['mask_disagree']:.6f} | "
              f"{r['fx_rel']:.5f} | {r['scale_rel']:.5f} |")

    if args.out:
        Path(args.out).write_text(json.dumps(dict(
            arch=args.arch, image=args.image, geometry=geometry,
            encoder_tokens=tokens, torch_fx=float(tkn[0, 0, 0]),
            torch_scale=tscale, torch_mask_px=int(tmsk.sum()), rows=rows),
            indent=2) + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
