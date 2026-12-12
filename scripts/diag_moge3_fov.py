#!/usr/bin/env python3
"""Per-image fov_x diagnostic: is the cpp-vs-torch `fov_x` delta chaos or bias?

Why this exists
---------------
RESULTS.md 14.1 says the six f16 rows over 1e-2 are all `fov_x` and calls them
"the same chaotic-metric family moge2 shows", but also says outright: *"No
per-sample diagnostic was run for moge3 ... this is a mechanism-consistent
reading, not a proven root cause."*

The aggregate cannot settle it. `metrics.py` defines

    deviation = rad2deg(pred_fov_x - gt_fov_x).item()      # MEAN, signed
    mae       = rad2deg(pred_fov_x - gt_fov_x).abs().mean() # MEAN, absolute

so the cpp-vs-torch delta of a `deviation` row is mean_i(delta_i) over the
benchmark's images. A zero-mean chaotic spread and a systematic bias produce
the SAME aggregate. Only the per-image delta_i distribution separates them:

    * zero-mean, wide  -> chaos confirmed; nothing to fix
    * signed, tight    -> a REAL bias, i.e. a genuine accuracy misalignment

This script reuses the harness's own `EvalDataLoaderPipeline` and its own two
`Baseline.load` entry points, so the preprocessing, the resolution_level=9
patch grid and the `refine_steps=0` reference are the harness's, not this
file's. It deliberately does NOT use the harness's `--dump_pred`: that path
writes `points.exr` unconditionally and the OpenCV 5.0.0 in the flex_gemm
interpreter has no EXR writer, so it dies on the first sample.

Usage:
  MAPGGML_PYTHON=... python3 scripts/diag_moge3_fov.py \
      --benchmarks Sintel --subset 5 --out benchmarks/results/moge3/fovdiag
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
MOGE_SRC = REPO / "third_party" / "moge-src"
sys.path.insert(0, str(MOGE_SRC))
sys.path.insert(0, str(REPO / "scripts"))

from moge.test.dataloader import EvalDataLoaderPipeline  # noqa: E402
from moge.utils.geometry_torch import intrinsics_to_fov  # noqa: E402
from moge.utils.tools import import_file_as_module  # noqa: E402

import bench_moge_official as bmo  # noqa: E402  (ARCH/config reuse only)


def load_baseline(path, extra):
    module = import_file_as_module(str(path), Path(path).stem)
    return module.Baseline.load.main(list(extra), standalone_mode=False)


def fov_x_of(pred):
    return float(np.rad2deg(intrinsics_to_fov(pred["intrinsics"])[0].item()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="moge3", choices=sorted(bmo.ARCH))
    ap.add_argument("--benchmarks", default="Sintel")
    ap.add_argument("--subset", type=int, default=5)
    ap.add_argument("--resolution-level", type=int, default=9)
    ap.add_argument("--num-tokens", type=int, default=0)
    ap.add_argument("--cli", default=str(REPO / "build-cuda" / "bin" / "vggt-cli"))
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--pretrained", default=None)
    ap.add_argument("--out", default=str(REPO / "benchmarks" / "results" /
                                         "moge3" / "fovdiag"))
    a = ap.parse_args()

    spec = bmo.ARCH[a.arch]
    a.gguf = a.gguf or str(REPO / "models" / "gguf" / spec["gguf"])
    a.pretrained = a.pretrained or str(
        REPO / "models" / "pytorch" / a.arch / "model.pt")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)

    cfg, skipped = bmo.build_config(a.subset,
                                    [b for b in a.benchmarks.split(",") if b],
                                    spec["config"])
    if skipped:
        print(f"skipped (no local data): {', '.join(skipped)}", flush=True)

    print("loading torch baseline ...", flush=True)
    t_extra = ["--version", spec["version"], "--pretrained", a.pretrained,
               "--resolution_level", str(a.resolution_level)]
    if spec["refine_steps"] is not None:
        t_extra += ["--refine_steps", str(spec["refine_steps"])]
    if a.num_tokens:
        t_extra += ["--num_tokens", str(a.num_tokens)]
    torch_b = load_baseline(bmo.TORCH_BASELINE, t_extra)

    print("loading cpp baseline ...", flush=True)
    c_extra = ["--cli", str(Path(a.cli).resolve()),
               "--gguf", str(Path(a.gguf).resolve()),
               "--resolution_level", str(a.resolution_level),
               "--work_dir", str(work.resolve())]
    if a.num_tokens:
        c_extra += ["--num_tokens", str(a.num_tokens)]
    cpp_b = load_baseline(bmo.CPP_BASELINE, c_extra)

    rows = []
    for bench, bcfg in cfg.items():
        with EvalDataLoaderPipeline(**bcfg) as pipe:
            n = len(pipe)
            print(f"{bench}: {n} samples", flush=True)
            for i in range(n):
                s = pipe.get()
                s = {k: v.to(torch_b.device) if isinstance(v, torch.Tensor)
                     else v for k, v in s.items()}
                img = s["image"]
                gt_fov = float(np.rad2deg(
                    intrinsics_to_fov(s["intrinsics"])[0].item()))
                with torch.inference_mode():
                    # `infer_for_evaluation` drops everything but points/depth/
                    # intrinsics, so call the baseline's OWN `_infer` (the exact
                    # call it wraps) to also get the mask, which is the focal
                    # fit's sample set.
                    tp = torch_b._infer(img, None, False)
                    cp = cpp_b.infer_for_evaluation(img)
                tf, cf = fov_x_of(tp), fov_x_of(cp)
                # The mask is the fit's SAMPLE SET: `recover_focal_shift` keeps
                # only masked pixels of the 64x64 downsample, so a systematic
                # mask difference biases focal/shift directly. Record both sides'
                # valid counts and the recovered fx so the delta can be tested
                # against them.
                tm = (tp["mask"].reshape(-1) > 0.5) if "mask" in tp else None
                cm = (cp["mask"].reshape(-1) > 0.5) if "mask" in cp else None
                tfx = float(tp["intrinsics"].reshape(-1)[0])
                cfx = float(cp["intrinsics"].reshape(-1)[0])
                rows.append({"benchmark": bench, "i": i,
                             "filename": s.get("filename", ""),
                             "gt_fov_x": gt_fov, "torch_fov_x": tf,
                             "cpp_fov_x": cf, "delta": cf - tf,
                             "torch_err": tf - gt_fov,
                             "cpp_err": cf - gt_fov,
                             "torch_fx": tfx, "cpp_fx": cfx,
                             "torch_mask_px": int(tm.sum()) if tm is not None else None,
                             "cpp_mask_px": int(cm.sum()) if cm is not None else None,
                             "mask_px_delta": (int(cm.sum()) - int(tm.sum()))
                                              if (tm is not None and cm is not None) else None,
                             "mask_disagree": float((tm != cm).float().mean())
                                              if (tm is not None and cm is not None) else None})
                if i % 25 == 0:
                    print(f"  [{i}/{n}] delta={cf - tf:+.5f}", flush=True)

    (out / f"fov_per_image_{a.arch}.json").write_text(
        json.dumps(rows, indent=2))

    d = np.array([r["delta"] for r in rows])
    te = np.array([r["torch_err"] for r in rows])
    ce = np.array([r["cpp_err"] for r in rows])
    summary = {
        "n": len(rows),
        "delta_mean": float(d.mean()),
        "delta_std": float(d.std()),
        "delta_median": float(np.median(d)),
        "delta_absmax": float(np.abs(d).max()),
        "delta_p95_abs": float(np.percentile(np.abs(d), 95)),
        "frac_same_sign_as_mean": float((np.sign(d) ==
                                         np.sign(d.mean())).mean()),
        "delta_t_stat": float(d.mean() / (d.std() / np.sqrt(len(d)))),
        "torch_deviation": float(te.mean()),
        "cpp_deviation": float(ce.mean()),
        "deviation_delta": float(ce.mean() - te.mean()),
        "torch_mae": float(np.abs(te).mean()),
        "cpp_mae": float(np.abs(ce).mean()),
        "mae_delta": float(np.abs(ce).mean() - np.abs(te).mean()),
        "fx_rel_mean": float(np.mean([r["cpp_fx"] / r["torch_fx"] - 1
                                      for r in rows])),
        "mask_px_delta_mean": float(np.mean([r["mask_px_delta"] for r in rows
                                             if r["mask_px_delta"] is not None]))
                               if any(r["mask_px_delta"] is not None for r in rows) else None,
        "mask_disagree_mean": float(np.mean([r["mask_disagree"] for r in rows
                                             if r["mask_disagree"] is not None]))
                               if any(r["mask_disagree"] is not None for r in rows) else None,
        "corr_delta_vs_mask_px_delta": float(np.corrcoef(
            d, np.array([r["mask_px_delta"] for r in rows], dtype=float))[0, 1])
            if all(r["mask_px_delta"] is not None for r in rows) else None,
        "corr_delta_vs_fx_rel": float(np.corrcoef(
            d, np.array([r["cpp_fx"] / r["torch_fx"] - 1 for r in rows]))[0, 1]),
    }
    (out / f"fov_summary_{a.arch}.json").write_text(
        json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
