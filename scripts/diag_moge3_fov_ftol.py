#!/usr/bin/env python3
"""Mechanism test for the moge3 fov_x bias: solver tolerance, not chaos.

`diag_moge3_fov.py` established that the cpp-vs-torch `fov_x` delta is a
SYSTEMATIC one-signed offset (Sintel subset-5, n=213: mean -0.0666 deg, 93.4%
negative, t=-24.4, flat across the model's own error quartiles), which
falsifies the "chaotic metric" reading in RESULTS.md 14.1.

This script tests the candidate mechanism. The two sides solve the SAME
least-squares problem on (nearly) the same point map, but stop differently:

    torch  scipy.optimize.least_squares(..., x0=0, ftol=1e-3, method='lm')
    cpp    a hand-written damped LM, analytic gradient + Gauss-Newton Hessian,
           up to 200 iterations (src/vggt_graph.cpp::lm_shift)

`ftol=1e-3` is a LOOSE stopping criterion: MINPACK halts as soon as the
relative cost reduction drops below 0.1%. The cpp solver keeps going. Two
different stopping points on one descent path produce a one-signed offset
whose sign and rough size are properties of the problem, not of the scene --
exactly the scene-independent constant the per-image data shows.

The test: take torch's OWN point map, run the official solve at ftol=1e-3 and
at a much tighter tolerance, and measure the fov_x difference. If the tight
solve lands near the cpp value, the bias is the tolerance, and the cpp is
simply solving the reference's own objective more precisely.

A guard assertion re-runs the official `solve_optimal_focal_shift` and checks
this file's ftol=1e-3 path reproduces it, so a transcription error cannot
masquerade as a finding.
"""
import argparse
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
MOGE_SRC = REPO / "third_party" / "moge-src"
sys.path.insert(0, str(MOGE_SRC))
sys.path.insert(0, str(REPO / "scripts"))

from moge.test.dataloader import EvalDataLoaderPipeline  # noqa: E402
from moge.utils.geometry_numpy import solve_optimal_focal_shift  # noqa: E402
from moge.utils.geometry_torch import normalized_view_plane_uv  # noqa: E402

import bench_moge_official as bmo  # noqa: E402


def solve_with_ftol(uv, xyz, ftol):
    """`solve_optimal_focal_shift` with a parameterised ftol (same body)."""
    from scipy.optimize import least_squares
    uv2, xy, z = uv.reshape(-1, 2), xyz[..., :2].reshape(-1, 2), xyz[..., 2].reshape(-1)

    def fn(uv, xy, z, shift):
        xy_proj = xy / (z + shift)[:, None]
        f = (xy_proj * uv).sum() / np.square(xy_proj).sum()
        return (f * xy_proj - uv).ravel()

    sol = least_squares(partial(fn, uv2, xy, z), x0=0, ftol=ftol, method="lm")
    shift = sol["x"].squeeze().astype(np.float32)
    xy_proj = xy / (z + shift)[:, None]
    focal = (xy_proj * uv2).sum() / np.square(xy_proj).sum()
    return float(shift), float(focal)


def focal_to_fov_x_deg(focal, ar):
    fx = focal / 2 * (1 + ar ** 2) ** 0.5 / ar
    return float(np.rad2deg(2 * np.arctan(0.5 / fx)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="moge3", choices=sorted(bmo.ARCH))
    ap.add_argument("--benchmarks", default="Sintel")
    ap.add_argument("--subset", type=int, default=40)
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--resolution-level", type=int, default=9)
    ap.add_argument("--pretrained", default=None)
    ap.add_argument("--out", default=str(REPO / "benchmarks" / "results" /
                                         "moge3" / "fovdiag"))
    a = ap.parse_args()

    spec = bmo.ARCH[a.arch]
    a.pretrained = a.pretrained or str(
        REPO / "models" / "pytorch" / a.arch / "model.pt")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from moge.model.v3 import MoGeModel
    model = MoGeModel.from_pretrained(a.pretrained).to("cuda").eval()
    min_t, max_t = model.num_tokens_range
    num_tokens = int(min_t + (a.resolution_level / 9) * (max_t - min_t))
    print(f"num_tokens={num_tokens}", flush=True)

    cfg, _ = bmo.build_config(a.subset,
                              [b for b in a.benchmarks.split(",") if b],
                              spec["config"])
    rows = []
    for bench, bcfg in cfg.items():
        with EvalDataLoaderPipeline(**bcfg) as pipe:
            n = min(a.limit, len(pipe))
            print(f"{bench}: using {n} samples", flush=True)
            for i in range(n):
                s = pipe.get()
                img = s["image"].to("cuda")
                # `forward` wants (B,C,H,W); the pipeline hands out (C,H,W)
                if img.ndim == 3:
                    img = img[None]
                with torch.inference_mode():
                    o = model.forward(img, num_tokens=num_tokens, refine_steps=0)
                pts = o["points"].float()
                mask = o["mask"].float() > 0.5
                B, H, W, _ = pts.shape
                ar = W / H

                # exactly recover_focal_shift's 64x64 nearest downsample
                p_lr = F.interpolate(pts.permute(0, 3, 1, 2), (64, 64),
                                     mode="nearest").permute(0, 2, 3, 1)
                uv = normalized_view_plane_uv(W, H, dtype=pts.dtype,
                                             device=pts.device)
                uv_lr = F.interpolate(uv.unsqueeze(0).permute(0, 3, 1, 2),
                                      (64, 64), mode="nearest"
                                      ).squeeze(0).permute(1, 2, 0)
                m_lr = F.interpolate(mask.to(torch.float32).unsqueeze(1),
                                     (64, 64), mode="nearest").squeeze(1) > 0

                p_np = p_lr[0].cpu().numpy()[m_lr[0].cpu().numpy()]
                u_np = uv_lr.cpu().numpy()[m_lr[0].cpu().numpy()]

                s_off, f_off = solve_optimal_focal_shift(u_np, p_np)
                s_lo, f_lo = solve_with_ftol(u_np, p_np, 1e-3)
                s_ti, f_ti = solve_with_ftol(u_np, p_np, 1e-14)

                assert abs(f_lo - float(f_off)) < 1e-9 * max(1.0, abs(f_lo)), \
                    f"ftol=1e-3 path does not reproduce the official solve: " \
                    f"{f_lo} vs {f_off}"

                fov_lo = focal_to_fov_x_deg(f_lo, ar)
                fov_ti = focal_to_fov_x_deg(f_ti, ar)
                rows.append({"i": i, "focal_loose": f_lo, "focal_tight": f_ti,
                             "shift_loose": s_lo, "shift_tight": s_ti,
                             "fov_loose": fov_lo, "fov_tight": fov_ti,
                             "fov_delta_tight_minus_loose": fov_ti - fov_lo})
                print(f"  [{i}] fov loose={fov_lo:.5f} tight={fov_ti:.5f} "
                      f"delta={fov_ti - fov_lo:+.5f}", flush=True)

    (out / "ftol_mechanism.json").write_text(json.dumps(rows, indent=2))
    d = np.array([r["fov_delta_tight_minus_loose"] for r in rows])
    summ = {
        "n": len(rows),
        "fov_delta_mean": float(d.mean()),
        "fov_delta_std": float(d.std()),
        "frac_negative": float((d < 0).mean()),
        "delta_t_stat": float(d.mean() / (d.std() / np.sqrt(len(d)))),
    }
    (out / "ftol_mechanism_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    sys.exit(main())
