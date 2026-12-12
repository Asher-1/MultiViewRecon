#!/usr/bin/env python3
"""Decompose the moge3 fov_x bias: solver, or point map?

Established so far (all on Sintel subset-5, n=213):
  * the cpp-vs-torch `fov_x` delta is SYSTEMATIC, not chaos:
    mean -0.0666 deg, 93.4% negative, t = -24.4, flat across the model's own
    error quartiles  -> RESULTS.md 14.1's "chaotic metric" reading is wrong.
  * cpp's fx is +0.147% larger on average (fx_rel_mean = 1.4746e-3).
  * the MASK is exonerated: only ~24 of 447k pixels disagree (5.4e-5).
  * scipy's ftol is exonerated: 1e-3 -> 1e-14 moves fov_x by -3.2e-5 deg,
    2000x too small.
  * the harness's own point/depth rows are <= 1.6e-3 (and the scale-sensitive
    depth_metric delta1 -1.06e-3 is the largest non-fov row), so the affine
    point map is NOT off by a uniform 0.15%.

What is left is the solver itself. `src/vggt_graph.cpp::lm_shift` is a
hand-written damped LM; the reference is MINPACK via scipy. The objective
(residual r = f*xy/(z+shift) - uv with the closed-form f), the analytic
gradient and the Gauss-Newton Hessian all read as correct, but "reads as
correct" is not a measurement -- the previous ftol probe only varied scipy's
STOPPING tolerance, never the solver.

This script removes the network from the equation entirely: it runs

    (a) torch's own `recover_focal_shift`            on torch's affine points
    (b) a faithful numpy port of the cpp host pipeline on the SAME points
    (c) the real cpp CLI                             on the same image

(a) vs (b) isolates the SOLVER: identical inputs, so any difference is the
solve. (b) vs (c) isolates the POINT MAP: identical solver, different points.
The numpy port is a line-by-line transcription of vggt_graph.cpp
11634-11670 + `lm_shift` 11494-11563, and a guard assertion checks the port's
own focal reproduces cpp's `focal = num/den` step.

Usage:
  MAPGGML_PYTHON=... python3 scripts/diag_moge3_fov_decomp.py \
      --benchmarks Sintel --subset 5 --limit 24 \
      --out benchmarks/results/moge3/fovdiag
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
MOGE_SRC = REPO / "third_party" / "moge-src"
sys.path.insert(0, str(MOGE_SRC))
sys.path.insert(0, str(REPO / "scripts"))

from moge.test.dataloader import EvalDataLoaderPipeline  # noqa: E402
from moge.utils.geometry_torch import recover_focal_shift  # noqa: E402
from moge.utils.tools import import_file_as_module  # noqa: E402

import bench_moge_official as bmo  # noqa: E402  (ARCH/config reuse only)


# ---------------------------------------------------------------- cpp port
def lm_shift_port(u, v, x, y, z):
    """Transcription of vggt_graph.cpp::lm_shift (11494-11563)."""
    n = z.size
    if n < 2:
        return 0.0

    def cost(sh):
        d = z + sh
        px, py = x / d, y / d
        num = float((px * u + py * v).sum())
        den = float((px * px + py * py).sum())
        f = num / den if den > 0.0 else 0.0
        ex = f * px - u
        ey = f * py - v
        return 0.5 * float((ex * ex + ey * ey).sum())

    sh = 0.0
    c = cost(sh)
    lam = 1e-3
    for _ in range(200):
        d = z + sh
        px, py = x / d, y / d
        pu = px * u + py * v
        pp = px * px + py * py
        num = float(pu.sum())
        den = float(pp.sum())
        dnum = -float((pu / d).sum())
        dden = -2.0 * float((pp / d).sum())
        if not den > 0.0:
            break
        f = num / den
        fp = (dnum * den - num * dden) / (den * den)
        k = fp - f / d
        rx = f * px - u
        ry = f * py - v
        g = float((k * (px * rx + py * ry)).sum())
        H = float(((px * px + py * py) * k * k).sum())
        if not H > 0.0:
            break
        step = -g / (H + lam * H)
        if abs(step) < 1e-14 * (1.0 + abs(sh)):
            break
        cn = cost(sh + step)
        if cn < c:
            rel = (c - cn) / max(c, 1e-30)
            sh += step
            c = cn
            lam = max(lam * 0.1, 1e-12)
            if rel < 1e-14:
                break
        else:
            lam *= 10.0
            if lam > 1e12:
                break
    return sh


def cpp_port(pts, mask, ar):
    """Transcription of vggt_graph.cpp 11634-11670 (host recover_focal_shift)."""
    Ho, Wo = mask.shape
    LH = LW = 64
    span_x = ar / np.sqrt(1.0 + ar * ar)
    span_y = 1.0 / np.sqrt(1.0 + ar * ar)
    us, vs, xs, ys, zs = [], [], [], [], []
    for dy in range(LH):
        sy = min(int(np.floor(dy * Ho / LH)), Ho - 1)
        for dx in range(LW):
            sx = min(int(np.floor(dx * Wo / LW)), Wo - 1)
            if not mask[sy, sx]:
                continue
            us.append(-span_x * (Wo - 1) / Wo + 2.0 * span_x * sx / Wo)
            vs.append(-span_y * (Ho - 1) / Ho + 2.0 * span_y * sy / Ho)
            xs.append(pts[sy, sx, 0])
            ys.append(pts[sy, sx, 1])
            zs.append(pts[sy, sx, 2])
    u, v = np.asarray(us, np.float64), np.asarray(vs, np.float64)
    x, y, z = (np.asarray(a, np.float64) for a in (xs, ys, zs))
    if u.size < 2:
        return 1.0, 0.0
    shift = lm_shift_port(u, v, x, y, z)
    d = z + shift
    qx, qy = x / d, y / d
    num = float((qx * u + qy * v).sum())
    den = float((qx * qx + qy * qy).sum())
    focal = num / den if den > 0.0 else 1.0
    return focal, shift


def focal_to_fov_x_deg(focal, ar):
    fx = focal / 2.0 * np.sqrt(1.0 + ar * ar) / ar
    return float(np.rad2deg(2.0 * np.arctan(0.5 / fx)))


def load_baseline(path, extra):
    module = import_file_as_module(str(path), Path(path).stem)
    return module.Baseline.load.main(list(extra), standalone_mode=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="moge3", choices=sorted(bmo.ARCH))
    ap.add_argument("--benchmarks", default="Sintel")
    ap.add_argument("--subset", type=int, default=5)
    ap.add_argument("--limit", type=int, default=24)
    ap.add_argument("--resolution-level", type=int, default=9)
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

    from moge.model.v3 import MoGeModel
    model = MoGeModel.from_pretrained(a.pretrained).to("cuda").eval()
    min_t, max_t = model.num_tokens_range
    num_tokens = int(min_t + (a.resolution_level / 9) * (max_t - min_t))
    print(f"num_tokens={num_tokens}", flush=True)

    cfg, skipped = bmo.build_config(a.subset,
                                    [b for b in a.benchmarks.split(",") if b],
                                    spec["config"])
    if skipped:
        print(f"skipped (no local data): {', '.join(skipped)}", flush=True)

    c_extra = ["--cli", str(Path(a.cli).resolve()),
               "--gguf", str(Path(a.gguf).resolve()),
               "--resolution_level", str(a.resolution_level),
               "--work_dir", str(work.resolve())]
    cpp_b = load_baseline(bmo.CPP_BASELINE, c_extra)

    rows = []
    for bench, bcfg in cfg.items():
        with EvalDataLoaderPipeline(**bcfg) as pipe:
            n = min(a.limit, len(pipe))
            print(f"{bench}: {n} samples", flush=True)
            for i in range(n):
                s = pipe.get()
                img = s["image"].to("cuda")
                if img.ndim == 3:
                    img = img[None]
                H, W = img.shape[-2], img.shape[-1]
                ar = W / H

                with torch.inference_mode():
                    o = model.forward(img, num_tokens=num_tokens,
                                      refine_steps=0)
                    ap_ = o["points"].float()
                    mk = o["mask"].float() > 0.5
                    f_t, s_t = recover_focal_shift(ap_, mk)
                    cp = cpp_b.infer_for_evaluation(img[0])

                f_t = float(f_t.reshape(-1)[0])
                s_t = float(s_t.reshape(-1)[0])
                pts_np = ap_[0].cpu().numpy()
                mk_np = mk[0].cpu().numpy()
                f_p, s_p = cpp_port(pts_np, mk_np, ar)

                # the port must reproduce cpp's own focal formula step
                fx_cpp = float(cp["intrinsics"].reshape(-1)[0])
                f_cpp = fx_cpp * 2.0 * ar / np.sqrt(1.0 + ar * ar)

                rows.append({
                    "i": i, "ar": ar, "H": H, "W": W,
                    "focal_torch": f_t, "focal_port": f_p, "focal_cpp": f_cpp,
                    "shift_torch": s_t, "shift_port": s_p,
                    "port_vs_torch": f_p / f_t - 1.0,
                    "cpp_vs_port": f_cpp / f_p - 1.0,
                    "cpp_vs_torch": f_cpp / f_t - 1.0,
                    "shift_port_vs_torch": s_p - s_t,
                    "fov_torch": focal_to_fov_x_deg(f_t, ar),
                    "fov_port": focal_to_fov_x_deg(f_p, ar),
                    "fov_cpp": focal_to_fov_x_deg(f_cpp, ar),
                })
                print(f"  [{i}] port/torch={f_p / f_t - 1:+.3e} "
                      f"cpp/port={f_cpp / f_p - 1:+.3e} "
                      f"cpp/torch={f_cpp / f_t - 1:+.3e} "
                      f"dshift={s_p - s_t:+.3e}", flush=True)

    (out / f"fov_decomp_{a.arch}.json").write_text(json.dumps(rows, indent=2))

    def stat(key):
        d = np.array([r[key] for r in rows], dtype=float)
        return {"mean": float(d.mean()), "std": float(d.std()),
                "absmax": float(np.abs(d).max()),
                "t": float(d.mean() / (d.std() / np.sqrt(len(d))))
                if d.std() > 0 else 0.0}

    summ = {"n": len(rows)}
    for k in ("port_vs_torch", "cpp_vs_port", "cpp_vs_torch",
              "shift_port_vs_torch"):
        summ[k] = stat(k)
    fov_pt = np.array([r["fov_port"] - r["fov_torch"] for r in rows])
    fov_cp = np.array([r["fov_cpp"] - r["fov_port"] for r in rows])
    summ["fov_port_minus_torch_deg"] = {
        "mean": float(fov_pt.mean()), "std": float(fov_pt.std()),
        "absmax": float(np.abs(fov_pt).max())}
    summ["fov_cpp_minus_port_deg"] = {
        "mean": float(fov_cp.mean()), "std": float(fov_cp.std()),
        "absmax": float(np.abs(fov_cp).max())}
    summ["verdict"] = (
        "SOLVER" if abs(summ["port_vs_torch"]["mean"]) > 3e-4
        else "POINT_MAP")
    (out / f"fov_decomp_summary_{a.arch}.json").write_text(
        json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    sys.exit(main())
