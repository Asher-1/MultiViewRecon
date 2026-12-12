#!/usr/bin/env python3
"""Measure the (focal, shift) amplification that produces the moge3 fov_x bias.

Where this sits in the chain
----------------------------
* `diag_moge3_fov.py`      -- the cpp-vs-torch fov_x delta is SYSTEMATIC
                              (-0.0666 deg, 93.4% negative, t=-24.4), not the
                              "chaotic metric" RESULTS.md 14.1 claims.
* `diag_moge3_fov_ftol.py` -- scipy's ftol is exonerated (-3.2e-5 deg, 2000x
                              too small).
* `diag_moge3_fov.py` mask -- exonerated (24 of 447k pixels disagree).
* `diag_moge3_fov_decomp.py` -- the SOLVER is exonerated: a numpy port of cpp's
                              `lm_shift` reproduces MINPACK's shift to 4.5e-9
                              and fov_x to 1.1e-6 deg on torch's OWN points.
                              What remains is cpp's POINT MAP: identical solver,
                              +9.93e-4 relative focal, t = 9.55.

So the bias is a point-map difference, and the harness's own rows say the point
map agrees to ~1.5e-4 -- an order of magnitude BELOW the 1e-3 focal offset. The
only way both hold is amplification, and the mechanism is the near-degeneracy
of the (focal, shift) fit: `focal = sum(p.uv)/sum(p.p)` with `p = xy/(z+shift)`,
so a small change in the z PATTERN (not its mean) moves the optimal shift,
which moves focal.

This script measures that directly from the two sides' exported depth, without
needing a dump build. Both sides export `depth = (raw_z + shift) * metric`, so
with R = metric_cpp/metric_torch and raw_z_cpp = raw_z_torch*(1+eps_z):

    depth_cpp/depth_torch = A + B / depth_torch
    A = R*(1 + eps_z)                                  (global scale)
    B = R*metric_torch*(shift_cpp - (1+eps_z)*shift_torch)   (shift delta)

A least-squares fit per image therefore separates "the point map is globally
rescaled" (intercept != 0, a protocol/geometry bug) from "the fit landed on a
different shift" (slope != 0, amplification of a tiny structured difference).
It also reports the direct per-pixel agreement of the point maps, so the
amplification factor can be stated as a number.

Usage:
  MAPGGML_PYTHON=... python3 scripts/diag_moge3_shift.py \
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
from moge.utils.tools import import_file_as_module  # noqa: E402

import bench_moge_official as bmo  # noqa: E402  (ARCH/config reuse only)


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

    t_extra = ["--version", spec["version"], "--pretrained", a.pretrained,
               "--resolution_level", str(a.resolution_level)]
    if spec["refine_steps"] is not None:
        t_extra += ["--refine_steps", str(spec["refine_steps"])]
    torch_b = load_baseline(bmo.TORCH_BASELINE, t_extra)

    c_extra = ["--cli", str(Path(a.cli).resolve()),
               "--gguf", str(Path(a.gguf).resolve()),
               "--resolution_level", str(a.resolution_level),
               "--work_dir", str(work.resolve())]
    cpp_b = load_baseline(bmo.CPP_BASELINE, c_extra)

    rows = []
    for bench, bcfg in bmo.build_config(
            a.subset, [b for b in a.benchmarks.split(",") if b],
            spec["config"])[0].items():
        with EvalDataLoaderPipeline(**bcfg) as pipe:
            n = min(a.limit, len(pipe))
            print(f"{bench}: {n} samples", flush=True)
            for i in range(n):
                s = pipe.get()
                img = s["image"].to(torch_b.device)
                with torch.inference_mode():
                    # `_infer` is the exact call `infer_for_evaluation` wraps
                    # (apply_mask=False), but it returns the model's RAW keys
                    # (`points`/`depth`/`mask`) instead of the wrapper's
                    # `*_metric` renames, and it keeps `mask`.
                    tp = torch_b._infer(img, None, False)
                    cp = cpp_b.infer_for_evaluation(img)

                dt = tp["depth"].reshape(-1).double()
                dc = cp["depth_metric"].reshape(-1).double()
                mt = (tp["mask"].reshape(-1) > 0.5)
                mc = (cp["mask"].reshape(-1) > 0.5)
                keep = (mt & mc & (dt > 0) & (dc > 0)).cpu().numpy()
                dt, dc = dt.cpu().numpy()[keep], dc.cpu().numpy()[keep]

                y = dc / dt
                x = 1.0 / dt
                # y = A + B*x
                Am = np.stack([np.ones_like(x), x], axis=1)
                coef, *_ = np.linalg.lstsq(Am, y, rcond=None)
                pred = Am @ coef
                ss_res = float(((y - pred) ** 2).sum())
                ss_tot = float(((y - y.mean()) ** 2).sum())

                pt = tp["points"].reshape(-1, 3).double().cpu().numpy()
                pc = cp["points_metric"].reshape(-1, 3).double().cpu().numpy()
                pt, pc = pt[keep], pc[keep]
                rel = np.abs(pc / pt - 1.0)

                fxt = float(tp["intrinsics"].reshape(-1)[0])
                fxc = float(cp["intrinsics"].reshape(-1)[0])
                rows.append({
                    "i": i, "n_px": int(keep.sum()),
                    "A": float(coef[0]), "B": float(coef[1]),
                    "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0,
                    "depth_ratio_mean": float(y.mean()),
                    "depth_ratio_std": float(y.std()),
                    "pt_rel_x": float(rel[:, 0].mean()),
                    "pt_rel_y": float(rel[:, 1].mean()),
                    "pt_rel_z": float(rel[:, 2].mean()),
                    "pt_rel_z_p99": float(np.percentile(rel[:, 2], 99)),
                    "fx_rel": fxc / fxt - 1.0,
                    "depth_t_mean": float(dt.mean()),
                })
                print(f"  [{i}] A={coef[0]:.6f} B={coef[1]:+.3e} "
                      f"r2={rows[-1]['r2']:.3f} fx_rel={fxc / fxt - 1:+.3e} "
                      f"ptz_rel={rel[:, 2].mean():.2e}", flush=True)

    (out / f"shift_decomp_{a.arch}.json").write_text(json.dumps(rows, indent=2))

    def st(key):
        d = np.array([r[key] for r in rows], dtype=float)
        return {"mean": float(d.mean()), "std": float(d.std()),
                "absmax": float(np.abs(d).max())}

    summ = {"n": len(rows)}
    for k in ("A", "B", "r2", "depth_ratio_mean", "pt_rel_x", "pt_rel_y",
              "pt_rel_z", "fx_rel"):
        summ[k] = st(k)
    # B is in units of (shift delta * metric); normalise by the mean depth so
    # the shift delta is readable as a relative depth offset.
    bd = np.array([r["B"] / r["depth_t_mean"] for r in rows], dtype=float)
    summ["B_over_mean_depth"] = {"mean": float(bd.mean()),
                                 "std": float(bd.std()),
                                 "absmax": float(np.abs(bd).max())}
    summ["amplification_fx_over_ptz"] = float(
        abs(summ["fx_rel"]["mean"]) / max(summ["pt_rel_z"]["mean"], 1e-12))
    (out / f"shift_decomp_summary_{a.arch}.json").write_text(
        json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    sys.exit(main())
