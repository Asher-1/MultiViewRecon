#!/usr/bin/env python3
"""Two-sided parity check for the C++ multimodal prior path.

Generates one fixed ETH3D batch (official ETH3DWAI sampler, seed 777), runs
the official PyTorch wrapper with the requested prior modalities, runs the
C++ CLI on the identical frames + prior files, and compares every official
output field. Used to gate mapanything / pi3x prior branches across
quantization tiers and backends (CPU / CUDA / Vulkan).

Layout contract (both sides):
  frames          (S, 3, H, W) f32 row-major (CLI --bin order)
  rays            (S, H, W, 3) f32 row-major (per-view ray directions)
  depth           (S, H, W) f32 row-major
                    mapanything: depth_along_ray (official forward key)
                    pi3x:        z-depth map (`depthmap` = depth_along_ray*ray_z)
  intrinsics      (S, 3, 3) row-major pixel K (pi3x)
  pose_quats/_t   (S, 4)/(S, 3) mapanything xyzw c2w
  poses           (S, 4, 4) row-major OpenCV c2w (pi3x)
  outputs         CLI per-view files are (S, ...) row-major, view fastest.

Usage:
  python3 scripts/test_multimodal_parity.py --arch mapanything \
      --cli build-cuda/bin/vggt-cli --gguf models/gguf/mapanything-f16.gguf \
      --quant f16 --out-dir /tmp/multimodal_parity
  python3 scripts/test_multimodal_parity.py --arch pi3x \
      --cli build-cuda/bin/vggt-cli --gguf models/gguf/pi3x-f16.gguf \
      --quant f16 --out-dir /tmp/multimodal_parity
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

if not hasattr(np.linalg, "linalg"):
    np.linalg.linalg = np.linalg

CPP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CPP / "scripts"))
sys.path.insert(0, str(CPP / "third_party" / "mapanything-src"))

import bench_multiview_fleet as bmf  # noqa: E402
import bench_official_eth3d as boe  # noqa: E402

RES = {"mapanything": "518x336", "pi3x": "518x336"}


def _load_f32(path: Path, shape) -> np.ndarray:
    return np.fromfile(path, dtype=np.float32).reshape(shape)


def _quat_to_rot(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        1 - 2 * (y * y + z * z),
        2 * (x * y - z * w),
        2 * (x * z + y * w),
        2 * (x * y + z * w),
        1 - 2 * (x * x + z * z),
        2 * (y * z - x * w),
        2 * (x * z - y * w),
        2 * (y * z + x * w),
        1 - 2 * (x * x + y * y),
    ], axis=-1).reshape(q.shape[:-1] + (3, 3))


def _rep(name: str, cpp: np.ndarray, ref: np.ndarray,
         thr_med: float, floor: float = 0.05) -> bool:
    a = np.asarray(cpp, dtype=np.float64).ravel()
    b = np.asarray(ref, dtype=np.float64).ravel()
    if a.size != b.size:
        print(f"  {name:18s} SIZE MISMATCH cpp={a.size} ref={b.size} [FAIL]")
        return False
    ad = np.abs(a - b)
    med = float(np.median(ad / np.maximum(np.abs(b), floor)))
    ok = med < thr_med
    print(f"  {name:18s} max {ad.max():.5g}  med_rel {med:.5g}  "
          f"(gate med < {thr_med:g})" + ("" if ok else "  [FAIL]"))
    return ok


def _rep_scalar(name: str, cpp: float, ref: float, thr: float) -> bool:
    rel = abs(cpp - ref) / max(abs(ref), 1e-12)
    ok = rel < thr
    print(f"  {name:18s} ref {ref:.7f}  cpp {cpp:.7f}  rel {rel:.6f}  "
          f"(gate < {thr:g})" + ("" if ok else "  [FAIL]"))
    return ok


def _make_batch(args, S: int, H: int, W: int):
    class A:
        pass
    a = A()
    a.resolution = f"{W}x{H}"
    a.data_root = args.data_root
    a.metadata_dir = args.metadata_dir
    a.sets_per_pair = 1
    counts = bmf.scene_frame_counts(Path(args.data_root))
    scenes = sorted(counts)[:1]
    loader = bmf.make_loader(a, S, scenes)
    batch = next(iter(loader))
    for view in batch:
        view["idx"] = view["idx"][2:]
    for view in batch:
        for k in list(view.keys()):
            if k not in bmf.IGNORE:
                view[k] = view[k].cuda(non_blocking=True)
    return batch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=sorted(RES), required=True)
    ap.add_argument("--cli", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--quant", default="f16",
                    choices=["f16", "q8_0", "q6_K", "q5_K"])
    ap.add_argument("--views", type=int, default=2)
    ap.add_argument("--resolution", default=None)
    ap.add_argument("--out-dir", default="/tmp/multimodal_parity")
    ap.add_argument("--data-root",
                    default=str(CPP / "data/map-anything-benchmarking/"
                                "eth3d_extracted"))
    ap.add_argument("--metadata-dir",
                    default=str(CPP / "data/map-anything-benchmarking/"
                                "metadata"))
    ap.add_argument("--ma-ckpt", default=str(CPP / "models/pytorch/mapanything"))
    ap.add_argument("--pi3x-ckpt", default=str(CPP / "models/pytorch/pi3x"))
    ap.add_argument("--ref-dir", default=None,
                    help="cache directory for torch reference arrays "
                         "(default: <out-dir>/ref_<arch>)")
    args = ap.parse_args()
    res = args.resolution or RES[args.arch]
    W, H = (int(x) for x in res.split("x"))
    S = args.views
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ref_dir = Path(args.ref_dir) if args.ref_dir else out / f"ref_{args.arch}"
    ref_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(777)
    np.random.seed(777)
    batch = _make_batch(args, S, H, W)

    # ---- write the exact C++ prior files from the batch ----
    def stack01(key):
        return torch.stack([v[key] for v in batch], dim=1)[0].contiguous()

    def host(t):
        return t.detach().float().cpu().numpy().astype(np.float32)

    frames = torch.stack([v["img"] for v in batch], dim=1)[0].contiguous()
    host(frames).tofile(out / "frames.bin")
    cli_args = [args.cli, "--model", args.gguf, "--bin", str(out / "frames.bin"),
                "--H", str(H), "--W", str(W), "--S", str(S),
                "--out-prefix", str(out / "cpp")]
    if args.arch == "mapanything":
        host(stack01("ray_directions_cam")).tofile(out / "rays.bin")
        dep = stack01("depth_along_ray")
        if dep.ndim == 4 and dep.shape[-1] == 1:
            dep = dep[..., 0]
        host(dep).tofile(out / "depth.bin")
        host(stack01("camera_pose_quats")).tofile(out / "quats.bin")
        host(stack01("camera_pose_trans")).tofile(out / "trans.bin")
        cli_args += ["--rays", str(out / "rays.bin"),
                     "--depth", str(out / "depth.bin"),
                     "--pose-quats", str(out / "quats.bin"),
                     "--pose-trans", str(out / "trans.bin"),
                     "--is-metric-scale", "1"]
    else:
        host(stack01("camera_intrinsics")).tofile(out / "intrinsics.bin")
        dep = stack01("depthmap")
        if dep.ndim == 4 and dep.shape[-1] == 1:
            dep = dep[..., 0]
        host(dep).tofile(out / "depth.bin")
        host(stack01("camera_pose")).tofile(out / "poses.bin")
        cli_args += ["--intrinsics", str(out / "intrinsics.bin"),
                     "--depth", str(out / "depth.bin"),
                     "--poses", str(out / "poses.bin"),
                     "--is-metric-scale", "1"]

    # ---- torch reference (cache) ----
    ref_manifest = ref_dir / f"ready_{S}_{H}_{W}.txt"
    if not ref_manifest.exists():
        if args.arch == "mapanything":
            wrapper = boe.MapAnythingLocalWrapper(args.ma_ckpt)
            modes = {"rays", "depth", "poses"}
        else:
            wrapper = boe.Pi3XLocalWrapper(args.pi3x_ckpt)
            modes = {"intrinsics", "depth", "poses"}
        with torch.no_grad():
            res_list = wrapper(batch, prior_modes=modes)
        keys = ("pts3d", "pts3d_cam", "ray_directions", "depth_along_ray",
                "conf", "non_ambiguous_mask", "non_ambiguous_mask_logits")
        saved = {}
        for k in keys:
            if k in res_list[0]:
                arr = torch.stack(
                    [r[k].reshape(-1) for r in res_list]).reshape(
                        (S,) + tuple(res_list[0][k].shape[1:]))
                arr = arr.detach().float().cpu().numpy()
                saved[k] = arr
                arr.tofile(ref_dir / f"{k}.bin")
        # 4x4 camera poses from cam_trans/cam_quats (official wrapper keys)
        if "cam_trans" in res_list[0]:
            trans = torch.stack([r["cam_trans"].reshape(-1) for r in res_list])
            quats = torch.stack([r["cam_quats"].reshape(-1) for r in res_list])
            tn = trans.detach().float().cpu().numpy().reshape(S, 3)
            qn = quats.detach().float().cpu().numpy().reshape(S, 4)
            R = _quat_to_rot(qn)
            P = np.zeros((S, 4, 4), dtype=np.float32)
            P[:, :3, :3] = R
            P[:, :3, 3] = tn
            P[:, 3, 3] = 1
            P.tofile(ref_dir / "pose.bin")
            saved["pose"] = np.asarray(P)
        if "metric_scaling_factor" in res_list[0]:
            ms = float(res_list[0]["metric_scaling_factor"].reshape(-1)[0])
            np.asarray([ms], dtype=np.float32).tofile(ref_dir / "scale.bin")
            saved["scale"] = np.asarray([ms], dtype=np.float32)
        (ref_dir / f"ready_{S}_{H}_{W}.txt").write_text(
            ",".join(sorted(saved)) + "\n")
    else:
        keys_txt = ref_manifest.read_text().strip().split(",")
        saved = {}

    def ref(name, shape):
        if name in saved:
            return saved[name]
        return _load_f32(ref_dir / f"{name}.bin", shape)

    # ---- run C++ ----
    proc = subprocess.run(cli_args, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        print("CLI FAILED:\n" + proc.stderr[-2000:])
        raise SystemExit(1)

    scale = {"f16": 1.0, "q8_0": 3.0, "q6_K": 3.0, "q5_K": 6.0}[args.quant]
    ok = True
    print(f"== {args.arch} {args.quant} {args.cli} ==")
    if args.arch == "mapanything":
        ok &= _rep("rays",
                   _load_f32(out / "cpp.ray_directions.bin", (S, H, W, 3)),
                   ref("ray_directions", (S, H, W, 3)),
                   0.010 * scale)
        ok &= _rep("depth_along_ray",
                   _load_f32(out / "cpp.depth_along_ray.bin", (S, H, W)),
                   ref("depth_along_ray", (S, H, W, 1))[..., 0],
                   0.015 * scale)
        ok &= _rep("pts3d_cam",
                   _load_f32(out / "cpp.local_points.bin", (S, H, W, 3)),
                   ref("pts3d_cam", (S, H, W, 3)),
                   0.020 * scale)
        ok &= _rep("depth_z",
                   _load_f32(out / "cpp.depth.bin", (S, H, W)),
                   ref("pts3d_cam", (S, H, W, 3))[..., 2],
                   0.020 * scale)
        ok &= _rep("pts3d",
                   _load_f32(out / "cpp.points.bin", (S, H, W, 3)),
                   ref("pts3d", (S, H, W, 3)),
                   0.025 * scale)
        ok &= _rep("conf",
                   _load_f32(out / "cpp.conf.bin", (S, H, W)),
                   ref("conf", (S, H, W)),
                   0.015 * scale, floor=0.5)
        ok &= _rep_scalar("scale",
                          float(_load_f32(out / "cpp.scale.bin", (1,))[0]),
                          float(ref("scale", (1,))[0]),
                          0.015 * scale)
        if ref_dir.joinpath("pose.bin").exists():
            cpose = _load_f32(out / "cpp.pose.bin", (S, 4, 4))
            rpose = ref("pose", (S, 4, 4))
            ok &= _rep("pose", cpose, rpose, 0.020 * scale, floor=0.05)
        if ref_dir.joinpath("non_ambiguous_mask.bin").exists():
            c = _load_f32(out / "cpp.non_ambiguous_mask.bin", (S, H, W))
            r = ref("non_ambiguous_mask", (S, H, W))
            dis = float((c != (r > 0)).mean())
            print(f"  {'mask':18s} disagree {dis:.6f}")
            ok &= dis < 0.01 * scale
    else:
        ok &= _rep("local_points",
                   _load_f32(out / "cpp.local_points.bin", (S, H, W, 3)),
                   ref("pts3d_cam", (S, H, W, 3)),
                   0.020 * scale)
        ok &= _rep("points",
                   _load_f32(out / "cpp.points.bin", (S, H, W, 3)),
                   ref("pts3d", (S, H, W, 3)),
                   0.030 * scale)
        ok &= _rep("rays",
                   _load_f32(out / "cpp.ray_directions.bin", (S, H, W, 3)),
                   ref("ray_directions", (S, H, W, 3)),
                   0.010 * scale)
        ok &= _rep("conf",
                   _load_f32(out / "cpp.conf.bin", (S, H, W)),
                   ref("conf", (S, H, W, 1))[..., 0],
                   0.100 * scale, floor=0.5)
        ok &= _rep_scalar("scale",
                          float(_load_f32(out / "cpp.scale.bin", (1,))[0]),
                          float(ref("scale", (1,))[0]),
                          0.015 * scale)
        if ref_dir.joinpath("pose.bin").exists():
            cpose = _load_f32(out / "cpp.pose.bin", (S, 4, 4))
            rpose = ref("pose", (S, 4, 4))
            ok &= _rep("pose", cpose, rpose, 0.020 * scale, floor=0.05)
    print("  PRIOR GATE: " + ("PASS" if ok else "FAIL"))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
