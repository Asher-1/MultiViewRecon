#!/usr/bin/env python3
"""MoGe-2 / MoGe-3 (monocular) end-to-end reconstruction comparison.

Official PyTorch MoGe vs the C++ ggml CLI across quantizations, on the SAME
image / protocol / metric code. Unlike the pi3 family there is NO pose: the
model is monocular, so the comparison is

  * depth   - camera-z from the recovered point map (+ shift), metric
  * mask    - binary validity (sigmoid > 0.5, plus the official depth>0 gate)
  * points  - camera-frame metric point map (force_projection rebuilds it from
              depth + the host-side intrinsics)
  * normal  - MoGe-3 ONLY (moge-2-vitl has no normal head)

and the figures are

  benchmarks/charts/<arch>/recon_depth_comparison.png
  benchmarks/charts/<arch>/recon_mask_comparison.png
  benchmarks/charts/<arch>/recon_pointcloud_comparison.png
  benchmarks/charts/<arch>/recon_normal_comparison.png   (moge3 only)
  benchmarks/charts/<arch>/recon_comparison.md

Usage (python = an env with torch; CUDA optional):
  python3 scripts/compare_reconstruction_moge.py --arch moge2 \
      --image ../data/eval/NYUv2/00000/image.jpg --res 518

  # native aspect ratio + the official grid + the non-square --out-size path
  python3 scripts/compare_reconstruction_moge.py --native --tag nyuv2_640x480 \
      --image ../data/eval/NYUv2/00000/image.jpg

  # MoGe-3 (needs an interpreter with flex_gemm — see scripts/moge_env.py;
  # the script re-execs itself into one when the current python cannot import
  # moge.model.v3)
  python3 scripts/compare_reconstruction_moge.py --arch moge3 --tag moge3_teaser

LAYOUTS (iron rule 4)
--------------------
* torch `infer()` returns `points` (H, W, 3), `depth` (H, W), `mask` (H, W),
  `intrinsics` (3, 3), `normal` (H, W, 3) at the ORIGINAL image size; C-order,
  channel axis fastest.
* the C++ `.local_points.bin` / `.depth.bin` / `.mask.bin` / `.normal.bin` are
  written by `cli.cpp` as (S, Ho, Wo, C) float32, i.e.
  `np.fromfile(...).reshape(1, Ho, Wo, C)` reads them back in the same
  convention as the torch tensors above.
* `--native` mirrors `benchmarks/baselines/mapggml_cpp_moge2.py` exactly: the
  patch grid comes from the OFFICIAL formula
  `base_h = round((num_tokens/ar)**0.5)`, `base_w = round((num_tokens*ar)**0.5)`
  (the vendored reference truncates with `int()` instead, which only agrees at
  square aspect ratios), the encoder input is the antialias-bilinear resize to
  `(base_h*14, base_w*14)`, and the head output is resized back to the ORIGINAL
  `(H, W)` — that is the `--out-size` path, and it is the only way to exercise
  the non-square geometry on both sides identically.

NORMAL-MASK ASYMMETRY (read before comparing normals)
------------------------------------------------------
Both sides run `apply_mask=False`, but they do NOT agree on what that means
for the normal map:

* torch (`v2.py` `infer`) leaves `normal` UNMASKED when `apply_mask=False` —
  the `torch.where(mask_binary, normal, 0)` line is inside the `apply_mask`
  branch.
* the C++ CLI always writes `F.normalize(...)` and zeroes the normal outside
  the mask, because a zero vector is the only sane thing to put in a file for
  an invalid pixel.

So the normal comparison is restricted to pixels where BOTH masks are valid.
Comparing the full frame would score the C++'s deliberate zeros against real
unit vectors and report a "regression" that is purely a serialization choice.
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moge_env  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
CPP = Path(__file__).resolve().parent.parent
MOGE_SRC = CPP / "third_party" / "moge-src"
sys.path.insert(0, str(MOGE_SRC))

QUANTS = ["f16", "q8_0"]


def ensure_interpreter(arch: str) -> None:
    """Re-exec under an interpreter that can import this arch's torch module.

    `moge.model.v3` imports `flex_gemm` at MODULE scope (see
    scripts/moge_env.py), so a python without it dies with an ImportError that
    has nothing to do with the comparison. Re-execing once is cheaper than
    making every caller remember the right interpreter.
    """
    if os.environ.get("MAPGGML_MOGE_REEXEC"):
        return  # already re-exec'd; never loop
    required = list(moge_env.PURE_PYTHON_DEPS)
    if arch == "moge3":
        required += list(moge_env.COMPILED_DEPS)
    p = moge_env.probe(sys.executable, tuple(required))
    if p and all(p["modules"].get(m) for m in required):
        return
    interp, shim = moge_env.resolve(need_flex_gemm=(arch == "moge3"))
    env = dict(os.environ)
    env["MAPGGML_MOGE_REEXEC"] = "1"
    if shim:
        env["PYTHONPATH"] = shim + (
            ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    print(f"re-exec under {interp}" + (f" (+shim {shim})" if shim else ""),
          flush=True)
    os.execve(interp, [interp, *sys.argv], env)


def load_image(path, res):
    """Square res x res in [0,1], torch (1,3,H,W)."""
    img = Image.open(path).convert("RGB").resize((res, res), Image.BICUBIC)
    x = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(x.transpose(2, 0, 1))[None]


def load_image(path, res):
    """Square res x res in [0,1], torch (1,3,H,W)."""
    img = Image.open(path).convert("RGB").resize((res, res), Image.BICUBIC)
    x = np.asarray(img).astype(np.float32) / 255.0
    return torch.from_numpy(x.transpose(2, 0, 1))[None]


def load_image_native(path):
    """Native size in [0,1], torch (1,3,H,W) — no resize at all."""
    x = np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(x.transpose(2, 0, 1))[None]


def official_grid(num_tokens, height, width):
    """The OFFICIAL `MoGeModel.forward` patch grid (round, not int())."""
    ar = width / height
    base_h = round((num_tokens / ar) ** 0.5)
    base_w = round((num_tokens * ar) ** 0.5)
    return base_h, base_w


def run_torch(image, arch, num_tokens=None):
    """Official torch reference for `arch`.

    moge3 uses the REAL `moge.model.v3` (not the vendored v2 the gate spy
    falls back to): the interpreter resolved by `ensure_interpreter` has
    `flex_gemm`, so the official class imports and runs the shipped 3-step
    Sparse3DUNet refiner (Triton reverse-cumprod shim installed, SPCONV TF32
    pinned off, torch fp32 pinned for parity with the fp32 reference).
    """
    if arch == "moge3":
        import moge_flexgemm_shim  # noqa: F401  (must precede v3 kernels)
        import flex_gemm.config as fgcfg
        fgcfg.SPCONV_ALLOW_TF32 = False
        from pin_fp32 import pin_fp32
        pin_fp32("compare_reconstruction_moge: moGe3 torch reference must be fp32")
        from moge.model.v3 import MoGeModel
    else:
        from moge.model.v2 import MoGeModel
    ckpt = CPP / "models" / "pytorch" / arch / "model.pt"
    m = MoGeModel.from_pretrained(str(ckpt)).eval().float()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = m.to(dev)
    if num_tokens is None:
        num_tokens = (image.shape[-2] // 14) * (image.shape[-1] // 14)
    kwargs = dict(num_tokens=num_tokens,
                  resolution_level=9, force_projection=True,
                  apply_mask=False, use_fp16=False)
    if arch == "moge3":
        # shipped tier: the same 3-step refiner the GGUF carries.
        kwargs["refine_steps"] = 3
    with torch.no_grad():
        out = m.infer(image.to(dev), **kwargs)
    normal = out.get("normal")
    return (out["points"].float().cpu().numpy(),
            out["depth"].float().cpu().numpy(),
            out["mask"].cpu().numpy(),
            out["intrinsics"].float().cpu().numpy(),
            None if normal is None else normal.float().cpu().numpy())


def run_cpp(cli, gguf, image, res, out_size=None):
    """`image` is the ENCODER input (1,3,enc_h,enc_w); `out_size` the head
    output size (defaults to the encoder size, i.e. no --out-size)."""
    with tempfile.TemporaryDirectory() as td:
        frames = Path(td) / "frames.bin"
        image.numpy().astype(np.float32).tofile(frames)
        prefix = str(Path(td) / "out")
        cmd = [cli, "--model", gguf, "--bin", str(frames),
               "--H", str(image.shape[-2]), "--W", str(image.shape[-1]),
               "--S", "1", "--out-prefix", prefix]
        if out_size is not None:
            cmd += ["--out-size", str(out_size[0]), str(out_size[1])]
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError("CLI failed:\n" + proc.stderr[-800:])
        oh, ow = out_size if out_size is not None else (res, res)
        pts = np.fromfile(prefix + ".local_points.bin",
                          dtype=np.float32).reshape(1, oh, ow, 3)
        dep = np.fromfile(prefix + ".depth.bin",
                          dtype=np.float32).reshape(1, oh, ow)
        msk = np.fromfile(prefix + ".mask.bin",
                          dtype=np.float32).reshape(1, oh, ow) > 0.5
        kn = np.fromfile(prefix + ".intrinsics.bin",
                         dtype=np.float32).reshape(1, 3, 3)
        # `.normal.bin` exists only when the GGUF carries a normal head
        # (moge3). Absence is the moge2 case, not an error.
        nrm = None
        if Path(prefix + ".normal.bin").exists():
            nrm = np.fromfile(prefix + ".normal.bin",
                              dtype=np.float32).reshape(1, oh, ow, 3)
    return pts, dep, msk, kn, nrm


def normal_metrics(nrm, ref_nrm, msk, ref_msk):
    """(median rel, mean cosine) over pixels valid on BOTH sides.

    Restricted to the intersection on purpose: the C++ writes zeros outside its
    mask while torch leaves real unit vectors there (see the module docstring),
    so a full-frame comparison would measure a serialization choice.
    """
    both = msk[0] & ref_msk[0]
    if not both.any() or nrm is None or ref_nrm is None:
        return float("nan"), float("nan")
    a, b = nrm[0][both], ref_nrm[0][both]
    cos = np.clip((a * b).sum(-1), -1.0, 1.0)
    return (float(np.median(np.abs(a - b) / np.maximum(np.abs(b), 1e-6))),
            float(cos.mean()))


def rel(a, b):
    d = np.abs(a - b)
    return float(np.median(d / np.maximum(np.abs(b), 1e-6)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="moge2", choices=["moge2", "moge3"],
                    help="moge3 adds the normal head and needs an interpreter "
                         "with flex_gemm (the script re-execs into one)")
    ap.add_argument("--image", default=str(REPO / "third_party" / "mapanything-src" / "assets" / "teaser.png"))
    ap.add_argument("--res", type=int, default=518)
    ap.add_argument("--native", action="store_true",
                    help="use the image's NATIVE size + the official round() "
                         "patch grid and exercise the non-square --out-size "
                         "path (mirrors benchmarks/baselines/mapggml_cpp_moge2.py)")
    ap.add_argument("--num-tokens", type=int, default=0,
                    help="--native only; 0 = the official resolution_level=9 "
                         "mapping (3600 for both moge-2-vitl and moge-3-vitl)")
    ap.add_argument("--tag", default="",
                    help="suffix for the output files, so several aspect "
                         "ratios can share benchmarks/charts/<arch>/")
    ap.add_argument("--cli",
                    default=str(CPP / "build-cuda" / "bin" / "vggt-cli"))
    ap.add_argument("--vulkan-cli",
                    default=str(CPP / "build-vulkan" / "bin" / "vggt-cli"),
                    help="second cpp arm, run for the SAME quants, so the "
                         "Vulkan backend's accuracy is visible in the figure "
                         "instead of only in the gate matrix. Skipped with a "
                         "notice when the binary is absent.")
    ap.add_argument("--no-vulkan", action="store_true",
                    help="CUDA-only table (the pre-2026-12-10 layout)")
    ap.add_argument("--out-dir", default=None,
                    help="default: benchmarks/charts/<arch>")
    args = ap.parse_args()

    # Before any model work: moge3's reference class imports flex_gemm.
    ensure_interpreter(args.arch)

    out = Path(args.out_dir or (CPP / "benchmarks" / "charts" / args.arch))
    out.mkdir(parents=True, exist_ok=True)
    sfx = ("_" + args.tag) if args.tag else ""

    if args.native:
        image = load_image_native(args.image)
        out_h, out_w = image.shape[-2:]
        nt = args.num_tokens or 3600
        base_h, base_w = official_grid(nt, out_h, out_w)
        enc_h, enc_w = base_h * 14, base_w * 14
        # official DINOv2Encoder.forward preprocessing (antialias on)
        enc = F.interpolate(image, (enc_h, enc_w), mode="bilinear",
                            align_corners=False, antialias=True)
        runs = {"torch": run_torch(image, args.arch, num_tokens=nt)}
        cpp_in, cpp_res, cpp_out = enc, (enc_h, enc_w), (out_h, out_w)
        geometry = (f"native {out_h}x{out_w}, official grid {base_h}x{base_w} "
                    f"(num_tokens={nt}) -> encoder {enc_h}x{enc_w}, "
                    f"--out-size {out_h} {out_w}")
    else:
        image = load_image(args.image, args.res)
        runs = {"torch": run_torch(image, args.arch)}
        cpp_in, cpp_res, cpp_out = image, (args.res, args.res), None
        geometry = f"square {args.res}x{args.res} (S=1)"

    # A second cpp arm on the SAME frames/quants. The gate matrix already
    # measures Vulkan, but a reader of the figure had no way to see it: the
    # charts were CUDA-only, so "Vulkan accuracy" was a number in a log rather
    # than a panel next to the torch reference.
    vk_cli = None if args.no_vulkan else args.vulkan_cli
    if vk_cli and not Path(vk_cli).exists():
        print(f"skip the Vulkan arm: {vk_cli} missing")
        vk_cli = None

    for q in QUANTS:
        gguf = CPP / "models" / "gguf" / (args.arch + "-" + q + ".gguf")
        if not gguf.exists():
            print("skip " + q + ": " + str(gguf) + " missing")
            continue
        runs[q] = run_cpp(args.cli, str(gguf), cpp_in, cpp_res[0],
                          out_size=cpp_out)
        if vk_cli:
            runs[q + " (vulkan)"] = run_cpp(vk_cli, str(gguf), cpp_in,
                                            cpp_res[0], out_size=cpp_out)

    ref = runs["torch"]
    has_normal = ref[4] is not None
    rows = []
    for name, (pts, dep, msk, kn, nrm) in runs.items():
        n_rel, n_cos = normal_metrics(nrm, ref[4], msk, ref[2]) \
            if has_normal else (float("nan"), float("nan"))
        rows.append({
            "run": name,
            "depth_med_rel": rel(dep, ref[1]),
            "points_med_rel": rel(pts, ref[0]),
            "mask_disagree": float((msk != ref[2]).mean()),
            "fx": float(kn[0, 0, 0]),
            "fx_rel": abs(float(kn[0, 0, 0]) - float(ref[3][0, 0, 0]))
            / float(ref[3][0, 0, 0]),
            "mask_pos": int(msk.sum()),
            "normal_med_rel": n_rel,
            "normal_cos": n_cos,
        })

    n = len(runs)
    fig, axes = plt.subplots(1, n + 1, figsize=(4 * (n + 1), 4.2))
    axes[0].imshow(image[0].permute(1, 2, 0).numpy())
    axes[0].set_title("input")
    for ax, (name, r) in zip(axes[1:], runs.items()):
        ax.imshow(r[1][0], cmap="turbo")
        ax.set_title(name + " depth")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(args.arch + " depth - " + Path(args.image).name
                 + " @ " + (f"{image.shape[-2]}x{image.shape[-1]}"))
    fig.tight_layout()
    fig.savefig(out / f"recon_depth_comparison{sfx}.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4.2))
    for ax, (name, r) in zip(axes, runs.items()):
        ax.imshow(r[2][0], cmap="gray")
        ax.set_title(name + " mask (" + str(int(r[2].sum())) + " px)")
        ax.axis("off")
    fig.suptitle(args.arch + " validity mask - " + Path(args.image).name)
    fig.tight_layout()
    fig.savefig(out / f"recon_mask_comparison{sfx}.png", dpi=130)
    plt.close(fig)

    fig = plt.figure(figsize=(5 * n, 5))
    rgb = image[0].permute(1, 2, 0).numpy()
    for i, (name, r) in enumerate(runs.items()):
        ax = fig.add_subplot(1, n, i + 1, projection="3d")
        p = r[0][0][r[2][0]]
        c = rgb[r[2][0]]
        step = max(1, len(p) // 40000)
        ax.scatter(p[::step, 0], p[::step, 1], p[::step, 2], c=c[::step],
                   s=0.6, linewidths=0)
        ax.set_title(name)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.view_init(elev=-70, azim=-90)
    fig.suptitle(args.arch + " camera-frame point cloud - "
                 + Path(args.image).name)
    fig.tight_layout()
    fig.savefig(out / f"recon_pointcloud_comparison{sfx}.png", dpi=130)
    plt.close(fig)

    if has_normal:
        # n*0.5+0.5 is the standard normal-map visualisation; a zero vector
        # (the C++'s masked-out pixels) renders as mid-grey, which is why the
        # numeric comparison is restricted to the mask intersection instead.
        fig, axes = plt.subplots(1, n, figsize=(4 * n, 4.2))
        for ax, (name, r) in zip(axes, runs.items()):
            ax.imshow(np.clip(r[4][0] * 0.5 + 0.5, 0, 1))
            ax.set_title(name + " normal")
            ax.axis("off")
        fig.suptitle(args.arch + " normal map - " + Path(args.image).name)
        fig.tight_layout()
        fig.savefig(out / f"recon_normal_comparison{sfx}.png", dpi=130)
        plt.close(fig)

    md = ["# " + args.arch + " reconstruction comparison", "",
          "- image: `" + args.image + "`",
          "- geometry: " + geometry,
          "- cli: `" + args.cli + "`"
          + ("" if not vk_cli else "\n- cli (vulkan arm): `" + vk_cli + "`"),
          "- torch: official `moge.model."
          + ("v3" if args.arch == "moge3" else "v2")
          + ".MoGeModel` (fp32, apply_mask=False"
          + (", refine_steps=3" if args.arch == "moge3" else "") + ")",
          "- cpp: `vggt-cli` (`src/vggt_graph.cpp::"
          + ("MoGe3Impl" if args.arch == "moge3" else "MoGe2Impl") + "`)",
          "- all deltas are vs the torch reference", ""]
    if has_normal:
        md += ["- normal metrics are computed ONLY where both masks are valid "
               "(the C++ writes zeros outside its mask, torch leaves real unit "
               "vectors there — see the script docstring)", ""]
    header = ("| run | depth med_rel | points med_rel | mask disagree | "
              "fx | fx rel | mask px |")
    sep = "| --- | --- | --- | --- | --- | --- | --- |"
    if has_normal:
        # Append, do NOT splice off the trailing "|": `header[:-1] + " normal
        # ..."` produced "| mask px  normal med_rel |" — two columns fused into
        # one, which renders as a 7-column table with 8 data cells.
        header = header + " normal med_rel | normal cos |"
        sep = sep + " --- | --- |"
    md += [header, sep]
    for r in rows:
        line = ("| " + r["run"] + " | %.5f | %.5f | %.6f | %.5f | %.5f | %d |"
                % (r["depth_med_rel"], r["points_med_rel"],
                   r["mask_disagree"], r["fx"], r["fx_rel"], r["mask_pos"]))
        if has_normal:
            line = line + " %.5f | %.6f |" % (r["normal_med_rel"],
                                              r["normal_cos"])
        md.append(line)
    (out / f"recon_comparison{sfx}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print("\nwrote " + str(out) + f"/recon_{{depth,mask,pointcloud"
          + (",normal" if has_normal else "")
          + f"}}_comparison{sfx}.png")


if __name__ == "__main__":
    main()
