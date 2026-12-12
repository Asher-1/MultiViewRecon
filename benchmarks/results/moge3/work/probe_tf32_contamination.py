#!/usr/bin/env python3
"""Does the moge gate reference actually run fp32? (2026-12-09)

FOUND: importing `third_party/mapanything-src` sets, as a module-level side
effect,

    torch.backends.cuda.matmul.allow_tf32      = True
    torch.get_float32_matmul_precision()       = "high"

so anything measured or referenced in a process that has touched the vendored
copy silently runs TF32 matmuls. Both gate references do exactly that:

    scripts/spy_torch_moge3.py:68-69  -> mapanything vendored v2
    scripts/spy_torch_moge2.py:48-49  -> mapanything vendored v2

while `scripts/bench_torch_moge{2,3}.py` (the LATENCY arms) import `moge-src`,
which does not. So the repo has been gating moge2/moge3 against a TF32 reference
and reporting speed against an fp32 one.

This probe quantifies both halves:

  speed   same model, TF32 off vs on -> how much of the "CUDA 1.05x" was TF32
  numerics  same model, TF32 off vs on -> how far the gate reference is from the
            fp32 official reference it claims to be

and settles whether the vendored copy can stay as the spy module (it can only if
vendored-with-TF32-off == moge-src-with-TF32-off, i.e. the flattening did not
change any math).

Arms (all load the SAME checkpoint, `num_tokens`=1369, `apply_mask=False`,
`use_fp16=False` — exactly the gate reference's call):
  official_fp32   moge-src v2, TF32 off   <- the reference we SHOULD gate against
  official_tf32   moge-src v2, TF32 on
  vendored_fp32   mapanything v2, TF32 off
  vendored_tf32   mapanything v2, TF32 on <- what spy_torch_moge{2,3}.py do today

Run with the CUDA torch:
  /home/asher/.venvs/moge-cuda/bin/python \
      benchmarks/results/moge3/work/probe_tf32_contamination.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
H = W = 518
NUM_TOKENS = (H // 14) * (W // 14)
FRAMES = "/tmp/frames518_s1.bin"
CKPT = ROOT / "models" / "pytorch" / "moge3" / "model.pt"


def set_tf32(on):
    torch.backends.cuda.matmul.allow_tf32 = on
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high" if on else "highest")


def build(which):
    if which == "official":
        sys.path.insert(0, str(ROOT / "third_party" / "moge-src"))
        from moge.model.v2 import MoGeModel
    else:
        sys.path.insert(0, str(ROOT / "third_party" / "mapanything-src"))
        from mapanything.models.external.moge.models.v2 import MoGeModel
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    mc = dict(ck["model_config"])
    mc.pop("refiner", None)
    mc.pop("refiner_depth_resolution", None)
    mc["remap_output"] = "exp"
    m = MoGeModel(**mc)
    missing, unexpected = m.load_state_dict(ck["model"], strict=False)
    assert not missing, f"missing {missing}"
    assert all(k.startswith("refiner.") for k in unexpected)
    return m.to("cuda").eval()


def main():
    torch.set_grad_enabled(False)
    frames = np.fromfile(FRAMES, dtype=np.float32).reshape(1, H, W, 3)
    x = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous().cuda()

    arms = [("official", False), ("official", True),
            ("vendored", False), ("vendored", True)]
    res, outs = {}, {}

    # Build BOTH modules once, then flip TF32 per arm. Building is the only place
    # the import side effect fires, so the flip has to be explicit and re-asserted.
    models = {}
    for which in ("official", "vendored"):
        models[which] = build(which)
        # the import may have flipped TF32 on; every arm sets it explicitly below
    print("built both modules; TF32 is now pinned per arm", flush=True)

    for which, tf32 in arms:
        name = f"{which}_{'tf32' if tf32 else 'fp32'}"
        set_tf32(tf32)
        m = models[which]
        with torch.inference_mode():
            for _ in range(5):
                o = m.infer(x, num_tokens=NUM_TOKENS, resolution_level=9,
                            force_projection=True, apply_mask=False,
                            use_fp16=False)
            torch.cuda.synchronize()
            ts = []
            for _ in range(30):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                o = m.infer(x, num_tokens=NUM_TOKENS, resolution_level=9,
                            force_projection=True, apply_mask=False,
                            use_fp16=False)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
        outs[name] = {k: v.detach().float().cpu() if torch.is_tensor(v) else v
                      for k, v in o.items()
                      if torch.is_tensor(v) and v.is_floating_point()}
        res[name] = {"min": round(min(ts), 2),
                     "p50": round(sorted(ts)[len(ts) // 2], 2),
                     "tf32": tf32, "module": which}
        print(f"{name:16s} min={res[name]['min']:7.2f} "
              f"p50={res[name]['p50']:7.2f}", flush=True)

    def cmp(a, b):
        d = {}
        for k in outs[a]:
            if k not in outs[b]:
                continue
            u, v = outs[a][k], outs[b][k]
            if u.shape != v.shape:
                continue
            den = u.abs().clamp_min(1e-12)
            rel = ((u - v).abs() / den)
            d[k] = {"max_rel": float(rel.max()),
                    "med_rel": float(rel.median()),
                    "bit_exact": bool(torch.equal(u, v))}
        return d

    print("\n=== numerics: every arm vs official_fp32 (the reference we should "
          "gate against) ===")
    for name in res:
        if name == "official_fp32":
            continue
        c = cmp("official_fp32", name)
        print(f"{name:16s} " + "  ".join(
            f"{k}: med_rel={v['med_rel']:.3e} max_rel={v['max_rel']:.3e}"
            f"{' BIT-EXACT' if v['bit_exact'] else ''}"
            for k, v in c.items()))

    print("\n=== can the vendored copy stay as the spy module? ===")
    c = cmp("official_fp32", "vendored_fp32")
    same = all(v["bit_exact"] for v in c.values()) if c else False
    print(f"vendored_fp32 vs official_fp32 bit-exact: {same}")
    for k, v in c.items():
        print(f"  {k}: bit_exact={v['bit_exact']} med_rel={v['med_rel']:.3e} "
              f"max_rel={v['max_rel']:.3e}")

    print("\n=== speed ===")
    b = res["official_fp32"]["min"]
    for name in res:
        print(f"{name:16s} min={res[name]['min']:7.2f}  vs official_fp32 "
              f"{b / res[name]['min']:.4f}x")

    out = {"arms": res, "vs_official_fp32": {
        n: cmp("official_fp32", n) for n in res if n != "official_fp32"},
        "vendored_fp32_bit_exact_vs_official_fp32": same,
        "num_tokens": NUM_TOKENS, "H": H, "W": W}
    p = ROOT / "benchmarks/results/moge3/work/probe_tf32_contamination.json"
    p.write_text(json.dumps(out, indent=2, default=float))
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
