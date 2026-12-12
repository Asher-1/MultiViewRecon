#!/usr/bin/env python3
"""2x2 probe: is the moge3 CPU torch gap the SDPA *backend restriction*?

`probe_encoder_attn.py` showed the vendored mapanything copy runs the encoder
1.5667x slower than official moge-src, while BOTH arms use
`F.scaled_dot_product_attention`. So the gap is not "one uses SDPA, one doesn't".

The candidate mechanism, read off `mapanything/models/external/pi3/layers/
attention.py`:

    # official moge-src: no restriction
    x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, ...)

    # vendored pi3 FlashAttention:
    with nn.attention.sdpa_kernel([SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION]):
        x = scaled_dot_product_attention(q, k, v)

`SDPBackend.EFFICIENT_ATTENTION` is CUDA-only, so on CPU that restriction
removes every backend except MATH -- and MATH materialises the full
B*H*N*N score matrix (16 * 1370^2 * 4 B = 120 MB per block, 24 blocks).
Unrestricted, torch's CPU dispatcher picks the fused CPU flash-attention kernel
instead. That predicts BOTH observations:
  * CPU 1.41x whole-model / 1.57x encoder-only (MATH vs fused CPU kernel)
  * CUDA 0.9937x -- fp32 rules FLASH out anyway, and mem-efficient is allowed in
    both arms, so the restriction costs nothing there.

This probe tests the prediction in BOTH directions instead of asserting it:

    official                 (unrestricted)      -> expect fast
    official  + MATH-forced                     -> expect slow
    vendored                 ([MATH,EFFICIENT])  -> expect slow
    vendored  + unrestricted                     -> expect fast

A 2x2 that lands on the predicted corners attributes the gap to the restriction
and to nothing else. If `official + MATH-forced` does NOT slow down, the
mechanism is falsified and the gap is elsewhere (block.py's 189 differing lines,
the RoPE path, or patch_embed).

Only the SDPA call is swapped; q/k/v construction, projections and the FFN are
untouched, so any residual difference is NOT this mechanism.

Usage:
  python3 benchmarks/results/moge3/work/probe_sdpa_backend.py --device cpu
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "third_party" / "moge-src"))

H = W = 518


def load_ckpt():
    return torch.load(ROOT / "models" / "pytorch" / "moge3" / "model.pt",
                      map_location="cpu", weights_only=True)


def build_official(ck, dev):
    from moge.model.v2 import MoGeModel
    mc = dict(ck["model_config"])
    mc.pop("refiner", None)
    mc.pop("refiner_depth_resolution", None)
    mc.setdefault("remap_output", "exp")
    m = MoGeModel(**mc)
    m.load_state_dict(ck["model"], strict=False)
    return m.to(dev).eval()


def build_vendored(ck, dev):
    sys.path.insert(0, str(ROOT / "third_party" / "mapanything-src"))
    from mapanything.models.external.moge.models.v2 import MoGeModel
    mc = dict(ck["model_config"])
    mc.pop("refiner", None)
    mc.pop("refiner_depth_resolution", None)
    mc["remap_output"] = "exp"
    m = MoGeModel(**mc)
    m.load_state_dict(ck["model"], strict=False)
    return m.to(dev).eval()


class _Swapped:
    """Context manager: force every block's attn.forward to a chosen backend.

    Keeps the original qkv/proj/reshape code of the installed class and only
    replaces the SDPA call, so nothing but the backend choice changes.
    """

    def __init__(self, model, backend):
        self.model = model
        self.backend = backend      # None = unrestricted
        self.saved = []

    def __enter__(self):
        for blk in self.model.encoder.backbone.blocks:
            a = blk.attn
            self.saved.append((a, a.forward))

            def fwd(x, attn_bias=None, _a=a):
                B, N, C = x.shape
                nh = _a.num_heads
                qkv = _a.qkv(x).reshape(B, N, 3, nh, C // nh)
                # pi3 FlashAttention layout: (B, nh, N, D) with head-major
                qkv = qkv.transpose(1, 3)
                q, k, v = [qkv[:, :, i] for i in range(3)]
                if self.backend is None:
                    o = F.scaled_dot_product_attention(q, k, v)
                else:
                    with sdpa_kernel(self.backend):
                        o = F.scaled_dot_product_attention(q, k, v)
                o = o.transpose(1, 2).reshape([B, N, C])
                return _a.proj_drop(_a.proj(o))

            a.forward = fwd
        return self

    def __exit__(self, *exc):
        for a, f in self.saved:
            a.forward = f
        self.saved = []
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "results" /
                                         "moge3" / "work" /
                                         "probe_sdpa_backend.json"))
    a = ap.parse_args()

    torch.set_grad_enabled(False)
    dev = torch.device(a.device)
    frames = np.fromfile("/tmp/frames518_s1.bin", dtype=np.float32)
    x = torch.from_numpy(frames.reshape(1, H, W, 3)).permute(0, 3, 1, 2)
    x = x.contiguous().to(dev)

    ck = load_ckpt()
    mo = build_official(ck, dev)
    mv = build_vendored(ck, dev)

    rows, cols = H // 14, W // 14
    tr = torch.tensor([rows], device=dev)
    tc = torch.tensor([cols], device=dev)

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

    def enc_once(m):
        sync()
        t0 = time.perf_counter()
        m.encoder(x, token_rows=tr, token_cols=tc)
        sync()
        return (time.perf_counter() - t0) * 1000.0

    forced_math = [SDPBackend.MATH]
    arms = {
        "official_unrestricted": (mo, None),
        "official_math_forced": (mo, forced_math),
        "vendored_math_efficient": (mv, [SDPBackend.MATH,
                                         SDPBackend.EFFICIENT_ATTENTION]),
        "vendored_unrestricted": (mv, None),
    }

    def run(model, backend):
        with _Swapped(model, backend):
            return [enc_once(model) for _ in range(a.repeats)]

    # warm up every arm once (kernel selection / allocator state)
    for m, b in arms.values():
        with _Swapped(m, b):
            enc_once(m)

    ts = {k: [] for k in arms}
    for r in range(a.rounds):
        order = list(arms) if r % 2 == 0 else list(arms)[::-1]
        for k in order:
            ts[k].extend(run(*arms[k]))
            s = sorted(ts[k])
            print(f"  round {r} {k:24s} p50={s[len(s)//2]:8.2f} "
                  f"min={s[0]:8.2f}", flush=True)

    out = {"device": a.device, "threads": torch.get_num_threads(),
           "H": H, "W": W, "num_tokens": rows * cols, "arms": {}}
    for k in arms:
        s = sorted(ts[k])
        out["arms"][k] = {"p50": s[len(s) // 2], "min": s[0], "n": len(s),
                          "times_ms": [round(t, 2) for t in ts[k]]}
    p = {k: out["arms"][k]["p50"] for k in arms}
    out["predicted_corners"] = {
        "official_math_forced_over_official_unrestricted":
            round(p["official_math_forced"] / p["official_unrestricted"], 4),
        "vendored_math_efficient_over_vendored_unrestricted":
            round(p["vendored_math_efficient"] / p["vendored_unrestricted"], 4),
        "vendored_unrestricted_over_official_unrestricted":
            round(p["vendored_unrestricted"] / p["official_unrestricted"], 4),
        "vendored_math_efficient_over_official_math_forced":
            round(p["vendored_math_efficient"] / p["official_math_forced"], 4),
    }
    out["verdict"] = (
        "CONFIRMED: restriction is the mechanism"
        if out["predicted_corners"][
            "official_math_forced_over_official_unrestricted"] > 1.2
        and out["predicted_corners"][
            "vendored_unrestricted_over_official_unrestricted"] < 1.1
        else "FALSIFIED: the gap is not the SDPA backend restriction")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "arms"}, indent=2))
    for k in arms:
        print(k, {kk: vv for kk, vv in out["arms"][k].items()
                  if kk != "times_ms"})


if __name__ == "__main__":
    main()
