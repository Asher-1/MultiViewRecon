#!/usr/bin/env python3
"""Official torch MoGe-3 steady-state latency for the SHIPPED tier.

Default: the 3-step Sparse3DUNet refiner (`refine_steps=3`), i.e. the real
`moge.model.v3` path. `--refine-steps 0` reproduces the original Stage-A
(refine_steps=0) measurement.

Mirrors scripts/bench_torch_moge2.py: fp32 weights, `infer()` only, warmup 3 /
repeats 10, p50 reported, and the SAME num_tokens / use_fp16=False contract
the gate reference uses. For refine_steps>0 the interpreter needs flex_gemm
(Triton, CUDA): run it under the moge-cuda venv
(`~/.venvs/moge-cuda/bin/python3 scripts/bench_torch_moge3.py ...`), which
loads the real v3 module with the Triton reverse-cumprod shim installed and
SPCONV TF32 pinned off (same reference contract as spy_torch_moge3_refiner.py).

For refine_steps=0 the model is built from the v3 checkpoint through v2's
module, because moge-src's v3.py imports flex_gemm at module scope --
irrelevant at refine_steps=0, unavailable on macOS, and not installed in the
default env. v2's infer() IS the refine_steps=0 forward, and moge-src's v2
already carries the `normal_head` ConvStack, so it loads all 607 checkpoint
tensors minus the 86 refiner ones. remap_output is forced to 'exp' because v3
hard-codes it and its model_config omits the key.

`--module` selects WHICH v2 copy. It defaults to `official`
(`third_party/moge-src`), which is what the official baseline
`third_party/moge-src/baselines/moge.py` imports. `vendored`
(`third_party/mapanything-src/.../external/moge`) reproduces the number this
script used to report and exists ONLY for auditing that old figure -- see below.

Why the default changed (measured 2026-12-09, same-session interleaved)
----------------------------------------------------------------------
The two copies are NOT interchangeable on CPU. The vendored copy installs
`mapanything.models.external.pi3.layers.attention.FlashAttention`, whose
forward wraps the SDPA call in

    with nn.attention.sdpa_kernel([SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION]):

`SDPBackend.EFFICIENT_ATTENTION` is CUDA-only, so on CPU that restriction leaves
MATH as the only backend, which materialises the B*H*N*N score matrix
(16 * 1370^2 * 4 B = 120 MB per block, 24 blocks). Official moge-src calls
`F.scaled_dot_product_attention` unrestricted, so torch's CPU dispatcher picks
the fused CPU flash-attention kernel instead.

A 2x2 probe over the encoder alone
(`benchmarks/results/moge3/work/probe_sdpa_backend.py`) confirms the mechanism
in both directions and rules out the rest of the 239-line module diff:

    official  unrestricted   1112.98 ms
    official  MATH-forced    1743.87 ms   1.5668x
    vendored  [MATH,EFF]     1740.75 ms   1.5625x
    vendored  unrestricted   1114.11 ms   1.0010x vs official

Forcing MATH on the official model reproduces the vendored gap exactly, and
lifting the restriction on the vendored model makes it 1.001x of official --
the copies are identical once the restriction is gone.

The restriction is INERT on CUDA (measured 0.9937x between the copies): with
`use_fp16=False` every tensor is fp32, so FLASH is unavailable to both arms and
mem-efficient is allowed in both, so neither pays.

Consequence: the CPU figure this script used to report (2348.41 ms, which made
the moge3 CPU cell read 0.89x) was measured against an encoder running 1.57x
slower than the official one. Against the official module the cell is 0.62x.
The CUDA figure was unaffected.

`params_M` therefore counts the model that actually runs (no refiner), which
is what the cpp side loads too.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ap = argparse.ArgumentParser()
_ap.add_argument("out", nargs="?", default="/tmp/bench_torch_moge3.json")
_ap.add_argument("--module", default="official", choices=["official", "vendored"],
                 help="which v2 copy to build from. 'official' = third_party/"
                      "moge-src, the copy the official baseline imports. "
                      "'vendored' = the mapanything copy this script used to "
                      "use; kept ONLY to reproduce the superseded CPU number.")
_ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                 help="the CPU arm exists so a CPU-vs-CPU ratio can be "
                      "computed; a CUDA number may never be divided by a CPU "
                      "one")
_ap.add_argument("--refine-steps", type=int, default=3,
                 help="Sparse3DUNet refinement steps (default 3 = shipped "
                      "tier; 0 = historical Stage-A arm)")
_ap.add_argument("--warmup", type=int, default=None,
                 help="default 3 on cuda, 1 on cpu (the repo convention)")
_ap.add_argument("--repeats", type=int, default=None,
                 help="default 10 on cuda, 3 on cpu (the repo convention)")
_a = _ap.parse_args()
OUT = _a.out
WARMUP = _a.warmup if _a.warmup is not None else (3 if _a.device == "cuda" else 1)
REPEATS = _a.repeats if _a.repeats is not None else (10 if _a.device == "cuda" else 3)

H, W = 518, 518
CKPT = os.environ.get("MOGE3_CKPT",
                      os.path.join(ROOT, "models", "pytorch", "moge3", "model.pt"))

if _a.module == "official":
    sys.path.insert(0, os.path.join(ROOT, "third_party", "moge-src"))
    if _a.refine_steps > 0:
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        import moge_flexgemm_shim  # noqa: E402,F401  (must precede v3)
        import flex_gemm.config as _fgcfg  # noqa: E402
        _fgcfg.SPCONV_ALLOW_TF32 = False
        from moge.model.v3 import MoGeModel  # noqa: E402
    else:
        from moge.model.v2 import MoGeModel  # noqa: E402
else:
    if _a.refine_steps > 0:
        raise SystemExit("--module vendored only carries Stage A (refine_steps=0)")
    sys.path.insert(0, os.path.join(ROOT, "third_party", "mapanything-src"))
    from mapanything.models.external.moge.models.v2 import MoGeModel  # noqa: E402

# The `vendored` branch's import flips matmul.allow_tf32 True and
# float32_matmul_precision to "high" PROCESS-WIDE, which is worth 1.2376x on
# speed and silently makes the arm non-comparable to the fp32 `official` branch
# (measured 2026-12-09: 39.03 ms TF32 vs 48.07 ms fp32 for the same model).
# Pin fp32 on BOTH branches so --module is a pure module-copy comparison.
# See scripts/pin_fp32.py.
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from pin_fp32 import pin_fp32  # noqa: E402
pin_fp32(f"bench_torch_moge3: --module {_a.module} latency arm must be fp32")

dev = torch.device(_a.device)
ck = torch.load(CKPT, map_location="cpu", weights_only=True)
if _a.refine_steps > 0:
    model = MoGeModel(**ck["model_config"])
    missing, unexpected = model.load_state_dict(ck["model"], strict=True)
    assert not missing and not unexpected, (missing, unexpected)
else:
    mc = dict(ck["model_config"])
    mc.pop("refiner", None)
    mc.pop("refiner_depth_resolution", None)
    mc["remap_output"] = "exp"
    model = MoGeModel(**mc)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    assert not missing, f"checkpoint is missing weights the model needs: {missing}"
    assert all(k.startswith("refiner.") for k in unexpected), \
        f"unexpected non-refiner keys: {[k for k in unexpected if not k.startswith('refiner.')]}"
model = model.to(dev).eval()
torch.set_grad_enabled(False)

# frames518_s1.bin is the same normalized float32 tensor the cpp CLI reads
frames = np.fromfile("/tmp/frames518_s1.bin", dtype=np.float32)
frames = frames.reshape(1, H, W, 3)          # (S, H, W, 3) already mean/std applied
x = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous().to(dev)  # (S,3,H,W)


def sync():
    # A CPU run has no CUDA stream to wait on, and calling the CUDA sync anyway
    # would silently time something other than the arm being measured.
    if dev.type == "cuda":
        torch.cuda.synchronize()


def one():
    # MUST match scripts/spy_torch_moge3[_refiner].py (the gate reference):
    # the default resolution_level=9 resolves to num_tokens=3600 and RESIZES
    # the image, which is a different model run than the cpp CLI's fixed
    # 518x518 / 37x37 grid. use_fp16=False too -- the cpp f16 tier is a weight
    # dtype, not an autocast island, and the gate reference is the fp32 arm.
    kw = dict(num_tokens=(H // 14) * (W // 14), resolution_level=9,
              force_projection=True, apply_mask=False, use_fp16=False)
    if _a.refine_steps > 0:
        kw["refine_steps"] = _a.refine_steps
    model.infer(x, **kw)


for _ in range(WARMUP):
    one()
sync()

ts = []
for _ in range(REPEATS):
    sync()
    t0 = time.perf_counter()
    one()
    sync()
    ts.append((time.perf_counter() - t0) * 1000.0)

ts_sorted = sorted(ts)
p50 = ts_sorted[len(ts_sorted) // 2]
p95 = ts_sorted[min(len(ts_sorted) - 1, int(len(ts_sorted) * 0.95))]
nparam = sum(p.numel() for p in model.parameters()) / 1e6

res = {
    "harness": ("torch-official-moge3-refiner" if _a.refine_steps > 0
                else "torch-official-moge3-stageA"),
    "module": _a.module,
    "device": _a.device,
    "weight_dtype": "fp32",
    "refine_steps": _a.refine_steps,
    "H": H, "W": W, "S": 1,
    "tracking": False,
    "warmup": WARMUP, "repeats": REPEATS,
    "params_M": round(nparam, 1),
    "infer_ms_p50": round(p50, 2),
    "infer_ms_p95": round(p95, 2),
    # min-of-N is the contention-robust statistic (see the module docstring and
    # scripts/bench_torch_moge2.py): this box has a permanent NoMachine co-tenant,
    # so p50 carries a right tail that min does not.
    "infer_ms_min": round(min(ts), 2),
    "infer_ms_mean": round(sum(ts) / len(ts), 2),
    "times_ms": [round(t, 2) for t in ts],
}
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps({k: res[k] for k in
                  ("infer_ms_min", "infer_ms_p50", "infer_ms_p95",
                   "infer_ms_mean", "params_M")}))
