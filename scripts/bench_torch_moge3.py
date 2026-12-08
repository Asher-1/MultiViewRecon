#!/usr/bin/env python3
"""Official torch MoGe-3 steady-state latency for the SHIPPED Stage-A tier
(refine_steps=0), i.e. the reference arm of the same-session comparison.

Mirrors scripts/bench_torch_moge2.py: fp32 weights, `infer()` only, warmup 3 /
repeats 10, p50 reported, and the SAME num_tokens / use_fp16=False contract
the gate reference uses.

The model is built from the v3 checkpoint through the vendored v2 module for
the same reason spy_torch_moge3.py does: moge-src's v3.py imports flex_gemm
(Triton) at module scope, which is irrelevant at refine_steps=0 and unavailable
on macOS. v2's infer() IS the refine_steps=0 forward. remap_output is forced
to 'exp' because v3 hard-codes it and its model_config omits the key.

`params_M` therefore counts the model that actually runs (no refiner), which
is what the cpp side loads too.
"""
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party", "mapanything-src"))
from mapanything.models.external.moge.models.v2 import MoGeModel  # noqa: E402

H, W = 518, 518
CKPT = os.environ.get("MOGE3_CKPT",
                      os.path.join(ROOT, "models", "pytorch", "moge3", "model.pt"))
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/bench_torch_moge3.json"
WARMUP, REPEATS = 3, 10

dev = torch.device("cuda")
ck = torch.load(CKPT, map_location="cpu", weights_only=True)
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


def one():
    # MUST match scripts/spy_torch_moge3.py (the gate reference): the default
    # resolution_level=9 resolves to num_tokens=3600 and RESIZES the image,
    # which is a different model run than the cpp CLI's fixed 518x518 / 37x37
    # grid. use_fp16=False too -- the cpp f16 tier is a weight dtype, not an
    # autocast island, and the gate reference is the fp32 arm.
    model.infer(x, num_tokens=(H // 14) * (W // 14), resolution_level=9,
                force_projection=True, apply_mask=False, use_fp16=False)


for _ in range(WARMUP):
    one()
torch.cuda.synchronize()

ts = []
for _ in range(REPEATS):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    one()
    torch.cuda.synchronize()
    ts.append((time.perf_counter() - t0) * 1000.0)

ts_sorted = sorted(ts)
p50 = ts_sorted[len(ts_sorted) // 2]
p95 = ts_sorted[min(len(ts_sorted) - 1, int(len(ts_sorted) * 0.95))]
nparam = sum(p.numel() for p in model.parameters()) / 1e6

res = {
    "harness": "torch-official-moge3-stageA",
    "device": "cuda",
    "weight_dtype": "fp32",
    "refine_steps": 0,
    "H": H, "W": W, "S": 1,
    "tracking": False,
    "warmup": WARMUP, "repeats": REPEATS,
    "params_M": round(nparam, 1),
    "infer_ms_p50": round(p50, 2),
    "infer_ms_p95": round(p95, 2),
    "infer_ms_mean": round(sum(ts) / len(ts), 2),
    "times_ms": [round(t, 2) for t in ts],
}
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps({k: res[k] for k in
                  ("infer_ms_p50", "infer_ms_p95", "infer_ms_mean", "params_M")}))
