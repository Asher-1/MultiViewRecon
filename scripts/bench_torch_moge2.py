#!/usr/bin/env python3
"""Official torch MoGe-2 steady-state latency (the reference arm of the
same-session three-way comparison). Mirrors the harness that produced
benchmarks/results/moge2/bench_torch_moge2_cuda.json:
fp32 weights, `infer()` only, warmup 3 / repeats 10, p50 reported.

2026-12-09: this used to hardcode WARMUP/REPEATS and default OUT to /tmp, so
`plot_charts_model.py --arch moge2` could not find the reference at all (moge2's
chart had no torch bar and no latency JSONs in its own results dir). It now takes
--repeats/--warmup/--out and records `infer_ms_min`.

2026-12-09 (later): `--device` was added. Without it the CPU arm simply did not
exist, so moge2's CPU latency rows had no reference to be compared against — the
table listed cpp numbers and then silently declined to give a ratio. `bench_torch_
moge3.py` already had `--device`, which is why only moge3 carried a CPU ratio.

`infer_ms_min` matters because this box has a PERMANENT co-tenant: a NoMachine
remote desktop (`/usr/NX/bin/nxnode.bin`, 34 d uptime, 500 MiB, 22-28% util), so
`refresh_latency_charts.sh`'s "wait for an exclusive GPU" never succeeds. Under
contention p50 is inflated but min-of-N converges to the uncontended value
(contention only adds latency). Use `--repeats 60` for a usable min.

Note the CPU arm behaves the OPPOSITE way: more repeats make the min WORSE, not
better, because a ~2.5 s iteration sustained over 30 iterations thermally
throttles the i9-14900K (moge3: 2625.61 ms at 3 reps -> 2858.95 ms at 30). Quote
CPU numbers at a FIXED, matched repeat count on both arms, and never mix a
3-repeat cell with a 30-repeat one.
"""
import argparse, json, sys, time, os
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "third_party", "moge-src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from moge.model.v2 import MoGeModel  # noqa: E402
from pin_fp32 import pin_fp32  # noqa: E402

# This script imports moge-src, which does NOT touch the TF32 knobs — but the
# guard is kept anyway so that a future `mapanything` import in this file cannot
# silently turn the reference into a TF32 one (worth 1.2376x, see RESULTS.md
# 14.4e). It is a no-op when nothing has to change.
pin_fp32("bench_torch_moge2: latency reference must be fp32")

_ap = argparse.ArgumentParser()
_ap.add_argument("--repeats", type=int, default=10)
_ap.add_argument("--warmup", type=int, default=3)
_ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
_ap.add_argument("--out", default=None)
_a = _ap.parse_args()
if _a.out is None:
    _a.out = os.path.join(ROOT, "benchmarks", "results", "moge2",
                          f"bench_torch_moge2_{_a.device}.json")

H, W = 518, 518
CKPT = os.environ.get("MOGE2_CKPT",
                      os.path.join(ROOT, "models", "pytorch", "moge2", "model.pt"))
WARMUP, REPEATS = _a.warmup, _a.repeats

dev = torch.device(_a.device)
model = MoGeModel.from_pretrained(CKPT).to(dev).eval()
torch.set_grad_enabled(False)


def sync():
    """CUDA timing needs an explicit sync; on CPU there is nothing to drain."""
    if dev.type == "cuda":
        torch.cuda.synchronize()


# frames518_s1.bin is the same normalized float32 tensor the cpp CLI reads
frames = np.fromfile("/tmp/frames518_s1.bin", dtype=np.float32)
frames = frames.reshape(1, H, W, 3)          # (S, H, W, 3) already mean/std applied
x = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous().to(dev)  # (S,3,H,W)

def one():
    # MUST match scripts/spy_torch_moge2.py (the gate reference): the default
    # resolution_level=9 resolves to num_tokens=3600 and RESIZES the image,
    # which is a different model run than the cpp CLI's fixed 518x518 / 37x37
    # grid. use_fp16=False too — the cpp f16 tier is a weight dtype, not an
    # autocast island, and the gate reference is the fp32 arm.
    model.infer(x, num_tokens=(H // 14) * (W // 14), resolution_level=9,
                force_projection=True, apply_mask=False, use_fp16=False)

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
    "harness": "torch-official-moge2",
    "device": _a.device,
    "weight_dtype": "fp32",
    "H": H, "W": W, "S": 1,
    "tracking": False,
    "warmup": WARMUP, "repeats": REPEATS,
    "params_M": round(nparam, 1),
    "infer_ms_p50": round(p50, 2),
    "infer_ms_p95": round(p95, 2),
    "infer_ms_min": round(ts_sorted[0], 2),
    "infer_ms_mean": round(sum(ts) / len(ts), 2),
    "times_ms": [round(t, 2) for t in ts],
}
os.makedirs(os.path.dirname(_a.out), exist_ok=True)
json.dump(res, open(_a.out, "w"), indent=1)
print(json.dumps({k: res[k] for k in
                  ("infer_ms_min", "infer_ms_p50", "infer_ms_p95",
                   "infer_ms_mean", "params_M")}))
