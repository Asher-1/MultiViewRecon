#!/usr/bin/env python3
"""Same-session, interleaved torch CPU latency: moge2 vs moge3.

Why this exists
---------------
The moge3 CPU cell is the only one in the fleet where the cpp runtime is SLOWER
than the official torch baseline (2630.4 ms vs 2348.41 ms = 0.89x), and it has
never been attributed. `bench_torch_moge2.py` is CUDA-only and
`bench_torch_moge3.py` imports the mapanything vendored copy of MoGe v2 while
moge2's script imports `third_party/moge-src`, so the two existing arms are not
a controlled pair -- they differ in module copy, session and clock state.

The checkpoint audit makes the controlled comparison possible:

    moge2/model.pt   483 tensors,   0 normal_head, remap_output='exp'
    moge3/model.pt   607 tensors,  38 normal_head, 86 refiner (dropped at
                                    refine_steps=0, which is the shipped
                                    Stage-A tier)

so at refine_steps=0 the ONLY architectural difference between the two torch
models is the normal head. Loading both in ONE process, from ONE module copy,
and timing them round-robin therefore isolates torch's own head cost, which is
the number needed to say whether the cpp CPU 0.89x is the head's fault.

Round-robin (and alternating which arm goes first each round) cancels the
drift this box's shared CPU introduces; only the same-session difference is
reported as a conclusion.

Usage:
  python3 benchmarks/results/moge3/work/ab_torch_cpu_head.py --rounds 3
  python3 benchmarks/results/moge3/work/ab_torch_cpu_head.py --device cuda

NOTE on `--device cuda`: RESULTS.md 14.4 used to quote the torch normal-head
cost on CUDA as "+1.92 ms (38.03 -> 39.95)". That pair is NOT controlled: the
38.03 ms came from `bench_torch_moge2.py`, which imports `third_party/moge-src`,
while the 39.95 ms came from `bench_torch_moge3.py`, which imported the
mapanything vendored copy. This script loads BOTH checkpoints from ONE module
copy in ONE process, so `--device cuda` is the controlled version of that
number.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]   # .../benchmarks/results/moge3/work/ -> repo root
sys.path.insert(0, str(ROOT / "third_party" / "moge-src"))
from moge.model.v2 import MoGeModel  # noqa: E402

H = W = 518


def build(arch, dev):
    ck = torch.load(ROOT / "models" / "pytorch" / arch / "model.pt",
                    map_location="cpu", weights_only=True)
    mc = dict(ck["model_config"])
    # the refiner is not part of the shipped Stage-A tier and v2 cannot build
    # it; moge3's config also omits remap_output, which v3 hard-codes to 'exp'
    mc.pop("refiner", None)
    mc.pop("refiner_depth_resolution", None)
    mc.setdefault("remap_output", "exp")
    model = MoGeModel(**mc)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    assert not missing, f"{arch}: missing weights {missing}"
    assert all(k.startswith("refiner.") for k in unexpected), \
        f"{arch}: unexpected non-refiner keys " \
        f"{[k for k in unexpected if not k.startswith('refiner.')]}"
    return model.to(dev).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.out is None:
        a.out = str(ROOT / "benchmarks" / "results" / "moge3" / "work" /
                    f"ab_torch_{a.device}_head.json")

    torch.set_grad_enabled(False)
    dev = torch.device(a.device)
    # Do NOT override the thread count: torch defaults to 24 here and the
    # shipped bench_torch_moge3_cpu.json was measured on that default. Forcing
    # os.cpu_count()=32 oversubscribes the 24 physical cores.

    frames = np.fromfile("/tmp/frames518_s1.bin", dtype=np.float32)
    x = torch.from_numpy(frames.reshape(1, H, W, 3)).permute(0, 3, 1, 2)
    x = x.contiguous().to(dev)

    print("loading moge2 (no normal head) ...", flush=True)
    m2 = build("moge2", dev)
    print("loading moge3 (normal head, refine_steps=0) ...", flush=True)
    m3 = build("moge3", dev)

    arms = {"moge2": m2, "moge3": m3}
    ts = {k: [] for k in arms}

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

    def once(m):
        sync()
        t0 = time.perf_counter()
        # MUST match scripts/bench_torch_moge3.py: num_tokens=(H//14)*(W//14)
        # pins the 37x37 grid the cpp CLI actually runs. Passing num_tokens=None
        # lets resolution_level=9 resolve to 3600 tokens -- a 2.6x larger model
        # run that measures the wrong thing (it is ~4x slower).
        m.infer(x, num_tokens=(H // 14) * (W // 14), resolution_level=9,
                force_projection=True, apply_mask=False, use_fp16=False)
        sync()
        return (time.perf_counter() - t0) * 1000.0

    for k, m in arms.items():
        for _ in range(a.warmup):
            once(m)
    print("warmup done", flush=True)

    for r in range(a.rounds):
        order = list(arms) if r % 2 == 0 else list(arms)[::-1]
        for k in order:
            for _ in range(a.repeats):
                ts[k].append(once(arms[k]))
            srt = sorted(ts[k])
            print(f"  round {r} {k}: p50={srt[len(srt) // 2]:9.2f} "
                  f"min={srt[0]:9.2f}", flush=True)

    out = {"device": a.device, "threads": torch.get_num_threads(),
           "num_tokens": (H // 14) * (W // 14),
           "rounds": a.rounds, "warmup": a.warmup, "repeats": a.repeats,
           "H": H, "W": W, "S": 1, "arms": {}}
    for k in arms:
        s = sorted(ts[k])
        out["arms"][k] = {
            "p50": s[len(s) // 2],
            "p95": s[min(len(s) - 1, int(len(s) * 0.95))],
            "min": s[0],
            "median_of_rounds": statistics.median(
                [statistics.median(ts[k][i * a.repeats:(i + 1) * a.repeats])
                 for i in range(a.rounds)]),
            "n": len(s),
            "times_ms": [round(t, 2) for t in ts[k]],
        }
    o2, o3 = out["arms"]["moge2"], out["arms"]["moge3"]
    out["head_cost_ms_by_p50"] = round(o3["p50"] - o2["p50"], 2)
    out["head_cost_ms_by_min"] = round(o3["min"] - o2["min"], 2)
    out["head_fraction_of_moge3"] = round(
        (o3["p50"] - o2["p50"]) / o3["p50"], 4)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "arms"}, indent=2))
    for k in arms:
        print(k, {kk: vv for kk, vv in out["arms"][k].items()
                  if kk != "times_ms"})


if __name__ == "__main__":
    main()
