#!/usr/bin/env python3
"""Same-session, interleaved moge3 CPU latency: cpp vs the OFFICIAL torch arm.

Why this exists
---------------
RESULTS.md 14.4 reports the moge3 CPU cell as **0.89x** (cpp 2630.4 ms vs torch
2348.41 ms) -- the only cell in the fleet where cpp loses. Two things about that
pair are not controlled:

1. The torch arm was produced by `scripts/bench_torch_moge3.py`, which builds
   the model from `third_party/mapanything-src/.../external/moge/models/v2.py`
   -- a VENDORED COPY. The official baseline
   (`third_party/moge-src/baselines/moge.py`) imports `moge.model` from
   `third_party/moge-src`. Re-running the shipped script on a quiet machine
   gives 2481.8 ms; building the same checkpoint from moge-src gives 1641 ms.
   That 1.5x gap is a property of the module copy, not of the model.
2. The cpp arm (2630.36 ms) and the torch arm were measured in different
   sessions, with warmup 1 / repeats 3 each, on a box whose RESULTS.md 10.3
   explicitly says was under "shared desktop load".

This script makes the pair controlled: one process, three arms, round-robin
with the order alternating each round, so any drift cancels in the ratio.

Arms
----
  cpp_f16          build-cpu/bin/vggt-cli, models/gguf/moge3-f16.gguf
  torch_official   moge-src `moge.model.v2.MoGeModel`  (the official baseline)
  torch_vendored   mapanything-src vendored v2 copy    (what 14.4 measured)

Both torch arms load the SAME checkpoint with the SAME
`num_tokens=(H//14)*(W//14)`=1369 grid the cpp CLI runs, `apply_mask=False`,
`use_fp16=False` -- i.e. exactly `scripts/bench_torch_moge3.py`'s call.

Usage:
  python3 benchmarks/results/moge3/work/ab_cpu_cpp_vs_torch.py --rounds 3
"""
import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "third_party" / "moge-src"))

H = W = 518
NUM_TOKENS = (H // 14) * (W // 14)
FRAMES = "/tmp/frames518_s1.bin"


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
    missing, unexpected = m.load_state_dict(ck["model"], strict=False)
    assert not missing, f"missing {missing}"
    assert all(k.startswith("refiner.") for k in unexpected), \
        f"unexpected {[k for k in unexpected if not k.startswith('refiner.')]}"
    return m.to(dev).eval()


def build_vendored(ck, dev):
    sys.path.insert(0, str(ROOT / "third_party" / "mapanything-src"))
    from mapanything.models.external.moge.models.v2 import MoGeModel
    mc = dict(ck["model_config"])
    mc.pop("refiner", None)
    mc.pop("refiner_depth_resolution", None)
    mc["remap_output"] = "exp"
    m = MoGeModel(**mc)
    missing, unexpected = m.load_state_dict(ck["model"], strict=False)
    assert not missing, f"missing {missing}"
    assert all(k.startswith("refiner.") for k in unexpected), \
        f"unexpected {[k for k in unexpected if not k.startswith('refiner.')]}"
    return m.to(dev).eval()


def cpp_once(cli, gguf, warmup, repeats):
    """Run the CLI once; return its own per-iteration list (ms)."""
    cmd = [cli, "--model", gguf, "--bin", FRAMES, "--H", str(H), "--W", str(W),
           "--S", "1", "--out-prefix", "/tmp/mapggml_cpu_ab", "--timing",
           "--warmup", str(warmup), "--repeats", str(repeats)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{cli} failed:\n{p.stderr[-2000:]}")
    m = re.search(r'\{"backend".*\}', p.stderr)
    if not m:
        raise RuntimeError(f"no timing JSON:\n{p.stderr[-2000:]}")
    return json.loads(m.group(0))["timing_ms"]["iterations_ms"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--cli", default=None)
    ap.add_argument("--gguf", default=str(ROOT / "models" / "gguf" /
                                          "moge3-f16.gguf"))
    ap.add_argument("--gguf-q8", default=str(ROOT / "models" / "gguf" /
                                             "moge3-q8_0.gguf"))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "results" /
                                         "moge3" / "work" /
                                         "ab_cpu_cpp_vs_torch.json"))
    ap.add_argument("--only", default="",
                    help="comma-separated arm subset; used to isolate why the "
                         "same torch model measures 47.9 ms standalone "
                         "(scripts/bench_torch_moge3.py) but 38.8 ms inside this "
                         "interleaved harness")
    a = ap.parse_args()
    if a.cli is None:
        a.cli = str(ROOT / ("build-cuda" if a.device == "cuda" else "build-cpu")
                    / "bin" / "vggt-cli")

    torch.set_grad_enabled(False)
    dev = torch.device(a.device)
    frames = np.fromfile(FRAMES, dtype=np.float32)
    x = torch.from_numpy(frames.reshape(1, H, W, 3)).permute(0, 3, 1, 2)
    x = x.contiguous().to(dev)

    want = [k for k in a.only.split(",") if k] or \
        ["cpp_f16", "cpp_q8_0", "torch_official", "torch_vendored"]
    print(f"device={a.device} threads={torch.get_num_threads()} "
          f"num_tokens={NUM_TOKENS} arms={want}", flush=True)
    ck = load_ckpt()
    mo = mv = None
    if "torch_official" in want:
        print("building torch_official (moge-src) ...", flush=True)
        mo = build_official(ck, dev)
    if "torch_vendored" in want:
        print("building torch_vendored (mapanything copy) ...", flush=True)
        mv = build_vendored(ck, dev)
    # build_vendored's mapanything import flips matmul.allow_tf32 True and
    # float32_matmul_precision to "high" PROCESS-WIDE, which contaminates the
    # torch_official arm too (both live in this process). Measured: with the
    # vendored model merely RESIDENT, torch_official drops 47.77 -> 38.72 ms.
    # Pin fp32 so every arm is the official fp32 baseline. See scripts/pin_fp32.py.
    sys.path.insert(0, str(ROOT / "scripts"))
    from pin_fp32 import pin_fp32  # noqa: E402
    pin_fp32("ab_cpu_cpp_vs_torch: every torch arm must be fp32")

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

    def torch_once(m):
        sync()
        t0 = time.perf_counter()
        m.infer(x, num_tokens=NUM_TOKENS, resolution_level=9,
                force_projection=True, apply_mask=False, use_fp16=False)
        sync()
        return (time.perf_counter() - t0) * 1000.0

    arms = {
        "cpp_f16": lambda: cpp_once(a.cli, a.gguf, a.warmup, a.repeats),
        "cpp_q8_0": lambda: cpp_once(a.cli, a.gguf_q8, a.warmup, a.repeats),
        "torch_official": lambda: [torch_once(mo) for _ in range(a.repeats)],
        "torch_vendored": lambda: [torch_once(mv) for _ in range(a.repeats)],
    }
    if a.only:
        keep = [k for k in a.only.split(",") if k]
        unknown = [k for k in keep if k not in arms]
        assert not unknown, f"unknown arms {unknown}; have {list(arms)}"
        arms = {k: v for k, v in arms.items() if k in keep}
        # a subset can drop the reference arm the summary ratios divide by
        if "cpp_f16" not in arms:
            arms["cpp_f16"] = None
    ts = {k: [] for k in arms if arms[k] is not None}

    for r in range(a.rounds):
        order = list(arms) if r % 2 == 0 else list(arms)[::-1]
        for k in order:
            if arms[k] is None:
                continue
            ts[k].extend(arms[k]())
            s = sorted(ts[k])
            print(f"  round {r} {k:15s} p50={s[len(s) // 2]:9.2f} "
                  f"min={s[0]:9.2f}", flush=True)

    out = {"device": a.device, "threads": torch.get_num_threads(),
           "num_tokens": NUM_TOKENS, "H": H, "W": W, "S": 1,
           "rounds": a.rounds, "warmup": a.warmup, "repeats": a.repeats,
           "only": a.only, "arms": {}}
    for k in ts:
        s = sorted(ts[k])
        out["arms"][k] = {
            "p50": s[len(s) // 2],
            "p95": s[min(len(s) - 1, int(len(s) * 0.95))],
            "min": s[0],
            "n": len(s),
            "times_ms": [round(t, 2) for t in ts[k]],
        }
    c = out["arms"].get("cpp_f16")
    for k in ts:
        if k == "cpp_f16":
            continue
        t = out["arms"][k]
        if c is None:
            continue
        out[f"speedup_{k}"] = round(t["p50"] / c["p50"], 4)
        # Contention can only ADD latency, never subtract it, so min-of-N is a
        # lower bound that converges to the uncontended truth while p50 does
        # not. On this box a NoMachine remote desktop (`nxnode.bin`, 34 d uptime,
        # 500 MiB, 22-28% util) is a PERMANENT co-tenant, so "wait for an
        # exclusive GPU" never succeeds and every absolute CUDA number carries a
        # right tail (measured 2026-12-09: moge3 f16 p50 39.51 vs min 38.36 vs
        # the uncontended 37.99). The min ratio is therefore the alignment
        # metric; the p50 ratio is reported for continuity with older cells.
        out[f"speedup_{k}_min"] = round(t["min"] / c["min"], 4)
    if "torch_vendored" in ts and "torch_official" in ts:
        out["vendored_over_official"] = round(
            out["arms"]["torch_vendored"]["p50"] /
            out["arms"]["torch_official"]["p50"], 4)
    # quantify the contention floor: how far each arm's p50 sits above its own
    # min. A large spread means the absolute number is inflated and only the
    # min (or the interleaved ratio) should be quoted.
    out["contention_floor_pct"] = {
        k: round(100.0 * (v["p50"] - v["min"]) / v["min"], 2)
        for k, v in out["arms"].items()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "arms"}, indent=2))
    for k in ts:
        print(k, {kk: vv for kk, vv in out["arms"][k].items()
                  if kk != "times_ms"})
    print("contention floor (p50 over min, %):", out["contention_floor_pct"])


if __name__ == "__main__":
    main()
