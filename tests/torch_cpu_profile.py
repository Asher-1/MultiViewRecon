#!/usr/bin/env python3
"""Op-level CPU profile of the OFFICIAL torch moge3 (Stage-A, refine_steps=0).

WHY: the moge2/moge3 CPU arm is 0.663x / 0.670x of official torch CPU, and the
claim "the gap is NOT the GEMMs" was made from a microbench of four encoder
linear shapes at torch.set_num_threads(32). The REAL torch CPU arm
(scripts/bench_torch_moge3.py --device cpu) never calls set_num_threads, so it
runs at torch's default (24 on this i9-14900K, one thread per physical core)
while ggml-cpu runs hardware_concurrency = 32. A per-op profile of the real
model at the real thread count is the only way to attribute the gap.

This script builds EXACTLY the model scripts/bench_torch_moge3.py builds
(official third_party/moge-src v2, fp32 pinned, remap_output='exp', refiner
dropped, num_tokens=1369, use_fp16=False) and profiles one steady-state
`infer()` call with torch.profiler (CPU activity only).

Output: per-op self CPU time, aggregated into families that map onto the ggml
ops of the cpp side (see FAMILY), plus the profiler's own overhead factor so
the absolute numbers can be rescaled to the unprofiled wall time.

Usage:
  /home/asher/.venvs/moge-cuda/bin/python tests/torch_cpu_profile.py \
      --out benchmarks/results/moge3/vk0011_ab/torch_cpu_profile_moge3_2026-12-11.txt
"""
import argparse
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H, W = 518, 518

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=None)
ap.add_argument("--warmup", type=int, default=3)
ap.add_argument("--threads", type=int, default=0,
                help="0 = leave torch's default (what the official bench uses)")
ap.add_argument("--arch", default="moge3", choices=("moge2", "moge3"),
                help="which official checkpoint to profile; moge2 has no refiner "
                     "and no normal head, so the same v2 construction path serves both")
args = ap.parse_args()

CKPT = os.environ.get("MOGE3_CKPT",
                      os.path.join(ROOT, "models", "pytorch", args.arch, "model.pt"))

sys.path.insert(0, os.path.join(ROOT, "third_party", "moge-src"))
from moge.model.v2 import MoGeModel  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "scripts"))
from pin_fp32 import pin_fp32  # noqa: E402
pin_fp32("torch_cpu_profile: the profiled arm must be fp32")

if args.threads:
    torch.set_num_threads(args.threads)

dev = torch.device("cpu")
ck = torch.load(CKPT, map_location="cpu", weights_only=True)
mc = dict(ck["model_config"])
mc.pop("refiner", None)
mc.pop("refiner_depth_resolution", None)
mc["remap_output"] = "exp"
model = MoGeModel(**mc)
missing, unexpected = model.load_state_dict(ck["model"], strict=False)
assert not missing, f"checkpoint is missing weights the model needs: {missing}"
model = model.to(dev).eval()
torch.set_grad_enabled(False)

frames = np.fromfile("/tmp/frames518_s1.bin", dtype=np.float32).reshape(1, H, W, 3)
x = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()


def one():
    model.infer(x, num_tokens=(H // 14) * (W // 14), resolution_level=9,
                force_projection=True, apply_mask=False, use_fp16=False)


for _ in range(args.warmup):
    one()

# unprofiled reference wall time (min of 3) -- what the official bench reports
ref = []
for _ in range(3):
    t0 = time.perf_counter()
    one()
    ref.append((time.perf_counter() - t0) * 1e3)
ref_min = min(ref)

from torch.profiler import ProfilerActivity, profile  # noqa: E402

t0 = time.perf_counter()
with profile(activities=[ProfilerActivity.CPU]) as prof:
    one()
prof_wall = (time.perf_counter() - t0) * 1e3

ev = list(prof.key_averages())
tot_self = sum(e.self_cpu_time_total for e in ev)

FAMILY = [
    (("aten::linear", "aten::addmm", "aten::mm", "aten::matmul", "aten::bmm"),
     "GEMM (linear/mm/addmm)"),
    (("aten::conv2d", "aten::conv_transpose2d", "aten::_convolution",
      "aten::convolution"), "conv2d / conv_transpose2d"),
    (("aten::scaled_dot_product_attention", "aten::_scaled_dot_product_flash_attention",
      "aten::_scaled_dot_product_efficient_attention"), "scaled_dot_product_attention"),
    (("aten::gelu", "aten::erf", "aten::relu"), "gelu / relu / erf"),
    (("aten::layer_norm", "aten::native_layer_norm"), "layer_norm"),
    (("aten::add", "aten::add_"), "add"),
    (("aten::mul", "aten::mul_"), "mul"),
    (("aten::cat",), "cat (concat)"),
    (("aten::copy_", "aten::contiguous", "aten::clone", "aten::to", "aten::_to_copy"),
     "copy / contiguous"),
    (("aten::constant_pad_nd", "aten::pad"), "pad"),
    (("aten::upsample_nearest2d", "aten::interpolate", "aten::_upsample_nearest_exact2d"),
     "upscale / interpolate"),
    (("aten::view", "aten::reshape", "aten::_unsafe_view", "aten::permute",
      "aten::transpose", "aten::expand", "aten::unsqueeze", "aten::squeeze",
      "aten::slice", "aten::select", "aten::narrow", "aten::split", "aten::chunk"),
     "view / reshape / permute (free)"),
]


def fam(key):
    for names, f in FAMILY:
        if key in names:
            return f
    return "other: " + key


by_op = defaultdict(lambda: [0.0, 0])
by_fam = defaultdict(lambda: [0.0, 0])
for e in ev:
    by_op[e.key][0] += e.self_cpu_time_total / 1e3   # us -> ms
    by_op[e.key][1] += e.count
    by_fam[fam(e.key)][0] += e.self_cpu_time_total / 1e3
    by_fam[fam(e.key)][1] += e.count

lines = []
w = lines.append
w(f"torch CPU op-level profile, OFFICIAL {args.arch}"
  + (" (Stage-A, refine_steps=0)" if args.arch == "moge3" else "")
  + ", 518x518 S=1")
w(f"torch {torch.__version__}  threads {torch.get_num_threads()} "
  f"(interop {torch.get_num_interop_threads()})  mkldnn {torch.backends.mkldnn.is_available()}")
w(f"unprofiled min-of-3 wall : {ref_min:.2f} ms")
w(f"profiled iteration wall : {prof_wall:.2f} ms  (profiler overhead "
  f"{prof_wall / ref_min:.2f}x)")
w(f"sum of self CPU time    : {tot_self / 1e3:.2f} ms  "
  f"({tot_self / 1e3 / ref_min:.2f}x the unprofiled wall -- torch's CPU ops are "
  f"internally multithreaded, so self time sums above the wall clock)")
w("")
w("FAMILIES (self CPU time, share of the profiled self total)")
w("")
w(f"  {'family':<40s} {'self ms':>10s} {'share':>7s} {'calls':>8s}")
for f, (ms, n) in sorted(by_fam.items(), key=lambda kv: -kv[1][0]):
    w(f"  {f:<40s} {ms:>10.2f} {ms / (tot_self / 1e3) * 100:>6.2f}% {n:>8d}")
w("")
w("TOP 30 OPS (self CPU time)")
w("")
w(f"  {'op':<48s} {'self ms':>10s} {'share':>7s} {'calls':>8s}")
for k, (ms, n) in sorted(by_op.items(), key=lambda kv: -kv[1][0])[:30]:
    w(f"  {k:<48s} {ms:>10.2f} {ms / (tot_self / 1e3) * 100:>6.2f}% {n:>8d}")

txt = "\n".join(lines) + "\n"
print(txt)
if args.out:
    with open(args.out, "w") as f:
        f.write(txt)
    print(f"wrote {args.out}")
