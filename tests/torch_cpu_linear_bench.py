#!/usr/bin/env python3
"""Torch-side twin of tests/cpu_ops_bench.cpp sections A/B, for the CPU gap.

WHY: the moge2/moge3 CPU arm is 0.645-0.670x of official torch CPU end to end,
and the claim "the gap is NOT the GEMMs" rests on ggml-cpu's F32 encoder linears
being FASTER than torch's on the same shapes. That claim was made from an
ad-hoc inline snippet whose output was never landed, so it could not be
re-checked. This script is the landed, re-runnable version.

SHAPES: read back from `vggt-cli --dot` / the ggml-vulkan perf logger, where
ggml_mul_mat(a={k,m}, b={k,n}) -> dst={m,n} and the logger prints
m = dst->ne[0], n = dst->ne[1], k = src1->ne[0]. The torch equivalent is
F.linear(x, w) with x = {n, k} and w = {m, k}, i.e. in_features = k and
out_features = m. Node counts are the real ones (96/24/24/4).

PROTOCOL: identical to the ggml side — warmup 2, 7 timed iterations, min-of-N,
32 threads (ggml-cpu uses hardware_concurrency, the same default
src/backend.cpp set_cpu_threads() uses). fp32 only: the CPU arm of both sides
runs fp32 weights, and TF32 is inert on CPU anyway.
"""
import argparse
import time

import torch
import torch.nn.functional as F

SHAPES = [
    # (k, m, n, count, tag)
    (1024, 1024, 1370, 96, "qkv/proj 1024x1024"),
    (4096, 1024, 1370, 24, "fc1 4096->1024"),
    (1024, 4096, 1370, 24, "fc2 1024->4096"),
    (1024, 1369, 1024, 4, "neck 1024x1369"),
]


def run(w, x, warmup, iters):
    for _ in range(warmup):
        F.linear(x, w)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        F.linear(x, w)
        ts.append((time.perf_counter() - t0) * 1e3)
    return min(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--iters", type=int, default=7)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    print(f"backend: torch {torch.__version__} CPU  threads: {args.threads} "
          f"(torch.set_num_threads)")
    print(f"warmup {args.warmup} / iters {args.iters}, min-of-N — the same "
          f"protocol as tests/cpu_ops_bench.cpp")
    print()
    print(f"    {'src0{k,m}x src1{k,n}':<20s} {'cnt':>4s} {'min ms':>10s} "
          f"{'GFLOP/s':>10s}")
    total = 0.0
    for k, m, n, count, tag in SHAPES:
        w = torch.randn(m, k, dtype=torch.float32)
        x = torch.randn(n, k, dtype=torch.float32)
        t = run(w, x, args.warmup, args.iters)
        flops = 2.0 * k * m * n
        print(f"    {tag:<20s} {count:>4d} {t:>9.2f}ms "
              f"{flops / (t / 1e3) / 1e9:>10.1f}")
        total += t * count
    print()
    print(f"    weighted by the real node counts (96/24/24/4): "
          f"{total:9.2f} ms")


if __name__ == "__main__":
    main()
