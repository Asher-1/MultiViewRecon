#!/usr/bin/env python3
"""Pin torch's fp32 matmul policy, undoing mapanything's import-time side effect.

Why this module exists
----------------------
Importing anything from `third_party/mapanything-src` flips two PROCESS-WIDE
torch flags as a module-level side effect:

    torch.backends.cuda.matmul.allow_tf32   False -> True
    torch.get_float32_matmul_precision()    "highest" -> "high"

Measured 2026-12-09 with `benchmarks/results/moge3/work/probe_tf32_contamination.py`
on moge3 (518x518, num_tokens=1369, `use_fp16=False`):

    arm              min ms   vs official_fp32
    official_fp32     47.97   1.0000x     <- moge-src, TF32 off
    official_tf32     38.76   1.2376x     <- same model, TF32 on
    vendored_fp32     48.07   0.9979x     <- mapanything copy, TF32 off
    vendored_tf32     39.03   1.2291x     <- what spy_torch_moge{2,3}.py do today

So the flags are worth **1.24x** on speed, and on numerics `vendored_tf32` vs
`official_fp32` is `points max_rel 1.198e-02`, `normal max_rel 8.559e+01`
(`normal` is a unit vector, so tiny components blow up the relative error).
Meanwhile `vendored_fp32` vs `official_fp32` is BIT-EXACT on intrinsics / depth /
normal and `points max_rel 6.389e-05`.

Conclusion: **the module copy is not the problem, TF32 is.** The vendored copy can
stay as the spy module as long as TF32 is pinned off — and it must be, because
the cpp side runs true fp32 and the gate is supposed to measure cpp against the
OFFICIAL fp32 reference. Gating against a TF32 reference silently widens every
gate cell by ~1.7e-4 med / 1.2e-2 max on `points`.

Usage
-----
Call `pin_fp32()` AFTER any mapanything import, at module scope:

    from pin_fp32 import pin_fp32
    pin_fp32("spy_torch_moge3: gate reference must be fp32")

Set `MAPGGML_ALLOW_TF32=1` to keep TF32 (the A/B control arm). The function prints
to stderr whenever it actually changes a flag, so a contaminated run is visible in
the log rather than silent.
"""
from __future__ import annotations

import os
import sys


def pin_fp32(reason: str = "") -> bool:
    """Force fp32 matmuls (or TF32 if `MAPGGML_ALLOW_TF32=1`).

    Returns True if a flag actually changed. Never raises: a torch without CUDA
    still exposes these knobs, and a missing torch is the caller's problem, not
    this guard's.
    """
    import torch

    allow = os.environ.get("MAPGGML_ALLOW_TF32") not in (None, "", "0")
    want_tf32 = bool(allow)
    before = (torch.backends.cuda.matmul.allow_tf32,
              torch.get_float32_matmul_precision())
    torch.backends.cuda.matmul.allow_tf32 = want_tf32
    torch.set_float32_matmul_precision("high" if want_tf32 else "highest")
    # cudnn.allow_tf32 defaults to True and the probes show it changes nothing
    # here (convs are im2col + matmul, not cudnn), so it is left alone rather
    # than silently narrowed.
    after = (torch.backends.cuda.matmul.allow_tf32,
             torch.get_float32_matmul_precision())
    if before != after:
        print(f"[pin_fp32] {reason or '(no reason given)'}: "
              f"matmul.allow_tf32 {before[0]} -> {after[0]}, "
              f"float32_matmul_precision {before[1]!r} -> {after[1]!r}"
              f"{' [MAPGGML_ALLOW_TF32 set]' if want_tf32 else ''}",
              file=sys.stderr, flush=True)
    return before != after


if __name__ == "__main__":
    import torch
    print("before:", torch.backends.cuda.matmul.allow_tf32,
          torch.get_float32_matmul_precision())
    changed = pin_fp32("cli")
    print("after :", torch.backends.cuda.matmul.allow_tf32,
          torch.get_float32_matmul_precision(), f"(changed={changed})")
