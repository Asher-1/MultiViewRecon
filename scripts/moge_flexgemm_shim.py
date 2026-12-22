#!/usr/bin/env python3
"""Repair `tl.cumprod(..., reverse=True)` on Triton 3.2.0 for flex_gemm.

Why this module exists
----------------------
`flex_gemm` derives mixed-radix strides on-device with

    strides = tl.cumprod(vec, 0, reverse=True) // vec

at three call sites, all 1-D / `axis=0`:

    kernels/triton/neighbor_cache/neighbor_map.py   (_make_conv_delta_inline)
    kernels/triton/neighbor_cache/output_coords.py (kstride_vec)
    kernels/triton/utils.py                        (_shape_to_strides_inline)

On Triton 3.2.0 `tl.cumprod(x, 0, reverse=True)` does NOT compute a reverse
cumulative product: it broadcasts the TOTAL product into every lane. Measured
on a 4-lane `(1, 3, 3, 3)` vector, forward gives the correct `[1, 3, 9, 27]`
while reverse gives `[27, 27, 27, 27]` instead of `[27, 27, 9, 3]`.

Consequence for MoGe-3's refiner: `_make_conv_delta_inline` turns the 27
submanifold taps into only THREE distinct offsets — every tap in
`v in [0, 9)` reads `delta(-1,-1,-1)`, every tap in `[9, 18)` reads
`delta(0,0,0)`, every tap in `[18, 27)` reads `delta(1,1,1)`. The sparse
convolution silently computes a 3-tap convolution instead of a 27-tap one.
Measured against an independent pure-pytorch reference on a 192-voxel
synthetic grid: `rel(mean) = 1.41` (i.e. no correlation at all) with the bug,
`1.8e-7` with this shim.

Why the obvious repairs are not enough
--------------------------------------
Every textbook workaround is also broken on this Triton, and each fails in a
DIFFERENT way — which is why the self-check below tests both the value and its
use in a broadcast, at several lengths:

  * `flip(cumprod(flip(x), reverse=False))` — the outer `tl.flip` of a scan
    result yields the right answer in the lower half and the total product in
    the upper half. Correct at N=4, wrong at N=8/16. `tl.debug_barrier()`
    between the two steps does not help.
  * `tl.associative_scan(..., reverse=True)` — broken identically.
  * `rev = tl.max(fwd_incl) // (fwd_incl // x)` — the only formulation whose
    STORED vector is right at every N, but it is silently wrong the moment the
    result is broadcast: `idx[:, None] // rev[None, :]` reads `fwd_incl`
    instead of `rev` (proved by `1 // rev` returning `[1,0,0,0]`, which is
    `1 // fwd_incl`, not `1 // rev`). A self-check that only reads the stored
    vector would have passed this and shipped a broken refiner.
  * The bug is also NOT monotone in N: raw reverse cumprod is wrong at
    N=4/8/16 and right at N=32, so a single-N self-check is a false comfort.

The formulation that does work
------------------------------
Build the D x D triangular product table and reduce the LAST COLUMN, which
needs only the FORWARD scan (verified correct at every N) and a reduction
along a non-leading axis (verified correct at every N):

    n    : tl.constexpr = input.shape[0]
    od   = tl.arange(0, n)
    q    = tl.where(od[None, :] >= od[:, None], input[None, :], 1)   # (D, D)
    p    = cumprod(q, axis=1, reverse=False)   # p[i,j] = prod_{i<=k<=j} x[k]
    rev  = tl.sum(p * (od[None, :] == n - 1), axis=1)                # p[i, D-1]

The last column is picked with a masked SUM rather than `tl.max`, so the
formulation makes no monotonicity assumption and is exact for negative inputs
too (kernel sizes and shape extents are positive, so this is only headroom).
There is no division, so a zero extent cannot trap.

Contract: 1-D input, `axis=0`. That is all three flex_gemm call sites. A
`tl.static_assert` rejects anything else at compile time rather than silently
computing the wrong strides. `prod(shape) < 2**31` is flex_gemm's own
precondition for the int32 serialisation, unchanged by this shim.

Scope
-----
This bug is INERT at `refine_steps=0`: no Triton kernel is compiled, so
MoGe-3's historical Stage-A gate (6/6), official-harness and reconstruction
numbers are unaffected. It bites only once the refiner actually runs, which
is why it survived until Stage B started (the shipped 2026-12-22 refiner tier
uses this shim on the torch side).

`SparsePool3d` is NOT affected (its reduction runs off the cache's CSR
segments, derived from already-materialised edges), and neither is the real
MoGe-3 upsample path (it consumes `down_cache.T`, whose edges are already
materialised). Only the submanifold convolutions — and any upsample that
builds its own cache instead of reusing a transposed one — are wrong.

Usage
-----
Import this module BEFORE the first flex_gemm kernel launch:

    import moge_flexgemm_shim            # noqa: F401  (side-effect import)
    import moge.model.v3

Triton's in-process cache is keyed on the kernel's own source, so a kernel
already compiled in this process keeps its pre-patch binary: importing the
shim late is a silent no-op for those kernels. Import it first, at module
scope.

`apply()` is idempotent and self-verifying across every probed length, for
both the value and its broadcast, so a silently ineffective patch (a different
Triton, a renamed builtin, changed reduction semantics) fails loudly instead of
producing plausible garbage.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

__all__ = ["apply", "is_applied", "probe", "PROBED_SHAPES"]

_APPLIED = False
_ORIG_CUMPROD = None

# Vector lengths the reverse scan must get right. D (the coord-rank fed to the
# three call sites) is a `tl.arange` extent, hence a power of two; MoGe-3's
# refiner uses D=4 (batch, i, j, z_bin), but the shim must not be a landmine
# for any other rank. `PROBE_V` is the broadcast height the check divides by.
PROBED_SHAPES = (
    (1, 3, 3, 3),
    (1, 518, 518, 512),
    (1, 3, 3, 3, 1, 1, 1, 1),
    (1, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    (1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
     1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
)
PROBE_V = 32


def is_applied() -> bool:
    return _APPLIED


def _reference_reverse_cumprod(values):
    """Host-side truth for a 1-D reverse inclusive cumprod."""
    out, acc = [], 1
    for v in reversed(values):
        acc *= int(v)
        out.append(acc)
    return list(reversed(out))


@triton.jit
def _cumprod_fixed(input, axis: tl.constexpr = 0, reverse: tl.constexpr = False):
    """`tl.cumprod` with a working reverse scan (see module docstring)."""
    if reverse:
        tl.static_assert(axis == 0, "moge_flexgemm_shim: reverse scan is 1-D axis=0 only")
        tl.static_assert(len(input.shape) == 1, "moge_flexgemm_shim: reverse scan is 1-D only")
        n: tl.constexpr = input.shape[0]
        od = tl.arange(0, n)
        q = tl.where(od[None, :] >= od[:, None], input[None, :], 1)
        p = _ORIG_CUMPROD(q, axis=1, reverse=False)
        last = (od[None, :] == n - 1).to(tl.int32)
        return tl.sum(p * last, axis=1)
    else:
        return _ORIG_CUMPROD(input, axis=axis, reverse=False)


# Two kernels with DIFFERENT source on purpose: Triton's in-process cache is
# keyed on the kernel's own source, so re-running one probe kernel after
# patching `tl.cumprod` would hand back the binary compiled before the patch
# and report a false failure. (The cross-process disk cache is NOT a hazard: it
# does key on the patched builtin, verified by compiling the same-named kernel
# raw, then shimmed, then raw again in three separate processes.)
@triton.jit
def _probe_kernel_before(x_ptr, idx_ptr, out_ptr, bc_ptr,
                         D: tl.constexpr, V: tl.constexpr):
    od = tl.arange(0, D)
    ov = tl.arange(0, V)
    x = tl.load(x_ptr + od).to(tl.int32)
    idx = tl.load(idx_ptr + ov).to(tl.int32)
    rev = tl.cumprod(x, 0, reverse=True)
    tl.store(out_ptr + od, rev)
    tl.store(bc_ptr + ov[:, None] * D + od[None, :], idx[:, None] // rev[None, :])


@triton.jit
def _probe_kernel_after(x_ptr, idx_ptr, out_ptr, bc_ptr,
                        D: tl.constexpr, V: tl.constexpr):
    od = tl.arange(0, D)
    ov = tl.arange(0, V)
    x = tl.load(x_ptr + od).to(tl.int32)
    idx = tl.load(idx_ptr + ov).to(tl.int32)
    y = tl.cumprod(x, 0, reverse=True)
    tl.store(out_ptr + od, y)
    tl.store(bc_ptr + ov[:, None] * D + od[None, :], idx[:, None] // y[None, :])


def probe(kernel=None, values=(1, 3, 3, 3), v: int = PROBE_V):
    """Compile and run a throwaway kernel.

    Returns `(rev, broadcast)` — the reverse cumprod as stored, and
    `idx[:, None] // rev[None, :]` for `idx = arange(v)`. Both are checked:
    the broadcast is where a value-correct-but-unusable formulation fails.
    """
    d = len(values)
    x = torch.tensor(list(values), dtype=torch.int32, device="cuda")
    idx = torch.arange(v, dtype=torch.int32, device="cuda")
    out = torch.zeros(d, dtype=torch.int32, device="cuda")
    bc = torch.zeros((v, d), dtype=torch.int32, device="cuda")
    (kernel or _probe_kernel_after)[(1,)](x, idx, out, bc, d, v)
    torch.cuda.synchronize()
    return [int(t) for t in out.tolist()], bc.tolist()


def _expected(values, v: int = PROBE_V):
    rev = _reference_reverse_cumprod(values)
    return rev, [[i // s for s in rev] for i in range(v)]


def _diff(values, got, want) -> str:
    rev, bc = got
    want_rev, want_bc = want
    return (f"      stored     {rev}\n"
            f"      want       {want_rev}\n"
            f"      broadcast  bad rows "
            f"{sum(1 for a, b in zip(bc, want_bc) if a != b)}/{len(want_bc)}"
            + (f", first v={next(i for i, (a, b) in enumerate(zip(bc, want_bc)) if a != b)}"
               if any(a != b for a, b in zip(bc, want_bc)) else ""))


def apply(force: bool = False) -> None:
    """Patch `tl.cumprod` and prove the patch took effect at every probed N.

    `force=False` makes the call a no-op once applied, so importing this
    module from several places is safe.
    """
    global _APPLIED, _ORIG_CUMPROD
    if _APPLIED and not force:
        return

    want = {v: _expected(v) for v in PROBED_SHAPES}
    got_before = {v: probe(_probe_kernel_before, v) for v in PROBED_SHAPES}

    broken = [v for v in PROBED_SHAPES if got_before[v] != want[v]]
    if not broken:
        # Nothing to repair: a Triton build whose reverse scan is correct.
        _APPLIED = True
        print(f"moge_flexgemm_shim: triton {triton.__version__} reverse cumprod "
              f"already correct at N={[len(v) for v in PROBED_SHAPES]}; "
              f"nothing to patch", flush=True)
        return

    if _ORIG_CUMPROD is None:
        _ORIG_CUMPROD = tl.cumprod
    tl.cumprod = _cumprod_fixed

    got_after = {v: probe(_probe_kernel_after, v) for v in PROBED_SHAPES}
    still_broken = [v for v in PROBED_SHAPES if got_after[v] != want[v]]
    if still_broken:
        lines = [
            "moge_flexgemm_shim failed to repair tl.cumprod(reverse=True).",
            f"  triton            : {triton.__version__}",
        ]
        for v in PROBED_SHAPES:
            mark = "  <<< STILL WRONG" if v in still_broken else ""
            lines.append(f"  N={len(v)} {list(v)}{mark}")
            lines.append(_diff(v, got_after[v], want[v]))
        lines.append("Refusing to run the MoGe-3 refiner against a silently "
                     "wrong sparse-convolution neighbor map.")
        raise RuntimeError("\n".join(lines))

    _APPLIED = True
    print(f"moge_flexgemm_shim: repaired tl.cumprod(reverse=True) on triton "
          f"{triton.__version__} at N={[len(v) for v in PROBED_SHAPES]} "
          f"(broken before: N={[len(v) for v in broken]})", flush=True)


apply()
