#!/usr/bin/env python3
"""Promote the SHIPPED-binary CPU session rows into benchmarks/results/<arch>/.

Same contract as the GPU `promote_rows.py`: one alternating session, per arm the
round holding that arm's session minimum, previous rows MOVED into
`benchmarks/results/<arch>/history/` (invisible to both non-recursive globs).

The rows being replaced were measured at 14:52 on 2026-12-12, i.e. BEFORE the
0.27.0 pin + rebuild, so leaving them live would have shown 0.24.0 CPU bars next
to 0.27.0 GPU bars in the same chart.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
AB = Path(__file__).resolve().parent
ARCHES = sys.argv[1:] or ["moge2", "moge3"]
STAMP = "2026-12-12_pre-0270-cpu-session"


def _min_of(path, quant=None):
    d = json.loads(path.read_text())
    if quant is None:
        return d["infer_ms_min"]
    return min(d["entries"][quant]["iterations_ms"])


def promote(arch, src, dst_name, quant=None):
    rounds = sorted(p for p in AB.glob("r*") if p.is_dir())
    best = None
    for r in rounds:
        f = r / src
        if not f.exists():
            continue
        mn = _min_of(f, quant)
        if best is None or mn < best[0]:
            best = (mn, f)
    if best is None:
        print(f"  !! no {src} in any round")
        return
    res = ROOT / "benchmarks" / "results" / arch
    hist = res / "history"
    hist.mkdir(exist_ok=True)
    dst = res / dst_name
    if dst.exists():
        shutil.move(str(dst), str(hist / f"{dst.stem}_{STAMP}{dst.suffix}"))
    shutil.copy2(best[1], dst)
    print(f"  {arch}: {dst.relative_to(ROOT)} <- {best[1].relative_to(AB)} "
          f"(min {best[0]:.2f} ms)")


for arch in ARCHES:
    print(f"== {arch}")
    promote(arch, f"torch_{arch}_cpu.json", f"bench_torch_{arch}_cpu.json")
    promote(arch, f"latency_{arch}_518x518x1_CPU.json",
            f"latency_{arch}_518x518x1_CPU.json", quant="f16")
