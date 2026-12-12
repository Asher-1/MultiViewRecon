#!/usr/bin/env python3
"""Promote the SHIPPED-binary same-session rows into benchmarks/results/<arch>/.

Why this exists: the chart pipeline (`scripts/plot_charts_model.py`) reads
`benchmarks/results/<arch>/latency_<arch>_*.json` and `bench_torch_*.json`
NON-recursively, and a bar whose numerator and denominator come from different
sessions is not a measurement (RESULTS.md §21.7 / AGENTS iron rule #2). The
3-arm run in this directory is ONE alternating session (torch / cpp-CUDA /
cpp-Vulkan, arm order rotated every round, SM clock sampled after every arm),
so its rows are the ones the latency bar must show.

Per ARM we promote the round holding that arm's session minimum (the report's
statistic is min-of-30 per round, then min over rounds) — every arm still comes
from the same session, only the round differs by <=0.4% for the cpp arms.

The previous rows are MOVED into `benchmarks/results/<arch>/history/`, never
deleted: the sub-directory is invisible to both non-recursive globs
(`plot_charts_model.py`, `gen_moge2_report.py`), so nothing archived can
silently overwrite a live row.
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
AB = Path(__file__).resolve().parent
ARCHES = sys.argv[1:] or ["moge2", "moge3"]
STAMP = "2026-12-12_pre-2q-session"


def _min_of(path, quant=None):
    d = json.loads(path.read_text())
    if quant is None:  # torch json
        return d["infer_ms_min"], d
    ent = d["entries"][quant]
    return min(ent["iterations_ms"]), d


def promote(arch, src, dst_name, quant=None):
    rounds = sorted(p for p in AB.glob("r*") if p.is_dir())
    best = None
    for r in rounds:
        f = r / src
        if not f.exists():
            continue
        mn, _ = _min_of(f, quant)
        if best is None or mn < best[0]:
            best = (mn, f)
    if best is None:
        print(f"  !! no {src} in any round")
        return None
    res = ROOT / "benchmarks" / "results" / arch
    hist = res / "history"
    hist.mkdir(exist_ok=True)
    dst = res / dst_name
    if dst.exists():
        shutil.move(str(dst), str(hist / f"{dst.stem}_{STAMP}{dst.suffix}"))
    shutil.copy2(best[1], dst)
    print(f"  {arch}: {dst.relative_to(ROOT)} <- {best[1].relative_to(AB)} "
          f"(min {best[0]:.2f} ms)")
    return best[0]


for arch in ARCHES:
    print(f"== {arch}")
    promote(arch, f"torch_{arch}_cuda.json", f"bench_torch_{arch}_cuda.json")
    for be in ("CUDA0", "Vulkan0"):
        promote(arch, f"latency_{arch}_518x518x1_{be}.json",
                f"latency_{arch}_518x518x1_{be}.json", quant="f16")
