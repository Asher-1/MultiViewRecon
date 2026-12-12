#!/usr/bin/env python3
"""Promote the SHIPPED-binary same-session rows into benchmarks/results/<arch>/.

Why this exists: the chart pipeline (`scripts/plot_charts_model.py`) reads
`benchmarks/results/<arch>/latency_<arch>_*.json` and `bench_torch_*.json`
NON-recursively, and a bar whose numerator and denominator come from different
sessions is not a measurement (RESULTS.md §21.7 / AGENTS iron rule #2). The
3-arm run in this directory is ONE alternating session (torch / cpp-CUDA /
cpp-Vulkan, arm order rotated every round, SM clock sampled after every arm),
so its rows are the ones the latency bar must show.

v1 (kept as `promote_rows_v1_f16round.py`) promoted ONE FILE per backend: the
round holding that backend's **f16** minimum. The q8_0 entry riding inside that
file therefore came from the f16-best round, not from the q8_0-best round.
`verify_q8_deviation.py` measured the consequence on this session:

    moge2 CUDA0   +0.0000%      moge2 Vulkan0  +0.3281%
    moge3 CUDA0   +0.8758%      moge3 Vulkan0  +0.0000%

i.e. the §22.9 "up to 0.9%" wording held, but only because 0.9% happened to be
just above this session's q8_0 inter-round spread — the true bound is that
spread, not a constant. v2 (this file) promotes **per quant**: each entry comes
from the round holding THAT quant's session minimum, so every bar equals the
session minimum exactly. Entries may still come from different rounds, but
always from the SAME session — the property that matters — and the provenance
is written into the promoted file (`promoted_from`).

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
STAMP = "2026-12-12_pre-per-quant-promote"
BACKENDS = ("CUDA0", "Vulkan0")
# top-level scalars that must be identical in every round, otherwise merging
# entries across rounds would silently build a file that never existed
INVARIANT = ("cli", "model", "H", "W", "S", "repeats", "warmup", "tracking",
             "f16_act")


def _round_files(name):
    for r in sorted(p for p in AB.glob("r*") if p.is_dir()):
        f = r / name
        if f.exists():
            yield r, f


def promote_torch(arch, src, dst_name):
    best = None
    for r, f in _round_files(src):
        d = json.loads(f.read_text())
        mn = d["infer_ms_min"]
        if best is None or mn < best[0]:
            best = (mn, r, f, d)
    if best is None:
        print(f"  !! no {src} in any round")
        return None
    res = ROOT / "benchmarks" / "results" / arch
    hist = res / "history"
    hist.mkdir(exist_ok=True)
    dst = res / dst_name
    if dst.exists() and dst.read_bytes() == best[2].read_bytes():
        print(f"  {arch}: {dst.relative_to(ROOT)} already IS the best round "
              f"({best[1].name}, min {best[0]:.2f} ms) — left untouched")
        return best[0]
    if dst.exists():
        shutil.move(str(dst), str(hist / f"{dst.stem}_{STAMP}{dst.suffix}"))
    shutil.copy2(best[2], dst)
    print(f"  {arch}: {dst.relative_to(ROOT)} <- {best[2].relative_to(AB)} "
          f"(min {best[0]:.2f} ms)")
    return best[0]


def promote_latency(arch, be):
    name = f"latency_{arch}_518x518x1_{be}.json"
    per_quant = {}          # quant -> (min_ms, round_name, entry)
    invariants = set()
    for r, f in _round_files(name):
        d = json.loads(f.read_text())
        invariants.add(tuple((k, d.get(k)) for k in INVARIANT))
        for q, e in d["entries"].items():
            mn = min(e["iterations_ms"])
            if q not in per_quant or mn < per_quant[q][0]:
                per_quant[q] = (mn, r.name, e)
    if not per_quant:
        print(f"  !! no {name} in any round")
        return None
    if len(invariants) != 1:
        raise SystemExit(f"{name}: rounds disagree on top-level metadata "
                         f"({len(invariants)} variants) — refusing to merge")
    # body from the f16-best round (falls back to the first round seen)
    f16_round = per_quant.get("f16", (None, None, None))[1]
    base_doc = None
    for r, f in _round_files(name):
        if f16_round is None or r.name == f16_round:
            base_doc = json.loads(f.read_text())
            break
    merged = {k: v for k, v in base_doc.items() if k != "entries"}
    merged["entries"] = {q: e for q, (_, _, e) in per_quant.items()}
    merged["promoted_from"] = {q: {"round": rn, "min_ms": round(mn, 4)}
                               for q, (mn, rn, _) in per_quant.items()}
    merged["promote_note"] = (
        "per-quant session minima of ONE alternating session; entries may "
        "come from different rounds of that session (see promoted_from). "
        "promote_rows.py v2, 2026-12-12.")

    res = ROOT / "benchmarks" / "results" / arch
    hist = res / "history"
    hist.mkdir(exist_ok=True)
    dst = res / name
    if dst.exists():
        shutil.move(str(dst), str(hist / f"{dst.stem}_{STAMP}{dst.suffix}"))
    dst.write_text(json.dumps(merged, indent=2) + "\n")
    for q, (mn, rn, _) in sorted(per_quant.items()):
        print(f"  {arch}: {dst.relative_to(ROOT)} [{q}] <- {rn} "
              f"(min {mn:.3f} ms)")
    return per_quant


for arch in ARCHES:
    print(f"== {arch}")
    promote_torch(arch, f"torch_{arch}_cuda.json", f"bench_torch_{arch}_cuda.json")
    for be in BACKENDS:
        promote_latency(arch, be)
