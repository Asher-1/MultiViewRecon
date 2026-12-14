#!/usr/bin/env python3
"""Derive the clocks.tsv that parse_gpu_ts_attrib.py expects from the idle-gated
run's arms.tsv.

The idle-gated runner (run_gpu_ts_attrib_idle.sh) records the SAME per-arm
clock statistics as run_gpu_ts_attrib.sh plus the co-tenant columns, but in a
different file (arms.tsv) with extra fields, so the main parser finds no
clocks.tsv and emits "missing a valid arm". This converter re-emits the exact
original columns so report_idle.txt can be produced without re-running anything.

Columns the parser actually reads: model, round, arm, mode, valid (filter) and
clk_median_busy / n_busy / n_samples / util_median (printed). The min/max
columns are recomputed from the raw *.clk sample files when that file still
belongs to this attempt (a retried arm overwrote its earlier sample file); for
superseded attempts they are filled with the median and flagged in the comment
column-free way (the parser never reads them).
"""
import csv
import statistics
import sys
from pathlib import Path

RAW = Path(sys.argv[1] if len(sys.argv) > 1 else "raw_idle")
OUT = RAW / "clocks.tsv"

HEAD = ["model", "round", "arm", "mode", "attempt", "n_samples", "clk_median",
        "clk_min", "clk_max", "clk_median_busy", "n_busy", "util_median",
        "util_max", "mem_max", "rc", "valid"]

rows = list(csv.DictReader((RAW / "arms.tsv").open(), delimiter="\t"))
last_attempt = {}
for r in rows:
    tag = f"{r['model']}_{r['arm']}_{r['mode']}_r{r['round']}"
    last_attempt[tag] = max(last_attempt.get(tag, 0), int(r["attempt"]))


def clk_stats(path):
    if not path.exists():
        return None
    vals = [l.split() for l in path.read_text().splitlines() if l.strip()]
    if not vals:
        return None
    c = [float(v[0]) for v in vals]
    u = [float(v[1]) for v in vals]
    m = [float(v[2]) for v in vals]
    busy = [x for x, y in zip(c, u) if y >= 20.0]
    return {
        "n": len(vals),
        "med": statistics.median(c), "min": min(c), "max": max(c),
        "busy_med": statistics.median(busy) if busy else statistics.median(c),
        "n_busy": len(busy),
        "util_med": statistics.median(u), "util_max": max(u), "mem_max": max(m),
    }


with OUT.open("w", newline="") as f:
    w = csv.writer(f, delimiter="\t")
    w.writerow(HEAD)
    for r in rows:
        tag = f"{r['model']}_{r['arm']}_{r['mode']}_r{r['round']}"
        st = clk_stats(RAW / f"{tag}.clk") if int(r["attempt"]) == last_attempt[tag] else None
        if st is None:
            st = {"n": int(r["n_samples"] or 0),
                  "med": float(r["clk_med"] or 0), "min": float(r["clk_med"] or 0),
                  "max": float(r["clk_med"] or 0),
                  "busy_med": float(r["clk_med_busy"] or 0),
                  "n_busy": int(r["n_busy"] or 0),
                  "util_med": float(r["util_med"] or 0),
                  "util_max": float(r["util_med"] or 0), "mem_max": 0.0}
        w.writerow([r["model"], r["round"], r["arm"], r["mode"], r["attempt"],
                    st["n"], f"{st['med']:.0f}", f"{st['min']:.0f}",
                    f"{st['max']:.0f}", f"{st['busy_med']:.0f}", st["n_busy"],
                    f"{st['util_med']:.0f}", f"{st['util_max']:.0f}",
                    f"{st['mem_max']:.0f}", r["rc"], r["valid"]])
print(f"wrote {OUT} ({len(rows)} rows)")
