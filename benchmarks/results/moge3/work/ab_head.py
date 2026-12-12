#!/usr/bin/env python3
"""Interleaved A/B latency: moge3 with vs without the normal head.

Why interleaved
---------------
The GPU on this box is shared with an unrelated long-running process
(`ggml_demo.py`), which pins the SM clock to ~675-1155 MHz of 3105 and holds
30-40% utilization. Absolute milliseconds are therefore inflated (~23% on the
moge3 CUDA cell) and are NOT comparable to the shipped 38.0 ms.

Interleaving the two arms round-robin makes the RATIO valid even under
contention: both arms sample the same drifting clock, so the drift cancels in
the quotient. Taking the per-arm MIN over rounds additionally rejects
transient bursts. This matches the repo convention that only same-session
ratios are meaningful.

The `nohead` control is a byte-identical copy of moge3-f16.gguf with the
`moge3.has_normal_head` bool (offset 548) flipped to 0. Verified md5-identical
on local_points/depth/mask/scale/intrinsics, so it isolates the head exactly.

Regenerating the control (2026-12-12)
-------------------------------------
The 715 MB `moge3-f16-nohead.gguf` was DELETED in the 2026-12-12 cleanup
(`benchmarks/results/moge3/vk0013_ab/cleanup_inventory_2026-12-12.md`) because
it is a pure derived artifact: before deleting it, the file was proved to be
`models/gguf/moge3-f16.gguf` with byte 548 set back to 1 by a streaming md5
(head `52a464464bc3a525d37e177ff7b92ce7` == nohead-with-byte-548-restored
`52a464464bc3a525d37e177ff7b92ce7`, i.e. the two files differ in that ONE byte
only). `--make-nohead` rebuilds it in seconds; nothing else in the repo reads
it.
"""
import argparse
import json
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

HEAD = "models/gguf/moge3-f16.gguf"
NOHEAD = "benchmarks/results/moge3/work/moge3-f16-nohead.gguf"
NOHEAD_BOOL_OFFSET = 548  # `moge3.has_normal_head` in the GGUF KV block
FRAMES = "/tmp/frames518_s1.bin"
RES = 518


def make_nohead():
    """Rebuild NOHEAD from HEAD: copy, then flip the has_normal_head bool to 0."""
    with open(HEAD, "rb") as f:
        f.seek(NOHEAD_BOOL_OFFSET)
        cur = f.read(1)[0]
    if cur != 1:
        raise RuntimeError(f"{HEAD}: expected has_normal_head == 1 at byte "
                           f"{NOHEAD_BOOL_OFFSET}, found {cur}")
    Path(NOHEAD).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HEAD, NOHEAD)
    with open(NOHEAD, "r+b") as f:
        f.seek(NOHEAD_BOOL_OFFSET)
        f.write(b"\x00")
    print(f"wrote {NOHEAD} ({Path(NOHEAD).stat().st_size} bytes)")


def run(cli, gguf, warmup, repeats):
    cmd = [cli, "--model", gguf, "--bin", FRAMES, "--H", str(RES),
           "--W", str(RES), "--S", "1", "--out-prefix", "/tmp/mapggml_ab",
           "--timing", "--warmup", str(warmup), "--repeats", str(repeats)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{cli} {gguf} failed:\n{p.stderr[-1500:]}")
    m = re.search(r'\{"backend".*\}', p.stderr)
    if not m:
        raise RuntimeError(f"no timing JSON:\n{p.stderr[-1500:]}")
    t = json.loads(m.group(0))["timing_ms"]
    return t["inference_p50"], t["inference_p95"], t["iterations_ms"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--make-nohead", action="store_true",
                    help="rebuild the nohead control GGUF and exit")
    a = ap.parse_args()

    if a.make_nohead:
        make_nohead()
        return 0
    if not Path(NOHEAD).exists():
        raise SystemExit(f"{NOHEAD} is missing — run with --make-nohead first")

    arms = {"head": HEAD, "nohead": NOHEAD}
    p50 = {k: [] for k in arms}
    p95 = {k: [] for k in arms}
    iters = {k: [] for k in arms}
    for r in range(a.rounds):
        # round-robin the arms so both see the same clock drift
        for k, g in arms.items():
            m50, m95, its = run(a.cli, g, a.warmup, a.repeats)
            p50[k].append(m50)
            p95[k].append(m95)
            iters[k].extend(its)
            print(f"  round {r} {k:7s} p50={m50:9.2f} p95={m95:9.2f}",
                  flush=True)

    out = {"label": a.label, "cli": a.cli, "rounds": a.rounds,
           "warmup": a.warmup, "repeats": a.repeats, "arms": {}}
    for k in arms:
        allit = sorted(iters[k])
        out["arms"][k] = {
            "p50_rounds": p50[k],
            "p50_min": min(p50[k]),
            "p50_median": statistics.median(p50[k]),
            "iter_min": allit[0],
            "iter_p50": allit[len(allit) // 2],
            "n_iters": len(allit),
        }
    h = out["arms"]["head"]
    n = out["arms"]["nohead"]
    out["head_cost_ms_by_min"] = round(h["iter_min"] - n["iter_min"], 3)
    out["head_cost_ms_by_p50"] = round(h["iter_p50"] - n["iter_p50"], 3)
    out["ratio_by_min"] = round(n["iter_min"] / h["iter_min"], 4)
    print(json.dumps(out, indent=2))
    Path("benchmarks/results/moge3/work").mkdir(parents=True, exist_ok=True)
    Path(f"benchmarks/results/moge3/work/ab_{a.label}.json").write_text(
        json.dumps(out, indent=2))


if __name__ == "__main__":
    sys.exit(main())
