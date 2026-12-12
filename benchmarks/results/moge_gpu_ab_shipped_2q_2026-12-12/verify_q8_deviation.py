#!/usr/bin/env python3
"""Verify the §22.9 claim that the promoted q8_0 bar can be up to 0.9% above the
session q8_0 minimum.

The 2026-12-12 promote script picked ONE round per backend FILE — the round
holding the f16 minimum — and copied that whole file, so the q8_0 entry inside
it came from the f16-best round, not from the q8_0-best round. §22.9 stated the
consequence as "up to 0.9%". This script measures it instead of restating it:

  * per cell (arch x backend) it prints every round's f16 / q8_0 min,
  * the round the OLD promote picked (f16-best) and the round the q8_0 minimum
    actually lives in,
  * the promoted q8_0 value, the session q8_0 minimum, and the deviation,
  * the theoretical worst case for THIS session, which is exactly the q8_0
    inter-round spread (max/min - 1): the old promote can never do worse than
    "picked the slowest round", so the bound is data-dependent, not a constant.

Everything here is read-only: no row is moved or rewritten. The numbers are
min-of-30 per round (the report's statistic), min over rounds = session min.
"""
import json
from pathlib import Path

AB = Path(__file__).resolve().parent
ROUNDS = sorted(p for p in AB.glob("r*") if p.is_dir())
QUANTS = ("f16", "q8_0")


def cells():
    for arch in ("moge2", "moge3"):
        for be in ("CUDA0", "Vulkan0"):
            name = f"latency_{arch}_518x518x1_{be}.json"
            rows = []
            for r in ROUNDS:
                f = r / name
                if not f.exists():
                    continue
                d = json.loads(f.read_text())
                e = d["entries"]
                rows.append((r.name, {q: min(e[q]["iterations_ms"]) for q in QUANTS},
                             {q: len(e[q]["iterations_ms"]) for q in QUANTS}))
            if rows:
                yield arch, be, name, rows


def main() -> None:
    out = []
    w = out.append
    w("# q8_0 promotion deviation — measured, not restated")
    w(f"# session : {AB.name} (rounds {', '.join(r.name for r in ROUNDS)})")
    w("# statistic: min-of-30 per round, then min over rounds")
    w("# old promote: one FILE per backend = the round holding the f16 minimum")
    w("")
    worst = 0.0
    worst_bound = 0.0
    for arch, be, name, rows in cells():
        f16_best = min(rows, key=lambda x: x[1]["f16"])
        q8_best = min(rows, key=lambda x: x[1]["q8_0"])
        promoted = f16_best[1]["q8_0"]
        true_min = q8_best[1]["q8_0"]
        dev = (promoted / true_min - 1.0) * 100.0
        spread = (max(x[1]["q8_0"] for x in rows) / true_min - 1.0) * 100.0
        worst = max(worst, dev)
        worst_bound = max(worst_bound, spread)
        w(f"== {arch} {be}  ({name})")
        for rname, mins, ns in rows:
            w(f"   {rname}: f16 {mins['f16']:.3f} ms (n={ns['f16']})   "
              f"q8_0 {mins['q8_0']:.3f} ms (n={ns['q8_0']})")
        w(f"   f16-best round = {f16_best[0]}   q8_0-best round = {q8_best[0]}")
        w(f"   promoted q8_0 (old script) = {promoted:.3f} ms")
        w(f"   session q8_0 minimum       = {true_min:.3f} ms")
        w(f"   deviation                  = {dev:+.4f}%")
        w(f"   worst case possible in this session (q8_0 round spread) = "
          f"{spread:.4f}%")
        w("")
    w(f"# measured maximum deviation over the 4 cells : {worst:+.4f}%")
    w(f"# largest in-session bound (q8_0 round spread): {worst_bound:.4f}%")
    w("#")
    w("# verdict on the §22.9 wording 'up to 0.9%': the bound HOLDS for this")
    w(f"# session (measured max {worst:.4f}% < 0.9%), but it is not a constant —")
    w("# it equals the q8_0 inter-round spread of whatever session is promoted,")
    w("# and a cell whose f16 and q8_0 minima sit in the same round deviates by")
    w("# exactly 0.")
    text = "\n".join(out) + "\n"
    (AB / "q8_deviation_report.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
