#!/usr/bin/env python3
"""Re-anchor the §20.3 CPU per-node family table on the SHIPPED ggml 0.27.0
binaries, with the patch-0013 lever separated from the 0.24.0 -> 0.27.0 change.

Inputs (produced by run_cpu_logger_0270.sh):
  raw/<model>_r<N>_{A,D}.log   arm A = shipped (patch 0013 ON)
                               arm D = MAPGGML_NO_CPU_CONVT_GEMM=1 (0013 OFF)
  raw/<model>.dot              the graph, for the exact conv-path join

The family mapping is NOT re-implemented here: every log is aggregated with
`benchmarks/results/moge_cpu_ab_2026-12-12/parse_cpu_logger.py` (the same
parser §20.3's table was built with), so a delta against §20.3 is a delta of
the SAME families.

Statistic: the fastest steady block (identical to §20.3), taken over the
rounds of each arm.

The old table is kept as history — this script only READS the §20.3 numbers
to print deltas, it never rewrites them.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
PARSER = (HERE.parent / "moge_cpu_ab_2026-12-12" / "parse_cpu_logger.py")

# RESULTS.md §20.3 (pre-0013, ggml 0.24.0, 2026-12-12) — the table this run
# re-anchors. Kept verbatim so the deltas are auditable.
OLD = {
    "conv family": (139, 842.11),          # 74 IM2COL + 65 conv-path GEMM
    "linears": (156, 1027.14),             # 144 encoder + 12 head/patch-embed
    "ADD": (368, 166.40),
    "CONV_TRANSPOSE_2D": (12, 170.50),
    "UNARY": (56, 108.52),
    "PAD": (46, 47.52),
    "MUL": (100, 15.06),
    "UPSCALE": (7, 29.52),
    "FLASH_ATTN_EXT": (24, 226.65),
    "NORM": (52, 11.41),
    "CONT": (87, 13.22),
    "CONCAT": (2, 0.96),
}
OLD_TOTAL = (1052, 2659.54)


def parse_log(log, dot):
    out = RAW / (log.stem + ".families.json")
    cmd = [sys.executable, str(PARSER), "--log", str(log), "--dot", str(dot),
           "--warmup", "2", "--out", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"parser failed on {log}:\n{r.stderr[-2000:]}")
    d = json.loads(out.read_text())
    # CLI --timing line (the logger's block total excludes upload/readback)
    timing = None
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("{"):
            try:
                timing = json.loads(line)
            except json.JSONDecodeError:
                pass
    return d, timing


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "moge3"
    dot = RAW / f"{model}.dot"
    arms = {}
    for arm in ("A", "D"):
        best = None
        for log in sorted(RAW.glob(f"{model}_r*_{arm}.log")):
            d, timing = parse_log(log, dot)
            if best is None or d["total_ms"] < best[0]["total_ms"]:
                best = (d, timing, log.name)
        if best is None:
            raise SystemExit(f"no logs for arm {arm}")
        arms[arm] = best

    out = []
    w = out.append
    a, ta, la = arms["A"]
    d, td, ld = arms["D"]
    w(f"# CPU per-node logger re-anchor — {model}, SHIPPED ggml 0.27.0")
    w("# protocol: moge3-f16.gguf, 518x518 S=1, --warmup 2 --repeats 4,")
    w("#           MAPGGML_CPU_PERF_LOGGER=1, build-cpu/bin/vggt-cli,")
    w("#           report = FASTEST steady block (the §20.3 statistic)")
    w(f"# arm A ({la}): {a['nodes']} nodes, {a['total_ms']:.2f} ms"
      + (f", CLI inference p50 {ta['timing_ms']['inference_p50']:.2f} ms"
         if ta else ""))
    w(f"# arm D ({ld}): {d['nodes']} nodes, {d['total_ms']:.2f} ms"
      + (f", CLI inference p50 {td['timing_ms']['inference_p50']:.2f} ms"
         if td else ""))
    w("# arm A = patch 0013 SHIPPED; arm D = MAPGGML_NO_CPU_CONVT_GEMM=1")
    w("")
    w("## family table — old (§20.3, pre-0013, ggml 0.24.0) vs new (0.27.0)")
    w("")
    w("| family | nodes old/new | old ms | new ms (arm A) | Δ ms | Δ % | "
      "arm D ms (0013 OFF) | 0013 lever ms (D−A) |")
    w("|---|---|---|---|---|---|---|---|")
    fams = [f for f in OLD] + [f for f in a["families"] if f not in OLD]
    for f in fams:
        on, om = OLD.get(f, (0, 0.0))
        nn, nm = a["families"].get(f, {"nodes": 0, "ms": 0.0})["nodes"], \
            a["families"].get(f, {"nodes": 0, "ms": 0.0})["ms"]
        dn, dm = d["families"].get(f, {"nodes": 0, "ms": 0.0})["nodes"], \
            d["families"].get(f, {"nodes": 0, "ms": 0.0})["ms"]
        delta = nm - om
        pct = (100.0 * delta / om) if om else float("nan")
        w(f"| {f} | {on}/{nn} | {om:.2f} | {nm:.2f} | {delta:+.2f} | "
          f"{pct:+.1f}% | {dm:.2f} | {dm - nm:+.2f} |")
    w(f"| **TOTAL** | {OLD_TOTAL[0]}/{a['nodes']} | {OLD_TOTAL[1]:.2f} | "
      f"{a['total_ms']:.2f} | {a['total_ms'] - OLD_TOTAL[1]:+.2f} | "
      f"{100.0 * (a['total_ms'] - OLD_TOTAL[1]) / OLD_TOTAL[1]:+.1f}% | "
      f"{d['total_ms']:.2f} | {d['total_ms'] - a['total_ms']:+.2f} |")
    w("")
    w("## reading the deltas")
    w("* the old column is a DIFFERENT BINARY and a DIFFERENT SESSION "
      "(0.24.0, pre-0013), so its delta mixes the lever, the ggml upgrade and "
      "session drift; the arm-D column is the same binary and the same "
      "session, so `0013 lever ms` is a clean same-session measurement of "
      "patch 0013 on top of 0.27.0.")
    w("* anything left in `new − old` that the 0013 column does not explain is "
      "0.27.0 + session drift, and is reported as such — it is NOT attributed "
      "to a family.")
    w("")
    w("## per-op (arm A, all ops, for the family-mapping audit)")
    for op, v in sorted(a["ops"].items(), key=lambda kv: -kv[1]["ms"]):
        w(f"  {op:24s} {v['nodes']:6d} {v['ms']:10.2f}")
    w("")
    w("## per-op (arm D)")
    for op, v in sorted(d["ops"].items(), key=lambda kv: -kv[1]["ms"]):
        w(f"  {op:24s} {v['nodes']:6d} {v['ms']:10.2f}")

    text = "\n".join(out) + "\n"
    (HERE / "report.txt").write_text(text)
    (HERE / "report.json").write_text(json.dumps({
        "arm_A": {"log": la, "total_ms": a["total_ms"], "nodes": a["nodes"],
                  "families": a["families"], "ops": a["ops"],
                  "cli_p50": ta["timing_ms"]["inference_p50"] if ta else None},
        "arm_D": {"log": ld, "total_ms": d["total_ms"], "nodes": d["nodes"],
                  "families": d["families"], "ops": d["ops"],
                  "cli_p50": td["timing_ms"]["inference_p50"] if td else None},
        "old_20_3": {k: {"nodes": v[0], "ms": v[1]} for k, v in OLD.items()},
        "old_total": {"nodes": OLD_TOTAL[0], "ms": OLD_TOTAL[1]},
    }, indent=2) + "\n")
    print(text, end="")


if __name__ == "__main__":
    main()
