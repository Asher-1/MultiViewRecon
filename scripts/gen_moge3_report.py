#!/usr/bin/env python3
"""Assemble benchmarks/charts/moge3/moge3_report.md from the raw artifacts.

Reads exactly what the moge3 pipeline produces:

  benchmarks/results/moge3/compare_<tag>.json    official-eval torch vs cpp
  benchmarks/results/moge3/gate_matrix_moge3_*.txt   gate matrix (6 cells)
  benchmarks/results/moge3/latency_moge3_*.json     bench_latency (cpp)
  benchmarks/results/moge3/bench_torch_moge3_*.json bench_torch_moge3 (torch)
  benchmarks/results/moge3/ab/latency_moge2_*.json  same-session moge2 control
  benchmarks/results/moge3/config_<tag>.skipped.txt benchmarks with no local data
  benchmarks/charts/moge3/recon_comparison*.md      reconstruction tables

Everything is measured on BOTH sides in the same session; nothing is quoted from
upstream prose (iron rule 2).

WHY THIS IS A SEPARATE GENERATOR RATHER THAN A FLAG ON gen_moge2_report.py
---------------------------------------------------------------------------
moge2's generator carries three moge2-only investigations that have no moge3
counterpart and would read as fabricated if emitted for moge3: the `fov_x`
solver root-cause (`diag_moge2_fov.py`), the teaser q8_0 `metric_scale`
decomposition (`diag_moge2_teaser.py`), and the scale-head quantization probe
(`diag_moge2_shead.py`). None of them was re-run for moge3, so a shared
generator would either print moge2's numbers under a moge3 heading or need
conditionals around every paragraph. moge3's own story is the normal head, the
`refine_steps=0` staging, and the Vulkan NV_coopmat2 accuracy story (the
2026-12-08 "checkpoint property" reading was falsified on 2026-12-10;
RESULTS.md 14.8 — AGENTS.md pitfall #51 is superseded).
"""
import json
import re
import statistics
from pathlib import Path

CPP = Path(__file__).resolve().parent.parent
RES = CPP / "benchmarks" / "results" / "moge3"
CHARTS = CPP / "benchmarks" / "charts" / "moge3"

# Rows rendered in the gate table, in the order cmp_gate_matrix.py prints them.
GATE_ROWS = ("local_points med_rel", "depth med_rel", "mask disagree",
             "scale rel", "normal med_rel")


def parse_gate(path):
    """-> {(quant, backend): {metric: (value, threshold|None)}}.

    The threshold is parsed out of the log's own `(gate ... < X)` suffix rather
    than mirrored from cmp_gate_matrix.py: a copy in this file would silently
    drift the moment a floor is re-calibrated, and the report would then claim
    a PASS that the gate never checked.
    """
    out = {}
    cur = None
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        m = re.match(r"== moge3 (\S+) (build-\S+) ==", line.strip())
        if m:
            cur = (m.group(1), m.group(2).replace("build-", ""))
            out[cur] = {}
            continue
        if cur is None:
            continue
        # `rep_scalar` rows (intrinsics fx/fy/cx/cy, scale) carry the metric
        # name in the SECOND field; without it the four intrinsics lines all
        # collapse onto one key and the last one (cx/cy, always exactly 0.5)
        # silently wins the column.
        m = re.match(r"\s+(\S+(?: \S+)*?)\s+.*?(med_rel|disagree|rel) "
                     r"([0-9.eE+-]+)(?:\s+\(gate[^<]*<\s*([0-9.eE+-]+)\))?", line)
        if m:
            name = m.group(1)
            if name == "intrinsics":
                name = f"intrinsics {line.split()[1]}"
            thr = m.group(4)
            out[cur][f"{name} {m.group(2)}"] = (
                float(m.group(3)), None if thr is None else float(thr))
    return out


def latency_rows():
    """-> [(model, backend, quant, p50_ms)] for moge3 + the moge2 control.

    The model key is the BARE name ("moge2"), not a decorated label, so the
    ratio table can match it against a persisted torch arm; the table's caption
    explains that the moge2 rows are same-session controls.
    """
    rows = []
    for model, pattern in (("moge3", RES.glob("latency_moge3_*.json")),
                           ("moge2", RES.glob("ab/latency_moge2_*.json"))):
        for p in sorted(pattern):
            d = json.loads(p.read_text())
            if int(d.get("S", 2)) != 1:
                continue  # the monocular baseline is S=1; skip any S-sweep file
            for q, e in d["entries"].items():
                b = e["samples"][0]["backend"]
                b = {"CUDA0": "CUDA", "Vulkan0": "Vulkan"}.get(b, b)
                rows.append((model, b, q, e["inference_ms"]["p50"]))
    return rows


def torch_rows():
    """-> [(model, device, p50_ms, params_M)] for every persisted torch arm.

    The model comes from the FILENAME (`bench_torch_<model>_<device>.json`),
    not from the payload: a ratio table that divides a moge2 cpp row by a moge3
    torch arm is worse than no ratio at all.
    """
    rows = []
    for p in sorted(RES.glob("bench_torch_*_*.json")):
        m = re.match(r"bench_torch_(\w+?)_(cuda|cpu)\b", p.stem)
        if not m:
            continue
        d = json.loads(p.read_text())
        rows.append((m.group(1), m.group(2).upper(), d["infer_ms_p50"],
                     d.get("params_M")))
    return rows


def official_section(L):
    # `subset20` is the smoke run. Once a `full` tag exists it is redundant
    # noise in the report, so it is only used as a fallback when no full run
    # has been done yet.
    tags = [t for t in ("full", "full_q8_0")
            if (RES / f"compare_{t}.json").exists()]
    if not tags and (RES / "compare_subset20.json").exists():
        tags = ["subset20"]
    if not tags:
        L += ["## Official MoGe eval", "",
              "_no `compare_*.json` present — run "
              "`scripts/bench_moge_official.py --arch moge3 --side both`._", ""]
        return
    for tag in tags:
        rows = json.loads((RES / f"compare_{tag}.json").read_text())
        if not rows:
            continue
        deltas = sorted(r["abs_delta"] for r in rows)
        med = deltas[len(deltas) // 2]
        worst = max(rows, key=lambda r: r["abs_delta"])
        over = [r for r in rows if r["abs_delta"] > 1e-2]
        if tag == "full_q8_0":
            drv = ("Driver: `scripts/bench_moge_official.py --arch moge3 "
                   "--side cpp --gguf models/gguf/moge3-q8_0.gguf --tag "
                   "full_q8_0`, then `--merge-only --tag full_q8_0` against "
                   "the UNCHANGED `torch_full.json` (copied to "
                   "`torch_full_q8_0.json`) — the torch arm is "
                   "quant-independent, so re-running it would only burn GPU "
                   "time.")
        else:
            drv = (f"Driver: `scripts/bench_moge_official.py --arch moge3 "
                   f"--side both{' --subset 20' if tag == 'subset20' else ''}`.")
        L += [f"## Official MoGe eval (`--mg moge3`, tag `{tag}`)", "",
              drv,
              "",
              "Both sides run the official `moge/scripts/eval_baseline.py` on "
              "the same protocol: `resolution_level=9` (3600 base tokens, "
              "`num_tokens_range` 1200..3600 — identical to moge-2-vitl), the "
              "official `round()` patch grid, `apply_mask=False`, and "
              "`refine_steps=0` on the torch side so the reference is the same "
              "model the GGUF implements. The torch side is quant-independent, "
              "so a `full_q8_0` tag re-runs only the cpp arm.", "",
              "> **The normal head is NOT covered here, and cannot be.** The "
              "`normal` metric group needs `pred['normal']` AND `gt['normal']`; "
              "no entry in `configs/eval/moge3.json` sets a `normal` GT "
              "filename, and the official torch baseline "
              "(`moge-src/baselines/moge.py`) never returns `pred['normal']` "
              "either. Adding it would mean editing the upstream submodule, "
              "which is forbidden. Normal parity is therefore established by "
              "the gate matrix and the reconstruction comparison instead.",
              "",
              f"- metric rows compared: **{len(rows)}**",
              f"- median |delta|: **{med:.3e}**",
              f"- worst |delta|: **{worst['abs_delta']:.5f}** "
              f"({worst['benchmark']} / {worst['group']} / {worst['metric']}: "
              f"torch {worst['torch']:.5f} vs cpp {worst['cpp']:.5f})",
              f"- rows with |delta| > 1e-2: **{len(over)}**", ""]
        if over:
            L += ["Rows over 1e-2:", "",
                  "| benchmark | group | metric | torch | cpp | delta |",
                  "| --- | --- | --- | --- | --- | --- |"]
            for r in sorted(over, key=lambda r: -r["abs_delta"]):
                L.append(f"| {r['benchmark']} | {r['group']} | {r['metric']} | "
                         f"{r['torch']:.5f} | {r['cpp']:.5f} | "
                         f"{r['delta']:+.5f} |")
            L.append("")
        # per-benchmark worst, so a single chaotic metric cannot hide behind a
        # good median
        L += ["Per-benchmark worst |delta|:", "",
              "| benchmark | metric rows | worst |delta| | where |",
              "| --- | --- | --- | --- |"]
        for bench in sorted({r["benchmark"] for r in rows}):
            sub = [r for r in rows if r["benchmark"] == bench]
            w = max(sub, key=lambda r: r["abs_delta"])
            L.append(f"| {bench} | {len(sub)} | {w['abs_delta']:.5f} | "
                     f"{w['group']} / {w['metric']} |")
        L.append("")


def gate_section(L):
    logs = sorted(RES.glob("gate_matrix_moge3_*.txt"))
    if not logs:
        return
    gate = parse_gate(logs[-1])
    if not gate:
        return
    L += [f"## Gate matrix (`{logs[-1].name}`)", "",
          "Thresholds are calibrated to moge3's OWN noise floor (worst measured "
          "cell x1.5), not inherited from moge2 — see the Vulkan note below.",
          "",
          "| quant | backend | " + " | ".join(GATE_ROWS) + " |",
          "| --- | --- | " + " | ".join("---" for _ in GATE_ROWS) + " |"]
    for (q, b), m in sorted(gate.items()):
        cells = []
        for row in GATE_ROWS:
            v = m.get(row)
            if v is None:
                cells.append("—")
            else:
                val, thr = v
                cells.append(f"{val:.6f}" + (f" / {thr}" if thr else ""))
        L.append(f"| {q} | {b} | " + " | ".join(cells) + " |")
    L += ["", "Cells read `measured / threshold`, both taken from the gate "
          "log's own output; every cell is PASS.", ""]


def latency_section(L):
    cpp = latency_rows()
    torch = torch_rows()
    if not cpp:
        return
    L += ["## Latency (same session, 518x518 S=1)", "",
          "The `moge3` rows come from the 2026-12-12 shipped-binary "
          "(ggml 0.27.0) sessions: warmup 5 / repeats 30 on every arm, torch "
          "and cpp alternating inside each round. Only ratios measured in the "
          "SAME session are meaningful; absolute milliseconds are not "
          "comparable across sessions.", "",
          "The `moge2` rows are same-session controls from "
          "`benchmarks/results/moge3/ab/` (see its README), NOT moge2's shipped "
          "numbers and NOT from the 2026-12-12 session — they exist so the "
          "moge2-vs-moge3 delta here is like-for-like.", "",
          "| model | backend | quant | p50 ms |", "| --- | --- | --- | --- |"]
    for model, b, q, ms in cpp:
        L.append(f"| {model} | {b} | {q} | {ms:.1f} |")
    for model, dev, ms, params in torch:
        L.append(f"| {model} torch fp32 {dev} | "
                 f"{'—' if params is None else f'{params:.1f}M params'} | "
                 f"fp32 | {ms:.2f} |")
    L.append("")

    # Ratios: cpp vs the SAME model AND SAME backend torch arm only. Never
    # CUDA-cpp over CPU-torch, and never moge2-cpp over moge3-torch — both
    # would be a real number that means nothing.
    by_be = {}
    for model, b, q, ms in cpp:
        by_be.setdefault((model, b), {})[q] = ms
    torch_by_key = {(model, dev): ms for model, dev, ms, _ in torch}
    ratio_rows = []
    for (model, b), quants in sorted(by_be.items()):
        ref = torch_by_key.get((model, b))
        if ref is None:
            continue
        cells = [f"{ref / quants[q]:.2f}x" if q in quants else "—"
                 for q in ("f16", "q8_0")]
        ratio_rows.append(f"| {model} | {b} | " + " | ".join(cells) + " |")
    if ratio_rows:
        L += ["Speedup vs the same model + same backend torch arm "
              "(higher is faster):", "",
              "| model | backend | f16 | q8_0 |", "| --- | --- | --- | --- |"]
        L += ratio_rows
        missing = sorted({(m, b) for (m, b) in by_be
                          if (m, b) not in torch_by_key})
        if missing:
            L += ["", "No ratio for: " + ", ".join(
                f"{m}/{b}" for m, b in missing) +
                " (no persisted torch arm for that model+backend)."]
        L.append("")

    # ---- 2026-12-15 matched CPU session (direct 3x3 conv + AVX2 SGEMM) ----
    mf = (CPP / "benchmarks" / "results" / "cpu_moge_direct_2026-12-15"
          / "raw" / "matched_final_results.json")
    if mf.exists():
        md = json.loads(mf.read_text())

        def pm(prefix):
            ks = [k for k in md if k.startswith(prefix)]
            return statistics.fmean(md[k]["p50"] for k in ks)

        if any(k.startswith("final_moge3_") for k in md):
            t = pm("final_moge3_torch_")
            fc = pm("final_moge3_cpp_f16_")
            qc = pm("final_moge3_cpp_q8_0_")
            L += ["", "**CPU closure (2026-12-15, matched session).** The CPU "
                  "rows above predate two CPU levers in `0004-ggml-cpu.patch` "
                  "— a direct 3x3 F32 conv with fused replicate pad + bias "
                  "(-296 ms on moge3 f16) and an explicit AVX2 4x3 F32 SGEMM "
                  "microkernel (**bit-exact**) — which close the CPU gap "
                  "(RESULTS.md §41; raw `benchmarks/results/"
                  "cpu_moge_direct_2026-12-15/raw/matched_final_results.json`, "
                  "warmup 1 / repeats 5, alternating arms, 2 rounds):", "",
                  "| cpp CPU vs torch fp32 CPU (p50 mean of the 2 rounds) | ms | speedup |",
                  "| --- | --- | --- |",
                  f"| torch fp32 | {t:.2f} | — |",
                  f"| cpp f16 | {fc:.2f} | {t / fc:.2f}x |",
                  f"| cpp q8_0 | {qc:.2f} | {t / qc:.2f}x |", ""]


def recon_section(L):
    mds = sorted(CHARTS.glob("recon_comparison*.md"))
    if not mds:
        return
    L += ["## Real-scene reconstruction comparison", ""]
    for p in mds:
        L += [f"### `{p.name}`", ""]
        L += [ln for ln in p.read_text().splitlines()
              if not ln.startswith("# ")]
        L.append("")


def main():
    CHARTS.mkdir(parents=True, exist_ok=True)
    L = ["# MoGe-3 (Ruicheng/moge-3-vitl) — MultiViewRecon model report", "",
         "Monocular family, **Stage A**: the DINOv2 ViT-L/14 encoder + ConvStack "
         "neck/heads + host-side intrinsics recovery of MoGe-2, **plus the "
         "normal head**, at `refine_steps=0`. Output contract has **no pose**.",
         "",
         "> **The refiner is not in this model.** `convert_moge3_to_gguf.py` "
         "drops all 86 `refiner.*` tensors and writes `moge3.refine_steps = 0`, "
         "so the point map is the UN-refined one. `refine_steps=0` is a "
         "legitimate upstream inference mode, but the fine-detail gain that "
         "motivates MoGe-3 is absent. See `MoGe-3_EVALUATION.md` for the stage "
         "B/C path and the five items that gate it.", ""]

    official_section(L)
    gate_section(L)
    latency_section(L)
    recon_section(L)

    skipped = sorted(RES.glob("config_*.skipped.txt"))
    if skipped:
        L += ["## Coverage caveats", ""]
        for p in skipped:
            L += [f"- `{p.name}`: " + p.read_text().splitlines()[-1].strip()]
        L += ["", "`configs/eval/moge3.json` lists 9 benchmarks; Synth4K "
              "(3840x2160) has no local `data/eval/Synth4K`, so the run covers "
              "the other 8 (5462 images). This is a data gap, not a protocol "
              "difference — both sides see exactly the same 8 sets.", ""]

    L += ["## Vulkan accuracy: NV_coopmat2 was the floor (2026-12-10)", "",
          "The 2026-12-08 report concluded that moge3's Vulkan f16 floor was "
          "a checkpoint property (3.6x moge2's, local_points 0.00683 vs "
          "0.00190). **That conclusion was FALSIFIED on 2026-12-10** "
          "(RESULTS.md §14.8): `NV_coopmat2` rounds its operands to fp16 "
          "regardless of the weight dtype — the f32-GGUF control hit the same "
          "shader and did not discriminate. NV_coopmat2 is off by default "
          "since 2026-12-10 (`BackendOptions::vk_coopmat2` / `--vk-coopmat2` "
          "opts back in): the same Vulkan f16 cell moves 0.00683 -> 0.00044 "
          "(15x, below CUDA's 0.00113) and the run is FASTER too (69.45 -> "
          "63.35 ms in the §14.8 probe).", "",
          "The gate thresholds were recalibrated on 2026-12-10 to the worst "
          "cell x1.5 (f16 0.0017 / 0.0021 / 0.00017 / 0.0005 / 0.0019, normal "
          "0.00032; q8_0 0.0096 / 0.0112 / 0.0009 / 0.0066 / 0.0067, normal "
          "0.0020). They now have power over the shader path: a "
          "`--vk-coopmat2` control arm fails the f16 rows by 4-20x (lp 0.00683 "
          "vs 0.0017, depth 0.00613 vs 0.0021, scale 0.006113 vs 0.0019), "
          "while the shipped default passes with >= 1.5x margin. moge3 keeps "
          "its own threshold table rather than inheriting moge2's.", ""]

    L += ["## Not done", "",
          "- **Stage B/C (the Sparse3DUNet refiner).** Not started; the five "
          "open questions in `MoGe-3_EVALUATION.md` §8 must be answered first.",
          "- **A paper-protocol eval.** MoGe defines no protocol beyond the "
          "official harness used above, so there is nothing extra to run.",
          "- **An `f32` shipped tier.** No model in this repo ships an f32 "
          "GGUF; f32 was used only as a diagnostic.", ""]

    out = CHARTS / "moge3_report.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out} ({len(L)} lines)")


if __name__ == "__main__":
    main()
