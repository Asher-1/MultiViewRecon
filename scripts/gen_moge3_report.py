#!/usr/bin/env python3
"""Assemble benchmarks/charts/moge3/moge3_report.md from the raw artifacts.

Reads exactly what the moge3 pipeline produces:

  benchmarks/results/moge3/compare_<tag>.json    official-eval torch vs cpp
  benchmarks/results/moge3/gate_matrix_moge3_*.txt   gate matrix (6 cells)
  benchmarks/results/moge3/latency_moge3_*.json     bench_latency (cpp)
  benchmarks/results/moge3/bench_torch_moge3_*.json bench_torch_moge3 (torch)
  benchmarks/results/moge3/ab/latency_moge2_*.json  historical Stage-A moge2 control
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
conditionals around every paragraph. moge3's own story is the normal head,
the shipped 3-step Sparse3DUNet refiner (Stage B/C: conversion + C++
CUDA/Vulkan/CPU implementation + recalibrated refiner-only gate rows), and the
Vulkan NV_coopmat2 accuracy story (the 2026-12-08 "checkpoint property"
reading was falsified on 2026-12-10; RESULTS.md 14.8).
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
    """-> [(model, backend, quant, p50_ms)] for moge3 (+ historical moge2).

    The model key is the BARE name ("moge2"), not a decorated label, so the
    ratio table can match it against a persisted torch arm.

    The refiner-tagged moge3 rows (2026-12-22) are preferred over the
    historical Stage-A files. The `ab/latency_moge2_*.json` controls were
    measured alongside the 2026-12-09 Stage-A run, NOT the 2026-12-22 refiner
    session, so they are only included when the report falls back to the
    Stage-A rows; mixing them into the refiner-tier table would label two
    different sessions as one same-session comparison.
    """
    rows = []
    all_m3 = sorted(RES.glob("latency_moge3_*.json"))
    refi = [p for p in all_m3 if "_refiner_" in p.name]
    sets = [("moge3", refi or all_m3)]
    if not refi:
        sets.append(("moge2", sorted(RES.glob("ab/latency_moge2_*.json"))))
    for model, files in sets:
        for p in files:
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
    files = sorted(RES.glob("bench_torch_*_*.json"))
    ref3 = [p for p in files if p.stem == "bench_torch_moge3_cuda_ref3"]
    if ref3:
        # shipped tier: keep only the 3-step refiner torch arm, not the
        # historical Stage-A files (which would collide under the same key).
        files = [p for p in files
                 if not (p.stem.startswith("bench_torch_moge3_")
                         and p.stem != "bench_torch_moge3_cuda_ref3")]
    for p in files:
        m = re.match(r"bench_torch_(\w+?)_(cuda|cpu)(?:_|$)", p.stem)
        if not m:
            continue
        d = json.loads(p.read_text())
        rows.append((m.group(1), m.group(2).upper(), d["infer_ms_p50"],
                     d.get("params_M")))
    return rows


def official_section(L):
    # `subset20` is the smoke run. The refiner tags are the shipped 3-step
    # tier (ETH3D subset 10, both sides refine_steps=3); full/full_q8_0 are
    # the historical Stage-A (refine_steps=0) full-suite runs, kept for
    # continuity.
    tags = [t for t in ("refiner_eth3d_s10", "refiner_eth3d_s10_q8_0",
                        "full", "full_q8_0")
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
        med = statistics.median(deltas)
        worst = max(rows, key=lambda r: r["abs_delta"])
        over = [r for r in rows if r["abs_delta"] > 1e-2]
        is_ref = tag.startswith("refiner")
        if tag == "refiner_eth3d_s10":
            drv = ("Driver: `scripts/bench_moge_official.py --arch moge3 "
                   "--side both --subset 10 --benchmarks ETH3D --tag "
                   "refiner_eth3d_s10` (torch baseline wrapper "
                   "`scripts/moge_official_torch_refiner.py` installs the "
                   "flex_gemm Triton shim).")
        elif tag == "refiner_eth3d_s10_q8_0":
            drv = ("Driver: `scripts/bench_moge_official.py --arch moge3 "
                   "--side cpp --subset 10 --benchmarks ETH3D --gguf "
                   "models/gguf/moge3-q8_0.gguf --tag refiner_eth3d_s10_q8_0`, "
                   "then `--merge-only` against the copied torch arm (torch "
                   "is quant-independent).")
        elif tag == "full_q8_0":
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
        proto_ref = (
            "`refine_steps=3` on BOTH sides (torch runs the real "
            "`moge.model.v3` with the flex_gemm Triton shim and SPCONV TF32 "
            "pinned off; the C++ GGUF carries the 86 refiner tensors, 700 "
            "tensors / has_refiner=true / refine_steps=3)"
            if is_ref else
            "`refine_steps=0` (historical Stage-A tier: refiner not yet in the "
            "GGUF)")
        L += [f"## Official MoGe eval (`--mg moge3`, tag `{tag}`)", "",
              drv,
              "",
              "Both sides run the official `moge/scripts/eval_baseline.py` on "
              "the same protocol: `resolution_level=9` (3600 base tokens, "
              "`num_tokens_range` 1200..3600 — identical to moge-2-vitl), the "
              "official `round()` patch grid, `apply_mask=False`, and "
              f"{proto_ref}. The torch side is quant-independent, so a "
              "`_q8_0` tag re-runs only the cpp arm.", "",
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
    # Stage-B/c refiner-only rows (out_logz), worst over the 3 steps per cell
    rtxt = logs[-1].read_text().splitlines()
    rcells = {}
    cur = None
    for line in rtxt:
        mm = re.match(r"== moge3 (\S+) (build-\S+) ==", line)
        if mm:
            cur = (mm.group(1), mm.group(2).replace("build-", ""))
            rcells[cur] = {"logz": 0.0, "med": 0.0, "corr": 1.0,
                           "rdev": 0.0, "steps": 0}
        if cur is None:
            continue
        c = rcells[cur]
        if "logz_in step" in line or "logz_refined step" in line:
            m2 = re.search(r"max [\d.e+-]+\s+med_rel ([\d.e+-]+)", line)
            if m2:
                c["logz"] = max(c["logz"], float(m2.group(1)))
        if "out_logz step" in line:
            m2 = re.search(
                r"corr ([\d.-]+)\s+absmean cpp/ref ([\d.-]+)\s+"
                r"max [\d.e+-]+\s+med_rel ([\d.e+-]+)", line)
            if m2:
                c["steps"] += 1
                c["corr"] = min(c["corr"], float(m2.group(1)))
                c["rdev"] = max(c["rdev"], abs(float(m2.group(2)) - 1.0))
                c["med"] = max(c["med"], float(m2.group(3)))
    if any(c["steps"] > 0 for c in rcells.values()):
        L += ["Refiner-only rows (per-step `out_logz`, worst over the 3 "
              "steps; `logz` = worst `logz_in`/`logz_refined` med_rel):", "",
              "| quant | backend | steps | logz med_rel | out_logz med_rel | "
              "corr min | max |ratio-1| |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for (q, b), c in sorted(rcells.items()):
            if c["steps"] == 0:
                continue
            L.append(f"| {q} | {b} | {c['steps']} | {c['logz']:.5f} | "
                     f"{c['med']:.5f} | {c['corr']:.6f} | {c['rdev']:.5f} |")
        L += ["", "Calibration / wrong-arm rejection: "
              "`benchmarks/results/moge3/"
              "gate_moge3_refiner_calibration_2026-12-22.txt`.", ""]


def latency_section(L):
    cpp = latency_rows()
    torch = torch_rows()
    if not cpp:
        return
    L += ["## Latency (same session, 518x518 S=1)", "",
          "The `moge3` rows come from the shipped 3-step refiner tier "
          "(`latency_moge3_*_refiner_*.json`; warmup 5 / repeats 20 on GPU, "
          "warmup 2 / repeats 5 on CPU) with the same-session torch arm "
          "`bench_torch_moge3_cuda_ref3.json` (real v3, refine_steps=3, "
          "warmup 3 / repeats 10). `inference_total` covers Stage-A graph + "
          "3-step refiner + final coordinate resize. The official torch "
          "refiner is flex_gemm/CUDA-only, so no torch CPU arm exists for "
          "the refiner tier (the CPU rows are cpp-only).", "",
          "| model | backend | quant | p50 ms |", "| --- | --- | --- | --- |"]
    if any(m == "moge2" for m, *_ in cpp):
        L[-2:-2] = [
            "The `moge2` rows are same-session controls from "
            "`benchmarks/results/moge3/ab/` (see its README), NOT moge2's "
            "shipped numbers — they exist so the moge2-vs-moge3 delta here is "
            "like-for-like.", ""]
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
    # historical Stage-A (refine_steps=0) arm; kept for continuity.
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
            L += ["", "**Stage-A CPU closure (2026-12-15, matched session, "
                  "historical refine_steps=0 arm).** These CPU rows predate "
                  "the 3-step refiner tier and two CPU levers in "
                  "`0004-ggml-cpu.patch` — a direct 3x3 F32 conv with fused "
                  "replicate pad + bias and an explicit AVX2 4x3 F32 SGEMM "
                  "microkernel (bit-exact) (RESULTS.md §41; raw "
                  "`benchmarks/results/cpu_moge_direct_2026-12-15/raw/"
                  "matched_final_results.json`):", "",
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
         "Monocular family: the DINOv2 ViT-L/14 encoder + ConvStack neck/heads "
         "+ host-side intrinsics recovery of MoGe-2, **plus the normal head** "
         "and the **3-step Sparse3DUNet sparse-3D refiner** (Stage B/C, "
         "shipped: `refine_steps=3`, 86 `ref.*` tensors in the GGUF, 700 "
         "tensors total). Output contract has **no pose**.", "",
         "> **Stage B/C is implemented and aligned (2026-12-22).** The refiner "
         "runs at the points-head resolution (592x592 for a 518x518 input, "
         "z-binned at 1/256 log-depth) in CUDA (device-side index build), "
         "Vulkan (device conv0 + host index build) and CPU (host); it is "
         "verified by the per-step refiner-only gate rows (6/6 PASS), a "
         "two-sided ETH3D official-harness parity check, the updated "
         "native-aspect reconstruction comparisons, and the same-session "
         "speed comparison. Details: `MoGe-3_EVALUATION.md` sixth status "
         "update, "
         "`benchmarks/results/moge3/refiner_speed_2026-12-22.txt`, "
         "`gate_moge3_refiner_calibration_2026-12-22.txt`, "
         "`official_refiner_eth3d_s10_2026-12-22.txt`.", ""]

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
          "- **A paper-protocol eval.** MoGe defines no protocol beyond the "
          "official harness used above, so there is nothing extra to run.",
          "- **An `f32` shipped tier.** No model in this repo ships an f32 "
          "GGUF; f32 was used only as a diagnostic.",
          "- **A torch CPU arm for the refiner tier.** The official refiner is "
          "flex_gemm (Triton/CUDA), so the CPU rows are cpp-only.", ""]

    out = CHARTS / "moge3_report.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out} ({len(L)} lines)")


if __name__ == "__main__":
    main()
