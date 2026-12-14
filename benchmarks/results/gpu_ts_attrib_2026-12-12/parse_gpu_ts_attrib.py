#!/usr/bin/env python3
"""Aggregate the DEVICE-SIDE per-node GPU timestamp records into the CUDA-vs-Vulkan
attribution table (closes the RESULTS.md §22.11 "production composition NOT
ATTRIBUTED" item).

Method (identical for both backends, see the ggml patch
0016-ggml-generic-gpu-node-timestamps.patch and run_gpu_ts_attrib.sh):
  * a device-side timestamp is written at every node boundary INSIDE the
    production execution path — the graph is NOT split, no per-node synchronize
    is added and no extra command buffer is created;
  * CUDA: a one-thread marker kernel storing %globaltimer;
  * Vulkan: one timestamp query written into the command buffer that carries
    the node's work, with NO ggml_vk_sync_buffers barrier;
  * both backends emit the SAME record format;
  * only ONE ggml_backend_graph_compute call per process is instrumented
    (MAPGGML_GPU_TS_DUMP_AT), the other calls run untouched — the env control
    arm (same binary, A/B by environment only);
  * the production reference is the SAME LD_PRELOAD interposer §22.11 used, in
    "pass" mode, so the production numbers are directly comparable;
  * per round the parser takes the min over the steady calls (the first
    PASS_WARMUP calls are dropped: CUDA graph capture needs two identical calls
    before it replays; in the "ts" arm the instrumented call is also dropped),
    then the min over the clock-gated valid rounds.

What the table can and cannot say is printed, not implied: the residual between
the production gap and the device-side family gap is reported as an explicit
UNATTRIBUTED number and is never folded into a family.
"""
import argparse
import collections
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"

CALL = re.compile(r"^CALL (?P<idx>\d+) (?P<mode>pass|prof) (?P<n>\d+) "
                  r"(?P<us>[\d.]+) (?P<sig>\S+)$")
HDR = re.compile(r"^GPU_TS_HEADER (?P<kv>.*)$")
TS = re.compile(r"^GPU_TS (?P<k>\d+) (?P<i>-?\d+) (?P<nf>\d+) (?P<opid>-?\d+) "
                r"(?P<op>\S+) (?P<tid>-?\d+) (?P<type>\S+) (?P<ne0>\d+) "
                r"(?P<ne1>\d+) (?P<ne2>\d+) (?P<ne3>\d+) (?P<s0>\S+) "
                r"(?P<s1>\S+) (?P<flags>\d+) (?P<us>[\d.]+)$")
TOT = re.compile(r"^GPU_TS_TOTAL (?P<n>\d+) (?P<us>[\d.]+)$")

UNARY_OPS = {"GELU", "GELU_ERF", "GELU_QUICK", "RELU", "SILU", "TANH",
             "SIGMOID", "HARDSIGMOID", "HARDSWISH", "EXP", "LOG", "NEG",
             "ABS", "SQR", "SQRT", "CLAMP", "FLOOR", "CEIL", "ROUND", "TRUNC"}

FAMILY_ORDER = [
    "im2col",
    "conv-GEMM (mul_mat fed by im2col)",
    "conv ops (CONV_2D / CONV_TRANSPOSE_2D)",
    "linears (mul_mat)",
    "ADD",
    "UNARY",
    "concat",
    "cont",
    "FLASH_ATTN_EXT",
    "NORM",
    "MUL",
    "PAD",
    "UPSCALE",
    "SUB/DIV/other binary",
    "other ops",
]
CONV_ROLLUP = ["im2col", "conv-GEMM (mul_mat fed by im2col)",
               "conv ops (CONV_2D / CONV_TRANSPOSE_2D)"]


def family(rec):
    op, flags = rec["op"], rec["flags"]
    if op == "IM2COL":
        return "im2col"
    if op == "MUL_MAT":
        if flags & (2 | 4):
            return "conv-GEMM (mul_mat fed by im2col)"
        return "linears (mul_mat)"
    if op in ("CONV_2D", "CONV_TRANSPOSE_2D"):
        return "conv ops (CONV_2D / CONV_TRANSPOSE_2D)"
    if op == "ADD":
        return "ADD"
    if op in UNARY_OPS or op == "UNARY":
        return "UNARY"
    if op == "CONCAT":
        return "concat"
    if op == "CONT":
        return "cont"
    if op == "FLASH_ATTN_EXT":
        return "FLASH_ATTN_EXT"
    if op == "NORM":
        return "NORM"
    if op == "MUL":
        return "MUL"
    if op == "PAD":
        return "PAD"
    if op == "UPSCALE":
        return "UPSCALE"
    if op in ("SUB", "DIV"):
        return "SUB/DIV/other binary"
    return "other ops"


def parse_calls(path):
    out = []
    for line in path.read_text(errors="replace").splitlines():
        m = CALL.match(line)
        if m and m.group("mode") == "pass":
            out.append((int(m.group("idx")), float(m.group("us"))))
    return out


def parse_ts(path):
    """Returns a list of blocks; the patch appends one block per instrumented
    call (the harness deletes the file before each process)."""
    blocks, hdr, recs, total = [], {}, [], None
    for line in path.read_text(errors="replace").splitlines():
        m = HDR.match(line)
        if m:
            if hdr:
                blocks.append((hdr, recs, total))
            hdr, recs, total = {}, [], None
            for tok in m.group("kv").split():
                k, _, v = tok.partition("=")
                hdr[k] = v
            continue
        m = TS.match(line)
        if m:
            recs.append({
                "k": int(m.group("k")), "i": int(m.group("i")),
                "nf": int(m.group("nf")), "opid": int(m.group("opid")),
                "op": m.group("op"), "tid": int(m.group("tid")),
                "type": m.group("type"),
                "ne": [int(m.group(x)) for x in ("ne0", "ne1", "ne2", "ne3")],
                "s0": m.group("s0"), "s1": m.group("s1"),
                "flags": int(m.group("flags")), "us": float(m.group("us")),
            })
            continue
        m = TOT.match(line)
        if m:
            total = (int(m.group("n")), float(m.group("us")))
    if hdr:
        blocks.append((hdr, recs, total))
    return blocks


def load_clocks():
    rows = []
    f = RAW / "clocks.tsv"
    if f.exists():
        lines = f.read_text().splitlines()
        head = lines[0].split("\t")
        for line in lines[1:]:
            rows.append(dict(zip(head, line.split("\t"))))
    return rows


def main():
    global RAW
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["moge3", "moge2"])
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--pass-warmup", type=int, default=2)
    ap.add_argument("--calls", type=int, default=40,
                    help="compute calls per process (MAPGGML_GPU_TS_DUMP_AT)")
    ap.add_argument("--dump-at", type=int, default=20,
                    help="1-based call from which every call is instrumented")
    ap.add_argument("--out", default=str(HERE / "report.txt"))
    ap.add_argument("--json", default=str(HERE / "report.json"))
    args = ap.parse_args()
    RAW = Path(args.raw)

    clocks = load_clocks()
    out = []
    w = out.append
    result = {"pass_warmup": args.pass_warmup, "calls": args.calls, "models": {}}

    for model in args.models:
        arms = {"cuda": [], "vulkan": []}
        for backend in ("cuda", "vulkan"):
            for mode in ("ctrl", "ts", "tss"):
                for f in sorted(RAW.glob(f"{model}_{backend}_{mode}_r*.txt")):
                    m = re.match(rf"{model}_{backend}_{mode}_r(\d+)\.txt$", f.name)
                    if not m:
                        continue
                    rnd = int(m.group(1))
                    clk = [c for c in clocks
                           if c["model"] == model and c["arm"] == backend
                           and c["mode"] == mode and c["round"] == str(rnd)
                           and c["valid"] == "1"]
                    if not clk:
                        continue
                    calls = parse_calls(f)
                    steady = [(i, us) for i, us in calls if i >= args.pass_warmup]
                    inst_from = args.dump_at - 1
                    prod_calls = [(i, us) for i, us in steady
                                  if mode == "ctrl" or i < inst_from]
                    if not prod_calls:
                        continue
                    rec = {
                        "round": rnd, "mode": mode,
                        "prod_min_ms": min(us for _, us in prod_calls) / 1000.0,
                        "n_steady": len(prod_calls),
                        "clk": clk[-1],
                    }
                    if mode != "ctrl":
                        tsp = RAW / f"{model}_{backend}_{mode}_r{rnd}.ts"
                        if not tsp.exists():
                            continue
                        blocks = parse_ts(tsp)
                        blocks = [b for b in blocks if b[2] is not None and b[1]]
                        if not blocks:
                            continue
                        # min-of-N over the instrumented calls, exactly like the
                        # production reference; the family table comes from the
                        # block that achieved the minimum so the table still
                        # telescopes to the reported total
                        hdr, tsm, total = min(blocks, key=lambda b: b[2][1])
                        agg = collections.defaultdict(float)
                        cnt = collections.Counter()
                        nfused = 0
                        n_submit = 0
                        for r in tsm:
                            fam = family(r)
                            agg[fam] += r["us"] / 1000.0
                            cnt[fam] += 1
                            nfused += r["nf"]
                            if r["flags"] & 16:
                                n_submit += 1
                        rec.update({
                            "hdr": hdr, "fam_ms": dict(agg), "fam_cnt": dict(cnt),
                            "dev_total_ms": total[1] / 1000.0,
                            "n_boundaries": total[0],
                            "n_nodes": int(hdr.get("n_nodes", 0)),
                            "cal_us": float(hdr.get("cal_us", 0.0)),
                            "quantum_ns": float(hdr.get("quantum_ns", 0.0)),
                            "ts_period_ns": float(hdr.get("ts_period_ns", 0.0)),
                            "n_fused_ops": nfused,
                            "n_submit_boundaries": n_submit,
                            "n_dumps": len(blocks),
                            "dev_total_max_ms": max(b[2][1] for b in blocks) / 1000.0,
                            "dump_call_ms": next((us for i, us in calls
                                                  if i == inst_from), None),
                        })
                        if rec["dump_call_ms"] is not None:
                            rec["dump_call_ms"] /= 1000.0
                    arms[backend].append(rec)

        if not arms["cuda"] or not arms["vulkan"]:
            w(f"!! {model}: missing a valid arm "
              f"(cuda records={len(arms['cuda'])}, vulkan records={len(arms['vulkan'])})")
            continue

        def prod_min(backend, mode=None):
            sel = [r for r in arms[backend] if mode is None or r["mode"] == mode]
            return min(r["prod_min_ms"] for r in sel) if sel else float("nan")

        def best_ts(backend, mode="ts"):
            sel = [r for r in arms[backend] if r["mode"] == mode]
            return min(sel, key=lambda r: r["dev_total_ms"]) if sel else None

        prod_c, prod_v = prod_min("cuda"), prod_min("vulkan")
        prod_c_ctrl, prod_c_ts = prod_min("cuda", "ctrl"), prod_min("cuda", "ts")
        prod_v_ctrl, prod_v_ts = prod_min("vulkan", "ctrl"), prod_min("vulkan", "ts")
        bc, bv = best_ts("cuda"), best_ts("vulkan")
        sc, sv = best_ts("cuda", "tss"), best_ts("vulkan", "tss")
        if bc is None or bv is None:
            w(f"!! {model}: no valid timestamp dump")
            continue
        if sc is None or sv is None:
            w(f"!! {model}: no valid SPARSE (stride) timestamp dump — the in-situ "
              f"per-boundary cost cannot be measured, so the residual stays "
              f"UNATTRIBUTED")
            sc = sv = None

        dev_c, dev_v = bc["dev_total_ms"], bv["dev_total_ms"]
        gap_prod = prod_v - prod_c
        gap_dev = dev_v - dev_c

        w(f"## {model} — DEVICE-SIDE per-node GPU attribution, CUDA vs Vulkan "
          f"(f16, 518x518, S=1)")
        w("")
        w(f"clock-gated records: cuda {len(arms['cuda'])}, vulkan {len(arms['vulkan'])}; "
          f"steady calls per process {bc['n_steady']} of {args.calls} "
          f"(first {args.pass_warmup} dropped, plus the instrumented call in the ts arm)")
        w(f"graph nodes: cuda {bc['n_nodes']}, vulkan {bv['n_nodes']}; "
          f"boundaries: cuda {bc['n_boundaries']}, vulkan {bv['n_boundaries']}; "
          f"nodes swallowed by fusion: cuda {bc['n_fused_ops']}, vulkan {bv['n_fused_ops']}; "
          f"nodes with NO boundary (view/no-op/non-compute): "
          f"cuda {bc['n_nodes'] - bc['n_boundaries'] - bc['n_fused_ops']}, "
          f"vulkan {bv['n_nodes'] - bv['n_boundaries'] - bv['n_fused_ops']}")
        for backend, b in (("cuda", bc), ("vulkan", bv)):
            clks = ", ".join(
                f"r{r['round']}/{r['mode']}: busy median {r['clk']['clk_median_busy']} MHz "
                f"over {r['clk']['n_busy']}/{r['clk']['n_samples']} samples, "
                f"util median {r['clk']['util_median']}%"
                for r in arms[backend])
            w(f"{backend} clock gate per record: {clks}")
        w("")
        w("### production reference (whole-graph ggml_backend_graph_compute, min-of-N)")
        w(f"CUDA {prod_c:.2f} ms | Vulkan {prod_v:.2f} ms | "
          f"Vulkan/CUDA {prod_v / prod_c:.4f}x | gap {gap_prod:+.2f} ms")
        w(f"env control arm (same binary, MAPGGML_GPU_TS set vs unset): "
          f"CUDA ctrl {prod_c_ctrl:.2f} / ts {prod_c_ts:.2f} ms "
          f"({100.0 * (prod_c_ts - prod_c_ctrl) / prod_c_ctrl:+.2f}%), "
          f"Vulkan ctrl {prod_v_ctrl:.2f} / ts {prod_v_ts:.2f} ms "
          f"({100.0 * (prod_v_ts - prod_v_ctrl) / prod_v_ctrl:+.2f}%)")
        w("")
        w("### device-side totals (sum of the per-boundary intervals, min over the "
          "instrumented calls)")
        w(f"CUDA {dev_c:.2f} ms | Vulkan {dev_v:.2f} ms | "
          f"Vulkan/CUDA {dev_v / dev_c:.4f}x | device gap {gap_dev:+.2f} ms")
        w(f"instrumented calls per process: cuda {bc['n_dumps']}, vulkan "
          f"{bv['n_dumps']} (every call from {args.dump_at} on); device-total spread "
          f"inside the chosen process: cuda {bc['dev_total_ms']:.3f}-"
          f"{bc['dev_total_max_ms']:.3f} ms, vulkan {bv['dev_total_ms']:.3f}-"
          f"{bv['dev_total_max_ms']:.3f} ms")
        w(f"device total vs production wall of the SAME process: "
          f"CUDA {dev_c:.2f} vs {prod_c_ts:.2f} ms ({100.0 * (dev_c - prod_c_ts) / prod_c_ts:+.2f}%), "
          f"Vulkan {dev_v:.2f} vs {prod_v_ts:.2f} ms ({100.0 * (dev_v - prod_v_ts) / prod_v_ts:+.2f}%)")
        w("")
        w("### instrumentation cost (measured, not assumed)")
        w(f"per-boundary cost, LOWER bound (calibration pair = two back-to-back "
          f"boundaries with no work between them): CUDA {bc['cal_us']:.3f} us, "
          f"Vulkan {bv['cal_us']:.3f} us")
        inst_c = inst_v = float("nan")
        work_c = work_v = host_c = host_v = float("nan")
        if sc is not None and sv is not None:
            inst_c = ((dev_c - sc["dev_total_ms"]) /
                      (bc["n_boundaries"] - sc["n_boundaries"]) * 1000.0)
            inst_v = ((dev_v - sv["dev_total_ms"]) /
                      (bv["n_boundaries"] - sv["n_boundaries"]) * 1000.0)
            w(f"per-boundary cost, IN SITU (same session, same graph, same binary, "
              f"stride=1 vs stride=1000000 — the sparse run keeps only the first node "
              f"boundary and the closing one, so its total is still exact): "
              f"CUDA {inst_c:.3f} us ({bc['n_boundaries']} -> {sc['n_boundaries']} "
              f"boundaries, {dev_c:.3f} -> {sc['dev_total_ms']:.3f} ms), "
              f"Vulkan {inst_v:.3f} us ({bv['n_boundaries']} -> {sv['n_boundaries']} "
              f"boundaries, {dev_v:.3f} -> {sv['dev_total_ms']:.3f} ms)")
            instr_tot_c = inst_c * bc["n_boundaries"] / 1000.0
            instr_tot_v = inst_v * bv["n_boundaries"] / 1000.0
            work_c = dev_c - instr_tot_c
            work_v = dev_v - instr_tot_v
            host_c = prod_c - work_c
            host_v = prod_v - work_v
            w(f"instrumentation total: CUDA {instr_tot_c:.3f} ms, "
              f"Vulkan {instr_tot_v:.3f} ms")
            w(f"device work with the instrumentation removed: CUDA {work_c:.3f} ms, "
              f"Vulkan {work_v:.3f} ms (gap {work_v - work_c:+.3f} ms)")
            w(f"host-side overhead the device timeline cannot see "
              f"(production wall - device work): CUDA {host_c:+.3f} ms, "
              f"Vulkan {host_v:+.3f} ms (gap {host_v - host_c:+.3f} ms)")
        else:
            w("IN SITU per-boundary cost NOT measured (no valid sparse arm) — the "
              "residual below stays UNATTRIBUTED")
        w(f"device-timer resolution measured as the GCD of all intervals: "
          f"CUDA {bc['quantum_ns']:.1f} ns, Vulkan {bv['quantum_ns']:.1f} ns "
          f"(Vulkan ts_period {bv['ts_period_ns']:.3f} ns/tick)")
        w(f"boundaries x calibration cost: CUDA {bc['n_boundaries']} x {bc['cal_us']:.3f} us "
          f"= {bc['n_boundaries'] * bc['cal_us'] / 1000.0:.3f} ms; "
          f"Vulkan {bv['n_boundaries']} x {bv['cal_us']:.3f} us "
          f"= {bv['n_boundaries'] * bv['cal_us'] / 1000.0:.3f} ms")
        if bc["dump_call_ms"] is not None and bv["dump_call_ms"] is not None:
            w(f"instrumented call wall time vs production min of the SAME process: "
              f"CUDA {bc['dump_call_ms']:.2f} vs {prod_c_ts:.2f} ms, "
              f"Vulkan {bv['dump_call_ms']:.2f} vs {prod_v_ts:.2f} ms")
        w(f"boundaries that end a command buffer (Vulkan only, flag 16): "
          f"{bv['n_submit_boundaries']}; CUDA has no equivalent notion")
        w("")
        w("### family table (device time; ms and share of that backend's device total)")
        w("")
        w("| family | boundaries C/V | CUDA ms | CUDA % | Vulkan ms | Vulkan % | "
          "Δ ms (V−C) | Δ corrected ms | % of production gap |")
        w("|---|---|---|---|---|---|---|---|---|")
        fams = [f for f in FAMILY_ORDER
                if f in bc["fam_ms"] or f in bv["fam_ms"]]
        rows = []
        corr_ok = sc is not None and sv is not None
        for f in fams:
            c = bc["fam_ms"].get(f, 0.0)
            v = bv["fam_ms"].get(f, 0.0)
            d = v - c
            nc = bc["fam_cnt"].get(f, 0)
            corr = (d - (inst_v - inst_c) * nc / 1000.0) if corr_ok else float("nan")
            rows.append((f, nc, bv["fam_cnt"].get(f, 0), c, v, d, corr))
            w(f"| {f} | {nc}/{bv['fam_cnt'].get(f, 0)} | "
              f"{c:.3f} | {100.0 * c / dev_c:.2f}% | {v:.3f} | "
              f"{100.0 * v / dev_v:.2f}% | {d:+.3f} | "
              f"{corr:+.3f} | "
              f"{100.0 * corr / gap_prod if gap_prod else 0:.2f}% |")
        rc = sum(bc["fam_ms"].get(f, 0.0) for f in CONV_ROLLUP)
        rv = sum(bv["fam_ms"].get(f, 0.0) for f in CONV_ROLLUP)
        nc_conv = sum(bc["fam_cnt"].get(f, 0) for f in CONV_ROLLUP)
        corr_conv = ((rv - rc) - (inst_v - inst_c) * nc_conv / 1000.0
                     if corr_ok else float("nan"))
        w(f"| **conv family rollup** (im2col + conv-GEMM + conv ops) | "
          f"{nc_conv}/{sum(bv['fam_cnt'].get(f, 0) for f in CONV_ROLLUP)} | {rc:.3f} | "
          f"{100.0 * rc / dev_c:.2f}% | {rv:.3f} | {100.0 * rv / dev_v:.2f}% | "
          f"{rv - rc:+.3f} | {corr_conv:+.3f} | "
          f"{100.0 * corr_conv / gap_prod if gap_prod else 0:.2f}% |")
        corr_tot = (work_v - work_c) if corr_ok else float("nan")
        w(f"| **TOTAL (sum of the boundaries)** | "
          f"{sum(bc['fam_cnt'].values())}/{sum(bv['fam_cnt'].values())} | {dev_c:.3f} | "
          f"100% | {dev_v:.3f} | 100% | {gap_dev:+.3f} | {corr_tot:+.3f} | "
          f"{100.0 * corr_tot / gap_prod if gap_prod else 0:.2f}% |")
        w("")
        w("Δ corrected = Δ - (Vulkan per-boundary cost - CUDA per-boundary cost) x "
          "boundaries: the two backends pay a DIFFERENT price per boundary, and that "
          "difference is spread over the families in proportion to their boundary "
          "count, so it has to come out before the column can be read as a production "
          "quantity. The corrected TOTAL is the device-work gap.")
        w("")
        w("### residual (stated, never folded into a family)")
        w(f"production gap {gap_prod:+.2f} ms vs RAW device-side family gap "
          f"{gap_dev:+.2f} ms -> UNATTRIBUTED {gap_prod - gap_dev:+.2f} ms "
          f"({100.0 * (gap_prod - gap_dev) / gap_prod if gap_prod else 0:.1f}% "
          f"of the production gap)")
        if corr_ok:
            w(f"production gap {gap_prod:+.2f} ms vs CORRECTED device-work gap "
              f"{corr_tot:+.2f} ms -> host-side residual {gap_prod - corr_tot:+.2f} ms "
              f"({100.0 * (gap_prod - corr_tot) / gap_prod if gap_prod else 0:.1f}% "
              f"of the production gap) = CUDA host {host_c:+.3f} ms vs Vulkan host "
              f"{host_v:+.3f} ms")
            w("That host-side number is what the device timestamps cannot see: CUDA "
              "graph launch + synchronize, Vulkan command-buffer recording + submit + "
              "fence wait, and the CPU side of ggml_backend_graph_compute. It is "
              "measured as a difference of two device-side quantities, not decomposed "
              "further.")
        else:
            w("The device timestamps cover the GPU timeline only. What they cannot see "
              "is the host side: CUDA graph launch + synchronize, Vulkan command-buffer "
              "recording + submit + fence wait, and the CPU-side work of "
              "ggml_backend_graph_compute itself. That part is the residual above.")
        w("")
        w("### what is still NOT closed")
        w("* the host-side number above is a DIFFERENCE (production wall minus device")
        w("  work); it is not split between CUDA graph launch / synchronize, Vulkan")
        w("  command-buffer recording / submit / fence wait and the CPU side of")
        w("  ggml_backend_graph_compute — that needs a host-side timeline, which this")
        w("  patch deliberately does not add;")
        w("* the two backends' timestamp semantics are NOT identical: CUDA's")
        w(f"  %globaltimer resolves at {bc['quantum_ns']:.0f} ns here, Vulkan's query")
        w(f"  pool at {bv['quantum_ns']:.0f} ns, and the in-situ per-boundary cost")
        w(f"  differs ({inst_c:.3f} us vs {inst_v:.3f} us). The intervals telescope, so")
        w("  each BACKEND'S TOTAL is exact, but a single boundary's value carries that")
        w("  backend's quantum;")
        w("* CUDA instrumented calls re-capture the CUDA graph (the marker kernels")
        w("  must be inside it), so the instrumented call pays a one-off capture +")
        w("  instantiate on the host; the device timeline is unaffected, but the")
        w("  instrumented call's WALL time is not a production number;")
        w("* a CUDA event recorded during stream capture CANNOT be timed on this driver")
        w("  (cudaEventQuery / cudaEventElapsedTime both return cudaErrorInvalidValue),")
        w("  which is why the CUDA side uses a marker kernel instead — see RESULTS.md")
        w("  §22.14 for the isolated reproducer.")
        w("")

        result["models"][model] = {
            "prod_ms": {"cuda": prod_c, "vulkan": prod_v},
            "prod_ctrl_ms": {"cuda": prod_c_ctrl, "vulkan": prod_v_ctrl},
            "prod_ts_ms": {"cuda": prod_c_ts, "vulkan": prod_v_ts},
            "dev_total_ms": {"cuda": dev_c, "vulkan": dev_v},
            "fam_ms": {"cuda": bc["fam_ms"], "vulkan": bv["fam_ms"]},
            "fam_cnt": {"cuda": bc["fam_cnt"], "vulkan": bv["fam_cnt"]},
            "n_boundaries": {"cuda": bc["n_boundaries"], "vulkan": bv["n_boundaries"]},
            "n_nodes": {"cuda": bc["n_nodes"], "vulkan": bv["n_nodes"]},
            "cal_us": {"cuda": bc["cal_us"], "vulkan": bv["cal_us"]},
            "quantum_ns": {"cuda": bc["quantum_ns"], "vulkan": bv["quantum_ns"]},
            "insitu_boundary_cost_us": {"cuda": inst_c, "vulkan": inst_v},
            "device_work_ms": {"cuda": work_c, "vulkan": work_v},
            "host_overhead_ms": {"cuda": host_c, "vulkan": host_v},
            "sparse_dev_total_ms": {
                "cuda": sc["dev_total_ms"] if sc else None,
                "vulkan": sv["dev_total_ms"] if sv else None},
            "sparse_n_boundaries": {
                "cuda": sc["n_boundaries"] if sc else None,
                "vulkan": sv["n_boundaries"] if sv else None},
            "production_gap_ms": gap_prod,
            "device_gap_ms": gap_dev,
            "residual_ms": gap_prod - gap_dev,
        }

    text = "\n".join(out) + "\n"
    Path(args.out).write_text(text)
    Path(args.json).write_text(json.dumps(result, indent=2) + "\n")
    print(text, end="")


if __name__ == "__main__":
    main()
