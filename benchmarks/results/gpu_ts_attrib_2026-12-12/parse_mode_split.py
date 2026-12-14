#!/usr/bin/env python3
"""Per-PROCESS and per-MODE view of the same raw records report.txt is built from.

Why this exists
---------------
report.txt takes, per backend, the min device total over ALL instrumented
processes and the min production wall over ALL arms. That is the §22.11
statistic (min-of-N per round, then min over rounds) and it is correct while the
backend has ONE performance mode. moge2 CUDA does not: the same binary, the same
GGUF, the same frames and the same session produced THREE distinct levels
(~30.6 / ~33.3 / ~36.4 ms production, ~30.1 / ~33.3 / ~35.7-37.1 ms device), and
the device timeline shows the split is NOT uniform — it lands on mul_mat, PAD
and FLASH_ATTN_EXT only.

Taking a global min across modes therefore mixes a fast-mode device total with a
medium-mode production wall, and the resulting "% of production gap" column is
not a quantity any single process ever exhibited. This script reports every
process on its own (its OWN production min paired with its OWN device min), then
groups the CUDA processes by mode and attributes each mode separately.

Nothing here is compared across sessions and no statistic is replaced: the
per-process numbers are the same min-of-N the main parser uses, only the
grouping is different.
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


def family(op, flags):
    if op == "IM2COL":
        return "im2col"
    if op == "MUL_MAT":
        return ("conv-GEMM (mul_mat fed by im2col)"
                if flags & (2 | 4) else "linears (mul_mat)")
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
    blocks, hdr, recs, total = [], {}, [], None
    for line in path.read_text(errors="replace").splitlines():
        m = HDR.match(line)
        if m:
            hdr = dict(kv.split("=", 1) for kv in m.group("kv").split())
            recs, total = [], None
            continue
        m = TS.match(line)
        if m:
            recs.append(m.groupdict())
            continue
        m = TOT.match(line)
        if m:
            total = float(m.group("us"))
            blocks.append({"hdr": hdr, "recs": recs, "total": total})
    return blocks


def process(tag, dump_at):
    """One process: its OWN production min (steady calls) and its OWN min device
    block, with the family table taken from that block."""
    rec = RAW / f"{tag}.txt"
    tsp = RAW / f"{tag}.ts"
    prod = None
    if rec.exists():
        calls = parse_calls(rec)
        steady = [us for idx, us in calls if 2 <= idx < dump_at - 1]
        if steady:
            prod = min(steady) / 1000.0
    dev, fam, nbound, nblk = None, None, 0, 0
    if tsp.exists():
        blocks = parse_ts(tsp)
        nblk = len(blocks)
        if blocks:
            b = min(blocks, key=lambda x: x["total"])
            dev = b["total"] / 1000.0
            fam = collections.Counter()
            cnt = collections.Counter()
            for r in b["recs"]:
                f = family(r["op"], int(r["flags"]))
                fam[f] += float(r["us"]) / 1000.0
                cnt[f] += 1
            nbound = int(b["hdr"].get("n_boundaries", 0))
            fam = (fam, cnt)
    return {"tag": tag, "prod": prod, "dev": dev, "fam": fam,
            "nbound": nbound, "nblocks": nblk}


def main():
    global RAW
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-at", type=int, default=20)
    ap.add_argument("--raw", default=str(RAW),
                    help="raw directory (default: ./raw); the idle-gated run "
                         "uses ./raw_idle")
    ap.add_argument("--out", default=str(HERE / "report_mode_split.txt"))
    ap.add_argument("--json", default=str(HERE / "report_mode_split.json"))
    args = ap.parse_args()
    RAW = Path(args.raw)

    models = ["moge3", "moge2"]
    lines = []
    jout = {}
    for model in models:
        procs = collections.defaultdict(list)
        for p in sorted(RAW.glob(f"{model}_*.txt")):
            tag = p.stem
            parts = tag.split("_")
            if len(parts) < 4:
                continue
            backend, mode, rnd = parts[1], parts[2], parts[3]
            procs[backend].append(process(tag, args.dump_at))
        lines.append(f"## {model} — per-PROCESS view (each process's own min-of-N,")
        lines.append("   production wall and device total never mixed across processes)")
        lines.append("")
        for backend in ("cuda", "vulkan"):
            rows = sorted(procs[backend], key=lambda r: (r["dev"] is None,
                                                         r["dev"] or 0))
            lines.append(f"### {backend}")
            lines.append("| process | production min ms | device min ms | "
                         "host (prod-dev) ms | linears ms | PAD ms | FA ms | "
                         "im2col ms | ADD ms | blocks |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|")
            for r in rows:
                if r["fam"] is None:
                    lines.append(f"| {r['tag']} | "
                                 f"{r['prod']:.3f} | – | – | – | – | – | – | – | 0 |")
                    continue
                fam, cnt = r["fam"]
                lines.append(
                    f"| {r['tag']} | {r['prod']:.3f} | {r['dev']:.3f} | "
                    f"{r['prod'] - r['dev']:+.3f} | "
                    f"{fam.get('linears (mul_mat)', 0):.3f} | "
                    f"{fam.get('PAD', 0):.3f} | "
                    f"{fam.get('FLASH_ATTN_EXT', 0):.3f} | "
                    f"{fam.get('im2col', 0):.3f} | {fam.get('ADD', 0):.3f} | "
                    f"{r['nblocks']} |")
            lines.append("")
            jout[f"{model}_{backend}"] = [
                {"tag": r["tag"], "prod": r["prod"], "dev": r["dev"],
                 "fam": dict(r["fam"][0]) if r["fam"] else None}
                for r in rows]

        # mode attribution: pair DENSE (stride=1) processes only — the sparse
        # (tss) arms keep a single boundary, so their family table is empty by
        # construction and they exist only to measure the in-situ per-boundary
        # cost (see report.txt).
        cud = [r for r in procs["cuda"] if r["fam"] is not None
               and "_ts_" in r["tag"]]
        vul = [r for r in procs["vulkan"] if r["fam"] is not None
               and "_ts_" in r["tag"]]
        if not cud or not vul:
            continue
        vref = min(vul, key=lambda r: r["dev"])
        # mode-consistent in-situ per-boundary cost: the sparse (stride=1e6) arm
        # whose DEVICE total is closest to this dense process, so the cost is
        # measured inside ONE mode instead of across modes. The sparse arm's
        # device total is what enters the formula, and a sparse process can hold
        # a production window in one mode and an instrumented call in another
        # (moge2_cuda_tss_r2 does), so the match must be on the device total.
        sparse_c = [r for r in procs["cuda"]
                    if r["fam"] is not None and "_tss_" in r["tag"]]
        sparse_v = [r for r in procs["vulkan"]
                    if r["fam"] is not None and "_tss_" in r["tag"]]

        def inst(dense, pool):
            s = min(pool, key=lambda x: abs(x["dev"] - dense["dev"]))
            dn = dense["nbound"] - s["nbound"]
            if dn <= 0:
                return None, s
            return (dense["dev"] - s["dev"]) / dn * 1000.0, s

        iv = inst(vref, sparse_v)[0] if sparse_v else None
        inst_by_tag = {}
        for r in cud:
            inst_by_tag[r["tag"]] = inst(r, sparse_c)[0] if sparse_c else None
        lines.append(f"### {model}: per-mode attribution against the Vulkan "
                     f"reference process {vref['tag']} "
                     f"(device {vref['dev']:.3f} ms, production "
                     f"{vref['prod']:.3f} ms; DENSE arms only — the sparse tss "
                     f"arms carry one boundary and no family table)")
        lines.append("")
        lines.append("| CUDA process | CUDA device ms | CUDA production ms | "
                     "V/C device | V/C production | linears Δ | PAD Δ | FA Δ | "
                     "im2col Δ | ADD Δ | all other Δ | device gap ms |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        vfam, _ = vref["fam"]
        for r in sorted(cud, key=lambda x: x["dev"]):
            cfam, _ = r["fam"]
            def d(name):
                return vfam.get(name, 0.0) - cfam.get(name, 0.0)
            known = ("linears (mul_mat)", "PAD", "FLASH_ATTN_EXT", "im2col", "ADD")
            other = (vref["dev"] - r["dev"]) - sum(d(k) for k in known)
            pgap = vref["prod"] - r["prod"]
            lines.append(
                f"| {r['tag']} | {r['dev']:.3f} | {r['prod']:.3f} | "
                f"{vref['dev'] / r['dev']:.4f}x | {vref['prod'] / r['prod']:.4f}x | "
                f"{d('linears (mul_mat)'):+.3f} | {d('PAD'):+.3f} | "
                f"{d('FLASH_ATTN_EXT'):+.3f} | {d('im2col'):+.3f} | "
                f"{d('ADD'):+.3f} | {other:+.3f} | {vref['dev'] - r['dev']:+.3f} |")
        lines.append("")
        # full per-family table for EVERY dense CUDA process, against the same
        # Vulkan reference, with the PAIRED production gap as the denominator
        for r in sorted(cud, key=lambda x: x["dev"]):
            cfam, ccnt = r["fam"]
            pgap = vref["prod"] - r["prod"]
            lines.append(f"### {model}: full family table, CUDA {r['tag']} "
                         f"(device {r['dev']:.3f} ms, production {r['prod']:.3f} ms) "
                         f"vs Vulkan {vref['tag']} (device {vref['dev']:.3f} ms, "
                         f"production {vref['prod']:.3f} ms)")
            lines.append("")
            lines.append(f"paired production gap {pgap:+.3f} ms "
                         f"(V/C {vref['prod'] / r['prod']:.4f}x); "
                         f"device gap {vref['dev'] - r['dev']:+.3f} ms "
                         f"(V/C {vref['dev'] / r['dev']:.4f}x)")
            lines.append("")
            lines.append("| family | boundaries | CUDA ms | CUDA % | Vulkan ms | "
                         "Vulkan % | Δ ms (V−C) | Δ corrected ms | "
                         "% of paired production gap |")
            lines.append("|---|---|---|---|---|---|---|---|---|")
            ic = inst_by_tag.get(r["tag"])
            for f in FAMILY_ORDER:
                n = ccnt.get(f, 0)
                if n == 0:
                    continue
                c = cfam.get(f, 0.0)
                v = vfam.get(f, 0.0)
                corr = ((iv - ic) * n / 1000.0) if (ic is not None
                                                    and iv is not None) else 0.0
                lines.append(
                    f"| {f} | {n} | {c:.3f} | {c / r['dev'] * 100:.2f}% | "
                    f"{v:.3f} | {v / vref['dev'] * 100:.2f}% | {v - c:+.3f} | "
                    f"{v - c - corr:+.3f} | "
                    f"{(v - c - corr) / pgap * 100:+.2f}% |")
            corr_tot = ((iv - ic) * r["nbound"] / 1000.0) if (ic is not None
                                                             and iv is not None) else 0.0
            lines.append(f"| **TOTAL (sum of the boundaries)** | "
                         f"{r['nbound']} | {r['dev']:.3f} | 100% | "
                         f"{vref['dev']:.3f} | 100% | "
                         f"{vref['dev'] - r['dev']:+.3f} | "
                         f"{vref['dev'] - r['dev'] - corr_tot:+.3f} | "
                         f"{(vref['dev'] - r['dev'] - corr_tot) / pgap * 100:+.2f}% |")
            lines.append("")
            lines.append(f"Δ corrected = Δ - (Vulkan per-boundary cost - CUDA "
                         f"per-boundary cost) x boundaries of that family "
                         f"(CUDA {ic:.3f} us, Vulkan {iv:.3f} us, mode-consistent)"
                         if (ic is not None and iv is not None) else
                         "Δ corrected unavailable (no sparse arm in this mode)")
            lines.append("")
            lines.append(f"residual, RAW (paired production gap minus device gap, "
                         f"never folded into a family): "
                         f"{pgap - (vref['dev'] - r['dev']):+.3f} ms = "
                         f"{(pgap - (vref['dev'] - r['dev'])) / pgap * 100:+.2f}% "
                         f"of the paired production gap")
            lines.append("")
            lines.append(f"residual, CORRECTED (paired production gap minus device "
                         f"WORK gap): "
                         f"{pgap - (vref['dev'] - r['dev'] - corr_tot):+.3f} ms = "
                         f"{(pgap - (vref['dev'] - r['dev'] - corr_tot)) / pgap * 100:+.2f}% "
                         f"— this is the host-side part the device timeline cannot see")
            lines.append("")
        # full family table for the FASTEST and the SLOWEST dense CUDA process,
        # so the reader can see which families carry the mode split
        lo, hi = min(cud, key=lambda x: x["dev"]), max(cud, key=lambda x: x["dev"])
        lines.append(f"### {model}: where the CUDA mode split lands "
                     f"(fastest {lo['tag']} vs slowest {hi['tag']}, "
                     f"device {lo['dev']:.3f} vs {hi['dev']:.3f} ms)")
        lines.append("")
        lines.append("| family | boundaries | fast ms | slow ms | Δ ms | Δ us/node |")
        lines.append("|---|---|---|---|---|---|")
        lf, lc = lo["fam"]
        hf, hc = hi["fam"]
        for f in FAMILY_ORDER:
            n = lc.get(f, 0)
            if n == 0:
                continue
            lines.append(f"| {f} | {n} | {lf.get(f, 0):.3f} | {hf.get(f, 0):.3f} | "
                         f"{hf.get(f, 0) - lf.get(f, 0):+.3f} | "
                         f"{(hf.get(f, 0) - lf.get(f, 0)) / n * 1000:+.3f} |")
        lines.append("")

        # mode-consistent instrumentation correction table
        if sparse_c and sparse_v:
            lines.append(f"### {model}: mode-consistent closure "
                         f"(in-situ per-boundary cost measured inside ONE mode)")
            lines.append("")
            lines.append("| CUDA dense | CUDA sparse | CUDA inst us | Vulkan inst us | "
                         "device gap ms | device WORK gap ms | paired production gap ms | "
                         "host residual ms | host residual % |")
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for r in sorted(cud, key=lambda x: x["dev"]):
                ic, sc = inst(r, sparse_c)
                iv, sv = inst(vref, sparse_v)
                if ic is None or iv is None:
                    continue
                nb = r["nbound"]
                work_c = r["dev"] - ic * nb / 1000.0
                work_v = vref["dev"] - iv * nb / 1000.0
                pgap = vref["prod"] - r["prod"]
                dgap = vref["dev"] - r["dev"]
                wgap = work_v - work_c
                lines.append(
                    f"| {r['tag']} | {sc['tag']} | {ic:.3f} | {iv:.3f} | "
                    f"{dgap:+.3f} | {wgap:+.3f} | {pgap:+.3f} | "
                    f"{pgap - wgap:+.3f} | {(pgap - wgap) / pgap * 100:+.2f}% |")
            lines.append("")
            lines.append("device WORK gap = device gap minus "
                         "(Vulkan inst - CUDA inst) x boundaries: the two backends pay "
                         "a DIFFERENT price per boundary and that difference is spread "
                         "over the families in proportion to their boundary count. "
                         "host residual = paired production gap minus device work gap; "
                         "it is the part of the production gap the device timeline "
                         "cannot see (CUDA graph launch + synchronize, Vulkan "
                         "command-buffer recording + submit + fence wait, and the CPU "
                         "side of ggml_backend_graph_compute).")
            lines.append("")

    Path(args.out).write_text("\n".join(lines) + "\n")
    Path(args.json).write_text(json.dumps(jout, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
