#!/usr/bin/env python3
"""Per-model chart generator — ONE script for all supported families,
replacing the pi3x-only draft (its omega-style latency chart, pose
heatmap, quant pareto and parity scatter are arch-parameterized here).

  python3 scripts/plot_charts_model.py --arch pi3x  \
      --gate-log /tmp/gate_pi3x_matrix2.log \
      --torch-prefix /tmp/pi3x_smoke/torch --cpp-prefix /tmp/gate_cpu_check
  python3 scripts/plot_charts_model.py --arch pi3    \
      --gate-log /tmp/gate_matrix_rerun.log \
      --torch-prefix /tmp/pi3_cal/torch    --cpp-prefix /tmp/pi3_cal/cpp
  python3 scripts/plot_charts_model.py --arch vggt   \
      --gate-log /tmp/gate_matrix_rerun.log \
      --torch-prefix /tmp/vggt1b_torch     --cpp-prefix /tmp/gate_vggt_check

Contracts: pi3/pi3x -> pose16 (S,16) + local_points (S,H,W,3) + conf +
scale; vggt -> pose (S,9) + depth (S,H,W) + depth_conf.
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CPP = Path(__file__).resolve().parent.parent
QUANT_ORDER = ["f32", "f16", "q8_0", "q6_K", "q5_K"]
# tiers each arch SHIPS (2026-11-28): latency bars are filtered to these —
# a retired tier's row may still sit in the 2026-11-27 CUDA/Vulkan latency
# JSONs and the gate log may still carry its cells (mapanything q6_K /
# vggt-1b q5_K / pi4 q6_K / every f32 GGUF were removed local + HF; pi4
# q5_K was measured 2026-11-28 and never shipped)
SHIPPED = {"vggt_omega": ["f16", "q8_0", "q6_K"], "pi3": ["f16", "q8_0", "q5_K"],
           "pi3x": ["f16", "q8_0", "q6_K"], "vggt": ["f16", "q8_0"],
           "mapanything": ["f16", "q8_0", "q5_K"], "dust3r": ["f16", "q8_0", "q6_K"],
           "pi4": ["f16", "q8_0"], "moge2": ["f16", "q8_0"],
           "moge3": ["f16", "q8_0"]}
QCOLOR = {"f32": "#8c564b", "f16": "#ff7f0e", "q8_0": "#2ca02c",
          "q6_K": "#9467bd", "q5_K": "#d62728"}
GGUF_RES = {"vggt_omega": 512, "pi3": 518, "pi3x": 518, "vggt": 518,
            "mapanything": 518, "dust3r": 512, "pi4": 512, "moge2": 518,
            "moge3": 518}
# views each arch is gated/benched at. Everything except the MoGe family is
# multi-view (S=2); MoGe-2 / MoGe-3 are MONOCULAR, so their latency JSONs carry
# S=1 and must not be filtered out by the S=2 baseline rule below.
ARCH_S = {"moge2": 1, "moge3": 1}
GGUF_STEM = {"vggt_omega": "vggt-omega", "pi3": "pi3", "pi3x": "pi3x",
             "vggt": "vggt-1b", "mapanything": "mapanything",
             "dust3r": "dust3r", "pi4": "pi4", "moge2": "moge2",
             "moge3": "moge3"}
# gguf filename stem differs from the results/charts dir name for omega
# (files are vggt-omega-1b-512-<q>.gguf, dirs are vggt-omega/)
GGUF_FILE = {"vggt_omega": "vggt-omega-1b-512"}


def load_json(p):
    return json.loads(Path(p).read_text())


def _stat_ms(entry, stat):
    """Pick the latency statistic from a bench_latency.py entry.

    `min` is the default because this box has a PERMANENT co-tenant: a NoMachine
    remote desktop (`/usr/NX/bin/nxnode.bin`, 34 d uptime, 500 MiB, 22-28% util)
    that `refresh_latency_charts.sh`'s "wait for an exclusive GPU" can never
    escape. Contention only ADDS latency, so min-of-N converges to the
    uncontended value while p50 does not — measured 2026-12-09 on moge3 f16 CUDA:
    p50 40.74 / min 38.17 / uncontended 37.99. Falls back to p50 for JSONs that
    carry no per-iteration list (the older fleet cells).
    """
    if stat == "p50":
        return entry["inference_ms"]["p50"]
    it = entry.get("iterations_ms")
    if not it:
        it = (entry.get("samples") or [{}])[0].get(
            "timing_ms", {}).get("iterations_ms")
    return min(it) if it else entry["inference_ms"]["p50"]


def _stat_ms_torch(r, stat):
    """Same statistic for the torch reference JSONs."""
    if stat == "p50":
        return r["infer_ms_p50"]
    if "infer_ms_min" in r:
        return r["infer_ms_min"]
    ts = r.get("times_ms")
    return min(ts) if ts else r["infer_ms_p50"]


def chart_latency(lat, torch_refs, out, arch, stat="min"):
    if not lat:
        return False
    fig, ax = plt.subplots(figsize=(11, 5))
    labels, vals, colors = [], [], []
    for label, ms in torch_refs.items():
        labels.append(f"PyTorch\n{label}")
        vals.append(ms)
        colors.append("#888888")
    for b in ("CUDA", "Vulkan", "CPU"):
        for q in QUANT_ORDER:
            if lat.get(b, {}).get(q) is not None:
                labels.append(f"{b}\n{q}")
                vals.append(lat[b][q])
                colors.append(QCOLOR.get(q, "#1f77b4"))
    bars = ax.bar(range(len(vals)), vals, color=colors)
    ax.bar_label(bars, fmt="%.1f", fontsize=8)
    ax.set_yscale("log")  # CPU is ~1000x slower; log keeps GPU visible
    ax.set_ylim(top=max(vals) * 3)
    # two adjacent "PyTorch\n..." labels ("fp32 CUDA" / "fp32 CUDA + tracking")
    # collide horizontally; shorter of the two is harmless
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    if len(torch_refs) > 1:
        for t in ax.get_xticklabels()[:len(torch_refs)]:
            t.set_rotation(15)
    ax.set_ylabel(f"inference latency, ms ({stat.upper()}, log)")
    ax.set_title(f"{arch} inference latency — official PyTorch vs cpp_ggml "
                 f"backends x quantizations ({GGUF_RES[arch]}x{GGUF_RES[arch]} "
                 f"S={ARCH_S.get(arch, 2)})")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return True


def parse_gate_log(path):
    log = Path(path).read_text()
    blocks = re.findall(
        r"== (\S+) (\S+) (\S+) ==\n((?:  .*\n)+?)  GATE: (\w+)", log)
    out = {}
    for arch, q, build, body, verdict in blocks:
        m = {k: (float(mx), float(mr)) for k, mx, mr in re.findall(
            r"  (\S+)\s+max ([\d.e-]+)\s+med_rel ([\d.e-]+)", body)}
        m["verdict"] = (None, verdict)
        # keep the arch: a combined-matrix log would otherwise collide
        # across families on the same (quant, backend) key
        out[(arch, q, build.replace("build-", ""))] = m
    return out


def chart_pose_heatmap(gate, pose_key, out, arch):
    quants = [q for q in QUANT_ORDER if any(q == k[0] for k in gate)]
    backends = [b for b in ("cpu", "cuda", "vulkan")
                if any(k[1] == b for k in gate)]
    M = np.full((len(quants), len(backends)), np.nan)
    for i, q in enumerate(quants):
        for j, b in enumerate(backends):
            if (q, b) in gate:
                M[i, j] = gate[(q, b)][pose_key][0]
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    im = ax.imshow(M, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(backends)), backends)
    ax.set_yticks(range(len(quants)), quants)
    for i in range(len(quants)):
        for j in range(len(backends)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.4f}", ha="center", va="center",
                        fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(f"{arch} {pose_key} max_abs — quant x backend")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return True


def chart_pareto(gate, acc_key, sizes, out, arch):
    fig = plt.figure(figsize=(7.6, 5.6))
    ax = fig.add_subplot(projection="3d")
    for q in QUANT_ORDER:
        cells = [(b, gate[(q, b)]) for b in ("cpu", "cuda", "vulkan")
                 if (q, b) in gate]
        if not cells:
            continue
        xs = [sizes.get(q, np.nan) / 1e9 for _, _ in cells]
        ys = [v[acc_key][1] for _, v in cells]
        zs = [v[acc_key][0] for _, v in cells]
        ax.scatter(xs, ys, zs, s=60, color=QCOLOR[q], label=q,
                   depthshade=True)
        for b, v in cells:
            ax.text(sizes.get(q, 0) / 1e9, v[acc_key][1], v[acc_key][0],
                    b, fontsize=6)
    ax.set_xlabel("gguf size (GB)")
    ax.set_ylabel(f"{acc_key} med_rel")
    ax.set_zlabel(f"{acc_key} max_abs")
    ax.set_title(f"{arch} quant pareto: size vs parity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return True


def check_cpp_prefix(cpp_prefix, arch):
    """Refuse a parity scatter built from another model's dump.

    `e2e_gate_matrix.sh` writes EVERY cell to the SAME `/tmp/gate_matrix/out`
    prefix, so a stale path silently yields a plausible-looking scatter of the
    wrong model. Observed 2026-12-09: regenerating moge2's chart from that
    prefix produced local_points corr 0.97108 and depth corr **-0.44055**,
    because the prefix had been overwritten by a moge3 q8_0 Vulkan cell. The
    dump sizes matched (both 1x518x518x3), so `reshape` cannot catch it — the
    CLI's own `meta.json` can.
    """
    for cand in (f"{cpp_prefix}.meta.json", f"{cpp_prefix}/meta.json"):
        p = Path(cand)
        if not p.exists():
            continue
        meta = json.loads(p.read_text())
        model = Path(meta.get("model", "")).name
        stem = model[:-len(".gguf")] if model.endswith(".gguf") else model
        expected = GGUF_FILE.get(arch, GGUF_STEM[arch])
        if not (stem == expected or stem.startswith(expected + "-")):
            raise SystemExit(
                f"{p} says this dump is {stem!r}, which is not {arch} "
                f"(expected a stem starting with {expected!r}). The parity "
                f"scatter would compare the wrong model — re-run the CLI for "
                f"{arch} f16 CUDA and pass that prefix.")
        quant = stem[len(expected):].lstrip("-")
        if quant and quant != "f16":
            raise SystemExit(
                f"{p} says this dump is {stem!r} ({quant}), but the scatter's "
                f"title asserts cpp f16. Regenerate with the f16 GGUF or fix "
                f"the title before trusting the figure.")
        backend = meta.get("backend", "")
        if backend and not backend.startswith("CUDA"):
            print(f"WARNING: {p} reports backend {backend!r} while the "
                  f"scatter title says CUDA.", flush=True)
        return
    # No meta.json (older dumps / hand-made prefixes): say so rather than
    # silently trusting the path.
    print(f"WARNING: no meta.json next to {cpp_prefix}; cannot verify that the "
          f"dump really is {arch} f16 CUDA.", flush=True)


def chart_parity(torch_prefix, cpp_prefix, spec_t, spec_c, out, arch):
    check_cpp_prefix(cpp_prefix, arch)

    def lt(p, shape=None):
        a = np.fromfile(p, dtype=np.float32)
        return a.reshape(shape) if shape else a
    def ref_path(prefix, name):
        # tolerate dir-style ("/x/spy2/") and prefix-style ("/x/torch")
        # references in one helper
        for cand in (f"{prefix}{name}.bin", f"{prefix}/{name}.bin",
                     f"{prefix}.{name}.bin"):
            if Path(cand).exists():
                return cand
        raise FileNotFoundError(f"{prefix}+{name}.bin")

    panels = []
    for (tf, ts), (cf, cs) in zip(spec_t, spec_c):
        panels.append((lt(ref_path(torch_prefix, tf), ts),
                       lt(ref_path(cpp_prefix, cf), cs), tf))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 4.8))
    if len(panels) == 1:
        axes = [axes]
    for ax, (t, c, name) in zip(axes, panels):
        tt, cc = t.reshape(-1), c.reshape(-1)   # 2-D arrays: ravel first,
        idx = np.random.default_rng(0).integers(0, tt.size,   # else scatter
                                                 min(tt.size, 60000))  # indexes rows
        ax.scatter(tt[idx], cc[idx], s=3, alpha=0.35)
        lim = [min(tt.min(), cc.min()), max(tt.max(), cc.max())]
        ax.plot(lim, lim, "r--", lw=1)
        r = np.corrcoef(tt, cc)[0, 1]
        ax.set_xlabel("PyTorch (official)")
        ax.set_ylabel("C++ ggml")
        ax.set_title(f"{name} parity  (corr {r:.5f})")
        ax.grid(alpha=0.3)
    # resolution from the first per-pixel panel (pose panels are (S, n))
    sp = next((s for _, s in spec_c if len(s) >= 3), None)
    frames = f"{sp[1]}x{sp[2]} frames" if sp else "fixed frames"
    fig.suptitle(f"{arch} (cpp f16 CUDA) vs official torch f32 — fixed "
                 f"{frames}")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return True


# per family: (parity panels, gate-metric row keys)
#   parity panels: (torch file, shape), (cpp file, shape) — the file name
#   is appended to the prefix with a separator chosen per prefix style
#   (dir-style "/x/" or prefix-style "/x.out");
#   gate keys: (pose max-abs row, accuracy med_rel row) in cmp_gate_matrix.
SPECS = {
    "pi3": (
        [("pose16", (2, 16)), ("local_points", (2, 518, 518, 3))],
        [("pose", (2, 16)), ("local_points", (2, 518, 518, 3))],
        "pose16", "local_points"),
    "pi3x": (
        [("pose16", (2, 16)), ("local_points", (2, 518, 518, 3))],
        [("pose", (2, 16)), ("local_points", (2, 518, 518, 3))],
        "pose16", "local_points"),
    "vggt": (
        [("pose", (2, 9)), ("depth", (2, 518, 518))],
        [("pose", (2, 9)), ("depth", (2, 518, 518))],
        "pose_enc", "depth"),
    # vggt-omega: same vggt family contract plus depth_conf (the third
    # supported output); torch ref = dump_torch_stages.py's dir (which now
    # also carries plain pose/depth/depth_conf bins), gates at 512x512
    "vggt_omega": (
        [("pose", (2, 9)), ("depth", (2, 512, 512)),
         ("depth_conf", (2, 512, 512))],
        [("pose", (2, 9)), ("depth", (2, 512, 512)),
         ("depth_conf", (2, 512, 512))],
        "pose_enc", "depth"),
    # mapanything torch ref stores per-view files (out_depth0/1.bin, ...);
    # main() merges them into depth_all/pts3d_all before the parity chart
    "mapanything": (
        [("depth_all", (2, 518, 518)), ("pts3d_all", (2, 518, 518, 3))],
        [("depth", (2, 518, 518)), ("points", (2, 518, 518, 3))],
        "pose_raw", "depth"),
    # dust3r: no pose at all — the heatmap/pareto keys reuse local_points;
    # the spy stores the two views as separate files (view1 self-view,
    # view2 other-view, both in view1's frame), merged by main() like
    # mapanything's; gate runs at 512x512 (patch 16)
    "dust3r": (
        [("pts3d_all", (2, 512, 512, 3)), ("conf_all", (2, 512, 512))],
        [("local_points", (2, 512, 512, 3)), ("conf", (2, 512, 512))],
        "local_points", "local_points"),
    # pi4: pi3-family contract + metric scale; spy pose_raw (S,12) raw and
    # pose16 (S,16) METRIC c2w; gates at 512x512 (patch 16, refiner)
    "pi4": (
        [("pose16", (2, 16)), ("local_points", (2, 512, 512, 3)),
         ("conf", (2, 512, 512))],
        [("pose", (2, 16)), ("local_points", (2, 512, 512, 3)),
         ("conf", (2, 512, 512))],
        "pose16", "local_points"),
    # moge2: MONOCULAR (S=1), NO pose and NO conf head — the outputs are the
    # metric point map, the camera-z depth and the binary validity mask. The
    # heatmap/pareto keys reuse local_points like dust3r does (cmp_gate_matrix
    # prints it as a max/med_rel row; mask/intrinsics/scale use the disagree /
    # scalar printers and are therefore not parseable by parse_gate_log).
    "moge2": (
        [("local_points", (1, 518, 518, 3)), ("depth", (1, 518, 518))],
        [("local_points", (1, 518, 518, 3)), ("depth", (1, 518, 518))],
        "local_points", "local_points"),
    # moge3: moge2's contract PLUS the normal head. The normal parity panel is
    # valid because spy_torch_moge3.py masks its `normal` dump exactly the way
    # the C++ CLI does (zeros outside the mask) — the raw official
    # `apply_mask=False` output is NOT masked, so comparing that against
    # `.normal.bin` would score deliberate zeros against real unit vectors.
    "moge3": (
        [("local_points", (1, 518, 518, 3)), ("depth", (1, 518, 518)),
         ("normal", (1, 518, 518, 3))],
        [("local_points", (1, 518, 518, 3)), ("depth", (1, 518, 518)),
         ("normal", (1, 518, 518, 3))],
        "local_points", "local_points"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True,
                    choices=["vggt_omega", "pi3", "pi3x", "vggt",
                             "mapanything", "dust3r", "pi4", "moge2", "moge3"],
                    help="results/charts directory stem (vggt = vggt-1b; "
                             "vggt_omega = the 512 flagship, gates at 512; "
                             "dust3r runs at 512; moge2/moge3 are monocular "
                             "S=1)")
    ap.add_argument("--results", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--stat", default="min", choices=["min", "p50"],
                    help="latency statistic; min is contention-robust (see "
                         "_stat_ms) and is the default because this box has a "
                         "permanent NoMachine co-tenant")
    ap.add_argument("--gate-log", default="",
                    help="gate-matrix log for THIS arch (parsed for the "
                         "heatmap/pareto; persisted to gate_summary.json). "
                         "Omit to refresh ONLY the latency bar (keeps the "
                         "existing heatmap/pareto/gate_summary untouched)")
    ap.add_argument("--torch-prefix", default="",
                    help="torch ref dump prefix for the parity scatter")
    ap.add_argument("--cpp-prefix", default="",
                    help="cpp f16 output prefix for the parity scatter")
    args = ap.parse_args()
    arch = args.arch
    # directory name follows the gguf stem (vggt -> vggt-1b) so results and
    # charts land in the same per-model folder the README indexes
    dname = GGUF_STEM[arch]
    res = Path(args.results or CPP / "benchmarks/results" / dname)
    out = Path(args.out or CPP / "benchmarks/charts" / dname)
    out.mkdir(parents=True, exist_ok=True)
    stem = dname
    pose_key, acc_key = SPECS[arch][2], SPECS[arch][3]

    lat = {}
    lstem = GGUF_FILE.get(arch, stem)
    lat_files = sorted(res.glob(f"latency_{lstem}_*.json"))
    if arch == "moge3":
        # shipped tier: prefer the 3-step refiner-tagged latency runs over
        # the historical Stage-A files (both would collide on the same bars)
        refi = [p for p in lat_files if "_refiner_" in p.name]
        if refi:
            lat_files = refi
    for p in lat_files:
        if "_tracking" in p.stem or "_f16act" in p.stem:
            # pi4 optional tiers (tracking heads / --f16-act encoder island)
            # are separate latency rows, not the default bar: sorted-glob order
            # would let them silently overwrite the default value
            continue
        r = load_json(p)
        if int(r.get("S", 2)) != ARCH_S.get(arch, 2) or r.get("tracking") \
                or r.get("f16_act"):
            # S-sweep throughput files (S=4/8): sorted-glob order would let
            # them silently overwrite the S=2 baseline bars (omega's f16
            # CUDA bar once showed the S=8 463ms instead of 93ms)
            continue
        for q, e in r["entries"].items():
            if q not in SHIPPED[arch]:
                continue  # retired tier row left in the 2026-11-27 JSON
            # CLI records ggml's native backend names (CUDA0/Vulkan0);
            # normalize so chart_latency's ("CUDA","Vulkan","CPU") loop
            # sees them (CUDA0 != CUDA silently dropped every GPU bar)
            b = e["samples"][0]["backend"]
            b = {"CUDA0": "CUDA", "Vulkan0": "Vulkan"}.get(b, b)
            lat.setdefault(b, {})[q] = _stat_ms(e, args.stat)
    torch_refs = {}
    torch_files = sorted(res.glob("bench_torch_*.json"))
    if arch == "moge3":
        ref3 = [p for p in torch_files
                if p.stem == "bench_torch_moge3_cuda_ref3"]
        if ref3:
            torch_files = ref3
    for p in torch_files:
        if "superseded" in p.stem:
            # An audit artifact, not a live arm. Observed 2026-12-09: the
            # moge3 CPU arm was re-measured against the OFFICIAL moge-src module
            # and the old vendored-copy number was preserved as
            # bench_torch_moge3_cpu_vendored_superseded.json. Without this guard
            # the glob turns it into a fourth bar labelled
            # "fp32 CPU_vendored_superseded" and the chart silently shows a
            # baseline that is not part of any comparison.
            continue
        r = load_json(p)
        lbl = p.stem.replace("bench_torch_", "").replace(arch, "").strip("_")
        lbl = (lbl.replace("cuda_ref3", "fp32 CUDA (3-step refiner)")
                  .replace("cuda_tracking", "fp32 CUDA + tracking")
                  .replace("cuda_tf32", "fp32+TF32 CUDA")
                  .replace("cuda", "fp32 CUDA")
                  .replace("cpu", "fp32 CPU").strip("_")) or "fp32 CUDA"
        torch_refs[lbl] = _stat_ms_torch(r, args.stat)
    if torch_refs and len(torch_refs) > 1:
        # torch bars first (grey), optional tiers (tracking / TF32) last so the
        # default baseline sits next to the f16 cpp bar
        torch_refs = dict(sorted(torch_refs.items(),
                                 key=lambda kv: kv[0] != "fp32 CUDA"))
    if not torch_refs:
        # omega's torch baseline predates bench_torch_pi3x.py: its
        # pytorch_baseline_*.json stores per-sample ms instead of a p50
        for p in sorted(res.glob("pytorch_baseline_*.json")):
            r = load_json(p)
            samples = r.get("samples_ms") or []
            if samples:
                torch_refs["fp32 CUDA"] = float(np.median(samples))

    made = []
    if lat and chart_latency(lat, torch_refs, out / "e2e_latency_bar.png",
                             arch, args.stat):
        made.append("e2e_latency_bar.png")

    if not args.gate_log:
        # latency-only refresh: keep the existing gate charts/summary
        print("refreshed:", made or "nothing (no latency jsons found)")
        return

    gate = parse_gate_log(args.gate_log)
    gate = {(q, b): v for (a, q, b), v in gate.items()
            if a == arch and q in SHIPPED[arch]
            and b in ("cpu", "cuda", "vulkan")}
    if not gate:
        known = sorted({a for (a, q, b) in parse_gate_log(args.gate_log)})
        raise SystemExit(f"no gate cells for arch '{arch}' in "
                         f"{args.gate_log} (arches present: {known})")
    if gate:
        summary = {f"{q}|{b}": {"verdict": v["verdict"][1],
                                **{k: v[k][1] for k in v
                                   if k not in ("verdict",)}}
                   for (q, b), v in gate.items()}
        (out / "gate_summary.json").write_text(json.dumps(summary, indent=1))
    if gate and chart_pose_heatmap(gate, pose_key,
                                   out / "pose_error_heatmap.png", arch):
        made.append("pose_error_heatmap.png")
    sizes = {}
    for q in QUANT_ORDER:
        p = CPP / "models/gguf" / f"{GGUF_FILE.get(arch, stem)}-{q}.gguf"
        if p.exists():
            sizes[q] = p.stat().st_size
    if gate and chart_pareto(gate, acc_key, sizes,
                             out / "quant_pareto_3d.png", arch):
        made.append("quant_pareto_3d.png")

    if args.torch_prefix and args.cpp_prefix:
        if arch == "mapanything":
            # merge the spy's per-view files into depth_all/pts3d_all so the
            # parity chart can read single (S,...) arrays like every family
            td = Path(args.torch_prefix)
            if not (td / "depth_all.bin").exists():
                for name, shape in (("depth", (518, 518)),
                                    ("pts3d", (518, 518, 3))):
                    vs = [np.fromfile(td / f"out_{name}{v}.bin",
                                      dtype=np.float32).reshape(shape)
                          for v in range(2) if (td / f"out_{name}{v}.bin").exists()]
                    if vs:
                        np.stack(vs).tofile(td / f"{name}_all.bin")
        elif arch == "dust3r":
            # same merge pattern: spy per-view files -> *_all (S-first order
            # matching the C++ local_points s0=face1 / s1=head2 layout)
            td = Path(args.torch_prefix)
            if not (td / "pts3d_all.bin").exists():
                np.stack([np.fromfile(td / "pts3d_view1.bin", dtype=np.float32),
                          np.fromfile(td / "pts3d_view2_in_view1.bin",
                                      dtype=np.float32)]) \
                    .tofile(td / "pts3d_all.bin")
            if not (td / "conf_all.bin").exists():
                np.stack([np.fromfile(td / "conf_view1.bin", dtype=np.float32),
                          np.fromfile(td / "conf_view2.bin", dtype=np.float32)]) \
                    .tofile(td / "conf_all.bin")
        spec_t, spec_c, _, _ = SPECS[arch]
        if chart_parity(args.torch_prefix, args.cpp_prefix,
                        spec_t, spec_c, out / "parity_scatter.png", arch):
            made.append("parity_scatter.png")
    print("made:", ", ".join(made) if made else
          "NOTHING (missing inputs?)", "->", out)


if __name__ == "__main__":
    main()
