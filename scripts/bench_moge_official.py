#!/usr/bin/env python3
"""Run the OFFICIAL MoGe evaluation (moge/scripts/eval_baseline.py) for both
the torch baseline and the C++ (ggml) runtime, on the same protocol.

Usage:
  python3 scripts/bench_moge_official.py --arch moge2 --side both --subset 20
  python3 scripts/bench_moge_official.py --arch moge2 --side both      # full 10 sets
  python3 scripts/bench_moge_official.py --arch moge3 --side both      # full 9 sets
  python3 scripts/bench_moge_official.py --arch moge2 --side both --subset 20 --oracle
      # GT intrinsics -> official infer(fov_x=...) prior on BOTH sides

PROTOCOL (identical on both sides — see
benchmarks/baselines/mapggml_cpp_moge2.py for the details)
------------------------------------------------------------------------
* metric suite / benchmark set / torch baseline version all come from `--arch`:
    moge2 -> `--mg moge2`, `configs/eval/moge2.json` (10 sets), `--version v2`
    moge3 -> `--mg moge3`, `configs/eval/moge3.json` (9 sets),  `--version v3`
             `--refine_steps 3` (the shipped Sparse3DUNet refiner tier)
  The two suites are NOT interchangeable: `moge3` swaps `points_local_moge2`
  for the high-frequency `depth_local`/`points_local` groups and reports
  boundary F1 at radius 1 only.
* moge3.json drops GSO/DDAD and adds Synth4K. Benchmarks with no local
  `data/eval/<name>` directory are SKIPPED with a warning (Synth4K is not
  shipped here); asking for one explicitly via `--benchmarks` is an error
  instead, so a typo can never silently shrink the run.
* resolution: the OFFICIAL `resolution_level` -> `num_tokens` mapping
  (`min_tokens + level/9 * (max_tokens - min_tokens)`, 1200..3600 for BOTH
  moge-2-vitl and moge-3-vitl). `--num-tokens` overrides it; use the SAME
  value for both sides or the two runs are not comparable.
* optional `--oracle`: passes eval_baseline's `--oracle` flag (GT intrinsics
  input). The official torch baseline converts GT intrinsics to `fov_x` and
  calls `infer(fov_x=...)`; the C++ baseline appends the same `fov_x=<deg>`
  token to each serve request. This is the two-sided parity check for the
  optional known-FoV prior. Default tags gain `_oracle` unless `--tag` is set.
* checkpoint: the LOCAL `models/pytorch/<arch>/model.pt` — the very file
  the converter consumed, so both sides provably read the same weights (the
  official baseline's default for v2 is `Ruicheng/moge-2-vitl-normal`, which
  this GGUF is not; for v3 `--pretrained` is mandatory upstream anyway).
* `--subset N` keeps every N-th sample of every benchmark (the official
  `EvalDataLoaderPipeline` option); use it for the smoke run.

INTERPRETER
-----------
`moge_env.resolve()` picks ONE interpreter for BOTH sides. For moge3 it must
carry `flex_gemm` (v3.py imports it at module scope even at refine_steps=0),
which on this machine means a different torch than moge2 uses — see
`scripts/moge_env.py`. Using a single interpreter for both sides is deliberate:
the harness's own `compute_metrics` then runs identical code on both arms, so a
torch-version difference can never masquerade as a model difference.

Outputs: `<out-dir>/<side>_<tag>.json` plus a merged `compare.json` with the
per-benchmark torch-vs-cpp deltas.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import moge_env  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CPP = REPO
MOGE_SRC = CPP / "third_party" / "moge-src"
EVAL_SCRIPT = MOGE_SRC / "moge" / "scripts" / "eval_baseline.py"
TORCH_BASELINE = MOGE_SRC / "baselines" / "moge.py"
# Torch baseline wrapper that installs the flex_gemm Triton shim before v3's
# refiner kernels can run (idempotent self-check; a no-op on Triton 3.7.1).
TORCH_REFINER_BASELINE = CPP / "scripts" / "moge_official_torch_refiner.py"
CPP_BASELINE = CPP / "benchmarks" / "baselines" / "mapggml_cpp_moge2.py"
DATA_ROOT = REPO / "data" / "eval"

# Per-arch protocol. `flex_gemm` is what the torch baseline's module import
# needs on top of the harness's own requirements (CUDA torch + utils3d_moge).
ARCH = {
    "moge2": {"config": "moge2", "mg": "moge2", "version": "v2",
              "refine_steps": None, "flex_gemm": False,
              "gguf": "moge2-f16.gguf"},
    "moge3": {"config": "moge3", "mg": "moge3", "version": "v3",
              "refine_steps": 3, "flex_gemm": True,
              "gguf": "moge3-f16.gguf"},
}


def build_config(subset, benchmarks, config_name):
    cfg = json.loads((MOGE_SRC / "configs" / "eval" / f"{config_name}.json").read_text())
    out, skipped = {}, []
    for name, b in cfg.items():
        if benchmarks and name not in benchmarks:
            continue
        path = (DATA_ROOT / name).resolve()
        if not path.is_dir():
            if benchmarks:
                raise SystemExit(f"benchmark {name!r} requested explicitly but "
                                 f"{path} does not exist")
            skipped.append(name)
            continue
        b = dict(b)
        b["path"] = str(path)
        if subset:
            b["subset"] = subset
        out[name] = b
    if skipped:
        print(f"WARNING: skipping {len(skipped)} benchmark(s) with no local data: "
              f"{', '.join(skipped)}", flush=True)
    if not out:
        raise SystemExit(f"no benchmark matched {benchmarks}")
    return out, skipped


def run_side(side, args, cfg_path, out_path, log_path, spec, py, shim):
    torch_baseline = TORCH_BASELINE
    if side == "torch" and spec.get("refine_steps", 0) > 0:
        torch_baseline = TORCH_REFINER_BASELINE
    cmd = [py, str(EVAL_SCRIPT),
           "--baseline", str(torch_baseline if side == "torch"
                             else CPP_BASELINE),
           "--config", str(cfg_path),
           "--output", str(out_path),
           "--mg", args.mg,
           "--ngpu", "1"]
    if args.dump_pred:
        cmd.append("--dump_pred")
    if args.oracle:
        cmd.append("--oracle")
    if side == "torch":
        cmd += ["--", "--version", spec["version"],
                "--pretrained", args.pretrained,
                "--resolution_level", str(args.resolution_level)]
        if spec["refine_steps"] is not None:
            cmd += ["--refine_steps", str(spec["refine_steps"])]
        if args.num_tokens:
            cmd += ["--num_tokens", str(args.num_tokens)]
        if args.fp16:
            cmd += ["--fp16"]
    else:
        cmd += ["--", "--cli", args.cli, "--gguf", args.gguf,
                "--resolution_level", str(args.resolution_level),
                "--work_dir", str(Path(args.out_dir) / "work")]
        if args.num_tokens:
            cmd += ["--num_tokens", str(args.num_tokens)]
        if args.f32_accuracy:
            cmd += ["--f32-accuracy"]
    env = dict(os.environ)
    parts = [str(MOGE_SRC)] + ([shim] if shim else []) + \
            [str(CPP / "scripts")] + \
            ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    env["PYTHONPATH"] = ":".join(parts)
    env.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    print(f"== {side} ==\n+ {' '.join(cmd)}", flush=True)
    if args.dry_run:
        return None
    t0 = time.time()
    with open(log_path, "w") as lf:
        rc = subprocess.call(cmd, cwd=str(MOGE_SRC), env=env,
                             stdout=lf, stderr=subprocess.STDOUT)
    print(f"   {side} rc={rc} in {time.time() - t0:.1f}s -> {out_path}",
          flush=True)
    if rc != 0:
        print(f"   see {log_path}")
    return rc


def flatten(d):
    """{bench: {group: {metric: value}}} -> {(bench, group, metric): value}."""
    out = {}
    for bench, groups in d.items():
        if not isinstance(groups, dict):
            continue
        for group, metrics in groups.items():
            if not isinstance(metrics, dict):
                continue
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    out[(bench, group, k)] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="moge2", choices=sorted(ARCH),
                    help="selects the metric suite, benchmark config and the "
                         "torch baseline version/refine_steps together — they "
                         "are one protocol, not three independent knobs")
    ap.add_argument("--side", default="both",
                    choices=["torch", "cpp", "both"])
    ap.add_argument("--subset", type=int, default=0,
                    help="keep every N-th sample (0 = full)")
    ap.add_argument("--benchmarks", default="",
                    help="comma-separated subset of the config's names")
    ap.add_argument("--mg", default=None,
                    help="metric groups; default comes from --arch")
    ap.add_argument("--resolution-level", type=int, default=9)
    ap.add_argument("--num-tokens", type=int, default=0,
                    help="override the resolution_level mapping (0 = official)")
    ap.add_argument("--pretrained", default=None,
                    help="local ckpt path or HF repo id. Defaults to the LOCAL "
                         "checkpoint the converter consumed, so both sides "
                         "provably read the same weights (the official "
                         "baseline's own default is the *-normal* repo, which "
                         "this GGUF is not).")
    ap.add_argument("--fp16", action="store_true",
                    help="torch side: use_fp16 (the official default is off "
                         "here so both sides run fp32 math)")
    ap.add_argument("--cli", default=str(CPP / "build-cuda" / "bin" / "vggt-cli"))
    ap.add_argument("--gguf", default=None,
                    help="default: models/gguf/<arch>-f16.gguf")
    ap.add_argument("--f32-accuracy", action="store_true")
    ap.add_argument("--out-dir", default=None,
                    help="default: benchmarks/results/<arch>")
    ap.add_argument("--tag", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--merge-only", action="store_true",
                    help="rebuild compare_<tag>.json from the two existing "
                         "<side>_<tag>.json files without running anything. "
                         "Use after re-running ONE side (e.g. the cpp side "
                         "after a builder fix): the torch side is unchanged, "
                         "so re-running it would only burn GPU time.")
    ap.add_argument("--oracle", action="store_true",
                    help="pass --oracle to eval_baseline (GT intrinsics -> "
                         "official infer(fov_x=...) on both sides; this is "
                         "the optional known-FoV prior parity check)")
    ap.add_argument("--dump-pred", action="store_true",
                    help="pass the harness's --dump_pred so every sample's "
                         "<dump>/<bench>/<sample>/pred/fov.json survives. "
                         "This is what makes the fov_x rows diagnosable per "
                         "image: `deviation`/`mae` are MEANS over a "
                         "benchmark's images, so the aggregate delta cannot "
                         "distinguish a zero-mean chaotic spread from a "
                         "systematic bias -- only the per-image deltas can. "
                         "Writes PNG/EXR per sample too, so keep it on a "
                         "--subset.")
    args = ap.parse_args()

    spec = ARCH[args.arch]
    # Derive AFTER parsing so an explicit flag always wins over the arch default.
    args.mg = args.mg or spec["mg"]
    args.pretrained = args.pretrained or str(
        CPP / "models" / "pytorch" / args.arch / "model.pt")
    args.gguf = args.gguf or str(CPP / "models" / "gguf" / spec["gguf"])
    args.out_dir = args.out_dir or str(CPP / "benchmarks" / "results" / args.arch)
    # Absolutize every path handed to a child process: the harness runs with
    # `cwd=third_party/moge-src`, so a relative `--gguf models/gguf/x.gguf`
    # resolves against the SUBMODULE and `vggt-cli --serve` dies with an empty
    # response — a failure that names no path and costs a full run to diagnose.
    for attr in ("pretrained", "gguf", "cli", "out_dir"):
        setattr(args, attr, str(Path(getattr(args, attr)).resolve()))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or ((f"subset{args.subset}" if args.subset else "full") +
                       ("_oracle" if args.oracle else ""))
    cfg, skipped = build_config(args.subset,
                                [b for b in args.benchmarks.split(",") if b],
                                spec["config"])
    cfg_path = out_dir / f"config_{tag}.json"
    cfg_path.write_text(json.dumps(cfg, indent=2))
    print(f"config -> {cfg_path} ({len(cfg)} benchmark(s), subset={args.subset})")
    if skipped:
        # A sidecar, not a config key: the harness reads the config as a bare
        # {benchmark: cfg} map, so the omission has to be recorded out-of-band
        # or it would silently vanish from the report's provenance.
        (out_dir / f"config_{tag}.skipped.txt").write_text(
            f"arch={args.arch} config={spec['config']}\n"
            f"skipped (no local data/eval/<name>): {', '.join(skipped)}\n")

    # Resolve the interpreter ONCE, for both sides. Skipped under --merge-only
    # and --dry-run so a pure re-merge never depends on the GPU env.
    py = shim = None
    if not args.merge_only:
        py, shim = moge_env.resolve(need_flex_gemm=spec["flex_gemm"],
                                    moge_src=str(MOGE_SRC),
                                    version=spec["version"])
        print(f"interpreter: {py}" + (f"  (+shim {shim})" if shim else ""),
              flush=True)

    results = {}
    if args.merge_only:
        for side in ("torch", "cpp"):
            p = out_dir / f"{side}_{tag}.json"
            if p.exists():
                results[side] = json.loads(p.read_text())
        print(f"merge-only: {sorted(results)} from {out_dir}")
    else:
        for side in (["torch", "cpp"] if args.side == "both" else [args.side]):
            out_path = out_dir / f"{side}_{tag}.json"
            rc = run_side(side, args, cfg_path, out_path,
                          out_dir / f"{side}_{tag}.log", spec, py, shim)
            if rc == 0 and out_path.exists():
                results[side] = json.loads(out_path.read_text())

    if len(results) == 2:
        t, c = flatten(results["torch"]), flatten(results["cpp"])
        rows = []
        for k in sorted(set(t) & set(c)):
            tv, cv = t[k], c[k]
            rows.append({"benchmark": k[0], "group": k[1], "metric": k[2],
                         "torch": tv, "cpp": cv, "delta": cv - tv,
                         "abs_delta": abs(cv - tv)})
        cmp_path = out_dir / f"compare_{tag}.json"
        cmp_path.write_text(json.dumps(rows, indent=2))
        worst = max(rows, key=lambda r: r["abs_delta"]) if rows else None
        print(f"\nwrote {cmp_path} ({len(rows)} metric rows)")
        if worst:
            print(f"worst |delta| = {worst['abs_delta']:.5f} "
                  f"({worst['benchmark']} / {worst['group']} / "
                  f"{worst['metric']}: torch {worst['torch']:.5f} vs "
                  f"cpp {worst['cpp']:.5f})")


if __name__ == "__main__":
    main()
