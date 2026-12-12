#!/usr/bin/env python3
"""Aggregate a `perf record` of the CPU inference into per-op-family shares.

Input : a perf.data recorded with
        perf record -F 499 -o <data> -- build-cpu/bin/vggt-cli ... --timing
        plus the run's own timing JSON (the last line starting with '{' in the
        run log) so the shares can be expressed in ms of a real iteration.

Why not just read `perf report`: this box is a HYBRID i9-14900K, so perf emits
TWO event groups (cpu_atom/cycles = E-cores, cpu_core/cycles = P-cores) and
`perf report` prints two separate tables whose percentages are each relative to
their own event. The samples are summed here so the split is over the whole
process.

Statistic: share of CPU SAMPLES, and "ms of one iteration" = share_of_compute
samples x the run's own mean iteration wall time. That is a CPU-TIME share, not
a wall-clock one: an op that parallelises worse than the graph average is
over-represented in wall time. The number is used to RANK candidate levers, and
every candidate still has to pass its own microbench + end-to-end A/B.
"""
import argparse
import json
import re
import subprocess
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--log", required=True, help="the run log holding the --timing JSON")
ap.add_argument("--out", required=True)
args = ap.parse_args()

txt = open(args.log).read()
js = [l for l in txt.splitlines() if l.startswith("{")]
tm = json.loads(js[-1])["timing_ms"]
iters = tm["iterations_ms"]
mean_iter = sum(iters) / len(iters)
min_iter = min(iters)
n_inf = len(iters) + int(tm["warmup"])
proc_wall = tm["end_to_end"]

rep = subprocess.run(
    ["perf", "report", "-i", args.data, "--stdio", "--no-children", "-n",
     "--percent-limit", "0"],
    capture_output=True, text=True).stdout

# lines: "    58.97%         58917  vggt-cli  libggml-cpu.so.0.24.0   [.] symbol"
LINE = re.compile(r"^\s*(?P<pct>[\d.]+)%\s+(?P<n>\d+)\s+(?P<cmd>\S+)\s+"
                  r"(?P<obj>\S+)\s+\[.\]\s+(?P<sym>.+)$")
samples = defaultdict(int)
obj_of = {}
for line in rep.splitlines():
    m = LINE.match(line)
    if not m:
        continue
    sym = m.group("sym").strip()
    n = int(m.group("n"))
    samples[sym] += n
    obj_of[sym] = m.group("obj")

total = sum(samples.values())

FAM = [
    (r"tinyBLAS", "MUL_MAT (tinyBLAS SGEMM)"),
    (r"ggml_compute_forward_mul_mat|ggml_vec_dot_f32|ggml_vec_mad|ggml_vec_axpy",
     "MUL_MAT (vec_dot / mul_mat glue)"),
    (r"ggml_compute_forward_im2col", "IM2COL"),
    (r"ggml_compute_forward_flash_attn_ext|ggml_vec_soft_max_f32", "FLASH_ATTN_EXT"),
    (r"ggml_compute_forward_concat", "CONCAT"),
    (r"ggml_compute_forward_dup|ggml_compute_forward_cont", "CONT / DUP"),
    (r"ggml_compute_forward_add", "ADD"),
    (r"ggml_compute_forward_mul\b|ggml_compute_forward_div|ggml_compute_forward_sub",
     "MUL / DIV / SUB"),
    (r"ggml_compute_forward_norm|ggml_compute_forward_rms_norm", "NORM"),
    (r"ggml_compute_forward_conv_transpose_2d", "CONV_TRANSPOSE_2D"),
    (r"ggml_compute_forward_upscale", "UPSCALE"),
    (r"ggml_compute_forward_unary|ggml_compute_forward_gelu|__erff|__expf",
     "GELU / RELU / unary"),
    (r"ggml_compute_forward_repeat", "REPEAT"),
    (r"__memmove|__memcpy|memset", "memcpy / memmove (loader + cont/concat)"),
    (r"gomp|__kmp|omp_", "OpenMP runtime (barriers / spin)"),
    (r"pthread|sched_yield|nanosleep", "thread pool"),
    (r"gguf|ggml_backend_tensor_set|ggml_backend_buffer|ggml_init|ggml_new_tensor",
     "LOAD / BUILD phase (gguf + staging)"),
    (r"mapggml|Model|Impl|build_|stage_", "LOAD / BUILD phase (mapggml)"),
]


def family(sym):
    for pat, f in FAM:
        if re.search(pat, sym):
            return f
    return "other: " + sym[:60]


fam_samples = defaultdict(int)
fam_syms = defaultdict(list)
for sym, n in samples.items():
    f = family(sym)
    fam_samples[f] += n
    fam_syms[f].append((n, sym))

# the compute phase = every family that only runs during inference
LOAD = ("LOAD / BUILD", "memcpy / memmove (loader + cont/concat)")
compute = sum(n for f, n in fam_samples.items()
              if not f.startswith("LOAD / BUILD"))

out = []
w = out.append
w("CPU per-op profile (perf record), moge3 f16 518x518 S=1, CPU backend")
w(f"data   : {args.data}")
w(f"command: perf record -F 499 -- build-cpu/bin/vggt-cli --model moge3-f16.gguf")
w(f"         --bin /tmp/frames518_s1.bin --H 518 --W 518 --S 1 --warmup 2 --repeats 6")
w(f"samples: {total} (cpu_atom + cpu_core summed; the i9-14900K is hybrid and")
w(f"         perf emits two event groups, each with its own percentages)")
w(f"run    : {n_inf} inferences, iterations_ms "
  + ", ".join("%.1f" % v for v in iters) + f"  (min {min_iter:.1f}, mean {mean_iter:.1f})")
w(f"         load_model {tm['load_model']:.1f} ms, build_graphs {tm['build_graphs']:.1f} ms,"
  f" process end_to_end {proc_wall:.1f} ms")
w("")
w("NOTE on the ms column: share_of_compute_samples x mean iteration ms. It is a")
w("CPU-TIME share, not a wall-clock one (an op that parallelises worse than the")
w("graph average is under-represented in wall time). The memcpy/memmove family")
w("contains BOTH the loader and the compute-phase copies, so it is listed but")
w("NOT part of the compute-phase denominator.")
w("")
w(f"{'family':<44s} {'samples':>10s} {'share':>8s} {'ms/iter':>9s}")
w("-" * 76)
for f, n in sorted(fam_samples.items(), key=lambda kv: -kv[1]):
    is_load = f.startswith("LOAD / BUILD")
    share = n / compute if not is_load else n / total
    ms = share * mean_iter if not is_load else n / total * proc_wall
    w(f"{f:<44s} {n:>10d} {share*100:>7.2f}% {ms:>9.1f}")
w("-" * 76)
w(f"{'compute-phase denominator':<44s} {compute:>10d} {100.0:>7.2f}% {mean_iter:>9.1f}")
w("")
w("TOP SYMBOLS (samples, whole process)")
w("")
w(f"{'samples':>10s} {'share':>8s}  symbol")
for sym, n in sorted(samples.items(), key=lambda kv: -kv[1])[:28]:
    w(f"{n:>10d} {n/total*100:>7.2f}%  {sym}")

open(args.out, "w").write("\n".join(out) + "\n")
print("\n".join(out))
