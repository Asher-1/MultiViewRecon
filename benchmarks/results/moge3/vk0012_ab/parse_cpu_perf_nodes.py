#!/usr/bin/env python3
"""Aggregate the patch-0012 per-node CPU logger into an item-by-item table.

Input : cpu_perf_nodes_raw_moge3_2026-12-12.txt
        (MAPGGML_CPU_PERF_LOGGER=1 vggt-cli --warmup 2 --repeats 4, stderr)
Output: cpu_perf_nodes_moge3_2026-12-12.txt

Statistic: per node, the MIN over the steady-state blocks (blocks 3..6; the
first two are warmup). min-of-N is the contention/thermal-robust statistic this
repo uses everywhere else -- a 2.5 s CPU iteration throttles the i9-14900K, so
a mean would invent differences that are not the lever. The per-block totals
are printed so the logger's own coverage can be checked against the CLI's
reported inference time (the reconcile step pitfall #66 demands).

Key: (node_n, op, type, shape). node_n is the index in the graph, so a row can
be joined with the dot census; n_fused > 0 means ggml_cpu_try_fuse_ops
consumed that many extra nodes and the time is attributed to the FIRST node.
"""
import json
import re
from collections import defaultdict

RAW = ("/home/asher/develop/code/dl/MultiViewRecon/benchmarks/results/moge3/"
       "vk0012_ab/cpu_perf_nodes_raw_moge3_2026-12-12.txt")
OUT = ("/home/asher/develop/code/dl/MultiViewRecon/benchmarks/results/moge3/"
       "vk0012_ab/cpu_perf_nodes_moge3_2026-12-12.txt")

ROW = re.compile(
    r"^CPU_PERF (?P<node>\d+) (?P<fused>\d+) (?P<op>\S+) (?P<type>\S+) "
    r"(?P<nd>\d+) (?P<ne0>\d+) (?P<ne1>\d+) (?P<ne2>\d+) (?P<ne3>\d+) "
    r"(?P<us>[\d.]+)$")
TOTAL = re.compile(r"^CPU_PERF_TOTAL (?P<n>\d+) nodes$")
TIMING = re.compile(r'^\{"backend".*\}$')

blocks = []
cur = None
timing = None
for line in open(RAW):
    line = line.rstrip("\n")
    m = ROW.match(line)
    if m:
        if cur is None:
            cur = []
        cur.append((int(m.group("node")), int(m.group("fused")),
                    m.group("op"), m.group("type"), int(m.group("nd")),
                    (int(m.group("ne0")), int(m.group("ne1")),
                     int(m.group("ne2")), int(m.group("ne3"))),
                    float(m.group("us"))))
        continue
    t = TOTAL.match(line)
    if t:
        blocks.append(cur if cur is not None else [])
        cur = None
        continue
    if TIMING.match(line):
        try:
            timing = json.loads(line)
        except json.JSONDecodeError:
            pass

steady = blocks[2:] if len(blocks) > 2 else blocks
n_nodes = len(steady[0]) if steady else 0

per_node = {}
for b in steady:
    for (node, fused, op, typ, nd, ne, us) in b:
        key = (node, op, typ, ne)
        if key not in per_node or us < per_node[key][0]:
            per_node[key] = (us, fused)

out = []
w = out.append
w("CPU per-node wall-clock on the REAL graph (ggml patch 0012 logger)")
w("source : cpu_perf_nodes_raw_moge3_2026-12-12.txt")
w("         MAPGGML_CPU_PERF_LOGGER=1, build-cpu/bin/vggt-cli, moge3 f16,")
w("         518x518 S=1, --warmup 2 --repeats 4 (6 graph computes)")
w("stat   : per node, MIN over the 4 steady blocks (blocks 3-6)")
w("note   : n_fused > 0 means ggml_cpu_try_fuse_ops merged nodes; the time is")
w("         attributed to the first node of the group")
w("")
w("0. Logger coverage (the reconcile step)")
w("")
w("   | block | nodes | sum of per-node us |")
w("   |-------|-------|--------------------|")
for i, b in enumerate(blocks):
    w(f"   | {i+1} | {len(b)} | {sum(r[6] for r in b):.1f} |")
if timing:
    tm = timing["timing_ms"]
    it = tm.get("iterations_ms") or []
    w("")
    w(f"   CLI --timing: backend {timing.get('backend')}, "
      f"inference_p50 {tm.get('inference_p50')} ms, "
      f"per-iteration min {min(it) if it else float('nan')} ms")
    w("   The logger sums the COMPUTE nodes only; the remainder of an iteration")
    w("   is preprocess/upload/write plus the per-node barrier overhead.")
w("")
w("1. Per op family (min per node, summed)")
w("")
fam = defaultdict(lambda: [0, 0.0])
for (node, op, typ, ne), (us, fused) in per_node.items():
    fam[op][0] += 1
    fam[op][1] += us
total = sum(v[1] for v in fam.values())
w("   | op | nodes | ms | share |")
w("   |----|-------|----|-------|")
for op, (n, us) in sorted(fam.items(), key=lambda kv: -kv[1][1]):
    w(f"   | {op} | {n} | {us/1000:.2f} | {100*us/total:.1f}% |")
w(f"   | **TOTAL** | {sum(v[0] for v in fam.values())} | "
  f"**{total/1000:.2f}** | 100% |")
w("")
w("2. Top 40 (op, type, shape) rows by time")
w("")
w("   | op | type | shape (ne0,ne1,ne2,ne3) | nodes | ms | us/node |")
w("   |----|------|-------------------------|-------|----|---------|")
rows = defaultdict(lambda: [0, 0.0])
for (node, op, typ, ne), (us, fused) in per_node.items():
    rows[(op, typ, ne)][0] += 1
    rows[(op, typ, ne)][1] += us
for (op, typ, ne), (n, us) in sorted(rows.items(), key=lambda kv: -kv[1][1])[:40]:
    w(f"   | {op} | {typ} | {ne} | {n} | {us/1000:.2f} | {us/n:.1f} |")
w("")
w("3. Fused groups (n_fused > 0)")
w("")
fused_rows = [(k, v) for k, v in per_node.items() if v[1] > 0]
if not fused_rows:
    w("   none")
else:
    w("   | node | op | shape | n_fused | us |")
    w("   |------|----|-------|---------|----|")
    for (node, op, typ, ne), (us, fused) in sorted(fused_rows):
        w(f"   | {node} | {op} | {ne} | {fused} | {us:.1f} |")

open(OUT, "w").write("\n".join(out) + "\n")
print("\n".join(out))
print(f"\nwrote {OUT}")
