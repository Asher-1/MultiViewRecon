#!/usr/bin/env python3
"""Parse GGML_VK_PERF_LOGGER arm runs into an item-by-item comparison.

Input : vk_profile_arms_raw_2026-12-11.txt (run_vk_profile_arms.sh) and, for
        the cross-session reference only, ../vk_profile_moge3_post0009_2026-12-10.txt
Output: vk_profile_arms_2026-12-11.txt

Statistic: per op, the MIN over the steady-state blocks (iterations 3-6 of each
run, 2 rounds -> 8 blocks) of the per-op total. The first two blocks of every
run are warmup and are dropped. min-of-N is the contention-robust statistic
this repo uses everywhere else (the box has a permanent NoMachine display
co-tenant); the per-op MAX over the same 8 blocks is printed next to it as the
spread, because several ops are genuinely bimodal (L2 residency) and a mean
would invent differences that are not the lever.

Key normalization: MUL_MAT / MUL_MAT_VEC labels carry the src0 dtype, and the
three ENCODER-linear shapes flip f32 <-> f16 between arms (that IS the lever).
The dtype token is therefore stripped so every arm has an identical key set.

CORRECTION (2026-12-12): the first version of this script stored
`block[key] = (cnt, per, tot)` with a plain dict assignment, so the stripped
dtype made `MUL_MAT f16 m=1369 n=1024 k=1024` (3 nodes) and
`MUL_MAT f32 m=1369 n=1024 k=1024` (4 nodes) COLLIDE and the later row
overwrote the earlier one -- 3 nodes (165.9 us in block 1) silently vanished
from every arm, and the "sum of per-op mins" was therefore too low by that
much. Rows that normalize to the same key are now SUMMED (cnt and total), which
is the only lossless merge. The superseded per-op table is kept in
vk_profile_arms_2026-12-11_SUPERSEDED.txt.
"""
import re
from collections import defaultdict

BASE = "/home/asher/develop/code/dl/MultiViewRecon/benchmarks/results/moge3"
RAW = f"{BASE}/vk0011_ab/vk_profile_arms_raw_2026-12-11.txt"
OLD = f"{BASE}/vk_profile_moge3_post0009_2026-12-10.txt"
OUT = f"{BASE}/vk0011_ab/vk_profile_arms_2026-12-12.txt"

ROW = re.compile(r"^(?P<label>.+?): (?P<cnt>\d+) x (?P<per>[\d.]+) us = (?P<tot>[\d.]+) us")
TOTAL = re.compile(r"^Total time: (?P<tot>[\d.]+) us")
ARM = re.compile(r"^########## round (?P<r>\d) arm (?P<a>\w) ##########")


def norm(label):
    label = label.strip()
    m = re.match(r"^(MUL_MAT(?:_VEC)?) f(?:16|32) (.*)$", label)
    if m:
        return f"{m.group(1)} {m.group(2)}"
    return label


def add_row(block, key, cnt, tot):
    """Sum rows that normalize to the same key (lossless); a plain assignment
    dropped the 3 f16 `m=1369 n=1024 k=1024` nodes."""
    if key in block:
        c, t = block[key]
        block[key] = (c + cnt, t + tot)
    else:
        block[key] = (cnt, tot)


def parse_arms(path):
    """-> {arm: [(block_dict, total_us), ...]} in file order"""
    runs = defaultdict(list)
    cur_arm, cur_block, cur_total = None, None, None
    for line in open(path):
        line = line.rstrip("\n")
        m = ARM.match(line)
        if m:
            if cur_arm is not None and cur_block is not None:
                runs[cur_arm].append((cur_block, cur_total))
            cur_arm, cur_block, cur_total = f"r{m.group('r')}{m.group('a')}", None, None
            continue
        if line.startswith("Vulkan Timings:"):
            if cur_arm is not None and cur_block is not None:
                runs[cur_arm].append((cur_block, cur_total))
            cur_block, cur_total = {}, None
            continue
        if cur_block is None:
            continue
        mt = TOTAL.match(line)
        if mt:
            cur_total = float(mt.group("tot"))
            continue
        mr = ROW.match(line)
        if mr:
            add_row(cur_block, norm(mr.group("label")),
                    int(mr.group("cnt")), float(mr.group("tot")))
    if cur_arm is not None and cur_block is not None:
        runs[cur_arm].append((cur_block, cur_total))
    return runs


def parse_single(path):
    block, total = {}, None
    seen = False
    for line in open(path):
        line = line.rstrip("\n")
        if line.startswith("Vulkan Timings:"):
            seen = True
            continue
        if not seen:
            continue
        mt = TOTAL.match(line)
        if mt:
            total = float(mt.group("tot"))
            continue
        mr = ROW.match(line)
        if mr:
            add_row(block, norm(mr.group("label")),
                    int(mr.group("cnt")), float(mr.group("tot")))
    return block, total


runs = parse_arms(RAW)
old, old_total = parse_single(OLD)

ARMS = {"A": "shipped: F16 weights + FP32 accumulate",
        "B": "MAPGGML_NO_F16NATIVE=1: F32 weights = post-0009 code path",
        "C": "MAPGGML_NO_VK_F16_ACC32=1: F16 weights + FP16 accumulate (gate FAIL)"}


def steady_blocks(arm):
    """iterations 3-6 of every round of this arm"""
    out = []
    for run in sorted(runs):
        if run.endswith(arm):
            out.extend(runs[run][2:])
    return out


def stat(arm, key):
    vals = [b[key][1] for (b, _t) in steady_blocks(arm) if key in b]
    if not vals:
        return float("nan"), float("nan"), 0
    return min(vals), max(vals), len(vals)


keys = []
for k in runs["r1A"][-1][0]:
    if k not in keys:
        keys.append(k)

out = []
w = out.append
w("Vulkan per-node profiles, THREE ARMS, SAME BINARY, SAME SESSION (2026-12-11)")
w("source : vk_profile_arms_raw_2026-12-11.txt (run_vk_profile_arms.sh,")
w("         2 rounds x 3 arms x (warmup 2 + repeats 4))")
w("device : RTX 4090 | fp16: 1 | matrix cores: KHR_coopmat")
w("         (GGML_VK_DISABLE_COOPMAT2=1 = the PRODUCTION option set by src/backend.cpp)")
w("stat   : per op, MIN over the 8 steady-state blocks (iterations 3-6 x 2 rounds);")
w("         MAX of the same 8 blocks is the spread column")
w("keys   : the MUL_MAT src0 dtype token is stripped and rows that then collide")
w("         are SUMMED (cnt and total), see the script docstring for the")
w("         correction of the first version, which dropped 3 nodes")
w("")
w("0. The landed post-0009 profile is NOT item-by-item comparable with today's.")
w("   Arm B is the post-0009 code path (F32 weights) and measures")
w(f"   {min(t for (_b, t) in steady_blocks('B'))/1000:.2f} ms today against the landed "
  f"{old_total/1000:.2f} ms. Per-node times of ops whose code did NOT change:")
w("")
w("   | op                                   | post-0009 | today arm B (min) | delta |")
w("   |--------------------------------------|-----------|-------------------|-------|")
for k in ["IM2COL",
          "CONV_TRANSPOSE_2D M=Cout=256, K=Cin*KW*KH=4096, N=N*OW*OH=5476",
          "MUL_MAT m=87616 n=64 k=576",
          "ADD", "NORM"]:
    if k in old:
        o = old[k][1] / old[k][0]
        b = stat("B", k)[0] / old[k][0]
        w(f"   | {k[:36]:<36} | {o:>9.3f} | {b:>17.3f} | {100*(b/o-1):>+5.1f}% |")
w("")
w("   A cross-session per-op delta therefore measures the GPU/display state, not")
w("   the lever. Everything below is SAME-SESSION and same-binary.")
w("")
w("1. Per-run block totals (us); blocks 1-2 are warmup")
w("")
w("   | run | b1 | b2 | b3 | b4 | b5 | b6 |")
w("   |-----|----|----|----|----|----|----|")
for run in sorted(runs):
    w("   | " + run + " | " + " | ".join(f"{t:.0f}" for (_b, t) in runs[run]) + " |")
w("")
w("   steady-state (b3-b6) min / mean per arm:")
for arm in ARMS:
    tots = [t for (_b, t) in steady_blocks(arm)]
    w(f"     {arm}: min {min(tots):.1f} us   mean {sum(tots)/len(tots):.1f} us")
w(f"     post0009 (landed, other session): {old_total:.1f} us")
w("")
w("2. Item by item, per-op MIN over the 8 steady blocks")
for arm, desc in ARMS.items():
    w(f"   {arm} = {desc}")
w("   post0009 = the landed 2026-12-10 profile, reference only (section 0)")
w("   'sp' = (max-min)/min over the 8 blocks: the per-op spread")
w("")
w("   | op | cnt | A us | sp A | B us | sp B | C us | sp C | B/A | C/B | post0009 us |")
w("   |----|-----|------|-----|------|-----|------|-----|-----|-----|-------------|")
sums = defaultdict(float)
ncnt = defaultdict(int)
for k in keys:
    cnt = runs["r1A"][-1][0][k][0]
    a, amax, _ = stat("A", k)
    b, bmax, _ = stat("B", k)
    c, cmax, _ = stat("C", k)
    o = old[k][1] if k in old else float("nan")
    sums["A"] += a
    sums["B"] += b
    sums["C"] += c
    ncnt["A"] += cnt
    w(f"   | {k} | {cnt} | {a:.2f} | {amax/a-1:.2f} | {b:.2f} | {bmax/b-1:.2f} | "
      f"{c:.2f} | {cmax/c-1:.2f} | {b/a:.3f} | {b/c:.3f} | {o:.2f} |")
w(f"   | **SUM of mins** | {ncnt['A']} | {sums['A']:.2f} | | {sums['B']:.2f} | | "
  f"{sums['C']:.2f} | | {sums['B']/sums['A']:.3f} | {sums['B']/sums['C']:.3f} | |")
w("")
w("3. What the arms say")
w("")
w(f"   sum-of-per-op-mins: A {sums['A']:.1f} us, B {sums['B']:.1f} us, C {sums['C']:.1f} us")
w(f"   A vs B = {sums['B']/sums['A']:.3f}x  (the shipped F16-weight + FP32-accumulate lever)")
w(f"   C vs B = {sums['B']/sums['C']:.3f}x  (the same weights with FP16 accumulate, gate FAIL)")
w("")
w("   The first version of this table summed to A 47806.23 / B 48396.99 /")
w("   C 44164.89 us because the dtype-stripped key collision dropped the 3 f16")
w("   `m=1369 n=1024 k=1024` nodes. The superseded table is kept verbatim in")
w("   vk_profile_arms_2026-12-11_SUPERSEDED.txt.")
w("")
w("   NOTE: these are PERF-LOGGER numbers (a GPU timestamp pair around every")
w("   node, with ggml_vk_sync_buffers in between). They are NOT the production")
w("   wall clock -- the logger destroys command-buffer overlap, so a per-node")
w("   win can free zero wall time (AGENTS.md pitfall #59). Every lever still")
w("   needs the end-to-end same-binary A/B.")

open(OUT, "w").write("\n".join(out) + "\n")
print("\n".join(out))
