#!/usr/bin/env python3
"""Two-sided microbench for the 12 CONV_TRANSPOSE_2D nodes of moge3.

WHY: the patch-0012 per-node logger puts the CPU conv_transpose family at
152.36 ms (4 x 14.415 + 4 x 14.396 + 4 x 9.280 ms), while the earlier perf
profile attributed only 10.8 ms to it -- perf sees SYMBOLS, and ggml's CPU
conv_transpose does not run a GEMM symbol, so its time was filed elsewhere.
The torch side is equally unclear: the landed torch.profiler run has NO
conv_transpose compute entry at all (only the aten::_convolution dispatcher,
30.49 ms over 86 calls), so the family's torch cost has to be MEASURED, not
inferred.

Shapes come from the dot join (cpu_perf_join_moge3_2026-12-12.txt):
  kernel {2,2,256,1024} x in {37,37,1024}  -> dst {74,74,256}    4 nodes
  kernel {2,2,64,128}   x in {148,148,128} -> dst {296,296,64}   4 nodes
  kernel {2,2,128,256}  x in {74,74,256}   -> dst {148,148,128}  4 nodes

Threads: torch's OWN default (this is what the official CPU arm runs). The
previous round's error was forcing torch.set_num_threads(32) and comparing
against ggml's 32 -- do not repeat it (RESULTS.md 19.7).
"""
import time

import torch

print(f"torch {torch.__version__}  threads {torch.get_num_threads()} "
      f"(torch default = physical cores; NOT forced)")
print(f"mkldnn enabled: {torch.backends.mkldnn.is_available()}")

SHAPES = [
    # (cin, cout, hw, ggml_us_per_node, ggml_nodes, tag)
    (1024, 256, 37, 14415.0, 4, "up_4 {37,37,1024}->{74,74,256}"),
    (128, 64, 148, 14396.0, 4, "up_2 {148,148,128}->{296,296,64}"),
    (256, 128, 74, 9280.0, 4, "up_3 {74,74,256}->{148,148,128}"),
]

print()
print(f"{'shape':<40} {'torch min ms':>12} {'torch p50':>10} "
      f"{'ggml us/node':>13} {'nodes':>5} {'torch fam ms':>12} {'ggml fam ms':>11} "
      f"{'ggml/torch':>10}")
print("-" * 120)

torch_total = 0.0
ggml_total = 0.0
with torch.inference_mode():
    for cin, cout, hw, ggml_us, nodes, tag in SHAPES:
        m = torch.nn.ConvTranspose2d(cin, cout, kernel_size=2, stride=2).eval()
        x = torch.randn(1, cin, hw, hw)
        for _ in range(2):
            m(x)
        ts = []
        for _ in range(7):
            t0 = time.perf_counter()
            m(x)
            ts.append((time.perf_counter() - t0) * 1e3)
        ts.sort()
        tmin, tp50 = ts[0], ts[len(ts) // 2]
        t_fam = tmin * nodes
        g_fam = ggml_us * nodes / 1000.0
        torch_total += t_fam
        ggml_total += g_fam
        print(f"{tag:<40} {tmin:>12.3f} {tp50:>10.3f} {ggml_us:>13.1f} "
              f"{nodes:>5} {t_fam:>12.2f} {g_fam:>11.2f} {g_fam/t_fam:>9.2f}x")

print("-" * 120)
print(f"{'TOTAL (12 nodes)':<40} {'':>12} {'':>10} {'':>13} {12:>5} "
      f"{torch_total:>12.2f} {ggml_total:>11.2f} {ggml_total/torch_total:>9.2f}x")
print()
print("ggml numbers are the patch-0012 per-node logger's min over 4 steady")
print("blocks on the REAL graph (cpu_perf_join_moge3_2026-12-12.txt), not a")
print("microbench: the two sides therefore differ in protocol and only the")
print("per-node magnitudes should be compared, not the absolute totals.")
