#!/usr/bin/env python3
"""Compare two per-node logger runs family by family (patch-0013 A/B).

Reads the family JSONs written by parse_cpu_logger.py and prints, per family,
arm A (patch 0013 shipped) vs arm D (0013 OFF) with the paired per-round
deltas, so the lever's real contribution is separated from session drift.
"""
import argparse
import json
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--a", nargs="+", required=True, help="arm A family jsons")
ap.add_argument("--d", nargs="+", required=True, help="arm D family jsons")
ap.add_argument("--label", default="patch 0013")
args = ap.parse_args()

if len(args.a) != len(args.d):
    sys.exit("arm A and arm D must have the same number of rounds")


def load(paths):
    out = []
    for p in paths:
        d = json.load(open(p))
        out.append({"total": d["total_ms"], "nodes": d["nodes"],
                    "fam": {k: v["ms"] for k, v in d["families"].items()},
                    "nodes_fam": {k: v["nodes"] for k, v in d["families"].items()}})
    return out


A, D = load(args.a), load(args.d)

fams = sorted(set(A[0]["fam"]) | set(D[0]["fam"]),
              key=lambda f: -max(a["fam"].get(f, 0.0) for a in A))

print(f"# per-node logger A/B — {args.label}")
print(f"# arm A = shipped, arm D = lever OFF; {len(A)} paired rounds, "
      f"each round = fastest steady block")
print(f"# totals A: " + ", ".join(f"{a['total']:.2f}" for a in A))
print(f"# totals D: " + ", ".join(f"{d['total']:.2f}" for d in D))
print()
print(f"| {'family':22s} | {'nodes':>5s} | {'A ms':>9s} | {'D ms':>9s} | "
      f"{'D-A':>9s} | {'D/A':>7s} | per-round D-A |")
print("|" + "-" * 24 + "|" + "-" * 7 + "|" + "-" * 11 + "|" + "-" * 11 +
      "|" + "-" * 11 + "|" + "-" * 9 + "|---|")

for f in fams:
    a_vals = [a["fam"].get(f, 0.0) for a in A]
    d_vals = [d["fam"].get(f, 0.0) for d in D]
    am, dm = min(a_vals), min(d_vals)
    nodes = A[0]["nodes_fam"].get(f, 0)
    pairs = ", ".join(f"{dd - aa:+.2f}" for aa, dd in zip(a_vals, d_vals))
    ratio = f"{dm / am:.4f}x" if am > 0 else "-"
    print(f"| {f:22s} | {nodes:5d} | {am:9.2f} | {dm:9.2f} | "
          f"{dm - am:+9.2f} | {ratio:>7s} | {pairs} |")

ta = min(a["total"] for a in A)
td = min(d["total"] for d in D)
print(f"| {'TOTAL':22s} | {A[0]['nodes']:5d} | {ta:9.2f} | {td:9.2f} | "
      f"{td - ta:+9.2f} | {td / ta:.4f}x | "
      + ", ".join(f"{d['total'] - a['total']:+.2f}" for a, d in zip(A, D)) + " |")
