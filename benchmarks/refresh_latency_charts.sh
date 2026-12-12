#!/usr/bin/env bash
# refresh_latency_charts.sh — one-shot latency re-measurement + chart refresh.
#
# 2026-12-09: the "EXCLUSIVE GPU" requirement was structurally unsatisfiable here.
# The co-tenant is a NoMachine remote desktop (`/usr/NX/bin/nxnode.bin`, 34 d
# uptime, 500 MiB, 22-28% util) — it never goes away, so this script and
# wait_and_refresh.sh could never run at all, and every latency row silently
# rotted. Contention only ADDS latency, so the fix is statistical, not
# environmental: use min-of-N (see scripts/plot_charts_model.py `_stat_ms`) with
# enough repeats for the min to converge, and refuse ONLY when the co-tenant is
# heavy enough to move the floor itself (sustained util > 90%, or SM clocks below
# half of max). `--exclusive` restores the old hard refusal.
#
# Covers all nine shipped models at their SHIPPED tiers (no f32 GGUF is shipped
# by any model — retired 2026-11-28; the f16 GGUF stages its weights as F32 at
# load since 2026-10-17 and is the accuracy tier, see MODEL_CARDS.md). moge2 and
# moge3 were missing from both CHUNK_DEFS and REDRAW until 2026-12-09 — the
# script predates the MoGe family, so a fleet refresh silently left two of nine
# models' charts stale. They are MONOCULAR (S=1, ARCH_S in plot_charts_model.py)
# and need their own S=1 frame file, not the shared S=2 /tmp/frames518.bin.
#
# Usage:
#   bash benchmarks/refresh_latency_charts.sh            # CUDA + Vulkan
#   bash benchmarks/refresh_latency_charts.sh --with-cpu # + slow CPU rows
#   bash benchmarks/refresh_latency_charts.sh --plots-only  # skip measuring
#   bash benchmarks/refresh_latency_charts.sh --exclusive   # require no co-tenant
#
# After measuring, every model's charts are redrawn with its own gate log
# (results/<model>/gate_matrix_*.txt), so latency bars, the gate heatmap, the
# quant pareto and gate_summary.json all reflect the shipped tiers.
set -e
cd "$(dirname "$0")/.."
CPP=$(pwd)
# min-of-N needs N large enough to converge: 5 repeats cannot separate a
# contended tail from the floor (moge3 f16 CUDA: p50 40.74 / min 38.17 /
# uncontended 37.99, and the tail reached 44 ms).
REPEATS=${REPEATS:-30}
WARMUP=${WARMUP:-5}
WITH_CPU=0; PLOTS_ONLY=0
for a in "$@"; do case "$a" in --with-cpu) WITH_CPU=1;; --plots-only) PLOTS_ONLY=1;; esac; done

ALLOW_SHARED=1
for a in "$@"; do case "$a" in --exclusive) ALLOW_SHARED=0;; esac; done
if [[ $PLOTS_ONLY -eq 0 ]]; then
  IFS=',' read -r used total util clk maxclk <<< "$(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,clocks.sm,clocks.max.sm --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')"
  free_mb=$(( total - used ))
  apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | tr -d ' ')
  if [[ $ALLOW_SHARED -eq 0 ]]; then
    if [[ -n "$apps" ]]; then
      echo "REFUSE: --exclusive and compute apps present:"; echo "$apps"; exit 1
    fi
    echo "exclusive-GPU mode: no co-tenant"
  else
    # Refuse only when the co-tenant could move the FLOOR, not just the tail.
    # A desktop compositor at 20-28% does not: min-of-N recovers to within 1%.
    if (( util > 90 )) || (( clk * 2 < maxclk )); then
      echo "REFUSE: co-tenant too heavy for min-of-N to recover "\
           "(util=${util}% sm=${clk}/${maxclk}MHz)"
      echo "$apps"; exit 1
    fi
    echo "shared-GPU mode: util=${util}% sm=${clk}/${maxclk}MHz free=${free_mb}MiB"
    echo "  co-tenant(s): ${apps:-none}"
    echo "  quoting min-of-${REPEATS}; p50 is inflated and must not be compared"
  fi
fi

# canonical parity frames (512 for omega/dust3r, 518 for the patch-14 family)
[[ -f /tmp/frames512.bin ]] || python3 -c "import numpy as np; np.random.default_rng(7).random((2,3,512,512),dtype=np.float32).tofile('/tmp/frames512.bin')"
[[ -f /tmp/frames518.bin ]] || python3 -c "import numpy as np; np.random.default_rng(7).random((2,3,518,518),dtype=np.float32).tofile('/tmp/frames518.bin')"
# moge2/moge3 are monocular: S=1, so the S=2 file above would measure a
# different model run than their gate reference (spy_torch_moge{2,3}.py).
[[ -f /tmp/frames518_s1.bin ]] || python3 -c "import numpy as np; np.random.default_rng(7).random((1,3,518,518),dtype=np.float32).tofile('/tmp/frames518_s1.bin')"

# stem|frames|H|W|S|results-dir|quants  (ONE measured K tier per model: q6_K for
# omega/pi3x/dust3r, q5_K for pi3/mapanything; pi4/vggt-1b stop at q8_0.
# 2026-11-28 retirement: mapanything q6_K and vggt-1b q5_K were removed
# local + HF — their last measured rows stay in the 2026-11-27 latency
# JSONs/reports as historical data, no longer re-measured. The same day
# mapanything gained a q5_K tier (3/3 gate, 130-set bench within 1.7% of
# f16 on depth / pointmaps, 0.90 GB = 68% of q8_0)
CHUNK_DEFS=(
  "pi4|/tmp/frames512.bin|512|512|2|pi4|f16 q8_0"
  "vggt-omega-1b-512|/tmp/frames512.bin|512|512|2|vggt-omega|f16 q8_0 q6_K"
  "pi3x|/tmp/frames518.bin|518|518|2|pi3x|f16 q8_0 q6_K"
  "mapanything|/tmp/frames518.bin|518|518|2|mapanything|f16 q8_0 q5_K"
  "dust3r|/tmp/frames512.bin|512|512|2|dust3r|f16 q8_0 q6_K"
  "pi3|/tmp/frames518.bin|518|518|2|pi3|f16 q8_0 q5_K"
  "vggt-1b|/tmp/frames518.bin|518|518|2|vggt-1b|f16 q8_0"
  "moge2|/tmp/frames518_s1.bin|518|518|1|moge2|f16 q8_0"
  "moge3|/tmp/frames518_s1.bin|518|518|1|moge3|f16 q8_0"
)

measure() { # build-dir tag
  local bin="build-$1/bin/vggt-cli" tag="$2"
  [[ -x "$bin" ]] || { echo "skip $tag (no $bin)"; return 0; }
  for g in "${CHUNK_DEFS[@]}"; do
    IFS='|' read -r stem frames H W S rdir quants <<< "$g"
    echo "== $tag $stem ($quants) =="
    python3 benchmarks/bench_latency.py --cli "$bin" --models-dir models/gguf \
      --model "$stem" --quants "$quants" --frames "$frames" \
      --H "$H" --W "$W" --S "$S" --repeats "$REPEATS" --warmup "$WARMUP" \
      --out "benchmarks/results/$rdir"
  done
}

if [[ $PLOTS_ONLY -eq 0 ]]; then
  measure cuda CUDA
  measure vulkan Vulkan
  if [[ $WITH_CPU -eq 1 ]]; then measure cpu CPU; else
    echo "(CPU rows skipped — pass --with-cpu for a slow exclusive-CPU pass)"
  fi
fi

# arch|gate log - every model reads results/<model>/gate_matrix_log_2026-11-28.txt
# (the full-fleet re-gate after the CPU encoder dequant-staging fix; the 10-01
# gate_matrix_log.txt files are the pre-fix random-frame history)
REDRAW=(
  "pi4|benchmarks/results/pi4/gate_matrix_log_2026-11-28.txt"
  "vggt_omega|benchmarks/results/vggt-omega/gate_matrix_log_2026-11-28.txt"
  "pi3|benchmarks/results/pi3/gate_matrix_log_2026-11-28.txt"
  "pi3x|benchmarks/results/pi3x/gate_matrix_log_2026-11-28.txt"
  "vggt|benchmarks/results/vggt-1b/gate_matrix_log_2026-11-28.txt"
  "mapanything|benchmarks/results/mapanything/gate_matrix_log_2026-11-28.txt"
  "dust3r|benchmarks/results/dust3r/gate_matrix_log_2026-11-28.txt"
  # 2026-12-12: the 0.24.0 -> 0.27.0 ggml upgrade shipped and the full fleet was
  # re-gated on the NEW binaries (69/69, results/ggml_upgrade_0270/
  # gate_shipped_fleet_0270.log). The per-arch moge logs below are cut from that
  # run, so they are the authoritative ones again; `diff` against the 12-10c
  # logs they replace is two moge2 CPU intrinsics cells in the LAST printed
  # digit (1.2025533 -> 1.2025535, 1.2058380 -> 1.2058381) and zero moge3 lines
  # — i.e. the upgrade did not move a single med_rel. The 12-10c files stay as
  # the pre-upgrade history.
  "moge2|benchmarks/results/moge2/gate_matrix_moge2_2026-12-12_0270.txt"
  "moge3|benchmarks/results/moge3/gate_matrix_moge3_2026-12-12_0270.txt"
)
echo "== redrawing all nine models with their current gate logs =="
for g in "${REDRAW[@]}"; do
  IFS='|' read -r a log <<< "$g"
  python3 scripts/plot_charts_model.py --arch "$a" --gate-log "$log"
done
python3 scripts/plot_fleet_comparison.py
echo "DONE — charts refreshed from the shipped tiers' own gate logs."
