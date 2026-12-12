#!/usr/bin/env bash
# wait_and_refresh.sh — poll until the GPU is USABLE, then run the latency/chart
# refresh. Intended to be launched with nohup:
#   nohup bash benchmarks/wait_and_refresh.sh > wait_and_refresh.log 2>&1 &
# Exits after the refresh completes, or after MAX_WAIT_H of waiting.
#
# 2026-12-09: the old `free_gpu()` waited for `nvidia-smi --query-compute-apps`
# to be EMPTY, which can never happen on this box — the co-tenant is a NoMachine
# remote desktop (`/usr/NX/bin/nxnode.bin`, 34 d uptime, 500 MiB, 22-28% util)
# that is always present. So this script always burned its whole MAX_WAIT_H and
# exited 124 without ever refreshing anything. The predicate is now the SAME one
# refresh_latency_charts.sh enforces, so the two can never disagree: wait for the
# co-tenant to be light enough that min-of-N recovers the uncontended floor
# (sustained util <= 90%, SM clocks at least half of max). `--exclusive` restores
# the old "no compute apps at all" requirement and is forwarded to the refresh.
#
# Usage:
#   nohup bash benchmarks/wait_and_refresh.sh > wait_and_refresh.log 2>&1 &
#   nohup bash benchmarks/wait_and_refresh.sh --exclusive > wait.log 2>&1 &
#   nohup bash benchmarks/wait_and_refresh.sh --with-cpu > wait.log 2>&1 &
# Any argument is forwarded verbatim to refresh_latency_charts.sh.
set -u
cd "$(dirname "$0")/.."
MAX_WAIT_H=${MAX_WAIT_H:-24}
DEADLINE=$(( $(date +%s) + MAX_WAIT_H * 3600 ))
POLL=${POLL:-60}

EXCLUSIVE=0
for a in "$@"; do case "$a" in --exclusive) EXCLUSIVE=1;; esac; done

# Read the same four fields refresh_latency_charts.sh reads, with defaults so a
# missing nvidia-smi cannot trip `set -u` and silently skip the whole loop.
gpu_state() {
  nvidia-smi --query-gpu=utilization.gpu,clocks.sm,clocks.max.sm \
    --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | head -n1
}
co_tenants() {
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader \
    2>/dev/null | tr -d ' ' | paste -sd';' -
}

gpu_usable() {
  local st util clk maxclk apps
  st=$(gpu_state)
  if [[ -z "$st" ]]; then
    # No nvidia-smi: there is nothing to wait for, and refresh's own probe will
    # fail loudly. Treat as usable so we fail fast there instead of idling here.
    return 0
  fi
  IFS=',' read -r util clk maxclk <<< "$st"
  util=${util:-0}; clk=${clk:-0}; maxclk=${maxclk:-1}
  if [[ $EXCLUSIVE -eq 1 ]]; then
    apps=$(co_tenants)
    [[ -z "$apps" ]]
    return
  fi
  # Same thresholds as refresh_latency_charts.sh — see its header for why a
  # 22-28% compositor is acceptable and a >90% one is not.
  (( util <= 90 )) && (( clk * 2 >= maxclk ))
}

echo "[wait] started $(date '+%F %T'); polling every ${POLL}s for a usable GPU"
echo "[wait] mode: $([[ $EXCLUSIVE -eq 1 ]] && echo 'EXCLUSIVE (no compute apps)' \
      || echo 'SHARED (util<=90% and sm>=max/2; min-of-N recovers the floor)')"
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  if gpu_usable; then
    sleep 30  # confirmation gap: reject momentary windows
    if gpu_usable; then
      apps=$(co_tenants)
      echo "[wait] GPU usable at $(date '+%F %T'); co-tenant(s): ${apps:-none}"
      bash benchmarks/refresh_latency_charts.sh "$@"
      rc=$?
      echo "[wait] refresh finished rc=$rc at $(date '+%F %T')"
      exit $rc
    fi
    echo "[wait] usable window closed again; keep polling"
  fi
  sleep "$POLL"
done
echo "[wait] gave up after ${MAX_WAIT_H}h at $(date '+%F %T')"
apps=$(co_tenants)
echo "[wait] co-tenant(s) at give-up: ${apps:-none}"
exit 124
