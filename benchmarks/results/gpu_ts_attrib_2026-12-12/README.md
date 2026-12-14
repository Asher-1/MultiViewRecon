# gpu_ts_attrib_2026-12-12 — device-side per-node GPU attribution (CUDA vs Vulkan)

Closes the RESULTS.md §22.11 item "production composition NOT ATTRIBUTED", using
ggml patch `0016-ggml-generic-gpu-node-timestamps.patch` (CUDA marker kernel +
Vulkan timestamp query, SAME record format on both backends). Results are
written up in **RESULTS.md §22.14** (the attribution), **§22.15** (the moge2
CUDA mode split) and **§22.17** (the quiet-GPU re-measurement that CLOSES it);
the pitfalls are AGENTS.md #80-#86.

## Layout

| path | what |
|---|---|
| `watch_gpu_idle_close.sh` | **the poller**: waits for a quiet GPU, then runs the whole open list (idle-gated attribution, parsers, patch-stack verify, pi4 ref determinism, fleet gate, pi4 `--f16-act` gate, contract tier) |
| `cotenant.py` | co-tenant probe / gate: summed SM% of every GPU process except the benchmark, over a 10 s `nvidia-smi pmon -s um` window, plus the foreign compute contexts |
| `hostload.py` | host-side gate: busy cores over one arm, from `/proc/stat` snapshots |
| `run_gpu_ts_attrib_idle.sh` | the §22.14 harness, IDLE-GATED (gate before every arm, verified afterwards from the pmon file with `--only-when-pid`) |
| `arms_to_clocks.py` | derives the `clocks.tsv` the main parser expects from the idle run's `arms.tsv` |
| `run_gpu_ts_attrib.sh` | the original (co-tenant-ungated) harness: 6 arms (`cuda|vulkan` x `ctrl|ts|tss`), 3 rounds, rotated order, 40 calls/arm, in-run clock gate |
| `parse_gpu_ts_attrib.py` | min-over-rounds aggregation (the §22.11 statistic) -> `report.txt` / `report.json` (`--raw` selects the directory) |
| `parse_mode_split.py` | per-PROCESS and per-MODE aggregation -> `report_mode_split.txt` / `.json` (`--raw`, `--out`, `--json`) |
| `run_moge2_mode_probe.sh` | the moge2 mode probes (full clock/power/throttle sampling; no-sampler control) |
| `node_prof_preload.c` + `libnodeprof.so` | the §22.11 `LD_PRELOAD` interposer, "pass" mode only (whole-graph production timing) |
| `raw/` | the co-tenant-ungated session: per-arm interposer records (`*.txt`), timestamp dumps (`*.ts`), clock samples (`*.clk`), CLI logs, `clocks.tsv` |
| `raw_idle/` | the quiet-GPU session: 40 arm rows in `arms.tsv`, per-arm pmon / clock / host snapshots, timestamp dumps |
| `raw_mode/` | the mode probes (`moge2_cuda_{probe,nosample,sample3}_r*.{txt,clk,log}`, `mode.tsv`, `clocktest.*`, `pmon_during_moge2.log`) |
| `repro/` | isolated reproducers: "a CUDA event recorded during stream capture cannot be timed", and the `%clock64`/`%globaltimer` SM-frequency probe |
| `control/idle_mode` | `none` (wait for a naturally quiet GPU) or `dpms` (additionally switch the monitor off while waiting/measuring; restored on exit) |
| `logs/` | build logs, ref regeneration, gate re-runs, `close_*.log` (the poller's own logs) |

## Reproduce

```bash
# 1. patch stack (0016 is the last one; 0001-0015 are byte-unchanged)
bash scripts/apply_ggml_patches.sh
bash scripts/verify_ggml_patch_stack.sh          # RESULT: PASS

# 2. rebuild the three production build dirs + the dump dir
for b in cpu cuda vulkan dump; do (cd build-$b && make -j"$(nproc)"); done

# 3. the interposer
gcc -O2 -fPIC -shared -o benchmarks/results/gpu_ts_attrib_2026-12-12/libnodeprof.so \
    benchmarks/results/gpu_ts_attrib_2026-12-12/node_prof_preload.c -ldl

# 4. measure (one session, both backends)
bash benchmarks/results/gpu_ts_attrib_2026-12-12/run_gpu_ts_attrib.sh
python3 benchmarks/results/gpu_ts_attrib_2026-12-12/parse_gpu_ts_attrib.py
python3 benchmarks/results/gpu_ts_attrib_2026-12-12/parse_mode_split.py

# 5. or: let the poller wait for a quiet GPU and close everything by itself
GRACE_S=600 IDLE_SM_MAX=5 \
  bash benchmarks/results/gpu_ts_attrib_2026-12-12/watch_gpu_idle_close.sh
#    -> raw_idle/, report_idle.txt, report_idle_mode_split.txt,
#       closure_report.md, closure_status.json, logs/close_*.log
```

Env knobs read by the patch: `MAPGGML_GPU_TS` (0 = control arm), `MAPGGML_GPU_TS_OUT`,
`MAPGGML_GPU_TS_DUMP_AT`, `MAPGGML_GPU_TS_STRIDE`.

## Read this before quoting a number

* **Use the quiet-GPU numbers (`report_idle*.txt`, §22.17), not `report.txt`.**
  The `raw/` session ran with the desktop co-tenant taking 35-42 % SM, which
  costs CUDA more than Vulkan and therefore biases every Vulkan/CUDA ratio
  ~2-3 % LOW. On a quiet GPU: moge2 **1.2476x** / moge3 **1.2308x** (min over
  rounds), 1.2310-1.2412x / 1.2245-1.2288x paired per process.
* the moge2 CUDA trimodality of §22.15 (30.62 / 33.42 / 36.49 ms, 19.2 %
  spread) **collapses to 1.45 %** (29.962-30.402 ms) once the GPU is quiet, and
  the four families that carried it (+40.66 conv-GEMM, +30.86 PAD, +38.53 FA,
  +9.40 linears us/node) fall to <= +0.64 us/node everywhere.
* a quiet GPU is not a guarantee: one arm (`moge2_vulkan_ctrl_r2`) was 20-50 %
  slow with the co-tenant at 0-2 % SM / 0-1 % MEM, and its own pmon SM% peaked
  at 31 % — i.e. it was not GPU-bound, so the disturbance was host-side and is
  **未归因**; `hostload.py` now gates on it.
* `report.txt` uses the §22.11 statistic (min over the steady calls of each
  process, then min over rounds). That is correct while a backend has ONE
  performance mode; the `raw/` session had three for moge2 CUDA, so
  `report.txt`'s moge2 section mixes them (pitfall #81).
* the §21.7 busy-filtered clock gate was applied exactly as specified and every
  arm passed, but `nvidia-smi clocks.sm` is not a trustworthy in-run signal on
  this box (pitfall #82) — use `repro/sm_clock_probe` instead.

  `repro/sm_clock_probe` is a **compiled ELF and is deliberately NOT tracked**
  (`.gitignore`, 2026-12-14): the two binaries under `repro/` were 1.92 MB, i.e.
  68.6 % of the 2.80 MB that a 114-file `git add` of the 2026-12-12/13/14 evidence
  directories carried. The `.cu` source IS tracked, so rebuild it with the line
  below — **verified 2026-12-14**: rc=0, and the rebuilt binary runs and prints
  real SM frequencies (`2729.7 MHz (dclk=1703339186 cyc, dtm=624000000 ns)`).
  The rebuilt size is 1003288 bytes against the archived 1007384, i.e. a
  different nvcc build, not a different program.

  ```sh
  /usr/local/cuda/bin/nvcc -O2 -o repro/sm_clock_probe repro/sm_clock_probe.cu
  ```

  `repro/sm_clock_probe_dbg` is referenced by nothing in the repo and its build
  flags were never recorded (its `text` section is 96 bytes SMALLER than the
  non-`_dbg` one, so it is not a `-G` build); it is untracked and gitignored
  rather than documented, because inventing a flag line for it would be a guess.
