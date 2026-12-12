# gpu_node_attrib_2026-12-12 — per-node GPU attribution (CUDA vs Vulkan)

Task: RESULTS.md §19.6 / §22.11. One clock-gated session, ONE method on BOTH
backends, moge2/moge3 f16 at 518x518 S=1.

| file | what it is |
|---|---|
| `node_prof_preload.c` | the `LD_PRELOAD` interposer: replaces `ggml_backend_graph_compute` with N single-node `ggml_cgraph` views and times each one. Zero source change, so the shipped binaries stay byte-identical. |
| `run_gpu_node_attrib.sh` | the harness: 30 pass (whole-graph) + 12 prof (per-node) calls per arm in ONE process, 3 rounds, arms alternating with the order rotated, in-run SM-clock sampling gated on BUSY samples (util >= 20%, >= 2500 MHz), min-of-N. |
| `parse_node_attrib.py` | builds the family table, the production/profiled comparison, the residual and the two (mutually contradictory) correction models. |
| `raw/*.txt` | the raw per-node records (one line per node per prof call). |
| `raw/clocks.tsv`, `raw/*.clk` | the in-run clock/util samples the §21.7 gate was applied to. |
| `raw/*.log` | each arm's CLI stdout. |
| `report.txt` / `report.json` | the parsed result. **The production gap's family composition is 未归因** — see `report.txt`. |
| `shipped_binary_reproducibility_2026-12-12.txt` | the recompile-and-`cmp` proof that the measured binaries are the current source. |
| `verify_ggml_patch_stack_2026-12-12_post_attribution.txt` | patch stack re-check after the session (RESULT: PASS). |

## rebuilding `libnodeprof.so`

`*.so` is git-ignored repo-wide, so the shared object is NOT committed. It is
built from `node_prof_preload.c` with exactly this command (the one the session
used):

```bash
gcc -O2 -fPIC -shared \
    -I third_party/ggml/include -I third_party/ggml/src \
    -o benchmarks/results/gpu_node_attrib_2026-12-12/libnodeprof.so \
    benchmarks/results/gpu_node_attrib_2026-12-12/node_prof_preload.c -ldl
```

`run_gpu_node_attrib.sh` refuses to start without it (`test -f "$LIB"`).

## what is / is not in git here

The repo's `.gitignore` ignores `*.so`, `*.log`, `*.json` and `*.bin`. For this
evidence set:

* committed normally: `*.c`, `*.sh`, `*.py`, `*.txt`, `*.tsv`, `*.clk`, `*.md`;
* force-added (`git add -f`), because they are the measurements themselves:
  `raw/*.log`, `run.log`, `report.json`;
* deliberately NOT committed: `raw/*_out.*.bin` (the model outputs, ~96 MB —
  they are regenerable and would bloat the repo) and `libnodeprof.so`
  (rebuildable with the command above).
