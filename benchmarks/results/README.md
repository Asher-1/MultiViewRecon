# benchmarks/results — per-model index

Matrix-level (cross-model) files live at the root of this directory; each
model's evaluation artifacts live in the same-named subdirectory.

Every `bench_official_eth3d*.md` table below was **re-measured on 2026-11-27**
with the current binary (legacy parity protocol: 130 sets x 2 views, seed 777).
They replace the 09-24/10-06 tables, which predate the graph-level numerics
changes of 2026-10-17 (F16-stored weights staged as F32, every conv routed
through the F32-im2col variant) and are therefore stale. Since 2026-12-17
those 130-set 2-view tables are the **C++<->torch parity protocol**; the
**cross-model accuracy ranking** is the TDX-style ETH3D multi-view protocol
(views 2/4/8/16, 50 sets; `fleet/multiview/*.json`, script
`scripts/bench_multiview_fleet.py`; see `fleet/README.md` and
`charts/fleet/fleet_summary.md`). Since 2026-12-21 the fleet default arm
feeds mapanything / pi3x ALL available official ETH3D GT priors natively in
C++ (rays + depth_along_ray + poses + metric scale / intrinsics + z-depth +
poses; oracle priors, explicitly labelled): C++
`fleet/multiview/{mapanything,pi3x}_{f16,K}_all_priors.json` vs the images-only
ablation files; official PyTorch controls
`fleet/multiview_torch_{mapanything,pi3x}.json` and `*_all.json` (legacy
`*_intrinsics.json` retained as superseded evidence); prior-mode latency
`fleet/latency_*_all_priors_*` / `latency_*_images_only_1221_*`. The
multimodal GGUFs were re-gated on the images-only path **9/9 PASS each**
(`mapanything/gate_matrix_2026-12-21.txt`, `pi3x/gate_matrix_2026-12-21.txt`)
and the two-sided prior parity gate `scripts/test_multimodal_parity.py` is
**18/18 PASS** (`fleet/multimodal_parity_2026-12-21.txt`). See
`fleet/README.md`.

**Later state (2026-12-15)**: ggml upgraded to **v0.27.0** (`a05c992`) on
2026-12-12 with four per-backend patches (0001 generic / 0002 cuda /
0003 vulkan / 0004 cpu, consolidated 2026-12-15). The current fleet gate is
**69/69 PASS on 2026-12-15** (`gate_matrix_fleet_2026-12-15.log`, gitignored;
tracked moge logs under `moge2/` and `moge3/`). The 2026-11-27 accuracy
tables were not re-run after the upgrade; several CUDA/Vulkan gate cells
moved (see the status note at the top of `gate_matrix.md` and
`models/MODEL_CARDS.md` §4).

## Root (cross-model matrices)

| File | Content |
|---|---|
| [gate_matrix.md](gate_matrix.md) | full (model x quant x backend) parity gate matrix, chronological: the 09-21…10-01 sections were measured on random parity frames; the 2026-11-27 sections (pi4 9/9 PASS; full-fleet re-gate 51/54 PASS, 3 FAIL with attribution) and the **2026-11-28 section (full fleet incl. pi4: 57/57 PASS** after the CPU encoder dequant-staging fix, thresholds unchanged; + the mapanything q5_K cells added later that day, 3/3 PASS = 60 shipped cells) on the launcher's teaser/kart frames. Shipped tiers per model: f16/q8_0 + q6_K for omega/pi3x/dust3r, + q5_K for pi3/mapanything, no K tier for pi4/vggt-1b; no f32 GGUF is shipped |
| [gate_matrix_fleet_2026-12-15.log](gate_matrix_fleet_2026-12-15.log) | raw log of the current **2026-12-15 full-fleet gate (9 archs, 69/69 PASS on the shipped ggml 0.27.0 binaries)** — gitignored, on-disk only; tracked per-arch moge logs `moge2/gate_matrix_moge2_2026-12-15.txt`, `moge3/gate_matrix_moge3_2026-12-15.txt`; 12-12 archive `ggml_upgrade_0270/gate_shipped_fleet_0270.log` |
| `gate_matrix_fleet_2026-11-28.log` | raw log of the 2026-11-28 fleet gate (7 archs x shipped tiers x CPU/CUDA/Vulkan, 57/57 PASS) — gitignored, not retained; tracked per-model copies `<model>/gate_matrix_log_2026-11-28.txt`, merge file `gate_matrix_merge_2026-11-28.txt` |
| `gate_matrix_fleet_2026-11-27.log` | raw log of the 2026-11-27 fleet gate (51/54 — includes the since-retired mapanything q6_K / vggt-1b q5_K cells) — gitignored, not retained; tracked per-model copies `<model>/gate_matrix_log_2026-11-27.txt` |
| `gate_matrix_q6k_fleet.log` | historical q6_K floors on the 2026-10-01 random frames (K-tier selection record) — gitignored, not retained; tables in `FLEET_QUANT_CONFIRMATION.md` |
| `ggml_upgrade_0270/` | 2026-12-12 ggml 0.24.0 -> 0.27.0 upgrade evidence (`README.md`, acceptance A/B, `gate_shipped_fleet_0270.log`) |
| `gpu_node_attrib_2026-12-12/`, `gpu_ts_attrib_2026-12-12/`, `cpu_logger_*_2026-12-12/14/`, `cpu_conv_direct_2026-12-14/`, `cpu_moge_*_2026-12-15/` | 2026-12-12..15 per-node attribution and MoGe CPU lever evidence (RESULTS §22, §30-§41) |
| `moge_cpu_ab_*`, `moge_gpu_ab_*`, `mb_protocol_2026-12-13/`, `vk_*_2026-12-13/14/` | MoGe 0.27.0 acceptance sessions; microbench protocol; Vulkan attribution + levers (RESULTS §23-§28) |
| [FLEET_QUANT_CONFIRMATION.md](FLEET_QUANT_CONFIRMATION.md) | the 2026-10-01 per-model K-tier verdicts (130-set cpp-only tables), the 2026-11-27 re-check on the re-measured tables and the **2026-11-28 decisions** (mapanything q6_K, vggt-1b q5_K and every f32 GGUF retired; mapanything q5_K shipped as a size tier) |
| [eval_eth3d_matrix.md](eval_eth3d_matrix.md) | vggt-omega ETH3D quantization matrix (512 / 416-reproduce / 256-text x torch/f16/q8_0/q6_K, 13 windows; 2026-11-27 re-measure, generated by `scripts/build_matrix_md.py`) |
| [latency_ab_2026-11-27.md](latency_ab_2026-11-27.md) | paired old/new-binary latency A/B (10-06 binary vs current) on CUDA and Vulkan — attribution of the 2026-11-27 latency table |
| [../charts/fleet/](../charts/fleet/) | cross-model fleet comparison: `fleet_summary.md` + accuracy-vs-latency / speedup-vs-torch / size-vs-accuracy / multi-view-views-vs-metrics charts (`scripts/plot_fleet_comparison.py`) |
| [fleet/README.md](fleet/README.md) | cross-model fleet inputs: `fleet_ref_7models.json` (verbatim parent snapshot: latency / torch / GGUF size + legacy 130-set 2-view parity accuracy) and `fleet/multiview/*.json` (TDX-style ETH3D multi-view 2/4/8/16 views, 50 sets, C++ f16 + shipped K tier; mapanything/pi3x default `*_all_priors` + images-only ablation, from `scripts/bench_multiview_fleet.py`); official PyTorch images-only / all-priors 50-set controls (`multiview_torch_*.json`), prior-mode latency JSONs (`latency_*_all_priors_*`), prior parity log `multimodal_parity_2026-12-21.txt` (18/18 PASS), and root-cause controls `mapanything_rootcause.json` (`scripts/diag_mapanything_multiview.py`) |
| [../../FEATURE_PARITY_AUDIT.md](../../FEATURE_PARITY_AUDIT.md) | end-to-end feature-parity audit of every model vs the official repos (updated 2026-12-21) |

Per-model gate logs come in three generations: `gate_matrix_log.txt` = the
09-30/10-01 run on the old random frames incl. the f32 tier (kept as the
K-tier selection record; its absolute med_rel values are not comparable with
the later runs), `gate_matrix_log_2026-11-27.txt` = the tiers shipped that day
on the current launcher frames (incl. the retired mapanything q6_K / vggt-1b
q5_K cells), `gate_matrix_log_2026-11-28.txt` = **the shipped tiers on the
current binary** (CPU encoder dequant staging; every model PASS). dust3r has
no `gate_matrix_log.txt` (its older floors live in `gate_matrix.md`).
`moge2/` and `moge3/` (monocular, added 2026-12-08/09) carry their own
calibration logs: `gate_matrix_moge{2,3}_2026-12-{07,08,08e,08g,10,10b,10c,12_0270,15}.txt`
(the `2026-12-15.txt` files are the current cells; thresholds recalibrated
2026-12-10 after Vulkan NV_coopmat2 became default-off).

## [vggt-omega/](vggt-omega/)

- `bench_official_eth3d_130set.md` — official protocol, 130 sets, torch
  f32 vs cpp **f16** (two-sided)
- `bench_official_eth3d_q8_0.md`, `_q6_K.md` — per-quant cpp-only tables
- `bench_official_eth3d_cpu.md`, `_vulkan.md` — f16 tier on the CPU /
  Vulkan backends (cpp-only; the CUDA column is `bench_official_eth3d_130set.md`)
- `gate_matrix_log.txt`, `gate_matrix_log_2026-11-27.txt`,
  `gate_matrix_log_2026-11-28.txt` — gate runs (old file incl. f32 /
  f16/q8_0/q6_K x 3 backends; 11-27 and 11-28: f16/q8_0/q6_K)
- `e2e_vggt-omega-1b-512_512x512x2.json` — end-to-end accuracy (vs official
  torch f32)
- `latency_vggt-omega-1b-512_*.json` — latency over 3 backends x quants x
  view counts (2026-11-27 same-session re-measure, shared desktop load)
- `pytorch_baseline_512x512x2.json` — official torch baseline
- `eval_eth3d_{512,416}_*.md`, `eval_eth3d_text_*.md`, `eval_eth3d_torch.md`
  — per-table ETH3D quantization matrix (3 variants x torch/f16/q8_0/q6_K,
    2026-11-27)
- `diagnose_depth_gap.md` — historical DP-head investigation
- Charts and illustrated report:
  [../charts/vggt-omega/omega_report.md](../charts/vggt-omega/omega_report.md);
  `eval_eth3d_torch.md` also records the T-position-encoding bug diagnosis

## [vggt-1b/](vggt-1b/)

- `gate_matrix_log.txt`, `gate_matrix_log_2026-11-27.txt`,
  `gate_matrix_log_2026-11-28.txt` — gate runs (old file incl. f32 /
  f16/q8_0/q5_K; 11-27: f16/q8_0/q5_K; **11-28: f16/q8_0**, the shipped tiers)
- `bench_official_eth3d_vggt.md` (f16, with torch), `_q8_0.md` — official-
  protocol two-sided bench for official VGGT-1B; `_q5_K.md` — the q5_K tier
  **retired 2026-11-28** (best pointmaps/ATE but worst depth/AUC@5/rotation;
  table kept as the evidence)
- `latency_vggt-1b_518x518x2_*.json` + `bench_torch_vggt1b_cuda/cpu.json` —
  3-backend latency + official baseline
- Charts and illustrated report:
  [../charts/vggt-1b/vggt1b_report.md](../charts/vggt-1b/vggt1b_report.md)

## [pi3/](pi3/)

- `gate_matrix_log.txt`, `gate_matrix_log_2026-11-27.txt`,
  `gate_matrix_log_2026-11-28.txt` — gate runs (old file incl. f32 /
  f16/q8_0/q5_K; 11-27 and 11-28: f16/q8_0/q5_K)
- `bench_official_eth3d_pi3.md` (f16, with torch), `_q8_0.md`, `_q5_K.md`
  — official protocol, 130 sets, two-sided (metric-level parity)
- `eval_pi3_paper_eth3d{,_torch,_cpp}.md` — paper Table 3 protocol on 13
  scenes (comp pinned to the paper numbers)
- `latency_pi3_518x518x2_*.json` + `bench_torch_pi3_cuda/cpu.json` —
  3-backend latency + official baseline
- Charts and illustrated report:
  [../charts/pi3/pi3_report.md](../charts/pi3/pi3_report.md)

## [pi3x/](pi3x/)

- `gate_matrix_log.txt`, `gate_matrix_log_2026-11-27.txt`,
  `gate_matrix_log_2026-11-28.txt` — gate runs (old file incl. f32 /
  f16/q8_0/q6_K; 11-27 and 11-28: f16/q8_0/q6_K)
- `gate_matrix_2026-12-21.txt` — images-only gate **9/9 PASS** on the current
  multimodal GGUF (f16/q8_0/q6_K x CPU/CUDA/Vulkan); prior parity is in
  `../fleet/multimodal_parity_2026-12-21.txt`
- `bench_official_eth3d_pi3x.md` (f16, with torch), `_q8_0.md`, `_q6_K.md`
  — official protocol, 130 sets, two-sided
- `eval_pi3_paper_eth3d_pi3x_{torch,cpp}.md` — paper protocol on 13 scenes,
  two-sided (delta <= 0.0021); `eval_pi3_paper_eth3d_pi3_cpp.md` — pi3
  re-confirmation after the reconversion
- `gate_matrix_pi3x_{getrows0004_deadrow,lev10,v8}.log` — pi3x re-gates after
  shared-component ggml patches (the shared conv/norm/attention kernels are
  used by every pi3-family model)
- `latency_pi3x_518x518x2_{CUDA0,Vulkan0,CPU}.json` — 3 backends x quants
- `bench_torch_pi3x_{cuda,cuda_tf32,cpu}.json` — official torch baseline
  (fp32 / TF32 / CPU)

Charts and illustrated report:
[../charts/pi3x/pi3x_report.md](../charts/pi3x/pi3x_report.md)

## [mapanything/](mapanything/)

- `gate_matrix_log.txt`, `gate_matrix_log_2026-11-27.txt`,
  `gate_matrix_log_2026-11-28.txt` — gate runs (old file incl. f32 /
  f16/q8_0/q6_K; 11-27: f16/q8_0/q6_K; **11-28: f16/q8_0** from the fleet
  pass + the **q5_K** cells appended later that day, 3/3 — the shipped tiers)
- `gate_matrix_2026-12-21.txt` — images-only gate **9/9 PASS** on the current
  multimodal GGUF (f16/q8_0/q5_K x CPU/CUDA/Vulkan); prior parity is in
  `../fleet/multimodal_parity_2026-12-21.txt`
- `gate_matrix_log_mapanything_q5_K_2026-11-28.txt` — raw log of the separate
  q5_K run (3/3 PASS)
- `bench_official_eth3d_mapanything.md` (f16, with torch), `_q8_0.md`,
  `_q5_K.md` — legacy 130-set 2-view parity protocol (q5_K measured 2026-11-28 when the
  tier shipped: 0.90 GB = 68% of q8_0 then, 1.15 GB = 73% of q8_0 with the
  2026-12-21 multimodal GGUFs, weakest shipped tier on 5 of the 6
  headline metrics — a size tier); `_q6_K.md` — the q6_K tier
  **retired 2026-11-28** (best on no headline metric; table kept as the
  evidence). Multi-view accuracy/root-cause controls live in
  `../fleet/multiview/mapanything_*.json`, `../fleet/mapanything_rootcause.json`,
  and `../fleet/README.md`.
- `latency_mapanything_518x518x2_*.json` +
  `bench_torch_mapanything_{cuda,cpu}.json` — 3-backend latency (all three
  backends 2026-11-28, a heavier shared-load session than the 11-27 fleet
  rows) + official baseline
- Charts and illustrated report:
  [../charts/mapanything/mapanything_report.md](../charts/mapanything/mapanything_report.md)

## [dust3r/](dust3r/)

- `bench_official_eth3d_dust3r.md` (f16, with torch), `_q8_0.md`, `_q6_K.md`
  — official protocol, 130 sets, two-sided (num_views=2 is a natural fit
  for the pair-wise model; poses recovered by the closed-form rigid
  Procrustes over the two heads' pointmaps, shared implementation on both
  sides, no K / no GT). `gate_matrix_log_2026-11-27.txt`,
  `gate_matrix_log_2026-11-28.txt` — the 11-27 / 11-28 gates (f16/q8_0/q6_K
  x 3 backends); dust3r has no `gate_matrix_log.txt` of its
  own: its 09-23 f16/f32/q8_0 floors are in `gate_matrix.md`, its q6_K
  floors in `gate_matrix_q6k_fleet.log`
- `latency_dust3r_512x512x2_*.json` + `bench_torch_dust3r_{cuda,cpu}.json` —
  3-backend latency + official baseline
- Charts and illustrated report:
  [../charts/dust3r/dust3r_report.md](../charts/dust3r/dust3r_report.md)
  (incl. the three courtyard recon figures + parity scatter)

## [moge2/](moge2/) and [moge3/](moge3/) — monocular (added 2026-12-08 / 2026-12-09)

Both ship f16 / q8_0 only (no K tier) and are gated with their own threshold
tables (recalibrated 2026-12-10; Vulkan NV_coopmat2 off by default):

- `gate_matrix_moge{2,3}_2026-12-*.txt` — tracked per-arch gate logs; the
  Stage-A cells are in the `2026-12-15` files (moge2 6/6, moge3 6/6; fleet
  69/69); the shipped moge3 3-step refiner tier is
  `moge3/gate_matrix_moge3_2026-12-22.txt` (6/6 PASS incl. per-step refiner
  rows; calibration `gate_moge3_refiner_calibration_2026-12-22.txt`).
- `latency_moge{2,3}_518x518x1_{CPU,CUDA0,Vulkan0}.json` +
  `bench_torch_moge{2,3}_{cpu,cuda}.json` — 2026-12-12 shipped-binary
  sessions (the CPU JSONs predate the 12-15 levers; the matched 2026-12-15
  CPU session lives in `../cpu_moge_direct_2026-12-15/raw/`).
- `moge3/` refiner tier (2026-12-22):
  `latency_moge3_518x518x1_refiner_{CPU,CUDA0,Vulkan0}.json` +
  `bench_torch_moge3_cuda_ref3.json` (real v3, refine_steps=3, shim +
  SPCONV TF32 off) — same-session speed summary in
  `refiner_speed_2026-12-22.txt`; official ETH3D subset10 two-sided parity
  `compare_refiner_eth3d_s10{,_q8_0}.json` + summary
  `official_refiner_eth3d_s10_2026-12-22.txt` (raw JSONs on disk); the
  3-step torch gate reference is `/tmp/mapggml/ref/moge3_refin3` (generated
  by `scripts/regen_gate_refs.sh`, `spy_torch_moge3_refiner.py`, CUDA
  torch + flex_gemm).
- `teaser_diag.json`, `cuda_attn_teaser_q8_cpu.json`, `cuda_dequant_*.json`,
  `vk000{8,9}_ab/` — teaser `metric_scale` root-cause probes and the 12-10
  Vulkan accuracy probes.
- `fov_x_oracle_2026-12-22.txt` (in each of `moge2/` and `moge3/`) —
  two-sided official `bench_moge_official.py --oracle` ETH3D subset-10 parity
  for the optional known-FoV input (`infer(fov_x=...)`: GT intrinsics ->
  fov_x on both sides); f16 / q8_0 worst |delta| 0.002493 / 0.000560
  (moge2), 0.000314 / 0.001973 (moge3), fov_x deviation/mae delta <= 2.4e-6;
  raw `{torch,cpp,compare}_oracle_eth3d_s10*.json` are gitignored on disk.
- `moge3/`: `compare_full*.json`, `config_*.json`, `config_*.skipped.txt` —
  official MoGe harness (8 of 9 benchmarks, 5462 images, Stage-A
  refine_steps=0) and its skipped-set records; `ab/` same-session moge2
  controls; `vk0008..13_ab/` the 12-10..12 Vulkan/CPU lever evidence;
  `fovdiag/` the `fov_x` decomposition.
- `moge2/` note: the official-harness / probe JSONs (`torch_full.json`,
  `cpp_full.json`, `compare_full.json`, `fov_diag.json`, `ab/*.json`) are not
  present in this checkout, so `moge2_report.md` carries only the gate /
  latency / teaser-recon sections (the official numbers are in
  `models/MODEL_CARDS.md` §3.10 and `benchmarks/RESULTS.md` §12); re-run
  `scripts/bench_moge_official.py --arch moge2 --side both` (and the probes)
  to regenerate those sections.
- Reports: [../charts/moge2/moge2_report.md](../charts/moge2/moge2_report.md),
  [../charts/moge3/moge3_report.md](../charts/moge3/moge3_report.md).

## [pi4/](pi4/)

Canonical files (root):

- `gate_matrix_log_2026-11-28.txt` — the 2026-11-28 gate log (f32/f16/q8_0 x
  3 backends, 9/9 PASS, kart frames, with tracking; the f32 GGUF was retired
  later that day → 6 shipped cells; the q8_0 CPU cell moved to pose16 0.00750 /
  lp 0.00665 / scale 0.00501 by the CPU encoder dequant staging)
- `gate_matrix_pi4_cuda_prefix_2026-12-08.txt` — the 2026-12-08 CUDA ALLBUT
  staging re-gate (q8_0 CUDA scale 0.00682 -> 0.00468, lp 0.01042 -> 0.00945)
- the current 2026-12-15 fleet gate cells (69/69 PASS on ggml 0.27.0) live in
  `benchmarks/results/gate_matrix_fleet_2026-12-15.log`: q8_0 pose16 /
  local_points / scale CPU 0.00818 / 0.00698 / 0.00373, CUDA 0.00215 / 0.01153 /
  0.00808, Vulkan 0.00378 / 0.01465 / 0.01738
- `lev24_pool_fuse/gate_lev24.log` — the 2026-11-27 lev24 archive gate
  (9/9 PASS; gitignored, no longer on disk — the 11-28 log and
  `../charts/pi4/pi4_report.md` keep the record)
- `gate_matrix_pi4_f16act.log` — opt-in `--f16-act` encoder-island tier
  (CUDA+Vulkan, 3/3 on kart; teaser 3/3 → 6/6)
- `gate_matrix_pi4_lev8{,_f16act,_pref32guard}.log`, `gate_matrix_pi4_p0005.log`,
  `gate_matrix_pi4_vk16{,_f16act,_teaser}.log` — the per-lever gate logs still
  present at the root; `gate_matrix_pi4.log` (2026-11-21), `gate_matrix_pi4_<lever>.log`
  for the other levers and `norm_f16_microbench_p0005.log` / `zdom_shrink.patch`
  are cited by name in [`charts/pi4/pi4_report.md`](../charts/pi4/pi4_report.md)
  (lev4 → p0005, lev8/vk16/zserial/hostup2/deadrow/fused/v8); most per-lever
  logs were never tracked and are no longer on disk (the report keeps the cells)
- `gate_matrix_pi4_k_tiers_2026-11-28.log` — the never-shipped K tiers
  re-gated on the kart frames (q6_K 0/3, q5_K 0/3, q8_0 control 3/3); the
  log was never tracked and is no longer on disk — cells recorded in
  `../charts/pi4/pi4_report.md` §2.2
- `bench_official_eth3d_pi4_f32.md` (f32 GGUF retired 2026-11-28), `_pi4.md` (f16, with torch),
  `_pi4_q8_0.md`, `_pi4_q6_K.md`, `_pi4_q5_K.md` — official protocol, **130 sets**
  (512x336; the f16 table is two-sided, the others cpp-only). q6_K and q5_K
  are measured negatives kept for the record — neither is shipped (gate 0/3
  each on the 2026-11-28 kart-frame run; q5_K is the worst tier on all six
  headline metrics)
- `latency_pi4_512x512x2_{CUDA0,Vulkan0,CPU}.json` — f16/f32/q8_0 latency;
  `*_tracking_*` and `*_f16act_*` — the tracking and encoder-island tiers
- `bench_torch_pi4_cuda.json`, `bench_torch_pi4_cuda_tracking.json` —
  official torch baseline (geometry / with tracking)
- viewer acceptance screenshots: `viewer_initial.png`,
  `viewer_pointsize_6px.png`, `viewer_tracking_default.png`,
  `viewer_tracking_tracks.png` (official serve.py, no console errors)

Per-lever archives, one directory per optimization lever, each with the raw
A/B jsons, gate logs and a README stating the verdict. The `/tmp/...` scratch
paths those READMEs cite as provenance (A/B jsons, cpp/torch dumps, md5chk
output, control binaries) were **purged on 2026-11-28**; the copies archived in
each directory are the authoritative evidence. Still live in /tmp (gate
dependencies, do not delete): `mapggml/ref` torch refs + test images,
`frames512.bin` / `frames518.bin`, `pi3_spy2`, `pi3x_smoke`, `ma_spy`,
`vggt_stages_512`, `vggt1b_torch.*`, `vggt_smoke/frames_512.bin` (regenerate
the refs with `scripts/regen_gate_refs.sh` if they get wiped).

| Directory | Lever |
|---|---|
| `pre_lev12_raw/` | phase-2 raw A/B artifacts (2026-11-22/23) predating the per-lever convention |
| `lev4_upload_ab/` | CUDA batched-async refiner upload |
| `lev5_conv16_ab/` | phead conv3x3_rep F16 weight (tensor-core GEMM) |
| `lev7_tc/`, `lev8_dec16/`, `lev9_ph16_ab/` | tensor-core / decoder-F16 / phead-F16 islands |
| `lev10_gnmb_i2c16_ab/`, `lev11_enc16_ab/` | GroupNorm multi-block + im2col F16-src; encoder F16 island (first probe) |
| `lev12_cosplit/`, `lev12_phead_fused/`, `lev12_vk_getrows/`, `lev12_enc16_stab/` | lev12 candidates: two honest negatives, Vulkan GET_ROWS gather (shipped), encoder F16 island default-on |
| `lev13_gn_vk/`, `lev13_vk2_ph16/`, `lev13_vk3_enc_probe/`, `lev13_vk4_conv0/` | Vulkan GroupNorm tree, phead F16 island, encoder re-probe (flat), refiner conv0 indices on device |
| `lev14_gap1_*`, `lev14_vk5_norm_sg/`, `lev14_survey_gap2/` | Vulkan GPU-side refiner index build (planning + S1-S5), subgroup LayerNorm, per-op survey |
| `lev15_vk_fused_submconv/`, `p0007_negative/` | Vulkan fused submanifold conv; a negative compute-shader patch |
| `lev16_vk_flash_f16kv/`, `lev17_lean_rope/`, `lev18_host_glue/`, `lev20_devglue/`, `lev21_fastpath/`, `lev24_pool_fuse/` | Vulkan F16-KV attention; lean rope; host glue; device-side glue; fast paths; CUDA refiner pool-fused kernel |
| `p0008_ab/` | phead GN/pad f16 island same-load A/B |

Charts and illustrated report:
[../charts/pi4/pi4_report.md](../charts/pi4/pi4_report.md)
