
# MODEL CARDS — all nine supported models (ckpts, GGUF, accuracy, speed)

> This directory (`models/`) holds the official torch checkpoints
> (`pytorch/<model>/`, conversion-only) and the GGUF files the C++ runtime
> loads (`gguf/`): 9 architectures / 11 GGUF stems, 29 shipped files — each stem
> in f16 + q8_0 plus ONE measured K-quant (q6_K for omega/pi3x/dust3r, q5_K for
> pi3/mapanything); pi4/vggt-1b/moge2/moge3 stop at q8_0. Since 2026-10-17 the
> runtime stages F16 weights as F32, so f16 is the accuracy tier everywhere and
> every f32 GGUF (the six older models' and pi4's) was retired on 2026-11-28
> (numeric duplicates at 2x size), together with the mapanything q6_K /
> vggt-1b q5_K tiers; mapanything ships q5_K since the same day (a size tier,
> §3.7). The 29 shipped files are on HuggingFace `Asher-1/multi_view_recon`
> (the hub repo has 34 files: 32 GGUFs = these 29 + 3 `loopmap-*` GGUFs of the
> sibling `loopmap-ggml` project, README, .gitattributes; 25 -> 27 GGUFs when
> moge2's two files were published on 2026-12-08, 27 -> 29 when moge3's two
> were published the same day; on 2026-12-21 the 6 mapanything / pi3x GGUFs
> were replaced in place on the hub by the multimodal geometric-prior versions
> — same filenames, new sizes in §1.3; on 2026-12-22 the 2 moge3 GGUFs were
> replaced in place on the hub by the Stage B/C refiner-capable files — same
> filenames, 700 tensors, new sizes in §3.11). The local `gguf/` directory also carries two
> f32 dev probes (`moge2-f32.gguf`, `moge3-f32.gguf`, not shipped, not on the
> hub — §4).
>
> **Data dates: multi-view accuracy 2026-12-21 (TDX-style ETH3D multi-view
> default arm: mapanything/pi3x = all available official GT priors fed
> natively in C++, other models images-only; views 2/4/8/16, 50 sets, C++ f16 +
> shipped tiers; cross-model headline); official PyTorch all-priors /
> images-only controls + C++ prior parity gates same date (§1.2b); 130-set
> 2-view parity accuracy 2026-11-27 (mapanything q5_K 2026-11-28; moge2
> official MoGe harness 2026-12-08; moge3 official MoGe harness 2026-12-09),
> gate matrix 2026-12-15 (69/69 fleet PASS on the shipped ggml 0.27.0 binaries;
> moge2/moge3 thresholds recalibrated 2026-12-10 after Vulkan NV_coopmat2
> became default-off; moge3 Stage B/C refiner 6/6 PASS 2026-12-22 with the
> refiner-only gate rows recalibrated on the same date), CUDA / Vulkan latency 2026-11-27 (mapanything 2026-11-28;
> mapanything/pi3x prior-mode latency 2026-12-21; moge2 2026-12-12
> shipped-binary session; moge3 3-step refiner 2026-12-22), CPU latency 2026-11-28 (fleet; moge2
> 2026-12-15 matched session after the direct-conv + AVX2-SGEMM CPU levers;
> moge3 3-step refiner 2026-12-22);
> MoGe optional known-FoV (`fov_x`) two-sided oracle parity 2026-12-22
> (§3.10-3.11); moge3 refiner official-harness ETH3D subset10 parity and
> native-aspect reconstruction comparison both re-run 2026-12-22 (§3.11).**
> Every legacy 130-set 2-view parity accuracy number was re-measured with the
> official protocol on the current binary; the 2026-12-21 default-arm
> multi-view numbers and C++/torch all-priors controls were measured on the
> current multimodal GGUFs (f16 / q8_0 / K). The shipped ggml is **v0.27.0** (`a05c992`, upgraded from
> 0.24.0 on 2026-12-12) with **four per-backend patches** —
> `0001-ggml-generic`, `0002-ggml-cuda`, `0003-ggml-vulkan`, `0004-ggml-cpu`
> (consolidated 2026-12-15 from the stacked 0001..0018 stack). Older patch
> numbers cited in the cards below (e.g. "patch 0004/0005/0006/0007" for the
> moge2 CUDA levers) are pre-2026-12-15 ids and resolve through
> `third_party/ggml-patches/README.md`. What moved against the 2026-10-06
> edition of this document is listed in §8.
>
> All figures and referenced documents use **relative paths**, so this
> document renders both on GitHub and in a local checkout. The HuggingFace
> model-card copy is the same document with the relative links rewritten to
> `https://github.com/Asher-1/MultiViewRecon/...` absolute URLs.

## 1. The nine models at a glance

Accuracy = **TDX-style ETH3D multi-view, default arm (2026-12-21 protocol)**
(official MapAnything ETH3DWAI random-walk sampler, seed 777, covisibility
0.025, views 2/4/8/16, 50 sets = 1 per scene x view count, 512x336 patch-16 /
518x336 patch-14, equal weight per view count, C++ f16; the cross-model
headline — official dense-N-view benchmark view range). **MapAnything and
Pi3X are multimodal unified architectures, so their default arm feeds ALL
available official ETH3D GT priors natively in C++**: mapanything rays +
depth_along_ray + camera poses (quats/trans) + metric scale; pi3x pixel
intrinsics + z-depth + camera poses. The other five models have no prior input
path and stay images-only. This prior arm is an oracle-prior condition (GT
inputs), explicitly labelled; the images-only ablation for the two capable
models is in §1.2b. `metric scale` is a real metric only for pi4 / pi3x /
mapanything (other rows: arbitrary avg-dis proxy). The 130-set 2-view official
MapAnything slice stays as the C++<->torch parity protocol (§1.2a and the
per-model cards §3). Speed = steady-state CUDA P50 latency vs the official
torch fp32 baseline (RTX 4090, square 2-view inputs, desktop load present — not
exclusive); the speed column is the images-only same-shape latency baseline
(prior-mode latency is in §1.2b/§1.3). Dust3r is pair-wise (S=2 only), so it
has no multi-view accuracy point.

**MoGe-2 (§3.10) and MoGe-3 (§3.11) are NOT in this table**: they are
MONOCULAR, so the multi-view ETH3D protocol does not apply to them. Each is gated
on its own (6/6, f16/q8_0 x CPU/CUDA/Vulkan) and evaluated on the OFFICIAL
MoGe harness (`--mg moge2`, 10 benchmarks / 7500 images; `--mg moge3`,
8 of 9 benchmarks / 5462 images); their numbers, the paper-protocol pin and
their speed tables are in §3.10-3.11.

| Model | Family / paradigm | pointmaps↓ | depth↓ | ATE↓ | AUC@5↑ | rot°↓ | metric scale↓ | CUDA q8_0 | vs torch | gate |
|---|---|---|---|---|---|---|---|---|---|---|
| **vggt-omega** | vggt (N-view) | 0.0252 | 0.0165 | 0.0075 | 82.7 | 0.62 | 0.769 | 74.1 ms | 0.88x | 9/9 |
| pi4 | pi3-family + metric + sparse refiner | 0.0302 | 0.0230 | 0.0102 | 76.6 | 0.78 | 0.202 | 171.0 ms | 1.07x | 6/6 (f16/q8_0) |
| pi3x (all priors, oracle) | pi3 + metric scale + multimodal priors | **0.0117** | **0.0062** | **0.0043** | 88.5 | 0.41 | 0.216 | 209.1 ms (images-only) | 1.39x | 9/9 + 9/9 prior |
| mapanything (all priors, oracle) | unified (N-view, AAT) + multimodal priors | 0.0489 | 0.0433 | 0.0092 | **98.3** | **0.24** | **0.036** | 130.1 ms (images-only) | 1.91x | 9/9 + 9/9 prior |
| pi3 | pi3 (N-view) | 0.0558 | 0.0448 | 0.0290 | 61.8 | 1.02 | 0.735 | 115.5 ms | 2.06x | 9/9 |
| vggt-1b | vggt (N-view) | 0.0436 | 0.0365 | 0.0196 | 61.0 | 1.29 | 0.786 | 179.6 ms | 1.63x | 6/6 (f16/q8_0) |
| dust3r | pair-wise ancestor | — (pairwise) | — | — | — | — | — | 77.8 ms | 1.71x | 9/9 |

Accuracy columns are cpp f16 on the TDX-style multi-view default-arm protocol
(mapanything / pi3x = all available official priors, shown with the
images-only ablation in §1.2b; other rows images-only) — the shipped K tier
and torch parity columns are in §1.2-1.2a and every card. The gate column
lists each model's shipped-tier images-only gate (9/9 for the 3-tier models,
6/6 for pi4 / vggt-1b; mapanything / pi3x were re-gated 9/9 on their
multimodal GGUFs 2026-12-21) plus the 9/9 multimodal prior gate for
mapanything / pi3x (`scripts/test_multimodal_parity.py`). The 2026-11-28
historical matrix was **57/57 PASS** (60 shipped cells incl. mapanything
q5_K): the three CPU cells that failed on 2026-11-27 (omega q8_0 depth, pi3
q5_K and pi3x q6_K local_points) were fixed at the root — ggml-cpu quantizes
the ACTIVATIONS under quantized weights, the CPU backend now stages the
encoder's quantized weights as F32 — with the thresholds unchanged; see §4
and [benchmarks/results/gate_matrix.md](../benchmarks/results/gate_matrix.md).
The CUDA latency cell of mapanything is its 2026-11-28 re-measure (§1.1), the
other six are from the 2026-11-27 session.

**Current gate status (2026-12-15)**: the full fleet matrix on the shipped
ggml 0.27.0 binaries is **69/69 PASS** — 63/63 with moge2 added (2026-12-08),
69/69 with moge3 added (2026-12-09), re-run 2026-12-15 after the MoGe CPU
levers (CPU cells last-digit only; CUDA/Vulkan byte-identical to 12-12). The
0.27.0 upgrade moved several CUDA/Vulkan cells from the 11-28 values (e.g.
omega f16 CUDA depth 0.00314 -> 0.00172, pi3x f16 CUDA local_points
0.01321 -> 0.00414); moge2/moge3 thresholds were recalibrated on 2026-12-10
(Vulkan NV_coopmat2 is off by default since that day, RESULTS §14.8) — their
current cells are in §3.10/§3.11, and §4 names the authority.

How to read the figures embedded in every card below:

- `e2e_latency_bar` — steady-state P50 latency (log axis): official torch
  fp32 vs cpp f16/q8_0/K tier, per backend;
- `quant_pareto_3d` — file size vs pose error vs depth error per quant;
- `parity_scatter` — cpp f16 vs torch f32 per-point parity (fixed frames);
- `pose_error_heatmap` — gate-matrix error heatmap (quants x backends);
- `recon_depth/pointcloud/metrics_comparison` — real-scene ETH3D courtyard
  reconstruction (GT / PyTorch / cpp quants side by side, avg_dis scale
  alignment, view0-frame point clouds).

Cross-model charts (all seven; accuracy panels are the TDX-style multi-view
protocol, latency panels the S=2 square convention; source table
[fleet_summary.md](../benchmarks/charts/fleet/fleet_summary.md), reading guide
and full ranking in §1.2-1.3):

![fleet accuracy vs latency](../benchmarks/charts/fleet/accuracy_vs_latency.png)

*Accuracy vs CUDA latency — one panel per metric; filled = f16, ring = the shipped K tier, line = one model. omega leads every panel; dust3r is pair-wise (S=2 only) and is omitted from the accuracy panels; pi4 trades latency for metric scale (its ring sits on the dot: q8_0 buys no latency there).*

![fleet speedup vs torch](../benchmarks/charts/fleet/speedup_vs_torch.png)

*Speedup vs the official torch fp32 CUDA baseline (left, log; >1 = cpp faster) and absolute CPU latency (right). pi3 leads (2.06x on q8_0, 2.00x on q5_K), omega (0.88x / 0.82x) is the only sub-parity model; on CPU dust3r and omega are fastest.*

![fleet size vs accuracy](../benchmarks/charts/fleet/size_vs_accuracy.png)

*Quantization Pareto: GGUF size vs depth / ATE / metric scale per shipped tier (multi-view accuracy, default arm: mapanything/pi3x all available official priors, other models images-only). Flat lines = quantization-robust; the metric-scale panel is meaningful only for pi4 / pi3x / mapanything.*

![multi-view views vs metrics](../benchmarks/charts/fleet/multiview_views_vs_metrics.png)

*f16 accuracy across the 2/4/8/16-view sweep (50 sets, equal weight per view count; each view count draws an independent random walk, not nested prefixes). Solid = default arm (mapanything / pi3x = all available official GT priors fed natively in C++; other models images-only; oracle priors, explicitly labelled); dotted = images-only ablation for mapanything / pi3x. On the all-priors default arm mapanything reads AUC@5 100.0 → 99.7 → 97.7 → 95.6 and pi3x 87.7 → 89.2 → 87.9 → 89.3; on the images-only ablations omega / pi4 / pi3x hold or improve at 4+ views while mapanything's low absolute images-only accuracy and view-count curve are checkpoint behaviour (2-view slice matches the 130-set parity row; official PyTorch reproduces all 50 sets; paired nested-prefix controls show dense errors flat/improving from 2 to 16 views while only pose degrades modestly — full prior-arm tables in §1.2b and [benchmarks/results/fleet/README.md](../benchmarks/results/fleet/README.md)).*

### 1.1 Same-session latency (CUDA / Vulkan 2026-11-27 — mapanything 2026-11-28 —, CPU 2026-11-28; P50 ms, S=2 square latency convention — not the accuracy protocol)

| Model | input | torch fp32 CUDA | CUDA f16 / q8_0 / K | Vulkan f16 / q8_0 / K | CPU f16 / q8_0 / K | torch fp32 CPU |
|---|---|---|---|---|---|---|
| vggt-omega | 512² | 64.9 | 111.5 / 74.1 / 78.6 | 96.2 / 92.0 / 96.0 | 7087 / 7371 / 7265 | — |
| pi4 | 512² | 183.7 | 171.5 / 171.0 / — | 189.9 / 187.7 / — | 14633 / 14827 / — | — |
| pi3x | 518² | 290.9 | 265.5 / 209.1 / 216.4 | 255.3 / 249.8 / 256.3 | 13090 / 12618 / 12752 | 17526 (09-22) |
| mapanything | 518² | 247.8 | 206.8 / 130.1 / 133.7 | 195.9 / 191.2 / 198.2 | 11473 / 11535 / 11805 | 12814 (09-22) |
| pi3 | 518² | 238.4 | 175.6 / 115.5 / 119.4 | 122.9 / 119.2 / 123.4 | 9145 / 9683 / 10328 | 13744 (09-22) |
| vggt-1b | 518² | 293.6 | 235.9 / 179.6 / 182.5 | 207.1 / 200.5 / 203.9 | 12726 / 13341 / — | 12738 (09-22) |
| dust3r | 512² | 132.9 | 89.7 / 77.8 / 79.5 | 78.5 / 76.8 / 81.1 | 4186 / 4117 / 4170 | 5559 (09-23) |

CUDA/Vulkan: 10 repeats, 3 warm-up (2026-11-27; mapanything 2026-11-28). CPU: 3
repeats, 1 warm-up, re-measured 2026-11-28 on the dequant-staged binary under
shared desktop load (f16 weights are unchanged by the fix, so its column only
shows the session noise: dust3r −12%, pi3 −7%, pi4 −5%, the rest within 3%).
mapanything was re-measured on all three backends on 2026-11-28 when its q5_K
tier was added: its f16 control reads CUDA 206.8 ms vs 184.0 (+12%), Vulkan
195.9 vs 159.3 (+23%) and CPU 11473 vs 11084 (+4%) — a heavier shared-load
session than the fleet rows, so compare its tiers with each other
(q5_K is +2.8% / +3.7% / +2.3% slower than q8_0 on CUDA / Vulkan / CPU),
not with the other models' rows. vggt-1b keeps its CUDA/Vulkan K column as
the record of its retired q5_K tier; its CPU K cell was not re-run. The torch
CPU column keeps the 2026-09-22/23 exclusive measurements. Raw JSONs: the
`latency_<stem>_*.json` / `bench_torch_*.json` files in each
`benchmarks/results/<model>/`.

Prior-mode (default all-priors) latency was measured 2026-12-21 on the current
multimodal GGUFs (S=2 518², 10 repeats / 3 warm-up; full table in §1.2b):
mapanything CUDA 264.2 / 152.2 / 157.3 ms (f16/q8_0/q5_K) and Vulkan 183.4 /
176.8 / 187.1 ms; pi3x CUDA 407.2 / 238.0 / 247.7 ms and Vulkan 716.0 /
721.6 / 771.0 ms (F32-accuracy shader profile required for the depth branch).
Same-session images-only controls: mapanything CUDA 250.2 / 132.2 / 132.2,
Vulkan 179.3 / 149.6 / 162.5; pi3x CUDA 316.0 / 208.8 / 215.4, Vulkan 254.1 /
240.2 / 251.3 ms. Raw JSONs:
`benchmarks/results/fleet/latency_{mapanything,pi3x}_518x518x2_{all_priors,images_only_1221}_{CUDA0,Vulkan0}.json`.

How to read the four fleet charts:

- **Accuracy vs CUDA latency** (six panels, one per metric; x = CUDA P50 latency on a log axis; y = TDX-style ETH3D multi-view default-arm accuracy, 2/4/8/16 views, 50 sets; dust3r is pair-wise and has no multi-view point). For mapanything / pi3x x uses the measured C++ all-priors latency (§1.2b); other models use the images-only same-shape latency. A filled dot is the f16 tier (the accuracy tier; its weights are staged as F32 at load), the ring of the same colour is the model's shipped K tier (q8_0 for pi4 and vggt-1b), and the line joins the two tiers of one model. A short line = a quantization-robust model; the line always points right or stays flat because q8_0/K runs quantized GEMM while f16 runs F32 math. When the ring sits around the dot the two tiers are equally fast — that is pi4 (171.5 -> 171.0 ms: its sparse refiner is dtype-independent, so quantization only shrinks the file), and it is why pi4 looks like a single point at first glance. Left-and-down (left-and-up for AUC@5) is better.
- **Speedup vs torch** (left: official torch fp32 CUDA P50 divided by the cpp tier, log axis, dashed line = parity; right: absolute CPU P50 in seconds). Above 1.0 the cpp runtime is faster than the official implementation on the same shape and GPU. The right panel has no torch bars because the torch CPU baseline was measured only for some models.
- **Size vs accuracy** (GGUF size vs multi-view depth / ATE / metric scale). Every model's f16 -> q8_0 -> K tier is one polyline (two points for pi4 and vggt-1b: their q6_K / q5_K tiers were measured and retired, see the notes in `fleet_summary.md`); a flat line is a quantization-robust model, the horizontal extent is what quantization buys in download size. The metric-scale panel is meaningful only for pi4 / pi3x / mapanything; the other four have no metric head, so their scale is arbitrary.
- **Multi-view views vs metrics** (f16 accuracy across the 2 / 4 / 8 / 16-view sweep, 50 sets, equal weight per view count; each view count draws its own random walk, not nested prefixes): solid = default arm (mapanything / pi3x all available official priors, C++ native; other models images-only); dotted = images-only ablation for mapanything / pi3x. All-priors curves: mapanything AUC@5 100.0 → 99.7 → 97.7 → 95.6, pi3x 87.7 → 89.2 → 87.9 → 89.3. On the images-only ablation omega / pi4 / pi3x hold or improve at 4+ views; mapanything's low images-only accuracy and its curve are checkpoint/set-difficulty behaviour (AUC@5 56.9 → 61.5 → 56.5 → 46.5; official PyTorch reproduces all 50 sets; paired 33-walk nested-prefix controls show pointmaps 0.0583 → 0.0561 / depth 0.0490 → 0.0505 flat while AUC@5 56.4 → 51.7 and ATE 0.0160 → 0.0283 — `benchmarks/results/fleet/README.md`).

### 1.2 Cross-model ranking (cpp f16, TDX-style ETH3D multi-view default arm, 2/4/8/16 views, 2026-12-21)

Bold = best in the column. The default arm feeds mapanything / pi3x ALL
available official ETH3D GT priors natively in C++ (oracle priors, explicitly
labelled); the other five models are images-only (no prior input path). The
metric-scale column excludes the four non-metric models (omega, pi3, vggt-1b,
dust3r: no metric head, scale arbitrary shown as n/a; multi-view proxy numbers
are in `fleet_summary.md`). Dust3r is pair-wise (S=2 only) and has no
multi-view accuracy point. Images-only same-input ablation: §1.2b.

| Model | pointmaps↓ | depth↓ | ATE↓ | AUC@5↑ | rot°↓ | metric scale↓ | K tier | K vs f16: pointmaps / ATE / AUC@5 |
|---|---|---|---|---|---|---|---|---|
| vggt-omega | **0.0252** | **0.0165** | 0.0075 | 82.7 | 0.62 | n/a | q6_K | +5.9% / +17.3% / -4.6 pt |
| pi4 | 0.0302 | 0.0230 | 0.0102 | 76.6 | 0.78 | 0.202 | q8_0 | -0.3% / -1.0% / 0.0 pt |
| pi3x (all priors, oracle) | **0.0117** | **0.0062** | **0.0043** | 88.5 | 0.41 | 0.216 | q6_K | +9.4% / +16.3% / -1.93 pt |
| mapanything (all priors, oracle) | 0.0489 | 0.0433 | 0.0092 | **98.3** | **0.24** | **0.036** | q5_K | +0.1% / -4.4% / -0.54 pt |
| pi3 | 0.0558 | 0.0448 | 0.0290 | 61.8 | 1.02 | n/a | q5_K | 0.0% / -8.3% / -3.1 pt |
| vggt-1b | 0.0436 | 0.0365 | 0.0196 | 61.0 | 1.29 | n/a | q8_0 | +0.9% / +2.0% / -0.6 pt |
| dust3r | — (pairwise) | — | — | — | — | n/a | q6_K | pairwise: see §1.2a |

Reading of the multi-view accuracy table:

- **vggt-omega leads every accuracy metric on the images-only same-input
  ablation** — the second-best images-only model (pi4) is 20% higher on
  pointmaps, 39% higher on depth, its ATE is 0.0075 vs the next 0.0102, and its
  AUC@5 is 82.7 vs pi4's 76.6.
- **pi4 is second on images-only geometry** (pointmaps 0.0302, depth 0.0230,
  ATE 0.0102, AUC@5 76.6) and second on metric scale (0.202), at 2.3x omega's
  CUDA latency; the gap to omega is the price of the sparse refiner + tracking
  path, not of accuracy.
- **pi3x (all priors, oracle) is the best dense geometry** on the default arm:
  pointmaps 0.0117, depth 0.0062, ATE 0.0043, AUC@5 88.5, rot 0.41°, metric
  scale 0.216. Its images-only ablation is pointmaps 0.0354 / depth 0.0290 /
  ATE 0.0152 / AUC@5 71.3; paired per-set wins all-priors over images-only:
  pointmaps 49/50, depth 50/50, ATE 43/50, AUC@5 32/50 (§1.2b).
- **mapanything (all priors, oracle) leads AUC@5 98.3, ATE 0.0092, rot 0.24°
  and metric scale 0.036** — the unified multimodal architecture fed rays +
  depth_along_ray + camera poses + metric scale. Its images-only ablation is
  the weakest of the top-4 (pointmaps 0.0560, depth 0.0458, ATE 0.0235,
  AUC@5 55.4) — checkpoint behaviour on images alone, reproduced by official
  PyTorch, not a harness/ray-embedding bug; paired nested-prefix walks (33
  walks, same frames/order) keep images-only pointmaps/depth flat or improving
  from 2 to 16 views while AUC@5 56.4 → 51.7 and ATE 0.0160 → 0.0283 — most of
  the independent-walk images-only drop is set difficulty
  (`results/fleet/mapanything_rootcause.json`, `results/fleet/README.md`).
- **vggt-1b** is fourth on images-only geometry (pointmaps 0.0436, depth
  0.0365, ATE 0.0196) with AUC@5 61.0; **pi3** ties mapanything's images-only
  dense geometry (0.0558 / 0.0448) with a better AUC@5 (61.8) but the worst
  ATE (0.0290) of the N-view models; **dust3r** is pair-wise and excluded from
  this ranking.
- **K tier vs f16**: pointmaps move -0.3%..+9.4% (largest on pi3x all-priors
  q6_K); AUC@5 moves -4.6..0.0 points on images-only models; pi3x all-priors
  q6_K moves -1.93 pt and mapanything q5_K -0.54 pt. pi3's q5_K reads *better*
  than its f16 on ATE (-8.3%) but worse on AUC@5 (-3.1 pt) — the sign flips
  across metrics on a 50-set protocol, so the K tier is a size/speed tier, not
  an accuracy upgrade.

### 1.2b Multimodal geometric priors — C++ native default arm (oracle prior, 2026-12-21)

MapAnything and Pi3X are multimodal unified architectures whose official
forwards accept optional geometric conditions; vggt-omega / pi4 / pi3 /
vggt-1b / pair-wise dust3r have no prior input path. The default fleet arm
feeds ALL available official ETH3D GT priors natively in C++:

| Model | Default inputs (official ETH3D forward keys) | Official geometric encoders |
|---|---|---|
| mapanything | `ray_directions_cam`, `depth_along_ray`, `camera_pose_quats/trans`, `is_metric_scale=true` | `ray_dirs_encoder` (18), `depth_encoder` (18), `cam_rot`/`cam_trans`/`depth_scale`/`cam_trans_scale_encoder`, `fusion_norm_layer` |
| pi3x | `camera_intrinsics` (pixel K), `depthmap` z-depth (official `depths`), `camera_pose` 4x4 c2w | `ray_embed` (2), `depth_encoder` (343), `depth_emb`, `pose_inject_blk` (90) |

C++ integration (2026-12-21):

- Converters keep all geometric-encoder tensors: mapanything 896 tensors
  (`ray_dirs_encoder.*`, `depth_encoder.*`, the four global encoders,
  `fusion_norm_layer.*`); pi3x 2289 tensors (`ray_embed.*`,
  `depth_encoder.*`, `depth_emb`, `pose_inject_blk.*`).
- `RuntimeOptions::geom_priors` bits (`rays=1`, `depth=2`, `poses=4`) select
  the graph branches; 0 keeps the images-only graph (bit-identical to the
  previous images-only path). CLI: `--rays/--intrinsics/--depth/--depth-z/
  --poses/--pose-quats/--pose-trans/--is-metric-scale/--ignore-depth-scale/
  --ignore-pose-scale` plus the same keys as `key=value` tokens on
  `--bin-list`/`--serve` lines. C ABI v5: `mapggml_prior_inputs` (+
  `moge` options pointer), `mapggml_run_frames_priors`,
  `mapggml_run_images_priors` + result extras (v2 introduced the prior entry
  points; v3 added MoGe `fov_x_deg`; v4 added `mapggml_result.normal` and
  optional `return_per_step` per-step fields for MoGe-3; v5 adds
  `mapggml_moge_infer_options` and the MoGe resolution/num-tokens image-grid
  setters).
- Official output contract: `.ray_directions.bin` (unit rays),
  `.depth_along_ray.bin` (metric), `.depth_z.bin`, `.intrinsics.bin`
  (mapanything recovered pixel K), `.non_ambiguous_mask.bin` (>0.5) /
  `.non_ambiguous_mask_logits.bin`; mapanything `.local_points.bin` is the
  metric `pts3d_cam = ray_directions * depth_along_ray`, `.depth.bin` =
  camera-z, `.conf.bin` = 1+exp, `.mask.bin` = sigmoid probability,
  `.scale.bin` = exp. Pi3X `depths` are z-depth maps (`depthmap`), NOT
  `depth_along_ray`, and its `rays` output is the model ray head.
- Vulkan pi3x depth prior automatically runs the F32-accuracy shader profile
  (`BackendOptions::vulkan_f32_accuracy`; CLI enables it for pi3x depth
  priors, C API rejects `f32_accuracy=0`, BackendOptions defaults true): the
  official DINOv2 depth backbone's deep residuals reach ~5e3 and the Vulkan
  fp16 shader profile diverges catastrophically (prior gate med_rel ~0.95
  before the fix; ~6e-4 after).
- MapAnything S=16 f16 all-priors graph: DPT 3x3 conv im2col chunks along the
  batch axis when a single im2col would exceed 4 GiB (pool 15068.7 -> 7812.1
  MiB; per-view outputs bit-identical to non-chunked).
- Two-sided prior gate: `scripts/test_multimodal_parity.py` — **18/18 PASS**
  (mapanything f16/q8_0/q5_K and pi3x f16/q8_0/q6_K x CPU/CUDA/Vulkan;
  official PyTorch reference on identical ETH3D frames/prior files; log
  `benchmarks/results/fleet/multimodal_parity_2026-12-21.txt`). The
  images-only gate matrix was re-run on the multimodal GGUFs.

Final 50-set means (views 2/4/8/16, equal weight, 518x336; oracle prior,
explicitly labelled, not same-input):

| Model | arm | pointmaps↓ | z_depth↓ | ATE↓ | AUC@5↑ | rot°↓ | ray°↓ | metric_scale↓ |
|---|---|---|---|---|---|---|---|---|
| mapanything | C++ f16 all priors (default) | 0.0489 | 0.0433 | 0.0092 | **98.3** | **0.236** | 0.243 | **0.0357** |
| mapanything | C++ q5_K all priors | 0.0489 | 0.0435 | **0.0088** | 97.7 | 0.290 | 0.244 | 0.0356 |
| mapanything | official torch all priors | 0.0489 | 0.0433 | 0.0093 | 98.3 | 0.236 | 0.243 | 0.0366 |
| mapanything | C++ f16 images-only ablation | 0.0560 | 0.0458 | 0.0235 | 55.4 | 1.267 | 0.928 | 0.1631 |
| mapanything | official torch images-only | 0.0561 | 0.0459 | 0.0236 | 55.4 | 1.271 | 0.931 | 0.1635 |
| pi3x | C++ f16 all priors (default) | **0.0117** | **0.0062** | **0.0043** | 88.5 | 0.407 | 0.245 | 0.2165 |
| pi3x | C++ q6_K all priors | 0.0128 | 0.0064 | 0.0050 | 86.6 | 0.481 | 0.248 | 0.2187 |
| pi3x | official torch all priors | 0.0115 | 0.0062 | 0.0043 | **88.6** | 0.409 | 0.242 | **0.2158** |
| pi3x | C++ f16 images-only ablation | 0.0354 | 0.0290 | 0.0152 | 71.3 | 0.716 | 0.656 | 0.2567 |
| pi3x | official torch images-only | 0.0356 | 0.0291 | 0.0151 | 71.7 | 0.716 | 0.653 | 0.2569 |

C++ f16 all-priors vs official torch all-priors final relative differences:
mapanything pointmaps 0.01%, depth 0.04%, ATE 0.95%, AUC@5 0.001%, rot 0.08%,
ray 0.002%, metric scale 2.5% (0.03565 vs 0.03659); pi3x pointmaps 1.9%,
depth 0.7%, ATE 0.9%, AUC@5 0.05%, rot 0.47%, ray 1.3%, metric scale 0.3%.
Per-view AUC@5 (2 → 4 → 8 → 16): C++ vs torch all-priors mapanything
100.0 → 99.7 → 97.7 → 95.6 vs 100.0 → 99.7 → 97.7 → 95.5; pi3x
87.7 → 89.2 → 87.9 → 89.3 vs 87.7 → 89.5 → 87.6 → 89.4. Paired per-set wins
(all-priors better than images-only, same 50 sets): C++ mapanything AUC@5
49/50, ATE 35/50, pointmaps 23/50, depth 21/50 (official torch
49/36/22/21); C++ pi3x pointmaps 49/50, depth 50/50, ATE 43/50, AUC@5 32/50
(official torch 49/50/41/31).

Per-view sweep (C++ f16 all-priors; AUC@5 | ATE RMSE | pointmaps AbsRel):
mapanything 100.0 → 99.7 → 97.7 → 95.6 | 0.0077 → 0.0096 → 0.0107 → 0.0088 |
0.0480 → 0.0487 → 0.0516 → 0.0473; pi3x 87.7 → 89.2 → 87.9 → 89.3 |
0.0024 → 0.0038 → 0.0053 → 0.0059 | 0.0100 → 0.0114 → 0.0119 → 0.0136.
Images-only ablation curves: mapanything 56.9 → 61.5 → 56.5 → 46.8 |
0.0066 → 0.0199 → 0.0288 → 0.0387 | 0.0497 → 0.0549 → 0.0580 → 0.0616;
pi3x 67.7 → 77.2 → 69.6 → 70.6 | 0.0119 → 0.0153 → 0.0154 → 0.0184 |
0.0384 → 0.0365 → 0.0304 → 0.0364.

Prior-mode latency (S=2 518² square, 10 repeats / 3 warm-up, 2026-12-21 shared
session, current GGUFs; ms P50 f16 / q8_0 / K):

| Model | arm | CUDA | Vulkan |
|---|---|---|---|
| mapanything | images-only same session | 250.2 / 132.2 / 132.2 | 179.3 / 149.6 / 162.5 |
| mapanything | all priors (default) | 264.2 / 152.2 / 157.3 | 183.4 / 176.8 / 187.1 |
| pi3x | images-only same session | 316.0 / 208.8 / 215.4 | 254.1 / 240.2 / 251.3 |
| pi3x | all priors (default) | 407.2 / 238.0 / 247.7 | 716.0 / 721.6 / 771.0 |

Pi3X Vulkan prior-mode runs the F32-accuracy shader profile (hence the larger
delta); absolute ms are from one shared-load session and are not comparable
across sessions (the historical cross-model speed table §1.1 stays the
images-only baseline snapshot). Raw latency JSONs:
`benchmarks/results/fleet/latency_{mapanything,pi3x}_518x518x2_{all_priors,images_only_1221}_{CUDA0,Vulkan0}.json`.

Raw accuracy JSONs: default C++
`benchmarks/results/fleet/multiview/{mapanything,pi3x}_{f16,q5_K|q6_K}_all_priors.json`;
images-only ablation `benchmarks/results/fleet/multiview/{mapanything,pi3x}_{f16,q5_K|q6_K}.json`;
official PyTorch `benchmarks/results/fleet/multiview_torch_{mapanything,pi3x}{,_all}.json`.
The legacy GT-intrinsics-only arms
(`multiview_torch_{mapanything,pi3x}_intrinsics.json`) are retained as
superseded calibration-only evidence. Full protocol/controls:
[benchmarks/results/fleet/README.md](../benchmarks/results/fleet/README.md).

### 1.2a Legacy 130-set 2-view official protocol (C++<->torch parity, NOT the accuracy ranking)

This is the official MapAnything ETH3D slice at `num_views=2` (130 sets, seed
777, Wx336, 2026-11-27; the protocol the gates and per-model parity tables
use). It is the C++<->torch parity evidence: cpp f16 vs official torch f32 is
within 0.0%..3.6% on pointmaps / depth / ATE for all seven models (pi3's cpp
column is 3.6% *better* than its torch column — protocol trajectory noise,
not a porting gain).

| Model | pointmaps↓ | depth↓ | ATE↓ | AUC@5↑ | rot°↓ | metric scale↓ | K tier | K vs f16: pointmaps / ATE / AUC@5 |
|---|---|---|---|---|---|---|---|---|
| vggt-omega | **0.0301** | **0.0209** | **0.0066** | **78.3** | **0.66** | n/a | q6_K | +0.6% / -0.8% / -0.92 pt |
| pi4 | 0.0481 | 0.0368 | 0.0118 | 63.7 | 1.35 | 0.208 | q8_0 | -0.5% / -0.5% / +0.15 pt |
| pi3x | 0.0535 | 0.0369 | 0.0163 | 66.5 | 2.16 | 0.251 | q6_K | +0.3% / -0.4% / -0.62 pt |
| mapanything | 0.0552 | 0.0469 | 0.0124 | 57.5 | 0.92 | **0.161** | q5_K | +1.2% / +1.4% / -1.85 pt |
| pi3 | 0.0695 | 0.0507 | 0.0184 | 52.5 | 1.34 | n/a | q5_K | -5.1% / -15.4% / -2.00 pt |
| vggt-1b | 0.0716 | 0.0509 | 0.0234 | 63.7 | 2.24 | n/a | q8_0 | +1.7% / +2.9% / -0.62 pt |
| dust3r | 0.1009 | 0.1033 | 0.0510 | 7.4 | 2.75 | n/a | q6_K | +0.3% / -0.5% / +0.62 pt |

The torch-vs-cpp two-sided tables stay in `results/<model>/bench_official_eth3d*.md`
and every model card §3; `benchmarks/charts/fleet/fleet_summary.md` carries the
same parity table next to the multi-view ranking.

### 1.3 Cross-model speed and size (same sessions as §1.1)

| Model | shape | torch fp32 CUDA | CUDA f16 → K tier | Vulkan f16 → K tier | CPU f16 → K tier (q8_0 if none) | CUDA speedup f16 / K | Vulkan speedup f16 / K | GGUF f16 / q8_0 / K (GB) |
|---|---|---|---|---|---|---|---|---|
| vggt-omega | 512x512 | 64.9 ms | 111.5 → 78.6 ms | 96.2 → 96.0 ms | 7.1 → 7.3 s | 0.58x / 0.82x | 0.67x / 0.68x | 2.29 / 1.32 / 1.05 |
| pi4 | 512x512 | 183.7 ms | 171.5 → 171.0 ms | 189.9 → 187.7 ms | 14.6 → 14.8 s | 1.07x / 1.07x | 0.97x / 0.98x | 1.24 / 0.89 / 0.89 |
| pi3x | 518x518 | 290.9 ms | 265.5 → 216.4 ms | 255.3 → 256.3 ms | 13.1 → 12.8 s | 1.10x / 1.34x | 1.14x / 1.13x | 2.78 / 1.53 / 1.20 |
| mapanything | 518x518 | 247.8 ms | 206.8 → 133.7 ms | 195.9 → 198.2 ms | 11.5 → 11.8 s | 1.20x / 1.85x | 1.26x / 1.25x | 2.64 / 1.58 / 1.15 |
| pi3 | 518x518 | 238.4 ms | 175.6 → 119.4 ms | 122.9 → 123.4 ms | 9.1 → 10.3 s | 1.36x / 2.00x | 1.94x / 1.93x | 1.92 / 1.03 / 0.67 |
| vggt-1b | 518x518 | 293.6 ms | 235.9 → 179.6 ms | 207.1 → 200.5 ms | 12.7 → 13.3 s | 1.24x / 1.64x | 1.42x / 1.46x | 2.54 / 1.50 / 1.50 |
| dust3r | 512x512 | 132.9 ms | 89.7 → 79.5 ms | 78.5 → 81.1 ms | 4.2 → 4.2 s | 1.48x / 1.67x | 1.69x / 1.64x | 1.23 / 0.73 / 0.60 |

Reading of the speed table (shared desktop load present; mapanything's CUDA/Vulkan row is its heavier 2026-11-28 session):

- **CUDA, q8_0 / K vs f16**: quantized GEMM cuts latency by 37% (mapanything: 207 -> 130 ms) down to 0.3% (pi4 — its sparse refiner is dtype-independent); the K tier adds +0.0%..+6.2% over q8_0 on CUDA, so q8_0 stays the fastest tier and K is the size tier.
- **vs the official torch fp32 CUDA baseline**: pi3 leads (2.00x CUDA / 1.93x Vulkan), then mapanything (1.85x), dust3r (1.67x), vggt-1b (1.64x), pi3x (1.34x), pi4 (1.07x). **vggt-omega is the only model slower than its own baseline** (0.82x on q6_K, 0.88x on q8_0; 0.58x on f16) because the official VGGT-Omega kernel is already heavily tuned; it is still the fastest row of the fleet in absolute CUDA ms (q8_0 74 ms, q6_K 79 ms — 0.88x of a 65 ms baseline; the ratio, not the latency, is what trails), with dust3r second (78 ms q8_0).
- **Vulkan**: pi3 still leads (1.93x) and omega still trails (0.68x) — range 0.68x-1.93x — but the middle reorders: dust3r 1.64x and vggt-1b 1.46x overtake mapanything (1.25x, its heavier 11-28 session) and pi3x (1.13x), which were ahead of them on CUDA; pi4 (0.98x) sits at parity, omega is the only model clearly below it.
- **CPU is a different league and a different order**: dust3r 4.1 s and omega 7.4 s lead, pi4 is last (14.8 s). Quantization does **not** buy CPU speed on this machine — q8_0 vs f16 ranges -3.6%..+5.9% (ggml-cpu dequantizes on the fly); on CPU the quant tiers are a download-size choice only.
- **Size**: q8_0 is 45%-72% of the f16 file (28%-55% smaller; pi4 the least: its 122M non-Linear parameters stay F32 in every tier); the K tier trims a further 17%-35% off q8_0 for the five models that ship one.

## 2. Quick selection

| Your scenario | Pick | Why |
|---|---|---|
| Accuracy first, any GPU (images-only) | **omega-512-f16** | best accuracy in the fleet on every images-only multi-view metric; 2.29 GB |
| Best value / accuracy near f16 at half the size | **512-q8_0** | 1.32 GB, fastest omega tier (74 ms CUDA) |
| ~1 GB, accuracy tier below q8_0 | **512-q6_K** | 1.05 GB; 130-set parity depth AbsRel 0.02084 vs torch 0.02087, ATE 0.00655 vs 0.00657 (multi-view q6_K AUC@5 78.1 vs f16 82.7) |
| Smallest metric-scale model | **pi4-q8_0** | 0.89 GB, metric scale 0.208 (parity) / 0.202 (multi-view), 171 ms CUDA (1.07x torch) |
| Best metric scale + rays/masks | **mapanything-q8_0** | default all-priors arm: AUC@5 98.3 / ATE 0.0092 / metric_scale 0.036 (best real metric head; oracle priors); images-only ablation metric_scale 0.163 / AUC@5 55.4; 130 ms CUDA images-only (1.91x torch); 1.58 GB |
| mapanything size tier | **mapanything-q5_K** | 1.15 GB (73% of q8_0 / 44% of f16); all-priors AUC@5 97.7 vs f16 98.3, metric_scale 0.0356 vs 0.0357; images-only multi-view AUC@5 53.7 vs f16 55.4 |
| Smallest GGUF / fastest CPU | **moge2-q8_0** | 0.41 GB (smallest shipped file), CPU 1.22 s vs 1.58 s torch = 1.30x (matched 2026-12-15 session); then **moge3-q8_0** 0.47 GB / 5.2 s CPU with the 3-step refiner (2026-12-22), **dust3r-q6_K** 0.60 GB / 4.17 s (fleet 11-28) — moge2/moge3 are monocular (batch S>=1 supported; single images are the primary use) |
| Fastest absolute CUDA latency | **omega-q8_0** (74.1 ms, and the most accurate model) then **dust3r-q8_0** (77.8 ms) / **pi3-q8_0** (115.5 ms, fastest N-view after omega) | see §1.3 (monocular moge2 is faster — 31.5 ms CUDA q8_0 — though primarily evaluated as S=1) |
| Single-image metric depth / pointmap (+ normals) | **moge2-q8_0** / **moge3-q8_0** | monocular (S>=1 supported): 0.41 / 0.47 GB; CUDA 31.5 / 89.0 ms p50 (moge3 = 3-step Sparse3DUNet refiner, 2026-12-22), CPU 1.22 / 5.45 s; moge3 adds `.normal.bin` and the 3-step sparse refiner (1.55x faster than official torch 3-step on CUDA) |
| Reproduce the paper's 416 numbers | **416-reproduce-f16** | official reproduction ckpt |
| Low-res inputs / text-alignment research | **256-text-f16** | 256-resolution ckpt (C++ builds the TextAlignmentHead branch and emits `.text_embedding.bin`) |
| Two-view pointmaps / family-ancestor research | **dust3r-f16** | pair-wise (S=2), no pose head, most quant-robust |
| No GPU | **moge2-q8_0** (1.22 s), then dust3r-q8_0 / q6_K (4.12 / 4.17 s), then **moge3-q8_0** (5.45 s with 3-step refiner) | fastest CPU tiers — moge2/moge3 are monocular (batch S>=1 supported); dust3r is the smallest multi-view option |

## 3. The model cards

### 3.1 vggt-omega-1b-512 (flagship, default)

- **ckpt**: `pytorch/vggt-omega/vggt_omega_1b_512.pt` (official
  facebook/VGGT-Omega release)
- **Default inference resolution**: 512 (balanced mode adapts the token
  budget to each input's aspect ratio)
- **Outputs**: camera pose_enc (`.pose.bin`, Sx9 trans|quat|fov), depth,
  depth_conf
- **Use cases**: general scene reconstruction (indoor/outdoor, 2-100 views),
  depth estimation, camera pose estimation
- **GGUF** (measured file sizes): f16 2.29 GB / q8_0 1.32 GB / q6_K 1.05 GB
- **Multi-view accuracy** (TDX-style ETH3D, 2/4/8/16 views, 50 sets, 2026-12-17; f16 / q6_K): pointmaps 0.0252 / 0.0267, depth 0.0165 / 0.0166, ATE 0.0075 / 0.0088, AUC@5 82.7 / 78.1, rot 0.618 / 0.832°, metric scale 0.7694 / 0.7686 (proxy). Per-view f16 AUC@5: 83.1 → 88.2 → 80.3 → 79.0.
- **Official 130-set 2-view parity protocol** (ETH3D, 130 sets, 512x336, 2 views):

| Metric | PyTorch f32 | f16 | q8_0 | q6_K | Official ref* |
|---|---|---|---|---|---|
| Pose AUC@5 up (x100) | 78.15 | **78.31** | 77.54 | 77.38 | 79.53 |
| Pose ATE RMSE down | 0.00657 | 0.00661 | 0.00661 | **0.00655** | 0.00999 |
| Depth AbsRel down | 0.02087 | 0.02088 | 0.02109 | **0.02084** | 0.0204 |
| Point AbsRel down | 0.03018 | **0.03014** | 0.03055 | 0.03031 | 0.0263 |
| Rotation error (deg) | 0.682 | **0.660** | 0.693 | 0.766 | — |
| Metric scale AbsRel | 0.7616 | 0.7617 | 0.7618 | 0.7613 | — |

\* Official reproduction.md (retrained ckpt, 2-100 views); slightly wider
protocol, order-of-magnitude reference only.

Per-backend f16 (cpp-only): CPU
[`_cpu.md`](../benchmarks/results/vggt-omega/bench_official_eth3d_cpu.md),
Vulkan
[`_vulkan.md`](../benchmarks/results/vggt-omega/bench_official_eth3d_vulkan.md):
AUC@5 78.46 (CPU) / 78.77 (Vulkan), ATE 0.006619 / 0.006612, depth AbsRel
0.020847 / 0.020843, point AbsRel 0.030139 / 0.030093, rotation
0.682 / 0.654 deg — tracking the CUDA f16 column (78.31 / 0.00661 /
0.02088 / 0.03014 / 0.660).
The 416-reproduce and 256-text variants:
[`eval_eth3d_matrix.md`](../benchmarks/results/eval_eth3d_matrix.md)
(13-set matrix, re-run 2026-11-27).

- **Gate** (2026-11-28, 9/9 PASS): f16 pose_enc med_rel 0.00012 (CPU) /
  0.00042 (CUDA) / 0.00154 (Vulkan), depth 0.00069 / 0.00314 / 0.00416;
  q8_0 CPU depth 0.00544 (threshold 0.015 — the same cell read 0.01707 and
  FAILed on 2026-11-27 before the CPU encoder dequant-staging fix, §4);
  q6_K CPU depth 0.02623 (threshold 0.035).
- **Speed** (512x512x2, steady-state pure inference, RTX 4090, 2026-11-27
  same session, desktop load present; CPU column re-measured 2026-11-28 under
  shared desktop load):

| Format | torch fp32 | f16 | q8_0 | q6_K |
|---|---|---|---|---|
| CUDA | 64.9ms | 111.5 (0.58x) | **74.1 (0.88x)** | 78.6 (0.83x) |
| Vulkan | — | **96.2** | 92.0 | 96.0 |
| CPU | — | **7087** | 7371 | 7265 |

omega is the one model whose official torch baseline is still faster than
the port (its 24-block backbone with 1029 tokens/frame is a strong
baseline); optimization history 255.7 -> ~90 ms:
[`benchmarks/RESULTS.md`](../benchmarks/RESULTS.md) §2.1/§4.5.

![omega latency](../benchmarks/charts/vggt-omega/e2e_latency_bar.png)

![omega quant pareto](../benchmarks/charts/vggt-omega/quant_pareto_3d.png)

![omega parity](../benchmarks/charts/vggt-omega/parity_scatter.png)

![omega pose heatmap](../benchmarks/charts/vggt-omega/pose_error_heatmap.png)

- **Real-scene reconstruction** (courtyard, window [5,0], 512x336):

| metric | torch | f16 | q8_0 | q6_K |
|---|---|---|---|---|
| depth AbsRel | 0.009374 | 0.009167 | 0.009153 | 0.009284 |
| depth RMSE | 0.015645 | 0.015525 | 0.015481 | 0.015493 |
| chamfer | 0.010293 | 0.010348 | 0.009704 | 0.010437 |
| F-score | 0.983494 | 0.983562 | 0.983536 | 0.983585 |

Depth scale-aligned to GT (avg_dis protocol). f16 is within 2.2% of torch on
the largest relative gap (AbsRel); q8_0 / q6_K stay within 7.1% / 3.6% of
torch on all nine depth / cloud metrics (largest gap: q8_0 completeness
0.014087 vs 0.015151) ([full table](../benchmarks/charts/vggt-omega/recon_comparison.md)).

![omega recon depth](../benchmarks/charts/vggt-omega/recon_depth_comparison.png)

![omega recon pointcloud](../benchmarks/charts/vggt-omega/recon_pointcloud_comparison.png)

![omega recon metrics](../benchmarks/charts/vggt-omega/recon_metrics_comparison.png)

### 3.2 vggt-omega-1b-416-reproduce (paper reproduction)

- **ckpt**: `pytorch/vggt-omega/vggt_omega_1b_416_reproduce.pt`
- **Default resolution**: 416
- **Use case**: reproducing the official paper/tech-report evaluation numbers
  (this is the ckpt behind reproduction.md)
- **GGUF**: f16 2.29 GB / q8_0 1.32 GB / q6_K 1.05 GB
- **Official protocol** (13-set matrix, 2026-11-27):
  [`eval_eth3d_matrix.md`](../benchmarks/results/eval_eth3d_matrix.md);
  accuracy families match PyTorch.

### 3.3 vggt-omega-1b-256-text (low-res + alignment head)

- **ckpt**: `pytorch/vggt-omega/vggt_omega_1b_256_text.pt`
- **Default resolution**: 256
- **Use cases**: low-resolution inputs, VRAM-constrained devices,
  text-alignment research
- **Note**: since 2026-09-24 the C++ graph implements the official
  TextAlignmentHead (enabled by the GGUF `vggt.enable_text_alignment`
  flag): the language-aligned embedding is emitted as
  `.text_embedding.bin` (2048-dim, L2-normalized). Gate: 256-text f16
  PASS with **text cosine = 1.000000** vs the official torch head
  (see [`benchmarks/results/gate_matrix.md`](../benchmarks/results/gate_matrix.md))
- **GGUF**: f16 2.70 GB / q8_0 1.54 GB / q6_K 1.22 GB (the text head adds
  ~0.4 GB of f32 extras over the 512 variant)
- **Official protocol** (13-set matrix, 2026-11-27):
  [`eval_eth3d_matrix.md`](../benchmarks/results/eval_eth3d_matrix.md)

### 3.4 vggt-1b (official VGGT-1B)

- **ckpt**: `pytorch/vggt1b/model.pt` (official facebook/VGGT-1B)
- **Default resolution**: 518 (patch 14)
- **Outputs**: camera pose, depth, depth_conf and a dedicated **world
  pointmap + conf** (`.points.bin` / `.points_conf.bin`)
- **Use cases**: N-view reconstruction with the classic VGGT heads
- **GGUF**: f16 2.54 GB / q8_0 1.50 GB (q5_K 1.09 GB retired 2026-11-28 —
  see below)
- **Gate** (2026-11-28, 6/6 PASS on f16/q8_0): f16 pose_enc med_rel
  0.00001-0.00026, depth 0.00027-0.00791 across the three backends; q8_0
  pose_enc 0.00026-0.00083, depth 0.01852 (CPU, threshold 0.022 — the tightest
  margin in the fleet) / 0.01561 / 0.01458.
- **Multi-view accuracy** (TDX-style ETH3D, 2/4/8/16 views, 50 sets, 2026-12-17; f16 / q8_0): pointmaps 0.0436 / 0.0440, depth 0.0365 / 0.0370, ATE 0.0196 / 0.0200, AUC@5 61.0 / 60.4, rot 1.288 / 1.309°, metric scale 0.7856 / 0.7858 (proxy). Per-view f16 AUC@5: 63.1 → 73.8 → 57.2 → 50.0.
- **Official 130-set 2-view parity protocol** (130 sets, 518x336, 2 views; re-run 2026-11-27,
  see the resolution note below):

| Metric | PyTorch f32 | f16 | q8_0 | q5_K (retired) |
|---|---|---|---|---|
| Point AbsRel down | 0.07176 | 0.07160 | 0.07285 | **0.07159** |
| Depth AbsRel down | 0.05097 | **0.05092** | 0.05124 | 0.05271 |
| Pose ATE RMSE down | 0.02351 | 0.02335 | 0.02403 | **0.02195** |
| Pose AUC@5 up (x100) | 62.92 | **63.69** | 63.08 | 62.31 |
| Rotation error (deg) | 2.300 | **2.237** | 2.320 | 2.409 |
| Metric scale AbsRel | **0.7884** | **0.7884** | **0.7884** | 0.7886 |

**q5_K was retired on 2026-11-28** (local + HuggingFace). It had been kept on
2026-10-01 for the best AUC@5 (63.7 vs q8_0 63.1); on the 2026-11-27 re-measure
its two wins are marginal — pointmaps AbsRel 0.07159, 0.02% ahead of f16, and
ATE 0.02195 — while it is the worst tier on z-depth (0.05271), AUC@5 (62.31 vs
q8_0 63.08) and rotation (2.409 vs 2.320 deg, 6% behind q8_0). A tier that is
last on three headline metrics is not shipped; the column below is the record.

Resolution note: this table uses 518x336 (vggt's native patch-14 width — the
resolution of its q8_0/q5_K tables since 2026-10-06 and of the latency bench).
The 2026-09-20 f16 table was measured at 512x336 (the bench script's default
of that day), so its torch column (point 0.06744 / depth 0.05408 / ATE
0.02076 / AUC@5 64.00) is not comparable with this edition; torch and cpp
moved together with the resolution.

- **Real-scene reconstruction** (courtyard, window [5,0], 518x336):

| metric | torch | f16 | q8_0 |
|---|---|---|---|
| depth AbsRel | 0.021174 | 0.021101 | 0.021614 |
| depth RMSE | 0.023148 | 0.023115 | 0.023571 |
| chamfer | 0.013477 | 0.013439 | 0.013609 |
| F-score | 0.974106 | 0.974197 | 0.974182 |
| pose diff vs torch (deg / mm) | — | 0.0018 / 0.2 | 0.0244 / 0.5 |

Depth = the dedicated depth head, scale-aligned to GT (avg_dis protocol);
re-run 2026-11-28 on the shipped tiers only (f16 is within 0.3% of torch on
every depth / cloud metric; the torch/f16/q8_0 cells reproduce the 2026-11-27
run to 1e-6). The retired q5_K had landed closer to GT on this one window
(AbsRel 0.01523) — a window-specific effect of its quantization noise, not a
general gain: on the 130-set parity protocol it ranks last of the three cpp
tiers on z-depth (table above). [Full table](../benchmarks/charts/vggt-1b/recon_comparison.md).

- **Speed** (518x518x2, P50; CUDA/Vulkan cpp 2026-11-27, CPU cpp 2026-11-28
  under shared desktop load, torch CPU 09-22 exclusive):

| Backend | torch fp32 | f16 | q8_0 | q5_K (retired) |
|---|---|---|---|---|
| CUDA | 293.6ms | 235.9 (1.24x) | **179.6 (1.63x)** | 182.5 (1.61x) |
| Vulkan | — | 207.1 (1.42x) | **200.5 (1.46x)** | 203.9 (1.44x) |
| CPU | 12738ms | **12726 (1.00x)** | 13341 (0.95x) | — |

![vggt1b latency](../benchmarks/charts/vggt-1b/e2e_latency_bar.png)

![vggt1b quant pareto](../benchmarks/charts/vggt-1b/quant_pareto_3d.png)

![vggt1b parity](../benchmarks/charts/vggt-1b/parity_scatter.png)

![vggt1b pose heatmap](../benchmarks/charts/vggt-1b/pose_error_heatmap.png)

![vggt1b recon depth](../benchmarks/charts/vggt-1b/recon_depth_comparison.png)

![vggt1b recon pointcloud](../benchmarks/charts/vggt-1b/recon_pointcloud_comparison.png)

![vggt1b recon metrics](../benchmarks/charts/vggt-1b/recon_metrics_comparison.png)

### 3.5 pi3

- **ckpt**: `pytorch/pi3/` (official yyfz233/Pi3, `model.safetensors`)
- **Default resolution**: 518 (patch 14)
- **Outputs**: row-major c2w 4x4 poses (`.pose.bin`), local pointmaps,
  conf, depth = local_points camera-z
- **Use cases**: N-view reconstruction with the simplified pi3 head set
- **GGUF**: f16 1.92 GB / q8_0 1.03 GB / q5_K 0.67 GB
- **Gate** (2026-11-28, 9/9 PASS): f16 pose16 0.00003-0.00034, local_points
  0.00113-0.00338; q8_0 all PASS (lp 0.00558-0.01162); q5_K pose16
  0.00429-0.00579, local_points 0.05739 (CPU) / 0.04780 / 0.05847 — the CPU
  cell passed at 0.07286 FAIL on 2026-11-27; thresholds unchanged, the root
  cause was fixed (§4). The q5_K CPU floor sits 4% under its 0.06 threshold, the
  thinnest K-tier margin in the fleet.
- **Multi-view accuracy** (TDX-style ETH3D, 2/4/8/16 views, 50 sets, 2026-12-17; f16 / q5_K): pointmaps 0.0558 / 0.0558, depth 0.0448 / 0.0411, ATE 0.0290 / 0.0266, AUC@5 61.8 / 58.7, rot 1.020 / 1.004°, metric scale 0.7348 / 0.7365 (proxy). Per-view f16 AUC@5: 58.5 → 70.0 → 56.9 → 61.9.
- **Official 130-set 2-view parity protocol** (130 sets, 518x336, 2 views):

| Metric | PyTorch f32 | f16 | q8_0 | q5_K |
|---|---|---|---|---|
| Point AbsRel down | 0.07215 | 0.06952 | 0.06968 | **0.06600** |
| Depth AbsRel down | 0.05110 | **0.05067** | 0.05178 | 0.05169 |
| Pose ATE RMSE down | 0.01916 | 0.01842 | 0.01809 | **0.01558** |
| Pose AUC@5 up (x100) | 52.46 | 52.46 | **52.77** | 50.46 |
| Rotation error (deg) | 2.020 | 1.340 | 1.273 | **1.118** |
| Metric scale AbsRel | 0.7332 | 0.7333 | 0.7335 | 0.7338 |

  Note: the 09-20 two-sided table for pi3 was measured at 518x392 while
  every other model used Wx336; the 2026-11-27 re-run uses 518x336 for the
  whole fleet, so pi3's numbers are now comparable with the rest for the
  first time (the old 392-height values: pointmaps 0.0650 / depth 0.0485 /
  ATE 0.0172).
- **Paper protocol** (13 scenes, Acc/Comp/NC + Umeyama/ICP): torch/cpp
  deltas <= 0.01 on every metric; comp_med 0.1251/0.1236 pinned to the
  paper's 0.128 —
  [`benchmarks/results/pi3/eval_pi3_paper_eth3d.md`](../benchmarks/results/pi3/eval_pi3_paper_eth3d.md)
- **Real-scene reconstruction** (courtyard, window [5,0], 518x336):

| metric | torch | f16 | q8_0 | q5_K |
|---|---|---|---|---|
| depth AbsRel | 0.013733 | 0.013639 | 0.013930 | 0.014454 |
| depth RMSE | 0.018421 | 0.018425 | 0.018614 | 0.019172 |
| chamfer | 0.010896 | 0.010806 | 0.010931 | 0.010263 |
| F-score | 0.979507 | 0.979542 | 0.979168 | 0.979332 |
| pose diff vs torch (deg / mm) | — | 0.0343 / 1.7 | 0.2038 / 5.0 | 1.3001 / 16.2 |

Depth = local_points camera-z (metric), scale-aligned to GT (avg_dis
protocol); f16 is within 1.2% of torch on every depth / cloud metric. On this
window q5_K is the tier whose pose drifts the most (1.30 deg); the 130-set
parity table shows it leading pointmaps / ATE / rotation, while the multi-view
ranking shows it losing AUC@5 (58.7 vs f16 61.8) — single-window quantization
noise, not a ranking signal
([full table](../benchmarks/charts/pi3/recon_comparison.md)).

- **Speed** (518x518x2, P50; CUDA/Vulkan cpp 2026-11-27, CPU cpp 2026-11-28
  under shared desktop load, torch CPU 09-22 exclusive):

| Backend | torch fp32 | f16 | q8_0 | q5_K |
|---|---|---|---|---|
| CUDA | 238.4ms | 175.6 (1.36x) | **115.5 (2.06x)** | 119.4 (2.00x) |
| Vulkan | — | **122.9 (1.94x)** | 119.2 (2.00x) | 123.4 (1.93x) |
| CPU | 13744ms | **9145 (1.50x)** | 9683 (1.42x) | 10328 (1.33x) |

![pi3 recon depth](../benchmarks/charts/pi3/recon_depth_comparison.png)

![pi3 recon pointcloud](../benchmarks/charts/pi3/recon_pointcloud_comparison.png)

![pi3 recon metrics](../benchmarks/charts/pi3/recon_metrics_comparison.png)

![pi3 latency](../benchmarks/charts/pi3/e2e_latency_bar.png)

![pi3 quant pareto](../benchmarks/charts/pi3/quant_pareto_3d.png)

![pi3 parity](../benchmarks/charts/pi3/parity_scatter.png)

### 3.6 pi3x (pi3 + metric scale + official multimodal priors)

- **ckpt**: `pytorch/pi3x/` (official yyfz233/Pi3X, `model.safetensors`)
- **Default resolution**: 518 (patch 14)
- **Outputs**: the pi3 contract plus a metric-scale head (`.scale.bin`) and the
  official multimodal outputs `.ray_directions.bin`, `.depth_along_ray.bin`,
  `.depth_z.bin` (`.local_points.bin` metric, `.depth.bin` = camera z)
- **Optional geometric priors** (official forward, C++ native): pixel
  `intrinsics` or `rays`, z-depth maps (`depths`; dataset `depthmap`), 4x4 c2w
  `poses`; CLI `--intrinsics/--rays/--depth/--depth-z/--poses/--is-metric-scale`,
  `--bin-list` `key=value` tokens, C ABI v5 `mapggml_run_*_priors`
- **Use cases**: metric-scale N-view reconstruction with optional multimodal
  conditioning; balanced alternative with a pinned paper protocol
- **GGUF**: f16 2.78 GB / q8_0 1.53 GB / q6_K 1.20 GB (2289 tensors: official
  multimodal weights `ray_embed`, `depth_encoder`, `depth_emb`,
  `pose_inject_blk` embedded)
- **Gate** (2026-11-28, 9/9 PASS): f16 pose16 0.00011-0.00210, local_points
  0.00259-0.01321; q8_0 all PASS (lp 0.00477-0.01179); q6_K pose16
  0.00401-0.00512, local_points 0.01886 (CPU) / 0.01453 / 0.01121 — the CPU
  cell passed at 0.08182 FAIL on 2026-11-27; thresholds unchanged, the root
  cause was fixed (§4). q5_K was removed on
  2026-10-01 (ConvHead chain sensitive to 4.5-bit weights). **Multimodal prior
  gate (2026-12-21): 9/9 PASS** (f16/q8_0/q6_K x CPU/CUDA/Vulkan,
  `scripts/test_multimodal_parity.py`, official PyTorch all-priors reference);
  the images-only gate was re-run on the multimodal GGUFs: **9/9 PASS**
  (`benchmarks/results/{mapanything,pi3x}/gate_matrix_2026-12-21.txt`).
- **Multi-view accuracy** (TDX-style ETH3D, 2/4/8/16 views, 50 sets, 2026-12-21
  default arm = all available official ETH3D GT priors fed natively in C++,
  oracle priors): **f16 / q6_K**: pointmaps **0.0117** / 0.0128, depth
  **0.0062** / 0.0064, ATE **0.0043** / 0.0050, AUC@5 88.5 / 86.6, rot 0.407 /
  0.481°, ray error 0.245 / 0.248°, metric scale 0.2165 / 0.2187. Per-view f16
  AUC@5: 87.7 → 89.2 → 87.9 → 89.3. Paired all-priors vs images-only wins:
  pointmaps 49/50, depth 50/50, ATE 43/50, AUC@5 32/50. **Images-only ablation
  (f16 / q6_K)**: pointmaps 0.0354 / 0.0353, depth 0.0290 / 0.0287, ATE 0.0152
  / 0.0149, AUC@5 71.3 / 70.2, rot 0.716 / 0.792°, scale 0.2567 / 0.2580
  (per-view f16 AUC@5 67.7 → 77.2 → 69.6 → 70.6). Official PyTorch all-priors
  reproduces the default arm on the identical 50 sets and images-only control
  reproduces the ablation (`benchmarks/results/fleet/README.md` §1.2b/§6). Raw
  JSONs: `benchmarks/results/fleet/multiview/pi3x_{f16,q6_K}_all_priors.json`
  (default), `pi3x_{f16,q6_K}.json` (images-only), torch
  `multiview_torch_pi3x{,_all}.json`. Pi3X `depths` are z-depth maps, not
  `depth_along_ray`; on Vulkan the depth-prior branch automatically enables the
  F32-accuracy shader profile (the fp16 profile diverges on the ~5e3 residual
  depth backbone).
- **Official 130-set 2-view parity protocol** (130 sets, 518x336, 2 views;
  table measured on the 2026-11-27/28 images-only GGUFs — the current
  multimodal GGUF passes the images-only gate 9/9,
  `benchmarks/results/{mapanything,pi3x}/gate_matrix_2026-12-21.txt`):

| Metric | PyTorch f32 | f16 | q8_0 | q6_K |
|---|---|---|---|---|
| Point AbsRel down | 0.05334 | **0.05346** | 0.05373 | 0.05363 |
| Depth AbsRel down | 0.03692 | 0.03694 | 0.03718 | **0.03688** |
| Pose ATE RMSE down | 0.01623 | 0.01626 | 0.01639 | **0.01620** |
| Pose AUC@5 up (x100) | 66.92 | 66.46 | **67.23** | 65.85 |
| Rotation error (deg) | 2.108 | 2.165 | 2.151 | **2.086** |
| Metric scale AbsRel | 0.2507 | **0.2507** | 0.2521 | 0.2517 |

- **Paper protocol** (13 scenes): torch/cpp deltas <= 0.0021 on every
  metric
- **Real-scene reconstruction** (courtyard, window [5,0], 518x336):

| metric | torch | f16 | q8_0 | q6_K |
|---|---|---|---|---|
| depth AbsRel | 0.015778 | 0.015819 | 0.016197 | 0.015835 |
| depth RMSE | 0.020100 | 0.020142 | 0.020413 | 0.020133 |
| chamfer | 0.011814 | 0.011753 | 0.011946 | 0.011925 |
| F-score | 0.981636 | 0.981976 | 0.981739 | 0.981686 |
| pose diff vs torch (deg / mm) | — | 0.0593 / 6.9 | 0.0989 / 37.3 | 0.2114 / 17.4 |

Depth = local_points camera-z (metric), scale-aligned to GT (avg_dis
protocol); f16 is within 0.9% of torch on every depth / cloud metric
([full table](../benchmarks/charts/pi3x/recon_comparison.md)).

- **Speed** (518x518x2, P50; CUDA/Vulkan cpp 2026-11-27, CPU cpp 2026-11-28
  under shared desktop load, torch CPU 09-22 exclusive):

| Backend | torch fp32 | torch TF32 | f16 | q8_0 | q6_K |
|---|---|---|---|---|---|
| CUDA | 290.9ms | 242.2 | 265.5 (1.10x) | **209.1 (1.39x)** | 216.4 (1.34x) |
| Vulkan | — | — | 255.3 (1.14x) | **249.8 (1.16x)** | 256.3 (1.13x) |
| CPU | 17526ms | — | 13090 (1.34x) | **12618 (1.39x)** | 12752 (1.37x) |

![pi3x recon depth](../benchmarks/charts/pi3x/recon_depth_comparison.png)

![pi3x recon pointcloud](../benchmarks/charts/pi3x/recon_pointcloud_comparison.png)

![pi3x recon metrics](../benchmarks/charts/pi3x/recon_metrics_comparison.png)

![pi3x latency](../benchmarks/charts/pi3x/e2e_latency_bar.png)

![pi3x quant pareto](../benchmarks/charts/pi3x/quant_pareto_3d.png)

![pi3x parity](../benchmarks/charts/pi3x/parity_scatter.png)

### 3.7 mapanything (unified, AAT + official multimodal priors)

- **ckpt**: `pytorch/mapanything/` (official facebook/map-anything,
  `model.safetensors` + `config.json` for `from_pretrained`)
- **Default resolution**: 518 (patch 14)
- **Outputs**: unified N-view model with alternating-attention tokens;
  official multimodal outputs `.ray_directions.bin` (unit rays),
  `.depth_along_ray.bin` (metric), `.depth_z.bin`, `.intrinsics.bin`
  (recovered pixel K), `.non_ambiguous_mask.bin` (>0.5) /
  `.non_ambiguous_mask_logits.bin`, `.mask.bin` (sigmoid probability),
  `.scale.bin` (exp), plus the pi3-family contract where `.local_points.bin`
  is the official metric `pts3d_cam = ray_directions * depth_along_ray` and
  `.depth.bin` = camera-z
- **Optional geometric priors** (official forward, C++ native): unit ray
  directions or intrinsics, depth (`depth_along_ray` or `depth_z`), camera
  pose quats/trans or 4x4 matrices, metric-scale flag / ignore-scale flags;
  CLI `--rays/--intrinsics/--depth/--depth-z/--poses/--pose-quats/
  --pose-trans/--is-metric-scale/--ignore-depth-scale/--ignore-pose-scale`,
  `--bin-list` tokens, C ABI v5 `mapggml_run_*_priors`
- **Use cases**: metric scale + camera poses + multimodal conditioning (rays,
  depth, poses) with one unified architecture
- **GGUF**: f16 2.64 GB / q8_0 1.58 GB / q5_K 1.15 GB (896 tensors;
  `ray_dirs_encoder`/`depth_encoder`/cam/scale encoders retained; q6_K retired
  2026-11-28 — see below)
- **Gate** (2026-11-28, 9/9 PASS): f16 pose_raw 0.00012-0.00098, depth
  0.00028-0.00181; q8_0 pose_raw 0.00141-0.00159, depth 0.00778 (CPU) /
  0.00390 / 0.00546 (thresholds 0.03); q5_K pose_raw 0.00093-0.00746, depth
  0.05029 (CPU) / 0.02594 / 0.04216, pts3d 0.02522-0.04564 (thresholds 0.06 /
  0.12) — its CPU depth cell leaves a 16% margin like vggt-1b q8_0 (pi3 q5_K's
  4% is the thinnest in the fleet). The q5_K cells come from a separate
  same-day run after the 57-cell fleet pass
  (`gate_matrix_log_mapanything_q5_K_2026-11-28.txt`, appended to the 11-28
  log). q5_K had been removed on 2026-10-01 (q6_K was better on all six
  metrics then) and was re-added on 2026-11-28 as a size tier; q6_K retired
  2026-11-28. **Multimodal prior gate (2026-12-21): 9/9 PASS**
  (f16/q8_0/q5_K x CPU/CUDA/Vulkan, `scripts/test_multimodal_parity.py`,
  official PyTorch all-priors reference); images-only gate re-run on the
  multimodal GGUFs: **9/9 PASS**
  (`benchmarks/results/{mapanything,pi3x}/gate_matrix_2026-12-21.txt`).
- **Multi-view accuracy** (TDX-style ETH3D, 2/4/8/16 views, 50 sets, 2026-12-21
  default arm = all available official ETH3D GT priors fed natively in C++,
  oracle priors): **f16 / q5_K**: pointmaps 0.0489 / 0.0489, depth 0.0433 /
  0.0435, ATE 0.0092 / 0.0088, AUC@5 **98.3** / 97.7, rot **0.236** / 0.290°,
  ray error 0.243 / 0.244°, metric scale **0.0357** / 0.0356. Per-view f16
  AUC@5: 100.0 → 99.7 → 97.7 → 95.6. Paired all-priors vs images-only wins:
  AUC@5 49/50, ATE 35/50 (pointmaps 23/50, depth 21/50). **Images-only
  ablation (f16 / q5_K)**: pointmaps 0.0560 / 0.0571, depth 0.0458 / 0.0470,
  ATE 0.0235 / 0.0243, AUC@5 55.4 / 53.7, rot 1.267 / 1.314°, metric scale
  0.1631 / 0.1629. These low images-only numbers are the checkpoint's
  behaviour, not a harness/ray-embedding bug: the 2-view slice matches the
  130-set parity row below, official PyTorch reproduces all 50 sets, input
  ray/depth/camera embeddings are inactive in images-only mode (max |diff| 0.0
  vs official `images_only`), and paired 33-walk nested-prefix controls keep
  images-only pointmaps/depth flat or improving while AUC@5 56.4 → 51.7 and
  ATE 0.0160 → 0.0283 (most of the independent-walk drop is set difficulty —
  `benchmarks/results/fleet/README.md`,
  `benchmarks/results/fleet/mapanything_rootcause.json`). Official PyTorch
  all-priors reproduces the default arm on the identical 50 sets and the
  images-only control reproduces the ablation (`benchmarks/results/fleet/README.md`
  §1.2b/§6). Raw JSONs:
  `benchmarks/results/fleet/multiview/mapanything_{f16,q5_K}_all_priors.json`
  (default), `mapanything_{f16,q5_K}.json` (images-only), torch
  `multiview_torch_mapanything{,_all}.json`.
- **Official 130-set 2-view parity protocol** (130 sets, 518x336, 2 views;
  table measured on the 2026-11-27/28 images-only GGUFs — the current
  multimodal GGUF passes the images-only gate 9/9,
  `benchmarks/results/{mapanything,pi3x}/gate_matrix_2026-12-21.txt`):

| Metric | PyTorch f32 | f16 | q8_0 | q5_K | q6_K (retired) |
|---|---|---|---|---|---|
| Point AbsRel down | 0.05526 | **0.05524** | 0.05548 | 0.05590 | 0.05558 |
| Depth AbsRel down | 0.04692 | **0.04693** | 0.04718 | 0.04771 | 0.04706 |
| Pose ATE RMSE down | 0.01243 | **0.01241** | 0.01242 | 0.01257 | 0.01256 |
| Pose AUC@5 up (x100) | 57.38 | 57.54 | **57.85** | 55.69 | 56.15 |
| Rotation error (deg) | 0.921 | 0.915 | **0.890** | 0.894 | 0.931 |
| Metric scale AbsRel | 0.1620 | **0.1614** | 0.1615 | 0.1621 | 0.1637 |

  q8_0 is the sweet spot here: best AUC@5 and rotation at half the f16 size,
  with the metric-scale head within 0.1% of f16 (0.1615 vs 0.1614). **q6_K was
  retired on 2026-11-28** (local + HuggingFace): it is not the best cpp tier on
  any of the six headline metrics on the 2026-11-27 table (f16 wins depth /
  ATE / pointmaps / metric scale, q8_0 wins AUC@5 / rotation; on the 2026-10-01
  table q6_K led depth), and on 2026-11-27 its gate depth range (0.00326-0.02551)
  was up to 4.7x the q8_0 one (0.00128-0.00546). q8_0 is the default quant tier;
  the q6_K tables stay in `benchmarks/results/mapanything/` as the record.
  **q5_K shipped on 2026-11-28 as the size tier** (0.90 GB = 68% of q8_0 then;
  with the 2026-12-21 multimodal encoder weights 1.15 GB = 73% of q8_0, 44%
  of f16): it is the weakest of the three shipped tiers on five of the six
  headline metrics (+1.2% pointmaps, +1.65% depth, +1.35% ATE and −3.2% AUC@5
  against f16; its rotation 0.894 sits between q8_0 and f16) and 2-4% slower
  than q8_0, so it is a download-size choice, not an accuracy one — the same
  positioning as pi3's q5_K.
- **Real-scene reconstruction** (courtyard, window [5,0], 518x336; re-run
  2026-12-21 with z-depth on BOTH sides — torch `pts3d_cam[...,2]` vs C++
  `.depth.bin`/`.local_points[...,2]`; the earlier table compared
  depth_along_ray against the GT z-depthmap and read AbsRel 0.077):

| metric | torch | f16 | q8_0 | q5_K |
|---|---|---|---|---|
| AbsRel | 0.018576 | 0.018448 | 0.018591 | 0.020185 |
| SqRel | 0.000592 | 0.000588 | 0.000595 | 0.000664 |
| RMSE | 0.020621 | 0.020570 | 0.020661 | 0.021689 |
| RMSE-log | 0.028353 | 0.028218 | 0.028447 | 0.030576 |
| d1 | 0.999136 | 0.999136 | 0.999114 | 0.998994 |
| accuracy | 0.008615 | 0.008562 | 0.008571 | 0.008953 |
| completeness | 0.014638 | 0.014616 | 0.014637 | 0.014908 |
| chamfer | 0.011626 | 0.011589 | 0.011604 | 0.011931 |
| fscore | 0.984303 | 0.984333 | 0.984295 | 0.984306 |
| pose diff vs torch (deg / mm) | — | 0.0090 / 1.4 | 0.0233 / 5.3 | 0.0953 / 31.9 |

Depth = local_points camera-z (metric), scale-aligned to GT (avg_dis
protocol). f16 is within 0.8% of torch on every depth / cloud metric (AbsRel
0.7%, chamfer 0.3%, fscore 0.003%); q5_K is the weakest tier (AbsRel +8.7%
vs torch) — a window-specific quantization effect, matching its K-tier
positioning. The previous 0.077 table was a protocol mismatch
(depth_along_ray vs GT depthmap), fixed by the 2026-12-21 z-depth alignment of
both sides.
([full table](../benchmarks/charts/mapanything/recon_comparison.md)).

- **Speed** (518x518x2, P50; all cpp rows 2026-11-28, a heavier shared-load
  session than the fleet's 11-27 pass — see §1.1; torch CPU 09-22 exclusive):

| Backend | torch fp32 | f16 | q8_0 | q5_K |
|---|---|---|---|---|
| CUDA | 247.8ms | 206.8 (1.20x) | **130.1 (1.91x)** | 133.7 (1.85x) |
| Vulkan | — | 195.9 (1.26x) | **191.2 (1.30x)** | 198.2 (1.25x) |
| CPU | 12814ms | 11473 (1.12x) | **11535 (1.11x)** | 11805 (1.09x) |

![mapanything recon depth](../benchmarks/charts/mapanything/recon_depth_comparison.png)

![mapanything recon pointcloud](../benchmarks/charts/mapanything/recon_pointcloud_comparison.png)

![mapanything recon metrics](../benchmarks/charts/mapanything/recon_metrics_comparison.png)

![mapanything latency](../benchmarks/charts/mapanything/e2e_latency_bar.png)

![mapanything quant pareto](../benchmarks/charts/mapanything/quant_pareto_3d.png)

![mapanything parity](../benchmarks/charts/mapanything/parity_scatter.png)

### 3.8 dust3r-512_dpt (pair-wise ancestor, M5)

- **ckpt**: `pytorch/dust3r/` (`model.safetensors` + `config.json`;
  official naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt,
  HF PyTorchModelHubMixin layout, no .pth in the repo)
- **Default resolution**: 512 (patch 16; pair-wise — exactly S=2 inputs)
- **Outputs**: two pointmaps in view1's camera frame (`.local_points.bin`),
  conf = 1+exp, depth; **no pose** (the model has no pose head — the
  official poses come from the out-of-network global-alignment optimizer,
  not ported; the CLI emits no .pose.bin, the bench recovers poses via
  closed-form Procrustes)
- **Use cases**: two-view pointmap regression, the family's common ancestor
- **GGUF**: f16 1.23 GB / q8_0 0.73 GB / q6_K 0.60 GB
- **Gate** (2026-11-28, 9/9 PASS; local_points med_rel CPU / CUDA / Vulkan):
  f16 0.00016 / 0.00143 / 0.00159; q8_0 0.00198 / 0.00984 / 0.00254; q6_K
  0.01314 / 0.02135 / 0.01391 — the most quant-robust architecture in the
  repo (the CPU q6_K cell dropped from 0.03234 on 2026-11-27 with the same
  thresholds). q5_K was removed on 2026-10-01 (dominated by q6_K).
- **Multi-view accuracy**: N/A — dust3r is pair-wise (S=2 only; the CLI rejects S>2), so the 130-set 2-view protocol is its natural accuracy protocol.
- **Official 130-set 2-view parity protocol** (130 sets x 2 views, seed 777, 512x336, two-sided;
  pose via closed-form Procrustes — the official protocol itself is
  num_views=2):

| Metric | PyTorch f32 | f16 | q8_0 | q6_K |
|---|---|---|---|---|
| Point AbsRel down | 0.10081 | **0.10088** | 0.10101 | 0.10114 |
| Depth AbsRel down | 0.10328 | 0.10332 | 0.10319 | **0.10299** |
| Pose ATE RMSE down | 0.05094 | 0.05095 | 0.05095 | **0.05072** |
| Pose AUC@5 up (x100) | 7.69 | 7.38 | 7.38 | **8.00** |
| Rotation error (deg) | 2.775 | **2.746** | 2.810 | 2.787 |
| Metric scale AbsRel | 0.8975 | 0.8976 | 0.8975 | 0.8975 |

  (dust3r's AUC@5 is near zero on every side: two-view poses are recovered by
  Procrustes, so the 5-degree-pose success rate is not a meaningful tier
  discriminator for this model.)
- **Real-scene reconstruction** (courtyard, window [5,0], 512x336):

| metric | torch | f16 | q8_0 | q6_K |
|---|---|---|---|---|
| depth AbsRel | 0.132069 | 0.132130 | 0.132205 | 0.131909 |
| depth RMSE | 0.112874 | 0.112912 | 0.112756 | 0.112507 |
| chamfer | 0.081603 | 0.081633 | 0.081445 | 0.081290 |
| F-score | 0.373848 | 0.373856 | 0.373817 | 0.373657 |
| pose diff vs torch (deg / mm) | — | 0.0000 / 0.1 | 0.0198 / 0.2 | 0.0198 / 0.4 |

Depth = local_points camera-z (metric), scale-aligned to GT (avg_dis
protocol). The absolute level (AbsRel 0.13, F-score 0.37) is the pair-wise
ancestor's own accuracy on this window — torch f32 sits at the same level;
f16 is within 0.1% of torch on every depth / cloud metric
([full table](../benchmarks/charts/dust3r/recon_comparison.md)).

- **Speed** (512x512x2, P50; CUDA/Vulkan cpp 2026-11-27, CPU cpp 2026-11-28
  under shared desktop load, torch CPU 09-23 exclusive):

| Backend | torch fp32 | f16 | q8_0 | q6_K |
|---|---|---|---|---|
| CUDA | 132.9ms | 89.7 (1.48x) | **77.8 (1.71x)** | 79.5 (1.67x) |
| Vulkan | — | 78.5 (1.69x) | **76.8 (1.73x)** | 81.1 (1.64x) |
| CPU | 5559ms | 4186 (1.33x) | **4117 (1.35x)** | 4170 (1.33x) |

![dust3r recon depth](../benchmarks/charts/dust3r/recon_depth_comparison.png)

![dust3r recon pointcloud](../benchmarks/charts/dust3r/recon_pointcloud_comparison.png)

![dust3r recon metrics](../benchmarks/charts/dust3r/recon_metrics_comparison.png)

![dust3r latency](../benchmarks/charts/dust3r/e2e_latency_bar.png)

![dust3r quant pareto](../benchmarks/charts/dust3r/quant_pareto_3d.png)

![dust3r parity](../benchmarks/charts/dust3r/parity_scatter.png)

### 3.9 pi4 (pi3-family + metric + sparse depth refiner)

- **ckpt**: `pytorch/pi4/model.safetensors` (official yyfz233/Pi4, 1.99 GB)
- **Default resolution**: 512 (patch 16; refiner z-bins are
  resolution-independent)
- **Outputs**: metric c2w poses (`.pose.bin`), local pointmaps, conf,
  metric scale; optional `--tracking` heads (tracks / visibility /
  dynamic mask / 3D tracks)
- **Use cases**: metric-scale 4D scene geometry — custom ViT encoder
  (periodic 2D rotary, blocks 11/17 dual-scale projection), 16-step gated
  geometry decoder, camera/metric/point heads, and a FlexGEMM sparse 3D-conv
  UNet depth refiner expressed in ggml as device-built neighbor-index
  tables + fused gather/GEMM kernels (ggml `0002` CUDA / `0003` Vulkan patches)
- **GGUF**: f16 1.24 GB / q8_0 0.89 GB. Not shipped: q6_K (a measured
  negative, metric-scale error 12%) and f32 (2.00 GB, retired 2026-11-28
  local + HuggingFace). The official weights are F32, but the official
  forward runs under bf16 autocast and the f16 tier's weight rounding is
  below that reference noise (130-set pointmaps 0.048071 vs 0.048481, torch
  0.048321) — f32 is only a dev probe against the autocast-off torch
  reference and is regenerated on demand
  (`convert_pi4_to_gguf.py --outtype f32`). Both shipped files are on
  HuggingFace `Asher-1/multi_view_recon` next to the other models.
- **Gate** (2026-12-08, 6/6 PASS on f16/q8_0 x CPU/CUDA/Vulkan; pose16 /
  local_points / metric-scale med_rel): f16 CPU 0.00459 / 0.00502 / 0.00906,
  CUDA 0.01455 / 0.01055 / 0.01870, Vulkan 0.00648 / 0.00749 / 0.00200; q8_0 CPU 0.00750 /
  0.00665 / 0.00501 (conf 0.00531), CUDA 0.00214 / 0.00945 / **0.00468**, Vulkan
  0.00802 / 0.02317 / 0.02980. The q8_0 CPU cell moved against the 2026-11-27
  lev24 gate (pose16 0.01287 -> 0.00750, lp 0.01306 -> 0.00665, scale 0.01556 ->
  0.00501): the CPU backend dequantizes the `enc.blocks` weights to F32 at load
  (`Pi4Impl::cpu_dequant_prefixes`, §4). The q8_0 **CUDA** cell moved on
  2026-12-08 when `Pi4Impl::cuda_dequant_prefixes()` replaced the all-or-nothing
  staging: scale 0.00682 -> 0.00468 (i.e. it now matches the CPU floor, 0.00501),
  lp 0.01042 -> 0.00945, pose16 0.00216 -> 0.00214; RESULTS §13.1-13.2 has the
  per-prefix attribution and the reason the scale floor is weight-bound.
  **K tier stops at q8_0**: q6_K's metric-scale rel
  reaches 0.12 (5-13x the f32 floor) and pose16 max 0.16-0.23 — a metric
  model cannot ship a 12% scale error (**q8_0 is the recommended quant**).
  The `--f16-act` opt-in tier passes 6/6 (kart 3/3 + teaser 3/3).
- **Multi-view accuracy** (TDX-style ETH3D, 2/4/8/16 views, 50 sets, 2026-12-17; f16 / q8_0): pointmaps 0.0302 / 0.0301, depth 0.0230 / 0.0228, ATE 0.0102 / 0.0101, AUC@5 76.6 / 76.6, rot 0.782 / 0.783°, metric scale 0.2024 / 0.2032. Per-view f16 AUC@5: 76.9 → 74.6 → 75.9 → 79.1.
- **Official 130-set 2-view parity protocol** (130 sets, 512x336, 2 views; 2026-11-27):

| Metric | torch f32 | cpp f32 (retired) | cpp f16 | cpp q8_0 | cpp q6_K (not shipped) |
|---|---|---|---|---|---|
| pointmaps_abs_rel | 0.048321 | 0.048481 | **0.048071** | 0.047852 | 0.049953 |
| z_depth_abs_rel | 0.037086 | 0.037015 | 0.036774 | **0.036651** | 0.037540 |
| pose_ate_rmse | 0.011890 | 0.011859 | 0.011814 | **0.011751** | 0.012421 |
| pose_auc_5 (x100) | 63.846 | 63.846 | 63.692 | 63.846 | 61.385 |
| rot_err_deg | 1.347 | 1.299 | 1.350 | 1.302 | 1.409 |
| metric_scale_abs_rel | 0.197143 | 0.202741 | 0.207679 | 0.208358 | 0.207448 |

  The q8_0 column is the 2026-12-08 re-run on the ALLBUT staging
  (`bench_official_eth3d_pi4_q8_0_cudaprefix.md`); against the all-staged build
  only `metric_scale_abs_rel` (0.208470 -> 0.208358), `pointmaps_abs_rel`
  (0.047853 -> 0.047852), `pointmaps_inlier_thres_103` (0.692205 -> 0.692197)
  and `center_err` (3.283158 -> 3.283223) move, all in the 6th decimal.
  The remaining metric_scale +2.8% is the official bf16 autocast's own
  offset (the f32 probe's raw scale matches torch fp32 to 0.09%).

- **Real-scene reconstruction** (courtyard, window [5,0], 512x336):

| metric | torch | f16 | q8_0 |
|---|---|---|---|
| depth AbsRel | 0.020717 | 0.021404 | 0.021457 |
| depth RMSE | 0.020211 | 0.021022 | 0.021059 |
| chamfer | 0.013396 | 0.014202 | 0.014346 |
| F-score | 0.982510 | 0.982944 | 0.982723 |
| pose diff vs torch (deg / mm) | — | 0.0000 / 114.2 | 0.1146 / 198.1 |

  f16 vs torch: AbsRel +3.3%, chamfer +6.0%, F-score +0.04%. Rotation agrees
  to 0.11 deg; the translation differs by 0.11-0.20 m in metric frames (the
  scale-aligned depth metrics do not carry that offset).

- **Viewer**: `./run_mapggml.sh pi4-viewer` exports the official
  `pi4_scene_v1` (save_visualization verbatim) — scene.json structurally
  identical to `example.py`'s
- **Speed** (512x512x2, P50; CUDA/Vulkan 2026-11-27 same session, CPU
  2026-11-28 under shared desktop load; torch = official example.py fp32
  path, baseline 2026-11-21):

| Backend | torch fp32 | f32 (retired) | f16 | q8_0 |
|---|---|---|---|---|
| CUDA | 183.7ms | 246.1 (0.75x) | **171.5 (1.07x)** | **171.0 (1.07x)** |
| Vulkan | — | 219.0 (0.84x) | **189.9 (0.97x)** | 187.7 (0.98x) |
| CPU | — | 14752 | 14633 | 14827 |

  2026-12-08 re-measurement in one idle session (torch re-run in the SAME
  session, `results/pi4/ab/bench_torch_pi4_cuda_2026-12-08.json`): torch fp32
  **179.3 ms**,
  cpp q8_0 **152.57 ms (1.18x)**, f16 152.39 ms. The 11-27 row above was a
  heavier session — compare tiers within a session, not across. In the same
  12-08 session the staging variants are q8_0 152.57 (ALLBUT, shipped) /
  155.28 (`enc.blocks` only) / 163.98 (`none`, native int8), i.e. the CUDA
  staging buys 11.4 ms (7.5%) and costs 1.07 GB of VRAM (0.89 -> 1.96 GB).
  torch fp32 + tracking heads: 593.1 ms. The first port took 2416.7 ms on
  CUDA; the 2026-11-26/27 optimization series (lev14-lev24, fused sparse
  gather+GEMM, device-built index tables, cuBLAS direct F16 output, pool
  fusion) brought it to 171 ms = **14.1x**, on par with official torch.
  The largest remaining stage is the refiner (~64 ms), now compute-bound;
  full per-lever A/B history:
  [`benchmarks/charts/pi4/pi4_report.md`](../benchmarks/charts/pi4/pi4_report.md).

- **Do NOT set `MAPGGML_F16_GEMM_ACC32` for pi4** (now in `0002-ggml-cuda.patch`;
  old patch 0005). pi4's F16
  activation island writes its dst F16 through patch 0001's `direct_out` path,
  and moving THAT GEMM from FP16 to FP32 accumulation measured **3.3x worse**
  on the metric scale (0.00468 -> 0.01538) and lp 0.00945 -> 0.01332 on the
  kart gate frames — the opposite of what the same patch does for moge2,
  whose F16 GEMMs write an F32 dst. The gate floor is calibrated against the
  FP16 accumulator, and the scale target here is a CPU match (0.00501), so
  pi4 keeps the upstream default; `Pi4Impl` deliberately does not override
  `configure_backend_env()`. RESULTS §13.6 has the full attribution.

![pi4 recon depth](../benchmarks/charts/pi4/recon_depth_comparison.png)

![pi4 recon pointcloud](../benchmarks/charts/pi4/recon_pointcloud_comparison.png)

![pi4 recon metrics](../benchmarks/charts/pi4/recon_metrics_comparison.png)

![pi4 latency](../benchmarks/charts/pi4/e2e_latency_bar.png)

![pi4 quant pareto](../benchmarks/charts/pi4/quant_pareto_3d.png)

![pi4 parity](../benchmarks/charts/pi4/parity_scatter.png)

![pi4 pose heatmap](../benchmarks/charts/pi4/pose_error_heatmap.png)

### 3.10 moge2 (Ruicheng/moge-2-vitl — MONOCULAR, the 4th output contract)

- **ckpt**: `pytorch/moge2/model.pt` (1.3 GB, 483 tensors, official
  `Ruicheng/moge-2-vitl`; **not** the `-normal` repo — this checkpoint has no
  normal head)
- **Paradigm**: DINOv2 ViT-L/14 encoder with taps + ConvStack neck and two
  heads (points / mask) + a CLS-token scale MLP; the intrinsics are recovered
  HOST-side (`recover_focal_shift` on a 64x64 nearest downsample, then
  `force_projection`) exactly like the official `infer()`
- **Default resolution**: 518 (patch 14, 37x37 grid); **monocular — batch
  S>=1 is supported** (CLI `--S`, C ABI `n_views`; equal-size `--images`
  batch). `--out-size <H> <W>` resizes the head output to the ORIGINAL image
  size, which is what the official `infer()` does.
- **Outputs** (the repo's **fourth** contract family; file names as in
  `src/cli.cpp`): `.local_points.bin` (metric camera-frame pointmap rebuilt by
  `force_projection=True`; `--force-projection 0` emits the affine point map),
  `.depth.bin` (camera-z), `.mask.bin` (binary sigmoid > 0.5 validity, plus the
  official `depth>0` gate), `.intrinsics.bin` (NORMALIZED 3x3: fx/fy relative
  to W/H, cx = cy = 0.5), `.scale.bin` (S metric-scale values, exp of the scale
  head). The official `infer()` default `apply_mask=True` writes `+inf` for
  points/depth outside the mask (normal zeroed outside); `--apply-mask 0`
  returns the finite unmasked `infer_for_evaluation` contract (normal
  unmasked). **No pose** (`meta.json` records
  `layout.pose = "none"`). The shared builder also supports a metadata-driven
  normal head (`moge2.has_normal_head`, emitting `.normal.bin` / C ABI
  `normal`) if a `*-normal` checkpoint is converted; the shipped `moge-2-vitl`
  checkpoint has none.
- **Optional known-FoV input** (official `infer(fov_x=...)`, C++ native since
  2026-12-22): `--fov-x <deg>` (or `fov_x=<deg>` token on `--bin-list` /
  `--serve` lines / `mapggml_prior_inputs.fov_x_deg` in C ABI v5, field since
  v3); range
  (0, 180) degrees. Fixes focal from the horizontal FoV
  (`fx = 0.5/tan(fov_x/2)`, `fy = fx * aspect`) and solves only the z shift
  (`lm_shift_fixed()`, official `solve_optimal_shift`); default (unset)
  estimates focal bit-identically to before. Rejected on non-MoGe
  architectures and cannot be combined with pointer priors.
- **Known-FoV two-sided parity** (2026-12-22, `bench_moge_official.py
  --oracle`, ETH3D subset 10, GT intrinsics -> `fov_x` on both sides): f16 /
  q8_0 worst |delta| 0.002493 / 0.000560, fov_x deviation/mae delta <= 2.4e-6;
  default auto-focal gate re-run 6/6 PASS (thresholds unchanged);
  `tests/test_moge_fov_capi` PASS CPU/CUDA/Vulkan. Evidence:
  `benchmarks/results/moge2/fov_x_oracle_2026-12-22.txt`.
- **Use cases**: single-image metric geometry — metric pointmap, metric depth,
  validity mask and camera FOV from one image (optionally given a known
  horizontal FOV)
- **GGUF**: f16 0.70 GB / q8_0 0.41 GB (576 tensors: 147 F16 + 429 F32 in f16;
  147 Q8_0 + 429 F32 in q8_0). **No K tier** — q8_0 is the size tier. Both files
  are on HuggingFace `Asher-1/multi_view_recon` (`moge2-f16.gguf`,
  `moge2-q8_0.gguf`, published 2026-12-08 via `scripts/upload_gguf_to_hf.py`;
  the repo went from 25 to 27 GGUFs, then 27 -> 29 with moge3 the same day).
- **Gate** (2026-12-15, **6/6 PASS**; `benchmarks/results/moge2/gate_matrix_moge2_2026-12-15.txt`,
  fleet log `benchmarks/results/gate_matrix_fleet_2026-12-15.log` = 69/69 on the
  shipped ggml 0.27.0 binaries):

| quant | backend | local_points med_rel | depth med_rel | mask disagree | intrinsics fx rel | scale rel |
|---|---|---|---|---|---|---|
| f16 | CPU | 0.00046 | 0.00039 | 0.000060 | 0.000078 | 0.000432 |
| f16 | CUDA | 0.00115 | 0.00087 | 0.000209 | 0.000387 | 0.001191 |
| f16 | Vulkan | 0.00038 | 0.00031 | 0.000391 | 0.000107 | 0.000457 |
| q8_0 | CPU | 0.00192 | 0.00441 | 0.000790 | 0.002811 | 0.001772 |
| q8_0 | CUDA | 0.00833 | 0.01137 | 0.003127 | 0.003459 | 0.005113 |
| q8_0 | Vulkan | 0.00174 | 0.00172 | 0.001394 | 0.003496 | 0.002972 |

  Thresholds were recalibrated on 2026-12-10 to this model's own noise floor
  (worst cell x1.5, written into `cmp_gate_matrix.py`'s moge2 comment): f16
  (local_points 0.0018 / depth 0.0014 / mask 0.0006 / intrinsics 0.0006 /
  scale 0.0018), q8_0 (0.0125 / 0.0171 / 0.0047 / 0.0055 / 0.0077); q8_0 does
  NOT follow the global 3x scale constant — CUDA's q8_0 point floor is 8x the
  f16 one while the mask floor is quant-independent. The 12-08 table this
  replaces was calibrated against different binaries on both ends: its Vulkan
  column ran with NV_coopmat2 ON (f16 local_points 0.00190 vs 0.00038 now;
  coopmat2 is off by default since 2026-12-10, RESULTS §14.8) and its CUDA
  column predates the ggml 0.27.0 upgrade (f16 depth 0.00062 -> 0.00087). The
  12-08 CUDA narrative (five builds,
  old patch numbers 0004 replicate pad / 0005 F16-native+FP32-accum / 0006
  im2col adjacent-iow / 0007 k==s convt-GEMM; now folded into
  `0002-ggml-cuda.patch` + `0001-ggml-generic.patch`) is recorded in
  RESULTS §13.3-13.7.2; the 12-15 fleet re-gate moved only CPU last digits
  (CUDA/Vulkan cells byte-identical to 12-12).
- **Official protocol** — this model is NOT on the 130-set 2-view ETH3D protocol above (it takes one image); it is evaluated on the **official MoGe
  harness** (`scripts/bench_moge_official.py`, `--mg moge2`,
  `resolution_level=9`, 10 benchmarks / 7500 images, two-sided). **Both quant
  tiers were run on the identical protocol** (the q8_0 row re-runs only the cpp
  side and merges against the unchanged `torch_full.json`):

| tier | rows | median \|delta\| | max \|delta\| | rows > 1e-2 | worst NON-`fov_x` |
|---|---|---|---|---|---|
| f16 | 191 | 6.7e-5 | 0.047 | 15 (all `fov_x`) | 0.0038 |
| q8_0 | 191 | 1.4e-4 | 0.125 | 19 (all `fov_x`) | 0.0067 |

  Every group degrades 1.3-2.7x from f16 to q8_0 and **no non-`fov_x` row
  exceeds 0.0067**; the rows above 1e-2 are all `fov_x` and sit inside that
  metric's own noise band (see the report).
- **Paper protocol**: `--mg moge2` IS the paper's metric set and
  `resolution_level=9` its protocol, so the same run is the paper protocol.
  Seven-metric-dataset means vs arXiv 2507.02546: metric point Rel **8.163**
  (paper 8.19) and inlier delta1 **93.598** (paper 93.6); boundary F1 r1 on
  iBims-1 **18.49** (paper 17.9). Paper column provenance: alphaXiv's AI
  overview (secondary source — arXiv's HTML/PDF endpoints timed out on every
  fetch); the torch/cpp columns are locally measured on both sides.
- **Real-scene reconstruction** (`scripts/compare_reconstruction_moge.py`,
  CUDA, f16 / q8_0 vs the official torch fp32 on the SAME pixels; four aspect
  ratios, three of them through the non-square `--out-size` path):

| case | f16 depth med_rel | f16 points med_rel | f16 mask disagree | f16 fx rel | q8_0 depth med_rel |
|---|---|---|---|---|---|
| NYUv2/00000 square 518 | 0.00009 | 0.00024 | 0.000000 | 0.00021 | 0.00162 |
| NYUv2/00000 native 464x624 (grid 52x70) | 0.00202 | 0.00497 | 0.000000 | 0.00352 | 0.00183 |
| KITTI native 375x1242 (grid 33x109) | 0.00069 | 0.00128 | 0.000019 | 0.00118 | 0.00299 |
| ETH3D/courtyard native 1365x2048 (grid 49x73) | 0.00540 | 0.00409 | 0.000000 | 0.00168 | 0.00165 |
| assets/teaser.png square 518 | 0.00242 | 0.00148 | 0.000321 | 0.00105 | 0.06558 |

  Re-run 2026-12-10 on the shipped 0.27.0 binaries (the report's current
  figures; the 12-08 values moved slightly: teaser f16 0.00487 -> 0.00242,
  teaser q8_0 0.07458 -> 0.06558, ETH3D q8_0 0.00580 -> 0.00165). The teaser
  row is the model's OOD stress case (q8_0 0.0656 vs 0.00162 on NYUv2 at the
  same resolution). `scripts/diag_moge2_teaser.py` proves the mechanism: the
  official `infer()` computes `depth = (z_raw + shift) * metric_scale` and
  `metric_scale` never sees the recovered intrinsics, so the whole excess is
  one global scalar. Dividing each side's `metric_scale` out drops the q8_0
  depth med_rel from 0.0656 to **0.0040**, and removing a constant offset
  takes it to 0.00047; the mask inside/outside split (0.0655 / 0.0657), the
  near-white/non-white split (0.0653 / 0.0658) and `|z - depth| = 0` rule out
  the mask boundary, the background and `force_projection`. Fake-quantizing
  only the `shead.*` weights explains **3.0%** of the scale error (2.24 MB of
  411.6 MB, 0.54% of the file), so excluding them from quantization would not
  help — 97% is q8_0 noise already in the CLS token, amplified by `exp()`. On
  ordinary frames the same q8_0 scale rel is 0.00036 / 0.00125 / 0.00289
  (NYUv2 / KITTI / ETH3D): teaser is a 16-128x outlier on the same mechanism,
  not a defect. See RESULTS §12.7.
- **Speed** (518x518 S=1, P50; `bench_torch_pi3x.py --arch moge2` times the
  FULL official `infer()` = encoder + heads + scipy focal/shift +
  force_projection, i.e. exactly what the C++ `run()` covers. Only ratios from
  the SAME session are comparable):

| Backend | session | torch fp32 | f16 | q8_0 |
|---|---|---|---|---|
| CUDA | 2026-12-12 shipped (p50) | 52.3 ms | **34.1 (1.53x)** | **31.5 (1.66x)** |
| Vulkan | 2026-12-12 shipped (p50) | — | **41.3** | **40.2** |
| CPU | 2026-12-15 matched (p50 mean) | 1583.7 ms | **1212.0 (1.31x)** | **1217.9 (1.30x)** |

  The 12-12 session replaces the 12-08 shipped-build row (CUDA 31.67 / 29.16
  vs torch 45.07 = 1.42x / 1.55x; Vulkan 57.36 / 56.65; five alternating
  rounds, GPU idle): absolute ms are not comparable across sessions, the
  same-session ratios are. The 12-12 session is warmup 5 / repeats 30 on every
  arm, torch and cpp alternating inside each round; the 12-15 CPU row is
  warmup 1 / repeats 5, alternating arms, 2 rounds (quiet-gated; cpp min
  1195.2 / 1204.8 vs torch min 1527.2 ms). **CPU is ahead of the official
  PyTorch baseline for both tiers** (1.31x / 1.30x), closed on 2026-12-15 by
  two CPU levers in `0004-ggml-cpu.patch` (RESULTS §41): a direct 3x3 F32 conv
  with fused replicate pad + bias (`ggml_conv_2d_direct`, replaces
  pad+im2col+matmul+add; -204.0 ms on moge2 f16, accuracy med_rel 0.0 / max
  3.2e-7) and an explicit AVX2 4x3 F32 SGEMM microkernel (keeps all 16 ymm
  registers live, 1416-1607 GF/s vs 853-969 generic, **bit-exact**; the
  fleet gate re-run is 69/69 PASS). Before those levers the 12-12 CPU rows
  were 2091.5 / 2089.2 ms = 0.77x / 0.77x of torch 1614.0 ms.

  The five CUDA levers that took the 12-07 build (67.2 ms f16 / 58.1 ms q8_0)
  to ~31 ms, each with its own same-binary A/B (interleaved rounds, GPU idle;
  old patch ids in parentheses resolve to the current four-patch stack via
  `third_party/ggml-patches/README.md`):
  - `f16_weight_prefixes()` — F16 im2col island (`MAPGGML_NO_F16CONV`):
    q8_0 43.65 vs 48.42 ms (**-9.9%**), f16 51.87 vs 56.62 ms (**-8.4%**).
  - `ggml_pad_ext_replicate` (old patch **0004** = `0001` generic + `0002` cuda,
    `MAPGGML_NO_PADREP`) — one kernel replaces the REPLICATE ring's four
    full-tensor concats: q8_0 40.16 vs 43.66 ms (**-8.0%**), f16 48.45 vs
    51.97 ms (**-6.8%**). Bit-exact (all four outputs hash identically), so the
    gate cells do not move. See RESULTS §13.3 / §13.5.
  - `f16_native_prefixes()` + old patch **0005** (`0002` cuda;
    `MAPGGML_NO_F16NATIVE` / `MAPGGML_NO_F16ACC32`) — keep the f16 GGUF's 147
    F16 linears F16 instead of widening them to F32 (which forced the TF32
    GEMM, 17.88 ms = 31.7% of the f16 tier), and accumulate F16 x F16 in FP32:
    f16 46.21 vs 52.12 ms (**-11.3%**), q8_0 44.26 vs 45.58 ms (-2.9%). It
    also makes the f16 tier **8x more accurate** (lp 0.00130 -> 0.00016, scale
    0.001209 -> 0.000099) and halves the weight buffer (1.27 -> 0.67 GB). The
    opt-in is `MAPGGML_F16_GEMM_ACC32`, set by `MoGe2Impl::configure_backend_env`;
    pi4 must NOT set it (see the pi4 card). See RESULTS §13.6.
  - old patch **0006** (`0002` cuda; `MAPGGML_NO_IM2COL_TP4`) — adjacent-iow
    tiling of the im2col kernel: f16 43.3 -> 35.3 ms (**-18.5%**), q8_0
    40.8 -> 32.9 ms (**-19.6%**). **Bit-exact** (all four outputs hash
    identically with and without it). The im2col share had been read as "already
    at the bandwidth bound"; dividing the traced traffic by the measured time
    gives 273 GB/s, 27% of the part's peak, so it was a read-reuse problem all
    along. See RESULTS §13.7.1.
  - old patch **0007** (`0002` cuda; `MAPGGML_NO_CONVT_GEMM`) — the k==s
    conv_transpose as four cuBLAS GEMMs: q8_0 32.76 -> 29.37 ms (**-3.39 ms**),
    f16 37.71 -> 33.51 ms (**-4.20 ms**). NOT bit-exact (the GEMM input is
    rounded to F16); under the 2026-12-10 thresholds the f16 CUDA fx cell
    0.000387 sits at 65% of its 0.0006 floor. See RESULTS §13.7.2.

- **Known limitations**: (a) fixed 518x518 training grid for `pos_embed`
  (bilinear + the bicubic `interpolate_offset` path is out of scope; the
  non-square grids above are exact because the patch grid is recomputed);
  (b) no normal head — if a checkpoint carries `normal_head` the converter
  keeps the weights and flags `has_normal_head`, the builder does not
  implement it; (c) `fov_x` is a REFERENCE metric, not a gate: the official
  metric itself notes that fair FOV evaluation needs random augmentation, and
  the focal/shift solve amplifies ordinary fp noise ~20x; (d) `metric_scale`
  is a single global multiplier, so q8_0 CLS-token noise lands 1:1 on the whole
  output — worst observed 6.6% (0.06558) on the OOD `assets/teaser.png`
  (RESULTS §12.7). The mitigation was **measured on 12-08 and not shipped**:
  staging the encoder as F32 on CUDA (`MAPGGML_CUDA_DEQUANT_PREFIXES=bb.`)
  cuts the scale error 7.7x (0.014087 -> 0.001837, depth 0.02040 -> 0.00467)
  but costs 22.8% latency (43.65 -> 53.62 ms, i.e. 1.19x slower than torch),
  so it trades away the speed the model now has. It stays available as an
  opt-in knob. (Measured against the §13.3 build; the ratio is the same.)
  (e) the official checkpoint is 100% fp32; a local `moge2-f32.gguf` dev probe
  (1.3 GB, not shipped, not on the hub) reproduces the official fp32 reference
  to local_points med_rel 2.26e-6 / depth 2.63e-6 while f16 carries the f16
  weight rounding (lp 4.60e-4 / depth 3.91e-4) — RESULTS §41.4.
- **Report**: [benchmarks/charts/moge2/moge2_report.md](../benchmarks/charts/moge2/moge2_report.md)
  (includes the `fov_x` root-cause analysis and the solver fix).

![moge2 recon depth](../benchmarks/charts/moge2/recon_depth_comparison.png)

![moge2 recon pointcloud](../benchmarks/charts/moge2/recon_pointcloud_comparison.png)

![moge2 recon mask](../benchmarks/charts/moge2/recon_mask_comparison.png)

![moge2 latency](../benchmarks/charts/moge2/e2e_latency_bar.png)

![moge2 quant pareto](../benchmarks/charts/moge2/quant_pareto_3d.png)

![moge2 parity](../benchmarks/charts/moge2/parity_scatter.png)

![moge2 local_points heatmap](../benchmarks/charts/moge2/pose_error_heatmap.png)

### 3.11 moge3 (Ruicheng/moge-3-vitl — MONOCULAR + normal map + **3-step Sparse3DUNet refiner**)

- **ckpt**: `pytorch/moge3/model.pt` (1.4 GB, 693 tensors, official
  `Ruicheng/moge-3-vitl`)
- **Paradigm**: upstream `moge/model/v3.py` is `class MoGeModel(MoGeModelV2)` and
  overrides `forward` only to insert the refine loop, so everything `MoGe2Impl`
  already builds is inherited unchanged. The delta is (a) a **normal head** —
  a third ConvStack over the same neck outputs, which `moge-2-vitl` does not
  have — and (b) a `Sparse3DUNet` sparse-3D depth refiner (Stage B single step /
  Stage C loop).
- **SHIPPED TIER = 3-step refiner (`refine_steps=3`)** (Stage B/C done
  2026-12-22). `convert_moge3_to_gguf.py` converts all 86 `refiner.*` tensors
  (20 five-D submanifold kernels flattened to `(Co,27*Ci)`, matching flex_gemm's
  `weight.flatten(1,-2)`) and writes `moge3.has_refiner=true`,
  `moge3.refine_steps=3` plus every Sparse3DUNet structural constant.
  `--no-refiner` reproduces the historical Stage-A file byte-for-byte
  (715,467,904 B, 614 tensors, `refine_steps=0`), and `--refine-steps N` stamps
  another step count. Each step re-voxelizes logz at the points-head resolution
  (`592x592` for a 518 input, `z = round(logz * 256)`), runs the Sparse3DUNet
  (5 levels, channels 32..512, submanifold 3x3x3 convs, mean pool, nearest
  upsample, encoder feature at bottleneck, conditioner fused via `encoder_fuse`
  + `fuse_proj`), and updates `logz += out_logz`; the final coordinate map is
  bilinearly resized (`align_corners=False, antialias=False`) and remapped
  (`exp`). Mask and normal head outputs are Stage-A heads and are not modified
  by the refiner. The refiner runs end to end in C++: CUDA uses device-side
  index build (bins -> first-touch pooled levels -> fill of every graph-B index
  / feature input; per-level pool counts added to `0002-ggml-cuda.patch`), CPU
  and Vulkan use the host index build with a device level-0 conv0 kernel on
  Vulkan; f16 refiner weights stay F16 on GPU; q8_0 refiner weights are
  dequantized to F32 at load on CUDA/CPU/Vulkan so sparse convs take the F16
  tensor-core path; the z-bin tables size to the actual span (no artificial
  1024-bin cap — official `resolution_level=9` runs at 960x960 head resolution
  where spans > 1024 occur).
- **Default resolution**: 518 (patch 14, 37x37 grid); **monocular — batch
  S>=1 is supported** (CLI `--S`, C ABI `n_views`; equal-size `--images`
  batch). `--out-size <H> <W>` resizes the head output to the ORIGINAL image
  size, as in the official `infer()`.
- **Outputs**: the same monocular contract as moge2 — `.local_points.bin`,
  `.depth.bin`, `.mask.bin`, `.intrinsics.bin`, `.scale.bin`, **plus
  `.normal.bin`** (the L2-normalized normal map, `F.normalize(dim=-1)`, zeroed
  outside the mask / zeroed outside the mask under the default `apply_mask=1`;
  `--apply-mask 0` keeps the finite unmasked eval contract). **No pose**
  (`meta.json` records `layout.pose = "none"`). Both MoGe-3 and MoGe-2 fold the
  official `points[...,2] > 0` gate into the mask (`strict_mask_gate()`).
  C ABI v5 exposes the normal map via `mapggml_result.normal` (the C ABI also
  exposes local_points, depth, mask, scale, intrinsics). Official
  `infer(return_per_step=True)` per-step outputs are implemented: CLI
  `--return-per-step` writes `.points_per_step{k}.bin`,
  `.depth_per_step{k}.bin`, `.intrinsics_per_step{k}.bin` for
  `k=0..refine_steps` (initial + each refinement; `meta.json` `point_steps`),
  and C ABI v5 exposes `mapggml_options_set_return_per_step` / per-call
  `moge.return_per_step` plus `mapggml_result::{point_steps, points_per_step,
  depth_per_step, intrinsics_per_step}` (last step bit-identical to final;
  validated vs official torch). The per-step refiner logz dumps below remain
  diagnostics for the refiner gate. **All official infer() flags are exposed**
  (2026-12-22 alignment closure): `--force-projection 0|1` (default 1),
  `--apply-mask 0|1` (default 1: +inf outside mask for points/depth, normal
  zeroed), `--use-fp16 0|1` (F16 autocast-like graph compute vs F32 compute;
  omitted = GGUF-tier native), runtime `--refine-steps N` override (0 disables;
  any N per call), `--fov-x`, per-call `return_per_step`, and
  `--resolution-level`/`--num-tokens`; the same values are available via C ABI
  `mapggml_moge_infer_options` (pointer in `mapggml_prior_inputs.moge`) and
  `key=value` serve tokens. The `--images` / `mapggml_run_images` paths
  implement the official raw-image protocol (original image -> round() encoder
  grid with bilinear antialias=True -> output at original size), and the
  Sparse3DUNet builder is fully metadata-driven (arbitrary levels >=2,
  downsample factors, channels, block counts; shipped 5-level/2x config keeps
  the device index path). Official torch parity on the gate frame:
  force_projection=0 + refine_steps=1 + return_per_step points med_rel 3.8e-4 /
  depth 4.5e-4 / normal 1.9e-4 / fx 1.7e-4; apply_mask=1 +inf/mask pattern
  matches (f16 mask edge noise only); raw 240x320 --images vs torch
  resolution_level=1 points med_rel 1.5e-4 / depth 3.6e-4 / mask exact /
  fx 2.8e-4 (moge2 equivalent protocol); S=2 batch matches official torch
  batch per view.
  With `refine_steps>0` the CLI also writes per-step refiner dumps at the
  points-head resolution: `.logz_in_step{k}.bin`, `.out_logz_step{k}.bin`,
  `.logz_refined_step{k}.bin` (and `meta.json` records `refine_steps`).
- **Optional known-FoV input**: inherited from `MoGe2Impl` (`--fov-x` /
  `fov_x=` token / C ABI `fov_x_deg` (field since v3), official
  `infer(fov_x=...)`);
  two-sided `--oracle` ETH3D subset10 worst |delta| f16 / q8_0 = 0.000314 /
  0.001973, fov_x delta <= 2.4e-6 (measured at `refine_steps=0`; the refiner
  path uses the same optional input); default auto-focal gate 6/6 PASS.
  Evidence: `benchmarks/results/moge3/fov_x_oracle_2026-12-22.txt`.
- **GGUF**: f16 0.79 GB / q8_0 0.47 GB (700 tensors: 86 refiner tensors added;
  f16 = 180 F16 + 520 F32, q8_0 = 178 Q8_0 + 522 F32). **No K tier** — q8_0 is
  the size tier. Both files are on HuggingFace `Asher-1/multi_view_recon`
  (`moge3-f16.gguf`, `moge3-q8_0.gguf`, refreshed with the refiner tier
  2026-12-22 via `scripts/upload_gguf_to_hf.py`). If a pre-2026-12-22 local
  Stage-A GGUF is still in `models/gguf/`, remove it or convert explicitly:
  `run_mapggml.sh` skips existing files by design. A local `moge3-f32.gguf`
  dev probe (700 tensors) also carries the refiner but is not shipped.
- **Gate** (2026-12-22, **6/6 PASS**, shipped refiner tier;
  `benchmarks/results/moge3/gate_matrix_moge3_2026-12-22.txt`):

| quant | backend | local_points med_rel | depth med_rel | mask disagree | intrinsics fx rel | scale rel | normal med_rel |
|---|---|---|---|---|---|---|---|
| f16 | CPU | 0.000430 | 0.000540 | 0.000026 | 0.000236 | 0.000236 | 0.000050 |
| f16 | CUDA | 0.001310 | 0.001550 | 0.000060 | 0.000404 | 0.000376 | 0.000130 |
| f16 | Vulkan | 0.001140 | 0.001240 | 0.000142 | 0.000355 | 0.001221 | 0.000200 |
| q8_0 | CPU | 0.005740 | 0.007010 | 0.000347 | 0.002449 | 0.002130 | 0.000770 |
| q8_0 | CUDA | 0.003260 | 0.002410 | 0.000578 | 0.004071 | 0.004415 | 0.001060 |
| q8_0 | Vulkan | 0.002640 | 0.002580 | 0.000581 | 0.003441 | 0.002857 | 0.001050 |

  **Refiner-only gate rows** (enabled whenever the torch reference dir carries
  `refiner_meta.json`; per-step `logz_in`, `out_logz`, `logz_refined` at
  592x592): worst-cell floors recalibrated 2026-12-22 to worst backend x1.5:
  `logz` 0.0028 (f16) / 0.018 (q8_0), `out_logz` med_rel 0.032 / 0.042,
  corr > 0.85, |absmean ratio-1| < 0.12. Worst cells: f16 CUDA out_logz med_rel
  0.02007 / corr 0.9467 / ratio dev 0.0274; f16 Vulkan corr 0.9312 / ratio dev
  0.0498; q8_0 CUDA med_rel 0.02773 / corr 0.9019; logz med_rel 0.00177 (f16
  Vulkan) / 0.01187 (q8_0 CUDA). Wrong arms still fail: a 1-step GGUF (declares
  1 vs ref 3) fails the step count and end-to-end rows; an all-zero residual
  fails ratio/corr; the torch step1-vs-step3 pair is med_rel 0.1258 / corr
  0.4457 / ratio ~2.2. When fed identical inputs (cpp head coords + cpp encoder
  feature + cpp step logz), the CUDA and Vulkan refiner graphs match official
  torch to rel 2.8-3.8e-4, corr 1.000000, med_rel <= 4e-5 on all 3 steps;
  the gate differences are dominated by z-bin boundary flips from each tier's
  own Stage-A logz difference. Calibration evidence:
  `benchmarks/results/moge3/gate_moge3_refiner_calibration_2026-12-22.txt`.
  Stage-A **end-to-end thresholds remain**: f16 (local_points 0.0017 / depth
  0.0021 / mask 0.00017 / intrinsics 0.0005 / scale 0.0019, normal 0.00032),
  q8_0 (0.0096 / 0.0112 / 0.0009 / 0.0066 / 0.0067, normal 0.0020), recalibrated
  2026-12-10 after NV_coopmat2 was disabled by default (`--vk-coopmat2` fails
  the f16 rows by 4-20x while the default passes with >= 1.5x margin).
- **Speed — SAME-SESSION comparison** (518x518, S=1, shipped 3-step refiner;
  2026-12-22, cpp warmup 5 / repeats 20 GPU and 2 / 5 CPU; torch real v3
  `refine_steps=3` via `bench_torch_moge3.py --refine-steps 3` warmup 3 / repeats
  10, fp32, flex_gemm shim + SPCONV TF32 off):

| backend | model | cpp f16 (p50) | cpp q8_0 (p50) | torch fp32 3-step (p50) | f16 ratio | q8_0 ratio |
|---|---|---|---|---|---|---|
| CUDA | **moge3** | **91.7 ms** | **89.0 ms** | **137.65 ms** | **1.50x** | **1.55x** |
| Vulkan | **moge3** | **179.9 ms** | **178.2 ms** | — | — | — |
| CPU | **moge3** | **5178.5 ms** | **5453.0 ms** | — (refiner is flex_gemm/CUDA-only) | — | — |

  Same-session torch Stage-A (refine_steps=0) p50 was 50.58 ms, so the 3-step
  refiner adds ~87 ms on torch vs ~52-54 ms in C++ (`refiner_total`; graph_b
  41.2/45.5 ms, device index build slots+fill ~3.8 ms on CUDA; Vulkan graph_b
  ~85 ms, host index build+upload ~45 ms; CPU refiner ~3.7-3.8 s). Detailed
  breakdown: `benchmarks/results/moge3/refiner_speed_2026-12-22.txt`.
  The historical 2026-12-15 Stage-A speed rows (CUDA 39.3 / 37.2 ms vs torch
  55.34 = 1.41x / 1.49x; Vulkan 47.2 / 46.1; CPU 1365.7 / 1369.6 vs 1748.07 =
  1.28x / 1.28x) stay in `latency_moge3_518x518x1_{CPU,CUDA0,Vulkan0}.json`.
- **Official MoGe harness** (`scripts/bench_moge_official.py --arch moge3`):
  two tiers are recorded.
  (a) **2026-12-09 full suite at Stage A (`refine_steps=0`)**: 141 metric rows
  (8 of 9 benchmarks, 5462 images; Synth4K has no local data): f16 median
  |Δ| 7.18e-5 / worst 0.06500 (Sintel fov_x deviation); q8_0 median 1.05e-4 /
  worst 0.10878 (Spring fov_x deviation); every f16 row over 1e-2 is `fov_x`.
  (b) **2026-12-22 shipped refiner parity (`refine_steps=3` on BOTH sides,
  torch real v3 with flex_gemm shim, ETH3D `--subset 10`, 32 metric rows per
  tier, resolution_level=9 -> 960x960 head with >1024 z bins)**: f16 median
  |Δ| 4.82e-5 / worst 0.00688 (fov_x mae, torch 3.37868 vs cpp 3.38556 / 0
  rows > 1e-2; ETH3D depth_metric delta1 0.883461 vs 0.883242); q8_0 median
  1.36e-4 / worst 0.07103 (fov_x deviation; depth_metric delta1 0.883461 vs
  0.880908; points_metric delta1 0.975047 vs 0.974549).
  Evidence: `benchmarks/results/moge3/compare_refiner_eth3d_s10*.json` +
  `official_refiner_eth3d_s10_2026-12-22.txt`; historical `compare_full*.json`.
- **The normal head cannot be covered by the official harness, by construction.**
  The `normal` metric group needs `pred['normal']` AND `gt['normal']`; no entry
  in `configs/eval/moge3.json` sets a `normal` GT filename, and the official
  torch baseline never returns `pred['normal']` either. Adding it would mean
  editing the upstream submodule. Normal parity is therefore established by the
  gate matrix above and by the reconstruction comparison below — not by the
  official metric table.
- **Real-scene reconstruction** (`scripts/compare_reconstruction_moge.py
  --arch moge3`, re-run 2026-12-22 with `refine_steps=3` on both sides and the
  Triton shim/SPCONV TF32 pin): 5 configurations — teaser 518, NYUv2 518
  square, NYUv2 native 624x464, ETH3D native 2048x1365, KITTI native 1242x375
  (the native non-square cases run at 960-class head resolutions and exercise
  z spans > 1024; each table carries C++ CUDA + Vulkan arms) — each with
  depth / mask / point-cloud / **normal** figures plus a metrics table. f16
  depth med_rel 0.00023-0.00319, points 0.00023-0.00362, normal 0.00041-
  0.00265 (cosine >= 0.999997); q8_0 depth 0.00045-0.02322, points 0.00043-
  0.02534, normal 0.00217-0.00908 (cosine >= 0.999971).
  The teaser q8_0 cell (depth 0.02322) matches the historical Stage-A reading
  (0.02298) — the same metric_scale-amplified input-dependent effect documented
  for moge2 in RESULTS §12.7, not a refiner regression.
- **Charts + report**: `benchmarks/charts/moge3/` (4 statistical charts, 20
  reconstruction figures, `moge3_report.md` assembled by
  `scripts/gen_moge3_report.py`, refreshed 2026-12-22 with the refiner gate
  rows / refiner latency / official refiner parity / reconstruction tables).
- **Interpreter note**: the moge3 reference needs `flex_gemm` (Triton), because
  `moge/model/v3.py` imports it at MODULE scope; for `refine_steps>0` its
  submanifold convs also run Triton kernels, so the flex_gemm Triton shim
  (`scripts/moge_flexgemm_shim.py`) is installed by the torch-baseline wrapper
  (`scripts/moge_official_torch_refiner.py`) and by the spy/bench scripts
  (self-checking; a no-op on Triton 3.7.1, repairs the 3-tap collapse on
  Triton 3.2.0). The official gate reference is generated with CUDA torch +
  flex_gemm even when `MAPGGML_REF_DEVICE=cpu` (see `regen_gate_refs.sh`): the
  refiner reference cannot run on CPU torch.

## 4. Quantization formats and the gate

| Format | Positioning | Accuracy tier |
|---|---|---|
| f16 | **accuracy-first default** | official metrics within ~1% of torch f32 for every model |
| q8_0 | **speed tier**: near-f16 accuracy, fastest on CUDA for omega/dust3r/mapanything/pi3; the default quant tier for pi4/mapanything/vggt-1b | official metrics within a few % of torch f32 |
| q6_K / q5_K | one measured K tier for omega/pi3x/dust3r (q6_K) and pi3/mapanything (q5_K), ~half the f16 size or less | model-specific, see below |

- **f16 vs f32**: since 2026-10-17 the runtime stages F16 weights as F32 at
  load, so f16 is the accuracy tier; every f32 GGUF (the six older models'
  and pi4's) was retired on 2026-11-28 (local + HuggingFace). The two tiers
  are not bit-identical — f16 carries the F32->F16 weight rounding (~5e-4
  per weight) — but that rounding moves the gate floors in the fourth
  decimal (omega Vulkan pose 0.00042 vs 0.00040, depth 0.00059 vs 0.00047)
  and the 130-set metrics by ~1% in a random direction, at 2x the size; a
  f32 file is a dev probe, regenerated on demand from the converter. The two
  MoGe models keep local f32 dev probes (`moge2-f32.gguf`, `moge3-f32.gguf`,
  1.3 GB each, not shipped, not on the hub): both official checkpoints are
  100% fp32 and the f32 probe reproduces the official fp32 reference to
  local_points med_rel 2.26e-6 / 2.81e-6 vs 4.60e-4 / 3.35e-4 for f16 — f16
  is NOT lossless (RESULTS §41.4).
- **Quantization applies only to 2-D Linear weights**; LayerNorm/conv/RoPE
  stay floating point.
- **Gate** = quant x backend parity against the official torch f32 on fixed
  2-view frames, median relative error per output with per-model thresholds
  (`scripts/cmp_gate_matrix.py`). **2026-11-28 status: 57/57 PASS** (7 archs x
  shipped tiers x CPU/CUDA/Vulkan — plus the mapanything q5_K tier added later
  that day, 3/3 in a separate run: 60 shipped cells), same thresholds as
  before. The
  2026-11-27 run (51/54) had three CPU FAILs on the teaser parity frames that
  replaced the random LCG frames after the 2026-11-05 /tmp wipe: omega q8_0
  depth 0.01707 (thr 0.015), pi3 q5_K local_points 0.07286 (thr 0.06), pi3x
  q6_K local_points 0.08182 (thr 0.06), while the same tiers passed on
  CUDA/Vulkan. Root cause: ggml-cpu's quantized matmul kernel also quantizes
  the ACTIVATIONS (Q8_0 blocks of 32 for q8_0 weights, Q8_K blocks of 256 with a
  single fp16 scale for the K-quants), whereas CUDA/Vulkan dequantize the
  weights and run an f16/f32 matmul; the ViT activation outliers make the CPU
  K-tier floor several times the GPU one. Fix (builder-level
  `cpu_dequant_prefixes()` hook): on the CPU backend the runtime dequantizes the
  encoder weights to F32 at load (omega/vggt-1b/pi3/pi3x `bb.`, dust3r `enc.`, pi4
  `enc.blocks`): +1.12 GiB RAM for the 302M-param encoders, +2.53 GiB
  for mapanything, +0.84 GiB for pi4, only for q8_0/K GGUFs; the staged F32
  matmul is also what f16 already runs. `MAPGGML_CPU_NATIVE_QUANT=1` restores the
  old path (not gated). After the fix: omega q8_0 CPU 0.00544, pi3 q5_K 0.05739,
  pi3x q6_K 0.01886, pi4 q8_0 CPU 0.00750 / 0.00665 / 0.00501. The three
  thinnest margins left: pi3 q5_K CPU local_points 0.05739 vs 0.06, vggt-1b
  q8_0 CPU depth 0.01852 vs 0.022 and mapanything q5_K CPU depth 0.05029 vs
  0.06.
  Full tables: [`benchmarks/results/gate_matrix.md`](../benchmarks/results/gate_matrix.md).
- **Current fleet gate (2026-12-15): 69/69 PASS on the shipped ggml 0.27.0
  binaries** (`benchmarks/results/gate_matrix_fleet_2026-12-15.log`; tracked
  per-arch moge logs `moge2/gate_matrix_moge2_2026-12-15.txt`,
  `moge3/gate_matrix_moge3_2026-12-15.txt`): the 11-28 60 cells + moge2 (6,
  12-08) + moge3 (6, 12-09) = 69 cells across 9 architectures. History: 63/63
  on 12-08 (moge2), 69/69 on 12-09 (moge3), 69/69 on 12-12 after the ggml
  0.27.0 upgrade (`ggml_upgrade_0270/gate_shipped_fleet_0270.log`), 69/69 on
  12-15 after the MoGe CPU levers (CUDA/Vulkan cells byte-identical to 12-12;
  only CPU last digits moved). The 0.27.0 upgrade moved several CUDA/Vulkan
  cells from their 11-28 calibration values (mostly down, e.g. omega f16 CUDA
  depth 0.00314 -> 0.00172, pi3x f16 CUDA local_points 0.01321 -> 0.00414,
  pi4 q8_0 CUDA scale 0.00468 -> 0.00808); the per-card gate paragraphs keep
  the dated values of their calibration session, the 12-15 log is the
  authority. The shipped moge3 refiner tier re-gated **6/6 PASS on 2026-12-22**
  (`moge3/gate_matrix_moge3_2026-12-22.txt`, per-step refiner-only rows
  included); the other eight architectures were not re-run on that date. moge2/moge3 thresholds were recalibrated 2026-12-10 after
  Vulkan NV_coopmat2 became off-by-default (RESULTS §14.8; the Vulkan f16
  cell of moge3 moved 0.00683 -> 0.00044, below CUDA's, and `--vk-coopmat2`
  control arms now fail those rows by 4-20x). The three thinnest 11-28 margins
  remain pi3 q5_K CPU local_points (0.05739 / 0.06), vggt-1b q8_0 CPU depth
  (0.01852 / 0.022) and mapanything q5_K CPU depth (0.05029 / 0.06).
- **K-quant assignments are strictly data-driven** (per-model 130-set
  verdicts, [`benchmarks/results/FLEET_QUANT_CONFIRMATION.md`](../benchmarks/results/FLEET_QUANT_CONFIRMATION.md)
  — the quant response is NOT monotonic in bit width, so each model ships
  exactly ONE measured K tier, or none). 2026-11-28 decisions on the
  2026-11-27 re-measured tables:

| Model | K tier | K tier is best on | Verdict |
|---|---|---|---|
| vggt-omega | q6_K | depth (0.02084), ATE (0.00655) | keep — best of the three tiers on both, 1.05 GB |
| pi3x | q6_K | depth, ATE, rotation (q8_0 keeps AUC@5) | keep |
| mapanything | q5_K | nothing outright (q6_K retired: f16 wins depth / ATE / pointmaps / scale, q8_0 wins AUC@5 / rotation; q5_K is the weakest shipped tier on 5 of 6, within 1.7% of f16 on depth) | **q5_K shipped 2026-11-28 as a size tier** (0.90 GB = 68% of q8_0 at the time; 1.15 GB = 73% of q8_0 with the 2026-12-21 multimodal encoders) — q8_0 stays the default quant tier |
| dust3r | q6_K | depth, ATE, AUC@5 | keep — mildest quantization response in the fleet |
| pi3 | q5_K | pointmaps (0.0660 vs 0.0695), ATE, rotation | keep (f16 keeps depth, q8_0 keeps AUC@5) |
| vggt-1b | — | q5_K: pointmaps (0.07159 vs f16 0.07160, +0.02%) and ATE (0.02195); worst on depth / AUC@5 / rotation | **q5_K retired 2026-11-28** — q8_0 is the default quant tier |
| pi4 | — | q6_K and q5_K are measured negatives (gate 0/3 each on the 2026-11-28 kart-frame run; the worst two tiers on the 130-set table; neither file is more than 5% smaller than q8_0) | ships f16/q8_0 only (f32 retired) |
- q4_K was removed on 2026-09-18 (not a valid Pareto point), see
  [`benchmarks/RESULTS.md`](../benchmarks/RESULTS.md) §6.

![quant pareto](../benchmarks/charts/vggt-omega/quant_pareto_3d.png)

## 5. Output directory conventions (vs the official demo)

| Side | Command | Output directory/files |
|---|---|---|
| Official PyTorch demo | `demo_gradio.py` (default config) | `demo_outputs/input_images_<ts>/predictions.npz` + GLB |
| C++ CLI | `vggt-cli --images ... --out-prefix P` | `P.pose.bin (S,9)` / `P.depth.bin (S,H,W)` / `P.depth_conf.bin (S,H,W)` / `P.meta.json` |
| Official npz packaging | `scripts/make_predictions_npz.py --prefix P` | `P.predictions.npz` (official keys incl. extrinsic/intrinsic/world_points_from_depth)` |
| Dual-runtime comparison | `scripts/compare_official_demo.py` | `<out>/torch/predictions.npz` vs `<out>/cpp/out.*.bin` + `COMPARISON.md` |

Key mapping: `pose_enc ↔ .pose.bin`, `depth[...,0] ↔ .depth.bin`,
`depth_conf ↔ .depth_conf.bin`; `extrinsic/intrinsic/world_points_from_depth`
are derived from `pose_enc+depth` with the official formulas (built into both
helper scripts).

## 6. One-click reproduction

```bash
./run_mapggml.sh demo                 # newcomers: download -> convert -> build -> infer
./run_mapggml.sh gate                 # dual-runtime parity gate
./run_mapggml.sh bench --backend cuda # steady-state latency matrix
# multi-view accuracy headline (python = a CUDA-torch env, e.g. ~/anaconda3/envs/python3.13):
PYTHONPATH=<repo> python3 scripts/bench_multiview_fleet.py --arch vggt_omega \
    --cli build-cuda/bin/vggt-cli --gguf models/gguf/vggt-omega-1b-512-f16.gguf \
    --out benchmarks/results/fleet/multiview/vggt_omega_f16.json
# default all-priors arm for the two multimodal models (mapanything / pi3x)
PYTHONPATH=<repo> python3 scripts/bench_multiview_fleet.py --arch mapanything --prior auto \
    --cli build-cuda/bin/vggt-cli --gguf models/gguf/mapanything-f16.gguf \
    --out benchmarks/results/fleet/multiview/mapanything_f16_all_priors.json
PYTHONPATH=<repo> python3 scripts/bench_multiview_torch.py --arch mapanything --prior all \
    --out benchmarks/results/fleet/multiview_torch_mapanything_all.json
# two-sided prior parity gate (all shipped tiers x CPU/CUDA/Vulkan)
PYTHONPATH=<repo> python3 scripts/test_multimodal_parity.py --arch pi3x \
    --cli build-cuda/bin/vggt-cli --gguf models/gguf/pi3x-f16.gguf --quant f16
# MoGe optional known-FoV two-sided oracle parity (GT intrinsics -> fov_x both sides)
python3 scripts/bench_moge_official.py --arch moge2 --side both \
    --benchmarks ETH3D --subset 10 --oracle --tag oracle_eth3d_s10
# 130-set 2-view parity tables:
PYTHONPATH=<repo> python3 scripts/bench_official_eth3d.py \
    --arch vggt_omega --data-root <eth3d> --metadata-dir <metadata> \
    --cli build-cuda/bin/vggt-cli --gguf models/gguf/vggt-omega-1b-512-f16.gguf
PYTHONPATH=<repo> python3 scripts/compare_official_demo.py \
    --images a.jpg b.jpg --out-dir /tmp/demo_compare   # official demo dual-runtime compare
```

## 7. Where the raw numbers live

| Artifact | Location |
|---|---|
| Official-protocol tables (torch + per-quant, per backend; 130-set 2-view parity) | `benchmarks/results/<model>/bench_official_eth3d*.md` |
| TDX-style ETH3D multi-view default arm (2/4/8/16 views, 50 sets; mapanything/pi3x all priors, others images-only) | `benchmarks/results/fleet/multiview/*.json` (provenance/fairness: `benchmarks/results/fleet/README.md`) |
| Multimodal prior arms: C++ all-priors default + images-only ablation + official PyTorch controls | `benchmarks/results/fleet/multiview/{mapanything,pi3x}_*_all_priors.json`, plain `*.json` ablation, `multiview_torch_{mapanything,pi3x}{,_all}.json`; legacy `*_intrinsics.json` (superseded) |
| Prior parity gate / prior-mode latency | `scripts/test_multimodal_parity.py` (18/18 PASS), `benchmarks/results/fleet/latency_*_all_priors_*` / `latency_*_images_only_1221_*` |
| MoGe optional known-FoV (`fov_x`) two-sided oracle parity | `benchmarks/results/moge{2,3}/fov_x_oracle_2026-12-22.txt` (raw JSONs gitignored on disk) |
| MapAnything root-cause controls (GT rays, nested prefixes, order/context/pairs, per-view) | `benchmarks/results/fleet/mapanything_rootcause.json` (`scripts/diag_mapanything_multiview.py`) |
| Omega 13-set matrix (512 / 416-reproduce / 256-text) | `benchmarks/results/eval_eth3d_matrix.md` + `vggt-omega/eval_eth3d_*.md` |
| Gate logs | current fleet log `benchmarks/results/gate_matrix_fleet_2026-12-15.log` (69/69 on the shipped 0.27.0 binaries; `.log` files are gitignored) + tracked per-arch `moge2/gate_matrix_moge2_2026-12-15.txt`, `moge3/gate_matrix_moge3_2026-12-15.txt` (Stage-A) and `moge3/gate_matrix_moge3_2026-12-22.txt` (shipped 3-step refiner tier, 6/6); 12-12 archive `ggml_upgrade_0270/gate_shipped_fleet_0270.log`; historical `gate_matrix.md` (11-28 tables), `gate_matrix_fleet_2026-11-28.log`, `gate_matrix_fleet_2026-11-27.log`, `<model>/gate_matrix_log_2026-11-28.txt`, `<model>/gate_matrix_log_2026-11-27.txt`, `mapanything/gate_matrix_log_mapanything_q5_K_2026-11-28.txt` (separate q5_K run, appended to the 11-28 log) |
| Latency / torch baselines | `benchmarks/results/<model>/latency_*.json`, `bench_torch_*.json`, `vggt-omega/pytorch_baseline_*.json` |
| K-tier verdicts | `benchmarks/results/FLEET_QUANT_CONFIRMATION.md` |
| Charts + illustrated per-model reports | `benchmarks/charts/<model>/` (`<model>_report.md`, `recon_comparison.md`), `benchmarks/charts/fleet/` |
| Index of every result file | `benchmarks/results/README.md`, `benchmarks/README.md` |

## 8. Changes against the 2026-10-06 edition

- **2026-12-22 final upstream-alignment audit + closure (MoGe-2 / MoGe-3)**:
  MoGe-2 applies the official `mask_binary &= points[...,2] > 0` gate; C ABI
  v4 added `mapggml_result.normal` and `return_per_step` per-step outputs; the
  closure audit exposes the remaining official infer flags in CLI/C ABI v5
  (`force_projection`, `apply_mask` default true with +inf outside mask,
  `use_fp16`, runtime `refine_steps` override, per-call `return_per_step`),
  supports monocular batch S>=1 (including per-batch refiner voxelization;
  CUDA conv_transpose k==s 4-GEMM fast path gated to N==1 in patch 0002),
  implements the official raw-image preprocessing protocol natively for
  `--images`/`mapggml_run_images` (round() encoder grid + in-graph bilinear
  antialias=True resize + original-size output; `--resolution-level` /
  `--num-tokens` + C ABI setters), and makes the Sparse3DUNet builder fully
  metadata-driven (arbitrary levels/downsample factors/channels/block counts;
  shipped 5-level/2x config keeps the device index path and the pinned CUDA
  fast-upload path; pinned buffers are unpinned before graph-B rebuild
  reallocations, verified with a generic 3-level/ds=4 2-step run on all
  backends). Evaluators use
  `--apply-mask 0`/`apply_mask=0` serve token for the finite
  `infer_for_evaluation` contract; `FEATURE_PARITY_AUDIT.md` §5a/§5b updated.
- **2026-12-22 MoGe-3 Stage B/C: 3-step Sparse3DUNet sparse-3D depth refiner**:
  the default converter now ships the 86 `refiner.*` -> `ref.*` tensors
  (700-tensor GGUFs, `has_refiner=true`, `refine_steps=3`; `--no-refiner`
  byte-reproduces the 614-tensor Stage-A file). C++ `MoGe2Impl`/`MoGe3Impl`
  implement per-step re-voxelize (`round(logz*256)`, actual-span z tables, no
  1024 cap), Sparse3DUNet graph (27-way im2col submconv, per-cell-count mean
  pool, nearest upsample, encoder-feature conditioner), logz update and final
  bilinear coord resize; CUDA device-side index build + standalone conv0 and
  per-level pool counts in `0002-ggml-cuda.patch`, Vulkan device conv0 + host
  index build, CPU host F32 SGEMM; F16-native refiner weights on GPU and q8_0
  refiner dequant staging at load on CUDA/Vulkan/CPU. Gate 6/6 PASS incl.
  per-step refiner-only rows (`gate_matrix_moge3_2026-12-22.txt`, calibration
  `gate_moge3_refiner_calibration_2026-12-22.txt`); official ETH3D subset 10
  refine_steps=3 parity (f16 worst |delta| 0.00688, q8_0 0.07103 fov_x);
  native-aspect recon re-run (CUDA + Vulkan arms); same-session speed CUDA
  91.7 ms f16 / 89.0 ms q8_0 vs 137.65 ms torch 3-step = 1.50x / 1.55x,
  Vulkan 179.9 / 178.2 ms, CPU 5.18 / 5.45 s. HF `moge3-{f16,q8_0}.gguf`
  replaced in place (700 tensors). Details: §3.11,
  `MoGe-3_EVALUATION.md` sixth status update, `benchmarks/RESULTS.md` §45.
- **2026-12-22 MoGe optional known-FoV input (official `infer(fov_x=...)`)**:
  `GeometricInputs::fov_x_deg` + fixed-focal `lm_shift_fixed()`; CLI
  `--fov-x deg` / `fov_x=deg` token on `--bin-list`/`--serve`; C ABI bumped to
  **v3** (`mapggml_prior_inputs.fov_x_deg`). Default (unset) path
  bit-identical; default auto-focal gate re-run 6/6 PASS each. Two-sided
  official `bench_moge_official.py --oracle` ETH3D subset 10: worst |delta|
  f16 / q8_0 = 0.002493 / 0.000560 (moge2), 0.000314 / 0.001973 (moge3);
  fov_x deviation/mae delta <= 2.4e-6. Evidence:
  `benchmarks/results/moge{2,3}/fov_x_oracle_2026-12-22.txt`; details
  `benchmarks/RESULTS.md` §44.
- **2026-12-21 C++ multimodal geometric priors + all-priors default arm**:
  (ABI note: this entry added C ABI v2 prior entry points; 2026-12-22 bumps
  the ABI to v3 with `fov_x_deg`.)
  converters retain every official geometric-encoder tensor (mapanything 896,
  pi3x 2289); `RuntimeOptions::geom_priors` selects native C++ branches
  (images-only graph preserved); CLI/C ABI v2 added (ABI v3 added
  `fov_x_deg`; ABI v4 added `mapggml_result.normal` + `return_per_step`
  per-step fields for MoGe-3; current ABI v5 added
  `mapggml_moge_infer_options` + image-grid setters); official output contract
  (`.ray_directions/.depth_along_ray/.depth_z/.intrinsics/.non_ambiguous_mask*`,
  mapanything `.local_points` = metric `pts3d_cam`, `.depth` = camera-z)
  emitted. Default fleet arm feeds mapanything / pi3x ALL available official
  ETH3D GT priors natively in C++ (oracle prior, explicitly labelled); the
  other five models remain images-only and the images-only arms are kept as
  ablation. Results: mapanything f16 AUC@5 55.4 → 98.3 / ATE 0.0235 → 0.0092
  / metric scale 0.163 → 0.036; pi3x f16 AUC@5 71.3 → 88.5 / ATE 0.0152 →
  0.0043 / pointmaps 0.0354 → 0.0117 / depth 0.0290 → 0.0062; C++ vs official
  PyTorch all-priors two-sided parity + 18/18 per-backend/tier prior gate;
  images-only gate re-run 9/9 PASS each; S=16 mapanything im2col chunk fix;
  Vulkan pi3x depth F32-profile auto-enable; pi3x `depths` corrected to
  z-depth; mapanything recon comparison realigned to z-depth (AbsRel
  0.0186). Scripts: `scripts/bench_multiview_fleet.py --prior auto`,
  `scripts/bench_multiview_torch.py --prior all|none`,
  `scripts/test_multimodal_parity.py`; docs/charts/reports regenerated.
  HuggingFace `Asher-1/multi_view_recon`: the 6 mapanything / pi3x GGUFs were
  replaced in place by the multimodal versions (2026-12-21) and the
  model-card README was re-synced to this document
  (`scripts/sync_hf_model_card.py`).
- **2026-12-17 multi-view protocol**: the cross-model accuracy ranking now
  uses **TDX-style ETH3D multi-view** (views 2/4/8/16, 50 sets = 1 per
  (scene,count) pair, official MapAnything ETH3DWAI sampler, same official
  metric code; §1.2) — the official dense-N-view benchmark's view sweep.
  The 130-set 2-view tables stay as the C++↔torch parity protocol (§1.2a;
  each card's §3). New scripts `scripts/bench_multiview_fleet.py` (C++
  f16/K per model) and `scripts/bench_multiview_torch.py` (official PyTorch
  check); `scripts/plot_fleet_comparison.py` now reads `results/fleet/multiview/*.json`
  + the `fleet_ref_7models.json` snapshot, adds
  `multiview_views_vs_metrics.png` and regenerates `fleet_summary.md`.
  MapAnything's low multi-view geometry is the checkpoint's images-only
  behaviour (its 2-view slice matches the 130-set row; official PyTorch
  reproduces all 50 sets; input ray embeddings are inactive and GT rays lift
  16-view AUC@5 46.55 → 59.85; paired nested walks show dense errors flat
  while pose degrades modestly — `benchmarks/results/fleet/README.md`,
  `benchmarks/results/fleet/mapanything_rootcause.json`).
- **2026-12-15 follow-up**: ggml upgraded 0.24.0 -> **0.27.0** (`a05c992`,
  2026-12-12) and the patch stack consolidated to **four per-backend patches**
  (`0001-ggml-generic`, `0002-ggml-cuda`, `0003-ggml-vulkan`, `0004-ggml-cpu`;
  2026-12-15). Vulkan NV_coopmat2 is **off by default** since 2026-12-10
  (accuracy: moge3 Vulkan f16 local_points 0.00683 -> 0.00044), with the
  moge2/moge3 gate thresholds recalibrated the same day (§3.10-3.11). MoGe's
  CPU gap was closed on 2026-12-15 by a direct 3x3 F32 conv (fused replicate
  pad + bias) and an explicit AVX2 4x3 F32 SGEMM microkernel (bit-exact):
  moge2 CPU 1.21 s f16 / 1.22 s q8_0 (1.31x / 1.30x torch), moge3 1.37 s /
  1.37 s (1.28x / 1.28x), all three backends now ahead of official torch
  (RESULTS §41). Fleet gate 69/69 PASS on the shipped binaries. The fleet
  CUDA/Vulkan latency rows of the seven multi-view models are unchanged
  (2026-11-27/28 sessions); their accuracy tables are unchanged (2026-11-27).
  The HuggingFace model-card README was synced to this document.
- **2026-11-28 follow-up**: the three CPU gate FAILs of the 11-27 run were
  closed by fixing the root cause (CPU activation quantization under
  quantized weights; encoder weights now dequantized to F32 at load on the
  CPU backend) — 57/57 PASS, thresholds untouched. mapanything q6_K, vggt-1b
  q5_K and the eight f32 GGUFs of the six older models were retired (local +
  HuggingFace, 41 -> 27 files); the CPU latency column was re-measured on the
  new binary. Later that day: pi4's f32 GGUF retired as well (27 -> 26 files,
  no model ships f32 any more) and mapanything shipped q5_K as its K tier —
  a size tier, 3/3 gate + 130-set bench (26 -> 27 files = 25 GGUFs); its three
  latency rows were re-measured for it (§1.1).
- **pi4 added** as the seventh model (f16/q8_0 on HuggingFace; its f32
  GGUF was retired on 2026-11-28 like every other f32).
- **Every official-protocol table re-measured on the current binary.** The
  graph numerics changed for every tier on 2026-10-17 (F16 weights staged as
  F32; every conv through the F32-im2col path). f16 columns are unchanged
  to <= 0.5% relative; the q8_0/q6_K/q5_K columns moved by up to ~5%
  (vggt-1b point AbsRel q8_0 +2.0%/q5_K −3.9%, omega ATE +1.8-2.1%).
- **Protocol unification**: pi3's two-sided table now uses 518x336 like the
  rest of the fleet (it was 518x392) and vggt-1b's f16 table now uses 518x336
  (it was 512x336, the bench script's default before the per-model override;
  its q8_0/q5_K tables were already at 518x336) — the torch and cpp columns of
  those two tables moved with the resolution.
- **torch environment**: the old tables were produced with torch
  2.6.0+cu124, the re-run with 2.7.1+cu126. mapanything's torch column
  reproduced bit-exactly under the new environment and pi3x's to 1e-6;
  omega's moved (AUC@5 79.23 -> 78.15, rot 0.556 -> 0.682 deg) with an
  unchanged dataset, so the shift is omega-specific rather than a
  torch-version effect; its cause was not isolated (the bench prints the same
  RoPE2D fallback for every arch).
- **Gate frames**: the 09-30/10-01 gate tables used random LCG frames; the
  current frames are real-image derived (teaser / kart extract), so the
  absolute med_rel floors are not comparable across dates.
- **Latency**: all 21 latency rows re-measured 2026-11-27 in one session
  under desktop load (the 09-24 numbers were exclusive-GPU); the f32 latency
  column of the six older models is gone with the f32 GGUFs (pi4's f32
  column is kept above as the retired record); mapanything's three rows were
  re-measured 2026-11-28 in a heavier session (§1.1).
  Why the f16 column looks slower than in the old edition: a paired A/B of
  the current binary against the 2026-10-06 tree, alternating two rounds in
  one session, shows the CUDA f16 tier +14% (dust3r) to +43-47% (pi3,
  omega) — the 2026-10-17 F32 staging of F16 weights — while the q8_0/K
  tiers stay within +-5% (vggt-1b +5-8%); on Vulkan the round-to-round
  spread is 5-13% and the two-round means are −1 to −10% for omega/pi3
  (the Vulkan levers lev12-17 landed in that window), +2-6% for pi3x,
  and +4-13% for dust3r, mapanything and vggt-1b — small and not
  attributed to a single lever.
  Tables: `benchmarks/results/latency_ab_2026-11-27.md`.
- **GGUF sizes** are now measured file sizes (the old figures were
  estimates: e.g. omega f16 2.18 -> 2.29 GB, pi4 f32 1.66 -> 2.00 GB).
