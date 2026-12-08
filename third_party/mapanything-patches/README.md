# mapanything-src patches

`third_party/mapanything-src` is the **upstream** `facebookresearch/map-anything`
repository, pinned by gitlink. It is never hand-edited: every local change lives
here as a numbered patch and is applied idempotently by
`scripts/apply_mapanything_patches.sh` (the same contract
`scripts/apply_ggml_patches.sh` has for `third_party/ggml`).

Only top-level `*.patch` files are applied; subdirectories are archives.

## Stack

| Patch | Scope | What it does |
|---|---|---|
| `0001-mapanything-local-delta.patch` | python | The complete local delta over the pinned upstream commit — 5 files, +7/-9. |

## Why a patch and not a fork

The pinned upstream commit (`3d10cf7`, "Secure Gradio prediction loading and
state (#165)") is upstream `main` at the time of writing, and the local delta is
tiny, so a fork would carry a whole duplicated history for five files. The delta
is kept as a patch for the same reason the ggml stack is: the submodule stays
byte-identical to upstream, and every deviation is reviewable in one place.

## Patch contents

`0001` is a squashed delta of the two local commits that ever touched upstream
files (`a1c5c55 update docs`, `0259dbe add pi4 with ggml support`):

| File | Change |
|---|---|
| `mapanything/utils/metrics.py` | **Bug fix**: `np.linalg.linalg.svd` -> `np.linalg.svd` in `align()`. The upstream spelling raises `AttributeError` the moment the function is called. |
| `data_processing/download_and_extract_benchmarking_data.py` | `--output_dir` becomes optional, defaulting to `<repo-root>/data/map-anything-benchmarking`. The default resolves through `parents[3]` because this file lives at `third_party/mapanything-src/data_processing/`. |
| `benchmarking/calibration/README.md` | Documents the new default. |
| `benchmarking/dense_n_view/README.md` | Documents the new default. |
| `data_processing/README.md` | Documents the new default. |

The three README hunks and the `--output_dir` hunk are one logical change
(README + code agree on the default); the `metrics.py` hunk is independent.

## Verifying

```bash
git submodule update --init third_party/mapanything-src
bash scripts/apply_mapanything_patches.sh          # -> "applied: 0001-..."
git -C third_party/mapanything-src diff --stat      # 5 files, +7/-9
```

The reverse check is the idempotency probe: re-running the script after it has
applied must print `patch already applied (reverse-check ok)` and exit 0.

Unlike the ggml stack these patches never edit each other's lines, so
`apply_mapanything_patches.sh` treats "neither forward nor reverse applies" as
a hard error (wrong submodule commit) instead of skipping as superseded.
