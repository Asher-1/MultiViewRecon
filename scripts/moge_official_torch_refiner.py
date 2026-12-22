#!/usr/bin/env python3
"""Official MoGe-3 torch baseline wrapper with the flex_gemm Triton shim.

`moge/scripts/eval_baseline.py` imports the file passed to `--baseline` and
reads its `Baseline` click command. Importing `moge.model.v3` pulls in
`flex_gemm` through `sparse_unet.py`; on Triton 3.2.0 the refiner's 27
submanifold taps silently collapse to 3 unless `scripts/moge_flexgemm_shim.py`
is imported BEFORE the first kernel launch (see its docstring). This wrapper
installs the shim (idempotent + self-verifying; a no-op on correct Triton
builds such as 3.7.1) and re-exports the untouched upstream baseline class.

`bench_moge_official.py` selects it automatically when the arch's refine_steps
is non-zero and puts `scripts/` on PYTHONPATH.
"""
import moge_flexgemm_shim  # noqa: F401  (side-effect import; must precede v3)

from baselines.moge import Baseline  # noqa: E402,F401
