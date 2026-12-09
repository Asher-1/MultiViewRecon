#!/usr/bin/env python3
"""Resolve an interpreter + PYTHONPATH able to run the OFFICIAL MoGe harness.

Why this module exists
----------------------
The official harness (`moge/scripts/eval_baseline.py` driving
`baselines/moge.py`) needs a CUDA torch plus `utils3d_moge`. The MoGe-3 path
additionally needs `flex_gemm` (Triton), because `moge/model/v3.py` imports it
at MODULE scope through `moge/model/modules/sparse_unet.py` — even at
`refine_steps=0`, where the refiner is never built and no Triton kernel ever
runs.

No single interpreter on this machine has all three:

    interpreter            torch              cuda   utils3d_moge  flex_gemm
    ~/.venvs/moge-cuda     2.6.0+cu124        yes    yes           no
    ~/anaconda3/.../python3.13  2.7.1+cu126   yes    no            yes
    /usr/bin/python3       (cpu)              no     yes           no

`utils3d_moge` 1.7 is pure Python (1.8 MB, no `.so`), so the fix is to symlink
that package ALONE into a shim directory and prepend it to PYTHONPATH.

Symlinking the package alone is load-bearing: prepending the donor's whole
site-packages shadows the target interpreter's own `torch`, and the import
dies with "PyTorch has loaded the `torch/_C` folder of the PyTorch repository
rather than the C extensions". Only the specific missing package may cross
the boundary, and only after a verification import proves the combination
works.

`flex_gemm` is deliberately NOT shimmable: it is a Triton extension whose
import-time behaviour depends on the host torch, so a foreign copy would be a
lie. A CUDA interpreter without it simply cannot run the v3 path.

Public API
----------
`resolve(need_flex_gemm=False) -> (interpreter, extra_pythonpath)`
    `extra_pythonpath` is "" when the interpreter already satisfies
    everything, else the shim directory to prepend.
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Modules the official harness needs, split by whether a foreign copy is safe.
# `pipeline` is `moge/test/dataloader.py`'s `import pipeline` (a top-level
# package, not `moge.pipeline`) — pure Python, 120 KB, no `.so`.
PURE_PYTHON_DEPS = ("utils3d_moge", "pipeline")
COMPILED_DEPS = ("flex_gemm",)

# Never shim these, whatever the import probe reports. A foreign `torch` or
# `numpy` would shadow the target interpreter's own build and turn a missing
# optional dependency into a silently wrong numeric stack.
NEVER_SHIM = frozenset({
    "torch", "numpy", "scipy", "triton", "flex_gemm", "utils3d_moge", "pipeline",
    "PIL", "cv2", "click", "matplotlib",
})

# The import chain the harness actually exercises, per torch model version.
# Probed as a whole so every missing dependency surfaces in ONE pass instead of
# one per bench attempt.
_IMPORT_PROBE = r"""
import importlib, sys
sys.path.insert(0, sys.argv[1])
for m in ("moge.test.dataloader", "moge.test.metrics", "moge.test.baseline",
          "moge.model.%s"):
    importlib.import_module(m)
print("OK")
"""

_MISSING_RE = re.compile(r"No module named '([A-Za-z_][A-Za-z0-9_]*)'")

# Each round costs one harness-import subprocess (~10-20 s). The chain is
# shallow, so a handful of rounds is generous; a higher number would just turn
# a genuine environment problem into a long silent loop.
_MAX_SHIM_ROUNDS = 8

# Probe runs with PYTHONPATH stripped so the answer describes the interpreter
# itself, not whatever the caller happened to export.
_PROBE = r"""
import importlib.util as u, json
mods = %r
out = {"modules": {m: u.find_spec(m) is not None for m in mods}}
try:
    import torch
    out["torch"] = torch.__version__
    out["cuda"] = bool(torch.cuda.is_available())
except Exception:
    out["torch"] = None
    out["cuda"] = False
print(json.dumps(out))
"""

_PKG_DIR = r"""
import importlib.util as u, json, sys
m = sys.argv[1]
spec = u.find_spec(m)
print(json.dumps({"ok": spec is not None,
                  "dir": (spec.submodule_search_locations or [None])[0]
                          if spec else None}))
"""


def _clean_env() -> Dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return env


def _candidates() -> List[str]:
    """Every interpreter worth probing, most-preferred first.

    `MAPGGML_PYTHON` wins outright: it is the repo-wide convention for
    "the interpreter that has CUDA torch" (run_mapggml.sh's pi4 spy uses it),
    so an explicit choice must never be second-guessed by the scan.
    """
    out: List[str] = []
    explicit = os.environ.get("MAPGGML_PYTHON")
    if explicit:
        out.append(explicit)
    # `glob`, not `Path.glob`: the latter rejects absolute patterns, and these
    # have to be absolute so an explicit `MAPGGML_PYTHON` can never be
    # shadowed by a relative-path accident.
    for pattern in ("~/.venvs/*/bin/python3", "~/anaconda3/envs/*/bin/python3"):
        out += sorted(glob.glob(os.path.expanduser(pattern)))
    out += ["/usr/bin/python3", sys.executable]

    seen, uniq = set(), []
    for c in out:
        try:
            key = str(Path(c).resolve())
        except OSError:
            key = c
        if key in seen or not os.access(c, os.X_OK):
            continue
        seen.add(key)
        uniq.append(c)
    return uniq


def probe(interp: str, modules: Tuple[str, ...]) -> Optional[dict]:
    """What `interp` can do on its own, or None if it is not usable."""
    try:
        r = subprocess.run([interp, "-c", _PROBE % (list(modules),)],
                           capture_output=True, text=True, timeout=180,
                           env=_clean_env())
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None


def _package_dir(interp: str, module: str) -> Optional[str]:
    try:
        r = subprocess.run([interp, "-c", _PKG_DIR, module],
                           capture_output=True, text=True, timeout=180,
                           env=_clean_env())
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0:
        return None
    try:
        d = json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None
    return d["dir"] if d.get("ok") else None


def _build_shim(missing: List[str], candidates: List[str]) -> Optional[str]:
    """Symlink each missing pure-python package into a shim dir.

    The dir is rebuilt from scratch on every call: it is a cache, and a stale
    symlink pointing at a removed donor would fail in a confusing way much
    later.
    """
    shim = Path(tempfile.gettempdir()) / "mapggml_moge_deps"
    if shim.exists():
        for child in shim.iterdir():
            if child.is_symlink() or child.is_file():
                child.unlink()
    shim.mkdir(parents=True, exist_ok=True)

    for module in missing:
        donor = None
        for c in candidates:
            d = _package_dir(c, module)
            if d:
                donor = d
                break
        if donor is None:
            return None
        (shim / module).symlink_to(donor, target_is_directory=True)
    return str(shim)


def _import_probe(interp: str, moge_src: str, shim: str,
                  version: str) -> Optional[str]:
    """`"OK"`, the name of a missing top-level module, or None if unparseable."""
    env = _clean_env()
    env["PYTHONPATH"] = ":".join([moge_src] + ([shim] if shim else []))
    try:
        r = subprocess.run(
            [interp, "-c", _IMPORT_PROBE % version, moge_src],
            capture_output=True, text=True, timeout=600, env=env)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode == 0:
        return "OK"
    m = _MISSING_RE.search(r.stderr)
    return m.group(1) if m else None


def _is_pure_python(pkg_dir: str) -> bool:
    """No compiled extension anywhere in the package tree."""
    return not any(Path(pkg_dir).rglob("*.so")) and \
        not any(Path(pkg_dir).rglob("*.pyd"))


def resolve(need_flex_gemm: bool = False, moge_src: Optional[str] = None,
            version: str = "v2") -> Tuple[str, str]:
    """Return `(interpreter, extra_pythonpath)` for the official harness.

    When `moge_src` is given, the harness's real import chain is probed and any
    further missing top-level pure-python package is shimmed from a donor
    interpreter, up to `_MAX_SHIM_ROUNDS`. Each addition is printed: a shim is
    a cross-environment borrow and must stay visible in the log.
    """
    required = list(PURE_PYTHON_DEPS)
    if need_flex_gemm:
        required += list(COMPILED_DEPS)
    modules = tuple(required)
    candidates = _candidates()
    probes = {c: probe(c, modules) for c in candidates}

    # 1) An interpreter that already satisfies everything: no shim, no risk.
    chosen = shim = None
    for c in candidates:
        p = probes[c]
        if p and p["cuda"] and all(p["modules"].get(m) for m in required):
            chosen, shim = c, ""
            break

    # 2) A CUDA interpreter whose only gaps are pure-python packages.
    if chosen is None:
        for c in candidates:
            p = probes[c]
            if not p or not p["cuda"]:
                continue
            missing = [m for m in required if not p["modules"].get(m)]
            if any(m in COMPILED_DEPS for m in missing):
                continue  # a foreign Triton extension would be a lie
            s = _build_shim(missing, candidates)
            if not s:
                continue
            # Prove the combination imports before handing it back: a shim that
            # merely exists is not evidence that it works.
            env = _clean_env()
            env["PYTHONPATH"] = s
            try:
                r = subprocess.run([c, "-c", _PROBE % (list(modules),)],
                                   capture_output=True, text=True, timeout=300,
                                   env=env)
                ok = r.returncode == 0 and json.loads(
                    r.stdout.strip().splitlines()[-1])["modules"]
            except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
                ok = False
            if ok and all(ok.get(m) for m in required):
                chosen, shim = c, s
                break

    if chosen is None:
        raise SystemExit(
            "no interpreter can run the official MoGe harness.\n"
            f"  required: CUDA torch + {' + '.join(required)}\n"
            "  probed:\n" + "\n".join(
                f"    {c}: torch={probes[c]['torch'] if probes[c] else None} "
                f"cuda={probes[c]['cuda'] if probes[c] else None} "
                f"modules={probes[c]['modules'] if probes[c] else None}"
                for c in candidates) +
            "\n  set MAPGGML_PYTHON to an interpreter that qualifies.")

    if moge_src is None:
        return chosen, shim

    # 3) Walk the harness's real import chain and shim whatever else is pure
    #    python and donor-available.
    for _ in range(_MAX_SHIM_ROUNDS):
        missing = _import_probe(chosen, moge_src, shim, version)
        if missing == "OK":
            return chosen, shim
        if missing is None:
            raise SystemExit(
                f"the official harness failed to import under {chosen} for a "
                f"reason other than a missing module; run the probe by hand:\n"
                f"  PYTHONPATH={moge_src}{':' + shim if shim else ''} "
                f"{chosen} -c 'import moge.test.dataloader'")
        if missing in NEVER_SHIM:
            raise SystemExit(
                f"the official harness needs {missing!r}, which is missing from "
                f"{chosen} and is deliberately never shimmed (a foreign copy "
                f"would shadow this interpreter's own build). Install it there.")
        donor = None
        for c in candidates:
            d = _package_dir(c, missing)
            if d and _is_pure_python(d):
                donor = d
                break
        if donor is None:
            raise SystemExit(
                f"the official harness needs {missing!r}; no probed interpreter "
                f"has a pure-python copy to borrow. Install it into {chosen}.")
        if not shim:
            shim = str(Path(tempfile.gettempdir()) / "mapggml_moge_deps")
            Path(shim).mkdir(parents=True, exist_ok=True)
        link = Path(shim) / missing
        if not link.exists():
            link.symlink_to(donor, target_is_directory=True)
            print(f"shim: {missing} -> {donor}", flush=True)
    raise SystemExit(
        f"still missing dependencies after {_MAX_SHIM_ROUNDS} shim rounds")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(
        description="report the interpreter + PYTHONPATH for the official "
                    "MoGe harness")
    ap.add_argument("--flex-gemm", action="store_true",
                    help="require flex_gemm (the v3 path)")
    ap.add_argument("--moge-src", default=None,
                    help="probe the harness's real import chain and shim any "
                         "further pure-python dependency")
    ap.add_argument("--version", default="v2", choices=["v2", "v3"])
    a = ap.parse_args()
    interp, shim = resolve(need_flex_gemm=a.flex_gemm, moge_src=a.moge_src,
                           version=a.version)
    print(f"MAPGGML_MOGE_PYTHON={interp}")
    print(f"MAPGGML_MOGE_PYTHONPATH={shim}")
    p = probe(interp, tuple(PURE_PYTHON_DEPS + COMPILED_DEPS))
    print(f"# native: torch={p['torch']} cuda={p['cuda']} modules={p['modules']}")
