#!/usr/bin/env python3
"""Upload shipped GGUFs to the HuggingFace model repo.

Deliberately takes FILE PATHS rather than `--model <alias> --quants ...`: the
alias -> gguf-stem mapping already lives in `run_mapggml.sh` (`model_info`) and
the shipped-tier set in `scripts/plot_charts_model.py` (`SHIPPED`), and a third
copy here would drift. Pass exactly the files you mean to publish.

Every file is checked before anything is sent: it must be a readable GGUF whose
`general.architecture` matches the one implied by its filename, and it must not
be a truncated stub. Uploads are idempotent — a file already present on the hub
with the same size is skipped unless `--force` is given.

  # dry run first (no network write)
  python3 scripts/upload_gguf_to_hf.py --dry-run models/gguf/moge2-f16.gguf

  # publish
  python3 scripts/upload_gguf_to_hf.py \\
      --message "Add moge2 GGUF (gate 6/6 PASS, 63/63 fleet)" \\
      models/gguf/moge2-f16.gguf models/gguf/moge2-q8_0.gguf

Auth: the usual `~/.cache/huggingface/token` or `$HF_TOKEN`. The token needs
write access to `--repo` (default `Asher-1/multi_view_recon`).
"""
import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_url
from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError

DEFAULT_REPO = "Asher-1/multi_view_recon"
MIN_BYTES = 1_000_000  # a truncated download is never publishable


def arch_of(path: Path) -> str:
    """`general.architecture` of a GGUF, read through the `gguf` reader."""
    try:
        from gguf import GGUFReader
    except ImportError:
        sys.exit("error: the `gguf` package is required to validate the files "
                 "(pip install gguf)")
    reader = GGUFReader(str(path))
    field = reader.fields.get("general.architecture")
    if field is None:
        sys.exit(f"error: {path} has no general.architecture (not a model GGUF?)")
    # GGUFReader exposes string fields as a list of one byte-encoded part.
    raw = field.parts[field.data[0]]
    return bytes(raw).decode("utf-8", "replace")


def expected_arch(stem: str) -> str | None:
    """Architecture implied by the filename stem.

    `vggt-omega-1b-512` -> `vggt_omega`, `vggt-1b` -> `vggt`, `pi3x` -> `pi3x`.
    Returns None when the stem is not recognised, so the caller can skip the
    cross-check instead of guessing wrong.
    """
    if stem.startswith("vggt-omega"):
        return "vggt_omega"
    if stem.startswith("vggt-"):
        return "vggt"
    for known in ("moge2", "moge3", "mapanything", "dust3r", "pi3x", "pi4", "pi3"):
        if stem == known or stem.startswith(known + "-"):
            return known
    return None


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="GGUF paths to publish")
    ap.add_argument("--repo", default=DEFAULT_REPO,
                    help=f"HuggingFace repo id (default {DEFAULT_REPO})")
    ap.add_argument("--message", default=None,
                    help="commit message (default: derived from the file list)")
    ap.add_argument("--force", action="store_true",
                    help="re-upload even if the hub already has the same size")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate only; never touch the network")
    args = ap.parse_args()

    paths = [Path(f) for f in args.files]
    for p in paths:
        if not p.is_file():
            sys.exit(f"error: {p} does not exist")
        if p.stat().st_size < MIN_BYTES:
            sys.exit(f"error: {p} is {p.stat().st_size} B — truncated?")

    # One architecture per invocation: a mixed upload would land as one commit
    # whose message cannot describe it, and a wrong --message is worse than
    # two calls.
    arches = {}
    for p in paths:
        a = arch_of(p)
        want = expected_arch(p.stem)
        if want is not None and want != a:
            sys.exit(f"error: {p.name} says architecture {a!r} but its name "
                     f"implies {want!r} — refusing to publish")
        arches.setdefault(a, []).append(p)
    if len(arches) > 1:
        sys.exit("error: mixed architectures in one upload "
                 f"({sorted(arches)}); run one invocation per architecture")

    arch = next(iter(arches))
    message = args.message or f"Add {arch} GGUF ({', '.join(p.name for p in paths)})"

    for p in paths:
        print(f"  {p.name}  {p.stat().st_size / 2**30:.2f} GiB  arch={arch}")

    if args.dry_run:
        print(f"dry run: would upload {len(paths)} file(s) to {args.repo}")
        print(f"         message: {message}")
        return

    api = HfApi()
    try:
        existing = set(api.list_repo_files(args.repo))
    except RepositoryNotFoundError:
        sys.exit(f"error: repo {args.repo} not found (or the token cannot see it)")

    todo = []
    for p in paths:
        if p.name in existing and not args.force:
            # Size probe: a same-name file of a different size is a REPLACEMENT,
            # not a duplicate — silently skipping it would hide a bad publish.
            try:
                info = api.get_paths_info(args.repo, [p.name])[0]
                if info.size == p.stat().st_size:
                    print(f"skip (already on the hub, same size): {p.name}")
                    continue
                print(f"note: {p.name} exists with a DIFFERENT size "
                      f"({info.size} vs {p.stat().st_size}) — re-uploading")
            except (EntryNotFoundError, IndexError):
                pass
        todo.append(p)

    if not todo:
        print("nothing to do")
        return

    for p in todo:
        print(f"uploading {p.name} ...")
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=p.name,
            repo_id=args.repo,
            commit_message=message,
        )
        print(f"  done: {hf_hub_url(args.repo, p.name)}")

    print(f"uploaded {len(todo)} file(s) to {args.repo}")


if __name__ == "__main__":
    main()
