#!/usr/bin/env python3
"""Render `models/MODEL_CARDS.md` into the HuggingFace model-card README.

The hub repo (`Asher-1/multi_view_recon`) hosts a copy of the model card with
every repo-relative link rewritten to a GitHub URL (images -> `/raw/main/...`,
documents -> `/blob/main/...`) plus a header describing the files in the hub
repo. Keeping the transform here makes the mirror reproducible instead of a
hand edit.

  # write the rendered README locally
  python3 scripts/sync_hf_model_card.py --out /tmp/README_hf.md

  # publish it (needs HF write auth; respects HTTPS_PROXY / HF_ENDPOINT)
  python3 scripts/sync_hf_model_card.py --upload \\
      --message "Sync model card README to 2026-12-21 multimodal state"
"""
import argparse
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC = REPO_ROOT / "models" / "MODEL_CARDS.md"
DEFAULT_REPO = "Asher-1/multi_view_recon"
GITHUB = "https://github.com/Asher-1/MultiViewRecon"

HF_HEADER = f"# Github: {GITHUB}\n\n"
HF_BLOCK = f"""
> **This HuggingFace repository (`{DEFAULT_REPO}`)** holds the
> GGUF files the MultiViewRecon C++ runtime loads. This page is the model
> card of the source tree (`models/MODEL_CARDS.md`), with relative links
> rewritten to GitHub URLs. The source tree (C++ CLI, converters, gate and
> benchmark tooling, charts) lives at
> <{GITHUB}>.
>
> **Files in this repository (32 GGUFs)**: the 29 shipped MultiViewRecon
> GGUFs — `vggt-omega-1b-512-*`, `vggt-omega-1b-416-reproduce-*`,
> `vggt-omega-1b-256-text-*` (f16/q8_0/q6_K), `vggt-1b-*` (f16/q8_0),
> `pi3-*` (f16/q8_0/q5_K), `pi3x-*` (f16/q8_0/q6_K; multimodal
> geometric-prior encoder included since 2026-12-21), `pi4-*` (f16/q8_0),
> `mapanything-*` (f16/q8_0/q5_K; multimodal geometric-prior encoders
> included since 2026-12-21), `dust3r-*` (f16/q8_0/q6_K), `moge2-*`
> (f16/q8_0), `moge3-*` (f16/q8_0; 3-step Sparse3DUNet refiner included
> since 2026-12-22) — plus 3 GGUFs of the sibling
> `loopmap-ggml` project (`loopmap-f16.gguf`, `loopmap-q8_0.gguf`,
> `loopmap-tiny-f32.gguf`; not part of the nine MultiViewRecon models —
> see <https://github.com/Asher-1/loopmap-ggml>).

"""

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg")


def render() -> str:
    lines = SRC.read_text(encoding="utf-8").splitlines(keepends=True)
    idx = next(i for i, line in enumerate(lines) if line.startswith("# MODEL CARDS"))
    out = HF_HEADER + lines[idx] + HF_BLOCK + "".join(lines[idx + 1:])

    def rewrite(match: re.Match[str]) -> str:
        target = match.group(1)
        if not target.startswith("../"):
            return match.group(0)
        rel = target[3:]
        kind = "raw" if rel.lower().endswith(IMAGE_SUFFIXES) else "blob"
        return f"]({GITHUB}/{kind}/main/{rel})"

    out = re.sub(r"\]\(([^)]+)\)", rewrite, out)
    leftover = [t for t in re.findall(r"\]\(([^)]+)\)", out)
                if not t.startswith("http")]
    if leftover:
        raise SystemExit(f"error: unrewritten relative links: {leftover[:5]}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None,
                    help="write the rendered README to this path")
    ap.add_argument("--upload", action="store_true",
                    help="upload the rendered README to the hub repo")
    ap.add_argument("--repo", default=DEFAULT_REPO,
                    help=f"HuggingFace repo id (default {DEFAULT_REPO})")
    ap.add_argument("--message", default="Sync model card README from MODEL_CARDS.md",
                    help="hub commit message")
    args = ap.parse_args()

    text = render()
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out} ({len(text.encode())} bytes)")
    if args.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        tmp = Path("/tmp/MODEL_CARDS_hf_upload.md")
        tmp.write_text(text, encoding="utf-8")
        api.upload_file(path_or_fileobj=str(tmp), path_in_repo="README.md",
                        repo_id=args.repo, commit_message=args.message)
        print(f"uploaded README.md to {args.repo}")
    if not args.out and not args.upload:
        print(text, end="")


if __name__ == "__main__":
    main()
