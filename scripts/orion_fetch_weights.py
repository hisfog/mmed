#!/usr/bin/env python
"""Stage ViT encoder weights from HuggingFace onto GPFS.

The GPU pods have no egress, so weights are fetched here (rada has the proxy)
and loaded by the pod from a local path. Run with `~/proxy_set.sh` sourced.

    python scripts/orion_fetch_weights.py --repo bioptimus/H-optimus-0
    python scripts/orion_fetch_weights.py --repo facebook/dinov2-large
"""

from __future__ import annotations

import argparse
import os
import sys

from huggingface_hub import snapshot_download

DEFAULT_ROOT = "/mnt/shared-storage-gpfs2/wangyouhong/mmed-orion/models"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, help="HuggingFace repo id")
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--revision", default="main")
    args = ap.parse_args()

    dest = os.path.join(args.root, args.repo.replace("/", "__"))
    if os.path.exists(dest) and os.listdir(dest):
        print(f"skip {args.repo}: {dest} already populated", flush=True)
        return 0
    os.makedirs(dest, exist_ok=True)
    print(f"fetching {args.repo} -> {dest}", flush=True)
    # Vision backbones only need config + weights + preprocessor; grab any
    # custom modeling .py too (some ViTs need trust_remote_code).
    snapshot_download(
        repo_id=args.repo,
        revision=args.revision,
        local_dir=dest,
        allow_patterns=[
            "*.json", "*.safetensors", "*.bin", "*.model", "config*",
            "*.py", "*.txt", "*.md",
        ],
    )
    print(f"done: {args.repo} -> {dest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())