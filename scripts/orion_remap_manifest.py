#!/usr/bin/env python
"""Rewrite a patch manifest's absolute paths for a different mount point.

The manifest is built where the data lives (e.g. the jupyter container sees the
GPFS share at ``/mnt/shared-storage-gpfs2/wangyouhong/...``) but the GPU pod
may see the same share under ``/nfs/mnt/shared-storage-gpfs2/...``. Every path
column (he_path, mif_path, ...) is rewritten by prefix substitution.

    python scripts/orion_remap_manifest.py manifest.csv out.csv \
        --from /mnt/shared-storage-gpfs2/wangyouhong/mmed-orion \
        --to   /nfs/mnt/shared-storage-gpfs2/wangyouhong/mmed-orion
"""

from __future__ import annotations

import argparse
import csv


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--from", dest="old", required=True)
    ap.add_argument("--to", dest="new", required=True)
    args = ap.parse_args()

    old = args.old.rstrip("/")
    new = args.new.rstrip("/")
    n = 0
    with open(args.src, newline="") as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0].keys()) if rows else []
    for r in rows:
        for k in fields:
            if k.endswith("_path") and r[k].startswith(old):
                r[k] = new + r[k][len(old):]
                n += 1
    with open(args.dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"rewrote {n} paths across {len(rows)} rows -> {args.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
