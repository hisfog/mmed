#!/usr/bin/env python
"""Find and repair holes in a downloaded OME-TIFF.

The earlier AWS-CLI downloads here could report success while leaving zero
ranges in the file, so a file can match the object's length and still fail to
decode. Every tile/strip segment is decoded; the ones that fail or start with
zeros are re-fetched by exact byte range and written back in place. The file's
multipart ETag is the final check.

    python scripts/orion_repair.py --path RAW/CRC01/xxx-registered.ome.tif \
        --key data/CRC01/xxx-registered.ome.tif --etag dcccebd7...-123
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.orion_download import BUCKET, client, verify_etag  # noqa: E402

import imagecodecs  # noqa: E402
import tifffile  # noqa: E402

DECODERS = {
    tifffile.COMPRESSION.JPEG: imagecodecs.jpeg8_decode,
    tifffile.COMPRESSION.ADOBE_DEFLATE: imagecodecs.zlib_decode,
    tifffile.COMPRESSION.DEFLATE: imagecodecs.zlib_decode,
    tifffile.COMPRESSION.ZSTD: imagecodecs.zstd_decode,
    tifffile.COMPRESSION.LZW: imagecodecs.lzw_decode,
}


def segments(path: str) -> list[tuple[int, int]]:
    """(offset, bytecount) of every tile/strip in every page of the file."""
    out = []
    with tifffile.TiffFile(path) as t:
        for page in t.pages:
            if getattr(page, "is_tiled", False):
                offs = np.atleast_1d(page.dataoffsets)
                cnts = np.atleast_1d(page.databytecounts)
            else:
                offs = np.atleast_1d(page.dataoffsets)
                cnts = np.atleast_1d(page.databytecounts)
            for o, c in zip(offs.tolist(), cnts.tolist()):
                if c > 0:
                    out.append((int(o), int(c)))
    return sorted(set(out))


def bad_segments(path: str, segs, workers: int = 8) -> list[tuple[int, int]]:
    import tifffile as tf

    compressions = {}
    with tf.TiffFile(path) as t:
        for page, seg in zip(t.pages, [None]):
            pass
        # map each page's segments to its compression
        for page in t.pages:
            offs = np.atleast_1d(page.dataoffsets).tolist()
            cnts = np.atleast_1d(page.databytecounts).tolist()
            for o, c in zip(offs, cnts):
                if c > 0:
                    compressions[int(o)] = (page.compression, c)

    bad = []

    def check(seg):
        off, cnt = seg
        with open(path, "rb") as f:
            f.seek(off)
            data = f.read(cnt)
        if len(data) != cnt or data[:2] == b"\x00\x00" or data.strip(b"\x00") == b"":
            return seg
        comp = compressions.get(off, (None, cnt))[0]
        dec = DECODERS.get(comp)
        if dec is None:
            return None
        try:
            dec(data)
        except Exception:  # noqa: BLE001
            return seg
        return None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(check, segs):
            if r:
                bad.append(r)
    return bad


def repair(path: str, key: str, segs, retries: int = 4) -> int:
    c = client()
    fd = os.open(path, os.O_RDWR)
    fixed = 0
    try:
        for off, cnt in segs:
            for attempt in range(retries):
                try:
                    r = c.get_object(
                        Bucket=BUCKET, Key=key, Range=f"bytes={off}-{off + cnt - 1}"
                    )
                    body = r["Body"].read()
                    if len(body) != cnt:
                        raise IOError(f"short read {len(body)} != {cnt}")
                    os.pwrite(fd, body, off)
                    fixed += 1
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == retries - 1:
                        raise SystemExit(f"segment @{off} failed: {e}")
                    time.sleep(2 ** attempt)
    finally:
        os.close(fd)
    return fixed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--path", required=True)
    ap.add_argument("--key", required=True, help="S3 key, e.g. data/CRC01/xxx.ome.tif")
    ap.add_argument("--etag", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    size = os.path.getsize(args.path)
    segs = segments(args.path)
    print(f"{os.path.basename(args.path)}: {size:,} B, {len(segs):,} segments")
    for rnd in range(args.rounds):
        t0 = time.time()
        bad = bad_segments(args.path, segs)
        print(f"round {rnd}: {len(bad)} bad segments ({time.time()-t0:.0f}s)")
        if not bad:
            break
        if args.check_only:
            for off, cnt in bad[:20]:
                print(f"  bad @{off} len={cnt}")
            return 1
        nbytes = sum(c for _, c in bad)
        print(f"  re-fetching {nbytes/1e6:.1f} MB over {len(bad)} ranges")
        fixed = repair(args.path, args.key, bad)
        print(f"  patched {fixed} segments ({time.time()-t0:.0f}s)")

    ok = verify_etag(args.path, args.etag, 1 << 21)
    print(f"etag: {'ok' if ok else 'MISMATCH'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
