#!/usr/bin/env python
"""Resumable, parallel, verified downloads from the public Orion-CRC bucket.

The AWS CLI hangs for minutes at the end of large anonymous downloads here and
leaves a full-size temp file behind, so this does the ranged GETs itself:
chunks are written at their offsets into the final file, finished chunks are
recorded in a ``<name>.parts`` sidecar, and the assembled file's multipart
ETag is checked before the ``.parts`` file is removed.

    python scripts/orion_download.py --slide CRC01 --want mask,csv
    python scripts/orion_download.py --slide CRC02 CRC03 --want all
    python scripts/orion_download.py --out RAW_ROOT --slide CRC01 --verify-only

Anonymous access (``--no-sign-request`` equivalent); needs HTTPS_PROXY set,
which ``~/proxy_set.sh`` does.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import boto3
from boto3.s3.transfer import TransferConfig  # noqa: F401  (doc anchor)
from botocore import UNSIGNED
from botocore.config import Config

BUCKET = "lin-2023-orion-crc"
PREFIX = "data"
DEFAULT_ROOT = "/mnt/shared-storage-gpfs2/wangyouhong/mmed-orion/raw"

SUFFIXES = {
    "he": "-registered.ome.tif",
    "mask": "-mask.ome.tif",
    "csv": ".csv",
    "mif": "-mIF.ome.tif",
}

_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def client():
    return boto3.client(
        "s3",
        region_name="us-east-1",
        config=Config(
            signature_version=UNSIGNED,
            # The internal proxy sometimes accepts a request and then never
            # delivers the body; a read timeout turns that into a retry
            # instead of a silently hung chunk.
            connect_timeout=20,
            read_timeout=60,
            retries={"max_attempts": 5, "mode": "standard"},
            max_pool_connections=512,
        ),
    )


def list_slide(c, slide: str) -> dict[str, tuple[str, int, str]]:
    """filename -> (key, size, etag) for the slide prefix."""
    out: dict[str, tuple[str, int, str]] = {}
    tok = None
    while True:
        kw = {"Bucket": BUCKET, "Prefix": f"{PREFIX}/{slide}/"}
        if tok:
            kw["ContinuationToken"] = tok
        r = c.list_objects_v2(**kw)
        for o in r.get("Contents", []):
            name = o["Key"].rsplit("/", 1)[-1]
            out[name] = (o["Key"], o["Size"], o["ETag"].strip('"'))
        if not r.get("IsTruncated"):
            break
        tok = r.get("NextContinuationToken")
    return out


def pick(slide_files, want: list[str]) -> list[tuple[str, str, int, str]]:
    chosen = []
    for name, (key, size, etag) in sorted(slide_files.items()):
        if name == "markers.csv":
            if "markers" in want:
                chosen.append((name, key, size, etag))
            continue
        for w in want:
            if w == "markers":
                continue
            if w == "all" or name.endswith(SUFFIXES[w]):
                chosen.append((name, key, size, etag))
                break
    return chosen


def md5_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _md5_parts(path: str, n: int, ps: int) -> str:
    size = os.path.getsize(path)
    h = hashlib.md5()
    with open(path, "rb") as f:
        for i in range(n):
            left = min(ps, size - i * ps)
            hh = hashlib.md5()
            while left:
                b = f.read(min(left, 1 << 20))
                if not b:
                    return ""
                hh.update(b)
                left -= len(b)
            h.update(hh.digest())
    return h.hexdigest()


def verify_etag(path: str, etag: str, part_size: int) -> bool:
    """Check a file against an S3 ETag.

    Multipart uploads hash the part MD5s, but the ETag only tells the part
    *count*, not the part size. S3 clients that uploaded the object may have
    used a round size (8 MiB, 16 MiB, ...) or one derived from the total, so
    each plausible part size that yields the advertised count is tried.
    """
    if "-" not in etag:
        return md5_file(path) == etag
    want_hex, n = etag.split("-")
    n = int(n)
    size = os.path.getsize(path)
    seen = set()
    for ps in (-(-size // n), size // n, part_size) + tuple(
        k << 20 for k in (5, 8, 16, 32, 64, 128, 256)
    ):
        if ps <= 0 or ps in seen or -(-size // ps) != n:
            continue
        seen.add(ps)
        got = _md5_parts(path, n, ps)
        if got == want_hex:
            return True
    return False


def download(name: str, key: str, size: int, etag: str, dst_dir: str,
             chunk_mb: int, workers: int, retries: int, do_verify: bool) -> bool:
    dst = os.path.join(dst_dir, name)
    parts_path = dst + ".parts"
    if os.path.exists(dst) and not os.path.exists(parts_path):
        if do_verify:
            ok = verify_etag(dst, etag, chunk_mb << 20)
            log(f"{name}: present, etag {'ok' if ok else 'MISMATCH'}")
            if ok:
                return True
            log(f"{name}: re-downloading (bad etag)")
        else:
            log(f"{name}: present ({os.path.getsize(dst):,} B)")
            return True

    c = client()
    chunk = chunk_mb << 20
    nchunks = -(-size // chunk)
    done: set[int] = set()
    if os.path.exists(parts_path):
        try:
            done = set(json.load(open(parts_path))["done"])
            log(f"{name}: resuming, {len(done)}/{nchunks} chunks already done")
        except Exception:
            done = set()

    fd = os.open(dst, os.O_RDWR | os.O_CREAT, 0o644)
    if os.fstat(fd).st_size != size:
        os.ftruncate(fd, size)
    lock = threading.Lock()
    written = [0]
    stop = threading.Event()

    def persist():
        with open(parts_path + ".tmp", "w") as f:
            json.dump({"done": sorted(done), "size": size}, f)
        os.replace(parts_path + ".tmp", parts_path)

    def get(i: int) -> None:
        lo = i * chunk
        hi = min(lo + chunk, size) - 1
        last = None
        for attempt in range(retries):
            try:
                r = c.get_object(Bucket=BUCKET, Key=key, Range=f"bytes={lo}-{hi}")
                body = r["Body"].read()
                if len(body) != hi - lo + 1:
                    raise IOError(f"short read {len(body)} != {hi-lo+1}")
                os.pwrite(fd, body, lo)
                with lock:
                    done.add(i)
                    written[0] += len(body)
                    persist()
                    if len(done) % 8 == 0 or len(done) == nchunks:
                        log(f"{name}: {len(done)}/{nchunks} chunks "
                            f"({written[0]/max(size,1)*100:.1f}% of file, "
                            f"{written[0]/1e6:.0f} MB this session)")
                return
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(min(2 ** attempt, 20))
        stop.set()
        raise SystemExit(f"{name}: chunk {i} failed after {retries} tries: {last}")

    todo = [i for i in range(nchunks) if i not in done]
    log(f"{name}: {size/1e6:.0f} MB, {nchunks} chunks of {chunk_mb} MB, "
        f"{workers} workers, {len(todo)} to fetch")
    t0 = time.time()
    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(get, i) for i in todo]
            for _ in as_completed(futs):
                if stop.is_set():
                    break
    finally:
        persist()
        os.close(fd)

    dt = time.time() - t0
    log(f"{name}: fetched {len(todo)*chunk/1e6:.0f} MB in {dt:.0f}s "
        f"({len(todo)*chunk/max(dt,1)/1e6:.2f} MB/s)")
    if do_verify:
        ok = verify_etag(dst, etag, chunk)
        log(f"{name}: etag {'ok' if ok else 'MISMATCH'}")
        if not ok:
            return False
    os.remove(parts_path)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slide", nargs="+", required=True)
    ap.add_argument("--out", default=DEFAULT_ROOT)
    ap.add_argument("--want", default="he,mask,csv",
                    help="comma list of he,mask,csv,markers,all")
    ap.add_argument("--chunk-mb", type=int, default=32)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    if not os.environ.get("HTTPS_PROXY") and not os.environ.get("https_proxy"):
        log("warning: no HTTPS_PROXY in the environment; direct S3 may be blocked")

    want = [w.strip() for w in args.want.split(",") if w.strip()]
    c = client()
    rc = 0
    for slide in args.slide:
        d = os.path.join(args.out, slide)
        os.makedirs(d, exist_ok=True)
        files = list_slide(c, slide)
        todo = pick(files, want)
        if not todo:
            log(f"{slide}: nothing matched {want} among {sorted(files)}")
            rc = 1
            continue
        for name, key, size, etag in todo:
            log(f"{slide}: {name}  {size/1e6:.1f} MB")
            ok = download(name, key, size, etag, d, args.chunk_mb, args.workers,
                          args.retries, not args.no_verify)
            if not ok:
                rc = 1
                log(f"{slide}: FAILED {name}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
