#!/usr/bin/env python3

from __future__ import annotations

import glob
import gzip
import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Optional, Tuple


def find_aggregated_dirs(root: str) -> list[str]:
    """Every simulation's `records/aggregated/` directory under `root`, at any
    nesting depth -- works for a flat HPC batch (`root/<uid>/records/aggregated`)
    and a sharded QMC study (`root/shard_k/<uid>/records/aggregated`) alike,
    with no layout-specific logic needed."""
    hits = []
    for dirpath, dirnames, _filenames in os.walk(root):
        if (os.path.basename(dirpath) == "aggregated"
                and os.path.basename(os.path.dirname(dirpath)) == "records"):
            hits.append(dirpath)
            dirnames[:] = []  # nothing of interest below an aggregated/ dir
    return hits


def copy_gzip_verified(src: str, dst_tmp: str, compresslevel: int = 1,
                        chunk_size: int = 1 << 20) -> None:
    """Stream `src` through gzip into `dst_tmp` while hashing the plaintext
    once, then stream-decompress `dst_tmp` and compare hashes. Never holds a
    full file in RAM (bounded by `chunk_size`), regardless of file size.
    Raises IOError on a hash mismatch; the caller discards `dst_tmp` then.
    """
    src_hash = hashlib.sha256()
    with open(src, "rb") as fin, gzip.open(dst_tmp, "wb", compresslevel=compresslevel) as fout:
        while True:
            chunk = fin.read(chunk_size)
            if not chunk:
                break
            src_hash.update(chunk)
            fout.write(chunk)

    check_hash = hashlib.sha256()
    with gzip.open(dst_tmp, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            check_hash.update(chunk)

    if src_hash.hexdigest() != check_hash.hexdigest():
        raise IOError(f"gzip round-trip verification failed for {src}")


def recompress_one(aggr_dir: str) -> Tuple[str, int, int, int, Optional[str]]:
    """Normalize one `records/aggregated/` directory in place.

    Returns (aggr_dir, bytes_before, bytes_after, n_files_converted, error).
    """
    bytes_before = bytes_after = n_converted = 0
    try:
        # 1) Dead output: sizes/period/bins, a subset of the TSV below, never
        # read back anywhere in the codebase -- just drop it.
        for dead in glob.glob(os.path.join(aggr_dir, "*_dloops_aggr.npz")):
            bytes_before += os.path.getsize(dead)
            os.remove(dead)

        # 2) Gzip the two plain-text tables (skip any already converted).
        srcs = (glob.glob(os.path.join(aggr_dir, "*_dloops.tsv")) +
                glob.glob(os.path.join(aggr_dir, "*_summary_stats.tsv")))
        for src in srcs:
            dst = src + ".gz"
            if os.path.isfile(dst):
                continue
            size_before = os.path.getsize(src)
            tmp = dst + ".tmp"
            try:
                copy_gzip_verified(src, tmp)
            except Exception:
                if os.path.isfile(tmp):
                    os.remove(tmp)
                raise
            os.replace(tmp, dst)   # atomic: dst only ever appears whole
            os.remove(src)
            bytes_before += size_before
            bytes_after += os.path.getsize(dst)
            n_converted += 1

        return (aggr_dir, bytes_before, bytes_after, n_converted, None)
    except Exception as e:  # noqa: BLE001
        return (aggr_dir, bytes_before, bytes_after, n_converted, f"{type(e).__name__}: {e}")


def main(batch_roots: list[str], workers: Optional[int] = None) -> None:
    aggr_dirs: list[str] = []
    for root in batch_roots:
        root = os.path.abspath(root)
        if not os.path.isdir(root):
            raise FileNotFoundError(f"Batch directory does not exist: {root!r}")
        found = find_aggregated_dirs(root)
        print(f"[recompress] {root}: {len(found)} simulation(s) found")
        aggr_dirs.extend(found)

    print(f"[recompress] plan: {len(aggr_dirs)} simulation(s) total, "
          f"workers={workers or 'auto'}")

    n_ok = n_fail = n_files = 0
    bytes_before = bytes_after = 0
    t0 = time.time()

    if aggr_dirs:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, (aggr_dir, b_before, b_after, n_conv, err) in enumerate(
                    ex.map(recompress_one, aggr_dirs), start=1):
                bytes_before += b_before
                bytes_after += b_after
                n_files += n_conv
                if err is None:
                    n_ok += 1
                else:
                    n_fail += 1
                    print(f"[recompress] ERROR: {aggr_dir}: {err}")
                if i % 200 == 0 or i == len(aggr_dirs):
                    print(f"[recompress] {i}/{len(aggr_dirs)} sims processed "
                          f"({time.time() - t0:.0f}s elapsed)")

    saved = bytes_before - bytes_after
    print("[recompress] done")
    print(f"    sims ok         : {n_ok}")
    print(f"    sims failed     : {n_fail}")
    print(f"    files converted : {n_files}")
    print(f"    bytes before    : {bytes_before / 1e9:.2f} GB")
    print(f"    bytes after     : {bytes_after / 1e9:.2f} GB")
    print(f"    space saved     : {saved / 1e9:.2f} GB")
    print(f"    elapsed         : {time.time() - t0:.0f}s")


if __name__ == "__main__":
    # Edit these before running.
    BATCH_ROOTS = [
        "/home/nicolas/Documents/projects-data/sherpa/HPC/ifb_batch_qmc_X1200",
    ]
    WORKERS = None  # None = os.cpu_count()

    main(BATCH_ROOTS, WORKERS)
