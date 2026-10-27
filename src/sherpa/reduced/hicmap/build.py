"""
Hi-C map at one resolution, as measured: bins and contacts, nothing modelled yet.
Only the nuclear chromosomes are kept (chr<int> or chr<roman>), mitochondrion and
2 micron go. The floor (hic_epsilon), the landing rule and anything filament or
donor related belong to qmap.

usage:
    python -m sherpa.reduced.hicmap.build -m MCOOL -r 5kb [--balanced] -o CACHES
"""

import argparse
import re
import time
from os.path import basename, join

import cooler
import numpy as np

from sherpa.reduced import cache
from sherpa.reduced.hicmap.store import HicMap

EXCLUDE = {"mitochondrion", "2_micron", "chrm", "chrmt", "mt"}
ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}


def parse_resolution(text) -> int:
    # 5000, 5000bp, 5kb, 1mb -> bp
    m = re.fullmatch(r"(\d+)\s*(bp|kb|mb)?", str(text).strip().lower())
    if m is None:
        raise ValueError(f"cannot read resolution {text!r}, expected 5000, 5kb, 1mb ...")
    return int(m.group(1)) * {"bp": 1, "kb": 1000, "mb": 1_000_000, None: 1}[m.group(2)]


def resolution_label(bp: int) -> str:
    if bp % 1_000_000 == 0:
        return f"{bp // 1_000_000}mb"
    if bp % 1000 == 0:
        return f"{bp // 1000}kb"
    return f"{bp}bp"


def chr_id(name: str):
    # "chr5" -> 5, "chrV" -> 5, anything else (mitochondrion, 2_micron ...) -> None
    n = str(name).strip().lower()
    if n in EXCLUDE:
        return None
    m = re.search(r"(\d+)$", n)
    if m:
        return int(m.group(1))
    r = n.removeprefix("chr")
    if not r or not set(r) <= set(ROMAN):
        return None
    total, prev = 0, 0
    for ch in reversed(r):
        v = ROMAN[ch]
        total += -v if v < prev else v
        prev = v
    return total


def describe(mcool_path, resolution, balanced):
    stem = basename(mcool_path).removesuffix(".mcool")
    return cache.stamp({
        "block": HicMap.BLOCK,
        "version": HicMap.VERSION,
        "key": f"{stem}__{resolution_label(resolution)}_{'balanced' if balanced else 'raw'}",
        "inputs": {"mcool": {"file": basename(mcool_path), "sha1": cache.sha1_file(mcool_path)}},
        "params": {"resolution": int(resolution), "balanced": bool(balanced)},
    })


def build(mcool_path, resolution, balanced):
    t0 = time.time()
    available = sorted(int(u.rsplit("/", 1)[-1]) for u in cooler.fileops.list_coolers(mcool_path))
    if resolution not in available:
        raise ValueError(f"{resolution} bp not in {mcool_path}, available: {available}")
    clr = cooler.Cooler(f"{mcool_path}::/resolutions/{resolution}")

    bins = clr.bins()[:]
    if balanced and "weight" not in bins.columns:
        raise ValueError(f"no balancing weights in {mcool_path} at {resolution} bp")

    # Dense matrix, then keep the rows / columns of the nuclear chromosomes
    H = np.asarray(clr.matrix(balance=balanced, sparse=False)[:], dtype=np.float64)
    np.nan_to_num(H, nan=0.0, copy=False)
    ids = np.array([chr_id(c) or 0 for c in bins["chrom"].astype(str)])
    keep = np.flatnonzero(ids > 0)
    H = H[np.ix_(keep, keep)]

    bin_chr = ids[keep].astype(np.uint8)
    bin_start = bins["start"].to_numpy()[keep].astype(np.int64)

    # Chromosome sizes of the genome the cooler was built on (can differ a bit
    # from the fasta of a construction: qmap checks that)
    chr_size = np.zeros(int(bin_chr.max()) + 1, dtype=np.int64)
    for name, size in clr.chromsizes.items():
        c = chr_id(name)
        if c:
            chr_size[c] = size

    empty = np.all(H == 0, axis=0)
    print(f"[HIC] {len(keep):,} bins, {empty.sum()} empty ({time.time() - t0:.1f} s)", flush=True)

    cols = {"bin_chr": bin_chr, "bin_start": bin_start, "contacts": H, "chr_size": chr_size}
    stats = {"n_bins": int(len(keep)), "n_empty": int(empty.sum()), "total": float(H.sum())}
    return cols, stats


def main():
    p = argparse.ArgumentParser(description="Read one resolution of a .mcool into a cache.")
    p.add_argument("-m", "--mcool", required=True)
    p.add_argument("-r", "--resolution", required=True, help="5000, 5kb, ...")
    p.add_argument("-o", "--out", required=True, help="caches root, writes <out>/hicmap/<key>/")
    p.add_argument("--balanced", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    resolution = parse_resolution(args.resolution)
    meta = describe(args.mcool, resolution, args.balanced)
    out_dir = join(args.out, HicMap.BLOCK, meta["key"])
    if cache.is_built(out_dir, meta) and not args.force:
        print(f"[HIC] up to date -> {out_dir}", flush=True)
        return
    cols, stats = build(args.mcool, resolution, args.balanced)
    cache.save(out_dir, cols, dict(meta, stats=stats))
    print(f"[HIC] saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
