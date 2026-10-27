"""
Hi-C map at one resolution, as measured: bins and contacts, nothing modelled yet.
Mitochondrion and 2 micron are dropped, as in kmerize. The floor (hic_epsilon),
the landing rule and anything filament or donor related belong to qmap.

usage:
    python -m sherpa.reduced.hicmap.build -m MCOOL -r 5kb [--balanced] -o CACHES
"""

import argparse
import time
from os.path import basename, join

import cooler
import numpy as np

import sherpa.classic.kmerization as km
from sherpa.reduced import cache
from sherpa.reduced.hicmap.store import HicMap


def describe(mcool_path, resolution, balanced):
    stem = basename(mcool_path).removesuffix(".mcool")
    label = km.format_bp_label(resolution)
    return cache.stamp({
        "block": HicMap.BLOCK,
        "version": HicMap.VERSION,
        "key": f"{stem}__{label}_{'balanced' if balanced else 'raw'}",
        "inputs": {"mcool": {"file": basename(mcool_path), "sha1": cache.sha1_file(mcool_path)}},
        "params": {"resolution": int(resolution), "balanced": bool(balanced)},
    })


def build(mcool_path, resolution, balanced):
    t0 = time.time()
    # Same reader as kmerize, so the bins and the matrix are the SHERPA ones
    H, chr_bins, is_balanced = km.load_hic_matrix_from_mcool(mcool_path, resolution,
                                                              use_balanced=balanced)
    if balanced and not is_balanced:
        raise ValueError(f"no balancing weights in {mcool_path} at {resolution} bp")

    bin_chr = np.array([int(b.split(":")[0]) for b in chr_bins], dtype=np.uint8)
    bin_start = np.array([int(b.split(":")[1]) for b in chr_bins], dtype=np.int64)

    # Chromosome sizes of the genome the cooler was built on (can differ a bit
    # from the fasta of a construction: qmap checks that)
    clr = cooler.Cooler(f"{mcool_path}::/resolutions/{resolution}")
    chr_size = np.zeros(int(bin_chr.max()) + 1, dtype=np.int64)
    for name, size in clr.chromsizes.items():
        c = name.lower().removeprefix("chr")
        if c.isdigit() and int(c) < len(chr_size):
            chr_size[int(c)] = size

    empty = np.all(H == 0, axis=0)
    print(f"[HIC] {len(chr_bins):,} bins, {empty.sum()} empty ({time.time() - t0:.1f} s)", flush=True)

    cols = {"bin_chr": bin_chr, "bin_start": bin_start, "contacts": H, "chr_size": chr_size}
    stats = {"n_bins": len(chr_bins), "n_empty": int(empty.sum()), "total": float(H.sum())}
    return cols, stats


def main():
    p = argparse.ArgumentParser(description="Read one resolution of a .mcool into a cache.")
    p.add_argument("-m", "--mcool", required=True)
    p.add_argument("-r", "--resolution", required=True, help="5000, 5kb, ...")
    p.add_argument("-o", "--out", required=True, help="caches root, writes <out>/hicmap/<key>/")
    p.add_argument("--balanced", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    resolution = km.parse_binning_to_bp(args.resolution)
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
