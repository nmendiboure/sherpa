"""
K-mer index of a genome on the bins of one Hi-C resolution (kmerus).

A kmerus is a directory of plain .npy files, read with mmap: a process only pages in
the occurrences of the k-mers it asks for, and processes on one node share the pages.

    <genome>_kmerus_k<k>_<bin>bp_<raw|balanced>/
        meta.json       format, version, ksize, bin_size, balanced, fasta, mcool, counts
        kmer_ptr.npy    int64 (4^k + 1,)   occurrences of k-mer code c are rows ptr[c]:ptr[c+1]
        occ_chr.npy     uint8 (n_occ,)     chromosome id
        occ_strand.npy  uint8 (n_occ,)     0 watson, 1 crick
        occ_pos.npy     uint32 (n_occ,)    strand-local start (crick is the reverse complement)
        occ_bin.npy     int16|int32        Hi-C column of the locus, -1 if the cooler has no such bin
        hic.npy         float64 (n_bins, n_bins), nuclear chromosomes only, nan -> 0
        bin_chr.npy     uint8 (n_bins,)    chromosome id of each Hi-C bin
        bin_start.npy   int64 (n_bins,)    watson start of each Hi-C bin

k-mer code: base 4, a=0 c=1 g=2 t=3, first letter most significant (= alphabetical order).
k-mers holding a non-acgt letter are not indexed. Inside one k-mer, occurrences are in genome
order: chromosomes in fasta order, watson by position, then crick by position.
Same encoding as sherpa.reduced.kmerus on the reduced branch.
"""

from __future__ import annotations

import hashlib
import json
import mmap as _mmap
import os
import re
import shutil
from os.path import basename, dirname, exists, isdir, join

import numpy as np

import sherpa.model.genome as gn

FORMAT = "kmerus"
VERSION = 2
EXCLUDE_CHR = {"mitochondrion", "2_micron"}
ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}

# a=0 c=1 g=2 t=3, anything else (n, ...) = 4 and kills the k-mer
CODE = np.full(256, 4, dtype=np.uint8)
for _i, _c in enumerate(b"acgt"):
    CODE[_c] = _i
    CODE[_c - 32] = _i


def parse_binning_to_bp(binning) -> int:
    # 5000, 5000bp, 5kb, 1mb -> bp
    m = re.fullmatch(r"(\d+)\s*(bp|kb|mb)?", str(binning).strip().lower())
    if m is None:
        raise ValueError(f"Cannot parse binning {binning!r}, expected 5000, 5000bp, 5kb, 1mb ...")
    return int(m.group(1)) * {None: 1, "bp": 1, "kb": 1_000, "mb": 1_000_000}[m.group(2)]


def format_bp_label(bp: int) -> str:
    if bp % 1_000_000 == 0:
        return f"{bp // 1_000_000}mb"
    if bp % 1_000 == 0:
        return f"{bp // 1_000}kb"
    return f"{bp}bp"


def chr_id(name: str) -> int | None:
    # "chr5" -> 5, "chrV" -> 5, None if the name ends with neither
    m = re.search(r"(\d+)$", name)
    if m:
        return int(m.group(1))
    m = re.search(r"([IVXLCDM]+)$", name, flags=re.IGNORECASE)
    if m is None:
        return None
    total, prev = 0, 0
    for ch in reversed(m.group(1).upper()):
        v = ROMAN[ch]
        total += -v if v < prev else v
        prev = v
    return total


def encode(seq, ksize: int) -> np.ndarray:
    # Base-4 code of the k-mer starting at each position, -1 if it holds a non acgt letter.
    if isinstance(seq, str):
        seq = seq.encode()
    b = CODE[np.frombuffer(seq, dtype=np.uint8)]
    n = len(b) - ksize + 1
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    codes = np.zeros(n, dtype=np.int64)
    bad = np.zeros(n, dtype=bool)
    for j in range(ksize):
        codes = codes * 4 + b[j:j + n]
        bad |= b[j:j + n] == 4
    codes[bad] = -1
    return codes


def sha1_file(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# -----------------------------------------------------------------------------
# Reading
# -----------------------------------------------------------------------------
class Kmerus:
    """A kmerus directory, arrays memory-mapped read-only."""

    ARRAYS = ("kmer_ptr", "occ_chr", "occ_strand", "occ_pos", "occ_bin",
              "hic", "bin_chr", "bin_start")

    def __init__(self, path: str, mmap: bool = True):
        if not isdir(path):
            raise ValueError(
                f"{path} is not a kmerus directory. The per-k-mer .npz format is gone: "
                "rebuild it with `sherpa kmerize`."
            )
        with open(join(path, "meta.json"), encoding="utf-8") as fh:
            self.meta = json.load(fh)
        if self.meta.get("format") != FORMAT or self.meta.get("version") != VERSION:
            raise ValueError(f"{path}: kmerus format {self.meta.get('version')}, expected {VERSION}")
        self.path = path
        self.ksize = int(self.meta["ksize"])
        self.bin_size = int(self.meta["bin_size"])
        for name in self.ARRAYS:
            arr = np.load(join(path, f"{name}.npy"), mmap_mode="r" if mmap else None)
            if mmap and name.startswith("occ_") and hasattr(_mmap, "MADV_RANDOM"):
                # A filament reads a few hundred scattered k-mer slices: without this the
                # kernel's read-around pulls in nearly the whole column on the first faults.
                arr._mmap.madvise(_mmap.MADV_RANDOM)
            setattr(self, name, arr)

    @property
    def chr_bins(self) -> list[str]:
        # "<chr_id>:<bin_start>" of each Hi-C bin, the names Genome speaks in
        return [f"{c}:{s}" for c, s in zip(self.bin_chr.tolist(), self.bin_start.tolist())]

    def rows(self, kmer: str) -> slice:
        c = int(encode(kmer, self.ksize)[0])
        if c < 0:
            raise KeyError(f"{kmer!r} holds a non-acgt letter")
        return slice(int(self.kmer_ptr[c]), int(self.kmer_ptr[c + 1]))

    def pairs(self, sequence: str) -> tuple[np.ndarray, np.ndarray]:
        """
        Every (site, occurrence) where the k-mer at `site` of `sequence` sits in the genome.
        Returns site and occurrence row, ordered by site then genome order.
        """
        codes = encode(sequence, self.ksize)
        if (codes < 0).any():
            bad = int(np.flatnonzero(codes < 0)[0])
            raise KeyError(f"{sequence[bad:bad + self.ksize]!r} at {bad} holds a non-acgt letter")
        lo = np.asarray(self.kmer_ptr[codes])
        cnt = np.asarray(self.kmer_ptr[codes + 1]) - lo
        # concatenate the ranges lo:lo+cnt without a python loop
        site = np.repeat(np.arange(len(codes)), cnt)
        first = np.cumsum(cnt) - cnt
        row = np.repeat(lo - first, cnt) + np.arange(cnt.sum())
        return site, row


# -----------------------------------------------------------------------------
# Building
# -----------------------------------------------------------------------------
def load_hic(mcool_path: str, bin_size: int, use_balanced: bool):
    """
    One resolution of the .mcool, nuclear chromosomes only.
    Returns hic, bin_chr, bin_start, is_balanced. Balanced without weights falls back to raw.
    """
    import cooler  # here, not at the top: simulation ranks import this module and never need it

    available = sorted(int(u.rsplit("/", 1)[-1]) for u in cooler.fileops.list_coolers(mcool_path))
    if bin_size not in available:
        raise ValueError(
            f"{format_bp_label(bin_size)} not in {mcool_path}, available: "
            + ", ".join(format_bp_label(r) for r in available)
        )
    clr = cooler.Cooler(f"{mcool_path}::/resolutions/{bin_size}")
    bins = clr.bins()[:]

    is_balanced = use_balanced and "weight" in bins.columns
    if use_balanced and not is_balanced:
        print(f"[KMER] :: [WARN ] : no 'weight' column at {format_bp_label(bin_size)}, "
              "falling back to raw counts.")

    names = bins["chrom"].astype(str)
    keep = np.flatnonzero(~names.str.strip().str.lower().isin(EXCLUDE_CHR).to_numpy())
    if keep.size == 0:
        raise ValueError(f"No bins left after removing {sorted(EXCLUDE_CHR)}")
    ids = [chr_id(n) for n in names.iloc[keep]]
    bad = sorted({n for n, i in zip(names.iloc[keep], ids) if i is None})
    if bad:
        raise ValueError(f"Chromosome names must end with an integer or a roman numeral: {bad}")

    hic = np.asarray(clr.matrix(balance=is_balanced, sparse=False)[:], dtype=np.float64)
    np.nan_to_num(hic, nan=0.0, copy=False)
    hic = np.ascontiguousarray(hic[np.ix_(keep, keep)])
    bin_chr = np.array(ids, dtype=np.uint8)
    bin_start = bins["start"].to_numpy()[keep].astype(np.int64)
    return hic, bin_chr, bin_start, is_balanced


def plot_hic(hic, chr_bins, bin_size, is_balanced, mcool_path):
    # Balanced maps get their tails clipped (2nd / 99.5th percentile of log10 > 0),
    # raw maps keep the full range.
    from sherpa.plots.hic import plot_hic_map

    vmin, vmax = 0.0, None
    pos = hic[np.isfinite(hic) & (hic > 0)]
    if is_balanced and pos.size:
        lo, hi = 10 ** np.percentile(np.log10(pos), [2, 99.5])
        if 0 < lo < hi:
            vmin, vmax = float(lo), float(hi)

    label = f"{format_bp_label(bin_size)}_{'balanced' if is_balanced else 'raw'}"
    plot_hic_map(
        mat=hic, bins=chr_bins, log_scale=True, balanced=is_balanced,
        vmin=vmin, vmax=vmax,
        title=f"Hi-C map ({label.replace('_', ', ')})",
        outpath=join(dirname(mcool_path), f"hic_map_{label}"),
        plot_format="pdf",
    )


def index_kmers(genome: "gn.Genome", ksize: int, bin_size: int, bin_chr, bin_start) -> dict:
    """Every k-mer occurrence of the genome, both strands, as CSR columns grouped by k-mer code."""
    codes, chrom, strand, pos, wbin = [], [], [], [], []
    for c_id, seqs in genome.chr_sequences_bytes.items():
        size = len(seqs[0])
        for st in (0, 1):
            c = encode(seqs[st], ksize)
            p = np.flatnonzero(c >= 0)
            w = p if st == 0 else size - p - ksize
            codes.append(c[p])
            chrom.append(np.full(p.size, c_id, dtype=np.uint8))
            strand.append(np.full(p.size, st, dtype=np.uint8))
            pos.append(p.astype(np.uint32))
            wbin.append((w // bin_size * bin_size).astype(np.int64) | np.int64(c_id) << 32)
    codes = np.concatenate(codes)

    # Group by code. Stable sort keeps genome order inside each k-mer.
    order = np.argsort(codes, kind="stable")
    kmer_ptr = np.searchsorted(codes[order], np.arange(4 ** ksize + 1)).astype(np.int64)
    del codes

    # (chr, watson bin start) -> Hi-C column, -1 where the cooler has no such bin
    bin_keys = bin_chr.astype(np.int64) << 32 | bin_start
    col_of = np.argsort(bin_keys)
    sorted_keys = bin_keys[col_of]
    occ_keys = np.concatenate(wbin)[order]
    at = np.clip(np.searchsorted(sorted_keys, occ_keys), 0, len(sorted_keys) - 1)
    bin_dtype = np.int16 if len(bin_keys) < np.iinfo(np.int16).max else np.int32
    occ_bin = np.where(sorted_keys[at] == occ_keys, col_of[at], -1).astype(bin_dtype)

    return {
        "kmer_ptr": kmer_ptr,
        "occ_chr": np.concatenate(chrom)[order],
        "occ_strand": np.concatenate(strand)[order],
        "occ_pos": np.concatenate(pos)[order],
        "occ_bin": occ_bin,
    }


def kmerize(
    genome_path: str,
    ksize: int,
    binning: str,
    output_dir: str,
    mcool_path: str,
    force: bool = False,
    plot: bool = False,
    use_balanced: bool = False,
) -> str:
    bin_size = parse_binning_to_bp(binning)
    genome_name = basename(genome_path).split(".")[0]
    suffix = "balanced" if use_balanced else "raw"
    out = join(output_dir, f"{genome_name}_kmerus_k{ksize}_{bin_size}bp_{suffix}")

    print(f"Genome path   : {genome_path}")
    print(f"Multi-cooler  : {mcool_path}")
    print(f"K-mer size    : {ksize}")
    print(f"Bin size      : {bin_size} bp")
    if exists(out) and not force:
        print(f"Kmerus already exists at {out}. Use --force to overwrite.")
        return out

    genome = gn.Genome(fasta_path=genome_path, binsize=bin_size)
    hic, bin_chr, bin_start, is_balanced = load_hic(mcool_path, bin_size, use_balanced)
    print(f"Hi-C matrix   : {hic.shape}, {'balanced' if is_balanced else 'raw'}")
    if plot:
        plot_hic(hic, [f"{c}:{s}" for c, s in zip(bin_chr, bin_start)], bin_size, is_balanced, mcool_path)

    cols = index_kmers(genome, ksize, bin_size, bin_chr, bin_start)
    cols.update(hic=hic, bin_chr=bin_chr, bin_start=bin_start)
    n_occ = len(cols["occ_pos"])
    n_out = int((cols["occ_bin"] < 0).sum())
    print(f"Occurrences   : {n_occ:,}, {n_out:,} outside the Hi-C bins")

    meta = {
        "format": FORMAT,
        "version": VERSION,
        "ksize": int(ksize),
        "bin_size": int(bin_size),
        "balanced": bool(is_balanced),
        "fasta": {"file": basename(genome_path), "sha1": sha1_file(genome_path)},
        "mcool": {"file": basename(mcool_path)},
        "chr_sizes": {str(c): len(s[0]) for c, s in genome.chr_sequences_bytes.items()},
        "n_occ": n_occ,
        "n_occ_outside_hic": n_out,
        "n_bins": int(len(bin_chr)),
    }

    # Write next to the target, then swap, so a crash never leaves half a kmerus
    tmp = out + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for name, arr in cols.items():
        np.save(join(tmp, f"{name}.npy"), np.ascontiguousarray(arr))
    with open(join(tmp, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    if exists(out):
        shutil.rmtree(out)
    os.replace(tmp, out)
    print(f"Saved -> {out}")
    return out
