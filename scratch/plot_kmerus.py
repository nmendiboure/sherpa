"""
plot_kmerus.py
==============
Standalone visualisation of a kmerization NPZ file (kmerus) for a given
filament sequence.  Produces three publication-ready figures:

  1. Heatmap  – normalised k-mer frequency matrix across genomic bins
  2. Scatter  – per-k-mer occurrence count along the filament (lexicographic order)
  3. Histogram – distribution of occurrence counts across all filament k-mers

Usage
-----
Edit the parameters in the __main__ block and run:
    python plot_kmerus.py
"""

from __future__ import annotations

import math
from itertools import product
from pathlib import Path
from typing import List

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

# ── shared style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "sans-serif",
    "axes.spines.top":  False,
    "axes.spines.right": False,
    "axes.linewidth":   0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
})

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def generate_kmers(ksize: int, alphabet: str = "acgt") -> List[str]:
    """Full lexicographic list of k-mers (same order as kmerize())."""
    return ["".join(k) for k in product(alphabet, repeat=ksize)]


def infer_ksize(n_kmers: int, alphabet_size: int = 4) -> int:
    k = round(math.log(n_kmers, alphabet_size))
    if alphabet_size ** k != n_kmers:
        raise ValueError(
            f"Cannot infer k-mer size: {n_kmers} is not a power of {alphabet_size}."
        )
    return k


def load_kmerus(npz_path: str):
    """Load and return the open NpzFile (lazy access to arrays by key)."""
    data = np.load(npz_path, allow_pickle=False)
    print(f"Loaded  : {npz_path}")
    print(f"Keys    : matrix, hic + {len(data.files) - 2} k-mer arrays")
    return data


def sliding_kmers(sequence: str, ksize: int, dedup: bool = True) -> List[str]:
    """
    Extract k-mers from *sequence* via a sliding window.
    If *dedup* is True, return the unique set (preserving first occurrence).
    """
    seq = sequence.lower()
    raw = [seq[i:i + ksize] for i in range(len(seq) - ksize + 1)]
    if not dedup:
        return raw
    seen: set = set()
    unique = []
    for k in raw:
        if k not in seen:
            seen.add(k)
            unique.append(k)
    return unique


def stem(npz_path: str) -> str:
    return Path(npz_path).stem


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 – Heatmap
# ─────────────────────────────────────────────────────────────────────────────

def plot_heatmap(
    mat: np.ndarray,
    kmer_labels: List[str],
    filament_name: str,
    ksize: int,
    outpath: str,
    dpi: int = 300,
    cmap: str = "viridis",
    clip_percentile: float = 99.0,
    gamma: float = 0.4,
) -> None:
    """
    Heatmap of the normalised k-mer frequency matrix (k-mers × genomic bins).

    Colour scale: PowerNorm(gamma) applied after clipping vmax at *clip_percentile*
    of non-zero values, so that the sparse zero background does not crush the
    dynamic range.
    """
    n_kmers, n_bins = mat.shape

    # Square-ish canvas: ratio clamped so neither axis dominates (max 3:1)
    BASE  = 16.0
    ratio = max(0.33, min(n_bins / n_kmers, 3.0))
    fig_w = max(10.0, BASE * ratio / (1 + ratio) * 2)
    fig_h = max( 8.0, BASE * 1    / (1 + ratio) * 2)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)

    display = mat.astype(np.float64)
    nonzero = display[display > 0]
    vmax    = np.percentile(nonzero, clip_percentile) if nonzero.size else display.max()
    vmin    = 0.0

    norm = mcolors.PowerNorm(gamma=gamma, vmin=vmin, vmax=vmax)
    im   = ax.imshow(
        np.clip(display, vmin, vmax),
        aspect="auto",
        cmap=cmap,
        interpolation="nearest",
        norm=norm,
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cbar.set_label(
        f"Normalised frequency  (PowerNorm γ={gamma}, p{clip_percentile:.0f} clip)",
        fontsize=9,
    )

    ax.set_xlabel("Genomic bin index", fontsize=11)
    ax.set_title(
        f"{filament_name} — k-mer frequency matrix  (k={ksize},  "
        f"{n_kmers} k-mers × {n_bins} bins)",
        fontsize=12, fontweight="bold",
    )

    fontsize = max(2, min(8, 400 // n_kmers))
    ax.set_yticks(range(n_kmers))
    ax.set_yticklabels(kmer_labels, fontsize=fontsize, fontfamily="monospace")
    ax.set_ylabel("K-mer", fontsize=11)

    fig.savefig(outpath, dpi=dpi, bbox_inches="tight")
    print(f"Saved   : {outpath}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 – Scatter: occurrences per k-mer
# ─────────────────────────────────────────────────────────────────────────────

def plot_scatter(
    occurrences: np.ndarray,
    filament_name: str,
    ksize: int,
    outpath: str,
    dpi: int = 300,
    width: float = 14,
    height: float = 6,
) -> None:
    """
    Scatter + line plot of per-k-mer genome-wide occurrence counts,
    ordered by the lexicographic index of the k-mer within the filament.
    """
    uid       = np.arange(len(occurrences))
    mean_val  = np.mean(occurrences)
    median_val = np.median(occurrences)

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

    ax.scatter(uid, occurrences, s=6, color="royalblue", zorder=3)

    ax.axhline(mean_val,   color="firebrick",    linestyle="--", linewidth=1.2,
               label=f"Mean = {mean_val:.1f}")
    ax.axhline(median_val, color="forestgreen",  linestyle="--", linewidth=1.2,
               label=f"Median = {median_val:.1f}")

    ax.set_title(
        f"{filament_name} — genome-wide occurrence count per k-mer  (k={ksize})",
        fontsize=12, fontweight="bold",
    )
    ax.set_xlabel("K-mer index (filament order)", fontsize=11)
    ax.set_ylabel("Occurrences in genome", fontsize=11)
    ax.legend(fontsize=10, frameon=True, framealpha=0.8)

    fig.tight_layout()
    fig.savefig(outpath, dpi=dpi, bbox_inches="tight")
    print(f"Saved   : {outpath}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 – Histogram: frequency distribution of occurrence counts
# ─────────────────────────────────────────────────────────────────────────────

def plot_histogram(
    occurrences: np.ndarray,
    filament_name: str,
    ksize: int,
    outpath: str,
    dpi: int = 300,
    width: float = 9,
    height: float = 6,
    bins: int = 40,
) -> None:
    """
    Histogram of genome-wide occurrence counts across all filament k-mers.
    """
    mean_val   = np.mean(occurrences)
    median_val = np.median(occurrences)

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

    ax.hist(occurrences, bins=bins, color="royalblue", edgecolor="black",
            linewidth=0.4, alpha=0.85)

    ax.axvline(mean_val,   color="firebrick",   linestyle="--", linewidth=1.2,
               label=f"Mean = {mean_val:.1f}")
    ax.axvline(median_val, color="forestgreen", linestyle="--", linewidth=1.2,
               label=f"Median = {median_val:.1f}")

    ax.set_title(
        f"{filament_name} — occurrence count distribution  (k={ksize})",
        fontsize=12, fontweight="bold",
    )
    ax.set_xlabel("Occurrences in genome", fontsize=11)
    ax.set_ylabel("Number of k-mers", fontsize=11)
    ax.legend(fontsize=10, frameon=True, framealpha=0.8)

    fig.tight_layout()
    fig.savefig(outpath, dpi=dpi, bbox_inches="tight")
    print(f"Saved   : {outpath}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def run(
    npz_path: str,
    sequence: str,
    filament_name: str,
    ksize: int,
    out_dir: str | None = None,
    dpi: int = 300,
    # heatmap options
    cmap: str = "viridis",
    clip_percentile: float = 99.0,
    gamma: float = 0.4,
    sort_by_mean: bool = True,
    # histogram options
    hist_bins: int = 40,
) -> None:
    """
    Load a kmerus NPZ and produce the three diagnostic figures.

    Parameters
    ----------
    npz_path       : path to the .npz produced by kmerize()
    sequence       : nucleotide sequence of the filament (case-insensitive)
    filament_name  : short label used in titles and output file names (e.g. "LYS2")
    ksize          : k-mer size (must match the NPZ)
    out_dir        : output directory (defaults to the NPZ directory)
    dpi            : figure resolution
    cmap           : matplotlib colormap for the heatmap
    clip_percentile: percentile (of non-zero values) used as heatmap vmax
    gamma          : PowerNorm gamma for heatmap colour stretch (<1 stretches low values)
    sort_by_mean   : sort heatmap rows by mean signal (highest on top)
    hist_bins      : number of bins for the occurrence histogram
    """

    # ── paths ────────────────────────────────────────────────────────────────
    base     = Path(out_dir) if out_dir else Path(npz_path).parent
    base.mkdir(parents=True, exist_ok=True)
    tag      = f"{filament_name}_k{ksize}"
    heatmap_path   = str(base / f"{tag}_heatmap.pdf")
    scatter_path   = str(base / f"{tag}_scatter.pdf")
    histogram_path = str(base / f"{tag}_histogram.pdf")

    # ── load NPZ ─────────────────────────────────────────────────────────────
    kmerus      = load_kmerus(npz_path)
    mat_full    = kmerus["matrix"]            # (4**k, n_bins)
    all_kmers   = generate_kmers(ksize)

    if infer_ksize(mat_full.shape[0]) != ksize:
        raise ValueError(
            f"NPZ matrix has {mat_full.shape[0]} rows — inconsistent with k={ksize}."
        )

    # ── filament k-mers (unique, preserve order) ─────────────────────────────
    filament_kmers = sliding_kmers(sequence, ksize, dedup=True)
    print(f"Filament k-mers: {len(filament_kmers)} unique {ksize}-mers "
          f"(from {len(sequence) - ksize + 1} positions)")

    # validate
    unknown = [k for k in filament_kmers if k not in set(all_kmers)]
    if unknown:
        raise ValueError(f"Unknown {ksize}-mers in sequence: {unknown[:5]} …")

    # ── subset matrix ─────────────────────────────────────────────────────────
    kmer_to_idx = {k: i for i, k in enumerate(all_kmers)}
    row_idx     = [kmer_to_idx[k] for k in filament_kmers]
    sub_mat     = mat_full[row_idx, :]
    kmer_labels = list(filament_kmers)

    # ── occurrence counts (from per-kmer index arrays) ────────────────────────
    occurrences = np.array(
        [kmerus[k].shape[0] if k in kmerus else 0 for k in filament_kmers],
        dtype=np.int64,
    )
    print(f"Occurrences    : min={occurrences.min()}, "
          f"mean={occurrences.mean():.1f}, max={occurrences.max()}")

    # ── optional row sort ─────────────────────────────────────────────────────
    if sort_by_mean:
        order       = np.argsort(sub_mat.mean(axis=1))[::-1]
        sub_mat     = sub_mat[order]
        kmer_labels = [kmer_labels[i] for i in order]
        print("Heatmap rows sorted by mean signal (descending).")

    # ── Figure 1 – Heatmap ───────────────────────────────────────────────────
    plot_heatmap(
        mat=sub_mat,
        kmer_labels=kmer_labels,
        filament_name=filament_name,
        ksize=ksize,
        outpath=heatmap_path,
        dpi=dpi,
        cmap=cmap,
        clip_percentile=clip_percentile,
        gamma=gamma,
    )

    # ── Figure 2 – Scatter ───────────────────────────────────────────────────
    plot_scatter(
        occurrences=occurrences,
        filament_name=filament_name,
        ksize=ksize,
        outpath=scatter_path,
        dpi=dpi,
    )

    # ── Figure 3 – Histogram ─────────────────────────────────────────────────
    plot_histogram(
        occurrences=occurrences,
        filament_name=filament_name,
        ksize=ksize,
        outpath=histogram_path,
        dpi=dpi,
        bins=hist_bins,
    )

    print("\nDone.")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # ── Edit here ─────────────────────────────────────────────────────────────
    NPZ_PATH       = "/home/nicolas/Documents/projects-data/genomatch/inputs/S288c-Lys2_kmerus_k8_5000bp.npz"
    FILAMENT_NAME  = "LYS2"
    KSIZE          = 8
    SEQUENCE       = (
        "ATGACTAACGAAAAGGTCTGGATAGAGAAGTTGGATAATCCAACTCTTTCAGTGTTACCACATGACT"
        "TTTACGCCCACAACAAGAACCTTATACGAAACAAGCTACATATTCGTTACAGCTACCTCAGCTCGAT"
        "GTGCCTCATGATAGTTTTTCTAACAAATACGCTGTCGCTTTGAGTGTATGGGCTGCATTGATATATA"
        "GAGTAACCGGTGACGATGATATTGTTCTTTATATTGCGAATAACAAAATCTTAAGATTCAATATTCA"
        "ACCAACGTGGTCATTTAATGAGCTGTATTCTACAATTAACAATGAGTTGAACAAGCTCAATTCTATT"
        "GAGGCCAATTTTTCCTTTGACGAGCTAGCTGAAAAAATTCAAAGTTGCCAAGATCTGGAAAGGACCC"
        "CTCAGTTGTTCCGTTTGGCCTTTTTGGAAAACCAAGATTTCAAATTAGACGAGTTCAAGCATCATTT"
        "AGTGGACTTTGCTTTGAATTTGGATACCAGTAATAATGCGCATGTTTTGAACTTAATTTATAACAGC"
        "TTACTGTATTCGAATGAAAGAGTAACCATTGTTGCGGACCAATTTACTCAATATTTGACTGCTGCGC"
        "TAAGCGATCCATCCAATTGCATAACTAAAATCTCTCTGATCACCGCATCATCCAAGGATAGTTTACC"
        "TGATCCAACTAAGAACTTGGGCTGGTGCGATTTCGTGGGGTGTATTCACGACATTTTCCAGGACAAT"
        "GCTGAAGCCTTCCCAGAGAGAACCTGTGTTGTGGAGACTCCAACACTAAATTCCGACAAGTCCCGTT"
        "CTTTCACTTATCGCGACATCAACCGCACTTCTAACATAGTTGCCCATTATTTGATTAAAACAGGTAT"
        "CAAAAGAGGTGATGTAGTGATGATCTATTCTTCTAGGGGTGTGGATTTGATGGTATGTGTGATGGGT"
        "GTCTTGAAAGCCGGCGCAACCTTTTCAGTTATCGACCCTGCATATCCCCCAGCCAGACAAACCATTT"
        "ACTTAGGTGTTGCTAAACCACGTGGGTTGATTGTTATTAGAGCTGCTGGACAATTGGATCAACTAGTA"
        "GAAGATTACATCAATGATGAATTGGAGATTGTTTCAAGAATCAATTCCATCGCTATTCAAGAAAATGG"
        "TACCATTGAAGGTGGCAAATTGGACAATGGCGAGGATGTTTTGGCTCCATATGATCACTACAAAGAC"
        "ACCAGAACAGGTGTTGTAGTTGGACCAGATTCCAACCCAACCCTATCTTTCACATCTGGTTCCGAAGG"
        "TATTCCTAAGGGTGTTCTTGGTAGACATTTTTCCTTGGCTTATTATTTCAATTGGATGTCCAAAAGG"
        "TTCAACTTAACAGAAAATGATAAATTCACAATGCTGAGCGGTATTGCACATGATCCAATTCAAAGAG"
        "ATATGTTTACACCATTATTTTTAGGTGCCCAATTGTATGTCCCTACTCAAGATGATATTGGTACACC"
        "GGGCCGTTTAGCGGAATGGATGAGTAAGTATGGTTGCACAGTTACCCATTTAACACCTGCCATGGGT"
        "CAATTACTTACTGCCCAAGCTACTACACCATTCCCTAAGTTACATCATGCGTTCTTTGTGGGTGACA"
        "TTTTAACAAAACGTGATTGTCTGAGGTTACAAACCTTGGCAGAAAATTGCCGTATTGTTAATATGTA"
        "CGGTACCACTGAAACACAGCGTGCAGTTTCTTATTTCGAAGTTAAATCAAAAAATGACGATCCAAAC"
        "TTTTTGAAAAAATTGAAAGATGTCATGCCTGCTGGTAAAGGTATGTTGAACGTTCAGCTACTAGTTG"
        "TTAACAGGAACGATCGTACTCAAATATGTGGTATTGGCGAAATAGGTGAGATTTATGTTCGTGCAGG"
        "TGGTTTGGCCGAAGGTTATAGAGGATTACCAGAATTGAATAAAGAAAAATTTGTGAACAACTGGTTT"
        "GTTGAAAAAGATCACTGGAATTATTTGGATAAGGATAATGGTGAACCTTGGAGACAATTCTGGTTAG"
        "GTCCAAGAGATAGATTGTACAGAACGGGTGATTTAGGTCGTTATCTACCAAACGG"
    )

    OUT_DIR        = None      # None → same directory as the NPZ
    DPI            = 300
    CMAP           = "viridis"
    CLIP_PERCENTILE = 99.0
    GAMMA          = 0.4
    SORT_BY_MEAN   = True
    HIST_BINS      = 40

    # ── Run ───────────────────────────────────────────────────────────────────
    run(
        npz_path        = NPZ_PATH,
        sequence        = SEQUENCE,
        filament_name   = FILAMENT_NAME,
        ksize           = KSIZE,
        out_dir         = OUT_DIR,
        dpi             = DPI,
        cmap            = CMAP,
        clip_percentile = CLIP_PERCENTILE,
        gamma           = GAMMA,
        sort_by_mean    = SORT_BY_MEAN,
        hist_bins       = HIST_BINS,
    )