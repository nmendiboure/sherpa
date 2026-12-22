from __future__ import annotations

import math
from pathlib import Path
from typing import List

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.patches import Patch

from sherpa.kmerization import Kmerus

# ── shared style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "sans-serif",
    "font.sans-serif":  ["Arial", "Liberation Sans"],
    "mathtext.fontset": "custom",
    "pdf.fonttype":     42,
    "axes.spines.top":  False,
    "axes.spines.right": False,
    "axes.linewidth":   0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
})

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def count_per_bin(kmerus: Kmerus, kmers: List[str]) -> np.ndarray:
    """Occurrences of each k-mer in each Hi-C bin, both strands."""
    counts = np.zeros((len(kmers), len(kmerus.bin_chr)), dtype=np.int64)
    for i, kmer in enumerate(kmers):
        bins = kmerus.occ_bin[kmerus.rows(kmer)]
        np.add.at(counts[i], bins[bins >= 0], 1)          # -1: outside the Hi-C map
    return counts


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
    scale: str = "log",              # "log" | "symlog" | "linear"
    max_decades: float = 4.0,        # dynamic range displayed, in powers of ten
    vmax_percentile: float = 100.0,  # 100 = no clipping at all
    zero_color: str = "0.93",        # colour used for exact zeros
) -> None:
    """
    Heatmap of the k-mer counts (k-mers x genomic bins).

    Colour scale
    ------------
    scale="log"    : LogNorm, colourbar ticked at powers of ten. Exact zeros are
                     masked and drawn in *zero_color* (they are "absent", not
                     "very small"), which is the honest way to show sparse data
                     on a log axis. The displayed range is capped at
                     *max_decades* decades below vmax so that a handful of tiny
                     values does not flatten the rest of the map.
    scale="symlog" : SymLogNorm, linear below the smallest meaningful value and
                     logarithmic above; zeros stay in the colourmap.
    scale="linear" : plain linear norm (only useful for near-uniform data).

    A log10 scale is far easier for a reader to decode than PowerNorm(gamma):
    every step of the colourbar is "x10", and the tick labels state it.
    """
    n_kmers, n_bins = mat.shape

    # Square-ish canvas: ratio clamped so neither axis dominates (max 3:1)
    BASE  = 16.0
    ratio = max(0.33, min(n_bins / n_kmers, 3.0))
    fig_w = max(10.0, BASE * ratio / (1 + ratio) * 2)
    fig_h = max( 8.0, BASE * 1    / (1 + ratio) * 2)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), constrained_layout=True)

    data    = mat.astype(np.float64)
    nonzero = data[data > 0]

    if nonzero.size == 0:                       # degenerate case
        scale = "linear"

    if scale == "linear":
        norm      = mcolors.Normalize(vmin=0.0, vmax=data.max())
        plot_data = data
        cbar_label = "Occurrences per bin (linear scale)"
        extend     = "neither"
        has_zero_patch = False

    elif scale == "symlog":
        vmax      = float(np.percentile(nonzero, vmax_percentile))
        linthresh = max(nonzero.min(), vmax / 10 ** max_decades)
        norm      = mcolors.SymLogNorm(linthresh=linthresh, linscale=0.4,
                                       vmin=0.0, vmax=vmax, base=10)
        plot_data = np.clip(data, 0.0, vmax)
        cbar_label = "Occurrences per bin (symlog scale, base 10)"
        extend     = "max" if vmax_percentile < 100 else "neither"
        has_zero_patch = False

    else:                                        # "log"  (default)
        vmax = float(np.percentile(nonzero, vmax_percentile))
        vmin = max(float(nonzero.min()), vmax / 10 ** max_decades)
        if vmin >= vmax:                         # all non-zeros identical
            vmin = vmax / 10.0
        norm       = mcolors.LogNorm(vmin=vmin, vmax=vmax)
        plot_data  = np.ma.masked_where(data <= 0, np.clip(data, None, vmax))
        cbar_label = "Occurrences per bin  (log$_{10}$ scale)"
        extend     = "min" if float(nonzero.min()) < vmin else "neither"
        if vmax_percentile < 100:
            extend = "both" if extend == "min" else "max"
        has_zero_patch = bool((data <= 0).any())

    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad(zero_color)                 # colour of masked zeros

    im = ax.imshow(
        plot_data,
        aspect="auto",
        cmap=cmap_obj,
        interpolation="nearest",
        norm=norm,
    )

    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01, extend=extend)
    cbar.set_label(cbar_label, fontsize=9)

    if scale in ("log", "symlog"):
        sci = mticker.LogFormatterSciNotation(base=10)

        def _fmt(x, pos=None):
            """Powers of ten as 10^n; the symlog zero tick stays a plain 0."""
            if x == 0:
                return "0"
            return sci(x, pos)

        if scale == "log":
            # One tick per decade; add the 2x / 5x sub-ticks if the range is narrow.
            span = math.log10(norm.vmax / norm.vmin)
            subs = (1.0,) if span >= 3 else (1.0, 2.0, 5.0)
            cbar.ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=subs))
            cbar.ax.yaxis.set_minor_locator(
                mticker.LogLocator(base=10, subs=tuple(np.arange(2, 10) * 0.1))
            )
        else:
            # SymLogNorm: the colourbar axis is already a symlog axis, whose
            # default locator handles the linear zero region correctly. A plain
            # LogLocator would place ticks outside the visible range and the
            # bar would come out unlabelled - so only the formatter is set here.
            cbar.ax.yaxis.set_major_locator(
                mticker.SymmetricalLogLocator(linthresh=norm.linthresh, base=10)
            )
            cbar.ax.yaxis.set_minor_locator(
                mticker.SymmetricalLogLocator(linthresh=norm.linthresh, base=10,
                                              subs=list(range(2, 10)))
            )

        cbar.ax.yaxis.set_major_formatter(mticker.FuncFormatter(_fmt))
        cbar.ax.tick_params(which="major", labelsize=8, length=4)
        cbar.ax.tick_params(which="minor", length=2)

    if has_zero_patch:
        # Explicit key for the "absent" colour - a log axis cannot show 0.
        zero_handle = Patch(facecolor=zero_color, edgecolor="0.6", linewidth=0.5,
                            label="0 (k-mer absent from bin)")
        ax.legend(handles=[zero_handle], loc="lower left",
                  bbox_to_anchor=(0.0, 1.005), frameon=False, fontsize=9)

    ax.set_xlabel("Genomic bin index", fontsize=11)
    ax.set_title(
        f"{filament_name} - k-mer frequency matrix  (k={ksize},  "
        f"{n_kmers} k-mers x {n_bins} bins)",
        fontsize=12, fontweight="bold",
        pad=24 if has_zero_patch else 10,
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
    kmerus_path: str | Path,
    sequence: str,
    filament_name: str,
    out_dir: str | Path,
    dpi: int = 300,
    # heatmap options
    cmap: str = "viridis",
    scale: str = "log",
    max_decades: float = 4.0,
    vmax_percentile: float = 99.0,
    sort_by_mean: bool = True,
    # histogram options
    hist_bins: int = 40,
) -> None:
    """
    Read a kmerus folder and produce the three diagnostic figures.

    Parameters
    ----------
    kmerus_path    : folder written by `sherpa kmerize`
    sequence       : nucleotide sequence of the filament (case-insensitive)
    filament_name  : short label used in titles and output file names (e.g. "LYS2")
    out_dir        : output directory
    dpi            : figure resolution
    cmap           : matplotlib colormap for the heatmap
    scale          : heatmap colour scale - "log" (default), "symlog" or "linear"
    max_decades    : number of decades displayed below vmax on the log scale
    vmax_percentile: percentile (of non-zero values) used as vmax; 100 = no clipping
    sort_by_mean   : sort heatmap rows by mean signal (highest on top)
    hist_bins      : number of bins for the occurrence histogram
    """

    # ── paths ────────────────────────────────────────────────────────────────
    kmerus   = Kmerus(str(kmerus_path))
    ksize    = kmerus.ksize
    base     = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)
    tag      = f"{filament_name}_k{ksize}"
    heatmap_path   = str(base / f"{tag}_heatmap.pdf")
    scatter_path   = str(base / f"{tag}_scatter.pdf")
    histogram_path = str(base / f"{tag}_histogram.pdf")

    # ── filament k-mers (unique, preserve order) ─────────────────────────────
    filament_kmers = sliding_kmers(sequence, ksize, dedup=True)
    print(f"Filament k-mers: {len(filament_kmers)} unique {ksize}-mers "
          f"(from {len(sequence) - ksize + 1} positions)")

    sub_mat     = count_per_bin(kmerus, filament_kmers)
    kmer_labels = list(filament_kmers)
    rows        = [kmerus.rows(k) for k in filament_kmers]
    occurrences = np.array([r.stop - r.start for r in rows])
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
        scale=scale,
        max_decades=max_decades,
        vmax_percentile=vmax_percentile,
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
    ROOT           = Path(__file__).resolve().parents[2]
    KMERUS         = ROOT / "resources/kmerus/S288c-Lys2_kmerus_k8_5000bp_raw"
    FILAMENT_NAME  = "LYS2"
    SEQUENCE       = (
        "TGTTGGAATAAAAATCAACTATCATCTATTAACTAGTATTTATATTACTAGTATATTATCATATACGGTGTTAGAAGATGACATAAaTgATGAGAAACAGTCATCgAAaTTAGTGGAAGCTGAAAtGCAAGGATTGATAATGTAATAGGATAAatgAAtATAAACATATAAAatgatgatAATAATatTAATATTATTATGTAGAAATATAGATTCCcTTTTGtGGATTCCTATATCCTCGAGGAGAACTTCTAGTATAaTTCTgTATACCTAATATTATAGCCTTTATCAACAATGGAATCCCAACAATTATCTCAAaATTCACccATTTCTCAGATCaAGCTgtcgacattCCATGGAAAagatctTTTacgcgtAAAggtaccCCActtaagAAAgagctc"
    )

    OUT_DIR        = ROOT / "outputs/kmerus"
    DPI            = 300
    CMAP           = 'YlOrBr'
    SCALE           = "symlog"   # "log" | "symlog" | "linear"
    MAX_DECADES     = 4.0     # dynamic range shown below the max, in x10 steps
    VMAX_PERCENTILE = 95   # 100 = no clipping; 99.5 to tame a few outliers
    SORT_BY_MEAN   = False
    HIST_BINS      = 40

    # ── Run ───────────────────────────────────────────────────────────────────
    run(
        kmerus_path     = KMERUS,
        sequence        = SEQUENCE,
        filament_name   = FILAMENT_NAME,
        out_dir         = OUT_DIR,
        dpi             = DPI,
        cmap            = CMAP,
        scale           = SCALE,
        max_decades     = MAX_DECADES,
        vmax_percentile = VMAX_PERCENTILE,
        sort_by_mean    = SORT_BY_MEAN,
        hist_bins       = HIST_BINS,
    )