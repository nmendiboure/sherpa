"""The D-loops of all the cells: histograms of their lifetime, their size and their bin."""

import math
from os.path import join

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _histogram(values: np.ndarray, title: str, xlabel: str, path: str, *, tick_step: int,
               limits: tuple[float, float], log: bool = False) -> None:
    """With the mean and the median. `limits`: the x axis goes from the tick before to the tick after."""
    fig, ax = plt.subplots(figsize=(14, 12), dpi=96)
    counts, edges = np.histogram(values, bins=100)
    ax.bar((edges[:-1] + edges[1:]) / 2, counts, width=edges[1] - edges[0], color="royalblue", alpha=0.8,
           edgecolor="black", linewidth=0.3)
    mean, median = np.mean(values), np.median(values)
    ax.axvline(mean, color="red", linestyle="-", linewidth=2, label=f"Mean = {mean:.3g}")
    ax.axvline(median, color="green", linestyle="--", linewidth=2, label=f"Median = {median:.3g}")
    ax.legend(fontsize=12)

    low, high = math.floor(limits[0] / tick_step) * tick_step, math.ceil(limits[1] / tick_step) * tick_step
    high = max(high, low + tick_step)
    margin = 0.02 * (high - low)
    ax.set_xlim(low - margin, high + margin)
    ax.set_xticks(np.arange(low, high + tick_step, tick_step))
    ax.tick_params(axis="x", labelrotation=90)
    ax.tick_params(axis="both", labelsize=12)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel("Frequency", fontsize=14)
    ax.set_title(title, fontsize=16)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_period_histogram(
    minutes         : np.ndarray,
    filament_name   : str,
    n_cells         : int,
    outdir          : str,
    plot_format     : str,
) -> None:
    """How long the D-loops last."""
    if minutes.size:
        _histogram(minutes, f"{filament_name} period histogram ({n_cells} cells)", "period (minutes)",
                   join(outdir, f"{filament_name}_dloops_period_histogram.{plot_format}"),
                   tick_step=20, limits=(minutes.min(), minutes.max()), log=True)


def plot_size_histograms(
    sizes           : np.ndarray,
    bins            : pd.Series,
    donors_bins     : dict[str, list[str]],
    filament_name   : str,
    n_cells         : int,
    outdir          : str,
    plot_format     : str,
) -> None:
    """One histogram for all the D-loops, one per donor and one for those off the donors, on the same axis."""
    on_donor = {donor: bins.isin(its_bins).to_numpy() for donor, its_bins in donors_bins.items()}
    groups = [("All", "all", np.ones(sizes.size, dtype=bool)),
              *((donor, f"donor_{donor}", mask) for donor, mask in on_donor.items()),
              ("Off-target", "offtarget", ~np.any(list(on_donor.values()), axis=0))]
    for label, suffix, mask in groups:
        if mask.any():
            _histogram(sizes[mask], f"{filament_name} – {label} D-loop size distribution ({n_cells} cells)",
                       "Size (bp)", join(outdir, f"{filament_name}_dloops_size_{suffix}.{plot_format}"),
                       tick_step=40, limits=(sizes.min(), sizes.max()))


def plot_bins_histogram(
    bins            : pd.Series,
    filament_name   : str,
    n_cells         : int,
    outdir          : str,
    plot_format     : str,
) -> None:
    """The number of D-loops in each bin that has some, along the genome."""
    counts = bins.value_counts()
    counts = {name: n for name, n in counts.items() if n > 0}
    names = sorted(counts, key=lambda name: tuple(map(int, name.split(":"))))

    fig, ax = plt.subplots(figsize=(14, 12), dpi=96)
    ax.bar(range(len(names)), [counts[name] for name in names], color="royalblue", alpha=0.8, edgecolor="black",
           linewidth=0.3)
    ax.set_xticks(range(len(names)), names, rotation=90)
    ax.set_xlabel("bins (bp)", fontsize=10)
    ax.set_ylabel("Frequency", fontsize=14)
    ax.set_title(f"{filament_name} bins histogram ({n_cells} cells)", fontsize=16)
    ax.tick_params(axis="both", labelsize=12)
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(join(outdir, f"{filament_name}_dloops_bins_histogram.{plot_format}"))
    plt.close(fig)


def plot_bins_grouped_histogram(
    bins            : pd.Series,
    donors_bins     : dict[str, list[str]],
    filament_name   : str,
    n_cells         : int,
    outdir          : str,
    plot_format     : str,
) -> None:
    """The number of D-loops on each donor, and off the donors."""
    counts = {donor: int(bins.isin(its_bins).sum()) for donor, its_bins in donors_bins.items()}
    counts["Off-target"] = len(bins) - sum(counts.values())

    fig, ax = plt.subplots(figsize=(14, 12), dpi=96)
    ax.bar(range(len(counts)), counts.values(), color=plt.get_cmap("tab10").colors[:len(counts)], alpha=0.9,
           edgecolor="black", linewidth=0.5)
    for x, n in enumerate(counts.values()):
        if n > 0:
            ax.text(x, n * 1.08, str(n), ha="center", va="bottom", fontsize=10)
    ax.set_xticks(range(len(counts)), counts, rotation=90, fontsize=10)
    ax.tick_params(axis="y", labelsize=12)
    ax.set_xlabel("Bin groups (bp)", fontsize=14)
    ax.set_ylabel("Number of D-loops", fontsize=14)
    ax.set_title(f"{filament_name} grouped D-loop bin histogram ({n_cells} cells)", fontsize=16)
    seen = [n for n in counts.values() if n > 0]
    if seen:
        wide = max(seen) > 20 * min(seen)
        ax.set_yscale("log" if wide else "linear")
        ax.set_ylim(bottom=min(seen) * (0.5 if wide else 0.7))
    fig.tight_layout()
    fig.savefig(join(outdir, f"{filament_name}_dloops_bins_grouped_histogram.{plot_format}"), bbox_inches="tight")
    plt.close(fig)
