"""The D-loops of all the cells pooled: histograms of their lifetime, size and genomic bin.
"""

import math
from os.path import join
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_period_histogram(
    mat: np.ndarray,
    unit: str,
    filament_name: str,
    n_cells: int,
    plots_dir: str,
    n_timepoints: int | None = None,
    n_hours: int | None = None,
    plot_format: str = "png",
    width: int = 14,
    height: int = 12,
    dpi: int = 96,
) -> None:

    if mat.size == 0 or not np.isfinite(mat).any():
        return

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

    # Time conversion if needed
    if n_timepoints is not None and n_hours is not None:
        dt_s = round((float(n_hours) / float(n_timepoints)) * 3600.0, 4)
        dt_m = round(dt_s / 60.0, 4)
        mat = mat * dt_m

    # Histogram logic
    hist, bin_edges = np.histogram(mat, bins=100)
    bin_width = bin_edges[1] - bin_edges[0]
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    ax.bar(
        bin_centers,
        hist,
        width=bin_width,
        color="royalblue",
        alpha=0.8,
        edgecolor="black",
        linewidth=0.3,
        align="center"
    )

    # Mean and median lines
    mean_val = np.mean(mat)
    median_val = np.median(mat)
    ax.axvline(float(mean_val), color="red", linestyle="-", linewidth=2, label=f"Mean = {mean_val:.3g}")
    ax.axvline(float(median_val), color="green", linestyle="--", linewidth=2, label=f"Median = {median_val:.3g}")
    ax.legend(fontsize=10)

    # X-axis ticks
    n = 20
    data_min, data_max = np.nanmin(mat), np.nanmax(mat)
    xmin, xmax = math.floor(data_min / n) * n, math.ceil(data_max / n) * n
    data_range = xmax - xmin
    margin = data_range * 0.02
    ax.set_xlim(xmin - margin, xmax + margin)
    ax.set_xticks(np.arange(xmin, xmax + n, n))
    ax.tick_params(axis="x", labelrotation=90, labelsize=8)

    # Labels and save
    ax.set_xlabel(f"period ({unit})", fontsize=14)
    ax.set_ylabel("Frequency", fontsize=14)
    ax.set_title(f"{filament_name} period histogram ({n_cells} cells)", fontsize=16)
    ax.tick_params(axis="both", labelsize=12)
    ax.set_yscale("log")

    plt.tight_layout()
    output_path = join(plots_dir, f"{filament_name}_dloops_period_histogram.{plot_format}")
    plt.savefig(output_path, format=plot_format)
    plt.close(fig)


def _bin_counts(mat) -> Dict[str, int]:
    """{bin: count} of the bins present, like Counter(mat) but without a Python
    loop over the rows (tens of millions on D-loop heavy sims)."""
    vc = pd.Series(mat).value_counts(sort=False)
    return {str(k): int(v) for k, v in vc.items() if v > 0}


def plot_bins_histogram(
    mat: np.ndarray,
    unit: str,
    filament_name: str,
    n_cells: int,
    plots_dir: str,
    plot_format: str = "png",
    width: int = 14,
    height: int = 12,
    dpi: int = 96,
) -> None:
    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

    # Categorical bins logic
    counts = _bin_counts(mat)
    labels = sorted(counts.keys(), key=lambda x: (int(x.split(":")[0]), int(x.split(":")[1])))
    values = [counts[label] for label in labels]

    ax.bar(
        range(len(labels)),
        values,
        color="royalblue",
        alpha=0.8,
        edgecolor="black",
        linewidth=0.3
    )

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=8)

    # Labels and save
    ax.set_xlabel(f"bins ({unit})", fontsize=10)
    ax.set_ylabel("Frequency", fontsize=14)
    ax.set_title(f"{filament_name} bins histogram ({n_cells} cells)", fontsize=16)
    ax.tick_params(axis="both", labelsize=12)
    ax.set_yscale("log")

    plt.tight_layout()
    output_path = join(plots_dir, f"{filament_name}_dloops_bins_histogram.{plot_format}")
    plt.savefig(output_path, format=plot_format)
    plt.close(fig)


def plot_bins_grouped_histogram(
    mat: np.ndarray,
    unit: str,
    filament_name: str,
    donors_bins: Dict[str, List[str]],
    n_cells: int,
    plots_dir: str,
    plot_format: str = "png",
    width: int = 14,
    height: int = 12,
    dpi: int = 96,
) -> None:
    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

    # --- Count occurrences of each bin ---
    counts = _bin_counts(mat)
    donors_bins_reversed = {b: d for d, bins in donors_bins.items() for b in bins}

    # --- Group counts by donor (on-target), everything else is off-target ---
    counts_grouped = {d: 0 for d in donors_bins.keys()}
    counts_grouped["Off-target"] = 0

    for b, c in counts.items():
        donor = donors_bins_reversed.get(b, "Off-target")
        counts_grouped[donor] += c

    labels = list(counts_grouped.keys())
    values = [counts_grouped[label] for label in labels]

    # --- One color per bar ---
    cmap = plt.get_cmap("tab10")
    colors = [cmap(i % 10) for i in range(len(labels))]

    bars = ax.bar(
        range(len(labels)),
        values,
        color=colors,
        alpha=0.9,
        edgecolor="black",
        linewidth=0.5,
    )

    # --- Annotate bars with exact D-loop counts ---
    for bar, value in zip(bars, values):
        x = bar.get_x() + bar.get_width() / 2
        y = bar.get_height()

        if value > 0:
            ax.text(
                x,
                y * 1.08,
                f"{value}",
                ha="center",
                va="bottom",
                fontsize=10,
                rotation=0,
            )

    # --- Axes and labels ---
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=10)

    ax.set_xlabel(f"Bin groups ({unit})", fontsize=14)
    ax.set_ylabel("Number of D-loops", fontsize=14)
    ax.set_title(
        f"{filament_name} grouped D-loop bin histogram ({n_cells} cells)",
        fontsize=16,
    )

    ax.tick_params(axis="y", labelsize=12)

    # --- Choose scale based on the spread of values ---
    # Log scale is only used when values span more than one order of magnitude;
    # otherwise linear is more readable. In both cases the y-axis is anchored
    # just below the smallest non-zero value so bars do not appear
    # artificially stretched from the bottom.
    non_zero = [v for v in values if v > 0]
    if non_zero:
        min_val = min(non_zero)
        max_val = max(non_zero)
        ratio = max_val / min_val if min_val > 0 else 1

        if ratio > 20:
            ax.set_yscale("log")
            ax.set_ylim(bottom=min_val * 0.5)
        else:
            ax.set_yscale("linear")
            ax.set_ylim(bottom=min_val * 0.7)

    plt.tight_layout()
    output_path = join(
        plots_dir,
        f"{filament_name}_dloops_bins_grouped_histogram.{plot_format}",
    )
    plt.savefig(output_path, format=plot_format, bbox_inches="tight")
    plt.close(fig)


def plot_size_histograms(
    sizes: np.ndarray,
    bins: np.ndarray,
    unit: str,
    filament_name: str,
    donor_names: List[str],
    donor_bins: Dict[str, List[str]],
    n_cells: int,
    plots_dir: str,
    n_bins: int = 100,
    plot_format: str = "png",
    width: int = 14,
    height: int = 12,
    dpi: int = 96,
    shared_xlim: bool = True,
) -> None:
    """
    Plot D-loop size distribution histograms for multiple groups:

    - "All": all D-loops
    - Per donor (on-target): D-loops whose bin belongs to a given donor
    - "Off-target": D-loops not assigned to any donor

    The function is robust to:
    - empty groups
    - NaN values
    - constant-valued distributions (avoids matplotlib xlim warnings)
    """

    tick_step = 40

    # --- Precompute donor bin sets ---
    donor_bin_sets: Dict[str, set[str]] = {
        donor: set(donor_bins.get(donor, [])) for donor in donor_names
    }

    all_donor_bins: set[str] = set().union(*donor_bin_sets.values())

    # --- Define groups ---
    groups: List[Tuple[str, str, np.ndarray]] = []

    # All data
    groups.append(("All", "all", np.ones(len(sizes), dtype=bool)))

    # Per donor (pandas isin: on a categorical it tests the few categories, not every row)
    bins = pd.Series(bins)
    for donor in donor_names:
        mask = bins.isin(list(donor_bin_sets[donor])).to_numpy()
        groups.append((donor, f"donor_{donor}", mask))

    # Off-target (not assigned to any donor)
    offtarget_mask = ~bins.isin(list(all_donor_bins)).to_numpy()
    groups.append(("Off-target", "offtarget", offtarget_mask))

    # --- Compute global x-limits if requested ---
    global_xlim: Tuple[float, float] | None = None
    if shared_xlim:
        valid_sizes = sizes[~np.isnan(sizes)]
        if valid_sizes.size > 0:
            gmin = math.floor(float(np.min(valid_sizes)) / tick_step) * tick_step
            gmax = math.ceil(float(np.max(valid_sizes)) / tick_step) * tick_step

            if gmin == gmax:
                gmin -= tick_step / 2
                gmax += tick_step / 2

            global_xlim = (gmin, gmax)

    # --- Plot each group ---
    for label, suffix, mask in groups:
        group_sizes = sizes[mask]

        # Remove NaNs
        group_sizes = group_sizes[~np.isnan(group_sizes)]

        if group_sizes.size == 0:
            print(f"[plot_size_histograms] No valid data for '{label}' — skipping.")
            continue

        fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

        # Histogram
        hist, bin_edges = np.histogram(group_sizes, bins=n_bins)
        bin_width = bin_edges[1] - bin_edges[0]
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        ax.bar(
            bin_centers,
            hist,
            width=bin_width,
            color="royalblue",
            alpha=0.8,
            edgecolor="black",
            linewidth=0.3,
            align="center",
        )

        # Statistics
        mean_val = float(np.mean(group_sizes))
        median_val = float(np.median(group_sizes))

        ax.axvline(mean_val, color="red", linestyle="-", linewidth=2,
                   label=f"Mean = {mean_val:.3g}")
        ax.axvline(median_val, color="green", linestyle="--", linewidth=2,
                   label=f"Median = {median_val:.3g}")
        ax.legend(fontsize=12)

        # X-axis limits
        if global_xlim is not None:
            xmin, xmax = global_xlim
        else:
            xmin = math.floor(float(np.min(group_sizes)) / tick_step) * tick_step
            xmax = math.ceil(float(np.max(group_sizes)) / tick_step) * tick_step

            if xmin == xmax:
                xmin -= tick_step / 2
                xmax += tick_step / 2

        margin = (xmax - xmin) * 0.02
        ax.set_xlim(xmin - margin, xmax + margin)

        ax.set_xticks(np.arange(xmin, xmax + tick_step, tick_step))
        ax.tick_params(axis="x", labelrotation=90, labelsize=8)

        # Labels and title
        ax.set_xlabel(f"Size ({unit})", fontsize=14)
        ax.set_ylabel("Frequency", fontsize=14)
        ax.set_title(
            f"{filament_name} – {label} D-loop size distribution ({n_cells} cells)",
            fontsize=16,
        )
        ax.tick_params(axis="both", labelsize=12)

        plt.tight_layout()

        output_path = join(
            plots_dir,
            f"{filament_name}_dloops_size_{suffix}.{plot_format}",
        )
        plt.savefig(output_path, format=plot_format, dpi=dpi)
        plt.close(fig)
