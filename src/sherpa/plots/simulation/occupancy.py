"""Filament occupancy over time, averaged over the cells: the DLC curve of a donor (D-loops seen
through a crosslinking probe) and the fraction of filament bp in each state.
"""

import os
from os.path import join

import matplotlib.pyplot as plt
import numpy as np


def plot_aggregated_dlc(
    arr             : np.array,
    donor           : str,
    filament_name   : str,
    n_cells         : int,
    outdir          : str,
    crosslinker     : int = 1,
    n_hours         : int | None = None,
    width           : int = 16,
    height          : int = 12,
    plot_format     : str = "png",
    dpi             : int = 96
) -> None:
    y = np.asarray(arr, dtype=float).ravel()
    n_tp = y.size
    if n_tp == 0 or (not np.isfinite(y).any()):
        return

    os.makedirs(outdir, exist_ok=True)


    # ---- X axis: steps or hours ----
    margin_frac = 0.02
    if n_hours is not None:
        if float(n_hours) <= 0:
            raise ValueError("n_hours must be > 0 when provided.")

        hours_per_step = float(n_hours) / float(n_tp)
        x = np.arange(n_tp, dtype=float) * hours_per_step

        x_label = "Time (hours)"
        x_limit = float(n_hours)

        # Force integer hour ticks 0..n_hours (inclusive)
        x_ticks = np.arange(0, int(np.ceil(float(n_hours))) + 1, 1, dtype=int)

        # Small visual margin on both sides
        x_margin = x_limit * margin_frac
        x_lim_left, x_lim_right = -x_margin, x_limit + x_margin
    else:
        x = np.arange(n_tp, dtype=int)
        x_label = "Time (no. unit)"
        x_ticks = None
        x_lim_left, x_lim_right = 0.0, float(n_tp - 1)

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

    ax.plot(x, y, color="darkgreen", linewidth=2.0, label=donor)

    title = (
        f"Aggregated D-loop capture (crosslink density: {crosslinker})\n"
        f"{filament_name} on {donor}\n"
        f"Normalized over {n_cells} cells"
    )

    ax.set_title(title, fontsize=22, pad=20)
    ax.set_xlabel(x_label, fontsize=20, labelpad=25)
    ax.set_ylabel("Proportion of D-loop", fontsize=20, labelpad=25)

    ax.set_xlim(x_lim_left, x_lim_right)

    if x_ticks is not None:
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([str(int(t)) for t in x_ticks], fontsize=22)
    else:
        ax.tick_params(axis="x", labelsize=22)

    # ---- Y limits: small proportional margin below 0 ----
    y_max = float(np.nanmax(y))
    y_range = max(y_max, 1e-6)  # avoid zero-range case

    y_margin = y_range * margin_frac

    y_lim_down = -y_margin
    y_lim_up = y_max + y_margin
    ax.set_ylim(y_lim_down, y_lim_up)
    ax.tick_params(axis="y", labelsize=22)

    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    ax.grid(True, color="lightgray")

    filename = f"{filament_name}_on_{donor}_dlc_aggregated_x_{crosslinker}.{plot_format}"
    output_path = join(outdir, filename)

    plt.tight_layout()
    plt.savefig(output_path, format=plot_format, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_aggregated_frac_bp(
        mat             : np.ndarray,
        attr            : str,
        filament_name   : str,
        filament_size   : int,
        outdir          : str,
        n_hours         : int | None = None,
        plot_format     : str = "png",
        width           : int = 14,
        height          : int = 12,
        dpi             : int = 96
) -> None:
    """
    Plot the fraction of filament base pairs that are in a given state
    (on-target on a given donor, total, off-target) as a function of time.
    """


    y = np.asarray(mat, dtype=float).ravel()
    n_tp = y.shape[0]
    if n_tp == 0:
        return

    # Output path
    os.makedirs(outdir, exist_ok=True)
    output_path = os.path.join(outdir, f"{filament_name}_{attr}.{plot_format}")

    # If everything is NaN or zero, avoid a useless blank plot
    if not np.isfinite(y).any() or np.nanmax(y) == 0:
        return

    # ---- X axis: steps or hours ----
    if n_hours is not None:
        if float(n_hours) <= 0:
            raise ValueError("n_hours must be > 0 when provided.")

        hours_per_step = float(n_hours) / float(n_tp)
        x = np.arange(n_tp, dtype=float) * hours_per_step

        x_label = "Time (hours)"
        x_limit = float(n_hours)

        # Force integer ticks 0..n_hours (inclusive)
        x_ticks = np.arange(0, int(np.ceil(float(n_hours))) + 1, 1, dtype=int)

        # Add a small margin on both sides (visual breathing room)
        margin_frac = 0.02
        x_margin = x_limit * margin_frac
        x_lim_left, x_lim_right = -x_margin, x_limit + x_margin
    else:
        x = np.arange(n_tp, dtype=int)
        x_label = "Time (no. unit)"
        x_limit = float(n_tp)
        x_ticks = None
        x_lim_left, x_lim_right = 0.0, x_limit

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    ax.plot(x, y, color="blue", linewidth=2.0, label=attr)

    # Title
    pretty_attr = attr.replace("frac_bp_", "").replace("_", " ")
    ax.set_title(
        f"{filament_name} – fraction of bp {pretty_attr}\n"
        f"(filament length: {filament_size} nt)",
        fontsize=22,
        pad=20,
    )

    ax.set_xlabel(x_label, fontsize=20, labelpad=20)
    ax.set_ylabel("Fraction of filament occupied (%)", fontsize=20, labelpad=20)

    # X formatting
    ax.set_xlim(x_lim_left, x_lim_right)
    if x_ticks is not None:
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([str(int(t)) for t in x_ticks], fontsize=18)
    else:
        ax.tick_params(axis="x", labelsize=18)

    # Y formatting
    ymax = float(np.nanmax(y)) * 1.1
    if not np.isfinite(ymax) or ymax <= 0:
        ymax = 1.0
    ax.set_ylim(0.0, ymax)

    ax.tick_params(axis="y", labelsize=18)

    # "Nice" Y ticks
    yticks = np.linspace(0, ymax, 11)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{t:.4f}" for t in yticks])

    ax.grid(True, color="lightgray", alpha=0.5)
    ax.legend(fontsize=18, loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, format=plot_format, bbox_inches="tight")
    plt.close(fig)


def plot_aggr_log10_ontarget_offtarget_frac_bp(
    ontarget_arr         : np.ndarray,
    offtarget_arr         : np.ndarray,
    filament_name   : str,
    filament_size   : int,
    donor_name      : str,
    outdir          : str,
    n_hours         : int | None = None,
    plot_format     : str = "png",
    width           : int = 14,
    height          : int = 12,
    dpi             : int = 96,
) -> None:
    """
    Plot aggregated on-target (on a donor) vs off-target filament occupancy over time,
    after log10 transform to compress large dynamic ranges.

    Notes
    -----
    - Uses a log10-safe transform: y_log10 = log10(max(y, eps)),
      where eps is derived from the smallest strictly positive value found
      across both arrays (fallback to 1e-12).
    - on-target is plotted in blue, off-target in red.
    - X axis can be in hours (with integer hour ticks) if n_hours is provided.
    """

    ontarget = np.asarray(ontarget_arr, dtype=float).ravel()
    offtarget = np.asarray(offtarget_arr, dtype=float).ravel()

    n_tp = int(min(ontarget.size, offtarget.size))
    if n_tp <= 0:
        return

    ontarget = ontarget[:n_tp]
    offtarget = offtarget[:n_tp]

    # If everything is NaN or <= 0, avoid blank / meaningless plots
    finite_pos = np.concatenate([ontarget, offtarget])
    finite_pos = finite_pos[np.isfinite(finite_pos) & (finite_pos > 0)]
    if finite_pos.size == 0:
        return

    # ---- log10-safe epsilon ----
    # Use a tiny fraction of the smallest positive value to keep ordering stable.
    min_pos = float(finite_pos.min())
    eps = max(min_pos * 1e-3, 1e-12)

    with np.errstate(divide="ignore", invalid="ignore"):
        ontarget_log = np.log10(np.where(np.isfinite(ontarget) & (ontarget > 0), ontarget, eps))
        offtarget_log = np.log10(np.where(np.isfinite(offtarget) & (offtarget > 0), offtarget, eps))

    # Output path
    os.makedirs(outdir, exist_ok=True)
    output_path = os.path.join(outdir, f"{filament_name}_log10_{donor_name}_vs_offtarget_frac_bp.{plot_format}")

    # ---- X axis: steps or hours ----
    margin_frac = 0.02
    if n_hours is not None:
        if float(n_hours) <= 0:
            raise ValueError("n_hours must be > 0 when provided.")

        hours_per_step = float(n_hours) / float(n_tp)
        x = np.arange(n_tp, dtype=float) * hours_per_step

        x_label = "Time (hours)"
        x_limit = float(n_hours)

        # Integer hour ticks: 0..n_hours (inclusive)
        x_ticks = np.arange(0, int(np.ceil(float(n_hours))) + 1, 1, dtype=int)

        # Small margin on both sides
        x_margin = x_limit * margin_frac
        x_lim_left, x_lim_right = -x_margin, x_limit + x_margin
    else:
        x = np.arange(n_tp, dtype=int)
        x_label = "Time (no. unit)"
        x_ticks = None
        x_lim_left, x_lim_right = 0.0, float(n_tp - 1)

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    ax.plot(x, ontarget_log, color="blue", linewidth=2.2, label=f"On-target ({donor_name})")
    ax.plot(x, offtarget_log, color="red",  linewidth=2.2, label="Off-target")

    ax.set_title(
        f"{filament_name} – log10 fraction of filament occupancy\n"
        f"(filament length: {filament_size} nt)",
        fontsize=22,
        pad=20,
    )
    ax.set_xlabel(x_label, fontsize=20, labelpad=20)
    ax.set_ylabel("log10(fraction of filament occupied)", fontsize=20, labelpad=20)

    # X formatting
    ax.set_xlim(x_lim_left, x_lim_right)
    if x_ticks is not None:
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([str(int(t)) for t in x_ticks], fontsize=18)
    else:
        ax.tick_params(axis="x", labelsize=18)

    # Y formatting
    y_all = np.concatenate([ontarget_log, offtarget_log])
    y_all = y_all[np.isfinite(y_all)]
    if y_all.size == 0:
        plt.close(fig)
        return

    y_min = float(np.min(y_all))
    y_max = float(np.max(y_all))
    if y_min == y_max:
        y_min -= 0.5
        y_max += 0.5
    else:
        y_pad = (y_max - y_min) * 0.05
        y_min -= y_pad
        y_max += y_pad

    ax.set_ylim(y_min, y_max)
    ax.tick_params(axis="y", labelsize=18)

    # "Nice" Y ticks
    yticks = np.linspace(y_min, y_max, 11)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{t:.3f}" for t in yticks], fontsize=16)

    ax.grid(True, color="lightgray", alpha=0.5)
    ax.legend(fontsize=18, loc="upper right")

    fig.tight_layout()
    fig.savefig(output_path, format=plot_format, bbox_inches="tight")
    plt.close(fig)
