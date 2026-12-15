"""Figures of one cell: trajectories and occupancy matrix.
"""

import os
from os.path import join

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from numpy import load as np_load
from numpy.lib.npyio import NpzFile

import sherpa.plots.style  # noqa: F401  (Agg backend and the shared font)


def plot_occupancy(
    occupancy_npz: NpzFile | str,
    *,
    outdir: str,
    n_hours: int | None = None,
    plot_format: str = "pdf",
    width: int = 16,
    height: int = 11,
    dpi: int = 192
) -> None:

    # ---- Load data ----
    if isinstance(occupancy_npz, str):
        occupancy_npz = np_load(occupancy_npz, allow_pickle=True)

    mat = np.asarray(occupancy_npz["occupancy"])
    if mat.size == 0:
        return

    mat_max = np.nanmax(mat)
    if not np.isfinite(mat_max) or mat_max == 0:
        return

    flt_name = str(occupancy_npz["filament_name"][0])
    capture_every = int(occupancy_npz["capture_every"][0])
    c_id = int(occupancy_npz["cell_id"][0])

    os.makedirs(outdir, exist_ok=True)
    output_path = join(outdir, f"{flt_name}_occupancy_states_cell_{c_id}.{plot_format}")

    colors_mat_all = {
        0: (1.0, 1.0, 1.0),                     # Free site
        1: (10 / 255, 130 / 255, 200 / 255),    # Off-target synaptic complex
        2: (50 / 255, 200 / 255, 100 / 255),    # On-target synaptic complex
        3: (0.0, 0.0, 1.0),                     # Off-target D-loop
        4: (60 / 255, 120 / 255, 60 / 255),     # On-target D-loop
    }

    labels_dict = {
        0: "Free site",
        1: "Off-target synaptic complex",
        2: "On-target synaptic complex",
        3: "Off-target D-loop",
        4: "On-target D-loop",
    }

    # ---- Colormap only for states present in the matrix ----
    unique_states_mat = np.unique(mat)
    states_mat_in_data = sorted(s for s in colors_mat_all.keys() if s in unique_states_mat)
    if not states_mat_in_data:
        return

    cmap_list = [colors_mat_all[s] for s in states_mat_in_data]
    boundaries = [states_mat_in_data[0] - 0.5] + [s + 0.5 for s in states_mat_in_data]
    cmap = ListedColormap(cmap_list)
    norm = BoundaryNorm(boundaries, len(cmap_list))

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
    plt.gca().set_facecolor('white')

    im = ax.imshow(
        mat,
        cmap=cmap,
        norm=norm,
        origin="upper",
        aspect="auto",
        interpolation="nearest",
    )

    ax.set_title(f"Occupancy matrix of {flt_name}, cell {c_id}", fontsize=20, pad=20)

    # X-axis
    ax.set_xlim(0, mat.shape[1])
    ax.set_xlabel("ssDNA filament length (nt)", fontsize=16)
    ax.tick_params(axis="x", labelsize=12)

    # Y-axis: hours if provided, else "no. unit"
    n_rows = mat.shape[0]

    if n_hours is not None:
        if float(n_hours) <= 0:
            raise ValueError("n_hours must be > 0 when provided.")

        ax.set_ylabel("Time (hours)", fontsize=16)

        # Nice integer hour ticks: 0..n_hours (inclusive)
        hour_ticks = np.arange(0, int(np.ceil(float(n_hours))) + 1, 1, dtype=int)

        # Map hour -> row coordinate (0 at top, n_rows at bottom)
        y_ticks = (hour_ticks / float(n_hours)) * float(n_rows)

        # Small margin above 0 and below max for breathing space
        margin_frac = 0.02
        y_margin = float(n_rows) * margin_frac
        ax.set_ylim(n_rows + y_margin, -y_margin)

        ax.set_yticks(y_ticks)
        ax.set_yticklabels([str(int(h)) for h in hour_ticks], fontsize=12)

    else:
        ax.set_ylabel("Time (no. unit)", fontsize=16)

        # Keep row 0 at the top
        ax.set_ylim(n_rows, 0)

        # Tick every 100 rows (original behavior)
        y_tickvals = np.arange(0, n_rows, 100)[::-1]
        y_ticktext = [str(int(i) * capture_every) for i in y_tickvals]
        ax.set_yticks(y_tickvals)
        ax.set_yticklabels(y_ticktext, fontsize=12)

    # Legend: only states present
    legend_handles = []
    for state in states_mat_in_data:
        color = colors_mat_all.get(state)
        if color is None:
            continue
        legend_handles.append(mpatches.Patch(color=color, label=labels_dict[state]))

    if legend_handles:
        ax.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.15),
            fancybox=True,
            shadow=False,
            ncol=len(legend_handles),
            fontsize=20,
        )

    plt.tight_layout()
    fig.savefig(
        output_path,
        format=plot_format,
        dpi=dpi,
        bbox_inches="tight",
        transparent=False,
    )
    plt.close(fig)


def plot_trajectories(
    mat             : np.ndarray,
    attr            : str,
    filament_name   : str,
    cell_id         : int,
    outdir          : str,
    plot_format     : str = "png",
    y_max           : int | None = None,
    x_max           : int | None = None,
    n_hours         : int | None = None,
    width           : int = 14,
    height          : int = 12,
    dpi             : int = 96,
) -> None:
    """
    Plot a single trajectory.
    """
    os.makedirs(outdir, exist_ok=True)
    output_path = os.path.join(outdir, f"{filament_name}_{attr}_{cell_id}.{plot_format}")

    mat = np.asarray(mat).ravel()
    if mat.size == 0:
        return

    n_avail = mat.size

    # Reference duration in "steps" (timeline length)
    if x_max is None:
        x_ref = n_avail
    else:
        x_ref = int(max(1, x_max))

    # Number of points we can actually plot
    n_plot = int(min(n_avail, x_ref))
    if n_plot <= 0:
        return

    # Y max based on available data
    if y_max is None:
        finite = mat[np.isfinite(mat[:n_plot])]
        y_max = int(np.nanmax(finite)) if finite.size else 1
    y_max = max(1, int(y_max))

    # ---- Build x axis (steps or hours) ----
    if n_hours is not None:
        if x_ref <= 0:
            raise ValueError("x_max must be > 0 when n_hours is provided.")
        if float(n_hours) <= 0:
            raise ValueError("n_hours must be > 0 when provided.")

        # IMPORTANT: normalize time on x_ref, not on the available length
        hours_per_step = float(n_hours) / float(x_ref)

        x = np.arange(n_plot, dtype=float) * hours_per_step
        x_label = "Time (hours)"
        x_limit = float(n_hours)

        # Force integer hour ticks 0..n_hours (inclusive)
        x_ticks = np.arange(0, int(np.ceil(float(n_hours))) + 1, 1, dtype=int)

    else:
        x = np.arange(n_plot, dtype=int)
        x_label = "Time (steps)"
        x_limit = float(x_ref)
        x_ticks = None

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    ax.plot(
        x,
        mat[:n_plot],
        lw=2,
        color="tab:blue",
        label=f"{filament_name} – cell {cell_id}",
    )

    ax.set_title(f"Trajectory: {filament_name} (cell {cell_id})", fontsize=22, pad=20)
    ax.set_xlabel(x_label, fontsize=20, labelpad=25)
    ax.set_ylabel(attr, fontsize=20, labelpad=25)

    # Small x margin for breathing space
    margin_frac = 0.02
    x_margin = x_limit * margin_frac
    ax.set_xlim(-x_margin, x_limit + x_margin)

    ax.set_ylim(0, y_max + 1)

    # Y ticks
    y_ticks = np.linspace(0, y_max, 10)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f"{int(t)}" for t in y_ticks], fontsize=16)

    # X ticks (hours)
    if x_ticks is not None:
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([str(int(t)) for t in x_ticks], fontsize=18)
    else:
        ax.tick_params(axis="x", labelsize=18)

    ax.grid(True, color="lightgray", linewidth=1, alpha=0.7)
    ax.legend(frameon=False, fontsize=16)

    plt.tight_layout()
    plt.savefig(output_path, format=plot_format)
    plt.close(fig)
