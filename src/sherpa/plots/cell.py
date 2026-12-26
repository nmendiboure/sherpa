"""Figures of one cell: its curves and the state of its filament."""

import os
from os.path import join

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from sherpa.plots.style import time_axis, time_rows


# The states of a nt (engine/records.py, dump): name and colour
STATES = {
    0: ("Free site", (1.0, 1.0, 1.0)),
    1: ("Off-target synaptic complex", (10 / 255, 130 / 255, 200 / 255)),
    2: ("On-target synaptic complex", (50 / 255, 200 / 255, 100 / 255)),
    3: ("Off-target D-loop", (0.0, 0.0, 1.0)),
    4: ("On-target D-loop", (60 / 255, 120 / 255, 60 / 255)),
}


def plot_occupancy(
    mat             : np.ndarray,
    filament_name   : str,
    cell_id         : int,
    outdir          : str,
    n_hours         : float,
    plot_format     : str = "png",
) -> None:
    """The state of each nt of the filament over time. Nothing is drawn if it stayed free."""
    if not mat.any():
        return
    os.makedirs(outdir, exist_ok=True)
    present = np.unique(mat).tolist()

    fig, ax = plt.subplots(figsize=(16, 11), dpi=192)
    ax.imshow(np.searchsorted(present, mat), cmap=ListedColormap([STATES[s][1] for s in present]),
              origin="upper", aspect="auto", interpolation="nearest")
    ax.set_title(f"Occupancy matrix of {filament_name}, cell {cell_id}", fontsize=20, pad=20)
    ax.set_xlim(0, mat.shape[1])
    ax.set_xlabel("ssDNA filament length (nt)", fontsize=16)
    ax.tick_params(axis="x", labelsize=12)
    time_rows(ax, mat.shape[0], n_hours, size=12, label_size=16)
    ax.legend(handles=[mpatches.Patch(color=STATES[s][1], label=STATES[s][0]) for s in present],
              loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=len(present), fontsize=20)

    plt.tight_layout()
    fig.savefig(join(outdir, f"{filament_name}_occupancy_states_cell_{cell_id}.{plot_format}"),
                format=plot_format, bbox_inches="tight")
    plt.close(fig)


def plot_trajectories(
    mat             : np.ndarray,
    attr            : str,
    filament_name   : str,
    cell_id         : int,
    outdir          : str,
    y_max           : int,
    dump_every      : float,
    n_hours         : float,
    plot_format     : str = "png",
) -> None:
    """One curve of a cell. The curve of the bins stops with the search: it can be shorter."""
    os.makedirs(outdir, exist_ok=True)
    mat = np.asarray(mat).ravel()

    fig, ax = plt.subplots(figsize=(14, 12), dpi=96)
    ax.plot(np.arange(mat.size) * dump_every / 3600, mat, lw=2, color="tab:blue",
            label=f"{filament_name} – cell {cell_id}")
    ax.set_title(f"Trajectory: {filament_name} (cell {cell_id})", fontsize=22, pad=20)
    time_axis(ax, n_hours)

    ax.set_ylabel(attr, fontsize=20, labelpad=25)
    ax.set_ylim(0, y_max + 1)
    y_ticks = np.linspace(0, y_max, 10).astype(int)
    ax.set_yticks(y_ticks, y_ticks, fontsize=16)

    ax.grid(True, color="lightgray", linewidth=1, alpha=0.7)
    ax.legend(frameon=False, fontsize=16)
    plt.tight_layout()
    plt.savefig(join(outdir, f"{filament_name}_{attr}_{cell_id}.{plot_format}"), format=plot_format)
    plt.close(fig)
