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

from sherpa.plots.style import time_axis, time_rows


def plot_occupancy(
    occupancy_npz: NpzFile | str,
    *,
    outdir: str,
    n_hours: float,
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

    ax.imshow(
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

    time_rows(ax, mat.shape[0], n_hours, size=12, label_size=16)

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
    y_max           : int,
    dump_every      : float,
    n_hours         : float,
    plot_format     : str = "png",
    width           : int = 14,
    height          : int = 12,
    dpi             : int = 96,
) -> None:
    """One curve of a cell. The curve of the bins stops with the search: it can be shorter."""
    os.makedirs(outdir, exist_ok=True)
    mat = np.asarray(mat).ravel()

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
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
