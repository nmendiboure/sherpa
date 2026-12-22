"""When events first happen in a cell: ECDF over the cells of the first association, D-loop and
D-loop extension, genome-wide or on one donor.
"""

import os
from os.path import join
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from sherpa.plots.style import dump_hours, time_axis


def plot_ecdf_events(
    ecdf_dict: dict,
    filament_name: str,
    outdir: str,
    n_hours: float,
    donor: str | None = None,
    plot_format: str = "png",
    width: int = 14,
    height: int = 12,
    dpi: int = 96,
) -> None:
    """
    Plot ECDF curves for key event times.

    If donor is None:
        - use global keys: "t_1st_association", "t_1st_dloop", "t_1st_dext"
    If donor is not None:
        - use donor-specific keys:
          f"{donor}_t_1st_association", f"{donor}_t_1st_dloop", f"{donor}_t_1st_dext"

    Curves:
        - blue  : first association
        - red   : first D-loop
        - green : D-loop extension
    """

    if donor is None:
        keys = ["t_1st_association", "t_1st_dloop", "t_1st_dext"]
        title = f"{filament_name} – ECDF of global events"
        suffix = "global"
    else:
        keys = [
            f"{donor}_t_1st_association",
            f"{donor}_t_1st_dloop",
            f"{donor}_t_1st_dext",
        ]
        title = f"{filament_name} – ECDF of events for donor {donor}"
        suffix = f"donor_{donor}"

    # Collect available curves (ignore missing keys gracefully)
    curves: List[Tuple[str, np.ndarray]] = []
    for k in keys:
        arr = ecdf_dict.get(k, None)
        if arr is None:
            continue
        arr = np.asarray(arr, dtype=float).ravel()
        if arr.size == 0:
            continue
        curves.append((k, arr))

    if not curves:
        return

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

    color_map = {"association": "blue", "dloop": "red", "dext": "green"}
    label_map = {
        "association": "First association",
        "dloop": "First D-loop",
        "dext": "D-loop extension",
    }

    for k, arr in curves:
        if "t_1st_association" in k:
            kind = "association"
        elif "t_1st_dloop" in k:
            kind = "dloop"
        elif "t_1st_dext" in k:
            kind = "dext"
        else:
            continue

        ax.plot(
            dump_hours(arr.size, n_hours),
            arr,
            linewidth=2.0,
            color=color_map.get(kind, "black"),
            label=label_map.get(kind, k),
        )

    ax.set_title(title, fontsize=22, pad=20)
    time_axis(ax, n_hours)
    ax.set_ylabel("Fraction of cells", fontsize=20, labelpad=20)

    ax.set_ylim(0.0, 1.05)

    ax.tick_params(axis="y", labelsize=18)
    ax.grid(True, color="lightgray", alpha=0.5)
    ax.legend(fontsize=18, loc="lower right")

    fig.tight_layout()

    os.makedirs(outdir, exist_ok=True)
    fname = f"{filament_name}_ecdf_events_{suffix}.{plot_format}"
    outpath = join(outdir, fname)
    fig.savefig(outpath, format=plot_format, bbox_inches="tight")
    plt.close(fig)
