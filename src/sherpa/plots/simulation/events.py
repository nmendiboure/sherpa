"""When events first happen in a cell: ECDF over the cells of the first association, D-loop and
D-loop extension, genome-wide or on one donor.
"""

import os
from os.path import join
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np


def plot_ecdf_events(
    ecdf_dict: dict,
    filament_name: str,
    outdir: str,
    n_hours: int | None = None,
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

    # X-axis length: assume all ECDF arrays share the same time base
    n_tp = curves[0][1].shape[0]
    if n_tp <= 1:
        return

    # ---- X axis: steps or hours ----
    if n_hours is not None:
        if float(n_hours) <= 0:
            raise ValueError("n_hours must be > 0 when provided.")

        hours_per_step = float(n_hours) / float(n_tp)
        x = np.arange(n_tp, dtype=float) * hours_per_step

        x_label = "Time (hours)"
        x_limit = float(n_hours)

        # Force integer hour ticks 0..n_hours (inclusive)
        x_ticks = np.arange(0, int(np.ceil(float(n_hours))) + 1, 1, dtype=int)

        # Small visual margin
        margin_frac = 0.02
        x_margin = x_limit * margin_frac
        x_lim_left, x_lim_right = -x_margin, x_limit + x_margin
    else:
        x = np.arange(n_tp, dtype=int)
        x_label = "Time (no. unit)"
        x_ticks = None
        x_lim_left, x_lim_right = 0.0, float(n_tp - 1)

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

    color_map = {"association": "blue", "dloop": "red", "dext": "green"}
    label_map = {
        "association": "First association",
        "dloop": "First D-loop",
        "dext": "D-loop extension",
    }

    for k, arr in curves:
        # Guard: if arrays differ in length, plot the overlapping prefix
        m = min(n_tp, arr.shape[0])
        if m <= 1:
            continue

        if "t_1st_association" in k:
            kind = "association"
        elif "t_1st_dloop" in k:
            kind = "dloop"
        elif "t_1st_dext" in k:
            kind = "dext"
        else:
            continue

        ax.plot(
            x[:m],
            arr[:m],
            linewidth=2.0,
            color=color_map.get(kind, "black"),
            label=label_map.get(kind, k),
        )

    ax.set_title(title, fontsize=22, pad=20)
    ax.set_xlabel(x_label, fontsize=20, labelpad=20)
    ax.set_ylabel("Fraction of cells", fontsize=20, labelpad=20)

    ax.set_xlim(x_lim_left, x_lim_right)
    ax.set_ylim(0.0, 1.05)

    if x_ticks is not None:
        ax.set_xticks(x_ticks)
        ax.set_xticklabels([str(int(t)) for t in x_ticks], fontsize=18)
    else:
        ax.tick_params(axis="x", labelsize=18)

    ax.tick_params(axis="y", labelsize=18)
    ax.grid(True, color="lightgray", alpha=0.5)
    ax.legend(fontsize=18, loc="lower right")

    fig.tight_layout()

    os.makedirs(outdir, exist_ok=True)
    fname = f"{filament_name}_ecdf_events_{suffix}.{plot_format}"
    outpath = join(outdir, fname)
    fig.savefig(outpath, format=plot_format, bbox_inches="tight")
    plt.close(fig)
