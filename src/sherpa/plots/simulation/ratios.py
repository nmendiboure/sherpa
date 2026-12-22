"""One donor against another over time: the ratio of their DLC or DLE curves.
"""

from os.path import join

import matplotlib.pyplot as plt
import numpy as np

from sherpa.plots.style import dump_hours, time_axis
from sherpa.smoothing import smooth


def plot_inter_donors_ratio(
        arr1: np.ndarray,
        arr2: np.ndarray,
        donor1: str,
        donor2: str,
        filament_name: str,
        agg_type: str,
        outdir: str,
        n_cells: int,
        n_hours: float,
        dump_every: float,
        start_at: float = 1.,
        auto_orient: bool = True,
        each_side: int = 0,                 # rolling median, in points on each side
        min_denom_quantile: float = 0.02,   # mask denominator below this quantile of its positive values
        plot_format: str = "png",
        width: int = 14,
        height: int = 12,
        dpi: int = 96,
):
    import math

    import matplotlib.ticker as mticker

    # ---- 0. Coerce & validate ----
    arr1 = np.asarray(arr1, dtype=np.float64).ravel()
    arr2 = np.asarray(arr2, dtype=np.float64).ravel()

    if arr1.shape != arr2.shape:
        raise ValueError(
            f"arr1 and arr2 must have the same length; "
            f"got {arr1.shape} vs {arr2.shape}."
        )

    n_dumps = arr1.shape[0]
    if n_dumps == 0:
        return

    # ---- 1. Numerator orientation ----
    #   By default the higher-mean donor is placed on the numerator so the ratio
    #   reads >= 1 ("preference"). When auto_orient is False the caller has fixed
    #   the orientation explicitly (donor1 = numerator, donor2 = denominator) --
    #   e.g. a `donor_ratios` entry from the YAML -- so we leave it untouched.
    if auto_orient:
        mean1 = np.nanmean(arr1) if np.isfinite(arr1).any() else 0.0
        mean2 = np.nanmean(arr2) if np.isfinite(arr2).any() else 0.0
        if mean2 > mean1:
            arr1, arr2 = arr2, arr1
            donor1, donor2 = donor2, donor1

    # ---- 2. Data-driven denominator threshold ----
    #
    #   Instead of  arr2 != 0.0  (lets near-zero values through),
    #   compute the min_denom_quantile-th quantile of *positive* denominator
    #   values.  Any step where arr2 is below that floor is masked to NaN.
    #   This suppresses spikes caused by transient near-zero activity in arr2.
    #
    pos_mask = arr2 > 0.0
    if pos_mask.any():
        min_denom = float(np.quantile(arr2[pos_mask], min_denom_quantile))
        # Clamp to a hard floor so a very tight distribution cannot set it to ~0
        min_denom = max(min_denom, np.nanmean(arr2[pos_mask]) * 1e-3)
    else:
        min_denom = np.inf   # nothing is valid; will hit the early-exit below

    with np.errstate(divide="ignore", invalid="ignore"):
        arr = np.where(arr2 >= min_denom, arr1 / arr2, np.nan)

    if not np.isfinite(arr).any():
        return

    # ---- 3. Rolling-median smoothing on the ratio ----
    #
    #   Applied *after* masking so isolated NaN islands do not contaminate
    #   neighbors.  A median is used instead of a mean because it is
    #   insensitive to the rare remaining outliers at the mask boundary.
    #
    arr = smooth(arr, each_side, np.nanmedian)

    # ---- 4. X axis ----
    x = dump_hours(n_dumps, n_hours)
    arr, x = arr[x >= start_at], x[x >= start_at]
    if not np.isfinite(arr).any():
        return

    # ---- 5. Y limits ----
    finite_vals = arr[np.isfinite(arr)]
    y_min  = float(np.min(finite_vals))
    y_max  = float(np.max(finite_vals))
    y_range  = max(y_max - y_min, 1e-6)
    y_margin = y_range * 0.02
    y_lim_lo = max(0.0, y_min - y_margin)
    y_lim_hi = y_max + y_margin

    # ---- 6. Plot ----
    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
    ax.plot(x, arr, color="purple", linewidth=2.0)

    smooth_label = f"rolling median (±{each_side * dump_every:g} s)" if each_side else "raw"
    title = (
        f"{filament_name} {agg_type} preference between donors {donor1} and {donor2}\n"
        f"Normalized over {n_cells} cells  —  {smooth_label}"
    )
    ax.set_title(title, fontsize=22, pad=20)
    time_axis(ax, n_hours, size=22, start=start_at)
    ax.set_ylabel(
        f"Ratio of {agg_type} (donor {donor1} / donor {donor2})",
        fontsize=20, labelpad=25,
    )

    # ---- 7. Hybrid Y scale: linear [0–50] then log above ----
    LINEAR_THRESH = 50
    ax.set_yscale("symlog", linthresh=LINEAR_THRESH, linscale=1.0, base=10)
    ax.set_ylim(y_lim_lo, y_lim_hi)

    linear_ticks = list(range(0, LINEAR_THRESH + 1, 10))

    log_ticks = []
    first_decade_exp = math.ceil(math.log10(LINEAR_THRESH + 1))
    exp = first_decade_exp
    while True:
        base_val = 10 ** exp
        candidates = [base_val, base_val * 2, base_val * 5]
        added_any = False
        for v in candidates:
            if v > y_lim_hi:
                break
            log_ticks.append(v)
            added_any = True
        if not added_any:
            break
        exp += 1

    all_y_ticks = [t for t in linear_ticks + log_ticks
                   if y_lim_lo <= t <= y_lim_hi]

    ax.yaxis.set_major_locator(mticker.FixedLocator(all_y_ticks))
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"{int(v):,}".replace(",", " "))
    )
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.tick_params(axis="y", labelsize=22)

    # ---- 8. Style & save ----
    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")
    ax.grid(True, color="lightgray", which="major")

    filename = (
        f"{filament_name}_inter_donors_preference_"
        f"{agg_type}_{donor1}_vs_{donor2}.{plot_format}"
    )
    plt.tight_layout()
    plt.savefig(join(outdir, filename), format=plot_format, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
