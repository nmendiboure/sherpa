"""One donor against another over time: the ratio of their DLC or of their DLE."""

from os.path import join

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from sherpa.plots.style import dump_hours, time_axis
from sherpa.smoothing import smooth

START = 1.0             # h: before, there are too few D-loops
LINEAR_UP_TO = 50       # the axis is logarithmic above


def plot_inter_donors_ratio(
    curve1          : np.ndarray,
    curve2          : np.ndarray,
    donor1          : str,
    donor2          : str,
    kind            : str,
    filament_name   : str,
    n_cells         : int,
    outdir          : str,
    n_hours         : float,
    dump_every      : float,
    each_side       : int,
    largest_on_top  : bool,
    plot_format     : str,
) -> None:
    """donor1 over donor2; with largest_on_top, the higher curve over the other. kind: DLC or DLE.
    each_side: smoothing (rolling median), in points."""
    if largest_on_top and curve2.mean() > curve1.mean():
        curve1, curve2, donor1, donor2 = curve2, curve1, donor2, donor1
    if not (curve2 > 0).any():
        return
    # Without the points where the denominator is almost 0: the ratio jumps there
    seen = curve2[curve2 > 0]
    enough = curve2 >= max(np.quantile(seen, 0.02), 1e-3 * seen.mean())
    ratio = np.divide(curve1, curve2, out=np.full(curve1.shape, np.nan), where=enough)
    ratio = smooth(ratio, each_side, np.nanmedian)
    hours = dump_hours(ratio.size, n_hours)
    ratio, hours = ratio[hours >= START], hours[hours >= START]
    if not np.isfinite(ratio).any():
        return

    fig, ax = plt.subplots(figsize=(14, 12), dpi=96)
    ax.plot(hours, ratio, color="purple", linewidth=2.0)
    smoothing = f"rolling median (±{each_side * dump_every:g} s)" if each_side else "raw"
    ax.set_title(f"{filament_name} {kind} preference between donors {donor1} and {donor2}\n"
                 f"Normalized over {n_cells} cells  —  {smoothing}", fontsize=22, pad=20)
    time_axis(ax, n_hours, size=22, start=START)
    ax.set_ylabel(f"Ratio of {kind} (donor {donor1} / donor {donor2})", fontsize=20, labelpad=25)

    low, high = np.nanmin(ratio), np.nanmax(ratio)
    margin = 0.02 * max(high - low, 1e-6)
    low, highest, high = max(0.0, low - margin), high, high + margin
    if highest > LINEAR_UP_TO:
        decades = [n * 10 ** e for e in range(2, 10) for n in (1, 2, 5)]
        ax.set_yscale("symlog", linthresh=LINEAR_UP_TO)
        ax.set_yticks([t for t in (*range(0, LINEAR_UP_TO + 1, 10), *decades) if low <= t <= high])
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:g}"))
    ax.set_ylim(low, high)
    ax.tick_params(axis="y", labelsize=22)
    ax.grid(True, color="lightgray", which="major")
    fig.tight_layout()
    fig.savefig(join(outdir, f"{filament_name}_inter_donors_preference_{kind}_{donor1}_vs_{donor2}.{plot_format}"),
                bbox_inches="tight")
    plt.close(fig)
