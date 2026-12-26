"""When things first happen in a cell: the fraction of the cells that have had a pairing, a D-loop, an
extension, anywhere or on one donor."""

from os.path import join

import matplotlib.pyplot as plt

from sherpa.plots.style import dump_hours, time_axis

EVENTS = {"t_1st_association": ("First association", "blue"),
          "t_1st_dloop": ("First D-loop", "red"),
          "t_1st_dext": ("D-loop extension", "green")}


def plot_ecdf_events(
    ecdf            : dict,
    donor           : str | None,
    filament_name   : str,
    outdir          : str,
    n_hours         : float,
    plot_format     : str,
) -> None:
    """donor: None for the whole genome."""
    fig, ax = plt.subplots(figsize=(14, 12), dpi=96)
    for event, (label, colour) in EVENTS.items():
        curve = ecdf[f"{donor}_{event}" if donor else event]
        ax.plot(dump_hours(curve.size, n_hours), curve, linewidth=2.0, color=colour, label=label)
    ax.set_title(f"{filament_name} – ECDF of " + (f"events for donor {donor}" if donor else "global events"),
                 fontsize=22, pad=20)
    time_axis(ax, n_hours)
    ax.set_ylabel("Fraction of cells", fontsize=20, labelpad=20)
    ax.set_ylim(0.0, 1.05)
    ax.tick_params(axis="y", labelsize=18)
    ax.grid(True, color="lightgray", alpha=0.5)
    ax.legend(fontsize=18, loc="lower right")
    fig.tight_layout()
    suffix = f"donor_{donor}" if donor else "global"
    fig.savefig(join(outdir, f"{filament_name}_ecdf_events_{suffix}.{plot_format}"), bbox_inches="tight")
    plt.close(fig)
