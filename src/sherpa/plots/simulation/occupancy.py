"""What the filament holds over time, averaged over the cells: the DLC on a donor, and the fraction of the
filament that is paired."""

from os.path import join

import matplotlib.pyplot as plt
import numpy as np

from sherpa.plots.style import dump_hours, time_axis


def plot_dlc(
    curve           : np.ndarray,
    donor           : str,
    crosslinker     : int,
    filament_name   : str,
    n_cells         : int,
    outdir          : str,
    n_hours         : float,
    plot_format     : str,
) -> None:
    fig, ax = plt.subplots(figsize=(16, 12), dpi=96)
    ax.plot(dump_hours(curve.size, n_hours), curve, color="darkgreen", linewidth=2.0)
    ax.set_title(f"Aggregated D-loop capture (crosslink density: {crosslinker})\n{filament_name} on {donor}\n"
                 f"Normalized over {n_cells} cells", fontsize=22, pad=20)
    time_axis(ax, n_hours, size=22)
    ax.set_ylabel("Proportion of D-loop", fontsize=20, labelpad=25)
    margin = 0.02 * max(curve.max(), 1e-6)
    ax.set_ylim(-margin, curve.max() + margin)
    ax.tick_params(axis="y", labelsize=22)
    ax.grid(True, color="lightgray")
    fig.tight_layout()
    fig.savefig(join(outdir, f"{filament_name}_on_{donor}_dlc_aggregated_x_{crosslinker}.{plot_format}"),
                bbox_inches="tight")
    plt.close(fig)


def _paired_fraction(curves: list[tuple[np.ndarray, str, str]], title: str, ylabel: str, path: str, *, n_hours: float,
                     filament_size: int, ylim: tuple[float, float], digits: int) -> None:
    """curves: [(values, name, colour)]."""
    fig, ax = plt.subplots(figsize=(14, 12), dpi=96)
    for values, name, colour in curves:
        ax.plot(dump_hours(values.size, n_hours), values, color=colour, linewidth=2.0, label=name)
    ax.set_title(f"{title}\n(filament length: {filament_size} nt)", fontsize=22, pad=20)
    time_axis(ax, n_hours)
    ax.set_ylabel(ylabel, fontsize=20, labelpad=20)
    ax.set_ylim(*ylim)
    ticks = np.linspace(*ylim, 11)
    ax.set_yticks(ticks, [f"{t:.{digits}f}" for t in ticks], fontsize=18)
    ax.grid(True, color="lightgray", alpha=0.5)
    ax.legend(fontsize=18, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_paired_fraction(
    fraction        : np.ndarray,
    attr            : str,
    filament_name   : str,
    filament_size   : int,
    outdir          : str,
    n_hours         : float,
    plot_format     : str,
) -> None:
    """The part of the filament paired with a donor, off the donors, or in all: `attr` says which."""
    if fraction.max() > 0:
        what = attr.removeprefix("frac_bp_").replace("_", " ")
        _paired_fraction([(fraction, attr, "blue")], f"{filament_name} – fraction of bp {what}",
                         "Fraction of filament occupied (%)", join(outdir, f"{filament_name}_{attr}.{plot_format}"),
                         n_hours=n_hours, filament_size=filament_size, ylim=(0.0, 1.1 * fraction.max()), digits=4)


def plot_log10_paired_fractions(
    on_donor        : np.ndarray,
    off_target      : np.ndarray,
    donor           : str,
    filament_name   : str,
    filament_size   : int,
    outdir          : str,
    n_hours         : float,
    plot_format     : str,
) -> None:
    """The filament paired with a donor and off the donors, in log10. A point without any pairing is put a
    thousand times below the lowest one."""
    both = np.stack([on_donor, off_target])
    if not (both > 0).any():
        return
    both = np.log10(np.where(both > 0, both, max(both[both > 0].min() * 1e-3, 1e-12)))
    margin = 0.05 * np.ptp(both) or 0.5
    _paired_fraction([(both[0], f"On-target ({donor})", "blue"), (both[1], "Off-target", "red")],
                     f"{filament_name} – log10 fraction of filament occupancy", "log10(fraction of filament occupied)",
                     join(outdir, f"{filament_name}_log10_{donor}_vs_offtarget_frac_bp.{plot_format}"),
                     n_hours=n_hours, filament_size=filament_size, ylim=(both.min() - margin, both.max() + margin),
                     digits=3)
