from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

try:  # borrow the Carlito font stack; degrade gracefully if sherpa is not importable
    from sherpa.utils import MPL_CARLITO_FONT
except Exception:  # pragma: no cover - fallback for a truly bare run
    MPL_CARLITO_FONT = {"font.family": "sans-serif", "font.sans-serif": ["Carlito"]}


# --- filament identity -----------------------------------------------------------------
# (short label, candidate folder names, colour). Order = longest -> shortest homology, so
# the legend reads LY, L, L500 top to bottom and the green LY curve is drawn last (on top).
FILAMENTS = [
    ("LY",   ("Lys2-LY", "Lys2_LY"),            "#1a7d3f"),  # full homology  - green
    ("L",    ("Lys2_L", "Lys2-L"),              "#d81e5b"),  # crimson
    ("L500", ("Lys2_L500", "Lys2-L500"),        "#f28e1c"),  # orange
]

GRID = "#cfcfcf"
INK = "#222222"

RC = {
    **MPL_CARLITO_FONT,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


# --- data loading ----------------------------------------------------------------------
def _find_dataset_dir(batch: Path, candidates: tuple[str, ...]) -> Path | None:
    for name in candidates:
        p = batch / name
        if p.is_dir():
            return p
    return None


def _find_aggregated_dir(dataset_dir: Path) -> Path:
    hits = sorted(dataset_dir.glob("*/records/aggregated"))
    if not hits:
        raise FileNotFoundError(f"no records/aggregated under {dataset_dir}")
    return hits[0]


def _glob_one(agg: Path, pattern: str) -> Path:
    hits = sorted(agg.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"no file matching {pattern!r} in {agg}")
    return hits[0]


def load_filament(batch: Path, candidates: tuple[str, ...], *, donor: str,
                  crosslinker: int, n_hours: float) -> dict | None:
    """Load the five readouts for one filament length, or None if the folder is absent."""
    dataset_dir = _find_dataset_dir(batch, candidates)
    if dataset_dir is None:
        return None
    agg = _find_aggregated_dir(dataset_dir)

    # ---- DLC time course (crosslinked proportion of D-loops on the donor) ----
    dlc_npz = np.load(_glob_one(agg, "*_dlc_crosslinked_aggr.npz"))
    key = f"arr{crosslinker}"
    if key not in dlc_npz.files:  # fall back to any key carrying the crosslinker id
        key = next((k for k in dlc_npz.files if str(crosslinker) in k), dlc_npz.files[-1])
    dlc = np.asarray(dlc_npz[key], dtype=float).ravel()
    n_tp = dlc.size
    min_per_tp = (n_hours * 60.0) / n_tp  # timepoint -> minutes

    # ---- per-D-loop table (size, persistence) on the donor ----
    # "*.tsv*" matches both the current gzipped output and pre-gzip legacy
    # batches; pd.read_csv infers gzip from the ".gz" suffix automatically.
    dloops = pd.read_csv(_glob_one(agg, "*_dloops.tsv*"), sep="\t")
    donor_dl = dloops[dloops["donor"] == donor]

    # ---- per-cell summary (D-loop load, recombination) ----
    summ = pd.read_csv(_glob_one(agg, "*_summary_stats.tsv*"), sep="\t", index_col=0)
    n_cells = summ.shape[1]

    def _row(name: str) -> pd.Series:
        return pd.to_numeric(summ.loc[name], errors="coerce")

    n_per_cell = _row(f"{donor}_n_dloops").mean()
    # recombination efficiency = fraction of cells that reached recombination
    recomb_pct = 100.0 * _row("t_recombination").notna().mean()
    persistence_min = float(donor_dl["period"].mean()) * min_per_tp
    size_bp = float(donor_dl["size"].mean())

    # ---- median time to first D-loop = where the ECDF crosses 0.5 ----
    # LYS2_t_1st_dloop is the cumulative fraction of cells that have formed a first
    # D-loop by time t (plateau < 1: some cells never do). The median over all cells is
    # the crossing of 0.5; if the curve never reaches 0.5 the median is right-censored.
    ecdf = np.load(_glob_one(agg, "*_ecdf_aggr.npz"))
    curve = np.asarray(ecdf[f"{donor}_t_1st_dloop"], dtype=float).ravel()
    t_axis = np.arange(curve.size) * (n_hours / curve.size)
    reached_half = curve[-1] >= 0.5
    median_first_h = float(t_axis[np.searchsorted(curve, 0.5)]) if reached_half else n_hours

    return {
        "dlc": dlc,
        "n_tp": n_tp,
        "n_cells": n_cells,
        "n_per_cell": float(n_per_cell),
        "recomb_pct": float(recomb_pct),
        "persistence_min": persistence_min,
        "size_bp": size_bp,
        "median_first_h": median_first_h,
        "median_censored": not reached_half,
        "dloop_ever_frac": float(curve[-1]),
    }


# --- figure ----------------------------------------------------------------------------
def _style_bar_axis(ax) -> None:
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle=(0, (4, 3)), color=GRID, linewidth=0.7)
    ax.tick_params(axis="x", length=0)
    ax.margins(x=0.18)


def build_figure(data: list[dict], labels: list[str], colours: list[str], *,
                 donor: str, n_hours: float) -> plt.Figure:
    x = np.arange(len(data))

    fig = plt.figure(figsize=(14.0, 7.2))
    gs = GridSpec(2, 5, figure=fig, height_ratios=[1.5, 1.0],
                  hspace=0.62, wspace=0.46, left=0.055, right=0.985, top=0.86, bottom=0.09)

    # ================= top: overlaid DLC time courses =================
    ax = fig.add_subplot(gs[0, :])
    for s in ("top", "right"):      # the reference top panel is a full box
        ax.spines[s].set_visible(True)

    handles = []
    for d, lab, col in zip(reversed(data), reversed(labels), reversed(colours)):
        t = np.linspace(0.0, n_hours, d["n_tp"])
        (line,) = ax.plot(t, d["dlc"], color=col, linewidth=1.2, label=lab)
        handles.append((lab, line))
    # legend back in LY, L, L500 order
    order = {lab: h for lab, h in handles}
    ax.legend([order[l] for l in labels], labels, frameon=False, fontsize=10,
              loc="upper right", handlelength=1.3, borderaxespad=0.4, labelspacing=0.3)

    ax.set_axisbelow(True)
    ax.grid(True, color="#e8e8e8", linewidth=0.7)
    ax.set_xlim(0.0, n_hours)
    ax.set_ylim(0.0, max(np.nanmax(d["dlc"]) for d in data) * 1.08)
    ax.set_xticks(np.arange(0, int(n_hours) + 1))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.set_xlabel("Time (hours)", labelpad=6)
    ax.set_ylabel("Proportion of D-loops", labelpad=6)
    # title reproduced verbatim from the reference (the "(%)" label with a proportion axis)
    ax.set_title(f"Proportion of D-loops on {donor.title()} (%)", fontsize=12.5, pad=6)
    ax.text(0.5, 1.14, "DLC", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=15, fontweight="bold", color=INK)

    # ================= bottom: five summary bar charts =================
    # Ordered as three groups: yield, then timing, then geometry.
    d_ttl = donor.title()
    ceiling = n_hours  # censored median bars are drawn up to the experiment horizon
    panels = [
        {"title": f"Average number of\nD-loop on {d_ttl} per cell",
         "vals": [d["n_per_cell"] for d in data]},
        {"title": "Recombination\nefficiency (%)",
         "vals": [d["recomb_pct"] for d in data]},
        {"title": f"Median time to first\nD-loop on {d_ttl} (h)",
         "vals": [(ceiling if d["median_censored"] else d["median_first_h"]) for d in data],
         "censored": [d["median_censored"] for d in data], "ymax": ceiling * 1.16},
        {"title": f"D-loop persistence\non {d_ttl} (min)",
         "vals": [d["persistence_min"] for d in data]},
        {"title": f"Average D-loop\nsize on {d_ttl} (bp)",
         "vals": [d["size_bp"] for d in data]},
    ]

    for col, panel in enumerate(panels):
        vals = panel["vals"]
        censored = panel.get("censored", [False] * len(vals))
        axb = fig.add_subplot(gs[1, col])
        _style_bar_axis(axb)
        bars = axb.bar(x, vals, width=0.62, color=colours, zorder=3)
        # right-censored bars (event never reached 50% of cells): open, hatched, ">Nh"
        for bar, cens, col_c, val in zip(bars, censored, colours, vals):
            if not cens:
                continue
            bar.set_facecolor("white")
            bar.set_edgecolor(col_c)
            bar.set_linewidth(1.2)
            bar.set_hatch("////")
            axb.text(bar.get_x() + bar.get_width() / 2, val, f">{int(n_hours)} h",
                     ha="center", va="bottom", fontsize=8.5, color=col_c)
        axb.set_xticks(x)
        axb.set_xticklabels(labels)
        axb.set_ylim(0.0, panel.get("ymax", max(vals) * 1.16))
        axb.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axb.set_title(panel["title"], fontsize=11.5, pad=8, linespacing=1.15)

    return fig


# --- entry point -----------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-b", "--batch", required=True, type=Path,
                    help="batch folder holding Lys2-LY / Lys2_L / Lys2_L500")
    ap.add_argument("-o", "--outdir", type=Path, default=None,
                    help="output folder (default: <batch>/comparison_figures)")
    ap.add_argument("--donor", default="LYS2", help="donor locus (default: LYS2)")
    ap.add_argument("--crosslinker", type=int, default=500,
                    help="crosslink density for the DLC curve (default: 500)")
    ap.add_argument("--n-hours", type=float, default=8.0,
                    help="simulated duration in hours (default: 8)")
    ap.add_argument("--format", default="pdf", choices=["pdf", "png", "svg"],
                    help="output format (default: pdf)")
    args = ap.parse_args()

    batch = args.batch.expanduser().resolve()
    outdir = (args.outdir or batch / "comparison_figures").expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    data, labels, colours = [], [], []
    for label, candidates, colour in FILAMENTS:
        d = load_filament(batch, candidates, donor=args.donor,
                          crosslinker=args.crosslinker, n_hours=args.n_hours)
        if d is None:
            print(f"[WARN] filament {label}: no dataset folder found under {batch}, skipping")
            continue
        data.append(d)
        labels.append(label)
        colours.append(colour)
        median = (f">{args.n_hours:.0f}h (n.r.)" if d["median_censored"]
                  else f"{d['median_first_h']:.2f} h")
        print(f"[OK ] {label:>4}: n_cells={d['n_cells']}  "
              f"n/cell={d['n_per_cell']:.2f}  recomb={d['recomb_pct']:.1f}%  "
              f"median_1st_dloop={median} (ever={d['dloop_ever_frac']:.2f})  "
              f"persistence={d['persistence_min']:.1f} min  size={d['size_bp']:.0f} bp")

    if not data:
        raise SystemExit(f"no filament datasets found under {batch}")

    with mpl.rc_context(RC):
        fig = build_figure(data, labels, colours, donor=args.donor, n_hours=args.n_hours)
        out = outdir / f"filament_length_comparison.{args.format}"
        fig.savefig(out)
        plt.close(fig)
    print(f"[SAVE] {out}")


if __name__ == "__main__":
    main()