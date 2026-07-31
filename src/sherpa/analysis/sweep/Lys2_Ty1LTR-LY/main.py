#!/usr/bin/env python
"""Paper-ready D-loop summary for a SINGLE simulation batch (`Lys2_Ty1LTR-LY`).

A 2 kb LY homology block (broken LYS2 carrying a Ty1LTR insertion) searches the
genome for its true ectopic donor LYS2 (chr2). Every strand-invasion attempt that
matures into a D-loop is logged in `records/aggregated/*_dloops.tsv`, one row per
D-loop, tagged by donor: "H" = heterologous (any off-target genome-wide landing),
a named donor ("LYS2") = homologous (the correct ectopic donor).

Two things to keep straight about the model:
  * A nascent D-loop has a binary fate. It is either cleared by the flat koff2
    reversal (`t_disruption` set) OR it passes the extension gate and COMMITS.
  * In SHERPA's fused submodel, extension = commitment = recombination: the first
    productive extension IS the terminal event (<= 1 per cell, `t_recombination`
    set). There is no persistent "extended-but-not-recombined" state. So
    "how many D-loops reach extension" and "how many recombine" are the SAME count,
    shown here two ways that are genuinely different and non-redundant:
      conversion   = P(recomb | D-loop) = n_recomb / n_dloops   (per D-loop; fidelity)
      cell outcome = P(recomb) per cell = n_recomb / n_cells    (per cell; yield share)

Heterologous D-loops land overwhelmingly in repeated (Ty/LTR) regions, so they are
labelled "Repeated" on the figure; the named donor is "LYS2".

Two panels, colour-coded (blue = LYS2, orange = Repeated):
  A  D-loop size spectrum  -> mean size LYS2 vs repeated (+ counts in legend)
  B  D-loop to recombination  -> per-D-loop conversion and per-cell outcome, both classes

Self-contained (numpy + matplotlib + stdlib only, NO sherpa import); reads the
batch's `*/records/aggregated/*_dloops.tsv` directly.

    python src/sherpa/analysis/sweep/Lys2_Ty1LTR-LY/main.py \
        -b /path/to/outputs/Lys2_Ty1LTR-LY [-o OUTDIR] [--fmt pdf]
"""
from __future__ import annotations

import argparse
import csv
import glob
import gzip
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# on-target LYS2 (homologous) vs off-target genome-wide (heterologous)
HOM = "#1f77b4"   # blue
HET = "#e6842a"   # orange
SIZE_XMAX = 500   # bp; homologous tail beyond (~1 %) is off-panel, kept clean


def load_dloops(batch_dir):
    """Return per-D-loop arrays (size, is_homologous, recombined) + n_cells.

    Heterologous == donor "H"; homologous == any named donor (here only LYS2).
    `recombined` == the D-loop carries a t_recombination time (it passed the
    extension gate and committed)."""
    batch = Path(batch_dir)
    # "*.tsv*" matches both the current gzipped output and pre-gzip legacy batches.
    tsvs = sorted(glob.glob(str(batch / "*" / "records" / "aggregated" / "*_dloops.tsv*")))
    if not tsvs:
        raise FileNotFoundError(f"no */records/aggregated/*_dloops.tsv[.gz] under {batch}")
    if len(tsvs) > 1:
        print(f"[dloop] {len(tsvs)} datasets found; using {tsvs[0]}")
    tsv = Path(tsvs[0])
    uid = tsv.parents[2].name

    sizes, is_hom, recomb = [], [], []
    _open = gzip.open if tsv.suffix == ".gz" else open
    with _open(tsv, mode="rt", newline="") as fh:
        r = csv.DictReader(fh, delimiter="\t")
        for row in r:
            sizes.append(int(row["size"]))
            is_hom.append(row["donor"] != "H")
            recomb.append(row["t_recombination"] not in ("", None))
    sizes = np.asarray(sizes, dtype=float)
    is_hom = np.asarray(is_hom, dtype=bool)
    recomb = np.asarray(recomb, dtype=bool)

    # n_cells: prefer the param space (independent of D-loop presence), else fall
    # back to the number of stats records, else unique cells in the table.
    n_cells = None
    ps = batch / "parameters_space.tsv"
    if ps.exists():
        for row in csv.DictReader(open(ps), delimiter="\t"):
            if row.get("uid") == uid and row.get("n_cells"):
                n_cells = int(row["n_cells"])
                break
    if n_cells is None:
        n_cells = len(glob.glob(str(tsv.parents[1] / "statistics" / "*.json"))) or None
    return sizes, is_hom, recomb, uid, n_cells


def summarize(sizes, is_hom, recomb, n_cells):
    het = ~is_hom
    n_hom, n_het = int(is_hom.sum()), int(het.sum())
    rec_hom = int((is_hom & recomb).sum())
    rec_het = int((het & recomb).sum())
    return {
        "n_cells": n_cells,
        "n_hom": n_hom, "n_het": n_het,
        "mean_hom": float(sizes[is_hom].mean()) if n_hom else 0.0,
        "mean_het": float(sizes[het].mean()) if n_het else 0.0,
        "rec_hom": rec_hom, "rec_het": rec_het,
        "conv_hom": rec_hom / n_hom if n_hom else 0.0,   # P(recomb | D-loop)
        "conv_het": rec_het / n_het if n_het else 0.0,
        "cell_hom": rec_hom / n_cells if n_cells else 0.0,  # P(recomb) per cell
        "cell_het": rec_het / n_cells if n_cells else 0.0,
    }


def _panel_sizes(ax, sizes, is_hom, S):
    """A: normalised size histograms, LYS2 vs repeated-region, with mean lines."""
    bins = np.arange(0, SIZE_XMAX + 1, 10)
    # per-series label height so the two μ labels sit on their own distribution
    for mask, col, lab, mean, n, yfrac in (
        (is_hom, HOM, "LYS2", S["mean_hom"], S["n_hom"], 0.20),
        (~is_hom, HET, "Repeated", S["mean_het"], S["n_het"], 0.90),
    ):
        ax.hist(sizes[mask], bins=bins, range=(0, SIZE_XMAX), density=True,
                histtype="stepfilled", color=col, alpha=0.45, linewidth=0)
        ax.hist(sizes[mask], bins=bins, range=(0, SIZE_XMAX), density=True,
                histtype="step", color=col, linewidth=1.6,
                label=f"{lab} (n = {n:,})")
        ax.axvline(mean, color=col, ls="--", lw=1.3)
        ax.text(mean + 6, ax.get_ylim()[1] * yfrac, f"μ = {mean:.0f} bp",
                color=col, fontsize=9, fontweight="bold", va="center")
    ax.set_xlim(0, SIZE_XMAX)
    ax.set_xlabel("D-loop size (bp)")
    ax.set_ylabel("density")
    ax.set_title("D-loop size")
    ax.legend(frameon=False, loc="upper right")


def _panel_fate(ax, S):
    """B: per-D-loop conversion and per-cell outcome, LYS2 vs repeated-region."""
    groups = ["P(recomb | D-loop)", "P(recomb) per cell"]
    hom = [S["conv_hom"] * 100, S["cell_hom"] * 100]
    het = [S["conv_het"] * 100, S["cell_het"] * 100]
    x = np.arange(2)
    w = 0.36
    bh = ax.bar(x - w / 2, hom, w, color=HOM, label="LYS2")
    be = ax.bar(x + w / 2, het, w, color=HET, label="Repeated")

    for bars in (bh, be):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0,
                    f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylabel("%")
    ax.set_ylim(0, max(max(hom), max(het)) * 1.28)
    ax.set_title("D-loop to recombination")
    ax.legend(frameon=False, loc="upper right")


def make_figure(sizes, is_hom, recomb, S, outdir, fmt):
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    _panel_sizes(axA, sizes, is_hom, S)
    _panel_fate(axB, S)
    fig.tight_layout()
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"dloops_summary.{fmt}"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description="Paper-ready D-loop summary (single batch).")
    ap.add_argument("-b", "--batch", required=True, help="batch dir (outputs/Lys2_Ty1LTR-LY)")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: <batch>/analysis/sweep)")
    ap.add_argument("--fmt", default="pdf", help="figure format (pdf for print, png for slides)")
    args = ap.parse_args(argv)

    sizes, is_hom, recomb, uid, n_cells = load_dloops(args.batch)
    S = summarize(sizes, is_hom, recomb, n_cells)
    out = Path(args.out) if args.out else Path(args.batch) / "analysis" / "sweep"

    print(f"[dloop] {uid}: {len(sizes):,} D-loops over {n_cells:,} cells")
    print(f"[dloop] size (bp)   homologous  mean {S['mean_hom']:6.1f}   (n = {S['n_hom']:,})")
    print(f"[dloop] size (bp)   heterolog.  mean {S['mean_het']:6.1f}   (n = {S['n_het']:,})")
    print(f"[dloop] D-loops     on LYS2       {S['n_hom']:>8,}")
    print(f"[dloop] D-loops     genome-wide   {S['n_het']:>8,}")
    print(f"[dloop] -> recomb   on LYS2       {S['rec_hom']:>8,}   "
          f"conversion {S['conv_hom']*100:5.1f}%   per-cell {S['cell_hom']*100:5.1f}%")
    print(f"[dloop] -> recomb   genome-wide   {S['rec_het']:>8,}   "
          f"conversion {S['conv_het']*100:5.1f}%   per-cell {S['cell_het']*100:5.1f}%")

    path = make_figure(sizes, is_hom, recomb, S, out, args.fmt)
    print(f"[dloop] wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
