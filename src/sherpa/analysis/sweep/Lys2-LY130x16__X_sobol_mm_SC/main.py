#!/usr/bin/env python
"""Standalone sweep analysis for batch `Lys2-LY130x16__X_sobol_mm_SC` (split-heterology
discrimination).

Filament LY130x16 = LY broken by 16 heterologous inserts; Lys2 donor; a 4-parameter scrambled
Sobol design over the knobs that reject a bad synaptic complex BEFORE the D-loop forms:
koff1_adj, koff1_clip_nt, mm_gap_rad51, dloop_min_size. The "bad interaction" readout is the
HETEROLOGOUS D-loop rate (het leakage). One figure kept: the pairwise map -- mean het leakage
over every parameter pair. het is bimodal (0 or ~1), so we aggregate with the MEAN (a median
flattens to 0 and hides partial leakage). Panels touching dloop_min_size show a strong gradient
(it dominates rejection); the koff1 pair is near-flat; dloop_min_size x mm_gap is the one real
interaction.

Run standalone (sherpa must be importable, e.g. the sherpa_env conda env):

    python src/sherpa/analysis/sweep/Lys2-LY130x16__X_sobol_mm_SC/main.py \
        -b /path/to/HPC/Lys2-LY130x16__X_sobol_mm_SC [-o OUTDIR]

Self-contained on purpose (loader + drawer copied); a proper unified refactor comes later.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import PercentFormatter

import sherpa.analysis.io.batch as io_batch
from sherpa.analysis.io.mapreduce import stream_map_reduce
from sherpa.analysis.pipeline import metrics as M
from sherpa.analysis.pipeline import figures as F

# the four synaptic-rejection knobs of this batch + the two responses
REJECT_PARAMS = ("koff1_adj", "koff1_clip_nt", "mm_gap_rad51", "dloop_min_size")
HET_METRIC = "het__dloop__cellpos_rate__raw__rate"                 # bad interaction, minimise
RECOMB_LYS2_METRIC = "donor__LYS2__recomb__cellpos_rate__raw__rate"  # good outcome, on the true donor
LABELS = {
    "koff1_adj": "koff1_adj  (length-stabilisation; 1 = off)",
    "koff1_clip_nt": "koff1_clip_nt  (matched nt to the koff1 floor)",
    "mm_gap_rad51": "mm_gap_rad51  (min. nt between tolerated mismatches)",
    "dloop_min_size": "dloop_min_size  (min. matched nt to nucleate a D-loop)",
    HET_METRIC: "heterologous D-loop rate (fraction of cells)",
    RECOMB_LYS2_METRIC: "recombination on Lys2 donor (fraction of cells)",
}


# ---------------------------------------------------------------------------------------
# batch -> tidy table (reuses the calibration reducer so the numbers match a calibration run)
# ---------------------------------------------------------------------------------------
def load_table(batch_dir, n_threads: int = 8, recompute: bool = False):
    """One tidy row per sim (varying params + ~130 metrics). Reads the behaviour stage's
    cached metrics_table.tsv if present, else streams it fresh via M.reduce_metrics."""
    sim_dirs, dfp, fil, donors, n_cells, _ntp = io_batch.resolve_sim_dirs(batch_dir)
    changing = io_batch.changing_params(dfp)
    cache = Path(batch_dir) / "analysis" / "behaviour" / "metrics_table.tsv"
    if cache.is_file() and not recompute:
        df = pd.read_csv(cache, sep="\t", dtype={"uid": str})
    else:
        uids = sorted(set(dfp["uid"]) & set(sim_dirs))
        dfp_i = dfp.set_index("uid", drop=False)
        df = stream_map_reduce(
            sim_dirs={u: sim_dirs[u] for u in uids}, filament=fil, donors=list(donors),
            what=["stats", "dloops"], reduce_fn=M.reduce_metrics,
            items={u: dfp_i.loc[u].to_dict() for u in uids},
            ctx={"changing": changing, "donors": list(donors), "n_cells": n_cells},
            n_threads=n_threads, desc="[sweep]")
    if not all(p in df.columns for p in changing):
        df = df.merge(dfp[["uid"] + changing], on="uid", how="left")
    return df, changing, list(donors), int(n_cells)


# ---------------------------------------------------------------------------------------
# drawer (copied from the old sweep.plots; only pairwise_grid is needed here)
# ---------------------------------------------------------------------------------------
def _lab(name):
    return LABELS.get(name, name)


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def pairwise_grid(df, params, metric, path, *, agg="mean", percent=True, cmap="magma_r",
                  title=None):
    """Lower-triangle montage of the 2-D binned `metric` over every pair of `params`. An axis
    the metric ignores shows as flat stripes; a controlling axis shows a gradient. All panels
    SHARE one colour scale (from the metric's global range) so they are directly comparable."""
    F.apply_style()
    n = len(params)
    v = df[metric].to_numpy(float)
    v = v[np.isfinite(v)]
    norm = Normalize(float(v.min()) if v.size else 0.0, float(v.max()) if v.size else 1.0)
    fig, axes = plt.subplots(n - 1, n - 1, figsize=(2.5 * (n - 1), 2.5 * (n - 1)), squeeze=False)
    pc = None
    for r in range(n - 1):
        for c in range(n - 1):
            ax = axes[r][c]
            if c > r:                                # upper triangle: blank
                ax.axis("off")
                continue
            yp, xp = params[r + 1], params[c]        # row param on y, col param on x
            piv = (df[[xp, yp, metric]].dropna()
                   .pivot_table(index=yp, columns=xp, values=metric, aggfunc=agg)
                   .sort_index().sort_index(axis=1))
            pc = ax.imshow(piv.values, origin="lower", aspect="auto", cmap=cmap, norm=norm)
            ax.set_xticks(range(len(piv.columns)))
            ax.set_yticks(range(len(piv.index)))
            ax.set_xticklabels([f"{x:g}" for x in piv.columns], fontsize=5, rotation=90)
            ax.set_yticklabels([f"{y:g}" for y in piv.index], fontsize=5)
            if r == n - 2:
                ax.set_xlabel(_lab(xp), fontsize=7)
            if c == 0:
                ax.set_ylabel(_lab(yp), fontsize=7)
    if pc is not None:
        cb = fig.colorbar(pc, ax=axes, fraction=0.03, pad=0.02)
        if percent:
            cb.ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        cb.set_label(_lab(metric), fontsize=8)
    if title:
        fig.suptitle(title, fontsize=11)
    return _save(fig, path)


# ---------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------
def make_figures(df, outdir, *, fmt="png"):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    params = [p for p in REJECT_PARAMS if p in df.columns]
    out = {}

    # bad interactions: heterologous D-loop leakage (magma_r -> high leakage reads dark)
    if HET_METRIC in df.columns:
        out["het_leakage"] = pairwise_grid(
            df, params, HET_METRIC, outdir / f"pairwise_het_leakage.{fmt}", cmap="magma_r",
            title="Pairwise: heterologous D-loop leakage (bad interactions)")
    else:
        print(f"[sweep] no {HET_METRIC} — skipping het-leakage map")

    # good outcome: recombination success ON the true Lys2 donor (NOT overall recomb, which
    # also counts heterologous events). viridis -> high success reads bright.
    if RECOMB_LYS2_METRIC in df.columns:
        out["recomb_lys2"] = pairwise_grid(
            df, params, RECOMB_LYS2_METRIC, outdir / f"pairwise_recomb_lys2.{fmt}", cmap="viridis",
            title="Pairwise: recombination success on the Lys2 donor")
    else:
        print(f"[sweep] no {RECOMB_LYS2_METRIC} — skipping recomb-on-Lys2 map")

    print(f"[sweep] wrote {len(out)} figures -> {outdir}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Discrimination pairwise figure for "
                                             "Lys2-LY130x16__X_sobol_mm_SC.")
    ap.add_argument("-b", "--batch", required=True, help="batch dir")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: <batch>/analysis/sweep)")
    ap.add_argument("-t", "--threads", type=int, default=8, help="worker processes if the table is built")
    ap.add_argument("--recompute", action="store_true", help="rebuild the metric table, ignore cache")
    ap.add_argument("--fmt", default="png", help="figure format (png for slides, pdf for print)")
    args = ap.parse_args(argv)

    df, changing, donors, n_cells = load_table(args.batch, args.threads, args.recompute)
    print(f"[sweep] {len(df)} sims · varying {changing} · donors={donors} · n_cells={n_cells}")
    out = Path(args.out) if args.out else Path(args.batch) / "analysis" / "sweep"
    make_figures(df, out, fmt=args.fmt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
