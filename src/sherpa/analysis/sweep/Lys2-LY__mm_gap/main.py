#!/usr/bin/env python
"""Standalone sweep analysis for batch `Lys2-LY__mm_gap` (Rad51 proofreading stringency).

WT LY 2 kb filament + ectopic Lys2 donor; a 1-D scan over `mm_gap_rad51` = the minimum nt
spacing enforced between two tolerated mismatches during Rad51 extension (0 = no proofreading
-> Rad51 extends on anything; >=1 = clustered mismatches abort). Three seminar questions +
a supporting panel:
  1. finding   -- does the cell form a D-loop, and on the HOMOLOGOUS (Lys2) or a HETEROLOGOUS
                  (off-target) partner?  (the promiscuity/fidelity switch)
  2. speed     -- median time to the first microhomology capture and to recombination (minutes)
  3. fidelity  -- what fraction of D-loops land on the true homolog (frac_hom)
  4. load      -- mean D-loops per cell (the over-production of spurious contacts at mm_gap=0)

Run standalone (sherpa must be importable, e.g. the sherpa_env conda env):

    python src/sherpa/analysis/sweep/Lys2-LY__mm_gap/main.py \
        -b /path/to/HPC/Lys2-LY__mm_gap [-o OUTDIR]

Self-contained on purpose (loader + drawer copied); a proper unified refactor comes later.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

import sherpa.analysis.io.batch as io_batch
from sherpa.analysis.io.mapreduce import stream_map_reduce
from sherpa.analysis.pipeline import metrics as M
from sherpa.analysis.pipeline import figures as F

X = "mm_gap_rad51"
LABELS = {"mm_gap_rad51": "mm_gap_rad51  (min. nt between tolerated mismatches)"}
HOM_COLOR = F.PALETTE["accept"]   # homologous / on-target = green
HET_COLOR = F.PALETTE["dle"]      # heterologous / off-target = red


# ---------------------------------------------------------------------------------------
# batch -> tidy table (reuses the calibration reducer so the numbers match a calibration run)
# ---------------------------------------------------------------------------------------
def load_table(batch_dir, n_threads: int = 8, recompute: bool = False):
    """One tidy row per sim (varying params + ~130 metrics). Reads the behaviour stage's
    cached metrics_table.tsv if present, else streams it fresh via M.reduce_metrics."""
    sim_dirs, dfp, fil, donors, n_cells, _ntp = io_batch.resolve_sim_dirs(batch_dir)
    dt_seconds = float(dfp["dt"].iloc[0]) if ("dt" in dfp.columns and len(dfp)) else None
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
    return df, changing, list(donors), int(n_cells), dt_seconds


# ---------------------------------------------------------------------------------------
# drawer (copied from the old sweep.plots; only line_1d is needed here)
# ---------------------------------------------------------------------------------------
def _lab(name):
    return LABELS.get(name, name)


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def line_1d(df, x, series, path, *, log_y=False, percent=False, ymin0=True,
            ylabel=None, title=None, agg="median"):
    """One or more metrics vs a single sweep parameter x (a 1-D scan). Each entry in `series`
    is {col, label, color?}, drawn as a line+markers aggregated per x level. percent=True
    formats the y-axis 0-100 %; log_y for metrics spanning decades; ymin0 pins the floor at 0."""
    F.apply_style()
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    fallback = [F.PALETTE["dlc"], F.PALETTE["dle"], F.PALETTE["good"], F.PALETTE["accept"]]
    for i, s in enumerate(series):
        g = df[[x, s["col"]]].dropna().groupby(x)[s["col"]].agg(agg).sort_index()
        ax.plot(g.index, g.values, "-o", ms=5, lw=1.6,
                color=s.get("color", fallback[i % len(fallback)]), label=s.get("label"))
    if log_y:
        ax.set_yscale("log")
    elif percent:
        ax.set_ylim(0, 1.02)
    elif ymin0:
        ax.set_ylim(bottom=0)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    xs = np.sort(df[x].dropna().unique())
    if len(xs) <= 12:
        ax.set_xticks(xs)                    # one tick per level for a discrete sweep param
    ax.set_xlabel(_lab(x))
    ax.set_ylabel(ylabel or "")
    ax.set_title(title or "", fontsize=10)
    if len(series) > 1 or series[0].get("label"):
        ax.legend(frameon=False, fontsize=8, loc="best")
    return _save(fig, path)


# ---------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------
def _pick(df, *candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def make_figures(df, outdir, *, dt_seconds, fmt="png"):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if X not in df.columns:
        print(f"[sweep] {X} does not vary in this batch — nothing to do")
        return {}
    out = {}

    # 1. finding: hom vs het D-loop prevalence -> at mm_gap 0->1 the target flips from 100%
    #    heterologous (wrong partner) to homologous (the fidelity switch)
    hom_dl = _pick(df, "hom__dloop__cellpos_rate__raw__rate")
    het_dl = _pick(df, "het__dloop__cellpos_rate__raw__rate")
    if hom_dl and het_dl:
        out["finding"] = line_1d(
            df, X, [{"col": hom_dl, "label": "homologous (Lys2)", "color": HOM_COLOR},
                    {"col": het_dl, "label": "heterologous (off-target)", "color": HET_COLOR}],
            outdir / f"01_donor_finding.{fmt}", percent=True, ylabel="cells forming a D-loop",
            title="Donor finding: homologous vs heterologous partner")

    # 2. speed: median time to first microhomology + to recombination. Event times are in SIM
    #    STEPS; rescale to minutes when dt is known. Proofreading (mm_gap>=1) is ~7x slower.
    mh_m = _pick(df, "global__dloop__time_microhomology__event__median")
    rc_m = _pick(df, "global__recomb__time__event__median")
    speed = []
    unit = "min" if dt_seconds else "sim steps"
    for col, label, color in ((mh_m, "to first microhomology", F.PALETTE["dlc"]),
                              (rc_m, "to recombination", F.PALETTE["wt"])):
        if not col:
            continue
        if dt_seconds is not None:
            m = f"{col}__min"
            df[m] = df[col] * (dt_seconds / 60.0)
            col = m
        speed.append({"col": col, "label": label, "color": color})
    if speed:
        out["speed"] = line_1d(df, X, speed, outdir / f"02_speed.{fmt}",
                               ylabel=f"median time ({unit})", title="Speed of the search (median time)")

    # 3. fidelity: fraction of D-loop events on the true homolog. 0 at mm_gap=0 -> ~1 once
    #    proofreading is on (the specificity gained by the gap rule).
    frac_m = _pick(df, "global__dloop__event_frac_hom__raw__rate",
                   "global__dloop__cellpos_frac_hom__cond_dloop__rate")
    if frac_m:
        out["fidelity"] = line_1d(df, X, [{"col": frac_m, "color": HOM_COLOR}],
                                  outdir / f"03_fidelity.{fmt}", percent=True,
                                  ylabel="D-loops on the true homolog",
                                  title="Fidelity: fraction of D-loops that are homologous")

    # 4. load (support): mean D-loops per cell -> high at mm_gap=0 (promiscuous over-production)
    load_m = _pick(df, "global__dloop__count__per_cell__mean")
    if load_m:
        out["load"] = line_1d(df, X, [{"col": load_m, "color": F.PALETTE["good"]}],
                              outdir / f"04_dloop_load.{fmt}", ylabel="mean D-loops per cell",
                              title="D-loop load (over-production of spurious contacts)")

    print(f"[sweep] wrote {len(out)} figures -> {outdir}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="mm_gap proofreading sweep figures for Lys2-LY__mm_gap.")
    ap.add_argument("-b", "--batch", required=True, help="batch dir")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: <batch>/analysis/sweep)")
    ap.add_argument("-t", "--threads", type=int, default=8, help="worker processes if the table is built")
    ap.add_argument("--recompute", action="store_true", help="rebuild the metric table, ignore cache")
    ap.add_argument("--fmt", default="png", help="figure format (png for slides, pdf for print)")
    args = ap.parse_args(argv)

    df, changing, donors, n_cells, dt_seconds = load_table(args.batch, args.threads, args.recompute)
    print(f"[sweep] {len(df)} sims · varying {changing} · donors={donors} · n_cells={n_cells}")
    out = Path(args.out) if args.out else Path(args.batch) / "analysis" / "sweep"
    make_figures(df, out, dt_seconds=dt_seconds, fmt=args.fmt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
