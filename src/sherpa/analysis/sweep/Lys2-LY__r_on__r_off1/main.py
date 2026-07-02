#!/usr/bin/env python
"""Standalone sweep analysis for batch `Lys2-LY__r_on__r_off1` (the kon/koff1 pair).

kon (r_on) and koff1 (r_off1) form and release the nascent microhomology contact, so this
2-D sweep is about how the filament SAMPLES microhomology. Prevalence saturates to ~1, so the
informative population readouts are the LOAD (mean D-loops per cell) and RECOMBINATION.

Run standalone (sherpa must be importable, e.g. the sherpa_env conda env):

    python src/sherpa/analysis/sweep/Lys2-LY__r_on__r_off1/main.py \
        -b /path/to/HPC/Lys2-LY__r_on__r_off1 [-o OUTDIR] [--top-n-dlc N --top-n-dle N]

Self-contained on purpose: the table loader and the two drawers are copied here rather than
shared, so each batch folder can be read and run on its own (a proper unified refactor comes
later). Only the heavy, batch-agnostic pieces are imported from the calibration pipeline.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm

import sherpa.utils as utils
import sherpa.analysis.io.batch as io_batch
from sherpa.analysis.io.mapreduce import stream_map_reduce
from sherpa.analysis.pipeline import metrics as M
from sherpa.analysis.pipeline import figures as F

# friendly axis / metric labels for this batch (raw column names are unreadable on a slide)
LABELS = {
    "r_on": "kon  (r_on, /min)",
    "r_off1": "koff1  (r_off1, /min)",
    "global__dloop__cellpos_rate__raw__rate": "D-loop formation (fraction of cells)",
    "global__dloop__count__per_cell__mean": "D-loop load (mean per cell)",
    "global__recomb__cellpos_rate__raw__rate": "recombination (fraction of cells)",
    "global__dloop__time_microhomology__event__median": "time to first microhomology (sim steps)",
    "hom__dloop__time_microhomology__event__median": "time to microhomology, hom (sim steps)",
}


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


def merge_calibrate_scores(df, batch_dir, donor):
    """Merge calibrate per-uid distances (d_dlc / d_dle) for one donor if that stage ran."""
    cal = Path(batch_dir) / "analysis" / "calibrate"
    frames = []
    for fname, col in ((f"dlc_scores_{donor}.tsv", "d_dlc"), (f"dle_scores_{donor}.tsv", "d_dle")):
        p = cal / fname
        if p.is_file():
            frames.append(pd.read_csv(p, sep="\t", dtype={"uid": str})[["uid", col]])
    for f in frames:
        df = df.merge(f, on="uid", how="left")
    return df


# ---------------------------------------------------------------------------------------
# drawers (copied from the old sweep.plots; only heatmap + slice_1d are needed here)
# ---------------------------------------------------------------------------------------
def _lab(name):
    return LABELS.get(name, name)


def _metric_label(name, n=34):
    if name in LABELS:
        return LABELS[name]
    return name if len(name) <= n else name[:n - 1] + "…"


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _edges(centers, log):
    """Cell boundaries around sorted grid centres, so a log-spaced grid draws true to scale."""
    c = np.asarray(centers, float)
    if c.size == 1:
        w = c[0] * 0.5 if log else 0.5
        return np.array([c[0] - w, c[0] + w])
    t = np.log10(c) if log else c
    mids = 0.5 * (t[:-1] + t[1:])
    lo, hi = t[0] - (mids[0] - t[0]), t[-1] + (t[-1] - mids[-1])
    e = np.concatenate([[lo], mids, [hi]])
    return 10 ** e if log else e


def _robust_range(z, q=(2, 98)):
    v = z[np.isfinite(z)]
    if v.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(v, q)
    return (float(lo), float(hi)) if hi > lo else (float(v.min()), float(v.max()) + 1e-9)


def heatmap(df, x, y, metric, path, *, log_x=True, log_y=True, cmap="viridis",
            vmin=None, vmax=None, overlays=None, agg="median", title=None):
    """One metric over the (x, y) rate grid (log axes). vmin/vmax pin the colour scale so
    several maps share one; overlays = point-sets {x, y, color, label, filled, size, lw}."""
    F.apply_style()
    g = df[[x, y, metric]].dropna(subset=[x, y])
    piv = g.pivot_table(index=y, columns=x, values=metric, aggfunc=agg).sort_index().sort_index(axis=1)
    xs, ys, Z = piv.columns.values.astype(float), piv.index.values.astype(float), piv.values
    xe, ye = _edges(xs, log_x), _edges(ys, log_y)
    lo, hi = _robust_range(Z)
    lo = vmin if vmin is not None else lo
    hi = vmax if vmax is not None else hi
    norm = Normalize(vmin=lo, vmax=hi)

    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    pc = ax.pcolormesh(xe, ye, Z, cmap=cmap, norm=norm, shading="flat")
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    ax.set_box_aspect(1)
    for ov in (overlays or []):
        filled = ov.get("filled", True)
        ax.scatter(ov["x"], ov["y"], s=ov.get("size", 26), marker=ov.get("marker", "o"),
                   facecolors=(ov["color"] if filled else "none"),
                   edgecolors=("white" if filled else ov["color"]),
                   linewidths=ov.get("lw", 0.7 if filled else 1.6),
                   label=ov.get("label"), zorder=6, alpha=0.95)
    if any(ov.get("label") for ov in (overlays or [])):
        ax.legend(loc="upper left", fontsize=6, frameon=True, facecolor="white",
                  framealpha=0.75, edgecolor="0.7", handletextpad=0.3)
    ax.set_xlabel(_lab(x))
    ax.set_ylabel(_lab(y))
    ax.set_title(title or _metric_label(metric), fontsize=9)
    fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.04)
    return _save(fig, path)


def slice_1d(df, x, metric, hue, path, *, log_x=True, max_legend=8, agg="median", title=None):
    """metric vs x, one line per level of `hue` -- reads the grid as curves (better when the
    shape along x is the point, e.g. saturation). <=max_legend levels get a legend, else a bar."""
    F.apply_style()
    d = df[[x, hue, metric]].dropna()
    levels = np.sort(d[hue].unique())
    log_hue = (hue in utils.LOG_PARAMS) and float(levels.min()) > 0
    cmap = plt.get_cmap("viridis")
    use_bar = len(levels) > max_legend
    norm = (LogNorm(levels.min(), levels.max()) if log_hue
            else Normalize(levels.min(), levels.max())) if use_bar else None

    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    style = "-" if use_bar else "-o"
    for i, lv in enumerate(levels):
        s = d[d[hue] == lv].groupby(x)[metric].agg(agg).sort_index()
        color = cmap(norm(lv)) if use_bar else cmap(i / max(1, len(levels) - 1))
        ax.plot(s.index, s.values, style, ms=3, lw=1.1, color=color,
                label=None if use_bar else f"{lv:.2g}")
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(_lab(x))
    ax.set_ylabel(_metric_label(metric))
    ax.set_title(title or f"{_metric_label(metric, 28)} vs {x}", fontsize=9)
    if use_bar:
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04).set_label(_lab(hue), fontsize=7)
    else:
        ax.legend(frameon=False, fontsize=6, ncol=2, title=_lab(hue), title_fontsize=6)
    return _save(fig, path)


# ---------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------
def _pick(df, *candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _topn_overlay(df, col, n, x, y, style, label):
    """(x, y) of the n best-fitting sims by `col` (smallest distance) as an overlay dict."""
    if not n or col not in df.columns:
        if n:
            print(f"[sweep] top-n {col}: no scores in table (run calibrate first) — skipped")
        return None
    pts = df.dropna(subset=[col]).nsmallest(int(n), col)
    return {"x": pts[x].to_numpy(), "y": pts[y].to_numpy(), "label": label, **style}


def make_figures(df, outdir, *, dt_seconds, x="r_on", y="r_off1",
                 top_n_dlc=0, top_n_dle=0, fmt="png"):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    prevalence_m = _pick(df, "global__dloop__cellpos_rate__raw__rate")
    load_m = _pick(df, "global__dloop__count__per_cell__mean")
    recomb_m = _pick(df, "global__recomb__cellpos_rate__raw__rate")
    mh_time_m = _pick(df, "hom__dloop__time_microhomology__event__median",
                      "global__dloop__time_microhomology__event__median")

    # best-fit overlays: DLC = filled red dots, DLE = open cyan rings (coincident points both show)
    overlays = [ov for ov in (
        _topn_overlay(df, "d_dlc", top_n_dlc, x, y,
                      {"color": "#e6194B", "filled": True, "size": 24}, f"top-{top_n_dlc} DLC"),
        _topn_overlay(df, "d_dle", top_n_dle, x, y,
                      {"color": "#00e5ff", "filled": False, "size": 25, "lw": 1.7}, f"top-{top_n_dle} DLE"),
    ) if ov is not None] or None

    out = {}
    CMAP = "viridis"
    # 1. prevalence: can a cell make a D-loop at all -> saturates to ~1 (the baseline)
    if prevalence_m:
        out["prevalence"] = heatmap(df, x, y, prevalence_m, outdir / f"01_dloop_prevalence.{fmt}",
                                    cmap=CMAP, vmin=0.0, vmax=1.0, overlays=overlays,
                                    title="D-loop prevalence (fraction of cells with ≥1)")
    # 2. load: mean D-loops per cell -> does NOT saturate; the over-production readout
    if load_m:
        out["load"] = heatmap(df, x, y, load_m, outdir / f"02_dloop_load.{fmt}", cmap=CMAP,
                              vmin=0.0, overlays=overlays, title="D-loop load (mean D-loops per cell)")
    # 3. recombination: fraction of cells that recombine (the population outcome)
    if recomb_m:
        out["recomb"] = heatmap(df, x, y, recomb_m, outdir / f"03_recombination.{fmt}", cmap=CMAP,
                                vmin=0.0, vmax=1.0, overlays=overlays,
                                title="recombination (fraction of cells)")
    # 4. speed: time to a homologous microhomology (event median in SIM STEPS -> minutes if dt known)
    if mh_time_m:
        col, unit = mh_time_m, "sim steps"
        if dt_seconds is not None:
            col = f"{mh_time_m}__min"
            df[col] = df[mh_time_m] * (dt_seconds / 60.0)
            unit = "min"
        out["time_microhomology"] = heatmap(df, x, y, col, outdir / f"04_time_to_microhomology.{fmt}",
                                            cmap=CMAP, overlays=overlays,
                                            title=f"time to homologous microhomology (median, {unit})")
    # 5. THE saturation view: prevalence vs kon, one line per koff1 (each rises then plateaus at 1)
    if prevalence_m:
        out["saturation_curves"] = slice_1d(df, x, prevalence_m, y, outdir / f"05_saturation_vs_kon.{fmt}",
                                            title="saturation: D-loop prevalence vs kon (one line per koff1)")
    # 6. contrast: load vs kon keeps climbing (no plateau)
    if load_m:
        out["load_curves"] = slice_1d(df, x, load_m, y, outdir / f"06_load_vs_kon.{fmt}",
                                      title="load vs kon: no plateau (mean D-loops per cell keeps rising)")

    skipped = [n for n, m in [("prevalence", prevalence_m), ("load", load_m),
                              ("recomb", recomb_m), ("time_microhomology", mh_time_m)] if m is None]
    if skipped:
        print(f"[sweep] note: skipped panels with no matching metric: {skipped}")
    print(f"[sweep] wrote {len(out)} figures -> {outdir}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="kon/koff1 sweep figures for Lys2-LY__r_on__r_off1.")
    ap.add_argument("-b", "--batch", required=True, help="batch dir")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: <batch>/analysis/sweep)")
    ap.add_argument("--top-n-dlc", type=int, default=0, help="overlay the N best DLC fits (needs calibrate)")
    ap.add_argument("--top-n-dle", type=int, default=0, help="overlay the N best DLE fits (needs calibrate)")
    ap.add_argument("-t", "--threads", type=int, default=8, help="worker processes if the table is built")
    ap.add_argument("--recompute", action="store_true", help="rebuild the metric table, ignore cache")
    ap.add_argument("--fmt", default="png", help="figure format (png for slides, pdf for print)")
    args = ap.parse_args(argv)

    df, changing, donors, n_cells, dt_seconds = load_table(args.batch, args.threads, args.recompute)
    if args.top_n_dlc or args.top_n_dle:
        df = merge_calibrate_scores(df, args.batch, donors[0])
    print(f"[sweep] {len(df)} sims · varying {changing} · donors={donors} · n_cells={n_cells}")
    out = Path(args.out) if args.out else Path(args.batch) / "analysis" / "sweep"
    make_figures(df, out, dt_seconds=dt_seconds, top_n_dlc=args.top_n_dlc,
                 top_n_dle=args.top_n_dle, fmt=args.fmt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
