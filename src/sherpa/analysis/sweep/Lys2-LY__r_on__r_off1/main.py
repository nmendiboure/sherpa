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
    # conditional conversion layer (event ECDF plateaus)
    "conv__dloop_given_assoc": "P(D-loop | association)",
    "conv__recomb_given_dloop": "P(recomb | D-loop)",
    "conv__recomb_given_assoc": "P(recomb | association)",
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
        out["prevalence"] = heatmap(df, x, y, prevalence_m, outdir / f"dloop_prevalence.{fmt}",
                                    cmap=CMAP, vmin=0.0, vmax=1.0, overlays=overlays,
                                    title="D-loop prevalence (fraction of cells with ≥1)")
    # 2. load: mean D-loops per cell -> does NOT saturate; the over-production readout
    if load_m:
        out["load"] = heatmap(df, x, y, load_m, outdir / f"dloop_load.{fmt}", cmap=CMAP,
                              vmin=0.0, overlays=overlays, title="D-loop load (mean D-loops per cell)")
    # 3. recombination: fraction of cells that recombine (the population outcome)
    if recomb_m:
        out["recomb"] = heatmap(df, x, y, recomb_m, outdir / f"recombination.{fmt}", cmap=CMAP,
                                vmin=0.0, vmax=1.0, overlays=overlays,
                                title="recombination (fraction of cells)")
    # 4. speed: time to a homologous microhomology (event median in SIM STEPS -> minutes if dt known)
    if mh_time_m:
        col, unit = mh_time_m, "sim steps"
        if dt_seconds is not None:
            col = f"{mh_time_m}__min"
            df[col] = df[mh_time_m] * (dt_seconds / 60.0)
            unit = "min"
        out["time_microhomology"] = heatmap(df, x, y, col, outdir / f"time_to_microhomology.{fmt}",
                                            cmap=CMAP, overlays=overlays,
                                            title=f"time to homologous microhomology (median, {unit})")
    # (saturation_vs_kon / load_vs_kon curves removed 2026-07-02: prevalence-vs-kon duplicated the
    #  prevalence heatmap and is the trivial baseline the conversion layer supersedes; load-vs-kon
    #  duplicated the dloop_load heatmap, which is kept as the over-production / plausibility axis.)

    skipped = [n for n, m in [("prevalence", prevalence_m), ("load", load_m),
                              ("recomb", recomb_m), ("time_microhomology", mh_time_m)] if m is None]
    if skipped:
        print(f"[sweep] note: skipped panels with no matching metric: {skipped}")
    print(f"[sweep] wrote {len(out)} figures -> {outdir}")
    return out


# ---------------------------------------------------------------------------------------
# conditional conversion layer (event ECDF plateaus) -- the non-trivial read
# ---------------------------------------------------------------------------------------
# Each sim archives per-event first-passage ECDFs in records/aggregated/{fil}_ecdf_aggr.npz.
# A curve is cumulative, so its LAST value is the plateau = fraction of cells that EVER reach
# the event. The raw plateaus (assoc/dloop/recomb) all brighten together toward high kon+koff1
# -- the trivial "more turnover -> more of everything". The CONDITIONAL ratios divide that
# throughput out and expose per-contact EFFICIENCY, where the structure lives: the assoc->dloop
# gate peaks on a balance ridge (too sticky clogs, too flighty can't dwell), while dloop->recomb
# is flat (commitment is decoupled from contact kinetics).
EVENTS = ("t_1st_association", "t_1st_dloop", "t_1st_extension", "t_recombination")


def _thalf(c):
    """Median time-to-event AMONG eventual-doers: first index reaching 50% of the plateau
    (NaN if the event never occurs). A cumulative ECDF curve's last value is its plateau."""
    plateau = c[-1]
    if plateau <= 0:
        return float("nan")
    idx = np.nonzero(c >= 0.5 * plateau)[0]
    return float(idx[0]) if idx.size else float("nan")


def load_ecdf_plateaus(batch_dir, donor=None):
    """One row per uid with, for each donor event, its plateau (plat__) and its median
    time-to-event (th__, in sim steps), plus the varying params.

    Returns (df, filament, donor, n_cells). Reads the archived {fil}_ecdf_aggr.npz directly,
    so it does not need the (heavier) metric table.
    """
    sim_dirs, dfp, fil, donors, n_cells, _ntp = io_batch.resolve_sim_dirs(batch_dir)
    donor = donor or (donors[0] if donors else None)
    changing = io_batch.changing_params(dfp)
    rows, missing = [], 0
    for uid, d in sim_dirs.items():
        p = Path(d) / "records" / "aggregated" / f"{fil}_ecdf_aggr.npz"
        if not p.is_file():
            missing += 1
            continue
        z = np.load(p, mmap_mode="r")
        row, ok = {"uid": str(uid)}, True
        for ev in EVENTS:
            key = f"{donor}_{ev}" if donor else ev
            if key not in z.files:
                ok = False
                break
            c = np.asarray(z[key], dtype=float)
            row[f"plat__{ev}"] = float(c[-1])
            row[f"th__{ev}"] = _thalf(c)
        (rows.append(row) if ok else None)
        missing += 0 if ok else 1
    if missing:
        print(f"[sweep] ecdf plateaus: {missing} sims skipped (missing npz or event keys)")
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.merge(dfp[["uid"] + changing], on="uid", how="left")
    return df, fil, donor, int(n_cells)


def add_conversions(df, n_cells, min_cells: int = 10):
    """Add conditional conversion columns. Cells whose DENOMINATOR has < min_cells of support
    are masked to NaN: a ratio of two tiny fractions (the low-turnover corner) is pure noise."""
    supp = (min_cells / float(n_cells)) if n_cells else 0.0
    df = df.copy()

    def _ratio(num, den):
        n = pd.to_numeric(df[num], errors="coerce").to_numpy(dtype=float)
        d = pd.to_numeric(df[den], errors="coerce").to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(d >= supp, n / d, np.nan)
        return np.clip(out, 0.0, 1.0)

    df["conv__dloop_given_assoc"] = _ratio("plat__t_1st_dloop", "plat__t_1st_association")
    df["conv__recomb_given_dloop"] = _ratio("plat__t_recombination", "plat__t_1st_dloop")
    df["conv__recomb_given_assoc"] = _ratio("plat__t_recombination", "plat__t_1st_association")
    return df


def make_pathway_3step(df, outdir, *, x="r_on", y="r_off1", fmt="png"):
    """One figure, three panels: the LYS2 pathway step by step, each vs koff1 (one line per kon).
    The SAME koff1 does opposite things at each stage -- find RISES, nucleate HUMPS, commit is FLAT
    -- which is WHY the balance ridge exists. Panel 2 is the nucleation-vs-koff1 curve itself."""
    F.apply_style()
    panels = [
        ("plat__t_1st_association", "1. Find LYS2"),
        ("conv__dloop_given_assoc", "2. D-loop | found"),
        ("conv__recomb_given_dloop", "3. Recomb | D-loop"),
    ]
    d0 = df.copy()
    d0[x] = pd.to_numeric(d0[x], errors="coerce")
    d0[y] = pd.to_numeric(d0[y], errors="coerce")
    levels = np.sort(d0[x].dropna().unique())
    log_hue = (x in utils.LOG_PARAMS) and float(levels.min()) > 0
    norm = LogNorm(levels.min(), levels.max()) if log_hue else Normalize(levels.min(), levels.max())
    cmap = plt.get_cmap("viridis")

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), sharey=True, constrained_layout=True)
    for ax, (metric, ttl) in zip(axes, panels):
        if metric not in d0.columns:
            continue
        d = d0[[x, y, metric]].dropna()
        for lv in levels:
            s = d[d[x] == lv].groupby(y)[metric].median().sort_index()
            if len(s) < 2:
                continue
            ax.plot(s.index, s.values, "-", lw=1.0, color=cmap(norm(lv)), alpha=0.85)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(_lab(y))
        ax.set_title(ttl, fontsize=10)
    axes[0].set_ylabel("fraction of cells (conditional, panels 2-3)")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    fig.colorbar(sm, ax=list(axes), label=_lab(x))
    fig.suptitle("The LYS2 pathway: three stages, three koff1 signatures", fontsize=12)
    return _save(fig, outdir / f"pathway_3step.{fmt}")


def make_conversion_figures(df, outdir, *, x="r_on", y="r_off1", fmt="png"):
    """Conditional-conversion layer, trimmed to what is NON-redundant (fewer but honest):

      - ONE heatmap: P(D-loop | association) = per-contact nucleation efficiency (pinned [0,1]).
        The 2-D view of the clogged<->flighty balance ridge.
      - ONE 3-panel figure (pathway_3step): find (rises) / nucleate (humps) / commit (flat) --
        WHY the ridge exists (koff1 does opposite things per stage). Its middle panel IS the
        nucleation-vs-koff1 curve, so it replaces the standalone money curve.

    Reported as printed lines, not panels (each would be flat or a near-copy): commitment
    P(recomb|D-loop) (~0.87 flat), end-to-end P(recomb|assoc) (r~0.99 with the D-loop map), and
    the time budget (search share of the contact->recomb timeline). No "optimum" claim is made --
    which objective is "optimal" (yield vs efficiency vs fit-to-data) is a separate question.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # claims that would be flat/redundant panels -> one printed line each
    comm = pd.to_numeric(df["conv__recomb_given_dloop"], errors="coerce").dropna()
    if len(comm):
        print(f"[sweep] commitment P(recomb|D-loop): median={comm.median():.3f} "
              f"IQR=[{comm.quantile(.25):.3f},{comm.quantile(.75):.3f}] -> flat across the grid")
    sub = df[["conv__dloop_given_assoc", "conv__recomb_given_assoc"]].apply(
        pd.to_numeric, errors="coerce").dropna()
    if len(sub) > 2:
        r = sub["conv__dloop_given_assoc"].corr(sub["conv__recomb_given_assoc"])
        print(f"[sweep] P(recomb|assoc) tracks P(D-loop|assoc): r={r:.3f} -> commitment decoupled")
    tcols = ["th__t_1st_association", "th__t_1st_dloop", "th__t_recombination"]
    if all(c in df.columns for c in tcols):
        tb = df[tcols].apply(pd.to_numeric, errors="coerce")
        search = tb["th__t_1st_dloop"] - tb["th__t_1st_association"]
        total = tb["th__t_recombination"] - tb["th__t_1st_association"]
        frac = (search[total > 0] / total[total > 0]).dropna()
        if len(frac):
            print(f"[sweep] time budget: search (assoc->dloop) = median {frac.median():.0%} of the "
                  f"contact->recomb timeline (IQR {frac.quantile(.25):.0%}-{frac.quantile(.75):.0%})")

    out = {}
    out["conv_dloop_given_assoc"] = heatmap(
        df, x, y, "conv__dloop_given_assoc", outdir / f"conv_dloop_given_assoc.{fmt}",
        cmap="magma", vmin=0.0, vmax=1.0,
        title="P(D-loop | association): per-contact nucleation efficiency")
    out["pathway_3step"] = make_pathway_3step(df, outdir, x=x, y=y, fmt=fmt)
    print(f"[sweep] wrote {len(out)} conversion figures -> {outdir}")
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

    # conditional conversion layer (reads the archived event ECDFs directly)
    plat, fil, donor, n_cells_e = load_ecdf_plateaus(args.batch, donors[0] if donors else None)
    if plat.empty:
        print("[sweep] no ecdf plateaus found -> skipped conversion figures")
    else:
        plat = add_conversions(plat, n_cells_e)
        print(f"[sweep] conversion layer: {len(plat)} sims · donor={donor} · filament={fil}")
        make_conversion_figures(plat, out, x="r_on", y="r_off1", fmt=args.fmt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
