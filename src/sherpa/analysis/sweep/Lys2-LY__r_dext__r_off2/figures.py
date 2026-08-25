from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm

from sherpa.analysis.figures import style as S

import loader as LD

# The two swept rates race on every nascent D-loop: kdext extends it (= recombination, terminal),
# koff2 reverses it. Their symbols come from the shared style map so a figure and the model name
# the same thing.
LABELS = {
    "r_dext": "$k_\\mathrm{dext}$  (min$^{-1}$)",
    "r_off2": "$k_\\mathrm{off2}$  (min$^{-1}$)",
    "ratio": "$k_\\mathrm{dext}/k_\\mathrm{off2}$",
    "p_rec": "P(recombination)",
    "p_dloop": "P(first D-loop)",
    "turnover": "D-loops formed before commit",
    "dissoc": "D-loops reversed before commit",
}
OBS_LABELS = {"dlc": "DLC", "dle": "DLE", "4c2h": "4C 2h", "4c4h": "4C 4h"}
Y_RECOMB = "recombined (with LYS2)"
CMAP = "viridis"

# A4 with 25 mm margins = a 160 x 247 mm text block. Nothing is drawn wider, so a figure goes in
# at 1:1 and its labels keep their point size on the page. PANEL is the side of one square panel.
PAGE_W = S.TEXT_WIDTH
PANEL = 1.75
_CBAR, _LAB, _TTL = 0.62, 0.45, 1.15
# every point size used below is >= 6.5 pt (the brief's floor is 6 pt)
FS_TTL, FS_LAB, FS_CB, FS_TK, FS_TX = 9, 8, 8, 7, 6.8


def _lab(k):
    return LABELS.get(k, k)


def _fit(fig):
    """Take out the band of empty page constrained_layout leaves under the suptitle when the
    panels are squared and the text block caps the width."""
    squared = [ax for ax in fig.axes
               if ax.get_label() != "<colorbar>" and ax.get_box_aspect() is not None]
    if not squared or fig._suptitle is None:
        return
    inv = fig.dpi_scale_trans.inverted()
    for _ in range(4):
        fig.canvas.draw()
        top = max(ax.get_tightbbox().transformed(inv).y1 for ax in squared)
        gap = fig._suptitle.get_tightbbox().transformed(inv).y0 - top
        if gap <= 0.02:
            return
        w, h = fig.get_size_inches()
        fig.set_size_inches(w, h - gap)


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _fit(fig)
    fig.savefig(path)
    plt.close(fig)
    return path


def _sheet(n, *, cbars=None, side=PANEL, nrows=1, **kw):
    S.apply_style()
    cbars = n if cbars is None else cbars
    w = min(PAGE_W, n * (side + 0.22) + _LAB + cbars * _CBAR)
    fig, axes = plt.subplots(nrows, n, figsize=(w, nrows * side + _TTL), layout="constrained",
                             squeeze=False, **kw)
    for ax in axes.ravel():
        ax.set_box_aspect(1)
    return fig, axes


def _cbar(fig, mappable, ax, label, fraction=0.05):
    cb = fig.colorbar(mappable, ax=ax, fraction=fraction, pad=0.03)
    cb.set_label(label, fontsize=FS_CB)
    cb.ax.tick_params(labelsize=FS_TK)
    cb.outline.set_visible(False)
    return cb


def _log_cbar(fig, mappable, ax, label):
    cb = _cbar(fig, mappable, ax, label)
    cb.ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
    cb.ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    return cb


# ---------------------------------------------------------------------------------------
# grid drawing
# ---------------------------------------------------------------------------------------
def _edges(centers, log=True):
    c = np.asarray(centers, float)
    if c.size == 1:
        return np.array([c[0] * 0.5, c[0] * 1.5]) if log else np.array([c[0] - .5, c[0] + .5])
    t = np.log10(c) if log else c
    mids = 0.5 * (t[:-1] + t[1:])
    e = np.concatenate([[t[0] - (mids[0] - t[0])], mids, [t[-1] + (t[-1] - mids[-1])]])
    return 10 ** e if log else e


def _pivot(df, x, y, metric):
    g = df[[x, y, metric]].apply(pd.to_numeric, errors="coerce").dropna(subset=[x, y])
    piv = g.pivot_table(index=y, columns=x, values=metric).sort_index().sort_index(axis=1)
    return piv.columns.values.astype(float), piv.index.values.astype(float), piv.values


def _heat(ax, df, spec, metric, *, vmin=None, vmax=None, cmap=CMAP, title="", log_c=False):
    x, y = spec["x"], spec["y"]
    xs, ys, Z = _pivot(df, x, y, metric)
    if log_c:
        pos = Z[np.isfinite(Z) & (Z > 0)]
        norm = LogNorm(vmin or float(pos.min()), vmax or float(pos.max()))
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("0.92")                      # too few events to estimate, not zero
    pc = ax.pcolormesh(_edges(xs), _edges(ys), np.ma.masked_invalid(Z), cmap=cm, norm=norm,
                       shading="flat")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(_lab(x), fontsize=FS_LAB)
    ax.set_ylabel(_lab(y), fontsize=FS_LAB)
    ax.tick_params(labelsize=FS_TK)
    ax.set_title(title, fontsize=FS_TTL)
    # the operating point the model is run at elsewhere, marked once so the reader can find it
    return pc


def obs_text(observables):
    return " + ".join(OBS_LABELS.get(o, o) for o in observables)


def _mark_best(ax, best, spec, *, legend=False, label=None):
    """The k best-fitting theta on whatever map the axis holds, all drawn alike: the spread of
    chi^2 across the top k is inside the noise floor, so nothing here should suggest an order.
    Open circles stroked white so they read on either end of the colour scale."""
    if best is None or not len(best):
        return
    x, y = spec["x"], spec["y"]
    ax.scatter(best[x], best[y], s=26, marker="o", facecolors="none", edgecolors="#1a1a1a",
               lw=1.0, zorder=6, path_effects=[pe.withStroke(linewidth=2.2, foreground="white")],
               label=(label or f"{len(best)} best fits") if legend else None)
    if legend:
        ax.legend(loc="lower left", fontsize=FS_TX, framealpha=0.85, frameon=True,
                  edgecolor="none", facecolor="white", handletextpad=0.2, borderpad=0.25,
                  labelspacing=0.25)


def _trend(ax, x, y, n=12, band=True, colour="0.15"):
    """Median of y in log bins of x, with the p10-p90 envelope. Returns the median band width."""
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    d = d[d["x"] > 0]
    if not len(d):
        return np.nan
    g = d.groupby(pd.qcut(np.log10(d["x"]), n, duplicates="drop"), observed=True)
    med = g.median()
    width = np.nan
    if band:
        lo, hi = g["y"].quantile(0.1), g["y"].quantile(0.9)
        ax.fill_between(med["x"].to_numpy(), lo.to_numpy(), hi.to_numpy(),
                        color=colour, alpha=0.18, lw=0, zorder=3)
        width = float((hi - lo).median())
    ax.plot(med["x"], med["y"], "-", lw=1.6, color=colour, zorder=5)
    return width


def _ladder_curves(ax, df, x, hue, metric, *, n_hue=7, smooth=3):
    """One median-of-metric curve against x for each of n_hue levels of `hue`, coloured by hue on
    a log scale. Returns the ScalarMappable so the caller can attach a colourbar."""
    all_h = np.sort(df[hue].dropna().unique())
    norm = LogNorm(float(all_h.min()), float(all_h.max()))
    cmap = plt.get_cmap(CMAP)
    for lv in LD.levels(all_h, n_hue):
        s = df[np.isclose(df[hue], lv)].sort_values(x)
        v = s.set_index(x)[metric]
        if smooth:
            v = v.rolling(smooth, center=True, min_periods=1).median()
        ax.plot(v.index, v.values, "-", lw=1.2, color=cmap(norm(lv)))
    ax.set_xscale("log")
    ax.set_xlabel(_lab(x), fontsize=FS_LAB)
    ax.tick_params(labelsize=FS_TK)
    ax.grid(alpha=0.15)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    return sm


# =======================================================================================
# overview -- the three things kdext vs koff2 actually set, with the best fits on each
# =======================================================================================
def fig_overview(df, spec, outdir, fmt, *, best=None):
    """What the commitment rates buy, on one sheet, with the best-fitting theta (open circles) on
    every panel. LEFT: recombination YIELD, the full [0, 1]. MIDDLE: SPEED, t1/2 to recombine among
    the cells that get there (masked where the yield is too low to time). RIGHT: TURNOVER, the mean
    D-loops formed before one commits. (P(first D-loop) and commitment fidelity are left out on
    purpose: nucleation is upstream of these rates, and fidelity is flat ~1 -- neither is a function
    of kdext/koff2. The fidelity number lives in summary.tsv.)"""
    d = df.copy()
    d["speed_h"] = pd.to_numeric(d["th__t_recombination"], errors="coerce") / 60.0
    d.loc[d["p_rec"] < 0.05, "speed_h"] = np.nan          # a t1/2 over a handful of cells is noise

    fig, axes = _sheet(3, cbars=3)
    pc = _heat(axes[0][0], df, spec, "p_rec", vmin=0.0, vmax=1.0, title="Recombination yield")
    _cbar(fig, pc, axes[0][0], Y_RECOMB)
    pc = _heat(axes[0][1], d, spec, "speed_h", cmap="magma", title="Speed")
    _cbar(fig, pc, axes[0][1], "$t_{1/2}$ to recombine  (h)")
    pc = _heat(axes[0][2], df, spec, "turnover_mean", log_c=True, title="Turnover")
    _log_cbar(fig, pc, axes[0][2], "mean D-loops before commit")
    for i, ax in enumerate(axes[0]):
        _mark_best(ax, best, spec, legend=(i == 0))
    for ax in axes[0][1:]:
        ax.set_ylabel("")
    fig.suptitle("What $k_\\mathrm{dext}$ vs $k_\\mathrm{off2}$ set", fontsize=10)
    return _save(fig, Path(outdir) / f"overview.{fmt}")


# =======================================================================================
# control -- yield and turnover collapse onto the single ratio kdext/koff2
# =======================================================================================
def fig_control(df, spec, outdir, fmt):
    """The competition on a nascent D-loop is kdext vs koff2, so its outcome is a function of the
    RATIO, not of either rate alone. Left: P(recombination) against kdext/koff2 collapses the whole
    31x31 grid onto one curve (the p10-p90 ribbon is what a single rate would leave unexplained).
    Right: the turnover it takes -- D-loops formed before the commit -- is the same competition
    read the other way: a low ratio means many reversals per commit, and it diverges as the ratio
    falls, which is why the mean turnover has a heavy tail."""
    d = df.assign(ratio=df[spec["x"]] / df[spec["y"]])
    fig, axes = _sheet(2, cbars=2)
    norm = LogNorm(d[spec["y"]].min(), d[spec["y"]].max())
    for ax, key, ylab, ttl, ylim, logy in (
            (axes[0][0], "p_rec", Y_RECOMB, "Yield", (0, 1.0), False),
            (axes[0][1], "turnover_mean", _lab("turnover"), "Turnover", None, True)):
        sc = ax.scatter(d["ratio"], d[key], c=d[spec["y"]], norm=norm, cmap=CMAP, s=8,
                        linewidths=0, alpha=0.8, rasterized=True)
        w = _trend(ax, d["ratio"], d[key])
        ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        elif ylim:
            ax.set_ylim(*ylim)
        ax.set_xlabel(_lab("ratio"), fontsize=FS_LAB)
        ax.set_ylabel(ylab, fontsize=FS_LAB)
        ax.set_title(ttl, fontsize=FS_TTL)
        ax.tick_params(labelsize=FS_TK)
        ax.grid(alpha=0.15)
        ax.axvline(1.0, ls=(0, (4, 2)), lw=0.9, color="0.35", zorder=1)
        if np.isfinite(w):
            ax.text(0.04, 0.96, f"p10–p90 = {w:.2f}", transform=ax.transAxes, fontsize=FS_TX,
                    va="top", color="0.15")
        _cbar(fig, sc, ax, _lab(spec["y"]))
    fig.suptitle("One ratio sets both yield and turnover", fontsize=10)
    return _save(fig, Path(outdir) / f"control.{fmt}")


# =======================================================================================
# turnover -- how many D-loops form and reverse before one commits, across the plane
# =======================================================================================
def fig_turnover(df, spec, outdir, fmt, *, best=None):
    """The turnover the commit costs, decomposed. LEFT and MIDDLE: mean D-loops FORMED and mean
    D-loops REVERSED (koff2) before the committing one, over the plane -- both blow up in the
    low-kdext / high-koff2 corner where a nascent joint almost always reverses. RIGHT: the same two
    counts as means against the ratio, so the reader can put a number on the turnover at their
    operating point (mean, matching the two maps; the per-cell distribution is geometric, so the
    mean sits above the median that summary.tsv also reports)."""
    d = df.assign(ratio=df[spec["x"]] / df[spec["y"]])
    fig, axes = _sheet(3, cbars=3)
    pc = _heat(axes[0][0], df, spec, "turnover_mean", log_c=True, title="D-loops formed")
    _log_cbar(fig, pc, axes[0][0], "mean before commit")
    pc = _heat(axes[0][1], df, spec, "dissoc_mean", log_c=True, vmin=None, title="D-loops reversed")
    _log_cbar(fig, pc, axes[0][1], "mean $k_\\mathrm{off2}$ before commit")
    _mark_best(axes[0][0], best, spec, legend=True)
    _mark_best(axes[0][1], best, spec)
    axes[0][1].set_ylabel("")

    ax2 = axes[0][2]
    for metric, col, lab in (("turnover_mean", S.C["dlc"], "formed"),
                             ("dissoc_mean", S.C["dle"], "reversed")):
        s = d.dropna(subset=[metric]).sort_values("ratio")
        g = s.groupby(pd.qcut(np.log10(s["ratio"]), 16, duplicates="drop"), observed=True)
        m = g.agg(x=("ratio", "median"), y=(metric, "mean"))
        ax2.plot(m["x"], m["y"], "-", lw=1.6, color=col, label=lab)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel(_lab("ratio"), fontsize=FS_LAB)
    ax2.set_ylabel("mean count before commit", fontsize=FS_LAB)
    ax2.set_title("Turnover vs ratio", fontsize=FS_TTL)
    ax2.tick_params(labelsize=FS_TK)
    ax2.axvline(1.0, ls=(0, (4, 2)), lw=0.9, color="0.35", zorder=1)
    ax2.grid(alpha=0.15)
    ax2.legend(fontsize=FS_TX, frameon=False, handlelength=1.4, borderpad=0.2, loc="upper right")
    fig.suptitle("Turnover before recombination", fontsize=10)
    return _save(fig, Path(outdir) / f"turnover.{fmt}")


# =======================================================================================
# speed -- how long the commitment step takes
# =======================================================================================
def fig_speed(df, spec, outdir, fmt, *, best=None):
    """How fast, not how much. LEFT: t1/2 of recombination among the cells that get there, on the
    plane -- fastest in the high-kdext corner. MIDDLE: the EXTRA wait the commit adds on top of
    reaching a first D-loop (t1/2 recomb - t1/2 first D-loop); this is the turnover time made
    visible. RIGHT: t1/2 to recombine against kdext, one curve per koff2 -- speed rises with kdext
    and is barely touched by koff2, because koff2 changes the yield, not the timing of the winners."""
    d = df.copy()
    for c in ("th__t_recombination", "th__t_1st_dloop", "lag_commit"):
        d[c] = pd.to_numeric(d[c], errors="coerce") / 60.0        # minutes -> hours
    d.loc[d["P__t_recombination"] < 0.05, ["th__t_recombination", "lag_commit"]] = np.nan

    fig, axes = _sheet(3, cbars=3)
    pc = _heat(axes[0][0], d, spec, "th__t_recombination", cmap="magma",
               title="Time to recombine")
    _cbar(fig, pc, axes[0][0], "$t_{1/2}$  (h)")
    pc = _heat(axes[0][1], d, spec, "lag_commit", cmap="magma", title="Extra wait to commit")
    _cbar(fig, pc, axes[0][1], "$t_{1/2}$ recomb $-$ first D-loop  (h)")
    _mark_best(axes[0][0], best, spec, legend=True)
    _mark_best(axes[0][1], best, spec)
    axes[0][1].set_ylabel("")

    sm = _ladder_curves(axes[0][2], d, spec["x"], spec["y"], "th__t_recombination")
    axes[0][2].set_ylabel("$t_{1/2}$ to recombine  (h)", fontsize=FS_LAB)
    axes[0][2].set_title("Speed vs $k_\\mathrm{dext}$", fontsize=FS_TTL)
    _cbar(fig, sm, axes[0][2], _lab(spec["y"]))
    fig.suptitle("Speed of the commitment step", fontsize=10)
    return _save(fig, Path(outdir) / f"speed.{fmt}")


# =======================================================================================
# homhet -- discrimination is done by turnover: decoys form, churn, and never commit
# =======================================================================================
def fig_homhet(df, spec, outdir, fmt, *, best=None):
    """Where the specificity actually comes from at this stage. A cell that recombines on LYS2 has
    still churned through BOTH true (LYS2) and decoy (heterologous) nascent D-loops. LEFT: mean
    true D-loops formed before the commit. MIDDLE: mean decoy D-loops it also formed and reversed
    -- pure turnover that never commits, because the extension gate rejects them. RIGHT: the two as
    medians against the ratio: the decoy load tracks the true load, so the reversal (koff2) is
    doing the discrimination -- it clears the decoys the gate refuses to extend."""
    d = df.assign(ratio=df[spec["x"]] / df[spec["y"]])
    fig, axes = _sheet(3, cbars=2)
    pc = _heat(axes[0][0], df, spec, "hom_before_mean", log_c=True, title="True (LYS2) D-loops")
    _log_cbar(fig, pc, axes[0][0], "mean before commit")
    # the decoy load barely moves (~0.8-1.7 over the whole grid): the reversal reliably clears the
    # one decoy that forms, whatever the rates. A linear scale says "flat ~1", which is the point;
    # a log scale over so narrow a range paints that flatness as noise.
    pc = _heat(axes[0][1], df, spec, "het_churn_mean", log_c=False, cmap="magma",
               title="Decoy D-loops churned")
    _cbar(fig, pc, axes[0][1], "mean, reversed only")
    _mark_best(axes[0][0], best, spec, legend=True)
    _mark_best(axes[0][1], best, spec)
    axes[0][1].set_ylabel("")

    ax2 = axes[0][2]
    for metric, col, lab in (("hom_before_med", S.C["4c2h"], "true (LYS2)"),
                             ("het_churn_med", S.C["4c4h"], "decoy (het)")):
        s = d.dropna(subset=[metric]).sort_values("ratio")
        g = s.groupby(pd.qcut(np.log10(s["ratio"]), 16, duplicates="drop"), observed=True)
        m = g.agg(x=("ratio", "median"), y=(metric, "median"))
        ax2.plot(m["x"], m["y"], "-", lw=1.6, color=col, label=lab)
    ax2.set_xscale("log")
    ax2.set_xlabel(_lab("ratio"), fontsize=FS_LAB)
    ax2.set_ylabel("median D-loops before commit", fontsize=FS_LAB)
    ax2.set_title("True vs decoy load", fontsize=FS_TTL)
    ax2.tick_params(labelsize=FS_TK)
    ax2.axvline(1.0, ls=(0, (4, 2)), lw=0.9, color="0.35", zorder=1)
    ax2.grid(alpha=0.15)
    ax2.legend(fontsize=FS_TX, frameon=False, handlelength=1.4, borderpad=0.2, loc="upper right")
    fig.suptitle("Discrimination by turnover: decoys form but never commit", fontsize=10)
    return _save(fig, Path(outdir) / f"homhet.{fmt}")


# =======================================================================================
# jointfit -- where on the (kdext, koff2) plane the best fits to the experiments actually sit
# =======================================================================================
def fig_jointfit(df, spec, pareto, best, observables, outdir, fmt):
    """`pareto` = every scored theta on the sweep's axes, `best` = its k smallest summed chi^2.
    LEFT: the fit itself -- low is good, so the map is reversed and the bright corner is the one
    that reproduces the experiments; log, because a chi^2 that is 10x and one 30x too large are both
    simply 'rejected'. RIGHT: the recombination yield those same rates produce, with the best-fit
    theta marked, so the reader sees what the data actually pin the commitment rates down to."""
    name = obs_text(observables)
    fig, axes = _sheet(2)
    ax0, ax1 = axes[0]

    pc = _heat(ax0, pareto, spec, "d_joint", cmap="viridis_r", log_c=True, title=f"Fit to {name}")
    cb = _cbar(fig, pc, ax0, f"summed $\\chi^2$  ({name})")
    cb.ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1.0, 2.0, 5.0)))
    cb.ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    _mark_best(ax0, best, spec, legend=True)

    pc = _heat(ax1, df, spec, "p_rec", vmin=0.0, vmax=1.0, title="Yield at those rates")
    _cbar(fig, pc, ax1, Y_RECOMB)
    _mark_best(ax1, best, spec)
    ax1.set_ylabel("")

    fig.suptitle(f"Best {len(best)} fits to {name}", fontsize=10)
    return _save(fig, Path(outdir) / f"jointfit_best.{fmt}")
