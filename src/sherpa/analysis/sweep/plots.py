"""The sweep presentation layer: parameter-agnostic drawers, each one claim, one file.

Every function takes an already-tidy DataFrame (rows = sims) plus column NAMES and draws;
no batch knowledge, no metric math. That is what makes them reusable across sweeps -- the
same heatmap() draws kon/koff1 today and r_dext/r_off2 tomorrow.

  heatmap    a metric over a 2-parameter grid (log axes for rate params, optional
             iso-occupancy diagonals -- the saturation contours of an on/off pair)
  collapse   a metric vs a derived axis (e.g. occupancy theta), coloured by a second
             derived axis (e.g. turnover): does the sweep depend only on the ratio, or
             also on absolute speed? A residual-vs-turnover rho quantifies the answer.
  tradeoff   metric-x vs metric-y scatter (e.g. yield vs specificity), coloured by a
             parameter, with the non-dominated frontier and an optional reference marker
  slice_1d   a metric vs one parameter, one line per level of the other (a heatmap row/col)
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm, TwoSlopeNorm

from sherpa.analysis.pipeline import figures as F

# friendly axis labels for the usual suspects; anything else falls back to the raw name
LABELS = {
    "r_on": "kon  (r_on, /min)", "r_off1": "koff1  (r_off1, /min)",
    "r_off2": "koff2  (r_off2, /min)", "r_off3": "koff3  (r_off3, /min)",
    "r_dloop": "r_dloop  (/min)", "r_dext": "r_dext  (/min)",
    "r_recomb": "r_recomb  (/min)", "r_elong": "r_elong  (/min)",
    "r_ext_exit": "r_ext_exit  (/min)",
    "occupancy": "filament occupancy = kon/(kon+koff1)",
    "turnover": "on+off rate  kon+koff1  (/min)",
    "d_dlc": "DLC distance to WT (chi2)", "d_dle": "DLE distance to WT (Wasserstein)",
    # friendly names for the metrics the recipes plot (raw column names are unreadable on a slide)
    "global__dloop__cellpos_rate__raw__rate": "D-loop formation (fraction of cells)",
    "global__dloop__cellpos_rate__raw__logit": "D-loop formation (logit)",
    "global__dloop__time_microhomology__event__median": "time to first microhomology (sim steps)",
    "hom__dloop__time_microhomology__event__median": "time to microhomology, hom (sim steps)",
    "global__dloop__cellpos_frac_hom__cond_dloop__rate": "fraction of D-loops on true donor",
    "global__dloop__count__per_cell__mean": "D-loop load (mean per cell)",
    "global__recomb__cellpos_rate__raw__rate": "recombination (fraction of cells)",
    "global__recomb__cellpos_rate__raw__logit": "recombination (logit)",
}


def _lab(name: str) -> str:
    return LABELS.get(name, name)


def _short(name: str, n: int = 42) -> str:
    return name if len(name) <= n else name[:n - 1] + "…"


def _ml(name: str) -> str:
    """Axis label for a metric: the friendly name if we have one, else the (shortened) column."""
    return LABELS.get(name, _short(name, 34))


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _edges(centers: np.ndarray, log: bool) -> np.ndarray:
    """Cell boundaries around sorted grid centres, so a log-spaced grid is drawn true to
    scale (and iso-ratio lines come out straight on log-log axes)."""
    c = np.asarray(centers, float)
    if c.size == 1:
        w = c[0] * 0.5 if log else 0.5
        return np.array([c[0] - w, c[0] + w])
    t = np.log10(c) if log else c
    mids = 0.5 * (t[:-1] + t[1:])
    lo, hi = t[0] - (mids[0] - t[0]), t[-1] + (t[-1] - mids[-1])
    e = np.concatenate([[lo], mids, [hi]])
    return 10 ** e if log else e


def _robust(z: np.ndarray, q=(2, 98)):
    v = z[np.isfinite(z)]
    if v.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(v, q)
    return (float(lo), float(hi)) if hi > lo else (float(v.min()), float(v.max()) + 1e-9)


def _iso_occupancy(ax, thetas: Sequence[float], color="w") -> None:
    """Overlay theta = x/(x+y) = const contours (y = x*(1-theta)/theta). On log-log axes
    these are straight slope-1 lines -- the filament-saturation contours of an on/off pair.
    Each label is anchored where its line sits inside the current axes box (else skipped)."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xs = np.array([x0, x1])
    y_anchor = float(np.sqrt(y0 * y1)) if y0 > 0 else 0.5 * (y0 + y1)   # geo-mean of the y-range
    for th in thetas:
        ax.plot(xs, xs * (1.0 - th) / th, color=color, lw=0.8, ls="--", alpha=0.55, zorder=3)
        x_at = y_anchor * th / (1.0 - th)                              # x where the line hits y_anchor
        if x0 <= x_at <= x1:
            ax.annotate(f"occ={th:g}", (x_at, y_anchor), color=color, fontsize=6,
                        ha="left", va="bottom", alpha=0.9, zorder=3)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)


def heatmap(df: pd.DataFrame, x: str, y: str, metric: str, path, *,
            log_x: bool = True, log_y: bool = True, cmap: str = "viridis",
            center: Optional[float] = None, log_color: bool = False,
            vmin: Optional[float] = None, vmax: Optional[float] = None,
            iso_occupancy: Optional[Sequence[float]] = None,
            mark: Optional[Sequence[tuple]] = None,
            overlays: Optional[Sequence[dict]] = None, agg: str = "median",
            square: bool = True, title: Optional[str] = None) -> Path:
    """One metric over the (x, y) grid. Diverging + `center` for signed metrics; a list of
    theta values in `iso_occupancy` overlays the saturation contours; `mark` = [(x,y,label)].
    Pass vmin/vmax to pin the colour scale (so several maps SHARE one colourbar); square keeps
    the plot box 1:1 regardless of the axis ranges.

    `overlays` = list of point-sets drawn on top, each a dict {x, y, color, label, marker='o',
    filled=True, size, lw}. Draw a filled set AND an open (filled=False) set so coincident
    points stay both visible -- the filled dot sits inside the open ring."""
    F.apply_style()
    g = df[[x, y, metric]].dropna(subset=[x, y])
    piv = g.pivot_table(index=y, columns=x, values=metric, aggfunc=agg).sort_index().sort_index(axis=1)
    xs, ys, Z = piv.columns.values.astype(float), piv.index.values.astype(float), piv.values
    xe, ye = _edges(xs, log_x), _edges(ys, log_y)

    lo, hi = _robust(Z)
    lo = vmin if vmin is not None else lo
    hi = vmax if vmax is not None else hi
    if log_color:
        pos = Z[np.isfinite(Z) & (Z > 0)]
        vlo = vmin if vmin is not None else (max(_robust(Z)[0], float(pos.min())) if pos.size else 1e-9)
        norm = LogNorm(vmin=max(vlo, 1e-12), vmax=max(hi, vlo * 10))
    elif center is not None:
        m = max(abs(lo - center), abs(hi - center)) or 1e-9
        norm = TwoSlopeNorm(vmin=center - m, vcenter=center, vmax=center + m)
    else:
        norm = Normalize(vmin=lo, vmax=hi)

    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    pc = ax.pcolormesh(xe, ye, Z, cmap=cmap, norm=norm, shading="flat")
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    if square:
        ax.set_box_aspect(1)                 # square PLOT box, independent of the data ranges
    if iso_occupancy:
        _iso_occupancy(ax, iso_occupancy)
    for mx, my, mlab in (mark or []):
        ax.scatter([mx], [my], s=90, marker="*", facecolor="#ffffff",
                   edgecolor="k", linewidth=0.9, zorder=5)
        ax.annotate(mlab, (mx, my), textcoords="offset points", xytext=(6, 4),
                    fontsize=6, color="k", zorder=5)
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
    ax.set_title(title or _ml(metric), fontsize=9)
    fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.04)
    return _save(fig, path)


def _resid_rho(dfx: pd.DataFrame, axis: str, metric: str, hue: str, nbins: int = 8):
    """Within bins of `axis`, Spearman rho between (metric - bin median) and log10(hue).
    ~0 => pure ratio/occupancy control; |rho| large => absolute rates (kinetic) matter too."""
    from scipy.stats import spearmanr
    d = dfx[[axis, metric, hue]].dropna()
    if len(d) < 12:
        return float("nan")
    d = d.assign(_b=pd.qcut(d[axis].rank(method="first"), min(nbins, d[axis].nunique()),
                            labels=False, duplicates="drop"))
    d["_res"] = d[metric] - d.groupby("_b")[metric].transform("median")
    h = np.log10(d[hue].clip(lower=1e-12))
    rho, _ = spearmanr(d["_res"], h)
    return float(rho) if np.isfinite(rho) else float("nan")


def collapse(df: pd.DataFrame, metric: str, axis: str, path, *, hue: Optional[str] = None,
             log_hue: bool = True, annotate_resid: bool = True, title: Optional[str] = None) -> Path:
    """metric vs a derived `axis` (e.g. occupancy theta), points coloured by `hue`
    (e.g. turnover). If every point falls on one curve => the sweep depends only on `axis`.
    Colour fanning out at fixed `axis` => a second, orthogonal driver. The annotated
    residual-vs-hue rho puts a number on that."""
    F.apply_style()
    d = df[[axis, metric] + ([hue] if hue else [])].dropna().sort_values(axis)
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    if hue:
        c = np.log10(d[hue].clip(lower=1e-12)) if log_hue else d[hue]
        sc = ax.scatter(d[axis], d[metric], c=c, cmap="plasma", s=16, alpha=0.85)
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(("log10 " if log_hue else "") + _lab(hue), fontsize=7)
    else:
        ax.scatter(d[axis], d[metric], s=16, color=F.PALETTE["dlc"], alpha=0.85)
    # binned median trend = the candidate single collapse curve
    b = pd.qcut(d[axis].rank(method="first"), min(12, d[axis].nunique()),
                labels=False, duplicates="drop")
    tr = d.assign(_b=b).groupby("_b").agg(x=(axis, "median"), y=(metric, "median"))
    ax.plot(tr["x"], tr["y"], "-", color=F.PALETTE["wt"], lw=1.6, zorder=4, label="binned median")
    ax.set_xlabel(_lab(axis))
    ax.set_ylabel(_ml(metric))
    sub = ""
    if hue and annotate_resid:
        rho = _resid_rho(d, axis, metric, hue)
        sub = f"   residual↔{hue} ρ={rho:+.2f}" if np.isfinite(rho) else ""
    ax.set_title((title or f"{_short(metric,28)} vs {axis}") + sub, fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="best")
    return _save(fig, path)


def _nondominated(x: np.ndarray, y: np.ndarray, maximize=(True, True)) -> np.ndarray:
    """Boolean mask of the Pareto-optimal points (front) for the two objectives."""
    sx = x if maximize[0] else -x
    sy = y if maximize[1] else -y
    order = np.lexsort((-sy, -sx))          # sort by sx desc, then sy desc
    mask = np.zeros(len(x), dtype=bool)
    best = -np.inf
    for i in order:
        if sy[i] >= best - 1e-12:
            mask[i] = True
            best = max(best, sy[i])
    return mask


def tradeoff(df: pd.DataFrame, mx: str, my: str, path, *, color: Optional[str] = None,
             log_color: bool = True, maximize=(True, True), front: bool = True,
             ref: Optional[tuple] = None, title: Optional[str] = None) -> Path:
    """metric-x vs metric-y, one dot per sim, coloured by a parameter. The non-dominated
    frontier is the achievable envelope of the trade-off; `ref` = (mx, my, label) marks a
    reference sim (e.g. the WT-fitting parameter set)."""
    F.apply_style()
    cols = [mx, my] + ([color] if color else [])
    d = df[cols].dropna()
    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    if color:
        c = np.log10(d[color].clip(lower=1e-12)) if log_color else d[color]
        sc = ax.scatter(d[mx], d[my], c=c, cmap="viridis", s=20, alpha=0.85)
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(("log10 " if log_color else "") + _lab(color), fontsize=7)
    else:
        ax.scatter(d[mx], d[my], s=20, color=F.PALETTE["dlc"], alpha=0.85)
    if front and len(d) > 2:
        m = _nondominated(d[mx].to_numpy(), d[my].to_numpy(), maximize)
        f = d[m].sort_values(mx)
        ax.plot(f[mx], f[my], "-", color=F.PALETTE["good"], lw=1.6, zorder=4, label="Pareto front")
        ax.legend(frameon=False, fontsize=7, loc="best")
    if ref is not None:
        rx, ry, rlab = ref
        ax.scatter([rx], [ry], s=130, marker="*", facecolor="#ffffff",
                   edgecolor="k", linewidth=1.0, zorder=6)
        ax.annotate(rlab, (rx, ry), textcoords="offset points", xytext=(7, 5),
                    fontsize=7, zorder=6)
    ax.set_xlabel(_ml(mx))
    ax.set_ylabel(_ml(my))
    ax.set_title(title or f"{_short(mx,20)}  vs  {_short(my,20)}", fontsize=9)
    return _save(fig, path)


def slice_1d(df: pd.DataFrame, x: str, metric: str, hue: str, path, *,
             log_x: bool = True, n_levels: Optional[int] = None, max_legend: int = 8,
             agg: str = "median", title: Optional[str] = None) -> Path:
    """metric vs x, one line per level of `hue` (a set of heatmap rows). Reads the same grid
    as heatmap() but as curves -- better when the shape along x is the point (e.g. saturation).

    n_levels=None draws EVERY level (all 24 koff1 by default); pass an int to thin to a few.
    <= max_legend levels get a discrete legend; more get a continuous colourbar (the full fan
    of curves, no spaghetti legend). Rate params (LOG_PARAMS) get a log colour/legend scale."""
    import sherpa.utils as utils
    F.apply_style()
    d = df[[x, hue, metric]].dropna()
    levels = np.sort(d[hue].unique())
    if n_levels and len(levels) > n_levels:
        levels = levels[np.linspace(0, len(levels) - 1, n_levels).round().astype(int)]
    log_hue = (hue in utils.LOG_PARAMS) and float(levels.min()) > 0
    cmap = plt.get_cmap("viridis")
    use_bar = len(levels) > max_legend
    norm = (LogNorm(levels.min(), levels.max()) if log_hue
            else Normalize(levels.min(), levels.max())) if use_bar else None

    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    style = "-" if use_bar else "-o"                 # markers only when few curves
    for i, lv in enumerate(levels):
        s = (d[d[hue] == lv].groupby(x)[metric].agg(agg)).sort_index()
        color = cmap(norm(lv)) if use_bar else cmap(i / max(1, len(levels) - 1))
        ax.plot(s.index, s.values, style, ms=3, lw=1.1, color=color,
                label=None if use_bar else f"{lv:.2g}")
    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(_lab(x))
    ax.set_ylabel(_ml(metric))
    ax.set_title(title or f"{_short(metric,28)} vs {x}", fontsize=9)
    if use_bar:
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(_lab(hue), fontsize=7)
    else:
        ax.legend(frameon=False, fontsize=6, ncol=2, title=_lab(hue), title_fontsize=6)
    return _save(fig, path)
