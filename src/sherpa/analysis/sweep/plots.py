"""The sweep presentation layer: two parameter-agnostic drawers, each one claim, one file.

Every function takes an already-tidy DataFrame (rows = sims) plus column NAMES and draws;
no batch knowledge, no metric math. That is what makes them reusable across sweeps -- the
same heatmap() draws kon/koff1 today and any other rate pair tomorrow.

  heatmap    a metric over a 2-parameter grid (log axes for rate params)
  slice_1d   a metric vs one parameter, one line per level of the other (a heatmap row)
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LogNorm, TwoSlopeNorm

import sherpa.utils as utils
from sherpa.analysis.pipeline import figures as F

# friendly axis labels for the usual suspects; anything else falls back to the raw name
LABELS = {
    "r_on": "kon  (r_on, /min)",
    "r_off1": "koff1  (r_off1, /min)",
    # friendly names for the metrics the recipe plots (raw column names are unreadable on a slide)
    "global__dloop__cellpos_rate__raw__rate": "D-loop formation (fraction of cells)",
    "global__dloop__cellpos_rate__raw__logit": "D-loop formation (logit)",
    "global__dloop__time_microhomology__event__median": "time to first microhomology (sim steps)",
    "hom__dloop__time_microhomology__event__median": "time to microhomology, hom (sim steps)",
    "global__dloop__count__per_cell__mean": "D-loop load (mean per cell)",
    "global__recomb__cellpos_rate__raw__rate": "recombination (fraction of cells)",
    "global__recomb__cellpos_rate__raw__logit": "recombination (logit)",
}


def _lab(name: str) -> str:
    """Friendly label for a parameter axis (raw name if we have no mapping)."""
    return LABELS.get(name, name)


def _metric_label(name: str, n: int = 34) -> str:
    """Label for a metric axis/title: friendly name if known, else the shortened column."""
    if name in LABELS:
        return LABELS[name]
    return name if len(name) <= n else name[:n - 1] + "…"


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _edges(centers: np.ndarray, log: bool) -> np.ndarray:
    """Cell boundaries around sorted grid centres, so a log-spaced grid is drawn true to
    scale (each cell straddles its centre)."""
    c = np.asarray(centers, float)
    if c.size == 1:
        w = c[0] * 0.5 if log else 0.5
        return np.array([c[0] - w, c[0] + w])
    t = np.log10(c) if log else c
    mids = 0.5 * (t[:-1] + t[1:])
    lo, hi = t[0] - (mids[0] - t[0]), t[-1] + (t[-1] - mids[-1])
    e = np.concatenate([[lo], mids, [hi]])
    return 10 ** e if log else e


def _robust_range(z: np.ndarray, q=(2, 98)) -> tuple:
    """2nd-98th percentile colour range, so a few outliers do not wash out the map."""
    v = z[np.isfinite(z)]
    if v.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(v, q)
    return (float(lo), float(hi)) if hi > lo else (float(v.min()), float(v.max()) + 1e-9)


def heatmap(df: pd.DataFrame, x: str, y: str, metric: str, path, *,
            log_x: bool = True, log_y: bool = True, cmap: str = "viridis",
            center: Optional[float] = None, log_color: bool = False,
            vmin: Optional[float] = None, vmax: Optional[float] = None,
            overlays: Optional[Sequence[dict]] = None, agg: str = "median",
            square: bool = True, title: Optional[str] = None) -> Path:
    """One metric over the (x, y) grid.

    Diverging colours + `center` for signed metrics (e.g. logit, centred at 0); `log_color`
    for metrics spanning decades. Pass vmin/vmax to pin the colour scale so several maps can
    SHARE one colourbar; `square` keeps the plot box 1:1 regardless of the axis ranges.

    `overlays` = list of point-sets drawn on top, each a dict {x, y, color, label,
    marker='o', filled=True, size, lw}. Draw a filled set AND an open (filled=False) set so
    coincident points stay both visible -- the filled dot sits inside the open ring.
    """
    F.apply_style()
    g = df[[x, y, metric]].dropna(subset=[x, y])
    piv = g.pivot_table(index=y, columns=x, values=metric, aggfunc=agg).sort_index().sort_index(axis=1)
    xs, ys, Z = piv.columns.values.astype(float), piv.index.values.astype(float), piv.values
    xe, ye = _edges(xs, log_x), _edges(ys, log_y)

    lo, hi = _robust_range(Z)
    lo = vmin if vmin is not None else lo
    hi = vmax if vmax is not None else hi
    if log_color:
        pos = Z[np.isfinite(Z) & (Z > 0)]
        vlo = vmin if vmin is not None else (max(lo, float(pos.min())) if pos.size else 1e-9)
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


def slice_1d(df: pd.DataFrame, x: str, metric: str, hue: str, path, *,
             log_x: bool = True, n_levels: Optional[int] = None, max_legend: int = 8,
             agg: str = "median", title: Optional[str] = None) -> Path:
    """metric vs x, one line per level of `hue` (a set of heatmap rows). Reads the same grid
    as heatmap() but as curves -- better when the shape along x is the point (e.g. saturation).

    n_levels=None draws EVERY level of `hue`; pass an int to thin to a few. <= max_legend
    levels get a discrete legend, more get a continuous colourbar (the full fan of curves, no
    spaghetti legend). Rate params (LOG_PARAMS) get a log colour/legend scale.
    """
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
    ax.set_ylabel(_metric_label(metric))
    ax.set_title(title or f"{_metric_label(metric, 28)} vs {x}", fontsize=9)
    if use_bar:
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(_lab(hue), fontsize=7)
    else:
        ax.legend(frameon=False, fontsize=6, ncol=2, title=_lab(hue), title_fontsize=6)
    return _save(fig, path)
