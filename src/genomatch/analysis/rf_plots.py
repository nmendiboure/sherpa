import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import PowerNorm
from matplotlib.ticker import FuncFormatter
from sklearn.inspection import partial_dependence, PartialDependenceDisplay

try:
    import shap
except ImportError:
    shap = None

# ============================================================================
# Plotting helpers for Random Forest model analysis:
# - SHAP summary plots
# - PDP 1D overlays with multiple X axes
# - PDP 2D grids
# - RF importance heatmaps (continuous and rank-based)
# ============================================================================


def plot_shap_pdp_overlay(
    *,
    model: Any,
    X: pd.DataFrame,
    metric: str,
    outpath: str | Path,
    ranked_features: Sequence[str],
    top_k: int = 3,
    shap_sample: Optional[int] = 2000,
    log_features: Optional[Sequence[str]] = None,          # columns stored as log10 in X
    grid_resolution: int = 80,
    min_unique: int = 2,
    discrete_groups: Optional[List[List[str]]] = None,
    title: Optional[str] = None,
    dpi: int = 350,
) -> None:
    """
    One single figure (publication-friendly, sober):
    - Top: SHAP beeswarm restricted to top_k features
    - Bottom: PDP overlay restricted to the same features (multi-axes with twiny)
    - Manual layout control (no tight_layout / constrained_layout)
    - Suppresses the known SHAP tight_layout warning spam
    """
    if shap is None:
        warnings.warn("shap is unavailable; skipping SHAP+PDP combined plot.")
        return

    # ---- suppress only SHAP's harmless tight_layout warning spam
    warnings.filterwarnings(
        "ignore",
        message=r".*Axes that are not compatible with tight_layout.*",
        category=UserWarning,
    )

    log_set = set(log_features or [])
    if discrete_groups is None:
        discrete_groups = []

    # ---- pick top_k plottable features
    selected: List[str] = []
    for f in ranked_features:
        if len(selected) >= int(top_k):
            break
        if f not in X.columns:
            continue
        s = X[f].replace([np.inf, -np.inf], np.nan).dropna()
        if s.empty:
            continue
        if int(s.nunique(dropna=True)) < int(min_unique):
            continue
        selected.append(f)

    if not selected:
        return

    # ---- SHAP subset
    X_for = X
    if shap_sample and shap_sample > 0 and len(X) > int(shap_sample):
        X_for = X.sample(int(shap_sample), random_state=42)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_for)
    if isinstance(shap_values, list):
        shap_values = shap_values[1] if len(shap_values) >= 2 else shap_values[0]

    sel_idx = [int(X_for.columns.get_loc(c)) for c in selected]
    shap_sel = np.asarray(shap_values)[:, sel_idx]
    X_shap = X_for.loc[:, selected]

    # ---- PDP compute once
    pdp: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for f in selected:
        res = partial_dependence(
            model,
            X=X,
            features=[f],
            kind="average",
            grid_resolution=int(grid_resolution),
        )
        xg = np.asarray(res["grid_values"][0], dtype=float)
        yg = np.asarray(res["average"][0], dtype=float)

        o = np.argsort(xg)
        xg, yg = xg[o], yg[o]
        m = np.isfinite(xg) & np.isfinite(yg)
        xg, yg = xg[m], yg[m]
        if xg.size >= 2:
            pdp[f] = (xg, yg)

    selected = [f for f in selected if f in pdp]
    if not selected:
        return

    log_feats = [f for f in selected if f in log_set]
    nonlog_feats = [f for f in selected if f not in log_set]

    # build non-log axis groups
    groups: List[List[str]] = []
    used = set()
    for g in discrete_groups:
        g2 = [f for f in g if f in nonlog_feats and f in pdp]
        if g2:
            groups.append(g2)
            used.update(g2)
    for f in nonlog_feats:
        if f not in used:
            groups.append([f])

    # ---- Figure: 2 panels, manual spacing (robust with SHAP + twiny)
    fig = plt.figure(figsize=(8.8, 9.2), dpi=int(dpi))
    gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[1.0, 1.30])

    ax_shap = fig.add_subplot(gs[0, 0])
    ax_pdp = fig.add_subplot(gs[1, 0])

    # -----------------------
    # Panel A: SHAP beeswarm
    # -----------------------
    plt.sca(ax_shap)
    shap.summary_plot(
        shap_sel,
        X_shap,
        show=False,
        plot_size=None,
        max_display=len(selected),
        color_bar=True,
    )

    # -----------------------
    # Panel B: PDP overlay
    # -----------------------
    ax = ax_pdp
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.18, linewidth=1.0)
    ax.grid(False, axis="x")
    ax.set_ylabel("Partial dependence")
    ax.set_title("")  # no local title
    ax.tick_params(axis="both", labelsize=9)

    cmap = plt.get_cmap("tab10")
    color_map = {f: cmap(i % 10) for i, f in enumerate(selected)}
    handles, labels = [], []

    # bottom axis: log features
    if log_feats:
        ax.set_xscale("log")
        ax.set_xlabel(" | ".join(log_feats) + " (log scale)")
        xmin, xmax = np.inf, -np.inf
        for f in log_feats:
            xg, yg = pdp[f]
            x_plot = 10 ** xg
            xmin = min(xmin, float(np.min(x_plot)))
            xmax = max(xmax, float(np.max(x_plot)))
            h, = ax.plot(
                x_plot, yg,
                lw=2.4, alpha=0.85,
                color=color_map[f],
                marker="o", markersize=4.0, markeredgewidth=0.0,
            )
            handles.append(h); labels.append(f)
        if np.isfinite(xmin) and np.isfinite(xmax) and xmin > 0 and xmax > xmin:
            ax.set_xlim(xmin, xmax)
    else:
        ax.set_xlabel("")

    # top axes: discrete/non-log features
    top_pad = 0.10
    group_idx = 0
    for g in groups:
        tax = ax.twiny()
        tax.spines["top"].set_position(("axes", 1.0 + top_pad * group_idx))
        group_idx += 1

        tax.spines["right"].set_visible(False)
        tax.spines["left"].set_visible(False)
        tax.spines["bottom"].set_visible(False)
        tax.grid(False)
        tax.tick_params(axis="x", which="both", length=3, pad=2, labelsize=9)

        axis_label = g[0] if len(g) == 1 else " | ".join(g)

        gmin, gmax = np.inf, -np.inf
        ticks_set = set()
        for f in g:
            xg, _ = pdp[f]
            gmin = min(gmin, float(np.min(xg)))
            gmax = max(gmax, float(np.max(xg)))
            for v in np.unique(xg):
                if np.isfinite(v):
                    ticks_set.add(float(v))

        if not (np.isfinite(gmin) and np.isfinite(gmax) and gmax > gmin):
            continue

        tax.set_xlim(gmin, gmax)

        ticks = np.array(sorted(ticks_set), dtype=float)
        if ticks.size <= 10:
            tax.set_xticks(ticks)
        else:
            idx = np.linspace(0, ticks.size - 1, 10).round().astype(int)
            tax.set_xticks(ticks[np.unique(idx)])

        tax.set_xlabel(axis_label, labelpad=6)

        for f in g:
            xg, yg = pdp[f]
            h, = tax.plot(
                xg, yg,
                lw=2.4, alpha=0.85,
                color=color_map[f],
                marker="o", markersize=4.0, markeredgewidth=0.0,
            )
            handles.append(h); labels.append(f)

    # legend unique
    seen = set()
    h2, l2 = [], []
    for h, l in zip(handles, labels):
        if l in seen:
            continue
        seen.add(l)
        h2.append(h); l2.append(l)

    ax.legend(
        h2, l2,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        title="Features",
        title_fontsize=10,
    )

    # -----------------------
    # Global title + manual layout
    # -----------------------
    if title is None:
        title = f"SHAP and partial dependence – {metric}"

    fig.suptitle(title, fontsize=13, y=0.965)

    # Manual layout (stable with SHAP + twiny + colorbar + external legend)
    fig.subplots_adjust(
        left=0.20,
        right=0.80,
        top=0.92,
        bottom=0.10,
        hspace=0.42,
    )

    # NOTE: avoid bbox_inches="tight" (it can mess with twiny + external legend)
    fig.savefig(outpath, dpi=int(dpi))
    plt.close(fig)



def plot_pdp_1d_overlay(
    *,
    model: Any,
    X: pd.DataFrame,
    metric: str,
    outpath: str | Path,
    ranked_features: Sequence[str],
    top_k: int = 6,
    log_features: Optional[Sequence[str]] = None,          # columns stored as log10 in X
    grid_resolution: int = 80,
    min_unique: int = 2,
    discrete_groups: Optional[List[List[str]]] = None,      # e.g. [["rad54_footprint","mismatch_gap"], ["n_rdh54","n_rad54"]]
    title: Optional[str] = None,
) -> None:
    """
    1D PDP overlay with multiple X axes:
    """

    outpath = Path(outpath)
    outpath.parent.mkdir(parents=True, exist_ok=True)

    log_set = set(log_features or [])

    # Default groups if none provided
    if discrete_groups is None:
        discrete_groups = []

    # -----------------------------
    # Select top_k plottable features
    # -----------------------------
    selected: List[str] = []
    for f in ranked_features:
        if len(selected) >= int(top_k):
            break
        if f not in X.columns:
            print(f"[PDP1D] drop {f}: missing from X.columns")
            continue
        s = X[f].replace([np.inf, -np.inf], np.nan).dropna()
        if s.empty:
            print(f"[PDP1D] drop {f}: all NaN/inf")
            continue
        if int(s.nunique(dropna=True)) < int(min_unique):
            print(f"[PDP1D] drop {f}: too few unique values (n_unique={int(s.nunique())})")
            continue
        selected.append(f)

    if not selected:
        return

    # -----------------------------
    # Compute PDPs once
    # -----------------------------
    pdp: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for f in selected:
        res = partial_dependence(
            model,
            X=X,
            features=[f],
            kind="average",
            grid_resolution=int(grid_resolution),
        )
        xg = np.asarray(res["grid_values"][0], dtype=float)
        yg = np.asarray(res["average"][0], dtype=float)

        o = np.argsort(xg)
        xg, yg = xg[o], yg[o]

        m = np.isfinite(xg) & np.isfinite(yg)
        xg, yg = xg[m], yg[m]
        if xg.size < 2:
            print(f"[PDP1D] drop {f}: PDP returned <2 finite points")
            continue

        pdp[f] = (xg, yg)

    selected = [f for f in selected if f in pdp]
    if not selected:
        return

    # Split
    log_feats = [f for f in selected if f in log_set]
    nonlog_feats = [f for f in selected if f not in log_set]

    # -----------------------------
    # Build group list for non-log axes
    # - keep only features we actually have
    # - add missing non-log features as singleton axes
    # -----------------------------
    groups: List[List[str]] = []
    used = set()

    for g in discrete_groups:
        g2 = [f for f in g if f in nonlog_feats and f in pdp]
        if g2:
            groups.append(g2)
            used.update(g2)

    for f in nonlog_feats:
        if f not in used:
            groups.append([f])
            used.add(f)

    # -----------------------------
    # Figure style: more square
    # -----------------------------
    fig, ax = plt.subplots(figsize=(14, 12), dpi=300)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", alpha=0.18, linewidth=1.0)
    ax.grid(False, axis="x")

    ax.set_ylabel("Partial dependence")
    ax.set_title(title if title is not None else f"Partial dependence – {metric}", pad=14)

    cmap = plt.get_cmap("tab10")
    color_map = {f: cmap(i % 10) for i, f in enumerate(selected)}

    handles, labels = [], []

    # -----------------------------
    # Bottom axis: log features (shared)
    # -----------------------------
    if log_feats:
        ax.set_xscale("log")
        ax.set_xlabel(" | ".join([f for f in log_feats]) + " (log scale)")

        xmin, xmax = np.inf, -np.inf
        for f in log_feats:
            xg, yg = pdp[f]
            x_plot = 10 ** xg  # xg is log10-space

            xmin = min(xmin, float(np.min(x_plot)))
            xmax = max(xmax, float(np.max(x_plot)))

            h, = ax.plot(
                x_plot,
                yg,
                lw=2.6,
                alpha=0.80,
                color=color_map[f],
                solid_capstyle="round",
                marker="o",
                markersize=5,
                markeredgewidth=0.0,
            )
            handles.append(h)
            labels.append(f)

        if np.isfinite(xmin) and np.isfinite(xmax) and xmin > 0 and xmax > xmin:
            ax.set_xlim(xmin, xmax)
    else:
        ax.set_xlabel("")

    # -----------------------------
    # Top axes: grouped non-log features
    # -----------------------------
    top_pad = 0.105
    group_idx = 0

    for g in groups:
        if not g:
            continue

        tax = ax.twiny()
        tax.spines["top"].set_position(("axes", 1.0 + top_pad * group_idx))
        group_idx += 1

        tax.spines["right"].set_visible(False)
        tax.spines["left"].set_visible(False)
        tax.spines["bottom"].set_visible(False)
        tax.grid(False)
        tax.tick_params(axis="x", which="both", length=3, pad=2)

        # axis label rule
        if len(g) == 1:
            axis_label = g[0]
        else:
            axis_label = " | ".join(g)

        # range + ticks from UNION of grids (no interpolation)
        gmin, gmax = np.inf, -np.inf
        ticks_set = set()

        for f in g:
            xg, _ = pdp[f]
            gmin = min(gmin, float(np.min(xg)))
            gmax = max(gmax, float(np.max(xg)))
            for v in np.unique(xg):
                if np.isfinite(v):
                    ticks_set.add(float(v))

        if not (np.isfinite(gmin) and np.isfinite(gmax) and gmax > gmin):
            continue

        tax.set_xlim(gmin, gmax)

        ticks = np.array(sorted(ticks_set), dtype=float)
        if ticks.size <= 10:
            tax.set_xticks(ticks)
        else:
            idx = np.linspace(0, ticks.size - 1, 10).round().astype(int)
            tax.set_xticks(ticks[np.unique(idx)])

        tax.set_xlabel(axis_label, labelpad=6)

        # plot curves on this axis (markers on discrete/non-log)
        for f in g:
            xg, yg = pdp[f]
            h, = tax.plot(
                xg,
                yg,
                lw=2.6,
                alpha=0.80,
                color=color_map[f],
                solid_capstyle="round",
                marker="o",
                markersize=5,
                markeredgewidth=0.0,
            )
            handles.append(h)
            labels.append(f)

    # -----------------------------
    # Legend
    # -----------------------------
    seen = set()
    h2, l2 = [], []
    for h, l in zip(handles, labels):
        if l in seen:
            continue
        seen.add(l)
        h2.append(h)
        l2.append(l)

    ax.legend(
        h2,
        l2,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
    )

    fig.tight_layout()
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def plot_pdp_1d_grid(
    *,
    model: Any,
    X: pd.DataFrame,
    features: Sequence[str],
    metric: str,
    outpath: str | Path,
    log_features: Optional[str] = None,  # features stored as log10(value) in X
    ncols: int = 3,
    subplot_w: float = 4.4,
    subplot_h: float = 3.4,
    suptitle: Optional[str] = None,
    dpi: int = 180,
) -> None:
    """
    Plot a grid of 1D partial dependence plots (PDP) for a list of features.
    """
    if not features:
        return

    outpath = Path(outpath)
    outpath.parent.mkdir(parents=True, exist_ok=True)

    log_set = set(log_features or [])

    def _sci10_from_log10(x_log10: float) -> str:
        """Format a log10-space value as 10^{exp} if it's a power of 10, else compact float."""
        if not np.isfinite(x_log10):
            return ""
        val = 10.0 ** float(x_log10)
        if val == 0.0 or not np.isfinite(val):
            return ""

        exp = int(np.round(np.log10(val)))
        if np.isclose(val, 10.0 ** exp):
            return rf"$10^{{{exp}}}$"
        return f"{val:.2g}"

    def _apply_log10_ticklabels(ax: plt.Axes, which: str = "x") -> None:
        fmt = FuncFormatter(lambda v, pos: _sci10_from_log10(v))
        if which == "x":
            ax.xaxis.set_major_formatter(fmt)
        elif which == "y":
            ax.yaxis.set_major_formatter(fmt)
        else:
            raise ValueError("which must be 'x' or 'y'")

    ncols = max(1, int(ncols))
    nrows = (len(features) + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(subplot_w * ncols, subplot_h * nrows),
        dpi=dpi,
    )
    axes = np.array(axes).ravel()

    PartialDependenceDisplay.from_estimator(
        model,
        X,
        features=list(features),
        ax=axes[: len(features)],
    )

    for ax, feat in zip(axes[: len(features)], features):
        ax.set_title(f"{metric} ~ {feat}")
        ax.set_xlabel(str(feat))
        if feat in log_set:
            _apply_log10_ticklabels(ax, "x")

    for ax in axes[len(features) :]:
        ax.set_visible(False)

    fig.suptitle(suptitle or f"Partial Dependence – {metric}", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def plot_pdp_2d_grid(
    *,
    model: Any,
    X: pd.DataFrame,
    metric: str,
    outpath: str | Path,
    top_features: Sequence[str],
    top_k: int = 6,
    log_features: Optional[Sequence[str]] = None,   # features stored as log10 in X
    max_pairs: int = 6,
    ncols: int = 3,
    grid_resolution: int = 60,
    title: Optional[str] = None,
) -> None:
    """
    Publication-ready 2D PDP grid for one metric.

    - Plots up to max_pairs among top_k features (all i<j pairs, truncated).
    - Uses sklearn PartialDependenceDisplay for nice contour/heat.
    - If log10-stored features are used, axes are displayed in linear (10**x) and set to log scale.
    """
    outpath = Path(outpath)
    outpath.parent.mkdir(parents=True, exist_ok=True)

    log_set = set(log_features or [])

    feats = [f for f in top_features if f in X.columns][:top_k]
    if len(feats) < 2:
        return

    pairs: List[Tuple[str, str]] = []
    for i in range(len(feats)):
        for j in range(i + 1, len(feats)):
            pairs.append((feats[i], feats[j]))
    pairs = pairs[:max_pairs]
    if not pairs:
        return

    nrows = int(np.ceil(len(pairs) / ncols))
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5.2 * ncols, 4.5 * nrows), dpi=350)
    axes = np.array(axes).ravel()

    # Plot PDPs
    PartialDependenceDisplay.from_estimator(
        model,
        X,
        features=pairs,
        ax=axes[: len(pairs)],
        kind="average",
        grid_resolution=int(grid_resolution),
    )

    # Formatter: ticks are in log10-space, label them in linear space.
    def log10_to_linear_label(v: float, _pos: int) -> str:
        if not np.isfinite(v):
            return ""
        lin = 10 ** v
        # nice-ish labels: powers of ten as 10^k, otherwise 1e-3 style
        if lin <= 0:
            return ""
        exp = np.log10(lin)
        if np.isclose(exp, np.round(exp), atol=1e-8):
            return rf"$10^{{{int(np.round(exp))}}}$"
        # fallback: compact scientific notation
        return f"{lin:.2g}"

    fmt_log = FuncFormatter(log10_to_linear_label)

    for ax, (a, b) in zip(axes[: len(pairs)], pairs):
        ax.set_title(f"{a} × {b}", pad=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if a in log_set:
            ax.xaxis.set_major_formatter(fmt_log)
        if b in log_set:
            ax.yaxis.set_major_formatter(fmt_log)

    for ax in axes[len(pairs):]:
        ax.set_visible(False)

    fig.suptitle(title if title is not None else f"2D partial dependence – {metric}", fontsize=14, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def plot_shap_summary(
        model: Any,
        X: pd.DataFrame,
        metric: str,
        outpath: Path,
        shap_sample: Optional[int],
        dpi: int = 350,
) -> None:

    if shap is None:
        warnings.warn("shap is unavailable; skipping SHAP plots.")
        return

    X_for = X
    if shap_sample and shap_sample > 0 and len(X) > shap_sample:
        X_for = X.sample(shap_sample, random_state=42)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_for)

    fig = plt.figure()
    shap.summary_plot(shap_values, X_for, show=False)
    plt.title(f"SHAP summary – {metric}")
    fig.tight_layout()
    plt.savefig(outpath, bbox_inches="tight", dpi=dpi,)
    plt.close(fig)


def plot_importance_heatmap(
    df_imp: pd.DataFrame,
    out_path: str | Path,
    *,
    title: str,
    cbar_label: str = "importance_rel (sum=1 per metric)",
    clip_quantiles: Tuple[float, float] = (0.01, 0.99),
    dpi: int = 350,
    grid_color: str = "white",
    grid_lw: float = 0.5,
    gamma: float | None = 0.7,
) -> None:
    """
    Save a continuous RF importance heatmap from df_imp.

    Expects columns: metric, param, importance_rel

    - Uses imshow (continuous colormap + colorbar).
    - Adds a white grid between cells for readability.
    - Clips vmin/vmax using quantiles to avoid one extreme value dominating the scale.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    piv = (
        df_imp.pivot(index="metric", columns="param", values="importance_rel")
        .fillna(0.0)
        .astype(float)
        .sort_index(axis=0)
        .sort_index(axis=1)
    )
    mat = piv.to_numpy()

    flat = mat.ravel()
    lo = float(np.quantile(flat, clip_quantiles[0])) if flat.size else 0.0
    hi = float(np.quantile(flat, clip_quantiles[1])) if flat.size else 1.0
    if not np.isfinite(lo):
        lo = 0.0
    if not np.isfinite(hi) or hi <= lo:
        hi = max(lo + 1e-12, 1e-3)

    n_rows, n_cols = mat.shape
    fig_w = max(6.0, 0.45 * n_cols + 2.8)
    fig_h = max(5.0, 0.28 * n_rows + 2.8)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    norm = None
    if gamma is not None and gamma != 1.0:
        norm = PowerNorm(gamma=gamma, vmin=lo, vmax=hi)

    im = ax.imshow(
        mat,
        aspect="auto",
        interpolation="nearest",
        vmin=None if norm else lo,
        vmax=None if norm else hi,
        norm=norm
    )

    ax.set_title(title, fontsize=12, pad=10)

    ax.set_xticks(np.arange(n_cols))
    ax.set_yticks(np.arange(n_rows))
    ax.set_xticklabels(piv.columns.astype(str).tolist(), rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(piv.index.astype(str).tolist(), fontsize=8)

    # --- white grid between cells (minor ticks + grid)
    ax.set_xticks(np.arange(n_cols + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n_rows + 1) - 0.5, minor=True)
    ax.grid(which="minor", color=grid_color, linewidth=grid_lw)
    ax.tick_params(which="minor", bottom=False, left=False)

    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label(cbar_label, rotation=90)

    ax.set_xlabel("")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_rank_heatmap(
    df_imp: pd.DataFrame,
    out_path: str | Path,
    *,
    title: str,
    top_k: int = 5,
    dpi: int = 400,
    other_color: str = "#ecf0f1",
    rank_colors: Optional[Dict[int, str]] = None,
) -> None:
    """
    Save a categorical rank heatmap ("unitmap") from df_imp.

    Expects columns: metric, param, importance_rank

    - Each cell is a colored square.
    - Colors encode rank 1..top_k, everything else is `other_color`.
    - Uses a legend (no colorbar), because ranks are categorical.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    piv = (
        df_imp.pivot(index="metric", columns="param", values="importance_rank")
        .astype(float)
        .sort_index(axis=0)
        .sort_index(axis=1)
    )
    mat = piv.to_numpy(dtype=float)

    row_labels: List[str] = piv.index.astype(str).tolist()
    col_labels: List[str] = piv.columns.astype(str).tolist()

    if rank_colors is None:
        rank_colors = {
            1: "#f1c40f",  # yellow
            2: "#3498db",  # blue
            3: "#e74c3c",  # red
            4: "#e67e22",  # orange
            5: "#9b59b6",  # purple
            6: "#1abc9c",  # teal
            7: "#34495e",  # dark
            8: "#d35400",  # burnt orange
        }

    n_rows, n_cols = mat.shape
    fig_w = max(8.0, 0.45 * n_cols + 4.0)
    fig_h = max(6.0, 0.35 * n_rows + 3.0)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    max_draw_rank = min(top_k, max(rank_colors.keys(), default=top_k))

    for i in range(n_rows):
        for j in range(n_cols):
            r = mat[i, j]
            if np.isfinite(r):
                rr = int(r)
                if 1 <= rr <= max_draw_rank and rr <= top_k:
                    color = rank_colors.get(rr, other_color)
                else:
                    color = other_color
            else:
                color = other_color

            ax.add_patch(
                plt.Rectangle(
                    (j, i),
                    1.0,
                    1.0,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.5,
                )
            )

    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()

    ax.set_xticks(np.arange(n_cols) + 0.5)
    ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(row_labels, fontsize=8)

    ax.set_title(title, fontsize=12, pad=10)
    ax.set_xlabel("")
    ax.set_ylabel("")

    # Legend
    handles, labels = [], []
    for k in range(1, min(top_k, max_draw_rank) + 1):
        handles.append(
            plt.Line2D([0], [0], marker="s", color="none",
                       markerfacecolor=rank_colors[k], markersize=10)
        )
        labels.append(f"Rank {k}")

    handles.append(
        plt.Line2D([0], [0], marker="s", color="none",
                   markerfacecolor=other_color, markersize=10)
    )
    labels.append(f"> Rank {top_k}")

    ax.legend(
        handles,
        labels,
        title="RF rank",
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=False,
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)