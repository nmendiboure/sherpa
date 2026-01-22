"""
rf_importance_simple.py — Random-Forest importance without caching/metadata
==========================================================================
- Train one RandomForestRegressor per metric (no persistence).
- Compute feature importance (permutation or impurity).
- Optional diagnostics: PDP grids (1D + 2D) and SHAP summaries.
- Export a single TSV aggregation table.
- Optional heatmaps of relative importance across metrics.

Notes
-----
- SHAP is optional. If missing, SHAP plots are skipped.
- Avoid nested parallelism: parallelize across metrics OR within RF trees.
"""

from __future__ import annotations

# ============================================================================
# Stdlib
# ============================================================================
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from joblib import Parallel, delayed
from matplotlib.colors import PowerNorm
from matplotlib.ticker import FuncFormatter
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.inspection import partial_dependence
from sklearn.metrics import mean_squared_error, r2_score

# Avoid hidden oversubscription (RF + BLAS)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")


# ============================================================================
# Parallel plan helper
# ============================================================================

def make_parallel_plan(
    n_threads: int,
    parallel_mode: str | Literal["across", "within", "auto"] = "across",
    *,
    perm_share: float = 0.0,
) -> Dict[str, int]:
    """
    Return a safe (metrics_n_jobs, rf_n_jobs, perm_n_jobs) allocation.

    - "across": parallelize across metrics; each RF is single-threaded.
    - "within": one metric at a time; each RF uses many threads.
    - "auto"  : "across" if n_threads >= 4 else "within".

    We avoid nested parallelism.
    """
    n_threads = max(1, int(n_threads))

    if parallel_mode == "auto":
        parallel_mode = "across" if n_threads >= 4 else "within"

    if parallel_mode == "across":
        metrics_n = n_threads
        rf_n = 1
        perm_n = max(1, int(round(perm_share * n_threads))) if perm_share > 0 else 1
    elif parallel_mode == "within":
        metrics_n = 1
        rf_n = n_threads
        perm_n = max(1, min(4, int(round(perm_share * n_threads)))) if perm_share > 0 else 1
    else:  # pragma: no cover
        raise ValueError("parallel_mode must be 'across', 'within', or 'auto'")

    return {"metrics_n_jobs": metrics_n, "rf_n_jobs": rf_n, "perm_n_jobs": perm_n}


# ============================================================================
# Aggregation helpers
# ============================================================================

def _rf_aggregate_to_families(
    df_rf: pd.DataFrame,
    m2f: Dict[str, str],
    *,
    normalize_within_family: bool = True,
) -> pd.DataFrame:
    """
    Aggregate RF importance table (metric,param,importance_rel,...) to families.

    Output keeps the SAME schema as df_rf, but replaces 'metric' by the family name.
    We average importance_mean/std/rel across metrics inside each family.

    Important:
    - importance_rel is re-normalized within each family if normalize_within_family=True
      so values sum to 1 across params for a given family (nice for heatmaps).
    """

    df = df_rf.copy()
    df["family"] = df["metric"].map(m2f)
    df = df.dropna(subset=["family"])

    # Columns to average if present
    cols_mean = [c for c in ["importance_mean", "importance_std", "importance_rel", "r2_score", "rmse"] if c in df.columns]

    fam = (
        df.groupby(["family", "param"], as_index=False)[cols_mean]
          .mean()
    )

    # Normalize within family on importance_rel (recommended)
    if "importance_rel" in fam.columns and normalize_within_family:
        fam["importance_rel"] = fam.groupby("family")["importance_rel"].transform(
            lambda x: x / (float(x.sum()) + 1e-12)
        )

    # Rank per family using importance_rel if available else importance_mean
    rank_base = "importance_rel" if "importance_rel" in fam.columns else "importance_mean"
    fam["importance_rank"] = fam.groupby("family")[rank_base].rank(
        ascending=False, method="min"
    ).astype(int)

    # keep column name "metric" for plotting code compatibility
    fam = fam.rename(columns={"family": "metric"})
    fam = fam.sort_values(["metric", "importance_rank", "param"], ascending=[True, True, True])
    return fam


# ============================================================================
# Sanitization / preprocessing helpers
# ============================================================================


def _build_X(
    df: pd.DataFrame,
    param_cols: List[str],
    *,
    log_params: Optional[Sequence[str]] = None,
    log_base: float = 10.0,
    log_eps: float = 1e-12,
) -> pd.DataFrame:
    X = df[param_cols].copy()

    log_params = set(log_params or [])
    for p in param_cols:
        if p in log_params:
            # log on strictly positive
            x = X[p].astype(float).to_numpy()
            x = np.clip(x, log_eps, None)
            if log_base == 10.0:
                X[p] = np.log10(x)
            else:
                X[p] = np.log(x) / np.log(log_base)

    return X

# ============================================================================
# Plotting helpers
# ============================================================================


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

    - Bottom axis: all selected log_features (shared) in linear space (10**x) with log xscale.
    - Top axes: grouped non-log features (no interpolation). Each group gets its own twiny axis.
    - Any non-log feature not listed in discrete_groups gets its own top axis automatically.

    Aesthetics:
    - Solid lines, color-coded.
    - Markers only on non-log curves (helps readability for discrete/semi-discrete grids).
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
    fig, ax = plt.subplots(figsize=(8.6, 7.2), dpi=350)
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


def _plot_shap_summary(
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


def _plot_importance_heatmap(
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


def _plot_rank_heatmap(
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

# ============================================================================
# Model params + fitting
# ============================================================================

@dataclass
class RFParams:
    n_estimators: int = 300
    max_depth: Optional[int] = None
    min_samples_leaf: int = 5
    max_features: float | str = "log2"
    random_state: int = 42
    n_jobs: int = 1


def _fit_rf(X: pd.DataFrame, y: np.ndarray, params: RFParams) -> RandomForestRegressor:
    model = RandomForestRegressor(
        n_estimators=params.n_estimators,
        max_depth=params.max_depth,
        min_samples_leaf=params.min_samples_leaf,
        max_features=params.max_features,
        n_jobs=params.n_jobs,
        random_state=params.random_state,
    )
    model.fit(X, y)
    return model


# ============================================================================
# Per-metric runner
# ============================================================================

def _run_one_metric(
    metric: str,
    df: pd.DataFrame,
    param_cols: List[str],
    X_full: pd.DataFrame,
    out_dir: Path,
    params: RFParams,
    importance_method: Literal["permutation", "impurity"],
    log_params: Optional[Sequence[str]],
    top_k: int,
    perm_n_jobs: int,
    n_repeats: int,
    plot_shap: bool,
    plot_pdp: bool,
    shap_sample: Optional[int],
    plot_format: str = "png"
) -> Tuple[List[Dict[str, Any]], Optional[pd.Series]]:
    # Drop rows with missing y or missing X
    dfx = df.dropna(subset=[metric] + param_cols)
    if dfx.empty:
        return [], None

    X = X_full.loc[dfx.index]
    y = dfx[metric].to_numpy(dtype=float)

    model = _fit_rf(X, y, params)

    # In-sample diagnostics (quick sanity checks)
    yhat = model.predict(X)
    r2 = float(r2_score(y, yhat))
    rmse = float(np.sqrt(mean_squared_error(y, yhat)))

    # Importance
    if importance_method == "permutation":
        perm = permutation_importance(
            model,
            X,
            y,
            n_repeats=int(n_repeats),
            random_state=int(params.random_state),
            n_jobs=int(perm_n_jobs),
        )
        imps = pd.Series(perm.importances_mean, index=param_cols)
        imps_std = pd.Series(perm.importances_std, index=param_cols)
    elif importance_method == "impurity":
        imps = pd.Series(model.feature_importances_, index=param_cols)
        imps_std = pd.Series(np.zeros_like(imps.values), index=param_cols)
    else:  # pragma: no cover
        raise ValueError("importance_method must be 'permutation' or 'impurity'")

    total = float(imps.sum()) + 1e-12
    order = imps.sort_values(ascending=False).index.tolist()

    records: List[Dict[str, Any]] = []
    for p in param_cols:
        records.append(
            {
                "metric": metric,
                "param": p,
                "importance_mean": float(imps[p]),
                "importance_std": float(imps_std[p]),
                "importance_rel": float(imps[p]) / total,
                "importance_rank": int(order.index(p) + 1),
                "r2_score": r2,
                "rmse": rmse,
            }
        )

    # Plots
    plots_dir = out_dir / "plots"
    pdp_dir = plots_dir / "pdp_grids"
    shap_dir = plots_dir / "shap_summaries"
    pdp_dir.mkdir(parents=True, exist_ok=True)
    shap_dir.mkdir(parents=True, exist_ok=True)

    if plot_pdp:
        # ranked features from RF
        top_1d = list(order[:top_k])
        top_2d = list(order[: top_k])  # keep 2D small for readability

        # If your PDP function expects log10-stored feature names, use the *column names* from X
        log_feats = list(log_params) if log_params is not None else None

        plot_pdp_1d_overlay(
            model=model,
            X=X,
            metric=metric,
            outpath=pdp_dir / f"pdp_1d_{metric}.{plot_format}",
            ranked_features=top_1d,
            top_k=top_k,
            log_features=list(log_params) if log_params is not None else None,
            grid_resolution=80,
            discrete_groups=[
                ["rad54_footprint", "mismatch_gap"],
                ["n_rdh54", "n_rad54"],
            ],
            title=f"Partial dependence – {metric}"
        )

        plot_pdp_2d_grid(
            model=model,
            X=X,
            metric=metric,
            outpath=pdp_dir / f"pdp_2d_{metric}.{plot_format}",
            top_features=top_2d,
            top_k=len(top_2d),
            log_features=log_feats,
            max_pairs=6,
            ncols=3,
            grid_resolution=60,
            title=f"2D partial dependence – {metric}",
        )
    if plot_shap:
        _plot_shap_summary(
            model,
            X,
            metric,
            shap_dir / f"shap_{metric}.{plot_format}",
            shap_sample
        )

    return records, imps


# ============================================================================
# Public API
# ============================================================================

def rf_importance_aggr(
    df: pd.DataFrame,
    param_cols: List[str],
    output_dir: Union[str, Path],
    *,
    name: str = "rf_importance",

    # Metrics selection
    metric_cols: Optional[List[str]] = None,
    one_metric: Optional[str] = None,
    metric2fam: Optional[Dict[str, str]] = None,

    # RF knobs
    n_estimators: int = 300,
    max_depth: Optional[int] = None,
    random_state: int = 42,
    min_samples_leaf: int = 5,
    max_features: Union[float, str] = "log2",

    # X preprocessing
    log_params: Optional[Sequence[str]] = None,   # e.g. ["kon","koff1","koff2","kext","kjump","kre"]
    log_base: float = 10.0,
    log_eps: float = 1e-12,

    # What to produce
    plot_shap: bool = True,
    plot_pdp: bool = True,
    plot_heatmap: bool = True,
    plot_format: str = "png",
    top_k_rank: int = 3,
    importance_method: Literal["permutation", "impurity"] = "permutation",
    n_repeats: int = 3,
    shap_sample: Optional[int] = 2000,

    # Parallel controls
    parallel_mode: Optional[Literal["across", "within", "auto"]] = None,
    n_threads: Optional[int] = None,
    metrics_n_jobs: int = 1,
    rf_n_jobs: int = 1,
    perm_n_jobs: int = 1,

    # Flex: forwarded to _run_one_metric
    one_metric_kwargs: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, str]]:
    """
    Train a RF per metric to compute importance (permutation or impurity),
    optionally generate SHAP + PDP plots, and optionally aggregate by metric families.

    Notes
    -----
    - If you use log_params, you should train and plot on the same transformed X (log10).
    - Discrete/categorical parameters should NOT be in log_params.
    - `one_metric_kwargs` is forwarded to `_run_one_metric` to keep this function versatile.
    """
    if df is None or df.empty:
        warnings.warn("[RF] Input DataFrame is empty.")
        return None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = df.copy()

    # --------------------------
    # Resolve metrics list
    # --------------------------
    if metric_cols is None:
        # auto-detect metrics as: everything not in params and not obvious IDs
        banned = set(param_cols) | {"uid", "cell_id"}
        metric_cols = [c for c in df.columns if c not in banned]

    if one_metric is not None:
        metric_cols = [one_metric]

    # Keep only columns that exist
    param_cols_exist = [c for c in param_cols if c in df.columns]
    metric_cols_exist = [c for c in (metric_cols or []) if c in df.columns]

    if not param_cols_exist:
        warnings.warn("[RF] None of the requested param_cols exist in df.")
        return None
    if not metric_cols_exist:
        warnings.warn("[RF] None of the requested metric_cols exist in df.")
        return None

    keep_cols = list(dict.fromkeys(param_cols_exist + metric_cols_exist))
    df = df[keep_cols].copy()

    # --------------------------
    # Build X (log + optional scaling)
    # --------------------------
    X = _build_X(
        df=df,
        param_cols=param_cols_exist,
        log_params=list(log_params) if log_params is not None else None,
        log_base=float(log_base),
        log_eps=float(log_eps),
    )

    # --------------------------
    # Parallel plan
    # --------------------------
    if parallel_mode is not None and n_threads is not None:
        plan = make_parallel_plan(n_threads=int(n_threads), parallel_mode=parallel_mode)
        metrics_n = int(plan["metrics_n_jobs"])
        rf_n = int(plan["rf_n_jobs"])
        perm_n = int(plan["perm_n_jobs"])
    else:
        metrics_n, rf_n, perm_n = int(metrics_n_jobs), int(rf_n_jobs), int(perm_n_jobs)

    # --------------------------
    # RF config
    # --------------------------
    rf_params = RFParams(
        n_estimators=int(n_estimators),
        max_depth=max_depth,
        min_samples_leaf=int(min_samples_leaf),
        max_features=max_features,
        random_state=int(random_state),
        n_jobs=int(rf_n),
    )

    # Forwarded kwargs to _run_one_metric (lets you inject log_params into PDP formatting, etc.)
    om_kwargs = dict(one_metric_kwargs or {})
    # Safety: never allow duplicate log_params injection
    om_kwargs.pop("log_params", None)

    # --------------------------
    # Build tasks
    # --------------------------
    tasks = [
        delayed(_run_one_metric)(
            metric=m,
            df=df,
            param_cols=param_cols_exist,
            X_full=X,
            out_dir=output_dir,
            params=rf_params,
            log_params=list(log_params) if log_params is not None else None,
            importance_method=importance_method,
            perm_n_jobs=int(perm_n),
            n_repeats=int(n_repeats),
            plot_shap=bool(plot_shap),
            plot_pdp=bool(plot_pdp),
            top_k=top_k_rank,
            shap_sample=shap_sample,
            plot_format=plot_format,
            **om_kwargs,
        )
        for m in metric_cols_exist
    ]

    # # Debug mode (uncomment to run serially)
    # results = [_run_one_metric(
    #     metric=m,
    #     df=df,
    #     param_cols=param_cols,
    #     X_full=X,
    #     out_dir=output_dir,
    #     params=rf_params,
    #     importance_method=importance_method,
    #     perm_n_jobs=int(perm_n),
    #     n_repeats=int(n_repeats),
    #     plot_shap=bool(plot_shap),
    #     plot_pdp=bool(plot_pdp),
    #     shap_sample=shap_sample,
    #     top_k=top_k_rank,
    # ) for m in metric_cols]

    results = Parallel(n_jobs=max(1, metrics_n))(tasks)

    # results is expected: List[Tuple[List[Dict[str, Any]], Any]]
    all_records: List[Dict[str, Any]] = []
    for recs, _meta in results:
        if recs:
            all_records.extend(recs)

    if not all_records:
        print(f"[RF] No valid results for '{name}'.")
        return None

    # --------------------------
    # Save metric-level importance table
    # --------------------------
    df_rf = pd.DataFrame.from_records(all_records)
    if "metric" not in df_rf.columns or "importance_mean" not in df_rf.columns:
        warnings.warn("[RF] Output records missing required keys (metric / importance_mean).")
        return None

    df_rf.sort_values(["metric", "importance_mean"], ascending=[True, False], inplace=True)

    out_tsv = output_dir / f"{name}.tsv"
    df_rf.to_csv(out_tsv, sep="\t", index=False)

    # --------------------------
    # Optional family aggregation
    # --------------------------
    df_rf_fam = None
    if metric2fam is not None:
        df_rf_fam = _rf_aggregate_to_families(
            df_rf=df_rf,
            m2f=metric2fam,
            normalize_within_family=True,
        )
        fam_out_tsv = output_dir / f"{name}_by_family.tsv"
        df_rf_fam.to_csv(fam_out_tsv, sep="\t", index=False)

    # --------------------------
    # Optional heatmaps
    # --------------------------
    if plot_heatmap:
        _plot_importance_heatmap(
            df_imp=df_rf,
            out_path= output_dir / "plots" / "rf_heatmaps" / f"{name}_importance_rel.{plot_format}",
            title=f"RF importance (relative) — {name}",
        )

        _plot_rank_heatmap(
            df_imp=df_rf,
            out_path= output_dir / "plots" / "rf_heatmaps" / f"{name}_rank_top{top_k_rank}.{plot_format}",
            title=f"RF rank (top {top_k_rank}) — {name}",
            top_k=top_k_rank
        )

        if df_rf_fam is not None and not df_rf_fam.empty:
            _plot_importance_heatmap(
                df_imp=df_rf_fam,
                out_path=output_dir / "plots" / "rf_heatmaps" / f"{name}_by_family_importance_rel.{plot_format}",
                title=f"RF importance (relative) — {name} (by family)",
            )
            _plot_rank_heatmap(
                df_imp=df_rf_fam,
                out_path=output_dir / "plots" / "rf_heatmaps" / f"{name}_by_family_rank_top{top_k_rank}.{plot_format}",
                title=f"RF rank (top {top_k_rank}) — {name} (by family)",
                top_k=top_k_rank
            )

    return {
        "importance_table": str(out_tsv),
        "plots_dir": str(output_dir / "plots"),
    }