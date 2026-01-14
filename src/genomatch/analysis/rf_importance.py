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
import seaborn as sns
import shap
from joblib import Parallel, delayed
from matplotlib.colors import PowerNorm
from matplotlib.ticker import FuncFormatter
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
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
def _sci10(x: float) -> str:
    # x is log10(value)
    val = 10 ** x
    if val == 0 or not np.isfinite(val):
        return ""
    exp = int(np.round(np.log10(val)))
    if np.isclose(val, 10 ** exp):
        return rf"$10^{{{exp}}}$"
    return f"{val:.2g}"


def _apply_log_axis(ax: plt.Axes, which: str = "x") -> None:
    fmt = FuncFormatter(lambda v, pos: _sci10(v))
    if which == "x":
        ax.xaxis.set_major_formatter(fmt)
    elif which == "y":
        ax.yaxis.set_major_formatter(fmt)
    else:
        raise ValueError("which must be 'x' or 'y'")


def _plot_pdp_1d_grid(
    model: Any,
    X: pd.DataFrame,
    features: List[str],
    metric: str,
    outpath: Path,
    *,
    log_params: Optional[Sequence[str]] = None,
) -> None:
    if not features:
        return

    log_params_set = set(log_params or [])

    ncols = 3
    nrows = (len(features) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4.4 * ncols, 3.4 * nrows))
    axes = np.array(axes).ravel()

    PartialDependenceDisplay.from_estimator(
        model,
        X,
        features=features,
        ax=axes[: len(features)],
    )

    for ax, feat in zip(axes[: len(features)], features):
        ax.set_title(f"{metric} ~ {feat}")
        ax.set_xlabel(feat)
        if feat in log_params_set:
            _apply_log_axis(ax, "x")

    for ax in axes[len(features):]:
        ax.set_visible(False)

    fig.suptitle(f"Partial Dependence – {metric}", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def _plot_pdp_2d_grid(
    model: Any,
    X: pd.DataFrame,
    features: List[str],
    metric: str,
    outpath: Path,
    *,
    log_params: Optional[Sequence[str]] = None,
) -> None:
    if len(features) < 2:
        return

    log_params_set = set(log_params or [])

    pairs: List[Tuple[str, str]] = [
        (features[i], features[j])
        for i in range(len(features))
        for j in range(i + 1, len(features))
    ]

    ncols = 3
    nrows = (len(pairs) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5.5 * ncols, 4.5 * nrows))
    axes = np.array(axes).ravel()

    PartialDependenceDisplay.from_estimator(
        model,
        X,
        features=pairs,
        ax=axes[: len(pairs)],
        kind="average",
    )

    for ax, (a, b) in zip(axes[: len(pairs)], pairs):
        ax.set_title(f"{metric} ~ {a} vs {b}")
        ax.set_xlabel(a)
        ax.set_ylabel(b)

        if a in log_params_set:
            _apply_log_axis(ax, "x")
        if b in log_params_set:
            _apply_log_axis(ax, "y")

    for ax in axes[len(pairs):]:
        ax.set_visible(False)

    fig.suptitle(f"2D Partial Dependence – {metric}", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)

def _plot_shap_summary(
        model: Any,
        X: pd.DataFrame,
        metric: str,
        outpath: Path,
        shap_sample: Optional[int]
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
    plt.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def _plot_importance_heatmaps(
        df_rf: pd.DataFrame,
        output_dir: Path,
        name: str,
        *,
        plot_format: str = "pdf",
        groups: Optional[Dict[str, Dict[str, Sequence[str]]]] = None,
        cmap: str = "cividis",
        clip_q: Tuple[float, float] = (0.01, 0.99),

        normalize: str = "none",  # "none" | "row" | "col"
        power_gamma: Optional[float] = 0.5,  # None for linear
        topk: Optional[int] = None,  # e.g. 3 to keep top-3 per row
        annotate_topk: bool = False,
) -> None:
    """
    Make clean RF importance heatmaps (square cells), plus keyword-filtered subsets.

    df_rf must contain: metric, param, importance_rel

    """
    output_dir = Path(output_dir)
    heat_dir = output_dir / "plots" / "rf_heatmaps"
    heat_dir.mkdir(parents=True, exist_ok=True)

    pivot = (
        df_rf.pivot(index="metric", columns="param", values="importance_rel")
        .fillna(0.0)
        .astype(float)
        .sort_index(axis=0)
        .sort_index(axis=1)
    )

    def select_rows(mat: pd.DataFrame, include: Sequence[str], exclude: Sequence[str]) -> pd.DataFrame:
        idx = mat.index.astype(str)

        inc = np.ones(len(idx), dtype=bool)
        for s in include:
            s = str(s).lower()
            inc &= np.array([s in m.lower() for m in idx], dtype=bool)

        exc = np.zeros(len(idx), dtype=bool)
        for s in exclude:
            s = str(s).lower()
            exc |= np.array([s in m.lower() for m in idx], dtype=bool)

        return mat.loc[inc & (~exc), :]

    def draw(
            mat: pd.DataFrame,
            title: str,
            out_path: Path,
            *,
            vmin=None,
            vmax=None,
            norm=None,
            cbar_label: str = "",
            fig_size: tuple[float, float] = (7.0, 7.0),
            y_label_mode: str = "all",  # "all" | "every2" | "auto"
            max_y_labels: int = 18,  # used only if y_label_mode="auto"
    ) -> None:
        if mat.empty:
            return

        fig, ax = plt.subplots(figsize=fig_size)

        sns.heatmap(
            mat,
            ax=ax,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            norm=norm,
            square=False,
            linewidths=0.30,
            linecolor="white",
            cbar_kws={"label": cbar_label, "shrink": 0.85, "pad": 0.02, "aspect": 25},
        )

        # Align ticks to cell centers (critical)
        ax.set_xticks(np.arange(mat.shape[1]) + 0.5)
        ax.set_yticks(np.arange(mat.shape[0]) + 0.5)

        ax.set_xticklabels(mat.columns, rotation=45, ha="right", fontsize=8)

        y_labels = mat.index.astype(str).tolist()
        n_rows = mat.shape[0]

        if y_label_mode == "all":
            keep = np.arange(n_rows)
        elif y_label_mode == "every2":
            keep = np.arange(0, n_rows, 2)
        elif y_label_mode == "auto":
            if n_rows <= max_y_labels:
                keep = np.arange(n_rows)
            else:
                step = int(np.ceil(n_rows / max_y_labels))
                keep = np.arange(0, n_rows, step)
        else:
            raise ValueError("y_label_mode must be 'all', 'every2', or 'auto'")

        ax.set_yticks(keep + 0.5)
        ax.set_yticklabels([y_labels[i] for i in keep], rotation=0, fontsize=8)

        # Force matplotlib to not “helpfully” prune labels
        ax.yaxis.set_major_locator(plt.FixedLocator(keep + 0.5))
        ax.xaxis.set_major_locator(plt.FixedLocator(np.arange(mat.shape[1]) + 0.5))

        ax.set_title(title, fontsize=11, pad=8)
        ax.set_xlabel("")
        ax.set_ylabel("")
        fig.tight_layout()
        fig.savefig(out_path, dpi=400, bbox_inches="tight")
        plt.close(fig)

    def render(mat: pd.DataFrame, tag: str) -> None:
        if mat.empty:
            return

        lo, hi = np.quantile(mat.to_numpy().ravel(), clip_q)
        vmin = float(lo) if np.isfinite(lo) else None
        vmax = float(hi) if np.isfinite(hi) and hi > lo else None

        norm = None
        if power_gamma is not None and vmax is not None and vmax > 0:
            norm = PowerNorm(gamma=float(power_gamma), vmin=max(vmin or 0.0, 0.0), vmax=vmax)

        draw(
            mat,
            title=f"RF importance — {tag}",
            out_path=heat_dir / f"{name}_{tag}.{plot_format}",
            vmin=vmin,
            vmax=vmax,
            norm=norm,
            cbar_label="(importance_rel)",
        )


    # All metrics
    render(pivot, "all")

    # Subsets
    if groups:
        for gname, spec in groups.items():
            sub = select_rows(pivot, spec.get("include", []), spec.get("exclude", []))
            if len(sub) > 0:
                render(sub, gname)



def _plot_rank_heatmaps(
    df_rf: pd.DataFrame,
    output_dir: Path,
    name: str,
    *,
    plot_format: str = "pdf",
    top_k: int = 5,
    groups: Optional[Dict[str, Dict[str, Sequence[str]]]] = None,
) -> None:
    """
    Plot rank-based RF importance heatmaps.

    One global unitmap + optional subgroup unitmaps.
    Colors encode parameter rank per metric.
    """

    output_dir = Path(output_dir)
    heat_dir = output_dir / "plots" / "rf_heatmaps"
    heat_dir.mkdir(parents=True, exist_ok=True)

    # Pivot rank matrix
    pivot = (
        df_rf.pivot(index="metric", columns="param", values="importance_rank")
        .astype(float)
        .sort_index(axis=0)
        .sort_index(axis=1)
    )

    def select_rows(
        mat: pd.DataFrame,
        include: Sequence[str],
        exclude: Sequence[str],
    ) -> pd.DataFrame:
        idx = mat.index.astype(str)

        inc = np.ones(len(idx), dtype=bool)
        for s in include:
            s = str(s).lower()
            inc &= np.array([s in m.lower() for m in idx])

        exc = np.zeros(len(idx), dtype=bool)
        for s in exclude:
            s = str(s).lower()
            exc |= np.array([s in m.lower() for m in idx])

        return mat.loc[inc & (~exc), :]

    def _draw_rank_matrix(
            pivot_rank: pd.DataFrame,
            *,
            title: str,
            out_path: Path,
            top_k: int,
            plot_format: str,
    ) -> None:
        import matplotlib.pyplot as plt

        RANK_COLORS = {
            1: "#f1c40f",
            2: "#3498db",
            3: "#e74c3c",
            4: "#e67e22",
            5: "#9b59b6",
            6: "#1abc9c",
            7: "#34495e",
            8: "#d35400",
        }
        OTHER_COLOR = "#ecf0f1"

        n_rows, n_cols = pivot_rank.shape
        fig_w = 0.45 * n_cols + 4
        fig_h = 0.35 * n_rows + 4

        fig, ax = plt.subplots(figsize=(fig_w, fig_h))

        for i in range(n_rows):
            for j in range(n_cols):
                r = pivot_rank.iat[i, j]
                if np.isfinite(r) and int(r) <= min(top_k, 8):
                    color = RANK_COLORS[int(r)]
                else:
                    color = OTHER_COLOR

                ax.add_patch(
                    plt.Rectangle(
                        (j, i),
                        1,
                        1,
                        facecolor=color,
                        edgecolor="white",
                        linewidth=0.5,
                    )
                )

        ax.set_xlim(0, n_cols)
        ax.set_ylim(0, n_rows)
        ax.invert_yaxis()

        ax.set_xticks(np.arange(n_cols) + 0.5)
        ax.set_yticks(np.arange(n_rows) + 0.5)
        ax.set_xticklabels(pivot_rank.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(pivot_rank.index, fontsize=8)

        ax.set_title(title, fontsize=12)
        ax.set_xlabel("")
        ax.set_ylabel("")

        # Legend
        handles = []
        labels = []
        for k in range(1, min(top_k, 8) + 1):
            handles.append(
                plt.Line2D([0], [0], marker="s", color="none",
                           markerfacecolor=RANK_COLORS[k], markersize=10)
            )
            labels.append(f"Rank {k}")

        handles.append(
            plt.Line2D([0], [0], marker="s", color="none",
                       markerfacecolor=OTHER_COLOR, markersize=10)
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
        fig.savefig(out_path, dpi=400, bbox_inches="tight")
        plt.close(fig)

    # ---- Global unitmap
    _draw_rank_matrix(
        pivot_rank=pivot,
        title=f"RF importance rank (top {top_k})",
        out_path=heat_dir / f"{name}_rank_top{top_k}.{plot_format}",
        top_k=top_k,
        plot_format=plot_format,
    )

    # ---- Grouped unitmaps
    if groups:
        for gname, spec in groups.items():
            sub = select_rows(
                pivot,
                include=spec.get("include", []),
                exclude=spec.get("exclude", []),
            )
            if sub.empty:
                continue

            _draw_rank_matrix(
                pivot_rank=sub,
                title=f"RF importance rank – {gname} (top {top_k})",
                out_path=heat_dir / f"{name}_rank_top{top_k}_{gname}.{plot_format}",
                top_k=top_k,
                plot_format=plot_format,
            )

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
    perm_n_jobs: int,
    n_repeats: int,
    plot_shap: bool,
    plot_pdp: bool,
    pdp_top_k: Optional[int],
    shap_sample: Optional[int],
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

    if plot_pdp and pdp_top_k and pdp_top_k > 0:
        top_1d = order[: int(pdp_top_k)]
        top_2d = order[: min(4, len(order))]  # limit for readability
        _plot_pdp_1d_grid(model, X, top_1d, metric, pdp_dir / f"pdp_1d_{metric}.png", log_params=log_params)
        _plot_pdp_2d_grid(model, X, top_2d, metric, pdp_dir / f"pdp_2d_{metric}.png", log_params=log_params)

    if plot_shap:
        _plot_shap_summary(model, X, metric, shap_dir / f"shap_{metric}.png", shap_sample)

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
    importance_method: Literal["permutation", "impurity"] = "permutation",
    n_repeats: int = 3,
    shap_sample: Optional[int] = 2000,
    pdp_top_k: Optional[int] = 8,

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
            pdp_top_k=pdp_top_k,
            shap_sample=shap_sample,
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
    #     pdp_top_k=pdp_top_k,
    #     shap_sample=shap_sample,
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
        groups_metrics = {
            "dloop":  {"include": ["dloop"], "exclude": []},
            "recomb": {"include": ["recomb"], "exclude": []},
            "lys2":   {"include": ["lys2"], "exclude": []},
        }

        _plot_importance_heatmaps(
            df_rf=df_rf,
            output_dir=output_dir,
            name=name,
            plot_format=plot_format,
            cmap="cividis",
            groups=groups_metrics,
            power_gamma=0.5,
            annotate_topk=False,
            normalize="row",
        )

        _plot_rank_heatmaps(
            df_rf=df_rf,
            output_dir=output_dir,
            name=name,
            plot_format=plot_format,
            top_k=3,
            groups=groups_metrics,
        )

        if df_rf_fam is not None and not df_rf_fam.empty:
            _plot_importance_heatmaps(
                df_rf=df_rf_fam,
                output_dir=output_dir,
                name=f"{name}_by_family",
                plot_format=plot_format,
                cmap="cividis",
                power_gamma=0.5,
                annotate_topk=False,
                normalize="row",
            )

            _plot_rank_heatmaps(
                df_rf=df_rf_fam,
                output_dir=output_dir,
                name=f"{name}_by_family",
                plot_format=plot_format,
                top_k=3,
            )

    return {
        "importance_table": str(out_tsv),
        "plots_dir": str(output_dir / "plots"),
    }