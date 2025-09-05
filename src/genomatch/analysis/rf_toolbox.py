from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import shap

from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler, MinMaxScaler

import genomatch.utils as utils

# =============================================================================
# Parallel plan helper
# =============================================================================

def make_parallel_plan(
    n_threads: int,
    parallel_mode: Literal["across", "within", "auto"] = "across",
    *,
    # fine‑tuning
    perm_share: float = 0.0,
) -> Dict[str, int]:
    """Return a safe (metrics_n_jobs, rf_n_jobs, perm_n_jobs) allocation.

    Parameters
    ----------
    n_threads : int
        Total threads you can spend.
    parallel_mode : {"across", "within", "auto"}
        - "across": parallelize across metrics; each RF single‑threaded.
        - "within": train one metric at a time; trees use all threads.
        - "auto"  : uses "across" if n_threads >= 4 and metrics expected > 4
                     else "within".
    perm_share : float, default=0.0
        Fraction of threads dedicated to permutation importance. If 0, keep it
        single‑threaded to avoid overlap. If in (0,1], use ceil(share*threads).

    Notes
    -----
    We avoid nested parallelism by design. Use either across OR within.
    """
    n_threads = max(1, int(n_threads))

    if parallel_mode == "auto":
        # Conservative default: prefer across when you likely have many metrics
        parallel_mode = "across" if n_threads >= 4 else "within"

    if parallel_mode == "across":
        metrics_n = n_threads
        rf_n = 1
        perm_n = max(1, int(round(perm_share * n_threads))) if perm_share > 0 else 1
    elif parallel_mode == "within":
        metrics_n = 1
        rf_n = n_threads
        # Permutation importance can be multi‑threaded too; keep small
        perm_n = max(1, min(4, int(round(perm_share * n_threads)))) if perm_share > 0 else 1
    else:  # pragma: no cover
        raise ValueError("parallel_mode must be 'across', 'within', or 'auto'")

    return {
        "metrics_n_jobs": metrics_n,
        "rf_n_jobs": rf_n,
        "perm_n_jobs": perm_n,
    }

# Helpful: cap implicit BLAS/OpenMP to prevent hidden oversubscription.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

# =============================================================================
# Plotting helpers
# =============================================================================

def _plot_pdp_grid(
    model: Any,
    X: pd.DataFrame,
    features: List[str],
    metric_name: str,
    outpath: Path,
) -> None:
    if not features:
        return
    ncols = 3
    nrows = (len(features) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4.4 * ncols, 3.4 * nrows))
    axes = axes.flatten()
    PartialDependenceDisplay.from_estimator(model, X, features=features, ax=axes[: len(features)])
    for ax, feat in zip(axes, features):
        ax.set_title(f"{metric_name} ~ {feat}")
    for ax in axes[len(features):]:
        ax.set_visible(False)
    fig.suptitle(f"Partial Dependence – {metric_name}", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def _plot_shap_summary(
    model: Any,
    X: pd.DataFrame,
    metric_name: str,
    outpath: Path,
    shap_sample: Optional[int],
) -> None:
    if shap is None:
        warnings.warn("shap is unavailable; skipping SHAP plots.")
        return
    X_for_shap = X
    if shap_sample and shap_sample > 0 and len(X) > shap_sample:
        X_for_shap = X.sample(shap_sample, random_state=42)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_for_shap)
    fig = plt.figure()
    shap.summary_plot(shap_values, X_for_shap, show=False)
    plt.title(f"SHAP summary – {metric_name}")
    fig.tight_layout()
    plt.savefig(outpath, bbox_inches="tight")
    plt.close(fig)

# =============================================================================
# Core fitters
# =============================================================================

@dataclass
class RFParams:
    n_estimators: int = 300
    max_depth: Optional[int] = None
    min_samples_leaf: int = 5
    max_features_clf: float | str = "sqrt"
    max_features_reg: float | str = "log2"
    random_state: int = 42
    n_jobs: int = 1  # threads per forest


def _fit_rf_regressor(X, y, params: RFParams) -> RandomForestRegressor:
    rf = RandomForestRegressor(
        n_estimators=params.n_estimators,
        max_depth=params.max_depth,
        min_samples_leaf=params.min_samples_leaf,
        max_features=params.max_features_reg,
        n_jobs=params.n_jobs,
        random_state=params.random_state,
    )
    rf.fit(X, y)
    return rf


def _fit_rf_classifier(X, y, params: RFParams) -> RandomForestClassifier:
    clf = RandomForestClassifier(
        n_estimators=params.n_estimators,
        max_depth=params.max_depth,
        min_samples_leaf=params.min_samples_leaf,
        max_features=params.max_features_clf,
        n_jobs=params.n_jobs,
        random_state=params.random_state,
        class_weight="balanced",
    )
    clf.fit(X, y)
    return clf

# =============================================================================
# Per‑metric RF importance runner
# =============================================================================


def _run_one_metric(
    metric: str,
    df: pd.DataFrame,
    param_cols: List[str],
    X_full: pd.DataFrame,
    out_dir: Path,
    params: RFParams,
    importance_method: Literal["permutation", "impurity"],
    perm_n_jobs: int,
    n_repeats: int,
    plot_shap: bool,
    plot_pdp: bool,
    pdp_top_k: Optional[int],
    shap_sample: Optional[int],
) -> Tuple[List[Dict[str, Any]], Optional[pd.Series]]:
    dfx = df.dropna(subset=[metric] + param_cols)
    if dfx.empty:
        return [], None
    X = X_full.loc[dfx.index]
    y = dfx[metric].to_numpy()

    model = _fit_rf_regressor(X, y, params)
    yhat = model.predict(X)
    r2 = r2_score(y, yhat)
    rmse = float(np.sqrt(mean_squared_error(y, yhat)))

    # Importance
    if importance_method == "permutation":
        result = permutation_importance(
            model, X, y,
            n_repeats=n_repeats,
            random_state=params.random_state,
            n_jobs=int(perm_n_jobs),
        )
        imps = pd.Series(result.importances_mean, index=param_cols)
        imps_std = pd.Series(result.importances_std, index=param_cols)
    elif importance_method == "impurity":
        imps = pd.Series(model.feature_importances_, index=param_cols)
        imps_std = pd.Series(np.zeros_like(imps.values), index=param_cols)
    else:  # pragma: no cover
        raise ValueError("importance_method must be 'permutation' or 'impurity'")

    total = imps.sum() + 1e-12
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
                "importance_rank": order.index(p) + 1,
                "r2_score": float(r2),
                "rmse": float(rmse),
            }
        )

    # Optional plots
    plots_dir = out_dir / "plots"
    pdp_dir = plots_dir / "pdp_grids"
    shap_dir = plots_dir / "shap_summaries"
    pdp_dir.mkdir(parents=True, exist_ok=True)
    shap_dir.mkdir(parents=True, exist_ok=True)
    if plot_pdp and pdp_top_k and pdp_top_k > 0:
        top_feats = order[:pdp_top_k]
        _plot_pdp_grid(model, X, top_feats, metric, pdp_dir / f"pdp_{metric}.png")
    if plot_shap:
        _plot_shap_summary(model, X, metric, shap_dir / f"shap_{metric}.png", shap_sample)

    return records, imps


def rf_importance_aggr(
    df: pd.DataFrame,
    param_cols: List[str],
    output_dir: Path,
    name: str = "rf_importance",
    metric_cols: Optional[List[str]] = None,
    n_estimators: int = 300,
    max_depth: Optional[int] = None,
    random_state: int = 42,
    scale_inputs: bool = False,
    min_samples: int = 100,
    min_samples_leaf: int = 5,
    max_features: float | str = "log2",
    plot_shap: bool = True,
    plot_pdp: bool = True,
    plot_heatmap: bool = True,
    plot_format: str = "png",
    importance_method: Literal["permutation", "impurity"] = "permutation",
    n_repeats: int = 3,
    shap_sample: Optional[int] = 2000,
    pdp_top_k: Optional[int] = 8,
    # Parallel controls (pick either plan or explicit)
    parallel_mode: Optional[Literal["across", "within", "auto"]] = None,
    n_threads: Optional[int] = None,
    metrics_n_jobs: int = 1,   # across‑metrics
    rf_n_jobs: int = 1,        # threads per forest (RFParams)
    perm_n_jobs: int = 1,      # threads for permutation_importance
) -> Optional[Dict[str, str]]:
    """Train one RF per metric and aggregate importances + plots.

    Parallelism
    -----------
    If `parallel_mode` and `n_threads` are given, a safe plan is computed via
    :func:`make_parallel_plan`. Otherwise the explicit `metrics_n_jobs`,
    `rf_n_jobs`, and `perm_n_jobs` are used as provided.
    """
    df = df.copy()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Auto‑detect metrics if not provided
    if metric_cols is None:
        metric_cols = [c for c in df.columns if c not in param_cols and c not in ("uid", "cell_id")]

    # Restrict/validate columns
    keep_cols = [c for c in param_cols + metric_cols if c in df.columns]
    if not keep_cols:
        warnings.warn("No overlap between provided columns and DataFrame.")
        return None
    df = df[keep_cols].copy()

    # Optional scaling for inputs
    X = df[param_cols].copy()
    if scale_inputs:
        X = pd.DataFrame(StandardScaler().fit_transform(X), columns=param_cols, index=df.index)

    # Plan threads if requested
    if parallel_mode is not None and n_threads is not None:
        plan = make_parallel_plan(n_threads=n_threads, parallel_mode=parallel_mode)
        metrics_n = plan["metrics_n_jobs"]
        rf_n = plan["rf_n_jobs"]
        perm_n = plan["perm_n_jobs"]
    else:
        metrics_n, rf_n, perm_n = int(metrics_n_jobs), int(rf_n_jobs), int(perm_n_jobs)

    rf_params = RFParams(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features_reg=max_features,
        random_state=random_state,
        n_jobs=rf_n,
    )

    # Dispatch across metrics (process‑based default backend to avoid thread thrash)
    tasks = [
        delayed(_run_one_metric)(
            metric=m,
            df=df,
            param_cols=param_cols,
            X_full=X,
            out_dir=output_dir,
            params=rf_params,
            importance_method=importance_method,
            perm_n_jobs=perm_n,
            n_repeats=n_repeats,
            plot_shap=plot_shap,
            plot_pdp=plot_pdp,
            pdp_top_k=pdp_top_k,
            shap_sample=shap_sample,
        )
        for m in metric_cols
    ]

    results = Parallel(n_jobs=metrics_n)(tasks)

    # Collect
    all_records: List[Dict[str, Any]] = []
    for recs, _ in results:
        all_records.extend(recs)

    if not all_records:
        print(f"[RF] No valid data for {name}.")
        return None

    df_rf = pd.DataFrame.from_records(all_records)
    df_rf.sort_values(["metric", "importance_mean"], ascending=[True, False], inplace=True)

    out_tsv = output_dir / f"{name}.tsv"
    df_rf.to_csv(out_tsv, sep="\t", index=False)

    # Heatmaps (optional)
    if plot_heatmap:
        try:
            import seaborn as sns  # local import to keep dependency flexible
            heat_dir = output_dir / "plots" / "heatmaps"
            heat_dir.mkdir(parents=True, exist_ok=True)
            pivot = df_rf.pivot(index="metric", columns="param", values="importance_rel").fillna(0)
            for log in (False, True):
                fig, ax = plt.subplots(figsize=(10, 12))
                data = np.log10(pivot + 1e-6) if log else pivot
                sns.heatmap(
                    data, cmap="viridis", linewidths=0.5, linecolor="white",
                    cbar_kws={"label": "log10(importance_rel)" if log else "importance_rel"}, ax=ax,
                )
                ax.set_title("Random Forest Importance" + (" (log scale)" if log else ""))
                ax.tick_params(axis="x", rotation=90)
                ax.tick_params(axis="y", rotation=0)
                fig.tight_layout()
                fig.savefig(heat_dir / f"{name}_{'log10' if log else 'linear'}.{plot_format}", bbox_inches="tight")
                plt.close(fig)
        except Exception as e:
            warnings.warn(f"Heatmap plotting skipped: {e}")

    return {"importance_table": str(out_tsv), "plots_dir": str(output_dir / 'plots')}

# =============================================================================
# Surrogate (shared for DLC / DLE)
# =============================================================================

def surrogate_suggest(
    df_fit: pd.DataFrame,
    param_cols: List[str],
    *,
    n_candidates: int = 100_000,
    n_estimators: int = 200,
    max_depth: Optional[int] = None,
    min_samples_leaf: int = 5,
    max_features_clf: float | str = "sqrt",
    max_features_reg: float | str = "log2",
    n_keep: int = 50,
    class_target: str = "n_pass",
    class_threshold: int = 5,
    prob_min: float = 0.6,
    random_state: int = 42,
    diversity_min_dist: float = 0.15,
    exploit_ratio: float = 0.7,
    jitter_std: float = 0.04,
    pad_range: float = 0.05,
    acq_k: float = 0.75,
    target_col: str = "score_total",
    fallback_cols: str | List[str] = "score_sum",
    rf_n_jobs: int = 1,
) -> pd.DataFrame:
    """Two-head surrogate with grid-cast:
       - CAST features before training/scoring,
       - DF_PARAMS ranges,
       - exploit/explore generation,
       - diversity via _pick_diverse in [0,1]^d.
    """

    rng = np.random.default_rng(random_state)
    rng_exploit = np.random.default_rng(random_state + 1)
    rng_explore = np.random.default_rng(random_state + 2)

    # ----- target column (lower = better) -----
    tgt = target_col if target_col in df_fit.columns else None
    if tgt is None:
        if isinstance(fallback_cols, str) and fallback_cols in df_fit.columns:
            tgt = fallback_cols
        elif isinstance(fallback_cols, list):
            for c in fallback_cols:
                if c in df_fit.columns:
                    tgt = c
                    break
    if tgt is None:
        raise ValueError("No target column found for surrogate.")

    # ----- features/labels, CAST BEFORE ANYTHING -----
    X = df_fit[param_cols].copy()
    X = utils.cast_param_types(X)  # snap + clamp + dtype
    y_real = df_fit[tgt].astype(float).to_numpy()
    npass = df_fit[class_target].astype(float).to_numpy()

    # ----- positives definition (robust to rarity) -----
    pos = npass >= float(class_threshold)
    if np.mean(pos) < 0.10:
        thr_auto = np.quantile(npass, 0.75)
        pos = npass >= thr_auto
    good = pos.astype(bool)

    # ----- scaler on CASTED X -----
    scaler = MinMaxScaler()
    X01 = pd.DataFrame(scaler.fit_transform(X), columns=param_cols, index=X.index)

    # ----- RF hyperparams -----
    rf_params = RFParams(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features_clf=max_features_clf,
        max_features_reg=max_features_reg,
        random_state=random_state,
        n_jobs=int(rf_n_jobs),
    )

    # ----- Classifier (gate) -----
    clf = _fit_rf_classifier(X01, good.astype(int), rf_params)

    # ----- Regressor on log-target within good region -----
    if not np.any(good):
        good = np.ones_like(good, dtype=bool)
    ylog = np.log1p(y_real)
    reg = _fit_rf_regressor(X01.loc[good], ylog[good], rf_params)

    # ----- Ranges (prefer DF_PARAMS; fallback to observed X) -----
    ranges: dict[str, tuple[float, float]] = {}
    for c in param_cols:
        if (c in utils.DF_PARAMS.index
            and pd.notna(utils.DF_PARAMS.loc[c, "min"])
            and pd.notna(utils.DF_PARAMS.loc[c, "max"])):
            lo = float(utils.DF_PARAMS.loc[c, "min"])
            hi = float(utils.DF_PARAMS.loc[c, "max"])
        else:
            lo = float(X[c].min())
            hi = float(X[c].max())
        if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
            m = float(X[c].median()) if np.isfinite(float(X[c].median())) else 0.0
            lo, hi = m - 1.0, m + 1.0
        ranges[c] = (lo, hi)

    # ----- Exploit (jitter around top-k) -----
    n_exploit = int(round(exploit_ratio * n_candidates))
    best_pool_cap = 200
    best_k = min(best_pool_cap, len(df_fit))
    if best_k > 0 and n_exploit > 0:
        top = df_fit.sort_values(tgt, ascending=True).head(best_k)[param_cols].to_numpy(copy=True)
        idx = rng_exploit.integers(0, top.shape[0], size=n_exploit)
        mat_exp = np.empty((n_exploit, len(param_cols)), dtype=float)
        for j, c in enumerate(param_cols):
            lo, hi = ranges[c]; w = hi - lo
            jit = rng_exploit.normal(loc=0.0, scale=jitter_std * w, size=n_exploit)
            mat_exp[:, j] = np.clip(top[idx, j] + jit, lo, hi)
        X_exploit = pd.DataFrame(mat_exp, columns=param_cols)
        X_exploit = utils.cast_param_types(X_exploit)  # grid before scoring
    else:
        X_exploit = pd.DataFrame(columns=param_cols)

    # ----- Explore (uniform with padding) -----
    n_explore = max(0, n_candidates - len(X_exploit))
    if n_explore > 0:
        mat_expl = np.empty((n_explore, len(param_cols)), dtype=float)
        for j, c in enumerate(param_cols):
            lo, hi = ranges[c]; w = hi - lo
            mat_expl[:, j] = rng_explore.uniform(lo - pad_range * w, hi + pad_range * w, size=n_explore)
        X_explore = pd.DataFrame(mat_expl, columns=param_cols)
        X_explore = utils.cast_param_types(X_explore)  # grid before scoring
    else:
        X_explore = pd.DataFrame(columns=param_cols)

    # ----- Combine (ensure order), optional dedup after cast -----
    X_exploit["source"] = "exploit"
    X_explore["source"] = "explore"

    Xcand = pd.concat([X_exploit, X_explore], ignore_index=True)
    Xcand = Xcand.reindex(columns=param_cols)
    if len(Xcand) > n_candidates:
        Xcand = Xcand.iloc[:n_candidates].reset_index(drop=True)
    # Xcand = Xcand.drop_duplicates(ignore_index=True)

    # ----- Score candidates -----
    Xcand01 = pd.DataFrame(scaler.transform(Xcand), columns=param_cols)
    Xcand01_arr = Xcand01.to_numpy()

    prob = clf.predict_proba(Xcand01)[:, 1]

    trees_mu = np.column_stack([t.predict(Xcand01_arr) for t in getattr(reg, 'estimators_', [])])
    if trees_mu.size == 0:
        mu = reg.predict(Xcand01_arr)
        sd = np.zeros_like(mu)
    else:
        mu = trees_mu.mean(axis=1)
        sd = trees_mu.std(axis=1)

    acq = mu - acq_k * sd  # smaller is better (log-space)

    dfc = Xcand.copy()
    dfc["prob_pass"]   = prob
    dfc["pred_log_mu"] = mu
    dfc["pred_log_sd"] = sd
    dfc["acq"]         = acq
    dfc[f"pred_{tgt}"] = np.expm1(mu)
    dfc["source"]      = (["exploit"] * len(X_exploit)) + (["explore"] * len(X_explore))

    # ----- Gate by probability (auto-relax) -----
    thr = float(prob_min)
    sel = pd.DataFrame()
    for _ in range(5):
        sel = dfc[dfc["prob_pass"] >= thr]
        if len(sel) >= max(5, int(0.2 * n_keep)):
            break
        thr *= 0.85
    if sel.empty:
        sel = dfc.nlargest(max(n_keep, 50), columns=["prob_pass"])

    # ----- Diversity picker (sub-function kept) -----
    def _pick_diverse(block: pd.DataFrame, k: int) -> pd.DataFrame:
        if k <= 0 or block.empty:
            return block.iloc[0:0]
        Z = pd.DataFrame(scaler.transform(block[param_cols]), columns=param_cols, index=block.index).to_numpy()
        acq_vals = block["acq"].to_numpy()
        # start with best acq
        start_idx = int(np.argmin(acq_vals))
        picked_pos = [start_idx]
        picked_gidx = [block.index[start_idx]]

        while len(picked_pos) < min(k, len(block)):
            # distances to already picked
            d = np.linalg.norm(Z[:, None, :] - Z[np.array(picked_pos)][None, :, :], axis=2)
            dmin = d.min(axis=1)
            dmin[picked_pos] = -np.inf  # exclude selected
            nxt = int(np.argmax(dmin))
            if np.isfinite(dmin[nxt]) and dmin[nxt] >= diversity_min_dist:
                picked_pos.append(nxt)
                picked_gidx.append(block.index[nxt])
            else:
                break

        return block.loc[picked_gidx]

    keep_exploit = int(round(exploit_ratio * n_keep))
    keep_explore = n_keep - keep_exploit

    sel_exploit = _pick_diverse(sel[sel["source"] == "exploit"], keep_exploit)
    sel_explore = _pick_diverse(sel[sel["source"] == "explore"], keep_explore)

    out = pd.concat([sel_exploit, sel_explore], ignore_index=True)

    # ----- Top-up if short -----
    if len(out) < n_keep:
        remaining = sel.drop(out.index, errors="ignore")
        if not remaining.empty:
            need = n_keep - len(out)
            extra = _pick_diverse(remaining.sort_values("acq", ascending=True), need)
            out = pd.concat([out, extra], ignore_index=True)

    # ----- Final sort for readability -----
    out.sort_values(["acq", "prob_pass", f"pred_{tgt}"], ascending=[True, False, True], inplace=True)

    helpful = [f"pred_{tgt}", "prob_pass", "acq", "pred_log_mu", "pred_log_sd", "source"]
    cols = helpful + [c for c in out.columns if c not in helpful]
    return out.head(n_keep)[cols]
