from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler, MinMaxScaler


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
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(4.2 * ncols, 3.4 * nrows))
    axes = axes.flatten()
    PartialDependenceDisplay.from_estimator(model, X, features=features, ax=axes[: len(features)])
    for ax, feat in zip(axes, features):
        ax.set_title(f"{metric_name} ~ {feat}")
    for ax in axes[len(features) :]:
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
    max_features: float | str = "log2"
    random_state: int = 42


def _fit_rf_regressor(
    X: pd.DataFrame,
    y: np.ndarray,
    params: RFParams,
) -> RandomForestRegressor:
    rf = RandomForestRegressor(
        n_estimators=params.n_estimators,
        max_depth=params.max_depth,
        min_samples_leaf=params.min_samples_leaf,
        max_features=params.max_features,
        n_jobs=1,
        random_state=params.random_state,
    )
    rf.fit(X, y)
    return rf


def _fit_rf_classifier(
    X: pd.DataFrame,
    y: np.ndarray,
    params: RFParams,
) -> RandomForestClassifier:
    clf = RandomForestClassifier(
        n_estimators=params.n_estimators,
        max_depth=params.max_depth,
        min_samples_leaf=params.min_samples_leaf,
        max_features=params.max_features,
        n_jobs=1,
        random_state=params.random_state,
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
    importance_method: str,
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
        result = permutation_importance(model, X, y, n_repeats=n_repeats, random_state=params.random_state, n_jobs=1)
        imps = pd.Series(result.importances_mean, index=param_cols)
        imps_std = pd.Series(result.importances_std, index=param_cols)
    elif importance_method == "impurity":
        imps = pd.Series(model.feature_importances_, index=param_cols)
        imps_std = pd.Series(np.zeros_like(imps.values), index=param_cols)
    else:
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
    n_jobs: int = 1,
    random_state: int = 42,
    scale_inputs: bool = False,
    min_samples: int = 100,
    min_samples_leaf: int = 5,
    max_features: float | str = "log2",
    plot_shap: bool = True,
    plot_pdp: bool = True,
    plot_heatmap: bool = True,
    plot_format: str = "png",
    importance_method: str = "permutation",
    n_repeats: int = 3,
    shap_sample: Optional[int] = 2000,
    pdp_top_k: Optional[int] = 8,
    metrics_n_jobs: int = 1,
) -> Optional[Dict[str, str]]:
    """Unified version of your aggregated RF importance runner.
    Mirrors genomatch.analysis.random_forest.random_forest to be drop‑in.
    """
    df = df.copy()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Auto metrics
    if metric_cols is None:
        metric_cols = [c for c in df.columns if c not in param_cols and c not in ("uid", "cell_id")]

    # Restrict to available cols
    df = df[param_cols + metric_cols].copy()

    # Optional scaling
    X = df[param_cols].copy()
    if scale_inputs:
        X = pd.DataFrame(StandardScaler().fit_transform(X), columns=param_cols, index=df.index)

    rf_params = RFParams(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=random_state,
    )

    # Dispatch across metrics
    results = Parallel(n_jobs=metrics_n_jobs, prefer="threads")(  # keep per‑RF n_jobs=1
        [
            delayed(_run_one_metric)(
                metric=m,
                df=df,
                param_cols=param_cols,
                X_full=X,
                out_dir=output_dir,
                params=rf_params,
                importance_method=importance_method,
                n_repeats=n_repeats,
                plot_shap=plot_shap,
                plot_pdp=plot_pdp,
                pdp_top_k=pdp_top_k,
                shap_sample=shap_sample,
            )
            for m in metric_cols
        ]
    )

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

    # Heatmaps
    if plot_heatmap:
        import seaborn as sns  # local import to keep dependency flexible
        heat_dir = output_dir / "plots" / "heatmaps"
        heat_dir.mkdir(parents=True, exist_ok=True)
        pivot = df_rf.pivot(index="metric", columns="param", values="importance_rel").fillna(0)
        for log in (False, True):
            fig, ax = plt.subplots(figsize=(10, 12))
            data = np.log10(pivot + 1e-6) if log else pivot
            sns.heatmap(data, cmap="viridis", linewidths=0.5, linecolor="white",
                        cbar_kws={"label": "log10(importance_rel)" if log else "importance_rel"}, ax=ax)
            ax.set_title("Random Forest Importance" + (" (log scale)" if log else ""))
            ax.tick_params(axis="x", rotation=90)
            ax.tick_params(axis="y", rotation=0)
            fig.tight_layout()
            fig.savefig(heat_dir / f"{name}_{'log10' if log else 'linear'}.{plot_format}", bbox_inches="tight")
            plt.close(fig)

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
    max_features: float | str = "sqrt",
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
) -> pd.DataFrame:
    """Two‑head surrogate: classifier gate + regressor on good region.

    Notes
    -----
    - target_col is minimized; if missing, falls back to fallback_cols.
    - Returns a DataFrame with param columns + helper columns (prob_pass,
      pred_score_sum, acq, _pred_log_mu/_sd, source).
    """
    rng = np.random.default_rng(random_state)
    rng_exploit = np.random.default_rng(random_state + 1)
    rng_explore = np.random.default_rng(random_state + 2)

    # ----- choose target column (lower = better) -----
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

    X = df_fit[param_cols].copy()
    y_real = df_fit[tgt].astype(float).to_numpy()
    npass = df_fit[class_target].astype(int).to_numpy()

    # Positives definition (robust to rarity)
    pos = npass >= int(class_threshold)
    if pos.mean() < 0.10:
        # fallback: top‑25% of class_target values
        thr = np.quantile(df_fit[class_target].astype(float), 0.75)
        pos = df_fit[class_target].astype(float).to_numpy() >= thr

    # Scale features to [0,1]
    scaler = MinMaxScaler()
    X01 = pd.DataFrame(scaler.fit_transform(X), columns=param_cols, index=X.index)

    # Classifier (gate)
    clf = _fit_rf_classifier(X01, pos.astype(int), RFParams(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=random_state,
    ))

    # Regressor on log‑target within good region
    good = pos
    if not np.any(good):
        good = np.ones_like(pos, dtype=bool)
    ylog = np.log1p(df_fit[tgt].astype(float).to_numpy())
    reg = _fit_rf_regressor(X01.loc[good], ylog[good], RFParams(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        random_state=random_state,
    ))

    # Candidate generation -----------------------------------------------------
    ranges = {c: (float(X[c].min()), float(X[c].max())) for c in param_cols}

    def sample_uniform(n: int) -> pd.DataFrame:
        cols = []
        for c in param_cols:
            lo, hi = ranges[c]
            w = hi - lo
            cols.append(rng_explore.uniform(lo - pad_range * w, hi + pad_range * w, size=n))
        return pd.DataFrame(np.column_stack(cols), columns=param_cols)

    nexp = n_candidates // 2
    best_k = min(200, len(df_fit))
    if best_k > 0 and nexp > 0:
        best = df_fit.sort_values(tgt, ascending=True).head(best_k)[param_cols].to_numpy()
        idx = rng_exploit.integers(0, best.shape[0], size=nexp)
        cols = []
        for j, c in enumerate(param_cols):
            lo, hi = ranges[c]
            w = (hi - lo)
            jitter = rng_exploit.normal(0.0, jitter_std, size=nexp) * w
            cols.append(np.clip(best[idx, j] + jitter, lo, hi))
        X_exploit = pd.DataFrame(np.column_stack(cols), columns=param_cols)
    else:
        X_exploit = pd.DataFrame(columns=param_cols)

    X_explore = sample_uniform(n_candidates - len(X_exploit))
    Xcand = pd.concat([X_exploit, X_explore], ignore_index=True)

    # Score candidates ---------------------------------------------------------
    Xcand01 = pd.DataFrame(scaler.transform(Xcand), columns=param_cols)
    Xcand01_arr = Xcand01.to_numpy()

    prob = clf.predict_proba(Xcand01)[:, 1]

    # Predict mean and dispersion from the forest
    trees_mu = np.column_stack([t.predict(Xcand01_arr) for t in reg.estimators_])
    mu = trees_mu.mean(axis=1)
    sd = trees_mu.std(axis=1)
    acq = mu - acq_k * sd  # smaller is better (since we back‑transform)

    dfc = Xcand.copy()
    dfc["prob_pass"] = prob
    dfc["_pred_log_mu"] = mu
    dfc["_pred_log_sd"] = sd
    dfc["acq"] = acq
    dfc[f"pred_{tgt}"] = np.expm1(mu)
    dfc["source"] = ["exploit"] * len(X_exploit) + ["explore"] * len(X_explore)

    # Gate by probability (auto‑relax if needed)
    thr = float(prob_min)
    for _ in range(5):
        sel = dfc[dfc["prob_pass"] >= thr]
        if len(sel) >= max(5, int(0.2 * n_keep)):
            break
        thr *= 0.85  # relax progressively
    if sel.empty:
        sel = dfc.nlargest(max(n_keep, 50), columns=["prob_pass"])  # robust fallback

    # Diversity filter in [0,1]^d
    keep_exploit = int(round(exploit_ratio * n_keep))
    keep_explore = n_keep - keep_exploit

    def _pick_diverse(block: pd.DataFrame, k: int) -> pd.DataFrame:
        if k <= 0 or block.empty:
            return block.iloc[0:0]
        Z = pd.DataFrame(scaler.transform(block[param_cols]), columns=param_cols, index=block.index)
        S = Z.to_numpy()
        keep: List[int] = []
        if len(block) > 0:
            start = int(np.argmin(block["acq"].to_numpy()))
            keep.append(start)
        while len(keep) < min(k, len(block)):
            d = np.linalg.norm(S[:, None, :] - S[keep][None, :, :], axis=2)
            dmin = d.min(axis=1)
            dmin[keep] = -np.inf
            nxt = int(np.argmax(dmin))
            if np.isfinite(dmin[nxt]) and dmin[nxt] >= diversity_min_dist:
                keep.append(nxt)
            else:
                break
        return block.iloc[keep]

    sel_exploit = _pick_diverse(sel[sel["source"] == "exploit"], keep_exploit)
    sel_explore = _pick_diverse(sel[sel["source"] == "explore"], keep_explore)

    out = pd.concat([sel_exploit, sel_explore], ignore_index=True)

    # Top‑up if short
    if len(out) < n_keep:
        remaining = sel.drop(out.index, errors="ignore")
        out = pd.concat([out, _pick_diverse(remaining, n_keep - len(out))], ignore_index=True)

    # Final sort for readability
    out.sort_values(["acq", "prob_pass", f"pred_{tgt}"], ascending=[True, False, True], inplace=True)

    helpful = [f"pred_{tgt}", "prob_pass", "acq", "_pred_log_mu", "_pred_log_sd", "source"]
    cols = helpful + [c for c in out.columns if c not in helpful]
    return out.head(n_keep)[cols]
