from __future__ import annotations

import os
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


# ======================================================================================
# Core helpers
# ======================================================================================

def _robust_scale(y: np.ndarray, mode: str = "p95p05") -> float:
    """Robust scale for normalizing distances."""
    y = y[np.isfinite(y)]
    if y.size < 2:
        return np.nan

    if mode == "ptp":
        return float(np.ptp(y))
    if mode == "iqr":
        q75, q25 = np.percentile(y, [75, 25])
        return float(q75 - q25)
    if mode == "p95p05":
        q95, q05 = np.percentile(y, [95, 5])
        return float(q95 - q05)
    if mode == "std":
        return float(np.std(y, ddof=1))

    raise ValueError(f"Unknown scale mode: {mode}")


def _should_log10(param_name: str, df_params: pd.DataFrame) -> bool:
    """
    Decide whether a parameter should be log10-transformed for binning.
    Rule: continuous rates spanning multiple orders of magnitude or bounded in (0,1].
    """
    if param_name not in df_params.index:
        return False

    typ = str(df_params.loc[param_name, "type"]).lower()
    if typ != "float":
        return False

    pmin = float(df_params.loc[param_name, "min"])
    pmax = float(df_params.loc[param_name, "max"])

    if pmin <= 0:
        return False

    span = pmax / pmin if pmin > 0 else np.inf
    if span >= 50:
        return True
    if pmax <= 1.0:
        return True

    return False

def _aggregate_table_to_family(
    df: pd.DataFrame,
    *,
    metric2fam: Dict[str, str],
    value_col: str,
    normalize_within_family: bool = True,
) -> pd.DataFrame:
    """
    Aggregate a (metric,param,value_col) table to (family,param,value_col).

    - family = metric2fam[metric]
    - value = mean over metrics in the family
    - optional renorm per family (sum over params = 1) to stabilize heatmaps/comparisons
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["metric", "param", value_col])

    needed = {"metric", "param", value_col}
    if not needed.issubset(df.columns):
        raise ValueError(f"Missing columns for family aggregation: {sorted(needed)}")

    out = df.copy()
    out["family"] = out["metric"].map(metric2fam)
    out = out.dropna(subset=["family", "param", value_col])

    fam = (
        out.groupby(["family", "param"], as_index=False)
           .agg(**{value_col: (value_col, "mean")})
    )

    if normalize_within_family:
        fam[value_col] = fam.groupby("family")[value_col].transform(
            lambda x: x / (float(x.sum()) + 1e-12)
        )

    fam["rank"] = fam.groupby("family")[value_col].rank(
        ascending=False, method="min"
    ).astype(int)

    # Keep col name 'metric' for compatibility with the rest of your pipeline (consensus/plots)
    fam = fam.rename(columns={"family": "metric"})
    fam = fam.sort_values(["metric", "rank", "param"], ascending=[True, True, True]).reset_index(drop=True)
    return fam


def _make_groups(
    x: pd.Series,
    param_name: str,
    df_params: pd.DataFrame,
    n_bins: int = 10,
    min_bin_size: int = 30,
    max_levels_as_levels: int = 10,
) -> Tuple[pd.Series, Dict[str, object]]:
    """
    Create grouping labels for a parameter, using DF_PARAMS['cat']:
      - cat == "categorical" -> use raw levels
      - cat == "discrete"    -> if few unique -> raw levels, else quantile bins
      - cat == "continuous"  -> quantile bins (log10 if appropriate)
    Returns:
      labels (aligned to x.index), diagnostics dict.
    """
    s = x.replace([np.inf, -np.inf], np.nan)
    xv = s.dropna().astype(float)

    diag: Dict[str, object] = {
        "cat": str(df_params.loc[param_name, "cat"]) if param_name in df_params.index else "unknown",
        "type": str(df_params.loc[param_name, "type"]) if param_name in df_params.index else "unknown",
        "n_unique": int(xv.nunique()) if xv.size else 0,
        "n_bins_target": int(n_bins),
        "min_bin_size_target": int(min_bin_size),
        "group_mode": "none",
        "n_groups": 0,
        "min_group_size": 0,
        "transform": "none",
    }

    if xv.size == 0:
        diag["group_mode"] = "empty"
        return pd.Series(np.nan, index=x.index), diag

    cat = diag["cat"].lower()

    # categorical: always raw levels
    if cat == "categorical":
        labels = s
        vc = labels.value_counts(dropna=True)
        diag["group_mode"] = "levels"
        diag["n_groups"] = int(vc.size)
        diag["min_group_size"] = int(vc.min()) if vc.size else 0
        return labels, diag

    # for discrete/continuous: if low cardinality, use raw levels (more stable)
    if diag["n_unique"] <= min(max_levels_as_levels, n_bins):
        labels = s
        vc = labels.value_counts(dropna=True)
        diag["group_mode"] = "levels"
        diag["n_groups"] = int(vc.size)
        diag["min_group_size"] = int(vc.min()) if vc.size else 0
        return labels, diag

    # otherwise, quantile bins (optionally log10)
    z = s.astype(float)
    if _should_log10(param_name, df_params):
        z = np.log10(z)
        diag["transform"] = "log10"
    else:
        diag["transform"] = "linear"

    labels = pd.qcut(z, q=n_bins, duplicates="drop")
    vc = labels.value_counts(dropna=True)
    diag["group_mode"] = "qcut"
    diag["n_groups"] = int(labels.nunique(dropna=True))
    diag["min_group_size"] = int(vc.min()) if vc.size else 0

    return labels, diag


# ======================================================================================
# Indices
# ======================================================================================

def compute_delta_borgonovo(
    df: pd.DataFrame,
    df_params: pd.DataFrame,
    param_cols: List[str],
    metric_cols: List[str],
    n_bins: int = 10,
    min_bin_size: int = 30,
    norm: str = "p95p05",
    weighted: bool = True,
) -> pd.DataFrame:
    """
    Borgonovo delta using sample-based Wasserstein distances (no histograms).
    For each (metric, param):
      delta = E_bins[ W1( Y, Y|bin(param) ) ] normalized by robust scale of Y.
    """
    rows = []

    for metric in metric_cols:
        y_all = df[metric].replace([np.inf, -np.inf], np.nan).dropna()
        if y_all.size < 2:
            continue

        for param in param_cols:
            dfx = df[[metric, param]].replace([np.inf, -np.inf], np.nan).dropna()
            if dfx.shape[0] < max(min_bin_size, 2):
                rows.append({
                    "metric": metric, "param": param,
                    "delta_borgonovo": np.nan,
                    "n_obs": int(dfx.shape[0]),
                    "group_mode": "too_few_rows",
                    "n_groups": 0,
                    "min_group_size": 0,
                    "cat": str(df_params.loc[param, "cat"]) if param in df_params.index else "unknown",
                    "transform": "none",
                })
                continue

            labels, diag = _make_groups(
                dfx[param], param, df_params,
                n_bins=n_bins,
                min_bin_size=min_bin_size
            )
            dfx = dfx.assign(_bin=labels)

            y = dfx[metric].values.astype(float)
            scale = _robust_scale(y, mode=norm)
            if not np.isfinite(scale) or scale <= 0:
                scale = 1.0

            scores, weights = [], []
            for _, g in dfx.groupby("_bin", observed=True):
                if g.shape[0] < min_bin_size:
                    continue
                dist = wasserstein_distance(y, g[metric].values.astype(float)) / (scale + 1e-12)
                scores.append(float(dist))
                weights.append(int(g.shape[0]))

            if len(scores) == 0:
                delta = np.nan
            else:
                delta = float(np.average(scores, weights=weights)) if weighted else float(np.mean(scores))

            rows.append({
                "metric": metric,
                "param": param,
                "delta_borgonovo": delta,
                "n_obs": int(dfx.shape[0]),
                "group_mode": diag["group_mode"],
                "n_groups": int(diag["n_groups"]),
                "min_group_size": int(diag["min_group_size"]),
                "cat": diag["cat"],
                "transform": diag["transform"],
                "norm": norm,
                "weighted": bool(weighted),
            })

    return pd.DataFrame(rows)


def compute_range_ratio(
    df: pd.DataFrame,
    df_params: pd.DataFrame,
    param_cols: List[str],
    metric_cols: List[str],
    n_bins: int = 10,
    min_bin_size: int = 30,
    center: str = "mean",
    denom: str = "p95p05",
) -> pd.DataFrame:
    """
    Range ratio proxy:
      RR = (max_bin(center(Y|bin)) - min_bin(center(Y|bin))) / robust_range(Y)
    """
    rows = []

    for metric in metric_cols:
        y_all = df[metric].replace([np.inf, -np.inf], np.nan).dropna()
        if y_all.size < 2:
            continue

        y_all_np = y_all.values.astype(float)
        denom_val = _robust_scale(y_all_np, mode=denom)
        if not np.isfinite(denom_val) or denom_val <= 0:
            denom_val = 1.0

        for param in param_cols:
            dfx = df[[metric, param]].replace([np.inf, -np.inf], np.nan).dropna()
            if dfx.shape[0] < max(min_bin_size, 2):
                rows.append({
                    "metric": metric, "param": param,
                    "range_ratio": np.nan,
                    "mean_diff": np.nan,
                    "n_obs": int(dfx.shape[0]),
                    "group_mode": "too_few_rows",
                    "n_groups": 0,
                    "min_group_size": 0,
                    "cat": str(df_params.loc[param, "cat"]) if param in df_params.index else "unknown",
                    "transform": "none",
                })
                continue

            labels, diag = _make_groups(
                dfx[param], param, df_params,
                n_bins=n_bins, min_bin_size=min_bin_size
            )
            dfx = dfx.assign(_bin=labels)

            gb = dfx.groupby("_bin", observed=True)[metric]
            centers = gb.median() if center == "median" else gb.mean()

            if centers.size < 2:
                rr = np.nan
                md = np.nan
            else:
                md = float(centers.max() - centers.min())
                rr = float(md / (denom_val + 1e-12))

            rows.append({
                "metric": metric,
                "param": param,
                "range_ratio": rr,
                "mean_diff": md,
                "denom": float(denom_val),
                "n_obs": int(dfx.shape[0]),
                "group_mode": diag["group_mode"],
                "n_groups": int(diag["n_groups"]),
                "min_group_size": int(diag["min_group_size"]),
                "cat": diag["cat"],
                "transform": diag["transform"],
                "center": center,
                "denom_mode": denom,
            })

    return pd.DataFrame(rows)


def compute_sobol_proxy(
    df: pd.DataFrame,
    df_params: pd.DataFrame,
    param_cols: List[str],
    metric_cols: List[str],
    n_bins: int = 10,
    min_bin_size: int = 30,
) -> pd.DataFrame:
    """
    "Sobol-like" proxy indices (not a true Saltelli/Jansen Sobol unless you used Sobol sampling).

    Main effect proxy:
      S1_proxy = Var( E[Y | bin(param)] ) / Var(Y)

    Total effect proxy:
      ST_proxy = 1 - Var( E[Y | bins(other params)] ) / Var(Y)

    This is an ANOVA-style proxy on binned parameters.
    """
    rows = []

    for metric in metric_cols:
        dfx0 = df[[metric] + param_cols].replace([np.inf, -np.inf], np.nan).dropna()
        if dfx0.shape[0] < 2:
            continue

        y = dfx0[metric].values.astype(float)
        var_y = float(np.nanvar(y))
        if not np.isfinite(var_y) or var_y <= 0:
            continue

        # Build binned columns once for this metric (shared across params)
        bin_cols = {}
        diag_by_param = {}
        for p in param_cols:
            labels, diag = _make_groups(
                dfx0[p], p, df_params,
                n_bins=n_bins, min_bin_size=min_bin_size
            )
            bin_cols[p] = labels
            diag_by_param[p] = diag

        dfx = dfx0.assign(**{f"_b_{p}": bin_cols[p] for p in param_cols})

        for p in param_cols:
            diag = diag_by_param[p]
            bcol = f"_b_{p}"

            means = dfx.groupby(bcol, observed=True)[metric].mean()
            s1 = float(np.nanvar(means.values) / (var_y + 1e-12)) if means.size >= 2 else np.nan

            other = [f"_b_{q}" for q in param_cols if q != p]
            if len(other) == 0:
                st = np.nan
            else:
                means_others = dfx.groupby(other, observed=True)[metric].mean()
                st = float(max(0.0, 1.0 - (np.nanvar(means_others.values) / (var_y + 1e-12)))) if means_others.size >= 2 else np.nan

            rows.append({
                "metric": metric,
                "param": p,
                "s1_proxy": s1,
                "st_proxy": st,
                "n_obs": int(dfx.shape[0]),
                "group_mode": diag["group_mode"],
                "n_groups": int(diag["n_groups"]),
                "min_group_size": int(diag["min_group_size"]),
                "cat": diag["cat"],
                "transform": diag["transform"],
            })

    return pd.DataFrame(rows)


# ======================================================================================
# Public API (matches your current call style)
# ======================================================================================

def compute_sensitivity_indices(
    df: pd.DataFrame,
    param_cols: List[str],
    metric_cols: List[str],
    output_path: str,
    metric2fam: Optional[Dict[str, str]] = None,
    df_params: Optional[pd.DataFrame] = None,
    n_bins: int = 10,
    min_bin_size: int = 30,
    do_delta: bool = True,
    do_range_ratio: bool = True,
    do_sobol_proxy: bool = True,
) -> None:
    """
    Compute robust sensitivity tables and write them to disk.

    output_path can be either:
      - a directory (recommended) -> writes multiple TSVs
      - a file path ending with .tsv -> will write merged.tsv next to it

    Outputs:
      - delta_borgonovo.tsv
      - range_ratio.tsv
      - sobol_proxy.tsv
      - merged.tsv (outer-merge on metric,param)
    """
    if df_params is None:
        raise ValueError("[SENS] df_params must be provided (DF_PARAMS with 'cat' column).")

    # Decide output directory
    if output_path.endswith(".tsv"):
        out_dir = os.path.dirname(output_path) or "."
    else:
        out_dir = output_path

    os.makedirs(out_dir, exist_ok=True)

    out_tables: List[pd.DataFrame] = []

    if do_delta:
        df_delta = compute_delta_borgonovo(
            df=df,
            df_params=df_params,
            param_cols=param_cols,
            metric_cols=metric_cols,
            n_bins=n_bins,
            min_bin_size=min_bin_size,
            norm="p95p05",
            weighted=True,
        )
        df_delta.to_csv(os.path.join(out_dir, "delta_borgonovo.tsv"), sep="\t", index=False)
        out_tables.append(df_delta)

        if metric2fam is not None:
            fam = _aggregate_table_to_family(
                df_delta,
                metric2fam=metric2fam,
                value_col="delta_borgonovo",
            )
            fam.to_csv(os.path.join(out_dir, "delta_borgonovo_by_family.tsv"), sep="\t", index=False)

    if do_range_ratio:
        df_rr = compute_range_ratio(
            df=df,
            df_params=df_params,
            param_cols=param_cols,
            metric_cols=metric_cols,
            n_bins=n_bins,
            min_bin_size=min_bin_size,
            center="mean",
            denom="p95p05",
        )
        df_rr.to_csv(os.path.join(out_dir, "range_ratio.tsv"), sep="\t", index=False)
        out_tables.append(df_rr)

        if metric2fam is not None:
            fam = _aggregate_table_to_family(
                df_rr,
                metric2fam=metric2fam,
                value_col="range_ratio",
            )
            fam.to_csv(os.path.join(out_dir, "range_ratio_by_family.tsv"), sep="\t", index=False)


    if do_sobol_proxy:
        df_sp = compute_sobol_proxy(
            df=df,
            df_params=df_params,
            param_cols=param_cols,
            metric_cols=metric_cols,
            n_bins=n_bins,
            min_bin_size=min_bin_size,
        )
        df_sp.to_csv(os.path.join(out_dir, "sobol_proxy.tsv"), sep="\t", index=False)
        out_tables.append(df_sp)

        if metric2fam is not None:
            fam = _aggregate_table_to_family(
                df_sp,
                metric2fam=metric2fam,
                value_col="s1_proxy",
            )
            fam.to_csv(os.path.join(out_dir, "sobol_proxy_by_family.tsv"), sep="\t", index=False)