from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple, Optional, List, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap, BoundaryNorm

import genomatch.analysis.global_indices as gi
import genomatch.analysis.regression as reg
import genomatch.analysis.rf_importance as rf
import genomatch.analysis.stats as stats
import genomatch.utils as utils

# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------

PathLike = Union[str, Path]


def _detect_changing_params(df_params: pd.DataFrame) -> Dict[str, List[float]]:
    """
    Detect parameters that actually vary in the design.

    We ignore columns that are purely metadata / fixed:
    - uid
    - n_cells
    - capture_every
    """
    ignore_keys = ["uid", "n_cells", "capture_every", "seed_zero"]

    changing_params: Dict[str, List[float]] = {
        col: sorted(df_params[col].dropna().unique().tolist())
        for col in df_params.columns
        if df_params[col].nunique(dropna=True) > 1 and col not in ignore_keys
    }

    return changing_params


def _pick_metrics(
    df_stats: pd.DataFrame,
    df_params: pd.DataFrame
) -> List[str]:
    """
    Select metric columns from the unified stats_summary dataframe.

    A metric column:
      - is not one of the parameter columns,
      - is not 'uid',
      - does not contain any token from aggr_to_exclude in its name
        (e.g. 'median', 'std').

    This is used to decide which outputs to feed into RF and Sobol.
    """
    excluded_cols = set(df_params.columns) | {"uid"}

    metrics: List[str] = []
    for c in df_stats.columns:
        if c in excluded_cols:
            continue
        metrics.append(c)

    return metrics


def _maybe_read_tsv(path: Optional[PathLike], name: str) -> Optional[pd.DataFrame]:
    """Read a TSV if it exists, else return None."""
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        print(f"[SENS] :: [INFO ] : {name} not found -> None ({p})")
        return None
    try:
        return pd.read_csv(p, sep="\t")
    except Exception as e:
        print(f"[SENS] :: [WARN ] : Could not read {name} ({p}): {e}")
        return None


def _top_rank_table(
    df: Optional[pd.DataFrame],
    method: str,
    value_col: str,
    top_n: int,
    higher_is_better: bool = True,
) -> Optional[pd.DataFrame]:
    """
    From a (metric,param,value_col) table, keep top_n per metric and assign ranks.

    Returns: metric, param, <method>_value, <method>_rank
    """
    if df is None or df.empty:
        return None
    needed = {"metric", "param", value_col}
    if not needed.issubset(df.columns):
        print(f"[SENS] :: [WARN ] : {method} missing columns {sorted(needed)} -> skipping")
        return None

    rows = []
    for metric, g in df.groupby("metric", dropna=False):
        g2 = g.dropna(subset=["param", value_col]).copy()
        if g2.empty:
            continue

        g2 = g2.sort_values(value_col, ascending=not higher_is_better).head(top_n)
        g2[f"{method}_rank"] = np.arange(1, len(g2) + 1, dtype=int)
        g2.rename(columns={value_col: f"{method}_value"}, inplace=True)
        rows.append(g2[["metric", "param", f"{method}_value", f"{method}_rank"]])

    if not rows:
        return None
    return pd.concat(rows, ignore_index=True)


def summarize_consensus_from_paths(
    *,
    rf_path: Optional[PathLike] = None,
    delta_path: Optional[PathLike] = None,
    sobol_proxy_path: Optional[PathLike] = None,
    range_ratio_path: Optional[PathLike] = None,
    gam_path: Optional[PathLike] = None,
    ulm_path: Optional[PathLike] = None,
    output_path: Optional[PathLike] = None,
    top_n: int = 5,
    n_methods_min: int = 4,   # keep rows with >= this number of methods
    overwrite: bool = False,
    aggr_to_exclude: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Robust consensus summary across methods using per-method ranks (comparable across methods).

    Expected files:
      - RF:          metric, param, importance_rel (higher better)
      - Delta:       metric, param, delta_borgonovo (higher better)
      - Sobol proxy: metric, param, sobol_first_order_index (higher better)
      - Range ratio: metric, param, range_ratio (higher better)
      - GAM:         metric, param, share_var or share_delta_r2 (higher better)
      - ULM:         metric, param, r2_adj or r2 (higher better)

    Output columns:
      - metric, param
      - per-method value + rank (for included top_n)
      - n_methods
      - mean_rank (lower is better)
    """

    def _exclude_metrics(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
        if df is None or df.empty or not aggr_to_exclude:
            return df
        m = df["metric"].astype(str)
        mask = np.zeros(len(df), dtype=bool)
        for pat in aggr_to_exclude:
            mask |= m.str.contains(str(pat), regex=False, na=False)
        return df.loc[~mask].copy()

    if top_n <= 0:
        raise ValueError(f"top_n must be > 0, got {top_n}")
    if n_methods_min < 0:
        raise ValueError(f"n_methods_min must be >= 0, got {n_methods_min}")

    # --- Load (missing paths -> None) ---
    rf   = _exclude_metrics(_maybe_read_tsv(rf_path, "RF"))
    delt = _exclude_metrics(_maybe_read_tsv(delta_path, "Delta Borgonovo"))
    sob  = _exclude_metrics(_maybe_read_tsv(sobol_proxy_path, "Sobol proxy"))
    rr   = _exclude_metrics(_maybe_read_tsv(range_ratio_path, "Range ratio"))
    gam  = _exclude_metrics(_maybe_read_tsv(gam_path, "GAM"))
    ulm  = _exclude_metrics(_maybe_read_tsv(ulm_path, "ULM"))

    # --- Build per-method top tables ---
    tables = []

    t = _top_rank_table(rf,   "rf",    "importance_rel",          top_n, higher_is_better=True)
    if t is not None: tables.append(t)

    t = _top_rank_table(delt, "delta", "delta_borgonovo",         top_n, higher_is_better=True)
    if t is not None: tables.append(t)

    t = _top_rank_table(sob,  "sobol", "s1_proxy", top_n, higher_is_better=True)
    if t is not None: tables.append(t)

    t = _top_rank_table(rr,   "range", "range_ratio",             top_n, higher_is_better=True)
    if t is not None: tables.append(t)

    if gam is not None and not gam.empty:
        gam_col = "share_var" if "share_var" in gam.columns else ("share_delta_r2" if "share_delta_r2" in gam.columns else None)
        if gam_col is None:
            print("[SENS] :: [WARN ] : GAM has no share_var/share_delta_r2 -> skipping")
        else:
            t = _top_rank_table(gam, "gam", gam_col, top_n, higher_is_better=True)
            if t is not None: tables.append(t)

    if ulm is not None and not ulm.empty:
        ulm_col = "r2_adj" if "r2_adj" in ulm.columns else ("r2" if "r2" in ulm.columns else None)
        if ulm_col is None:
            print("[SENS] :: [WARN ] : ULM has no r2_adj/r2 -> skipping")
        else:
            t = _top_rank_table(ulm, "ulm", ulm_col, top_n, higher_is_better=True)
            if t is not None: tables.append(t)

    if not tables:
        print("[SENS] :: [WARN ] : No input tables available -> empty consensus.")
        return pd.DataFrame()

    # --- Merge wide on (metric,param) ---
    df_all = tables[0]
    for t in tables[1:]:
        df_all = df_all.merge(t, on=["metric", "param"], how="outer")

    rank_cols = [c for c in df_all.columns if c.endswith("_rank")]
    df_all["n_methods"] = df_all[rank_cols].notna().sum(axis=1).astype(int)
    df_all["mean_rank"] = df_all[rank_cols].mean(axis=1, skipna=True)

    # Filter
    df_all = df_all[df_all["n_methods"] >= int(n_methods_min)].copy()

    # Sort by strongest consensus then best mean rank
    df_all = df_all.sort_values(
        by=["metric", "n_methods", "mean_rank"],
        ascending=[True, False, True],
    )

    # --- Write optional ---
    if output_path is not None:
        outp = Path(output_path)
        outp.parent.mkdir(parents=True, exist_ok=True)
        if outp.exists() and not overwrite:
            print(f"[SENS] :: [INFO ] : {outp} exists -> skip (overwrite=False)")
        else:
            df_all.to_csv(outp, sep="\t", index=False)
            print(f"[SENS] :: [INFO ] : wrote {outp}")

    return df_all


def run_consensus_grid(
    *,
    analysis_dir            : Path,
    rf_path                 : Path,
    delta_path              : Path,
    sobol_proxy_path        : Path,
    range_ratio_path        : Path,
    gam_path                : Path,
    ulm_path                : Path,
    suffix                  : str = "",
    top_n_values            : Sequence[int] = (3, 4, 5),
    n_methods_min_values    : Sequence[int] = (0, 1, 2, 3, 4, 5, 6),
    plot_format             : str = "pdf",
    overwrite               : bool = True,
) -> None:
    """
    Generate summary TSV + consensus heatmaps for a grid of (top_n, n_methods_min).

    Output files:
      - analysis_dir/consensus_summaries/sensibility_summary_stats_top{top_n}_min{nmin}.tsv
      - analysis_dir/plots/consensus_n_methods_top{top_n}_min{nmin}.{plot_format}
    """

    analysis_dir = Path(analysis_dir)
    analysis_dir.mkdir(parents=True, exist_ok=True)

    summary_dir = analysis_dir / "consensus_summaries"
    plots_dir   = analysis_dir / "plots"
    summary_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    def maybe(p: Optional[Path]) -> Optional[Path]:
        if p is None:
            return None
        p = Path(p)
        return p if p.is_file() else None

    # Resolve once (avoid repeating filesystem checks inside loops)
    paths: Dict[str, Optional[Path]] = {
        "rf_path"          : maybe(rf_path),
        "delta_path"       : maybe(delta_path),
        "sobol_proxy_path" : maybe(sobol_proxy_path),
        "range_ratio_path" : maybe(range_ratio_path),
        "gam_path"         : maybe(gam_path),
        "ulm_path"         : maybe(ulm_path),
    }

    # Require at least one file to exist
    if all(v is None for v in paths.values()):
        raise FileNotFoundError(
            "No input files found among RF/Delta/SobolProxy/RangeRatio/GAM/ULM. "
            "Cannot build consensus summaries."
        )

    # Optional: log what will be used
    used = [k for k, v in paths.items() if v is not None]
    missing = [k for k, v in paths.items() if v is None]
    print(f"[SENS] Consensus grid inputs found: {used}")
    if missing:
        print(f"[SENS] Consensus grid inputs missing (ignored): {missing}")

    for top_n in top_n_values:
        if int(top_n) <= 0:
            raise ValueError(f"Invalid top_n: {top_n}")

        for nmin in n_methods_min_values:
            if int(nmin) < 0:
                raise ValueError(f"Invalid n_methods_min: {nmin}")

            tag = f"top{int(top_n)}_min{int(nmin)}{suffix}"

            summary_path = summary_dir / f"sensibility_summary_stats_{tag}.tsv"

            summarize_consensus_from_paths(
                rf_path             = paths["rf_path"],
                delta_path          = paths["delta_path"],
                sobol_proxy_path    = paths["sobol_proxy_path"],
                range_ratio_path    = paths["range_ratio_path"],
                gam_path            = paths["gam_path"],
                ulm_path            = paths["ulm_path"],
                output_path         = summary_path,
                top_n               = int(top_n),
                n_methods_min       = int(nmin),
                overwrite           = overwrite,
            )

            _plot_consensus_heatmaps(
                summary_tsv_or_df = summary_path,
                output_dir        = plots_dir,
                name              = f"consensus_n_methods_{tag}",
                plot_format       = plot_format,
            )

# ---------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------

def _plot_consensus_heatmaps(
    summary_tsv_or_df: str | Path | pd.DataFrame,
    output_dir: str | Path,
    name: str = "consensus_methods",
    *,
    plot_format: str = "pdf",
    min_consensus: int = 1,   # values < min_consensus are shown as grey
    max_consensus: int = 6,   # usually 6 methods
    cell_size: float = 0.32,  # inches per cell
) -> Dict[str, str]:
    """
    Plot a consensus heatmap from sensibility_summary_stats.tsv.

    Each cell shows the number of methods (0..max_consensus) agreeing that a parameter
    influences a metric. Optionally thresholded so that values below `min_consensus`
    are treated as 0 ("no robust consensus") and shown in light grey.

    Required columns in summary:
      - metric
      - param
      - n_methods
    """

    # --- Load
    if isinstance(summary_tsv_or_df, pd.DataFrame):
        df = summary_tsv_or_df.copy()
    else:
        df = pd.read_csv(Path(summary_tsv_or_df), sep="\t")

    required = {"metric", "param", "n_methods"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if max_consensus < 1:
        raise ValueError("max_consensus must be >= 1")
    if not (1 <= min_consensus <= max_consensus):
        raise ValueError("min_consensus must be in [1, max_consensus]")

    out_base = Path(output_dir)
    out_base.mkdir(parents=True, exist_ok=True)
    out_dir = out_base / "consensus_heatmaps"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.{plot_format}"

    # --- Pivot
    pivot = (
        df.pivot(index="metric", columns="param", values="n_methods")
        .fillna(0)
        .astype(int)
        .sort_index(axis=0)
        .sort_index(axis=1)
    )

    # --- Threshold: values below min_consensus become 0 (grey)
    mat = pivot.clip(lower=0, upper=max_consensus)
    if min_consensus > 1:
        mat = mat.where(mat >= min_consensus, 0).astype(int)

    # --- Figure size helper (near-square cells)
    def figsize_cells(
        n_rows: int,
        n_cols: int,
        *,
        cell_size: float,
        min_w: float = 8.0,
        min_h: float = 8.0,
        extra_w: float = 2.8,  # room for colorbar + labels
        extra_h: float = 1.5,
    ) -> Tuple[float, float]:
        fig_h = max(min_h, n_rows * cell_size + extra_h)
        fig_w = max(min_w, n_cols * cell_size + extra_w)
        return fig_w, fig_h

    # --- Discrete categorical palette
    # 0 (and <min_consensus) -> light grey
    # min_consensus..max_consensus -> distinct colors (not a gradient)
    distinct = {
        1: "#f1c40f",  # yellow
        2: "#9b59b6",  # purple
        3: "#e74c3c",  # red
        4: "#2ecc71",  # green
        5: "#3498db",  # blue
        6: "#e67e22",  # orange
    }
    grey = "#ecf0f1"

    colors = [grey]  # index 0
    for k in range(1, max_consensus + 1):
        if k < min_consensus:
            colors.append(grey)
        else:
            colors.append(distinct.get(k, "#34495e"))  # fallback

    cmap = ListedColormap(colors)
    bounds = np.arange(-0.5, max_consensus + 1.5, 1.0)
    norm = BoundaryNorm(bounds, cmap.N)

    # Colorbar ticks/labels: show "<min" then min..max
    ticks = [0] + list(range(min_consensus, max_consensus + 1))
    ticklabels = (
        [f"<{min_consensus}" if min_consensus > 1 else "0"]
        + [str(k) for k in range(min_consensus, max_consensus + 1)]
    )

    # --- Draw
    fig_w, fig_h = figsize_cells(mat.shape[0], mat.shape[1], cell_size=cell_size)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    sns.heatmap(
        mat,
        ax=ax,
        cmap=cmap,
        norm=norm,
        vmin=0,
        vmax=max_consensus,
        square=False,
        linewidths=0.30,
        linecolor="white",
        cbar_kws={
            "label": "Consensus (# methods)",
            "shrink": 0.85,
            "pad": 0.02,
            "aspect": 25,
            "ticks": ticks,
        },
    )

    # enforce colorbar tick labels
    cbar = ax.collections[0].colorbar
    cbar.set_ticklabels(ticklabels)

    # X/Y ticks: show all
    ax.set_xticks(np.arange(mat.shape[1]) + 0.5)
    ax.set_yticks(np.arange(mat.shape[0]) + 0.5)
    ax.set_xticklabels(mat.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(mat.index.astype(str), rotation=0, fontsize=8)
    ax.yaxis.set_major_locator(plt.FixedLocator(np.arange(mat.shape[0]) + 0.5))
    ax.xaxis.set_major_locator(plt.FixedLocator(np.arange(mat.shape[1]) + 0.5))

    title = "Consensus across methods — all metrics"
    if min_consensus > 1:
        title += f" (threshold: ≥{min_consensus})"
    ax.set_title(title, fontsize=11, pad=8)
    ax.set_xlabel("")
    ax.set_ylabel("")

    fig.tight_layout()
    fig.savefig(out_path, dpi=400, bbox_inches="tight")
    plt.close(fig)

    return {"all": str(out_path)}

# ---------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------


def main(
    batch_dir                   : str,
    *,
    stats_dir                   : Optional[str] = None,
    stats_lite                  : bool = True,

    output_dir                  : Optional[str] = None,
    n_threads                   : int = 4,
    figure_format               : str = "pdf",

    # Toggles
    do_ulm                      : bool = True,
    do_gam                      : bool = True,
    do_rf_importance            : bool = True,
    do_summarize_impact         : bool = True,
    do_global_indices           : bool = True,

    # RF knobs
    rf_n_estimators                           = 600,
    rf_max_depth                              = None,
    rf_min_samples_leaf                       = 2,
    rf_importance_method                      = "permutation",
    rf_importance_n_repeats                   = 16,
    rf_importance_max_features  : str | float = "sqrt",
    rf_top_k_importance_rank                  = 3,
    rf_log_params                             = ["kon", "koff1", "koff2", "kext", 'kre', "kjump"],
    rf_plot_pdp_1d_grid                       = True,
    rf_plot_pdp_2d_grid                       = True,
    rf_plot_shap                              = True,
    rf_plot_pdp1d_shap_overlays               = True,
    rf_plot_heatmap                           = True,
    rf_shap_n_samples                         = 1500,
    rf_random_state                           = 42,
    rf_parallel_mode                          = "across",
    rf_perm_share                             = 0.0,
) -> None:
    """
    Run global sensitivity analyses from pre-computed unified stats.

    This script assumes that:
      - parameters_space.tsv is present in batch_dir,
      - stats.py has already run and produced:
          * stats_summary.tsv
          * optionally subsampled_{s}_individual_stats.tsv

    It then:
      - runs univariate linear models (ULM) on aggregated stats,
      - fits GAMs on aggregated stats,
      - trains Random Forests and computes permutation importances,
      - computes Sobol sensitivity indices,
      - summarizes cross-method parameter impacts.
    """
    batch_dir_path = Path(batch_dir).expanduser().resolve()
    if not batch_dir_path.is_dir():
        raise FileNotFoundError(f"Batch directory not found: {batch_dir_path}")

    # Where stats were written
    if stats_dir is None:
        # Default convention consistent with stats.py __main__
        stats_dir_path = batch_dir_path / "analysis" / "statistics"
    else:
        stats_dir_path = Path(stats_dir).expanduser().resolve()

    if not stats_dir_path.is_dir():
        raise FileNotFoundError(f"Stats directory not found: {stats_dir_path}")

    # Where to write sensitivity outputs
    if output_dir is None:
        analysis_dir = batch_dir_path / "analysis" / "sensitivity"
    else:
        analysis_dir = Path(output_dir).expanduser().resolve()

    analysis_dir.mkdir(parents=True, exist_ok=True)

    print(f"[SENS] Batch dir   : {batch_dir_path}")
    print(f"[SENS] Stats dir   : {stats_dir_path}")
    print(f"[SENS] Output dir  : {analysis_dir}")
    print(f"[SENS] Threads     : {n_threads}/{os.cpu_count()}")

    # ------------------------------------------------------------------
    # Load parameter space and detect changing parameters
    # ------------------------------------------------------------------
    params_path = batch_dir_path / "parameters_space.tsv"
    if not params_path.is_file():
        raise FileNotFoundError(f"parameters_space.tsv not found in {batch_dir_path}")

    df_params = pd.read_csv(params_path, sep="\t")
    changing_params = _detect_changing_params(df_params)
    param_cols = list(changing_params.keys())

    print(f"[SENS] Detected {len(param_cols)} varying parameter(s): {param_cols}")

    # ------------------------------------------------------------------
    # Load unified aggregated stats from stats.py
    # ------------------------------------------------------------------
    if stats_lite:
        print("[SENS] Using lite stats (less metrics key, only essential ones).")
        df_stats_path = stats_dir_path / "stats_summary_lite.tsv"
    else:
        df_stats_path = stats_dir_path / "stats_summary.tsv"

    if not df_stats_path.is_file():
        raise FileNotFoundError(f"Missing unified aggregated stats: {df_stats_path}")

    df_stats = pd.read_csv(df_stats_path, sep="\t", index_col=0)
    metric_cols = _pick_metrics(
        df_stats=df_stats,
        df_params=df_params
    )

    print(f"[SENS] Loaded unified aggregated stats: {df_stats.shape}")

    # ------------------------------------------------------------------
    # Load Family→Metrics mapping (from stats.py)
    # ------------------------------------------------------------------
    fam2metrics = stats.KEY_METRICS_FAMILIES
    metric2fam = {m: f for f, ms in fam2metrics.items() for m in ms }
    print(f"[SENS] Using metric families: {list(fam2metrics.keys())}")


    # ------------------------------------------------------------------
    # ULM (aggregated)
    # ------------------------------------------------------------------
    if do_ulm:
        ulm_out = analysis_dir / "ulm_on_stats.tsv"

        print(f"[SENS] Running ULM on unified aggregated stats → {ulm_out}")
        reg.univar_lm(
            params=param_cols,
            metric2fam=metric2fam,
            df_stats_dloops=df_stats,  # unified stats, kept for backward compat of function signature
            output_path=str(ulm_out),
            correction="fdr_bh",
            alpha=0.005,
        )

    # ------------------------------------------------------------------
    # GAM (aggregated)
    # ------------------------------------------------------------------
    if do_gam:
        gam_out = analysis_dir / "gam_on_stats.tsv"

        print(f"[SENS] Running GAM on unified aggregated stats → {gam_out}")
        reg.gam_model(
            params=param_cols,
            df_stats=df_stats,
            metric2fam=metric2fam,
            output_path=str(gam_out),
        )

    # ------------------------------------------------------------------
    # Random Forest importance (aggregated)
    # ------------------------------------------------------------------

    # Prepare RF parallel plan
    if rf_parallel_mode not in {"across", "within", "auto"}:
        rf_parallel_mode_use = "across"
    else:
        rf_parallel_mode_use = rf_parallel_mode

    plan_rf = rf.make_parallel_plan(
        n_threads=n_threads,
        parallel_mode=rf_parallel_mode_use,
        perm_share=rf_perm_share,
    )

    if do_rf_importance:
        print("[SENS] Random Forest importance on unified aggregated stats")

        rf_common = dict(
            param_cols                  =   param_cols,
            n_estimators                =   rf_n_estimators,
            max_depth                   =   rf_max_depth,
            min_samples_leaf            =   rf_min_samples_leaf,
            max_features                =   rf_importance_max_features,
            importance_method           =   rf_importance_method,
            n_repeats                   =   rf_importance_n_repeats,
            log_params                  =   rf_log_params,
            top_k_importance_rank       =   rf_top_k_importance_rank,
            plot_pdp1d_grid             =   rf_plot_pdp_1d_grid,
            plot_pdp2d_grid             =   rf_plot_pdp_2d_grid,
            plot_pdp1d_shap_overlays    =   rf_plot_pdp1d_shap_overlays,
            plot_shap                   =   rf_plot_shap,
            plot_heatmap                =   rf_plot_heatmap,
            plot_format                 =   figure_format,
            shap_sample                 =   rf_shap_n_samples,
            metrics_n_jobs              =   plan_rf["metrics_n_jobs"],
            rf_n_jobs                   =   plan_rf["rf_n_jobs"],
            perm_n_jobs                 =   plan_rf["perm_n_jobs"],
            random_state                =   rf_random_state,
        )

        print("  • Training RF on unified aggregated stats…")
        rf.rf_importance_aggr(
            df=df_stats,
            metric_cols=metric_cols,
            metric2fam=metric2fam,
            name="rf_importance",
            output_dir=analysis_dir,
            **rf_common,
        )

    # ------------------------------------------------------------------
    # Sobol (aggregated)
    # ------------------------------------------------------------------
    if do_global_indices:
        sens_out = analysis_dir / "sobol_delta_range_ratio.tsv"

        print(f"[SENS] Running Sobol sensitivity on unified aggregated stats → {sens_out}")
        gi.compute_sensitivity_indices(
            df=df_stats,
            param_cols=param_cols,
            metric_cols=metric_cols,
            metric2fam=metric2fam,
            output_path=str(analysis_dir),
            df_params=utils.DF_PARAMS,
    )

    # ------------------------------------------------------------------
    # Cross-method impact summary (unified)
    # ------------------------------------------------------------------
    if do_summarize_impact:
        for suffix in ["", "_by_family"]:
            print("[SENS] Summarizing impact across methods (unified)…")

            rf_path             = analysis_dir / f"rf_importance{suffix}.tsv"
            delta_path          = analysis_dir / f"delta_borgonovo{suffix}.tsv"
            sobol_proxy_path    = analysis_dir / f"sobol_proxy{suffix}.tsv"
            range_ratio_path    = analysis_dir / f"range_ratio{suffix}.tsv"
            gam_path            = analysis_dir / f"gam_on_stats{suffix}.tsv"
            ulm_path            = analysis_dir / f"ulm_on_stats{suffix}.tsv"

            print("  • Combining [RF, Sobol, GAM, ULM] for unified stats…")

            run_consensus_grid(
                analysis_dir=analysis_dir,
                suffix=suffix,
                rf_path=rf_path,
                delta_path=delta_path,
                sobol_proxy_path=sobol_proxy_path,
                range_ratio_path=range_ratio_path,
                gam_path=gam_path,
                ulm_path=ulm_path,
                top_n_values=(3, 4, 5),
                n_methods_min_values=(0, 1, 2, 3, 4, 5),
                plot_format=figure_format,
                overwrite=True,
            )

        print("[SENS] Done.")


# ---------------------------------------------------------------------
# Simple script usage
# ---------------------------------------------------------------------

if __name__ == "__main__":


    # Example usage: edit these constants and run the script.
    BATCH_DIR = "/home/adminico/Documents/projects-data/genomatch/HPC/sobol-jan-2026-C/2026-01-27-14-14-14"

    # Where stats.py wrote its outputs
    STATS_DIR = BATCH_DIR + "/analysis/statistics"

    # Where to write sensitivity outputs
    OUTPUT_DIR = BATCH_DIR + "/analysis/sensitivity"

    FIGURE_FORMAT = "pdf"
    N_THREADS = 12

    main(
        batch_dir                       = BATCH_DIR,
        stats_dir                       = STATS_DIR,
        stats_lite                      = True,
        output_dir                      = OUTPUT_DIR,
        n_threads                       = N_THREADS,
        figure_format                   = FIGURE_FORMAT,

        # toggles
        do_ulm                          = False,
        do_gam                          = False,
        do_rf_importance                = True,
        do_global_indices               = True,
        do_summarize_impact             = True,


        # RF knobs
        rf_n_estimators                 = 600,
        rf_max_depth                    = None,
        rf_min_samples_leaf             = 4,
        rf_importance_method            = "permutation",
        rf_log_params                   = ["kon", "koff1", "koff2", "kext", 'kre', "kjump"],
        rf_importance_n_repeats         = 12,
        rf_importance_max_features      = "sqrt",
        rf_top_k_importance_rank        = 3,
        rf_plot_pdp_1d_grid             = True,
        rf_plot_pdp_2d_grid             = True,
        rf_plot_shap                    = True,
        rf_plot_pdp1d_shap_overlays     = True,
        rf_plot_heatmap                 = True,
        rf_shap_n_samples               = 1000,
        rf_random_state                 = 42,
        rf_parallel_mode                = "across",
        rf_perm_share                   = 0.0,
    )
