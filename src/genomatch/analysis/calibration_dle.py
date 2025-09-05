from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

import genomatch.analysis.rf_toolbox as rf
import genomatch.utils as utils


# =============================================================================
# Simple, well-calibrated DLE scoring
# =============================================================================
# Philosophy:
# - Local accuracy: match the experimental ECDF exactly at its timepoints.
# - Global shape: match the overall cumulative dynamic (area between curves).
# - Robust scales: divide each component by its p95 to avoid unit/scale issues.
# - Fixed weights: clear and predictable (no auto-weighting, no caps).
# - Surrogate-friendly: log1p of a lightly winsorized sum (stable, smooth).


def ecdf_from_recomb_times(
    recomb_tp_norm: np.ndarray,
    n_timepoints: int,
    n_cells: int,
) -> np.ndarray:
    """
    Build an ECDF (on a fixed, uniform grid of length n_timepoints in [0,1])
    from normalized recombination times (already scaled to [0,1]).

    The ECDF is (# recombined at <= t) / n_cells, so the final plateau <= 1.
    """
    if recomb_tp_norm.size == 0:
        return np.zeros(n_timepoints, dtype=float)

    t = np.sort(np.clip(recomb_tp_norm.astype(float), 0.0, 1.0))
    grid = np.linspace(0.0, 1.0, int(n_timepoints))

    # Step-wise ECDF scaled by total n_cells (not #events), consistent with experimental convention
    y = np.arange(1, t.size + 1, dtype=float) / float(max(1, int(n_cells)))
    # piecewise-constant (left-closed) interpolation
    ecdf = np.interp(grid, t, y, left=0.0, right=y[-1])
    return np.clip(ecdf, 0.0, 1.0)


@dataclass
class ScoreResult:
    uid: int
    n_pass: int
    scores: Dict[str, float]


def _kolmogorov_distance(cdf_a: np.ndarray, cdf_b: np.ndarray) -> float:
    """
    Kolmogorov (supremum) distance between two CDF-like arrays on the same grid:
    max_t |F_a(t) - F_b(t)|.
    Cheaper and more correct here than using ks_2samp on CDF arrays.
    """
    a = np.asarray(cdf_a, dtype=float)
    b = np.asarray(cdf_b, dtype=float)
    if a.size == 0 or a.size != b.size:
        return float("inf")
    return float(np.max(np.abs(a - b)))


def _wasserstein_area_on_grid(cdf_sim: np.ndarray, cdf_exp: np.ndarray, grid: np.ndarray) -> float:
    """
    1D Wasserstein-like area between two CDFs on a common grid:
        W1 ≈ ∫_0^1 |F_sim(t) - F_exp(t)| dt
    """
    s = np.clip(np.asarray(cdf_sim, dtype=float), 0.0, 1.0)
    e = np.clip(np.asarray(cdf_exp, dtype=float), 0.0, 1.0)
    return float(np.trapz(np.abs(s - e), x=grid))


def score_ecdf_against_exp(
    ecdf_sim: np.ndarray,
    exp_df: pd.DataFrame,
    n_hours: int,
    sd_floor: float = 0.0,
    enforce_monotone: bool = True,
) -> ScoreResult:
    """
    Compare a simulated ECDF to experimental ECDF points.

    Returns:
      - per-timepoint chi^2-like terms (for plotting/debug),
      - score_pts_sum: sum of those pointwise errors (local fidelity),
      - score_wasserstein: area between full curves on [0,1] (global fidelity),
      - n_pass: # experimental points within 1 SD (quick sanity indicator).
    """
    n = int(ecdf_sim.size)
    n = max(n, 2)
    grid = np.linspace(0.0, 1.0, n)
    denom = n - 1

    # Experimental ECDF sampled on the same grid (piecewise-linear)
    t_frac = exp_df["time_frac"].to_numpy(dtype=float)
    means  = exp_df["mean"].to_numpy(dtype=float)
    sds    = exp_df["sd"].to_numpy(dtype=float) if "sd" in exp_df.columns else np.ones_like(means)

    if sd_floor > 0:
        sds = np.maximum(sds, float(sd_floor))

    exp_curve = np.interp(grid, t_frac, means, left=means[0], right=means[-1])
    if enforce_monotone:
        exp_curve = np.maximum.accumulate(exp_curve)
    exp_curve = np.clip(exp_curve, 0.0, 1.0)

    # Local, pointwise chi^2 at the *experimental* timepoints only
    idxs = np.clip((t_frac * denom).astype(int), 0, n - 1)
    dists = ((ecdf_sim[idxs] - means) / (sds + 1e-9)) ** 2

    scores: Dict[str, float] = {}
    for hr, d in zip(exp_df["time_hour"].to_numpy(dtype=int), dists):
        scores[f"score_calib_{int(hr)}_{int(n_hours)}"] = float(d)

    score_pts_sum = float(np.sum(dists))

    # Global, Wasserstein-like area on the common grid
    score_wasserstein = _wasserstein_area_on_grid(ecdf_sim, exp_curve, grid)

    # Simple “pass count” diagnostic (not used in the total score here)
    n_pass = int(np.sum(dists <= 1.0))

    scores["score_pts_sum"] = score_pts_sum
    scores["score_wasserstein"] = score_wasserstein

    return ScoreResult(uid=-1, n_pass=n_pass, scores=scores)


def _safe_param_row(df_params: pd.DataFrame, uid: int, cols: List[str]) -> Dict[str, float]:
    row = df_params.loc[df_params["uid"].astype(int) == int(uid), cols]
    if row.empty:
        return {c: np.nan for c in cols}
    return {c: float(row.iloc[0][c]) for c in cols}


def _plot_ecdf(uid: int, ecdf_sim: np.ndarray, exp_df: pd.DataFrame, out_dir: str, donor: str, fmt: str) -> None:
    """Quick ECDF overlay plot for the top simulations."""
    os.makedirs(os.path.join(out_dir, "scores_plots"), exist_ok=True)
    x = np.linspace(0.0, 1.0, ecdf_sim.size)
    plt.figure(figsize=(10, 6))
    plt.plot(x, ecdf_sim, lw=3, label="Sim ECDF")
    plt.errorbar(exp_df["time_frac"], exp_df["mean"], yerr=exp_df.get("sd", pd.Series(np.nan)).to_numpy(),
                 fmt='o', capsize=4, label="Exp ECDF")
    plt.xlabel("Normalized time")
    plt.ylabel("ECDF")
    plt.grid(True, alpha=0.3)
    plt.legend()
    path = os.path.join(out_dir, "scores_plots", f"{uid}_{donor}_scores_dle.{fmt}")
    plt.savefig(path, bbox_inches='tight', dpi=300)
    plt.close()


def plot_profiles(
    df: pd.DataFrame,
    output_path: str,
    top_n: int,
    score_cols: List[str]
) -> None:
    """
    “Score profile” plot:
      - Background: all sims as faint scatter per score column (fast).
      - Foreground: top-N as colored lines + a right panel with IDs.

    The y-axis is on log-scale to make disparate score ranges readable.
    """
    x_labels = list(score_cols)
    x_ticks = np.arange(len(x_labels))
    n_rows = len(df)
    m_cols = len(x_labels)
    top_n = int(min(top_n, n_rows))

    vals = df.loc[:, x_labels].to_numpy(dtype=float, copy=False)
    vals_top = vals[:top_n, :]
    df_top = df.head(top_n)

    fig, (ax_plot, ax_text) = plt.subplots(1, 2, figsize=(16, 6), width_ratios=[4, 1])

    # Background as column-wise scatters (fast path)
    for j in range(m_cols):
        xj = np.full(n_rows, x_ticks[j], dtype=float)
        sc = ax_plot.scatter(xj, vals[:, j], s=10, alpha=0.3, color="black", linewidths=0, zorder=1)
        sc.set_rasterized(True)

    # Foreground lines for top-N
    palette = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628", "#f781bf", "#999999",
               "#8dd3c7", "#bebada", "#fb8072", "#80b1d3", "#fdb462", "#b3de69", "#fccde5", "#d9d9d9",
               "#bc80bd", "#ccebc5", "#1f78b4", "#6a3d9a"]
    colors = [palette[i % len(palette)] for i in range(top_n)]
    for i in range(top_n):
        ax_plot.plot(x_ticks, vals_top[i], color=colors[i], alpha=0.9, linewidth=1.8, zorder=2)

    ax_plot.set_xticks(x_ticks)
    ax_plot.set_xticklabels(x_labels, rotation=45, ha="right")
    ax_plot.set_yscale("log")
    ax_plot.set_ylabel("Score values (log scale)")
    ax_plot.set_title(f"Score profiles (top {top_n})")
    ax_plot.grid(True, linestyle="--", alpha=0.5)

    # Simple right panel with uid / n_pass / score_pts_sum
    ax_text.axis("off")
    ax_text.text(0.0, 1.0, f"Top {top_n}:", fontsize=11, va="top", ha="left", family="monospace")
    ax_text.text(0.0, 0.95, "-" * 24, fontsize=11, va="top", ha="left", family="monospace")

    uids = (df_top["uid"].to_numpy() if "uid" in df_top.columns else df_top.index.to_numpy())
    n_pass = (df_top["n_pass"].to_numpy() if "n_pass" in df_top.columns else np.full(top_n, -1, dtype=int))
    pts_sum = (df_top["score_pts_sum"].to_numpy() if "score_pts_sum" in df_top.columns else np.full(top_n, np.nan))

    y_pos = 0.90
    line_h = 0.08
    for i in range(top_n):
        uid_i = int(uids[i]) if not pd.isna(uids[i]) else -1
        n_i = int(n_pass[i]) if not pd.isna(n_pass[i]) else -1
        s_i = float(pts_sum[i]) if not pd.isna(pts_sum[i]) else float("nan")
        ax_text.text(0.0, y_pos - i * line_h, f"{uid_i:<8} n={n_i} s={s_i:.3f}",
                     fontsize=11, color=colors[i], va="top", ha="left", family="monospace")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# =============================================================================
# Worker (per UID)
# =============================================================================

def _process_one_dle(
    item: tuple[int, pd.DataFrame],
    df_params: pd.DataFrame,
    param_cols: List[str],
    donor_name: str,
    n_timepoints: int,
    n_cells: int,
    exp_df: pd.DataFrame,
    ks_threshold: float,
    sd_floor: float,
) -> Tuple[int, Dict[str, Any], int, Optional[np.ndarray]]:
    """
    Build the simulated ECDF for one UID, compare it to experiment, and return scores.
    We keep this function minimal and robust because it runs in parallel many times.
    """
    uid, df_stats = item

    # Pull raw per-cell recombination times for the given donor
    try:
        recomb_t = df_stats.loc[:, "t_recombination"].to_numpy(dtype=float)
        donors   = df_stats.loc[:, "donor"].astype(str).to_numpy()
    except Exception:
        return uid, {}, 0, None

    mask = (donors == donor_name.upper())
    t = recomb_t[mask]
    t = t[~np.isnan(t)]
    if t.size == 0:
        return uid, {}, 0, None

    # Normalize raw times to [0,1] using the total number of timepoints in the experiment
    t_norm = np.clip(t / float(max(1, n_timepoints)), 0.0, 1.0)

    # Simulated ECDF on a fixed uniform grid in [0,1]
    ecdf_sim = ecdf_from_recomb_times(t_norm, n_timepoints=int(n_timepoints), n_cells=int(n_cells))

    # Early, cheap reject: Kolmogorov distance between ECDF curves
    # (max absolute difference); keeps speed without misusing ks_2samp.
    exp_curve_on_sim_grid = np.interp(
        np.linspace(0.0, 1.0, ecdf_sim.size),
        exp_df["time_frac"].to_numpy(dtype=float),
        exp_df["mean"].to_numpy(dtype=float),
        left=float(exp_df["mean"].iloc[0]),
        right=float(exp_df["mean"].iloc[-1]),
    )
    kolmo = _kolmogorov_distance(ecdf_sim, exp_curve_on_sim_grid)
    if kolmo > float(ks_threshold):
        return uid, {}, 0, ecdf_sim

    # Detailed scoring
    res = score_ecdf_against_exp(
        ecdf_sim=ecdf_sim,
        exp_df=exp_df,
        n_hours=int(exp_df["time_hour"].max()),
        sd_floor=sd_floor,
    )

    # Attach params for this UID
    pvals = _safe_param_row(df_params, uid, param_cols)
    record: Dict[str, Any] = {
        **pvals,
        "uid": int(uid),
        "n_pass": int(res.n_pass),  # diagnostic only (not used in total score here)
        **res.scores,
    }

    # valid=1 if the key scores are finite
    valid = int(np.isfinite(record["score_pts_sum"]) and np.isfinite(record["score_wasserstein"]))
    return uid, record, valid, ecdf_sim


# =============================================================================
# Main
# =============================================================================

def main(
    dloops_dict: dict[int, pd.DataFrame],
    df_params: pd.DataFrame,
    changing_params: Dict[str, List[float]],
    donor_name: str,
    n_timepoints: int,
    n_cells: int,
    exp_df: pd.DataFrame,
    output_dir: str,
    num_workers: int = 8,
    plot: bool = False,
    plot_format: str = "pdf",
    # Scoring options
    ks_threshold: float = 0.50,  # Kolmogorov distance threshold for quick reject
    sd_floor: float = 0.0,
    top_n: int = 15,
    criteria: Optional[List[Tuple[str, str]]] = None,
    # Surrogate options
    do_surrogate: bool = True,
    n_candidates: int = 100_000,
    n_estimators: int = 200,
    max_depth: Optional[int] = None,
    min_samples_leaf: int = 5,
    max_features_clf: float | str = "sqrt",
    max_features_reg: float | str = 0.5,
    n_keep: int = 50,
    class_threshold: int = 5,
    prob_min: float = 0.6,
    diversity_min_dist: float = 0.15,
    random_state: int = 42,
    jitter_std: float = 0.03,
    pad_range: float = 0.05,
    exploit_ratio: float = 0.7,
    rf_n_jobs: int = 1,
) -> Dict[str, Any]:
    """
    Run DLE calibration for one donor.

    Returns:
      - path to a TSV with per-UID scores and total score,
      - optional path to surrogate suggestions,
      - basic counters for quick sanity checks.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    param_cols = list(changing_params.keys())

    # Evaluate all UIDs in parallel (map-reduce pattern)
    worker = partial(
        _process_one_dle,
        df_params=df_params,
        param_cols=param_cols,
        donor_name=donor_name,
        n_timepoints=int(n_timepoints),
        n_cells=int(n_cells),
        exp_df=exp_df,
        ks_threshold=float(ks_threshold),
        sd_floor=float(sd_floor),
    )

    results: Dict[int, Dict[str, Any]] = {}
    ecdfs: Dict[int, np.ndarray] = {}
    n_valid = 0
    with ThreadPoolExecutor(max_workers=min(int(num_workers), 12)) as ex:
        futs = [ex.submit(worker, item) for item in dloops_dict.items()]
        for f in tqdm(as_completed(futs), total=len(futs), desc="[DLE Calibration]", ncols=100, colour="blue"):
            uid, rec, valid, ecdf = f.result()
            if valid:
                results[int(uid)] = rec
                ecdfs[int(uid)] = ecdf
                n_valid += 1

    if n_valid == 0:
        print("[DLE] WARNING: no valid simulations.")
        return {"n_valid": 0}

    # Assemble a flat table of scores
    df_fit = pd.DataFrame.from_dict(results, orient="index").reset_index(drop=True)

    # -------------------------------
    # Simple, robust total score
    # -------------------------------
    # 1) Normalize each component by its p95 (robust scale; prevents unit issues)
    to_norm = ["score_pts_sum", "score_wasserstein"]
    for col in to_norm:
        p95 = df_fit[col].quantile(0.95)
        if np.isfinite(p95) and p95 > 0:
            df_fit[col + "_norm"] = df_fit[col] / p95
        else:
            df_fit[col + "_norm"] = df_fit[col]
        # clean inf/nan to a finite fallback (rare)
        nc = col + "_norm"
        q95 = df_fit[nc].quantile(0.95)
        df_fit[nc] = np.where(np.isfinite(df_fit[nc]), df_fit[nc], q95).astype(float)

    # 2) Fixed, readable weights (sum to 1)
    weights = {
        "score_pts_sum_norm":     0.50,  # local fit to experimental timepoints
        "score_wasserstein_norm": 0.50,  # global shape match on [0,1]
    }

    # 3) Aggregate; light tails control; smooth via log1p
    df_fit["score_total_raw"] = (
        weights["score_pts_sum_norm"]     * df_fit["score_pts_sum_norm"] +
        weights["score_wasserstein_norm"] * df_fit["score_wasserstein_norm"]
    )

    p99 = df_fit["score_total_raw"].quantile(0.99)
    if np.isfinite(p99) and p99 > 0:
        df_fit["score_total_raw"] = np.minimum(df_fit["score_total_raw"], p99)

    df_fit["score_total"] = np.log1p(df_fit["score_total_raw"])

    # Rank (use your helper or a simple ascending sort on score_total)
    if criteria is None:
        criteria = [("score_total", "asc")]
    df_fit = utils.rank_simulations(df=df_fit, criteria=criteria).reset_index(drop=True)

    # Persist scores table
    out_scores = os.path.join(output_dir, f"dle_calibration_{donor_name}_scores.tsv")
    df_fit.to_csv(out_scores, sep="\t", index=False)

    # Optional score profile plot
    score_cols = [c for c in df_fit.columns if c.startswith("score_") and not c.endswith("_norm")]
    try:
        plot_profiles(
            df_fit,
            os.path.join(output_dir, f"scores_dle_top_{int(top_n)}.{plot_format}"),
            top_n=int(top_n),
            score_cols=score_cols
        )
    except Exception as e:
        print(f"[DLE] Plotting skipped: {e}")

    # Optional overlay plots for the very top simulations
    if plot and len(df_fit) > 0:
        os.makedirs(os.path.join(output_dir, "scores_plots"), exist_ok=True)
        for k in range(min(int(top_n), len(df_fit))):
            uid = int(df_fit.iloc[k]["uid"])
            ecdf_sim = ecdfs.get(uid)
            if ecdf_sim is not None:
                _plot_ecdf(uid, ecdf_sim, exp_df, output_dir, donor_name, plot_format)

    # Optional surrogate to suggest next simulations
    out = {"scores_path": out_scores, "n_valid": int(n_valid)}
    if do_surrogate:
        sugg = rf.surrogate_suggest(
            df_fit=df_fit,
            param_cols=param_cols,
            n_candidates=n_candidates,
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features_clf=max_features_clf,
            max_features_reg=max_features_reg,
            n_keep=n_keep,
            class_target="n_pass",      # still useful as a gate for “reasonable” sims
            class_threshold=class_threshold,
            prob_min=prob_min,
            random_state=random_state,
            diversity_min_dist=diversity_min_dist,
            jitter_std=jitter_std,
            pad_range=pad_range,
            exploit_ratio=exploit_ratio,
            rf_n_jobs=rf_n_jobs,
        )
        sugg = utils.cast_param_types(sugg)  # snap to your grid before you export
        sugg_path = os.path.join(output_dir, "dle_surrogate_next_sims.tsv")
        sugg.to_csv(sugg_path, sep="\t", index=False)
        out["surrogate_path"] = sugg_path
        out["n_suggested"] = int(len(sugg))

    return out
