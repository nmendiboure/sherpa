from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.stats import ks_2samp
from tqdm import tqdm

import genomatch.utils as utils
from genomatch.analysis.calibration_dlc import cast_param_types


# ---------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------

def _safe_param_row(df_params: pd.DataFrame, uid: int, cols: List[str]) -> Dict[str, float]:
    row = df_params.loc[df_params["uid"].astype(int) == int(uid), cols]
    if row.empty:
        return {c: np.nan for c in cols}
    return {c: float(row.iloc[0][c]) for c in cols}


def ecdf_from_recomb_times(
    recomb_tp: np.ndarray,
    n_timepoints: int,
    n_cells: int,
) -> np.ndarray:
    """Return an ECDF on a fixed grid of length `n_timepoints` in [0,1].
    `recomb_tp` should be *normalized* times in [0,1] for cells that recombined.
    The ECDF is (#recombined at ≤t)/n_cells, so the final plateau ≤ 1.
    """
    if recomb_tp.size == 0:
        return np.zeros(n_timepoints, dtype=float)
    t_sorted = np.sort(recomb_tp)
    y = np.arange(1, t_sorted.size + 1, dtype=float) / float(max(1, n_cells))
    f = interp1d(t_sorted, y, kind="previous", bounds_error=False, fill_value=(0.0, y[-1]))
    grid = np.linspace(0.0, 1.0, n_timepoints)
    return np.clip(f(grid), 0.0, 1.0)


@dataclass
class ScoreResult:
    uid: int
    n_pass: int
    score_sum: float
    scores: Dict[str, float]


def score_ecdf_against_exp(
    ecdf_sim: np.ndarray,
    exp_df: pd.DataFrame,
    n_hours: int,
    sd_floor: float = 0.0,
    w_w1: float = 0.7,          # weight for Wasserstein (global shape)
    w_pts: float = 0.3,         # weight for pointwise chi^2 mean (fits the 5 points)
    enforce_monotone: bool = True,
) -> ScoreResult:
    """
    Compare a simulated ECDF to experimental ECDF points.
    Returns per-hour chi^2-like scores, wasserstein area, and a blended score_total.
    """
    n = int(ecdf_sim.size)
    denom = max(1, n - 1)
    grid = np.linspace(0.0, 1.0, n)

    # ----- experimental points -----
    t_frac = exp_df["time_frac"].to_numpy(float)
    means  = exp_df["mean"].to_numpy(float)
    sds    = exp_df["sd"].to_numpy(float)
    if sd_floor > 0:
        sds = np.maximum(sds, sd_floor)

    # Map experimental means on the same grid (piecewise-linear)
    # left/right use boundary means (no extrapolation surprises)
    exp_curve = np.interp(grid, t_frac, means, left=means[0], right=means[-1])

    # Optionally enforce monotonicity (ECDF should be non-decreasing)
    if enforce_monotone:
        exp_curve = np.maximum.accumulate(exp_curve)
    exp_curve = np.clip(exp_curve, 0.0, 1.0)

    # ----- pointwise chi^2 on the 5 timepoints (your original logic) -----
    idxs = np.clip((t_frac * denom).astype(int), 0, n - 1)
    dists = ((ecdf_sim[idxs] - means) / (sds + 1e-9)) ** 2  # shape: (#exp points,)

    scores: Dict[str, float] = {}
    for hr, d in zip(exp_df["time_hour"].to_numpy(int), dists):
        scores[f"score_calib_{int(hr)}_{int(n_hours)}"] = float(d)

    # Sum and mean (mean is scale-friendlier for blending)
    score_sum  = float(np.sum(dists))
    score_mean = float(np.mean(dists))

    # ----- Wasserstein (area between ECDFs) on [0,1] -----
    # In 1D with CDFs on same support, W1 = ∫ |Fsim - Fexp| dt
    score_w1 = float(np.trapz(np.abs(ecdf_sim - exp_curve), x=grid))

    # ----- blended total score (lower = better) -----
    # Keep it simple: blend Wasserstein (global shape) + mean chi^2 (match the 5 points)
    score_total = w_w1 * score_w1 + w_pts * score_mean

    # Success count: number of exp points within 1 SD (unchanged)
    n_pass = int(np.sum(dists <= 1.0))

    # Pack everything
    scores["score_sum"] = score_sum
    scores["score_pts_mean"] = score_mean
    scores["score_wasserstein"] = score_w1
    scores["score_total"] = score_total

    return ScoreResult(uid=-1, n_pass=n_pass, score_sum=score_total, scores=scores)


def plot_profiles(
        df: pd.DataFrame,
        output_path: str,
        top_n: int,
        score_cols: List[str]
) -> None:
    """
    Plot score profiles:
      - Background: all simulations as faint scatter (per-column for speed)
      - Foreground: top-N simulations as colored lines + a side panel with IDs/scores

    This version is optimized for large df (e.g., 16k x 50):
      * Replaces row-wise scatter (O[n_rows]) with column-wise scatter (O[n_cols])
      * Uses vectorized lookups for top-N lines and side panel
    """
    # --- Precompute / sanitize -------------------------------------------------
    x_labels = list(score_cols)
    x_ticks = np.arange(len(x_labels))
    n_rows = len(df)
    m_cols = len(x_labels)
    top_n = int(min(top_n, n_rows))

    # Numeric 2D array of the scores (rows = sims, cols = score metrics)
    # If your columns are already numeric, this is zero-copy or light-copy.
    vals = df.loc[:, x_labels].to_numpy(dtype=float, copy=False)

    # Subset for top-N (keep original order/head semantics)
    df_top = df.head(top_n)
    vals_top = vals[:top_n, :]

    # --- Figure layout ---------------------------------------------------------
    fig, (ax_plot, ax_text) = plt.subplots(1, 2, figsize=(16, 6), width_ratios=[4, 1])

    # --- Fast background scatter: one scatter per column ----------------------
    # This reduces ~16k scatter calls to ~50.
    # Also rasterize the background to keep vector output lightweight.
    for j in range(m_cols):
        xj = np.full(n_rows, x_ticks[j], dtype=float)
        sc = ax_plot.scatter(xj, vals[:, j], s=10, alpha=0.3, color="black", linewidths=0, zorder=1)
        sc.set_rasterized(True)  # helps a lot when saving PDFs/SVGs

    # --- Foreground: top-N colored line profiles ------------------------------
    palette = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628", "#f781bf", "#999999",
               "#8dd3c7", "#bebada", "#fb8072", "#80b1d3", "#fdb462", "#b3de69", "#fccde5", "#d9d9d9",
               "#bc80bd", "#ccebc5", "#1f78b4", "#6a3d9a"]
    colors = [palette[i % len(palette)] for i in range(top_n)]

    for i in range(top_n):
        ax_plot.plot(x_ticks, vals_top[i], color=colors[i], alpha=0.9, linewidth=1.8, zorder=2)

    # --- Axes cosmetics --------------------------------------------------------
    ax_plot.set_xticks(x_ticks)
    ax_plot.set_xticklabels(x_labels, rotation=45, ha="right")
    ax_plot.set_yscale("log")
    ax_plot.set_ylabel("Score values (log scale)")
    ax_plot.set_title(f"Score profiles (top {top_n} simulation{'s' if top_n > 1 else ''})")
    ax_plot.grid(True, linestyle="--", alpha=0.5)

    # --- Right panel: compact text info for top-N ------------------------------
    ax_text.axis("off")
    ax_text.text(0.0, 1.0, f"Top {top_n} optimal:", fontsize=11, va="top", ha="left", family="monospace")
    ax_text.text(0.0, 0.95, "-" * 25, fontsize=11, va="top", ha="left", family="monospace")

    # Vectorized fetch with safe fallbacks
    if "uid" in df_top.columns:
        uids = df_top["uid"].to_numpy()
    else:
        uids = df_top.index.to_numpy()

    n_pass = df_top["n_pass"].to_numpy() if "n_pass" in df_top.columns else np.full(top_n, -1, dtype=int)
    score_sum = df_top["score_sum"].to_numpy() if "score_sum" in df_top.columns else np.full(top_n, np.nan, dtype=float)

    y_pos = 0.90
    line_h = 0.08
    for i in range(top_n):
        uid_i = int(uids[i]) if not pd.isna(uids[i]) else -1
        n_i = int(n_pass[i]) if not pd.isna(n_pass[i]) else -1
        s_i = float(score_sum[i]) if not pd.isna(score_sum[i]) else float("nan")
        ax_text.text(
            0.0, y_pos - i * line_h, f"{uid_i:<8} n={n_i} s={s_i:.3f}",
            fontsize=11, color=colors[i], va="top", ha="left", family="monospace"
        )

    # --- Save ------------------------------------------------------------------
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------
# Worker (per UID)
# ---------------------------------------------------------------------

def _process_one_dle(
    item: Tuple[int, pd.DataFrame],
    df_params: pd.DataFrame,
    param_cols: List[str],
    donor_name: str,
    n_timepoints: int,
    n_cells: int,
    exp_df: pd.DataFrame,
    ks_threshold: float,
    sd_floor: float,
) -> Tuple[int, Dict[str, Any], int, Optional[np.ndarray]]:
    uid, df_stats = item

    # Extract per‑cell recombination times for the right donor
    try:
        recomb_t = df_stats.loc[:, 't_recombination'].to_numpy(float)
        recomb_d = df_stats.loc[:, 'donor'].astype(str).to_numpy()
    except Exception:
        return uid, {}, 0, None

    mask = (recomb_d == donor_name.upper())
    t = recomb_t[mask]
    t = t[~np.isnan(t)]
    if t.size == 0:
        return uid, {}, 0, None

    # Normalize to [0,1] by total timepoints
    t_norm = np.clip(t / float(max(1, n_timepoints)), 0.0, 1.0)

    # Simulated ECDF on a fixed grid
    ecdf_sim = ecdf_from_recomb_times(t_norm, n_timepoints=n_timepoints, n_cells=int(n_cells))

    # Early reject by KS distance between full ECDF curves (optional but cheap)
    stat, _ = ks_2samp(ecdf_sim, exp_df["mean"].to_numpy(float))
    if stat > float(ks_threshold):
        return uid, {}, 0, ecdf_sim

    # Pointwise scoring on experimental timepoints
    res = score_ecdf_against_exp(
        ecdf_sim=ecdf_sim,
        exp_df=exp_df,
        n_hours=int(exp_df["time_hour"].max()),
        sd_floor=sd_floor,
    )

    pvals = _safe_param_row(df_params, uid, param_cols)
    record: Dict[str, Any] = {
        **pvals,
        "uid": int(uid),
        "n_pass": int(res.n_pass),
        **res.scores,
    }

    valid = int(np.isfinite(record["score_sum"]))
    return uid, record, valid, ecdf_sim


def _plot_ecdf(uid: int, ecdf_sim: np.ndarray, exp_df: pd.DataFrame, out_dir: str, donor: str, fmt: str) -> None:
    os.makedirs(os.path.join(out_dir, "scores_plots"), exist_ok=True)
    x = np.linspace(0.0, 1.0, ecdf_sim.size)
    plt.figure(figsize=(10, 6))
    plt.plot(x, ecdf_sim, lw=3, label="Sim ECDF")
    plt.errorbar(exp_df["time_frac"], exp_df["mean"], yerr=exp_df["sd"], fmt='o', capsize=4, label="Exp ECDF")
    plt.xlabel("Normalized time")
    plt.ylabel("ECDF")
    plt.grid(True, alpha=0.3)
    plt.legend()
    path = os.path.join(out_dir, "scores_plots", f"{uid}_{donor}_scores_dle.{fmt}")
    plt.savefig(path, bbox_inches='tight', dpi=300)
    plt.close()


# ---------------------------------------------------------------------
# Simple surrogate for next runs (RandomForest)
# ---------------------------------------------------------------------

def surrogate_suggest(
    df_fit: pd.DataFrame,
    param_cols: List[str],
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
    target_col: str = "score_total",  # lower is better
    fallback_cols: str = "score_sum"  # try these if target_col missing
) -> pd.DataFrame:
    """
    DLC-style surrogate for DLE:
      - Classifier on pass/not-pass (n_pass >= threshold) to gate candidates.
      - Regressor on log1p(score_sum) for ranking in the good region.
      - Candidates = exploit (around best) + explore (uniform padded box).
      - Acquisition for minimization: acq = mu_log - k * sigma_log.
      - Diversity: greedy max–min in [0,1]^d.

    Returns a DataFrame with param cols + prob_pass, pred_score_sum, acq, etc.
    """
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MinMaxScaler

    rng = np.random.default_rng(random_state)
    rng_exploit = np.random.default_rng(random_state + 1)
    rng_explore = np.random.default_rng(random_state + 2)

    # ----- choose target column (lower = better) -----
    tgt = target_col if target_col in df_fit.columns else None
    if tgt is None:
        tgt = fallback_cols if isinstance(fallback_cols, str) else None
    if tgt is None:
        raise ValueError(f"No target column found. Tried: {target_col} + {fallback_cols}")

    # ----- training data -----
    X = df_fit[param_cols].copy()
    y_real = df_fit[tgt].astype(float).values  # minimization target
    y_cls_raw = df_fit[class_target].astype(int).values

    # positives: n_pass >= threshold (adapt if too rare)
    pos_mask = (y_cls_raw >= int(class_threshold))
    if pos_mask.mean() < 0.10:
        thr = np.quantile(y_cls_raw, 0.75)
        pos_mask = (y_cls_raw >= thr)
    if pos_mask.sum() == 0:
        thr = np.quantile(y_cls_raw, 2/3)
        pos_mask = (y_cls_raw >= thr)
    y_cls = pos_mask.astype(int)

    # ----- classifier -----
    X_tr, X_te, c_tr, c_te = train_test_split(X, y_cls, test_size=0.25, random_state=random_state, stratify=y_cls)
    cls = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_state,
    ).fit(X_tr, c_tr)

    # ----- regressor (log-space) on good region if present -----
    good_idx = np.where(pos_mask)[0]
    if len(good_idx) < 50:
        X_reg = X
        y_reg = np.log1p(y_real)
    else:
        X_reg = X.iloc[good_idx]
        y_reg = np.log1p(y_real[good_idx])

    reg = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        max_features=max_features,
        n_jobs=-1,
        random_state=random_state,
    ).fit(X_reg, y_reg)

    # ----- candidate generation: exploit + explore -----
    ranges = {c: (float(X[c].min()), float(X[c].max())) for c in param_cols}

    def sample_uniform(n: int) -> pd.DataFrame:
        cols = []
        for c in param_cols:
            lo, hi = ranges[c];
            w = hi - lo
            vals = rng_explore.uniform(lo - pad_range * w, hi + pad_range * w, size=n)
            vals = np.clip(vals, 0, None)  # <= ensure non-negative
            cols.append(vals)
        return pd.DataFrame(np.column_stack(cols), columns=param_cols)

    # exploit: jitter around best observed (lowest score_sum)
    nexp = n_candidates // 2
    best_k = min(200, len(df_fit))
    if best_k > 0 and nexp > 0:
        best = df_fit.sort_values("score_sum", ascending=True).head(best_k)[param_cols].to_numpy()
        idx = rng_exploit.integers(0, best.shape[0], size=nexp)
        cols = []
        for j, c in enumerate(param_cols):
            lo, hi = ranges[c];
            w = (hi - lo)
            jitter = rng_exploit.normal(0.0, jitter_std, size=len(idx)) * w
            vals = np.clip(best[idx, j] + jitter, lo, hi)
            vals = np.clip(vals, 0, None)  # <= ensure non-negative
            cols.append(vals)
        C_exploit = pd.DataFrame(np.column_stack(cols), columns=param_cols)
    else:
        C_exploit = sample_uniform(nexp)

    C_explore = sample_uniform(n_candidates - len(C_exploit))
    C = pd.concat([C_exploit, C_explore], ignore_index=True)
    C["source"] = (["exploit"] * len(C_exploit)) + (["explore"] * len(C_explore))

    # ----- predictions + acquisition -----
    C["prob_pass"] = cls.predict_proba(C[param_cols])[:, 1]
    # per-tree preds (log-space) to get mean & std
    C_np = C[param_cols].to_numpy()
    preds_log = np.column_stack([t.predict(C_np) for t in reg.estimators_])
    mu_log = preds_log.mean(axis=1); sd_log = preds_log.std(axis=1)

    C["_pred_log_mu"] = mu_log
    C["_pred_log_sd"] = sd_log
    C["pred_score_sum"] = np.expm1(mu_log)
    C["acq"] = mu_log - acq_k * sd_log

    # guard rails
    ymax = float(np.quantile(y_real, 0.99))
    C["pred_score_sum"] = C["pred_score_sum"].clip(upper=max(5 * ymax, ymax + 10.0))
    C = C.drop_duplicates(subset=param_cols, keep="first")

    # ----- probability gate (adaptive) -----
    need = max(n_keep * 10, n_keep)
    pm = float(prob_min)
    sel = C.loc[C["prob_pass"] >= pm]
    while len(sel) < need and pm > 0.05:
        pm = max(0.05, pm - 0.1)
        sel = C.loc[C["prob_pass"] >= pm]
    if len(sel) < need:
        sel = C  # fallback

    sel = sel.sort_values(["acq", "prob_pass", "pred_score_sum"], ascending=[True, False, True])

    # ----- diversity with quotas (exploit/explore) -----
    quota_exploit = int(round(exploit_ratio * n_keep))
    quota_explore = max(0, n_keep - quota_exploit)

    def pick_diverse(df_src: pd.DataFrame, quota: int) -> pd.DataFrame:
        if quota <= 0 or df_src.empty:
            return df_src.head(0)
        scaler = MinMaxScaler().fit(df_src[param_cols])
        Z = scaler.transform(df_src[param_cols])
        keep = []
        dmin = float(diversity_min_dist)
        for i, z in enumerate(Z):
            if not keep:
                keep.append(i); continue
            d = np.linalg.norm(Z[keep] - z, axis=1).min()
            if d >= dmin:
                keep.append(i)
            if i == len(Z) - 1 and len(keep) < quota and dmin > 0.02:
                dmin *= 0.7
                keep = [0]
                for j, z2 in enumerate(Z[1:], start=1):
                    d2 = np.linalg.norm(Z[keep] - z2, axis=1).min()
                    if d2 >= dmin:
                        keep.append(j)
        return df_src.iloc[keep].head(quota)

    sel_exploit = pick_diverse(sel[sel["source"] == "exploit"], quota_exploit)
    sel_explore = pick_diverse(sel[sel["source"] == "explore"], quota_explore)
    out = pd.concat([sel_exploit, sel_explore], ignore_index=True)

    if len(out) < n_keep:
        rest = sel.drop(out.index, errors="ignore")
        out = pd.concat([out, pick_diverse(rest, n_keep - len(out))], ignore_index=True)

    out.sort_values(["acq", "prob_pass", "pred_score_sum"], ascending=[True, False, True], inplace=True)

    cols_front = ["pred_score_sum", "prob_pass", "acq", "_pred_log_mu", "_pred_log_sd", "source"]
    other = [c for c in out.columns if c not in cols_front]
    return out[cols_front + other].head(n_keep)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main(
    summary_df_list: List[Tuple[int, pd.DataFrame]],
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
    ks_threshold: float = 0.50, # KS distance threshold for early reject; trade off, staying permissive
    sd_floor: float = 0.0,
    top_n: int = 15,
    # Surrogate options
    do_surrogate: bool = True,
    n_candidates: int = 100_000,
    n_estimators: int = 200,
    max_depth: Optional[int] = None,
    min_samples_leaf: int = 5,
    max_features: float | str = "sqrt",
    n_keep: int = 50,
    class_threshold: int = 5,
    prob_min: float = 0.6,
    diversity_min_dist: float = 0.15,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run DLE calibration.

    Parameters mirror the DLC module but use ECDF comparison instead of time‑series fitting.
    Returns a dict with paths and a small stats summary.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    param_cols = list(changing_params.keys())

    # Parallel evaluation per UID
    fn = partial(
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
    with ProcessPoolExecutor(max_workers=int(num_workers)) as ex:
        futs = [ex.submit(fn, item) for item in summary_df_list]
        for f in tqdm(as_completed(futs), total=len(futs), desc="[DLE Calibration]", ncols=100, colour="blue"):
            uid, rec, valid, ecdf = f.result()
            if valid:
                results[int(uid)] = rec
                ecdfs[int(uid)] = ecdf
                n_valid += 1

    if n_valid == 0:
        print("[WARN] No valid simulations for DLE calibration.")
        return {"n_valid": 0}

    # Rank simulations (use your helper if available, otherwise simple sort)
    df_fit = pd.DataFrame.from_dict(results, orient="index").reset_index(drop=True)
    if utils and hasattr(utils, "rank_simulations"):
        df_fit = utils.rank_simulations(
            results,
            criteria=[
                ("n_pass", "descending"),
                ("score_wasserstein", "ascending"),
                ("score_pts_mean", "ascending"),
                ("score_sum", "ascending")],
        )
    else:
        df_fit = df_fit.sort_values(["n_pass", "score_sum"], ascending=[False, True]).reset_index(drop=True)

    out_scores = os.path.join(output_dir, f"dle_calibration_{donor_name}_scores.tsv")
    df_fit.to_csv(out_scores, sep="\t", index=False)

    out = {"scores_path": out_scores, "n_valid": int(n_valid)}

    print(f"[DLE] Plotting score profiles for top {top_n}…")
    score_cols = [c for c in df_fit.columns if c.startswith("score_")]
    plot_profiles(
        df_fit, os.path.join(output_dir, f"scores_dle_top_{top_n}.{plot_format}"), top_n=top_n, score_cols=score_cols
    )

    # Optional plot of the best simulation
    if plot and len(df_fit) > 0:
        for u in range(top_n):
            if u >= len(df_fit):
                break
            uid = int(df_fit.iloc[u]["uid"])
            ecdf_sim = ecdfs[uid]
            _plot_ecdf(
                uid=uid,
                ecdf_sim=ecdf_sim,
                exp_df=exp_df,
                out_dir=output_dir,
                donor=donor_name,
                fmt=plot_format
            )


    # Optional surrogate suggestions
    if do_surrogate:
        sugg = surrogate_suggest(
            df_fit=df_fit,
            param_cols=param_cols,
            n_candidates=n_candidates,
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            n_keep=n_keep,
            class_target="n_pass",
            class_threshold=class_threshold,
            prob_min=prob_min,
            random_state=random_state,
            diversity_min_dist=diversity_min_dist,
        )
        sugg_path = os.path.join(output_dir, f"dle_surrogate_next_sims.tsv")
        sugg = cast_param_types(sugg)
        sugg.to_csv(sugg_path, sep="\t", index=False)
        out["surrogate_path"] = sugg_path
        out["n_suggested"] = int(len(sugg))

    return out