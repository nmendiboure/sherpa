from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler

# Project helper (kept for compatibility if you rely on it elsewhere)
import genomatch.utils as utils


# =============================================================================
# Config (minimal, explicit)
# =============================================================================

@dataclass(frozen=True)
class RFConfig:
    n_estimators: int = 250
    max_depth: Optional[int] = None
    min_samples_leaf: int = 5
    max_features_clf: str | float = "sqrt"
    max_features_reg: str | float = "log2"
    random_state: int = 42
    n_jobs: int = 1


@dataclass(frozen=True)
class SuggestConfig:
    n_candidates: int = 100_000
    n_keep: int = 50

    exploit_ratio: float = 0.7
    best_pool_cap: int = 200

    # Exploit step: move by +/- step_std * grid_size (in index space)
    step_std: float = 0.06

    # Class gate
    class_target: str = "n_pass"
    class_threshold: int = 5
    prob_min: float = 0.7

    # Acquisition
    acq_k: float = 0.75  # LCB strength (higher explores more)

    # Diversity
    diversity_min_dist: float = 0.15

    random_state: int = 42


# =============================================================================
# Small helpers
# =============================================================================

def _require_columns(df: pd.DataFrame, cols: Sequence[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns: {missing}")


def _prepare_allowed_values(
    allowed_values: Dict[str, Sequence[float]],
    param_cols: List[str],
) -> Dict[str, np.ndarray]:
    """
    Validate and convert allowed values to sorted float arrays.
    """
    grid: Dict[str, np.ndarray] = {}
    for p in param_cols:
        if p not in allowed_values:
            raise ValueError(f"allowed_values is missing param '{p}'")
        vals = allowed_values[p]
        if vals is None or len(vals) == 0:
            raise ValueError(f"allowed_values['{p}'] is empty")
        arr = np.array([float(v) for v in vals], dtype=float)
        arr = np.unique(arr)
        arr.sort()
        grid[p] = arr
    return grid


def _map_to_indices(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """
    Map continuous values to nearest index in sorted grid.
    """
    idx = np.searchsorted(grid, x, side="left")
    idx0 = np.clip(idx - 1, 0, len(grid) - 1)
    idx1 = np.clip(idx,     0, len(grid) - 1)

    v0 = grid[idx0]
    v1 = grid[idx1]
    choose1 = np.abs(x - v1) < np.abs(x - v0)
    return np.where(choose1, idx1, idx0).astype(int)


def _df_to_index_matrix(df: pd.DataFrame, param_cols: List[str], grid: Dict[str, np.ndarray]) -> np.ndarray:
    """
    Convert a df[param_cols] to an integer index matrix on the parameter grid.
    """
    mat = np.empty((len(df), len(param_cols)), dtype=int)
    for j, p in enumerate(param_cols):
        x = df[p].astype(float).to_numpy()
        mat[:, j] = _map_to_indices(x, grid[p])
    return mat


def _index_matrix_to_df(idx_mat: np.ndarray, param_cols: List[str], grid: Dict[str, np.ndarray]) -> pd.DataFrame:
    """
    Convert integer index matrix back to actual parameter values.
    """
    out = {}
    for j, p in enumerate(param_cols):
        out[p] = grid[p][idx_mat[:, j]]
    return pd.DataFrame(out)


def _sample_explore_indices(
    n: int,
    param_cols: List[str],
    grid: Dict[str, np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Uniform sampling on the discrete grid (independent across params).
    """
    d = len(param_cols)
    mat = np.empty((n, d), dtype=int)
    for j, p in enumerate(param_cols):
        m = len(grid[p])
        mat[:, j] = rng.integers(0, m, size=n, endpoint=False)
    return mat


def _sample_exploit_indices(
    best_idx_pool: np.ndarray,
    n: int,
    cfg: SuggestConfig,
    param_cols: List[str],
    grid: Dict[str, np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Pick seeds from best pool, then add gaussian steps in index space.
    """
    if n <= 0 or best_idx_pool.size == 0:
        return np.empty((0, len(param_cols)), dtype=int)

    d = len(param_cols)
    seeds = best_idx_pool[rng.integers(0, best_idx_pool.shape[0], size=n), :].copy()

    out = np.empty_like(seeds)
    for j, p in enumerate(param_cols):
        m = len(grid[p])
        step = rng.normal(loc=0.0, scale=cfg.step_std * max(1, m - 1), size=n)
        step = np.round(step).astype(int)
        out[:, j] = np.clip(seeds[:, j] + step, 0, m - 1)
    return out


def _fit_classifier(X01: np.ndarray, y: np.ndarray, rf: RFConfig) -> RandomForestClassifier:
    clf = RandomForestClassifier(
        n_estimators=rf.n_estimators,
        max_depth=rf.max_depth,
        min_samples_leaf=rf.min_samples_leaf,
        max_features=rf.max_features_clf,
        random_state=rf.random_state,
        n_jobs=rf.n_jobs,
        class_weight="balanced",
    )
    clf.fit(X01, y)
    return clf


def _fit_regressor(X01: np.ndarray, ylog: np.ndarray, rf: RFConfig) -> RandomForestRegressor:
    reg = RandomForestRegressor(
        n_estimators=rf.n_estimators,
        max_depth=rf.max_depth,
        min_samples_leaf=rf.min_samples_leaf,
        max_features=rf.max_features_reg,
        random_state=rf.random_state,
        n_jobs=rf.n_jobs,
    )
    reg.fit(X01, ylog)
    return reg


def _trees_mean_std(reg: RandomForestRegressor, X01: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    trees = getattr(reg, "estimators_", None)
    if not trees:
        mu = reg.predict(X01)
        sd = np.zeros_like(mu)
        return mu, sd
    preds = np.column_stack([t.predict(X01) for t in trees])
    return preds.mean(axis=1), preds.std(axis=1)


def _pick_diverse(
    df: pd.DataFrame,
    param_cols: List[str],
    scaler: MinMaxScaler,
    n_keep: int,
    min_dist: float,
) -> pd.DataFrame:
    """
    Greedy diversity selection in normalized [0,1]^d space.
    Assumes df already sorted by 'acq' ascending (best first).
    """
    if df.empty or n_keep <= 0:
        return df.iloc[0:0]

    Z = scaler.transform(df[param_cols])
    chosen = [0]  # take best first

    while len(chosen) < min(n_keep, len(df)):
        chosen_Z = Z[chosen, :]
        # distance from each point to nearest chosen point
        d = np.linalg.norm(Z[:, None, :] - chosen_Z[None, :, :], axis=2)
        dmin = d.min(axis=1)
        dmin[chosen] = -np.inf

        nxt = int(np.argmax(dmin))
        if not np.isfinite(dmin[nxt]) or dmin[nxt] < float(min_dist):
            break
        chosen.append(nxt)

    return df.iloc[chosen]


# =============================================================================
# Public API
# =============================================================================

def surrogate_suggest(
    df_fit: pd.DataFrame,
    param_cols: List[str],
    allowed_values: Dict[str, Sequence[float]],
    *,
    target_col: str = "score_total",
    class_target: str = "n_pass",
    class_threshold: int = 5,
    prob_min: float = 0.7,
    n_candidates: int = 100_000,
    n_keep: int = 50,
    exploit_ratio: float = 0.7,
    diversity_min_dist: float = 0.15,
    acq_k: float = 0.75,
    rf_n_estimators: int = 250,
    rf_max_depth: Optional[int] = None,
    rf_min_samples_leaf: int = 5,
    rf_max_features_clf: str | float = "sqrt",
    rf_max_features_reg: str | float = "log2",
    random_state: int = 42,
    rf_n_jobs: int = 1,
) -> pd.DataFrame:
    """
    Suggest next parameter sets strictly on the discrete grid given by allowed_values.

    Returns a dataframe with:
      param_cols + ['prob_pass','pred_log_mu','pred_log_sd','acq', f'pred_{target_col}', 'source']
    """
    if df_fit is None or df_fit.empty:
        return pd.DataFrame(columns=list(param_cols))

    _require_columns(df_fit, param_cols, "df_fit")
    _require_columns(df_fit, [target_col, class_target], "df_fit")

    # Prepare discrete grid (required)
    grid = _prepare_allowed_values(allowed_values, param_cols)

    # Convert df_fit params to nearest grid points (defensive)
    X_params = df_fit[param_cols].astype(float).copy()
    idx_fit = _df_to_index_matrix(X_params, param_cols, grid)
    X_grid = _index_matrix_to_df(idx_fit, param_cols, grid)

    # Scale to [0,1]^d for RF stability and diversity metric
    scaler = MinMaxScaler()
    X01 = scaler.fit_transform(X_grid[param_cols])

    # Labels
    y_real = df_fit[target_col].astype(float).to_numpy()
    n_pass = df_fit[class_target].astype(float).to_numpy()
    y_cls = (n_pass >= float(class_threshold)).astype(int)

    # If positives are too rare, relax class threshold automatically to keep the model learnable
    if y_cls.mean() < 0.10:
        thr_auto = np.quantile(n_pass, 0.75)
        y_cls = (n_pass >= thr_auto).astype(int)

    # RF configs
    rf_cfg = RFConfig(
        n_estimators=int(rf_n_estimators),
        max_depth=rf_max_depth,
        min_samples_leaf=int(rf_min_samples_leaf),
        max_features_clf=rf_max_features_clf,
        max_features_reg=rf_max_features_reg,
        random_state=int(random_state),
        n_jobs=int(rf_n_jobs),
    )

    # Fit models
    clf = _fit_classifier(X01, y_cls, rf_cfg)

    # Fit regressor on "good" region if possible; fallback to all if needed
    good = y_cls.astype(bool)
    if not np.any(good):
        good[:] = True
    y_log = np.log1p(y_real)
    reg = _fit_regressor(X01[good], y_log[good], rf_cfg)

    # Candidate generation in index space
    cfg = SuggestConfig(
        n_candidates=int(n_candidates),
        n_keep=int(n_keep),
        exploit_ratio=float(exploit_ratio),
        class_target=class_target,
        class_threshold=int(class_threshold),
        prob_min=float(prob_min),
        acq_k=float(acq_k),
        diversity_min_dist=float(diversity_min_dist),
        random_state=int(random_state),
    )

    rng = np.random.default_rng(cfg.random_state)

    n_exploit = int(round(cfg.exploit_ratio * cfg.n_candidates))
    n_explore = max(0, cfg.n_candidates - n_exploit)

    # Best pool for exploit seeds: use lowest target (lower is better)
    best_k = min(cfg.best_pool_cap, len(df_fit))
    best_rows = df_fit[target_col].astype(float).sort_values(ascending=True).index[:best_k]
    best_idx_pool = idx_fit[df_fit.index.get_indexer(best_rows), :]

    idx_exploit = _sample_exploit_indices(best_idx_pool, n_exploit, cfg, param_cols, grid, rng)
    idx_explore = _sample_explore_indices(n_explore, param_cols, grid, rng)

    idx_cand = np.vstack([idx_exploit, idx_explore]) if (len(idx_exploit) + len(idx_explore)) > 0 else np.empty((0, len(param_cols)), dtype=int)
    if idx_cand.size == 0:
        return pd.DataFrame(columns=list(param_cols))

    Xcand = _index_matrix_to_df(idx_cand, param_cols, grid)
    source = np.array(["exploit"] * len(idx_exploit) + ["explore"] * len(idx_explore), dtype=object)

    # Score candidates
    Xcand01 = scaler.transform(Xcand[param_cols])
    prob = clf.predict_proba(Xcand01)[:, 1]
    mu, sd = _trees_mean_std(reg, Xcand01)

    # LCB acquisition on log-score: lower is better
    acq = mu - cfg.acq_k * sd

    dfc = Xcand.copy()
    dfc["source"] = source
    dfc["prob_pass"] = prob
    dfc["pred_log_mu"] = mu
    dfc["pred_log_sd"] = sd
    dfc["acq"] = acq
    dfc[f"pred_{target_col}"] = np.expm1(mu)

    # Gate by prob_pass with adaptive relaxation
    thr = cfg.prob_min
    sel = pd.DataFrame()
    for _ in range(5):
        sel = dfc[dfc["prob_pass"] >= thr]
        if len(sel) >= max(10, int(0.2 * cfg.n_keep)):
            break
        thr *= 0.85
    if sel.empty:
        # fallback: take best by probability, then rank by acq
        sel = dfc.sort_values(["prob_pass", "acq"], ascending=[False, True]).head(max(cfg.n_keep * 3, 200))

    # Rank by acquisition (best first)
    sel = sel.sort_values("acq", ascending=True).reset_index(drop=True)

    # Diversity pick (single pass)
    out = _pick_diverse(sel, param_cols, scaler, cfg.n_keep, cfg.diversity_min_dist)

    # Top-up if diversity stops early
    if len(out) < cfg.n_keep:
        need = cfg.n_keep - len(out)
        remaining = sel.drop(out.index, errors="ignore").reset_index(drop=True)
        if not remaining.empty:
            extra = remaining.head(need)
            out = pd.concat([out, extra], ignore_index=True)

    # Final nice ordering
    keep_cols = (
        [f"pred_{target_col}", "prob_pass", "acq", "pred_log_mu", "pred_log_sd", "source"]
        + param_cols
    )
    out = out[keep_cols].copy()
    out = out.head(cfg.n_keep)

    # As a last safety, cast types to your project conventions if needed
    # (won't change values; they are already on-grid)
    out[param_cols] = utils.cast_param_types(out[param_cols])

    return out
