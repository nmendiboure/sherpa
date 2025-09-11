"""
Surrogate search (RF-based) — compact, fast, and versatile
=========================================================

This module provides a single, clear entry point — `surrogate_suggest` — that
covers your main use cases for **DLC/DLE** and any future metric set:

- Train a **two-head RF surrogate** on the fly:
  - **Classifier**: predicts the probability to meet a pass criterion (e.g.,
    `n_pass >= class_threshold`).
  - **Regressor**: predicts the (log) target score (e.g., `score_total`),
    lower is better.
- Generate **candidate parameters** via an Exploit+Explore scheme,
  respecting the project’s parameter grid/types via `utils.cast_param_types`.
- Score candidates with an **acquisition** function (default **LCB** on the
  log-score): `acq = mu - k * sd`. Lower is better.
- Select **diverse** top suggestions in normalized space (MinMax scaler).

Guiding principles
------------------
- **Backwards-compatible**: the `surrogate_suggest` signature preserves your
  current arguments so DLC/DLE modules can keep calling it.
- **Not a gas factory**: a single source file, clean dataclasses, minimal
  helpers, fast vectorized operations — nothing exotic.
- **Deterministic** given `random_state`.


Assumptions & conventions
-------------------------
- **Lower is better** for the target (e.g., `score_total`).
- `df_fit` contains **parameter columns** (listed in `param_cols`), as well as
  columns for the **class target** (e.g., `n_pass`) and the **regression target**
  (e.g., `score_total`).
- `utils.cast_param_types` clamps/snaps to the project’s parameter grid and
  dtypes. If a param’s min/max is available in `utils.DF_PARAMS`, it is used to
  define candidate ranges; otherwise, observed (min, max) in `df_fit` are used.


"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler

# Project helpers (must exist in your tree)
import genomatch.utils as utils


# =============================================================================
# Dataclasses (clean configuration)
# =============================================================================

@dataclass
class RFParams:
    """Hyperparameters for Random Forest models (classifier & regressor)."""
    n_estimators: int = 300
    max_depth: Optional[int] = None
    min_samples_leaf: int = 5
    max_features_clf: float | str = "sqrt"
    max_features_reg: float | str = "log2"
    random_state: int = 42
    n_jobs: int = 1


@dataclass
class SuggestConfig:
    """Candidate generation, acquisition, and selection configuration."""
    # Candidate generation
    n_candidates: int = 100_000
    exploit_ratio: float = 0.7
    jitter_std: float = 0.03      # relative to parameter range
    pad_range: float = 0.05       # extend explore box by ±pad_range
    best_pool_cap: int = 200      # top-K used to sample exploit seeds

    # Classification gate
    class_target: str = "n_pass"
    class_threshold: int = 5
    prob_min: float = 0.6         # min probability to keep; adaptively relaxed

    # Acquisition (on log-score)
    acq_kind: str = "lcb"         # {'lcb','ei','pi'}
    acq_k: float = 0.75           # LCB k (higher explores more)

    # Diversity
    diversity_min_dist: float = 0.15  # in normalized [0,1]^d

    # Final selection
    n_keep: int = 50

    # Reproducibility
    random_state: int = 42


# =============================================================================
# Core RF fitters
# =============================================================================

def _fit_rf_regressor(X: pd.DataFrame, y: np.ndarray, p: RFParams) -> RandomForestRegressor:
    rf = RandomForestRegressor(
        n_estimators=p.n_estimators,
        max_depth=p.max_depth,
        min_samples_leaf=p.min_samples_leaf,
        max_features=p.max_features_reg,
        n_jobs=p.n_jobs,
        random_state=p.random_state,
    )
    rf.fit(X, y)
    return rf


def _fit_rf_classifier(X: pd.DataFrame, y: np.ndarray, p: RFParams) -> RandomForestClassifier:
    clf = RandomForestClassifier(
        n_estimators=p.n_estimators,
        max_depth=p.max_depth,
        min_samples_leaf=p.min_samples_leaf,
        max_features=p.max_features_clf,
        n_jobs=p.n_jobs,
        random_state=p.random_state,
        class_weight="balanced",
    )
    clf.fit(X, y)
    return clf


# =============================================================================
# Utility helpers
# =============================================================================

def _get_target_column(df: pd.DataFrame, target_col: Optional[str], fallback_cols: str | Sequence[str]) -> str:
    if target_col and target_col in df.columns:
        return target_col
    if isinstance(fallback_cols, str) and fallback_cols in df.columns:
        return fallback_cols
    if isinstance(fallback_cols, (list, tuple)):
        for c in fallback_cols:
            if c in df.columns:
                return c
    raise ValueError("No valid target column found in df_fit.")


def _make_ranges(df: pd.DataFrame, param_cols: List[str]) -> Dict[str, Tuple[float, float]]:
    """Return (lo, hi) per parameter using DF_PARAMS if available; fallback to observed.
    Ensures a non-degenerate interval.
    """
    ranges: Dict[str, Tuple[float, float]] = {}
    for c in param_cols:
        if (hasattr(utils, "DF_PARAMS") and c in getattr(utils, "DF_PARAMS").index
            and pd.notna(utils.DF_PARAMS.loc[c, "min"]) and pd.notna(utils.DF_PARAMS.loc[c, "max"])):
            lo = float(utils.DF_PARAMS.loc[c, "min"])  # type: ignore[attr-defined]
            hi = float(utils.DF_PARAMS.loc[c, "max"])  # type: ignore[attr-defined]
        else:
            lo = float(df[c].min())
            hi = float(df[c].max())
        if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
            m = float(df[c].median()) if np.isfinite(float(df[c].median())) else 0.0
            lo, hi = (m - 1.0, m + 1.0)
        ranges[c] = (lo, hi)
    return ranges


def _exploit_candidates(df_fit: pd.DataFrame, param_cols: List[str], ranges: Dict[str, Tuple[float, float]],
                        n: int, cfg: SuggestConfig, rng: np.random.Generator) -> pd.DataFrame:
    if n <= 0:
        return pd.DataFrame(columns=param_cols)
    best_k = min(cfg.best_pool_cap, len(df_fit))
    if best_k == 0:
        return pd.DataFrame(columns=param_cols)
    top = df_fit.sort_values(cfg_target_col(df_fit), ascending=True).head(best_k)[param_cols].to_numpy(copy=True)
    idx = rng.integers(0, top.shape[0], size=n)
    mat = np.empty((n, len(param_cols)), dtype=float)
    for j, c in enumerate(param_cols):
        lo, hi = ranges[c]; w = hi - lo
        jit = rng.normal(0.0, cfg.jitter_std * w, size=n)
        mat[:, j] = np.clip(top[idx, j] + jit, lo, hi)
    X = pd.DataFrame(mat, columns=param_cols)
    return utils.cast_param_types(X)  # snap/clamp before scoring


def _explore_candidates(param_cols: List[str], ranges: Dict[str, Tuple[float, float]],
                        n: int, cfg: SuggestConfig, rng: np.random.Generator) -> pd.DataFrame:
    if n <= 0:
        return pd.DataFrame(columns=param_cols)
    mat = np.empty((n, len(param_cols)), dtype=float)
    for j, c in enumerate(param_cols):
        lo, hi = ranges[c]; w = hi - lo
        mat[:, j] = rng.uniform(lo - cfg.pad_range * w, hi + cfg.pad_range * w, size=n)
    X = pd.DataFrame(mat, columns=param_cols)
    return utils.cast_param_types(X)  # snap/clamp before scoring


def _trees_mean_std(rf: RandomForestRegressor, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    trees = getattr(rf, "estimators_", None)
    if not trees:
        mu = rf.predict(X)
        sd = np.zeros_like(mu)
        return mu, sd
    preds = np.column_stack([t.predict(X) for t in trees])
    return preds.mean(axis=1), preds.std(axis=1)


def _acquisition(mu: np.ndarray, sd: np.ndarray, kind: str, k: float) -> np.ndarray:
    """Acquisition on log-target; smaller is better.
    - 'lcb': Lower Confidence Bound: mu - k * sd
    - 'ei' : Expected Improvement vs. best(mu)
    - 'pi' : Probability of Improvement vs. best(mu)
    """
    kind = (kind or "lcb").lower()
    if kind == "lcb":
        return mu - float(k) * sd
    best = np.nanmin(mu)
    den = sd + 1e-12
    z = (best - mu) / den
    # Normal CDF/PDF approximations (sufficient here)
    cdf = 0.5 * (1.0 + np.erf(z / np.sqrt(2.0)))
    pdf = (1.0 / np.sqrt(2.0 * np.pi)) * np.exp(-0.5 * z**2)
    if kind == "ei":
        return -( (best - mu) * cdf + den * pdf )  # negate so that smaller is better
    if kind == "pi":
        return -cdf
    # default fallback
    return mu - float(k) * sd


def _pick_diverse(block: pd.DataFrame, k: int, scaler: MinMaxScaler,
                  param_cols: List[str], min_dist: float) -> pd.DataFrame:
    if k <= 0 or block.empty:
        return block.iloc[0:0]
    Z = pd.DataFrame(scaler.transform(block[param_cols]), columns=param_cols, index=block.index).to_numpy()
    acq_vals = block["acq"].to_numpy()
    # start with best acq
    start_idx = int(np.argmin(acq_vals))
    picked = [start_idx]
    picked_idx = [block.index[start_idx]]
    while len(picked) < min(k, len(block)):
        d = np.linalg.norm(Z[:, None, :] - Z[np.array(picked)][None, :, :], axis=2)
        dmin = d.min(axis=1)
        dmin[picked] = -np.inf
        nxt = int(np.argmax(dmin))
        if np.isfinite(dmin[nxt]) and dmin[nxt] >= float(min_dist):
            picked.append(nxt)
            picked_idx.append(block.index[nxt])
        else:
            break
    return block.loc[picked_idx]


def cfg_target_col(df_fit: pd.DataFrame) -> str:
    # convenience: prefer 'score_total' if present
    return "score_total" if "score_total" in df_fit.columns else ("score_sum" if "score_sum" in df_fit.columns else df_fit.columns[-1])


# =============================================================================
# Public API — single entry point
# =============================================================================

def surrogate_suggest(
    df_fit: pd.DataFrame,
    param_cols: List[str],
    *,
    # Candidate/selection config
    n_candidates: int = 100_000,
    n_keep: int = 50,
    exploit_ratio: float = 0.7,
    jitter_std: float = 0.03,
    pad_range: float = 0.05,
    diversity_min_dist: float = 0.15,
    # Class gate
    class_target: str = "n_pass",
    class_threshold: int = 5,
    prob_min: float = 0.6,
    # Regression/acquisition
    n_estimators: int = 300,
    max_depth: Optional[int] = None,
    min_samples_leaf: int = 5,
    max_features_clf: float | str = "sqrt",
    max_features_reg: float | str = "log2",
    acq_k: float = 0.75,
    acq_kind: str = "lcb",
    # Targets & fallbacks
    target_col: str = "score_total",
    fallback_cols: str | List[str] = "score_sum",
    # Repro/parallel
    random_state: int = 42,
    rf_n_jobs: int = 1,
    # Optional hooks
    constraints: Optional[Iterable[Callable[[pd.DataFrame], pd.DataFrame]]] = None,
    fixed_params: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """Suggest the next simulations via a two-head RF surrogate.

    Returns
    -------
    pd.DataFrame with columns:
      - parameters (param_cols)
      - 'prob_pass'  : classifier probability
      - 'pred_log_mu': regressor mean (log space)
      - 'pred_log_sd': regressor std (between trees)
      - 'acq'        : acquisition value (lower is better)
      - f'pred_{tgt}': predicted target in real space (exp1 of log-mu)
      - 'source'     : {'exploit','explore'}
    """
    # ---------- sanity & targets ----------
    if df_fit.empty:
        return pd.DataFrame(columns=list(param_cols))

    tgt = _get_target_column(df_fit, target_col, fallback_cols)

    # Feature matrix (cast to project grid/types for stability)
    X = df_fit[param_cols].copy()
    X = utils.cast_param_types(X)

    # Labels
    y_real = df_fit[tgt].astype(float).to_numpy()
    if class_target not in df_fit.columns:
        raise ValueError(f"class_target '{class_target}' not found in df_fit.")
    npass = df_fit[class_target].astype(float).to_numpy()

    # Positives (robust to rarity)
    pos = npass >= float(class_threshold)
    if np.mean(pos) < 0.10:
        thr_auto = np.quantile(npass, 0.75)
        pos = npass >= thr_auto
    good = pos.astype(bool)

    # Normalize features to [0,1]^d for RF stability and diversity metric
    scaler = MinMaxScaler()
    X01 = pd.DataFrame(scaler.fit_transform(X), columns=param_cols, index=X.index)

    # ---------- RF hyperparams ----------
    rf_params = RFParams(
        n_estimators=int(n_estimators),
        max_depth=max_depth,
        min_samples_leaf=int(min_samples_leaf),
        max_features_clf=max_features_clf,
        max_features_reg=max_features_reg,
        random_state=int(random_state),
        n_jobs=int(rf_n_jobs),
    )

    # ---------- Classifier (gate) ----------
    clf = _fit_rf_classifier(X01, good.astype(int), rf_params)

    # ---------- Regressor on log-target within good region ----------
    if not np.any(good):
        good = np.ones_like(good, dtype=bool)
    ylog = np.log1p(y_real)
    reg = _fit_rf_regressor(X01.loc[good], ylog[good], rf_params)

    # ---------- Candidate ranges ----------
    ranges = _make_ranges(X, param_cols)

    # ---------- Candidate generation (Exploit + Explore) ----------
    rng_exploit = np.random.default_rng(random_state + 1)
    rng_explore = np.random.default_rng(random_state + 2)

    n_exploit = int(round(float(exploit_ratio) * int(n_candidates)))
    n_explore = max(0, int(n_candidates) - n_exploit)

    # Keep a copy of df_fit sorted by target for exploit sampling
    df_sorted = df_fit.sort_values(tgt, ascending=True)

    # Temporarily set global accessor for exploit helper
    def cfg_target_col_local(_: pd.DataFrame) -> str:
        return tgt
    global cfg_target_col
    _old_cfg_target_col = cfg_target_col
    cfg_target_col = cfg_target_col_local  # redirect inside helper

    X_exploit = _exploit_candidates(df_sorted, param_cols, ranges, n_exploit,  # type: ignore[arg-type]
                                    SuggestConfig(best_pool_cap=200, jitter_std=jitter_std), rng_exploit)
    cfg_target_col = _old_cfg_target_col  # restore

    X_explore = _explore_candidates(param_cols, ranges, n_explore,  # type: ignore[arg-type]
                                    SuggestConfig(pad_range=pad_range), rng_explore)

    # Merge + (optional) fix some params
    X_exploit["source"] = "exploit"
    X_explore["source"] = "explore"
    Xcand = pd.concat([X_exploit, X_explore], ignore_index=True)
    Xcand = Xcand.reindex(columns=param_cols + ["source"])

    if fixed_params:
        for k, v in fixed_params.items():
            if k in Xcand.columns:
                Xcand[k] = float(v)
        # re-cast in case fixed values hit discrete grids
        Xcand[param_cols] = utils.cast_param_types(Xcand[param_cols])

    # Apply optional constraints sequentially
    if constraints:
        for fn in constraints:
            Xcand = fn(Xcand)
            if Xcand.empty:
                return pd.DataFrame(columns=list(param_cols))

    # ---------- Score candidates ----------
    Xcand01 = pd.DataFrame(scaler.transform(Xcand[param_cols]), columns=param_cols)
    Xcand01_arr = Xcand01.to_numpy()

    prob = clf.predict_proba(Xcand01)[:, 1]
    mu, sd = _trees_mean_std(reg, Xcand01_arr)
    acq = _acquisition(mu, sd, acq_kind, acq_k)

    dfc = Xcand.copy()
    dfc["prob_pass"]   = prob
    dfc["pred_log_mu"] = mu
    dfc["pred_log_sd"] = sd
    dfc["acq"]         = acq
    dfc[f"pred_{tgt}"] = np.expm1(mu)

    # ---------- Probability gating (auto-relax if too strict) ----------
    thr = float(prob_min)
    sel = pd.DataFrame()
    for _ in range(5):
        sel = dfc[dfc["prob_pass"] >= thr]
        if len(sel) >= max(5, int(0.2 * n_keep)):
            break
        thr *= 0.85
    if sel.empty:
        sel = dfc.nlargest(max(n_keep, 50), columns=["prob_pass"])  # graceful fallback

    # ---------- Diversity split between exploit/explore ----------
    keep_exploit = int(round(float(exploit_ratio) * int(n_keep)))
    keep_explore = int(n_keep) - keep_exploit

    sel_exploit = _pick_diverse(sel[sel["source"] == "exploit"], keep_exploit, scaler, param_cols, diversity_min_dist)
    sel_explore = _pick_diverse(sel[sel["source"] == "explore"], keep_explore, scaler, param_cols, diversity_min_dist)

    out = pd.concat([sel_exploit, sel_explore], ignore_index=True)

    # Top-up if short
    if len(out) < int(n_keep):
        remaining = sel.drop(out.index, errors="ignore")
        if not remaining.empty:
            need = int(n_keep) - len(out)
            extra = _pick_diverse(remaining.sort_values("acq", ascending=True), need, scaler, param_cols, diversity_min_dist)
            out = pd.concat([out, extra], ignore_index=True)

    # Final ordering for readability
    out.sort_values(["acq", "prob_pass", f"pred_{tgt}"], ascending=[True, False, True], inplace=True)
    helpful = [f"pred_{tgt}", "prob_pass", "acq", "pred_log_mu", "pred_log_sd", "source"]
    cols = helpful + [c for c in out.columns if c not in helpful]
    return out.head(int(n_keep))[cols]