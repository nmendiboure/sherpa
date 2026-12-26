"""Which parameters matter for a result: random forests, and the mean effect of each parameter."""

from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from sherpa.analysis.io.mapreduce import imap

MIN_SIMS = 20           # finite values a result needs, to be given to a forest
IMPORTANCE_COLUMNS = ["metric", "param", "rf_importance", "cv_r2", "trusted", "n_sims"]


# ---------------------------------------------------------------------
# Random forests
# ---------------------------------------------------------------------
def _forest(cfg, seed: int):
    """On one core: spreading the forests over the cores is faster than spreading the trees of each."""
    from sklearn.ensemble import RandomForestRegressor
    rf = cfg.rf
    return RandomForestRegressor(n_estimators=rf.n_estimators, min_samples_leaf=rf.min_samples_leaf,
                                 max_features=rf.max_features, random_state=seed, n_jobs=1)


def fit_forest(X: np.ndarray, y: np.ndarray, cfg, seed: int):
    return _forest(cfg, seed).fit(X, y)


def cv_r2(X: np.ndarray, y: np.ndarray, cfg, *, seed: int) -> float:
    """How well a forest predicts simulations it has not seen (R^2, 5 folds). The folds are shuffled:
    the tables are sorted."""
    from sklearn.model_selection import KFold, cross_val_score
    folds = KFold(n_splits=5, shuffle=True, random_state=seed)
    return float(np.mean(cross_val_score(_forest(cfg, seed), X, y, cv=folds, scoring="r2")))


def perm_importance(X: np.ndarray, y: np.ndarray, cfg, *, seed: int, n_repeats: int = 5) -> np.ndarray:
    """What the forest loses when the values of one parameter are shuffled, as a share of the total.

    The same numbers as sklearn's permutation_importance, whose 5 shuffles of a parameter are predicted
    here in one call instead of 5: most of the time of a small call is its overhead."""
    n = len(y)
    rf = fit_forest(X, y, cfg, seed)
    rng = np.random.RandomState(np.random.RandomState(seed).randint(np.iinfo(np.int32).max + 1))
    order, orders = np.arange(n), [np.arange(n)]
    for _ in range(n_repeats):                      # each one shuffles the previous one again
        rng.shuffle(order)
        orders.append(orders[-1][order])
    shuffled = np.concatenate(orders[1:])

    total = ((y - y.mean()) ** 2).sum()
    error = ((y - rf.predict(X)) ** 2).sum()
    loss = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        copies = np.tile(X, (n_repeats, 1))
        copies[:, j] = X[shuffled, j]
        errors = ((np.tile(y, n_repeats) - rf.predict(copies)) ** 2).reshape(n_repeats, n).sum(axis=1)
        loss[j] = (errors.mean() - error) / total if total > 0 else 0.0
    loss = np.clip(loss, 0.0, None)
    return loss / loss.sum() if loss.sum() > 0 else loss


def _run_forest(task):
    compute, X, y, cfg, seed = task
    return compute(X, y, cfg, seed=seed)


def importance_table(df: pd.DataFrame, params: Sequence[str], targets: Sequence[str], cfg,
                     *, seed: int = 42) -> pd.DataFrame:
    """How much each parameter matters for each target (their sum is 1 for a target), and whether the
    forest is good enough to be trusted on it (cv_r2 >= cfg.trust_cv_r2)."""
    params = list(params)
    data = {}
    for target in targets:
        known = np.isfinite(df[target].to_numpy(dtype=float))
        if known.sum() >= MIN_SIMS:
            data[target] = (df.loc[known, params].to_numpy(dtype=float),
                            df.loc[known, target].to_numpy(dtype=float))
    # the longest tasks first, so that no core is left waiting for one at the end
    tasks = [(compute, X, y, cfg, seed) for compute in (perm_importance, cv_r2) for X, y in data.values()]
    done = list(imap(_run_forest, tasks, n_workers=cfg.n_workers, step="forests", unit="forest"))

    rows = [{"metric": target, "param": p, "rf_importance": float(value), "cv_r2": r2,
             "trusted": bool(r2 >= cfg.trust_cv_r2), "n_sims": len(y)}
            for (target, (_, y)), importance, r2 in zip(data.items(), done, done[len(data):])
            for p, value in zip(params, importance)]
    return pd.DataFrame(rows, columns=IMPORTANCE_COLUMNS)


def fit_sensitivity(scores: pd.DataFrame, params: Sequence[str], distances: Sequence[str], cfg,
                    *, seed: int) -> pd.DataFrame:
    """The importance of each parameter for the log10 of each distance to the experiments, and which way
    it goes: `spearman_rho` < 0 when raising the parameter improves the fit."""
    scores = scores.assign(**{f"log_{d}": np.log10(scores[d].clip(lower=1e-6)) for d in distances})
    table = importance_table(scores, params, [f"log_{d}" for d in distances], cfg, seed=seed)
    table["spearman_rho"] = [float(spearmanr(scores[p], scores[m], nan_policy="omit")[0])
                             for m, p in zip(table["metric"], table["param"])]
    return table


# ---------------------------------------------------------------------
# Main effects
# ---------------------------------------------------------------------
def main_effects(df: pd.DataFrame, params: Sequence[str], targets: Sequence[str], *, seed: int
                 ) -> dict[tuple[str, str], dict]:
    """{(param, target): {levels, median, lo, hi}}: the median of the target at each value of the
    parameter, with its 90 % bootstrap interval."""
    rng, n_boot = np.random.default_rng(seed), 200
    out = {}
    for target in targets:
        for p in params:
            known = df[[p, target]].dropna()
            levels = np.sort(known[p].unique())
            medians, bands = [], []
            for level in levels:
                values = known.loc[known[p] == level, target].to_numpy(dtype=float)
                medians.append(np.median(values))
                if len(values) > 1:
                    boot = np.median(rng.choice(values, size=(n_boot, len(values))), axis=1)
                    bands.append(np.percentile(boot, [5, 95]))
                else:
                    bands.append([medians[-1]] * 2)
            lo, hi = np.transpose(bands)
            out[p, target] = {"levels": levels, "median": np.array(medians), "lo": lo, "hi": hi}
    return out
