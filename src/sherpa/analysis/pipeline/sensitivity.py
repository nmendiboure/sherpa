"""Sensitivity & identifiability -- the analysis MATH only (figures.py draws the plots).

Every forest uses the one RFConfig from config.py, and KFold(shuffle=True) is baked into the
single CV helper so no caller can forget it: the metrics table is sorted by D-loop count, so
an unshuffled fold gives a distribution-stratified test fold and a degenerate R^2. Functions
return tidy data (arrays / DataFrames); figures.py turns them into the paper figures.

  main_effects     (S1) model-free marginal E[Y | parameter level] + bootstrap band. Under the
                        independent QMC design the marginal IS the causal main effect.
  importance_table (S1) signed Spearman rho (direction) + RF permutation importance (total
                        dependence incl. interactions) per (parameter, metric), each gated by a
                        cross-validated R^2 (cfg.trust_cv_r2). high-RF / low-|rho| = interaction.
  abc_entropy      (S5) per-parameter marginal normalised entropy on the accepted ensemble
                        (0 = the data pins it, ~1 = the data leaves it free).
  sloppy_spectrum  (S5) PCA eigenspectrum of the accepted ensemble in the (log-)cube: small
                        eigenvalues = stiff (constrained) combinations, large = sloppy (free),
                        with bootstrap CIs and the condition number.

abc_entropy and sloppy_spectrum are TWO INDEPENDENT identifiability diagnostics (a marginal-
histogram entropy and an ensemble-covariance eigenspectrum); reporting that they AGREE is the
honest, stronger claim -- they are not the same object.
"""
from __future__ import annotations

from typing import Dict, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# --------------------------------------------------------------------------- #
# Shared forest + honest CV (KFold shuffle baked in)
# --------------------------------------------------------------------------- #

def _rf(cfg, seed):
    from sklearn.ensemble import RandomForestRegressor
    r = cfg.rf
    return RandomForestRegressor(n_estimators=r.n_estimators, min_samples_leaf=r.min_samples_leaf,
                                 max_features=r.max_features, random_state=int(seed),
                                 n_jobs=cfg.rf_n_jobs())


def cv_r2(X: np.ndarray, y: np.ndarray, cfg, *, seed: int, n_splits: int = 5) -> float:
    """Out-of-fold R^2 with SHUFFLED folds (mandatory: the metrics table is sorted)."""
    from sklearn.model_selection import KFold, cross_val_score
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    return float(np.mean(cross_val_score(_rf(cfg, seed), X, y, cv=kf, scoring="r2")))


# --------------------------------------------------------------------------- #
# S1 — per-observable sensitivity (validation: trivial sanity + non-trivial interactions)
# --------------------------------------------------------------------------- #

def main_effects(df: pd.DataFrame, params: Sequence[str], targets: Sequence[str],
                 *, n_boot: int = 200, seed: int = 42) -> Dict[Tuple[str, str], dict]:
    """{(param, target): {levels, median, lo, hi}} — median target per parameter grid level,
    with a percentile bootstrap band on the median. Exact grouping by grid level is legitimate
    because the QMC samples each parameter independently."""
    rng = np.random.default_rng(seed)
    out: Dict[Tuple[str, str], dict] = {}
    for tgt in targets:
        if tgt not in df.columns:
            continue
        for p in params:
            sub = df[[p, tgt]].dropna()
            levels = np.sort(sub[p].unique())
            med, lo, hi = [], [], []
            for lv in levels:
                vals = sub.loc[sub[p] == lv, tgt].to_numpy(dtype=float)
                med.append(float(np.median(vals)))
                if vals.size > 1:
                    bs = np.median(rng.choice(vals, size=(n_boot, vals.size)), axis=1)
                    lo.append(float(np.percentile(bs, 5)))
                    hi.append(float(np.percentile(bs, 95)))
                else:
                    lo.append(med[-1])
                    hi.append(med[-1])
            out[(p, tgt)] = {"levels": levels, "median": np.array(med),
                             "lo": np.array(lo), "hi": np.array(hi)}
    return out


def importance_table(df: pd.DataFrame, params: Sequence[str], targets: Sequence[str], cfg,
                     *, seed: int = 42, n_repeats: int = 5) -> pd.DataFrame:
    """Per (param, metric): signed Spearman rho (+p), RF permutation importance (normalised),
    and the per-metric CV R^2 trust gate. Greyed-out (trusted=False) when CV R^2 < cfg.trust_cv_r2."""
    from sklearn.inspection import permutation_importance
    params = list(params)
    X = df[params].to_numpy(dtype=float)
    rows = []
    for tgt in targets:
        if tgt not in df.columns:
            continue
        y = df[tgt].to_numpy(dtype=float)
        ok = np.isfinite(y)
        if ok.sum() < 20:
            continue
        Xo, yo = X[ok], y[ok]
        r2 = cv_r2(Xo, yo, cfg, seed=seed)
        rf = _rf(cfg, seed).fit(Xo, yo)
        pim = permutation_importance(rf, Xo, yo, n_repeats=n_repeats, random_state=seed,
                                     n_jobs=cfg.rf_n_jobs())
        imp = np.clip(pim.importances_mean, 0.0, None)
        imp = imp / imp.sum() if imp.sum() > 0 else imp
        for j, p in enumerate(params):
            rho, pv = spearmanr(Xo[:, j], yo)
            rows.append({"target": tgt, "param": p, "spearman_rho": float(rho),
                         "spearman_p": float(pv), "rf_importance": float(imp[j]),
                         "cv_r2": float(r2), "trusted": bool(r2 >= cfg.trust_cv_r2)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# S5 — identifiability (two independent diagnostics that should agree)
# --------------------------------------------------------------------------- #

def abc_entropy(accepted: pd.DataFrame, prior_grids: Mapping[str, Sequence[float]],
                params: Sequence[str]) -> pd.DataFrame:
    """Per-parameter marginal posterior summary + normalised entropy on the accepted ensemble.
    norm_entropy: 0 = fully constrained (stiff), ~1 = uniform over the prior (sloppy)."""
    rows = []
    n_accept = int(len(accepted))
    for p in params:
        prior = list(prior_grids[p])
        post = accepted[p].to_numpy(dtype=float)
        vc = pd.Series(post).value_counts()               # over the prior grid levels
        frac = vc / vc.sum()
        H = float(-(frac * np.log(frac)).sum())
        Hmax = float(np.log(len(prior))) if len(prior) > 1 else 1.0
        rows.append({"param": p, "prior_levels": len(prior), "n_accept": n_accept,
                     "post_mode": float(vc.idxmax()),       # most-accepted grid level = most likely value
                     "post_median": float(np.median(post)),
                     "post_q10": float(np.quantile(post, 0.10)),
                     "post_q90": float(np.quantile(post, 0.90)),
                     "norm_entropy": (H / Hmax) if Hmax > 0 else np.nan})
    return pd.DataFrame(rows).sort_values("norm_entropy").reset_index(drop=True)


def sloppy_spectrum(accepted: pd.DataFrame, params: Sequence[str],
                    log_params: set, lo: Mapping[str, float], hi: Mapping[str, float],
                    *, n_boot: int = 300, seed: int = 0):
    """PCA of the accepted ensemble, each parameter standardised to [0,1] over its prior range
    (log10 first for rate params, matching the sampling scale). Returns ordered eigenvalues
    (small=stiff), their eigenvectors, bootstrap CIs, and the condition number. None if the
    accepted ensemble is too small (n < n_params + 2) -- reported honestly, not faked."""
    cols = []
    for p in params:
        x = accepted[p].to_numpy(dtype=float)
        a, b = lo[p], hi[p]
        if p in log_params and a > 0 and b > 0:
            x, a, b = np.log10(np.clip(x, 1e-300, None)), np.log10(a), np.log10(b)
        cols.append((x - a) / max(b - a, 1e-12))
    Z = np.column_stack(cols)
    n, d = Z.shape
    if n < d + 2:
        return None
    w, V = np.linalg.eigh(np.cov(Z, rowvar=False))
    w = np.clip(w, 0.0, None)
    rng = np.random.default_rng(seed)
    eig = np.empty((n_boot, d))
    cond = np.empty(n_boot)
    for k in range(n_boot):
        Zb = Z[rng.integers(0, n, size=n)]
        wb = np.sort(np.clip(np.linalg.eigvalsh(np.cov(Zb, rowvar=False)), 0.0, None))
        eig[k] = wb
        cond[k] = wb[-1] / max(wb[0], 1e-12)
    order = np.argsort(w)
    return {"params": list(params), "eigenvalues": w[order], "vectors": V[:, order],
            "eig_lo": np.percentile(eig, 5, axis=0), "eig_hi": np.percentile(eig, 95, axis=0),
            "condition": float(w.max() / max(w.min(), 1e-12)),
            "cond_lo": float(np.percentile(cond, 5)), "cond_hi": float(np.percentile(cond, 95))}


# --------------------------------------------------------------------------- #
# S1 deep-dive (opt-in --explain): SHAP + 2-way PDP on the best-predicted targets
# --------------------------------------------------------------------------- #

def explain(df: pd.DataFrame, params: Sequence[str], targets: Sequence[str], cfg, out_pdf,
            *, top_targets=None, top_pairs: int = 6, shap_sample: int = 2000) -> None:
    """One multi-page PDF of deep-dives on EVERY target passed (the caller chooses the set --
    here, all the trusted observables; no internal cap):
      - SHAP beeswarm: per-sim contribution of each parameter (direction + spread; a wide
        spread at a fixed parameter value = the effect depends on others = interaction).
      - 2-way PDP on the top-importance parameters: the explicit interaction surfaces.
    Opt-in (slower) -- the everyday read is importance_panel; this is the appendix."""
    import math
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    try:
        import shap
        from sklearn.inspection import PartialDependenceDisplay
    except ImportError as e:                                   # pragma: no cover
        print(f"[explain] skipped (missing dependency): {e}", flush=True)
        return
    params = list(params)
    X = df[params].to_numpy(dtype=float)
    rng = np.random.default_rng(cfg.seed)
    tgts = list(targets) if top_targets is None else list(targets)[:int(top_targets)]
    with PdfPages(str(out_pdf)) as pdf:
        for tgt in tgts:
            if tgt not in df.columns:
                continue
            y = df[tgt].to_numpy(dtype=float)
            ok = np.isfinite(y)
            if ok.sum() < 50:
                continue
            Xo, yo = X[ok], y[ok]
            rf = _rf(cfg, cfg.seed).fit(Xo, yo)
            try:                                              # SHAP beeswarm (own figure)
                plt.rcParams["figure.constrained_layout.use"] = False  # shap's colorbar clashes with it
                m = min(int(shap_sample), Xo.shape[0])
                Xs = Xo[rng.choice(Xo.shape[0], size=m, replace=False)]
                sv = shap.TreeExplainer(rf).shap_values(Xs)
                shap.summary_plot(sv, Xs, feature_names=params, show=False, plot_size=(6.5, 4.0))
                fig = plt.gcf()
                fig.suptitle(f"SHAP — {tgt}", fontsize=10)
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
            except Exception as e:                            # noqa: BLE001
                print(f"[explain] SHAP skipped ({tgt}): {e}", flush=True)
            finally:
                plt.rcParams["figure.constrained_layout.use"] = True
            try:                                              # 2-way PDP on the top params
                top = list(np.argsort(rf.feature_importances_)[::-1][:3])
                pairs = [(int(a), int(b)) for i, a in enumerate(top) for b in top[i + 1:]][:int(top_pairs)]
                if pairs:
                    ncols = min(3, len(pairs))
                    nrows = math.ceil(len(pairs) / ncols)
                    disp = PartialDependenceDisplay.from_estimator(
                        rf, Xo, features=pairs, feature_names=params,
                        kind="average", grid_resolution=20, n_cols=ncols)
                    fig = disp.figure_
                    fig.set_size_inches(3.3 * ncols, 2.9 * nrows)
                    fig.suptitle(f"2-way PDP (interactions) — {tgt}", fontsize=10)
                    pdf.savefig(fig, bbox_inches="tight")
                    plt.close(fig)
            except Exception as e:                            # noqa: BLE001
                print(f"[explain] 2-way PDP skipped ({tgt}): {e}", flush=True)


# --------------------------------------------------------------------------- #
# jointfit companion: do the best-DLC and best-DLE fits prefer the same params?
# --------------------------------------------------------------------------- #

def channel_preferences(df: pd.DataFrame, changing: Sequence[str], log_params: set,
                        lo: Mapping[str, float], hi: Mapping[str, float], *, top_k: int = 15):
    """For each parameter: its median value among the top_k best-DLC fits vs the top_k best-DLE
    fits, each normalised to [0,1] over the prior range (log10 for rate params, matching the
    sampling scale). A flat line = the two channels agree on that parameter; a steep line = they
    pull it in opposite directions. Returns rows sorted by |gap| (biggest divergence first)."""
    gd = df.nsmallest(int(top_k), "d_dlc")
    ge = df.nsmallest(int(top_k), "d_dle")

    def norm(p, v):
        a, b = lo[p], hi[p]
        if p in log_params and a > 0 and b > 0:
            v, a, b = np.log10(max(v, 1e-300)), np.log10(a), np.log10(b)
        return (v - a) / max(b - a, 1e-12)

    rows = []
    for p in changing:
        nd = float(norm(p, float(gd[p].median())))
        ne = float(norm(p, float(ge[p].median())))
        rows.append({"param": p, "dlc_pos": nd, "dle_pos": ne, "gap": abs(nd - ne),
                     "dlc_val": float(gd[p].median()), "dle_val": float(ge[p].median())})
    return sorted(rows, key=lambda r: r["gap"], reverse=True)
