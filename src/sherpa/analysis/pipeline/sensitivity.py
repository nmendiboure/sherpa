"""Sensitivity & identifiability -- the analysis MATH only (figures.py draws the plots).

Every forest uses the one RFConfig from config.py, and KFold(shuffle=True) is baked into the
single CV helper so no caller can forget it: the metrics table is sorted by D-loop count, so
an unshuffled fold gives a distribution-stratified test fold and a degenerate R^2. Functions
return tidy data (arrays / DataFrames); figures.py turns them into the paper figures.

  main_effects     (S1) model-free marginal E[Y | parameter level] + bootstrap band. Under the
                        independent QMC design the marginal IS the causal main effect.
  importance_table (S1) signed Spearman rho (direction) + RF permutation importance (total
                        dependence incl. interactions) per (parameter, target), each gated by a
                        cross-validated R^2 (cfg.trust_cv_r2). high-RF / low-|rho| = interaction.
                        Used twice: on the model's observables (what the model DOES) and on the
                        two distances (what drives the FIT -- and whether the two experiments
                        pull the same parameter in opposite directions).
  abc_entropy      (S5) per-parameter marginal normalised entropy on the accepted ensemble,
                        AGAINST ITS FINITE-SAMPLE NULL. The raw entropy is unreadable on its
                        own (see the function); the z-score against the null is the number.
  sloppy_spectrum  (S5) PCA eigenspectrum of the accepted ensemble in the (log-)cube: small
                        eigenvalues = stiff (constrained) combinations, large = sloppy (free),
                        with bootstrap CIs and the condition number.

abc_entropy and sloppy_spectrum are TWO INDEPENDENT identifiability diagnostics (a marginal-
histogram entropy and an ensemble-covariance eigenspectrum); reporting that they AGREE is the
honest, stronger claim -- they are not the same object.
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


# --------------------------------------------------------------------------- #
# Shared parameter-space normalisation (one definition, no drift)
# --------------------------------------------------------------------------- #

def to_unit_scale(value, param: str, log_params: set, lo: Mapping[str, float],
                  hi: Mapping[str, float]):
    """Map a parameter value (scalar OR array) to [0, 1] over its prior range, taking
    log10 first for rate params (matching the QMC sampling scale). The ONE definition of
    parameter normalisation -- shared by the sloppy spectrum and the posterior preference
    slopegraph so the log/linear rule can never diverge between them."""
    a, b = lo[param], hi[param]
    v = np.asarray(value, dtype=float)
    if param in log_params and a > 0 and b > 0:
        v, a, b = np.log10(np.clip(v, 1e-300, None)), np.log10(a), np.log10(b)
    return (v - a) / max(b - a, 1e-12)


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


def perm_importance(X: np.ndarray, y: np.ndarray, cfg, *, seed: int,
                    n_repeats: int = 5) -> np.ndarray:
    """Normalised RF permutation importance. The ONE definition, shared by importance_table and
    the split-half convergence check so the reported ranking and its benchmark cannot drift."""
    from sklearn.inspection import permutation_importance
    rf = _rf(cfg, seed).fit(X, y)
    pim = permutation_importance(rf, X, y, n_repeats=n_repeats, random_state=int(seed),
                                 n_jobs=cfg.rf_n_jobs())
    imp = np.clip(pim.importances_mean, 0.0, None)
    return imp / imp.sum() if imp.sum() > 0 else imp


def importance_table(df: pd.DataFrame, params: Sequence[str], targets: Sequence[str], cfg,
                     *, seed: int = 42, n_repeats: int = 5) -> pd.DataFrame:
    """Per (param, metric): signed Spearman rho (direction only), RF permutation importance
    (normalised), and the per-metric CV R^2 trust gate. Greyed-out (trusted=False) when
    CV R^2 < cfg.trust_cv_r2. No raw p-value is reported: with ~params x metrics tests it
    would invite an uncorrected threshold; the sign of rho + the trust gate are what's used."""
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
        imp = perm_importance(Xo, yo, cfg, seed=seed, n_repeats=n_repeats)
        for j, p in enumerate(params):
            rho, _ = spearmanr(Xo[:, j], yo)
            rows.append({"target": tgt, "param": p, "spearman_rho": float(rho),
                         "rf_importance": float(imp[j]),
                         "cv_r2": float(r2), "trusted": bool(r2 >= cfg.trust_cv_r2)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# S1 benchmark (opt-in --convergence): is the design big enough to rank at all?
# --------------------------------------------------------------------------- #

def convergence_split_half(df: pd.DataFrame, params: Sequence[str], targets: Sequence[str], cfg,
                           *, sizes: Optional[Sequence[int]] = None, n_partitions: int = 3,
                           seed: int = 0, n_repeats: int = 5, top_k: int = 3) -> pd.DataFrame:
    """Would a SECOND batch of the same size have ranked the parameters the same way?

    At each batch size B the sims are cut into two DISJOINT halves of B/2 and each half is
    ranked on its own, so the two rankings share no simulation. Their agreement is what an
    independent replicate of the whole study would have produced, measured without running one
    -- which is the honest way to ask whether a QMC design is large enough, because a plain
    learning curve against the full-batch answer compares nested subsets to a reference they
    are part of and reports an inflated agreement.

    Deliberately conservative: each half sees B/2 sims while the reported analysis uses all B,
    so the true reproducibility of the published ranking is at least what this returns.

    Pass only the TRUSTED targets (the CV R^2 gate has already been applied by
    importance_table); no forest is cross-validated here, which is what keeps the cost sane.

    One row per (batch_size, partition, target):
      rank_rho   Spearman rho between the two halves' full importance vectors
      top_same   1 if both halves pick the same top_k drivers (as a SET), else 0
    """
    params = list(params)
    X = df[params].to_numpy(dtype=float)
    n_max = len(df)
    if sizes is None:                                   # halving down from the full batch
        sizes = sorted({int(n_max // (2 ** k)) for k in range(5)} - {0})
    rows = []
    for tgt in targets:
        if tgt not in df.columns:
            continue
        y = df[tgt].to_numpy(dtype=float)
        ok = np.isfinite(y)
        Xo, yo = X[ok], y[ok]
        n = len(yo)
        for B in sorted(sizes):
            half = int(B) // 2
            if half < 20 or 2 * half > n:               # not enough sims for a disjoint pair
                continue
            for k in range(int(n_partitions)):
                rng = np.random.default_rng([int(seed), int(B), k, abs(hash(tgt)) % (2 ** 31)])
                perm = rng.permutation(n)
                s = int(seed) + 13 * k
                iA, iB = perm[:half], perm[half:2 * half]
                impA = perm_importance(Xo[iA], yo[iA], cfg, seed=s, n_repeats=n_repeats)
                impB = perm_importance(Xo[iB], yo[iB], cfg, seed=s + 1, n_repeats=n_repeats)
                topA = set(np.argsort(-impA)[:top_k])
                topB = set(np.argsort(-impB)[:top_k])
                rows.append({"batch_size": int(B), "partition": k, "target": tgt,
                             "n_half": half,
                             "rank_rho": float(spearmanr(impA, impB).statistic),
                             "top_same": int(topA == topB)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# S5 — identifiability (two independent diagnostics that should agree)
# --------------------------------------------------------------------------- #

def _norm_entropy(values: np.ndarray, n_levels: int) -> float:
    """Plug-in Shannon entropy of a marginal over grid levels, divided by log(n_levels)."""
    frac = pd.Series(values).value_counts()
    frac = frac / frac.sum()
    H = float(-(frac * np.log(frac)).sum())
    Hmax = float(np.log(n_levels)) if n_levels > 1 else 1.0
    return (H / Hmax) if Hmax > 0 else float("nan")


def abc_entropy(accepted: pd.DataFrame, prior: pd.DataFrame, params: Sequence[str],
                *, n_null: int = 400, seed: int = 0) -> pd.DataFrame:
    """Per-parameter marginal posterior summary + normalised entropy, WITH THE NULL BAND that
    makes the entropy readable at all.

    norm_entropy = H(accepted) / log(n_levels), so 1 = uniform over the prior. Its ceiling is
    only reached in the limit of infinitely many accepted sims: the plug-in estimator is biased
    DOWN by roughly (k-1)/2n even when the data constrain nothing, so a number below 1 on its
    own says nothing at all. At n=180 accepted over 21 levels a parameter drawn purely at
    random still scores ~0.98 -- which is why a fixed threshold (0.5, say) is not merely
    arbitrary but UNREACHABLE, and calls every parameter free no matter what the data did.

    The honest reference is the null: draw the SAME NUMBER of sims at random from `prior` (the
    batch's own design, so the prior's real sampling distribution is used rather than assumed
    uniform) and re-measure the entropy. We report

      null_q05 / null_med   what an unconstrained parameter scores at this n and this n_levels
      z                     (observed - null mean) / null sd

    z is the number to read, and it is comparable across parameters with different level counts
    (which the raw entropy is not). z <= -3 means the data really do pin this parameter.

    The caller is responsible for not asking below cfg.min_accept_entropy: with fewer than ~2
    draws per level the statistic is set by which levels happened to be drawn, not by the
    posterior's shape.
    """
    rng = np.random.default_rng(int(seed))
    rows = []
    n_accept = int(len(accepted))
    for p in params:
        pool = prior[p].to_numpy(dtype=float)
        n_levels = int(pd.Series(pool).nunique())
        post = accepted[p].to_numpy(dtype=float)
        vc = pd.Series(post).value_counts()               # over the prior grid levels
        obs = _norm_entropy(post, n_levels)
        null = np.array([_norm_entropy(rng.choice(pool, size=n_accept, replace=False), n_levels)
                         for _ in range(int(n_null))])
        sd = float(null.std())
        z = (obs - float(null.mean())) / sd if sd > 1e-12 else np.nan
        rows.append({"param": p, "prior_levels": n_levels, "n_accept": n_accept,
                     "post_mode": float(vc.idxmax()),       # most-accepted grid level = most likely value
                     "post_median": float(np.median(post)),
                     "post_q10": float(np.quantile(post, 0.10)),
                     "post_q90": float(np.quantile(post, 0.90)),
                     # prior spread over the SAME design pool: the [q10,q90] the posterior
                     # started from, so the figure can show how far each parameter shrank.
                     "prior_q10": float(np.quantile(pool, 0.10)),
                     "prior_median": float(np.median(pool)),
                     "prior_q90": float(np.quantile(pool, 0.90)),
                     "norm_entropy": obs,
                     "null_q05": float(np.quantile(null, 0.05)),
                     "null_med": float(np.median(null)),
                     "z": float(z),
                     "constrained": bool(np.isfinite(z) and z <= -3.0)})
    return pd.DataFrame(rows).sort_values("z").reset_index(drop=True)


def sloppy_spectrum(accepted: pd.DataFrame, params: Sequence[str],
                    log_params: set, lo: Mapping[str, float], hi: Mapping[str, float],
                    *, prior_df: Optional[pd.DataFrame] = None, n_boot: int = 300, seed: int = 0):
    """PCA of the accepted ensemble, each parameter standardised to [0,1] over its prior range
    (log10 first for rate params, matching the sampling scale). Returns ordered eigenvalues
    (small=stiff), their eigenvectors (the parameter COMBINATION each direction is), bootstrap
    CIs, and the condition number. None if the accepted ensemble is too small (n < n_params + 2)
    -- reported honestly, not faked.

    The eigenvalue alone says how many directions are constrained; it cannot say WHICH
    combination or against WHAT baseline. Two extra pieces make the spectrum interpretable:

      prior_var   the variance the PRIOR design already has along each posterior eigenvector
                  (v^T cov(prior) v, same [0,1] scaling). A direction is constrained exactly
                  when its posterior variance sits BELOW this line -- the data shrank it; a
                  direction at or above the line is one the data left free. This is the honest
                  reference the bare eigenvalue lacks (needs prior_df; the full design).
      scores      each accepted sim projected onto the ordered eigenvectors, so the posterior
                  cloud can be drawn in the stiff plane (which parameters move together).
      identified  per direction, whether its EIGENVECTOR is determined at all: the bootstrap
                  |cos| against the reference direction, at its 5th percentile, beating what two
                  random directions in d dimensions would score. Near-degenerate eigenvalues leave
                  their eigenvectors free to rotate inside the tied subspace, so a direction can
                  have a perfectly well-measured VARIANCE and a meaningless set of loadings. On
                  this design that is the whole sloppy end, and nothing downstream should draw
                  loadings for a direction this flags False.
    """
    cols = [to_unit_scale(accepted[p].to_numpy(dtype=float), p, log_params, lo, hi)
            for p in params]
    Z = np.column_stack(cols)
    n, d = Z.shape
    if n < d + 2:
        return None
    mean = Z.mean(axis=0)
    w, V = np.linalg.eigh(np.cov(Z, rowvar=False))
    w = np.clip(w, 0.0, None)
    order = np.argsort(w)
    Vo = V[:, order]
    w_ord = w[order]
    rng = np.random.default_rng(seed)
    eig = np.empty((n_boot, d))
    cond = np.empty(n_boot)
    cos = np.empty((n_boot, d))
    for k in range(n_boot):
        Zb = Z[rng.integers(0, n, size=n)]
        wb, Vb = np.linalg.eigh(np.cov(Zb, rowvar=False))
        ob = np.argsort(wb)
        eig[k] = np.clip(wb[ob], 0.0, None)
        cond[k] = eig[k, -1] / max(eig[k, 0], 1e-12)
        # |cos| between each reference eigenvector and its bootstrap counterpart. The eigenVALUES
        # come with a CI already; the eigenVECTORS need one too, because a direction whose
        # eigenvalue is nearly tied with its neighbour's is NOT IDENTIFIED -- any rotation inside
        # that near-degenerate subspace fits equally well, and the loadings drawn for it are one
        # arbitrary choice among infinitely many. On this design the sloppy end is exactly that
        # case, so without this the reader has no way to tell the pinned combination (real) from
        # the free ones (noise).
        cos[k] = np.abs(np.sum(Vo * Vb[:, ob], axis=0))
    scores = (Z - mean) @ Vo                                  # accepted sims in eigen-coordinates
    prior_var = None
    if prior_df is not None:
        pcols = [to_unit_scale(prior_df[p].to_numpy(dtype=float), p, log_params, lo, hi)
                 for p in params]
        Cp = np.cov(np.column_stack(pcols), rowvar=False)     # prior covariance, same [0,1] scaling
        prior_var = np.sum((Cp @ Vo) * Vo, axis=0)            # v^T cov(prior) v per ordered direction
    # E|cos| between two random unit vectors in d dimensions: the floor a direction carrying no
    # information at all would sit at, and the reference `identified` is read against.
    random_cos = float(np.sqrt(2.0 / (np.pi * d)))
    vec_q05 = np.percentile(cos, 5, axis=0)
    return {"params": list(params), "eigenvalues": w_ord, "vectors": Vo,
            "var_ratio": w_ord / max(w_ord.sum(), 1e-12), "prior_var": prior_var,
            "scores": scores, "mean": mean,
            "eig_lo": np.percentile(eig, 5, axis=0), "eig_hi": np.percentile(eig, 95, axis=0),
            "vec_stability": np.median(cos, axis=0), "vec_stability_q05": vec_q05,
            "vec_random_cos": random_cos,
            # a direction is IDENTIFIED when even its unlucky resamples beat a random direction
            "identified": vec_q05 > random_cos,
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
