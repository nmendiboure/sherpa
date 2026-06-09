"""QUANTITATIVE per-observable sensitivity (phase A). Turns the qualitative main-effect
curves (effects.py) into two complementary numbers per (parameter, metric):

  - signed Spearman rho : monotone effect + DIRECTION. The QMC samples parameters
    independently, so a plain rank correlation already isolates each parameter's effect
    (no need for PRCC's partialling); the sign is the biologically essential read.
  - RF permutation importance : magnitude of TOTAL dependence, incl. non-monotone and
    interaction effects that Spearman misses -- gated by the per-target cross-validated
    R² (if the forest cannot predict the metric, its importances mean nothing).

Where the two DISAGREE (high RF importance but low |rho|) the effect is non-monotone or
interaction-driven -> go look at the PDP (explain.py).

Note on significance: with ~10k sims every Spearman p-value is essentially zero, so
statistical significance is not the filter -- EFFECT SIZE is. We still compute BH-FDR
q-values into the table, but the figure speaks in magnitudes.

Paper-ready (PNAS / eLife) output under analysis/sensitivity/:
  - importance_panels.{pdf,png} : rows = metric targets, cols = parameters; three panels
    [ signed Spearman rho | RF importance | CV R² strip ]. The one-figure SA summary.
  - importance_table.tsv        : rho, p, q(FDR), RF importance (+rel), CV R² per pair."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from sherpa.analysis.io import batch as io_batch
from sherpa.analysis.reduce.stats import KEY_METRICS_FAMILIES, detect_metric_columns
from sherpa.analysis.sensitivity.effects import _PAPER_RC, _short_label


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values (no statsmodels dependency)."""
    p = np.asarray(pvals, dtype=float)
    ok = np.isfinite(p)
    q = np.full(p.shape, np.nan)
    pv = p[ok]
    n = pv.size
    if n == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * n / (np.arange(1, n + 1))
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0.0, 1.0)
    q[ok] = out
    return q


def _resolve_targets(df: pd.DataFrame, df_params: pd.DataFrame, all_metrics: bool) -> List[Tuple[str, str]]:
    if all_metrics:
        return [("all metrics", m) for m in detect_metric_columns(df, df_params)]
    return [(fam, m) for fam, mets in KEY_METRICS_FAMILIES.items() for m in mets if m in df.columns]


def _explain_target(pdf, rf, X, yv, params, label, importance_rel, *,
                    top_k: int, shap_sample: int, seed: int) -> None:
    """Deep-dive on ONE well-predicted target, REUSING the already-fitted RF:
      - SHAP beeswarm: per-sim contribution of each parameter (direction + spread;
        a wide spread at fixed value = the effect depends on other params = interaction).
      - 2-way PDP on the top-k parameters: the explicit interaction surfaces.
    No 1-D PDP -- under the independent QMC design it just duplicates effects.py's
    model-free main-effect curve."""
    import math
    import matplotlib.pyplot as plt
    try:
        import shap
        from sklearn.inspection import PartialDependenceDisplay
    except ImportError as e:
        print(f"[IMPORTANCE]   explain skipped ({label}): {e}", flush=True)
        return
    rng = np.random.default_rng(seed)

    # --- SHAP beeswarm (own page; summary_plot manages its own figure) ---
    try:
        m = min(int(shap_sample), X.shape[0])
        Xs = X[rng.choice(X.shape[0], size=m, replace=False)]
        sv = shap.TreeExplainer(rf).shap_values(Xs)
        shap.summary_plot(sv, Xs, feature_names=list(params), show=False, plot_size=(6.5, 4.0))
        fig = plt.gcf()
        fig.suptitle(f"SHAP — {label}", fontsize=10)
        pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
    except Exception as e:
        print(f"[IMPORTANCE]   SHAP skipped ({label}): {e}", flush=True)

    # --- 2-way PDP on the top params (interactions) ---
    try:
        top = list(np.argsort(importance_rel)[::-1][:top_k])
        pairs = [(int(a), int(b)) for ii, a in enumerate(top) for b in top[ii + 1:]][:6]
        if pairs:
            ncols = min(3, len(pairs)); nrows = math.ceil(len(pairs) / ncols)
            disp = PartialDependenceDisplay.from_estimator(
                rf, X, features=pairs, feature_names=list(params),
                kind="average", grid_resolution=20, n_cols=ncols)
            fig = disp.figure_
            fig.set_size_inches(3.3 * ncols, 2.9 * nrows)
            fig.suptitle(f"2-way PDP (interactions) — {label}", fontsize=10)
            pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)
    except Exception as e:
        print(f"[IMPORTANCE]   PDP-2D skipped ({label}): {e}", flush=True)


def main(
    batch_dir,
    *,
    output_dir=None,
    stats_path=None,
    all_metrics: bool = False,
    n_estimators: int = 300,
    n_repeats: int = 5,
    cv: int = 5,
    n_threads: int = -1,
    seed: int = 42,
    explain: bool = False,
    explain_min_cv: float = 0.5,
    explain_top_k: int = 4,
    shap_sample: int = 2000,
    dpi: int = 300,
) -> Optional[Dict[str, Path]]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    from scipy.stats import spearmanr
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import cross_val_score, KFold
    import sherpa.utils as utils
    plt.rcParams.update(utils.MPL_CARLITO_FONT)
    plt.rcParams.update(_PAPER_RC)

    batch_dir = Path(batch_dir).expanduser().resolve()
    _sd, df_params, _f, _donors, _nc, _ntp = io_batch.resolve_sim_dirs(batch_dir)
    stats_p = Path(stats_path) if stats_path else (batch_dir / "analysis" / "statistics" / "stats_summary.tsv")
    out = Path(output_dir) if output_dir else (batch_dir / "analysis" / "sensitivity")
    out.mkdir(parents=True, exist_ok=True)

    if not stats_p.is_file():
        print(f"[IMPORTANCE] skip: {stats_p} missing (run `sherpa stats` first)")
        return None
    df = pd.read_csv(stats_p, sep="\t", dtype={"uid": str})

    ignore = {"uid", "n_cells", "capture_every"}
    changing = [c for c in df_params.columns
                if c not in ignore and c in df.columns and df_params[c].nunique(dropna=True) > 1]
    targets = _resolve_targets(df, df_params, all_metrics)
    if not targets or not changing:
        print("[IMPORTANCE] skip: no targets / no changing params.")
        return None
    print(f"[IMPORTANCE] {len(targets)} targets x {len(changing)} params on {len(df)} sims", flush=True)

    n_tar, n_par = len(targets), len(changing)
    SPR = np.full((n_tar, n_par), np.nan)   # signed Spearman rho
    PVAL = np.full((n_tar, n_par), np.nan)
    IMP = np.full((n_tar, n_par), np.nan)   # RF importance (relative, sums to 1 per target)
    CVR = np.full(n_tar, np.nan)            # per-target CV R²
    rows = []

    pdf_expl = None
    if explain:
        from matplotlib.backends.backend_pdf import PdfPages
        pdf_expl = PdfPages(out / "importance_explain.pdf")

    Xall = df[changing].to_numpy(dtype=float)
    for i, (fam, m) in enumerate(targets):
        y = df[m].to_numpy(dtype=float)
        ok = np.isfinite(y) & np.all(np.isfinite(Xall), axis=1)
        if ok.sum() < 50 or np.unique(y[ok]).size < 3:
            print(f"[IMPORTANCE]   skip {m}: too few/constant values", flush=True)
            continue
        X, yv = Xall[ok], y[ok]

        for j, p in enumerate(changing):
            rho, pv = spearmanr(X[:, j], yv)
            SPR[i, j], PVAL[i, j] = rho, pv

        rf = RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=5,
                                   max_features="log2", random_state=seed, n_jobs=int(n_threads))
        # stats_summary is sorted by D-loop count -> MUST shuffle the CV folds, else each
        # contiguous fold is distribution-stratified (a saturated metric gives a near-constant
        # test fold -> degenerate r2 ~ -1e29). Shuffling makes the trust gate honest.
        kf = KFold(n_splits=cv, shuffle=True, random_state=seed)
        CVR[i] = float(np.mean(cross_val_score(rf, X, yv, cv=kf, scoring="r2")))
        rf.fit(X, yv)
        pim = permutation_importance(rf, X, yv, n_repeats=n_repeats, random_state=seed, n_jobs=int(n_threads))
        raw = np.clip(pim.importances_mean, 0.0, None)
        rel = raw / raw.sum() if raw.sum() > 0 else raw
        IMP[i, :] = rel

        trust = "" if CVR[i] >= 0.5 else "  [LOW CV R^2 -- importances unreliable]"
        print(f"[IMPORTANCE]   {m:55s} CV R^2={CVR[i]:+.2f}{trust}", flush=True)

        if pdf_expl is not None and np.isfinite(CVR[i]) and CVR[i] >= explain_min_cv:
            _explain_target(pdf_expl, rf, X, yv, changing, _short_label(m), IMP[i, :],
                            top_k=explain_top_k, shap_sample=shap_sample, seed=seed)

        for j, p in enumerate(changing):
            rows.append({"family": fam, "target": m, "param": p,
                         "spearman_rho": SPR[i, j], "spearman_p": PVAL[i, j],
                         "rf_importance_rel": IMP[i, j], "cv_r2": CVR[i]})

    res = pd.DataFrame(rows)
    if not res.empty:
        res["spearman_q_fdr"] = _bh_fdr(res["spearman_p"].to_numpy())
    tbl = out / "importance_table.tsv"
    res.to_csv(tbl, sep="\t", index=False)

    # -------------------- the 3-panel figure --------------------
    ylabels = [_short_label(m) for _, m in targets]
    fams = [fam for fam, _ in targets]
    fig = plt.figure(figsize=(0.40 * n_par * 2 + 3.0, 0.34 * n_tar + 1.6))
    gs = gridspec.GridSpec(1, 3, width_ratios=[n_par, n_par, 1.1], wspace=0.10)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1], sharey=axA)
    axC = fig.add_subplot(gs[0, 2], sharey=axA)

    imA = axA.imshow(SPR, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    vmax_imp = float(np.nanpercentile(IMP, 99)) if np.isfinite(IMP).any() else 1.0
    imB = axB.imshow(IMP, cmap="viridis", vmin=0, vmax=max(vmax_imp, 1e-6), aspect="auto")
    imC = axC.imshow(CVR[:, None], cmap="Greens", vmin=0, vmax=1, aspect="auto")

    axA.set_xticks(range(n_par)); axA.set_xticklabels(changing, rotation=90, fontsize=6)
    axB.set_xticks(range(n_par)); axB.set_xticklabels(changing, rotation=90, fontsize=6)
    axC.set_xticks([0]); axC.set_xticklabels(["CV R²"], rotation=90, fontsize=6)
    axA.set_yticks(range(n_tar)); axA.set_yticklabels(ylabels, fontsize=6)
    plt.setp(axB.get_yticklabels(), visible=False)
    plt.setp(axC.get_yticklabels(), visible=False)
    axA.set_title(r"signed Spearman $\rho$", fontsize=8)
    axB.set_title("RF importance (rel.)", fontsize=8)
    axC.set_title("trust", fontsize=8)

    # faint separators between metric families + CV R² text
    for k in range(1, n_tar):
        if fams[k] != fams[k - 1]:
            for ax in (axA, axB, axC):
                ax.axhline(k - 0.5, color="0.3", lw=0.6)
    for i in range(n_tar):
        if np.isfinite(CVR[i]):
            axC.text(0, i, f"{CVR[i]:.2f}", ha="center", va="center", fontsize=5,
                     color="white" if CVR[i] > 0.5 else "0.2")

    fig.colorbar(imA, ax=axA, fraction=0.025, pad=0.02, label=r"$\rho$").ax.tick_params(labelsize=5)
    fig.colorbar(imB, ax=axB, fraction=0.025, pad=0.02, label="importance").ax.tick_params(labelsize=5)
    fig.suptitle(f"Per-observable parameter sensitivity ({len(df)} QMC sims)", fontsize=10)

    f_pdf = out / "importance_panels.pdf"
    f_png = out / "importance_panels.png"
    fig.savefig(f_pdf, bbox_inches="tight"); fig.savefig(f_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    out_files = {"panels": f_pdf, "table": tbl}
    if pdf_expl is not None:
        pdf_expl.close()
        out_files["explain"] = out / "importance_explain.pdf"
        print(f"[IMPORTANCE] wrote importance_explain.pdf", flush=True)
    print(f"[IMPORTANCE] wrote {f_pdf.name}(+png), {tbl.name}", flush=True)
    return out_files
