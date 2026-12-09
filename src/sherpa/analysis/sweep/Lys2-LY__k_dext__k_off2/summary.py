from __future__ import annotations

import numpy as np

from sherpa.analysis.sweep import common as C

# One row per number a figure or the text uses. `best` = the k best-fitting theta when a pareto
# table was supplied; quantities "at the best" are read at the single smallest summed chi^2.


def _row_at(df, x, y, xv, yv):
    s = df[np.isclose(df[x], xv) & np.isclose(df[y], yv)]
    return s.iloc[0] if len(s) else None


def table(df, x, y, n_cells, best=None, observables=("dlc", "dle")):
    sm = C.Summary(x, y)
    add = sm.add
    d = df.assign(ratio=C.ratio(df[x], df[y]))

    add("grid", f"{df[x].nunique()} x {df[y].nunique()} = {len(df)}", f"{x} x {y}")
    add("n_cells", n_cells, "parameters_space.tsv")

    # --- the best fit to the experiments (Fig. S5A) ---------------------------------------
    if best is not None and len(best):
        obs = "+".join(observables)
        top = best.sort_values("d_joint").iloc[0]
        add("best_fit_obs", obs, "observables whose chi^2 are summed to rank the fits")
        add("best_fit_k", len(best), "how many best-fitting theta are marked")
        add("best_fit_point", f"{x}={top[x]:g}, {y}={top[y]:g}", f"the smallest summed chi^2 on {obs}")
        add("best_fit_ratio", top[x] / top[y], "kdext/koff2 at the best fit")
        for p in (x, y):
            add(f"best_span_{p}", f"{best[p].min():g}-{best[p].max():g}", f"{p} range of the k best")
        add("best_span_fold_kdext", best[x].max() / best[x].min(), "kdext range of the k best, max / min")
        add("best_span_fold_koff2", best[y].max() / best[y].min(), "koff2 range of the k best, max / min")
        r = _row_at(df, x, y, top[x], top[y])
        if r is not None:
            add("yield_at_best", r["p_rec"], "p_rec at the best-fit point")
            add("turnover_med_at_best", r["turnover_med"], "median D-loops formed before commit there")
            add("turnover_mean_at_best", r["turnover_mean"], "mean D-loops formed before commit there")
            add("dissoc_med_at_best", r["dissoc_med"], "median D-loops reversed before commit there")
            add("dissoc_mean_at_best", r["dissoc_mean"], "mean D-loops reversed before commit there")
            add("thalf_recomb_at_best_h", r["th__t_recombination"] / 60, "t1/2 of recombination there, hours")
            add("lag_commit_at_best_h", r["lag_commit"] / 60, "extra t1/2 from first D-loop to recombine, hours")
        add("best_koff2_residence_s", round(60 / float(top[y])), "60 / koff2 at the best fit, seconds")

    # --- Fig S5A, the maps --------------------------------------------------------------
    add("yield_min", df["p_rec"].min(), "p_rec.min()")
    add("yield_max", df["p_rec"].max(), "p_rec.max()")
    sp = df[df["p_rec"] >= 0.05]["th__t_recombination"] / 60.0
    add("thalf_recomb_fastest_h", sp.min(), "t1/2 to recombine, min where yield >= 0.05")
    add("thalf_recomb_slowest_h", sp.max(), "same, max")
    add("turnover_mean_min", df["turnover_mean"].min(), "mean D-loops formed before commit, min")
    add("turnover_mean_max", df["turnover_mean"].max(), "same, max")
    add("dissoc_mean_max", df["dissoc_mean"].max(), "mean D-loops reversed before commit, max")

    # --- fidelity does not move --------------------------------------------------------
    add("fidelity_min", df["recomb_fidelity"].min(), "recomb_fidelity.min()")
    add("offtarget_recomb_max", df["p_offtarget"].max(), "p_offtarget.max(), off-target extensions over the grid")
    add("ontarget_before_mean_max", df["ontarget_before_mean"].max(), "on-target D-loops before extension, max mean")
    add("offtarget_churn_mean_min", df["offtarget_churn_mean"].min(), "off-target D-loops churned before extension, min mean")
    add("offtarget_churn_mean_max", df["offtarget_churn_mean"].max(), "same, max")

    # --- Fig S5B, the ratio collapse -----------------------------------------------------
    add("yield_spread_by_ratio", C.spread(d, "ratio", "p_rec"), "median p90-p10 of p_rec in 12 log bins of kdext/koff2")
    add("yield_spread_by_kdext", C.spread(d, x, "p_rec"), "same, binned by kdext alone")
    add("yield_spread_by_koff2", C.spread(d, y, "p_rec"), "same, binned by koff2 alone")
    add("turnover_spread_by_ratio", C.spread(d, "ratio", "turnover_mean"),
        "median p90-p10 of the mean turnover in 12 log bins of kdext/koff2")
    add("yield_at_ratio_1", d.iloc[(np.log10(d["ratio"]).abs()).argsort()[:10]]["p_rec"].median(),
        "median p_rec of the 10 points closest to kdext/koff2 = 1")
    return sm


def write(df, x, y, n_cells, outdir, best=None, observables=("dlc", "dle")):
    return table(df, x, y, n_cells, best=best, observables=observables).write(outdir)
