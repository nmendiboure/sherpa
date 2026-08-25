from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _spread(df, by, metric, n=12):
    """Median p90-p10 width of `metric` within log bins of `by`: how much of it that one variable
    leaves unexplained. Small means the cloud collapses onto a curve."""
    d = df[[by, metric]].dropna()
    d = d[d[by] > 0]
    if not len(d):
        return np.nan
    g = d.groupby(pd.qcut(np.log10(d[by]), n, duplicates="drop"), observed=True)[metric]
    return float((g.quantile(0.9) - g.quantile(0.1)).median())


def _row_at(df, x, y, xv, yv):
    s = df[np.isclose(df[x], xv) & np.isclose(df[y], yv)]
    return s.iloc[0] if len(s) else None


def table(df, spec, n_cells, best=None, observables=("dlc", "dle")):
    """One row per quantity quoted in the text. `df` carries the derived metrics; `best` the k
    best-fitting theta if a pareto table was supplied (quantities are read at the single best)."""
    x, y = spec["x"], spec["y"]
    rows = []

    def add(key, value, how):
        rows.append({"quantity": key, "value": value, "how": how})

    d = df.assign(ratio=df[x] / df[y]) if "ratio" not in df.columns else df

    # --- design -----------------------------------------------------------------------
    add("grid", f"{df[x].nunique()} x {df[y].nunique()} = {len(df)}",
        f"{x}.nunique() x {y}.nunique()")
    add("n_cells", n_cells, "parameters_space.tsv")

    # --- the best fit to the experiments ----------------------------------------------
    if best is not None and len(best):
        obs = "+".join(observables)
        top = best.sort_values("d_joint").iloc[0]
        add("best_fit_obs", obs, "observables whose chi^2 are summed to rank the fits")
        add("best_fit_k", len(best), "how many best-fitting theta are marked")
        add("best_fit_point", f"{x}={top[x]:g}, {y}={top[y]:g}",
            f"the single smallest summed chi^2 on {obs}")
        add("best_fit_ratio", round(float(top[x] / top[y]), 2), "kdext/koff2 at the best fit")
        for p in (x, y):
            add(f"best_span_{p}", f"{best[p].min():g}-{best[p].max():g}",
                f"{p} range spanned by the k best")
        r = _row_at(df, x, y, top[x], top[y])
        if r is not None:
            add("yield_at_best", round(float(r["p_rec"]), 3), "p_rec at the best-fit point")
            add("turnover_med_at_best", round(float(r["turnover_med"]), 1), "median n_kdloop there")
            add("turnover_mean_at_best", round(float(r["turnover_mean"]), 2), "mean n_kdloop there")
            add("dissoc_med_at_best", round(float(r["dissoc_med"]), 1), "median n_koff2 there")
            add("dissoc_mean_at_best", round(float(r["dissoc_mean"]), 2), "mean n_koff2 there")
            add("thalf_recomb_at_best_h", round(float(r["th__t_recombination"]) / 60, 2),
                "t_half of recombination there, hours")
            add("lag_commit_at_best_h", round(float(r["lag_commit"]) / 60, 2),
                "extra t_half from first D-loop to recombine, there, hours")
        add("best_koff2_residence_s", round(60 / float(top[y])),
            "60 / koff2 at the best fit, mean nascent-D-loop reversal time in seconds")

    # --- yield ------------------------------------------------------------------------
    add("yield_min", round(float(df["p_rec"].min()), 3), "p_rec.min()")
    add("yield_max", round(float(df["p_rec"].max()), 3), "p_rec.max()")

    # --- fidelity does not move -------------------------------------------------------
    add("fidelity_min", round(float(df["recomb_fidelity"].min()), 4), "recomb_fidelity.min()")
    add("het_recomb_max", round(float(df["p_het"].max()), 4),
        "p_het.max() -- heterologous commits, over the whole grid")

    # --- the ratio collapse -----------------------------------------------------------
    add("yield_spread_by_ratio", round(_spread(d, "ratio", "p_rec"), 3),
        "median p90-p10 of p_rec in 12 log bins of kdext/koff2")
    add("yield_spread_by_kdext", round(_spread(d, x, "p_rec"), 3), "same, binned by kdext alone")
    add("yield_spread_by_koff2", round(_spread(d, y, "p_rec"), 3), "same, binned by koff2 alone")

    # --- turnover range ---------------------------------------------------------------
    add("turnover_mean_min", round(float(df["turnover_mean"].min()), 2), "mean n_kdloop, min over grid")
    add("turnover_mean_max", round(float(df["turnover_mean"].max()), 2), "mean n_kdloop, max over grid")
    add("dissoc_mean_max", round(float(df["dissoc_mean"].max()), 2), "mean n_koff2, max over grid")

    return pd.DataFrame(rows, columns=["quantity", "value", "how"])


def write(df, spec, n_cells, outdir, best=None, observables=("dlc", "dle"), name="summary"):
    t = table(df, spec, n_cells, best=best, observables=observables)
    p = Path(outdir) / f"{name}.tsv"
    t.to_csv(p, sep="\t", index=False)
    return p, t
