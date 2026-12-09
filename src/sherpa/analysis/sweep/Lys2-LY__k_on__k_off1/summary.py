from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sherpa.analysis.sweep import common as C

import loader as LD


def _envelope(df, key, metric="P__t_recombination", n=12):
    d = df[[key, metric]].dropna()
    d = d[d[key] > 0]
    g = d.groupby(pd.qcut(np.log10(d[key]), n, duplicates="drop"), observed=True)[metric]
    return float((g.quantile(0.9) - g.quantile(0.1)).median()), g.median()


def _speed_range(df, x, y, tcol, pcol, n_levels=7, min_p=0.10):
    # the t1/2 range fig_speed draws: masked and smoothed exactly as it does
    d = df.copy()
    d.loc[d[pcol] < min_p, tcol] = np.nan
    curves = [d[np.isclose(d[y], lv)].groupby(x)[tcol].median().sort_index()
              .rolling(3, center=True, min_periods=1).median()
              for lv in LD.levels(np.sort(d[y].dropna().unique()), n_levels)]
    v = pd.concat(curves).dropna() / 60.0
    return float(v.max()), float(v.min())


def _ridge(df, x, y, metric="lys2_dloops_per_cell"):
    # where `metric` peaks in y at each level of x, smoothed as the figure is
    out = {}
    for lv in sorted(df[x].dropna().unique()):
        s = df[np.isclose(df[x], lv)].sort_values(y).set_index(y)[metric]
        s = s.rolling(3, center=True, min_periods=1).median()
        if s.notna().any():
            out[float(lv)] = float(s.idxmax())
    return out


def _diagonal(df, x, y, metric="conv"):
    out = []
    for lv in sorted(df[x].dropna().unique()):
        s = df[np.isclose(df[x], lv)]
        row = s.iloc[(s[y] - lv).abs().argsort()[:1]]
        v = float(row[metric].iloc[0])
        if np.isfinite(v):
            out.append(v)
    return out


def _at(df, x, y, xv, yv):
    s = df[np.isclose(df[x], xv) & np.isclose(df[y], yv)]
    return s.iloc[0] if len(s) else None


def table(df, x, y, n_cells, ref=None, best=None, observables=("dlc", "dle")):
    """One row per number a figure or the text uses. `df` carries the derived columns of
    main.add_derived, `best` the k best-fitting theta if a pareto table was given."""
    sm = C.Summary(x, y)
    add = sm.add
    d = df.assign(affinity=df[x] / df[y])

    add("grid", f"{df[x].nunique()} x {df[y].nunique()} = {len(df)}", f"{x} x {y}")
    add("n_cells", n_cells, "parameters_space.tsv")

    # --- the reference point and the best yield ----------------------------------------
    if ref:
        r = _at(df, x, y, ref[x], ref[y])
        if r is not None:
            add("ref_point", f"{x}={ref[x]:g}, {y}={ref[y]:g}", "the rates the ECDF ladders slice through")
            add("ref_yield", r["P__t_recombination"], "P__t_recombination at the reference")
            add("ref_fidelity", r["fidelity"], "fidelity at the reference")
            add("ref_samples_per_h", round(float(r["probes_per_h"])), "probes_per_h at the reference")
            add("ref_thalf_recomb_h", r["th__t_recombination"] / 60, "t1/2 to recombine there, hours")
    b = df.loc[df["P__t_recombination"].idxmax()]
    add("best_yield", b["P__t_recombination"], "max P__t_recombination over the grid")
    add("best_yield_at", f"{x}={b[x]:g}, {y}={b[y]:g}", "where the yield peaks")
    add("best_yield_samples_per_h", round(float(b["probes_per_h"])), "probes_per_h there")
    add("best_yield_fidelity", b["fidelity"], "fidelity there")
    add("best_yield_thalf_h", b["th__t_recombination"] / 60, "t1/2 to recombine there, hours")

    # --- Fig 4A, sampling rate -----------------------------------------------------------
    top = df[np.isclose(df[x], df[x].max())].groupby(y)["probes_per_h"].median()
    add("sampling_rate_at_max_kon_low_koff1", round(float(top.iloc[0])),
        f"median probes_per_h at {x}=max, {y}=min")
    add("sampling_rate_at_max_kon_high_koff1", round(float(top.iloc[-1])),
        f"median probes_per_h at {x}=max, {y}=max")
    add("sampling_rate_fold", top.iloc[-1] / top.iloc[0], "ratio of the two above")

    # --- Fig 4B, throughput against the ratio --------------------------------------------
    add("yield_min", df["P__t_recombination"].min(), "P__t_recombination.min()")
    add("yield_max", df["P__t_recombination"].max(), "P__t_recombination.max()")
    e_thr, m_thr = _envelope(d, "probes_per_h")
    e_aff, m_aff = _envelope(d, "affinity")
    add("envelope_throughput", e_thr, "median p90-p10 of yield in 12 log bins of probes_per_h")
    add("envelope_ratio_kon_koff1", e_aff, "median p90-p10 of yield in 12 log bins of kon/koff1")
    add("envelope_fold", e_aff / e_thr, "ratio / throughput envelope")
    add("median_yield_top_throughput", m_thr.iloc[-1], "binned median yield, highest throughput bin")
    add("median_yield_plateau_ratio", m_aff.iloc[-4:].mean(),
        "binned median yield, mean of the 4 highest kon/koff1 bins")

    # --- Fig 4C, fate of a sample --------------------------------------------------------
    r = df.groupby(y)[["probes_per_cell", "released"]].median()
    over = r.index[r["released"] >= 0.5]
    add("fate_crossover_koff1", float(over[0]) if len(over) else np.nan,
        "lowest koff1 whose median released fraction reaches 0.5")
    add("released_at_lowest_koff1_pct", r["released"].iloc[0] * 100, "median release_frac at koff1=min")
    add("released_at_highest_koff1_pct", r["released"].iloc[-1] * 100, "median release_frac at koff1=max")
    floor = float(r["probes_per_cell"].iloc[0])
    flat = r.index[r["probes_per_cell"] < 1.1 * floor]
    add("samples_per_cell_floor", round(floor), "median probes_per_cell at koff1=min")
    add("samples_per_cell_floor_holds_to", float(flat.max()) if len(flat) else np.nan,
        "highest koff1 whose median probes_per_cell is within 10% of the floor")
    add("samples_per_cell_top", round(float(r["probes_per_cell"].iloc[-1])),
        "median probes_per_cell at koff1=max")
    add("samples_per_cell_fold", r["probes_per_cell"].iloc[-1] / floor, "ratio of the two above")

    # --- Fig 4D, yield per sample and D-loop output --------------------------------------
    m = df.groupby(y)["matured"].median()
    med = float(df["matured"].median())
    add("dloops_per_sample_median", f"{med:.3e}", "median of dloops_per_cell / probes_per_cell")
    add("samples_per_dloop", round(1 / med), "1 / the above")
    add("yield_per_sample_fold_drop", m.iloc[0] / m.iloc[-1], "median at koff1=min over koff1=max")
    ridge = _ridge(df, x, y)
    if ridge:
        add("ridge_koff1_at_min_kon", min(ridge.items())[1],
            "argmax over koff1 of lys2_dloops_per_cell at the lowest kon, 3-point smoothed")
        add("ridge_koff1_at_max_kon", max(ridge.items())[1], "same at the highest kon")
    add("lys2_dloops_per_cell_max", df["lys2_dloops_per_cell"].max(), "max over the grid")

    # --- Fig 4E, the accepted rates ------------------------------------------------------
    if best is not None and len(best):
        add("best_k", len(best), "k best-fitting theta on " + "+".join(observables))
        for p in (x, y):
            add(f"best_{p}_min", float(best[p].min()), f"{p}.min() over the k best")
            add(f"best_{p}_max", float(best[p].max()), f"{p}.max() over the k best")
        add("best_residence_min_s", round(60 / float(best[y].max())), "60 / koff1.max(), seconds")
        add("best_residence_max_s", round(60 / float(best[y].min())), "60 / koff1.min(), seconds")
        inside = df.merge(best[[x, y]], on=[x, y], how="inner")
        if len(inside):
            add("best_matured_median", f"{inside['matured'].median():.3e}",
                "median D-loops per sample over the k best")
            add("best_samples_per_dloop", round(1 / float(inside["matured"].median())), "1 / the above")

    # --- Fig 4F, the cost ----------------------------------------------------------------
    q = df.dropna(subset=["fidelity"]).copy()
    q["quintile"] = pd.qcut(q["P__t_recombination"], 5)
    fq = q.groupby("quintile", observed=True).agg(fid=("fidelity", "median"),
                                                  th=("th__t_recombination", "median"))
    add("fidelity_lowest_yield_quintile", fq["fid"].iloc[0], "median fidelity, least productive fifth")
    add("fidelity_highest_yield_quintile", fq["fid"].iloc[-1], "median fidelity, most productive fifth")
    add("thalf_lowest_yield_quintile_h", fq["th"].iloc[0] / 60, "median t1/2 to recombine, least productive fifth")
    add("thalf_highest_yield_quintile_h", fq["th"].iloc[-1] / 60, "same, most productive fifth")

    # --- Fig S4B, the drawn t1/2 ranges --------------------------------------------------
    for tcol, pcol, tag in (("th__t_1st_association", "P__t_1st_association", "reaching"),
                            ("th__t_recombination", "P__t_recombination", "recombination")):
        hi, lo = _speed_range(df, x, y, tcol, pcol)
        add(f"thalf_{tag}_slowest_h", hi, f"max of the {tcol} ladder fig_speed draws")
        add(f"thalf_{tag}_fastest_h", lo, "min of the same ladder")

    # --- Fig S4C ------------------------------------------------------------------------
    for col, tag in (("P__t_1st_association", "reaching"), ("P__t_1st_dloop", "dloop")):
        add(f"{tag}_min", df[col].min(), f"{col}.min()")
        add(f"{tag}_max", df[col].max(), f"{col}.max()")

    # --- Fig S4D, the saddle and the fidelity trade --------------------------------------
    add("conv_low_kon_high_koff1", _at(df, x, y, df[x].min(), df[y].max())["conv"],
        "conv at the lowest kon and highest koff1")
    add("conv_high_kon_low_koff1", _at(df, x, y, df[x].max(), df[y].min())["conv"],
        "conv at the highest kon and lowest koff1")
    dg = _diagonal(df, x, y)
    if dg:
        add("conv_diagonal_min", min(dg), "conv along kon = koff1, min")
        add("conv_diagonal_max", max(dg), "conv along kon = koff1, max")
    f_ok = df.dropna(subset=["fidelity"])
    fx, fn = f_ok.loc[f_ok["fidelity"].idxmax()], f_ok.loc[f_ok["fidelity"].idxmin()]
    add("fidelity_max", fx["fidelity"], "fidelity.max() over the grid")
    add("fidelity_min", fn["fidelity"], "fidelity.min() over the grid")
    add("samples_fold_between_fidelity_corners", round(float(fn["probes_per_cell"] / fx["probes_per_cell"])),
        "probes_per_cell at the fidelity minimum over that at the maximum")
    for tag, v in (("at_fidelity_max", float(fx["fidelity"])), ("at_fidelity_min", float(fn["fidelity"]))):
        add(f"offtarget_per_ontarget_{tag}", 1 / v - 1, "1/fidelity - 1, off-target per on-target D-loop")

    # --- load ----------------------------------------------------------------------------
    for col in ("ontarget_per_cell", "offtarget_per_cell"):
        add(f"{col}_min", df[col].min(), f"{col}.min()")
        add(f"{col}_max", df[col].max(), f"{col}.max()")
    return sm


def write(df, x, y, n_cells, outdir, ref=None, best=None, observables=("dlc", "dle")):
    return table(df, x, y, n_cells, ref=ref, best=best, observables=observables).write(outdir)


def main(argv=None):
    """Rebuild the summary from an existing sampling_table.tsv, without re-reading any tar."""
    import argparse
    from main import add_derived, X, Y

    ap = argparse.ArgumentParser(description="numbers quoted from the kon/koff1 sweep")
    ap.add_argument("table", help="sampling_table.tsv written by the sweep")
    ap.add_argument("-j", "--jointfit", default=None, help="jointfit_best.tsv, for the 4E rows")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: next to the table)")
    ap.add_argument("-n", "--n-cells", type=int, default=4000)
    a = ap.parse_args(argv)

    df = add_derived(pd.read_csv(a.table, sep="\t"), a.n_cells)
    best = pd.read_csv(a.jointfit, sep="\t") if a.jointfit else None
    out = Path(a.out) if a.out else Path(a.table).parent
    p, t = write(df, X, Y, a.n_cells, out, best=best)
    print(f"[kon] {len(t)} quoted numbers -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
