
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import loader as LD


def _envelope(df, key, metric="P__t_recombination", n=12):
    """Median p10-p90 width of `metric` within log bins of `key`, and the binned median.
    The width is what fig_control prints in each panel."""
    d = df[[key, metric]].dropna()
    d = d[d[key] > 0]
    g = d.groupby(pd.qcut(np.log10(d[key]), n, duplicates="drop"), observed=True)[metric]
    return float((g.quantile(0.9) - g.quantile(0.1)).median()), g.median()


def _speed_range(df, tcol, pcol, y, n_levels=7, min_p=0.10):
    """The t1/2 range fig_speed actually draws, masking and smoothing exactly as it does."""
    d = df.copy()
    d.loc[d[pcol] < min_p, tcol] = np.nan
    curves = [d[np.isclose(d[y], lv)].groupby("r_on")[tcol].median().sort_index()
              .rolling(3, center=True, min_periods=1).median()
              for lv in LD.levels(np.sort(d[y].dropna().unique()), n_levels)]
    v = pd.concat(curves).dropna() / 60.0
    return float(v.max()), float(v.min())


def _ridge(df, x, y, metric="lys2_dloops_per_cell"):
    """Where `metric` peaks in y, for each level of x. One sim per grid point, so the raw
    argmax is noisy and the same 3-point rolling median as the figure is applied first."""
    out = {}
    for lv in sorted(df[x].dropna().unique()):
        s = df[np.isclose(df[x], lv)].sort_values(y).set_index(y)[metric]
        s = s.rolling(3, center=True, min_periods=1).median()
        if s.notna().any():
            out[float(lv)] = float(s.idxmax())
    return out


def _diagonal(df, x, y, metric="conv"):
    """`metric` along the x = y diagonal, snapped to the nearest simulated level."""
    out = []
    for lv in sorted(df[x].dropna().unique()):
        s = df[np.isclose(df[x], lv)]
        row = s.iloc[(s[y] - lv).abs().argsort()[:1]]
        v = float(row[metric].iloc[0])
        if np.isfinite(v):
            out.append(v)
    return out


def _corner(df, x, y, xv, yv, metric="conv"):
    s = df[np.isclose(df[x], xv) & np.isclose(df[y], yv)]
    return float(s[metric].iloc[0]) if len(s) else np.nan


def table(df, spec, n_cells, best=None, observables=("dlc", "dle")):
    """One row per quantity quoted in the text. `df` must already carry the derived columns
    that add_derived builds, and `best` the k best-fitting theta if a pareto table was given."""
    x, y = spec["x"], spec["y"]
    rows = []

    def add(key, value, how):
        rows.append({"quantity": key, "value": value, "how": how})

    # --- the design -------------------------------------------------------------------
    add("grid", f"{df[x].nunique()} x {df[y].nunique()} = {len(df)}",
        f"{x}.nunique() x {y}.nunique()")
    add("n_cells", n_cells, "parameters_space.tsv")

    # --- Fig 4A, sampling throughput --------------------------------------------------
    top = df[np.isclose(df[x], df[x].max())].groupby(y)["probes_per_h"].median()
    add("sampling_rate_at_max_kon_low_koff1", round(float(top.iloc[0])),
        f"median probes_per_h at {x}=max, {y}=min")
    add("sampling_rate_at_max_kon_high_koff1", round(float(top.iloc[-1])),
        f"median probes_per_h at {x}=max, {y}=max")
    add("sampling_rate_fold", round(float(top.iloc[-1] / top.iloc[0]), 1),
        "ratio of the two above")

    # --- Fig 4B, throughput against affinity ------------------------------------------
    d = df.assign(affinity=df[x] / df[y])
    add("yield_min", round(float(df["P__t_recombination"].min()), 3),
        "P__t_recombination.min()")
    add("yield_max", round(float(df["P__t_recombination"].max()), 3),
        "P__t_recombination.max()")
    e_thr, m_thr = _envelope(d, "probes_per_h")
    e_aff, m_aff = _envelope(d, "affinity")
    add("envelope_throughput", round(e_thr, 3),
        "median p90-p10 of yield in 12 log bins of probes_per_h")
    add("envelope_affinity", round(e_aff, 3),
        "median p90-p10 of yield in 12 log bins of kon/koff1")
    add("envelope_ratio", round(e_aff / e_thr, 2), "affinity / throughput envelope")
    add("median_yield_top_throughput", round(float(m_thr.iloc[-1]), 3),
        "binned median yield, highest throughput bin")
    add("median_yield_plateau_affinity", round(float(m_aff.iloc[-4:].mean()), 3),
        "binned median yield, mean of the 4 highest affinity bins")

    # --- Fig 4C, fate of a sample -----------------------------------------------------
    r = df.groupby(y)[["probes_per_cell", "released"]].median()
    over = r.index[r["released"] >= 0.5]
    add("fate_crossover_koff1", float(over[0]) if len(over) else np.nan,
        "lowest koff1 whose median released fraction reaches 0.5")
    add("released_at_lowest_koff1", round(float(r["released"].iloc[0]) * 100, 1),
        "median release_frac at koff1=min, in %")
    add("released_at_highest_koff1", round(float(r["released"].iloc[-1]) * 100, 1),
        "median release_frac at koff1=max, in %")
    floor = float(r["probes_per_cell"].iloc[0])
    flat = r.index[r["probes_per_cell"] < 1.1 * floor]
    add("samples_per_cell_floor", round(floor), "median probes_per_cell at koff1=min")
    add("samples_per_cell_floor_holds_to", float(flat.max()) if len(flat) else np.nan,
        "highest koff1 whose median probes_per_cell is still within 10% of the floor")
    add("samples_per_cell_top", round(float(r["probes_per_cell"].iloc[-1])),
        "median probes_per_cell at koff1=max")
    add("samples_per_cell_fold", round(float(r["probes_per_cell"].iloc[-1] / floor), 2),
        "ratio of the two above")

    # --- Fig 4D, yield per sample and D-loop output -----------------------------------
    m = df.groupby(y)["matured"].median()
    med = float(df["matured"].median())
    add("dloops_per_sample_median", f"{med:.3e}",
        "median over the grid of dloops_per_cell / probes_per_cell, genome-wide")
    add("samples_per_dloop", round(1 / med), "1 / the above")
    add("yield_per_sample_fold_drop", round(float(m.iloc[0] / m.iloc[-1]), 1),
        "median at koff1=min over median at koff1=max")
    ridge = _ridge(df, x, y)
    if ridge:
        add("ridge_koff1_at_min_kon", min(ridge.items())[1],
            "argmax over koff1 of lys2_dloops_per_cell at the lowest kon, 3-point smoothed")
        add("ridge_koff1_at_max_kon", max(ridge.items())[1],
            "same at the highest kon")

    # --- Fig 4E, the accepted rates ---------------------------------------------------
    if best is not None and len(best):
        add("best_k", len(best), "k best-fitting theta on " + "+".join(observables))
        for p in (x, y):
            add(f"best_{p}_min", float(best[p].min()), f"{p}.min() over the k best")
            add(f"best_{p}_max", float(best[p].max()), f"{p}.max() over the k best")
        add("best_residence_min_s", round(60 / float(best[y].max())),
            "60 / koff1.max(), in seconds")
        add("best_residence_max_s", round(60 / float(best[y].min())),
            "60 / koff1.min(), in seconds")

    # --- Fig 4F, the cost -------------------------------------------------------------
    q = df.dropna(subset=["fidelity"]).copy()
    q["quintile"] = pd.qcut(q["P__t_recombination"], 5)
    fq = q.groupby("quintile", observed=True).agg(
        fid=("fidelity", "median"), th=("th__t_recombination", "median"))
    add("fidelity_lowest_yield_quintile", round(float(fq["fid"].iloc[0]), 2),
        "median fidelity in the least productive fifth of the grid")
    add("fidelity_highest_yield_quintile", round(float(fq["fid"].iloc[-1]), 2),
        "median fidelity in the most productive fifth")
    add("thalf_lowest_yield_quintile_h", round(float(fq["th"].iloc[0]) / 60, 1),
        "median th__t_recombination / 60 in the least productive fifth")
    add("thalf_highest_yield_quintile_h", round(float(fq["th"].iloc[-1]) / 60, 1),
        "same in the most productive fifth")

    # --- Fig S5B, drawn ranges rather than raw ones -----------------------------------
    for tcol, pcol, tag in (("th__t_1st_association", "P__t_1st_association", "reaching"),
                            ("th__t_recombination", "P__t_recombination", "recombination")):
        hi, lo = _speed_range(df, tcol, pcol, y)
        add(f"thalf_{tag}_slowest_h", round(hi, 1),
            f"max of the {tcol} ladder fig_speed draws (masked at P<0.10, 3-point smoothed)")
        add(f"thalf_{tag}_fastest_h", round(lo, 1), "min of the same ladder")

    # --- Fig S5C ----------------------------------------------------------------------
    for col, tag in (("P__t_1st_association", "reaching"), ("P__t_1st_dloop", "dloop")):
        add(f"{tag}_min", round(float(df[col].min()), 2), f"{col}.min()")
        add(f"{tag}_max", round(float(df[col].max()), 2), f"{col}.max()")

    # --- Fig S5D, the saddle and the fidelity trade -----------------------------------
    add("conv_low_kon_high_koff1", round(_corner(df, x, y, df[x].min(), df[y].max()), 2),
        "conv at the lowest kon and highest koff1")
    add("conv_high_kon_low_koff1", round(_corner(df, x, y, df[x].max(), df[y].min()), 2),
        "conv at the highest kon and lowest koff1")
    dg = _diagonal(df, x, y)
    if dg:
        add("conv_diagonal_min", round(min(dg), 2), "conv along kon = koff1, min")
        add("conv_diagonal_max", round(max(dg), 2), "conv along kon = koff1, max")
    f_ok = df.dropna(subset=["fidelity"])
    fx, fn = f_ok.loc[f_ok["fidelity"].idxmax()], f_ok.loc[f_ok["fidelity"].idxmin()]
    add("fidelity_max", round(float(fx["fidelity"]), 2), "fidelity.max() over the grid")
    add("fidelity_min", round(float(fn["fidelity"]), 2), "fidelity.min() over the grid")
    add("samples_fold_between_fidelity_corners",
        round(float(fn["probes_per_cell"] / fx["probes_per_cell"])),
        "probes_per_cell at the fidelity minimum over that at the maximum")
    for tag, v in (("at_fidelity_max", float(fx["fidelity"])),
                   ("at_fidelity_min", float(fn["fidelity"]))):
        add(f"heterologous_per_homologous_{tag}", round(1 / v - 1, 2),
            "1/fidelity - 1, D-loops elsewhere for one on the donor")

    return pd.DataFrame(rows, columns=["quantity", "value", "how"])


def write(df, spec, n_cells, outdir, best=None, observables=("dlc", "dle"), name="summary"):
    t = table(df, spec, n_cells, best=best, observables=observables)
    p = Path(outdir) / f"{name}.tsv"
    t.to_csv(p, sep="\t", index=False)
    return p, t


def main(argv=None):
    """Rebuild the table from an existing sampling_table.tsv, without re-reading any tar.

        python summary.py <sampling_table.tsv> [-j jointfit_best.tsv] [-o OUT] [-n N_CELLS]
    """
    import argparse
    from main import add_derived                      # local: main imports this module

    ap = argparse.ArgumentParser(description="quantities quoted in the Results text")
    ap.add_argument("table", help="sampling_table.tsv written by the sweep")
    ap.add_argument("-j", "--jointfit", default=None, help="jointfit_best.tsv, for the 4E rows")
    ap.add_argument("-o", "--out", default=None, help="output tsv (default: next to the table)")
    ap.add_argument("-n", "--n-cells", type=int, default=4000)
    a = ap.parse_args(argv)

    df = add_derived(pd.read_csv(a.table, sep="\t"), a.n_cells)
    best = pd.read_csv(a.jointfit, sep="\t") if a.jointfit else None
    out = Path(a.out) if a.out else Path(a.table).with_name("summary.tsv")
    t = table(df, {"x": "r_on", "y": "r_off1"}, a.n_cells, best=best)
    t.to_csv(out, sep="\t", index=False)
    print(f"[kon] {len(t)} quoted numbers -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
