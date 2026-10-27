from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sherpa.classic.analysis.sweep import common as C

import figures as FG

# One row per number a figure or the text uses. Every readout is at the D-loop formation step.

X, Y = FG.X, FG.Y


def _at(df, xv, yv):
    s = df[np.isclose(df[X], xv) & np.isclose(df[Y], yv)]
    return s.iloc[0] if len(s) else None


def table(df, ref_gap=4.0, ref=None):
    sm = C.Summary(X, Y)
    add = sm.add
    add("grid", f"{df[X].nunique()} x {df[Y].nunique()} = {len(df)}", f"{X} x {Y}")

    # --- Fig 5B, the baseline marked on the maps -----------------------------------------
    if ref:
        r = _at(df, C.nearest(df[X], ref[X]), C.nearest(df[Y], ref[Y]))
        if r is not None:
            add("baseline", f"{X}={r[X]:g}, {Y}={r[Y]:g}", "nearest simulated point to the baseline")
            add("baseline_fidelity", r["fidelity_dloop"], "share of D-loops on LYS2 there")
            add("baseline_yield", r["yield_dloop"], "P(D-loop on LYS2) there")
    add("fidelity_grid_min", df["fidelity_dloop"].min(), "fidelity_dloop.min() over the grid")
    add("fidelity_grid_max", df["fidelity_dloop"].max(), "fidelity_dloop.max() over the grid")
    add("yield_grid_min", df["yield_dloop"].min(), "yield_dloop.min() over the grid")
    add("yield_grid_max", df["yield_dloop"].max(), "yield_dloop.max() over the grid")

    # --- Fig 5C, the slice along Lmin at the reference gap -------------------------------
    add("ref_mm_gap", f"{ref_gap:g}", "the gmm the rows below are taken at")
    L, fid, yld, th = FG.slice_at(df, ref_gap)
    pk = int(np.nanargmax(yld))
    add("fidelity_min", fid[0], f"fidelity_dloop at {Y}=min")
    add("fidelity_max", np.nanmax(fid), f"max fidelity_dloop along {Y}")
    add("fidelity_cross_0.5", C.crossing(L, fid, 0.5), f"{Y} where fidelity reaches 0.5")
    add("fidelity_cross_0.9", C.crossing(L, fid, 0.9), f"{Y} where fidelity reaches 0.9")
    add("fidelity_cross_0.95", C.crossing(L, fid, 0.95), f"{Y} where fidelity reaches 0.95")
    add("yield_peak", yld[pk], "max yield_dloop = P(D-loop on LYS2)")
    add("yield_peak_at", f"{L[pk]:g}", f"{Y} at the yield peak")
    add("yield_at_max_lmin", yld[-1], f"yield_dloop at {Y}={L[-1]:g}")
    band = FG.sweet_spot(L, fid, yld)
    add("sweet_spot_lo", f"{band[0]:g}" if band else "n/a", f"min {Y} with fidelity>=0.85 and yield>=0.9*peak")
    add("sweet_spot_hi", f"{band[1]:g}" if band else "n/a", "max of the same band")
    add("thalf_min_h", np.nanmin(th), f"min t1/2 to the LYS2 D-loop along {Y}")
    add("thalf_at_peak_h", th[pk], "t1/2 to the LYS2 D-loop at the yield peak")
    add("thalf_at_max_lmin_h", th[-1], f"t1/2 at {Y}={L[-1]:g}")

    # --- the gap effect at a Lmin in the transition --------------------------------------
    Ld = C.nearest(df[Y], 27)
    gg = df[np.isclose(df[Y], Ld)].sort_values(X)
    add("fidelity_no_gap", gg["fidelity_dloop"].iloc[0], f"fidelity at {X}=0, {Y}={Ld:g}")
    add("fidelity_ref_gap", gg[np.isclose(gg[X], ref_gap)]["fidelity_dloop"].iloc[0],
        f"fidelity at {X}={ref_gap:g}, {Y}={Ld:g}")
    return sm


def write(df, outdir, ref_gap=4.0, ref=None):
    return table(df, ref_gap, ref).write(outdir)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="numbers quoted from the gmm x Lmin sweep")
    ap.add_argument("table", help="discrimination_table.tsv written by the sweep")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: next to the table)")
    a = ap.parse_args(argv)
    df = pd.read_csv(a.table, sep="\t")
    p, t = write(df, Path(a.out) if a.out else Path(a.table).parent)
    print(f"[mm] {len(t)} quoted numbers -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
