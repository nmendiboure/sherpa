from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sherpa.classic.analysis.sweep import common as C

import figures as FG

# One row per number a figure or the text uses. Every readout is at the commitment step; each
# knob is marginalised over the other, exactly as two_knobs draws it.

X, Y = FG.X, FG.Y


def table(df, dlc=None, exp=None):
    sm = C.Summary(X, Y)
    add = sm.add
    add("grid", f"{df[X].nunique()} x {df[Y].nunique()} = {len(df)}", f"{X} x {Y}")

    # --- Fig 5E, the maps ----------------------------------------------------------------
    for m, tag in (("fidelity_recomb", "fidelity"), ("yield_recomb", "yield"), ("leak_recomb", "leak")):
        add(f"{tag}_grid_min", df[m].min(), f"{m}.min() over the grid")
        add(f"{tag}_grid_max", df[m].max(), f"{m}.max() over the grid")

    # --- Fig 5G left, divergence rejection S ---------------------------------------------
    Sx, Sf = FG.marginal(df, X, "fidelity_recomb")
    _, Sy = FG.marginal(df, X, "yield_recomb")
    _, Sl = FG.marginal(df, X, "leak_recomb")
    add("S_fidelity_min", Sf[0], "fidelity_recomb at S=min, mean over joint_l_min")
    add("S_fidelity_max", np.nanmax(Sf), "max fidelity_recomb along S")
    add("S_fidelity_cross_0.95", C.crossing(Sx, Sf, 0.95), "S where fidelity_recomb reaches 0.95")
    add("S_yield_min", Sy[0], "yield_recomb at S=min")
    add("S_yield_max", np.nanmax(Sy), "max yield_recomb along S")
    add("S_leak_min", Sl[0], "leak_recomb at S=min")
    add("S_leak_max", Sl[-1], "leak_recomb at S=max")

    # --- Fig 5G right, size gate L1/2 ----------------------------------------------------
    Lx, Lf = FG.marginal(df, Y, "fidelity_recomb")
    _, Ly = FG.marginal(df, Y, "yield_recomb")
    _, Lt = FG.marginal(df, Y, "th_recomb")
    pk = int(np.nanargmax(Ly))
    add("L_fidelity_min", Lf[0], "fidelity_recomb at joint_l_min=min, mean over S")
    add("L_fidelity_max", np.nanmax(Lf), "max fidelity_recomb along joint_l_min")
    add("L_yield_peak", Ly[pk], "max yield_recomb")
    add("L_yield_peak_at", f"{Lx[pk]:g}", "joint_l_min at the yield peak")
    add("L_yield_at_max", Ly[-1], f"yield_recomb at joint_l_min={Lx[-1]:g}")
    band = Lx[(Lf >= 0.9) & (Ly >= 0.9 * np.nanmax(Ly))]
    add("L_window_lo", f"{band.min():g}" if band.size else "n/a", "min joint_l_min with fidelity>=0.9 and yield>=0.9*peak")
    add("L_window_hi", f"{band.max():g}" if band.size else "n/a", "max of the same band")
    add("L_thalf_at_peak_h", Lt[pk] / 60.0, "t1/2 to LYS2 recombination at the yield peak")
    add("L_thalf_at_max_h", Lt[-1] / 60.0, f"t1/2 at joint_l_min={Lx[-1]:g}")

    # --- Fig 5F, the DLC curves ----------------------------------------------------------
    if dlc:
        curves, dt = dlc
        peaks = FG.dlc_peaks(curves, dt)
        for v, (h, t) in sorted(peaks.items()):
            add(f"dlc_peak_L{v:g}", h, f"peak of the smoothed DLC curve at joint_l_min={v:g}, mean over S")
            add(f"dlc_peak_time_L{v:g}_h", t, "time of that peak, hours")
        lo, hi = min(peaks), max(peaks)
        add("dlc_peak_fold", peaks[hi][0] / peaks[lo][0], f"peak at joint_l_min={hi:g} over {lo:g}")
    if exp is not None and len(exp):
        i = pd.to_numeric(exp["mean"], errors="coerce").idxmax()
        add("wt_dlc_peak", float(exp.loc[i, "mean"]), "measured WT DLC, highest time point")
        add("wt_dlc_peak_time_h", float(exp.loc[i, "time_hour"]), "its time, hours")
    return sm


def write(df, outdir, dlc=None, exp=None):
    return table(df, dlc, exp).write(outdir)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="numbers quoted from the S x L1/2 sweep")
    ap.add_argument("table", help="discrimination_table.tsv written by the sweep")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: next to the table)")
    a = ap.parse_args(argv)
    df = pd.read_csv(a.table, sep="\t")
    p, t = write(df, Path(a.out) if a.out else Path(a.table).parent)
    print(f"[Sj] {len(t)} quoted numbers -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
