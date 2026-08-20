from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# one row per number the Results text might quote, so a figure and the prose cite the same value.
# every readout here is at the D-loop nucleation step (this is the pre-D-loop batch).


def _cross(x, y, thr):
    # the x where the curve first reaches thr, linearly interpolated between grid points
    for i in range(1, len(y)):
        if y[i - 1] < thr <= y[i]:
            return round(float(x[i - 1] + (x[i] - x[i - 1]) * (thr - y[i - 1]) / (y[i] - y[i - 1])), 1)
    return np.nan


def _nearest(s, v):
    a = np.sort(pd.to_numeric(s, errors="coerce").dropna().unique())
    return float(a[np.argmin(np.abs(a - v))])


def table(df, ref_gap=4.0):
    rows = []

    def add(q, v, how):
        rows.append({"quantity": q, "value": v, "how": how})

    nx, ny = df["mm_gap_rad51"].nunique(), df["dloop_min_size"].nunique()
    add("grid", f"{nx} x {ny} = {len(df)}", "mm_gap_rad51 x dloop_min_size")
    add("ref_mm_gap", f"{ref_gap:g}", "proofreading slice the dloop_min_size rows below are taken at")

    d = df[np.isclose(df["mm_gap_rad51"], ref_gap)].sort_values("dloop_min_size")
    L = d["dloop_min_size"].to_numpy(float)
    fid, yld = d["fidelity_dloop"].to_numpy(float), d["yield_dloop"].to_numpy(float)
    th = d["th_dloop"].to_numpy(float) / 60.0
    pk = int(np.nanargmax(yld))

    add("fidelity_min", round(float(fid[0]), 2), "fidelity_dloop at dloop_min_size=min")
    add("fidelity_max", round(float(np.nanmax(fid)), 2), "max fidelity_dloop along dloop_min_size")
    add("fidelity_cross_0.5", _cross(L, fid, 0.5), "dloop_min_size where fidelity reaches 0.5")
    add("fidelity_cross_0.9", _cross(L, fid, 0.9), "dloop_min_size where fidelity reaches 0.9")

    add("yield_peak", round(float(yld[pk]), 2), "max yield_dloop = P(D-loop on LYS2)")
    add("yield_peak_at", f"{L[pk]:g}", "dloop_min_size at the yield peak")
    add("yield_at_max_dmin", round(float(yld[-1]), 2), f"yield_dloop at dloop_min_size={L[-1]:g}")

    band = L[(fid >= 0.85) & (yld >= 0.9 * np.nanmax(yld))]
    add("sweet_spot_lo", f"{band.min():g}" if band.size else "n/a",
        "min dloop_min_size with fidelity>=0.85 AND yield>=0.9*peak")
    add("sweet_spot_hi", f"{band.max():g}" if band.size else "n/a", "max of the same band")

    add("thalf_at_peak_h", round(float(th[pk]), 2), "t1/2 to the LYS2 D-loop at the yield peak")
    add("thalf_at_max_dmin_h", round(float(th[-1]), 2), f"t1/2 at dloop_min_size={L[-1]:g}")

    # proofreading effect: no gap vs the reference gap, at a dloop_min_size in the transition
    Ld = _nearest(df["dloop_min_size"], 27)
    gg = df[np.isclose(df["dloop_min_size"], Ld)].sort_values("mm_gap_rad51")
    add("fidelity_no_proofreading", round(float(gg["fidelity_dloop"].iloc[0]), 2),
        f"fidelity at mm_gap_rad51=0, dloop_min_size={Ld:g}")
    add("fidelity_ref_proofreading",
        round(float(gg[np.isclose(gg["mm_gap_rad51"], ref_gap)]["fidelity_dloop"].iloc[0]), 2),
        f"fidelity at mm_gap_rad51={ref_gap:g}, dloop_min_size={Ld:g}")

    return pd.DataFrame(rows, columns=["quantity", "value", "how"])


def write(df, outdir, ref_gap=4.0):
    t = table(df, ref_gap)
    p = Path(outdir) / "summary.tsv"
    p.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(p, sep="\t", index=False)
    return p, t


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="numbers quoted from the synaptic-complex batch")
    ap.add_argument("table", help="discrimination_table.tsv written by the sweep")
    ap.add_argument("-o", "--out", default=None, help="output tsv (default: next to the table)")
    a = ap.parse_args(argv)
    df = pd.read_csv(a.table, sep="\t")
    out = Path(a.out) if a.out else Path(a.table).with_name("summary.tsv")
    t = table(df)
    t.to_csv(out, sep="\t", index=False)
    print(f"[mm] {len(t)} quoted numbers -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
