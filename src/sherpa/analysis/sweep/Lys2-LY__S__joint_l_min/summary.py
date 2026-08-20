from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# one row per number the Results text might quote. every readout here is at the recombination
# (commitment) step -- this is the post-D-loop batch. each knob is marginalised over the other,
# exactly as the two_knobs figure draws it.


def _marg(df, p, m):
    g = df.dropna(subset=[m]).groupby(p)[m].mean()
    return g.index.values.astype(float), g.values


def _cross(x, y, thr):
    for i in range(1, len(y)):
        if y[i - 1] < thr <= y[i]:
            return round(float(x[i - 1] + (x[i] - x[i - 1]) * (thr - y[i - 1]) / (y[i] - y[i - 1])), 2)
    return np.nan


def table(df):
    rows = []

    def add(q, v, how):
        rows.append({"quantity": q, "value": v, "how": how})

    nx, ny = df["reject_stringency_S"].nunique(), df["joint_l_min"].nunique()
    add("grid", f"{nx} x {ny} = {len(df)}", "reject_stringency_S x joint_l_min")

    # --- divergence rejection S (the cheap, cost-free knob) --------------------------
    Sx, Sf = _marg(df, "reject_stringency_S", "fidelity_recomb")
    _, Sy = _marg(df, "reject_stringency_S", "yield_recomb")
    _, Sl = _marg(df, "reject_stringency_S", "leak_recomb")
    add("S_fidelity_min", round(float(Sf[0]), 2), "fidelity_recomb at S=min (mean over joint_l_min)")
    add("S_fidelity_cross_0.95", _cross(Sx, Sf, 0.95), "S where fidelity_recomb reaches 0.95")
    add("S_yield_min", round(float(Sy[0]), 2), "yield_recomb at S=min")
    add("S_yield_max", round(float(np.nanmax(Sy)), 2), "max yield_recomb along S (it rises, no cost)")
    add("S_leak_min", round(float(Sl[0]), 2), "leak_recomb at S=min")
    add("S_leak_max", round(float(Sl[-1]), 3), "leak_recomb at S=max")

    # --- size gate joint_l_min (the costly knob) -------------------------------------
    Lx, Lf = _marg(df, "joint_l_min", "fidelity_recomb")
    _, Ly = _marg(df, "joint_l_min", "yield_recomb")
    _, Lt = _marg(df, "joint_l_min", "th_recomb")
    pk = int(np.nanargmax(Ly))
    add("L_fidelity_min", round(float(Lf[0]), 2), "fidelity_recomb at joint_l_min=min (mean over S)")
    add("L_fidelity_max", round(float(np.nanmax(Lf)), 2), "max fidelity_recomb along joint_l_min")
    add("L_yield_peak", round(float(Ly[pk]), 2), "max yield_recomb = P(recombination on LYS2)")
    add("L_yield_peak_at", f"{Lx[pk]:g}", "joint_l_min at the yield peak")
    add("L_yield_at_max", round(float(Ly[-1]), 2), f"yield_recomb at joint_l_min={Lx[-1]:g}")
    band = Lx[(Lf >= 0.9) & (Ly >= 0.9 * np.nanmax(Ly))]
    add("L_window_lo", f"{band.min():g}" if band.size else "n/a",
        "min joint_l_min with fidelity>=0.9 AND yield>=0.9*peak")
    add("L_window_hi", f"{band.max():g}" if band.size else "n/a", "max of the same band")
    add("L_thalf_at_peak_h", round(float(Lt[pk] / 60.0), 2), "t1/2 to LYS2 recombination at the yield peak")
    add("L_thalf_at_max_h", round(float(Lt[-1] / 60.0), 2), f"t1/2 at joint_l_min={Lx[-1]:g}")

    return pd.DataFrame(rows, columns=["quantity", "value", "how"])


def write(df, outdir):
    t = table(df)
    p = Path(outdir) / "summary.tsv"
    p.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(p, sep="\t", index=False)
    return p, t


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="numbers quoted from the post-D-loop batch")
    ap.add_argument("table", help="discrimination_table.tsv written by the sweep")
    ap.add_argument("-o", "--out", default=None, help="output tsv (default: next to the table)")
    a = ap.parse_args(argv)
    df = pd.read_csv(a.table, sep="\t")
    out = Path(a.out) if a.out else Path(a.table).with_name("summary.tsv")
    t = table(df)
    t.to_csv(out, sep="\t", index=False)
    print(f"[Sj] {len(t)} quoted numbers -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
