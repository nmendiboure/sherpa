from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# One row per number the Results text might quote. The baseline block is the bias (all knobs at the
# common operating point); each knob block is its marginal dose-response, read at the step the knob
# governs -- L_min at nucleation, L_1/2 and S at commitment, and all three at the final recombination
# endpoint so the three are comparable on one currency.


def _marg(df, p, m):
    g = df.dropna(subset=[m]).groupby(p)[m].mean()
    return g.index.values.astype(float), g.values


def _cross(x, y, thr):
    """Smallest x at which y first reaches thr (linear interpolation); nan if it never does."""
    for i in range(1, len(y)):
        if y[i - 1] < thr <= y[i]:
            return round(float(x[i - 1] + (x[i] - x[i - 1]) * (thr - y[i - 1]) / (y[i] - y[i - 1])), 2)
    return np.nan


def _yield_at_fidelity(df, thr):
    """The best correct-donor yield this knob can still deliver once fidelity >= thr -- the number
    the frontier is really about (how much yield each route keeps at a fixed quality)."""
    d = df.dropna(subset=["fidelity_recomb", "yield_recomb"])
    d = d[d["fidelity_recomb"] >= thr]
    return round(float(d["yield_recomb"].max()), 3) if len(d) else np.nan


def table(batches, base_row, base_trip, base_swept):
    rows = []

    def add(q, v, how):
        rows.append({"quantity": q, "value": v, "how": how})

    # --- baseline: the bias -----------------------------------------------------------------
    add("baseline_from",
        f"L_min={base_trip['dloop_min_size']:g}, L_1/2={base_trip['joint_l_min']:g}, "
        f"S={base_trip['reject_stringency_S']:g} ({base_swept} batch)",
        "nearest sim to the reference triplet, from which the bias/star are read")
    add("baseline_fidelity_dloop", round(float(base_row["fidelity_dloop"]), 3),
        "share of D-loops on LYS2 at baseline (nucleation)")
    add("baseline_fidelity_recomb", round(float(base_row["fidelity_recomb"]), 3),
        "share of recombination on LYS2 at baseline (commitment)")
    add("baseline_yield_recomb", round(float(base_row["yield_recomb"]), 3),
        "P(recombination on LYS2) per cell at baseline")
    add("baseline_leak_recomb", round(float(base_row["leak_recomb"]), 3),
        "P(recombination on a repeat) per cell at baseline")

    # --- per knob: effect, cost, stage ------------------------------------------------------
    for p in batches:
        df = batches[p][0]
        xf, fid = _marg(df, p, "fidelity_recomb")
        xy, yld = _marg(df, p, "yield_recomb")
        xd, fdl = _marg(df, p, "fidelity_dloop")
        pk = int(np.nanargmax(yld))
        add(f"{p}__fidelity_max", round(float(np.nanmax(fid)), 3),
            f"max recombination fidelity over the {p} sweep")
        add(f"{p}__fidelity_cross_0.9", _cross(xf, fid, 0.9),
            f"{p} at which fidelity first reaches 0.9")
        add(f"{p}__yield_peak", round(float(yld[pk]), 3), f"max correct-donor yield over {p}")
        add(f"{p}__yield_peak_at", f"{xy[pk]:g}", f"{p} at the yield peak")
        add(f"{p}__yield_at_max_param", round(float(yld[-1]), 3),
            f"correct-donor yield at {p}={xy[-1]:g} (the top of the sweep)")
        add(f"{p}__yield_at_fidelity_0.9", _yield_at_fidelity(df, 0.9),
            f"best yield still reachable at fidelity>=0.9 along {p}")
        add(f"{p}__nucleation_fidelity_gain", round(float(np.nanmax(fdl) - np.nanmin(fdl)), 3),
            f"change in nucleation fidelity over {p} (>0 only if the knob gates nucleation)")

    return pd.DataFrame(rows, columns=["quantity", "value", "how"])


def write(batches, base_row, base_trip, base_swept, outdir):
    t = table(batches, base_row, base_trip, base_swept)
    p = Path(outdir) / "summary.tsv"
    p.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(p, sep="\t", index=False)
    return p, t
