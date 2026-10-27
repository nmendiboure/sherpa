from __future__ import annotations

import numpy as np

from sherpa.classic.analysis.sweep import common as C

import figures as FG

# One row per number a figure or the text uses: the baseline bias first, then each gate's
# marginal dose-response, read at the step it governs and at the recombination endpoint.


def _yield_at_fidelity(df, thr):
    d = df.dropna(subset=["fidelity_recomb", "yield_recomb"])
    d = d[d["fidelity_recomb"] >= thr]
    return float(d["yield_recomb"].max()) if len(d) else np.nan


def table(batches, dl, base_row, base_trip, base_swept):
    sm = C.Summary(*batches)
    add = sm.add

    # --- Fig 6B, the baseline ------------------------------------------------------------
    add("baseline_from",
        ", ".join(f"{p}={v:g}" for p, v in base_trip.items()) + f" ({base_swept} batch)",
        "nearest sim to the reference triplet, from which the bias and the star are read")
    sizes, is_hom = dl["sizes"], dl["is_hom"]
    add("baseline_n_dloops_allelic", int(is_hom.sum()), "D-loops on LYS2 at baseline")
    add("baseline_n_dloops_ectopic", int((~is_hom).sum()), "D-loops on repeats at baseline")
    add("baseline_dloop_size_allelic_bp", sizes[is_hom].mean(), "mean D-loop size on LYS2")
    add("baseline_dloop_size_ectopic_bp", sizes[~is_hom].mean(), "mean D-loop size on repeats")
    for tag, hom, ecto in (("reached", "P_assoc", "P_assoc_any"), ("dloop", "yield_dloop", "yield_dloop_any"),
                           ("recomb", "yield_recomb", "leak_recomb")):
        add(f"baseline_{tag}_allelic", base_row[hom], f"{hom} at baseline")
        add(f"baseline_{tag}_ectopic", base_row[ecto], f"{ecto} at baseline")
    add("baseline_fidelity_dloop", base_row["fidelity_dloop"], "share of D-loops on LYS2 at baseline")
    add("baseline_fidelity_recomb", base_row["fidelity_recomb"], "share of recombination on LYS2 at baseline")

    # --- Fig 6C, D: each gate ------------------------------------------------------------
    for p in batches:
        df = batches[p][0]
        xf, fid = FG.marginal(df, p, "fidelity_recomb")
        xy, yld = FG.marginal(df, p, "yield_recomb")
        _, fdl = FG.marginal(df, p, "fidelity_dloop")
        pk = int(np.nanargmax(yld))
        add(f"{p}__range", f"{xf.min():g}-{xf.max():g}", f"tested range of {p}")
        add(f"{p}__fidelity_min", fid[0], f"recombination fidelity at {p}=min")
        add(f"{p}__fidelity_max", np.nanmax(fid), f"max recombination fidelity over the {p} sweep")
        add(f"{p}__fidelity_cross_0.9", C.crossing(xf, fid, 0.9), f"{p} at which fidelity first reaches 0.9")
        add(f"{p}__yield_min", np.nanmin(yld), f"min correct-donor yield over {p}")
        add(f"{p}__yield_peak", yld[pk], f"max correct-donor yield over {p}")
        add(f"{p}__yield_peak_at", f"{xy[pk]:g}", f"{p} at the yield peak")
        add(f"{p}__yield_at_max_param", yld[-1], f"correct-donor yield at {p}={xy[-1]:g}")
        add(f"{p}__yield_at_fidelity_0.9", _yield_at_fidelity(df, 0.9),
            f"best yield still reachable at fidelity>=0.9 along {p}")
        add(f"{p}__dloop_fidelity_min", np.nanmin(fdl), f"share of D-loops on LYS2, min over {p}")
        add(f"{p}__dloop_fidelity_max", np.nanmax(fdl), f"share of D-loops on LYS2, max over {p}")
    return sm


def write(batches, dl, base_row, base_trip, base_swept, outdir):
    return table(batches, dl, base_row, base_trip, base_swept).write(outdir)
