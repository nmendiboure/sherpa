from __future__ import annotations

import numpy as np

from sherpa.analysis.sweep import common as C

import figures as FG

# One row per number a figure or the text uses: the baseline bias first, then each gate's
# marginal dose-response, read at the step it governs and at the recombination endpoint.


def _yield_at_fidelity(df, thr):
    d = df.dropna(subset=["fidelity_recomb", "yield_recomb"])
    d = d[d["fidelity_recomb"] >= thr]
    return float(d["yield_recomb"].max()) if len(d) else np.nan


def table(batches, dl, base_row, base_trip, base_swept, fit=None):
    sm = C.Summary(*batches)
    add = sm.add

    # --- Fig 6B, the baseline ------------------------------------------------------------
    add("baseline_from",
        ", ".join(f"{p}={v:g}" for p, v in base_trip.items()) + f" ({base_swept} batch)",
        "nearest sim to the reference triplet, from which the bias and the star are read")
    sizes, is_ontarget = dl["sizes"], dl["is_ontarget"]
    add("baseline_n_dloops_ontarget", int(is_ontarget.sum()), "D-loops on LYS2 at baseline")
    add("baseline_n_dloops_offtarget", int((~is_ontarget).sum()), "off-target D-loops (repeats) at baseline")
    add("baseline_dloop_size_ontarget_bp", sizes[is_ontarget].mean(), "mean D-loop size on LYS2")
    add("baseline_dloop_size_offtarget_bp", sizes[~is_ontarget].mean(), "mean off-target D-loop size (repeats)")
    for tag, ontarget, offtarget in (("reached", "P_assoc", "P_assoc_any"), ("dloop", "yield_dloop", "yield_dloop_any"),
                           ("recomb", "yield_recomb", "leak_recomb")):
        add(f"baseline_{tag}_ontarget", base_row[ontarget], f"{ontarget} at baseline")
        add(f"baseline_{tag}_offtarget", base_row[offtarget], f"{offtarget} at baseline")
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

    # --- the assays: chi^2 of each level's DLC / DLE on LYS2 to the WT ----------------------
    scores, acc = fit or ({}, {})
    for ch, a in acc.items():
        add(f"accept_{ch}", a, f"chi2 of {ch.upper()} a correct model stays under (q95, 1 dof per timepoint)")
    for p, d in scores.items():
        for ch in acc:
            m = d[f"d_{ch}"].to_numpy(float)
            if not np.isfinite(m).any():
                continue
            i = int(np.nanargmin(m))
            ok = d.loc[m <= acc[ch], p]
            add(f"{p}__{ch}_chi2_min", m[i], f"best {ch.upper()} chi2 to WT over the {p} sweep")
            add(f"{p}__{ch}_chi2_argmin", f"{d[p].iloc[i]:g}", f"{p} at the best {ch.upper()} chi2")
            add(f"{p}__{ch}_accepted", f"{ok.min():g}-{ok.max():g}" if len(ok) else "none",
                f"{p} levels whose {ch.upper()} chi2 is under accept_{ch}")
    return sm


def write(batches, dl, base_row, base_trip, base_swept, outdir, fit=None):
    return table(batches, dl, base_row, base_trip, base_swept, fit=fit).write(outdir)
