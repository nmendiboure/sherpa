"""What the k_on x k_off1 sweep reads: the row of a simulation, and the scores of a calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sherpa.analysis.sweep.archive import Simulation, first_passages

# what a jointfit/pareto_<donor>.tsv can be ranked on, in the order the pipeline writes them
OBSERVABLES = ("dlc", "dle", "4c2h", "4c4h")


def _ratio(num, den):
    return num / den if den > 0 else np.nan


def sampling_row(sim: Simulation, donor: str, step_min: float) -> dict[str, float]:
    """How a simulation samples the genome, and what comes out of it. A cell ends at its first
    extension (Tracker.summarize): the rates are per hour of search, not of the 8 h window."""
    def total(name):
        return np.nansum(sim.stat(name))

    def mean_of_those_with(name, count):
        """A size or a duration is 0, not missing, in a cell without any D-loop."""
        has_some = sim.stat(count) > 0
        return float(np.nanmean(sim.stat(name)[has_some])) if has_some.any() else np.nan

    n_cells = float(sim.stats.shape[1])
    hours = (total("n_time_intra") + total("n_time_inter")) * step_min / 60.0
    probes = total("n_kon")
    ontarget, offtarget = total("n_ontarget_dloops"), total("n_offtarget_dloops")
    return {
        # sampling: what the two rates actually produce
        "probes_per_h": _ratio(probes, hours),
        "probes_per_cell": probes / n_cells,
        # a sample ends either by release (koff1) or by extension into a D-loop attempt
        "release_frac": _ratio(total("n_koff1"), probes),
        "ext_per_probe": _ratio(total("n_kext"), probes),
        # what came out of it
        "dloops_per_cell": total("n_dloops") / n_cells,
        "ontarget_per_cell": ontarget / n_cells,
        "offtarget_per_cell": offtarget / n_cells,
        "fidelity": _ratio(ontarget, ontarget + offtarget),
        "lys2_dloops_per_cell": total("LYS2_n_dloops") / n_cells,
        "dloop_size": mean_of_those_with("avg_dloop_size", "n_dloops"),
        "dloop_stay_min": mean_of_those_with("avg_dloop_stay", "n_dloops") * step_min,
        "lys2_dloop_size": mean_of_those_with("LYS2_avg_dloop_size", "LYS2_n_dloops"),
        **first_passages(sim.ecdf, donor, step_min),
    }


def _calibration_grid(pareto_path, dfp, params):
    """(uid -> params) for the batch the pareto table was scored on. Read from that batch's own
    parameters_space.tsv when it is still above the file (jointfit writes into <batch>/calib-<name>/),
    so a calibration run on a grid the sweep does not share still lands at its true rates."""
    for parent in list(Path(pareto_path).resolve().parents)[:4]:
        p = parent / "parameters_space.tsv"
        if p.is_file():
            d = pd.read_csv(p, sep="\t", dtype={"uid": str})
            if set(params) <= set(d.columns):
                return d[["uid", *params]].drop_duplicates(subset="uid")
    return dfp[["uid", *params]].drop_duplicates(subset="uid")


def load_pareto(pareto_path, observables, dfp, params):
    """A jointfit pareto table placed on the sweep's axes: one row per theta, its summed chi^2
    over `observables`, and the (k_on, koff1) it was simulated at.

    The distances are chi^2 statistics, so they add -- this is the same sum the jointfit stage
    writes as d_joint_<members>, recomputed here for whatever subset the user asked for.
    """
    p = Path(pareto_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"pareto table not found: {p}")
    m = pd.read_csv(p, sep="\t", dtype={"uid": str})
    if "uid" not in m.columns:
        raise ValueError(f"{p.name}: no uid column, this is not a jointfit pareto table")

    cols = [f"d_{o}" for o in observables]
    missing = [o for o, c in zip(observables, cols) if c not in m.columns]
    if missing:
        have = sorted(c[2:] for c in m.columns
                      if c.startswith("d_") and not c.startswith("d_joint"))
        raise ValueError(f"{p.name}: no score for {', '.join(missing)} "
                         f"(scored observables: {', '.join(have) or 'none'})")

    m[cols] = m[cols].apply(pd.to_numeric, errors="coerce")
    n = len(m)
    m = m.dropna(subset=cols)
    if not len(m):
        raise ValueError(f"{p.name}: every row is missing at least one of {', '.join(cols)}")
    if len(m) < n:
        print(f"[kon]   pareto: {n - len(m)}/{n} theta dropped, unscored on one observable")
    m["d_joint"] = m[cols].sum(axis=1)
    flags = [f"in_{o}" for o in observables if f"in_{o}" in m.columns]
    if len(flags) == len(observables):
        # each observable inside its own chi2_95%: the strict reading, not the summed one
        m["in_each"] = np.logical_and.reduce([m[f].to_numpy(bool) for f in flags])

    keep = ["uid", "d_joint", *cols] + [c for c in ("in_each", "is_pareto") if c in m.columns]
    m = m[keep].merge(_calibration_grid(p, dfp, params), on="uid", how="inner")
    if not len(m):
        raise ValueError(f"{p.name}: no uid in common with the sweep -- "
                         f"is it the calibration of a different batch?")
    return m
