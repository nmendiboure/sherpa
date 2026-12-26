"""What the k_on x k_off1 sweep reads: the row of a simulation, and the scores of a calibration."""

import numpy as np
import pandas as pd

from sherpa.analysis.sweep.archive import Simulation, first_passages, ratio


def sampling_row(sim: Simulation, donor: str) -> dict[str, float]:
    """How a simulation samples the genome, and what comes out of it. A cell ends at its first
    extension (Tracker.summarize): the rates are per hour of search, not of the 8 h window."""
    def mean_of_those_with(name, count):
        """A size or a duration is 0, not missing, in a cell without any D-loop."""
        has_some = sim.stat(count) > 0
        return float(np.nanmean(sim.stat(name)[has_some])) if has_some.any() else np.nan

    n_cells, total = float(sim.stats.shape[1]), sim.total
    hours = (total("time_intra") + total("time_inter")) / 3600
    probes = total("n_kon")
    ontarget, offtarget = total("n_ontarget_dloops"), total("n_offtarget_dloops")
    return {
        # sampling: what the two rates actually produce
        "probes_per_h": ratio(probes, hours),
        "probes_per_cell": probes / n_cells,
        # a sample ends either by release (koff1) or by extension into a D-loop attempt
        "release_frac": ratio(total("n_koff1"), probes),
        "ext_per_probe": ratio(total("n_kext"), probes),
        # what came out of it
        "dloops_per_cell": total("n_dloops") / n_cells,
        "ontarget_per_cell": ontarget / n_cells,
        "offtarget_per_cell": offtarget / n_cells,
        "fidelity": ratio(ontarget, ontarget + offtarget),
        "lys2_dloops_per_cell": total("LYS2_n_dloops") / n_cells,
        "dloop_size": mean_of_those_with("avg_dloop_size", "n_dloops"),
        "dloop_period_min": mean_of_those_with("avg_dloop_period", "n_dloops") / 60,
        "lys2_dloop_size": mean_of_those_with("LYS2_avg_dloop_size", "LYS2_n_dloops"),
        **first_passages(sim, donor),
    }


def load_pareto(path, observables, design, params):
    """The table of a calibration of this grid, for the experiments asked: uid, d_joint (sum of their
    scores), d_<observable>, in_each (all accept it), and the parameters `params`."""
    table = pd.read_csv(path, sep="\t", dtype={"uid": str})
    missing = [o for o in observables if f"d_{o}" not in table]
    if missing:
        raise ValueError(f"{path}: not scored on {', '.join(missing)}")
    scores = [f"d_{o}" for o in observables]
    table["d_joint"] = table[scores].sum(axis=1)
    table["in_each"] = table[[f"in_{o}" for o in observables]].all(axis=1)
    table = table[["uid", "d_joint", *scores, "in_each"]].merge(design[["uid", *params]], on="uid")
    if table.empty:
        raise ValueError(f"{path} is the calibration of another batch: no uid in common")
    return table
