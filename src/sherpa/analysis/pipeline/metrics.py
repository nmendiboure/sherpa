"""The outputs of the model that `sherpa importance` explains: from the records of one simulation to
one row of numbers (reduce_metrics).

A metric is named <scope>__<what>__<quantity>__<over what>__<statistic>, and every scope has the same
ones:

    global             every D-loop
    ontarget           the D-loops on a donor
    offtarget          the others
    donor__<name>      those of one donor

Its times are in seconds. A metric that cannot be computed is NaN.
"""

from __future__ import annotations

import re
from typing import Callable, Dict, Sequence

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# Key metrics (phase-structured, then flattened)
# ---------------------------------------------------------------------

# HEADLINE curated target set: ~10 metrics across 7 biological axes, ONE representative
# per correlation cluster, chosen for biological centrality + high CV R². These are the
# ONLY metrics the sensitivity stage scores; reduce_metrics gives them all, to browse.
# De-redundification rules already baked in:
#   (a) additive COUNT/RATE: keep ONE intensity axis (global) + the composition split
#       (fraction_ontarget), not on-target AND off-target AND global.
#   (b) dispersion of right-skewed positive distributions uses idr_log (fold-spread
#       log10(q90/q10), decoupled from the median), not the raw idr.
#   (c) per_cell = prevalence x per_pos_cell -> never a target (product of the other two).
# the ontarget/offtarget split is kept ONLY where that contrast IS the question (extension outcome, size,
# D-loop 1st passage); elsewhere a single global representative stands for its cluster.
KEY_METRICS_FAMILIES = {
    # overall D-loop formation activity (prevalence)
    "D-LOOP ACTIVITY": [
        "global__dloop__cellpos_rate__raw__logit",
    ],
    # share of D-loop+ cells with at least one on-target D-loop -- THE headline targeting readout
    "ON-TARGET FRACTION": [
        "ontarget__dloop__cellpos_rate__cond_dloop__rate",
    ],
    # D-loop extension outcome, target donor vs off-target sites (the on/off-target contrast)
    "EXTENSION OUTCOME": [
        "ontarget__dext__cellpos_rate__cond_dloop__rate",
        "offtarget__dext__cellpos_rate__cond_dloop__rate",
    ],
    # D-loop size, on-target vs off-target (off-target strongly param-determined, on-target much less -- a result)
    "D-LOOP SIZE": [
        "ontarget__dloop__size__event__median",
        "offtarget__dloop__size__event__median",
    ],
    # size dispersion (idr_log = fold-spread, decoupled from the median)
    "SIZE DISPERSION": [
        "offtarget__dloop__size__event__idr_log",
    ],
    # D-loop persistence / occupancy (represents the timing/persistence cluster)
    "D-LOOP PERSISTENCE": [
        "global__dloop__period__event__median",
    ],
    # first-passage time to the first kon association on the target donor (larger =
    # slower); on-target only -- off-target has no single locus: anywhere in the genome, this time
    # tells how many sites there are, not kon/koff/jump
    "SC 1ST PASSAGE": [
        "ontarget__dloop__time_association__cell__median",
    ],
    # first-passage time to an actual D-loop on that donor, from simulation start -- unlike
    # the per-event delta this replaces, it does NOT hide the koff1/koff2 turnover spent on
    # fragments that touched the donor and failed before the one that succeeded, on-target vs off-target
    "D-LOOP 1ST PASSAGE": [
        "ontarget__dloop__time_1st_passage__cell__median",
        "offtarget__dloop__time_1st_passage__cell__median",
    ],
}


# ---------------------------------------------------------------------
# Naming helpers
# ---------------------------------------------------------------------

# metric key -> its family label (the human name already lives in KEY_METRICS_FAMILIES)
_METRIC_FAMILY = {m: fam for fam, members in KEY_METRICS_FAMILIES.items() for m in members}


def pretty_label(metric: str) -> str:
    """The name of a key metric on an axis: its family, and on-target or off-target when the name does
    not say it. Neither the statistic nor the unit: give them in the caption."""
    family = _METRIC_FAMILY[metric]
    tag = {"ontarget": "on-target", "offtarget": "off-target"}.get(metric.split("__", 1)[0])
    label = family.capitalize().replace("Sc ", "SC ")
    return f"{label} ({tag})" if tag and tag not in family.lower() else label


# Unit of each key metric, for the axes. "s" = a time in seconds, drawn in minutes (axis_scale).
METRIC_UNITS = {
    "global__dloop__cellpos_rate__raw__logit": "logit",
    "ontarget__dloop__cellpos_rate__cond_dloop__rate": "fraction of D-loop$^+$ cells",
    "ontarget__dext__cellpos_rate__cond_dloop__rate": "fraction of D-loop$^+$ cells",
    "offtarget__dext__cellpos_rate__cond_dloop__rate": "fraction of D-loop$^+$ cells",
    "ontarget__dloop__size__event__median": "nt",
    "offtarget__dloop__size__event__median": "nt",
    "offtarget__dloop__size__event__idr_log": "$\\log_{10}$ fold q90/q10",
    "global__dloop__period__event__median": "s",
    "ontarget__dloop__time_association__cell__median": "s",
    "ontarget__dloop__time_1st_passage__cell__median": "s",
    "offtarget__dloop__time_1st_passage__cell__median": "s",
}


def axis_scale(metric: str) -> float:
    """Multiplier to apply before a metric is drawn on an axis: the times are read in minutes."""
    return 1 / 60 if METRIC_UNITS.get(str(metric)) == "s" else 1.0


# ---------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------

# Below this number of cells with a D-loop, a rate among them is left NaN: it would mostly be the
# noise of the sampling, and look like the effect of a parameter.
MIN_POSITIVE_CELLS = 30


def _numbers(row) -> np.ndarray:
    """The values of a row or a column; NaN where the event never happened (empty or inf)."""
    values = pd.to_numeric(pd.Series(np.asarray(row)), errors="coerce").to_numpy(dtype=float)
    return np.where(np.isfinite(values), values, np.nan)


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den > 0 else float("nan")


def _quantiles(values: np.ndarray, *q: float) -> list[float]:
    values = values[np.isfinite(values)]
    return np.quantile(values, q).tolist() if values.size else [float("nan")] * len(q)


def _spread(name: str, values: np.ndarray) -> Dict[str, float]:
    """The median, and two dispersions: idr = q90 - q10, idr_log = log10(q90 / q10). For sizes and
    times, idr grows with the median and idr_log does not."""
    low, median, high = _quantiles(values, 0.1, 0.5, 0.9)
    positive = values[np.isfinite(values) & (values > 0)]
    low_log, high_log = _quantiles(np.log10(positive), 0.1, 0.9)
    return {f"{name}__median": median, f"{name}__idr": high - low,
            f"{name}__idr_log": high_log - low_log if positive.size > 1 else float("nan")}


# ---------------------------------------------------------------------
# One scope
# ---------------------------------------------------------------------

def _cell_metrics(scope: str, stats: pd.DataFrame, rows: Dict[str, str], extended: np.ndarray,
                  logit: Callable) -> Dict[str, float]:
    """How many cells form a D-loop of this scope and extend it, and when. `rows` names the rows of
    the summary; `extended` tells the cells whose first extension is in this scope."""
    n_dloops = _numbers(stats.loc[rows["n_dloops"]])
    first_dloop = _numbers(stats.loc[rows["first_dloop"]])
    first_dext = _numbers(stats.loc["t_1st_dext"])
    n_cells = len(n_dloops)
    n_with = int(np.count_nonzero(n_dloops > 0))
    n_with_any = int(np.count_nonzero(_numbers(stats.loc["n_dloops"]) > 0))
    n_extended = int(np.count_nonzero(extended))

    def among_positive(n):                         # among the cells with a D-loop, on any site
        return _ratio(n, n_with_any) if n_with_any >= MIN_POSITIVE_CELLS else float("nan")

    dloop, dext = f"{scope}__dloop", f"{scope}__dext"
    return {
        f"{dloop}__count__raw__total": n_dloops.sum(),
        f"{dloop}__count__per_cell__mean": n_dloops.mean(),
        f"{dloop}__count__per_pos_cell__mean": _ratio(n_dloops.sum(), n_with),
        f"{dloop}__n_pos_cells__raw__count": n_with,
        f"{dloop}__cellpos_rate__raw__rate": n_with / n_cells,
        f"{dloop}__cellpos_rate__raw__logit": logit(n_with / n_cells),
        f"{dloop}__cellpos_rate__cond_dloop__rate": among_positive(n_with),
        **_spread(f"{dloop}__time_1st_passage__cell", first_dloop),
        f"{dext}__cellpos_rate__raw__rate": n_extended / n_cells,
        f"{dext}__cellpos_rate__raw__logit": logit(n_extended / n_cells),
        f"{dext}__cellpos_rate__cond_dloop__rate": among_positive(n_extended),
        **_spread(f"{scope}__time__delta_1st_dext-1st_dloop__cell", (first_dext - first_dloop)[extended]),
    }


def _dloop_metrics(scope: str, dloops: pd.DataFrame, n_all: int, n_cells: int, n_with: int,
                   shortest: float, logit: Callable) -> Dict[str, float]:
    """The size and the times of the D-loops of this scope, `n_with` cells having one."""
    size, period, paired, created, extended = (
        _numbers(dloops[c]) for c in ("size", "period", "t_microhomology", "t_creation", "t_dext"))
    share = _ratio(len(dloops), n_all)
    dloop, times = f"{scope}__dloop", f"{scope}__time"
    out = {
        f"{dloop}__event_frac__raw__rate": share,
        f"{dloop}__event_frac__raw__logit": logit(share),
        **_spread(f"{dloop}__size__event", size),
        f"{dloop}__n_bp__per_cell__mean": size.sum() / n_cells,
        f"{dloop}__n_bp__per_pos_cell__mean": _ratio(size.sum(), n_with),
        **_spread(f"{dloop}__period__event", period),
        f"{dloop}__period__per_cell__mean": period.sum() / n_cells,
        **_spread(f"{dloop}__time_microhomology__event", paired),
        **_spread(f"{dloop}__time_creation__event", created),
        **_spread(f"{scope}__dext__time__event", extended),
        **_spread(f"{times}__delta_creation-microhomology__event", created - paired),
        **_spread(f"{times}__delta_dext-creation__event", extended - created),
        **_spread(f"{times}__delta_dext-microhomology__event", extended - paired),
    }
    # not cut at 0, or it would no longer vary for the shortest D-loops
    out[f"{dloop}__size_over_floor__event__median"] = out[f"{dloop}__size__event__median"] - shortest
    return out


# ---------------------------------------------------------------------
# One simulation
# ---------------------------------------------------------------------

def _sanitize_token(x: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_\-]+", "_", str(x))).strip("_")


def _scopes(donors: Sequence[str]) -> Dict[str, tuple]:
    """scope -> (rows of the summary, which values of the column `donor` it holds)."""
    return {
        "global": ({"n_dloops": "n_dloops", "first_dloop": "t_1st_dloop"}, lambda d: d != ""),
        "ontarget": ({"n_dloops": "n_ontarget_dloops", "first_dloop": "t_1st_ontarget_dloop"},
                     lambda d: (d != "H") & (d != "")),
        "offtarget": ({"n_dloops": "n_offtarget_dloops", "first_dloop": "t_1st_offtarget_dloop"},
                      lambda d: d == "H"),
        **{f"donor__{_sanitize_token(name)}":
               ({"n_dloops": f"{name}_n_dloops", "first_dloop": f"{name}_t_1st_dloop"},
                lambda d, name=name: d == name) for name in donors},
    }


def reduce_metrics(sim, param_row: Dict, ctx: Dict) -> Dict[str, float]:
    """Every metric of a loaded simulation, called by the importance stage (io.mapreduce) in its
    workers. ctx = {changing, donors, n_cells}."""
    stats, dloops, donors = sim.stats, sim.dloops, ctx["donors"]
    n_cells = stats.shape[1]
    # A rate of 0 or 1 has no logit. The bound comes from the n_cells of the yaml, the same for every
    # simulation: otherwise a parameter could seem to act through the number of cells.
    eps = 1.0 / (2.0 * ctx["n_cells"])

    def logit(p):
        p = np.clip(p, eps, 1.0 - eps)
        return float(np.log(p / (1.0 - p)))

    # a D-loop is formed from a fragment of l_commit nt at least
    shortest = max(param_row["ksize"] + param_row["mm_gap_rad51"], param_row["l_commit"])
    donor_of_dext = np.where(np.isfinite(_numbers(stats.loc["t_1st_dext"])),
                             stats.loc["donor_1st_dext"].astype(str), "")
    donor_of_dloop = dloops["donor"].astype(str).to_numpy()

    rec = {p: float(param_row[p]) for p in ctx["changing"]} | {"n_cells": n_cells}
    for scope, (rows, holds) in _scopes(donors).items():
        rec |= _cell_metrics(scope, stats, rows, holds(donor_of_dext), logit)
        rec |= _dloop_metrics(scope, dloops[holds(donor_of_dloop)], len(dloops), n_cells,
                              rec[f"{scope}__dloop__n_pos_cells__raw__count"], shortest, logit)

    # The first pairing with a donor. Not off target: there, it tells how many sites there are
    pairing = np.stack([_numbers(stats.loc[f"{d}_t_1st_association"]) for d in donors])
    rec |= _spread("ontarget__dloop__time_association__cell", np.fmin.reduce(pairing))

    # Extensions go on after the first one, until the search stops (k_stop)
    n_dext = _numbers(stats.loc["n_kdext"])
    rec["global__dext__count__per_cell__mean"] = n_dext.mean()
    rec["global__dext__count__per_pos_cell__mean"] = _ratio(n_dext.sum(), np.count_nonzero(n_dext))
    return {name: round(float(value), 6) for name, value in rec.items()}
