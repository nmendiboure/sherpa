"""What `sherpa importance` explains: from the records of one simulation to one row of numbers.

The metrics follow the search step by step (METRICS), and each is computed by one of four rules:

    a share      a percentage, of cells, of D-loops or of contacts
    a wait       the mean over every cell; one that never gets there counts for the whole simulation
    a size,      the median
    a duration
    a spread     q90 / q10

The sizes, durations, spreads and DLC vary over decades: the analyses read their log10 (Metric.log),
so that ×2 weighs as much as ÷2. A share or a median over fewer than MIN_EVENTS events is NaN: it
would mostly be chance.
On-target means on a donor, off-target anywhere else.
"""

from __future__ import annotations

from typing import Dict, NamedTuple, Sequence

import numpy as np
import pandas as pd


class Metric(NamedTuple):
    name: str               # its column in metrics_table.tsv
    label: str              # its name on a figure
    unit: str
    log: bool = False       # analysed in log10


METRICS = (
    # the search
    Metric("filament_occupancy", "Filament occupancy", "%"),
    Metric("interchrom_contacts", "Inter-chromosomal contacts", "%"),
    Metric("encounter_time", "Time to donor encounter", "h"),
    # the D-loops that form
    Metric("dloop_formation", "D-loop formation", "%"),
    Metric("ontarget_dloops", "On-target D-loops", "%"),
    Metric("multi_invasion", "Multi-invasion", "%"),
    # the on-target ones
    Metric("dloop_size", "D-loop size", "nt", log=True),
    Metric("dloop_size_spread", "D-loop size spread", "q90/q10", log=True),
    Metric("dloop_lifetime", "D-loop lifetime", "min", log=True),
    # what comes out
    Metric("dloop_extension", "D-loop extension", "%"),
    Metric("dlc_2h", "DLC (2 h)", "%", log=True),
    Metric("dlc_6h", "DLC (6 h)", "%", log=True),
    Metric("dle_8h", "DLE (8 h)", "%"),
)

RECORDS = ("stats", "dloops", "dlc_raw", "mi", "frac_bp")      # what a simulation is read for
HOURS = (2, 4, 6, 8)        # of the DLC and the DLE
MIN_EVENTS = 30
CROSSLINK_BP = 500          # one crosslink per 500 bp: the density of the protocol


def metrics_of(donors: Sequence[str]) -> list[Metric]:
    """The metrics of a batch: with several donors, also how they share the on-target D-loops. The
    last donor has what the others leave."""
    shares = [Metric(f"dloops_on_{d}", f"D-loops on {d}", "% of on-target") for d in donors[:-1]]
    return [*METRICS, *shares]


def on_analysis_scale(df: pd.DataFrame, metrics: Sequence[Metric]) -> pd.DataFrame:
    """The table with the log10 of the metrics analysed in log. A DLC of 0 means less than the cells can
    show: it is read as half a cell, not left out, or the lowest DLC would be missing."""
    half_a_cell = 100 / (2 * df["n_cells"])
    floor = {m.name: half_a_cell if m.unit == "%" else 0 for m in metrics if m.log}
    return df.assign(**{name: np.log10(df[name].clip(lower=low)) for name, low in floor.items()})


# ---------------------------------------------------------------------
# The rules
# ---------------------------------------------------------------------

def _numbers(row) -> np.ndarray:
    """The values of a row or a column; NaN where the event never happened (empty or inf)."""
    values = pd.to_numeric(pd.Series(np.asarray(row)), errors="coerce").to_numpy(dtype=float)
    return np.where(np.isfinite(values), values, np.nan)


def _share(happened: np.ndarray, at_least: int = MIN_EVENTS) -> float:
    """% of True."""
    return 100 * float(np.mean(happened)) if len(happened) >= max(at_least, 1) else np.nan


def _mean_wait(times: np.ndarray, whole: float) -> float:
    return float(np.where(np.isfinite(times), times, whole).mean())


def _median(values: np.ndarray) -> float:
    return float(np.median(values)) if len(values) >= MIN_EVENTS else np.nan


def _spread(values: np.ndarray) -> float:
    if len(values) < MIN_EVENTS:
        return np.nan
    low, high = np.quantile(values, [0.1, 0.9])
    return float(high / low)


# ---------------------------------------------------------------------
# One simulation
# ---------------------------------------------------------------------

def _search(sim, encounter: np.ndarray, n_hours: float) -> Dict[str, float]:
    contacts = _numbers(sim.stats.loc["nt_in_contact"]).sum()
    inter = _numbers(sim.stats.loc["nt_in_contact_inter"]).sum()
    return {
        "filament_occupancy": float(sim.frac_bp["frac_bp_associated"].mean()),
        "interchrom_contacts": 100 * inter / contacts if contacts > 0 else np.nan,
        "encounter_time": _mean_wait(encounter / 3600, n_hours),
    }


def _dloops(sim, met_donor: np.ndarray, donors: Sequence[str]) -> Dict[str, float]:
    dloops, on_cell = sim.dloops, _numbers(sim.stats.loc["n_ontarget_dloops"]) > 0
    ontarget = (dloops["donor"] != "H").to_numpy()
    extended = np.isfinite(_numbers(dloops["t_dext"]))
    size, period = _numbers(dloops["size"])[ontarget], _numbers(dloops["period"])[ontarget]
    out = {
        "dloop_formation": _share(on_cell[met_donor]),
        "ontarget_dloops": _share(ontarget),
        "multi_invasion": 100 * float(sim.mi["cells_ever_mi"]) / len(on_cell),
        "dloop_size": _median(size),
        "dloop_size_spread": _spread(size),
        "dloop_lifetime": _median(period) / 60,
        "dloop_extension": _share(extended[ontarget]),
        "offtarget_extension": _share(extended[~ontarget]),
        "n_dloops": len(dloops),
        "n_ontarget_dloops": int(ontarget.sum()),
    }
    if len(donors) > 1:
        where = dloops["donor"].to_numpy()[ontarget]
        out |= {f"dloops_on_{d}": _share(where == d) for d in donors}
    return out


def _dlc_dle(sim, extension: np.ndarray, n_hours: float, dump_every: float) -> Dict[str, float]:
    """The two quantities measured in vivo, at each of HOURS that the simulation reaches."""
    paired = np.sum([sim.dlc_raw[d] for d in sorted(sim.dlc_raw)], axis=0, dtype=float)
    detected = 1 - np.exp(-paired / CROSSLINK_BP)                      # [cells, dumps]
    out = {}
    for h in HOURS:
        reached = h <= n_hours
        dump = round(h * 3600 / dump_every)
        out[f"dlc_{h}h"] = 100 * float(detected[:, dump].mean()) if reached else np.nan
        out[f"dle_{h}h"] = _share(extension <= h * 3600, 1) if reached else np.nan
    return out


def reduce_metrics(sim, param_row: Dict, ctx: Dict) -> Dict[str, float]:
    """The row of a loaded simulation, called by the importance stage (io.mapreduce) in its
    workers. ctx = {changing, donors}."""
    n_hours, donors = float(param_row["n_hours"]), ctx["donors"]

    def first(event: str) -> np.ndarray:           # of each cell on any donor, in s; NaN if never
        return np.fmin.reduce([_numbers(sim.stats.loc[f"{d}_{event}"]) for d in donors])

    encounter = first("t_1st_association")
    row = {
        "n_cells": sim.stats.shape[1],
        **_search(sim, encounter, n_hours),
        **_dloops(sim, np.isfinite(encounter), donors),
        **_dlc_dle(sim, first("t_1st_dext"), n_hours, float(param_row["dump_every"])),
    }
    order = [m.name for m in metrics_of(donors)]
    row = {name: row[name] for name in [*order, *(k for k in row if k not in order)]}
    parameters = {p: float(param_row[p]) for p in ctx["changing"]}
    return parameters | {name: round(float(value), 6) for name, value in row.items()}
