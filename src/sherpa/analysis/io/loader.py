"""Read what the analyses need of one simulation, from its records/aggregated/."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass
class SimulationData:
    """One simulation. Only what was asked for is filled."""
    uid: str
    stats: pd.DataFrame | None = None                        # [statistic, cell]
    dloops: pd.DataFrame | None = None                       # one row per D-loop
    ecdf: dict[str, np.ndarray] | None = None                # event -> share of the cells that had it
    mi: dict[str, np.ndarray] | None = None                  # multi-invasions
    frac_bp: dict[str, np.ndarray] | None = None             # % of the filament that is paired
    fourc: np.ndarray | None = None                          # [hour, bin] contacts of the break
    dlc: dict[str, dict[int, np.ndarray]] | None = None      # donor -> crosslinker -> curve
    dlc_raw: dict[str, np.ndarray] | None = None             # donor -> [cell, dump] bp


def load_simulation(folder, filament: str, donors: Sequence[str], what: Sequence[str]) -> SimulationData:
    """`what`: the fields of SimulationData to read."""
    folder = Path(folder)
    prefix = folder / "records" / "aggregated" / filament
    data = SimulationData(uid=folder.name)
    for field in what:
        if field in _PER_DONOR:
            name, read = _PER_DONOR[field]
            setattr(data, field, {d: read(f"{prefix}_{d}_{name}") for d in donors})
        else:
            name, read = _FILES[field]
            setattr(data, field, read(f"{prefix}_{name}"))
    return data


def _arrays(path: str) -> dict[str, np.ndarray]:
    with np.load(path) as npz:
        return {k: npz[k] for k in npz.files}


def _array(name: str, path: str) -> np.ndarray:
    with np.load(path) as npz:
        return npz[name]


def _by_crosslinker(path: str) -> dict[int, np.ndarray]:
    """Its arrays are named arr500, arr1000..."""
    return {int(name.removeprefix("arr")): curve for name, curve in _arrays(path).items()}


_FILES = {
    "stats": ("summary_stats.tsv.gz", partial(pd.read_csv, sep="\t", index_col=0)),
    "dloops": ("dloops.tsv.gz", partial(pd.read_csv, sep="\t")),
    "ecdf": ("ecdf_aggr.npz", _arrays),
    "mi": ("mi_aggr.npz", _arrays),
    "frac_bp": ("frac_bp_aggr.npz", _arrays),
    "fourc": ("4c_profiles_aggr.npz", partial(_array, "profiles_4c")),
}
_PER_DONOR = {
    "dlc": ("dlc_crosslinked_aggr.npz", _by_crosslinker),
    "dlc_raw": ("dlc_raw.npz", partial(_array, "arr")),
}
