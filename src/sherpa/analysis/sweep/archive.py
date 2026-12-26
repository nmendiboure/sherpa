"""What the sweeps read in a grid, archived or extracted: one table, one row per simulation.

A sweep gives its own `reduce`, from a Simulation to a row of numbers, and calls build_table.
"""

import io
import tarfile
from functools import partial
from os.path import basename, isdir, join
from typing import Callable, NamedTuple

import numpy as np
import pandas as pd

from sherpa.analysis.io.batch import read_params
from sherpa.analysis.io.mapreduce import imap
from sherpa.parameters import changing_params
from sherpa.records.config import check_mergeable
from sherpa.records.layout import find_batches, list_simulations

EVENTS = ("t_1st_association", "t_1st_dloop", "t_1st_dext")


class Grid(NamedTuple):
    """The simulations of a grid. Unlike io/batch.py, they may still be archived."""
    params: pd.DataFrame       # one row per parameter set
    sims: dict[str, str]       # uid -> its folder, or its .tar
    filament: str
    donor: str
    n_cells: int
    n_hours: float
    dump_every: float          # s between two points of a curve
    changing: list[str]        # the parameters that vary

    def sim_at(self, values: dict[str, float]) -> str | None:
        """The simulation with these values of the parameters, None if there is none."""
        rows = self.params
        for name, value in values.items():
            rows = rows[np.isclose(rows[name].astype(float), float(value))]
        return self.sims.get(rows["uid"].iloc[0]) if len(rows) else None


class Simulation(NamedTuple):
    stats: pd.DataFrame            # the summary of the cells: [statistic, cell], times in s

    def stat(self, name: str) -> np.ndarray:
        """One statistic, one value per cell. nan if it is missing."""
        if name not in self.stats.index:
            return np.full(self.stats.shape[1], np.nan)
        return pd.to_numeric(self.stats.loc[name], errors="coerce").to_numpy(float)

    def total(self, name: str) -> float:
        return float(np.nansum(self.stat(name)))


# ---------------------------------------------------------------------
# One simulation
# ---------------------------------------------------------------------
def read_files(sim: str, *names: str) -> list[io.BytesIO]:
    """The content of these files, named from the folder of the simulation."""
    if isdir(sim):
        return [io.BytesIO(open(join(sim, name), "rb").read()) for name in names]
    with tarfile.open(sim) as tar:
        return [io.BytesIO(tar.extractfile(name).read()) for name in names]


def read_npz(sim: str, name: str) -> dict[str, np.ndarray]:
    """One table of records/aggregated/."""
    with np.load(*read_files(sim, f"records/aggregated/{name}")) as arrays:
        return {key: np.asarray(arrays[key], float) for key in arrays.files}


def read_simulation(sim: str, filament: str) -> Simulation:
    stats, = read_files(sim, f"records/aggregated/{filament}_summary_stats.tsv.gz")
    return Simulation(pd.read_csv(stats, sep="\t", index_col=0, compression="gzip"))


def first_passages(sim: Simulation, donor: str) -> dict[str, float]:
    """For each event, P__ the fraction of cells that get there and th__ the time (h) at which
    half of those are there: a speed, whatever their number. On the donor and, with the prefix
    any_, anywhere."""
    out = {}
    for event in EVENTS:
        for prefix, name in (("", f"{donor}_{event}"), ("any_", event)):
            times = sim.stat(name)
            reached = times[np.isfinite(times)]
            out[f"{prefix}P__{event}"] = len(reached) / len(times)
            out[f"{prefix}th__{event}"] = np.median(reached) / 3600 if len(reached) else np.nan
    return out


def ratio(a: float, b: float) -> float:
    return a / b if b > 0 else np.nan


# ---------------------------------------------------------------------
# A grid
# ---------------------------------------------------------------------
def open_grid(folder) -> Grid:
    """A grid, whole or cut in shards."""
    batches = find_batches(str(folder))
    params = pd.concat([read_params(join(b, "parameters_space.tsv")) for b in batches],
                       ignore_index=True).drop_duplicates(subset="uid")
    config = check_mergeable(batches)
    return Grid(params=params,
                sims={uid: join(b, uid if extracted else uid + ".tar") for b in batches
                      for uid, extracted in list_simulations(b).items()},
                filament=config["filament"]["name"], donor=config["donors"][0]["name"],
                n_cells=int(params["n_cells"].iloc[0]), n_hours=float(params["n_hours"].iloc[0]),
                dump_every=float(params["dump_every"].iloc[0]), changing=changing_params(params))


def _reduce_one(reduce: Callable, filament: str, donor: str, sim: str) -> dict:
    uid = basename(sim).removesuffix(".tar")
    try:
        return {"uid": uid, "error": "", **reduce(read_simulation(sim, filament), donor)}
    except Exception as e:
        return {"uid": uid, "error": f"{type(e).__name__}: {e}"}


def build_table(grid: Grid, reduce: Callable, n_workers: int) -> pd.DataFrame:
    """One row per simulation: what `reduce(simulation, donor)` returns, and the parameters that vary."""
    sims = [grid.sims[uid] for uid in grid.params["uid"] if uid in grid.sims]
    if not sims:
        raise FileNotFoundError("no simulation on disk for this grid, neither <uid>/ nor <uid>.tar")
    work = partial(_reduce_one, reduce, grid.filament, grid.donor)
    table = pd.DataFrame(list(imap(work, sims, n_workers=n_workers, step="reading")))
    failed = table["error"] != ""
    if failed.any():
        print(f"{failed.sum()} simulation(s) could not be read, e.g. {table['error'][failed].iloc[0]}")
    return table[~failed].drop(columns="error").merge(grid.params[["uid", *grid.changing]], on="uid", how="left")
