"""What the sweeps read in a batch, archived or extracted: one table, one row per simulation.

A sweep gives its own `reduce`, from a Simulation to a row of numbers, and calls build_table.
"""

import io
import tarfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from os.path import basename, isdir, join
from typing import Callable, NamedTuple

import numpy as np
import pandas as pd

from sherpa.analysis.io.batch import changing_params
from sherpa.design import code_categories
from sherpa.records.layout import find_batches, list_simulations
from sherpa.records.merge import read_yaml

EVENTS = ("t_1st_association", "t_1st_dloop", "t_1st_dext")


class Batch(NamedTuple):
    params: pd.DataFrame       # one row per parameter set
    sims: dict[str, str]       # uid -> its folder, or its .tar
    filament: str
    donor: str
    n_cells: int
    dt_seconds: float
    changing: list[str]        # the parameters that vary

    def sim_at(self, values: dict[str, float]) -> str | None:
        """The simulation with these values of the parameters, None if there is none."""
        rows = self.params
        for name, value in values.items():
            rows = rows[np.isclose(rows[name].astype(float), float(value))]
        return self.sims.get(rows["uid"].iloc[0]) if len(rows) else None


class Simulation(NamedTuple):
    stats: pd.DataFrame            # the summary of the cells: [statistic, cell]
    ecdf: dict[str, np.ndarray]    # event -> fraction of cells that reached it [step]

    def stat(self, name: str) -> np.ndarray:
        """One statistic, one value per cell. nan if it is missing."""
        if name not in self.stats.index:
            return np.full(self.stats.shape[1], np.nan)
        return pd.to_numeric(self.stats.loc[name], errors="coerce").to_numpy(float)


# ----------------------------------------------------------------------
# One simulation
# ----------------------------------------------------------------------
def read_files(sim: str, *names: str) -> list[io.BytesIO]:
    """The content of these files, named from the folder of the simulation."""
    if isdir(sim):
        return [io.BytesIO(open(join(sim, name), "rb").read()) for name in names]
    with tarfile.open(sim) as tar:
        return [io.BytesIO(tar.extractfile(name).read()) for name in names]


def read_npz(sim: str, name: str) -> dict[str, np.ndarray]:
    """One table of records/aggregated/."""
    return _arrays(*read_files(sim, f"records/aggregated/{name}"))


def _arrays(npz: io.BytesIO) -> dict[str, np.ndarray]:
    with np.load(npz) as arrays:
        return {key: np.asarray(arrays[key], float) for key in arrays.files}


def read_simulation(sim: str, filament: str) -> Simulation:
    stats, ecdf = read_files(sim, f"records/aggregated/{filament}_summary_stats.tsv.gz",
                             f"records/aggregated/{filament}_ecdf_aggr.npz")
    return Simulation(pd.read_csv(stats, sep="\t", index_col=0, compression="gzip"), _arrays(ecdf))


def half_time(curve: np.ndarray) -> float:
    """The step at which half of the cells that ever get there are there: a speed, whatever
    their number. nan if none does."""
    return float(np.argmax(curve >= 0.5 * curve[-1])) if curve[-1] > 0 else np.nan


def first_passages(ecdf: dict[str, np.ndarray], donor: str, step_min: float) -> dict[str, float]:
    """For each event, P__ the fraction of cells that get there and th__ the half time (min), on
    the donor and, with the prefix any_, anywhere."""
    out = {}
    for event in EVENTS:
        for prefix, key in (("", f"{donor}_{event}"), ("any_", event)):
            if key in ecdf:
                out[f"{prefix}P__{event}"] = float(ecdf[key][-1])
                out[f"{prefix}th__{event}"] = half_time(ecdf[key]) * step_min
    return out


# ----------------------------------------------------------------------
# A batch
# ----------------------------------------------------------------------
def open_batch(folder) -> Batch:
    """A batch, or a study cut in jobs."""
    batches = find_batches(str(folder))
    params = pd.concat([code_categories(pd.read_csv(join(b, "parameters_space.tsv"), sep="\t",
                                                    dtype={"uid": str})) for b in batches],
                       ignore_index=True).drop_duplicates(subset="uid")
    config = read_yaml(batches[0])
    return Batch(params=params,
                 sims={uid: join(b, uid if extracted else uid + ".tar") for b in batches
                       for uid, extracted in list_simulations(b).items()},
                 filament=config["filament"]["name"], donor=config["donors"][0]["name"],
                 n_cells=int(params["n_cells"].iloc[0]), dt_seconds=float(params["dt"].iloc[0]),
                 changing=changing_params(params))


def _reduce_one(reduce: Callable, filament: str, donor: str, step_min: float, sim: str) -> dict:
    uid = basename(sim).removesuffix(".tar")
    try:
        return {"uid": uid, "error": "",
                **reduce(read_simulation(sim, filament), donor, step_min)}
    except Exception as e:
        return {"uid": uid, "error": f"{type(e).__name__}: {e}"}


def build_table(batch: Batch, reduce: Callable, n_workers: int) -> pd.DataFrame:
    """One row per simulation: what `reduce(simulation, donor, minutes per step)` returns, and
    the parameters that vary. `reduce` is a function of a module: the workers import it."""
    sims = [batch.sims[uid] for uid in batch.params["uid"] if uid in batch.sims]
    if not sims:
        raise FileNotFoundError("no simulation on disk for this batch, neither <uid>/ nor <uid>.tar")
    work = partial(_reduce_one, reduce, batch.filament, batch.donor, batch.dt_seconds / 60.0)
    if n_workers <= 1:
        rows = list(map(work, sims))
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            rows = list(pool.map(work, sims, chunksize=4))
    table = pd.DataFrame(rows)
    failed = table["error"] != ""
    if failed.any():
        print(f"{failed.sum()} simulation(s) could not be read, e.g. {table['error'][failed].iloc[0]}")
    return table[~failed].drop(columns="error").merge(batch.params[["uid", *batch.changing]],
                                                      on="uid", how="left")
