"""The measured data of a calibration, and how a simulation is compared to them."""

from dataclasses import dataclass, field
from os.path import join
from typing import Sequence

import numpy as np
import pandas as pd
import yaml

from sherpa.analysis.io.batch import Batch
from sherpa.analysis.io.experiment import check_duration, read_4c, read_curve
from sherpa.analysis.io.loader import SimulationData
from sherpa.analysis.observables import CURVES, HOUR_4C, OBSERVABLES
from sherpa.analysis.pipeline.config import AnalysisConfig
from sherpa.analysis.pipeline.fourc import Grid4C, Measured4C, chi2_shares, chromosome_shares, make_grid, measured_4c
from sherpa.analysis.pipeline.score import chi2_curve, curve_sigma
from sherpa.smoothing import points_each_side, smooth

FIELDS = {"dlc": "dlc", "dle": "ecdf", "4c2h": "fourc", "4c4h": "fourc"}    # observable -> SimulationData


@dataclass(frozen=True)
class Scorer:
    """scorer.score(observable, scorer.simulated(simulation, observable, donor)) is the chi2 of a
    simulation."""
    cfg: AnalysisConfig
    n_cells: int
    dlc_each_side: int                                                  # cfg.smoothing_dlc, in points
    curves: dict[str, pd.DataFrame] = field(default_factory=dict)       # dlc, dle: those given
    sigma: dict[str, np.ndarray] = field(default_factory=dict)          # the errors of their points
    profiles: dict[str, Measured4C] = field(default_factory=dict)       # 4c2h, 4c4h: those given
    grid: Grid4C | None = None

    @property
    def observables(self) -> list[str]:
        return [*self.curves, *self.profiles]

    @property
    def fields(self) -> list[str]:
        """What to read of a simulation."""
        return list(dict.fromkeys(FIELDS[o] for o in self.observables))

    @property
    def n_measures(self) -> dict[str, int]:
        """The points of a curve, the chromosomes of a 4C profile."""
        return {**{o: len(exp) for o, exp in self.curves.items()},
                **{o: len(p.shares) for o, p in self.profiles.items()}}

    def raw(self, sim: SimulationData, curve: str, donor: str) -> np.ndarray:
        if curve == "dle":
            return sim.ecdf[f"{donor}_t_1st_dext"]
        stored, crosslinker = sim.dlc[donor], self.cfg.crosslinker
        if crosslinker not in stored:
            raise ValueError(f"no DLC at 1 crosslink per {crosslinker} bp in this batch, only at "
                             f"{sorted(stored)} (`crosslinkers` of the yaml)")
        return stored[crosslinker]

    def smoothed(self, curve: str, values: np.ndarray) -> np.ndarray:
        """Only the DLC is."""
        return smooth(values, self.dlc_each_side) if curve == "dlc" else values

    def shares(self, sim: SimulationData, profile: str):
        """(share of each chromosome, share of that of the break), None without any contact."""
        return chromosome_shares(sim.fourc[self.profiles[profile].row], self.grid,
                                 self.cfg.fourc_donor_neighbours)

    def score(self, observable: str, simulated: np.ndarray) -> float:
        """The chi2 of a smoothed curve, or of the shares of the chromosomes."""
        if observable in self.curves:
            return chi2_curve(simulated, self.curves[observable], self.sigma[observable])
        return chi2_shares(simulated, self.profiles[observable].shares, n_cells=self.n_cells,
                           cv=self.cfg.fourc_cv, floor_frac=self.cfg.fourc_floor_frac)


def make_scorer(cfg: AnalysisConfig, batch: Batch, donors: Sequence[str]) -> Scorer:
    """Read the experiments of cfg and check that they can be compared to the batch."""
    n_hours, dump_every = float(batch.params["n_hours"].iloc[0]), batch.params["dump_every"].iloc[0]
    given = {o: cfg.experiments[o] for o in OBSERVABLES if o in cfg.experiments}
    curves = {o: read_curve(path, sem=cfg.use_sem) for o, path in given.items() if o in CURVES}
    for o, curve in curves.items():
        check_duration(curve, given[o], n_hours)
    grid, profiles = None, {}
    if any(o in HOUR_4C for o in given):
        grid, stored_hours = _read_grid(batch, donors)
        for o, path in given.items():
            if o in HOUR_4C:
                profiles[o] = _read_profile(path, HOUR_4C[o], grid, stored_hours, cfg.fourc_donor_neighbours)
    return Scorer(cfg=cfg, n_cells=batch.n_cells, grid=grid, curves=curves, profiles=profiles,
                  sigma={o: curve_sigma(c, n_cells=batch.n_cells, max_weight_ratio=cfg.max_weight_ratio)
                         for o, c in curves.items()},
                  dlc_each_side=points_each_side(cfg.smoothing_dlc, dump_every, "--smoothing-dlc (s), in dumps"))


def _read_grid(batch: Batch, donors: Sequence[str]) -> tuple[Grid4C, list]:
    """(the bins of the genome, the hours of the 4C profiles stored). The same for every simulation."""
    uid, folder = min(batch.folders.items())
    with open(join(folder, "bins_meta.yaml"), encoding="utf-8") as f:
        bins = yaml.safe_load(f)
    with open(join(folder, f"{uid}.yaml"), encoding="utf-8") as f:
        hours = yaml.safe_load(f)["plots"]["aggr"]["hours_4c"]
    return make_grid(bins["bins_names"], bins["bin_size"], bins["dsb_bin_id"],
                     [b for d in donors for b in bins[f"donor_{d}_bins"]]), hours


def _read_profile(path, hour: int, grid: Grid4C, stored_hours: list, neighbours: int) -> Measured4C:
    if hour not in stored_hours:
        raise ValueError(f"{path}: no 4C profile at {hour} h in this batch, only at {stored_hours} h "
                         f"(`hours_4c` of the yaml)")
    return measured_4c(read_4c(path), grid, hour=hour, row=stored_hours.index(hour), neighbours=neighbours)
