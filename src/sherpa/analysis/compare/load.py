"""Read the calibrations to compare, and refuse those that were not scored in the same way."""

from dataclasses import dataclass

import pandas as pd

from sherpa.analysis.io.calibration import Calibration, read_calibration, with_labels
from sherpa.analysis.observables import combinations, log, threshold
from sherpa.records.config import FREE, differences

ALL = "all"             # every experiment that the calibrations share


@dataclass(frozen=True)
class Scan:
    """One batch and what its calibration says of it."""
    label: str
    calibration: Calibration
    scores: pd.DataFrame                # uid, d_<observable>, d_all (their sum)
    thresholds: dict[str, float]        # per observable, and for d_all
    accepted: dict[str, pd.DataFrame]   # observable or combination -> the parameter sets it accepts

    @property
    def design(self) -> pd.DataFrame:
        return self.calibration.design

    @property
    def changing(self) -> list[str]:
        return self.calibration.changing


def load_scans(cfg) -> list[Scan]:
    """In the order given: each scan is drawn from what the former ones accepted."""
    calibrations = [read_calibration(folder, cfg.donor) for folder in cfg.calib_dirs]
    calibrations = with_labels(calibrations, cfg.labels or [f"B{i + 1}" for i in range(len(calibrations))])
    _check_same_scoring(calibrations)
    observables = shared_observables(calibrations)
    if not observables:
        raise ValueError("these calibrations have no experiment in common")
    return [_scan(c, observables) for c in calibrations]


def shared_observables(calibrations: list[Calibration]) -> list[str]:
    return [o for o in calibrations[0].observables if all(o in c.observables for c in calibrations)]


def groups_of(observables: list[str]) -> dict[str, list[str]]:
    """{name: its observables}, each alone then together."""
    return {o: [o] for o in observables} | combinations(observables)


def _scan(c: Calibration, observables: list[str]) -> Scan:
    scores = c.scores[["uid", *(f"d_{o}" for o in observables)]].copy()
    fits = {o: scores[f"d_{o}"] <= c.thresholds[o] for o in observables}
    scores[f"d_{ALL}"] = scores[[f"d_{o}" for o in observables]].sum(axis=1)
    n_measures = sum(c.n_measures[o] for o in observables)
    design = scores[["uid"]].merge(c.design, on="uid")
    return Scan(label=c.label, calibration=c, scores=scores,
                thresholds={o: c.thresholds[o] for o in observables}
                           | {ALL: threshold(n_measures, c.settings["accept_quantile"])},
                accepted={name: design[pd.concat([fits[o] for o in group], axis=1).all(axis=1)]
                          for name, group in groups_of(observables).items()})


def _check_same_scoring(calibrations: list[Calibration]) -> None:
    """Refuse other experiments, settings or donors; warn when the simulations differ."""
    first = calibrations[0]
    for c in calibrations[1:]:
        both = f"{first.label} ({first.folder.name}) and {c.label} ({c.folder.name})"
        ours, theirs = first.record["experiments"], c.record["experiments"]
        other = [o for o in ours if o in theirs and ours[o]["sha256"] != theirs[o]["sha256"]]
        if other:
            raise ValueError(f"{both} were calibrated on different {', '.join(other)} files")
        changed = {k: (v, c.settings.get(k)) for k, v in first.settings.items() if v != c.settings.get(k)}
        if changed:
            raise ValueError(f"{both} were not scored in the same way: {changed}")
        if c.donor != first.donor:
            raise ValueError(f"{both} do not have the same donor: {first.donor}, {c.donor}")
        if c.observables != first.observables:
            log("WARN", "compare", f"{both} were not scored on the same experiments: only the common ones are used")
        simulated = differences(first.config, c.config, (*FREE, "parameters"))
        if simulated:
            log("WARN", "compare", f"{both} were not simulated in the same way: "
                + "; ".join(f"{key}: {change}" for key, change in simulated.items()))
        n_cells = [int(x.design["n_cells"].iloc[0]) for x in (first, c)]
        if n_cells[0] != n_cells[1]:
            log("WARN", "compare", f"{both} have {n_cells[0]} and {n_cells[1]} cells: the noise in their chi2 "
                                   f"is not quite the same")
