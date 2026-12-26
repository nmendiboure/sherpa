"""Read the calibrations to combine, and keep the parameter sets that all of them simulated.

A uid is made from the parameters alone, not from the filament: batches run from the same `parameters`
block simulate the same sets under the same uids."""

from typing import Sequence

import pandas as pd

from sherpa.analysis.io.calibration import Calibration, read_calibration, with_labels
from sherpa.analysis.observables import log
from sherpa.parameters import NOT_IN_UID, PARAMETERS
from sherpa.records.config import check_combinable


def tags(c: Calibration) -> list[str]:
    """Its observables, with the name of the construct: L.dlc, L.dle"""
    return [f"{c.label}.{o}" for o in c.observables]


def load_constructs(cfg) -> list[Calibration]:
    constructs = [read_calibration(folder) for folder in cfg.calib_dirs]
    constructs = with_labels(constructs, cfg.labels or _default_labels(constructs))
    first = constructs[0]
    for c in constructs:
        if any(ch in c.label for ch in "+./ ") or c.label.startswith("all"):
            raise ValueError(f"--labels {c.label}: without + . / or space, and not starting with 'all'")
        if c.settings["accept_quantile"] != first.settings["accept_quantile"]:
            raise ValueError(f"{first.folder} and {c.folder} do not accept with the same quantile")
        check_combinable(first.config, c.config, f"{first.label} and {c.label}")
        log("INFO", c.label, f"{c.folder} · {len(c.scores)} sets · {', '.join(c.observables)} · donor {c.donor}")
    return constructs


def _default_labels(constructs: Sequence[Calibration]) -> list[str]:
    """The filaments; with the name of the calibration if a filament is there twice."""
    filaments = [c.config["filament"]["name"] for c in constructs]
    if len(set(filaments)) == len(filaments):
        return filaments
    return [f"{name}_{c.record['name']}" for name, c in zip(filaments, constructs)]


def common_scores(constructs: Sequence[Calibration], min_common: int) -> pd.DataFrame:
    """uid, then d_<construct>.<observable>: one row per parameter set simulated in every batch."""
    common = set.intersection(*(set(c.scores["uid"]) for c in constructs))
    sizes = ", ".join(f"{c.label} {len(c.scores)}" for c in constructs)
    if len(common) < min_common:
        raise ValueError(f"only {len(common)} parameter sets in common, {min_common} needed ({sizes}). Fixed "
                         f"parameters that differ: {_fixed_values_that_differ(constructs) or 'none'}. The yamls "
                         f"must have the same `parameters` and `scan` blocks")
    few = len(common) < 0.5 * min(len(c.scores) for c in constructs)
    log("WARN" if few else "INFO", "combine", f"{len(common)} parameter sets in common ({sizes})")
    first, *others = [c.scores.set_axis(["uid", *(f"d_{t}" for t in tags(c))], axis=1) for c in constructs]
    for scores in others:
        first = first.merge(scores, on="uid")
    return first


def _fixed_values_that_differ(constructs: Sequence[Calibration]) -> str:
    found = []
    for p in PARAMETERS:
        if p in NOT_IN_UID or not all(p in c.design for c in constructs):
            continue
        values = [sorted(c.design[p].unique()) for c in constructs]
        if any(len(v) == 1 for v in values) and any(v != values[0] for v in values):
            found.append(f"{p} ({' / '.join(', '.join(map(str, v)) for v in values)})")
    return ", ".join(found)
