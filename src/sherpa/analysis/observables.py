"""The measured quantities a calibration is scored on, always in this order:

    dlc     D-loop capture, a curve in time
    dle     D-loop extension, a curve in time
    4c2h    contacts of the break along the genome (4C) at 2 h
    4c4h    the same at 4 h
"""

from typing import Sequence

import pandas as pd
from scipy.stats import chi2

CURVES = ("dlc", "dle")
HOUR_4C = {"4c2h": 2, "4c4h": 4}
OBSERVABLES = (*CURVES, *HOUR_4C)


def score_file(observable: str, donor: str) -> str:
    """The table of scores in fit/. The 4C does not depend on the donor."""
    return f"{observable}_scores_{donor}.tsv" if observable in CURVES else f"{observable}_scores.tsv"


def combinations(observables: Sequence[str]) -> dict[str, list[str]]:
    """{name: its observables} for those taken together: the curves, the 4C, everything. Everything is
    called `all` unless it is one of the first two."""
    curves = [o for o in observables if o in CURVES]
    profiles = [o for o in observables if o in HOUR_4C]
    if curves and profiles:
        groups = {"+".join(g): g for g in (curves, profiles) if len(g) > 1}
        return groups | {"all": [*curves, *profiles]}
    return {"+".join(observables): list(observables)} if len(observables) > 1 else {}


def accepted_sets(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """{observable or combination: the parameter sets it accepts} of a table of jointfit."""
    names = {c: c.removeprefix("in_").removeprefix("each_") for c in table.columns
             if c.startswith("in_") and not c.startswith("in_joint_")}
    return {name: table[table[c]].reset_index(drop=True) for c, name in names.items()}


def threshold(n_measures: int, quantile: float) -> float:
    """The chi2 under which a correct model falls with a probability `quantile`."""
    return float(chi2.ppf(quantile, n_measures))


def log(level: str, who: str, message: str) -> None:
    print(f"[{level:<5}] [{who}] {message}", flush=True)
