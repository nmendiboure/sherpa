"""Compare parameters that have nothing in common: each one is brought to [0, 1] over its tested range."""

from typing import Sequence

import numpy as np
import pandas as pd

from sherpa.parameters import LOG_PARAMS


class UnitScale:
    """0 = the lowest value of the parameter in the designs, 1 = the highest; in log10 for those drawn
    in log."""

    def __init__(self, params: Sequence[str], *designs: pd.DataFrame):
        self.lo = {p: min(float(d[p].min()) for d in designs if p in d) for p in params}
        self.hi = {p: max(float(d[p].max()) for d in designs if p in d) for p in params}

    def log(self, param: str) -> bool:
        return param in LOG_PARAMS and self.lo[param] > 0

    def varies(self, param: str) -> bool:
        return self.hi[param] > self.lo[param]

    def __call__(self, param: str, values):
        v, lo, hi = np.asarray(values, dtype=float), self.lo[param], self.hi[param]
        if self.log(param):
            v, lo, hi = np.log10(v), np.log10(lo), np.log10(hi)
        return np.clip((v - lo) / (hi - lo), 0.0, 1.0)

    def matrix(self, table: pd.DataFrame, params: Sequence[str]) -> np.ndarray:
        """[row of the table, parameter]"""
        return np.column_stack([self(p, table[p]) for p in params])
