"""The parameters of the yaml: the type and the limits of each one, all in one table.

PARAMETERS has one line per key of `parameters:`. Every value of a yaml goes through it before the
first cell. A wrong value is refused: nothing is rounded, cut or guessed.

docs/parameters.md gives their units and what they do.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


@dataclass(frozen=True, kw_only=True)
class Parameter:
    type: type                      # float, int (a whole number), bool, or str (one of `choices`)
    min: float = -math.inf
    above: float = -math.inf        # as min, but this value itself is refused
    max: float = math.inf
    choices: tuple = ()
    log: bool = False               # the analyses read it in log10: PCA, entropies, axes
    shared: bool = False            # one value for the whole batch, never a list
    in_uid: bool = True             # False: it does not change the model

    def read(self, name: str, value):
        """The value in its type. Refuse what is not exactly one."""
        if self.type is bool:
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be true or false (got {value!r})")
            return value
        if self.type is str:
            if value not in self.choices:
                raise ValueError(f"{name} must be one of {', '.join(self.choices)} (got {value!r})")
            return value
        number = self._number(name, value)
        if not (self.min <= number <= self.max and number > self.above):
            raise ValueError(f"{name} must be {self._limits()} (got {value})")
        return number

    def _number(self, name: str, value) -> int | float:
        try:
            number = float(value)               # yaml reads 1e-3 as a text
        except (TypeError, ValueError):
            number = math.nan
        if isinstance(value, bool) or not math.isfinite(number):
            raise ValueError(f"{name} must be a number (got {value!r})")
        if self.type is float:
            return number
        if not number.is_integer():
            raise ValueError(f"{name} must be a whole number (got {value})")
        return value if isinstance(value, int) else int(number)

    def _limits(self) -> str:
        limits = ((">=", self.min), (">", self.above), ("<=", self.max))
        return " and ".join(f"{sign} {limit:g}" for sign, limit in limits if math.isfinite(limit))


# Every key of `parameters:`, all required.
PARAMETERS: Dict[str, Parameter] = {
    # time
    "n_hours": Parameter(type=float, above=0, shared=True),
    "dt": Parameter(type=float, above=0, shared=True),
    "dump_every": Parameter(type=float, above=0, shared=True, in_uid=False),
    # onset
    "tau_cut": Parameter(type=float, above=0),
    "v_resec": Parameter(type=float, above=0),
    # mobility
    "k_jump1_max": Parameter(type=float, min=0, log=True),
    "tau_open": Parameter(type=float, above=0),
    "k_jump2": Parameter(type=float, min=0, log=True),
    # The order of the choices is that of their numeric code in the analyses (code_categories): how
    # much of the search survives a jump.
    "frags_on_move": Parameter(type=str, choices=("drop", "keep")),
    "dloops_on_move": Parameter(type=str, choices=("drop", "keep", "anchor")),
    # pairing
    "k_on": Parameter(type=float, min=0, log=True),
    "hic_epsilon": Parameter(type=float, min=0, shared=True),
    "kmer_spacing": Parameter(type=int, min=0, shared=True),
    "mm_gap_rad51": Parameter(type=int, min=0),
    "k_off1": Parameter(type=float, min=0, log=True),
    "koff1_adj": Parameter(type=float, above=0, max=1),     # above 1, a longer fragment would be less stable
    "l_commit": Parameter(type=int, min=1),                 # and at least a k-mer (run/prepare.py)
    # D-loop formation
    "k_dloop": Parameter(type=float, min=0, log=True),
    "rdh54_per_kb": Parameter(type=float, min=0, log=True),
    "rdh54_blocks_elongation": Parameter(type=bool),
    # D-loop reversal
    "k_off2": Parameter(type=float, min=0, log=True),
    "l_ref": Parameter(type=float, above=0),
    "l_half": Parameter(type=float, above=0, log=True),
    "s_mm": Parameter(type=float, min=1),                   # below 1, a mismatch would stabilize the D-loop
    # D-loop extension
    "k_dext": Parameter(type=float, min=0, log=True),
    "k_clip": Parameter(type=float, min=0, log=True),
    "l_flap": Parameter(type=int, min=1),                   # at 0, a D-loop without flap would need a clip
    "k_stop": Parameter(type=float, min=0, log=True),
    # run
    "n_cells": Parameter(type=int, min=1, shared=True, in_uid=False),
    "seed_zero": Parameter(type=int, min=0, shared=True, in_uid=False),
}

SHARED = tuple(k for k, p in PARAMETERS.items() if p.shared)
NOT_IN_UID = tuple(k for k, p in PARAMETERS.items() if not p.in_uid)
LOG_PARAMS = frozenset(k for k, p in PARAMETERS.items() if p.log)
CATEGORICAL_LEVELS = {k: p.choices for k, p in PARAMETERS.items() if p.choices}


# ----------------------------------------------------------------------------
# The values of a yaml
# ----------------------------------------------------------------------------
def read_value(name: str, value):
    """One value of a parameter, in its type."""
    return PARAMETERS[name].read(name, value)


def read_values(params: dict) -> dict:
    """All the parameters of a yaml, one value or a list each."""
    return {k: [read_value(k, one) for one in v] if isinstance(v, list) else read_value(k, v)
            for k, v in params.items()}


def refuse_repeats(lists: dict) -> None:
    """A value written twice in a list would be simulated once, or get twice the sets of the others."""
    for name, values in lists.items():
        repeated = sorted({v for v in values if values.count(v) > 1})
        if repeated:
            raise ValueError(f"{name}: {', '.join(map(str, repeated))} is several times in its list")


# ----------------------------------------------------------------------------
# In the tables of the analyses
# ----------------------------------------------------------------------------
def category_name(param: str, code: float) -> str:
    """The value of a categorical parameter from its numeric code (tick labels)."""
    return CATEGORICAL_LEVELS[param][int(round(float(code)))]


def code_categories(df: pd.DataFrame) -> pd.DataFrame:
    """A parameter table with each categorical value replaced by its rank among the choices: the
    analyses work on numbers (forest, posterior, PCA)."""
    cols = [c for c in CATEGORICAL_LEVELS if c in df.columns
            and not pd.api.types.is_numeric_dtype(df[c])]
    if not cols:
        return df
    df = df.copy()
    for col in cols:
        codes = {name: float(i) for i, name in enumerate(CATEGORICAL_LEVELS[col])}
        bad = sorted({str(v) for v in df[col].dropna() if v not in codes})
        if bad:
            raise ValueError(f"{col}: unknown value(s) {bad}, expected one of {list(codes)}")
        df[col] = [codes[v] if pd.notna(v) else np.nan for v in df[col]]
    return df


def detect_changing_params(df_params: pd.DataFrame) -> Dict[str, List[float]]:
    """{parameter: its values} for those that vary in the design."""
    return {
        col: sorted(df_params[col].dropna().unique().tolist())
        for col in df_params.columns
        if df_params[col].nunique(dropna=True) > 1 and col not in ("uid", *NOT_IN_UID)
    }
