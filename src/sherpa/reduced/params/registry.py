"""
registry.tsv is the one place that says, for every parameter, which layer of the reduced model
it belongs to (module), its unit, the scale it is sampled on and its prior. The theta split, the
Sobol design of the visit block and the yaml written for SHERPA classic all read it from here.

A free parameter has a prior [lo, hi]; a fixed one only a ref. Adding a parameter = one line.
"""

from copy import deepcopy
from os.path import dirname, join
from typing import NamedTuple

import numpy as np
import pandas as pd
import yaml

TSV = join(dirname(__file__), "registry.tsv")
MODULES = ("visit", "fate", "nucleus", "obs", "walls", "qmap", "run", "classic")

# SHERPA yaml keys that are not parameters: derived by TimeGrid, or a debug override
DERIVED = frozenset({"n_timepoints", "capture_every", "force_seed"})


class Param(NamedTuple):
    name: str
    module: str
    type: str
    unit: str
    scale: str
    ref: float | int | bool
    lo: float
    hi: float
    sherpa: str
    source: str
    doc: str


def typed(kind, v):
    if kind == "bool":
        return v if isinstance(v, bool) else str(v).lower() in ("true", "1")
    return int(round(float(v))) if kind == "int" else float(v)


def load(path=TSV):
    df = pd.read_csv(path, sep="\t", comment="#", dtype=str, keep_default_na=False).set_index("name")
    if not df.index.is_unique:
        raise ValueError(f"{path}: duplicated names {df.index[df.index.duplicated()].tolist()}")
    if not df.module.isin(MODULES).all():
        raise ValueError(f"{path}: unknown module {sorted(set(df.module) - set(MODULES))}")
    for c in ("lo", "hi"):
        df[c] = pd.to_numeric(df[c].replace("-", np.nan))
    return df


class Registry:
    def __init__(self, df=None):
        self.df = load() if df is None else df

    def __len__(self):
        return len(self.df)

    def __contains__(self, name):
        return name in self.df.index

    def __getitem__(self, name):
        row = self.df.loc[name]
        return Param(name=name, **dict(row, ref=typed(row.type, row.ref), lo=float(row.lo), hi=float(row.hi)))

    @property
    def names(self):
        return list(self.df.index)

    def select(self, *modules):
        return Registry(self.df[self.df.module.isin(modules)])

    @property
    def free(self):
        return Registry(self.df[self.df.lo < self.df.hi])

    @property
    def fixed(self):
        return Registry(self.df[~(self.df.lo < self.df.hi)])

    @property
    def ref(self):
        return {n: typed(t, v) for n, t, v in zip(self.df.index, self.df.type, self.df.ref)}

    def outside(self, values):
        # names of `values` out of their prior, with the prior. Fixed parameters have none
        free = self.free.df
        return {k: (float(free.lo[k]), float(free.hi[k])) for k, v in values.items()
                if k in free.index and not free.lo[k] <= float(v) <= free.hi[k]}

    # --- SHERPA classic yaml ----------------------------------------------------------------

    def unknown(self, params):
        # keys of a SHERPA parameters block the registry does not know (typo, new parameter)
        known = set(self.df.sherpa) | DERIVED
        return sorted(k for k in params if k not in known)

    def from_sherpa(self, params):
        # SHERPA parameters -> registry names, in the order of the yaml (it numbers the axes of a
        # Sobol plan); what the classic does not have stays at ref
        names = {key: name for name, key in self.df.sherpa.items()}
        out = {names[k]: v for k, v in params.items() if k in names}
        return out | {k: v for k, v in self.ref.items() if k not in out}

    def to_sherpa(self, values, base):
        # base yaml (path or dict) with values, by registry name, written in its parameters block.
        # Reduced-only parameters are dropped; onset_k must be 1, the classic cut is one exponential.
        if isinstance(base, str):
            with open(base) as fh:
                base = yaml.safe_load(fh)
        conf = deepcopy(base)
        p = conf.setdefault("parameters", {})
        for name, v in values.items():
            row = self.df.loc[name]
            if row.sherpa == "-":
                if name == "onset_k" and typed("int", v) != 1:
                    raise ValueError(f"onset_k = {v}: SHERPA classic draws the cut in one stage")
                continue
            p[row.sherpa] = typed(row.type, v)
        return conf

    def write_sherpa(self, values, base, path):
        with open(path, "w") as fh:
            yaml.safe_dump(self.to_sherpa(values, base), fh, sort_keys=False, width=120)
