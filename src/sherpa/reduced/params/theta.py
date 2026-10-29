"""
theta split by layer of the reduced model, free parameters only:

    ThetaM      visit block, what a filament does inside one bin: kernel inputs, Sobol design
    ThetaN      fate + nucleus: D-loop fate, onset delay, jumps, stop
    ThetaObs    observation model: crosslink spacing of the DLC

Three coordinates for the same point, rows of shape (..., d), columns in `names` order:
    x   natural values, as in the yaml
    w   work scale: log10 for the log parameters (rates, densities), x otherwise
    u   unit cube, w rescaled on the prior: what Sobol draws and the emulator reads

Integer parameters get half a step on each side of their prior, so that every integer has the
same share of the cube, and are rounded on the way back.
"""

import numpy as np
import pandas as pd

from sherpa.reduced.params.registry import Registry, typed


class Theta:
    MODULES = ()

    def __init__(self, registry=None):
        reg = (registry or Registry()).select(*self.MODULES)
        free = reg.free.df
        self.fixed = reg.fixed.ref      # every fixed parameter of these modules, by name
        self.names = list(free.index)
        self.log = (free.scale == "log").to_numpy()
        self.int = (free.type == "int").to_numpy()
        self.ref = np.array([typed(t, v) for t, v in zip(free.type, free.ref)], dtype=np.float64)
        lo, hi = free.lo.to_numpy(np.float64), free.hi.to_numpy(np.float64)
        self.lo, self.hi = lo, hi
        self._wlo, self._whi = self.work(np.where(self.int, lo - 0.5, lo)), self.work(np.where(self.int, hi + 0.5, hi))

    def __len__(self):
        return len(self.names)

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(self.names)})"

    def work(self, x):
        x = np.asarray(x, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.log, np.log10(x), x)

    def natural(self, w):
        w = np.asarray(w, dtype=np.float64)
        return np.where(self.log, 10.0 ** w, w)

    def to_unit(self, x):
        return (self.work(x) - self._wlo) / (self._whi - self._wlo)

    def from_unit(self, u):
        x = self.natural(self._wlo + np.asarray(u, dtype=np.float64) * (self._whi - self._wlo))
        return np.where(self.int, np.clip(np.rint(x), self.lo, self.hi), x)

    def inside(self, x):
        # True where every parameter of the row sits in its prior
        x = np.asarray(x, dtype=np.float64)
        return np.all((x >= self.lo) & (x <= self.hi), axis=-1)

    def pick(self, values):
        # dict by registry name (Registry.ref, Registry.from_sherpa ...) -> vector
        return np.array([values[n] for n in self.names], dtype=np.float64)

    def full(self, x):
        # one point -> every parameter of these modules by name, fixed ones included, typed
        types = dict(zip(self.names, np.where(self.int, "int", "float")))
        return dict(self.fixed, **{n: typed(types[n], v) for n, v in zip(self.names, np.asarray(x))})

    def frame(self, x):
        return pd.DataFrame(np.atleast_2d(x), columns=self.names)


class ThetaM(Theta):
    MODULES = ("visit",)


class ThetaN(Theta):
    MODULES = ("fate", "nucleus")


class ThetaObs(Theta):
    MODULES = ("obs",)


def split(values, registry=None):
    # dict by registry name -> (theta_M, theta_N, theta_Obs) vectors
    return tuple(cls(registry).pick(values) for cls in (ThetaM, ThetaN, ThetaObs))
