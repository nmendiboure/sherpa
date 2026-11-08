"""Numbers of a run: what the model is compared and calibrated on."""

import numpy as np

from sherpa.reduced.nuclear.cells import CAPTURE


def dle(res, donor=0):
    # fraction of cells extended on a donor at each record, times of the records (min)
    n = res.dlc.shape[2] - 1
    t = np.arange(n) * res.dt * CAPTURE
    return (res.t_ext[donor][:, None] <= t).mean(axis=0), t


def dlc(res, donor=0):
    # bp engaged on a donor, mean over the cells at each record
    return res.dlc[donor][:, :-1].mean(axis=0)


def summary(res, donors):
    out = {"n_ext": float(res.n_ext.mean())}
    for i, d in enumerate(donors):
        out[f"{d}_DLE_end"] = float(np.isfinite(res.t_ext[i]).mean())
        out[f"{d}_DLC_mean"] = float(dlc(res, i).mean())
    return out
