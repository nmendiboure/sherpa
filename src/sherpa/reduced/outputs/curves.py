"""
What the master equation gives, into a folder: curves.tsv, occupancy.npz, the parameters with the
caches they ran on, and one figure. No cells, so no D-loop tables: for those, run the cells.
"""

import os
from os.path import basename, join, normpath

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from sherpa.common.style import MPL_CARLITO_FONT
from sherpa.reduced.nuclear.master import XC


def table(cur, donors):
    # one row per record
    df = pd.DataFrame({"hour": np.arange(cur.dle.shape[1]) * cur.dt / 60.0})
    for i, d in enumerate(donors):
        df[f"{d}_DLE"] = cur.dle[i]
        df[f"{d}_DLC"] = cur.dlc[i]
        for j, x in enumerate(XC):
            df[f"{d}_capture_x{x}"] = cur.capture[i, j]
    df["n_ext"] = cur.n_ext
    return df


def summary(cur, donors):
    # same keys as metrics.summary
    out = {"n_ext": float(cur.n_ext[-1])}
    for i, d in enumerate(donors):
        out[f"{d}_DLE_end"] = float(cur.dle[i, -1])
        out[f"{d}_DLC_mean"] = float(cur.dlc[i, :-1].mean())
    return out


def plot(cur, donors, path):
    h = np.arange(cur.dle.shape[1]) * cur.dt / 60.0
    with plt.rc_context(MPL_CARLITO_FONT):
        fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
        for i, d in enumerate(donors):
            ax[0].plot(h, cur.dle[i], label=d)
            ax[1].plot(h, cur.dlc[i], label=d)
        ax[0].set(title="D-loop extension", xlabel="time (h)", ylabel="cells extended", ylim=(0, 1.02))
        ax[1].set(title="Engaged heteroduplex", xlabel="time (h)", ylabel="bp per cell")
        ax[0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)


def save(cur, C, params, out, name, plots=True, plot_format="png"):
    os.makedirs(out, exist_ok=True)
    table(cur, C.donors).to_csv(join(out, "curves.tsv"), sep="\t", index=False)
    np.savez_compressed(join(out, "occupancy.npz"), occupancy=cur.occupancy, group=cur.group, dt=cur.dt)
    with open(join(out, f"{basename(normpath(out))}.yaml"), "w") as fh:
        yaml.safe_dump({"model": "reduced, master equation", "filament": {"name": name}, "donors": list(C.donors),
                        "caches": {"walls": C.walls.id, "qmap": C.qmap.id, "hicmap": C.hicmap.id},
                        "parameters": dict(params), "summary": summary(cur, C.donors)}, fh, sort_keys=False)
    if plots:
        plot(cur, C.donors, join(out, f"{name}_curves.{plot_format}"))
