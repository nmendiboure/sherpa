"""
What a sweep leaves in its folder:

    sweep.yaml              what was asked: plan, caches, code
    parameters_space.tsv    every point, every parameter
    results.tsv             one row per point solved: what varies, then the numbers of the curves
    curves.npz              the curves, points in the order of results.tsv:
                            dle, dlc (points x donors x records), capture (points x donors x xc x records),
                            n_ext (points x records), occupancy (points x groups x records)
    failed.tsv              points that did not solve, if any
    sweep_<a>__<b>.<fmt>    the plan drawn, for one or two factorial parameters

While it runs the curves sit in parts/, one file every few points: nothing solved is lost.
"""

import glob
import os
from os.path import exists, join

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sherpa.common.style import MPL_CARLITO_FONT
from sherpa.reduced.nuclear.master import XC
from sherpa.reduced.params.registry import Registry

FIELDS = ("dle", "dlc", "capture", "n_ext", "occupancy")


def write_npz(path, **arrays):
    # never half a file: a sweep can be stopped at any moment
    with open(path + ".tmp", "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(path + ".tmp", path)


def save_part(out, done):
    # done: (uid, Curves) of a few points
    os.makedirs(join(out, "parts"), exist_ok=True)
    cur = done[0][1]
    write_npz(join(out, "parts", f"{done[0][0]}.npz"), uid=np.array([u for u, _ in done]), group=cur.group, dt=cur.dt,
              **{f: np.stack([getattr(c, f) for _, c in done]).astype(np.float32) for f in FIELDS})


def sources(out):
    return [f for f in [join(out, "curves.npz")] if exists(f)] + sorted(glob.glob(join(out, "parts", "*.npz")))


def finished(out):
    # uids already solved
    solved = set()
    for f in sources(out):
        with np.load(f) as z:
            solved.update(z["uid"].tolist())
    return solved


def merge(out, uids, donors):
    # every part into curves.npz, in the order of the plan
    files = sources(out)
    parts = [np.load(f) for f in files]
    where = {u: i for i, u in enumerate(np.concatenate([z["uid"] for z in parts]).tolist())}
    order = np.array([where[u] for u in uids if u in where])
    arrays = {f: np.concatenate([z[f] for z in parts])[order] for f in FIELDS}
    meta = {"uid": np.concatenate([z["uid"] for z in parts])[order], "group": parts[0]["group"],
            "dt": parts[0]["dt"], "xc": np.array(XC), "donors": np.array(donors)}
    for z in parts:
        z.close()
    write_npz(join(out, "curves.npz"), **meta, **arrays)
    for f in files:
        if "parts" in f:
            os.remove(f)
    if exists(join(out, "parts")):
        os.rmdir(join(out, "parts"))
    return dict(meta, **arrays)


def results(space, curves, names):
    # one row per point solved. DLE_t50_h: half of the final DLE, among the cells that extended
    df = space.set_index("uid").loc[curves["uid"], names].reset_index()
    df["n_ext"] = curves["n_ext"][:, -1]
    hours = float(curves["dt"]) / 60
    for i, d in enumerate(curves["donors"].tolist()):
        dle, dlc = curves["dle"][:, i], curves["dlc"][:, i]
        df[f"{d}_DLE_end"] = dle[:, -1]
        df[f"{d}_DLC_mean"] = dlc[:, :-1].mean(axis=1)
        df[f"{d}_DLC_max"] = dlc.max(axis=1)
        t50 = (dle >= dle[:, -1:] / 2).argmax(axis=1) * hours
        df[f"{d}_DLE_t50_h"] = np.where(dle[:, -1] > 0, t50, np.nan)
    return df


def axis(name, reg):
    u = reg[name].unit
    return name if u == "-" else f"{name} ({u})"


def plot(res, names, donors, n_hours, path):
    # lines for one parameter, maps for two. One row per donor
    reg = Registry()
    what = (("DLE_end", f"D-loop extension at {n_hours:g} h", "cells extended", (0, 1)),
            ("DLC_mean", "Engaged heteroduplex", "bp per cell", (None, None)))
    with plt.rc_context(MPL_CARLITO_FONT):
        fig, ax = plt.subplots(len(donors), 2, figsize=(8, 3.2 * len(donors)), squeeze=False)
        for row, d in enumerate(donors):
            for col, (key, title, unit, (lo, hi)) in enumerate(what):
                a = ax[row, col]
                a.set_title(f"{title}, {d}" if len(donors) > 1 else title)
                if len(names) == 1:
                    s = res.sort_values(names[0])
                    a.plot(s[names[0]], s[f"{d}_{key}"], marker="o", ms=3)
                    a.set(xlabel=axis(names[0], reg), ylabel=unit, ylim=(lo, hi))
                    if reg[names[0]].scale == "log":
                        a.set_xscale("log")
                    continue
                m = res.pivot(index=names[1], columns=names[0], values=f"{d}_{key}")
                im = a.imshow(m.to_numpy(), origin="lower", aspect="auto", vmin=lo, vmax=hi)
                for ticks, labels, set_ticks in ((m.columns, m.columns, a.set_xticks), (m.index, m.index, a.set_yticks)):
                    pos = np.linspace(0, len(ticks) - 1, min(6, len(ticks))).round().astype(int)
                    set_ticks(pos, [f"{labels[i]:g}" for i in pos])
                a.set(xlabel=axis(names[0], reg), ylabel=axis(names[1], reg))
                fig.colorbar(im, ax=a, label=unit)
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)


def save(out, space, names, donors, failed, mode, plots=True, plot_format="png"):
    # every part merged, the tables and the figure
    curves = merge(out, space.uid.tolist(), donors)
    res = results(space, curves, names)
    res.to_csv(join(out, "results.tsv"), sep="\t", index=False)
    path = join(out, "failed.tsv")
    if failed:
        pd.DataFrame(failed, columns=["uid", "error"]).to_csv(path, sep="\t", index=False)
    elif exists(path):
        os.remove(path)
    if plots and mode == "factorial" and len(names) <= 2:
        plot(res, names, donors, float(space.n_hours.iloc[0]), join(out, f"sweep_{'__'.join(names)}.{plot_format}"))
    return res
