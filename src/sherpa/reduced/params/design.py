"""
A plan of parameters from the lists of a yaml, with the modes of `sherpa run`:

    sequential  one point per position of the lists
    factorial   every combination
    qmc         Sobol points snapped on the lists: the stream of the classic for the same yaml,
                a bigger budget keeps the first points and adds to them

One row per point: a uid, then every parameter by registry name.
"""

import hashlib

import numpy as np
import pandas as pd
from scipy.stats import qmc

from sherpa.reduced.params.registry import Registry, typed

MODES = ("sequential", "factorial", "qmc")
SCANNED = ("visit", "fate", "nucleus")      # modules with a prior that change the curves of a run
NOT_IN_UID = ("n_cells", "seed_zero", "capture_every_min")


def varying(p):
    return {k: v for k, v in p.items() if isinstance(v, list)}


def check_varying(names, reg):
    # a list on anything else would run, and say nothing or something false
    for k in names:
        row = reg[k]
        if row.module in ("walls", "qmap"):
            raise SystemExit(f"{k} is set when the {row.module} cache is built: one sweep per cache")
        if k not in reg.select(*SCANNED).free.names:
            raise SystemExit(f"{k} cannot vary, only parameters with a prior do")


def indices(sizes, mode, budget, seed):
    # points x parameters, position of each point in each list
    if mode == "sequential":
        if len(set(sizes)) > 1:
            raise SystemExit(f"sequential: lists of different lengths {sizes}")
        return np.repeat(np.arange(sizes[0])[:, None], len(sizes), axis=1)
    if mode == "factorial":
        if np.prod(sizes, dtype=float) > budget:
            raise SystemExit(f"factorial: {'x'.join(map(str, sizes))} points, over the budget of {budget}")
        return np.indices(sizes).reshape(len(sizes), -1).T
    n = 1 << int(np.ceil(np.log2(3 * budget)))
    idx = (qmc.Sobol(d=len(sizes), scramble=True, seed=seed).random(n) * sizes).astype(np.int64)
    first = np.sort(np.unique(idx, axis=0, return_index=True)[1])       # snapping makes doubles
    if len(first) < budget:
        raise SystemExit(f"qmc: {len(first)} distinct points in these lists, under the budget of {budget}")
    return idx[first[:budget]]


def uid(point):
    text = "".join(sorted(f"{k}:{v}" for k, v in point.items() if k not in NOT_IN_UID))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def plan(p, mode, budget):
    reg = Registry()
    lists = {k: np.array([typed(reg[k].type, x) for x in v]) for k, v in varying(p).items()}
    if not lists:
        raise SystemExit("no list in this yaml: nothing to sweep, see `sherpa reduced`")
    check_varying(lists, reg)
    idx = indices([len(v) for v in lists.values()], mode, budget, int(p["seed_zero"]))
    points = pd.DataFrame({k: v[idx[:, j]] for j, (k, v) in enumerate(lists.items())}).drop_duplicates()
    points = points.assign(**{k: v for k, v in p.items() if k not in lists})[list(p)]
    points.insert(0, "uid", [uid(x) for x in points.to_dict("records")])
    return points.reset_index(drop=True)


def read_point(path):
    # SWEEP/UID -> the parameters of that point
    sweep, name = path.rstrip("/").rsplit("/", 1)
    space = pd.read_csv(f"{sweep}/parameters_space.tsv", sep="\t", dtype={"uid": str}, float_precision="round_trip")
    row = space[space.uid == name]
    if row.empty:
        raise SystemExit(f"no point {name} in {sweep}")
    reg = Registry()
    return {k: typed(reg[k].type, v) for k, v in row.iloc[0].drop("uid").items()}
