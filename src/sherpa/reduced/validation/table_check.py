"""
The computed table against the visits it replaces (classic Filament pinned in a bin, E mode): time
to the first donor D-loop and its chance within the visit, per theta_M and bin.

usage:
    python -m sherpa.reduced.validation.table_check -d DESIGN -r VISITS -I INPUTS -o OUT.tsv
"""

import argparse
import glob
from os.path import basename, join

import numpy as np
import pandas as pd

from sherpa.reduced.model import Model
from sherpa.reduced.molecular.table import TAU
from sherpa.reduced.params.registry import Registry
from sherpa.reduced.validation.check import construct
from sherpa.reduced.validation.visit.store import Design, Visit


def computed(hazard):
    # (T50, chance within the visit) of one bin
    H = np.r_[0.0, np.cumsum(hazard * np.diff(TAU))]
    t = np.interp(np.log(2), H, TAU) if H[-1] >= np.log(2) else np.nan
    return t, -np.expm1(-H[-1])


def main(argv=None):
    a = argparse.ArgumentParser(description="The computed table against the visits.")
    a.add_argument("-d", "--design", required=True)
    a.add_argument("-r", "--root", required=True, help="folder of the visit caches of this design")
    a.add_argument("-I", "--inputs", required=True)
    a.add_argument("-o", "--out", required=True)
    args = a.parse_args(argv)
    d = Design(args.design)
    model = Model(construct("LY", args.inputs))
    ref = Registry().ref
    rows = []
    for path in sorted(glob.glob(join(args.root, "*"))):
        if ".tmp." in path or path.endswith("_twin"):
            continue
        v = Visit(path)
        p = v.params
        if p["rep"] != 0:
            continue
        T = model.table(dict(ref, **dict(zip(d.names, d.x[p["row"]]))))
        first = v.first()
        n = len(v.state_mean)
        t, c = computed(T.hazard[p["bin"]])
        rows.append({"theta_id": p["theta_id"], "label": basename(path).split("__", 1)[1], "q": p["q"], "t50_c": t, "p60_c": c,
                     "t50": np.median(first.astype(float)) * v.dt_minutes if (first < n).mean() > 0.5 else np.nan,
                     "p60": (first < n).mean()})
    res = pd.DataFrame(rows)
    res.to_csv(args.out, sep="\t", index=False)
    e = np.abs(np.log(res.t50_c / res.t50)).dropna()
    print(f"T50: median error {np.expm1(e.median()):.3f}, within 20 % {(e < np.log(1.2)).mean():.3f}, worst x{np.exp(e.max()):.2f}")


if __name__ == "__main__":
    main()
