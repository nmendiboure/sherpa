"""
The master equation against the cells it stands for, on points drawn before anything is run. Nothing
here is fitted. One process per construction.

usage:
    python -m sherpa.reduced.validation.master_check -I INPUTS -y YAMLS -o OUT.json [--seed 20261108] [-n 40000]
"""

import argparse
import json
import time
from multiprocessing import get_context
from os.path import join

import numpy as np
import yaml

from sherpa.reduced.model import Model
from sherpa.reduced.params.registry import Registry
from sherpa.reduced.validation import points as pt
from sherpa.reduced.validation.check import construct

CONSTRUCTS = ("LY", "L", "L500", "LY65x32", "LY130x16", "LY260x8", "LY520x4", "LY1040x2", "Ty1LTR-LY", "Lys2-Can1_LY")


def compare(args):
    name, todo, inputs, base, n = args
    m = Model(construct(name, inputs))
    reg = Registry()
    rows = {}
    for label, over in todo:
        p = reg.from_sherpa(dict(base, **over))
        m.table(p)
        t0 = time.time()
        c = m.solve(p)
        t1 = time.time()
        s = m.run(p, n, seed=11)
        t2 = time.time()
        k = min(c.dle.shape[1], s.dlc.shape[2]) - 1
        t = np.arange(k) * c.dt
        row = {"l_min": int(p["l_min"]), "solve_s": t1 - t0, "cells_s": t2 - t1, "next_c": float(s.n_ext.mean()), "next_e": float(c.n_ext[-1])}
        for i, d in enumerate(m.C.donors):
            d_s = (s.t_ext[i][:, None] <= t).mean(0)
            row[d] = {"dle_s": float(d_s[-1]), "dle_e": float(c.dle[i, k - 1]), "gap": float(np.abs(d_s - c.dle[i, :k]).max()),
                      "dlc_s": float(s.dlc[i][:, :k].mean()), "dlc_e": float(c.dlc[i, :k].mean())}
        rows[f"{name}/{label}"] = row
        r = row[m.C.donors[0]]
        print(f"{name:>14} {label:>5} l{row['l_min']:>2} DLE {r['dle_s']:.3f} {r['dle_e']:.3f} gap {r['gap']:.3f} | DLC {r['dlc_s']:.3f} {r['dlc_e']:.3f} | "
              f"ext {row['next_c']:.3f} {row['next_e']:.3f} | {row['solve_s']:.1f} s, cells {row['cells_s']:.0f} s", flush=True)
    return rows


def main(argv=None):
    a = argparse.ArgumentParser(description="The master equation against the cells.")
    a.add_argument("-I", "--inputs", required=True)
    a.add_argument("-y", "--yamls", required=True, help="folder of the construction yamls")
    a.add_argument("-o", "--out", required=True)
    a.add_argument("--seed", type=int, default=20261108)
    a.add_argument("-n", "--cells", type=int, default=40000)
    args = a.parse_args(argv)
    with open(join(args.yamls, "Lys2_LY.yaml")) as fh:
        base = yaml.safe_load(fh)["parameters"]
    todo = {}
    for name, label, over in pt.draw_fresh(CONSTRUCTS, seed=args.seed):
        todo.setdefault(name, []).append((label, over))
    res = {}
    with get_context("spawn").Pool(len(todo)) as pool:
        for rows in pool.imap_unordered(compare, [(n, t, args.inputs, base, args.cells) for n, t in todo.items()]):
            res.update(rows)
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
