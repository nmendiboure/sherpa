"""
The reduced model against whole classic cells. Nothing here is fitted and nothing feeds back into
the model: a classic reference missing from <out> is computed, the rest only reads it.

usage:
    python -m sherpa.reduced.validation.check -I INPUTS -C CACHES -o OUT -y YAMLS [--sets lys2_ly new seen]
                                              [-n 20000] [--classic 6000]

INPUTS holds walls/, qmap/, hicmap/, genomes/, kmerus/. YAMLS holds <stem>.yaml of each construction.
"""

import argparse
import json
from os.path import exists, join

import numpy as np
import yaml

from sherpa.reduced.construct import Construct
from sherpa.reduced.model import Model
from sherpa.reduced.params.registry import Registry
from sherpa.reduced.validation import points as pt
from sherpa.reduced.validation import reference as ref


def construct(name, inputs):
    genome = pt.GENOMES.get(name, "S288c-Lys2")
    filament = name.split("_")[-1] if name in pt.GENOMES else name
    return Construct(f"{inputs}/walls/{filament}__{genome}_k8__mm4", f"{inputs}/qmap/{pt.STEMS[name]}__{pt.HIC}__eps0.01",
                     f"{inputs}/hicmap/{pt.HIC}")


def score(res, path, donors):
    # DLE and DLC, per donor, against cells.npz. dt of the records: 2 min
    cl = np.load(path)
    D, E = cl["dlc"], cl["t_ext"]
    if D.ndim == 2:
        D, E = D[None], E[None]
    t = np.arange(D.shape[2]) * 2.0
    n = min(len(t), res.dlc.shape[2])
    out = {"next_c": float(cl["n_any"].mean()), "next_r": float(res.n_ext.mean())}
    for i, d in enumerate(donors):
        t_c = np.where(E[i] >= 0, E[i] / 30.0, np.inf)
        d_c, d_r = (t_c[:, None] <= t[:n]).mean(0), (res.t_ext[i][:, None] <= t[:n]).mean(0)
        out[d] = {"dle8_c": float(d_c[-1]), "dle8_r": float(d_r[-1]), "dle_gap": float(np.abs(d_c - d_r).max()),
                  "dlc_c": float(D[i][:, :n].mean()), "dlc_r": float(res.dlc[i][:, :n].mean())}
    return out


def line(label, l_min, s, donors, T):
    for d in donors:
        r = s[d]
        print(f"{label:>24} {d:>5} l{l_min:>2} DLE c {r['dle8_c']:.3f} r {r['dle8_r']:.3f} gap {r['dle_gap']:.3f} | "
              f"DLC c {r['dlc_c']:.2f} r {r['dlc_r']:.2f} | ext c {s['next_c']:.2f} r {s['next_r']:.2f} | "
              f"L_d {T.span_donor:.0f} L_off {T.span_off:.0f}", flush=True)


def main(argv=None):
    a = argparse.ArgumentParser(description="The reduced model against classic cells.")
    a.add_argument("-I", "--inputs", required=True)
    a.add_argument("-C", "--caches", required=True, help="caches root, with the visit designs")
    a.add_argument("-o", "--out", required=True, help="folder of the classic references and of check.json")
    a.add_argument("-y", "--yamls", required=True, help="folder of the construction yamls")
    a.add_argument("--sets", nargs="+", default=("lys2_ly", "new", "seen"))
    a.add_argument("-n", "--cells", type=int, default=20000)
    a.add_argument("--classic", type=int, default=6000, help="cells of a missing classic reference")
    args = a.parse_args(argv)

    reg = Registry()
    with open(join(args.yamls, "Lys2_LY.yaml")) as fh:
        base = yaml.safe_load(fh)["parameters"]
    todo = []
    if "lys2_ly" in args.sets:
        todo += [("LY", k, ov, path) for k, (ov, path) in pt.lys2_ly(args.out, args.caches).items()]
    if "new" in args.sets:
        todo += pt.others(args.out, pt.NEW)
    if "seen" in args.sets:
        todo += pt.others(args.out, pt.SEEN)
    if "multi" in args.sets:
        todo += pt.others(args.out, {"Lys2-Can1_LY": ("ref", "point4", "point7")})

    if "fresh" in args.sets:
        todo += [(name, label, over, join(args.out, "fresh", name, label)) for name, label, over in pt.fresh_points(args.out)]

    models, rows = {}, {}
    for name, label, over, folder in todo:
        path = join(folder, "cells.npz")
        stem = pt.STEMS[name]
        if not exists(path):
            genome = pt.GENOMES.get(name, "S288c-Lys2")
            ref.main(folder, dict(over, r_resec=1e7), args.classic, join(args.yamls, f"{stem}.yaml"),
                     f"{args.inputs}/genomes/{genome}.fa", f"{args.inputs}/kmerus/{genome}_kmerus_k8_5000bp_raw.npz")
        if name not in models:
            models[name] = Model(construct(name, args.inputs))
        m = models[name]
        p = reg.from_sherpa(dict(base, **over))
        s = score(m.run(p, args.cells), path, m.C.donors)
        s["l_min"] = int(p["l_min"])
        rows[f"{name}/{label}"] = s
        line(f"{name} {label}", s["l_min"], s, m.C.donors, m.table(p))
        with open(join(args.out, f"check_{"_".join(args.sets)}.json"), "w") as fh:
            json.dump(rows, fh, indent=2)


if __name__ == "__main__":
    main()
