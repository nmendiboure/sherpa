"""
Run the reduced model on one construction: parameters from a SHERPA yaml, or overrides, into the
same folder of files and figures as a classic run.

usage:
    python -m sherpa.reduced.run -y CONSTRUCTION.yaml -W WALLS -Q QMAP -H HICMAP -o OUT
           [-n 20000] [--seed 0] [--set r_on=2 --set l_min=14] [--no-plots] [--force]
    python -m sherpa.reduced.run ... --equations        # curves, no cells: no noise, -n and --seed unused
    python -m sherpa.reduced.run ... --point SWEEP/UID  # the parameters of one point of a sweep
"""

import argparse
import json
import os
import time

import yaml

from sherpa.reduced.construct import Construct
from sherpa.reduced.model import Model
from sherpa.reduced.outputs import curves, metrics, records
from sherpa.reduced.params.design import read_point
from sherpa.reduced.params.registry import Registry, typed


def read(path, sets=(), point=None, lists=False):
    # (parameters by registry name, plot block, filament name): yaml, then a point, then --set.
    # lists: several values are a sweep, comma-separated in a --set
    with open(path) as fh:
        conf = yaml.safe_load(fh)
    reg = Registry()
    if reg.unknown(conf["parameters"]):
        raise SystemExit(f"{path}: not in the registry, would be ignored: {reg.unknown(conf['parameters'])}")
    p = reg.from_sherpa(conf["parameters"]) | (point or {})
    for item in sets:
        k, eq, v = item.partition("=")
        if not eq:
            raise SystemExit(f"--set {item}: expected NAME=VALUE")
        if k not in reg:
            raise SystemExit(f"unknown parameter {k}")
        kind = reg[k].type
        try:
            values = v.split(",") if lists else [v]
            if kind == "bool" and any(x.lower() not in ("true", "false", "1", "0") for x in values):
                raise ValueError
            values = [typed(kind, x) for x in values]
            p[k] = values if len(values) > 1 else values[0]
        except ValueError:
            raise SystemExit(f"--set {item}: {k} is of type {kind}") from None
    several = [k for k, v in p.items() if isinstance(v, list)]
    if several and not lists:
        raise SystemExit(f"{path} has lists on {several}: `sherpa sweep`, or fix them with --set or --point")
    return p, conf.get("plots", {}).get("aggr", {}), conf["filament"]["name"]


def main(argv=None):
    a = argparse.ArgumentParser(description="Run the reduced model on one construction.")
    a.add_argument("-y", "--yaml", required=True, help="SHERPA yaml: parameters, plots")
    a.add_argument("-W", "--walls", required=True, help="walls cache folder")
    a.add_argument("-Q", "--qmap", required=True, help="qmap cache folder")
    a.add_argument("-H", "--hicmap", required=True, help="hicmap cache folder")
    a.add_argument("-o", "--out", required=True, help="folder of this run")
    a.add_argument("-n", "--cells", type=int, default=20000)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="registry name, can repeat")
    a.add_argument("--format", default="png", help="format of the figures")
    a.add_argument("--no-plots", action="store_true")
    a.add_argument("--equations", action="store_true", help="curves from the master equation, no cells")
    a.add_argument("--force", action="store_true", help="write over a folder that is not empty")
    a.add_argument("--point", metavar="SWEEP/UID", help="parameters of a point of a sweep, before any --set")
    args = a.parse_args(argv)

    if os.path.isdir(args.out) and os.listdir(args.out) and not args.force:
        raise SystemExit(f"{args.out} is not empty: another name, or --force")
    p, conf, name = read(args.yaml, args.set, read_point(args.point) if args.point else None)
    t0 = time.time()
    model = Model(Construct(args.walls, args.qmap, args.hicmap))
    model.C.check(args.yaml)
    if args.equations:
        cur = model.solve(p)
        print(f"[RED] master equation ({time.time() - t0:.0f} s)", flush=True)
        curves.save(cur, model.C, p, args.out, name, not args.no_plots, args.format)
        print(json.dumps(curves.summary(cur, model.C.donors)), flush=True)
        print(f"[RED] -> {args.out}", flush=True)
        return
    res = model.run(p, args.cells, args.seed, record=True)
    print(f"[RED] {args.cells} cells ({time.time() - t0:.0f} s)", flush=True)
    records.save(res, model.C, model.table(p), p, args.out, name, conf, not args.no_plots, args.format)
    print(json.dumps(metrics.summary(res, model.C.donors)), flush=True)
    print(f"[RED] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
