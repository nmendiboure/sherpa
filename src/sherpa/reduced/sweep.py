"""
A plan of parameters on one construction, by the master equation. The plan is the lists of a yaml,
with the modes of `sherpa run`, and what each folder holds is in outputs/sweep.py.

A point solved is kept. The same command again carries on where it stopped and tries the failed
points again; a bigger budget extends the plan. The folder refuses other caches, other code, or a
plan that drops points. Look at one point in cells: `sherpa reduced ... --point OUT/UID`.

usage:
    python -m sherpa.reduced.sweep -y PLAN.yaml -W WALLS -Q QMAP -H HICMAP -o OUT -m factorial
           [-B 4000] [-j 8] [--set r_stop=0.02 --set r_on=0.5,1,2] [--format png] [--no-plots]
"""

import argparse
import fcntl
import glob
import multiprocessing as mp
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from os.path import dirname, exists, join

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from sherpa.reduced import cache
from sherpa.reduced.construct import Construct
from sherpa.reduced.model import Model
from sherpa.reduced.outputs import sweep as store
from sherpa.reduced.params import design
from sherpa.reduced.run import read

CHUNK = 16          # points a worker solves between two saves, about a minute
TELL_EVERY = 60     # s between two progress lines
MODEL = None        # built once in the parent, the forked workers share it


def code_id():
    # the code the curves come from: two versions never mix in a folder
    root = dirname(__file__)
    files = sorted(glob.glob(join(root, "molecular", "*.py")) + glob.glob(join(root, "nuclear", "*.py")))
    chunks = []
    for f in files + [join(root, "construct.py")]:
        with open(f, "rb") as fh:
            chunks.append(fh.read())
    return cache.sha1(*chunks)


def prepare(out, space, sheet):
    # a folder holds one sweep: same caches, same code, the points it has among the new ones
    path = join(out, "sweep.yaml")
    if os.path.isdir(out) and os.listdir(out):
        if not exists(path):
            raise SystemExit(f"{out} is not empty and holds no sweep: another name")
        with open(path) as fh:
            old = yaml.safe_load(fh)
        for k in ("caches", "code"):
            if old[k] != sheet[k]:
                raise SystemExit(f"{out} was solved with other {k}: another name")
        kept = pd.read_csv(join(out, "parameters_space.tsv"), sep="\t", usecols=["uid"], dtype=str).uid
        gone = (~kept.isin(space.uid)).sum()
        if gone:
            raise SystemExit(f"{out}: {gone} of its points are not in this plan: another name")
    os.makedirs(out, exist_ok=True)
    with open(path, "w") as fh:
        yaml.safe_dump(sheet, fh, sort_keys=False)
    space.to_csv(join(out, "parameters_space.tsv"), sep="\t", index=False)


def hold(out):
    # one sweep at a time in a folder. The system frees the file when the process ends, however it ends
    lock = open(join(out, ".lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"{out}: a sweep is running there") from None
    return lock


def preflight(model, space, names, yaml_path):
    # the construction, then the extremes of each list, before hours of solving
    base = space.iloc[0].drop("uid").to_dict()
    try:
        model.C.check(yaml_path)
        for k in names:
            model.check(dict(base, **{k: space[k].min()}))
            model.check(dict(base, **{k: space[k].max()}))
    except ValueError as e:
        raise SystemExit(e) from None


def by_table(todo):
    # points that share a table side by side, in the order of the plan: it is computed once
    same = todo.groupby(MODEL.names, sort=False).ngroup().to_numpy()
    rows = todo.iloc[np.argsort(same, kind="stable")].to_dict("records")
    return [rows[i:i + CHUNK] for i in range(0, len(rows), CHUNK)]


def solve(rows):
    done, failed = [], []
    for p in rows:
        try:
            cur = MODEL.solve(p)
            if not all(np.isfinite(a).all() for a in (cur.dle, cur.dlc, cur.capture, cur.n_ext)):
                raise ArithmeticError("curves not finite")
            done.append((p["uid"], cur))
        except Exception as e:      # one point does not stop thousands: it goes in failed.tsv
            failed.append((p["uid"], repr(e)))
    return done, failed


def one_thread():
    threadpool_limits(1)


def solve_all(todo, out, jobs):
    # the parent alone writes
    failed, n, t0, told = [], 0, time.time(), time.time()
    first = jobs * CHUNK        # before that, most of what ran is still in the workers

    def take(done, bad):
        nonlocal n, told
        if done:
            store.save_part(out, done)
        failed.extend(bad)
        n += len(done) + len(bad)
        if n >= first and time.time() - told > TELL_EVERY:
            told = time.time()
            each = (told - t0) / n
            print(f"[RED] {n}/{len(todo)} points, {each:.1f} s each, {(len(todo) - n) * each / 60:.0f} min left", flush=True)

    ex = ProcessPoolExecutor(jobs, mp_context=mp.get_context("fork"), initializer=one_thread) if jobs > 1 else None
    try:
        if ex:
            for f in as_completed([ex.submit(solve, rows) for rows in by_table(todo)]):
                take(*f.result())
        else:
            for rows in by_table(todo):
                take(*solve(rows))
    except (KeyboardInterrupt, BrokenProcessPool):
        if ex:
            ex.shutdown(wait=False, cancel_futures=True)
        raise SystemExit(f"stopped at {n}/{len(todo)}: what is solved is kept, the same command carries on") from None
    if ex:
        ex.shutdown()
    return failed


def main(argv=None):
    global MODEL
    a = argparse.ArgumentParser(description="Sweep the reduced model on one construction.")
    a.add_argument("-y", "--yaml", required=True, help="SHERPA yaml: parameters, lists on what varies")
    a.add_argument("-W", "--walls", required=True, help="walls cache folder")
    a.add_argument("-Q", "--qmap", required=True, help="qmap cache folder")
    a.add_argument("-H", "--hicmap", required=True, help="hicmap cache folder")
    a.add_argument("-o", "--out", required=True, help="folder of this sweep")
    a.add_argument("-m", "--mode", required=True, choices=design.MODES)
    a.add_argument("-B", "--budget", type=int, default=4000, help="points of a qmc plan, most of a factorial one")
    a.add_argument("-j", "--jobs", type=int, default=1)
    a.add_argument("--set", action="append", default=[], metavar="NAME=VALUE[,VALUE...]",
                   help="registry name, can repeat; several values make it vary")
    a.add_argument("--format", default="png", help="format of the figure")
    a.add_argument("--no-plots", action="store_true")
    args = a.parse_args(argv)

    p, _, name = read(args.yaml, args.set, lists=True)
    space = design.plan(p, args.mode, args.budget)
    names = list(design.varying(p))
    MODEL = Model(Construct(args.walls, args.qmap, args.hicmap))
    C = MODEL.C
    C.contacts                  # loaded here, shared by the workers
    C.background(int(space.koff1_clip_nt.iloc[0]))
    preflight(MODEL, space, names, args.yaml)
    warnings.filterwarnings("ignore", message=".*outside its prior.*")
    sheet = {"model": "reduced, master equation", "yaml": args.yaml, "filament": {"name": name},
             "donors": list(C.donors), "mode": args.mode, "budget": args.budget, "varying": names,
             "caches": {"walls": C.walls.id, "qmap": C.qmap.id, "hicmap": C.hicmap.id}, "code": code_id(), "parameters": p}
    prepare(args.out, space, sheet)
    lock = hold(args.out)

    todo = space[~space.uid.isin(store.finished(args.out))]
    print(f"[RED] {len(space)} points, {len(space) - len(todo)} already solved, {args.jobs} job(s)", flush=True)
    t0 = time.time()
    failed = solve_all(todo, args.out, args.jobs) if len(todo) else []
    if store.sources(args.out):
        res = store.save(args.out, space, names, list(C.donors), failed, args.mode, not args.no_plots, args.format)
        print(f"[RED] {len(res)} points ({(time.time() - t0) / 60:.1f} min) -> {args.out}", flush=True)
    lock.close()
    if failed:
        raise SystemExit(f"{len(failed)} points failed, see failed.tsv: the same command tries them again")


if __name__ == "__main__":
    main()
