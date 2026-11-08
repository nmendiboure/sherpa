"""
Fill the visit block of one design: one task per (design row, bin), each its own cache
<out>/visit/<design key>/<row>__<bin label>/, written atomically. A task already built is
skipped, so a crashed or cut job just runs again. Tasks are dealt round robin to the parts
(--part i/n, or the SLURM array index), the visits of a task to the cores of its node.

usage:
    python -m sherpa.reduced.validation.visit.fill -d DESIGN -Q QMAP -y CONSTRUCTION.yaml -f FASTA -z NPZ -o CACHES
           [--part i/n] [--workers N]
"""

import argparse
import json
import os
import time
from os.path import join

import numpy as np
import yaml

from sherpa.reduced import cache
from sherpa.reduced.params.theta import ThetaM
from sherpa.reduced.qmap.store import Qmap
from sherpa.reduced.validation.visit import harness
from sherpa.reduced.validation.visit.store import Design, Visit


def construction_sha1(path):
    # what the visits depend on in the yaml: filament, DSB and donors, not the parameters
    with open(path) as fh:
        conf = yaml.safe_load(fh)
    return cache.sha1(json.dumps({k: conf[k] for k in ("filament", "donors")}, sort_keys=True).encode())


def describe(design, row, j, inputs):
    m = ThetaM()
    return cache.stamp({
        "block": Visit.BLOCK,
        "version": Visit.VERSION,
        "key": f"{row:05d}__{design.bin_label[j]}",
        "inputs": {"design": design.id, **inputs},
        "params": {"row": row, "theta_id": int(design.theta_id[row]), "rep": int(design.rep[row]),
                   "theta": m.full(design.x[row]), "bin": int(design.bin[j]), "q": float(design.bin_q[j]),
                   "n_visits": int(design.params["n_visits"]), "n_minutes": float(design.params["n_minutes"])},
    })


def seeds(design, row, j):
    # independent streams per (theta, replicate, bin)
    ss = np.random.SeedSequence([int(design.params["seed"]), int(design.theta_id[row]), int(design.rep[row]), j])
    return ss.generate_state(int(design.params["n_visits"]))


def part_of(arg):
    if arg:
        i, n = (int(v) for v in arg.split("/"))
    else:
        i, n = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)), int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
        i -= int(os.environ.get("SLURM_ARRAY_TASK_MIN", 0))
    return i, n


def main():
    p = argparse.ArgumentParser(description="Run the visits of a visit design.")
    p.add_argument("-d", "--design", required=True, help="visit_design cache folder")
    p.add_argument("-Q", "--qmap", required=True, help="qmap cache the design was built on")
    p.add_argument("-y", "--construction", required=True, help="SHERPA yaml of the construction (filament, donors)")
    p.add_argument("-f", "--fasta", required=True)
    p.add_argument("-z", "--npz", required=True, help="SHERPA kmerus npz, same Hi-C bins as the qmap")
    p.add_argument("-o", "--out", required=True, help="caches root, writes <out>/visit/<design key>/")
    p.add_argument("--part", default=None, help="i/n: this job runs tasks i, i + n, ... (default SLURM array)")
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", len(os.sched_getaffinity(0)))))
    args = p.parse_args()

    design, qmap = Design(args.design), Qmap(args.qmap)
    if design.meta["inputs"]["qmap"] != qmap.id:
        raise SystemExit("the design was not built on this qmap")
    m = ThetaM()
    if design.names != m.names or design.params["fixed"] != m.fixed:
        raise SystemExit("the registry changed since the design was built: rebuild the design")
    t0 = time.time()
    inputs = {"construction": construction_sha1(args.construction),
              "fasta": cache.sha1_file(args.fasta), "npz": cache.sha1_file(args.npz)}
    root = join(args.out, Visit.BLOCK, design.meta["key"])
    i, n = part_of(args.part)
    mine = design.tasks()[i::n]
    todo = []
    for row, j in mine:
        meta = describe(design, row, j, inputs)
        out_dir = join(root, meta["key"])
        if not cache.is_built(out_dir, meta):
            todo.append((row, j, meta, out_dir))
    print(f"[VFL] part {i}/{n}: {len(mine) - len(todo)} / {len(mine)} tasks done, {args.workers} workers "
          f"({time.time() - t0:.0f} s)", flush=True)
    if not todo:
        return

    harness.setup(args.construction, args.fasta, args.npz, qmap, n_minutes=float(design.params["n_minutes"]),
                  dt=design.params["dt"])
    for k, (row, j, meta, out_dir) in enumerate(todo):
        harness.bind(meta["params"]["theta"])
        cols, stats = harness.run(design.bin[j], seeds(design, row, j), workers=args.workers)
        cache.save(out_dir, cols, dict(meta, stats=stats))
        print(f"[VFL] {k + 1}/{len(todo)} {meta['key']}: {stats['n_dloops_hom']} D-loops on a donor, "
              f"{stats['visits_with_hom']} visits with one ({stats['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
