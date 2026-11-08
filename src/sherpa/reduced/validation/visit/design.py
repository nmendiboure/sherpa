"""
Sobol plan over theta_M for the visit block of one construction, and the bins its visits run in.

theta 0 is the reference (registry ref), then n scrambled Sobol points on the prior cube.
The first n_check thetas (reference included) get n_seeds seeds and twin bins, same q on another
chromosome: they measure the Monte-Carlo noise and check that a bin acts through q only.
Bins: the closest in log to each target q on the qmap, plus the bin of largest q of each donor.

usage:
    python -m sherpa.reduced.validation.visit.design -Q QMAP -H HICMAP -o CACHES [-n 1024] [--check 32] [--seeds 4]
"""

import argparse
from os.path import join

import numpy as np
from scipy.stats import qmc

from sherpa.reduced import cache
from sherpa.reduced.hicmap.store import HicMap
from sherpa.reduced.params.registry import Registry
from sherpa.reduced.params.theta import ThetaM
from sherpa.reduced.qmap.store import Qmap
from sherpa.reduced.validation.visit.store import Design

TARGETS = (1e-3, 3e-3, 1e-2, 3e-2, 0.1)


def closest(q, candidates, target):
    # candidate bin whose q is the closest to target, in log
    return int(candidates[np.argmin(np.abs(np.log(q[candidates]) - np.log(target)))])


def pick_bins(qmap, chrom, targets):
    q = qmap.homologous()
    ok = np.flatnonzero(q > 0)
    labels, bins, twins = [], [], []
    for t in targets:
        labels.append(f"q{t:g}")
        bins.append(closest(q, ok, t))
    for d, name in enumerate(qmap.donors):
        labels.append(f"donor_{name}")
        bins.append(int(np.argmax(qmap.q[:, d])))
    # Twin: same q on another chromosome, else on the same one but not next door (high q is only
    # found around the donor). Dropped if no bin is within 20 % of q.
    free = ok[~np.isin(ok, bins)]
    for label, b in zip(labels[:len(targets)], bins[:len(targets)]):
        for cand in (free[chrom[free] != chrom[b]], free[np.abs(free - b) > 2]):
            t = closest(q, cand, q[b])
            if abs(np.log(q[t] / q[b])) < np.log(1.2) and t not in twins:
                labels.append(f"{label}_twin")
                twins.append(t)
                break
    bins += twins
    return np.array(labels), np.array(bins, dtype=np.int32), q[bins], np.r_[np.zeros(len(bins) - len(twins), bool),
                                                                           np.ones(len(twins), bool)]


def describe(qmap, n, n_check, n_seeds, seed, targets, n_visits, n_minutes):
    m = ThetaM()
    return cache.stamp({
        "block": Design.BLOCK,
        "version": Design.VERSION,
        "key": f"{qmap.meta['key']}__n{n}_c{n_check}x{n_seeds}_s{seed}",
        "inputs": {"qmap": qmap.id},
        "params": {"theta_m": m.names, "lo": m.lo.tolist(), "hi": m.hi.tolist(), "log": m.log.tolist(),
                   "fixed": m.fixed, "n": n, "n_check": n_check, "n_seeds": n_seeds, "seed": seed,
                   "targets": list(targets), "n_visits": n_visits, "n_minutes": n_minutes,
                   "dt": float(Registry().ref["dt"])},
    })


def build(qmap, chrom, n, n_check, n_seeds, seed, targets):
    m = ThetaM()
    sobol = qmc.Sobol(len(m), scramble=True, rng=np.random.default_rng(seed)).random(n)
    x = np.vstack([m.ref, m.from_unit(sobol)])
    theta_id = np.r_[np.arange(n + 1), np.repeat(np.arange(n_check), n_seeds - 1)]
    rep = np.r_[np.zeros(n + 1, int), np.tile(np.arange(1, n_seeds), n_check)]
    labels, bins, bin_q, twin = pick_bins(qmap, chrom, targets)
    cols = {
        "theta_id": theta_id.astype(np.int32),
        "rep": rep.astype(np.int16),
        "x": x[theta_id],
        "u": m.to_unit(x[theta_id]),      # of x, integers rounded
        "bin_label": labels, "bin": bins, "bin_q": bin_q, "bin_twin": twin,
    }
    stats = {"n_rows": int(len(theta_id)), "bins": {str(l): [int(b), float(v)] for l, b, v in zip(labels, bins, bin_q)}}
    return cols, stats


def main():
    p = argparse.ArgumentParser(description="Sobol plan over theta_M for the visit block.")
    p.add_argument("-Q", "--qmap", required=True, help="qmap cache folder of the construction")
    p.add_argument("-H", "--hicmap", required=True, help="hicmap cache the qmap was built on (chromosome of each bin)")
    p.add_argument("-o", "--out", required=True, help="caches root, writes <out>/visit_design/<key>/")
    p.add_argument("-n", type=int, default=1024, help="Sobol points, a power of 2 (default 1024)")
    p.add_argument("--check", type=int, default=32, help="thetas with seed replicates and twin bins")
    p.add_argument("--seeds", type=int, default=4, help="seeds per check theta")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--visits", type=int, default=2000, help="visits per (theta, bin)")
    p.add_argument("--minutes", type=float, default=60, help="length of a visit")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    qmap, hicmap = Qmap(args.qmap), HicMap(args.hicmap)
    if qmap.meta["inputs"]["hicmap"] != hicmap.id:
        raise SystemExit("the qmap was not built on this hicmap")
    meta = describe(qmap, args.n, args.check, args.seeds, args.seed, TARGETS, args.visits, args.minutes)
    out_dir = join(args.out, Design.BLOCK, meta["key"])
    if cache.is_built(out_dir, meta) and not args.force:
        print(f"[VDS] up to date -> {out_dir}", flush=True)
        return
    cols, stats = build(qmap, np.asarray(hicmap.bin_chr), args.n, args.check, args.seeds, args.seed, TARGETS)
    cache.save(out_dir, cols, dict(meta, stats=stats))
    for label, (b, q) in stats["bins"].items():
        print(f"[VDS] {label:>14}  bin {b:>5}  q = {q:.3g}", flush=True)
    n_tasks = len(Design(out_dir).tasks())
    print(f"[VDS] {stats['n_rows']} rows, {n_tasks} tasks -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
