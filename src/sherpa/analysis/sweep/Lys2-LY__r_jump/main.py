#!/usr/bin/env python
"""Standalone sweep analysis for batch `Lys2-LY__r_jump` (the cis<->trans switch-speed r_jump).

r_jump (= kjump) is the SPEED at which the searching locus toggles between cis (local, near the
break) and trans (genome-wide) contact modes. The average cis/trans fraction is pinned by the
Hi-C/sshic anchors, so r_jump does NOT change where you spend time on average -- it changes how
FAST you switch, i.e. the MOBILITY of the search. This 1-D sweep asks: does finding / recombining
the LYS2 donor keep improving with mobility, or is there an intermediate optimum -- jump too much
and you touch LYS2 but leave before you can engage it?

FINDING (27 completed sims, r_jump 0 .. 2 /min, 5000 cells each): finding LYS2 (ever contacting
it) rises monotonically to ~1, but forming a D-loop and RECOMBINING PEAK at r_jump ~ 0.2 /min and
then FALL -- over-mobility spreads the search thin (genome coverage keeps rising) while success
drops. Depth-for-breadth trade.

Self-contained on purpose (numpy + matplotlib + yaml only, NO sherpa import) so it runs anywhere
and reads the archived aggregates directly:
  records/aggregated/{fil}_ecdf_aggr.npz         first-passage ECDFs (LYS2 find / dloop / recomb)
  records/aggregated/{fil}_frac_bp_aggr.npz      bp explored (LYS2 / heterologous)
  records/aggregated/{fil}_4c_profiles_aggr.npz  4C contact profile along the 2420-bin genome
  bins_meta.yaml                                 bin -> chromosome map, LYS2 donor bin

    python src/sherpa/analysis/sweep/Lys2-LY__r_jump/main.py \
        -b /path/to/HPC/Lys2-LY__r_jump [-o OUTDIR] [--fmt pdf]

NOTE the top r_jump levels (3, 4, 5 /min) did not finish (too slow at huge jump); coverage stops
at r_jump = 2. The script prints which levels are missing.
"""
from __future__ import annotations

import argparse
import csv
import glob
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import yaml


# ---------------------------------------------------------------------------------------
# loading (reads the archived aggregates directly)
# ---------------------------------------------------------------------------------------
def _thalf(c):
    """Median time-to-event AMONG eventual-doers: first index reaching 50% of the plateau."""
    plateau = c[-1]
    if plateau <= 0:
        return np.nan
    idx = np.nonzero(c >= 0.5 * plateau)[0]
    return float(idx[0]) if idx.size else np.nan


def _filament(sim_dir):
    hits = glob.glob(str(sim_dir / "records" / "aggregated" / "*_ecdf_aggr.npz"))
    return Path(hits[0]).name.split("_ecdf_aggr")[0] if hits else None


def _load_chrom(batch, sim_dirs):
    """Chromosome boundaries + LYS2 donor bin from any sim's bins_meta.yaml."""
    for d in sim_dirs:
        p = d / "bins_meta.yaml"
        if p.is_file():
            m = yaml.safe_load(open(p))
            names = [str(x) for x in m.get("bins_names", [])]
            chroms = [x.split(":")[0] for x in names]
            bounds = [0] + [i for i in range(1, len(chroms)) if chroms[i] != chroms[i - 1]] + [len(chroms)]
            order = [chroms[bounds[k]] for k in range(len(bounds) - 1)]
            mids = [(bounds[k] + bounds[k + 1]) / 2 for k in range(len(bounds) - 1)]
            lys2 = m.get("donor_LYS2_bins", []) or []
            lys2_idx = names.index(str(lys2[0])) if lys2 and str(lys2[0]) in names else None
            return dict(chroms=chroms, bounds=bounds, order=order, mids=mids, lys2_idx=lys2_idx)
    return None


def load_batch(batch_dir):
    batch = Path(batch_dir)
    rows = list(csv.DictReader(open(batch / "parameters_space.tsv"), delimiter="\t"))
    dt = float(rows[0].get("dt", 2.0))
    n_cells = int(float(rows[0].get("n_cells", 0)))

    recs, missing, profiles, sim_dirs = [], [], {}, []
    fil = None
    for r in rows:
        d = batch / r["uid"]
        rj = float(r["r_jump"])
        if not d.is_dir():
            missing.append(rj)
            continue
        sim_dirs.append(d)
        if fil is None:
            fil = _filament(d)
        agg = d / "records" / "aggregated"
        z = np.load(agg / f"{fil}_ecdf_aggr.npz", mmap_mode="r")
        fb = np.load(agg / f"{fil}_frac_bp_aggr.npz", mmap_mode="r")
        prof = np.asarray(np.load(agg / f"{fil}_4c_profiles_aggr.npz", mmap_mode="r")["profiles_4c"],
                          float).sum(axis=0)  # sum over captured times -> one genome profile
        s2 = float((prof ** 2).sum())
        recs.append(dict(
            rjump=rj,
            find=float(z["LYS2_t_1st_association"][-1]),
            dloop=float(z["LYS2_t_1st_dloop"][-1]),
            recomb=float(z["LYS2_t_recombination"][-1]),
            th_find=_thalf(np.asarray(z["LYS2_t_1st_association"], float)),
            th_dloop=_thalf(np.asarray(z["LYS2_t_1st_dloop"], float)),
            th_recomb=_thalf(np.asarray(z["LYS2_t_recombination"], float)),
            cov_het=float(fb["frac_bp_heterologous"][-1]),
            pr=(prof.sum() ** 2 / s2) if s2 > 0 else np.nan,
        ))
        profiles[rj] = prof
    recs.sort(key=lambda x: x["rjump"])
    chrom = _load_chrom(batch, sim_dirs)
    return dict(recs=recs, profiles=profiles, dt=dt, n_cells=n_cells, fil=fil,
                missing=sorted(missing), chrom=chrom)


# ---------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------
def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _xpos(rj):
    """log-axis positions; r_jump=0 (no jumping) placed at a marker left of the smallest rate."""
    rj = np.asarray(rj, float)
    x0 = rj[rj > 0].min() / 3.0
    x = np.where(rj > 0, rj, x0)
    return x, x0


def _col(recs, key):
    return np.array([r[key] for r in recs], float)


XLAB = "r_jump   (cis<->trans switch rate, /min)"


def _mark_zero(ax, x0):
    ax.axvline(x0, color="0.8", lw=1.0, ls=":")
    ax.text(x0, ax.get_ylim()[1], "r_jump=0", rotation=90, fontsize=6, va="top", ha="right", color="0.5")


# ---------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------
def fig_finding(data, outdir, fmt):
    """The headline: finding LYS2 keeps rising to ~1, but forming a D-loop on it peaks then falls."""
    recs = data["recs"]
    x, x0 = _xpos(_col(recs, "rjump"))
    fig, ax = plt.subplots(figsize=(7.2, 4.7))
    ax.plot(x, _col(recs, "find"),  "-o", ms=4, color="#1f77b4", label="find LYS2 (ever contact)")
    ax.plot(x, _col(recs, "dloop"), "-s", ms=4, color="#ff7f0e", label="D-loop on LYS2")
    ax.set_xscale("log")
    ax.set_ylim(0, 1.03)
    ax.set_xlabel(XLAB)
    ax.set_ylabel("fraction of cells")
    ax.set_title("Finding the donor vs actually using it")
    ax.legend(fontsize=8, loc="center left")
    ax.grid(alpha=0.2)
    _mark_zero(ax, x0)
    return _save(fig, outdir / f"finding.{fmt}")


def fig_speed(data, outdir, fmt):
    """t-half (min): finding gets ever faster, but forming a D-loop is U-shaped (fastest mid-mobility).

    t-half = time to reach 50% of that curve's own plateau = median time AMONG the cells that ever
    reach the event (a speed measure, decoupled from how many get there)."""
    recs = data["recs"]
    x, x0 = _xpos(_col(recs, "rjump"))
    to_min = data["dt"] / 60.0
    fig, ax = plt.subplots(figsize=(7.2, 4.7))
    ax.plot(x, _col(recs, "th_find") * to_min,  "-o", ms=4, color="#1f77b4", label="t½ find")
    ax.plot(x, _col(recs, "th_dloop") * to_min, "-s", ms=4, color="#ff7f0e", label="t½ D-loop")
    ax.set_xscale("log")
    ax.set_xlabel(XLAB)
    ax.set_ylabel("median time to event  (min)")
    ax.set_title("Speed — characteristic time (t½)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    _mark_zero(ax, x0)
    return _save(fig, outdir / f"speed.{fmt}")


def fig_chrom_coverage(data, outdir, fmt):
    """Heatmap: contact fraction on each of the 16 chromosomes vs r_jump -- the genome lights up."""
    chrom = data["chrom"]
    if chrom is None:
        return None
    recs = [r for r in data["recs"] if r["rjump"] > 0]  # log x
    rj = _col(recs, "rjump")
    bounds, order = chrom["bounds"], chrom["order"]
    M = np.zeros((len(order), len(recs)))
    for j, r in enumerate(recs):
        prof = data["profiles"][r["rjump"]]
        per = np.array([prof[bounds[k]:bounds[k + 1]].sum() for k in range(len(order))])
        M[:, j] = per / per.sum() if per.sum() > 0 else per

    # colour range tuned to the TRANS chromosomes (exclude the dominant cis/source row) so the
    # redistribution across the genome shows up strongly; the source just saturates at the top.
    src = int(np.argmax(M.mean(axis=1)))
    other = M[np.arange(M.shape[0]) != src]
    vals = other[other > 0]
    vmin = max(float(np.percentile(vals, 5)), 1e-4)
    vmax = float(np.percentile(vals, 98))

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    xe = np.concatenate([[rj[0] ** 1.5 / rj[1] ** 0.5],
                         np.sqrt(rj[:-1] * rj[1:]),
                         [rj[-1] ** 1.5 / rj[-2] ** 0.5]])
    ye = np.arange(len(order) + 1) + 0.5
    pc = ax.pcolormesh(xe, ye, M, cmap="magma", norm=LogNorm(vmin=vmin, vmax=vmax))
    ax.set_xscale("log")
    ax.set_yticks(np.arange(1, len(order) + 1))
    ax.set_yticklabels([f"chr{c}" for c in order], fontsize=7)
    ax.set_xlabel(XLAB)
    ax.set_title("Where the search goes: contact share per chromosome")
    fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.02, extend="both", label="fraction of contacts")
    return _save(fig, outdir / f"chrom_coverage.{fmt}")


def fig_4c_snapshots(data, outdir, fmt, n_bins=4):
    """4C contact profile along the genome, averaged over n_bins r_jump VALUE-BINS (not single
    sims): clustered/patchy at low mobility -> uniform genome-wide at high mobility."""
    chrom = data["chrom"]
    profs = data["profiles"]
    rjs = np.array(sorted(v for v in profs if v > 0))
    edges = np.geomspace(rjs.min(), rjs.max(), n_bins + 1)
    ker = np.ones(5) / 5.0  # light smoothing, matching the pipeline's convolution_4c=5

    fig, axes = plt.subplots(n_bins, 1, figsize=(9.5, 8.4), sharex=True, sharey=True)
    for i, ax in enumerate(axes):
        lo, hi = edges[i], edges[i + 1]
        sel = [v for v in rjs if v >= lo and (v < hi or i == n_bins - 1)]
        if not sel:
            continue
        prof = np.mean([profs[v] / profs[v].sum() for v in sel], axis=0)  # mean contact-share
        prof = np.convolve(prof, ker, mode="same")
        ax.fill_between(np.arange(prof.size), prof, step="mid", color="#4b2991", lw=0)
        ax.set_yscale("log")
        ax.set_ylabel("fraction of contacts", fontsize=8)
        ax.text(0.99, 0.86, f"r_jump ∈ [{lo:.2g}, {hi:.2g}]/min   (n={len(sel)})",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
                bbox=dict(boxstyle="round", fc="white", ec="0.8", alpha=0.85))
        if chrom is not None:
            for b in chrom["bounds"][1:-1]:
                ax.axvline(b, color="0.85", lw=0.5)
    axes[0].set_ylim(1e-5, 2e-1)
    if chrom is not None:
        axes[-1].set_xticks(chrom["mids"])
        axes[-1].set_xticklabels(chrom["order"], fontsize=6)
        axes[-1].set_xlabel("genome position  (chromosome)")
    else:
        axes[-1].set_xlabel("genome bin")
    axes[0].set_title("The genome, explored: 4C contact profile across mobility bins")
    fig.tight_layout()
    return _save(fig, outdir / f"genome_4c_snapshots.{fmt}")


# ---------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="r_jump (cis<->trans mobility) sweep figures.")
    ap.add_argument("-b", "--batch", required=True, help="batch dir (HPC/Lys2-LY__r_jump)")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: <batch>/analysis/sweep)")
    ap.add_argument("--fmt", default="png", help="figure format (png for slides, pdf for print)")
    args = ap.parse_args(argv)

    data = load_batch(args.batch)
    recs = data["recs"]
    out = Path(args.out) if args.out else Path(args.batch) / "analysis" / "sweep"

    print(f"[r_jump] {len(recs)} sims loaded (filament={data['fil']}, n_cells={data['n_cells']})")
    if data["missing"]:
        print(f"[r_jump] MISSING r_jump levels (unfinished, too slow at huge jump): {data['missing']}")
    kopt = int(np.nanargmax(_col(recs, "dloop")))
    print(f"[r_jump] D-loop PEAKS at r_jump={recs[kopt]['rjump']:g}/min (P={_col(recs,'dloop')[kopt]:.2f}); "
          f"at the highest r_jump={recs[-1]['rjump']:g} it falls to {recs[-1]['dloop']:.2f} "
          f"while find={recs[-1]['find']:.2f} -> touch-but-don't-engage")

    made = [fig_finding(data, out, args.fmt), fig_speed(data, out, args.fmt),
            fig_chrom_coverage(data, out, args.fmt), fig_4c_snapshots(data, out, args.fmt)]
    print(f"[r_jump] wrote {len([m for m in made if m])} figures -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
