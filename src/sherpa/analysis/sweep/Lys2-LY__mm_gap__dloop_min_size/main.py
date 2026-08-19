#!/usr/bin/env python
"""Standalone analysis for batch `Lys2-LY__mm_gap__dloop_min_size` (mismatch-discrimination sweep, WT LY + LYS2).

A wild-type LY filament searching the genome for its true ectopic donor LYS2 (2 kb, chr2), among
the many genome-wide sites carrying PARTIAL microhomology (which should be REJECTED). Full 5x9x18
factorial (810 planned, 789 done) over the three discrimination knobs:
  koff1_adj      [0.6 .. 1.0]  koff sensitivity at fixed koff1 (<1 stabilises long matches; 1 = off)
  mm_gap_rad51   [1 .. 9]      min nt spacing enforced between two tolerated mismatches (proofread)
  dloop_min_size [9 .. 240]    minimum matched size required to nucleate a D-loop
(mm_tol_rad54 is fixed here -- only Rad51's mm_gap varies.)

Per sim, from the archived event ECDFs: the "wrong" (heterologous) D-loops are labelled donor "H";
LYS2 is the true donor. We read the global vs LYS2 first-passage plateaus:
  fidelity   = P(D-loop on LYS2 | any D-loop) = LYS2_dloop / global_dloop   (het rejection; 1 = perfect)
  LYS2 yield = P(D-loop on LYS2)              = LYS2_dloop                    (correct-donor yield)
  t-half     = median time to the LYS2 D-loop among the cells that form it   (speed, minutes)

FINDING: dloop_min_size is the MASTER discrimination knob (fidelity 0 -> 1 across its range; sharp
~15->30 bp transition). But stringency costs: LYS2 yield PEAKS at dloop_min_size ~24 bp then falls
(over-stringency rejects even the true 2 kb donor), and the correct D-loop gets ever slower
(t-half 30 -> 300+ min). mm_gap_rad51 is secondary (tilts the boundary, plateaus by ~3); koff1_adj
is INERT on fidelity and on the low-dmin yield, but it sets the PRICE OF STRINGENCY: at high
dloop_min_size a stabilising koff1_adj (0.6) keeps the correct D-loop reachable and fast where
koff1_adj=1 collapses (yield 0.80 vs 0.26 at dmin=72). So dmin and koff1_adj are COUPLED -- dmin
sets the discrimination, koff1_adj sets how affordable it is. Sweet spot ~ dloop_min_size 21-27 bp.

Self-contained (numpy + matplotlib only, NO sherpa import); reads each sim's
`records/aggregated/{fil}_ecdf_aggr.npz` directly.

    python src/sherpa/analysis/sweep/Lys2-LY__mm_gap__dloop_min_size/main.py \
        -b /path/to/HPC/Lys2-LY__mm_gap__dloop_min_size [-o OUTDIR] [--fmt pdf]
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
from matplotlib.colors import Normalize

PARAMS = ["koff1_adj", "mm_gap_rad51", "dloop_min_size"]


def _thalf(c):
    """Median time-to-event among eventual-doers: first index reaching 50% of the plateau."""
    plateau = c[-1]
    if plateau <= 0:
        return np.nan
    idx = np.nonzero(c >= 0.5 * plateau)[0]
    return float(idx[0]) if idx.size else np.nan


def load_batch(batch_dir):
    """Arrays over sims: the 3 params + fidelity / LYS2 yield / t-half (min)."""
    batch = Path(batch_dir)
    rows = list(csv.DictReader(open(batch / "parameters_space.tsv"), delimiter="\t"))
    dt = float(rows[0].get("dt", 2.0))
    cols = PARAMS + ["hom", "glob", "fidelity", "th_hom"]
    data = {k: [] for k in cols}
    missing = 0
    for r in rows:
        e = glob.glob(str(batch / r["uid"] / "records" / "aggregated" / "*_ecdf_aggr.npz"))
        if not e:
            missing += 1
            continue
        z = np.load(e[0], mmap_mode="r")
        g = lambda k: float(np.asarray(z[k], float)[-1]) if k in z.files else np.nan
        gd, hd = g("t_1st_dloop"), g("LYS2_t_1st_dloop")
        for p in PARAMS:
            data[p].append(float(r[p]))
        data["hom"].append(hd)
        data["glob"].append(gd)
        data["fidelity"].append(hd / gd if gd > 0 else np.nan)
        data["th_hom"].append(_thalf(np.asarray(z["LYS2_t_1st_dloop"], float)) * dt / 60.0)
    D = {k: np.array(v, float) for k, v in data.items()}
    D["_missing"], D["_n"] = missing, len(D["hom"])
    return D


def _marginal(D, param, metric):
    levels = np.unique(D[param])
    means = np.array([np.nanmean(D[metric][D[param] == lv]) if np.any(D[param] == lv) else np.nan
                      for lv in levels])
    return levels, means


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------------------
def fig_tradeoff(D, outdir, fmt):
    """Discrimination (fidelity) and its cost (LYS2 yield falls, D-loop slows) vs dloop_min_size.
    Two stacked panels sharing the x-axis -- fractions on top, time on the bottom (no twin axis)."""
    dl, fid = _marginal(D, "dloop_min_size", "fidelity")
    _, yld = _marginal(D, "dloop_min_size", "hom")
    _, th = _marginal(D, "dloop_min_size", "th_hom")

    fig, (axt, axb) = plt.subplots(2, 1, figsize=(7.6, 6.4), sharex=True,
                                   gridspec_kw={"height_ratios": [1.5, 1]})
    axt.plot(dl, fid, "-o", ms=4, color="#2ca02c", label="fidelity   P(LYS2 | any D-loop)")
    axt.plot(dl, yld, "-s", ms=4, color="#1f77b4", label="LYS2 yield   P(D-loop on LYS2)")
    axt.set_ylim(0, 1.05)
    axt.set_ylabel("fraction of cells")
    axt.legend(fontsize=8, loc="center right")
    axt.grid(alpha=0.2)
    axt.set_title("Discrimination vs its cost, along dloop_min_size (the master knob)")

    axb.plot(dl, th, "-^", ms=4, color="#d1495b")
    axb.set_ylabel("t½ to LYS2\nD-loop  (min)")
    axb.set_xlabel("dloop_min_size  (bp)")
    axb.set_xscale("log")
    axb.grid(alpha=0.2)

    good = dl[(fid >= 0.9) & (yld >= 0.85 * np.nanmax(yld))]
    if good.size:
        for a in (axt, axb):
            a.axvspan(good.min(), good.max(), color="0.85", alpha=0.6, zorder=0)
        axt.text(np.sqrt(good.min() * good.max()), 0.06, "sweet spot", ha="center", va="bottom",
                 fontsize=8, color="0.35")
    fig.tight_layout()
    return _save(fig, outdir / f"discrimination_tradeoff.{fmt}")


def fig_maps(D, outdir, fmt):
    """Pairwise heatmaps (mean over koff1_adj): fidelity and LYS2 yield over dmin x mm_gap."""
    xs = np.unique(D["mm_gap_rad51"])
    ys = np.unique(D["dloop_min_size"])

    def grid(metric):
        M = np.full((len(ys), len(xs)), np.nan)
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                sel = (D["dloop_min_size"] == y) & (D["mm_gap_rad51"] == x)
                if sel.any():
                    M[i, j] = np.nanmean(D[metric][sel])
        return M

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    for ax, (metric, ttl) in zip(axes, [("fidelity", "fidelity  (het rejection)"),
                                        ("hom", "LYS2 yield")]):
        pc = ax.pcolormesh(np.arange(len(xs) + 1), np.arange(len(ys) + 1), grid(metric),
                           cmap="viridis", norm=Normalize(0, 1))
        ax.set_xticks(np.arange(len(xs)) + 0.5)
        ax.set_xticklabels([f"{int(x)}" for x in xs], fontsize=7)
        ax.set_yticks(np.arange(len(ys)) + 0.5)
        ax.set_yticklabels([f"{int(y)}" for y in ys], fontsize=6.5)
        ax.set_xlabel("mm_gap_rad51")
        ax.set_ylabel("dloop_min_size  (bp)")
        ax.set_title(ttl)
        fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle("Discrimination map: dloop_min_size dominates, mm_gap tilts the boundary "
                 "(mean over koff1_adj)", fontsize=11)
    fig.tight_layout()
    return _save(fig, outdir / f"discrimination_maps.{fmt}")


def fig_stringency_headroom(D, outdir, fmt):
    """koff1_adj = the price of stringency. Yield & speed vs dloop_min_size, one line per koff1_adj
    (mean over mm_gap): the lines overlap at low dmin (discrimination is dmin's job) but fan out at
    high dmin -- a stabilising koff1_adj keeps the correct D-loop reachable where koff1_adj=1 fails."""
    kl = np.unique(D["koff1_adj"])
    dl = np.unique(D["dloop_min_size"])
    cmap = plt.get_cmap("viridis")
    fig, (axy, axt) = plt.subplots(1, 2, figsize=(11.5, 4.7))
    for i, k in enumerate(kl):
        col = cmap(i / max(1, len(kl) - 1))
        sel = D["koff1_adj"] == k
        y = [np.nanmean(D["hom"][sel & (D["dloop_min_size"] == d)]) for d in dl]
        t = [np.nanmean(D["th_hom"][sel & (D["dloop_min_size"] == d)]) for d in dl]
        axy.plot(dl, y, "-o", ms=3, color=col, label=f"{k:g}")
        axt.plot(dl, t, "-o", ms=3, color=col, label=f"{k:g}")
    for a, yl, ttl in ((axy, "LYS2 yield  P(D-loop on LYS2)", "correct-donor yield"),
                       (axt, "t½ to LYS2 D-loop  (min)", "speed to the correct D-loop")):
        a.set_xscale("log")
        a.set_xlabel("dloop_min_size  (bp)")
        a.set_ylabel(yl)
        a.set_title(ttl)
        a.grid(alpha=0.2)
        a.legend(title="koff1_adj", fontsize=7, ncol=2)
    fig.suptitle("koff1_adj = the price of stringency: negligible at low dloop_min_size, "
                 "decisive at high dloop_min_size", fontsize=10.5)
    fig.tight_layout()
    return _save(fig, outdir / f"stringency_headroom.{fmt}")


# ---------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Mismatch-discrimination sweep figures (X_mm_SC).")
    ap.add_argument("-b", "--batch", required=True, help="batch dir (HPC/Lys2-LY__mm_gap__dloop_min_size)")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: <batch>/analysis/sweep)")
    ap.add_argument("--fmt", default="png", help="figure format (png for slides, pdf for print)")
    args = ap.parse_args(argv)

    D = load_batch(args.batch)
    out = Path(args.out) if args.out else Path(args.batch) / "analysis" / "sweep"
    print(f"[mm] {D['_n']} sims loaded, {D['_missing']} missing")
    for p in PARAMS:
        _lv, m = _marginal(D, p, "fidelity")
        print(f"[mm] fidelity vs {p:15s}: {m[0]:.2f} -> {m[-1]:.2f}  (range {np.nanmax(m) - np.nanmin(m):.2f})")
    dl, fid = _marginal(D, "dloop_min_size", "fidelity")
    _, yld = _marginal(D, "dloop_min_size", "hom")
    good = dl[(fid >= 0.9) & (yld >= 0.85 * np.nanmax(yld))]
    if good.size:
        print(f"[mm] sweet spot dloop_min_size ~ {good.min():.0f}-{good.max():.0f} bp "
              f"(fidelity>=0.9 & LYS2 yield near peak)")

    made = [fig_tradeoff(D, out, args.fmt), fig_maps(D, out, args.fmt),
            fig_stringency_headroom(D, out, args.fmt)]
    print(f"[mm] wrote {len(made)} figures -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
