#!/usr/bin/env python
"""Standalone analysis for batch `Lys2-LY__S__joint_l_min` (POST-D-loop discrimination sweep).

The mm_SC companion asks how the SYNAPTIC COMPLEX discriminates AT nucleation (mm_gap_rad51,
dloop_min_size, koff1_adj). Here the SC is deliberately made BLIND -- mm_gap_rad51 = 2 and
dloop_min_size = 15 are pinned permissive so nucleation does NOT sort donors -- and every cell
nucleates a D-loop somewhere (global t_1st_dloop plateau = 1.0). An early, undiscriminating
strand invasion is left to stand; the question is whether the POST-D-loop machinery (the koff2
reversal step) then takes over and re-establishes fidelity. A 2 kb LY homology block carrying
interspersed heterology (~31 divergent segments, ~3 kb filament) searches for its true ectopic
donor LYS2 (2 kb, chr2): the heteroduplex on the true donor is itself partially divergent, so the
machinery must tell "correct-but-imperfect" from "wrong". Full 19x16 factorial (304 sims) over the
two post-D-loop knobs, with everything else fixed:
  reject_stringency_S  [1.0 .. 4.0]  heteroduplex-rejection strength at koff2 (the DIVERGENCE knob;
                                     rejection ~ 1 - (1-size)*S^-density, so higher S rejects
                                     mismatch-dense heteroduplexes harder)
  joint_l_min          [15 .. 300]   min matched length for the size-stability (joint Hill) term
                                     that keeps a D-loop from reversing (the SIZE knob)

Per sim, from the archived event ECDFs (donor "LYS2" = the true donor; global = any donor), the
readout is taken at the RECOMBINATION (commitment) step, not at nucleation:
  fidelity   = P(LYS2 | any recombination) = LYS2_recomb / global_recomb   (het rejection; 1 = perfect)
  LYS2 yield = P(recombination on LYS2)     = LYS2_recomb                    (correct-donor yield)
  leak       = P(recombination on het)      = global_recomb - LYS2_recomb    (wrong-donor commitment)
  conversion = P(recomb | LYS2 D-loop)      = LYS2_recomb / LYS2_dloop       (the post-D-loop decision)
  t-half     = median time to the LYS2 recombination among cells that reach it  (speed, minutes)

FINDING: the blind SC lets both the true and the wrong D-loops form, and the post-D-loop machinery
re-discriminates through TWO mechanistically distinct routes.
  reject_stringency_S is a CHEAP, THRESHOLD fidelity knob. Wrong-donor commitment (leak) collapses
  0.40 -> 0 by S ~ 1.4 (fidelity crosses 0.95 at S = 1.3, saturates ~1.5). Because the TRUE LYS2
  heteroduplex is matched, it survives any S: correct yield RISES 0.32 -> 0.57 (relieving the het
  competition that was stealing cells) and then plateaus with NO over-stringency cost. Pure gain.
  joint_l_min is a fidelity knob WITH a cost -- the post-D-loop analogue of dloop_min_size. It also
  kills leak and lifts fidelity, but past ~40 bp it starts rejecting the true 2 kb donor too: LYS2
  yield PEAKS at joint_l_min ~ 40 (0.63) then collapses to 0.30 at 300, and the correct commitment
  slows (t-half 224 -> 282 min). Sweet spot ~ joint_l_min 30-50 bp.
So divergence rejection is free (the true donor is matched), while the length gate is the one you
pay for: it cannot separate correct from wrong without also taxing the correct donor.

Self-contained (numpy + matplotlib only, NO sherpa import); reads each sim's
`records/aggregated/{fil}_ecdf_aggr.npz` directly.

    python src/sherpa/analysis/sweep/Lys2-LY__S__joint_l_min/main.py \
        -b /path/to/HPC/Lys2-LY__S__joint_l_min [-o OUTDIR] [--fmt pdf]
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

# swept knobs: S = divergence rejection (linear grid), L = size gate (log-spaced grid)
PARAM_S = "reject_stringency_S"
PARAM_L = "joint_l_min"
PARAMS = [PARAM_S, PARAM_L]


def _thalf(c):
    """Median time-to-event among eventual-doers: first index reaching 50% of the plateau."""
    plateau = c[-1]
    if plateau <= 0:
        return np.nan
    idx = np.nonzero(c >= 0.5 * plateau)[0]
    return float(idx[0]) if idx.size else np.nan


def load_batch(batch_dir):
    """Arrays over sims: the 2 knobs + the post-D-loop readouts (recombination = the commit step)."""
    batch = Path(batch_dir)
    rows = list(csv.DictReader(open(batch / "parameters_space.tsv"), delimiter="\t"))
    dt = float(rows[0].get("dt", 2.0))
    cols = PARAMS + ["hd", "gr", "hr", "fidelity", "leak", "conv", "th"]
    data = {k: [] for k in cols}
    missing = 0
    for r in rows:
        e = glob.glob(str(batch / r["uid"] / "records" / "aggregated" / "*_ecdf_aggr.npz"))
        if not e:
            missing += 1
            continue
        z = np.load(e[0], mmap_mode="r")
        g = lambda k: float(np.asarray(z[k], float)[-1]) if k in z.files else np.nan
        hd = g("LYS2_t_1st_dloop")     # correct-donor D-loop nucleated (the SC let it through)
        gr = g("t_recombination")      # any commitment (LYS2 + het)
        hr = g("LYS2_t_recombination") # correct-donor commitment = yield
        for p in PARAMS:
            data[p].append(float(r[p]))
        data["hd"].append(hd)
        data["gr"].append(gr)
        data["hr"].append(hr)
        data["fidelity"].append(hr / gr if gr > 0 else np.nan)
        data["leak"].append(gr - hr)
        data["conv"].append(hr / hd if hd > 0 else np.nan)
        data["th"].append(_thalf(np.asarray(z["LYS2_t_recombination"], float)) * dt / 60.0)
    D = {k: np.array(v, float) for k, v in data.items()}
    D["_missing"], D["_n"] = missing, len(D["hr"])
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
def fig_size_tradeoff(D, outdir, fmt):
    """The SIZE gate re-discriminates but at a cost. Fidelity climbs to 1 while LYS2 yield HUMPS
    (peaks ~40 bp then falls as the true 2 kb donor gets rejected too) and the correct commitment
    slows. Two stacked panels sharing the log x-axis; sweet-spot band where fidelity is high and
    yield is near its peak. This is the post-D-loop mirror of mm_SC's dloop_min_size tradeoff."""
    L, fid = _marginal(D, PARAM_L, "fidelity")
    _, yld = _marginal(D, PARAM_L, "hr")
    _, cv = _marginal(D, PARAM_L, "conv")
    _, th = _marginal(D, PARAM_L, "th")

    fig, (axt, axb) = plt.subplots(2, 1, figsize=(7.6, 6.4), sharex=True,
                                   gridspec_kw={"height_ratios": [1.5, 1]})
    axt.plot(L, fid, "-o", ms=4, color="#2ca02c", label="fidelity   P(LYS2 | any recomb)")
    axt.plot(L, yld, "-s", ms=4, color="#1f77b4", label="LYS2 yield   P(recomb on LYS2)")
    axt.plot(L, cv, "-D", ms=3.2, color="#8c8c8c", label="conversion   P(recomb | LYS2 D-loop)")
    axt.set_ylim(0, 1.05)
    axt.set_ylabel("fraction of cells")
    axt.legend(fontsize=8, loc="center left")
    axt.grid(alpha=0.2)
    axt.set_title("Post-D-loop discrimination vs its cost, along the size gate (joint_l_min)")

    axb.plot(L, th, "-^", ms=4, color="#d1495b")
    axb.set_ylabel("t½ to LYS2\nrecomb  (min)")
    axb.set_xlabel("joint_l_min  (bp)")
    axb.set_xscale("log")
    axb.grid(alpha=0.2)

    good = L[(fid >= 0.9) & (yld >= 0.9 * np.nanmax(yld))]
    if good.size:
        for a in (axt, axb):
            a.axvspan(good.min(), good.max(), color="0.85", alpha=0.6, zorder=0)
        axt.text(np.sqrt(good.min() * good.max()), 0.06, "sweet spot", ha="center", va="bottom",
                 fontsize=8, color="0.35")
    fig.tight_layout()
    return _save(fig, outdir / f"size_tradeoff.{fmt}")


def fig_divergence_vs_size(D, outdir, fmt):
    """The two knobs, side by side -- the headline contrast. Left column = reject_stringency_S (the
    DIVERGENCE knob), right column = joint_l_min (the SIZE knob). Top row: fidelity (het rejection)
    and LYS2 yield (correct commitment). Bottom row: leak = wrong-donor commitment. Reads: S is a
    CHEAP threshold (leak collapses ~1.4, yield RISES then flat -- no cost, the true donor is
    matched), while L HUMPS the yield (fidelity bought by also taxing the true 2 kb donor)."""
    Sv, Sfid = _marginal(D, PARAM_S, "fidelity")
    _, Syld = _marginal(D, PARAM_S, "hr")
    _, Sleak = _marginal(D, PARAM_S, "leak")
    Lv, Lfid = _marginal(D, PARAM_L, "fidelity")
    _, Lyld = _marginal(D, PARAM_L, "hr")
    _, Lleak = _marginal(D, PARAM_L, "leak")

    fig, ax = plt.subplots(2, 2, figsize=(11, 6.8), sharey="row")
    (aSt, aLt), (aSb, aLb) = ax

    aSt.plot(Sv, Sfid, "-o", ms=4, color="#2ca02c", label="fidelity  P(LYS2 | any recomb)")
    aSt.plot(Sv, Syld, "-s", ms=4, color="#1f77b4", label="LYS2 yield  P(recomb on LYS2)")
    aSt.set_title("Divergence knob: reject_stringency_S", fontsize=10)
    aSt.set_ylabel("fraction of cells")
    aSt.legend(fontsize=7.5, loc="center right")

    aLt.plot(Lv, Lfid, "-o", ms=4, color="#2ca02c")
    aLt.plot(Lv, Lyld, "-s", ms=4, color="#1f77b4")
    aLt.set_title("Size knob: joint_l_min", fontsize=10)
    aLt.set_xscale("log")

    aSb.plot(Sv, Sleak, "-^", ms=4, color="#d1495b")
    aSb.set_ylabel("leak\nP(recomb on het)")
    aSb.set_xlabel("reject_stringency_S")

    aLb.plot(Lv, Lleak, "-^", ms=4, color="#d1495b")
    aLb.set_xlabel("joint_l_min  (bp)")
    aLb.set_xscale("log")

    for a in (aSt, aLt, aSb, aLb):
        a.grid(alpha=0.2)
    aSt.set_ylim(0, 1.05)
    fig.suptitle("Post-D-loop machinery re-discriminates two ways: divergence rejection is FREE "
                 "(yield rises, no cost), the length gate is COSTLY (yield humps)", fontsize=10.5)
    fig.tight_layout()
    return _save(fig, outdir / f"divergence_vs_size.{fmt}")


def fig_maps(D, outdir, fmt):
    """The joint (S x L) landscape: fidelity, LYS2 yield, leak. Index-cell heatmaps (every
    simulated point equal-sized) since S is non-uniform and L is log-spaced. Fidelity is high
    wherever S is past its threshold OR L is large; but correct yield is maximised only in the
    corner where S ~>= 1.4 AND joint_l_min ~ 30-50 -- the operating window."""
    xs = np.unique(D[PARAM_S])
    ys = np.unique(D[PARAM_L])

    def grid(metric):
        M = np.full((len(ys), len(xs)), np.nan)
        for i, y in enumerate(ys):
            for j, x in enumerate(xs):
                sel = (D[PARAM_L] == y) & (D[PARAM_S] == x)
                if sel.any():
                    M[i, j] = np.nanmean(D[metric][sel])
        return M

    panels = [("fidelity", "fidelity  (het rejection)", 0, 1),
              ("hr", "LYS2 yield  (correct commitment)", 0, None),
              ("leak", "leak  (wrong-donor commitment)", 0, None)]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    for ax, (metric, ttl, vmn, vmx) in zip(axes, panels):
        M = grid(metric)
        norm = Normalize(vmn, vmx if vmx is not None else np.nanmax(M))
        pc = ax.pcolormesh(np.arange(len(xs) + 1), np.arange(len(ys) + 1), M,
                           cmap="viridis", norm=norm)
        ax.set_xticks(np.arange(len(xs)) + 0.5)
        ax.set_xticklabels([f"{x:g}" for x in xs], fontsize=6.5, rotation=90)
        ax.set_yticks(np.arange(len(ys)) + 0.5)
        ax.set_yticklabels([f"{int(y)}" for y in ys], fontsize=6.5)
        ax.set_xlabel("reject_stringency_S")
        ax.set_ylabel("joint_l_min  (bp)")
        ax.set_title(ttl, fontsize=9.5)
        fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle("Post-D-loop discrimination map: divergence sets fidelity at no cost, "
                 "the size gate sets where the correct yield survives", fontsize=11)
    fig.tight_layout()
    return _save(fig, outdir / f"discrimination_maps.{fmt}")


# ---------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Post-D-loop discrimination sweep figures (X_mm_dloop).")
    ap.add_argument("-b", "--batch", required=True, help="batch dir (HPC/Lys2-LY__S__joint_l_min)")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: <batch>/analysis/sweep)")
    ap.add_argument("--fmt", default="png", help="figure format (png for slides, pdf for print)")
    args = ap.parse_args(argv)

    D = load_batch(args.batch)
    out = Path(args.out) if args.out else Path(args.batch) / "analysis" / "sweep"
    print(f"[dloop] {D['_n']} sims loaded, {D['_missing']} missing")

    Sv, Sfid = _marginal(D, PARAM_S, "fidelity")
    _, Sleak = _marginal(D, PARAM_S, "leak")
    thr = next((f"{s:g}" for s, v in zip(Sv, Sfid) if v >= 0.95), "none")
    print(f"[dloop] divergence: fidelity {Sfid[0]:.2f} -> {Sfid[-1]:.2f}, crosses 0.95 at "
          f"reject_stringency_S = {thr}; leak {Sleak[0]:.2f} -> {Sleak[-1]:.3f} (cheap threshold)")

    Lv, Lyld = _marginal(D, PARAM_L, "hr")
    _, Lfid = _marginal(D, PARAM_L, "fidelity")
    peak = Lv[int(np.nanargmax(Lyld))]
    good = Lv[(Lfid >= 0.9) & (Lyld >= 0.9 * np.nanmax(Lyld))]
    print(f"[dloop] size gate: LYS2 yield peaks at joint_l_min = {peak:g} bp "
          f"({np.nanmax(Lyld):.2f}) then falls to {Lyld[-1]:.2f} at {Lv[-1]:g} (costly)")
    if good.size:
        print(f"[dloop] sweet spot joint_l_min ~ {good.min():.0f}-{good.max():.0f} bp "
              f"(fidelity>=0.9 & LYS2 yield near peak)")

    made = [fig_size_tradeoff(D, out, args.fmt), fig_divergence_vs_size(D, out, args.fmt),
            fig_maps(D, out, args.fmt)]
    print(f"[dloop] wrote {len(made)} figures -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
