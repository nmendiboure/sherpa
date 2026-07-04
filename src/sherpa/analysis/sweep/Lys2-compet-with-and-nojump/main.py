#!/usr/bin/env python
"""Standalone analysis for the hand-run batch `Lys2-compet-with-and-nojump` (2-donor competition).

Nine simulations, run by hand (no HPC grid): a TWO-donor contest between our usual ectopic donor
LYS2 (2 kb, chr2, TRANS -- far from the break) and a competitor placed in CIS on chr5, right next
to the break. The competitor comes in three homology lengths shared with the LY filament:
  L200 = 200 bp,  L600 = 600 bp,  Can1 = the full LYS2 sequence (2069 bp ~ matched to LYS2).
Each is run at THREE mobility regimes: r_jump = 0 (no jump, `-nojump`), 0.05 (1 jump / 20 min --
the calibrated / literature "normal" regime, `-1_every_20`), and 0.5 (1 jump / 2 min -- a high
regime, `-1_every_2`).

QUESTION: how does a nearby homologous stretch bias donor choice, and does mobility re-balance it?
The raw "cis wins" is expected (kon is Hi-C-weighted, so the cis donor is contacted more). The
non-obvious reads:
  1. Can1 is the PURE-PROXIMITY control (homology matched to LYS2): at equal homology, cis still
     takes ~97% (jump) / ~99.7% (no jump) -- that is the proximity tax, quantified.
  2. Mobility re-balances, with a ceiling set by homology: LYS2's recomb share goes 4%->40% for
     L200 but only 0.3%->3% for Can1. r_jump cannot beat a full-homology cis competitor. And the
     re-balancing SATURATES by the calibrated regime (1/20 min); 10x more (1/2 min) adds nothing.

One figure (`donor_competition`, stacked recomb share). Self-contained (numpy + matplotlib only,
NO sherpa import); reads each folder's `records/aggregated/{fil}_ecdf_aggr.npz` per-donor plateaus.

    python src/sherpa/analysis/sweep/Lys2-compet-with-and-nojump/main.py \
        -b /path/to/HPC/Lys2-compet-with-and-nojump [-o OUTDIR] [--fmt pdf]
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

CIS, TRANS = "#d1495b", "#2e86ab"
# competitor homology shared with the LY filament (bp); LYS2 itself is ~2000 bp, so Can1 ~ matched
HOMOLOGY = {"L200": 200, "L600": 600, "Can1": 2069}
ORDER = ["L200", "L600", "Can1"]
REGIMES = [  # (label, short label for bar, folder suffix, r_jump /min) -- increasing mobility
    ("no jump",         "no\njump",  "-nojump",     0.0),
    ("1 jump / 20 min", "1/20\nmin", "-1_every_20", 0.05),  # calibrated / literature normal regime
    ("1 jump / 2 min",  "1/2\nmin",  "-1_every_2",  0.5),   # high regime
]


# ---------------------------------------------------------------------------------------
def _plateaus(folder):
    """Per-donor ECDF plateaus (fraction of cells ever reaching the event) for one sim folder."""
    agg = Path(glob.glob(str(Path(folder) / "*" / "records" / "aggregated"))[0])
    z = np.load(glob.glob(str(agg / "*_ecdf_aggr.npz"))[0], mmap_mode="r")
    comp = next(k.split("_t_")[0] for k in z.files
                if k.endswith("_t_recombination") and not k.startswith("LYS2"))
    g = lambda k: float(np.asarray(z[k], float)[-1]) if k in z.files else np.nan
    return dict(
        comp=comp,
        c_assoc=g(f"{comp}_t_1st_association"), c_dloop=g(f"{comp}_t_1st_dloop"), c_rec=g(f"{comp}_t_recombination"),
        l_assoc=g("LYS2_t_1st_association"), l_dloop=g("LYS2_t_1st_dloop"), l_rec=g("LYS2_t_recombination"),
    )


def load_batch(batch_dir):
    """{tag -> {h, regs: {regime_label: plateaus}}} for the three competitor homologies."""
    batch = Path(batch_dir)
    D = {}
    for tag in ORDER:
        regs = {}
        for label, _short, suf, _rj in REGIMES:
            f = batch / f"Lys2-{tag}-5kb{suf}"
            if f.is_dir():
                regs[label] = _plateaus(f)
        if regs:
            D[tag] = dict(h=HOMOLOGY[tag], regs=regs)
    return D


def _share(d, a, b):
    tot = d[a] + d[b]
    return d[a] / tot if tot > 0 else np.nan


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------------------
def fig_competition(D, outdir, fmt):
    """The outcome: stacked recomb share (cis competitor vs trans LYS2), 3 homologies x 3 mobility
    regimes. Re-balancing saturates: the calibrated 1/20 min already claws LYS2 back; 1/2 min adds
    nothing (bars 2 and 3 of each triplet are ~identical)."""
    tags = [t for t in ORDER if t in D]
    names = [(lab, short) for lab, short, _, _ in REGIMES]
    n = len(names)
    w = 0.82 / n
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ticks = []
    for i, tag in enumerate(tags):
        for j, (label, short) in enumerate(names):
            if label not in D[tag]["regs"]:
                continue
            x = i + (j - (n - 1) / 2) * w
            cis = _share(D[tag]["regs"][label], "c_rec", "l_rec")
            ax.bar(x, cis, width=w * 0.9, color=CIS, edgecolor="white")
            ax.bar(x, 1 - cis, bottom=cis, width=w * 0.9, color=TRANS, edgecolor="white")
            ax.text(x, 1.015, short, ha="center", va="bottom", fontsize=6.5)
        note = " ≈LYS2" if D[tag]["h"] >= 2000 else ""
        ticks.append((i, f"{tag}\n{D[tag]['h']} bp{note}"))
    ax.axhline(0.5, color="0.3", ls="--", lw=1)
    ax.set_xticks([i for i, _ in ticks])
    ax.set_xticklabels([t for _, t in ticks])
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("share of recombination")
    ax.set_title("Donor competition: cis competitor (chr5) vs LYS2 (chr2, trans)\n"
                 "each triplet: no jump  →  1 jump/20 min  →  1 jump/2 min  (increasing mobility)")
    ax.legend(handles=[Patch(color=CIS, label="cis competitor (chr5, near break)"),
                       Patch(color=TRANS, label="LYS2 (chr2, trans)")],
              loc="lower left", fontsize=8, ncol=2, framealpha=0.9)
    return _save(fig, outdir / f"donor_competition.{fmt}")


# ---------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Two-donor cis/trans competition figures.")
    ap.add_argument("-b", "--batch", required=True, help="batch dir (HPC/Lys2-compet-with-and-nojump)")
    ap.add_argument("-o", "--out", default=None, help="output dir (default: <batch>/analysis/sweep)")
    ap.add_argument("--fmt", default="png", help="figure format (png for slides, pdf for print)")
    args = ap.parse_args(argv)

    D = load_batch(args.batch)
    if not D:
        print("[compet] no config folders found"); return 1
    out = Path(args.out) if args.out else Path(args.batch) / "analysis" / "sweep"

    print(f"[compet] configs: {[t for t in ORDER if t in D]}")
    for tag in [t for t in ORDER if t in D]:
        regs = D[tag]["regs"]
        parts = "   ".join(f"{lab}={_share(regs[lab], 'c_rec', 'l_rec'):.2f}"
                           for lab, _s, _f, _r in REGIMES if lab in regs)
        print(f"[compet] {tag} ({D[tag]['h']}bp) cis recomb share:   {parts}")

    made = [fig_competition(D, out, args.fmt)]
    print(f"[compet] wrote {len(made)} figures -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
