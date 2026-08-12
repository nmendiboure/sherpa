"""
plot_binning_limit.py
=====================
Supplementary figure: what the Hi-C bin size alone does to the accessibility of
the LYS2 donor.

Everything here is read off the RAW .mcool -- no balancing, no epsilon floor, no
model parameter, no kinetics. Both panels are counts of reads and counts of bins,
so the figure says what the contact map contains and nothing about what a
simulation does with it.

  A  Share of the trans genome a locus is in contact with, for the DSB bin and
     for the median bin, against bin size. The horizon of a locus grows from a
     few percent to essentially the whole genome with bin size alone, and the
     DSB bin is if anything slightly below a typical one. Annotated on the DSB
     curve, the reads it shares with the LYS2 bin: unobserved at 1 and 2 kb, and
     acquired only once the bins are large enough to merge neighbouring
     chromatin into them. Open symbols mark the sizes at which LYS2 is not among
     the DSB bin's partners.

  B  Read depth of the trans bins that contact LYS2. Coarser bins connect a
     larger share of the genome to the donor while the underlying reads are only
     repackaged: at fine resolution most of the links rest on a single read.

Usage
-----
Edit the paths in the `if __name__ == "__main__"` block and run:
    python plot_binning_limit.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cooler
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sherpa.analysis.figures import style as ST  # noqa: E402

# Read-depth classes for panel B, shallow to deep.
DEPTH_BINS = [(1, 1, "1"), (2, 3, "2-3"), (4, 10, "4-10"), (11, 10 ** 9, ">10")]


def _trans_horizon(nz: np.ndarray, ok: np.ndarray, chrom: np.ndarray) -> np.ndarray:
    """For every covered bin, the share of the covered bins on OTHER chromosomes
    it has at least one read with.

    Done per chromosome block rather than bin by bin: the cis part of a row is one
    contiguous group of columns, so subtracting it from the row total is two sums
    instead of a mask rebuilt n_bins times.
    """
    tot = (nz & ok[None, :]).sum(axis=1).astype(float)
    n_ok = int(ok.sum())
    out = np.zeros(len(chrom))
    for c in np.unique(chrom):
        rows = np.where(ok & (chrom == c))[0]
        cols = np.where(ok & (chrom == c))[0]
        if rows.size == 0:
            continue
        cis = nz[np.ix_(rows, cols)].sum(axis=1)
        denom = n_ok - cols.size
        out[rows] = (tot[rows] - cis) / denom * 100.0 if denom else 0.0
    return out


def collect(mcool: str, resolutions, dsb, donor, drop) -> dict:
    """Per resolution, everything the two panels need, straight from the map.

    The donor straddles two bins at most resolutions and either one is a
    productive address, so its accessibility is the union over them, never a
    single column. Bins with no coverage at all are dropped throughout: they
    carry no contact with anything and would only dilute every percentage.
    """
    out = {}
    for res in resolutions:
        clr = cooler.Cooler(f"{mcool}::/resolutions/{res}")
        b = clr.bins()[:]
        d_chrom, d_start, d_end = donor
        s_chrom, s_pos = dsb
        dbins = [int(i) for i in b[(b.chrom == d_chrom) & (b.end > d_start)
                                   & (b.start <= d_end)].index]
        src = int(b[(b.chrom == s_chrom) & (b.start <= s_pos) & (b.end > s_pos)].index[0])

        A = np.nan_to_num(clr.matrix(balance=False, sparse=False)[:])
        chrom = b.chrom.to_numpy()
        ok = (~b.chrom.isin(drop)).to_numpy() & (A.sum(axis=0) > 0)
        nz = A > 0

        horizon = _trans_horizon(nz, ok, chrom)
        to_donor = ok & (chrom != d_chrom)
        to_donor[dbins] = False

        out[res] = {
            "dsb_to_donor": float(A[src][dbins].sum()),
            "trans_to_donor": A[np.ix_(to_donor, dbins)].sum(axis=1),
            "n_trans": int(to_donor.sum()),
            "horizon_dsb": float(horizon[src]),
            "horizon_median": float(np.median(horizon[ok])),
        }
        del A, nz
    return out


# ── panels ──────────────────────────────────────────────────────────────────

def panel_a(ax, data, res_list, working):
    """Categorical x, shared with B: bin size is a set of choices, not a
    continuous variable, and equal spacing keeps 4/5 and 8/10 kb apart."""
    x = np.arange(len(res_list))
    dsb = np.array([data[r]["horizon_dsb"] for r in res_list])
    med = np.array([data[r]["horizon_median"] for r in res_list])
    reads = np.array([data[r]["dsb_to_donor"] for r in res_list])
    seen = reads > 0

    ax.axvline(res_list.index(working), color=ST.C["4c2h"], lw=1.0, ls=":", zorder=1)
    ax.plot(x, med, "--", color=ST.C["neutral"], lw=1.4, zorder=2)
    ax.plot(x, med, "s", ms=3.5, color=ST.C["neutral"], zorder=2,
            label="median bin of the genome")
    ax.plot(x, dsb, "-", color=ST.C["dle"], lw=1.5, zorder=3)
    # Open while LYS2 is absent from the DSB bin's partners, filled once it joins
    # them: it puts the donor-specific fact on the generic curve, no second axis.
    ax.plot(x[~seen], dsb[~seen], "o", ms=5.5, mfc="white", mec=ST.C["dle"], mew=1.5,
            zorder=4, label="DSB bin, LYS2 not contacted")
    ax.plot(x[seen], dsb[seen], "o", ms=5.5, color=ST.C["dle"], zorder=4,
            label="DSB bin, LYS2 contacted")

    ax.set_ylim(-4, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    _xaxis(ax, res_list)

    # The reads the DSB bin shares with LYS2 get a row of their own, as a second
    # x axis rather than free-floating text: text placed in data coordinates
    # below the axes lands on the tick labels, and offsets in points do not
    # survive a change of figure height.
    sec = ax.secondary_xaxis(-0.30)
    sec.set_xticks(x)
    sec.set_xticklabels([f"{n:.0f}" for n in reads])
    sec.set_xlabel("reads shared with the LYS2 bin", color=ST.C["dle"])
    sec.tick_params(axis="x", length=0, labelsize=8, colors=ST.C["dle"])
    sec.spines["bottom"].set_visible(False)
    ax.set_ylabel("trans bins this locus contacts (%)")
    ax.set_title("A   Contact horizon of a locus", loc="left")
    ax.legend(loc="lower right", fontsize=7.5)
    ST.tidy(ax, grid_axis="y")


def panel_b(ax, data, res_list, working):
    x = np.arange(len(res_list))
    shades = ST.series_colours(ST.C["dlc"], len(DEPTH_BINS))
    bottom = np.zeros(len(res_list))
    for (lo, hi, lbl), col in zip(DEPTH_BINS, shades):
        frac = np.array([((data[r]["trans_to_donor"] >= lo)
                          & (data[r]["trans_to_donor"] <= hi)).sum()
                         / data[r]["n_trans"] * 100 for r in res_list])
        ax.bar(x, frac, bottom=bottom, width=0.74, color=col, label=lbl,
               edgecolor="white", linewidth=0.5, zorder=2)
        bottom += frac
    for xi, tot in zip(x, bottom):
        ax.text(xi, tot + 1.5, f"{tot:.0f}", ha="center", va="bottom", fontsize=7,
                color=ST.C["exp"])
    ax.axvline(res_list.index(working), color=ST.C["4c2h"], lw=1.0, ls=":", zorder=1)
    ax.set_ylim(0, 108)
    _xaxis(ax, res_list)
    ax.set_ylabel("trans bins contacting the LYS2 bin (%)")
    ax.set_title("B   Depth of the trans contacts", loc="left")
    # Below the axes: the bars fill the panel at every coarse resolution, so an
    # inside legend would sit on the data whatever corner it is given.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=4, fontsize=7.5,
              title="reads supporting the contact", title_fontsize=7.5,
              columnspacing=1.0, handlelength=1.0, handletextpad=0.5)
    ST.tidy(ax, grid_axis="y")


def _xaxis(ax, res_list):
    ax.set_xlim(-0.5, len(res_list) - 0.5)
    ax.set_xticks(np.arange(len(res_list)))
    ax.set_xticklabels([f"{r // 1000:g}" for r in res_list], fontsize=8)
    ax.set_xlabel("bin size (kb)")


def main(mcool, outdir, *, resolutions, working, dsb, donor, drop):
    ST.apply_style()
    print("[FIG] reading the mcool ...", flush=True)
    data = collect(mcool, resolutions, dsb, donor, drop)
    for r in resolutions:
        d = data[r]
        v = d["trans_to_donor"]
        print(f"      {r // 1000:>2} kb | DSB->LYS2 {d['dsb_to_donor']:>6.0f} reads"
              f" | horizon {d['horizon_dsb']:5.1f} % (DSB) {d['horizon_median']:5.1f} % (median)"
              f" | {(v > 0).mean() * 100:5.1f} % of {d['n_trans']:>5} trans bins contact LYS2"
              f" ({(v == 1).sum():>4} on a single read)")

    fig, axes = plt.subplots(1, 2, figsize=(ST.TEXT_WIDTH, 2.85), layout="constrained")
    panel_a(axes[0], data, resolutions, working)
    panel_b(axes[1], data, resolutions, working)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "binning_limit.pdf")     # ST.save closes the figure, so write both first
    fig.savefig(out / "binning_limit.png")
    plt.close(fig)
    print(f"[FIG] written {out / 'binning_limit.pdf'} (+ .png)")


if __name__ == "__main__":
    IN = Path("/home/nicolas/Documents/projects-data/sherpa/inputs")
    main(
        mcool=str(IN / "AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_1kb.mcool"),
        outdir=".",
        resolutions=[1000, 2000, 4000, 5000, 8000, 10000, 20000, 40000],
        working=5000,
        dsb=("chr5", 116167),
        donor=("chr2", 339258, 341327),
        drop=("mitochondrion", "2_micron"),
    )
