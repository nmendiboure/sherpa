from __future__ import annotations

"""Two or more calibration CHAINS laid over one another.

`compare` answers "is this chain converging". It cannot answer "is this chain converging BECAUSE
of the data or because of what we froze", because every quantity it reports is measured in the
space the chain's own freezing decisions left behind: an eight-parameter chain is scored out of
eight directions and a nine-parameter one out of nine, and neither number crosses over.

This module reads the output directories `compare` wrote -- it re-computes nothing -- and draws
the three comparisons that do cross over:

  chains_narrowing   decades of joint volume removed from the SHARED reference design, per link,
                     and what share of that a chain measured rather than decided
  chains_spectrum    the sloppy spectra on a rank axis running 0 to 1 instead of 1 to d, the only
                     axis on which spectra of different width superpose
  chains_acceptance  the campaign's own objective: the share of each design that clears chi2_95%
                     on every observable at once

The chains must share their reference batch -- the first link of each -- since every quantity
below is measured against it. That is checked, not assumed.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sherpa.classic.analysis.compare.load import JOINT, log
from sherpa.classic.analysis.figures.style import (TEXT_WIDTH, apply_style, new_figure, param_label, save,
                                           series_colours, tidy)

# One hue per chain. These collide with the observable colours on purpose-free ground: no figure
# in this module draws an observable, so the collision cannot be misread here the way it could on
# an assembled sheet. Carmine first, so a single chain drawn alone matches the PCA figures of the
# run it came from.
CHAIN_HUES = ["#C1272D", "#0072B2", "#009E73", "#CC79A7", "#E69F00"]


class ChainView:
    """One `compare` output directory, reduced to what a cross-chain figure needs."""

    def __init__(self, path: Path, label: Optional[str] = None):
        self.path = Path(path).expanduser().resolve()
        man = self.path / "compare_manifest.json"
        if not man.is_file():
            raise FileNotFoundError(f"{man}: not a compare output directory "
                                    f"(run `sherpa compare -o {self.path} ...` first)")
        self.manifest = json.loads(man.read_text(encoding="utf-8"))
        self.label = str(label or self.manifest.get("chain") or self.path.name)
        self.links = [b["label"] for b in self.manifest["batches"]]
        self.reference = str(self.manifest.get("reference_batch", self.links[0]))
        self.budget = self._read("narrowing_budget.tsv")
        self.spectrum = self._read("pca_spectrum.tsv")
        self.acceptance = self._read("acceptance.tsv")
        self.stage = str(self.budget["stage"].iloc[0]) if len(self.budget) else "posterior"

    def _read(self, name: str) -> pd.DataFrame:
        p = self.path / name
        return pd.read_csv(p, sep="\t") if p.is_file() else pd.DataFrame()

    def ordered(self, df: pd.DataFrame) -> pd.DataFrame:
        """`df` with a `link` column: 0 for the reference batch, then the chain order. Every figure
        here is drawn against that index rather than against the batch label, because two chains
        share only their first link and their labels diverge immediately after it."""
        if not len(df):
            return df
        rank = {lab: i for i, lab in enumerate(self.links)}
        out = df[df["batch"].isin(rank)].copy()
        out["link"] = out["batch"].map(rank)
        return out.sort_values("link")


def load_chains(dirs: Sequence[Path], labels: Optional[Sequence[str]] = None) -> List[ChainView]:
    if labels is not None and len(labels) != len(dirs):
        raise ValueError(f"--labels has {len(labels)} entries for {len(dirs)} chains")
    views = [ChainView(d, labels[i] if labels else None) for i, d in enumerate(dirs)]
    refs = {v.reference for v in views}
    if len(refs) > 1:
        raise ValueError(f"the chains start from different reference batches {sorted(refs)}: every "
                         f"quantity compared here is measured against that batch's design, so they "
                         f"are not on one scale")
    d_ref = {v.label: (int(v.budget["d_ref"].iloc[0]) if len(v.budget) else None) for v in views}
    if len({d for d in d_ref.values() if d}) > 1:
        raise ValueError(f"the chains report different reference parameter counts {d_ref}: they "
                         f"were compared against different designs")
    if len({v.stage for v in views}) > 1:
        log("WARN", "CHAINS", f"the chains measured their posterior link differently "
                              f"({sorted({v.stage for v in views})}); the curves are not on the "
                              f"same selectivity")
    for v in views:
        log("INFO", v.label, f"{len(v.links)} links {v.links} · reference {v.reference} · "
                             f"stage '{v.stage}' · {v.path}")
    return views


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #

def chains_narrowing(views: Sequence[ChainView], out: Path) -> List[Path]:
    """Left: how far each link sits from the reference design, in decades of joint volume over the
    reference design's WHOLE parameter set. Right: what share of that distance the chain measured
    instead of asserting.

    The left panel is the comparison the per-chain figures cannot make. `pca_free_directions`
    scores a chain out of however many parameters it kept, so a chain that froze nine of seventeen
    starts from a maximum of eight and a chain that froze eight starts from nine -- two different
    axes with the same name. Here the axis is one fixed design and a frozen parameter is priced
    (metrics.frozen_floor) rather than dropped, so the two are literally the same measurement.

    The right panel is the reviewer's question with a number on it. A chain can reach any total by
    freezing enough, and the fraction says how much of it survives if you refuse to grant the
    freezing: decades removed by the data, over decades removed in all. A flat curve near the
    bottom means the campaign is mostly a series of decisions; a curve that climbs means later
    links are earning their narrowing.
    """
    if not any(len(v.budget) for v in views):
        return []
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(min(5.60, TEXT_WIDTH), 2.45), layout="constrained")
    for vi, v in enumerate(views):
        b = v.ordered(v.budget)
        if not len(b):
            continue
        col = series_colours(CHAIN_HUES[vi % len(CHAIN_HUES)], 3)[2]
        x = b["link"].to_numpy(float)
        total = -b["log10_total"].to_numpy(float)
        decided = -(b["log10_decree_frozen"] + b["log10_decree_range"]).to_numpy(float)
        # Only the BAND between the two is filled -- that band is the measured part, the whole
        # quantity in dispute. Filling the decided part instead (from the axis up to the dashed
        # line) fills most of the panel, and with two chains the two fills overlap into a third
        # tone that means nothing.
        axes[0].fill_between(x, decided, total, color=col, alpha=0.28, lw=0, zorder=1 + vi)
        # The headline number rides in the LEGEND, not on the curve. Two chains that end at a
        # similar total -- the interesting case, and the one here -- put their end markers in the
        # same square centimetre, and any label anchored to them collides with the other chain's
        # curve whichever side it is offset to.
        axes[0].plot(x, total, "-o", color=col, lw=1.6, ms=4.0, mec="white", mew=0.5,
                     zorder=4 + vi,
                     label=f"{v.label}   ×{float(b['shrink_per_param'].iloc[-1]):.2f}/param")
        axes[0].plot(x, decided, "--", color=col, lw=1.0, zorder=4 + vi)
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(total > 0, (total - decided) / total, np.nan)
        axes[1].plot(x, share, "-o", color=col, lw=1.6, ms=4.0, mec="white", mew=0.5,
                     zorder=3 + vi, label=v.label)
    d_ref = int(next(v.budget["d_ref"].iloc[0] for v in views if len(v.budget)))
    ref = views[0].reference
    axes[0].set_ylabel(f"decades of volume removed\nfrom {ref}'s design ({d_ref} parameters)",
                       fontsize=8.5)
    axes[0].legend(loc="lower right", fontsize=7.5, handlelength=1.4, labelspacing=0.25)
    axes[1].set_ylabel("share removed by the data\n(rest was decided in the YAML)", fontsize=8.5)
    axes[1].set_ylim(0, 1.02)
    for ax in axes:
        ax.set_xlabel("link of the chain   (0 = reference design)", fontsize=8.5)
        ax.set_xticks(range(max(len(v.links) for v in views)))
        ax.tick_params(labelsize=8)
        tidy(ax, grid_axis="y")
    # The dashed/solid convention is spent on one panel only, so it is spelled out over that one
    # -- in the title, where no curve can ever run through it.
    axes[0].set_title("solid: total · dashed: decided in the YAML", fontsize=8, color="0.30")
    axes[1].set_title("the band at left, as a share of the total", fontsize=8, color="0.30")
    return [save(fig, Path(out) / "chains_narrowing.pdf")]


def chains_spectrum(views: Sequence[ChainView], out: Path) -> List[Path]:
    """Each chain's sloppy spectrum, first link and last, on a rank axis running 0 to 1.

    An eight-parameter chain and a nine-parameter one have no third direction in common, so their
    spectra cannot be laid over an integer index -- direction 3 of one is 3/7 of the way along its
    spectrum and 2/8 of the way along the other's. Normalising the rank is what makes the SHAPE
    comparable, which is the part of a sloppy spectrum that carries the meaning: how fast the
    variance falls from the sloppiest direction to the stiffest, and how far below the reference
    design the stiff end has been pushed.

    Solid is each chain's last link, pale is its first: the two together show how much of the fall
    the chain produced, rather than how much it inherited from the reference design.
    """
    fig, ax, _ = new_figure(3.55, 2.55)
    ax.axhline(1.0, color="0.55", lw=1.0, ls=(0, (4, 2)), zorder=1)
    seen, drawn = [], 0
    for vi, v in enumerate(views):
        if not len(v.spectrum):
            continue
        sub = v.spectrum[v.spectrum["stage"] == v.stage]
        if not len(sub) or "norm_rank" not in sub.columns:
            continue
        cols = series_colours(CHAIN_HUES[vi % len(CHAIN_HUES)], 3)
        for lab, col, lw, ls, z in ((v.links[0], cols[0], 1.2, (0, (3, 2)), 2),
                                    (v.links[-1], cols[2], 1.7, "-", 5)):
            g = sub[sub["batch"] == lab].sort_values("norm_rank")
            if not len(g):
                continue
            y = g["ratio"].to_numpy(float)
            seen += [float(np.nanmin(y)), float(np.nanmax(y))]
            ax.plot(g["norm_rank"].to_numpy(float), y, ls=ls, marker="o", color=col, lw=lw,
                    ms=3.2, mec="white", mew=0.4, zorder=z + vi,
                    label=f"{v.label} · {lab}" + (f" ({int(g['n_params'].iloc[0])}p)"))
            drawn += 1
    if not drawn:
        return []
    ax.set_yscale("log")
    ax.set_ylim(min(seen) * 0.72, max(1.0, max(seen)) * 1.55)
    ax.set_xlim(-0.04, 1.04)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("normalised rank   (0 = stiffest, 1 = sloppiest)", fontsize=8.5)
    ax.set_ylabel(f"variance left, relative\nto {views[0].reference}'s design", fontsize=8.5)
    ax.legend(loc="lower right", fontsize=7.5, handlelength=1.5, labelspacing=0.25)
    tidy(ax, grid_axis="y")
    return [save(fig, Path(out) / "chains_spectrum.pdf")]


def chains_acceptance(views: Sequence[ChainView], out: Path) -> List[Path]:
    """The campaign's own objective, per link: the share of each design that clears chi2_95% on
    every observable at once.

    Dimensionless and free of any parameter count, so it needs none of the normalisation the rest
    of this module is about -- which is exactly why it belongs here. It is the sanity check on the
    volume figures: a chain can remove decades of volume and be narrowing around the wrong region,
    and this is the curve that would show it (a yield that stops climbing while the volume keeps
    falling).
    """
    fig, ax, _ = new_figure(3.20, 2.35)
    drawn = 0
    for vi, v in enumerate(views):
        a = v.ordered(v.acceptance[v.acceptance["set"] == JOINT]) if len(v.acceptance) \
            else pd.DataFrame()
        if not len(a):
            continue
        col = series_colours(CHAIN_HUES[vi % len(CHAIN_HUES)], 3)[2]
        ax.plot(a["link"].to_numpy(float), a["frac_accept"].to_numpy(float), "-o", color=col,
                lw=1.6, ms=4.0, mec="white", mew=0.5, zorder=3 + vi, label=v.label)
        drawn += 1
    if not drawn:
        return []
    ax.set_ylim(0, 1.02)
    ax.set_xticks(range(max(len(v.links) for v in views)))
    ax.set_xlabel("link of the chain   (0 = reference design)", fontsize=8.5)
    ax.set_ylabel("share of the design accepted\non every observable", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=8, handlelength=1.4, labelspacing=0.25)
    tidy(ax, grid_axis="y")
    return [save(fig, Path(out) / "chains_acceptance.pdf")]


def chains_staircase(views: Sequence[ChainView], out: Path) -> List[Path]:
    """Which link froze which parameter -- the two designs' narrowing schedules side by side.

    The one panel that is about the DECISIONS rather than about their effect, and the one that
    makes the objection this module exists to answer legible without a table: a chain that removed
    nine parameters at its first link and a chain that removed them four and four over two links
    are two different claims, and every other figure here has to price them to tell them apart.
    """
    rows = [(v, v.manifest.get("frozen_at", {}) or {}) for v in views]
    ref_params = views[0].manifest.get("reference_params") or []
    ref_params = [p for p in ref_params if any(p in fr for _, fr in rows)]
    if not ref_params:
        return []
    n_links = max(len(v.links) for v in views)
    fig, ax, _ = new_figure(3.55, max(2.4, 0.24 * len(ref_params) + 1.0))
    for vi, (v, fr) in enumerate(rows):
        rank = {lab: i for i, lab in enumerate(v.links)}
        col = series_colours(CHAIN_HUES[vi % len(CHAIN_HUES)], 3)[2]
        off = (vi - (len(rows) - 1) / 2) * (0.7 / max(len(rows), 1))
        xs, ys = [], []
        for pi, p in enumerate(ref_params):
            k = rank.get(str(fr.get(p, "")))
            if k is None:
                continue
            xs.append(k)
            ys.append(pi + off)
        ax.plot(xs, ys, "s", ms=5.0, color=col, mec="white", mew=0.5, zorder=3 + vi,
                label=v.label, ls="none")
    ax.set_yticks(range(len(ref_params)))
    ax.set_yticklabels([param_label(p) for p in ref_params], fontsize=8)
    ax.set_ylim(len(ref_params) - 0.5, -0.5)
    ax.set_xticks(range(n_links))
    ax.set_xlim(0.4, n_links - 0.5)
    ax.set_xlabel("frozen at link", fontsize=8.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=len(rows), fontsize=8,
              handlelength=1.0, columnspacing=0.9)
    tidy(ax, grid_axis="x")
    return [save(fig, Path(out) / "chains_staircase.pdf")]


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #

def summary_table(views: Sequence[ChainView]) -> pd.DataFrame:
    """One row per (chain, link): the handful of columns a cross-chain claim is made from, all of
    them intensive or measured against the shared reference design."""
    keep = ["batch", "link", "n_explored", "n_frozen", "frozen_here", "log10_decree_frozen",
            "log10_decree_range", "log10_data", "log10_total", "log10_total_per_param",
            "shrink_per_param", "free_directions_total", "frac_free_total", "frac_free_explored",
            "frac_eff_rank", "sloppy_slope"]
    parts = []
    for v in views:
        b = v.ordered(v.budget)
        if not len(b):
            continue
        b = b.assign(chain=v.label, stage=v.stage)
        acc = v.acceptance[v.acceptance["set"] == JOINT][["batch", "frac_accept"]] \
            if len(v.acceptance) else pd.DataFrame(columns=["batch", "frac_accept"])
        b = b.merge(acc, on="batch", how="left")
        parts.append(b[["chain", "stage"] + [c for c in keep if c in b.columns] + ["frac_accept"]])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def run(dirs: Sequence[Path], out: Path, labels: Optional[Sequence[str]] = None) -> Dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    views = load_chains([Path(d) for d in dirs], labels)
    if len(views) < 2:
        raise ValueError("comparing chains needs at least two compare output directories")

    summary = summary_table(views)
    if len(summary):
        summary.to_csv(out / "chains_summary.tsv", sep="\t", index=False, float_format="%.6g")

    made: List[Path] = []
    made += chains_narrowing(views, out)
    made += chains_spectrum(views, out)
    made += chains_acceptance(views, out)
    made += chains_staircase(views, out)

    manifest = {
        "chains": [{"label": v.label, "path": str(v.path), "links": v.links,
                    "stage": v.stage} for v in views],
        "reference_batch": views[0].reference,
        "figures": [str(Path(p).relative_to(out)) for p in made],
        "tables": ["chains_summary.tsv"] if len(summary) else [],
    }
    (out / "chains_manifest.json").write_text(json.dumps(manifest, indent=2))
    log("DONE", "CHAINS", f"{len(made)} figure(s) -> {out}")
    return manifest
