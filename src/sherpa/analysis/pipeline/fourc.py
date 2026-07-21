"""Distance-to-WT for the 4C channel: one chi^2 per timepoint, on the per-chromosome
contact split.

The 4C profile is a genome-wide contact distribution of the filament, averaged over cells
at a fixed timepoint. The experimental curves are donorless (probe placed 0-7 kb left of the
DSB), pooled over oligos, binned at 1 kb; the simulated profile lives on the model's own bin
grid (5 kb). We bring them onto ONE grid, make the model "look donorless" by neutralising the
donor bin in BOTH profiles, drop the sequences the model does not carry (mitochondrion, 2-micron,
artificial dsDNA/ssDNA cut-site constructs), renormalise, and compare the 16 per-chromosome
contact fractions.

The distance is a RELATIVE-error chi^2: sigma scales with each chromosome's own magnitude, so a
chromosome the model happens to miss (e.g. the strain-specific chr15 trans hotspot, which the
model cannot produce) contributes a bounded ~ (1/cv)^2 residual rather than swamping the sum.
The score therefore stays a chi^2 that folds into the joint acceptance, while no single
chromosome dominates it.

The intra fraction (contacts on the DSB chromosome / all contacts) is carried alongside as the
interpretable summary: it is the direct handle on the mobility parameters (tau_open, r_jump1,
r_jump2), which the whole 16-vector distance also constrains but the fraction reads off directly.

2h and 4h are SEPARATE experiments, scored separately, never combined -- exactly like DLC/DLE.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Experimental "chr5" -> model chromosome id 5. Anything not matching (mitochondrion, 2_micron,
# chr_artificial_dsDNA/ssDNA) is a sequence the model does not carry and is dropped before
# renormalising, so it never enters the denominator of the contact fractions.
_EXP_CHR = re.compile(r"^chr(\d+)$")


@dataclass(frozen=True)
class Grid4C:
    """Batch-invariant 4C geometry, parsed ONCE from bins_meta.yaml (same genome / DSB / donor for
    every sim in a batch). Threaded read-only through the per-sim reduce."""
    bins_names: Tuple[str, ...]
    bin_size: int
    chrom_of_bin: np.ndarray        # int chromosome id per bin (parsed from "5:115000" -> 5)
    offset_of_bin: np.ndarray       # int bp offset per bin
    chroms: Tuple[int, ...]         # ordered distinct model chromosomes (1..16)
    intra_mask: np.ndarray          # bool: bins on the DSB (intra) chromosome
    donor_idxs: Tuple[int, ...]     # bins neutralised in BOTH profiles (donor/LYS2 region)


@dataclass(frozen=True)
class Exp4C:
    """One prepared experimental timepoint: the same reductions the sim goes through, done once."""
    perchrom: np.ndarray            # 16-vec, renormalised contact fraction per chromosome
    intra: float                    # intra (DSB-chromosome) fraction
    aligned: np.ndarray             # n_bins profile (neutralised + renormalised), for the overlay figure
    dropped_mass: float             # fraction of experimental signal on non-model sequences (reported)


# --------------------------------------------------------------------------- #
# Grid construction (once per batch, from bins_meta)
# --------------------------------------------------------------------------- #

def build_grid(bins_names: Sequence[str], bin_size: int, dsb_bin_id: int,
               donor_bins_names: Sequence[str], *, donor_neighbours: int = 3) -> Grid4C:
    """Parse bins_meta into the arrays every 4C comparison needs.

    intra = the WHOLE chromosome that carries the DSB, derived from dsb_bin_id. This is the
    standard cis/trans (intra/inter) split of a viewpoint and matches how the experimental profile
    is read (the DSB chromosome's total contact fraction). It is derived from dsb_bin_id ON PURPOSE
    rather than from bins_meta's intra_bins_id/cis_bins_id, so the same code works on pre- and
    post- intra/inter-refactor archives (the old batches store a +/-50 kb 'cis_bins_id' window,
    which is a narrower, non-comparable definition).

    donor_bins_names are the bins_meta 'donor_<name>_bins' entries (e.g. ['2:470000']); we resolve
    them to indices so the same neutralisation is applied to sim and experiment.
    """
    names = [str(n) for n in bins_names]
    chrom = np.empty(len(names), dtype=int)
    offset = np.empty(len(names), dtype=int)
    for i, nm in enumerate(names):
        c, o = nm.split(":")
        chrom[i] = int(c)
        offset[i] = int(o)
    chroms = tuple(sorted(set(int(c) for c in chrom)))
    dsb_chrom = int(chrom[int(dsb_bin_id)])
    intra_mask = (chrom == dsb_chrom)
    index = {nm: i for i, nm in enumerate(names)}
    donor_idxs = tuple(index[str(b)] for b in donor_bins_names if str(b) in index)
    return Grid4C(bins_names=tuple(names), bin_size=int(bin_size), chrom_of_bin=chrom,
                  offset_of_bin=offset, chroms=chroms, intra_mask=intra_mask, donor_idxs=donor_idxs)


# --------------------------------------------------------------------------- #
# Shared reductions (applied identically to sim and experiment)
# --------------------------------------------------------------------------- #

def _neutralise(profile: np.ndarray, grid: Grid4C, k: int = 3) -> np.ndarray:
    """Replace each donor bin by the mean of its k nearest neighbours ON THE SAME CHROMOSOME
    (skipping other donor bins), so the ectopic donor peak (sim) and the masked-to-zero donor
    region (experiment, 'noly') both become the local donorless baseline. Symmetric on both sides;
    the window shrinks at a chromosome edge."""
    if not grid.donor_idxs:
        return profile
    p = np.array(profile, dtype=float, copy=True)
    donor = set(grid.donor_idxs)
    n = len(p)
    for idx in grid.donor_idxs:
        c = grid.chrom_of_bin[idx]
        vals = []
        for step in (-1, 1):
            j, taken = idx + step, 0
            while 0 <= j < n and taken < k and grid.chrom_of_bin[j] == c:
                if j not in donor:
                    vals.append(profile[j])
                    taken += 1
                j += step
        if vals:
            p[idx] = float(np.mean(vals))
    return p


def _perchrom_intra(profile: np.ndarray, grid: Grid4C, k: int = 3
                    ) -> Optional[Tuple[np.ndarray, float]]:
    """Neutralise donor -> renormalise -> collapse to (per-chromosome fractions, intra fraction).
    None when the profile is empty (a sim with no contacts in the window)."""
    p = _neutralise(profile, grid, k=k)
    tot = float(p.sum())
    if not np.isfinite(tot) or tot <= 0.0:
        return None
    p = p / tot
    perc = np.array([p[grid.chrom_of_bin == c].sum() for c in grid.chroms], dtype=float)
    intra = float(p[grid.intra_mask].sum())
    return perc, intra


def perchrom_intra(profile: np.ndarray, grid: Grid4C, k: int = 3
                   ) -> Optional[Tuple[np.ndarray, float]]:
    """Public wrapper: one profile (a fixed timepoint) -> (16 per-chromosome fractions, intra
    fraction), through the same neutralise/renormalise path as scoring. For figures/inspection."""
    return _perchrom_intra(np.asarray(profile, dtype=float), grid, k=k)


def align_exp(exp_df: pd.DataFrame, grid: Grid4C) -> Tuple[np.ndarray, float]:
    """Rebin the 1 kb experimental profile onto the model's (5 kb) grid: never upsample the model.
    Experimental bins are floored to the model bin edge and summed; sequences absent from the model
    are dropped. Returns (n_bins vector, dropped_mass = fraction of signal on dropped sequences)."""
    val_col = exp_df.columns[-1]
    lookup = {(int(c), int(o)): i for i, (c, o) in enumerate(zip(grid.chrom_of_bin, grid.offset_of_bin))}
    vec = np.zeros(len(grid.bins_names), dtype=float)
    dropped = 0.0
    for chrom_raw, pos, freq in zip(exp_df["chr"].astype(str), exp_df["chr_bins"], exp_df[val_col]):
        f = float(freq)
        m = _EXP_CHR.match(chrom_raw)
        if m is None:
            dropped += f
            continue
        c = int(m.group(1))
        o = (int(pos) // grid.bin_size) * grid.bin_size
        i = lookup.get((c, o))
        if i is None:
            dropped += f          # position beyond the model chromosome length
            continue
        vec[i] += f
    total = float(vec.sum() + dropped)
    return vec, (dropped / total if total > 0 else 0.0)


def prepare_exp(exp_df: pd.DataFrame, grid: Grid4C, *, donor_neighbours: int = 3) -> Exp4C:
    """One experimental timepoint, reduced through the SAME path the sim takes."""
    aligned, dropped = align_exp(exp_df, grid)
    pc = _perchrom_intra(aligned, grid, k=donor_neighbours)
    if pc is None:
        raise ValueError("experimental 4C profile is empty after aligning to the model grid")
    perc, intra = pc
    p = _neutralise(aligned, grid, k=donor_neighbours)
    p = p / p.sum()
    return Exp4C(perchrom=perc, intra=intra, aligned=p, dropped_mass=dropped)


# --------------------------------------------------------------------------- #
# Distance + acceptance
# --------------------------------------------------------------------------- #

def chi2_perchrom(sim: np.ndarray, exp: np.ndarray, *, n_cells: int = 0,
                  cv: float = 0.25, floor_frac: float = 0.05) -> float:
    """Relative-error chi^2 over the 16 per-chromosome contact fractions.

    sigma_j = sqrt( sim_binomial/n_cells  +  (cv * max(sim_j, exp_j))^2  +  floor^2 ):
      - the (cv * magnitude) term is the assumed inter-oligo error (no replicate SD is provided);
        scaling by max(sim, exp) bounds the residual of a chromosome one side empties (chr15) to
        ~ 1/cv, so it stays visible without dominating the sum;
      - the binomial term is the sim's own sampling error over n_cells (mildly conservative);
      - floor is a small absolute guard (frac of the median non-zero exp fraction) so a near-empty
        chromosome cannot blow up the ratio.
    A model that is right scores ~ n_chromosomes, so the acceptance is analytic (`acceptance`).
    """
    sim = np.asarray(sim, dtype=float)
    exp = np.asarray(exp, dtype=float)
    scale = np.maximum(sim, exp)
    pos = exp[exp > 0]
    floor = float(floor_frac) * float(np.median(pos)) if pos.size else 0.0
    binom = sim * (1.0 - sim) / int(n_cells) if int(n_cells) > 0 else 0.0
    sigma = np.sqrt(binom + (float(cv) * scale) ** 2 + floor ** 2)
    sigma = np.where(sigma > 0, sigma, np.inf)
    return float(np.sum(((sim - exp) / sigma) ** 2))


def acceptance(dof: int, *, quantile: float = 0.95) -> float:
    """The chi^2 a correct model stays under with probability `quantile`. One dof per scored
    chromosome. Depends on the experiment (its chromosome count) alone."""
    from scipy.stats import chi2
    return float(chi2.ppf(float(quantile), int(dof)))


def score_row(sim_profile_row: np.ndarray, grid: Grid4C, exp: Exp4C, *, n_cells: int = 0,
              cv: float = 0.25, floor_frac: float = 0.05, donor_neighbours: int = 3
              ) -> Tuple[float, float]:
    """One simulated 4C profile row (a fixed timepoint) vs a prepared experimental timepoint ->
    (chi^2 over the 16 per-chromosome fractions, intra fraction). inf/nan when the sim window is
    empty."""
    pc = _perchrom_intra(np.asarray(sim_profile_row, dtype=float), grid, k=donor_neighbours)
    if pc is None:
        return float("inf"), float("nan")
    perc, intra = pc
    d = chi2_perchrom(perc, exp.perchrom, n_cells=n_cells, cv=cv, floor_frac=floor_frac)
    return d, intra
