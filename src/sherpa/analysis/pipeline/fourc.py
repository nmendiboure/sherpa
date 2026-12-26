"""Score a simulated 4C profile: the share of the contacts of the break on each chromosome, against the
measured one.

The measured strain has no donor. In both profiles the bins of the donor take the mean of their
neighbours, so that the contacts with the donor do not count.
"""

import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Grid4C:
    """The bins of the genome."""
    chrom: np.ndarray           # [bin] chromosome
    offset: np.ndarray          # [bin] its first bp on the chromosome
    bin_size: int
    dsb_chrom: int
    donor_bins: tuple[int, ...]

    @property
    def chroms(self) -> list[int]:
        return np.unique(self.chrom).tolist()


@dataclass(frozen=True)
class Measured4C:
    """A measured profile, brought to the bins of the genome."""
    hour: int
    row: int                    # its row in the profiles of a simulation
    shares: np.ndarray          # [chromosome]
    intra: float                # share of the chromosome of the break
    dropped: float              # share of its signal on sequences that the model does not have


def make_grid(bins_names: Sequence[str], bin_size: int, dsb_bin_id: int, donor_bins: Sequence[str]) -> Grid4C:
    """From bins_meta.yaml, where a bin is named "<chromosome>:<first bp>"."""
    chrom, offset = np.array([name.split(":") for name in bins_names], dtype=int).T
    return Grid4C(chrom=chrom, offset=offset, bin_size=bin_size, dsb_chrom=int(chrom[dsb_bin_id]),
                  donor_bins=tuple(list(bins_names).index(b) for b in donor_bins))


def _without_donor(profile: np.ndarray, grid: Grid4C, neighbours: int) -> np.ndarray:
    """Each bin of a donor takes the mean of the `neighbours` nearest bins on each side, on the same
    chromosome and outside the donors."""
    profile = np.asarray(profile, dtype=float)
    out = profile.copy()
    usable = np.setdiff1d(np.arange(len(out)), grid.donor_bins)
    for b in grid.donor_bins:
        near = usable[grid.chrom[usable] == grid.chrom[b]]
        out[b] = np.mean(profile[np.r_[near[near < b][-neighbours:], near[near > b][:neighbours]]])
    return out


def chromosome_shares(profile: np.ndarray, grid: Grid4C, neighbours: int
                      ) -> tuple[np.ndarray, float] | None:
    """(share of each chromosome, share of that of the break). None without any contact."""
    p = _without_donor(profile, grid, neighbours)
    total = p.sum()
    if not total > 0:
        return None
    p /= total
    shares = np.array([p[grid.chrom == c].sum() for c in grid.chroms])
    return shares, float(shares[grid.chroms.index(grid.dsb_chrom)])


def _to_grid(profile: pd.DataFrame, grid: Grid4C) -> tuple[np.ndarray, float]:
    """(contacts per bin of the model, share of the signal that falls outside of its chromosomes)."""
    index = {bin_: i for i, bin_ in enumerate(zip(grid.chrom.tolist(), grid.offset.tolist()))}
    contacts, dropped = np.zeros(len(grid.chrom)), 0.0
    for name, position, value in zip(profile["chr"].astype(str), profile["chr_bins"], profile.iloc[:, -1]):
        number = re.fullmatch(r"chr(\d+)", name)
        i = index.get((int(number[1]), int(position) // grid.bin_size * grid.bin_size)) if number else None
        if i is None:
            dropped += float(value)
        else:
            contacts[i] += float(value)
    return contacts, dropped / (contacts.sum() + dropped)


def measured_4c(profile: pd.DataFrame, grid: Grid4C, *, hour: int, row: int, neighbours: int) -> Measured4C:
    contacts, dropped = _to_grid(profile, grid)
    found = chromosome_shares(contacts, grid, neighbours)
    if found is None:
        raise ValueError("this 4C profile has no contact on the chromosomes of the model")
    return Measured4C(hour, row, *found, dropped)


def chi2_shares(simulated: np.ndarray, measured: np.ndarray, *, n_cells: int, cv: float,
                floor_frac: float) -> float:
    """Over the chromosomes. The measured profile comes without error bar: its error is taken as `cv`
    times the larger of the two shares, plus the sampling noise of n_cells cells and a floor."""
    floor = floor_frac * np.median(measured[measured > 0])
    noise = simulated * (1.0 - simulated) / n_cells
    sigma = np.sqrt(noise + (cv * np.maximum(simulated, measured)) ** 2 + floor ** 2)
    return float(np.sum(((simulated - measured) / sigma) ** 2))
