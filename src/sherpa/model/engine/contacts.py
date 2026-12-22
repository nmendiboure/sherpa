"""The Hi-C map: which bins the filament touches from where it stands."""

from typing import NamedTuple

import numpy as np

from sherpa.model.engine.compiler import inline


class Contacts(NamedTuple):
    """Shared by every cell, never modified."""
    hic: np.ndarray          # [from, to]
    n_pairs: np.ndarray      # pairs of each bin, as floats
    landing: np.ndarray      # the bins a jump may land on


@inline
def look_from(contacts, bin_, weights):
    """Fill `weights` with the cumulated weight of the bins seen from `bin_`: contact x number of
    pairs. pick_bin then draws in it."""
    total = 0.0
    for b in range(len(weights)):
        total += contacts.hic[bin_, b] * contacts.n_pairs[b]
        weights[b] = total


@inline
def pick_bin(weights):
    """A bin at random, by weight. side="right" skips those of zero weight."""
    return np.searchsorted(weights, np.random.random() * weights[-1], side="right")
