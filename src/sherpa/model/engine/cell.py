"""The state of one cell, and what all the cells share."""

from typing import NamedTuple

import numpy as np

from sherpa.model.engine import dloop as dl
from sherpa.model.engine import fragment as fr
from sherpa.model.engine import sites as st
from sherpa.model.engine.compiler import allocates
from sherpa.model.engine.contacts import Contacts
from sherpa.model.engine.genome import Sequences
from sherpa.model.engine.pairs import Pairs


class Inputs(NamedTuple):
    """Shared by every cell of a run, never modified."""
    seqs: Sequences
    pairs: Pairs
    contacts: Contacts


class Draws(NamedTuple):
    """The fragments drawn at this step: who falls off, who becomes a D-loop."""
    candidates: np.ndarray
    koff1: np.ndarray
    kdloop: np.ndarray
    n_koff1: np.ndarray          # [0]
    n_kdloop: np.ndarray         # [0]


class Cell(NamedTuple):
    fragments: fr.Fragments
    dloops: dl.Dloops
    sites: st.Sites
    rdh54: np.ndarray            # where its Rdh54 sit, sorted, fixed for its whole life
    bin: np.ndarray              # [0]: the Hi-C bin where the filament is
    weights: np.ndarray          # the bins seen from there (contacts.look_from)
    draws: Draws
    t_cut: float                 # when the DSB is cut, in steps


@allocates
def new_cell(inputs, params, dloop_rows, t_cut):
    """A filament with nothing on it, at the DSB, its Rdh54 in place."""
    size = len(inputs.seqs.filament)
    n_rdh54 = np.random.poisson(params.rdh54_mean)
    return Cell(
        fragments=fr.new_fragments(size), dloops=dl.new_dloops(dloop_rows),
        sites=st.new_sites(size, params),
        rdh54=np.sort(np.random.randint(0, size, n_rdh54)),
        bin=np.full(1, params.dsb_bin, np.int64), weights=np.empty(len(inputs.contacts.n_pairs)),
        draws=Draws(np.empty(size, np.int32), np.empty(size, np.int32), np.empty(size, np.int32),
                    np.zeros(1, np.int64), np.zeros(1, np.int64)),
        t_cut=t_cut)
