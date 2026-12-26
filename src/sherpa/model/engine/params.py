"""One parameter set, as the engine reads it. Built by make_params (model/rates.py).

k_X is a rate (1/min), p_X the probability of the event during one step. Times are in steps.
"""

from typing import NamedTuple

import numpy as np


class Params(NamedTuple):
    # Fate of a fragment, by matched length: [n, 0] = p_off, [n, 1] = p_any
    frag_fates: np.ndarray
    p_frag_max: float        # the largest p_any of the table
    # Fate of a D-loop
    koff2: np.ndarray        # reversal rate of a clean joint, by matched length (1/min)
    s_mm: float              # koff2 is multiplied by s_mm at each mismatch
    k_clip: float
    k_dext: float
    dt: float                # min
    # Lengths (nt)
    ksize: int
    spacing: int             # left free between two joints
    mm_gap: int              # two mismatches this close end the homology
    l_commit: int            # shortest D-loop
    l_flap: int              # a 3' tail this long must be clipped
    rdh54_blocks: bool       # Rdh54 also stops the growth of the fragments
    # Life of the cell
    n_steps: int
    steps_per_dump: int      # a dump every that many steps
    tau_cut: float           # mean time of the cut
    resected: float          # nt resected per step
    rdh54_mean: float        # Rdh54 per filament, on average
    p_on: float              # per free slot
    p_stop: float            # end of the search, once a D-loop is extended
    # Mobility
    dsb_bin: int
    k_jump1_max: float       # leaving the DSB bin, once fully open
    tau_open: float          # time to half opening
    p_jump2: float           # coming back
    drop_frags: bool         # a jump loses the fragments
    drop_dloops: bool        # a jump loses the D-loops
    anchor: bool             # no jump while there is a D-loop
