"""One parameter set, as the engine reads it (from rates.Rates)."""

from typing import NamedTuple

import numpy as np


class Params(NamedTuple):
    # Fate of a fragment, by matched length: [n, 0] = p_off, [n, 1] = p_any
    frag_fates: np.ndarray
    # Fate of a D-loop
    koff2: np.ndarray        # reversal rate of a clean joint, by matched length (1/min)
    s_mm: float              # koff2 is multiplied by s_mm at each mismatch
    k_clip: float            # 1/min
    k_dext: float            # 1/min
    dt: float                # min
    # Lengths (nt)
    ksize: int
    spacing: int             # left free between two joints
    mm_gap: int              # two mismatches this close end the homology
    l_commit: int            # shortest D-loop
    l_flap: int              # a 3' tail this long must be clipped
    rdh54_blocks: bool       # Rdh54 also stops the growth of the fragments
