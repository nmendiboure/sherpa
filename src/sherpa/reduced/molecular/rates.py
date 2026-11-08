"""What the classic Filament says about one fragment: seed size and koff1 by matched length."""

import numpy as np

from sherpa.reduced.params.registry import Registry

_REF = Registry().ref
K = 8                           # seed size, the walls and qmap caches are built for it
ADJ = _REF["koff1_adj"]
FOOT = K + 1                    # a kon needs this many open sites


def triplets(m):
    return np.maximum(0, (m - K + 2) // 3)


def adj(m, clip):
    # koff1 of a fragment of matched length m, in units of r_off1. It stops decreasing past clip nt
    return ADJ ** np.minimum(triplets(m), triplets(clip))
