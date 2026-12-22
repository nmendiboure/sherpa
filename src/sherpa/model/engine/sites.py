"""Which places of the filament are free.

Site s is the k-mer that starts at nt s. A fragment can be born there if nothing covers it:
no fragment, no D-loop, no duplex that is not resected yet.
"""

from typing import NamedTuple

import numpy as np

from sherpa.model.engine.compiler import allocates, inline


class Sites(NamedTuple):
    # How many joints cover each site, 0 = free. A count, not a yes/no: the margins of two
    # neighbours overlap, and freeing one must not open what the other still covers.
    covers: np.ndarray
    n_free: np.ndarray       # [0]: how many sites are free
    front: np.ndarray        # [0]: resection front, nt 0 ... front - 1 are still duplex
    starts: np.ndarray       # [nt]: 1 where a fragment or a D-loop starts, the walls of growth


@allocates
def new_sites(size, params):
    n_sites = size - params.ksize + 1
    return Sites(covers=np.zeros(n_sites, np.int16), n_free=np.full(1, n_sites, np.int64),
                 front=np.zeros(1, np.int64), starts=np.zeros(size, np.uint8))


@inline
def cover(sites, left, right):
    """One more cover on the sites left ... right - 1."""
    for i in range(max(left, 0), min(right, len(sites.covers))):
        if sites.covers[i] == 0:
            sites.n_free[0] -= 1
        sites.covers[i] += 1


@inline
def uncover(sites, left, right):
    """One cover less on the sites left ... right - 1."""
    for i in range(max(left, 0), min(right, len(sites.covers))):
        sites.covers[i] -= 1
        if sites.covers[i] == 0:
            sites.n_free[0] += 1


# The sites a joint [start, end] covers: its own, `spacing` more on each side, and on the 5' side
# the ksize - 1 sites whose k-mer would run into it. This is what keeps joints from overlapping.

@inline
def first_covered(start, params):
    return start - (params.ksize - 1) - params.spacing


@inline
def end_covered(end, params):
    return end + params.spacing + 1


@inline
def cover_joint(sites, start, end, params):
    """A joint now lies on [start, end]."""
    sites.starts[start] = 1
    cover(sites, first_covered(start, params), end_covered(end, params))


@inline
def uncover_joint(sites, start, end, params):
    """The joint on [start, end] is gone."""
    sites.starts[start] = 0
    uncover(sites, first_covered(start, params), end_covered(end, params))


@inline
def lengthen_joint(sites, old_end, new_end, params):
    """A joint grew in 3', from old_end to new_end."""
    cover(sites, end_covered(old_end, params), end_covered(new_end, params))


@inline
def set_front(sites, front):
    """Place the resection front at the start of a cell, before any joint."""
    sites.front[0] = max(front, 0)
    cover(sites, 0, sites.front[0])


@inline
def advance_front(sites, front):
    """Resection moves 5', toward nt 0, and opens the sites it uncovers."""
    front = max(front, 0)
    if front < sites.front[0]:
        uncover(sites, front, sites.front[0])
        sites.front[0] = front
