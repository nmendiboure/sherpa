"""How far a joint can pair: the 3' wall of a fragment, the 3' tail of a D-loop, the 5' bound
of a D-loop. Pure geometry of the filament against its donor, read by the events of
filament.py.

Homology is Rad51's rule throughout: an isolated mismatch is tolerated, a second one within
`mismatch_gap` nt of the previous ends the paired tract. Positions are filament nt, 0 at the
5' end, size - 1 at the 3' end.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right

import numpy as np

import sherpa.model.joints as jt


def set_wall(fragment: jt.Fragment, flt_bytes: bytes, size: int, donor_bytes: bytes,
             rdh54: list[int], rdh54_blocks_elongation: bool, mismatch_gap: int) -> None:
    """Fix the permanent 3' wall of a fresh fragment, once for its whole life.

    Everything that can stop Rad51 for good is known as soon as the seed is
    paired: the end of the filament or of the donor, the next Rdh54 of the
    cell's map (if rdh54_blocks_elongation), and the homology rule. None of
    them moves afterwards: the sequences and the Rdh54 map are fixed, and the
    resection front only moves 5' while elongation runs 3'. Only a neighbouring
    entity can stop the fragment earlier, and that is checked at each extension
    (Filament._extend_to_wall).

    Sets ``wall_end`` (last position the fragment can reach, = end if it
    cannot grow), ``wall_reason`` and ``mismatch_pos`` (the tolerated
    mismatches up to the wall, ascending).
    """
    frag_start = fragment.end + 1
    don_start = fragment.donor_end + 1

    # Whichever sequence runs out first.
    avail_flt = size - frag_start
    avail_don = len(donor_bytes) - don_start
    budget = min(avail_flt, avail_don)
    reason = (jt.EdgeReason.DONOR_END if avail_don <= avail_flt
              else jt.EdgeReason.FILAMENT_END)

    # Rdh54 sits in a Rad51-free gap: pairing cannot run through it.
    if rdh54_blocks_elongation:
        j = bisect_left(rdh54, frag_start)
        if j < len(rdh54) and rdh54[j] < frag_start + budget:
            budget = rdh54[j] - frag_start
            reason = jt.EdgeReason.RDH54

    # Homology rule, base by base: a scalar byte loop, since an off-target
    # tract stops after a few nt and only donor tracts run long.
    mismatches: list[int] = []
    for i in range(max(budget, 0)):
        q = frag_start + i
        if flt_bytes[q] != donor_bytes[don_start + i]:
            if mismatches and q - mismatches[-1] <= mismatch_gap:
                budget = i
                reason = jt.EdgeReason.MISMATCH
                break
            mismatches.append(q)

    fragment.wall_end = fragment.end + max(budget, 0)
    fragment.wall_reason = reason
    fragment.mismatch_pos = mismatches


def tail_3p(flt_bytes: bytes, size: int, end: int, donor_bytes: bytes, donor_end: int,
            mismatch_gap: int) -> int:
    """3' non-homologous tail of a joint whose heteroduplex ends at filament
    position `end`, paired with donor position `donor_end`: how much of the
    filament 3' of it could NOT pair with this donor in register, however far
    the pairing went. 0 when the homology reaches the 3' end of the filament.

    Rdh54 and neighbouring entities are ignored: they stop Rad51, not the
    homology. Called once per D-loop (not per fragment), on numpy slices.
    """
    q0 = end + 1
    d0 = donor_end + 1
    n = min(size - q0, len(donor_bytes) - d0)
    if n <= 0:
        return max(size - q0, 0)
    flt = np.frombuffer(flt_bytes, dtype=np.uint8, count=n, offset=q0)
    don = np.frombuffer(donor_bytes, dtype=np.uint8, count=n, offset=d0)
    mm = np.flatnonzero(flt != don)
    reach = n
    if mm.size > 1:
        close = np.flatnonzero(np.diff(mm) <= mismatch_gap)
        if close.size:
            reach = int(mm[close[0] + 1])
    return size - (q0 + reach)


def bound_5p(fragment: jt.Fragment, rdh54: list[int], dloops, resection_front: int
             ) -> tuple[int, str]:
    """Most 3' position that bounds, on the 5' side, the D-loop formed from `fragment`.

    Returns (dloop_start, roadblock_type). Considers:
      - Rdh54: the closest one at or 5' of fragment.end on the cell's map
      - 3' edge of any pre-existing D-loop (`dloops`, the live ones) sitting 5'
        of the fragment
      - donor sequence start (donor position 0)
      - resection front (nt 5' of it are still duplex)
      - filament start (position 0)
    Fragments in the swept interval are NOT obstacles: Rad54 disrupts them
    along its path (Filament.dloop_formation).
    """
    s = fragment.start
    donor_start = fragment.donor_start

    best_pos = -1
    best_start = 0
    best_type = "filament_0"

    i = bisect_right(rdh54, fragment.end) - 1
    if i >= 0:
        best_pos = rdh54[i]
        best_start = best_pos + 1
        best_type = "rdh54"

    dlp_end = max(
        (dlp.end for dlp in dloops.values() if dlp.end < s),
        default=None,
    )
    if dlp_end is not None and dlp_end > best_pos:
        best_pos = int(dlp_end)
        best_start = int(dlp_end) + 1
        best_type = "dloop"

    # Invading 5' past the donor's own start is impossible, so how much
    # donor lies 5' of the anchor is itself a floor.
    donor_floor = s - donor_start
    if donor_floor > best_start:
        best_pos = donor_floor - 1
        best_start = donor_floor
        best_type = "donor_0"

    # No heteroduplex 5' of the resection front: that tract is not ssDNA yet.
    if resection_front > best_start:
        best_pos = resection_front - 1
        best_start = resection_front
        best_type = "resection"

    return best_start, best_type
