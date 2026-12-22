"""Cells that hold several D-loops at the same time, counted from the D-loops table."""

import numpy as np

MI_CLASSES = ("ontarget", "offtarget", "mixed")


def multi_invasions(cell, t_creation, period, ontarget_flags, n_dumps: int,
                    dump_every: float) -> dict:
    """Multi-invasions (MI): cells holding >= 2 D-loops at the same time, rebuilt from the D-loop
    records alone (no hot-loop cost). A joint lives on [t_creation, t_creation + period), times in
    seconds; one that reaches the end of the simulation counts in the last dump. Each MI stretch
    is classed by what the cell holds: 'on-target' (every joint on a donor), 'off-target' (every
    joint off the donors, 'H'), 'mixed' (some of each).

    Returns:
      n_mi, n_mi_ontarget, n_mi_offtarget, n_mi_mixed  (n_dumps,) cells in MI at each dump
                                                    (classes sum to n_mi)
      cells_ever_mi[_ontarget|_offtarget|_mixed]       cells that were ever in that state
      n_episodes                                    entries into MI (1 -> 2 joints)
      time_in_mi                                    seconds spent in MI, summed over the cells
      max_concurrent                                most joints one cell held at once

    All but the n_mi curves are exact to a step dt. A sweep over the joints' start/end events,
    sorted by cell then time: O(n_dloops log n_dloops) and no cells x steps matrix, so it scales
    to the tens-of-millions-of-joints sims."""
    cell = np.asarray(cell, dtype=np.int64)
    start = np.asarray(t_creation, dtype=float)
    end = start + np.asarray(period, dtype=float)
    ontarget = np.asarray(ontarget_flags, dtype=bool)
    keep = end > start
    cell, start, end, ontarget = cell[keep], start[keep], end[keep], ontarget[keep]
    horizon = (n_dumps - 1) * dump_every

    zeros = np.zeros(n_dumps, dtype=np.int32)
    out = {"n_mi": zeros, **{f"n_mi_{c}": zeros for c in MI_CLASSES},
           "cells_ever_mi": 0, **{f"cells_ever_mi_{c}": 0 for c in MI_CLASSES},
           "n_episodes": 0, "time_in_mi": 0.0, "max_concurrent": int(cell.size > 0)}
    if cell.size < 2:
        return out

    # +1 at each start, -1 at each end; a joint that ends at t is gone before one that starts at t
    t = np.concatenate([start, end])
    c = np.concatenate([cell, cell])
    step = np.concatenate([np.ones(cell.size, np.int64), -np.ones(cell.size, np.int64)])
    is_ontarget = np.concatenate([ontarget, ontarget])
    order = np.lexsort((step, t, c))
    t, c, step, is_ontarget = t[order], c[order], step[order], is_ontarget[order]
    # every cell's events net to 0, so one running sum over the cell-sorted events is per-cell
    n_ontarget = np.cumsum(np.where(is_ontarget, step, 0))
    n_offtarget = np.cumsum(np.where(is_ontarget, 0, step))
    n = n_ontarget + n_offtarget

    # the state after event i holds until event i+1 of the same cell; keep the non-empty stretches
    seg = (c[:-1] == c[1:]) & (t[1:] > t[:-1])
    s0, s1, sc = t[:-1][seg], t[1:][seg], c[:-1][seg]
    sn, sh, se = n[:-1][seg], n_ontarget[:-1][seg], n_offtarget[:-1][seg]
    in_mi = sn >= 2
    klass = {"ontarget": in_mi & (se == 0), "offtarget": in_mi & (sh == 0), "mixed": in_mi & (sh > 0) & (se > 0)}

    # the first dump at or after each start, and at or after each end
    dump0 = np.ceil(s0 / dump_every).astype(np.int64)
    dump1 = np.where(s1 >= horizon, n_dumps, np.ceil(s1 / dump_every)).astype(np.int64)

    def occupancy(mask):
        diff = (np.bincount(dump0[mask], minlength=n_dumps + 1)
                - np.bincount(dump1[mask], minlength=n_dumps + 1))
        return np.cumsum(diff)[:n_dumps].astype(np.int32)

    out["n_mi"] = occupancy(in_mi)
    for k, m in klass.items():
        out[f"n_mi_{k}"] = occupancy(m)
        out[f"cells_ever_mi_{k}"] = int(np.unique(sc[m]).size)
    out["cells_ever_mi"] = int(np.unique(sc[in_mi]).size)
    # a new episode: an MI stretch not continuing one of the same cell that ended where it starts
    cont = np.zeros(in_mi.size, dtype=bool)
    cont[1:] = in_mi[:-1] & (sc[1:] == sc[:-1]) & (s0[1:] == s1[:-1])
    out["n_episodes"] = int((in_mi & ~cont).sum())
    out["time_in_mi"] = float((s1 - s0)[in_mi].sum())
    out["max_concurrent"] = int(n.max())
    return out
