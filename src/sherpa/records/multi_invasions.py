"""Cells that hold several D-loops at the same time, counted from the D-loops table."""

import numpy as np

MI_CLASSES = ("ontarget", "offtarget", "mixed")


def multi_invasions(cell, t_creation, period, ontarget_flags, n_dumps: int, dump_every: float) -> dict:
    """The multi-invasions (MI): the times a cell holds at least two D-loops. One line per D-loop: its
    cell, when it forms and how long it lasts (s), and whether it is on a donor. An MI is `ontarget` or
    `offtarget` when all its D-loops are, else `mixed`.

      n_mi, n_mi_<class>                       cells in MI at each dump
      cells_ever_mi, cells_ever_mi_<class>     cells that were in MI at least once
      n_episodes                               times a cell goes from one D-loop to two
      time_in_mi                               s, summed over the cells
      max_concurrent                           the most D-loops held by one cell
    """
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

    # The events, cell by cell and in time: +1 when a D-loop forms, -1 when it ends (first, at equal times)
    t = np.concatenate([start, end])
    c = np.concatenate([cell, cell])
    step = np.concatenate([np.ones(cell.size, np.int64), -np.ones(cell.size, np.int64)])
    is_ontarget = np.concatenate([ontarget, ontarget])
    order = np.lexsort((step, t, c))
    t, c, step, is_ontarget = t[order], c[order], step[order], is_ontarget[order]
    # D-loops held after each event. The events of a cell sum to 0: the next cell starts from 0.
    n_ontarget = np.cumsum(np.where(is_ontarget, step, 0))
    n_offtarget = np.cumsum(np.where(is_ontarget, 0, step))
    n = n_ontarget + n_offtarget

    # The intervals between two events of a cell: from t0 to t1, it holds the same D-loops
    kept = np.flatnonzero((c[:-1] == c[1:]) & (t[1:] > t[:-1]))
    t0, t1, held_by = t[kept], t[kept + 1], c[kept]
    has_on, has_off = n_ontarget[kept] > 0, n_offtarget[kept] > 0
    in_mi = n[kept] >= 2
    classes = {"ontarget": in_mi & ~has_off, "offtarget": in_mi & ~has_on, "mixed": in_mi & has_on & has_off}

    # An interval covers the dumps from dump0 to dump1 - 1; one that lasts to the end covers the last
    dump0 = np.ceil(t0 / dump_every).astype(np.int64)
    dump1 = np.where(t1 >= horizon, n_dumps, np.ceil(t1 / dump_every)).astype(np.int64)

    def cells_at_each_dump(mask):
        starts, ends = (np.bincount(d[mask], minlength=n_dumps + 1) for d in (dump0, dump1))
        return np.cumsum(starts - ends)[:n_dumps].astype(np.int32)

    out["n_mi"] = cells_at_each_dump(in_mi)
    for name, mask in classes.items():
        out[f"n_mi_{name}"] = cells_at_each_dump(mask)
        out[f"cells_ever_mi_{name}"] = int(np.unique(held_by[mask]).size)
    out["cells_ever_mi"] = int(np.unique(held_by[in_mi]).size)
    goes_on = np.zeros(in_mi.size, dtype=bool)          # the interval before was already in MI
    goes_on[1:] = in_mi[:-1] & (held_by[1:] == held_by[:-1]) & (t0[1:] == t1[:-1])
    out["n_episodes"] = int((in_mi & ~goes_on).sum())
    out["time_in_mi"] = float((t1 - t0)[in_mi].sum())
    out["max_concurrent"] = int(n.max())
    return out
