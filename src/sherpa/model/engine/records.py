"""What a cell leaves: its event counts, its curves, its dumps.

The curves hold the CHANGE at each step (+8, -8, ...); Tracker.summarize adds them up.
"""

from typing import NamedTuple

import numpy as np

from sherpa.model.engine import dloop as dl
from sherpa.model.engine import fragment as fr
from sherpa.model.engine.compiler import inline, struct

COUNTS = struct(
    ("n_kon", np.int64), ("n_kext", np.int64), ("n_koff1", np.int64), ("n_kdloop", np.int64),
    ("n_koff2", np.int64), ("n_kclip", np.int64), ("n_kdext", np.int64),
    ("t_stop", np.int64),        # step at which the search stops, n_steps if it never does
)


class Records(NamedTuple):
    # Curves, [step] or [donor, step]
    n_fragments: np.ndarray
    bp: np.ndarray               # nt paired, fragments and D-loops
    bp_off: np.ndarray           # fragments only, off-target
    bp_on: np.ndarray            # fragments only, on a donor
    donor_bp: np.ndarray         # fragments and D-loops
    donor_dlc: np.ndarray        # D-loops only
    mobility: np.ndarray         # bin where the filament is (not a change)
    # One row per dump; the dump 0, before the first step, stays empty
    contacts: np.ndarray         # nt paired with each bin
    contacts_dloops: np.ndarray
    occupancy: np.ndarray        # state of each nt of the filament, see dump


@inline
def track_fragment(records, t, donor, bp):
    """The fragments gain `bp` nt (lose them if < 0)."""
    records.bp[t] += bp
    if donor >= 0:
        records.donor_bp[donor, t] += bp
        records.bp_on[t] += bp
    else:
        records.bp_off[t] += bp


@inline
def track_dloop(records, t, donor, bp):
    """The D-loops gain `bp` nt (lose them if < 0)."""
    records.bp[t] += bp
    if donor >= 0:
        records.donor_bp[donor, t] += bp
        records.donor_dlc[donor, t] += bp


@inline
def dump(records, i, fragments, dloops):
    """Write the dump number i. Occupancy: 0 free, 1 fragment off-target, 2 fragment on a donor,
    3 D-loop off-target, 4 D-loop on a donor."""
    for k in range(fragments.live.n[0]):
        s = fragments.live.keys[k]
        f = fragments.rows[s]
        for q in range(s, f.end + 1):
            records.occupancy[i, q] = 2 if f.donor >= 0 else 1
        records.contacts[i, f.bin] += fr.length(s, f)
    for k in range(dloops.live.n[0]):
        d = dloops.rows[dloops.live.keys[k]]
        for q in range(d.start, d.end + 1):
            records.occupancy[i, q] = 4 if d.donor >= 0 else 3
        records.contacts[i, d.bin] += dl.length(d)
        records.contacts_dloops[i, d.bin] += dl.length(d)
