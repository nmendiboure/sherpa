"""One cell, from the cut to the end of the search. Called by bridge.simulate."""

import numpy as np

from sherpa.model.engine import events as ev
from sherpa.model.engine import sites as st
from sherpa.model.engine.cell import new_cell
from sherpa.model.engine.compiler import compiled, inline
from sherpa.model.engine.contacts import look_from
from sherpa.model.engine.records import dump


@inline
def search(cell, inputs, params, records, count, t_start):
    """The loop over time. Returns False if the table of D-loops is full."""
    for t in range(t_start, params.n_steps):
        ev.resect(cell, params, t)
        ev.jump(cell, inputs, params, records, count, t)
        records.mobility[t] = cell.bin[0]
        ev.grow_fragments(cell, inputs, params, records, count, t)

        # Every draw is made on the state of the cell before any event of this step
        n_kon = ev.draw_n_kon(cell, params)
        ev.draw_fragment_fates(cell, params)
        ev.draw_dloop_fates(cell)

        ev.kon(cell, inputs, params, records, count, n_kon, t)
        if not ev.kdloop(cell, inputs, params, records, count, t):
            return False
        ev.koff1(cell, params, records, count, t)
        ev.dloop_events(cell, params, records, count, t)

        if (t + 1) % params.steps_per_dump == 0:
            dump(records, (t + 1) // params.steps_per_dump, cell.fragments, cell.dloops)
        if t >= count.t_stop:
            break
    return True


@compiled
def run_cell(seed, inputs, params, dloop_rows, records, counts):
    """Simulate one cell. Fills `dloop_rows`, `records` and `counts`; returns how many D-loops
    were formed, -1 if `dloop_rows` was too short (start again with a longer one).

    Same seed, same cell. The seed is set here: numba has its own random generator."""
    np.random.seed(seed)
    count = counts[0]
    count.t_stop = params.n_steps

    # No filament before the cut, so nothing happens until then
    t_cut = np.random.exponential(params.tau_cut)
    t_start = min(int(np.ceil(t_cut)), params.n_steps)
    cell = new_cell(inputs, params, dloop_rows, t_cut)
    st.set_front(cell.sites, ev.front_at(cell, params, t_start))
    look_from(inputs.contacts, params.dsb_bin, cell.weights)
    records.mobility[:t_start] = params.dsb_bin

    if not search(cell, inputs, params, records, count, t_start):
        return -1
    return cell.dloops.n[0]
