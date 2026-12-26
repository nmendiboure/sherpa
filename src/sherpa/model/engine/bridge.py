"""How Python calls the engine. Ordinary Python, not compiled.

    Inputs    what the cells share      model/inputs.py, once per run
    Params    one parameter set         model/rates.py, once per set
    simulate  runs one cell, returns its records (read by model/tracker.py)
"""

import numpy as np

from sherpa.model.engine.cell import Inputs
from sherpa.model.engine.dloop import DLOOP
from sherpa.model.engine.loop import run_cell
from sherpa.model.engine.params import Params
from sherpa.model.engine.records import COUNTS, Records

DLOOP_ROWS = 256                 # room for the D-loops of a cell, more if it is not enough


def new_records(inputs: Inputs, params: Params, n_donors: int) -> Records:
    n_steps, n_dumps = params.n_steps, params.n_steps // params.steps_per_dump + 1
    n_bins, size = len(inputs.contacts.n_pairs), len(inputs.seqs.filament)
    return Records(
        n_fragments=np.zeros(n_steps, np.int16),
        bp=np.zeros(n_steps, np.int16),
        bp_off=np.zeros(n_steps, np.int16),
        bp_on=np.zeros(n_steps, np.int16),
        donor_bp=np.zeros((n_donors, n_steps), np.int16),
        donor_dlc=np.zeros((n_donors, n_steps), np.int16),
        mobility=np.zeros(n_steps, np.uint16),
        contacts=np.zeros((n_dumps, n_bins), np.uint16),
        contacts_dloops=np.zeros((n_dumps, n_bins), np.uint16),
        occupancy=np.zeros((n_dumps, size), np.uint8))


def simulate(seed: int, inputs: Inputs, params: Params, n_donors: int):
    """Run one cell. Returns its Records, its counts (COUNTS) and its D-loops (rows of DLOOP)."""
    room = DLOOP_ROWS
    while True:
        records = new_records(inputs, params, n_donors)
        dloops, counts = np.zeros(room, DLOOP), np.zeros(1, COUNTS)
        n_dloops = run_cell(seed, inputs, params, dloops, records, counts)
        if n_dloops >= 0:
            return records, counts[0], dloops[:n_dloops]
        room *= 8                # same seed, so the same cell, with more room


def warm_up(inputs: Inputs) -> None:
    """Compile run_cell, or read it from the disk, on a cell of zero steps. Done before the
    workers are forked, so that they all inherit it.

    Only the types matter to numba, not the values: every number here is 0."""
    numbers = {name: kind() for name, kind in Params.__annotations__.items()
               if kind is not np.ndarray}
    params = Params(frag_fates=np.zeros((1, 2)), koff2=np.zeros(1),
                    **{**numbers, "steps_per_dump": 1})
    simulate(0, inputs, params, n_donors=1)
