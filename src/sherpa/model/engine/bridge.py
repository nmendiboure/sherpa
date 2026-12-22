"""Between the Python objects of a run and the arrays of the engine. Ordinary Python.

    to_inputs    genome, Hi-C, pairs     once per run
    to_params    rates and lengths       once per cell, almost free
    simulate     runs one cell and fills its Tracker
"""

import numpy as np

from sherpa.model.engine.cell import Inputs
from sherpa.model.engine.contacts import Contacts
from sherpa.model.engine.dloop import DLOOP
from sherpa.model.engine.genome import Sequences
from sherpa.model.engine.loop import run_cell
from sherpa.model.engine.pairs import Pairs
from sherpa.model.engine.params import Params
from sherpa.model.engine.records import COUNTS, Records

DLOOP_ROWS = 256                 # room for the D-loops of a cell, more if it is not enough


# --- Inputs ---------------------------------------------------------------------------------

def to_pairs(table, genome) -> Pairs:
    # The locus of a pair is on the chromosome of its bin, on the strand of the pair.
    bin_chr = [int(name.split(":")[0]) for name in genome.bins_names]
    rows = np.array([[genome.seq_row.get((c, strand), -1) for strand in (0, 1)] for c in bin_chr],
                    np.int16)
    pair_bin = np.repeat(np.arange(len(bin_chr)), np.diff(table.bin_ptr))
    return Pairs(site=table.site, pos=table.pos, seq=rows[pair_bin, table.strand],
                 donor=table.donor, bin_ptr=table.bin_ptr)


def to_inputs(filament, genome) -> Inputs:
    """`filament`: the template of the run, its donors already bound."""
    table = filament.pairs
    return Inputs(
        # np.array: a copy that may be written. A read-only array is another type for numba, and
        # loses this status on its way to a worker that is not forked: it would compile again.
        seqs=Sequences(filament=np.array(bytearray(filament.sequence.encode()), np.uint8),
                       bases=genome.bases, offset=genome.offset),
        pairs=to_pairs(table, genome),
        contacts=Contacts(hic=filament.hicmap, n_pairs=table.bin_pairs,
                          landing=np.setdiff1d(np.arange(len(genome.bins_names)),
                                               np.array(genome.blacklist_bins_idx, np.int64))))


def to_params(rates, **others) -> Params:
    """`others`: the fields of Params that do not come from the Rates."""
    return Params(
        frag_fates=rates.frag_fates, p_frag_max=rates.p_frag_max, koff2=rates.koff2,
        s_mm=rates.s_mm, k_clip=rates.k_clip, k_dext=rates.k_dext, dt=rates.time_grid.dt_minutes,
        l_commit=rates.l_commit, l_flap=rates.l_flap, rdh54_blocks=rates.rdh54_blocks_elongation,
        **others)


# --- One cell -------------------------------------------------------------------------------

def new_records(n_steps: int, n_donors: int, tracker=None, occupancy=None) -> Records:
    """Empty records. The snapshots are written directly in those of the tracker."""
    curves = [np.zeros(n_steps, np.int16) for _ in range(4)]
    donor_curves = [np.zeros((n_donors, n_steps), np.int16) for _ in range(2)]
    if tracker is None:
        return Records(*curves, *donor_curves, np.zeros(n_steps, np.uint16),
                       *(np.zeros((0, 0), np.uint16) for _ in range(2)), np.zeros((0, 0), np.uint8))
    for array in (tracker.mobility, tracker.bins_contacts_all, tracker.bins_contacts_dloops,
                  occupancy.mat):
        array[:] = 0
    return Records(*curves, *donor_curves, tracker.mobility, tracker.bins_contacts_all,
                   tracker.bins_contacts_dloops, occupancy.mat)


def warm_up(inputs: Inputs) -> None:
    """Compile run_cell, or read it from the disk, on a cell of zero steps. Done before the
    workers are forked, so that they all inherit it.

    Only the types matter to numba, not the values: every number here is 0."""
    numbers = {name: kind() for name, kind in Params.__annotations__.items()
               if kind is not np.ndarray}
    params = Params(frag_fates=np.zeros((1, 2)), koff2=np.zeros(1), **numbers)
    run_cell(0, inputs, params, np.zeros(1, DLOOP), new_records(0, 1), np.zeros(1, COUNTS))


def dloop_columns(dloops, genome, donors: list[str]) -> dict[str, np.ndarray]:
    """The D-loops of a cell, one array per column. type: the name of the donor, "H" elsewhere."""
    place = {row: chr_strand for chr_strand, row in genome.seq_row.items()}
    chr_strand = np.array([place[row] for row in dloops["seq"].tolist()], int).reshape(-1, 2)
    bin_start = np.array([int(name.split(":")[1]) for name in genome.bins_names])
    t_start, t_end = dloops["t0"], np.maximum(dloops["t_off"], dloops["t_dext"])
    columns = {
        "t_microhomology": dloops["t_fragment"],
        "t_creation": t_start,
        "t_disruption": dloops["t_off"],
        "t_dext": dloops["t_dext"],
        "t_clip": dloops["t_clip"],
        "time_to_dloop": t_start - dloops["t_fragment"] + 1,
        "period": np.where(t_end >= 0, t_end - t_start + 1, -1),      # -1: still there at the end
        "size": dloops["end"] - dloops["start"] + 1,
        "n_mismatches": dloops["n_mm"],
        "tail_3p": dloops["tail_3p"],
        "chr": chr_strand[:, 0],
        "strand": chr_strand[:, 1],
        "bin": bin_start[dloops["bin"]],
    }
    return {**{name: values.astype(np.int32) for name, values in columns.items()},
            "type": np.array(["H", *donors], "U16")[dloops["donor"] + 1]}


def fill_tracker(tracker, records: Records, count, dloops, params: Params, genome) -> None:
    """The records of the engine, in the shape Tracker.summarize reads."""
    for name in COUNTS.names:
        if name in tracker.counter:
            tracker.counter[name] = int(count[name])
    tracker.n_fragments, tracker.n_bp_total = records.n_fragments, records.bp
    tracker.n_bp_offtarget, tracker.n_bp_ontarget = records.bp_off, records.bp_on
    tracker.donor_n_bp_total, tracker.donor_DLC = records.donor_bp, records.donor_dlc
    if count.t_stop < params.n_steps:
        tracker.t_stop = int(count.t_stop)
    tracker.dloops = dloop_columns(dloops, genome, tracker.donors)


def simulate(seed: int, inputs: Inputs, params: Params, tracker, occupancy, genome) -> None:
    """Run one cell and write it in its tracker and its occupancy map."""
    room = DLOOP_ROWS
    while True:
        rows, counts = np.zeros(room, DLOOP), np.zeros(1, COUNTS)
        records = new_records(params.n_steps, len(tracker.donors), tracker, occupancy)
        n_dloops = run_cell(seed, inputs, params, rows, records, counts)
        if n_dloops >= 0:
            break
        room *= 8                # same seed, so the same cell, with more room
    fill_tracker(tracker, records, counts[0], rows[:n_dloops], params, genome)
