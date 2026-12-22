"""From the Python objects of a run to the arrays of the engine. Ordinary Python.

Sequences and pairs are converted once per run, the parameters once per parameter set.
"""

import numpy as np

from sherpa.model.engine.genome import Sequences
from sherpa.model.engine.pairs import Pairs
from sherpa.model.engine.params import Params


def to_sequences(filament, genome) -> Sequences:
    return Sequences(filament=np.frombuffer(filament.sequence.encode(), np.uint8),
                     bases=genome.bases, offset=genome.offset)


def to_pairs(table, genome) -> Pairs:
    """`table`: the PairTable of the filament, its donors already bound."""
    bin_ptr = np.array(table.bin_ptr, np.int64)
    # The locus of a pair is on the chromosome of its bin, on the strand of the pair.
    bin_chr = [int(name.split(":")[0]) for name in genome.bins_names]
    rows = np.array([[genome.seq_row.get((c, strand), -1) for strand in (0, 1)] for c in bin_chr],
                    np.int16)
    pair_bin = np.repeat(np.arange(len(bin_chr)), np.diff(bin_ptr))
    return Pairs(site=np.asarray(table.site), pos=np.array(table.pos, np.int32),
                 seq=rows[pair_bin, np.asarray(table.strand)],
                 donor=np.array(table.donor, np.int8), bin_ptr=bin_ptr)


def to_params(rates, ksize: int, spacing: int, mm_gap: int) -> Params:
    return Params(
        frag_fates=np.array(rates.frag_fates), koff2=np.array(rates.koff2), s_mm=rates.s_mm,
        k_clip=rates.k_clip, k_dext=rates.k_dext, dt=rates.time_grid.dt_minutes,
        ksize=ksize, spacing=spacing, mm_gap=mm_gap, l_commit=rates.l_commit,
        l_flap=rates.l_flap, rdh54_blocks=rates.rdh54_blocks_elongation)
