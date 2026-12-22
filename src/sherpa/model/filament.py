"""The filament as all the cells of a run share it: its sequence, the Hi-C map, the pairs it can
form with the genome, and the rates of the current parameter set.

What happens to it in one cell is in model/engine/.
"""

import numpy as np

import sherpa.kmerization as km
import sherpa.model.donor as dn
import sherpa.model.rates as rts
from sherpa.model.pairs import PairTable


class Filament:
    """The resected 3' ssDNA tail, Rad51-coated, searching the genome for homology.

    Built once per run by run.prepare, in this order: setup_shared_data, bind_donors, then
    engine_inputs. bind_dataset_params is called again for each parameter set.
    """

    __slots__ = (
        "dsb_bin_id",
        "engine_inputs",     # all of this as the compiled engine reads it (engine/cell.py)
        "hicmap",
        "kmer_spacing",
        "ksize",
        "name",
        "pairs",             # PairTable: the (site, locus) pairs kon draws from
        "rates",             # Rates of the current parameter set
        "sequence",
        "size",
    )

    def __init__(self, name: str, sequence: str, ksize: int, kmer_spacing: int) -> None:
        self.name: str = name
        self.sequence: str = sequence.lower()
        self.size: int = len(self.sequence)
        self.ksize: int = int(ksize)
        self.kmer_spacing: int = int(kmer_spacing)

        self.hicmap: np.ndarray = np.zeros((0, 0))
        self.dsb_bin_id: int = 0
        self.pairs: PairTable = PairTable()
        self.rates: rts.Rates | None = None
        self.engine_inputs = None

    def setup_shared_data(
            self,
            *,
            kmerus: "km.Kmerus",
            hicmap: np.ndarray,
            dsb_bin_id: int,
            hic_epsilon: float = 0.0,
    ) -> None:
        """The Hi-C map and the pairs.

        `hic_epsilon` softens the Hi-C map: contacts recorded as exactly zero
        get a small floor, so a bin is never made unreachable by sequencing
        depth alone. See the inline note for how the floor is scaled.
        """
        # A copy: the kmerus Hi-C is a read-only memory map, the floor writes.
        H = np.array(hicmap, dtype=np.float64)

        if hic_epsilon > 0.0:
            s = H.sum(axis=1)
            S = s.sum()
            if S > 0.0:
                # Scale the floor by expected contact under bin independence,
                # B[i,j] = s_i * s_j / S, rather than using a flat value. A zero
                # next to well-covered bins reads as a sampling artefact and
                # gets a real floor; a zero in a sequencing desert stays ~0.
                B = np.outer(s, s) / S
                zero_mask = (H == 0)
                H[zero_mask] = hic_epsilon * B[zero_mask]

        self.hicmap = H
        self.dsb_bin_id = int(dsb_bin_id)
        self.pairs = PairTable.build(kmerus, self.sequence, self.ksize, H.shape[1], self.name)

    def bind_donors(self, donors: list[dn.Donor], bins_names: list[str]) -> None:
        """Which donor each pair lands in (PairTable.bind_donors)."""
        self.pairs.bind_donors(donors, bins_names)

    def bind_dataset_params(self, **params) -> None:
        """The rates of one parameter set: the keyword arguments of rates.Rates."""
        self.rates = rts.Rates(ksize=self.ksize, size=self.size, **params)
