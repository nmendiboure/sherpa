"""The genome the filament searches: its sequences, and the Hi-C bins that name its regions."""

from pathlib import Path

import numpy as np
from Bio.SeqIO.FastaIO import FastaIterator


class Genome:
    """Every chromosome on both strands, in lower case, plus the Hi-C bins ("<chr>:<start>").

    All the sequences lie end to end in one array, `bases`, so that the compiled engine reads
    them directly. A sequence is known by its row:

        row = seq_row[chr, strand]          strand 0 as in the fasta, 1 its reverse complement
        start, length = offset[row]         where it lies in `bases`
    """

    __slots__ = (
        "_dsb_bin_idx",
        "bases",
        "binsize",
        "bins_names",
        "bins_to_idx",
        "blacklist_bins_idx",
        # The same sequences as {chr: {strand: bytes}}: for kmerize and the Python engine,
        # which reads bases one by one, faster from bytes than from an array.
        "chr_sequences_bytes",
        "chr_sizes",
        "intra_bins_idx",
        "name",
        "offset",
        "seq_row",
    )

    def __init__(self, fasta_path: str, binsize: int, blacklist_idx: list[int] | None = None,
                 chr_bins: list[str] | None = None) -> None:
        """`chr_bins`: the bins in the order of the Hi-C map. `blacklist_idx`: those without any
        contact, where the filament never lands."""
        self.name: str = Path(fasta_path).name.split(".")[0]
        self.binsize: int = binsize

        self.chr_sequences_bytes: dict[int, dict[int, bytes]] = {}
        with open(fasta_path, encoding="utf-8") as fasta:
            for record in FastaIterator(fasta):
                seq = record.seq.lower()
                self.chr_sequences_bytes[int(record.id[3:])] = {
                    0: bytes(seq), 1: bytes(seq.reverse_complement())}
        self.chr_sizes: dict[int, int] = {
            c: len(strands[0]) for c, strands in self.chr_sequences_bytes.items()}
        self._lay_end_to_end()

        self.bins_names: list[str] = list(chr_bins or [])
        self.bins_to_idx: dict[str, int] = {name: i for i, name in enumerate(self.bins_names)}
        self.blacklist_bins_idx: list[int] = list(blacklist_idx or [])
        self.intra_bins_idx: list[int] = []
        self._dsb_bin_idx: int = -1

        print(f"[GNM] :: [DONE ] : Successful creation of {self.name} genome", flush=True)

    def _lay_end_to_end(self) -> None:
        """Fill `bases`, `offset` and `seq_row` from the sequences read."""
        self.seq_row: dict[tuple[int, int], int] = {}
        parts, offset, start = [], [], 0
        for chr_, strands in self.chr_sequences_bytes.items():
            for strand, seq in strands.items():
                self.seq_row[chr_, strand] = len(parts)
                parts.append(seq)
                offset.append((start, len(seq)))
                start += len(seq)
        self.bases: np.ndarray = np.frombuffer(b"".join(parts), dtype=np.uint8)
        self.offset: np.ndarray = np.array(offset, dtype=np.int64)

    def set_intra_bins(self, dsb_bin_idx: int) -> None:
        """Find the intra bins: every bin of the broken chromosome, however far from the DSB.

        This is the sshic convention (Dumont 2024), used to MEASURE contacts only: the filament
        is confined to the DSB bin itself (Simu._run).
        """
        # One process reuses this genome for every cell.
        if dsb_bin_idx == self._dsb_bin_idx:
            return
        dsb_chr = self.bins_names[dsb_bin_idx].split(":")[0]
        self.intra_bins_idx = [i for i, name in enumerate(self.bins_names)
                               if name.split(":")[0] == dsb_chr]
        self._dsb_bin_idx = dsb_bin_idx
