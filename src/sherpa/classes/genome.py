from typing import Tuple

from Bio.Seq import Seq
from Bio.SeqIO.FastaIO import FastaIterator


class Genome:
    """
    A class representing a genome, which can be split into bins for analysis.
    """

    __slots__ = (
        "_name",
        "binsize",
        "chr_sizes",
        "chr_sequences",
        "chr_sequences_bytes",
        "bins_names",
        "idx_to_bins",
        "bins_to_idx",
        "cis_bins",
        "cis_bins_idx",
        "trans_bins",
        "trans_bins_idx",
        "cis_window_size",
        "_cis_dsb_bin_idx",
        "blacklist_bins_names",
        "blacklist_bins_idx",
    )

    @classmethod
    def default(cls):
        return cls(fasta_path="", binsize=10_000, blacklist_idx=[])

    def __init__(
        self,
        fasta_path: str,
        binsize: int,
        blacklist_idx: list[int] = None,
        chr_bins: list[str] = None,
        split_chr_in_bin: bool = False,
    ):

        self.chr_sizes              : dict[int, int] = {}
        self.chr_sequences          : dict[int, dict[int, str]] = {}
        self.chr_sequences_bytes    : dict[int, dict[int, bytes]] = {}
        self.bins_names             : list[str] = []
        self.idx_to_bins            : dict[int, str] = {}
        self.bins_to_idx            : dict[str, int] = {}
        self.cis_bins               : list[str] = []
        self.trans_bins             : list[str] = []
        self.cis_bins_idx           : list[int] = []
        self.trans_bins_idx         : list[int] = []
        self.cis_window_size        : int = -1
        self._cis_dsb_bin_idx       : int = -1

        self.blacklist_bins_names   : list[str] = []
        self.blacklist_bins_idx     : list[int] = []

        if fasta_path == "":
            return

        genome_file = open(fasta_path, "r", encoding="utf-8")
        self._name = genome_file.name.split("/")[-1].split(".")[0]
        self.binsize = binsize

        chr_sequences = {}
        for record in FastaIterator(genome_file):
            chr_ = record.id
            chr_id = int(chr_[3:])
            seq = record.seq.lower()
            rc_seq = Genome.reverse_complement(seq)
            chr_sequences[chr_id] = {0: str(seq), 1: str(rc_seq)}
            self.chr_sizes[chr_id] = len(seq)
        genome_file.close()
        self.chr_sequences = chr_sequences
        self.chr_sequences_bytes = {
            chr_id: {strand: seq.encode() for strand, seq in seqs.items()}
            for chr_id, seqs in chr_sequences.items()
        }

        if chr_bins is not None:
            self.set_bins_from_list(chr_bins)
        else:
            if split_chr_in_bin:
                self.split_chr_in_bins()

        if blacklist_idx and len(blacklist_idx) > 0:
            self.blacklist_bins_idx = blacklist_idx
            self.blacklist_bins_names = [self.idx_to_bins[idx] for idx in blacklist_idx if idx in self.idx_to_bins]

        print(f"[GNM] :: [DONE ] : Successful creation of {self._name} genome", flush=True)

    def set_cis_trans_bins(self, dsb_bin_idx: int, cis_window_size: int):
        """
        Defines cis and trans bins relative to a DSB bin.
        - Cis bins are those within ±cis_window_size (in base pairs) from the DSB bin on the same chromosome.
        - Trans bins are all other bins, including those on different chromosomes.

        Handles chromosome boundaries gracefully if the window exceeds the start or end.

        Args:
            dsb_bin_idx (int): Index of the DSB bin.
            cis_window_size (int): Size of the cis window (in base pairs).
        """

        # Keyed on the DSB bin too: the window alone does not determine the
        # split, and one process reuses this Genome across datasets.
        if (cis_window_size == self.cis_window_size
                and dsb_bin_idx == self._cis_dsb_bin_idx):
            return

        if self.binsize is None:
            raise ValueError("Binsize must be set before defining cis / trans bins.")

        dsb_bin_name = self.idx_to_bins[dsb_bin_idx]
        dsb_chr_id, dsb_bin_start = dsb_bin_name.split(":")
        dsb_chr_id = int(dsb_chr_id)
        dsb_bin_num = int(dsb_bin_start) // self.binsize

        # Number of bins to include on either side of the DSB
        half_window_bins = cis_window_size // (2 * self.binsize)

        self.cis_bins.clear()
        self.trans_bins.clear()

        for bin_name in self.bins_names:
            chr_id_str, start_str = bin_name.split(":")
            chr_id = int(chr_id_str)
            bin_num = int(start_str) // self.binsize

            if chr_id == dsb_chr_id and abs(bin_num - dsb_bin_num) <= half_window_bins:
                self.cis_bins.append(bin_name)
            else:
                self.trans_bins.append(bin_name)

        self.cis_bins_idx       = [self.bins_to_idx[bin_name] for bin_name in self.cis_bins]
        self.trans_bins_idx     = [self.bins_to_idx[bin_name] for bin_name in self.trans_bins]
        self.cis_window_size    = cis_window_size
        self._cis_dsb_bin_idx   = dsb_bin_idx


    @staticmethod
    def reverse_complement(sequence: Seq | str) -> Seq | str:
        """
        Generate the reverse complement of a given DNA sequence.

        Args:
            sequence (Seq | str): The DNA sequence to be reversed and complemented.
                                  It can be either a Biopython Seq object or a string.

        Returns:
            Seq | str: The reverse complement of the input sequence.
                       If the input was a string, the output will be a string.
                       If the input was a Seq object, the output will be a Seq object.
        """
        if isinstance(sequence, str):
            sequence = Seq(sequence)
            reserse_complement = sequence.reverse_complement()
            return str(reserse_complement)

        elif isinstance(sequence, Seq):
            return sequence.reverse_complement()

        else:
            raise TypeError("Input must be a string or a Biopython Seq object.")

    def set_bins_from_list(self, chr_bins: list[str]):
        """Populate bin mappings directly from an external ordered list (e.g. cooler bins)."""
        self.bins_names = []
        self.idx_to_bins = {}
        self.bins_to_idx = {}
        for idx, bin_name in enumerate(chr_bins):
            self.bins_names.append(bin_name)
            self.idx_to_bins[idx] = bin_name
            self.bins_to_idx[bin_name] = idx

    def split_chr_in_bins(self):
        """
        Splits each chromosome into bins based on the specified bin size and updates the bin mappings.

        This method divides each chromosome into bins of a specified size (_binsize) and generates
        unique bin names for each bin. It then updates the following attributes:
        - bins_names: A list of bin names.
        - idx_to_bins: A dictionary mapping bin indices to bin names.
        - bins_to_idx: A dictionary mapping bin names to bin indices.

        Raises:
            ValueError: If _binsize is not set before calling this method.
        """
        if self.binsize is None:
            raise ValueError("Binsize must be set before splitting the genome in bins.")
        bin_counter: int = 0
        for chr_id, size in self.chr_sizes.items():
            nb_bins = size // self.binsize + 1
            for bin_ in range(nb_bins):
                bin_name = f"{chr_id}:{bin_*self.binsize}"
                self.bins_names.append(bin_name)
                self.idx_to_bins[bin_counter] = bin_name
                self.bins_to_idx[bin_name] = bin_counter
                bin_counter += 1


    def search_sequence(self, chr: int, strand: int, sequence: str) -> Tuple[int, int] | None:

        if chr not in self.chr_sequences:
            return None

        S = self.chr_sequences[chr][strand].lower()
        s = sequence.lower()
        pos = S.find(s)
        if pos == -1:
            return None

        start = pos
        end = pos + len(s)
        return start, end

    @property
    def name(self) -> str:
        """
        Returns the name of the genome.
        """
        return self._name
