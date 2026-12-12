"""The genome the filament searches, and the donors it carries.
"""

from Bio.Seq import Seq
from Bio.SeqIO.FastaIO import FastaIterator

import sherpa.model.joints as jt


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
        "intra_bins",
        "intra_bins_idx",
        "inter_bins",
        "inter_bins_idx",
        "_intra_dsb_bin_idx",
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
        self.intra_bins             : list[str] = []
        self.inter_bins             : list[str] = []
        self.intra_bins_idx         : list[int] = []
        self.inter_bins_idx         : list[int] = []
        self._intra_dsb_bin_idx     : int = -1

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

    def set_intra_inter_bins(self, dsb_bin_idx: int):
        """
        Splits the genome into intra- and inter-chromosomal bins relative to a DSB bin.
        - Intra bins are all bins of the broken chromosome, whatever their distance to the DSB.
        - Inter bins are all bins of the other chromosomes.

        This is the sshic convention (Dumont 2024): the split is chromosomal, not a
        window around the break. It is a MEASUREMENT convention only -- the filament's
        confinement state is the DSB bin itself (see Simulation.run).

        Args:
            dsb_bin_idx (int): Index of the DSB bin.
        """

        # One process reuses this Genome across datasets, which may sit on
        # different chromosomes.
        if dsb_bin_idx == self._intra_dsb_bin_idx:
            return

        if self.binsize is None:
            raise ValueError("Binsize must be set before defining intra / inter bins.")

        dsb_chr_id = int(self.idx_to_bins[dsb_bin_idx].split(":")[0])

        self.intra_bins.clear()
        self.inter_bins.clear()

        for bin_name in self.bins_names:
            if int(bin_name[:bin_name.index(":")]) == dsb_chr_id:
                self.intra_bins.append(bin_name)
            else:
                self.inter_bins.append(bin_name)

        self.intra_bins_idx     = [self.bins_to_idx[bin_name] for bin_name in self.intra_bins]
        self.inter_bins_idx     = [self.bins_to_idx[bin_name] for bin_name in self.inter_bins]
        self._intra_dsb_bin_idx = dsb_bin_idx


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

    @property
    def name(self) -> str:
        """
        Returns the name of the genome.
        """
        return self._name


class Donor:
    """
    Donor class representing a genomic region that can donate a fragment to a D-loop.
    """
    __slots__ = (
        'id',
        'name',
        'chr',
        'strand',
        'start',
        'end',
        'bins',
        'bins_str',
    )

    def __init__(self, name: str = "") -> None:
        # id is the integer key used in the hot path (Fragment/Dloop.donor_id).
        # -1 is reserved as the sentinel for the off-target "H" pseudo-donor.
        self.id: int                = -1
        self.name: str              = name
        self.chr: int               = 0
        self.strand: int            = 0
        self.start: int             = 0
        self.end: int               = 0
        self.bins: list[int]        = []
        self.bins_str: list[str]    = []

    # ------------------------------------------------------------------
    # Computed position view — O(1), zero memory
    # ------------------------------------------------------------------

    @property
    def positions(self) -> range:
        """Contiguous genomic positions covered by this donor."""
        return range(self.start, self.end + 1)

    # ------------------------------------------------------------------

    @classmethod
    def default(cls) -> 'Donor':
        return cls()

    def _set_bins(self, start: int, end: int, bin_size: int) -> None:
        bins_start  = start // bin_size * bin_size
        bins_end    = end // bin_size * bin_size
        if bins_start == bins_end:
            self.bins = [bins_start]
            self.bins_str = [f"{self.chr}:{bins_start}"]
        else:
            self.bins = [bins_start, bins_end]
            self.bins_str = [
                f"{self.chr}:{bins_start}",
                f"{self.chr}:{bins_end}"
            ]

    def set_positions(self, bin_size: int, genome: Genome, k_size: int) -> None:
        """
        Compute and cache the bin boundaries for this donor.

        For strand 0 the bins are derived directly from (start, end).
        For strand 1 the coordinate is mirrored: p → chr_size - p - k_size,
        so the effective interval uses the reversed boundaries, computed in O(1)
        from the stored start/end scalars without materialising a position list.
        """
        if self.strand == 0:
            self._set_bins(self.start, self.end, bin_size)

        elif self.strand == 1:
            chr_size = genome.chr_sizes[self.chr]
            # The transform p → chr_size - p - k_size is strictly decreasing,
            # so the image of [start, end] is [chr_size-end-k_size, chr_size-start-k_size].
            # We pass them in the original order (start-mapped first) to match the
            # previous behaviour where reversed_positions[0] came from self.start.
            reversed_start = chr_size - self.start - k_size
            reversed_end   = chr_size - self.end   - k_size
            self._set_bins(reversed_start, reversed_end, bin_size)

    def is_matched(self, candidate: jt.Fragment | jt.Dloop) -> bool:
        """
        Return True if *candidate* originates from this donor region.

        All checks are O(1):
          - scalar comparisons for chr / strand,
          - list `in` for donor_bin (bins has at most 2 elements),
          - an interval test on donor_start.
        """

        if self.chr != candidate.donor_chr:
            return False

        if self.strand != candidate.donor_strand:
            return False

        if candidate.donor_bin not in self.bins:
            return False

        if candidate.donor_start < self.start or candidate.donor_start > self.end:
            return False

        return True
