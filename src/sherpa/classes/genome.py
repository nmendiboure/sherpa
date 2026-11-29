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


    # DEPRECATED: called nowhere, to be removed in the next version.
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
