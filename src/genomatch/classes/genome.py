from Bio.Seq import Seq
from Bio.SeqIO.FastaIO import FastaIterator

class Genome:
    """
    A class representing a genome, which can be split into bins for analysis.
    """

    __slots__ = (
        "_name",
        "_binsize",
        "chr_sizes",
        "chr_sequences",
        "bins_names",
        "idx_to_bins",
        "bins_to_idx"
    )

    @classmethod
    def default(cls):
        return cls(fasta_path="", binsize=None)

    def __init__(self, fasta_path: str, binsize: int = None):

        self.chr_sizes: dict[int, int] = {}
        self.chr_sequences: dict[int, dict[int, str]] = {}
        self.bins_names: list[str] = []
        self.idx_to_bins: dict[int, str] = {}
        self.bins_to_idx: dict[str, int] = {}

        if fasta_path == "":
            return

        genome_file = open(fasta_path, "r", encoding="utf-8")
        self._name = genome_file.name.split("/")[-1].split(".")[0]
        self._binsize = binsize

        chr_sequences = {}
        for record in FastaIterator(genome_file):
            chr_ = record.id
            chr_id = int(chr_[3:])
            seq = record.seq.lower()
            rc_seq = Genome.reverse_complement(seq)
            chr_sequences[chr_id] = {1: str(seq), -1: str(rc_seq)}
            self.chr_sizes[chr_id] = len(seq)
        genome_file.close()
        self.chr_sequences = chr_sequences
        self.split_chr_in_bins()
        print(f"Successful creation of {self._name} genome", flush=True)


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
        return None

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
        if self._binsize is None:
            raise ValueError("Binsize must be set before splitting the genome in bins.")
        bin_counter: int = 0
        for chr_id, size in self.chr_sizes.items():
            nb_bins = size // self._binsize + 1
            for bin_ in range(nb_bins):
                bin_name = f"{chr_id}:{bin_*self._binsize}"
                self.bins_names.append(bin_name)
                self.idx_to_bins[bin_counter] = bin_name
                self.bins_to_idx[bin_name] = bin_counter
                bin_counter += 1
