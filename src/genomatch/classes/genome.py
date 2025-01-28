from Bio.Seq import Seq
from Bio.SeqIO.FastaIO import FastaIterator

import genomatch.common.log as log
logger = log.logger


class Genome(object):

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

        genome_file = open(fasta_path, "r")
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
        logger.info(f"Successful creation of {self._name} genome")


    @staticmethod
    def reverse_complement(sequence: Seq | str) -> Seq | str:
        if isinstance(sequence, str):
            sequence = Seq(sequence)
            reserse_complement = sequence.reverse_complement()
            return str(reserse_complement)

        elif isinstance(sequence, Seq):
            return sequence.reverse_complement()

    def split_chr_in_bins(self):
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
