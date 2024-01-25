from typing import Optional, Dict, List

from Bio.Seq import Seq
from Bio.SeqIO.FastaIO import FastaIterator


class Genome(object):

    @classmethod
    def default(cls):
        return cls(name="")

    def __init__(self, name: str, description: Optional[str] = None, binsize: Optional[int] = None):
        self._name: str = name
        self._description: str = description
        self._binsize: int = binsize
        self._chr_sizes: Dict[int, int] = {}
        self._chr_sequences: Dict[int, Dict[int, str]] = {}
        self._bins_names: List[str] = []
        self._idx_to_bins: Dict[int, str] = {}
        self._bins_to_idx: Dict[str, int] = {}

    """
    #############################
    #### Properties getters #####
    #############################
    """

    @property
    def name(self) -> str:
        return self._name

    @property
    def desc(self) -> str:
        return self._description

    @property
    def binsize(self) -> int:
        return self._binsize

    @property
    def chr_sizes(self) -> Dict[int, int]:
        return self._chr_sizes

    @property
    def chr_sequences(self) -> Dict[int, Dict[int, str]]:
        return self._chr_sequences

    @property
    def bins_names(self) -> List[str]:
        return self._bins_names

    @property
    def idx_to_bins(self) -> Dict[int, str]:
        return self._idx_to_bins

    @property
    def bins_to_idx(self) -> Dict[str, int]:
        return self._bins_to_idx

    """
    #############################
    #### Properties setters #####
    #############################
    """

    @name.setter
    def name(self, name: str) -> None:
        self._name = name

    @desc.setter
    def desc(self, desc: str) -> None:
        self._description = desc

    @binsize.setter
    def binsize(self, binsize: int) -> None:
        self._binsize = binsize


    """
    #############################
    ##### Static methods ########
    #############################
    """

    @staticmethod
    def reverse_complement(sequence: Seq | str) -> Seq | str:
        if isinstance(sequence, str):
            sequence = Seq(sequence)
            reserse_complement = sequence.reverse_complement()
            return str(reserse_complement)

        elif isinstance(sequence, Seq):
            return sequence.reverse_complement()

    """
    #############################
    ######### Methods ########
    #############################
    """

    def split_chr_in_bins(self):
        if self._binsize is None:
            raise ValueError("Binsize must be set before splitting the genome in bins.")
        bin_counter: int = 0
        for chr_id, size in self._chr_sizes.items():
            nb_bins = size // self._binsize + 1
            for bin_ in range(nb_bins):
                bin_name = f"{chr_id}:{bin_*self.binsize}"
                self._bins_names.append(bin_name)
                self._idx_to_bins[bin_counter] = bin_name
                self._bins_to_idx[bin_name] = bin_counter
                bin_counter += 1

    def read_fasta(self, path: str):
        genome_file = open(path, "r")
        chr_sequences = {}
        for record in FastaIterator(genome_file):
            chr_ = record.id
            chr_id = int(chr_[3:])
            seq = record.seq.lower()
            rc_seq = Genome.reverse_complement(seq)
            chr_sequences[chr_id] = {1: str(seq), -1: str(rc_seq)}

            self._chr_sizes[chr_id] = len(seq)

        genome_file.close()
        self._chr_sequences = chr_sequences


if __name__ == "__main__":
    my_genome = Genome("S288c", "Saccharomyces cerevisiae S288c", 20000)
    my_genome.read_fasta("../../data/inputs/S288c.fa")
    my_genome.split_chr_in_bins()

    print("DONE!")
