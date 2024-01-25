from typing import Optional, Dict, List

from Bio.Seq import Seq
from Bio.SeqIO.FastaIO import FastaIterator


class Genome(object):

    def __init__(self, name: str, description: Optional[str] = None, binsize: Optional[int] = None):
        self.__name: str = name
        self.__description: str = description
        self.__binsize: int = binsize
        self.__chr_sizes: Dict[int, int] = {}
        self.__chr_sequences: Dict[int, Dict[int, str]] = {}
        self.__bins_names: List[str] = []
        self.__idx_to_bins: Dict[int, str] = {}
        self.__bins_to_idx: Dict[str, int] = {}

    """
    #############################
    #### Properties getters #####
    #############################
    """

    @property
    def name(self) -> str:
        return self.__name

    @property
    def desc(self) -> str:
        return self.__description

    @property
    def binsize(self) -> int:
        return self.__binsize

    @property
    def chr_sizes(self) -> Dict[int, int]:
        return self.__chr_sizes

    @property
    def chr_sequences(self) -> Dict[int, Dict[int, str]]:
        return self.__chr_sequences

    @property
    def bins_names(self) -> List[str]:
        return self.__bins_names

    @property
    def idx_to_bins(self) -> Dict[int, str]:
        return self.__idx_to_bins

    @property
    def bins_to_idx(self) -> Dict[str, int]:
        return self.__bins_to_idx

    """
    #############################
    #### Properties setters #####
    #############################
    """

    @name.setter
    def name(self, name: str) -> None:
        self.__name = name

    @desc.setter
    def desc(self, desc: str) -> None:
        self.__description = desc

    @binsize.setter
    def binsize(self, binsize: int) -> None:
        self.__binsize = binsize

    @chr_sizes.setter
    def chr_sizes(self, chr_sizes: Dict[int, int]) -> None:
        self.__chr_sizes = chr_sizes

    @chr_sequences.setter
    def chr_sequences(self, chr_sequences: Dict[int, Dict[int, str]]) -> None:
        self.__chr_sequences = chr_sequences

    @bins_names.setter
    def bins_names(self, bins_names: List[str]) -> None:
        self.__bins_names = bins_names

    @idx_to_bins.setter
    def idx_to_bins(self, idx_to_bins: Dict[int, str]) -> None:
        self.__idx_to_bins = idx_to_bins

    @bins_to_idx.setter
    def bins_to_idx(self, bins_to_idx: Dict[str, int]) -> None:
        self.__bins_to_idx = bins_to_idx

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
        bin_counter: int = 0
        for chr_id, size in self.chr_sizes.items():
            nb_bins = size // self.binsize + 1
            for bin_ in range(nb_bins):
                bin_name = f"{chr_id}:{bin_*self.binsize}"
                self.bins_names.append(bin_name)
                self.idx_to_bins[bin_counter] = bin_name
                self.bins_to_idx[bin_name] = bin_counter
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

            self.__chr_sizes[chr_id] = len(seq)

        genome_file.close()
        self.chr_sequences = chr_sequences


if __name__ == "__main__":
    my_genome = Genome("S288c", "Saccharomyces cerevisiae S288c", 20000)
    my_genome.read_fasta("../../data/inputs/S288c.fa")
    my_genome.split_chr_in_bins()

    print("DONE!")
