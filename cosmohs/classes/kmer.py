import random
import numpy as np
from Bio.Seq import Seq

from classes.genome import Genome


def subset_index(array, chr_id,  bin_id):
    return array[(array[:, 0] == chr_id) & (array[:, 3] == bin_id)]


class Kmer(object):
    """
    This class represents a kmer sequence and its frequency of occurrence in a reference genome.


    Attributes
    ----------
    sequence : Seq
        The sequence of the kmer.
    uid : int
        The unique identifier of the kmer.
    genome_count : int
        The number of occurrences of the kmer in the whole genome.
    """

    def __init__(self, sequence: str, uid: int):
        """
        Parameters:
        ______________
        sequence: str
            wished sequence of the kmer
        uid : int,
            wished unique identifier of the kmer
        """
        self.sequence: str = str.lower(sequence)
        self.uid: str | int = uid
        self.genome_count: int = 0
        self.index: np.array = np.array([], dtype=int)

    def set_location(self, genome: Genome, current_bin: str):
        chrom, bin_start, bin_end = current_bin.split('_')
        chr_id = int(chrom[3:])
        bin_start = int(bin_start)

        all_candidates = subset_index(self.index, chr_id, bin_start)
        if len(all_candidates) == 1:
            index = 0
        else:
            index = int(random.random() * len(all_candidates))

        row = all_candidates[index]
        if row[1] == 1:
            strand = '5to3'
            position = row[2]

        else:
            strand = '3to5'
            position = genome.chr_lengths[chrom] - row[2]

        return chrom, strand, position
