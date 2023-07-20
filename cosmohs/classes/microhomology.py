import random
from Bio.Seq import Seq

from classes.genome import Genome
from utils.tools import reverse_chr_bin_and_pos


class MicroHomology(object):
    """
    This class represents a microhomology sequence and its frequency of occurrence in a reference genome.


    Attributes
    ----------
    sequence : Seq
        The sequence of the microhomology.
    uid : int
        The unique identifier of the microhomology.
    genome_count : int
        The number of occurrences of the microhomology in the whole genome.
    chr_count : dict
        The number of occurrences of the microhomology per chromosome.
    chr_bins_pos : dict
        The exact position of the microhomology for each chromosome.
        Actually, it is the position of the first microhomology's nucleotide occurrence in the chromosome.
        In the form 'chr2_5to3_10080', where '5to3' or '3to5' correspond to the positive or negative strand
        for the microhomology that matches at this place: chromosome 2, positive strand, positions 10080.
    """

    def __init__(self, sequence: str, uid: int):
        """
        Parameters:
        ______________
        sequence: str
            wished sequence of the microhomology
        uid : int,
            wished unique identifier of the microhomology
        """
        self.sequence: str = str.lower(sequence)
        self.uid: str | int = uid
        self.genome_count: int = 0
        self.chr_count: dict = {}
        self.chr_bins_pos: dict = {}

    def choose_location_within_bin(self, genome: Genome, current_bin: str):
        chr_id, bin_start, bin_end = current_bin.split('_')
        bin_start = int(bin_start)
        bin_end = int(bin_end)
        bin_size = bin_end - bin_start

        candidates_5_to_3 = self.chr_bins_pos[chr_id][bin_start][0]
        candidates_3_to_5 = self.chr_bins_pos[chr_id][bin_start][1]

        all_candidates = candidates_5_to_3 + candidates_3_to_5
        if len(all_candidates) == 1:
            index = 0
        else:
            index = int(random.random() * len(all_candidates))
        bin_location = all_candidates[index]
        if bin_location in candidates_5_to_3:
            strand = '5to3'
            location = bin_start + bin_location
        else:
            strand = '3to5'
            wt_to_ck_bin, wt_to_ck_pos = reverse_chr_bin_and_pos(
                chr_len=genome.chr_lengths[chr_id],
                current_bin=bin_start,
                current_bin_pos=bin_location,
                bin_size=bin_size
            )
            location = wt_to_ck_bin + wt_to_ck_pos

        chrom = chr_id
        return chrom, strand, location

