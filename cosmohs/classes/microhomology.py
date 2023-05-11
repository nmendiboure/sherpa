import random as rnd
from Bio.Seq import Seq
import utils.tools as tools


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
    encountered_bins : dict
        contains all the bins_index : bins_names where the microhomology appears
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
        self.encountered_bins: dict = {}

    def choose_location_within_bin(self, current_bin: str):
        """
        Select a random location within a given chromosome bin where the microhomology sequence is present.

        Parameters
        ----------
        current_bin : str
            The chromosome bin in the form 'chr2_10000_20000'.

        Returns
        -------
        str
            Location of the donor in the form 'chr_strand_positions', where `chr` is the chromosome ID,
            `strand` is '5to3' or '3to5', and `positions` is the position of the microhomology on the chromosome.

        Notes
        -----
        When a microhomology matches in a specific chromosome bin, it may appear multiple times within it.
        This function randomly chooses at which exact position in a bin the microhomology matches the donor.
        """

        all_candidates = {}
        chr_id, bin_start, bin_end = current_bin.split('_')
        candidates_5_to_3 = self.chr_bins_pos[chr_id][int(bin_start)][0]
        candidates_3_to_5 = self.chr_bins_pos[chr_id][int(bin_start)][1]

        for direction, positions in {"5to3": candidates_5_to_3, "3to5": candidates_3_to_5}.items():
            for pos in positions:
                all_candidates[direction] = pos

        bin_location = rnd.choice(list(all_candidates.values()))
        strand = tools.get_key_from_value(all_candidates, bin_location)
        location = int(bin_start) + bin_location
        chrom = chr_id
        return chrom, strand, location
