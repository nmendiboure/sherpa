import os
import pickle

import random as rnd
from Bio.Seq import Seq
import utils.tools as tools
import utils.regex as bioreg
import classes.genome as genome


class MicroHomology(object):
    def __init__(self, sequence: Seq, uid: str | int):
        """
        :param sequence: str, sequence of the microhomology
        :param uid : str | int, unique identifier of the microhomology
        """

        #   genome_freq : int, number of occurrences in the whole genome
        #   chr_freq : dict, number of occurrence per chromosome
        #   bins_freq : dict, number of occurrence per bin
        #   chr_location : dict, exact position of the microhomology for each chromosome.
        #       Actually, it is the position of the first microhomology's nucleotide occurrence in the chromosome
        #       In the form 'chr2_5to3_10080', where '5to3' or '3to5' correspond to the positive or negative strand
        #           for the microhomology that matches at this place : chromosome 2, positive strand, positions 10080
        self.sequence: Seq = sequence.lower()
        self.uid: str | int = uid
        self.genome_freq: int = 0
        self.chr_freq: dict = {}
        self.bins_freq: dict = {}
        self.bins_locations: dict = {}

    def compute_frequencies_and_occurrences(self, genome: genome.Genome, bin_size: int):
        """
        :param genome: Genome, genome of the donor
        :param bin_size: int, bins are regular range of chromosomal region
        """
        genome_count = 0
        chr_count: dict[str, int] = {}
        bins_count: dict[str, int] = {}
        bins_locations: dict[str, dict[str, list[int]]] = {}
        for chr_name, chr_sequences in genome.chr_sequences.items():
            chr_counter = 0
            nb_bins = len(chr_sequences["5to3"]) // bin_size + 1
            for ii_bin in range(nb_bins):
                start = ii_bin * bin_size
                stop = (ii_bin + 1) * bin_size
                bin_id = f"{chr_name}_{start}_{stop}"
                bin_seq = chr_sequences["5to3"][start:stop + 8]
                bin_rc_seq = chr_sequences["3to5"][start:stop + 8]

                pos = bioreg.find_kmers_index(bin_seq, self.sequence)
                rc_pos = bioreg.find_kmers_index(bin_rc_seq, self.sequence)
                bin_counter = len(pos) + len(rc_pos)
                if bin_counter > 0:
                    bins_locations[bin_id] = {"5to3": pos, "3to5": rc_pos}
                    bins_count[bin_id] = bin_counter
                    chr_counter += bin_counter

            chr_count[chr_name] = chr_counter
            genome_count += chr_counter

        self.genome_freq = genome_count
        self.chr_freq = chr_count
        self.bins_freq = bins_count
        self.bins_locations = bins_locations

    def choose_location_within_bin(self, current_bin: str):
        """
        param current_bin: str, a specific bin in the form 'chr2_10000_20000'
        :return str, location of the donor, in the form 'chr_strand_positions',
            e.g, 'chr2_5to3_10080' for the 10000 - 20000 th bin in the chromosome 2, positive strand
        """
        #   When a microhomology matches in a specific chromosome bin,
        #   it may (rare cases)  appear multiple time within it.
        #   Thus, this function will choose randomly at which exact position in a bin, the
        #   microhomology is matching the donor.
        if current_bin not in self.bins_freq.keys():
            return None
        else:
            all_candidates = {}
            chr_id, bin_start, bin_end = current_bin.split('_')
            candidates_5_to_3 = self.bins_locations[current_bin]['5to3']
            candidates_3_to_5 = self.bins_locations[current_bin]['3to5']
            for pos in candidates_5_to_3:
                all_candidates['5to3'] = pos
            for rc_pos in candidates_3_to_5:
                all_candidates['3to5'] = rc_pos

            bin_location = rnd.choice(list(all_candidates.values()))

            strand_direction = tools.get_key_from_value(all_candidates, bin_location)
            chr_location = str(int(bin_start) + bin_location)
            res = chr_id + '_' + strand_direction + '_' + chr_location
            return res

    def dump_pickle(self, path: str):
        #   Export the MicroHomology object into a binary pickle object
        output_dir = os.path.dirname(path)
        os.makedirs(output_dir, exist_ok=True)
        output = open(path, 'wb')
        pickle.dump(self, output, protocol=pickle.HIGHEST_PROTOCOL)
        output.close()

    @staticmethod
    def load_pickle(path: str):
        output = open(path, 'rb')
        filament = pickle.load(output)
        output.close()
        return filament
