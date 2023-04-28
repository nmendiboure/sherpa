import os
import pickle

import random as rnd
from Bio.Seq import Seq
import utils.tools as tools
import utils.regex as bioreg
import classes.genome as genome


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

    Methods
    --------
    compute_frequencies_and_occurrences(ref_genome, bin_size)
        Compute the frequency and occurrences of the microhomology in a reference genome.
    choose_location_within_bin(current_bin)
        Choose the exact position in a bin where the microhomology is matching the donor.
    dump_pickle(path)
        Export the MicroHomology object into a binary pickle object.
    load_pickle(path)
        Load a MicroHomology object from a binary pickle object.

    """

    def __init__(self, sequence: Seq, uid: int):
        """
        Parameters:
        ______________
        sequence: str
            wished sequence of the microhomology
        uid : int,
            wished unique identifier of the microhomology
        """
        self.sequence: Seq = sequence.lower()
        self.uid: str | int = uid
        self.genome_count: int = 0
        self.chr_count: dict = {}
        self.chr_bins_pos: dict = {}
        self.encountered_bins: dict = {}

    def compute_frequencies_and_occurrences(self, ref_genome: genome.Genome, bin_size: int):
        """
        Parameters:
        ______________
        ref_genome: Genome object
            genome of the donor
        bin_size: int
            bins are regular range of chromosomal region. size of bin in bp (e.g. 1000, 10000, 20000...)

        Returns
        -------
        None
        """
        chr_bins_pos = {}
        genome_count = 0
        chr_count: dict[str, int] = {}
        for chr_name, chr_sequence in ref_genome.chr_sequences.items():
            chr_counter = 0
            nb_bins = len(chr_sequence[0]) // bin_size + 1
            if chr_name not in chr_bins_pos:
                chr_bins_pos[chr_name] = {}
            for ii_bin in range(nb_bins):
                start = ii_bin * bin_size
                stop = (ii_bin + 1) * bin_size
                bin_seq = chr_sequence[0][start:stop + 8]
                bin_rc_seq = chr_sequence[1][start:stop + 8]

                pos = bioreg.find_kmers_index(bin_seq, self.sequence)
                rc_pos = bioreg.find_kmers_index(bin_rc_seq, self.sequence)
                bin_counter = len(pos) + len(rc_pos)
                if bin_counter > 0:
                    #   tuple : (5to3 positions, 3to5 positions)
                    chr_bins_pos[chr_name][start] = (pos, rc_pos)
                    chr_counter += bin_counter

            chr_count[chr_name] = chr_counter
            genome_count += chr_counter

        self.genome_count = genome_count
        self.chr_count = chr_count
        self.chr_bins_pos = chr_bins_pos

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

    def dump_pickle(self, path: str):
        """
        Export the MicroHomology object into a binary pickle object.

        Parameters
        ----------
        path : str
            The path of the output pickle file.

        Returns
        -------
        None
        """
        output_dir = os.path.dirname(path)
        os.makedirs(output_dir, exist_ok=True)
        output = open(path, 'wb')
        pickle.dump(self, output, protocol=pickle.HIGHEST_PROTOCOL)
        output.close()

    @staticmethod
    def load_pickle(path: str):
        """
        Load a MicroHomology object from a binary pickle file.

        Parameters
        ----------
        path : str
            The path of the input pickle file.

        Returns
        -------
        MicroHomology
            The loaded MicroHomology object.
        """
        output = open(path, 'rb')
        microhomology: MicroHomology = pickle.load(output)
        output.close()
        return microhomology
