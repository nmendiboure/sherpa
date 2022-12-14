import re
import numpy as np
import random as rnd
from typing import Optional, Tuple, List
from Bio.SeqIO.FastaIO import FastaIterator

import src.simulation.utils.tools as tools


class Genome(object):
    def __init__(self,
                 name: str,
                 read_format: str,
                 description: Optional[str] = None):

        """
        :param name: str, name of the Genome object, for instance : 'yeast genome'
        :param read_format: str, the format of file containing sequences (fasta, fastq etc ...)
        :param description: str, additional information about this genome
        """
        #   sequence : str, DNA sequence of the whole genome
        #   chr_sequence : dict, DNA sequence per chromosome
        self.name = name
        self.description = description
        self.format = read_format
        self.sequence: str = ''
        self.chr_sequences: dict = {}

    def import_chr_sequences(self, path: str):
        """
        :param path: str, path to the reads
        """
        #   Import the sequence of the genome and store them into a dict
        #   Keys are the chromosomes and values are the sequences
        genome = open(path, "r")
        chr_sequences = {}
        for record in FastaIterator(genome):
            chr_id = record.id
            seq = str(record.seq).lower()
            rc_seq = tools.reverse_complement(seq)
            chr_sequences[chr_id] = {'5to3': seq, '3to5': rc_seq}
        genome.close()
        self.chr_sequences = chr_sequences

    def to_pickle(self, path: str):
        """
        :param path: str, path for the output file
        """
        #   Save to Genome object as a binary file called pickle
        file_name = path + self.name + '_genome_object.pickle'
        tools.dump_pickle(self, file_name)


class Filament(object):
    def __init__(self,
                 sequence: str,
                 uid: Optional[int | str],
                 name: str):
        """
        :param sequence: str, DNA sequence of the invading filament
        :param uid: int | str, unique identifier of the filament
        :param name: str, name of the filament
        """

        #   length : int, total length of the filament sequence
        #   microhomologies: list, contains all microhomologies present of the filament, each as Microhomology object,
        #       with their own attributes
        #   mh.sequences : list,  sequences of all microhomologies
        #   mh_occurrences : list, number of occurrences in the genome for each microhomology
        #   mh_probabilities : list, probability of to be chosen for each microhomology
        self.sequence: str = sequence
        self.uid: str | int = uid
        self.length: int = len(self.sequence)
        self.name: str = name
        self.microhomologies: List[MicroHomology] = []
        self.mh_sequences: List[str] = []
        self.mh_occurrences: List[int] = []
        self.mh_probabilities: List[int] | np.ndarray = []

    def split_filament_microhomologies(self, microhomology_size: int):
        """
        param microhomology_size: int, number of nts that composes a microhomology sequence
        """

        #   Split the filament sequence in microhomologies of size x
        #   A fragment of size N will have (N - 7)/x possible microhomologies
        microhomologies_list = []
        microhomologies_sequences = []
        seq = self.sequence
        start = microhomology_size - 1
        for i in range(start, len(seq), 1):
            current_mh_seq = seq[i - start:i + 1].lower()
            current_mh_uid = i - start
            microhomologies_sequences.append(current_mh_seq)
            microhomologies_list.append(MicroHomology(sequence=current_mh_seq, uid=current_mh_uid))
        self.mh_sequences = microhomologies_sequences
        self.microhomologies = microhomologies_list

    def compute_microhomologies_attributes(self, genome: Genome, bin_size: int):
        """
        :param genome: Genome, genome of the donor
        :param bin_size: int, bins are regular range of chromosomal regions
        """

        #   For each microhomology, compute its attributes such as occurrences in genome, per chromosome,
        #       chromosome locations etc ...
        mh_occurrences = []
        for mh in self.microhomologies:
            mh.compute_frequencies_and_occurrences(genome=genome, bin_size=bin_size)
            mh_occurrences.append(mh.genome_freq)
        mh_probs = mh_occurrences / np.sum(mh_occurrences)
        self.mh_occurrences = mh_occurrences
        self.mh_probabilities = mh_probs

    def to_pickle(self, path):
        #   Export the Filament object into a binary pickle object
        file_name = path + self.name + '_filament_object.pickle'
        tools.dump_pickle(self, file_name)


class MicroHomology(object):
    def __init__(self, sequence: str, uid: str | int):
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
        self.sequence: str = sequence.lower()
        self.uid: str | int = uid
        self.genome_freq: int = 0
        self.chr_freq: dict = {}
        self.bins_freq: dict = {}
        self.bins_locations: dict = {}

    def compute_frequencies_and_occurrences(self, genome: Genome, bin_size: int):
        """
        :param genome: Genome, genome of the donor
        :param bin_size: int, bins are regular range of chromosomal regions
        """
        genome_count = 0
        chr_count = {}
        bins_count = {}
        bins_locations = {}
        pattern = re.compile(r'(?=('+self.sequence+'))')
        if self.uid % 10 == 0:
            print('MicroHomology :', self.uid, self.sequence)
        for ii_chr in genome.chr_sequences.keys():
            chr_counter = 0
            seq = genome.chr_sequences[ii_chr]['5to3']
            rc_seq = genome.chr_sequences[ii_chr]['3to5']
            nb_bins = len(seq) // bin_size + 1
            for ii_bin in range(0, nb_bins, 1):
                start = ii_bin * bin_size
                stop = (ii_bin + 1) * bin_size
                bin_id = ii_chr + '_' + str(start) + '_' + str(stop)
                bin_seq = seq[start:stop + 8]
                bin_rc_seq = rc_seq[start:stop + 8]

                pos = [m.start() for m in re.finditer(pattern=pattern, string=bin_seq)]
                rc_pos = [m.start() for m in re.finditer(pattern=pattern, string=bin_rc_seq)]

                bin_counter = len(pos) + len(rc_pos)
                if bin_counter > 0:
                    bins_locations[bin_id] = {'5to3': pos, '3to5': rc_pos}
                    bins_count[bin_id] = bin_counter
                    chr_counter += bin_counter

            chr_count[ii_chr] = chr_counter
            genome_count += chr_counter

        #   Stored the results as Microhomology self attributes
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

    def to_pickle(self, path):
        #   Save the Microhomology object as pickle binary file
        file_name = path + self.sequence + '_microhomology_object.pickle'
        tools.dump_pickle(self, file_name)


class Fragment(object):
    def __init__(self, sequence, uid):
        """
        :param sequence: str, sequence of the fragment
        :param uid: int, unique identifier of the fragment
        """
        #   A fragment is a section of the filament that has been bound to a DNA molecule, maybe a donor
        #   maybe not, somewhere in the genome.
        #   A microhomology is thus a fragment, and in fact the fragment uid will be the same as the microhomolgy uid
        #   Then a fragment is a microhomology that may have been extended / elongated (cf tethering), or not

        #   positions : list, contains all the position of the fragment on the filament
        #   span : list, contains the first and last position of the fragment on the filament
        #   mismatches_positions : list, among the position of the fragment, which ones, if there are, are
        #       heterologous, ie the corresponding nucleotide is not the same on filament than on the donor
        #   donor_locations : list, contains all the positions, strand and chromosome of the DNA molecule or donor
        #           with which the fragment is associated
        #   donor_bin : str, contains chromosomal bin regions where the fragment is associated with in the genome
        #   donor_type : str, says if the DNA molecule associated to our fragment is good enough to be considered
        #       as a potential donor, for recombination
        #   extendable : str, 'yes' or 'no' or 'nomore' generally, says if the fragment is extendable
        #       at both of its sequence (5' and 3'), cf is_extendable function in core
        #   invaded : str, 'yes' or 'no' generally, says if the fragment has been zipped, i.e., if a rad54 has formed
        #       a Dloop on this filament
        self.sequence = sequence
        self.uid = uid
        self.size = len(self.sequence)
        self.positions = np.array([], dtype=int)
        self.span = np.array([], dtype=int)
        self.mismatches_positions = np.array([], dtype=int)
        self.donor_locations = np.array([], dtype=int)
        self.creation_time = 0
        self.donor_bin = 'null'
        self.donor_type = 'null'
        self.ends_type = 'null'
        self.extendable = 'no'
        self.invaded = 'no'

    def deepcopy(self):
        copy_object = Fragment(sequence=self.sequence, uid=self.uid)
        copy_object.size = self.size
        copy_object.positions = np.array(self.positions, copy=True)
        copy_object.span = np.array(self.span, copy=True)
        copy_object.mismatches_positions = np.array(self.mismatches_positions, copy=True)
        copy_object.donor_locations = np.array(self.donor_locations, copy=True)
        copy_object.creation_time = self.creation_time
        copy_object.donor_bin = self.donor_bin
        copy_object.donor_type = self.donor_type
        copy_object.ends_type = self.ends_type
        copy_object.extendable = self.extendable
        copy_object.invaded = self.invaded
        return copy_object

    def get_donor_information(self, genome: Genome) -> Tuple:
        """
        :param genome: Genome, genome of the donor
        :return: tuple, contains chromosome number, chromosome dna sequence, strand sense, position of match
            and bin of match
        """

        #   Allow to split a string like 'chr5_5to3_56003' into 'chr5' + '5to3' + '56003' + 'chr5_50000_60000'
        #   And get the sequence of the host chromosome
        donor_location = self.donor_locations
        donor_bin = self.donor_bin
        donor_chr_id, donor_direction, donor_pos = donor_location[0].split('_')
        donor_pos = int(donor_pos)
        donor_chr_seq = ''
        if donor_direction == '5to3':
            donor_chr_seq = genome.chr_sequences[donor_chr_id]['5to3']
        elif donor_direction == '3to5':
            donor_chr_seq = genome.chr_sequences[donor_chr_id]['3to5']
        return donor_chr_id, donor_chr_seq, donor_direction, donor_pos, donor_bin


class Dloop(object):
    def __init__(self, uid):
        """
        :param uid: int, unique identifier of the Dloop object, generally is the position of the translocating rad54
        """

        #   fragment_uid : int, unique identifier of the fragment that is involved in that Dloop
        #   span : list, first and last position of the dloop, generally also first and last position of the fragment
        #   size : int, length of the dloop, i.e., number of zipped positions
        #   type : str, says if the dloop is complete, i.e., rad54 to rad54 or rad54 to rdh54, called 'potential' donor
        #       of if the dloop is not finished, like rad54 to a mismatch, called 'partial' donor
        #   comp : str, compositions of the dloop, such as 'rad54rad54', or '0rad54' or 'mmrad54' or 'rdh54rad54' etc.
        #   donor_locations : list, contains all the positions of the donor associated in that dloop
        self.fragment_uid: int = 0
        self.creation_time: int = 0
        self.uid: int = uid
        self.span: np.ndarray = np.array([0, 0], dtype=int)
        self.size: int = 0
        self.type: str = 'null'
        self.comp: str = 'null'
        self.donor_locations: np.ndarray = np.array(['', ''], dtype='<U20')
        self.donor_bin: str = 'null'

    def deepcopy(self):
        copy_object = Dloop(uid=self.uid)
        copy_object.fragment_uid = self.fragment_uid
        copy_object.creation_time = self.creation_time
        copy_object.span = np.array(self.span, copy=True)
        copy_object.size = self.size
        copy_object.type = self.type
        copy_object.comp = self.comp
        copy_object.donor_locations = np.array(self.donor_locations, copy=True)
        copy_object.donor_bin = self.donor_bin
        return copy_object


if __name__ == '__main__':
    """"
    #####################################################################
    #######             PREPARE THE YEAST GENOME                  #######
    #####################################################################
    """
    yeast_genome = Genome(name='yeast', read_format='fasta', description='S288c-R64-2-1-v2014')
    yeast_genome.import_chr_sequences('../../data/yeast-genome/S288c-R64-2-1-v2014/Genome_S288c.fa')
    yeast_genome.to_pickle(path='../../data/lys2/pickle/')

    """"
    #####################################################################
    #######              PREPARE THE FILAMENT(S)                  #######
    #####################################################################
    """

    with open('../../data/lys2/sequences.txt', 'r') as f:
        seq2000, seq1000, seq500 = f.readlines()
    f.close()

    seq2000 = str.lower(seq2000.split('\n')[0])
    LY = Filament(sequence=seq2000, name='LY', uid='2000')
    LY.split_filament_microhomologies(microhomology_size=8)
    LY.compute_microhomologies_attributes(genome=yeast_genome, bin_size=20000)
    LY.to_pickle(path='../../data/lys2/pickle/')

    #
    # seq1000 = str.lower(seq1000.split('\n')[0])
    # L = Filament(sequence=seq1000, name='L', uid='1000')
    # L.split_filament_microhomologies(microhomology_size=8)
    # L.compute_microhomologies_attributes(genome=yeast_genome, bin_size=10000)
    # L.to_pickle(path='../data/lys2/pickle/')
    #
    # seq500 = str.lower(seq500.split('\n')[0])
    # L500 = Filament(sequence=seq500, name='L500', uid='500')
    # L500.split_filament_microhomologies(microhomology_size=8)
    # L500.compute_microhomologies_attributes(genome=yeast_genome, bin_size=10000)
    # L500.to_pickle(path='../data/lys2/pickle/')

    # del f, seq2000, seq1000, seq500, L500, L, LY, yeast_genome

    print("--- DONE ---")
