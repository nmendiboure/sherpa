import re
import pickle
import numpy as np
from typing import Optional, Tuple, List
from Bio.SeqIO.FastaIO import FastaIterator

from utils.tools import reverse_complement, choose_random_value_dict


class Genome(object):
    def __init__(self,
                 name: str,
                 read_format: str,
                 desctiption: Optional[str] = None):

        self.name = name
        self.description = desctiption
        self.format = read_format
        self.sequence = None
        self.chr_sequences = None

    def import_chr_sequences(self, path: str):
        genome = open(path, "r")
        chr_sequences = {}
        for record in FastaIterator(genome):
            chr_id = record.id
            seq = str(record.seq).lower()
            chr_sequences[chr_id] = seq
        genome.close()
        self.chr_sequences = chr_sequences

    def concatenate_chr_sequences(self):
        self.sequence = ''.join(self.chr_sequences.values())

    def to_pickle(self, path: str):
        fname = path + self.name + '_genome_object.pickle'
        with open(fname, 'wb') as file:
            pickle.dump(self, file)


class Filament(object):
    def __init__(self,
                 sequence: str,
                 uid: Optional[int | str],
                 name: str):

        self.sequence = sequence
        self.uid = uid
        self.length = len(self.sequence)
        self.name = name
        self.microhomologies = None
        self.mh_sequences = None
        self.mh_occurrences = None
        self.mh_probabilities = None
        self.self_micros = None

    def split_filament_microhomologies(self, microhomology_size: int):
        microhomologies_list = []
        microhomologies_sequences = []
        seq = self.sequence
        start = microhomology_size - 1
        for i in range(start, len(seq), 1):
            current_mh_seq = seq[i - start:i + 1].lower()
            current_mh_uid = i - start
            microhomologies_sequences.append(current_mh_seq)
            microhomologies_list.append(MicroHomology(sequence=current_mh_seq,
                                                      uid=current_mh_uid))

        self.mh_sequences = microhomologies_sequences
        self.microhomologies = microhomologies_list

    def compute_microhomologies_attributes(self, genome: Genome, bin_size: int):
        mh_occurrences = []
        for mh in self.microhomologies:
            mh.compute_frequencies_and_occurrences(genome=genome, bin_size=bin_size)
            mh_occurrences.append(mh.genome_freq)
        mh_probs = mh_occurrences / np.sum(mh_occurrences)
        self.mh_occurrences = mh_occurrences
        self.mh_probabilities = mh_probs

    def search_self_microhomologies(self):
        self_micros = {}
        for ii_mh, mh in enumerate(self.mh_sequences):
            positions = [s.start() for s in re.finditer(pattern=mh, string=self.sequence)]
            if positions not in self_micros.values() and len(positions) > 1:
                self_micros[ii_mh] = positions
        self.self_micros = self_micros

    def to_pickle(self, path):
        fname = path + self.name + '_filament_object.pickle'
        with open(fname, 'wb') as file:
            pickle.dump(self, file)


class MicroHomology(object):
    def __init__(self, sequence: str, uid: int):
        self.sequence = sequence.lower()
        self.uid = uid
        self.genome_freq = None
        self.chr_freq = None
        self.bins_freq = None
        self.chr_locations = None

    def compute_frequencies_and_occurrences(self, genome: Genome, bin_size: int):
        genome_count = 0
        chr_count = {}
        bins_count = {}
        chr_locations = {}
        print('MicroHomology :', self.uid, self.sequence)
        for ii_chr in genome.chr_sequences.keys():
            chr_counter = 0
            seq = genome.chr_sequences[ii_chr]
            rc_seq = reverse_complement(sequence=seq)
            pos = [m.start() for m in re.finditer(pattern=r'(?=('+self.sequence+'))', string=seq)]
            rc_pos = [m.start() for m in re.finditer(pattern=r'(?=('+self.sequence+'))', string=rc_seq)]
            chr_locations[ii_chr] = {'5to3': pos, '3to5': rc_pos}
            chr_counter += len(pos) + len(rc_pos)
            chr_count[ii_chr] = chr_counter
            genome_count += chr_counter
            nb_bins = len(seq) // bin_size + 1
            for ii_bin in range(0, nb_bins, 1):
                bin_counter = 0
                start = ii_bin * bin_size
                stop = (ii_bin + 1) * bin_size
                bin_id = ii_chr + '_' + str(start) + '_' + str(stop)
                bin_seq = seq[start:(stop+8)]
                bin_rcseq = rc_seq[start:(stop+8)]
                bin_counter += len(re.findall(pattern=r'(?=('+self.sequence+'))', string=bin_seq))
                bin_counter += len(re.findall(pattern=r'(?=('+self.sequence+'))', string=bin_rcseq))
                bins_count[bin_id] = bin_counter

        bins_count = {k: v for k, v in bins_count.items() if v > 0}
        self.genome_freq = genome_count
        self.chr_freq = chr_count
        self.bins_freq = bins_count
        self.chr_locations = chr_locations

    def get_location_within_bin(self, current_bin: str):
        if current_bin not in self.bins_freq.keys():
            return None
        else:
            all_candidates = {}
            chr_id, bin_start, bin_end = current_bin.split('_')
            bin_positions = np.arange(int(bin_start), int(bin_end)+8)
            candidates_5_to_3 = [c for c in self.chr_locations[chr_id]['5to3'] if c in bin_positions]
            candidates_3_to_5 = [c for c in self.chr_locations[chr_id]['3to5'] if c in bin_positions]
            for pos in candidates_5_to_3:
                all_candidates['5to3'] = pos
            for rc_pos in candidates_3_to_5:
                all_candidates['3to5'] = rc_pos
            if len(all_candidates) == 0:
                print('BUGGS')
            chosen_location = choose_random_value_dict(all_candidates)
            res = chr_id + '_' + list(chosen_location.keys())[0] + '_' + str(list(chosen_location.values())[0])
            return res

    def to_pickle(self, path):
        fname = path + self.sequence + '_microhomology_object.pickle'
        with open(fname, 'wb') as file:
            pickle.dump(self, file)


class Fragment(object):
    def __init__(self, sequence, uid):
        self.sequence = sequence
        self.uid = uid
        self.size = len(self.sequence)
        self.positions = np.array([], dtype=int)
        self.span = np.array([], dtype=int)
        self.mismatches_positions = np.array([], dtype=int)
        self.donor_locations = np.array([], dtype=int)
        self.donor_bins = 'null'
        self.donor_type = 'null'
        self.extendable = 'no'
        self.invaded = 'no'

    def get_donor_information(self, genome: Genome) -> Tuple:
        donor_location = self.donor_locations
        donor_bin = self.donor_bins
        donor_chr_id, donor_direction, donor_pos = donor_location[0].split('_')
        donor_pos = int(donor_pos)
        donor_chr_seq = ''
        if donor_direction == '5to3':
            donor_chr_seq = genome.chr_sequences[donor_chr_id]
        elif donor_direction == '3to5':
            donor_chr_seq = reverse_complement(genome.chr_sequences[donor_chr_id])
        return donor_chr_id, donor_chr_seq, donor_direction, donor_pos, donor_bin


class Dloop(object):
    def __init__(self, uid):
        self.fragment_uid: int = 0
        self.uid: int = uid
        self.span = List[int]
        self.size: int = 0
        self.type: str = 'null'
        self.comp: str = 'null'
        self.donor_locations: List[str] = []


if __name__ == '__main__':
    # """"
    # #####################################################################
    # #######             PREPARE THE YEAST GENOME                  #######
    # #####################################################################
    # """
    # yeast_genome = Genome(name='yeast', read_format='fasta', desctiption='S288c-R64-2-1-v2014')
    # yeast_genome.import_chr_sequences('../data/yeast-genome/S288c-R64-2-1-v2014/Genome_S288c.fa')
    # yeast_genome.to_pickle(path='../data/LYS2/Pickle/')
    #
    # """"
    # #####################################################################
    # #######              PREPARE THE FILAMENT(S)                  #######
    # #####################################################################
    # """
    #
    # with open('../data/LYS2/sequences.txt', 'r') as f:
    #     seq2000, seq1000, seq500 = f.readlines()
    # f.close()
    #
    # seq2000 = str.lower(seq2000.split('\n')[0])
    # LY = Filament(sequence=seq2000, name='LY', uid='2000')
    # LY.split_filament_microhomologies(microhomology_size=8)
    # LY.search_self_microhomologies()
    # LY.compute_microhomologies_attributes(genome=yeast_genome, bin_size=10000)
    # LY.to_pickle(path='../data/LYS2/Pickle/')
    #
    # seq1000 = str.lower(seq1000.split('\n')[0])
    # L = Filament(sequence=seq1000, name='L', uid='1000')
    # L.split_filament_microhomologies(microhomology_size=8)
    # L.search_self_microhomologies()
    # L.compute_microhomologies_attributes(genome=yeast_genome, bin_size=10000)
    # L.to_pickle(path='../data/LYS2/Pickle/')
    #
    # seq500 = str.lower(seq500.split('\n')[0])
    # L500 = Filament(sequence=seq500, name='L500', uid='500')
    # L500.split_filament_microhomologies(microhomology_size=8)
    # L500.search_self_microhomologies()
    # L500.compute_microhomologies_attributes(genome=yeast_genome, bin_size=10000)
    # L500.to_pickle(path='../data/LYS2/Pickle/')
    #
    # del f, seq2000, seq1000, seq500, L500, L, LY, yeast_genome

    # mh = MicroHomology(sequence='aagaaaaa', uid=1921)
    # mh.compute_frequencies_and_occurrences(genome=yeast_genome, bin_size=10000)

    print("--- DONE ---")
