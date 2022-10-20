import re
import pickle
import numpy as np
from typing import Optional
from Bio.SeqIO.FastaIO import FastaIterator
from utils import reverse_complement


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
        self.bins_sequences = None

    def import_sequences(self, path: str):
        genome = open(path, "r")
        chr_sequences = {}
        for record in FastaIterator(genome):
            chr_id = record.id
            seq = str(record.seq).lower()
            chr_sequences[chr_id] = seq
        genome.close()
        self.chr_sequences = chr_sequences
        self.sequence = ''.join(chr_sequences.values())

    def parse_into_bins_sequences(self, bin_size: int):
        bins_sequences = {}
        for ii_chr in self.chr_sequences.keys():
            seq = self.chr_sequences[ii_chr]
            nb_bins = len(seq) // bin_size + 1
            for ii_bin in range(0, nb_bins, 1):
                start = ii_bin * bin_size
                stop = (ii_bin + 1) * bin_size
                bin_id = ii_chr + '_' + str(start) + '_' + str(stop)
                bin_seq = seq[start:stop]
                bins_sequences[bin_id] = bin_seq
        self.bins_sequences = bins_sequences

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
            current_mh_uid = i
            microhomologies_sequences.append(current_mh_seq)
            microhomologies_list.append(MicroHomology(sequence=current_mh_seq,
                                                      uid=current_mh_uid))

        self.mh_sequences = microhomologies_sequences
        self.microhomologies = microhomologies_list

    def compute_microhomologies_attributes(self, genome: Genome, bin_size: int):
        mh_occurrences = []
        for mh in self.microhomologies:
            mh.compute_freq_genome(genome=genome)
            mh.compute_freq_chr(genome=genome)
            mh.compute_freq_bins(genome=genome, bin_size=bin_size)
            mh.search_occurrence_position(genome=genome, bin_size=bin_size)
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
        self.bins_locations = None

    def compute_freq_genome(self, genome: Genome):
        count = 0
        for ii_chr in genome.chr_sequences.keys():
            seq = genome.chr_sequences[ii_chr]
            revcomp_seq = reverse_complement(sequence=seq)
            count += len(re.findall(pattern=self.sequence, string=genome.chr_sequences[ii_chr]))
            count += len(re.findall(pattern=self.sequence, string=revcomp_seq))
        self.genome_freq = count

    def compute_freq_chr(self, genome: Genome):
        chr_count = {}
        for ii_chr in genome.chr_sequences.keys():
            count = 0
            seq = genome.chr_sequences[ii_chr]
            revcomp_seq = reverse_complement(sequence=seq)
            count += len(re.findall(pattern=self.sequence, string=seq))
            count += len(re.findall(pattern=self.sequence, string=revcomp_seq))
            chr_count[ii_chr] = count
        self.chr_freq = chr_count

    def compute_freq_bins(self, genome: Genome, bin_size: int):
        bins_count = {}
        for ii_chr in genome.chr_sequences.keys():
            seq = genome.chr_sequences[ii_chr]
            revcomp_seq = reverse_complement(sequence=seq)
            nb_bins = len(seq) // bin_size + 1
            for ii_bin in range(0, nb_bins, 1):
                count = 0
                start = ii_bin * bin_size
                stop = (ii_bin + 1) * bin_size
                bin_id = ii_chr + '_' + str(start) + '_' + str(stop)
                bin_seq = seq[start:stop]
                bin_rcseq = revcomp_seq[start:stop]
                count += len(re.findall(pattern=self.sequence, string=bin_seq))
                count += len(re.findall(pattern=self.sequence, string=bin_rcseq))
                if seq[(ii_bin + 1) * bin_size - 8:(ii_bin + 1) * bin_size + 8].find(self.sequence) > -1:
                    count += 1

                if bin_rcseq[(ii_bin + 1) * bin_size - 8:(ii_bin + 1) * bin_size + 8].find(self.sequence) > -1:
                    count += 1
                bins_count[bin_id] = count
        self.bins_freq = bins_count

    def search_occurrence_position(self, genome: Genome, bin_size: int):
        chr_locations = {}
        bins_locations = {}
        for ii_chr in genome.chr_sequences.keys():
            seq = genome.chr_sequences[ii_chr]
            rc_seq = reverse_complement(sequence=seq)
            nb_bins = len(seq) // bin_size + 1
            pos = [m.start() for m in re.finditer(pattern=self.sequence, string=seq)]
            rc_pos = [m.start() for m in re.finditer(pattern=self.sequence, string=rc_seq)]
            chr_locations[ii_chr] = {'pos': pos, 'rc_pos': rc_pos}
            for ii_bin in range(0, nb_bins, 1):
                start = ii_bin * bin_size
                stop = (ii_bin + 1) * bin_size
                bin_id = ii_chr + '_' + str(start) + '_' + str(stop)
                bins_locations[bin_id] = {'pos': [], 'rc_pos': []}
            for pos5_3 in pos:
                q5_3 = pos5_3 // bin_size
                r5_3 = pos5_3 % bin_size
                current_bin_start = q5_3 * bin_size
                current_bin_stop = (q5_3 + 1) * bin_size
                current_bin_id = ii_chr + '_' + str(current_bin_start) + '_' + str(current_bin_stop)
                bins_locations[current_bin_id]['pos'].append(r5_3)
            for pos3_5 in rc_pos:
                q3_5 = pos3_5 // bin_size
                r3_5 = pos3_5 % bin_size
                current_bin_start = q3_5 * bin_size
                current_bin_stop = (q3_5 + 1) * bin_size
                current_bin_id = ii_chr + '_' + str(current_bin_start) + '_' + str(current_bin_stop)
                bins_locations[current_bin_id]['rc_pos'].append(r3_5)
        bins_locations = {k: v for k, v in bins_locations.items() if len(v['pos']) > 0 or len(v['rc_pos']) > 0}
        self.chr_locations = chr_locations
        self.bins_locations = bins_locations

    def to_pickle(self, path):
        fname = path + self.sequence + '_microhomology_object.pickle'
        with open(fname, 'wb') as file:
            pickle.dump(self, file)


if __name__ == '__main__':
    """"
    #####################################################################
    #######             PREPARE THE YEAST GENOME                  #######
    #####################################################################
    """
    yeast_genome = Genome(name='yeast', read_format='fasta', desctiption='S288c-R64-2-1-v2014')
    yeast_genome.import_sequences('../data/yeast-genome/S288c-R64-2-1-v2014/Genome_S288c.fa')
    yeast_genome.parse_into_bins_sequences(bin_size=10000)
    yeast_genome.to_pickle(path='../data/LYS2/Pickle/')

    """"
    #####################################################################
    #######              PREPARE THE FILAMENT(S)                  #######
    #####################################################################
    """

    with open('../data/LYS2/sequences.txt', 'r') as f:
        seq2000, seq1000, seq500 = f.readlines()
    f.close()

    seq2000 = str.lower(seq2000.split('\n')[0])
    LY = Filament(sequence=seq2000, name='LY', uid='2000')
    LY.split_filament_microhomologies(microhomology_size=8)
    LY.search_self_microhomologies()
    LY.compute_microhomologies_attributes(genome=yeast_genome, bin_size=10000)
    LY.to_pickle(path='../data/LYS2/Pickle/')

    seq1000 = str.lower(seq1000.split('\n')[0])
    L = Filament(sequence=seq1000, name='L', uid='1000')
    L.split_filament_microhomologies(microhomology_size=8)
    L.search_self_microhomologies()
    L.compute_microhomologies_attributes(genome=yeast_genome, bin_size=10000)
    L.to_pickle(path='../data/LYS2/Pickle/')

    seq500 = str.lower(seq500.split('\n')[0])
    L500 = Filament(sequence=seq500, name='L500', uid='500')
    L500.split_filament_microhomologies(microhomology_size=8)
    L500.search_self_microhomologies()
    L500.compute_microhomologies_attributes(genome=yeast_genome, bin_size=10000)
    L500.to_pickle(path='../data/LYS2/Pickle/')

    del f, seq2000, seq1000, seq500, L500, L, LY, yeast_genome

    print("--- DONE ---")
