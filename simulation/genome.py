import re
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

    def export_to_pickle(self, path: str):
        pass


class Filament(object):
    def __init__(self,
                 sequence: str,
                 uid: Optional[int | str],
                 length: int,
                 name: str,
                 microhomologies: Optional[np.ndarray] = np.array([]),
                 mh_occurrences: Optional[np.ndarray] = np.array([]),
                 mh_probs: Optional[np.ndarray] = np.array([]),
                 self_micros: Optional[dict] = None):

        self.sequence = sequence
        self.uid = uid
        self.length = length
        self.name = name
        self.microhomologies = microhomologies
        self.mh_length = 8
        self.mh_occurrences = mh_occurrences
        self.mh_probs = mh_probs
        self.self_micros = self_micros


class MicroHomology(object):
    def __init__(self, sequence: str, uid: int):

        self.sequence = sequence.lower()
        self.uid = uid
        self.genome_freq = None
        self.chr_freq = None
        self.bins_freq = None
        self.chr_locations = None
        self.bins_locations = None

    def doall(self, genome: Genome, bin_size: int):
        self.compute_freq_genome(genome=genome)
        self.compute_freq_chr(genome=genome)
        self.compute_freq_bins(genome=genome, bin_size=bin_size)
        self.search_occurrence_position(genome=genome, bin_size=bin_size)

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


if __name__ == '__main__':
    yeast_genome = Genome(name='yeast', read_format='fasta', desctiption='S288c-R64-2-1-v2014')
    yeast_genome.import_sequences('../data/yeast-genome/S288c-R64-2-1-v2014/Genome_S288c.fa')
    yeast_genome.parse_into_bins_sequences(bin_size=10000)
    mh = MicroHomology(sequence='atgactaa', uid=1)
    mh.doall(genome=yeast_genome, bin_size=10000)

    print("--- DONE ---")

