import numpy as np
import re
from typing import Optional
from Bio import SeqIO
from Bio.SeqIO.FastaIO import FastaIterator


class Fragment(object):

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

    def doall(self, genome_path: str, bin_size: int):
        self.compute_freq_genome(genome_path=genome_path)
        self.compute_freq_bins(genome_path=genome_path, bin_size=bin_size)
        self.compute_freq_chr(genome_path=genome_path)
        self.search_occurrence_position(genome_path=genome_path, bin_size=bin_size)

    def compute_freq_genome(self, genome_path: str):
        count = 0
        genome = open(genome_path, "r")
        for record in FastaIterator(genome):
            seq = str(record.seq).lower()
            revcomp_seq = str(record.reverse_complement().seq).lower()
            count += len(re.findall(pattern=self.sequence, string=seq))
            count += len(re.findall(pattern=self.sequence, string=revcomp_seq))

        genome.close()
        self.genome_freq = count

    def compute_freq_chr(self, genome_path: str):
        genome = open(genome_path, "r")
        chr_count = {}
        for record in SeqIO.parse(genome, "fasta"):
            count = 0
            chr_id = record.id
            seq = str(record.seq).lower()
            revcomp_seq = str(record.reverse_complement().seq).lower()
            count += len(re.findall(pattern=self.sequence, string=seq))
            count += len(re.findall(pattern=self.sequence, string=revcomp_seq))
            chr_count[chr_id] = count

        genome.close()
        self.chr_freq = chr_count

    def compute_freq_bins(self, genome_path, bin_size):
        genome = open(genome_path, "r")
        bins_count = {}
        for record in SeqIO.parse(genome, "fasta"):
            chr_id = record.id
            seq = str(record.seq).lower()
            rc_seq = str(record.reverse_complement().seq).lower()
            nb_bins = len(seq) // bin_size + 1

            for ii_bin in range(0, nb_bins, 1):
                count = 0
                start = ii_bin * bin_size
                stop = (ii_bin + 1) * bin_size
                bin_id = chr_id + '_' + str(start) + '_' + str(stop)
                bin_seq = seq[start:stop]
                bin_rcseq = rc_seq[start:stop]
                count += len(re.findall(pattern=self.sequence, string=bin_seq))
                count += len(re.findall(pattern=self.sequence, string=bin_rcseq))
                if seq[(ii_bin + 1) * bin_size - 8:(ii_bin + 1) * bin_size + 8].find(self.sequence) > -1:
                    count += 1

                if bin_rcseq[(ii_bin + 1) * bin_size - 8:(ii_bin + 1) * bin_size + 8].find(self.sequence) > -1:
                    count += 1
                bins_count[bin_id] = count

        genome.close()
        self.bins_freq = bins_count

    def search_occurrence_position(self, genome_path: str, bin_size: int):
        genome = open(genome_path, "r")
        chr_locations = {}
        bins_locations = {}
        for record in SeqIO.parse(genome, 'fasta'):
            chr_id = record.id
            seq = str(record.seq).lower()
            rc_seq = str(record.reverse_complement().seq).lower()
            pos = [m.start() for m in re.finditer(pattern=self.sequence, string=seq)]
            rc_pos = [m.start() for m in re.finditer(pattern=self.sequence, string=rc_seq)]
            chr_locations[chr_id] = {'pos': pos, 'rc_pos': rc_pos}

            nb_bins = len(seq) // bin_size + 1
            for ii_bin in range(0, nb_bins, 1):
                start = ii_bin * bin_size
                stop = (ii_bin + 1) * bin_size
                bin_id = chr_id + '_' + str(start) + '_' + str(stop)
                bins_locations[bin_id] = {'pos': [], 'rc_pos': []}

            for pos5_3 in pos:
                q5_3 = pos5_3 // bin_size
                r5_3 = pos5_3 % bin_size
                current_bin_start = q5_3 * bin_size
                current_bin_stop = (q5_3 + 1) * bin_size
                current_bin_id = chr_id + '_' + str(current_bin_start) + '_' + str(current_bin_stop)
                bins_locations[current_bin_id]['pos'].append(r5_3)

            for pos3_5 in rc_pos:
                q3_5 = pos3_5 // bin_size
                r3_5 = pos3_5 % bin_size
                current_bin_start = q3_5 * bin_size
                current_bin_stop = (q3_5 + 1) * bin_size
                current_bin_id = chr_id + '_' + str(current_bin_start) + '_' + str(current_bin_stop)
                bins_locations[current_bin_id]['rc_pos'].append(r3_5)

        genome.close()
        bins_locations = {k: v for k, v in bins_locations.items() if len(v['pos']) > 0 or len(v['rc_pos']) > 0}
        self.chr_locations = chr_locations
        self.bins_locations = bins_locations


if __name__ == '__main__':
    mh = MicroHomology(sequence='atgactaa', uid=1)
    mh.doall(genome_path="../data/yeast-genome/S288c-R64-2-1-v2014/Genome_S288c.fa", bin_size=10000)

    print("--- DONE ---")
