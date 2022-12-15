
from typing import Optional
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


if __name__ == '__main__':
    """"
    #####################################################################
    #######             PREPARE THE YEAST GENOME                  #######
    #####################################################################
    """
    yeast_genome = Genome(name='yeast', read_format='fasta', description='S288c-R64-2-1-v2014')
    yeast_genome.import_chr_sequences('../../data/yeast-genome/S288c-R64-2-1-v2014/Genome_S288c.fa')
    yeast_genome.to_pickle(path='../../../data/lys2/pickle/')

    """"
    #####################################################################
    #######              PREPARE THE FILAMENT(S)                  #######
    #####################################################################
    """

    with open('../../../data/lys2/sequences.txt', 'r') as f:
        seq2000, seq1000, seq500 = f.readlines()
    f.close()

    seq2000 = str.lower(seq2000.split('\n')[0])
    LY = Filament(sequence=seq2000, name='LY', uid='2000')
    LY.split_filament_microhomologies(microhomology_size=8)
    LY.compute_microhomologies_attributes(genome=yeast_genome, bin_size=20000)
    LY.to_pickle(path='../../../data/lys2/pickle/')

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
