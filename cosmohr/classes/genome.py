from typing import Optional
from Bio.SeqIO.FastaIO import FastaIterator

import utils.tools as tools
import utils.regex as bioreg

import json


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
            seq = record.seq.lower()
            rc_seq = bioreg.reverse_complement(seq)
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

    def to_json(self, path: str):
        with open(path, 'w') as f:
            json.dump(self.__dict__, f)
