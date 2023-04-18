import os
import pickle
from typing import Optional
from Bio.SeqIO.FastaIO import FastaIterator

import utils.regex as bioreg


class Genome(object):
    def __init__(
            self,
            name: str,
            read_format: str,
            description: Optional[str] = None
    ):

        """
        :param name: str, name of the Genome object, for instance : 'yeast genome'
        :param read_format: str, the format of file containing sequences (fasta, fastq etc ...)
        :param description: str, additional information about this genome
        """
        #   chr_sequence : dict, DNA sequence per chromosome
        self.name = name
        self.description = description
        self.read_format = read_format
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
            chr_sequences[chr_id] = (seq, rc_seq)
        genome.close()
        self.chr_sequences = chr_sequences

    def dump_pickle(self, output_dir: str):
        #   Export the Genome object into a binary pickle object
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, self.name+'.gnm')
        output = open(path, 'wb')
        pickle.dump(self, output, protocol=pickle.HIGHEST_PROTOCOL)
        output.close()

    @staticmethod
    def load_pickle(path: str):
        output = open(path, 'rb')
        filament = pickle.load(output)
        output.close()
        return filament
