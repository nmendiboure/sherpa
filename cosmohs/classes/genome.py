from typing import Optional
from Bio.SeqIO.FastaIO import FastaIterator

import utils.regex as bioreg


class Genome(object):
    """
    Class representing a genome and its sequences.

    Parameters
    ----------
    name : str
        Name of the Genome object, for instance: 'yeast genome'.
    description : str, optional
        Additional information about this genome.

    Attributes
    ----------
    chr_sequences : dict
        DNA sequence per chromosome.

    """
    def __init__(
            self,
            name: Optional[str] = None,
            description: Optional[str] = None
    ):

        self._name = name
        self._description = description
        self.chr_sequences: dict = {}
        self.chr_lengths: dict = {}

    @property
    def name(self):
        return self._name

    @property
    def desc(self):
        return self._description

    def read_file(self, path: str):
        genome = open(path, "r")
        chr_sequences = {}
        for record in FastaIterator(genome):
            chr_id = record.id
            seq = record.seq.lower()
            self.chr_lengths[chr_id] = len(seq)
            rc_seq = bioreg.reverse_complement(seq)
            chr_sequences[chr_id] = (str(seq), str(rc_seq))
        genome.close()
        self.chr_sequences = chr_sequences
