import numpy as np
from typing import Optional
from Bio.SeqIO.FastaIO import FastaIterator
from more_itertools import sliding_window

import utils.regex as bioreg


class Genome(object):
    """
    Class representing a genome and its sequences.

    Parameters
    ----------
    name : str
        Name of the Genome object, for instance: 'yeast genome'.
    read_format : str
        The format of file containing sequences (fasta, fastq etc ...).
    description : str, optional
        Additional information about this genome.

    Attributes
    ----------
    chr_sequences : dict
        DNA sequence per chromosome.

    """
    def __init__(
            self,
            name: str,
            read_format: str,
            description: Optional[str] = None
    ):

        self.name = name
        self.description = description
        self.read_format = read_format
        self.chr_sequences: dict = {}

    def import_chr_sequences(self, path: str):
        """
        Import the sequence of the genome and store them into a dict.

        Keys are the chromosomes and values are the sequences.

        Parameters
        ----------
        path : str
            Path to the reads.

        """
        genome = open(path, "r")
        chr_sequences = {}
        for record in FastaIterator(genome):
            chr_id = record.id
            seq = record.seq.lower()
            rc_seq = bioreg.reverse_complement(seq)
            chr_sequences[chr_id] = (str(seq), str(rc_seq))
        genome.close()
        self.chr_sequences = chr_sequences

    def split_sequences_into_kmers(self, kmer_size):
        """
        Splits sequences into kmers.

        Parameters
        ----------
        kmer_size : int
            Size of the kmer.

        Returns
        -------
        dict
            A dictionary with chromosome names as keys and generators that yield kmers as values.
        """
        haystack = {}
        for chrom, strands in self.chr_sequences.items():
            forward, reverse = strands
            split_forward_array = np.empty(len(forward)-kmer_size+1, dtype=f"<U{kmer_size+1}")
            split_reverse_array = np.empty(len(reverse)-kmer_size+1, dtype=f"<U{kmer_size+1}")

            for i in range(len(forward) - kmer_size + 1):
                split_forward_array[i] = forward[i: i + kmer_size]
                split_reverse_array[i] = reverse[i: i + kmer_size]

            haystack[chrom] = (split_forward_array, split_reverse_array)

        return haystack
