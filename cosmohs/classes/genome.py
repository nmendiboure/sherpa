import os
import pickle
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
            chr_sequences[chr_id] = (seq, rc_seq)
        genome.close()
        self.chr_sequences = chr_sequences

    def dump_pickle(self, output_dir: str):
        """
        Export the Genome object into a binary pickle object.

        Parameters
        ----------
        output_dir : str
            Directory path to store the pickle file.

        """
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, self.name+'.gnm')
        output = open(path, 'wb')
        pickle.dump(self, output, protocol=pickle.HIGHEST_PROTOCOL)
        output.close()

    @staticmethod
    def load_pickle(path: str):
        """
        Load a Genome object from a binary pickle file.

        Parameters
        ----------
        path : str
            Path to the binary pickle file.

        Returns
        -------
        Genome
            The loaded Genome object.

        """
        output = open(path, 'rb')
        genome: Genome = pickle.load(output)
        output.close()
        return genome

    @staticmethod
    def create_genome_object(
            name: str,
            file_path: str,
            read_format: str,
            desc: str,
            output_dir,
            void: bool = True
    ):
        my_genome: Genome = Genome(name=name, read_format=read_format, description=desc)
        my_genome.import_chr_sequences(file_path)
        my_genome.dump_pickle(output_dir=output_dir)

        if not void:
            return my_genome
        else:
            return
