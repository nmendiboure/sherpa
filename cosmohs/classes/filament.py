import os
import pickle

import numpy as np
from typing import Optional, List
from Bio.Seq import Seq

import classes.genome as genome
import classes.microhomology as microhomology


class Filament(object):
    def __init__(self,
                 sequence: str,
                 uid: Optional[int | str],
                 name: str):
        """
        :param sequence: str, DNA sequence of the invading filament
        :param uid: int | str, unique identifier of the filament
        :param name: str, name of the filament
        """

        #   length : int, total length of the filament sequence
        #   microhomologies: list, contains all microhomologies present of the filament, each as Microhomology object,
        #       with their own attributes
        #   mh.sequences : list,  sequences of all microhomologies
        #   mh_occurrences : list, number of occurrences in the genome for each microhomology
        #   mh_probabilities : list, probability of to be chosen for each microhomology
        self.sequence: str = sequence
        self.uid: str | int = uid
        self.length: int = len(self.sequence)
        self.name: str = name
        self.microhomologies: List[microhomology.MicroHomology] = []
        self.micro_sequences: List[str] | np.array = []
        self.micro_occurrences: List[int] | np.array = []
        self.micro_probabilities: List[int] | np.array = []

    def split_filament_microhomologies(self, kmer_size: int):
        """
        param microhomology_size: int, number of nts that composes a microhomology sequence
        """

        #   Split the filament sequence in microhomologies of size x
        #   A fragment of size N will have (N - 7)/x possible microhomologies

        microhomologies_list = []
        microhomologies_sequences = []
        for i in range(self.length - kmer_size + 1):
            micro_seq = Seq(self.sequence[i: i + kmer_size])
            microhomologies_sequences.append(micro_seq)
            microhomologies_list.append(microhomology.MicroHomology(sequence=micro_seq, uid=i))
        self.micro_sequences = microhomologies_sequences
        self.microhomologies = microhomologies_list

    def compute_microhomologies_attributes(
            self,
            genome: genome.Genome,
            bin_size: int,
            verbose: Optional[bool] = True
    ):
        """
        :param genome: Genome, genome of the donor
        :param bin_size: int, bins are regular range of chromosomal region
        :param verbose: bool, to get more prints during operations
        """

        #   For each microhomology, compute its attributes such as occurrences in genome, per chromosome,
        #       chromosome locations etc ...
        micro_occurrences = []
        for micro in self.microhomologies:
            micro.compute_frequencies_and_occurrences(ref_genome=genome, bin_size=bin_size)
            micro_occurrences.append(micro.genome_count)
            if verbose:
                print(micro.uid)
        mh_probs = micro_occurrences / np.sum(micro_occurrences)
        self.micro_occurrences = micro_occurrences
        self.micro_probabilities = mh_probs

    def dump_pickle(self, output_dir: str):
        #   Export the Filament object into a binary pickle object
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, self.name+'.fil')
        output = open(path, 'wb')
        pickle.dump(self, output, protocol=pickle.HIGHEST_PROTOCOL)
        output.close()

    @staticmethod
    def load_pickle(path: str):
        output = open(path, 'rb')
        filament = pickle.load(output)
        output.close()
        return filament

