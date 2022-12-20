import numpy as np
from typing import Optional, List
import src.simulation.utils.tools as tools
from src.simulation.classes.genome import Genome
from src.simulation.classes.microhomology import MicroHomology

import concurrent.futures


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
        self.microhomologies: List[MicroHomology] = []
        self.mh_sequences: List[str] = []
        self.mh_occurrences: List[int] = []
        self.mh_probabilities: List[int] | np.ndarray = []

    def split_filament_microhomologies(self, microhomology_size: int):
        """
        param microhomology_size: int, number of nts that composes a microhomology sequence
        """

        #   Split the filament sequence in microhomologies of size x
        #   A fragment of size N will have (N - 7)/x possible microhomologies
        microhomologies_list = []
        microhomologies_sequences = []
        seq = self.sequence
        start = microhomology_size - 1
        for i in range(start, len(seq), 1):
            current_mh_seq = seq[i - start:i + 1].lower()
            current_mh_uid = i - start
            microhomologies_sequences.append(current_mh_seq)
            microhomologies_list.append(MicroHomology(sequence=current_mh_seq, uid=current_mh_uid))
        self.mh_sequences = microhomologies_sequences
        self.microhomologies = microhomologies_list

    def compute_microhomologies_attributes(self, genome: Genome, bin_size: int, mode: str):
        """
        :param genome: Genome, genome of the donor
        :param bin_size: int, bins are regular range of chromosomal regions
        :param mode: str, if the function has to be run in parallel or in sequential mode
        """

        #   For each microhomology, compute its attributes such as occurrences in genome, per chromosome,
        #       chromosome locations etc ...
        mh_occurrences = []
        if mode == 'parallel' or mode == 'p':
            with concurrent.futures.ProcessPoolExecutor() as executor:
                futures = [executor.submit(
                    mh.compute_frequencies_and_occurrences, genome, bin_size, mode=mode
                ) for mh in self.microhomologies]
                concurrent.futures.wait(futures)

            results = [f.result() for f in futures]

            for mh, result in zip(self.microhomologies, results):
                if mh.uid == result[0]:
                    mh.genome_freq = result[1]
                    mh.chr_freq = result[2]
                    mh.bins_freq = result[3]
                    mh.bins_locations = result[4]
                    mh_occurrences.append(mh.genome_freq)
                else:
                    raise ValueError("The object identifier does not match the result")
        elif mode == 'sequential' or mode == 's':
            for mh in self.microhomologies:
                mh.compute_frequencies_and_occurrences(genome=genome, bin_size=bin_size, mode=mode)
                mh_occurrences.append(mh.genome_freq)

        mh_probs = mh_occurrences / np.sum(mh_occurrences)
        self.mh_occurrences = mh_occurrences
        self.mh_probabilities = mh_probs

    def to_pickle(self, path):
        #   Export the Filament object into a binary pickle object
        file_name = path + self.name + '_filament_object.pickle'
        tools.dump_pickle(self, file_name)
