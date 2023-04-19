import os
import pickle

import numpy as np
import pandas as pd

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
        self.contacts_bins: dict = {}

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
            my_genome: genome.Genome,
            bin_size: int,
            verbose: Optional[bool] = True
    ):
        """
        :param my_genome: Genome, genome of the donor
        :param bin_size: int, bins are regular range of chromosomal region
        :param verbose: bool, to get more prints during operations
        """

        #   For each microhomology, compute its attributes such as occurrences in genome, per chromosome,
        #       chromosome locations etc ...
        micro_occurrences = []
        for micro in self.microhomologies:
            micro.compute_frequencies_and_occurrences(ref_genome=my_genome, bin_size=bin_size)
            micro_occurrences.append(micro.genome_count)
            if verbose:
                print(micro.uid)
        mh_probs = micro_occurrences / np.sum(micro_occurrences)
        self.micro_occurrences = micro_occurrences
        self.micro_probabilities = mh_probs

    def make_contacts_bins(
            self,
            data_dir: str,
            binning: int
    ):

        #   Load contact matrix which has also been preprocessed.
        #   It is a concatenation of 1) Hi-C contact matrix between DSB break site and other bins in the genome
        #   and 2) the number of occurrence for each microhomologies of the filament
        #   in the genome wide (generally segment of 8 nts)
        path_to_contacts_bins_table = os.path.join(
            data_dir, f"inputs/{self.name}_mh_bins_proba_{binning//1000}kb.tsv")
        if os.path.exists(path_to_contacts_bins_table):
            df_contacts: pd.DataFrame = pd.read_table(path_to_contacts_bins_table, sep='\t')
        else:
            import preprocess.binning
            preprocess.binning.main(
                data_dir=data_dir,
                binning=binning,
                filament_name=self.name,
                microhomologies=self.microhomologies
            )
            df_contacts: pd.DataFrame = pd.read_table(path_to_contacts_bins_table, sep='\t')
        df_contacts.drop(columns="sequences", inplace=True)
        contact_bin_matrix: np.ndarray = df_contacts.to_numpy()

        #   idx_to_bins : bins_to_idx but keys become values and values become keys
        #   bins_to_idx : for instance 'chr1_0_10000' -> 0, 'chr1_10000_1_20000' -> 1 etc ..
        idx_to_bins: dict = {k: v for k, v in enumerate(df_contacts.columns)}
        bins_to_idx: dict = {v: k for k, v in idx_to_bins.items()}

        self.contacts_bins['matrix'] = contact_bin_matrix
        self.contacts_bins['bins_to_idx'] = bins_to_idx
        self.contacts_bins['idx_to_bins'] = idx_to_bins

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
