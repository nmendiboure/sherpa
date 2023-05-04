import os
import pickle

import numpy as np
import pandas as pd

import plotly.graph_objs as go
from plotly.subplots import make_subplots

from typing import Optional, List
from Bio.Seq import Seq

import classes.genome as genome
import classes.microhomology as microhomology


class Filament(object):
    """
    A class representing a filament section bound to a DNA molecule in the genome.

    Parameters
    ----------
    sequence : str
        DNA sequence of the invading filament.
    name : str
        Name of the filament.

    Attributes
    ----------
    sequence : str
        DNA sequence of the invading filament.
    length : int
        Total length of the filament sequence.
    name : str
        Name of the filament.
    microhomologies : List[microhomology.MicroHomology]
        List containing all microhomologies present in the filament, each as a Microhomology object,
        with their own attributes.
    micro_sequences : List[str]
        List of sequences of all microhomologies.
    micro_occurrences : List[int]
        List of number of occurrences in the genome for each microhomology.
    micro_probabilities : List[int]
        List of probabilities of being chosen for each microhomology.
    contacts_bins : dict
        Dictionary containing information about the contact bins.
    """

    def __init__(self, sequence: str, name: str):
        self.sequence: str = sequence
        self.length: int = len(self.sequence)
        self.name: str = name
        self.microhomologies: List[microhomology.MicroHomology] = []
        self.micro_sequences: List[str] = []
        self.micro_occurrences: List[int] = []
        self.micro_probabilities: List[int] = []
        self.contacts_bins: dict = {}

    def split_filament_microhomologies(self, kmer_size: int):
        """
        Split the filament sequence in microhomologies of size kmer_size.

        Parameters
        ----------
        kmer_size : int
            Number of nucleotides that compose a microhomology sequence.
        """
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
        Compute attributes for each microhomology, such as occurrences in genome, per chromosome,
        chromosome locations, etc.

        Parameters
        ----------
        my_genome : Genome
            Genome of the donor.
        bin_size : int
            Bins are regular ranges of chromosomal regions.
        verbose : bool, optional
            To get more prints during operations.
        """

        micro_occurrences = []
        for micro in self.microhomologies:
            micro.compute_frequencies_and_occurrences(ref_genome=my_genome, bin_size=bin_size)
            micro_occurrences.append(micro.genome_count)
            if verbose:
                print(micro.uid)
        self.micro_occurrences = micro_occurrences
        self.micro_probabilities = [x / sum(micro_occurrences) for x in micro_occurrences]

    def make_contacts_bins(
            self,
            data_dir: str,
            binning: int
    ):
        """
        Create contact bins based on the provided data directory and binning.

        Parameters
        ----------
        data_dir : str
            Path to the data directory.
        binning : int
            Bins are regular ranges of chromosomal regions.
        """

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

        #   Compute the attribute MicroHomology.encountered_bins
        for mh in self.microhomologies:
            for chrom in mh.chr_bins_pos.keys():
                for binn in mh.chr_bins_pos[chrom].keys():
                    bin_name = f"{chrom}_{binn}_{binn + binning}"
                    mh.encountered_bins[bins_to_idx[bin_name]] = bin_name

    def dump_pickle(self, output_dir: str):
        """
        Export the Filament object into a binary pickle object.

        Parameters
        ----------
        output_dir : str
            Path to the output directory.
        """
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, self.name+'.fil')
        output = open(path, 'wb')
        pickle.dump(self, output, protocol=pickle.HIGHEST_PROTOCOL)
        output.close()

    @staticmethod
    def load_pickle(path: str):
        """
        Load a Filament object from a binary pickle object.

        Parameters
        ----------
        path : str
            Path to the binary pickle object.

        Returns
        -------
        filament : Filament
            Loaded Filament object from the binary pickle object.
        """
        output = open(path, 'rb')
        filament = pickle.load(output)
        output.close()
        return filament

    def microhomologies_distribution_scatter(self):
        occ = self.micro_occurrences
        uid = np.arange(len(occ))
        micro_size = len(self.microhomologies[0].sequence)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=uid, y=occ, mode='markers', marker=dict(size=3)))
        fig.update_layout(
            title="Microhomologies of size {0} occurrence's distribution in the whole genome".format(micro_size),
            xaxis_title="UID of microhomologies",
            yaxis_title="Number of occurrences in the genome")
        fig.show()

    def microhomologies_distribution_boxplot(self):
        micro_size = len(self.microhomologies[0].sequence)

        fig = make_subplots(rows=1, cols=1)
        fig.add_trace(go.Box(y=self.micro_occurrences, name='S.Cerevisiae'), row=1, col=1)
        fig.update_layout(
            title="Microhomologies of size {0} occurrence's distribution in the whole genome".format(micro_size),
            xaxis_title="",
            yaxis_title="Number of occurrence in the genome",
            yaxis_type="log")
        fig.show()

    @staticmethod
    def create_filament(
            ref_genome: genome.Genome,
            sequence: str,
            name: str,
            binning: int,
            microhomology_size: int,
            output_dir: str,
            verbose: bool = False,
            plot: bool = False,
            void: bool = True

    ):

        my_filament: Filament = Filament(sequence=sequence, name=name)
        my_filament.split_filament_microhomologies(kmer_size=microhomology_size)
        my_filament.compute_microhomologies_attributes(my_genome=ref_genome, bin_size=binning, verbose=verbose)
        my_filament.dump_pickle(output_dir=output_dir)

        if plot:
            my_filament.microhomologies_distribution_scatter()
            my_filament.microhomologies_distribution_boxplot()

        if not void:
            return my_filament
        else:
            return
