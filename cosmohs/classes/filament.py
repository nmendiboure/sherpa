import os
import pickle
import random
import numpy as np
import pandas as pd
import plotly.graph_objs as go
from plotly.subplots import make_subplots
from typing import Optional, List, Dict
from Bio.Seq import Seq

from utils.tools import varange

import classes.genome as genome
from classes.fragment import Fragment
import classes.microhomology as microhomology
from classes.dloop import Dloop
from classes.donor import Donor
from system.experiment import FilamentRecordData

from system.global_vars import GlobalVars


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
    fragments : Dict[int, Fragment]
        Dictionary containing Fragment objects with their unique identifiers as keys.
    dloops : Dict[int, Dloop]
        Dictionary containing Dloop objects with their unique identifiers as keys.
    length: int
        length of the filament (in bp)
    nb_rad54 : int
        Number of RAD54 proteins to place on the filament.
    nb_rdh54 : int
        Number of RDH54 proteins to place on the filament.
    rad54_positions : np.ndarray
        Numpy array of RAD54 protein positions on the filament.
    rad54_positions : np.ndarray
        Numpy array of RDH54 protein positions on the filament.
    rad54_rdh54_positions: np.ndarray
        Numpy array of RAD54 and RDH54 protein positions on the filament, in ascending order.
    forbidden_sites: set
        contains positions of newly placed rad54, and around them
        where microhomologies cannot bound (it prevents from overlapping).
    rad54_footprint : int
        Footprint size of the proteins on the filament.
    rad54_tolerance : int
        Tolerance of mismatches allowed inside a rad54.
        Generally, in the form of 1 mismatch allowed avery n nts
    """

    def __init__(self, sequence: str, name: str, micro_size: int):
        self.sequence: str = sequence
        self.length: int = len(self.sequence)
        self.name: str = name
        self.microhomology_size: int = micro_size
        self.microhomologies: List[microhomology.MicroHomology] = []
        self.micro_sequences: List[str] = []
        self.micro_occurrences: List[int] = []
        self.micro_probabilities: List[int] = []
        self.contacts_bins: dict = {}

        self.fragments: Dict[int: Fragment] = {}
        self.dloops: Dict[int: Dloop] = {}
        self.occupancy_state: np.ndarray = np.zeros(self.length, dtype=int)
        self.records: FilamentRecordData = FilamentRecordData()
        self.nb_rad54: int = 0
        self.nb_rdh54: int = 0
        self.rad54_rdh54_positions: np.ndarray = np.array([], dtype=int)
        self.rad54_positions: np.ndarray = np.array([], dtype=int)
        self.rdh54_positions: np.ndarray = np.array([], dtype=int)
        self.forbidden_sites: set = set()
        self.rad54_footprint = 0
        self.rad54_tolerance = 0

        self.global_vars = GlobalVars()

    def check_rad54_footprint(self):
        if self.rad54_footprint == 0:
            self.rad54_footprint = 1
        if self.rad54_footprint <= self.rad54_tolerance:
            self.rad54_tolerance = 1

    def clear_occupancies(self):
        self.fragments = {}
        self.dloops = {}
        self.occupancy_state = np.zeros(self.length, dtype=int)
        self.records = FilamentRecordData()
        self.nb_rad54 = 0
        self.nb_rdh54 = 0
        self.rad54_rdh54_positions = np.array([], dtype=int)
        self.rad54_positions = np.array([], dtype=int)
        self.rdh54_positions = np.array([], dtype=int)

    """
    #############################################
    Filament & Microhomologies related functions
    #############################################
    """

    def split_filament_microhomologies(self):
        """
        Split the filament sequence in microhomologies of size kmer_size.
        """
        microhomologies_list = []
        microhomologies_sequences = []
        for i in range(self.length - self.microhomology_size + 1):
            micro_seq = Seq(self.sequence[i: i + self.microhomology_size])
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

        my_filament: Filament = Filament(sequence=sequence, name=name, micro_size=microhomology_size)
        my_filament.split_filament_microhomologies()
        my_filament.compute_microhomologies_attributes(my_genome=ref_genome, bin_size=binning, verbose=verbose)
        my_filament.dump_pickle(output_dir=output_dir)

        if plot:
            my_filament.microhomologies_distribution_scatter()
            my_filament.microhomologies_distribution_boxplot()

        if not void:
            return my_filament
        else:
            return

    """
    ####################################
    RAD51 occupancies related functions
    ####################################
    """

    def find_open_sites(self) -> set:

        """
        Identify the free sites on the filament for microhomology binding.
        Returns
        -------
        set
            Set of indices for free sites on the filament, not already bound to something.
        """

        #   start + n = end
        n = self.microhomology_size - 1
        #   Minimum space between two MHs
        s = 3
        #   Get all possible sites of microhomology
        indices = set(np.arange(self.length - n))
        rm = set()

        #   Get al occupied sites, in the for of list[fragment_positions]
        #   For each fragment positions, take into account the n positions before the first one
        #   For each fragment positions, take into account the n positions after the last one
        occupied_pos = set()
        first_fragments_pos: np.ndarray = np.empty(len(self.fragments), dtype=int)
        last_fragments_pos: np.ndarray = np.empty(len(self.fragments), dtype=int)
        for i, fragment in enumerate(self.fragments.values()):
            positions = fragment.positions
            occupied_pos.update(positions)
            first_fragments_pos[i] = positions[0]
            last_fragments_pos[i] = positions[-1]

        #   Compute all the position either already occupied either that can not be occupied because to close to a
        #   microhomology (risk of overlapping)
        if len(occupied_pos) > 0:
            rm1 = occupied_pos
            rm2 = set(varange(first_fragments_pos, n + s))
            rm3 = set(varange(last_fragments_pos, n + s))
            rm.update(rm1)
            rm.update(rm2)
            rm.update(rm3)

        rm4 = self.forbidden_sites
        rm.update(rm4)
        new_indices = indices - rm
        return new_indices

    def get_binding_states(self, donors: List[Donor]):
        """
        Count the number of contacts in every genome bins.
        Calculate the number of bound, heterologous, and homologous nucleotides.
        Get the state of the filament for each nucleotide to see the dynamic along timepoints:
            0 : free site
            1 : heterologous but not invaded (no dloop at this point)
            2 : homologous but not invade
            3 : heterologous and invaded
            4 : homologous and invaded

        Returns
        -------
        Tuple
            bound : int,
            heterologous : int,
            homologous : int,
            bins_contacts : Dict
        """
        self.occupancy_state = np.zeros(self.length, dtype=np.int8)
        occupancy_mapping = {(False, False): 1, (True, False): 2, (False, True): 3, (True, True): 4}

        bins_contacts = {}
        for fragment in self.fragments.values():
            if fragment.donor_bin not in bins_contacts:
                bins_contacts[fragment.donor_bin] = 1
            else:
                bins_contacts[fragment.donor_bin] += 1

            is_homologous = False
            for donor in donors:
                is_homologous = (fragment.donor_chr == donor.chr
                                 and fragment.donor_strand == donor.strand
                                 and fragment.donor_bin in donor.bins
                                 and fragment.donor_positions[0] in donor.positions)
                if is_homologous:
                    break

            is_invaded = fragment.invaded == "yes"
            occupancy_key = (is_homologous, is_invaded)
            self.occupancy_state[list(fragment.positions)] = occupancy_mapping[occupancy_key]

        bounds = np.count_nonzero(self.occupancy_state)
        heterologies = np.count_nonzero(np.logical_or(self.occupancy_state == 1, self.occupancy_state == 3))
        homologies = np.count_nonzero(np.logical_or(self.occupancy_state == 2, self.occupancy_state == 4))

        #   Look at the homology percentage on the filament
        homology_percentage = (homologies / self.length) * 100
        if homology_percentage >= 10:
            if np.isnan(self.records.ten_percents_homologous_time):
                self.records.ten_percents_homologous_time = self.global_vars.timepoint
            if homology_percentage >= 25 and np.isnan(self.records.twentyfive_percents_homologous_time):
                self.records.twentyfive_percents_homologous_time = self.global_vars.timepoint

        return bounds, heterologies, homologies, bins_contacts

    """
    ##################################
    RAD54 & dloops related functions
    ##################################
    """
    def place_rad54_rdh54(self):
        """
        Randomly place RAD54 and RDH54 proteins on the filament.
        """

        to_place = self.nb_rad54+self.nb_rdh54
        positions = np.zeros((to_place, self.rad54_footprint), dtype=int)
        current_prot_id = 0
        occupied_positions = set()

        # Force placement of a RAD54 at the 3' end of the filament
        current_prot_positions = np.arange(self.length - self.rad54_footprint, self.length)
        positions[current_prot_id] = current_prot_positions
        occupied_positions.update(current_prot_positions)
        current_prot_id += 1

        while current_prot_id < to_place:
            start_index = random.randint(0, self.length - self.rad54_footprint)
            end_index = start_index + self.rad54_footprint
            new_positions = np.arange(start_index, end_index)
            if not occupied_positions.intersection(new_positions):
                positions[current_prot_id] = new_positions
                occupied_positions.update(new_positions)
                current_prot_id += 1

        positions = positions[np.argsort(positions[:, 0])]
        chosen_rdh54 = np.random.choice(range(to_place-1), size=self.nb_rdh54, replace=False)
        rdh54_positions = positions[chosen_rdh54, :]
        rdh54_positions = rdh54_positions[np.argsort(rdh54_positions[:, 0])]
        rad54_positions = np.delete(positions, chosen_rdh54, axis=0)

        self.rad54_rdh54_positions = positions
        self.rad54_positions = rad54_positions
        self.rdh54_positions = rdh54_positions

        self.forbidden_sites = set(varange(positions.ravel(), self.microhomology_size-1))

    def count_invaded_nts(self):
        """
        Count the number of invaded nucleotides.

        Returns
        -------
        int
            The total number of invaded nucleotides.
        """
        counter = 0
        for dloop in self.dloops.values():
            counter += dloop.size
        return counter

    def get_invaded_nts(self):
        """
        Get the positions of invaded nucleotides.

        Returns
        -------
        list
            A list containing the positions of invaded nucleotides.
        """
        invaded_pos = []
        if len(self.dloops) == 0:
            return invaded_pos
        for dloop in self.dloops.values():
            invaded_pos.append(np.arange(dloop.span[0], dloop.span[1] + 1))
        invaded_pos = np.concatenate(invaded_pos)
        return invaded_pos
