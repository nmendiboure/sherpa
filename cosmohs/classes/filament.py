import os
from os.path import join
import random
import numpy as np
import pandas as pd
import plotly.graph_objs as go
from plotly.subplots import make_subplots
from typing import List, Dict

from utils.tools import varange

from classes.fragment import Fragment
from classes.donor import Donor
from classes.microhomology import MicroHomology
from classes.dloop import Dloop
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
    _length : int
        Total length of the filament sequence.
    name : str
        Name of the filament.
    microhomologies : List[microhomology.MicroHomology]
        List containing all microhomologies present in the filament, each as a Microhomology object,
        with their own attributes.
    micro_occurrences : np.ndarray
        Array of number of occurrences in the genome for each microhomology.
    micro_probabilities : np.ndarray
        Array of probabilities of being chosen for each microhomology.
    contacts_bins : dict
        Dictionary containing information about the contact bins.
    fragments : Dict[int, Fragment]
        Dictionary containing Fragment objects with their unique identifiers as keys.
    dloops : Dict[int, Dloop]
        Dictionary containing Dloop objects with their unique identifiers as keys.
    _length: int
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
    _forbidden_sites: set
        contains positions of newly placed rad54, and around them
        where microhomologies cannot bound (it prevents from overlapping).
    rad54_footprint : int
        Footprint size of the proteins on the filament.
    rad54_tolerance : int
        Tolerance of mismatches allowed inside a rad54.
        Generally, in the form of 1 mismatch allowed avery n nts
    """

    def __init__(self, sequence: str, name: str, micro_size: int):

        #   Private
        self._length: int = len(sequence)
        self._nb_sites = self._length - micro_size + 1
        self._sites: set = set(np.arange(self._nb_sites))
        self._microhomology_size: int = micro_size
        self._inter_mh_gap: int = 3  # Minimum space between two MHs
        self._forbidden_sites: set = set()
        self._global_vars = GlobalVars()

        #   Public
        self.sequence: str = sequence.lower()
        self.name: str = name
        self.microhomologies: List[MicroHomology] = []
        self.micro_occurrences: np.ndarray = np.zeros(self._nb_sites, dtype=np.int64)
        self.micro_probabilities: np.ndarray = np.zeros(self._nb_sites, dtype=np.float64)
        self.contacts_bins: dict = {}
        self.fragments: Dict[int: Fragment] = {}
        self.dloops: Dict[int: Dloop] = {}
        self.occupancy_state: np.ndarray = np.zeros(self._length, dtype=int)
        self.records: FilamentRecordData = FilamentRecordData()
        self.nb_rad54: int = 0
        self.nb_rdh54: int = 0
        self.rad54_rdh54_positions: np.ndarray = np.array([], dtype=int)
        self.rad54_positions: np.ndarray = np.array([], dtype=int)
        self.rdh54_positions: np.ndarray = np.array([], dtype=int)
        self.rad54_footprint = 0
        self.rad54_tolerance = 0

    @property
    def length(self):
        return self._length

    @property
    def time(self):
        return self._global_vars.timepoint

    @property
    def indices(self):
        return self._sites

    @property
    def microsize(self):
        return self._microhomology_size

    @property
    def spacing(self):
        return self._inter_mh_gap

    def check_rad54_footprint(self):
        if self.rad54_footprint == 0:
            self.rad54_footprint = 1
        if self.rad54_footprint <= self.rad54_tolerance:
            self.rad54_tolerance = 1

    def clear_occupancies(self):
        self.fragments = {}
        self.dloops = {}
        self.occupancy_state = np.zeros(self._length, dtype=int)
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

    def make_microhomologies(self, prebinned_index: dict):
        microhomologies_list: List = []
        microhomologies_occurrences: np.ndarray = np.zeros(self._nb_sites, dtype=np.float64)

        for i in range(self._nb_sites):
            micro_seq = str.lower(self.sequence[i: i + self.microsize])
            new_micro = MicroHomology(sequence=micro_seq, uid=i)

            new_micro.genome_count = prebinned_index[micro_seq]["genome_count"]
            new_micro.chr_count = prebinned_index[micro_seq]["chr_count"]
            new_micro.chr_bins_pos = prebinned_index[micro_seq]["chr_bins_pos"]
            microhomologies_occurrences[i] = new_micro.genome_count

            microhomologies_list.append(new_micro)

        self.microhomologies = microhomologies_list
        self.micro_occurrences = microhomologies_occurrences
        self.micro_probabilities = np.divide(microhomologies_occurrences, np.sum(microhomologies_occurrences))

    def make_contacts_bins(
            self,
            genome_name: str,
            inputs_dir: str,
            binning: int
    ):
        """
        Create contact bins based on the provided data directory and binning.

        Parameters
        ----------
        genome_name : str
            name of the genome used as reference to search homologies
        inputs_dir : str
            Path to the cache directory.
        binning : int
            Bins are regular ranges of chromosomal regions.
        """

        contacts_bins_cum_weights_path = join(
            inputs_dir, f"tables/{self.name}_{genome_name}_mh_bins_cum_weights_{binning//1000}kb.tsv")

        if os.path.exists(contacts_bins_cum_weights_path):
            df_weighted_contacts: pd.DataFrame = pd.read_table(contacts_bins_cum_weights_path, sep='\t')

        else:
            import preprocess.binning
            preprocess.binning.main(
                data_dir=inputs_dir,
                genome_name=genome_name,
                binning=binning,
                filament_name=self.name,
                microhomologies=self.microhomologies
            )
            df_weighted_contacts: pd.DataFrame = pd.read_table(contacts_bins_cum_weights_path, sep='\t')
        df_weighted_contacts.drop(columns="sequences", inplace=True)
        contact_bin_matrix: np.ndarray = df_weighted_contacts.to_numpy()

        #   idx_to_bins : bins_to_idx but keys become values and values become keys
        #   bins_to_idx : for instance 'chr1_0_10000' -> 0, 'chr1_10000_1_20000' -> 1 etc ..
        idx_to_bins: dict = {k: v for k, v in enumerate(df_weighted_contacts.columns)}
        bins_to_idx: dict = {v: k for k, v in idx_to_bins.items()}

        self.contacts_bins['cum_weights'] = contact_bin_matrix
        self.contacts_bins['bins_to_idx'] = bins_to_idx
        self.contacts_bins['idx_to_bins'] = idx_to_bins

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

    """
    ####################################
    RAD51 occupancies related functions
    ####################################
    """

    def find_open_sites(self) -> Dict[int, float]:

        """
        Identify the free sites on the filament for microhomology binding.
        Returns
        -------
        set
            Set of indices for free sites on the filament, not already bound to something.
        """

        n = self.microsize - 1 + self._inter_mh_gap

        #   Get al occupied sites, in the for of list[fragment_positions]
        #   For each fragment positions, take into account the n positions before the first one
        #   For each fragment positions, take into account the n positions after the last one
        occupied_pos = set()
        first_fragments_pos = [fragment.positions[0] for fragment in self.fragments.values()]
        last_fragments_pos = [fragment.positions[-1] for fragment in self.fragments.values()]

        for fragment in self.fragments.values():
            occupied_pos.update(fragment.positions)

        #   Compute all the position either already occupied either that can not be occupied because to close to a
        #   microhomology (risk of overlapping)
        rm = occupied_pos.union(
            set(varange(first_fragments_pos, n)),
            set(varange(last_fragments_pos, n)),
            self._forbidden_sites)

        new_indices = self.indices.difference(rm)
        #   add weight for each site to be chosen according to
        #   its probability in genome occurrence in res final results variable
        res = {x: self.micro_probabilities[x] for x in new_indices}
        return res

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
        self.occupancy_state = np.zeros(self._length, dtype=np.int8)
        occupancy_mapping = {(False, False): 1, (True, False): 2, (False, True): 3, (True, True): 4}

        bins_contacts = {}
        for fragment in self.fragments.values():
            if fragment.donor_bin not in bins_contacts:
                bins_contacts[fragment.donor_bin] = 1
            else:
                bins_contacts[fragment.donor_bin] += 1

            is_homologous = False
            for donor in donors:
                is_homologous = (
                        fragment.donor_chr == donor.chr
                        and fragment.donor_strand == donor.strand
                        and fragment.donor_bin in donor.bins
                        and fragment.donor_positions[0] in donor.positions
                )
                if is_homologous:
                    break

            is_invaded = fragment.invaded == "yes"
            occupancy_key = (is_homologous, is_invaded)

            self.occupancy_state[list(fragment.positions)] = occupancy_mapping[occupancy_key]

        bounds = np.count_nonzero(self.occupancy_state)
        heterologies = np.count_nonzero(np.logical_or(self.occupancy_state == 1, self.occupancy_state == 3))
        homologies = np.count_nonzero(np.logical_or(self.occupancy_state == 2, self.occupancy_state == 4))

        #   Look at the homology percentage on the filament
        homology_percentage = (homologies / self._length) * 100

        if homology_percentage >= 10:
            if np.isnan(self.records.ten_percents_homologous_time):
                self.records.ten_percents_homologous_time = self.time

            if homology_percentage >= 25:
                if np.isnan(self.records.twentyfive_percents_homologous_time):
                    self.records.twentyfive_percents_homologous_time = self.time

                if homology_percentage >= 50:
                    if np.isnan(self.records.fifty_percents_homologous_time):
                        self.records.fifty_percents_homologous_time = self.time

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
        current_prot_positions = np.arange(self._length - self.rad54_footprint, self._length)
        positions[current_prot_id] = current_prot_positions
        occupied_positions.update(current_prot_positions)
        current_prot_id += 1

        while current_prot_id < to_place:
            start_index = random.randint(0, self._length - self.rad54_footprint)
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

        self._forbidden_sites = set(varange(positions.ravel(), self.microsize - 1))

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
