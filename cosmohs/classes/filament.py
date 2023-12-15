import random
import numpy as np
import plotly.graph_objs as go
from time import time
from typing import List, Dict
from collections import defaultdict
from numba import njit


import system.experiment as exp
from classes.fragment import Fragment, Dloop
from classes.donor import Donor
from classes.microhomology import MicroHomology

from system.global_vars import GlobalVars


class Filament(object):
    """
    Represents the flanking sequences of a DSB.

    A filament is a nucleo protein filament (NPF) composed of RAD51 and RPA. Some RAD54 and RDH54 (RAD54 paralog)
    proteins are also present.

    Attributes
    ----------
    _global_vars: object
        A singleton object of the GlobalVars class that contains global variables.
    _length: int
        Length of the filament.
    sequence: str
        Sequence of the filament in lowercase.
    name: str
        Name of the filament.
    contacts_bins: dict
        Dictionary to store contact bins.
    occupancy_state: numpy.ndarray
        Array to represent occupancy state.
    records: exp.FilamentRecordData
        Data related to filament records.
    _nb_sites: int
        Number of sites in the filament.
    _sites: numpy.ndarray
        Array to store the sites of the filament.
    _proteins_locked_sites: numpy.ndarray
        Array to store the sites where proteins -rad54 & -rdh54 are locked.
    fragments: dict
        Dictionary to store fragments of the filament.
    dloops: dict
        Dictionary to store D-loops.
    _microhomology_size: int
        Size of the microhomology.
    mh_spacings: int
        Spacings in microhomology.
    microhomologies: list
        A list to store microhomologies.
    micro_occurrences: numpy.ndarray
        Array to store occurrences of microhomologies.
    micro_probabilities: numpy.ndarray
        Array to store probabilities of microhomologies.
    nb_rad54: int
        Number of RAD54 proteins.
    nb_rdh54: int
        Number of RDH54 proteins.
    rad54_rdh54_positions: numpy.ndarray
        Array to store positions of RAD54 and RDH54 proteins.
    rad54_positions: numpy.ndarray
        Array to store positions of RAD54 proteins.
    rdh54_positions: numpy.ndarray
        Array to store positions of RDH54 proteins.
    rad54_footprint: int
        Footprint (size in bp) of RAD54.
    rad54_alpha: int
        alpha is 1 / x bp mismatch allowed inside a RAD54 to trigger dloop formation.

    """
    def __init__(self, sequence: str, name: str, micro_size: int):
        """
        Constructs all the necessary attributes for the filament object.

        Parameters
        ----------
        sequence: str
            Sequence of the filament.
        name: str
            Name of the filament.
        micro_size: int
            Size of the microhomology.
        """

        # Class GlobalVars is a singleton that contains global variables, namely the current timepoint
        self._global_vars = GlobalVars()

        # Filament related attributes
        self._length: int = len(sequence)
        self.sequence: str = sequence.lower()
        self.name: str = name
        self.contacts_bins: dict = {}
        self.occupancy_state: np.array = np.zeros(self._length, dtype=np.int8)
        self.records: exp.FilamentRecordData = exp.FilamentRecordData()

        # sites related attributes
        self._nb_sites = self._length - micro_size + 1
        self._sites: np.array = np.arange(self._nb_sites, dtype=np.int16)
        self._proteins_locked_sites: np.array = np.array([], dtype=np.int16)

        self.occupied_sites: np.array = np.zeros(self._length, dtype=bool)
        self.open_sites: np.array = np.ones(self._nb_sites, dtype=bool)

        # fragments and dloops related attributes
        self.fragments: Dict[int: Fragment] = {}
        self.dloops: Dict[int: Dloop] = {}

        # MHs related attributes
        self._microhomology_size: int = micro_size
        self.mh_spacings: int = 3
        self.microhomologies: List[MicroHomology] = []
        self.micro_occurrences: np.ndarray = np.zeros(self._nb_sites, dtype=np.int64)
        self.micro_probabilities: np.ndarray = np.zeros(self._nb_sites, dtype=np.float64)

        # RAD54 & RDH54 related attributes
        self.nb_rad54: int = 0
        self.nb_rdh54: int = 0
        self.rad54_rdh54_positions: np.ndarray = np.array([], dtype=int)
        self.rad54_positions: np.ndarray = np.array([], dtype=int)
        self.rdh54_positions: np.ndarray = np.array([], dtype=int)
        self.rad54_footprint = 0
        self.rad54_alpha = 0

    @property
    def length(self):
        return self._length

    @property
    def time(self):
        return self._global_vars.timepoint

    @property
    def cell(self):
        return self._global_vars.cell

    @property
    def sites(self):
        return self._sites

    @property
    def nb_sites(self):
        return self._nb_sites

    @property
    def microsize(self):
        return self._microhomology_size

    @property
    def spacing(self):
        return self.mh_spacings

    def check_rad54_footprint(self):
        """
        Check if RAD54 footprint is less than or equal to RAD54 alpha.
        If the footprint is zero, it's set to 1. If the footprint is less than or equal to alpha,
        alpha is set to 1. This function helps maintain the stability of the filament.
        """
        if self.rad54_footprint == 0:
            self.rad54_footprint = 1
        if self.rad54_footprint <= self.rad54_alpha:
            self.rad54_alpha = self.rad54_footprint - 1

    def clear_occupancies(self):
        """
        Clear all the occupancy related attributes of the filament.
        The filament attributes reset include the fragment dictionaries, occupancy state,
        record data, RAD54 and RDH54 counts and positions.
        """

        self.fragments = {}
        self.dloops = {}
        self.occupancy_state = np.zeros(self._length, dtype=np.int8)
        self.occupied_sites: np.array = np.zeros(self._length, dtype=bool)
        self.open_sites: np.array = np.ones(self._nb_sites, dtype=bool)
        self.records = exp.FilamentRecordData()
        self.nb_rad54 = 0
        self.nb_rdh54 = 0
        self.rad54_rdh54_positions = np.array([], dtype=int)
        self.rad54_positions = np.array([], dtype=int)
        self.rdh54_positions = np.array([], dtype=int)

    """
    #############################################
    Filament & Micro-homologies related functions
    #############################################
    """

    def make_microhomologies(self, prebinned_index: dict):
        """
        Generate a list of MicroHomology objects based on the given prebinned_index and update
        the microhomologies occurrences array.

        Parameters
        ----------
        prebinned_index : dict
            The dictionary containing the prebinned indices for the microhomologies.
        """
        microhomologies_list: List = []
        for i in range(self._nb_sites):
            kmer = str.lower(self.sequence[i: i + self.microsize])
            new_micro = MicroHomology(sequence=kmer, uid=i)
            new_micro.genome_count = prebinned_index[kmer].shape[0]
            new_micro.index = prebinned_index[kmer]
            self.micro_occurrences[i] = new_micro.genome_count
            microhomologies_list.append(new_micro)
        self.microhomologies = microhomologies_list

    def microhomologies_distribution_scatter(self, output_dir: str, mean: bool = True, median: bool = True):
        """
        Create a scatter plot of the distribution of microhomologies and save it to a file.

        Parameters
        ----------
        output_dir : str
            The directory to save the plot.
        mean : bool, optional
            If True, mean line is drawn on the plot.
        median : bool, optional
            If True, median line is drawn on the plot.
        """

        occ = self.micro_occurrences
        uid = np.arange(len(occ))
        micro_size = self.microsize
        mean_val = np.mean(occ)
        median_val = np.median(occ)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=uid,
            y=occ,
            mode='lines+markers',
            marker=dict(size=3),
            line=dict(color='dodgerblue', width=1),
            name="Data"
        ))

        annotations = []
        if mean:
            fig.add_shape(type="line",
                          x0=0, y0=mean_val, x1=len(occ), y1=mean_val,
                          line=dict(color='red', width=1.5, dash='dash'),
                          name="mean")
            annotations.append(
                dict(
                    x=len(occ) + 50,
                    y=mean_val,
                    xref="x",
                    yref="y",
                    text="mean",
                    showarrow=False,
                    font=dict(color="red")
                )
            )
        if median:
            fig.add_shape(type="line",
                          x0=0, y0=median_val, x1=len(occ), y1=median_val,
                          line=dict(color='green', width=1.5, dash='dash'),
                          name="median")
            annotations.append(
                dict(
                    x=len(occ) + 50,
                    y=median_val,
                    xref="x",
                    yref="y",
                    text="median",
                    showarrow=False,
                    font=dict(color="green")
                )
            )

        fig.update_layout(
            title=f"Microhomologies of size {micro_size} occurrence's distribution in the whole genome",
            xaxis_title="Microhomology's position",
            yaxis_title="Number of occurrences in the genome",
            xaxis=dict(
                showgrid=False,
                linecolor='black',
                zeroline=False,
            ),
            yaxis=dict(
                showgrid=False,
                linecolor='black',
                zeroline=False,
            ),
            plot_bgcolor='rgba(0,0,0,0)',
            width=1200,
            height=600,
            legend=dict(
                x=1.02,
                y=1,
                bgcolor='rgba(255, 255, 255, 0.7)',
                bordercolor='black',
                borderwidth=1,
                orientation="v",
                traceorder="normal"
            ),
            annotations=annotations
        )
        fig.write_image(f"{output_dir}/{self.name}_microhomologies_distribution.png")

    """
    ####################################
    RAD51 occupancies related functions
    ####################################
    """

    def get_total_trials(self, n: int, a: int, b: int, c: int):
        """
        Calculate the total number of trials per time point.
        h_free : maximum number of binding trials on the whole filament
        h_bound : number of bound micro-homologies (extended or not)
        h_dloop : number of D-loops on the whole filament.

        The stoichiometric coefficients a, b, c are used according to the number of possible outcomes for state :

        a. free site (h_free) -> 1 pathway : can bind, zip and form a dloop
        b. bound site (h_bound) -> 1 pathway can be dissociated (koff1)
        c. dloop (h_dloop) -> 2 pathways : can be dissociated (koff2) or trigger the recombination (ke1/ke2)

        Parameters
        ----------
        n: int
            The size of the micro-homology (or size-1 generally).
        a: int
            stoichiometric coefficient of free sites.
        b: int
            stoichiometric coefficient of bound sites.
        c:
            stoichiometric coefficient of D-loops.

        """
        open_sites = self.sites[self.open_sites]
        h_free = Filament.get_binding_trials(open_sites, n)
        h_bound = len(self.fragments)
        h_dloop = len(self.dloops)
        h_trials = a * h_free + b * h_bound + c * h_dloop
        return h_trials, h_free, h_bound, h_dloop

    @staticmethod
    @njit
    def get_binding_trials(open_sites: np.ndarray, n: int):
        """
        Calculate the number of binding tries for a given set of open sites.
        Parameters
        ----------
        open_sites: numpy.ndarray
            The array of open sites (where the filament is not yet bound).
        n: int
            The size of the micro-homology.

        Returns
        -------

        """
        spacing = np.diff(open_sites)
        overlapping_sites = np.sum(spacing == 1)
        non_overlapping_sites = np.sum(spacing > n)

        if overlapping_sites == 0:
            overlapping_groups = 0
        elif overlapping_sites <= n:
            overlapping_groups = 1
        else:
            overlapping_groups = overlapping_sites // (n + 1)
        binding_tries = non_overlapping_sites + overlapping_groups
        return binding_tries

    def find_open_sites(self) -> np.array:
        """
        Find open sites on the filament. An open site is a site that is neither occupied
        by a protein nor a fragment nor a D-loop.
        """

        n = self.microsize - 1
        occupancy = np.zeros(self._nb_sites, dtype=np.int8)
        occupancy[self._proteins_locked_sites] = 1

        for fragment in self.fragments.values():
            start = max(0, fragment.start - n)
            end = fragment.end + 1
            occupancy[start: end] = 1

        for dloop in self.dloops.values():
            start = max(0, dloop.start - n)
            end = dloop.end + 1
            occupancy[start: end] = 1

        free_sites = np.where(occupancy == 0)[0]
        return free_sites

    def update(self, segment: Fragment | Dloop, action: str):
        n = self.microsize - 1
        sites = [p for p in range(segment.start - 7, segment.start)]
        sites += [po for po in segment.positions if po in self.sites]
        positions = segment.positions
        if action == "add":
            if isinstance(segment, Fragment):
                self.fragments[segment.uid] = segment
            elif isinstance(segment, Dloop):
                self.dloops[segment.uid] = segment
            self.occupied_sites[positions] = 1
            self.open_sites[sites] = 0
        elif action == "pop":
            positions = [pos for pos in positions if pos in self.rad54_rdh54_positions]
            sites = [s for s in sites if s in self.rad54_rdh54_positions]
            if isinstance(segment, Fragment):
                self.fragments.pop(segment.uid)
            elif isinstance(segment, Dloop):
                self.dloops.pop(segment.uid)
            self.occupied_sites[positions] = 0
            self.open_sites[sites] = 1

    def homology_percentage(self, homologies: int):
        """
        Calculate and record the percentage of homologies at different levels.

        Parameters
        ----------
        homologies : int
            The number of homologies.
        """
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

    def get_binding_states(
            self,
            t: int,
            donors: List[Donor],
            pop_timeseries: exp.PopTimeSeries,
            binding_timeseries: exp.BindingTimeSeries,
            invasion_mat: exp.FilamentContacts,
            dloop_mat: exp.DloopContacts,
            cross_linking: int
    ):
        """
        Update the filament occupancy state and contact matrices based on the current state
        of fragments and D-loops. Count the number of contacts in every genome bins.
        Calculate the number of bound, heterologous, and homologous nucleotides.
        This involves updating the binding states of proteins
        and fragments and updating the contacts between proteins and fragments.

        Parameters
        ----------
        t : int
            timepoint modulo the timestep for records object (to prevent index out of range).
        donors : list
            The list of Donor objects.
        pop_timeseries : exp.PopTimeSeries
            The time series of the population.
        binding_timeseries : exp.BindingTimeSeries
            The time series of the binding states.
        invasion_mat : exp.FilamentContacts
            The contact matrix of the filament.
        dloop_mat : exp.DloopContacts
            The D-loop contact matrix of the filament.
        cross_linking : int
            The cross_linking parameter.

        Notes
        -----
        Get the state of the filament for each nucleotide to see the dynamic along timepoints:
            0 : free site
            1 : heterologous but not invaded (no dloop at this point)
            2 : homologous but not invade
            3 : heterologous and invaded
            4 : homologous and invaded
        """

        bins_to_idx = self.contacts_bins['bins_to_idx']
        self.occupancy_state = np.zeros(self._length, dtype=np.int8)
        occupancy_mapping = {(False, False): 1, (True, False): 2, (False, True): 3, (True, True): 4}
        # Use default dict with int as the default value type
        prob_detect = defaultdict(int)

        #   For each fragment, compute binding state and update occupancy state
        for fragment in self.fragments.values():
            is_homologous = False
            for donor in donors:
                if donor.is_matched(fragment):
                    is_homologous = True
                    break

            occupancy_key = (is_homologous, False)
            self.occupancy_state[fragment.positions] = occupancy_mapping[occupancy_key]
            fragment_bin_idx = bins_to_idx[fragment.donor_bin]
            invasion_mat.contacts[self.name][t][fragment_bin_idx] += fragment.size

        #   For each dloop (zipped fragment)
        for dloop in self.dloops.values():
            is_homologous = False
            for donor in donors:
                if donor.is_matched(dloop):
                    is_homologous = True
                    prob_detect[donor.name] += dloop.size / cross_linking
                    break

            occupancy_key = (is_homologous, True)
            self.occupancy_state[dloop.positions] = occupancy_mapping[occupancy_key]
            dloop_bin_idx = bins_to_idx[dloop.donor_bin]
            dloop_mat.contacts[self.name][t][dloop_bin_idx] += dloop.size
            invasion_mat.contacts[self.name][t][dloop_bin_idx] += dloop.size

        for don, prob in prob_detect.items():
            prob = 1 if prob > 1 else prob
            pop_timeseries.prob_detect[don][self.name][t] += prob

        # Update the binding timeseries
        heterologies = np.sum(np.logical_or(self.occupancy_state == 1, self.occupancy_state == 3))
        homologies = np.sum(np.logical_or(self.occupancy_state == 2, self.occupancy_state == 4))
        binding_timeseries.heterologies[self.name][t] = heterologies
        binding_timeseries.homologies[self.name][t] = homologies
        binding_timeseries.bound[self.name][t] = heterologies + homologies
        self.homology_percentage(int(homologies))

    """
    ##################################
    RAD54 & dloops related functions
    ##################################
    """
    def place_rad54_rdh54(self):
        """
        Randomly place RAD54 and RDH54 proteins on the filament.

        This function randomly places RAD54 and RDH54 proteins across the filament,
        ensuring that they do not overlap and that a RAD54 protein is always at the 3' end.
        The proteins are represented by their positions on the filament.

        The function also sets the protein-occupied positions in `_proteins_locked_sites` attribute
        by considering the size of the proteins, in order to prevent overlapping of other proteins and D-loops.

        If the method fails to place all proteins on the filament within a given time limit,
        it places as many as it can and updates the attributes accordingly.        """

        # Force placement of a RAD54 at the 3' end of the filament
        to_place = self.nb_rad54 + self.nb_rdh54 - 1
        rad54_3_prime = np.arange(self._length - self.rad54_footprint, self._length)
        positions = np.zeros((to_place, self.rad54_footprint), dtype=int)
        occupied_positions = set(rad54_3_prime)

        # Set a maximum time for the loop (in seconds)
        max_loop_time = 10
        start_loop = time()
        current_prot_id = 0
        while current_prot_id < to_place:
            if time() - start_loop > max_loop_time:
                break
            start_index = random.randint(0, self._length - self.rad54_footprint)
            end_index = start_index + self.rad54_footprint
            new_positions = np.arange(start_index, end_index)
            if not occupied_positions.intersection(new_positions):
                positions[current_prot_id] = new_positions
                occupied_positions.update(new_positions)
                current_prot_id += 1

        if current_prot_id < to_place:
            print("Could not place all RAD54 and RDH54 proteins on the filament.")
            percent_rad54 = (self.nb_rad54 - 1) / to_place

            # Determine how many of each protein type to place
            nb_placed = current_prot_id
            nb_rad54_placed = int(nb_placed * percent_rad54)
            positions = positions[:nb_placed, :]

        else:
            nb_rad54_placed = self.nb_rad54 - 1

        rad54_positions = positions[:nb_rad54_placed, :]
        rdh54_positions = positions[nb_rad54_placed:, :]

        # Add the 3' RAD54 positions
        positions = np.vstack((positions, rad54_3_prime))
        rad54_positions = np.vstack((rad54_positions, rad54_3_prime))

        # Sort by first column
        positions = positions[np.argsort(positions[:, 0])]
        rad54_positions = rad54_positions[np.argsort(rad54_positions[:, 0])]
        rdh54_positions = rdh54_positions[np.argsort(rdh54_positions[:, 0])]

        self.rad54_rdh54_positions = positions
        self.rad54_positions = rad54_positions
        self.rdh54_positions = rdh54_positions

        proteins_locked_sites = set(positions.ravel())
        for p in positions[:, 0]:
            for j in range(p - (self.microsize - 1), p):
                proteins_locked_sites.add(j)

        proteins_locked_sites = np.array(sorted(proteins_locked_sites))
        mask = np.isin(proteins_locked_sites, self.sites)
        proteins_locked_sites = proteins_locked_sites[mask]

        self.occupied_sites[positions.ravel()] = 1
        self.open_sites[proteins_locked_sites] = 0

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
        set
            A set containing the positions of invaded nucleotides.
        """
        return {pos for dloop in self.dloops.values() for pos in range(dloop.start, dloop.end + 1)}
