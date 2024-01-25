import random
import numpy as np
import plotly.graph_objs as go
from time import time
from typing import List, Dict, Set
from collections import defaultdict

import system.experiment as exp
import classes.fragment as fgt
import classes.dloop as dlp
import classes.donor as don
import classes.kmer as kmr

from classes.singleton import Singleton


class Filament(object):
    def __init__(self, name: str, sequence: str, ksize: int):

        self.__name: str = name
        self.__sequence: str = sequence.lower()
        self.__size: int = len(sequence)

        self.__contacts_matrix: np.ndarray = np.array([], dtype=np.int64)
        self.__nb_sites = self.__size - ksize + 1
        self.__sites_array: np.array = np.arange(self.__nb_sites)
        self.__sites_set: Set[int] = set(self.__sites_array)
        self.__locked_sites: Set[int] = set()
        
        self.__occupied_nts: np.array = np.zeros(self.__size, dtype=bool)
        self.__open_sites: np.array = np.ones(self.__nb_sites, dtype=bool)
        self.__occupancy_state: np.array = np.zeros(self.__size, dtype=np.int8)
        
        self.__ksize: int = ksize
        self.__kmers: List[kmr.Kmer] = []
        self.__kmers_occ: np.ndarray = np.zeros(self.__nb_sites, dtype=np.int64)
        self.__kmers_proba: np.ndarray = np.zeros(self.__nb_sites, dtype=np.float64)
        self.__fragments: Dict[int: fgt.Fragment] = {}
        self.__dloops: Dict[int: dlp.Dloop] = {}

        self.__nb_rad54: int = 0
        self.__nb_rdh54: int = 0
        self.__rad54_footprint = 0
        self.__rad54_alpha = 0
        self.__prot54_matrix: np.ndarray = np.array([], dtype=int)
        self.__rad54_matrix: np.ndarray = np.array([], dtype=int)
        self.__rdh54_matrix: np.ndarray = np.array([], dtype=int)
        
        self.__prot54_vector: np.array = np.array([], dtype=int)
        self.__rad54_vector: np.array = np.array([], dtype=int)
        self.__rdh54_vector: np.array = np.array([], dtype=int)
        
        self.__timeseries: exp.FilamentRecordData = exp.FilamentRecordData()

    """
    #############################
    #### Properties getters #####
    #############################
    """

    @property
    def time(self) -> int:
        return Singleton().get_timepoint()

    #TODO : to implement on the fly

    """
    #############################
    #### Properties setters #####
    #############################
    """

    # TODO : to implement on the fly
    
    """
    #############################
    ######## Methods ############
    #############################
    """

    def check_rad54_footprint(self):
        """
        Check if RAD54 footprint is less than or equal to RAD54 alpha.
        If the footprint is zero, it's set to 1. If the footprint is less than or equal to alpha,
        alpha is set to 1. This function helps maintain the stability of the filament.
        """
        if self.__rad54_footprint == 0:
            self.__rad54_footprint = 1
        if self.__rad54_footprint <= self.__rad54_alpha:
            self.__rad54_alpha = self.__rad54_footprint - 1

    def clear_occupancies(self):
        """
        Clear all the occupancy-related attributes of the filament.
        The filament attributes reset include the fragment dictionaries, occupancy state,
        record data, RAD54 and RDH54 counts and positions.
        """

        self.__fragments = {}
        self.__dloops = {}
        self.__occupancy_state = np.zeros(self.__size, dtype=np.int8)
        self.__occupied_nts: np.array = np.zeros(self.__size, dtype=bool)
        self.__open_sites: np.array = np.ones(self.__nb_sites, dtype=bool)
        self.__timeseries = exp.FilamentRecordData()
        self.__nb_rad54 = 0
        self.__nb_rdh54 = 0
        self.__prot54_matrix = np.array([], dtype=int)
        self.__prot54_vector = np.array([], dtype=int)
        self.__rad54_matrix = np.array([], dtype=int)
        self.__rdh54_matrix = np.array([], dtype=int)
        self.__rad54_vector = np.array([], dtype=int)
        self.__rdh54_vector = np.array([], dtype=int)
    
    """
    #############################################
    Filament & Micro-homologies related functions
    #############################################
    """

    def make_kmers(self, index: Dict[str, np.ndarray]):
        """
        Generate a list of kmer objects based on the given prebinned_index and update
        the kmers occurrences array.

        Parameters
        ----------
        index : dict
            The dictionary containing the prebinned indices for the kmers.
        """
        kmers_list: List = []
        for i in range(self.__nb_sites):
            kmer = str.lower(self.__sequence[i: i + self.__ksize])
            new_micro = kmr.Kmer(sequence=kmer, uid=i)
            new_micro.genome_count = index[kmer].shape[0]
            new_micro.index = index[kmer]
            self.__kmers_occ[i] = new_micro.genome_count
            kmers_list.append(new_micro)
        self.__kmers = kmers_list

    def kmers_distribution_scatter(self, output_dir: str, mean: bool = True, median: bool = True):
        """
        Create a scatter plot of the distribution of kmers and save it to a file.

        Parameters
        ----------
        output_dir : str
            The directory to save the plot.
        mean : bool, optional
            If True, mean line is drawn on the plot.
        median : bool, optional
            If True, median line is drawn on the plot.
        """

        occ = self.__kmers_occ
        uid = np.arange(len(occ))
        micro_size = self.__ksize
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
            title=f"kmers of size {micro_size} occurrence's distribution in the whole genome",
            xaxis_title="kmer's position",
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
        fig.write_image(f"{output_dir}/{self.__name}_kmers_distribution.png")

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
        open_sites = self.__sites_array[self.__open_sites]
        h_free = Filament.get_binding_trials(open_sites, n)
        h_bound = len(self.__fragments)
        h_dloop = len(self.__dloops)
        h_trials = a * h_free + b * h_bound + c * h_dloop
        return h_trials, h_free, h_bound, h_dloop

    @staticmethod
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

    def update(self, segment: fgt.Fragment | dlp.Dloop, action: str):
        n = self.__ksize - 1
        positions = segment.positions
        if action == "add":
            if isinstance(segment, fgt.Fragment):
                self.__fragments[segment.uid] = segment
            elif isinstance(segment, dlp.Dloop):
                self.__dloops[segment.uid] = segment

            sites = [p for p in range(segment.start - n, segment.start)] + positions
            sites = [s for s in sites if s in self.__sites_array]
            self.__occupied_nts[positions] = 1
            self.__open_sites[sites] = 0

        elif action == "pop":
            if isinstance(segment, fgt.Fragment):
                self.__fragments.pop(segment.uid)
            elif isinstance(segment, dlp.Dloop):
                self.__dloops.pop(segment.uid)

            sites = [p for p in range(segment.start - n, segment.start) if not self.__occupied_nts[p]] + positions
            sites = [s for s in sites if s not in self.__locked_sites and s in self.__sites_array]
            self.__occupied_nts[positions] = 0
            self.__open_sites[sites] = 1

        else:
            raise ValueError("Invalid action: choose between 'add' or 'pop'")

    def homology_percentage(self, homologies: int):
        """
        Calculate and record the percentage of homologies at different levels.

        Parameters
        ----------
        homologies : int
            The number of homologies.
        """
        homology_percentage = (homologies / self.__size) * 100
        if homology_percentage >= 10:
            if np.isnan(self.__timeseries.ten_percents_homologous_time):
                self.__timeseries.ten_percents_homologous_time = self.time
            if homology_percentage >= 25:
                if np.isnan(self.__timeseries.twentyfive_percents_homologous_time):
                    self.__timeseries.twentyfive_percents_homologous_time = self.time
                if homology_percentage >= 50:
                    if np.isnan(self.__timeseries.fifty_percents_homologous_time):
                        self.__timeseries.fifty_percents_homologous_time = self.time

    def get_binding_states(
            self,
            t: int,
            donors: List[don.Donor],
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
        self.__occupancy_state = np.zeros(self.__size, dtype=np.int8)
        occupancy_mapping = {(False, False): 1, (True, False): 2, (False, True): 3, (True, True): 4}
        # Use default dict with int as the default value type
        prob_detect = defaultdict(int)

        #   For each fragment, compute binding state and update occupancy state
        for fragment in self.__fragments.values():
            is_homologous = False
            for donor in donors:
                if donor.is_matched(fragment):
                    is_homologous = True
                    break

            occupancy_key = (is_homologous, False)
            self.__occupancy_state[fragment.positions] = occupancy_mapping[occupancy_key]
            fragment_bin_idx = bins_to_idx[fragment.donor_bin]
            invasion_mat.contacts[self.__name][t][fragment_bin_idx] += fragment.size

        #   For each dloop (zipped fragment)
        for dloop in self.__dloops.values():
            is_homologous = False
            for donor in donors:
                if donor.is_matched(dloop):
                    is_homologous = True
                    prob_detect[donor.name] += dloop.size / cross_linking
                    break

            occupancy_key = (is_homologous, True)
            self.__occupancy_state[dloop.positions] = occupancy_mapping[occupancy_key]
            dloop_bin_idx = bins_to_idx[dloop.donor_bin]
            dloop_mat.contacts[self.__name][t][dloop_bin_idx] += dloop.size
            invasion_mat.contacts[self.__name][t][dloop_bin_idx] += dloop.size

        for donor, prob in prob_detect.items():
            prob = 1 if prob > 1 else prob
            pop_timeseries.prob_detect[donor][self.__name][t] += prob

        # Update the binding timeseries
        heterologies = np.sum(np.logical_or(self.__occupancy_state == 1, self.__occupancy_state == 3))
        homologies = np.sum(np.logical_or(self.__occupancy_state == 2, self.__occupancy_state == 4))
        binding_timeseries.heterologies[self.__name][t] = heterologies
        binding_timeseries.homologies[self.__name][t] = homologies
        binding_timeseries.bound[self.__name][t] = heterologies + homologies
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
        to_place = self.__nb_rad54 + self.__nb_rdh54 - 1
        rad54_3_prime = np.arange(self.__size - self.__rad54_footprint, self.__size)
        positions = np.zeros((to_place, self.__rad54_footprint), dtype=int)
        occupied_positions = set(rad54_3_prime)

        # Set a maximum time for the loop (in seconds)
        max_loop_time = 10
        start_loop = time()
        current_prot_id = 0
        while current_prot_id < to_place:
            if time() - start_loop > max_loop_time:
                break
            start_index = random.randint(0, self.__size - self.__rad54_footprint)
            end_index = start_index + self.__rad54_footprint
            new_positions = np.arange(start_index, end_index)
            if not occupied_positions.intersection(new_positions):
                positions[current_prot_id] = new_positions
                occupied_positions.update(new_positions)
                current_prot_id += 1

        if current_prot_id < to_place:
            print("Could not place all RAD54 and RDH54 proteins on the filament.")
            percent_rad54 = (self.__nb_rad54 - 1) / to_place

            # Determine how many of each protein type to place
            nb_placed = current_prot_id
            nb_rad54_placed = int(nb_placed * percent_rad54)
            positions = positions[:nb_placed, :]

        else:
            nb_rad54_placed = self.__nb_rad54 - 1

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

        locked_sites = set(positions.ravel())
        for p in positions[:, 0]:
            for j in range(p - (self.__ksize - 1), p):
                locked_sites.add(j)
        locked_sites = np.array(sorted(locked_sites))
        mask = np.isin(locked_sites, self.__sites_array)

        locked_sites = locked_sites[mask]
        self.__locked_sites = locked_sites
        self.__open_sites[locked_sites] = 0

    def count_invaded_nts(self):
        """
        Count the number of invaded nucleotides.

        Returns
        -------
        int
            The total number of invaded nucleotides.
        """
        counter = 0
        for dloop in self.__dloops.values():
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
        return {pos for dloop in self.__dloops.values() for pos in range(dloop.start, dloop.end + 1)}
