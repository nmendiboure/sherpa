import math
import random
import numpy as np
import plotly.graph_objs as go
from time import time
from copy import deepcopy
from typing import List, Dict, Set, Optional, Tuple
from collections import defaultdict

from classes.kmer import Kmer
from classes.genome import Genome
from classes.fragment import Fragment
from classes.dloop import Dloop
from classes.donor import Donor
from system.timeseries import Timeseries
from system.records import RecordsData
from classes.singleton import Singleton


class Filament(object):

    @classmethod
    def default(cls):
        return cls(name="default", sequence="atcg", ksize=8)

    def __init__(self, name: str, sequence: str, ksize: int):

        self._name: str = name
        self._sequence: str = sequence.lower()
        self._size: int = len(sequence)

        self._cumulative_sum_matrix: np.ndarray = np.array([], dtype=np.int64)
        self._nb_sites = self._size - ksize + 1
        self._sites_array: np.array = np.arange(self._nb_sites)
        self._sites_set: Set[int] = set(self._sites_array)
        self._locked_sites: Set[int] = set()
        
        self._occupied_nts: np.array = np.zeros(self._size, dtype=bool)
        self._open_sites: np.array = np.ones(self._nb_sites, dtype=bool)

        self._ksize: int = ksize
        self._kmers: List[Kmer] = []
        self._kmers_occ: np.ndarray = np.zeros(self._nb_sites, dtype=np.int64)
        self._kmers_proba: np.ndarray = np.zeros(self._nb_sites, dtype=np.float64)
        self._fragments: Dict[int: Fragment] = {}
        self._dloops: Dict[int: Dloop] = {}

        self._nb_rad54: int = 0
        self._nb_rdh54: int = 0
        self._rad54_footprint = 0
        self._rad54_alpha = 0
        self._prot54_matrix: np.ndarray = np.array([], dtype=int)
        self._rad54_matrix: np.ndarray = np.array([], dtype=int)
        self._rdh54_matrix: np.ndarray = np.array([], dtype=int)
        
        self._prot54_array: np.array = np.array([], dtype=int)
        self._rad54_array: np.array = np.array([], dtype=int)
        self._rdh54_array: np.array = np.array([], dtype=int)
        
        self._timeseries: Timeseries = Timeseries.default()
        self._records: RecordsData = RecordsData.default()

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            if k == "_Filament__records_data":
                setattr(result, k, deepcopy(v, memo))
            else:
                setattr(result, k, deepcopy(v, memo))
        return result

    """
    #############################
    #### Properties getters #####
    #############################
    """

    @property
    def time(self) -> int:
        return Singleton().get_timepoint()

    @property
    def cell(self) -> int:
        return Singleton().get_cell()

    @property
    def name(self) -> str:
        return self._name

    @property
    def sequence(self) -> str:
        return self._sequence

    @property
    def size(self) -> int:
        return self._size

    @property
    def matrix(self) -> np.ndarray:
        return self._cumulative_sum_matrix
    
    @property
    def ksize(self) -> int:
        return self._ksize

    @property
    def fragments(self) -> Dict[int, Fragment]:
        return self._fragments

    @property
    def dloops(self) -> Dict[int, Dloop]:
        return self._dloops

    @property
    def kmers(self) -> List[Kmer]:
        return self._kmers

    @property
    def kmers_proba(self) -> np.ndarray:
        return self._kmers_proba

    @property
    def nb_rad54(self) -> int:
        return self._nb_rad54

    @property
    def nb_rdh54(self) -> int:
        return self._nb_rdh54

    @property
    def rad54_footprint(self) -> int:
        return self._rad54_footprint
    
    @property
    def rad54_alpha(self) -> int:
        return self._rad54_alpha   
        
    @property
    def rad54_matrix(self) -> np.ndarray:
        return self._rad54_matrix
    
    @property
    def rdh54_matrix(self) -> np.ndarray:
        return self._rdh54_matrix
    
    @property
    def prot54_matrix(self) -> np.ndarray:
        return self._prot54_matrix
    
    @property
    def rad54_array(self) -> np.ndarray:
        return self._rad54_array
    
    @property
    def rdh54_array(self) -> np.ndarray:
        return self._rdh54_array
    
    @property
    def prot54_array(self) -> np.ndarray:
        return self._prot54_array

    @property
    def occupied_nts(self) -> np.ndarray:
        return self._occupied_nts

    @property
    def open_sites(self) -> np.ndarray:
        return self._open_sites

    @property
    def sites_array(self) -> np.ndarray:
        return self._sites_array

    @property
    def sites_set(self) -> Set[int]:
        return self._sites_set

    @property
    def timeseries(self) -> Timeseries:
        return self._timeseries

    @property
    def records(self) -> RecordsData:
        return self._records

    """
    #############################
    #### Properties setters #####
    #############################
    """

    @name.setter
    def name(self, name: str) -> None:
        self._name = name

    @sequence.setter
    def sequence(self, sequence: str) -> None:
        self._sequence = sequence

    @size.setter
    def size(self, size: int) -> None:
        self._size = size

    @matrix.setter
    def matrix(self, matrix: np.ndarray) -> None:
        self._cumulative_sum_matrix = matrix

    @ksize.setter
    def ksize(self, ksize: int) -> None:
        self._ksize = ksize

    @timeseries.setter
    def timeseries(self, timeseries: Timeseries) -> None:
        self._timeseries = timeseries

    """
    #############################
    ######## Methods ############
    #############################
    """

    def save(self, attr: str, dir: str, **kwargs) -> None:
        if attr == "timeseries":
            self._timeseries.save(attr="associations", path=f"{dir}/{self._name}_associations_timeseries_matrix.npz")
            self._timeseries.save(attr="heterologies", path=f"{dir}/{self._name}_heterologies_timeseries_matrix.npz")
            self._timeseries.save(attr="homologies", path=f"{dir}/{self._name}_homologies_timeseries_matrix.npz")
            self._timeseries.save(attr="aggregated_series", path=f"{dir}/{self._name}_aggregates_matrix.npz", **kwargs)

        elif attr == "occupancy_state" or attr == "trace":
            self._timeseries.save(
                attr="occupancy_state", path=f"{dir}/{self._name}_trace_matrix_{self.cell}.npz", **kwargs)

        elif attr == "bins" or attr == "bins_contacts":
            self._timeseries.save(
                attr="bins_contacts_all", path=f"{dir}/{self._name}_bins_contacts_all_matrix.npz")
            self._timeseries.save(
                attr="bins_contacts_dloops", path=f"{dir}/{self._name}_bins_contacts_dloops_matrix.npz")
            self._timeseries.save(attr="dloops_sizes", path=f"{dir}/{self._name}_dloops_sizes_matrix.npz")
            self._timeseries.save(attr="dloops_count", path=f"{dir}/{self._name}_dloops_count_matrix.npz")

        elif attr == "records":
            self._records.save(path=f"{dir}/{self._name}_records.tsv")

    def plot(self, attr: str, plots_dir: str, n_plots: Optional[int] = 10, **kwargs) -> None:
        if attr == "timeseries":
            self._timeseries.plot_trajectory(attr="associations", plots_dir=plots_dir, n_plots=n_plots)
            self._timeseries.plot_trajectory(attr="heterologies", plots_dir=plots_dir, n_plots=n_plots)
            self._timeseries.plot_trajectory(attr="homologies", plots_dir=plots_dir, n_plots=n_plots)

        elif attr == "occupancy_state" or attr == "trace":
            self._timeseries.plot(
                attr="occupancy_state", path=f"{dir}/{self._name}_trace_{self.cell}.png", **kwargs)

        elif attr == "bins" or attr == "bins_contacts":
            self._timeseries.plot(
                attr="bins_contacts_all", path=f"{dir}/{self._name}_bins_contacts_all.png")
            self._timeseries.plot(
                attr="bins_contacts_dloops", path=f"{dir}/{self._name}_bins_contacts_dloops.png")
            self._timeseries.plot(attr="dloops_sizes", path=f"{dir}/{self._name}_dloops_sizes.png")
            self._timeseries.plot(attr="dloops_count", path=f"{dir}/{self._name}_dloops_count.png")

        elif attr == "records":
            self._records.plot(path=f"{dir}/{self._name}_records.png")

    def set_proteins(self, nb_rad54: int | float, nb_rdh54: int | float, rad54_footprint: int, rad54_alpha: int):
        if isinstance(nb_rad54, float):
            nb_rad54 = math.floor(nb_rad54 * self._size)
        if isinstance(nb_rdh54, float):
            nb_rdh54 = math.floor(nb_rdh54 * self._size)
        self._nb_rad54 = nb_rad54
        self._nb_rdh54 = nb_rdh54
        self._rad54_footprint = rad54_footprint
        self._rad54_alpha = rad54_alpha
        self.check_rad54_footprint()
        self.place_prot54()

    def check_rad54_footprint(self):
        """
        Check if RAD54 footprint is less than or equal to RAD54 alpha.
        If the footprint is zero, it's set to 1. If the footprint is less than or equal to alpha,
        alpha is set to 1. This function helps maintain the stability of the filament.
        """
        if self._rad54_footprint == 0:
            self._rad54_footprint = 1
        if self._rad54_footprint <= self._rad54_alpha:
            self._rad54_alpha = self._rad54_footprint - 1

    def init_timeseries(self, n_tp: int, timestep_capture: int, n_cells,
                        donors_names: List[str], bins_names: List[str]) -> None:

        self._timeseries = Timeseries(
            n_tp=n_tp, ts=timestep_capture, n_cells=n_cells, name=self._name,
            size=self._size, donors_names=donors_names, bins_names=bins_names)

    def reset_cell(self):
        """
        Clear all the occupancy-related attributes of the filament.
        The filament attributes reset include the fragment dictionaries, occupancy state,
        record data, RAD54 and RDH54 counts and positions.
        """

        self._fragments = {}
        self._dloops = {}
        self._occupied_nts: np.array = np.zeros(self._size, dtype=bool)
        self._open_sites: np.array = np.ones(self._nb_sites, dtype=bool)
        self._timeseries.reset_occupancy()
        self._nb_rad54 = 0
        self._nb_rdh54 = 0
        self._prot54_matrix = np.array([], dtype=int)
        self._prot54_array = np.array([], dtype=int)
        self._rad54_matrix = np.array([], dtype=int)
        self._rdh54_matrix = np.array([], dtype=int)
        self._rad54_array = np.array([], dtype=int)
        self._rdh54_array = np.array([], dtype=int)
    
    """
    #############################################
    Filament & Micro-homologies related functions
    #############################################
    """

    def init_kmers(self, index: Dict[str, np.ndarray], matrix: np.ndarray, plot_dir: Optional[str] = None):

        kmers_list: List = []
        for i in range(self._nb_sites):
            kmer_seq: str = str.lower(self._sequence[i: i + self._ksize])
            new_kmer: Kmer = Kmer(sequence=kmer_seq, uid=i)
            new_kmer.genome_count = index[kmer_seq].shape[0]
            new_kmer.matrix = index[kmer_seq]
            self._kmers_occ[i] = new_kmer.genome_count
            kmers_list.append(new_kmer)
        self._kmers = kmers_list
        self._cumulative_sum_matrix = matrix
        kmers_proba = self._cumulative_sum_matrix[:, 1].copy()
        k_boost = math.floor(math.log10(1/max(kmers_proba)))
        kmers_proba = np.power(10, k_boost) * kmers_proba
        self._kmers_proba = kmers_proba

        if plot_dir is not None:
            self.kmers_distribution_scatter(plot_dir)
        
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

        occ = self._kmers_occ
        uid = np.arange(len(occ))
        micro_size = self._ksize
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
        fig.write_image(f"{output_dir}/{self._name}_kmers_distribution.png")

    """
    ####################################
    RAD51 occupancies related functions
    ####################################
    """

    def get_total_trials(self, a: int, b: int, c: int) -> Tuple[int, int, int, int]:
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
        a: int
            stoichiometric coefficient of free sites.
        b: int
            stoichiometric coefficient of bound sites.
        c:
            stoichiometric coefficient of D-loops.

        """
        n = self._ksize - 1

        open_sites = self._sites_array[self._open_sites]
        h_free = Filament.get_binding_trials(open_sites, n)
        h_bound = len(self._fragments)
        h_dloop = len(self._dloops)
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

    def add_fragment(self, fragment: Fragment) -> None:
        n = self._ksize - 1
        positions = fragment.positions
        if isinstance(fragment, Fragment):
            self._fragments[fragment.uid] = fragment
        else:
            raise ValueError("Invalid fragment type, must be Fragment")

        sites = [p for p in range(fragment.start - n, fragment.start)] + positions
        sites = [s for s in sites if s in self._sites_array]
        self._occupied_nts[positions] = 1
        self._open_sites[sites] = 0

    def pop_fragment(self, fragment: Fragment) -> None:
        n = self._ksize - 1
        positions = fragment.positions
        if isinstance(fragment, Fragment):
            self._fragments.pop(fragment.uid)
        else:
            raise ValueError("Invalid fragment type, must be Fragment")

        sites = [p for p in range(fragment.start - n, fragment.start) if not self._occupied_nts[p]] + positions
        sites = [s for s in sites if s not in self._locked_sites and s in self._sites_array]
        self._occupied_nts[positions] = 0
        self._open_sites[sites] = 1

    def add_dloop(self, dloop: Dloop) -> None:
        n = self._ksize - 1
        positions = dloop.positions
        if isinstance(dloop, Dloop):
            self._dloops[dloop.uid] = dloop
        else:
            raise ValueError("Invalid dloop type, must be Dloop")

        sites = [p for p in range(dloop.start - n, dloop.start)] + positions
        sites = [s for s in sites if s in self._sites_array]
        self._occupied_nts[positions] = 1
        self._open_sites[sites] = 0

    def pop_dloop(self, dloop: Dloop) -> None:
        n = self._ksize - 1
        positions = dloop.positions
        if isinstance(dloop, Dloop):
            self._dloops.pop(dloop.uid)
        else:
            raise ValueError("Invalid dloop type, must be Dloop")

        sites = [p for p in range(dloop.start - n, dloop.start) if not self._occupied_nts[p]] + positions
        sites = [s for s in sites if s not in self._locked_sites and s in self._sites_array]
        self._occupied_nts[positions] = 0
        self._open_sites[sites] = 1

    def homology_percentage(self, homologies: int):
        """
        Calculate and record the percentage of homologies at different levels.

        Parameters
        ----------
        homologies : int
            The number of homologies.
        """
        homology_percentage = (homologies / self._size) * 100
        if homology_percentage >= 10:
            if np.isnan(self._records.data["ten_percents_homologous_time"]):
                self._records.data["ten_percents_homologous_time"] = self.time
            if homology_percentage >= 25:
                if np.isnan(self.records.data["twentyfive_percents_homologous_time"]):
                    self.records.data["twentyfive_percents_homologous_time"] = self.time
                if homology_percentage >= 50:
                    if np.isnan(self._records.data["fifty_percents_homologous_time"]):
                        self._records.data["fifty_percents_homologous_time"] = self.time

    def update_capture(self, t: int, genome: Genome, donors: List[Donor], cross_linking: int):
        """
        Update the filament occupancy state and contact matrices based on the current state
        of fragments and D-loops. Count the number of contacts in every genome bins.
        Calculate the number of bound, heterologous, and homologous nucleotides.
        This involves updating the binding states of proteins
        and fragments and updating the contacts between proteins and fragments.

        Parameters

        Notes
        -----
        Get the state of the filament for each nucleotide to see the dynamic along timepoints:
            0 : free site
            1 : heterologous but not invaded (no dloop at this point)
            2 : homologous but not invade
            3 : heterologous and invaded
            4 : homologous and invaded
        """

        bins_to_idx: Dict[str, int] = genome.bins_to_idx
        occupancy_mapping: Dict[Tuple[bool, bool], int] = {
            (False, False): 1, (True, False): 2, (False, True): 3, (True, True): 4}

        # Use default dict with int as the default value type
        prob_detect: Dict = defaultdict(int)

        #   For each fragment, compute binding state and update occupancy state
        for fragment in self._fragments.values():
            is_homologous = False
            for donor in donors:
                if donor.is_matched(fragment):
                    is_homologous = True
                    break

            occupancy_key: Tuple[bool, bool] = (is_homologous, False)
            self._timeseries.occupancy_state[t, fragment.positions] = occupancy_mapping[occupancy_key]
            fragment_bin_idx: int = bins_to_idx[f"{fragment.donor_chr}:{fragment.donor_bin}"]
            self._timeseries.bins_contacts_all[fragment_bin_idx][t] += fragment.size

        #   For each dloop (zipped fragment)
        for dloop in self._dloops.values():
            is_homologous = False
            for donor in donors:
                if donor.is_matched(dloop):
                    is_homologous = True
                    prob_detect[donor.name] += dloop.size / cross_linking
                    break

            occupancy_key: Tuple[bool, bool] = (is_homologous, True)
            self._timeseries.occupancy_state[t, dloop.positions] = occupancy_mapping[occupancy_key]
            dloop_bin_idx = bins_to_idx[f"{dloop.donor_chr}:{dloop.donor_bin}"]
            self._timeseries.bins_contacts_dloops[dloop_bin_idx][t] += dloop.size
            self._timeseries.bins_contacts_all[dloop_bin_idx][t] += dloop.size

        for ii_d, (donor, prob) in enumerate(prob_detect.items()):
            prob = 1 if prob > 1 else prob
            self._timeseries.aggregated_series[ii_d][t] += prob

        # Update the binding timeseries
        n_heterologies = np.sum(np.logical_or(
            self._timeseries.occupancy_state[t] == 1, self._timeseries.occupancy_state[t] == 3))
        n_homologies = np.sum(np.logical_or(
            self._timeseries.occupancy_state[t] == 2, self._timeseries.occupancy_state[t] == 4))
        n_associations = n_heterologies + n_homologies

        self._timeseries.heterologies[self.cell][t] = n_heterologies
        self._timeseries.homologies[self.cell][t] = n_homologies
        self._timeseries.associations[self.cell][t] = n_associations

        self.homology_percentage(n_homologies)

    """
    ##################################
    RAD54 & dloops related functions
    ##################################
    """
    def place_prot54(self):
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
        to_place = self._nb_rad54 + self._nb_rdh54 - 1
        rad54_3_prime = np.arange(self._size - self._rad54_footprint, self._size)
        positions = np.zeros((to_place, self._rad54_footprint), dtype=int)
        occupied_positions = set(rad54_3_prime)

        # Set a maximum time for the loop (in seconds)
        max_loop_time = 10
        start_loop = time()
        current_prot_id = 0
        while current_prot_id < to_place:
            if time() - start_loop > max_loop_time:
                break
            start_index = random.randint(0, self._size - self._rad54_footprint)
            end_index = start_index + self._rad54_footprint
            new_positions = np.arange(start_index, end_index)
            if not occupied_positions.intersection(new_positions):
                positions[current_prot_id] = new_positions
                occupied_positions.update(new_positions)
                current_prot_id += 1

        if current_prot_id < to_place:
            print("Could not place all RAD54 and RDH54 proteins on the filament.")
            percent_rad54 = (self._nb_rad54 - 1) / to_place

            # Determine how many of each protein type to place
            nb_placed = current_prot_id
            nb_rad54_placed = int(nb_placed * percent_rad54)
            positions = positions[:nb_placed, :]

        else:
            nb_rad54_placed = self._nb_rad54 - 1

        rad54_positions = positions[:nb_rad54_placed, :]
        rdh54_positions = positions[nb_rad54_placed:, :]

        # Add the 3' RAD54 positions
        positions = np.vstack((positions, rad54_3_prime))
        rad54_positions = np.vstack((rad54_positions, rad54_3_prime))

        # Sort by first column
        positions = positions[np.argsort(positions[:, 0])]
        rad54_positions = rad54_positions[np.argsort(rad54_positions[:, 0])]
        rdh54_positions = rdh54_positions[np.argsort(rdh54_positions[:, 0])]

        self._prot54_matrix = positions
        self._prot54_array = positions[:, -1]
        self._rad54_matrix = rad54_positions
        self._rad54_array = rad54_positions[:, -1]
        self._rdh54_matrix = rdh54_positions
        self._rdh54_array = rdh54_positions[:, -1]
        
        locked_sites: Set[int] = set(positions.ravel())
        for p in positions[:, 0]:
            for j in range(p - (self._ksize - 1), p):
                locked_sites.add(j)
                
        locked_sites = locked_sites.intersection(self._sites_set)
        
        self._locked_sites = locked_sites
        self._open_sites[list(locked_sites)] = 0

    def count_zipped_nts(self):
        """
        Count the number of invaded nucleotides.

        Returns
        -------
        int
            The total number of invaded nucleotides.
        """
        counter = 0
        for dloop in self._dloops.values():
            counter += dloop.size
        return counter

    def get_zipped_nts(self):
        """
        Get the positions of invaded nucleotides.

        Returns
        -------
        set
            A set containing the positions of invaded nucleotides.
        """
        return {pos for dloop in self._dloops.values() for pos in range(dloop.start, dloop.end + 1)}
