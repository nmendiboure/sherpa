import math
import random
import time
import numba
import numpy as np
import plotly.graph_objs as go

from collections import defaultdict


import genomatch.classes as cl

DEFAULT_SEQUENCE = "CHANGE-ME-NOW!"


class Filament(object):

    @classmethod
    def default(cls):
        return cls(name="default", sequence=DEFAULT_SEQUENCE, ksize=8)

    def __str__(self):
        return f"Filament {self.name} with sequence and size {self.size} bp."

    def __init__(self, name: str, sequence: str, ksize: int):

        self.name: str = name
        self.sequence: str = sequence.lower()
        self.size: int = len(sequence)
        self.n_sites = self.size - ksize + 1
        self.ksize: int = ksize
        self.sites: np.array(int) = np.arange(self.n_sites)

        self.kmers_list: list[str] = [str.lower(self.sequence[i: i + self.ksize]) for i in range(self.n_sites)]
        self.kmers_occ: np.array(int) = np.zeros(self.n_sites, dtype=int)
        self.kmers_proba: np.array(float) = np.zeros(self.n_sites, dtype=float)
        self.kmers_mat: np.ndarray = np.array([], dtype=int)
        self.kmers_index: dict[str, np.array] = {}

        self.fragments: dict[int: cl.Fragment] = {}
        self.dloops: dict[int: cl.Dloop] = {}

        self.nb_rad54: int = 0
        self.nb_rdh54: int = 0
        self.rad54_footprint: int = 0
        self.rad54_alpha: int = 0

        self.prot54_locked_sites: np.array(int) = np.array([], dtype=int)
        self.prot54_matrix: np.ndarray = np.array([], dtype=int)
        self.rad54_matrix: np.ndarray = np.array([], dtype=int)
        self.rdh54_matrix: np.ndarray = np.array([], dtype=int)
        self.prot54_array: np.array(int) = np.array([], dtype=int)
        self.rad54_array: np.array(int) = np.array([], dtype=int)
        self.rdh54_array: np.array(int) = np.array([], dtype=int)

    """
    #############################################
    Filament & Micro-homologies related functions
    #############################################
    """

    def _reset_kmers_attributes(self):
        self.kmers_list = [str.lower(self.sequence[i: i + self.ksize]) for i in range(self.n_sites)]
        self.kmers_occ = np.zeros(self.n_sites, dtype=int)
        self.kmers_proba = np.zeros(self.n_sites, dtype=float)
        self.kmers_mat = np.array([], dtype=int)
        self.kmers_index = {}

    def set_sequence(self, sequence: str):
        self.sequence = sequence.lower()
        self.size = len(sequence)
        self.n_sites = self.size - self.ksize + 1
        self.sites: np.array = np.arange(self.n_sites)
        self._reset_kmers_attributes()

    def set_kmers(self, kmerus: tuple[dict[str, np.array], np.array]):
        index, matrix = kmerus

        for ii_k, kmer in enumerate(self.kmers_list):
            self.kmers_occ[ii_k] = index[kmer].shape[0]
            self.kmers_index[kmer] = index[kmer]

        all_keys = list(index.keys())
        submatrix_index = np.array([all_keys.index(kmer) for kmer in self.kmers_list])
        self.kmers_mat = matrix[submatrix_index]

        kmers_proba = matrix[:, -1].copy()
        k_boost = math.floor(math.log10(1/max(kmers_proba)))
        kmers_proba = np.power(10, k_boost) * kmers_proba
        self.kmers_proba = kmers_proba

    def get_kmer_locus(self, kmer: str, chr_id: int, bin_id: int) -> tuple[int, int]:
        if kmer not in self.kmers_index:
            raise ValueError(f"Kmer {kmer} not found in the index.")

        all_candidates = self.kmers_index[kmer][
            (self.kmers_index[kmer][:, 0] == chr_id) &
            (self.kmers_index[kmer][:, 3] == bin_id)
        ]

        if len(all_candidates) == 1:
            index = 0
        else:
            index = int(random.random() * len(all_candidates))

        row = all_candidates[index]
        strand = row[1]
        pos = row[2]

        return strand, pos

    def scatter_plot_kmers_distribution(self, output_dir: str, mean: bool = True, median: bool = True) -> None:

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

        occ = self.kmers_occ
        uid = np.arange(len(occ))
        micro_size = self.ksize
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
        fig.write_image(f"{output_dir}/{self.name}_kmers_distribution.png")

    """
    #############################
    ######## Methods ############
    #############################
    """

    # def save(self, attr: str, dir: str, **kwargs) -> None:
    #     if attr == "timeseries":
    #         self.timeseries.save(
    #             attr="associations_matrix", path=f"{dir}/{self.name}_associations_timeseries_matrix.npz")
    #
    #         self.timeseries.save(
    #             attr="heterologies_matrix", path=f"{dir}/{self.name}_heterologies_timeseries_matrix.npz")
    #
    #         self.timeseries.save(
    #             attr="homologies_matrix", path=f"{dir}/{self.name}_homologies_timeseries_matrix.npz")
    #
    #         self.timeseries.save(
    #             attr="population_timeseries", path=f"{dir}/{self.name}_aggregates_matrix.npz", **kwargs)
    #
    #     elif attr == "bins" or attr == "bins_contacts":
    #         self.timeseries.save(
    #             attr="bins_contacts_all", path=f"{dir}/{self.name}_bins_contacts_all_matrix.npz")
    #
    #         self.timeseries.save(
    #             attr="bins_contacts_dloops", path=f"{dir}/{self.name}_bins_contacts_dloops_matrix.npz")
    #
    #         self.timeseries.save(attr="dloops_sizes", path=f"{dir}/{self.name}_dloops_sizes_per_bin.pkl")
    #
    #     elif attr == "occupancy_states" or attr == "trace":
    #         self.timeseries.save(attr="occupancy_states", path=f"{dir}/{self.name}_trace_matrix.npz",
    #                              rad54=self.rad54_array, rdh54=self.rdh54_array)

    # def plot(self, attr: str, plots_dir: str, cell: int = 0, n_plots: int = 10, **kwargs) -> None:
    #
    #     if attr == "timeseries":
    #         self.timeseries.plot_trajectory(attr="associations_matrix", plots_dir=plots_dir, n_plots=n_plots)
    #         self.timeseries.plot_trajectory(attr="heterologies_matrix", plots_dir=plots_dir, n_plots=n_plots)
    #         self.timeseries.plot_trajectory(attr="homologies_matrix", plots_dir=plots_dir, n_plots=n_plots)
    #         self.timeseries.plot_aggregate(plots_dir=plots_dir)
    #
    #     elif attr == "occupancy_states" or attr == "trace":
    #         self.timeseries.plot_occupancy_states(
    #             plots_dir=plots_dir, cell=cell,
    #             rad54_positions=self.rad54_matrix, rdh54_positions=self.rdh54_matrix)
    #
    #     elif attr == "bins" or attr == "bins_contacts":
    #         self.timeseries.bins_heatmap(plots_dir=plots_dir, contact_type="all", color_scale="Aggrnyl")
    #         self.timeseries.bins_heatmap(plots_dir=plots_dir, contact_type="dloop", color_scale="Oryel")
    #         self.timeseries.dloops_barplots(plots_dir=plots_dir)

    def set_proteins(self, nb_rad54: float, nb_rdh54: float, rad54_footprint: int, rad54_alpha: int):
        if isinstance(nb_rad54, float):
            nb_rad54 = math.floor(nb_rad54 * self.size)
        if isinstance(nb_rdh54, float):
            nb_rdh54 = math.floor(nb_rdh54 * self.size)
        self.nb_rad54 = nb_rad54
        self.nb_rdh54 = nb_rdh54
        self.rad54_footprint = rad54_footprint
        self.rad54_alpha = rad54_alpha
        self.check_rad54_footprint()
        self.place_prot54()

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

    # def init_timeseries(
    #         self,
    #         n_tp: int,
    #         timestep_capture: int,
    #         n_cells,
    #         donors_names: list[str],
    #         bins_names: list[str]
    # ) -> None:
    #
    #     self.timeseries = cl.Timeseries(
    #         n_tp=n_tp,
    #         ts=timestep_capture,
    #         n_cells=n_cells,
    #         name=self.name,
    #         size=self.size,
    #         donors_names=donors_names,
    #         bins_names=bins_names
    #     )
    #
    # def init_records(self) -> None:
    #     self.records_data["associations_count"] = 0
    #     self.records_data["associations_homologous_count"] = 0
    #     self.records_data["10%_homologous_timepoint"] = np.nan
    #     self.records_data["25%_homologous_timepoint"] = np.nan
    #     self.records_data["50%_homologous_timepoint"] = np.nan
    #
    #     self.records_data["dloops_count"] = 0
    #     self.records_data["dloops_homologous_count"] = 0
    #     self.records_data["1st_dloop_timepoint"] = np.nan
    #     self.records_data["1st_dloop_homologous_timepoint"] = np.nan
    #     self.records_data["dloops_heterologous_total_size"] = 0
    #     self.records_data["dloops_homologous_total_size"] = 0
    #
    #     self.records_data["koff1_disruptions_count"] = 0
    #     self.records_data["koff2_disruptions_count"] = 0
    #
    #     self.records_data["recombination_trigger_timepoint"] = np.nan
    #     self.records_data["recombination_filament_location"] = np.nan
    #     self.records_data["recombination_donor_type"] = np.nan
    #     self.records_data["recombination_type"] = np.nan

    def reset_cell(self):
        """
        Clear all the occupancy-related attributes of the filament.
        The filament attributes reset include the fragment dictionaries, occupancy state,
        record data, RAD54 and RDH54 counts and positions.
        """

        self.fragments = {}
        self.dloops = {}
        self.nb_rad54 = 0
        self.nb_rdh54 = 0

        self.prot54_matrix = np.array([], dtype=int)
        self.prot54_array = np.array([], dtype=int)
        self.rad54_matrix = np.array([], dtype=int)
        self.rdh54_matrix = np.array([], dtype=int)
        self.rad54_array = np.array([], dtype=int)
        self.rdh54_array = np.array([], dtype=int)


    """
    ####################################
    RAD51 occupancies related functions
    ####################################
    """

    def get_open_sites(self) -> np.array:
        """
        Find open sites on the filament.
        An open site is a site that is neither occupied
        by a protein nor a fragment nor a D-loop.
        """
        starts_array = np.array([f.start for f in self.fragments.values()] + [d.start for d in self.dloops.values()])
        ends_array = np.array([f.end for f in self.fragments.values()] + [d.end for d in self.dloops.values()])
        return self.__get_open_sites(self.n_sites, self.ksize, self.prot54_locked_sites, starts_array, ends_array)

    @staticmethod
    @numba.njit
    def __get_open_sites(
            n_sites: int,
            ksize: int,
            locked_sites: np.array,
            starts_array: np.array,
            ends_array: np.array
    ) -> np.array:

        n = ksize - 1
        occupancy: np.array = np.zeros(n_sites, dtype=np.int8)
        occupancy[locked_sites] = 1

        adjusted_starts = np.maximum(starts_array - n, 0)
        adjusted_ends = np.minimum(ends_array + 1, n_sites)
        for start, end in zip(adjusted_starts, adjusted_ends):
            occupancy[start:end] = 1

        free_sites = np.nonzero(occupancy == 0)[0]
        return free_sites

    def get_total_trials(self, a: int, b: int, c: int) -> tuple[int, int, int, int]:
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
n_
        """
        open_sites = self.get_open_sites()
        n_free = self.__get_n_free_sites(open_sites, self.sites, self.ksize)
        n_bound = len(self.fragments)
        n_dloop = len(self.dloops)
        n_trials = a * n_free + b * n_bound + c * n_dloop
        return n_trials, n_free, n_bound, n_dloop

    @staticmethod
    @numba.njit
    def __get_n_free_sites(
            open_sites_bool: np.array,
            sites_array: np.array,
            ksize: int
    ) -> int:

        sites = sites_array[open_sites_bool]
        spacing = np.diff(sites)
        overlapping_sites = np.sum(spacing == 1)
        non_overlapping_sites = np.sum(spacing > ksize - 1)
        if overlapping_sites == 0:
            overlapping_groups = 0
        elif overlapping_sites < ksize:
            overlapping_groups = 1
        else:
            overlapping_groups = overlapping_sites // ksize
        return non_overlapping_sites + overlapping_groups

    def homology_percentage(self, homologies: int, t: int):
        """
        Calculate and record the percentage of homologies at different levels.

        Parameters
        ----------
        homologies : int
            The number of homologies.
        t : int
            The current time point.
        """
        homology_percentage = (homologies / self.size) * 100
        if homology_percentage >= 10:
            if np.isnan(self.records_data["10%_homologous_timepoint"]):
                self.records_data["10%_homologous_timepoint"] = t
            if homology_percentage >= 25:
                if np.isnan(self.records_data["25%_homologous_timepoint"]):
                    self.records_data["25%_homologous_timepoint"] = t
                if homology_percentage >= 50:
                    if np.isnan(self.records_data["50%_homologous_timepoint"]):
                        self.records_data["50%_homologous_timepoint"] = t

    def update_capture(
            self,
            t: int,
            c: int,
            genome: cl.Genome,
            donors: list[cl.Donor],
            cross_linking: int
    ) -> None:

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

        bins_to_idx: dict[str, int] = genome.bins_to_idx
        occupancy_mapping: dict[tuple[bool, bool], int] = {
            (False, False): 1, (True, False): 2, (False, True): 3, (True, True): 4}

        # Use default dict with int as the default value type
        prob_detect: dict = defaultdict(int)

        #   For each fragment, compute binding state and update occupancy state
        for fragment in self.fragments.values():
            is_homologous = False
            for donor in donors:
                if donor.is_matched(fragment):
                    is_homologous = True
                    break

            occupancy_key: tuple[bool, bool] = (is_homologous, False)
            self.timeseries.occupancy_states[t, fragment.positions] = occupancy_mapping[occupancy_key]
            fragment_bin_idx: int = bins_to_idx[f"{fragment.donor_chr}:{fragment.donor_bin}"]
            self.timeseries.bins_contacts_all[t][fragment_bin_idx] += fragment.size

        #   For each dloop (zipped fragment)
        for dloop in self.dloops.values():
            is_homologous = False
            for donor in donors:
                if donor.is_matched(dloop):
                    is_homologous = True
                    prob_detect[donor.name] += dloop.size / cross_linking
                    break

            occupancy_key: tuple[bool, bool] = (is_homologous, True)
            self.timeseries.occupancy_states[t, dloop.positions] = occupancy_mapping[occupancy_key]
            dloop_bin_idx = bins_to_idx[f"{dloop.donor_chr}:{dloop.donor_bin}"]
            self.timeseries.bins_contacts_dloops[t][dloop_bin_idx] += dloop.size
            self.timeseries.bins_contacts_all[t][dloop_bin_idx] += dloop.size

        for ii_d, (donor, prob) in enumerate(prob_detect.items()):
            prob = 1 if prob > 1 else prob
            self.timeseries.population_timeseries[ii_d][t] += prob

        # Update the binding timeseries
        n_heterologies = np.sum(np.logical_or(
            self.timeseries.occupancy_states[t] == 1, self.timeseries.occupancy_states[t] == 3))
        n_homologies = np.sum(np.logical_or(
            self.timeseries.occupancy_states[t] == 2, self.timeseries.occupancy_states[t] == 4))
        n_associations = n_heterologies + n_homologies

        self.timeseries.heterologies_matrix[c][t] = n_heterologies
        self.timeseries.homologies_matrix[c][t] = n_homologies
        self.timeseries.associations_matrix[c][t] = n_associations

        self.homology_percentage(n_homologies, t)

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
        to_place = self.nb_rad54 + self.nb_rdh54 - 1
        rad54_3_prime = np.arange(self.size - self.rad54_footprint, self.size)
        positions = np.zeros((to_place, self.rad54_footprint), dtype=int)
        occupied_positions = set(rad54_3_prime)

        # set a maximum time for the loop (in seconds)
        max_loop_time = 10
        start_loop = time.time()
        current_prot_id = 0
        while current_prot_id < to_place:
            if time.time() - start_loop > max_loop_time:
                break
            start_index = random.randint(0, self.size - self.rad54_footprint)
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

        self.prot54_matrix = positions
        self.prot54_array = positions[:, -1]
        self.rad54_matrix = rad54_positions
        self.rad54_array = rad54_positions[:, -1]
        self.rdh54_matrix = rdh54_positions
        self.rdh54_array = rdh54_positions[:, -1]
        
        locked_sites: set[int] = set(positions.ravel())
        for p in positions[:, 0]:
            for j in range(p - (self.ksize - 1), p):
                locked_sites.add(j)

        locked_sites = locked_sites.intersection(set(self.sites))
        self.prot54_locked_sites = np.array(list(locked_sites), dtype=int)

    def count_zipped_nts(self):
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

    def get_zipped_nts(self):
        """
        Get the positions of invaded nucleotides.

        Returns
        -------
        set
            A set containing the positions of invaded nucleotides.
        """
        return {pos for dloop in self.dloops.values() for pos in range(dloop.start, dloop.end + 1)}
