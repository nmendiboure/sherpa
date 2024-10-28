import math
import random
import time

import numpy as np
import plotly.graph_objs as go
from itertools import product

from numpy.lib.npyio import NpzFile

import genomatch.classes.dloop as dl
import genomatch.classes.fragment as fg
import genomatch.classes.track as tr

DEFAULT_SEQUENCE = "CHANGE-ME-NOW!"
DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080


class Filament(object):

    @classmethod
    def default(cls):
        return cls(name="default", sequence=DEFAULT_SEQUENCE, ksize=8)

    def __init__(self, name: str, sequence: str, ksize: int):

        self.name: str = name
        self.sequence: str = sequence.lower()
        self.size: int = len(sequence)
        self.n_sites = self.size - ksize + 1
        self.ksize: int = ksize
        self.sites: np.array(int) = np.arange(self.n_sites)
        self.sites2: np.array(int) = np.arange(self.size)


        self.current_bin_id: int = 0
        self.location_type: str = "proximal"

        self.kmers_index: dict[str, np.array] = {}
        self.kmers_list: list[str] = [str.lower(self.sequence[i: i + self.ksize]) for i in range(self.n_sites)]
        self.kmers_tot_occ: np.array(int) = np.zeros(self.n_sites, dtype=int)
        self.kmers_occ_freq_matrix: np.ndarray = np.array([], dtype=float)

        # These attributes will change every time a
        # new locus will be randomly reached by the filament
        self.kmers_x_hic_matrix: np.ndarray = np.array([], dtype=float)
        self.kmers_x_hic_cumu_matrix = np.array([], dtype=float)
        self.kmers_x_hic_proba: np.array(float) = np.zeros(self.size, dtype=bool)

        self.fragments: dict[int: fg.Fragment] = {}
        self.dloops: dict[int: dl.Dloop] = {}
        self.extending: list[int] = []
        self.occupied_sites: np.array(int) = np.zeros(self.size, dtype=int)

        self.nb_rad54: int = 0
        self.nb_rdh54: int = 0
        self.rad54_footprint: int = 0
        self.mm_rad54: int = 0

        self.rpa_sites: list[np.array] = []
        self.prot54_locked_sites: np.array(int) = np.array([], dtype=int)
        self.prot54_matrix: np.ndarray = np.array([], dtype=int)
        self.rad54_matrix: np.ndarray = np.array([], dtype=int)
        self.rdh54_matrix: np.ndarray = np.array([], dtype=int)
        self.prot54_array: np.array(int) = np.array([], dtype=int)
        self.rad54_array: np.array(int) = np.array([], dtype=int)
        self.rdh54_array: np.array(int) = np.array([], dtype=int)

        self.occupancy: tr.Occupancy = tr.Occupancy.default()

    """
    #############################################
    Filament & Micro-homologies related functions
    #############################################
    """

    def _reset_kmers_attributes(self):
        self.kmers_index = {}
        self.kmers_list = [str.lower(self.sequence[i: i + self.ksize]) for i in range(self.n_sites)]
        self.kmers_tot_occ = np.zeros(self.n_sites, dtype=int)
        self.kmers_x_hic_matrix: np.ndarray = np.array([], dtype=float)
        self.kmers_x_hic_cumu_matrix = np.array([], dtype=float)
        self.kmers_x_hic_proba: np.array(float) = np.zeros(self.n_sites, dtype=float)

    def set_sequence(self, sequence: str):
        self.sequence = sequence.lower()
        self.size = len(sequence)
        self.n_sites = self.size - self.ksize + 1
        self.sites: np.array = np.arange(self.n_sites)
        self.sites2: np.array = np.arange(self.size)
        self.occupied_sites = np.zeros(self.size, dtype=bool)
        self._reset_kmers_attributes()

    def set_kmers(self, kmerus: NpzFile):
        def generate_kmers_product():
            klist = product('atcg', repeat=self.ksize)
            return sorted([''.join(k) for k in klist])

        for ii_k, kmer in enumerate(self.kmers_list):
            self.kmers_tot_occ[ii_k] = kmerus[kmer].shape[0]
            self.kmers_index[kmer] = kmerus[kmer]

        all_keys = generate_kmers_product()
        submatrix_index = np.array([all_keys.index(kmer) for kmer in self.kmers_list])
        self.kmers_occ_freq_matrix = kmerus["matrix"][submatrix_index]

    def move(self, hic_matrix: np.ndarray, destination_bin_id: int, destination_type: str):
        if destination_bin_id == self.current_bin_id:
            return

        self.current_bin_id = destination_bin_id
        hic_viewpoint = hic_matrix[self.current_bin_id, :]
        self.kmers_x_hic_matrix = self.kmers_occ_freq_matrix * hic_viewpoint
        self.kmers_x_hic_cumu_matrix = np.cumsum(self.kmers_x_hic_matrix, axis=1)

        kmers_proba = self.kmers_x_hic_cumu_matrix[:, -1].copy()
        kmers_proba /= kmers_proba.sum()

        k_boost = math.floor(math.log10(1/kmers_proba.max()))
        kmers_proba *= 10 ** k_boost

        self.kmers_x_hic_proba = kmers_proba
        self.location_type = destination_type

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

        occ = self.kmers_tot_occ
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
            width=DEFAULT_WIDTH,
            height=DEFAULT_HEIGHT,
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

    def set_proteins(self, nb_rad54: float, nb_rdh54: float, rad54_footprint: int, mm_rad54: int):
        if isinstance(nb_rad54, float):
            nb_rad54 = math.floor(nb_rad54 * self.size)
        if isinstance(nb_rdh54, float):
            nb_rdh54 = math.floor(nb_rdh54 * self.size)
        self.nb_rad54 = nb_rad54
        self.nb_rdh54 = nb_rdh54
        self.rad54_footprint = rad54_footprint
        self.mm_rad54 = mm_rad54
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
        if self.rad54_footprint <= self.mm_rad54:
            self.mm_rad54 = self.rad54_footprint - 1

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

        # s : minimal spacing between a nascent fragment and an existing one (1 Rad51 : 3 nts)
        s = 3
        # n : spacing required between two fragments to avoid overlapping on 5' end
        n = self.ksize - 1

        # sites_state = np.zeros(self.n_sites, dtype=bool)
        # sites_state[
        #     np.clip(
        #         np.hstack([
        #             np.where(self.occupied_sites)[0] - n - s,
        #             np.where(self.occupied_sites)[0],
        #             np.where(self.occupied_sites)[0] + 1 + s
        #         ])
        #     , 0, self.n_sites-1)
        # ] = 1

        occupied_sites = self.sites2[self.occupied_sites]

        neighbor_indices = np.hstack([
            occupied_sites - n - s,
            occupied_sites,
            occupied_sites + 1 + s
        ])

        # neighbor_indices = np.minimum(neighbor_indices, self.n_sites - 1)
        # neighbor_indices = np.maximum(neighbor_indices, 0)

        neighbor_indices = np.clip(neighbor_indices, 0, self.n_sites - 1)

        open_sites_mask = np.zeros(self.n_sites, dtype=bool)
        open_sites_mask[neighbor_indices] = 1
        open_sites = self.sites[open_sites_mask == 0]
        return open_sites


        # locked_arrays = [self.prot54_locked_sites, *self.rpa_sites]
        #
        # starts_array = []
        # ends_array = []
        # if self.fragments:
        #     starts_array = [f.start for f in self.fragments.values()]
        #     ends_array = [f.end for f in self.fragments.values()]
        # if self.dloops:
        #     starts_array += [d.start for d in self.dloops.values()]
        #     ends_array += [d.end for d in self.dloops.values()]
        #
        # starts_array = np.array(starts_array, dtype=int)
        # ends_array = np.array(ends_array, dtype=int)
        #
        # # s : minimal spacing between a nascent fragment and an existing one (1 Rad51 : 3 nts)
        # s = 3
        # # n : spacing required between two fragments to avoid overlapping on 5' end
        # n = self.ksize - 1
        # occupancy: np.array = np.zeros(self.n_sites, dtype=np.int8)
        # for locked_sites in locked_arrays:
        #     occupancy[locked_sites] = 1
        #
        # if len(starts_array) > 0:
        #     adjusted_starts = np.maximum(starts_array - n - s, 0)
        #     adjusted_ends = np.minimum(ends_array + 1 + s, self.n_sites)
        #     for start, end in zip(adjusted_starts, adjusted_ends):
        #         occupancy[start:end] = 1
        #
        # free_sites = np.flatnonzero(occupancy == 0)
        # return free_sites


    def get_total_trials(
            self, a: int, b: int, c: int, d: int, e: int) -> tuple[int, int, int, int, int, int]:

        """
        Calculate the total number of trials per time point.
        h_free : maximum number of binding trials on the whole filament
        h_bound : number of bound micro-homologies (extended or not)
        h_ext : number of candidate fragments to extend
        h_dloop : number of D-loops on the whole filament.
        h_rpa : number of empty sites. After a dloop disruption, the site is empty until Rad51 binds again.

        The stoichiometric coefficients a, b, c, d, e, f are used according
        to the number of possible outcomes for each state :

        a. free site (h_free) -> 1 pathway : can bind a micro-homology (kon1)
        b. all bound fragments / MHs (h_bound) -> 1 pathway : can be dissociated (koff1)
        c. extending fragment (h_ext) -> 1 pathway : extend as long as possible (kext)
        d. dloop (h_dloop) -> 2 pathways : can be dissociated (koff2) or trigger the recombination (kre1/kre2)
        e. rpa site (h_rpa) -> 1 pathway : can be occupied by Rad51 (kon2)

        Parameters
        ----------
        a: int
            stoichiometric coefficient of free sites.
        b: int
            stoichiometric coefficient of all bound fragments.
        c: int
            stoichiometric coefficient of extending fragments.
        d: int
            stoichiometric coefficient of d-loops.
        e: int
            stoichiometric coefficient of rpa sites.
        """

        open_sites = self.get_open_sites()
        n_free = self.__get_n_free_sites(open_sites, self.sites, self.ksize)
        n_bound = len(self.fragments)
        n_ext = len(self.extending)
        n_dloop = len(self.dloops)
        n_rpa = len(self.rpa_sites)

        n_trials = a * n_free + b * n_bound + c * n_ext + d * n_dloop + e * n_rpa
        return n_trials, n_free, n_bound, n_ext, n_dloop, n_rpa

    @staticmethod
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

        self.occupied_sites[positions.ravel()] = 1

        # locked_sites: set[int] = set(positions.ravel())
        # for p in positions[:, 0]:
        #     for j in range(p - (self.ksize - 1), p):
        #         locked_sites.add(j)
        #
        # locked_sites = locked_sites.intersection(set(self.sites))
        # self.prot54_locked_sites = np.array(list(locked_sites), dtype=int)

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

    def get_zipped_nts(self) -> set[int]:
        """
        Get the positions of invaded nucleotides.

        Returns
        -------
        set
            A set containing the positions of invaded nucleotides.
        """
        return {pos for dloop in self.dloops.values() for pos in range(dloop.start, dloop.end + 1)}
