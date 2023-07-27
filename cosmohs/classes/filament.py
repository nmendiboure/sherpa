import random
import numpy as np
import plotly.graph_objs as go
from time import time
from typing import List, Dict
from collections import defaultdict

import system.experiment as exp
from classes.fragment import Fragment, Dloop
from classes.donor import Donor
from classes.microhomology import MicroHomology

from system.global_vars import GlobalVars


class Filament(object):

    """
    A filament represents the flanking sequences of a DSB.
    It is actually a nucleo protein filament (NPF) composed of RAD51 and RPA.
    Some RAD54 and RDH54 (RAD54 paralog) proteins are also present.

    """

    def __init__(self, sequence: str, name: str, micro_size: int):

        # Class GlobalVars is a singleton that contains global variables, namely the current timepoint
        self._global_vars = GlobalVars()

        # Filament related attributes
        self._length: int = len(sequence)
        self.sequence: str = sequence.lower()
        self.name: str = name
        self.contacts_bins: dict = {}
        self.occupancy_state: np.array = np.zeros(self._length, dtype=np.int16)
        self.records: exp.FilamentRecordData = exp.FilamentRecordData()

        # sites related attributes
        self._nb_sites = self._length - micro_size + 1
        self._sites: np.array = np.arange(self._nb_sites, dtype=np.int16)
        self._proteins_locked_sites: np.array = np.array([], dtype=np.int16)

        # fragments and dloops related attributes
        self.fragments: Dict[int: Fragment] = {}
        self.nascent_fragments: Dict[int: Fragment] = {}
        self.fragments_to_extend: Dict[int: Fragment] = {}
        self.fragments_to_zip: Dict[int: Fragment] = {}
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
    def indices(self):
        return self._sites

    @property
    def microsize(self):
        return self._microhomology_size

    @property
    def spacing(self):
        return self.mh_spacings

    def check_rad54_footprint(self):
        if self.rad54_footprint == 0:
            self.rad54_footprint = 1
        if self.rad54_footprint <= self.rad54_alpha:
            self.rad54_alpha = 1

    def clear_occupancies(self):
        self.fragments = {}
        self.fragments_to_extend = {}
        self.nascent_fragments = {}
        self.fragments_to_zip = {}
        self.dloops = {}
        self.occupancy_state = np.zeros(self._length, dtype=int)
        self.records = exp.FilamentRecordData()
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

    def microhomologies_distribution_scatter(self, output_dir: str, mean: bool = True, median: bool = True):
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

    def find_open_sites(self) -> np.array:
        n = self.microsize + self.mh_spacings - 1
        occupancy = np.zeros(self._nb_sites, dtype=np.int8)
        occupancy[self._proteins_locked_sites] = 1

        if self.fragments:
            for fragment in self.fragments.values():
                start = max(0, fragment.start - n)
                end = fragment.end + 1
                occupancy[start: end] = 1

        if self.dloops:
            for dloop in self.dloops.values():
                start = max(0, dloop.start - n)
                end = dloop.end + 1
                occupancy[start: end] = 1

        free_sites = np.where(occupancy == 0)[0]
        return free_sites

    def homology_percentage(self, homologies: int):
        # Look at the homology percentage on the filament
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
            timestep: int,
            donors: List[Donor],
            pop_timeseries: exp.PopTimeSeries,
            binding_timeseries: exp.BindingTimeSeries,
            invasion_mat: exp.FilamentContacts,
            dloop_mat: exp.DloopContacts,
            cross_linking: int
    ):
        """
        Count the number of contacts in every genome bins.
        Calculate the number of bound, heterologous, and homologous nucleotides.
        Get the state of the filament for each nucleotide to see the dynamic along timepoints:
            0 : free site
            1 : heterologous but not invaded (no dloop at this point)
            2 : homologous but not invade
            3 : heterologous and invaded
            4 : homologous and invaded
        """
        bins_to_idx = self.contacts_bins['bins_to_idx']
        if self.dloops:
            for dloop in self.dloops.values():
                if dloop.creation_time == self.time:
                    dloop_bin_idx = bins_to_idx[dloop.donor_bin]
                    dloop_mat.dloop_counter[self.name][self.cell, dloop_bin_idx] += 1
                    dloop_mat.dloop_size[self.name][dloop.donor_bin].append(dloop.size)

        if self.time % timestep == 0:
            # time record
            time_rc = self.time // timestep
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
                invasion_mat.contacts[self.name][time_rc][fragment_bin_idx] += fragment.size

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
                if dloop.creation_time == time_rc:
                    dloop_mat.dloop_counter[self.name][self.cell, dloop_bin_idx] += 1
                    dloop_mat.dloop_size[self.name][dloop.donor_bin].append(dloop.size)
                dloop_mat.contacts[self.name][time_rc][dloop_bin_idx] += dloop.size
                invasion_mat.contacts[self.name][time_rc][dloop_bin_idx] += dloop.size

            for don, prob in prob_detect.items():
                prob = 1 if prob > 1 else prob
                pop_timeseries.prob_detect[don][self.name][time_rc] += prob

            # Update the binding timeseries
            heterologies = np.sum(np.logical_or(self.occupancy_state == 1, self.occupancy_state == 3))
            homologies = np.sum(np.logical_or(self.occupancy_state == 2, self.occupancy_state == 4))
            binding_timeseries.heterologies[self.name][time_rc] = heterologies
            binding_timeseries.homologies[self.name][time_rc] = homologies
            binding_timeseries.bound[self.name][time_rc] = heterologies + homologies
            self.homology_percentage(int(homologies))

    """
    ##################################
    RAD54 & dloops related functions
    ##################################
    """
    def place_rad54_rdh54(self):
        """
        Randomly place RAD54 and RDH54 proteins on the filament.
        """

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
        self._proteins_locked_sites = np.array(sorted(proteins_locked_sites))
        mask = np.isin(self._proteins_locked_sites, self.indices)
        self._proteins_locked_sites = self._proteins_locked_sites[mask]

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
