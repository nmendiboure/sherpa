import cProfile
import copy
import os
import random
import shutil
import sys
import tarfile
import numpy as np
import bisect
from os.path import join
from datetime import datetime
from collections import defaultdict

import genomatch.classes.genome as gn
import genomatch.classes.donor as dn
import genomatch.classes.filament as fl
import genomatch.classes.protocol as pt
import genomatch.classes.stats as st
import genomatch.classes.fragment as fg
import genomatch.classes.dloop as dl

import genomatch.common.log as log
import genomatch.common.utils as ut

logger = log.logger


class Simu(object):
    def __init__(self, params: dict):
        self.protocol: pt.SimuProtocol = pt.SimuProtocol()
        self.protocol.build(**params)
        self.filaments: list[fl.Filament] = []
        self.genome: gn.Genome = gn.Genome.default()
        self.donors: list[dn.Donor] = []
        self.dirs: dict[str, str] = {}

        self.uid: str = self.protocol.create_uid()
        self.stats: st.Stats = st.Stats.default()

        self._filaments_names = []
        self._donors_names = []
        self._bins_names = []
        self._idx_to_filament: dict[int, str] = {}
        self._idx_to_donor: dict[int, str] = {}
        self._filament_to_idx: dict[str, int] = {}
        self._donor_to_idx: dict[str, int] = {}

    def set_genome(self, genome: gn.Genome):
        if not isinstance(genome, gn.Genome):
            logger.error("Genome must be a Genome object")
            sys.exit(1)
        self.genome = genome
        self._bins_names = list(self.genome.bins_to_idx.keys())

    def set_donors(self, args):
        for ii_a, arg in enumerate(args):
            if not isinstance(arg, dn.Donor):
                logger.error("Donor must be a Donor object")
                sys.exit(1)
            self.donors.append(arg)
            self._donors_names.append(arg.name)
            self._donor_to_idx[arg.name] = ii_a
            self._idx_to_donor[ii_a] = arg.name

    def set_filaments(self, args):
        for ii_a, arg in enumerate(args):
            if not isinstance(arg, fl.Filament):
                logger.error("Filament must be a Filament object")
                sys.exit(1)
            self.filaments.append(arg)
            self._filaments_names.append(arg.name)
            self._filament_to_idx[arg.name] = ii_a
            self._idx_to_filament[ii_a] = arg.name

    def make_logfile(self):
        """
        Create a logfile of the simulation parameters inside the simulation directory
        """
        logfile_path = join(self.dirs['simu'], "logfile.txt")
        logfile = open(logfile_path, "w")
        logfile.write('SIMULATION PARAMETERS logfileFILE \n')

        logfile.write('kon : ' + str(self.protocol.kon) + '\n')
        logfile.write('koff1 : ' + str(self.protocol.koff1) + '\n')
        logfile.write('koff2 : ' + str(self.protocol.koff2) + '\n')
        logfile.write('ke1 : ' + str(self.protocol.ke1) + '\n')
        logfile.write('ke2 : ' + str(self.protocol.ke2) + '\n')
        logfile.write('RAD54 proportion : ' + str(self.protocol.prop_rad54) + '\n')
        logfile.write('RDH54 proportion : ' + str(self.protocol.prop_rdh54) + '\n')
        logfile.write('RAD54 footprint : ' + str(self.protocol.rad54_footprint) + '\n')
        logfile.write(f"RAD54 tolerance : 1 / {self.protocol.rad54_alpha} \n")
        logfile.write('allowed max mismatches per triplet of RAD51 : ' + str(self.protocol.n_triplet) + '\n')
        logfile.write('allowed contiguous: ' + str(self.protocol.n_contiguous) + '\n\n')

    def build_dirs(self, batch_dirs: dict[str, str]):
        """
        Construct all the needed directories to store data and results
        By default the name / id of the simulation is the concatenation
        of its main parameters values
        """

        self.dirs = {name: path for name, path in batch_dirs.items()}

        self.dirs['simu'] = join(self.dirs['batch'], self.uid)
        self.dirs['timeseries'] = join(self.dirs['simu'], 'timeseries')
        self.dirs['kymographes'] = join(self.dirs['simu'], 'kymographes')

        self.dirs['records'] = join(self.dirs['simu'], 'records')
        self.dirs['bins'] = join(self.dirs['simu'], 'bins')
        self.dirs['plots'] = join(self.dirs['simu'], 'plots')

        if not os.path.exists(self.dirs['simu']):
            os.makedirs(self.dirs['simu'])
        else:
            shutil.rmtree(self.dirs['simu'])
            os.makedirs(self.dirs['simu'])

        #   making tables and text results directories
        os.makedirs(self.dirs['timeseries'])
        os.makedirs(self.dirs['records'])
        os.makedirs(self.dirs['bins'])

        #   making plots directories and subdirectories
        if self.protocol.plot > 0:
            os.makedirs(self.dirs['plots'])
            os.makedirs(join(self.dirs['plots'], "trajectories"))
            os.makedirs(join(self.dirs['plots'], "heatmaps"))
            os.makedirs(join(self.dirs['plots'], "barplots"))
            os.makedirs(join(self.dirs['plots'], "kymographes"))

        os.makedirs(self.dirs['kymographes'])
        self.make_logfile()

    def compress(self):
        if not self.protocol.compress:
            return
        with tarfile.open(join(self.dirs['simu'], 'timeseries.tar.gz'), 'w:gz') as ts_tar:
            ts_tar.add(self.dirs['timeseries'], arcname='')
        shutil.rmtree(self.dirs['timeseries'])

        with tarfile.open(join(self.dirs['simu'], 'bins.tar.gz'), 'w:gz') as bins_tar:
            bins_tar.add(self.dirs['bins'], arcname='')
        shutil.rmtree(self.dirs['bins'])

    # def plot(self):
    #     if not self.protocol.plot:
    #         return
    #
    #     for filament in self.filaments:
    #         filament.plot("timeseries", self.dirs["plots"], self.protocol.n_plots)
    #
    #     for filament in self.filaments:
    #         filament.plot("bins", self.dirs["plots"])



    """
    #################################################################################################
    ####### #######                                                                   ####### #######
    #######                            SIMULATION CORE  METHODS                               #######
    ####### #######                                                                   ####### #######
    #################################################################################################
    """

    @staticmethod
    def check_for_overlaps(filament: fl.Filament, fragment: fg.Fragment) -> None:
        """

        """
        """
        ####################################
        #####    CHECK FOR OVERLAPS    #####
        ####################################
        """

        frag_a = fragment
        frag_a_pos = set(fragment.positions)
        frag_to_remove = []
        for frag_b in list(filament.fragments.values()):
            if frag_a.uid == frag_b.uid:
                continue

            overlapped_pos = frag_a_pos.intersection(frag_b.positions)
            if overlapped_pos:
                if len(overlapped_pos) == frag_b.size:
                    frag_to_remove.append(frag_b)
                else:
                    overlapped_pos_list = list(overlapped_pos)
                    idx = [frag_b.positions.index(pos) for pos in overlapped_pos_list]
                    frag_b.positions = [pos for pos in frag_b.positions if pos not in overlapped_pos_list]
                    frag_b.mismatches = [pos for pos in frag_b.mismatches if pos not in overlapped_pos_list]
                    frag_b.donor_positions = [pos for i, pos in enumerate(frag_b.donor_positions) if i not in idx]
                    frag_b.start = frag_b.positions[0]
                    frag_b.end = frag_b.positions[-1]
                    frag_b.size -= len(overlapped_pos_list)

        for frag in frag_to_remove:
            filament.fragments.pop(frag.uid)

    def homology_percentage(self, filament: fl.Filament, homologies: int, t: int, c: int):
        """
        Calculate and record the percentage of homologies at different levels.
        """
        homology_percentage = (homologies / filament.size) * 100
        f = self._filament_to_idx[filament.name]

        if homology_percentage >= 10:
            if np.isnan(self.stats.data["10%_homologous_timepoint"][c, f]):
                self.stats.data["10%_homologous_timepoint"][c, f] = t

                if homology_percentage >= 25:
                    if np.isnan(self.stats.data["25%_homologous_timepoint"][c, f]):
                        self.stats.data["25%_homologous_timepoint"][c, f] = t

                    if homology_percentage >= 50:
                        if np.isnan(self.stats.data["50%_homologous_timepoint"][c, f]):
                            self.stats.data["50%_homologous_timepoint"][c, f] = t

    def update_records(self, t: int, c: int, filament: fl.Filament) -> None:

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

        cross_linking: int = self.protocol.crosslink_density
        bins_to_idx: dict[str, int] = self.genome.bins_to_idx
        occupancy_mapping: dict[tuple[bool, bool], int] = {
            (False, False): 1, (True, False): 2, (False, True): 3, (True, True): 4}

        # Use default dict with int as the default value type
        prob_detect: dict = defaultdict(int)

        #   For each fragment, compute binding state and update occupancy state
        for fragment in filament.fragments.values():
            is_homologous = False
            for donor in self.donors:
                if donor.is_matched(fragment):
                    is_homologous = True
                    break

            occupancy_key: tuple[bool, bool] = (is_homologous, False)
            filament.timeseries.occupancy_states[t, fragment.positions] = occupancy_mapping[occupancy_key]
            fragment_bin_idx: int = bins_to_idx[f"{fragment.donor_chr}:{fragment.donor_bin}"]
            filament.timeseries.bins_contacts_all[t][fragment_bin_idx] += fragment.size

        #   For each dloop (zipped fragment)
        for dloop in filament.dloops.values():
            is_homologous = False
            for donor in self.donors:
                if donor.is_matched(dloop):
                    is_homologous = True
                    prob_detect[donor.name] += dloop.size / cross_linking
                    break

            occupancy_key: tuple[bool, bool] = (is_homologous, True)
            filament.timeseries.occupancy_states[t, dloop.positions] = occupancy_mapping[occupancy_key]
            dloop_bin_idx = bins_to_idx[f"{dloop.donor_chr}:{dloop.donor_bin}"]
            filament.timeseries.bins_contacts_dloops[t][dloop_bin_idx] += dloop.size
            filament.timeseries.bins_contacts_all[t][dloop_bin_idx] += dloop.size

        for ii_d, (donor, prob) in enumerate(prob_detect.items()):
            prob = 1 if prob > 1 else prob
            filament.timeseries.population_timeseries[ii_d][t] += prob

        # Update the binding timeseries
        n_heterologies = np.sum(np.logical_or(
            filament.timeseries.occupancy_states[t] == 1, filament.timeseries.occupancy_states[t] == 3))
        n_homologies = np.sum(np.logical_or(
            filament.timeseries.occupancy_states[t] == 2, filament.timeseries.occupancy_states[t] == 4))
        n_associations = n_heterologies + n_homologies

        filament.timeseries.heterologies_matrix[c][t] = n_heterologies
        filament.timeseries.homologies_matrix[c][t] = n_homologies
        filament.timeseries.associations_matrix[c][t] = n_associations

        self.homology_percentage(filament, n_homologies, t, c)

    def kmer_sampling(self, filament: fl.Filament, t: int) -> fg.Fragment | None:
        """

        """
        """
        ##################################################
        #######   GENOME WIDE SEARCH KMER SEEDING  #######
        ##################################################
        """

        if random.random() >= self.protocol.kon:
            return

        open_sites: np.array = filament.get_open_sites()
        if open_sites.size == 0:
            return

        index: int = int(random.random() * open_sites.size)
        match: int = open_sites[index]

        if random.random() >= filament.kmers_proba[match]:
            return

        kmer: str = filament.kmers_list[match]
        bins_names: list[str] = self.genome.bins_names
        bins_cum_weights = filament.kmers_mat

        x = random.random() * bins_cum_weights[match, :][-1]
        bin_: str = bins_names[bisect.bisect(bins_cum_weights[match, :], x)]
        donor_chr = int(bin_.split(":")[0])
        donor_bin = int(bin_.split(":")[1])
        donor_strand, donor_start = filament.get_kmer_locus(kmer, chr_id=donor_chr, bin_id=donor_bin)

        fragment = fg.Fragment(uid=match, sequence=kmer)
        fragment.creation_time = t
        fragment.start = match
        fragment.end = match + filament.ksize - 1
        fragment.size = filament.ksize
        fragment.positions = [m for m in range(match, match + filament.ksize)]
        fragment.donor_chr = donor_chr
        fragment.donor_strand = donor_strand
        fragment.donor_bin = donor_bin
        fragment.donor_start = donor_start
        fragment.donor_end = donor_start + filament.ksize - 1
        fragment.donor_positions = [donor_start + i for i in range(filament.ksize)]

        return fragment

    def extension(self, filament: fl.Filament, fragment: fg.Fragment, ii_c: int) -> None:
        """

        """
        """
        ##################################################
        ###########     KMER ELONGATION       ############
        ##################################################
        """
        invaded_positions: np.array = filament.get_zipped_nts()
        rad54_array: np.array = filament.rad54_array
        rdh54_array: np.array = filament.rdh54_array
        prot54_array: np.array = filament.prot54_array

        closest_stop_idx: dict[str, int] = {}
        if len(prot54_array):
            closest_stop_idx['5'] = ut.find_closest_lower(array=prot54_array, value=fragment.uid)
            closest_stop_idx['3'] = ut.find_closest_upper(array=prot54_array, value=fragment.uid)
        else:
            closest_stop_idx['5'] = 0
            closest_stop_idx['3'] = filament.size - 1

        if closest_stop_idx['5'] == 0 and closest_stop_idx['5'] not in rad54_array:
            closest_stop_idx['5'] = -1

        closest_stop_type: dict[str, str] = {}
        if closest_stop_idx['5'] in rad54_array:
            closest_stop_type['5'] = 'rad54'
        elif closest_stop_idx['5'] in rdh54_array:
            closest_stop_type['5'] = 'rdh54'
        else:
            closest_stop_type['5'] = '0'

        if closest_stop_idx['3'] in rad54_array:
            closest_stop_type['3'] = 'rad54'
        elif closest_stop_idx['3'] in rdh54_array:
            closest_stop_type['3'] = 'rdh54'
        else:
            closest_stop_type['3'] = 'filament_end'

        donor_chr: int = fragment.donor_chr
        donor_strand: int = fragment.donor_strand
        donor_start: int = fragment.donor_start
        donor_chr_seq: str = self.genome.chr_sequences[donor_chr][donor_strand]

        """
        ####################################
        ####  RIGHT SIDE EXTENSION  (3') ###
        ####################################
        """

        mm_triplet: int = 0
        fragment_pos_right: int = fragment.end
        current_donor_pos_right: int = donor_start + fragment.size - 1

        triplet_counter: int = 0
        first_right: bool = True
        while True:
            fragment_pos_right += 1
            current_donor_pos_right += 1
            triplet_counter += 1

            if fragment_pos_right > closest_stop_idx['3']:
                stop_right = closest_stop_type['3']
                break
            if fragment_pos_right in invaded_positions:
                stop_right = 'zip'
                break
            if current_donor_pos_right >= len(donor_chr_seq):
                stop_right = 'donor_end'
                break

            if triplet_counter % 3 == 0:
                mm_triplet = 0

            f = filament.sequence[fragment_pos_right]
            d = donor_chr_seq[current_donor_pos_right]
            if f != d:
                if first_right:
                    stop_right = 'mismatch'
                    break

                mm_triplet += 1
                if mm_triplet > self.protocol.n_triplet:
                    stop_right = 'mismatch'
                    break

                if all(fragment_pos_right - i in fragment.mismatches for i in range(1, self.protocol.n_contiguous + 2)):
                    stop_right = 'mismatch'
                    break

                fragment.mismatches.add(fragment_pos_right)

            first_right = False
            fragment.sequence += f
            fragment.size += 1
            fragment.end = fragment_pos_right
            fragment.positions.append(fragment_pos_right)
            fragment.donor_positions.append(current_donor_pos_right)

        """
        ####################################
        #####    LEFT SIDE EXTENSION   #####
        ####################################
        """

        mm_triplet = 0
        fragment_pos_left = fragment.start
        new_positions_left: list = []
        current_donor_pos_left = donor_start
        donor_positions_left: list = []

        triplet_counter = 0
        first_left = True
        while True:
            fragment_pos_left -= 1
            current_donor_pos_left -= 1
            triplet_counter += 1

            if fragment_pos_left <= closest_stop_idx['5']:
                stop_left = closest_stop_type['5']
                break
            if current_donor_pos_left <= -1:
                stop_left = 'donor_0'
                break

            if triplet_counter % 3 == 0:
                mm_triplet = 0

            f = filament.sequence[fragment_pos_left]
            d = donor_chr_seq[current_donor_pos_left]
            if f != d:
                if first_left:
                    stop_left = 'mismatch'
                    break

                mm_triplet += 1
                if mm_triplet > self.protocol.n_triplet:
                    stop_left = 'mismatch'
                    break

                if all(fragment_pos_left + i in fragment.mismatches for i in range(1, self.protocol.n_contiguous + 2)):
                    stop_left = 'mismatch'
                    break

                fragment.mismatches.add(fragment_pos_left)

            first_left = False
            fragment.sequence = f + fragment.sequence
            fragment.size += 1
            fragment.start = fragment_pos_left
            new_positions_left.append(fragment_pos_left)
            donor_positions_left.append(current_donor_pos_left)

        fragment.positions = new_positions_left[::-1] + fragment.positions
        fragment.donor_positions = donor_positions_left[::-1] + fragment.donor_positions

        Simu.check_for_overlaps(filament=filament, fragment=fragment)

        ii_f = self._filament_to_idx[filament.name]
        for donor in self.donors:
            if donor.is_matched(fragment):
                self.stats.data["associations_homologous_count"][ii_c, ii_f] += 1
                break

        fragment.edge3prime = stop_right
        fragment.edge5prime = stop_left
        self.stats.data["associations_count"][ii_c, ii_f] += 1

        filament.fragments[fragment.uid] = fragment

    """
    ####################################
    #####     D-LOOP FORMATION     #####
    ####################################
    """
    def dloop_formation(self, filament: fl.Filament, fragment: fg.Fragment, t: int, c: int) -> None:

        #  We create a new dloop from the fragment
        #  Actually, we just copy the fragment attributes to the new_dloop object
        #  Note that we can also create a new_dloop from two dloops,
        #  to give a "merged" dloop or "mega_dloop"

        new_dloop = dl.Dloop.from_fragment(fragment, t)

        """
        recording dloop information
        """
        f = self._filament_to_idx[filament.name]
        for donor in self.donors:
            if donor.is_matched(new_dloop):
                self.stats.data["dloops_homologous_count"][c, f] += 1
                self.stats.data["dloops_homologous_average_size"][c, f] += new_dloop.size

            if np.isnan(self.stats.data["1st_dloop_homologous_timepoint"][c, f]):
                self.stats.data["1st_dloop_homologous_timepoint"][c, f] = t
            break

        # Here, the else after the for loop is executed only if the for loop ended normally
        else:
            self.stats.data["dloops_heterologous_average_size"][c, f] += new_dloop.size

        #   and record the first time a dloop is made
        if np.isnan(self.stats.data["1st_dloop_timepoint"][c, f]):
            self.stats.data["1st_dloop_timepoint"][c, f] = t

        self.stats.data["dloops_count"][c, f] += 1

        #  update the dloops size counter per bin
        dloop_bin = f"{new_dloop.donor_chr}:{new_dloop.donor_bin}"
        filament.timeseries.dloops_sizes[dloop_bin].append(new_dloop.size)

        #  update filament occupancy
        filament.fragments.pop(fragment.uid)
        filament.dloops[new_dloop.uid] = new_dloop

    def invasion(self, filament: fl.Filament, time: int, cell) -> None:

        """
        Parameters
        Returns
        -------
        """

        fragment = self.kmer_sampling(filament=filament, t=time)
        if not fragment:
            return

        self.extension(filament=filament, fragment=fragment, ii_c=cell)

        go_dloop = False
        if fragment.edge3prime == "rad54":
            rad54_mask = fragment.positions[-filament.rad54_footprint:]
            rad54_inner_mismatches = [m for m in fragment.mismatches if m in rad54_mask]
            if np.any(np.diff(rad54_inner_mismatches) <= filament.rad54_alpha):
                return
            go_dloop = True

        if not go_dloop:
            return
        else:
            self.dloop_formation(filament=filament, fragment=fragment, t=time, c=cell)

    """"
    ###########################################################
    #######      PROBABILITY OF STARTING EXTENSION      #######
    ###########################################################
    """

    def trigger_extension(self, filament: fl.Filament, t: int, c: int) -> bool:

        """
        Determine the probability of starting an extension based on the given
        probabilities (ke1, ke2) and the properties of fl.Filament object.

        Parameters
        ----------
        t : int
            Current timepoint of the simulation.
        c : int
            Current cell of the simulation.
        filament : fl.Filament Object
            A filament object containing current filament identity, length,
            sequence, and kmer.
        Returns
        -------
        bool:
            True / False according to the simulation is triggered or not
            and the recombination process has been engaged
        """

        ke1 = self.protocol.ke1
        ke2 = self.protocol.ke2
        f = self._filament_to_idx[filament.name]

        if not filament.dloops or (ke1 == ke2 == 0.):
            return False

        key = random.choice(list(filament.dloops.keys()))
        dloop = filament.dloops[key]

        recombination_type = "terminal" if dloop.end == filament.size - 1 else "internal"
        ke = ke1 if recombination_type == "terminal" else ke2

        if random.random() < ke:
            for donor in self.donors:
                if donor.is_matched(dloop):
                    self.stats.data["recombination_donor"][c, f] += donor.name
                    break
            else:
                self.stats.data["recombination_donor"][c, f] += "heterologous"

            self.stats.data["recombination_trigger_timepoint"][c, f] = t
            self.stats.data["recombination_location"][c, f] = recombination_type
            return True
        return False

    def fragment_disruption(self, filament: fl.Filament, c: int) -> None:
        koff1: float = self.protocol.koff1
        f: int = self._filament_to_idx[filament.name]
        if not filament.fragments:
            return

        index: int = int(random.random() * len(filament.fragments))
        fragment = list(filament.fragments.values())[index]
        size: int = fragment.size
        adjusted_koff1: dict[int, float] = {
            8: 1,
            9: 1 / 2,
            10: 1 / 2,
            11: 1 / 2,
            12: 1 / 4,
            13: 1 / 4,
            14: 1 / 4,
            15: 1 / 8,
            16: 1 / 8,
            17: 1 / 8
        }
        koff1: float = koff1 * adjusted_koff1.get(size, koff1) if koff1 < 18 else koff1 / 16
        if random.random() < koff1:
            filament.fragments.pop(fragment.uid)
            self.stats.data["koff1_disruptions_count"][c, f] += 1

    def dloop_disruption(self, filament: fl.Filament, c: int) -> None:
        f: int = self._filament_to_idx[filament.name]
        if not filament.dloops:
            return

        index: int = int(random.random() * len(filament.dloops))
        dloop: dl.Dloop = list(filament.dloops.values())[index]

        if random.random() < self.protocol.koff2:
            filament.dloops.pop(dloop.uid)
            self.stats.data["koff2_disruptions_count"][c, f] += 1

    """
    #################################################################################################
    ####### #######                                                                   ####### #######
    #######                                   SIMULATION RUN                                  #######
    ####### #######                                                                   ####### #######
    #################################################################################################
    """

    def one_filament(self, filament: fl.Filament):
        # ALIAS
        f = self._filament_to_idx[filament.name]

        n_cells = self.protocol.n_cells
        # TODO : REIMPLEMENT TIMESERIES
        filament.init_timeseries(
            n_tp=self.protocol.n_timepoints,
            timestep_capture=self.protocol.timestep_capture,
            n_cells=self.protocol.n_cells,
            donors_names=self._donors_names,
            bins_names=self._bins_names
        )

        for cell in range(n_cells):
            self.one_cell(filament, cell)

        self.stats.save_one_filament(self.dirs["records"], filament.name)

    def one_cell(self, filament_read_only: fl.Filament, cell: int):
        # ALIAS
        filament = copy.deepcopy(filament_read_only)

        # TODO : REIMPLEMENT TIMESERIES
        filament.timeseries.reset_occupancy()

        n_timepoints: int = self.protocol.n_timepoints
        timestep_capture: int = self.protocol.timestep_capture
        f_idx = self._filament_to_idx[filament.name]

        filament.set_proteins(
            self.protocol.prop_rad54,
            self.protocol.prop_rdh54,
            self.protocol.rad54_footprint,
            self.protocol.rad54_alpha
        )

        recombination = False
        h_trials, h_free, h_bound, h_dloop = filament.get_total_trials(1, 1, 2)
        for t in range(n_timepoints):
            for h in range(h_trials):
                rr = random.random()
                if rr < h_free / h_trials:
                    self.invasion(filament=filament, time=t, cell=cell)
                elif rr < (h_free + h_bound) / h_trials:
                    self.fragment_disruption(filament=filament, c=cell)
                elif rr < (h_free + h_bound + h_dloop) / h_trials:
                    self.dloop_disruption(filament=filament, c=cell)
                else:
                    recombination = self.trigger_extension(filament=filament, t=t, c=cell)
                    if recombination:
                        break

            if t % timestep_capture == 0:
                time_record = t // timestep_capture
                self.update_records(t=time_record, c=cell, filament=filament)

            if recombination:
                break

            h_trials, h_free, h_bound, h_dloop = filament.get_total_trials(1, 1, 2)

        self.stats.avg_dloops_sizes(f_idx, cell)

    def run(self):
        """
        Run a simulation
        """

        logger.info(f"Running simulation {self.uid}\n")
        now = datetime.now()
        dt_string = now.strftime("%Y-%m-%d--%H:%M:%S")
        logger.info(f"{dt_string}")

        profiler = None
        if self.protocol.profiler:
            profiler = cProfile.Profile()
            profiler.enable()

        self.stats = st.Stats(self._filaments_names, n_cells=self.protocol.n_cells)

        for filament in self.filaments:
            self.one_filament(filament)

        self.stats.summarize_homology_search(self.dirs["records"], aggrtype="mean")
        self.stats.summarize_homology_search(self.dirs["records"], aggrtype="std")
        self.stats.summarize_homology_search(self.dirs["records"], aggrtype="median")
        self.stats.summarize_recombination(self.dirs["records"], self._donors_names)

        if self.protocol.profiler:
            profiler.disable()
            profiler.dump_stats(join(self.dirs['simu'], self.uid+'.prof'))


    #     --- FOR EACH FILAMENT ---
    #     """
    #     for filament in self.filaments:
    #         if filament.sequence == "CHANGE-ME-NOW!":
    #             raise ValueError("Please change the sequence of the filament before running the simulation")
    #
    #
    #         # filament.init_timeseries(n_timepoints, timestep_capture, n_cells, donors_names, bins_names)
    #
    #         """
    #         --- FOR EACH CELL ---
    #         """
    #         for cell in range(n_cells):
    #             # filament.reset_cell()
    #             # filament.set_proteins(
    #             #     self.protocol.prop_rad54,
    #             #     self.protocol.prop_rdh54,
    #             #     self.protocol.rad54_footprint,
    #             #     self.protocol.rad54_alpha
    #             # )
    #
    #             """
    #             --- FOR EACH TIMEPOINT ---
    #             """
    #
    #             recombination = False
    #             h_trials, h_free, h_bound, h_dloop = filament.get_total_trials(1, 1, 2)
    #
    #             for t in range(n_timepoints):
    #                 for h in range(h_trials):
    #                     rr = random.random()
    #                     if rr < h_free / h_trials:
    #                         invasion(
    #                             genome=self.genome,
    #                             filament=filament,
    #                             donors=self.donors,
    #                             kon=self.protocol.kon,
    #                             time=t,
    #                             n_triplet=self.protocol.n_triplet,
    #                             n_contiguous=self.protocol.n_contiguous
    #                         )
    #                     elif rr < (h_free + h_bound) / h_trials:
    #                         fragment_disruption(filament=filament, koff1=self.protocol.koff1)
    #                     elif rr < (h_free + h_bound + h_dloop) / h_trials:
    #                         core.dloop_disruption(filament=filament, koff2=self.protocol.koff2)
    #                     else:
    #                         recombination = core.trigger_extension(
    #                             filament=filament,
    #                             ke1=self.protocol.ke1,
    #                             ke2=self.protocol.ke2,
    #                             time=t,
    #                             donors=self.donors
    #                         )
    #                         if recombination:
    #                             break
    #
    #                 if t % timestep_capture == 0:
    #                     time_record = t // timestep_capture
    #                     filament.update_capture(
    #                         t=time_record,
    #                         c=cell,
    #                         donors=self.donors,
    #                         genome=self.genome,
    #                         cross_linking=self.protocol.crosslink_density
    #                     )
    #
    #                 if recombination:
    #                     break
    #
    #
    #
    #                 h_trials, h_free, h_bound, h_dloop = filament.get_total_trials(1, 1, 2)
    #                 #   go next time step
    #
    #             filament.save("occupancy_states", join(self.dirs["kymographes"]))
    #             simu_records.update(filament=filament.name, cell=cell, data=filament.records_data)
    #             if cell < self.protocol.n_plots and self.protocol.plot:
    #                 filament.plot("occupancy_states", join(self.dirs["plots"]), cell=cell)
    #
    #
    #         filament.save("timeseries", self.dirs["timeseries"], donors=donors_names)
    #         filament.save("bins", self.dirs["bins"])
    #
    #
    #     simu_records.save(self.dirs['records'])
    #     self.plot()
    #     self.compress()
    #
    #     if self.protocol.profiler:
    #         profiler.disable()
    #         profiler.dump_stats(join(self.dirs['simu'], self.uid+'.prof'))
    #
    #     print(f"Simulation {self.uid} Done ")
    #     now = datetime.now()
    #     dt_string = now.strftime("%Y-%m-%d--%H:%M:%S")
    #     print(f"{dt_string}")
