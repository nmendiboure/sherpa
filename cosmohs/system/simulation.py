import os
import shutil
import numpy as np
import cProfile

import pandas as pd
from tqdm.auto import tqdm
from time import sleep
from typing import List, Dict

import utils.tools as tools

from core.invasion import genome_wide_sei, dloop_formation, trigger_extension
from core.extension import pre_extension, zippering
from core.disruption import fragment_disruption, dloop_disruption

from classes.genome import Genome
from classes.donor import Donor
from classes.filament import Filament
from system.global_vars import GlobalVars
from system.protocol import SimuProtocol
from system.experiment import PopTimeSeries, BindingTimeSeries, \
    FilamentContactBins, DloopContactBins


class Simu(object):
    """
    Initialize a new `Simu` object.

    Attributes:
    -----------
    uid : str
        Unique identifier for the simulation.
    protocol : SimuProtocol
        Simulation protocol object.
    filaments : list of Filament objects
        List of nucleo-protein filaments (NPF).
    genome : Genome object
        Reference genome object.
    donors : List
        A list of donor object(s) containing positions, name, bin information.
    dirs : dict
        Dictionary of directories to store data and results.
    records: dict[filament_name : pd.Dataframe]
        for each filament, save all kind of capture records
        like number of association/dissociation, number of dloops etc ...
    """

    #   Every time an object simulation is created, the next_id take one incrementation
    #   It will determine the uid of the simulation
    next_id = 0

    def __init__(self):
        self.uid = "simu_" + str(Simu.next_id)
        self.protocol: SimuProtocol = SimuProtocol()
        self.filaments: List[Filament] = []
        self.genome: Genome = Genome()
        self.donors: List[Donor] = []
        self.dirs: Dict[str, str] = {}
        self.records: Dict[str, pd.DataFrame] = {}
        Simu.next_id += 1

    def make_logfile(self):
        """
        Create a logfile of the simulation parameters inside the simulation directory
        """
        log_path = os.path.join(self.dirs['simu'], "log.txt")
        log = open(log_path, "w")
        log.write('############################# \n')
        log.write('SIMULATION PARAMETERS LOGFILE \n')
        log.write('############################# \n\n')

        log.write('kon : ' + str(self.protocol.kon) + '\n')
        log.write('koff1 : ' + str(self.protocol.koff1) + '\n')
        log.write('koff2 : ' + str(self.protocol.koff2) + '\n')
        log.write('ke1 : ' + str(self.protocol.ke1) + '\n')
        log.write('ke2 : ' + str(self.protocol.ke2) + '\n')
        log.write('RAD54 proportion : ' + str(self.protocol.prop_rad54) + '\n')
        log.write('RDH54 proportion : ' + str(self.protocol.prop_rdh54) + '\n')
        log.write('RAD54 footprint : ' + str(self.protocol.rad54_footprint) + '\n')
        log.write('RAD54 tolerance : ' + str(self.protocol.rad54_tolerance) + '\n')
        log.write('allowed max mismatches : ' + str(self.protocol.threshold_mismatches) + '\n')
        log.write('allowed consecutive mismatches : ' + str(self.protocol.consecutive_mismatches) + '\n\n')

        #   Filaments information :
        log.write('########################## \n')
        log.write('NUCLEO PROTEIN FILAMENT(S) \n')
        log.write('########################## \n\n')

        for filament in self.filaments:
            log.write(f"Filament {filament.name} of length {filament.length} bp \n")
        log.write("\n")

        log.write('########################## \n')
        log.write('EXPECTED DONOR(S) \n')
        log.write('########################## \n\n')
        for don in self.donors:
            log.write(f"Donor {don.name}  located on chr {don.chr} on {don.strand} "
                      f"from {don.positions[0]} to {don.positions[-1]} \n")
        log.close()

    def build_dirs(self):
        """
        Construct all the needed directories to stored data and results
        By default the name / id of the simulation is the concatenation
        of its main parameters values
        """

        self.dirs['simu'] = os.path.join(self.dirs['batch'], self.uid)
        self.dirs['timeseries'] = os.path.join(self.dirs['simu'], 'timeseries')
        self.dirs['footprints'] = os.path.join(self.dirs['simu'], 'footprints')
        self.dirs['captures'] = os.path.join(self.dirs['simu'], 'captures')
        self.dirs['bins'] = os.path.join(self.dirs['simu'], 'bins')
        self.dirs['plots'] = os.path.join(self.dirs['simu'], 'plots')

        if not os.path.exists(self.dirs['simu']):
            os.makedirs(self.dirs['simu'])
        else:
            shutil.rmtree(self.dirs['simu'])
            os.makedirs(self.dirs['simu'])
        #   making tables and text results directories
        os.makedirs(self.dirs['timeseries'])
        os.makedirs(self.dirs['footprints'])
        os.makedirs(self.dirs['captures'])
        os.makedirs(self.dirs['bins'])

        #   making plots directories and subdirectories
        os.makedirs(self.dirs['plots'])
        os.makedirs(os.path.join(self.dirs['plots'], "trajectories"))
        os.makedirs(os.path.join(self.dirs['plots'], "heatmaps"))
        os.makedirs(os.path.join(self.dirs['plots'], "footprints"))
        os.makedirs(os.path.join(self.dirs['plots'], "barplots"))

        self.make_logfile()

    def run(self):
        """
        Run the simulation
        """
        print(f"\nRunning simulation {self.uid}\n")
        cells = self.protocol.nb_cells
        timepoints = self.protocol.timepoints
        profiler = None
        progressbar = self.protocol.progressbar
        microhomology_size = self.protocol.microhomology_size
        filaments_names = [flt.name for flt in self.filaments]
        bins = tools.split_chr_in_bins(self.protocol.bins_size)

        #   Start profiler if the user set it as True
        if self.protocol.profiler:
            profiler = cProfile.Profile()
            profiler.enable()

        """
        #####################################################################
        #######                 CREATE RECORDING OBJECTS              #######
        #####################################################################
        """
        #   Initialize PopTimeSeries object for aggregated individual trajectories
        #   Initialize FilamentContactBins object to stored contact between filament and bins over time
        pop_time_series = PopTimeSeries(timepoints=timepoints, filaments=filaments_names,)
        filament_contacts = FilamentContactBins(timepoints=timepoints, bins=bins, filaments=filaments_names)
        dloop_contacts = DloopContactBins(timepoints=timepoints, bins=bins, nb_cells=cells, filaments=filaments_names)

        #   initiate the attribute "records" that will contain dataframe for each filament.
        #   each dataframe will have as many row as there are cell in the simulations

        self.records = {flt: pd.DataFrame() for flt in filaments_names}

        """
        #####################################################################
        #######                 PROGRESS BARS TQDM                    #######
        #####################################################################
        """
        #   Initialize the progressbars
        c_pbar, f_pbar, t_pbar, n_pbar, p_pbar = (None for _ in range(5))
        if progressbar:
            #  Whole simulation Progressbar
            n_pbar = tqdm(
                total=cells * len(self.filaments) * timepoints,
                position=0,
                desc='Simulation',
                leave=True,
                colour='yellow',
                bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

            #  Cell Progressbar
            c_pbar = tqdm(
                total=cells,
                position=1,
                desc='Cell',
                leave=True,
                colour='green',
                bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

            #  Filament Progressbar
            f_pbar = tqdm(
                total=len(self.filaments),
                position=2,
                desc='Filament',
                leave=True,
                colour='blue',
                bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

            #  Time step Progressbar
            t_pbar = tqdm(
                total=timepoints,
                position=3,
                desc='Time point',
                leave=True,
                colour='red',
                bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

        """
        #################################################################################################
        ####### #######                                                                   ####### ####### 
        #######                                  START SIMULATION                                 #######
        ####### #######                                                                   ####### ####### 
        #################################################################################################
        """

        """ --- FOR EACH CELL --- """
        for cell in range(cells):
            #   Initialize a BindingTimeSeries to record for a certain number of cell,
            #   their individual trajectories, such as number of homologies/hetetologies
            #   or average length of dloop size etc ...
            sc_binding_ts = BindingTimeSeries(timepoints=timepoints, filaments=filaments_names)

            """ --- FOR EACH FRAGMENT --- """
            if progressbar:
                f_pbar.reset()
            for filament in self.filaments:

                """
                #####################################################################
                #######           INITIALIZE NUCLEO FILAMENT PROTEINS         #######
                #####################################################################
                """

                #   sei = single end invasion
                #   sei_binding_tries: number of possible microhomologies ( of 8 nts)
                #   we can plit our filament of size N
                sei_bindings_tries = np.int64(np.floor((filament.length - 7) / microhomology_size))

                #   clear the filament occupancies attributes from previous run (dloops, fragments, RAD54 pos etc ...)
                #   set new number of rad54 and rdh54 proportionally to the length of the nucleo filament
                #   place them randomly
                #   check if there is no confusion such as null footprint and footprint lower than tolerance
                filament.clear_occupancies()
                filament.nb_rad54 = int(self.protocol.prop_rad54 * filament.length)
                filament.nb_rdh54 = int(self.protocol.prop_rdh54 * filament.length)
                filament.rad54_footprint = self.protocol.rad54_footprint
                filament.rad54_tolerance = self.protocol.rad54_tolerance
                filament.check_rad54_footprint()
                filament.place_rad54_rdh54()

                filament_footprint: np.ndarray = np.zeros((timepoints, filament.length), dtype=np.int8)

                global_vars = GlobalVars()

                """ --- FOR EACH TIME STEP --- """
                if progressbar:
                    t_pbar.reset()
                for t in range(timepoints):
                    global_vars.timepoint = t
                    if len(filament.fragments) > 0:
                        """
                        #####################################################################
                        #######           EXTEND FRAGMENTS THAT ARE EXTENDABLE        #######
                        #####################################################################
                        """
                        #   If the filament shares homology somewhere in the genome,
                        #   it will try to extend the fragment that is already bound
                        #   to form bigger and stronger fragment
                        #   This will only work if the fragment has been previously classified as
                        #       extendable by the 'pre_extension' function
                        zippering(
                            filament=filament,
                            genome=self.genome,
                            cutoff_mm=self.protocol.threshold_mismatches,
                            consec_mm=self.protocol.consecutive_mismatches,
                            pattern_size=8
                        )

                    """
                    #####################################################################
                    #######           GENOME WIDE SEARCH OF HOMOLOGIES            #######
                    #####################################################################
                    """

                    #   Search for every free site on the filament if we can bind another microhomology
                    genome_wide_sei(
                        initial_binding_tries=sei_bindings_tries,
                        filament=filament,
                        donors=self.donors,
                        kon=self.protocol.kon,
                        bins_matrix=filament.contacts_bins['matrix'],
                    )

                    #   For each new bound microhomologies, we look if they are extendable, at least for pattern of
                    #       x (parameters 'extendable_size') nts at both right
                    #       and left of the newly bound microhomologies
                    pre_extension(
                        filament=filament,
                        genome=self.genome,
                        mismatches_threshold=1,
                        extendable_size=3)

                    """
                    #####################################################################
                    #######           MICROHOMOLOGY DISRUPTIONS - KOFF1           #######
                    #####################################################################
                    """

                    #   As there is a probability of association called Kon into the function genome_wide_sei,
                    #   there is also a probability of dissociation called Koff  (1)
                    #   This probability changes according the size of the bound fragment and the number
                    #   of homologies that it contains.
                    fragment_disruption(filament=filament, koff1=self.protocol.koff1)
                    """
                    #####################################################################
                    #######      GENOME INVASION / DLOOP FORMATION  /  KOFF2      #######
                    #####################################################################
                    """
                    #   When we get a longer enough fragment bound to the filament and that this one is
                    #   'touching' a rad54, motor protein, it will trigger the formation of a dloop.
                    #   For the moment there is few rules:
                    #       - Only rad54 can move
                    #       - rad54 only move from 3' to 5'
                    #       - rad54 movement are stopped if it encounters another rad54,
                    #           or a too high number of mismatches
                    dloop_formation(filament=filament, donors=self.donors)

                    #   In the same way we have koff (1) to disrupt and regulates microhomologies binding
                    #   and fragment extensions, we now have koff (2) which acts similar but only over the dloop,
                    #   also called zipped fragment, because there are stronger, and thus it's harder to disrupt
                    #   than no zipped fragment.
                    #   Generally, koff2 << koff1

                    dloop_disruption(filament=filament, koff2=self.protocol.koff2)

                    """    
                    #####################################################################
                    #######              PROBABILITY OF DETECTION                 #######
                    #####################################################################
                    """
                    #   probability of detection, as attribute of the PopTimeSeries object,
                    #   makes the links with the experimental results of DLC and maybe DLE
                    #   We arbitrary choose a crosslink density of 500 nts
                    occupancies, heterologies, homologies, current_filament_contacts = \
                        filament.get_binding_states(donors=self.donors)

                    filament_footprint[t] = filament.occupancy_state
                    prob_detection = homologies / self.protocol.crosslink_density
                    if prob_detection > 1:
                        prob_detection = 1
                    pop_time_series.prob_detect[filament.name][t] += prob_detection

                    sc_binding_ts.bound[filament.name][t] = occupancies
                    sc_binding_ts.heterologies[filament.name][t] = heterologies
                    sc_binding_ts.homologies[filament.name][t] = homologies

                    """"
                    #####################################################################
                    #######           CHROMOSOME CONTACT BINS DATAFRAME           #######
                    #####################################################################
                    """
                    if len(current_filament_contacts) > 0:
                        for ctc in list(current_filament_contacts.keys()):
                            if ctc != 'null':
                                ctc_idx = filament.contacts_bins['bins_to_idx'][ctc]
                                filament_contacts.contacts[filament.name][t][ctc_idx] += current_filament_contacts[ctc]

                        if len(filament.dloops) > 0:
                            for dlp in list(filament.dloops.values()):
                                ctc_idx = filament.contacts_bins['bins_to_idx'][dlp.donor_bin]
                                if dlp.creation_time == t:
                                    dloop_contacts.dloop_counter[filament.name][cell, ctc_idx] += 1
                                    dloop_contacts.dloop_size[filament.name][dlp.donor_bin].append(dlp.size)
                                dloop_contacts.contacts[filament.name][t][ctc_idx] += dlp.size
                    """
                    #####################################################################
                    #######       PROBABILITY OF STARTING EXTENSION    / KE1-2    #######
                    #####################################################################
                    """

                    #   If there is a dloop at the very end of the filament, i.e, a terminal dloop,
                    #   There is a probability KE1 to interrupt the homology search process and start
                    #   to mend the filament at its end

                    #   If the end of the filament isn't zipped or doesn't belong t a dloop,
                    #   we still look if there are no other dloop formed in front of the end, i.e, internal dloop.
                    #   If it is the case, there is a probability KE2 to interrupt the homology search process
                    #   and start to mend the filament at this specific internal site
                    #   In that case, remaining parts of the filament beyond the selected dloop
                    #   are cut and the filament is elongated over its donor

                    if trigger_extension(filament=filament, ke1=self.protocol.ke1, ke2=self.protocol.ke2):
                        filament_footprint = filament_footprint[:t+1, :]
                        if progressbar:
                            n_pbar.update(timepoints - t)
                            t_pbar.update(timepoints - t)
                            sleep(1e-5)
                        break

                    """
                    #####################################################################
                    #######                      RECORDING DATA                   #######
                    #####################################################################
                    """

                    if progressbar:
                        if t % 10 == 0:
                            t_pbar.update(10)
                        n_pbar.update(1)
                    #   go next time step

                np.savez_compressed(os.path.join(self.dirs["footprints"], f"{filament.name}_footprint_cell_{cell}.npz"),
                                    matrix=filament_footprint,
                                    rad54=filament.rad54_positions,
                                    rdh54=filament.rdh54_positions)

                self.records[filament.name] = pd.concat((self.records[filament.name], filament.records.to_pandas()))

                if progressbar:
                    f_pbar.update(1)
                    sleep(1e-5)
                #   go next filament

            if progressbar:
                c_pbar.update(1)
                sleep(1e-5)

            """
            ################################################################################
            #######                             PLOTS                                #######
            ################################################################################
            """

            """
            #####################################################################
            #######             SIMULATION SINGLE PLOTS                   #######
            #####################################################################
            """
            df_sc_binding_ts = sc_binding_ts.to_pandas()
            df_sc_binding_ts.to_csv(os.path.join(self.dirs['timeseries'], f"timeseries_cell_{cell}.tsv"), sep='\t')
            #   go next cell

        #   End
        if progressbar:
            n_pbar.close()
            c_pbar.close()
            f_pbar.close()
            t_pbar.close()

        if self.protocol.profiler:
            profiler.disable()
            profiler.dump_stats(os.path.join(self.dirs['simu'], self.uid+'.prof'))

        """
        #####################################################################
        #######             SIMULATION  POST PROCESS                  #######
        #####################################################################
        """
        print('\n')
        print(' -- Simulation output processing -- ')
        print('\n')

        df_pop_time_series = pop_time_series.to_pandas()
        df_pop_time_series = df_pop_time_series.round({'prob_detect': 4})
        df_pop_time_series.to_csv(os.path.join(self.dirs["simu"], "population_timeseries.tsv"), sep='\t')

        for f_uid in filaments_names:
            self.records[f_uid].to_csv(
                os.path.join(self.dirs["captures"], f"{f_uid}_recorded_data.tsv"), sep='\t', index=False)

            filament_contacts.contacts[f_uid] = np.divide(filament_contacts.contacts[f_uid], cells)
            df_filament_contacts = filament_contacts.to_pandas(f_uid)
            df_filament_contacts.to_csv(
                os.path.join(self.dirs['bins'], f"{f_uid}_filament_bins_contacts_matrix.tsv"), sep='\t', index=False)

            dloop_contacts.contacts[f_uid] = np.divide(dloop_contacts.contacts[f_uid], cells)
            df_dloop_contacts = dloop_contacts.contacts_bins_to_pandas(f_uid)
            df_dloop_contacts.to_csv(
                os.path.join(self.dirs['bins'], f"{f_uid}_dloops_bins_contacts_matrix.tsv"), sep='\t', index=False)

            if np.max(dloop_contacts.dloop_counter[f_uid]) > 0:
                df_dloop_bins_sum = dloop_contacts.sum_bins_contacts(f_uid)
                df_dloop_bins_avg_size = dloop_contacts.get_average_dloop_size_per_bin(f_uid)
                df_dloop_bins_sum.to_csv(
                    os.path.join(self.dirs['bins'], f"{f_uid}_dloops_bins_count.tsv"), sep='\t', index=False)
                df_dloop_bins_avg_size.to_csv(
                    os.path.join(self.dirs['bins'], f"{f_uid}_dloops_bins_avg_size.tsv"), sep='\t', index=False)
