import os
from os.path import join
import shutil
import tarfile
import random
import numpy as np
import cProfile

import pandas as pd
from tqdm.auto import tqdm
from time import sleep
from datetime import datetime
from typing import List, Dict

import utils.tools as tools

from core.invasion import genome_wide_sei, dloop_formation, trigger_extension
from core.elongation import triplet_checking, zippering
from core.disruption import fragment_disruption, dloop_disruption

from core.core import invasion

from classes.genome import Genome
from classes.donor import Donor
from classes.filament import Filament
from system.global_vars import GlobalVars
from system.protocol import SimuProtocol
import system.experiment as exp

from postprocess.summary import make_summary

import postprocess.trajectories as traj
import postprocess.barplot as bar
import postprocess.heatmap as heat
import postprocess.trace as trace


class Simu(object):
    """
    Initialize a new `Simu` object.

    Attributes:
    -----------
    uid : str
        Unique identifier for the simulation.
    protocol : SimuProtocol
        Simulation protocol object.
    filaments: list of Filament objects
        List of nucleo-protein filaments (NPF).
    genome: Genome object
        Reference genome.
    donors : List
        A list of donor object(s) containing positions, name, bin information.
    dirs : dict
        Dictionary of directories to store data and results.
    records: dict[filament_name: pd.Dataframe]
        for each filament, save all kinds of capture records
        like number of association/dissociation, number of dloops etc ...
    """

    def __init__(self, params: Dict, uid: int | str):
        self.uid = "simu_" + str(uid)
        self.protocol: SimuProtocol = SimuProtocol()
        self.protocol.build(**params)
        self.filaments: List[Filament] = []
        self.genome: Genome = Genome()
        self.donors: List[Donor] = []
        self.dirs: Dict[str, str] = {}
        self.records: Dict[str, pd.DataFrame] = {}

    def _make_logfile(self):
        """
        Create a logfile of the simulation parameters inside the simulation directory
        """
        log_path = join(self.dirs['simu'], "log.txt")
        log = open(log_path, "w")
        log.write('SIMULATION PARAMETERS LOGFILE \n')

        log.write('kon : ' + str(self.protocol.kon) + '\n')
        log.write('koff1 : ' + str(self.protocol.koff1) + '\n')
        log.write('koff2 : ' + str(self.protocol.koff2) + '\n')
        log.write('ke1 : ' + str(self.protocol.ke1) + '\n')
        log.write('ke2 : ' + str(self.protocol.ke2) + '\n')
        log.write('RAD54 proportion : ' + str(self.protocol.prop_rad54) + '\n')
        log.write('RDH54 proportion : ' + str(self.protocol.prop_rdh54) + '\n')
        log.write('RAD54 footprint : ' + str(self.protocol.rad54_footprint) + '\n')
        log.write(f"RAD54 tolerance : 1 / {self.protocol.rad54_alpha} \n")
        log.write('allowed max mismatches per triplet of RAD51 : ' + str(self.protocol.n_triplet) + '\n')
        log.write('allowed contiguous: ' + str(self.protocol.n_contiguous) + '\n\n')

    def build_dirs(self):
        """
        Construct all the needed directories to store data and results
        By default the name / id of the simulation is the concatenation
        of its main parameters values
        """

        self.dirs['simu'] = join(self.dirs['batch'], self.uid)
        self.dirs['timeseries'] = join(self.dirs['simu'], 'timeseries')
        self.dirs['traces'] = join(self.dirs['simu'], 'traces')

        self.dirs['captures'] = join(self.dirs['simu'], 'captures')
        self.dirs['bins'] = join(self.dirs['simu'], 'bins')
        self.dirs['plots'] = join(self.dirs['simu'], 'plots')

        if not os.path.exists(self.dirs['simu']):
            os.makedirs(self.dirs['simu'])
        else:
            shutil.rmtree(self.dirs['simu'])
            os.makedirs(self.dirs['simu'])
        #   making tables and text results directories
        os.makedirs(self.dirs['timeseries'])
        os.makedirs(self.dirs['captures'])
        os.makedirs(self.dirs['bins'])

        #   making plots directories and subdirectories
        if len(self.protocol.plots) > 0:
            os.makedirs(self.dirs['plots'])
            for p in self.protocol.plots:
                os.makedirs(join(self.dirs['plots'], p))

        os.makedirs(self.dirs['traces'])
        self._make_logfile()

    def _compress(self):
        with tarfile.open(join(self.dirs['simu'], 'timeseries.tar.gz'), 'w:gz') as ts_tar:
            ts_tar.add(self.dirs['timeseries'], arcname='')
        shutil.rmtree(self.dirs['timeseries'])

        with tarfile.open(join(self.dirs['simu'], 'bins.tar.gz'), 'w:gz') as bins_tar:
            bins_tar.add(self.dirs['bins'], arcname='')
        shutil.rmtree(self.dirs['bins'])

    def _plot(self):
        if len(self.protocol.plots) == 0:
            return

        ts_folder = self.dirs["timeseries"]
        ts_plots = join(self.dirs["plots"], "trajectories")
        bins_folder = self.dirs["bins"]
        hm_plots = join(self.dirs["plots"], "heatmaps")
        tr_folder = self.dirs["traces"]
        tr_plots = join(self.dirs["plots"], "traces")
        bar_plots = join(self.dirs["plots"], "barplots")
        print(f"Simulation {self.uid} plotting ")
        if "trajectories" in self.protocol.plots:
            traj.plot_timeseries(ts_folder, ts_plots, "trajectories", self.protocol.single_plots)
            traj.plot_timeseries(ts_folder, ts_plots, "population")
        if "heatmaps" in self.protocol.plots:
            heat.contacts_heatmap(bins_folder, hm_plots, "filament")
            heat.contacts_heatmap(bins_folder, hm_plots, "dloop")
        if "barplots" in self.protocol.plots:
            bar.dloop_bins_barplot(bins_folder, bar_plots, "count")
            bar.dloop_bins_barplot(bins_folder, bar_plots, "avg_size")
        if "traces" in self.protocol.plots:
            trace.filament_view(tr_folder, tr_plots, self.protocol.timestep_capture, self.protocol.single_plots)

    def run(self):
        """
        Run the simulation
        """
        global_vars = GlobalVars()

        print(f"Running simulation {self.uid}\n")
        now = datetime.now()
        dt_string = now.strftime("%Y-%m-%d--%H:%M:%S")
        print(f"{dt_string}")
        cells = self.protocol.cells
        timepoints = self.protocol.timepoints
        timestep = self.protocol.timestep_capture
        m_size = self.protocol.microsize
        profiler = None
        progressbar = self.protocol.progressbar
        filaments = [flt.name for flt in self.filaments]
        bins = tools.split_chr_in_bins(self.protocol.binsize)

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
        #   Initialize FilamentContacts object to stored contact between filament and bins over time
        pop_time_series = exp.PopTimeSeries(
            timepoints=timepoints, timestep=timestep, filaments=filaments, donors=self.donors)
        invasion_mat = exp.FilamentContacts(
            timepoints=timepoints, timestep=timestep, bins=bins, filaments=filaments)
        dloop_mat = exp.DloopContacts(
            timepoints=timepoints, timestep=timestep, bins=bins, filaments=filaments, nb_cells=cells)

        #   initiate the attribute "records" that will contain dataframe for each filament.
        #   each dataframe will have as many rows as there is cell in the simulations

        self.records = {flt: pd.DataFrame() for flt in filaments}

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
            #   Initialize a BindingTimeSeries to record for a certain number of cells,
            #   their individual trajectories, such as number of homologies/heterologies
            #   or average length of dloop size etc ...
            sc_binding_ts = exp.BindingTimeSeries(timepoints=timepoints, timestep=timestep, filaments=filaments)
            global_vars.cell = cell
            """ --- FOR EACH FRAGMENT --- """
            if progressbar:
                f_pbar.reset()
            for filament in self.filaments:

                """
                #####################################################################
                #######           INITIALIZE NUCLEO FILAMENT PROTEINS         #######
                #####################################################################
                """

                #   clear the filament occupancies attribute from previous run (dloops, fragments, RAD54 pos etc ...)
                #   set new number of rad54 and rdh54 proportionally to the length of the nucleo filament
                #   place them randomly
                #   check if there is no confusion such as null footprint and footprint lower than tolerance
                filament.clear_occupancies()
                filament.nb_rad54 = int(self.protocol.prop_rad54 * filament.length)
                filament.nb_rdh54 = int(self.protocol.prop_rdh54 * filament.length)
                filament.rad54_footprint = self.protocol.rad54_footprint
                filament.rad54_alpha = self.protocol.rad54_alpha
                filament.check_rad54_footprint()
                filament.place_rad54_rdh54()

                filament_trace: np.ndarray = np.zeros((timepoints // timestep, filament.length), dtype=np.int8)

                """ --- FOR EACH TIME STEP --- """
                if progressbar:
                    t_pbar.reset()

                global_vars.timepoint = 0
                
                h_trials, h_free, h_bound, h_dloop = filament.get_total_trials(m_size-1, 1, 1, 2)
                recomb = False
                for t in range(timepoints):
                    for h in range(h_trials):
                        rr = random.random()
                        if rr < h_free / h_trials:
                            invasion(
                                genome=self.genome,
                                filament=filament,
                                donors=self.donors,
                                dloop_mat=dloop_mat,
                                kon=self.protocol.kon,
                                n_triplet=self.protocol.n_triplet,
                                n_contiguous=self.protocol.n_contiguous
                            )
                        elif rr < (h_free + h_bound) / h_trials:
                            fragment_disruption(filament=filament, koff1=self.protocol.koff1)
                        elif rr < (h_free + h_bound + h_dloop) / h_trials:
                            dloop_formation(filament=filament, donors=self.donors, dloop_mat=dloop_mat)
                        else:
                            recomb = trigger_extension(
                                filament=filament,
                                ke1=self.protocol.ke1,
                                ke2=self.protocol.ke2,
                                donors=self.donors
                            )
                            if recomb:
                                break


                    if t % timestep == 0:
                        time_record = t // timestep
                        filament.get_binding_states(
                            t=time_record,
                            donors=self.donors,
                            pop_timeseries=pop_time_series,
                            binding_timeseries=sc_binding_ts,
                            invasion_mat=invasion_mat,
                            dloop_mat=dloop_mat,
                            cross_linking=self.protocol.crosslink_density
                        )

                        filament_trace[time_record] = filament.occupancy_state

                    if recomb:
                        time_record = t // timestep
                        filament_trace = filament_trace[:time_record + 1, :]
                        if progressbar:
                            n_pbar.update(timepoints - t)
                            t_pbar.update(timepoints - t)
                            sleep(1e-5)
                        break

                    if progressbar:
                        if t % 10 == 0:
                            t_pbar.update(10)
                        n_pbar.update(1)
                    #   go next time step

                    h_trials, h_free, h_bound, h_dloop = filament.get_total_trials(m_size - 1, 1, 1, 2)

                # for t in range(timepoints):
                #     global_vars.timepoint = t
                #
                #     if filament.fragments:
                #         """
                #         #####################################################################
                #         #######           EXTEND FRAGMENTS THAT ARE EXTENDABLE        #######
                #         #####################################################################
                #         """
                #         #   If the filament shares homology somewhere in the genome,
                #         #   it will try to extend the fragment already bound
                #         #   to form bigger and stronger fragment
                #         #   This will only work if the fragment has been previously classified as
                #         #   extendable by the 'pre_extension' function
                #         zippering(
                #             filament=filament,
                #             genome=self.genome,
                #             n_triplet=self.protocol.n_triplet,
                #             n_contiguous=self.protocol.n_contiguous,
                #         )
                #
                #     """
                #     #####################################################################
                #     #######           GENOME WIDE SEARCH OF HOMOLOGIES            #######
                #     #####################################################################
                #     """
                #
                #     #   Search for every free site on the filament if we can bind another micro-homology
                #     genome_wide_sei(
                #         genome=self.genome,
                #         filament=filament,
                #         donors=self.donors,
                #         kon=self.protocol.kon,
                #     )
                #
                #     #   For each new bound micro-homology, we look if they are extendable, at least for pattern of
                #     #       x (parameters 'extendable_size') nts at both right
                #     #       and left of the newly bound micro-homologies
                #     triplet_checking(
                #         filament=filament,
                #         genome=self.genome,
                #         n_triplet=self.protocol.n_triplet,
                #     )
                #
                #     """
                #     #####################################################################
                #     #######           MICROHOMOLOGY DISRUPTIONS - KOFF1           #######
                #     #####################################################################
                #     """
                #
                #     #   As there is a probability of association called Kon into the function genome_wide_sei,
                #     #   there is also a probability of dissociation called Koff (1)
                #     #   This probability changes,
                #     #   according the size of the bound fragment and the number
                #     #   of homologies that it contains.
                #     fragment_disruption(filament=filament, koff1=self.protocol.koff1)
                #     """
                #     #####################################################################
                #     #######      GENOME INVASION / DLOOP FORMATION  /  KOFF2      #######
                #     #####################################################################
                #     """
                #     #   When we get longer enough fragments bound to the filament and that this one is
                #     #   'touching' a rad54, motor protein, it will trigger the formation of a dloop.
                #     #   For the moment there are few rules:
                #     #       - Only rad54 can move
                #     #       - rad54 only move from 3' to 5'
                #     #       - rad54 movement is stopped if it encounters another rad54,
                #     #           or a too high number of mismatches
                #     dloop_formation(filament=filament, donors=self.donors, dloop_mat=dloop_mat)
                #
                #     #   In the same way we have koff (1) to disrupt and regulates microhomologies binding
                #     #   and fragment extensions, we now have koff (2) which acts similar but only over the dloop,
                #     #   also called zipped fragment, because there are stronger, and thus it's harder to disrupt
                #     #   than no zipped fragment.
                #     #   Generally, koff2 << koff1
                #
                #     dloop_disruption(filament=filament, koff2=self.protocol.koff2)
                #
                #     """
                #     #####################################################################
                #     #######              PROBABILITY OF DETECTION                 #######
                #     #####################################################################
                #     """
                #     #   probability of detection, as attribute of the PopTimeSeries object,
                #     #   makes the links with the experimental results of DLC and maybe DLE
                #     #   We arbitrary choose a crosslink density of 500 nts
                #
                #     if t % timestep == 0:
                #         time_record = t // timestep
                #         filament.get_binding_states(
                #             t=time_record,
                #             donors=self.donors,
                #             pop_timeseries=pop_time_series,
                #             binding_timeseries=sc_binding_ts,
                #             invasion_mat=invasion_mat,
                #             dloop_mat=dloop_mat,
                #             cross_linking=self.protocol.crosslink_density
                #         )
                #
                #         filament_trace[time_record] = filament.occupancy_state
                #
                #     """
                #     #####################################################################
                #     #######       PROBABILITY OF STARTING EXTENSION    / KE1-2    #######
                #     #####################################################################
                #     """
                #
                #     #   If there is a dloop at the very end of the filament, i.e., a terminal dloop,
                #     #   There is a probability KE1 to interrupt the homology search process and start
                #     #   to mend the filament at its end
                #
                #     #   If the end of the filament isn't zipped or doesn't belong t a dloop,
                #     #   we still look if there are no other dloop formed in front of the end, i.e., internal dloop.
                #     #   If it is the case, there is a probability KE2 to interrupt the homology search process
                #     #   and start to mend the filament at this specific internal site
                #     #   In that case, remaining parts of the filament beyond the selected dloop
                #     #   are cut and the filament is elongated over its donor
                #
                #     if trigger_extension(
                #             filament=filament,
                #             ke1=self.protocol.ke1,
                #             ke2=self.protocol.ke2,
                #             donors=self.donors
                #     ):
                #         time_record = t // timestep
                #         filament_trace = filament_trace[:time_record+1, :]
                #         if progressbar:
                #             n_pbar.update(timepoints - t)
                #             t_pbar.update(timepoints - t)
                #             sleep(1e-5)
                #         break
                #
                #     """
                #     #####################################################################
                #     #######                      RECORDING DATA                   #######
                #     #####################################################################
                #     """
                #
                #     if progressbar:
                #         if t % 10 == 0:
                #             t_pbar.update(10)
                #         n_pbar.update(1)
                #     #   go next time step

                np.savez_compressed(
                    join(self.dirs["traces"], f"{filament.name}_trace_cell_{cell}.npz"),
                    matrix=filament_trace,
                    rad54=filament.rad54_positions,
                    rdh54=filament.rdh54_positions
                )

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
            df_sc_binding_ts.to_csv(join(self.dirs['timeseries'], f"timeseries_cell_{cell}.tsv"), sep='\t')
            #   go next cell

        #   End
        if progressbar:
            n_pbar.close()
            c_pbar.close()
            f_pbar.close()
            t_pbar.close()

        if self.protocol.profiler:
            profiler.disable()
            profiler.dump_stats(join(self.dirs['simu'], self.uid+'.prof'))

        """
        #####################################################################
        #######             SIMULATION  POST PROCESS                  #######
        #####################################################################
        """
        print(f"Simulation {self.uid} output processing ")
        for donor in self.donors:
            df_pop_time_series = pop_time_series.to_pandas(donor.name)
            df_pop_time_series = df_pop_time_series.round({'prob_detect': 6})
            df_pop_time_series.to_csv(
                join(self.dirs["timeseries"], f"{donor.name.upper()}_DLC_aggregated.tsv"), sep='\t')

        make_summary(self.records, output_dir=self.dirs["captures"])

        for f_uid in filaments:
            self.records[f_uid].to_csv(
                join(self.dirs["captures"], f"{f_uid}_recorded_data.tsv"), sep='\t', index=False)

            df_invasion_mat = invasion_mat.to_pandas(f_uid)
            df_dloop_mat = dloop_mat.contacts_bins_to_pandas(f_uid)

            df_invasion_mat.to_csv(
                join(self.dirs['bins'], f"{f_uid}_filament_bins_contacts_matrix.tsv"), sep='\t', index=True)

            df_dloop_mat.to_csv(
                join(self.dirs['bins'], f"{f_uid}_dloops_bins_contacts_matrix.tsv"), sep='\t', index=True)

            if np.max(dloop_mat.dloop_counter[f_uid]) > 0:
                df_dloop_bins_sum = dloop_mat.sum_bins_contacts(f_uid)
                df_dloop_bins_avg_size = dloop_mat.get_average_dloop_size_per_bin(f_uid)
                df_dloop_bins_sum.to_csv(
                    join(self.dirs['bins'], f"{f_uid}_dloops_bins_count.tsv"), sep='\t', index=False)
                df_dloop_bins_avg_size.to_csv(
                    join(self.dirs['bins'], f"{f_uid}_dloops_bins_avg_size.tsv"), sep='\t', index=False)

        self._plot()
        self._compress()

        print(f"Simulation {self.uid} Done ")
        now = datetime.now()
        dt_string = now.strftime("%Y-%m-%d--%H:%M:%S")
        print(f"{dt_string}")
