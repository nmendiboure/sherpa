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
import system.core as core

from classes.genome import Genome
from classes.donor import Donor
from classes.filament import Filament
from classes.singleton import Singleton
from system.protocol import SimuProtocol


import postprocess.trajectories as traj
import postprocess.barplot as bar
import postprocess.heatmap as heat
import postprocess.trace as trace


class Simu(object):

    def __init__(self, params: Dict, uid: int | str):
        self._uid = "simu_" + str(uid)
        self._protocol: SimuProtocol = SimuProtocol()
        self._protocol.build(**params)
        self._filaments: List[Filament] = []
        self._genome: Genome = Genome.default()
        self._donors: List[Donor] = []
        self._dirs: Dict[str, str] = {}

    @property
    def uid(self) -> str:
        return self._uid

    @property
    def protocol(self) -> SimuProtocol:
        return self._protocol

    @property
    def genome(self) -> Genome:
        return self._genome

    @property
    def donors(self) -> List[Donor]:
        return self._donors

    @property
    def filaments(self) -> List[Filament]:
        return self._filaments

    @property
    def dirs(self) -> Dict[str, str]:
        return self._dirs

    def set_genome(self, genome: Genome):
        if not isinstance(genome, Genome):
            raise TypeError("Genome must be a Genome object")
        self._genome = genome

    def set_donors(self, args):
        for arg in args:
            if not isinstance(arg, Donor):
                raise TypeError("Donor must be a Donor object")
            self._donors.append(arg)

    def set_filaments(self, args):
        for arg in args:
            if not isinstance(arg, Filament):
                raise TypeError("Filament must be a Filament object")
            self._filaments.append(arg)

    def _make_logfile(self):
        """
        Create a logfile of the simulation parameters inside the simulation directory
        """
        log_path = join(self._dirs['simu'], "log.txt")
        log = open(log_path, "w")
        log.write('SIMULATION PARAMETERS LOGFILE \n')

        log.write('kon : ' + str(self._protocol.kon) + '\n')
        log.write('koff1 : ' + str(self._protocol.koff1) + '\n')
        log.write('koff2 : ' + str(self._protocol.koff2) + '\n')
        log.write('ke1 : ' + str(self._protocol.ke1) + '\n')
        log.write('ke2 : ' + str(self._protocol.ke2) + '\n')
        log.write('RAD54 proportion : ' + str(self._protocol.prop_rad54) + '\n')
        log.write('RDH54 proportion : ' + str(self._protocol.prop_rdh54) + '\n')
        log.write('RAD54 footprint : ' + str(self._protocol.rad54_footprint) + '\n')
        log.write(f"RAD54 tolerance : 1 / {self._protocol.rad54_alpha} \n")
        log.write('allowed max mismatches per triplet of RAD51 : ' + str(self._protocol.n_triplet) + '\n')
        log.write('allowed contiguous: ' + str(self._protocol.n_contiguous) + '\n\n')

    def build_dirs(self, batch_dirs: Dict[str, str]):
        """
        Construct all the needed directories to store data and results
        By default the name / id of the simulation is the concatenation
        of its main parameters values
        """

        self._dirs = {name: path for name, path in batch_dirs.items()}

        self._dirs['simu'] = join(self._dirs['batch'], self._uid)
        self._dirs['timeseries'] = join(self._dirs['simu'], 'timeseries')
        self._dirs['traces'] = join(self._dirs['simu'], 'traces')

        self._dirs['captures'] = join(self._dirs['simu'], 'captures')
        self._dirs['bins'] = join(self._dirs['simu'], 'bins')
        self._dirs['plots'] = join(self._dirs['simu'], 'plots')

        if not os.path.exists(self._dirs['simu']):
            os.makedirs(self._dirs['simu'])
        else:
            shutil.rmtree(self._dirs['simu'])
            os.makedirs(self._dirs['simu'])
        #   making tables and text results directories
        os.makedirs(self._dirs['timeseries'])
        os.makedirs(self._dirs['captures'])
        os.makedirs(self._dirs['bins'])

        #   making plots directories and subdirectories
        if len(self._protocol.plots) > 0:
            os.makedirs(self._dirs['plots'])
            for p in self._protocol.plots:
                os.makedirs(join(self._dirs['plots'], p))

        os.makedirs(self._dirs['traces'])
        self._make_logfile()

    def _compress(self):
        with tarfile.open(join(self._dirs['simu'], 'timeseries.tar.gz'), 'w:gz') as ts_tar:
            ts_tar.add(self._dirs['timeseries'], arcname='')
        shutil.rmtree(self._dirs['timeseries'])

        with tarfile.open(join(self._dirs['simu'], 'bins.tar.gz'), 'w:gz') as bins_tar:
            bins_tar.add(self._dirs['bins'], arcname='')
        shutil.rmtree(self._dirs['bins'])

    def _plot(self):
        if len(self._protocol.plots) == 0:
            return

        ts_folder = self._dirs["timeseries"]
        ts_plots = join(self._dirs["plots"], "trajectories")
        bins_folder = self._dirs["bins"]
        hm_plots = join(self._dirs["plots"], "heatmaps")
        tr_folder = self._dirs["traces"]
        tr_plots = join(self._dirs["plots"], "traces")
        bar_plots = join(self._dirs["plots"], "barplots")
        print(f"Simulation {self._uid} plotting ")
        if "trajectories" in self._protocol.plots:
            traj.plot_timeseries(ts_folder, ts_plots, "trajectories", self._protocol.single_plots)
            traj.plot_timeseries(ts_folder, ts_plots, "population")
        if "heatmaps" in self._protocol.plots:
            heat.contacts_heatmap(bins_folder, hm_plots, "filament")
            heat.contacts_heatmap(bins_folder, hm_plots, "dloop")
        if "barplots" in self._protocol.plots:
            bar.dloop_bins_barplot(bins_folder, bar_plots, "count")
            bar.dloop_bins_barplot(bins_folder, bar_plots, "avg_size")
        if "traces" in self._protocol.plots:
            trace.filament_view(tr_folder, tr_plots, self._protocol.timestep_capture, self._protocol.single_plots)

    def run(self):
        """
        Run the simulation
        """
        singleton = Singleton()

        print(f"Running simulation {self._uid}\n")
        now = datetime.now()
        dt_string = now.strftime("%Y-%m-%d--%H:%M:%S")
        print(f"{dt_string}")

        """
        Alias
        """

        n_cells: int = self._protocol.cells
        n_timepoints: int = self._protocol.timepoints
        timestep_capture: int = self._protocol.timestep_capture
        progressbar: bool = self._protocol.progressbar
        donors_names = [d.name for d in self._donors]
        bins_names = self.genome.bins_names

        #   Start profiler if the user set it as True
        profiler = None
        if self._protocol.profiler:
            profiler = cProfile.Profile()
            profiler.enable()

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
                total=n_cells * len(self._filaments) * n_timepoints,
                position=0,
                desc='Simulation',
                leave=True,
                colour='yellow',
                bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

            #  Cell Progressbar
            c_pbar = tqdm(
                total=n_cells,
                position=1,
                desc='Cell',
                leave=True,
                colour='green',
                bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

            #  Filament Progressbar
            f_pbar = tqdm(
                total=len(self._filaments),
                position=2,
                desc='Filament',
                leave=True,
                colour='blue',
                bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

            #  Time step Progressbar
            t_pbar = tqdm(
                total=n_timepoints,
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

        """ 
        --- FOR EACH FILAMENT --- 
        """
        for filament in self._filaments:

            if progressbar:
                c_pbar.reset()

            """ 
            --- FOR EACH CELL --- 
            """
            for cell in range(n_cells):
                singleton.set_cell(cell)
                filament.reset_cell()
                filament.init_timeseries(n_timepoints, timestep_capture, n_cells, donors_names, bins_names)
                filament.set_proteins(self._protocol.prop_rad54, self._protocol.prop_rdh54,
                                      self._protocol.rad54_footprint, self._protocol.rad54_alpha)

                """
                --- FOR EACH TIMEPOINT ---
                """

                if progressbar:
                    t_pbar.reset()

                recombination = False
                h_trials, h_free, h_bound, h_dloop = filament.get_total_trials(1, 1, 2)

                for t in range(n_timepoints):
                    singleton.set_timepoint(t)
                    for h in range(h_trials):
                        rr = random.random()
                        if rr < h_free / h_trials:
                            core.invasion(
                                genome=self._genome, filament=filament, donors=self._donors, kon=self._protocol.kon,
                                n_triplet=self._protocol.n_triplet, n_contiguous=self._protocol.n_contiguous)
                        elif rr < (h_free + h_bound) / h_trials:
                            core.fragment_disruption(filament=filament, koff1=self._protocol.koff1)
                        elif rr < (h_free + h_bound + h_dloop) / h_trials:
                            core.dloop_disruption(filament=filament, koff2=self._protocol.koff2)
                        else:
                            recombination = core.trigger_extension(
                                filament=filament, ke1=self._protocol.ke1, ke2=self._protocol.ke2, donors=self._donors)
                            if recombination:
                                break

                    if t % timestep_capture == 0:
                        time_record = t // timestep_capture
                        filament.update_capture(t=time_record, donors=self._donors, genome=self._genome,
                                                cross_linking=self._protocol.crosslink_density)

                    if recombination:
                        time_stop = t // timestep_capture
                        filament.timeseries.occupancy_state = filament.timeseries.occupancy_state[:time_stop + 1, :]

                        if progressbar:
                            n_pbar.update(n_timepoints - t)
                            t_pbar.update(n_timepoints - t)
                            sleep(1e-10)
                        break

                    if progressbar:
                        if t % 10 == 0:
                            t_pbar.update(10)
                        n_pbar.update(1)

                    h_trials, h_free, h_bound, h_dloop = filament.get_total_trials(1, 1, 2)
                    #   go next time step

                if progressbar:
                    c_pbar.update(1)
                    sleep(1e-10)

                filament.save("occupancy_state", join(self._dirs["traces"]),
                              rad54=filament.rad54_matrix, rdh54=filament.rdh54_matrix)

            filament.save("timeseries", self._dirs["timeseries"], donors=donors_names)
            filament.save("bins", self._dirs["bins"])

            if progressbar:
                f_pbar.update(1)
                sleep(1e-10)

        # """ --- FOR EACH CELL --- """
        # for cell in range(cells):
        #     #   Initialize a BindingTimeSeries to record for a certain number of cells,
        #     #   their individual trajectories, such as number of homologies/heterologies
        #     #   or average length of dloop size etc ...
        #     sc_binding_ts = exp.BindingTimeSeries(timepoints=timepoints, timestep=timestep, filaments=filaments)
        #     singleton.cell = cell
        #     """ --- FOR EACH FRAGMENT --- """
        #     if progressbar:
        #         f_pbar.reset()
        #     for filament in self._filaments:
        #
        #         """
        #         #####################################################################
        #         #######           INITIALIZE NUCLEO FILAMENT PROTEINS         #######
        #         #####################################################################
        #         """
        #
        #         #   clear the filament occupancies attribute from previous run (dloops, fragments, RAD54 pos etc ...)
        #         #   set new number of rad54 and rdh54 proportionally to the length of the nucleo filament
        #         #   place them randomly
        #         #   check if there is no confusion such as null footprint and footprint lower than tolerance
        #         filament.clear_occupancies()
        #         filament.nb_rad54 = int(self._protocol.prop_rad54 * filament.size)
        #         filament.nb_rdh54 = int(self._protocol.prop_rdh54 * filament.size)
        #         filament.rad54_footprint = self._protocol.rad54_footprint
        #         filament.rad54_alpha = self._protocol.rad54_alpha
        #         filament.check_rad54_footprint()
        #         filament.place_prot54()
        #
        #         filament_trace: np.ndarray = np.zeros((timepoints // timestep, filament.size), dtype=np.int8)
        #
        #         """ --- FOR EACH TIME STEP --- """
        #         if progressbar:
        #             t_pbar.reset()
        #
        #         singleton.timepoint = 0
        #
        #         h_trials, h_free, h_bound, h_dloop = filament.get_total_trials(m_size-1, 1, 1, 2)
        #         recomb = False
        #         for t in range(timepoints):
        #             for h in range(h_trials):
        #                 rr = random.random()
        #                 if rr < h_free / h_trials:
        #                     core.invasion(
        #                         genome=self._genome,
        #                         filament=filament,
        #                         donors=self._donors,
        #                         dloop_mat=dloop_mat,
        #                         kon=self._protocol.kon,
        #                         n_triplet=self._protocol.n_triplet,
        #                         n_contiguous=self._protocol.n_contiguous
        #                     )
        #                 elif rr < (h_free + h_bound) / h_trials:
        #                     core.disruption(filament=filament, koff=self._protocol.koff1, koff_type=1)
        #                 elif rr < (h_free + h_bound + h_dloop) / h_trials:
        #                     core.disruption(filament=filament, koff=self._protocol.koff2, koff_type=2)
        #                 else:
        #                     recomb = core.trigger_extension(
        #                         filament=filament,
        #                         ke1=self._protocol.ke1,
        #                         ke2=self._protocol.ke2,
        #                         donors=self._donors
        #                     )
        #                     if recomb:
        #                         break
        #
        #             # if t % timestep == 0:
        #             #     time_record = t // timestep
        #             #     filament.get_binding_states(
        #             #         t=time_record,
        #             #         donors=self.donors,
        #             #         pop_timeseries=pop_time_series,
        #             #         binding_timeseries=sc_binding_ts,
        #             #         invasion_mat=invasion_mat,
        #             #         dloop_mat=dloop_mat,
        #             #         cross_linking=self._protocol.crosslink_density
        #             #     )
        #             #
        #             #     filament_trace[time_record] = filament.occupancy_state
        #
        #             if recomb:
        #                 time_record = t // timestep
        #                 filament_trace = filament_trace[:time_record + 1, :]
        #                 if progressbar:
        #                     n_pbar.update(timepoints - t)
        #                     t_pbar.update(timepoints - t)
        #                     sleep(1e-5)
        #                 break
        #
        #             if progressbar:
        #                 if t % 10 == 0:
        #                     t_pbar.update(10)
        #                 n_pbar.update(1)
        #             #   go next time step
        #
        #             h_trials, h_free, h_bound, h_dloop = filament.get_total_trials(m_size - 1, 1, 1, 2)
        #
        #         np.savez_compressed(
        #             join(self._dirs["traces"], f"{filament.name}_trace_cell_{cell}.npz"),
        #             matrix=filament_trace,
        #             rad54=filament.rad54_matrix,
        #             rdh54=filament.rdh54_matrix
        #         )
        #
        #         # self.records[filament.name] = pd.concat((self.records[filament.name], filament.records.to_pandas()))
        #
        #         if progressbar:
        #             f_pbar.update(1)
        #             sleep(1e-5)
        #         #   go next filament
        #
        #     if progressbar:
        #         c_pbar.update(1)
        #         sleep(1e-5)
        #
        #     """
        #     ################################################################################
        #     #######                             PLOTS                                #######
        #     ################################################################################
        #     """
        #
        #     """
        #     #####################################################################
        #     #######             SIMULATION SINGLE PLOTS                   #######
        #     #####################################################################
        #     """
        #     df_sc_binding_ts = sc_binding_ts.to_pandas()
        #     df_sc_binding_ts.to_csv(join(self._dirs['timeseries'], f"timeseries_cell_{cell}.tsv"), sep='\t')
        #     #   go next cell
        #
        # #   End
        # if progressbar:
        #     n_pbar.close()
        #     c_pbar.close()
        #     f_pbar.close()
        #     t_pbar.close()
        #
        # if self._protocol.profiler:
        #     profiler.disable()
        #     profiler.dump_stats(join(self._dirs['simu'], self._uid+'.prof'))
        #
        # # """
        # # #####################################################################
        # # #######             SIMULATION  POST PROCESS                  #######
        # # #####################################################################
        # # """
        # # print(f"Simulation {self._uid} output processing ")
        # # for donor in self.donors:
        # #     df_pop_time_series = pop_time_series.to_pandas(donor.name)
        # #     df_pop_time_series = df_pop_time_series.round({'prob_detect': 6})
        # #     df_pop_time_series.to_csv(
        # #         join(self._dirs["timeseries"], f"{donor.name.upper()}_DLC_aggregated.tsv"), sep='\t')
        # #
        # # make_summary(self.records, output_dir=self._dirs["captures"])
        # #
        # # for f_uid in filaments:
        # #     self.records[f_uid].to_csv(
        # #         join(self._dirs["captures"], f"{f_uid}_recorded_data.tsv"), sep='\t', index=False)
        # #
        # #     df_invasion_mat = invasion_mat.to_pandas(f_uid)
        # #     df_dloop_mat = dloop_mat.contacts_bins_to_pandas(f_uid)
        # #
        # #     df_invasion_mat.to_csv(
        # #         join(self._dirs['bins'], f"{f_uid}_filament_bins_contacts_matrix.tsv"), sep='\t', index=True)
        # #
        # #     df_dloop_mat.to_csv(
        # #         join(self._dirs['bins'], f"{f_uid}_dloops_bins_contacts_matrix.tsv"), sep='\t', index=True)
        # #
        # #     if np.max(dloop_mat.dloop_counter[f_uid]) > 0:
        # #         df_dloop_bins_sum = dloop_mat.sum_bins_contacts(f_uid)
        # #         df_dloop_bins_avg_size = dloop_mat.get_average_dloop_size_per_bin(f_uid)
        # #         df_dloop_bins_sum.to_csv(
        # #             join(self._dirs['bins'], f"{f_uid}_dloops_bins_count.tsv"), sep='\t', index=False)
        # #         df_dloop_bins_avg_size.to_csv(
        # #             join(self._dirs['bins'], f"{f_uid}_dloops_bins_avg_size.tsv"), sep='\t', index=False)
        # #
        # # self._plot()
        # # self._compress()
        #
        # print(f"Simulation {self._uid} Done ")
        # now = datetime.now()
        # dt_string = now.strftime("%Y-%m-%d--%H:%M:%S")
        # print(f"{dt_string}")
