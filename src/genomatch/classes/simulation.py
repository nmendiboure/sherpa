import copy
import os
from os.path import join
import shutil
import tarfile
import random
import cProfile

from tqdm.auto import tqdm
from time import sleep
from datetime import datetime

import genomatch.core as core
import genomatch.classes as cl


class Simu(object):

    def __init__(self, params: dict):
        self.protocol: cl.SimuProtocol = cl.SimuProtocol()
        self.protocol.build(**params)
        self.filaments: list[cl.Filament] = []
        self.genome: cl.Genome = cl.Genome.default()
        self.kmerus: cl.Kmerus = cl.Kmerus.default()
        self.donors: list[cl.Donor] = []
        self.dirs: dict[str, str] = {}

        self.uid = self.protocol.create_uid()

    def set_genome(self, genome: cl.Genome):
        if not isinstance(genome, cl.Genome):
            raise TypeError("Genome must be a Genome object")
        self.genome = genome

    def set_kmerus(self, kmerus: cl.Kmerus):
        if not isinstance(kmerus, cl.Kmerus):
            raise TypeError("Kmerus must be a Kmerus object")
        self.kmerus = kmerus

    def set_donors(self, args):
        for arg in args:
            if not isinstance(arg, cl.Donor):
                raise TypeError("Donor must be a Donor object")
            self.donors.append(arg)

    def set_filaments(self, args):
        for arg in args:
            if not isinstance(arg, cl.Filament):
                raise TypeError("Filament must be a Filament object")
            self.filaments.append(arg)

    def make_logfile(self):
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

    def one_filament(self, filament: cl.Filament, cell_id: int):

        # ALIAS
        n_timepoints = self.protocol.n_timepoints
        timestep_capture = self.protocol.timestep_capture

        if filament.sequence == "CHANGE-ME-NOW!":
            raise ValueError("Please change the sequence of the filament before running the simulation")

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
                    core.invasion(
                        genome=self.genome,
                        filament=filament,
                        donors=self.donors,
                        kon=self.protocol.kon,
                        time=t,
                        n_triplet=self.protocol.n_triplet,
                        n_contiguous=self.protocol.n_contiguous
                    )
                elif rr < (h_free + h_bound) / h_trials:
                    core.fragment_disruption(filament=filament, koff1=self.protocol.koff1)
                elif rr < (h_free + h_bound + h_dloop) / h_trials:
                    core.dloop_disruption(filament=filament, koff2=self.protocol.koff2)
                else:
                    recombination = core.trigger_extension(
                        filament=filament,
                        ke1=self.protocol.ke1,
                        ke2=self.protocol.ke2,
                        time=t,
                        donors=self.donors
                    )
                    if recombination:
                        break

            if t % timestep_capture == 0:
                time_record = t // timestep_capture
                filament.update_capture(
                    t=time_record,
                    c=cell_id,
                    donors=self.donors,
                    genome=self.genome,
                    cross_linking=self.protocol.crosslink_density
                )

            if recombination:
                break

            h_trials, h_free, h_bound, h_dloop = filament.get_total_trials(1, 1, 2)

        pass

    def one_cell(self, c_id: int):
        this_cell_filaments: list[cl.Filament] = [copy.deepcopy(f) for f in self.filaments]
        for filament in this_cell_filaments:
            self.one_filament(filament, c_id)

        pass

    def run(self):
        """
        Run a simulation
        """

        print(f"Running simulation {self.uid}\n")
        now = datetime.now()
        dt_string = now.strftime("%Y-%m-%d--%H:%M:%S")
        print(f"{dt_string}")

        n_cells: int = self.protocol.n_cells
        for c in range(n_cells):
            self.one_cell(c)



    def old_run(self):
        """
        Run the simulation
        """

        print(f"Running simulation {self.uid}\n")
        now = datetime.now()
        dt_string = now.strftime("%Y-%m-%d--%H:%M:%S")
        print(f"{dt_string}")

        """
        Alias
        """

        n_cells: int = self.protocol.n_cells
        n_timepoints: int = self.protocol.n_timepoints
        timestep_capture: int = self.protocol.timestep_capture
        progressbar: bool = self.protocol.progressbar
        donors_names = [d.name for d in self.donors]
        filaments_names = [f.name for f in self.filaments]
        bins_names = self.genome.bins_names

        simu_records: cl.Stats = cl.Stats(filaments_names, n_cells)

        #   Start profiler if the user set it as True
        profiler = None
        if self.protocol.profiler:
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
                total=n_cells * len(self.filaments) * n_timepoints,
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
                total=len(self.filaments),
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
        for filament in self.filaments:
            if filament.sequence == "CHANGE-ME-NOW!":
                raise ValueError("Please change the sequence of the filament before running the simulation")

            if progressbar:
                c_pbar.reset()

            # filament.init_timeseries(n_timepoints, timestep_capture, n_cells, donors_names, bins_names)

            """ 
            --- FOR EACH CELL --- 
            """
            for cell in range(n_cells):
                # filament.reset_cell()
                # filament.set_proteins(
                #     self.protocol.prop_rad54,
                #     self.protocol.prop_rdh54,
                #     self.protocol.rad54_footprint,
                #     self.protocol.rad54_alpha
                # )

                """
                --- FOR EACH TIMEPOINT ---
                """

                if progressbar:
                    t_pbar.reset()

                recombination = False
                h_trials, h_free, h_bound, h_dloop = filament.get_total_trials(1, 1, 2)

                for t in range(n_timepoints):
                    for h in range(h_trials):
                        rr = random.random()
                        if rr < h_free / h_trials:
                            core.invasion(
                                genome=self.genome,
                                filament=filament,
                                donors=self.donors,
                                kon=self.protocol.kon,
                                time=t,
                                n_triplet=self.protocol.n_triplet,
                                n_contiguous=self.protocol.n_contiguous
                            )
                        elif rr < (h_free + h_bound) / h_trials:
                            core.fragment_disruption(filament=filament, koff1=self.protocol.koff1)
                        elif rr < (h_free + h_bound + h_dloop) / h_trials:
                            core.dloop_disruption(filament=filament, koff2=self.protocol.koff2)
                        else:
                            recombination = core.trigger_extension(
                                filament=filament,
                                ke1=self.protocol.ke1,
                                ke2=self.protocol.ke2,
                                time=t,
                                donors=self.donors
                            )
                            if recombination:
                                break

                    if t % timestep_capture == 0:
                        time_record = t // timestep_capture
                        filament.update_capture(
                            t=time_record,
                            c=cell,
                            donors=self.donors,
                            genome=self.genome,
                            cross_linking=self.protocol.crosslink_density
                        )

                    if recombination:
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

                filament.save("occupancy_states", join(self.dirs["kymographes"]))
                simu_records.update(filament=filament.name, cell=cell, data=filament.records_data)
                if cell < self.protocol.n_plots and self.protocol.plot:
                    filament.plot("occupancy_states", join(self.dirs["plots"]), cell=cell)

                if progressbar:
                    c_pbar.update(1)
                    sleep(1e-10)

            filament.save("timeseries", self.dirs["timeseries"], donors=donors_names)
            filament.save("bins", self.dirs["bins"])

            if progressbar:
                f_pbar.update(1)
                sleep(1e-10)

        if progressbar:
            n_pbar.close()
            c_pbar.close()
            f_pbar.close()
            t_pbar.close()

        simu_records.save(self.dirs['records'])
        self.plot()
        self.compress()

        if self.protocol.profiler:
            profiler.disable()
            profiler.dump_stats(join(self.dirs['simu'], self.uid+'.prof'))

        print(f"Simulation {self.uid} Done ")
        now = datetime.now()
        dt_string = now.strftime("%Y-%m-%d--%H:%M:%S")
        print(f"{dt_string}")
