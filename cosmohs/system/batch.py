import os
import shutil
import numpy as np
import pandas as pd
import random
from tqdm.auto import tqdm
from typing import List, Optional, Dict
from datetime import datetime
import concurrent.futures

import classes.genome as genome
import classes.filament as filament
import classes.donor as donor
import system.protocol as protocol
import system.simulation as simulation

import postprocess.trajectories as traj
import postprocess.barplot as bar
import postprocess.heatmap as heat
import postprocess.footprint as fp

import utils.tools as tools


class Batch(object):
    """
    A batch contains multiple simulation protocols

    Attributes
    ----------
    uid : str
        Unique ID of the batch, containing a timestamp.
    simulations : List[simulation.Simu]
        List of simulations contained in the batch.
    filaments : list of Filament objects
        List of nucleo-protein filaments (NPF).
    genome : Genome object
        Reference genome object.
    donors : dict
        Dictionary of donor object(s)
    dirs : dict
        Dictionary containing directory paths for the batch and its simulations.
    protocol : protocol.GlobalProtocol
        Global protocol for the batch.
    """

    def __init__(self, name: Optional[str] = None):
        """
        Initialize the Batch object with a timestamp-based UID, empty simulations list,
        empty directories dictionary, and a global protocol.

        Parameters
        ___________
        name: str
            name the user want to give to the batch. Optional, if None, take the date of creation as name.
        """

        if not name:
            now = datetime.now()
            dt_string = now.strftime("%Y-%m-%d--%H:%M:%S")
            self.uid: str = 'Batch--' + dt_string
        else:
            self.uid: str = name

        self.simulations: List[simulation.Simu] = []
        self.filaments: List[filament.Filament] = []
        self.genome: genome.Genome = genome.Genome(name='', read_format='')
        self.donors: Dict[str, donor.Donor] = {}
        self.dirs: dict = {}
        self.protocol: protocol.GlobalProtocol = protocol.GlobalProtocol()

    def __str__(self):
        return f"Batch : {self.uid}\n"

    def add_protocol(self, new_protocol: protocol.GlobalProtocol):
        new_protocol.checking()
        self.protocol = new_protocol

    def add_filaments(self, *new_filaments: filament.Filament):
        """
        Add one or more filament (npf) objects to the batch.

        Parameters:
        -----------
        *new_filaments: Filament object(s)
            One or more Filament (NPF) objects to be added.

        """
        for new_filament in new_filaments:
            self.filaments.append(new_filament)

    def add_donors(self, *new_donors: donor.Donor):
        """
        Add one or more donor to the simulation.

        Parameters:
        -----------
        *new_donor : Donor object
           One or more Donor object to be added.

        """
        for new_donor in new_donors:
            self.donors[new_donor.name] = new_donor

    def add_simu(self, new_simu: simulation.Simu):
        """
        Add a simulation to the batch and update its directory.

        Parameters
        ----------
        new_simu : simulation.Simu
            Simulation object to be added to the batch.
        """
        new_simu.dirs = self.dirs
        for setting, value in self.protocol.__dict__.items():
            new_simu.protocol.__dict__[setting] = value
        new_simu.filaments = self.filaments
        new_simu.genome = self.genome
        new_simu.donors = self.donors
        new_simu.build_dirs()
        self.simulations.append(new_simu)

    def set_seed(self):
        """
        Set the random seed for the batch, either a fixed seed or a random seed.
        """
        np.random.seed(self.protocol.seed)
        random.seed(self.protocol.seed)

    def make_logfile(self):
        """
        Create a logfile of the batch parameters, including seed, timepoints, threads,
        number of cells, crosslink density, binning size, and microhomologies length.
        """
        log_path = os.path.join(self.dirs['batch'], "log.txt")
        log = open(log_path, "w")
        log.write('BATCH PARAMETERS LOGFILE \n\n')
        log.write('seed : ' + str(self.protocol.seed) + '\n')
        log.write('timepoints : ' + str(self.protocol.timepoints) + '\n')
        log.write('threads : ' + str(self.protocol.threads) + '\n')
        log.write('nb cells : ' + str(self.protocol.nb_cells) + '\n')
        log.write('crosslink density : ' + str(self.protocol.crosslink_density) + '\n')
        log.write('binning size : ' + str(self.protocol.bins_size) + '\n')
        log.write('microhomologies length : ' + str(self.protocol.microhomology_size) + '\n')
        log.close()

    def build_dirs(self):
        """
        Build the directory structure for the batch and its simulations.
        """
        self.dirs['data'] = os.path.join(self.dirs['cwd'], 'data')
        self.dirs['pickle'] = os.path.join(self.dirs['data'], 'pickle')
        self.dirs['records'] = os.path.join(self.dirs['data'], 'records')
        self.dirs['batch'] = os.path.join(self.dirs['records'], self.uid)
        if not os.path.exists(self.dirs['batch']):
            os.makedirs(self.dirs['batch'])
        else:
            shutil.rmtree(self.dirs['batch'])
            os.makedirs(self.dirs['batch'])

        for simu in self.simulations:
            simu.dirs = self.dirs
            simu.build_dirs()
        self.make_logfile()

    def plot(self):
        """
        Make all the post-process plots for each simulation

        Returns
        -------
        None
        """

        def call_plot_func(func, in_dir, out_dir, p_type=None, c_type=None):
            kwargs = {}
            if p_type:
                kwargs["plot_type"] = p_type
            if c_type:
                kwargs["contact_type"] = c_type

            func(inputs_dir=in_dir, outputs_dir=out_dir, **kwargs)

        plot_functions = [
            (traj.plot_timeseries, "timeseries", "trajectories", "trajectories", None),
            (traj.plot_timeseries, "simu", "trajectories", "population", None),
            (heat.contacts_heatmap, "bins", "heatmaps", None, "filament"),
            (heat.contacts_heatmap, "bins", "heatmaps", None, "dloop"),
            (bar.dloop_bins_barplot, "bins", "barplots", "count", None),
            (bar.dloop_bins_barplot, "bins", "barplots", "avg_size", None),
            (fp.filament_view, "footprints", "footprints", None, None),
        ]

        for sim in self.simulations:
            print(f"Making plots for simulation {sim.uid} \n")
            plots_dir = sim.dirs['plots']

            progress = self.protocol.progressbar

            pbar = None
            if progress:
                pbar = tqdm(total=len(plot_functions), desc='Plot', colour='magenta',
                            bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

            for plot_func, input_dir_key, output_subdir, plot_type, contact_type in plot_functions:
                input_dir = sim.dirs[input_dir_key]
                output_dir = os.path.join(plots_dir, output_subdir)
                call_plot_func(plot_func, input_dir, output_dir, plot_type, contact_type)
                if progress:
                    pbar.update(1)

            if progress:
                pbar.close()

    def run(self):
        """
        Run all simulations in the batch.

        Returns
        -------
        None
        """
        self.set_seed()

        def run_simulation(simu: simulation.Simu):
            simu.run()

        if self.protocol.threads > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=self.protocol.threads) as executor:
                executor.map(run_simulation, self.simulations)
        else:
            for sim in self.simulations:
                sim.run()

        if self.protocol.make_plots:
            self.plot()

        print(f"\n{datetime.now().strftime('%Y-%m-%d--%H:%M:%S')}")
        print("--- DONE ---")

    def load_pickle_objects(
            self,
            pickles_dir: Optional[str] = None,
            only_filaments: Optional[List[str]] = None
    ):
        if not pickles_dir:
            pickles_dir = self.dirs['pickle']

        if not os.path.exists(pickles_dir):
            raise ValueError(f"Directory '{pickles_dir}' does not exist.")

        genome_file = [f for f in os.listdir(pickles_dir) if f.endswith('.gnm')][0]
        filament_files = [f for f in os.listdir(pickles_dir) if f.endswith('.fil')]

        my_genome: genome.Genome = genome.Genome.load_pickle(os.path.join(pickles_dir, genome_file))
        print(f"Pickle : Successful importation of {my_genome.name} genome")
        self.genome = my_genome

        if only_filaments is not None:
            filament_files = [f for f in filament_files if any(name in f for name in only_filaments)]

        for file in filament_files:
            my_filament: filament.Filament = filament.Filament.load_pickle(os.path.join(pickles_dir, file))
            print(f"Pickle : Successful importation of {my_filament.name} filament ({my_filament.length} bp)")
            my_filament.make_contacts_bins(data_dir=self.dirs["data"], binning=self.protocol.bins_size)
            self.add_filaments(my_filament)

    @staticmethod
    def read_simu_protocol_from_file(path):
        """
        Read batch parameters from a CSV file.

        Parameters
        ----------
        path : str
            Path to the CSV file.

        Returns
        -------
        List[protocol.SimuProtocol]
            A list of simulation protocols, one for each row in the CSV file.
        """
        df = pd.read_csv(path, sep=tools.detect_delimiter(path))
        simu_protocol_list: List[protocol.SimuProtocol] = []
        for index, row in df.iterrows():
            new_simu_protocol = protocol.SimuProtocol()
            new_simu_protocol.kon = row['kon']
            new_simu_protocol.koff1 = row['koff1']
            new_simu_protocol.koff2 = row['koff2']
            new_simu_protocol.ke1 = row['ke1']
            new_simu_protocol.ke2 = row['ke1']
            new_simu_protocol.prop_rad54 = row['prop_rad54']
            new_simu_protocol.prop_rdh54 = row['prop_rdh54']
            new_simu_protocol.rad54_footprint = row['rad54_footprint']
            new_simu_protocol.rad54_tolerance = row['rad54_tolerance']
            new_simu_protocol.threshold_mismatches = int(row['cutoff_mm'])
            new_simu_protocol.consecutive_mismatches = int(row['consecutive_mm'])

            simu_protocol_list.append(new_simu_protocol)
        return simu_protocol_list
