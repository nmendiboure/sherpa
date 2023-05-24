import os
import shutil
import numpy as np
import pandas as pd
import random
import pickle
from tqdm.auto import tqdm
from typing import List, Optional, Tuple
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


def run_simulation(simu: simulation.Simu):
    simu.run()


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
    donors : List
        A list of donor object(s) containing positions, name, bin information.
    dirs : dict
        Dictionary containing directory paths for the batch and its simulations.
    protocol : protocol.GlobalProtocol
        Global protocol for the batch.
    """

    def __init__(self, params: Tuple, name: Optional[str] = None, cwd: str = None):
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
        self.genome: genome.Genome = genome.Genome(name='')
        self.donors: List[donor.Donor] = []
        self.dirs: dict = {}
        self.protocol: protocol.GlobalProtocol = protocol.GlobalProtocol()
        self.protocol.build(*params)

        if not cwd:
            raise ValueError(f"Please specify the working directory")
        else:
            self._build_dirs(cwd)

    def __str__(self):
        return f"Batch : {self.uid}\n"

    def add_filaments(self, new_filament: filament.Filament):
        """
        Add one or more filament (npf) objects to the batch.

        Parameters:
        -----------
        *new_filaments: Filament object(s)
            One or more Filament (NPF) objects to be added.

        """
        self.filaments.append(new_filament)

    def add_donors(self, *new_donors: donor.Donor):
        """
        Add one or more donor to the filament.

        Parameters:
        -----------
        *new_donor : Donor object
           One or more Donor object to be added.

        """
        for don in new_donors:
            self.donors.append(don)

    def add_simus(self, *new_simus: simulation.Simu):
        """
        Add a simulation to the batch and update its directory.

        Parameters
        ----------
        new_simus : simulation.Simu
            One or more Simulation object(s) to be added to the batch.
        """

        for simu in new_simus:
            simu.dirs = {name: path for name, path in self.dirs.items()}
            for setting, value in self.protocol.__dict__.items():
                simu.protocol.__dict__[setting] = value
            simu.filaments = self.filaments
            simu.genome = self.genome
            simu.donors = self.donors
            simu.build_dirs()
            self.simulations.append(simu)

    def _set_seed(self):
        """
        Set the random seed for the batch, either a fixed seed or a random seed.
        """
        np.random.seed(self.protocol.seed)
        random.seed(self.protocol.seed)

    def _make_logfile(self):
        """
        Create a logfile of the batch parameters, including seed, timepoints, threads,
        number of cells, crosslink density, binning size, and microhomologies length.
        """
        log_path = os.path.join(self.dirs['batch'], "log.txt")
        log = open(log_path, "w")
        log.write('BATCH PARAMETERS LOGFILE \n\n')
        log.write('seed : ' + str(self.protocol.seed) + '\n')
        log.write('timepoints : ' + str(self.protocol.timepoints) + '\n')
        log.write('threads : ' + str(self.protocol.cpu) + '\n')
        log.write('nb cells : ' + str(self.protocol.cells) + '\n')
        log.write('crosslink density : ' + str(self.protocol.crosslink_density) + '\n')
        log.write('binning size : ' + str(self.protocol.binsize) + '\n')
        log.write('microhomologies length : ' + str(self.protocol.microsize) + '\n')
        log.close()

    def _build_dirs(self, cwd: str):
        """
        Build the directory structure for the batch and its simulations.
        """
        self.dirs["cwd"] = cwd
        self.dirs['data'] = os.path.join(self.dirs['cwd'], 'data')
        self.dirs['inputs'] = os.path.join(self.dirs['data'], 'inputs')
        self.dirs['records'] = os.path.join(self.dirs['data'], 'records')

        self.dirs['tables'] = os.path.join(self.dirs['inputs'], 'tables')
        self.dirs['batch'] = os.path.join(self.dirs['records'], self.uid)
        if not os.path.exists(self.dirs['batch']):
            os.makedirs(self.dirs['batch'])
        else:
            shutil.rmtree(self.dirs['batch'])
            os.makedirs(self.dirs['batch'])

        os.makedirs(self.dirs['inputs'], exist_ok=True)
        os.makedirs(self.dirs['tables'], exist_ok=True)
        os.makedirs(self.dirs['records'], exist_ok=True)

        for simu in self.simulations:
            simu.dirs = self.dirs
            simu.build_dirs()
        self._make_logfile()

    def _plot(self):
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
        self._set_seed()

        if self.protocol.cpu > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=self.protocol.cpu) as executor:
                executor.map(run_simulation, self.simulations)
        else:
            for sim in self.simulations:
                sim.run()

        if self.protocol.make_plots:
            self._plot()

        print(f"\n{datetime.now().strftime('%Y-%m-%d--%H:%M:%S')}")
        print("--- DONE ---")

    def create_genome(self, name: str, fasta_file: str, desc: str):
        path = os.path.join(self.dirs["inputs"], fasta_file)
        if not os.path.exists(path):
            raise ValueError(f"file '{path}' does not exist.")

        my_genome: genome.Genome = genome.Genome(name=name, description=desc)
        my_genome.read_file(path)
        print(f"Successful creation of {my_genome.name} genome")
        self.genome = my_genome

    def create_filaments(
            self,
            sequences_path: str,
            prebinned_index_path: str,
            filament_names: Optional[List[str] | Tuple[str]] = None
    ):
        # Importing the dataframe and creating the dictionary remain the same.
        if not os.path.exists(sequences_path):
            raise ValueError(f"file '{sequences_path}' does not exist.")
        if not os.path.exists(prebinned_index_path):
            raise ValueError(f"file '{prebinned_index_path}' does not exist.")

        df: pd.DataFrame = pd.read_csv(sequences_path, sep="\t")
        dict_filament = df.set_index("name")["sequence"].to_dict()
        print(f"Successful read filament sequences file.")
        print(f"Filaments : {', '.join([f for f in dict_filament])}")

        input_file = open(prebinned_index_path, 'rb')
        prebinned_index = pickle.load(input_file)
        input_file.close()
        print(f"Pickle : Successful read prebinned microhomologies index.")

        if filament_names is None:
            filament_names = list(dict_filament.keys())

        for name in filament_names:
            seq = dict_filament[name].lower()
            new_filament: filament.Filament = \
                filament.Filament(sequence=seq, name=name, micro_size=self.protocol.microsize)
            new_filament.make_microhomologies(prebinned_index=prebinned_index)
            new_filament.make_contacts_bins(
                genome_name=self.genome.name,
                inputs_dir=self.dirs["inputs"],
                binning=self.protocol.binsize
            )
            self.add_filaments(new_filament)
            print(f"Filament {name} of length {new_filament.length} bp "
                  f"has been created and added to the batch")
