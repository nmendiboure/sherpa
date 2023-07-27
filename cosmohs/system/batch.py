import os
from os.path import join
import shutil
import json
import glob
import numpy as np
import pandas as pd
import random
import pickle
import itertools
from tqdm.auto import tqdm
from typing import List, Optional, Tuple
from datetime import datetime
import concurrent.futures
from joblib import cpu_count

import classes.genome as genome
import classes.filament as filament
import classes.donor as donor
import system.protocol as protocol
import system.simulation as simulation

import preprocess.create_index as indexing
import preprocess.binning as binning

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

    def __init__(self, name: str, cwd: str, json_path: str, clean_cache: bool = False):
        """
        Initialize the Batch object with a timestamp-based UID, empty simulations list,
        empty directories dictionary, and a global protocol.

        Parameters
        ___________
        name: str
            name the user want to give to the batch. Optional, if None, take the date of creation as name.
        """

        self.uid = name
        self.simulations: List[simulation.Simu] = []
        self.filaments: List[filament.Filament] = []
        self.genome: genome.Genome = genome.Genome(name='')
        self.donors: List[donor.Donor] = []
        self.dirs: dict = {}
        self.protocol: protocol.GlobalProtocol = protocol.GlobalProtocol()

        simulation.next_id = 0

        print(self)
        self._build_dirs(cwd, clean=clean_cache)
        self._create_from_json(json_path)

    def __str__(self):
        return f"Batch : {self.uid}\n"

    def _make_logfile(self, level: int):
        """
        Create a logfile of the batch parameters, including seed, timepoints, threads,
        number of cells, crosslink density, binning size, and microhomologies length.
        """
        log_path = os.path.join(self.dirs['batch'], "log.txt")
        if level == 0:
            with open(log_path, "w") as log:
                log.write('BATCH PARAMETERS : \n')
                log.write('seed : ' + str(self.protocol.seed) + '\n')
                log.write('timepoints : ' + str(self.protocol.timepoints) + '\n')
                log.write('threads : ' + str(self.protocol.cpu) + '\n')
                log.write('nb cells : ' + str(self.protocol.cells) + '\n')
                log.write('crosslink density : ' + str(self.protocol.crosslink_density) + '\n')
                log.write('binning size : ' + str(self.protocol.binsize) + '\n')
                log.write('microhomologies length : ' + str(self.protocol.microsize) + '\n')
                log.write('\n')

        elif level == 1:
            with open(log_path, "a") as log:
                log.write('GENOME \n')
                log.write(f"{self.genome.name}" '\n')
                if self.genome.desc != "":
                    log.write(f"{self.genome.desc}" '\n')
                log.write('\n')

        elif level == 2:
            with open(log_path, "a") as log:
                log.write('EXPECTED DONOR(S) : \n')
                for don in self.donors:
                    log.write(f"Donor {don.name}  located on chr {don.chr} on {don.strand} "
                              f"from {don.positions[0]} to {don.positions[-1]} \n")
                log.write("\n")

        elif level == 3:
            with open(log_path, "a") as log:
                log.write('NUCLEO PROTEIN FILAMENT(S) : \n')
                for fil in self.filaments:
                    log.write(f"Filament {fil.name} of length {fil.length} bp \n")
                log.write("\n")

    def _build_dirs(self, cwd: str, clean: Optional[bool] = False):
        """
        Build the directory structure for the batch and its simulations.
        """
        if not cwd:
            raise ValueError(f"Please specify the working directory")

        self.dirs["cwd"] = cwd
        self.dirs['data'] = join(self.dirs['cwd'], 'data')
        if not os.path.exists(self.dirs["data"]):
            raise ValueError(f"The data directory doesn't exist")

        self.dirs['inputs'] = join(self.dirs['data'], 'inputs')
        self.dirs['records'] = join(self.dirs['data'], 'records')
        self.dirs['batch'] = join(self.dirs['records'], self.uid)
        if not os.path.exists(self.dirs['batch']):
            os.makedirs(self.dirs['batch'])
        else:
            shutil.rmtree(self.dirs['batch'])
            os.makedirs(self.dirs['batch'])

        os.makedirs(self.dirs['inputs'], exist_ok=True)
        os.makedirs(self.dirs['records'], exist_ok=True)

        if clean:
            tables_dir = os.path.join(self.dirs['inputs'], 'tables')
            shutil.rmtree(tables_dir, ignore_errors=True)
            pickles = glob.glob(os.path.join(self.dirs['inputs'], '*.pkl'))
            [os.remove(pkl) for pkl in pickles]

        for simu in self.simulations:
            simu.dirs = self.dirs
            simu.build_dirs()
        self._make_logfile(0)

    def _create_from_json(self, json_path: str):
        # Load the configuration file
        with open(json_path, 'r') as file:
            config = json.load(file)
        batch = config["batch"]
        batch_params = batch["params"]
        genome_name = config["genome"]["name"]
        genome_desc = config["genome"]["description"]
        hic_path = config['paths']['hic_contacts']
        sequences_path = config['paths']['sequences']
        filaments = config["filaments"]
        donors = config["donors"]
        simu = config['simu']
        simu_mode = simu['mode']
        simu_params = simu['params']

        self.protocol.build(**batch_params)
        self._set_seed()
        self._add_genome(genome_name, f"Genome_{genome_name}.fa", genome_desc)
        self._add_filaments(hic_contacts_path=hic_path, sequences_path=sequences_path, filament_names=filaments)
        for don in donors:
            d_name = don["name"]
            d_chr = don["chr"]
            d_strand = don["strand"]
            d_pos = list(range(don["loci"][0], don["loci"][1]))
            self._add_donors(donor.Donor(d_name, self.genome, d_chr, d_strand, d_pos, self.protocol.binsize))

        if simu_mode == "combo":
            keys = list(simu_params.keys())
            values = list(simu_params.values())
            simulation_sets = [dict(zip(keys, combo)) for combo in itertools.product(*values)]
        else:
            simulation_sets = simu_params
        self._add_simulations(simulation_sets)

    def _set_seed(self):
        """
        Set the random seed for the batch, either a fixed seed or a random seed.
        """
        np.random.seed(self.protocol.seed)
        random.seed(self.protocol.seed)

    def _add_genome(self, name: str, fasta_file: str, desc: Optional[str] = None):
        path = os.path.join(self.dirs["inputs"], fasta_file)
        if not os.path.exists(path):
            raise ValueError(f"file '{path}' does not exist.")

        my_genome: genome.Genome = genome.Genome(name=name, description=desc)
        my_genome.read_file(path)
        print(f"Successful creation of {my_genome.name} genome")
        self.genome = my_genome
        self._make_logfile(1)

    def _add_filaments(
            self,
            hic_contacts_path: str,
            sequences_path: str,
            filament_names: Optional[List[str] | Tuple[str]] = None,
            verbose: bool = False
    ):
        # Importing the dataframe and creating the dictionary remain the same.
        hic_contacts_path = join(self.dirs["inputs"], hic_contacts_path)
        sequences_path = join(self.dirs["inputs"], sequences_path)
        if not os.path.exists(hic_contacts_path):
            raise ValueError(f"file '{hic_contacts_path}' does not exist.")
        if not os.path.exists(sequences_path):
            raise ValueError(f"file '{sequences_path}' does not exist.")
        else:
            df: pd.DataFrame = pd.read_csv(sequences_path, sep="\t")
            dict_filament = df.set_index("name")["sequence"].to_dict()
            if verbose:
                print(f"Successful read filament sequences file.")
                print(f"Available filaments : {', '.join([f for f in dict_filament])}")

        prebinned_index_path = join(self.dirs["inputs"], f"prebinned_index_{self.genome.name}.pkl")
        if not os.path.exists(prebinned_index_path):
            indexing.main(genome=self.genome, df_sequences=df, binning=self.protocol.binsize,
                          kmer_size=self.protocol.microsize, cpu=cpu_count(), output_file=prebinned_index_path)

        with open(prebinned_index_path, 'rb') as pickle_file:
            prebinned_index = pickle.load(pickle_file)

        if verbose:
            print(f"Pickle : Successful read prebinned microhomologies index.")
            print("Creating Filament : ...")

        tables_dir = join(self.dirs["inputs"], "tables")
        os.makedirs(tables_dir, exist_ok=True)
        bin_suffix = f"{self.protocol.binsize // 1000}kb"

        filament_names = filament_names or dict_filament.keys()
        for name in filament_names:
            seq = dict_filament[name].lower()
            new_filament = filament.Filament(sequence=seq, name=name, micro_size=self.protocol.microsize)
            new_filament.make_microhomologies(prebinned_index=prebinned_index)

            contacts_bins_cum_weights_path = os.path.join(
                tables_dir, f"{new_filament.name}_{self.genome.name}_mh_bins_cum_weights_{bin_suffix}.tsv"
            )

            if not os.path.exists(contacts_bins_cum_weights_path):
                binning.main(
                    data_dir=self.dirs["inputs"],
                    hic_contacts=hic_contacts_path,
                    genome_name=self.genome.name,
                    binning=self.protocol.binsize,
                    filament_name=new_filament.name,
                    microhomologies=new_filament.microhomologies
                )

            df_weighted_contacts: pd.DataFrame = pd.read_table(contacts_bins_cum_weights_path, sep='\t')
            df_weighted_contacts.drop(columns="sequences", inplace=True)
            contact_bin_matrix: np.ndarray = df_weighted_contacts.to_numpy()

            #   idx_to_bins : bins_to_idx but keys become values and values become keys
            #   bins_to_idx : for instance 'chr1_0_10000' -> 0, 'chr1_10000_1_20000' -> 1 etc ..
            idx_to_bins: dict = {k: v for k, v in enumerate(df_weighted_contacts.columns)}
            bins_to_idx: dict = {v: k for k, v in idx_to_bins.items()}

            new_filament.contacts_bins['cum_weights'] = contact_bin_matrix
            new_filament.contacts_bins['bins_to_idx'] = bins_to_idx
            new_filament.contacts_bins['idx_to_bins'] = idx_to_bins

            new_filament.micro_probabilities = new_filament.contacts_bins['cum_weights'][:, -1].copy()
            new_filament.micro_probabilities /= new_filament.micro_probabilities.sum()

            new_filament.microhomologies_distribution_scatter(self.dirs["batch"])
            self.filaments.append(new_filament)

            print(f"Filament {name} of length {new_filament.length} bp "
                  f"has been created and added to the batch")

        self._make_logfile(3)

    def _add_donors(self, *new_donors: donor.Donor):
        """
        Add one or more donor to the filament.

        Parameters:
        -----------
        *new_donor : Donor object
           One or more Donor object to be added.

        """
        for don in new_donors:
            self.donors.append(don)
        self._make_logfile(2)

    def _add_simulations(self, simu_params: List[dict]):
        """
        Add a simulation to the batch and update its directory.
        """
        df_simus = pd.DataFrame()
        for uid, params in enumerate(simu_params):
            new_simu = simulation.Simu(params, uid)
            new_simu.dirs = {name: path for name, path in self.dirs.items()}
            for setting, value in self.protocol.__dict__.items():
                new_simu.protocol.__dict__[setting] = value
            new_simu.filaments = self.filaments
            new_simu.genome = self.genome
            new_simu.donors = self.donors
            new_simu.build_dirs()
            self.simulations.append(new_simu)

            df_simus = pd.concat((df_simus, pd.DataFrame({"simu_ID": [new_simu.uid], **params})), ignore_index=True)
        df_simus.to_csv(os.path.join(self.dirs['batch'], "parameters_space.tsv"), sep='\t', index=False)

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
            (traj.plot_timeseries, "timeseries", "trajectories", "trajectories", None, "trajectories"),
            (traj.plot_timeseries, "timeseries", "trajectories", "population", None, "trajectories"),
            (heat.contacts_heatmap, "bins", "heatmaps", None, "filament", "heatmaps"),
            (heat.contacts_heatmap, "bins", "heatmaps", None, "dloop", "heatmaps"),
            (bar.dloop_bins_barplot, "bins", "barplots", "count", None, "barplots"),
            (bar.dloop_bins_barplot, "bins", "barplots", "avg_size", None, "barplots"),
            (fp.filament_view, "footprints", "footprints", None, None, "footprints"),
        ]

        plot_functions = [func for func in plot_functions if func[-1] in self.protocol.plots]

        for sim in self.simulations:
            print(f"Making plots for simulation {sim.uid} \n")
            plots_dir = sim.dirs['plots']

            progress = self.protocol.progressbar

            pbar = None
            if progress:
                pbar = tqdm(total=len(plot_functions), desc='Plot', colour='magenta',
                            bar_format='{desc:<12}{percentage:3.0f}%|{bar:50}{r_bar}')

            for plot_func, input_dir_key, output_subdir, plot_type, contact_type, plot_key in plot_functions:
                input_dir = sim.dirs[input_dir_key]
                output_dir = join(plots_dir, output_subdir)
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

        print("CPU Count : ", self.protocol.cpu)
        if self.protocol.cpu > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=self.protocol.cpu) as executor:
                executor.map(run_simulation, self.simulations)
        else:
            for sim in self.simulations:
                sim.run()

        self._plot()

        print(f"\n{datetime.now().strftime('%Y-%m-%d--%H:%M:%S')}")
        print("--- DONE ---")
