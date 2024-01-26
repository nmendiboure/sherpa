import copy
import os
from os.path import join, exists
import shutil
import json
import numpy as np
import pandas as pd
import random
import pickle
import itertools
from typing import List, Optional, Dict
from datetime import datetime
import concurrent.futures

import classes.genome as genome
import classes.filament as filament
import classes.donor as donor
import system.protocol as protocol
import system.simulation as simulation


def run_simulation(simu: simulation.Simu):
    simu.run()


class Batch(object):

    def __init__(self, name: str, cwd: str, json_path: str, clean_cache: bool = False):
        
        self._uid = name
        self._simulations: List[simulation.Simu] = []
        self._filaments: List[filament.Filament] = []
        self._genome: genome.Genome = genome.Genome(name='')
        self._donors: List[donor.Donor] = []
        self._dirs: dict = {}
        self._protocol: protocol.GlobalProtocol = protocol.GlobalProtocol()

        simulation.next_id = 0

        print(self)
        self._build_dirs(cwd, clean=clean_cache)
        self._read_json(json_path)

    @property
    def uid(self) -> str:
        return self._uid

    @uid.setter
    def uid(self, value: str) -> None:
        self._uid = value

    @property
    def simulations(self) -> List[simulation.Simu]:
        return self._simulations

    @property
    def filaments(self) -> List[filament.Filament]:
        return self._filaments

    @property
    def genome(self) -> genome.Genome:
        return self._genome

    @property
    def donors(self) -> List[donor.Donor]:
        return self._donors

    @property
    def dirs(self) -> dict:
        return self._dirs

    def __str__(self):
        return f"Batch : {self._uid}\n"

    def _make_logfile(self, level: int):
        """
        Create a logfile of the batch parameters.

        Parameters
        ----------
        level : int
            The logging level, where each level corresponds to a different set of information.

        Notes
        -----
        Depending on the logging level, different parameters are logged:
            - 0: batch parameters including seed, timepoints, threads, number of cells, crosslink density,
                 binning size, and microhomologies length.
            - 1: genome information.
            - 2: expected donor information.
            - 3: nucleo protein filament (NPF) information.
        """

        log_path = os.path.join(self._dirs['batch'], "log.txt")
        if level == 0:
            with open(log_path, "w") as log:
                log.write('BATCH PARAMETERS : \n')
                log.write('seed : ' + str(self._protocol.seed) + '\n')
                log.write('timepoints : ' + str(self._protocol.timepoints) + '\n')
                log.write('threads : ' + str(self._protocol.cpu) + '\n')
                log.write('nb cells : ' + str(self._protocol.cells) + '\n')
                log.write('crosslink density : ' + str(self._protocol.crosslink_density) + '\n')
                log.write('binning size : ' + str(self._protocol.binsize) + '\n')
                log.write('microhomologies length : ' + str(self._protocol.microsize) + '\n')
                log.write('\n')

        elif level == 1:
            with open(log_path, "a") as log:
                log.write('GENOME \n')
                log.write(f"{self._genome.name}" '\n')
                if self._genome.desc != "":
                    log.write(f"{self._genome.desc}" '\n')
                log.write('\n')

        elif level == 2:
            with open(log_path, "a") as log:
                log.write('EXPECTED DONOR(S) : \n')
                for don in self._donors:
                    log.write(f"Donor {don.name}  located on chr {don.chr} on {don.strand} "
                              f"from {don.positions[0]} to {don.positions[-1]} \n")
                log.write("\n")

        elif level == 3:
            with open(log_path, "a") as log:
                log.write('NUCLEO PROTEIN FILAMENT(S) : \n')
                for fil in self._filaments:
                    log.write(f"Filament {fil.name} of length {fil.size} bp \n")
                log.write("\n")

    def _build_dirs(self, cwd: str, clean: Optional[bool] = False):
        """
        Build the directory structure for the batch and its simulations.

        Parameters
        ----------
        cwd : str
            The current working directory.
        clean : bool, optional
            Whether to clean the directory structure before building.
            If True, some old generated data  will be removed.
            Default is False.

        Raises
        ------
        ValueError
            If cwd is not specified or if the data directory does not exist.
        """

        if not cwd:
            raise ValueError(f"Please specify the working directory")

        self._dirs["cwd"] = cwd
        self._dirs['data'] = join(self._dirs['cwd'], 'data')
        if not os.path.exists(self._dirs["data"]):
            raise ValueError(f"The data directory doesn't exist")

        self._dirs['inputs'] = join(self._dirs['data'], 'inputs')
        self._dirs['outputs'] = join(self._dirs['data'], 'outputs')
        self._dirs['batch'] = join(self._dirs['outputs'], self._uid)
        if not os.path.exists(self._dirs['batch']):
            os.makedirs(self._dirs['batch'])
        else:
            shutil.rmtree(self._dirs['batch'])
            os.makedirs(self._dirs['batch'])

        os.makedirs(self._dirs['inputs'], exist_ok=True)
        os.makedirs(self._dirs['outputs'], exist_ok=True)

        if clean:
            index_dir = os.path.join(self._dirs['inputs'], 'index')
            matrix_dir = os.path.join(self._dirs['inputs'], 'matrix')
            shutil.rmtree(index_dir, ignore_errors=True)
            shutil.rmtree(matrix_dir, ignore_errors=True)

        self._make_logfile(0)

    def _read_json(self, json_path: str):
        """
        Parameters
        ----------
        json_path

        Returns
        -------

        """

        """
        Batch parameters
        """
        with open(json_path, 'r') as file:
            config = json.load(file)
        batch = config["batch"]
        batch_params = batch["params"]

        self._protocol.build(**batch_params)
        np.random.seed(self._protocol.seed)
        random.seed(self._protocol.seed)

        """
        Genome parameters
        """
        genome_name = config["genome"]["name"]
        genome_desc = config["genome"]["description"]
        genome_path = config["genome"]["fasta"]
        if not os.path.exists(genome_path):
            raise ValueError(f"file '{genome_path}' does not exist.")

        my_genome: genome.Genome = genome.Genome(
            name=genome_name, description=genome_desc, binsize=self._protocol.binsize)
        my_genome.read_fasta(genome_path)
        my_genome.split_chr_in_bins()
        print(f"Successful creation of {my_genome.name} genome")
        self._genome = my_genome
        self._make_logfile(1)

        """
        Donor(s) parameters
        """
        donors = config["donors"]
        for d in donors:
            new_donor: donor.Donor = donor.Donor.default()
            new_donor.name = d["name"]
            new_donor.chr = d["chr"]
            new_donor.strand = d["strand"]
            new_donor.start = d["start"]
            new_donor.end = d["end"]
            new_donor.set_positions(
                bin_size=self._protocol.binsize, genome=self._genome, k_size=self._protocol.microsize)
            self._donors.append(new_donor)
            self._make_logfile(2)

        """
        Filament(s) parameters
        """
        filament_selection = config["filaments"]["selection"]
        filaments_seq_path = config["filaments"]["sequences_path"]
        filament_index_dir = config["filaments"]["index_dir"]
        filament_matrix_dir = config["filaments"]["matrix_dir"]
        bin_suffix = f"{self._protocol.binsize // 1000}kb"
        if not os.path.exists(filaments_seq_path):
            raise ValueError(f"file '{filaments_seq_path}' does not exist.")

        with open(filaments_seq_path, 'r') as file:
            filaments_seq: Dict[str, str] = json.load(file)

        if filament_selection != "all":
            filaments_seq = {name: seq for name, seq in filaments_seq.items() if name in filament_selection}

        for name, seq in filaments_seq.items():
            index_path: str = join(filament_index_dir, f"{name}_kmersIndex{bin_suffix}.pkl")
            matrix_path: str = join(filament_matrix_dir, f"{name}_kmersMat{bin_suffix}.npz")
            if not exists(index_path):
                raise ValueError(
                    f"file '{index_path}' does not exist.\n"  f"You need to create the index file (.pkl). \n" 
                    f"See preprocess/kmerization.py"
                )

            with open(index_path, 'rb') as pickle_file:
                kmers_index = pickle.load(pickle_file)

            if not exists(matrix_path):
                raise ValueError(
                    f"file '{matrix_path}' does not exist.\n" f"You need to create the weight matrix (.npz). \n"
                    f"See preprocess/kmerization.py"
                )

            kmers_npz = np.load(matrix_path)
            kmers_matrix = kmers_npz['mat']

            new_filament = filament.Filament(sequence=seq, name=name, ksize=self._protocol.microsize)
            new_filament.init_kmers(index=kmers_index, matrix=kmers_matrix, plot_dir=self._dirs['batch'])
            self._filaments.append(new_filament)

            print(f"Filament {name} of length {new_filament.size} bp")
            print(f"has been created and added to the batch")

        self._make_logfile(3)

        """
        Simulation(s) parameters
        """
        simu = config['simu']
        simu_mode = simu['mode']
        simu_params = simu['params']
        if simu_mode == "combinatorial":
            keys = list(simu_params.keys())
            values = list(simu_params.values())
            simulation_sets = [dict(zip(keys, combo)) for combo in itertools.product(*values)]
        else:
            simulation_sets = simu_params

        df_simus = pd.DataFrame()
        for uid, params in enumerate(simu_params):
            new_simu: simulation.Simu = simulation.Simu(params, uid)
            for setting, value in self._protocol.__dict__.items():
                new_simu.protocol.__dict__[setting] = value

            new_simu.set_genome(self._genome)
            new_simu.set_donors(self._donors)
            new_simu.build_dirs(self._dirs)
            new_simu.set_filaments([copy.deepcopy(f) for f in self._filaments])

            self._simulations.append(new_simu)
            df_simus: pd.DataFrame = pd.concat(
                (df_simus, pd.DataFrame({"simu_ID": [new_simu.uid], **params})), ignore_index=True)

        df_simus.to_csv(os.path.join(self._dirs['batch'], "parameters_space.tsv"), sep='\t', index=False)

    def run(self):
        """
        Run all simulations in the batch, then generate post-process plots for each one.

        Returns
        -------
        None

        Notes
        -----
        The simulations can be run in parallel if the protocol's cpu attribute is set to more than 1.
        After all simulations have finished running, post-process plots are generated for each one.
        """
        print("CPU Count : ", self._protocol.cpu)
        if self._protocol.cpu > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=self._protocol.cpu) as executor:
                executor.map(run_simulation, self._simulations)
        else:
            for sim in self._simulations:
                sim.run()

        print(f"\n{datetime.now().strftime('%Y-%m-%d--%H:%M:%S')}")
        print("--- DONE ---")
