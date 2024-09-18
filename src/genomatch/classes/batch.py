import os
import sys
from os.path import join
import numpy as np
import pandas as pd
from numpy.lib.npyio import NpzFile
import itertools
from datetime import datetime
from mpi4py import MPI

import genomatch.common.utils as utils
import genomatch.common.log as log

import genomatch.classes.simulation as sm
import genomatch.classes.genome as gn
import genomatch.classes.donor as dn
import genomatch.classes.filament as fl
import genomatch.classes.protocol as pt


logger = log.logger


def run_simulation(simu: sm.Simu):
    simu.run()


class Batch(object):

    def __init__(
            self,
            config_path: str,
            genome_path: str = "",
            kmerus_path: str = "",
            outdir_path: str = ""
    ):

        self.uid = ""
        self.simulations: list[sm.Simu] = []
        self.filaments: list[fl.Filament] = []
        self.genome: gn.Genome = gn.Genome(name='')
        self.donors: list[dn.Donor] = []
        self.dirs: dict = {}
        self.protocol: pt.GlobalProtocol = pt.GlobalProtocol()

        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()

        if rank == 0:
            self._read_config(**dict(
                config_path=config_path,
                genome_path=genome_path,
                kmerus_path=kmerus_path,
                outdir_path=outdir_path,
            ))

        # Broadcast shared data to all processes
        self.uid = comm.bcast(self.uid, root=0)
        self.dirs = comm.bcast(self.dirs, root=0)
        self.simulations = comm.bcast(self.simulations, root=0)
        self.protocol = comm.bcast(self.protocol, root=0)
        self.genome = comm.bcast(self.genome, root=0)
        self.donors = comm.bcast(self.donors, root=0)
        self.filaments = comm.bcast(self.filaments, root=0)

    def make_logfile(self, level: int):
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

        logfile_path = os.path.join(self.dirs['batch'], "logfile.txt")

        if level == 0:
            with open(logfile_path, "w") as logfile:
                logfile.write('BATCH PARAMETERS : \n')
                logfile.write('seed : ' + str(self.protocol.seed) + '\n')
                logfile.write('timepoints : ' + str(self.protocol.n_timepoints) + '\n')
                logfile.write('nb cells : ' + str(self.protocol.n_cells) + '\n')
                logfile.write('crosslink density : ' + str(self.protocol.crosslink_density) + '\n')
                logfile.write('binning size : ' + str(self.protocol.binsize) + '\n')
                logfile.write('microhomologfileies length : ' + str(self.protocol.ksize) + '\n')
                logfile.write('\n')

        elif level == 1:
            with open(logfile_path, "a") as logfile:
                logfile.write('GENOME \n')
                logfile.write(f"{self.genome.name}" '\n')
                if self.genome.description != "":
                    logfile.write(f"{self.genome.description}" '\n')
                logfile.write('\n')

        elif level == 2:
            with open(logfile_path, "a") as logfile:
                logfile.write('EXPECTED DONOR(S) : \n')
                for don in self.donors:
                    logfile.write(f"Donor {don.name}  located on chr {don.chr} on {don.strand} "
                                  f"from {don.positions[0]} to {don.positions[-1]} \n")
                logfile.write("\n")

        elif level == 3:
            with open(logfile_path, "a") as logfile:
                logfile.write('NUCLEO PROTEIN FILAMENT(S) : \n')
                for fil in self.filaments:
                    logfile.write(f"Filament {fil.name} of length {fil.size} bp \n")
                logfile.write("\n")

    def _build_dirs(self, outdir: str):
        """
        Build the directory structure for the batch and its simulations.

        Parameters
        ----------
        outdir : str
            Output basedir directory.

        Returns
        -------
        None
        """

        if outdir == "":
            raise ValueError(f"Please specify a valid output directory.")

        self.dirs['outputs'] = outdir
        self.dirs['batch'] = join(outdir, self.uid)
        os.makedirs(self.dirs['batch'], exist_ok=True)
        self.make_logfile(0)

    def _read_config(self, **kwargs):

        """
        Batch parameters
        """

        config_path = kwargs.get('config_path', "")
        genome_path = kwargs.get('genome_path', "")
        kmerus_path = kwargs.get('kmerus_path', "")
        outdir_path = kwargs.get('outdir_path', "")

        if not os.path.exists(config_path):
            logger.error(f"Impossible to find the configuration file '{config_path}'.")
            sys.exit(1)

        if not config_path.endswith('.yaml'):
            logger.error(f"Please provide a valid configuration file in yaml format.")
            sys.exit(1)

        config = utils.read_yaml(config_path)
        batch = config["batch"]
        if utils.is_debug():
            self.uid = f"{batch['name']}_DEBUG_{datetime.now().strftime('%d-%m-%Y')}"
        elif batch["params"]["profiler"]:
            self.uid = f"{batch['name']}_PROFILER_{datetime.now().strftime('%d-%m-%Y')}"
        else:
            self.uid = batch["name"] + "_" + datetime.now().strftime('%d-%m-%Y_%H-%M-%S')

        batch_params = batch["params"]
        self.protocol.build(**batch_params)
        self._build_dirs(outdir_path)

        """
        Genome parameters
        """
        genome_name = config["genome"]["name"]
        genome_desc = config["genome"]["description"]

        if genome_path == "" or not os.path.exists(genome_path):
            raise ValueError(f"Please specify a valid genome file.")

        if not os.path.exists(genome_path):
            raise ValueError(f"file '{genome_path}' does not exist.")

        my_genome: gn.Genome = gn.Genome(name=genome_name, description=genome_desc, binsize=self.protocol.binsize)
        my_genome.read_fasta(genome_path)
        my_genome.split_chr_in_bins()
        logger.info(f"Successful creation of {my_genome.name} genome")
        self.genome = my_genome
        self.make_logfile(1)

        """
        Donor(s) parameters
        """
        donors = config["donors"]
        for d in donors:
            new_donor: dn.Donor = dn.Donor.default()
            new_donor.name = d["name"]
            new_donor.chr = d["chr"]
            new_donor.strand = d["strand"]
            new_donor.start = d["start"]
            new_donor.end = d["end"]
            new_donor.set_positions(
                bin_size=self.protocol.binsize, genome=self.genome, k_size=self.protocol.ksize)
            self.donors.append(new_donor)
            self.make_logfile(2)

        """
        Kmerus parameters
        """

        if kmerus_path == "" or not os.path.exists(kmerus_path):
            raise ValueError(f"Please specify a valid kmerus file.")

        if not os.path.exists(kmerus_path):
            raise ValueError(f"file '{kmerus_path}' does not exist.")

        kmerus: NpzFile = np.load(kmerus_path)
        hicmap: np.array(float) = kmerus['hic']

        """
        Filament(s) parameters
        """

        filaments = config["filaments"]
        for f in filaments:
            new_filament: fl.Filament = fl.Filament.default()
            new_filament.name = f["name"]
            new_filament.set_sequence(f["sequence"])
            new_filament.set_kmers(kmerus)
            new_filament.scatter_plot_kmers_distribution(self.dirs['batch'])
            self.filaments.append(new_filament)
        self.make_logfile(3)

        """
        Simulation(s) parameters
        """
        simconf = config["simulations"]
        simmode: str = simconf["mode"]
        if simmode not in ["combinatorial", "individual"]:
            raise ValueError("Invalid simulation configuration")

        simparams = simconf["params"]
        utils.check_simulation_mode(simparams, simmode)

        if simmode == "combinatorial":
            simparams = simparams[0]
            # Combinatorial mode
            keys = list(simparams .keys())
            values = list(simparams .values())
            simulation_sets = [dict(zip(keys, combo)) for combo in itertools.product(*values)]
        else:
            # No combination mode
            simulation_sets = simparams

        df_simus = pd.DataFrame()
        for uid, params in enumerate(simulation_sets):
            new_simu: sm.Simu = sm.Simu(params)
            for setting, value in self.protocol.__dict__.items():
                new_simu.protocol.__dict__[setting] = value

            new_simu.set_genome(self.genome)
            new_simu.set_donors(self.donors)
            new_simu.set_filaments(self.filaments)
            new_simu.dirs = self.dirs.copy()
            new_simu.hicmap = hicmap

            self.simulations.append(new_simu)
            df_simus: pd.DataFrame = pd.concat(
                (df_simus, pd.DataFrame({"simu_name": [new_simu.barcode], **params})), ignore_index=True)

        df_simus.to_csv(os.path.join(self.dirs['batch'], "parameters_space.tsv"), sep='\t', index=False)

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

        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()

        if rank == 0:
            logger.info(f"\n{datetime.now().strftime('%Y-%m-%d--%H:%M:%S')}")
            logger.info(f"Number of simulations : {len(self.simulations)}")
            logger.info(f"Number of MPI processes : {size}")
            logger.info(f"Number of cells per simu : {self.protocol.n_cells}")
            logger.info(f"Number of timepoints per simu : {self.protocol.n_timepoints}")

        for sim in self.simulations:
            sim.run()

        if rank == 0:
            logger.info(f"\n{datetime.now().strftime('%Y-%m-%d--%H:%M:%S')}")
            logger.info("--- DONE ---")
