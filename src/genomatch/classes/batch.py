import os
import shutil
import itertools
import traceback
import numpy as np
import pandas as pd
from mpi4py import MPI
from os.path import join
from datetime import datetime
from numpy.lib.npyio import NpzFile

import genomatch.common.utils as utils
import genomatch.common.log as log
import genomatch.classes.simulation as sm
import genomatch.classes.genome as gn
import genomatch.classes.donor as dn
import genomatch.classes.filament as fl
import genomatch.classes.protocol as pt

logger = log.logger

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()

WORK_REQUEST = 100
WORK = 200
TERMINATE = 300
ERROR = 400

def one_simulation(simu: sm.Simu):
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



        if RANK == 0:
            self._read_config(**dict(
                config_path=config_path,
                genome_path=genome_path,
                kmerus_path=kmerus_path,
                outdir_path=outdir_path,
            ))

        # Broadcast shared data to all processes
        self.uid = COMM.bcast(self.uid, root=0)
        self.dirs = COMM.bcast(self.dirs, root=0)
        self.simulations = COMM.bcast(self.simulations, root=0)
        self.protocol = COMM.bcast(self.protocol, root=0)
        self.genome = COMM.bcast(self.genome, root=0)
        self.donors = COMM.bcast(self.donors, root=0)
        self.filaments = COMM.bcast(self.filaments, root=0)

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

    def _read_config(self, **kwargs):

        """
        Batch parameters
        """

        config_path = kwargs.get('config_path', "")
        genome_path = kwargs.get('genome_path', "")
        kmerus_path = kwargs.get('kmerus_path', "")
        outdir_path = kwargs.get('outdir_path', "")

        if not os.path.exists(config_path):
            raise ValueError(f"Please specify a valid configuration file.")

        if not config_path.endswith('.yaml'):
            raise ValueError(f"Please specify a valid YAML configuration file.")

        config = utils.read_yaml(config_path)
        batch = config["batch"]
        name = batch["name"]

        batch_params = batch["params"]
        self.protocol.build(**batch_params)
        barcode = self.protocol.make_barcode()
        self.uid = name + "-" + barcode
        self._build_dirs(outdir_path)

        copy_config_path = os.path.join(self.dirs['batch'], "config.yaml")
        shutil.copyfile(config_path, copy_config_path)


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
                (df_simus, pd.DataFrame({"uid": [new_simu.barcode], **params})), ignore_index=True
            ).sort_values(by="uid", ascending=True).reset_index(drop=True)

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

        if RANK == 0:
            logger.info(f"{datetime.now().strftime('%Y-%m-%d-%H:%M:%S')}")
            logger.info(f"Number of simulations : {len(self.simulations)}")
            logger.info(f"Number of MPI process : {SIZE}")
            logger.info(f"Number of cells per simu : {self.protocol.n_cells}")
            logger.info(f"Number of timepoints per simu : {self.protocol.n_timepoints}\n")

        n_simu = len(self.simulations)
        status = MPI.Status()

        if SIZE == 1:
            # Single-process mode (no MPI distribution)
            for sim in self.simulations:
                one_simulation(sim)

        else:
            if RANK == 0:
                logger.info(f"Process {RANK} is the MASTER")
                # ----------------------------------------------------
                # MASTER process: responsible for distributing the work
                # ----------------------------------------------------
                task_list = list(range(n_simu))
                num_workers = SIZE - 1
                closed_workers = 0

                while closed_workers < num_workers:
                    # The master receives a message from any worker
                    data = COMM.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
                    source = status.Get_source()
                    tag = status.Get_tag()

                    if tag == WORK_REQUEST:
                        # A worker is requesting work
                        if task_list:
                            # Pop one cell index from the task list
                            next_task = task_list.pop(0)
                            COMM.send(next_task, dest=source, tag=WORK)
                        else:
                            # No more tasks left: instruct the worker to terminate
                            COMM.send(None, dest=source, tag=TERMINATE)

                    elif tag == TERMINATE:
                        # A worker has finished and is shutting down
                        closed_workers += 1

                    elif tag == ERROR:
                        # A worker encountered an exception
                        logger.error(f"[MASTER] Worker {source} crashed with traceback:\n{data}")

            else:
                # --------------------------------------------------
                # WORKER processes: request and process work in a loop
                # --------------------------------------------------
                while True:
                    try:
                        # Request work from the master
                        COMM.send(None, dest=0, tag=WORK_REQUEST)
                        task = COMM.recv(source=0, tag=MPI.ANY_TAG, status=status)
                        tag = status.Get_tag()

                        if tag == WORK:
                            # Process the task
                            one_simulation(self.simulations[task])
                        elif tag == TERMINATE:
                            # No more work left: terminate
                            COMM.send(None, dest=0, tag=TERMINATE)
                            break

                    except Exception:
                        # Catch any exception and send it back to the master
                        error = traceback.format_exc()
                        COMM.send(error, dest=0, tag=ERROR)

        # Optional: synchronize all ranks here, if desired
        COMM.Barrier()

        if RANK == 0:
            logger.info(f"\n{datetime.now().strftime('%Y-%m-%d--%H:%M:%S')}")
            logger.info("--- DONE ---")
