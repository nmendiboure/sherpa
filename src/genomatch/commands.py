import os
import copy
import yaml
import shutil
import cProfile
import itertools
import traceback
import numpy as np
from mpi4py import MPI
from datetime import datetime
from docopt import docopt
from numpy.lib.npyio import NpzFile

import genomatch.kmerization as km
import genomatch.common.log as log
import genomatch.aggregate as ag
import genomatch.classes.simulation as sm
import genomatch.classes.genome as ge
import genomatch.classes.filament as fl

logger = log.logger


# MPI
COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()

WORK_REQUEST = 1
WORK = 2
TERMINATE = 3
ERROR = 4


def check_if_exists(path: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")


def create_dataset(data: dict) -> list[dict]:
    list_datasets: list[dict] = []
    params = data["parameters"]
    list_params = {k: v for k, v in params.items() if isinstance(v, list)}
    fixed_params = {k: v for k, v in params.items() if not isinstance(v, list)}
    if list_params:
        # Check if the YAML file contains instruction for multiple parameters sets
        param_combinations = list(itertools.product(*list_params.values()))
        param_keys = list(list_params.keys())

        for i, combo in enumerate(param_combinations):
            new_params = fixed_params.copy()
            new_params.update(dict(zip(param_keys, combo)))
            new_data = data.copy()
            new_data["parameters"] = new_params
            list_datasets.append(new_data)
    else:
        list_datasets.append(data)

    return list_datasets


class AbstractCommand:
    """Base class for the commands"""

    def __init__(self, command_args, global_args):
        """
        Initialize the commands.

        :param command_args: arguments of the command
        :param global_args: arguments of the program
        """
        self.args = docopt(self.__doc__, argv=command_args)
        self.global_args = global_args

    def execute(self):
        """Execute the commands"""
        raise NotImplementedError

class Aggregate(AbstractCommand):
    """
    TODO : description of aggregate command

    Usage:
        aggregate -b BATCH -s SIMUS_DIR... [-c CONVOLUTIONS...] [-L] [-f FORMAT] [-p PLOTS...]

    Arguments:
        -b BATCH_DIR, --batch BATCH_DIR                     Path to the batch directory

        -s SIMUS_DIR, --simus SIMUS_DIR                     Path to the simu(s) directory

    Options:

        -c CONVOLUTIONS, --convolutions CONVOLUTIONS        Convolution sizes for DLC aggregated plots
                                                            [default: None]

        -L, --log                                           Log scale for the heatmap plots [default: True]

        -f FORMAT, --format FORMAT                          Format of the plots [default: png]

        -p PLOTS, --plots PLOTS                              List of plots to generate
                                                            [default: dlc_aggregated, bins_contacts_aggregated,
                                                            bins_contacts_dloops_aggregated]
    """

    def execute(self):
        # TODO : rewrite this function
        # if self.args["--batch"] is None:
        #     raise ValueError("Batch directory is required for aggregation.")
        #
        # if self.args["--simus"] is None:
        #     raise ValueError("Simulations directory is required for aggregation.")
        # else:
        #     if len(self.args["--simus"]) == 1:
        #         self.args["--simus"] = self.args["--simus"][0]
        #
        # if self.args["--convolutions"] is not None:
        #     convolutions = [int(c) for c in self.args["--convolutions"]]
        # else:
        #     convolutions = None
        #
        # if self.args["--plots"] is not None:
        #     plots = self.args["--plots"]
        # else:
        #     plots = ["dlc_aggregated", "bins_contacts_aggregated", "bins_contacts_dloops_aggregated"]
        #
        # ag.main(
        #     batch_dir=self.args["--batch"],
        #     simulations=self.args["--simus"],
        #     filaments="all",
        #     format_=self.args["--format"],
        #     convolutions=convolutions,
        #     log=self.args["--log"],
        #     plots=plots
        # )
        pass

class Compress(AbstractCommand):
    # TODO : description of compress command
    pass


class Kmerize(AbstractCommand):
    """
    Create an Index for each possible k-mer.
    Example 8-mer : 4**8 = 65536 possible sequences.
    For each of them, we reference where they appear in the genome,
    on both forward and reverse strands.
    We record the positions, the number of occurrences and rebin the postions
    in a fixed size bin.

    Usage:
        kmerize -b BINNING -s SPARSE -g GENOME -f FRAGS -k KSIZE -o OUTPUT [-F]  [-P]

    Arguments:
        -b BINNING, --binning BINNING               Rebin the Hi-C sparse matrix.
                                                    Need to specify a unit among those bp|kb|Mb
                                                    [default: 20kb]

        -f FRAGS, --frags FRAGS                     Path to the fragments file (frags.txt) rebinned
                                                    Generated with the hicstuff rebin command

        -g GENOME, --genome GENOME                  Path to the genome file

        -k KSIZE, --ksize KSIZE                     Size of the k-mer [default: 8]

        -o OUTPUT, --output OUTPUT                  Path to the output file

        -s SPARSE, --sparse SPARSE                  Path to the sparse binned matrix file (hicstuff graal output, .txt)
                                                    Generated with the hicstuff rebin command

    Options:
        -F, --force                                 Force the overwrite of the output file [default: False]

        -P, --plot                                  Plot the distribution of the k-mers [default: False]


    """

    def execute(self):
        km.kmerize(
            genome_path=self.args["--genome"],
            sparse_binned_path=self.args["--sparse"],
            fragments_binned_path=self.args["--frags"],
            ksize=int(self.args["--ksize"]),
            force=self.args["--force"],
            binning=self.args["--binning"],
            plot=self.args["--plot"],
            output_dir=self.args["--output"],
        )

class Profile(AbstractCommand):
    """
    Profile one simulation.

    Usage:
        profile -f FASTA -k KMERUS -o OUTPUT -y YAML

    Arguments:
        -f FASTA, --fasta FASTA                 Path to the genome fasta file

        -k KMERUS, --kmerus KMERUS              Path to the kmerus file

        -o OUTDIR, --outdir OUTDIR              Path to the output directory

        -y YAML, --yaml YAML                    Path to YAML configuration input file.
    """

    def execute(self):
        now = datetime.now()
        current_time = now.strftime("%Y-%m-%d")
        logger.info("START PROFILING")
        _PROFILER = cProfile.Profile()
        _PROFILER.enable()

        path_to_yaml = self.args["--yaml"]
        path_to_fasta = self.args["--fasta"]
        path_to_kmerus = self.args["--kmerus"]
        path_to_outdir = self.args["--outdir"]

        check_if_exists(path_to_yaml)
        check_if_exists(path_to_fasta)
        check_if_exists(path_to_kmerus)
        check_if_exists(path_to_outdir)

        path_to_outdir = os.path.join(path_to_outdir, f"PROFILER-{current_time}")
        os.makedirs(path_to_outdir, exist_ok=True)
        shutil.copy(path_to_yaml, path_to_outdir)

        _DATA = yaml.safe_load(open(path_to_yaml))

        binning = _DATA["parameters"]["binsize"]
        ksize = _DATA["parameters"]["ksize"]

        kmerus: NpzFile = np.load(path_to_kmerus, allow_pickle=True)
        hicmap: np.array(float) = kmerus['hic']
        genome: ge.Genome = ge.Genome(path_to_fasta, binning)

        # creating filament
        flt_conf = _DATA["filament"]
        flt_name, flt_sequence = flt_conf["name"], flt_conf["sequence"]
        dsb_chr, dsb_pos = flt_conf["dsb_pos"].split(":")
        dsb_bin = dsb_chr + ":" + str(int(dsb_pos) // binning * binning)
        dsb_bin_idx = genome.bins_to_idx[dsb_bin]

        filament: fl.Filament = fl.Filament(name=flt_name, sequence=flt_sequence, ksize=ksize)
        filament.set_kmers(kmerus)
        filament.set_4c_profile(dsb_bin_idx=dsb_bin_idx, hicmat=hicmap)
        logger.info(f"ssDNA Rad51 filament {filament.name} of size {filament.size} created")

        my_simu: sm.Simu = sm.Simu(
            cell_id=0,
            dataset=_DATA,
            genome=genome,
            filament=copy.deepcopy(filament),
            outdir=path_to_outdir,
        )
        my_simu.run()

        _PROFILER.disable()
        _PROFILER.dump_stats(os.path.join(path_to_outdir, "profiler.stats"))
        logger.info("END PROFILING")


class Run(AbstractCommand):
    """
    Run the main homology search process simulation using the k-mers index generated.
    Single core and original version.

    Usage:
        run  -f FASTA -k KMERUS -o OUTPUT -y YAML

    Arguments:

        -f FASTA, --fasta FASTA                 Path to the genome fasta file

        -k KMERUS, --kmerus KMERUS              Path to the kmerus file

        -o OUTDIR, --outdir OUTDIR              Path to the output directory

        -y YAML, --yaml YAML                    Path to YAML configuration input file.

    """

    def execute(self):
        now = datetime.now()
        current_time = now.strftime("%Y-%m-%d")

        path_to_yaml = self.args["--yaml"]
        path_to_fasta = self.args["--fasta"]
        path_to_kmerus = self.args["--kmerus"]
        path_to_outdir = self.args["--outdir"]

        check_if_exists(path_to_yaml)
        check_if_exists(path_to_fasta)
        check_if_exists(path_to_kmerus)
        check_if_exists(path_to_outdir)

        path_to_outdir = os.path.join(path_to_outdir, current_time)
        os.makedirs(path_to_outdir, exist_ok=True)
        shutil.copy(path_to_yaml, path_to_outdir)

        _DATA = yaml.safe_load(open(path_to_yaml))

        list_datasets: list[dict] = create_dataset(_DATA)
        n_cells = _DATA["parameters"]["n_cells"]
        n_cells_to_plot = _DATA["plotting"]["n_traj"]
        binning = _DATA["parameters"]["binsize"]
        ksize = _DATA["parameters"]["ksize"]

        kmerus: NpzFile = np.load(path_to_kmerus, allow_pickle=True)
        hicmap: np.array(float) = kmerus['hic']
        genome: ge.Genome = ge.Genome(path_to_fasta, binning)

        # creating filament
        flt_conf = _DATA["filament"]
        flt_name, flt_sequence = flt_conf["name"], flt_conf["sequence"]
        dsb_chr, dsb_pos = flt_conf["dsb_pos"].split(":")
        dsb_bin = dsb_chr + ":" + str(int(dsb_pos) // binning * binning)
        dsb_bin_idx = genome.bins_to_idx[dsb_bin]

        filament: fl.Filament = fl.Filament(name=flt_name, sequence=flt_sequence, ksize=ksize)
        filament.set_kmers(kmerus)
        filament.set_4c_profile(dsb_bin_idx=dsb_bin_idx, hicmat=hicmap)
        path_to_scatter_kmers_distrib = os.path.join(path_to_outdir, f"{filament.name}_kmers_distribution.png")
        if not os.path.exists(path_to_scatter_kmers_distrib):
            filament.scatter_plot_kmers_distribution(path_to_scatter_kmers_distrib)
        logger.info(f"ssDNA Rad51 filament {filament.name} of size {filament.size} created")
        logger.info("N replicates : %s", n_cells)

        if n_cells_to_plot > n_cells:
            n_cells_to_plot = n_cells
        cells_to_plots = np.random.choice(n_cells, n_cells_to_plot, replace=False)

        for ii_d, dataset in enumerate(list_datasets):
            for cell in range(n_cells):
                plot_cell = cell in cells_to_plots
                my_simu: sm.Simu = sm.Simu(
                    cell_id=cell, dataset=dataset, genome=genome, filament=filament,
                    outdir=path_to_outdir, make_plot=plot_cell
                )
                my_simu.run()




class Runmpi(AbstractCommand):
    """
    Run the simulations with MPI on the number of cells.
    Multiprocessing using core only (MPI version).

    Usage:
        runmpi  -f FASTA -k KMERUS -o OUTPUT -y YAML

    Arguments:

        -f FASTA, --fasta FASTA                 Path to the genome fasta file

        -k KMERUS, --kmerus KMERUS              Path to the kmerus file

        -o OUTDIR, --outdir OUTDIR              Path to the output directory

        -y YAML, --yaml YAML                    Path to YAML configuration input file.

    """


    def execute(self):
        if RANK == 0:
            now = datetime.now()
            current_time = now.strftime("%Y-%m-%d")

            path_to_yaml = self.args["--yaml"]
            path_to_fasta = self.args["--fasta"]
            path_to_kmerus = self.args["--kmerus"]
            path_to_outdir = self.args["--outdir"]

            check_if_exists(path_to_yaml)
            check_if_exists(path_to_fasta)
            check_if_exists(path_to_kmerus)
            check_if_exists(path_to_outdir)

            path_to_outdir = os.path.join(path_to_outdir, current_time)
            os.makedirs(path_to_outdir, exist_ok=True)
            shutil.copy(path_to_yaml, path_to_outdir)

            _DATA = yaml.safe_load(open(path_to_yaml))

            list_datasets: list[dict] = create_dataset(_DATA)
            n_cells = _DATA["parameters"]["n_cells"]
            n_cells_to_plot = _DATA["plotting"]["n_traj"]
            binning = _DATA["parameters"]["binsize"]
            ksize = _DATA["parameters"]["ksize"]

            kmerus: NpzFile = np.load(path_to_kmerus, allow_pickle=True)
            hicmap: np.array(float) = kmerus['hic']
            genome: ge.Genome = ge.Genome(path_to_fasta, binning)

            # creating filament
            flt_conf = _DATA["filament"]
            flt_name, flt_sequence = flt_conf["name"], flt_conf["sequence"]
            dsb_chr, dsb_pos = flt_conf["dsb_pos"].split(":")
            dsb_bin = dsb_chr + ":" + str(int(dsb_pos) // binning * binning)
            dsb_bin_idx = genome.bins_to_idx[dsb_bin]

            filament: fl.Filament = fl.Filament(name=flt_name, sequence=flt_sequence, ksize=ksize)
            filament.set_kmers(kmerus)
            filament.set_4c_profile(dsb_bin_idx=dsb_bin_idx, hicmat=hicmap)
            path_to_scatter_kmers_distrib = os.path.join(path_to_outdir, f"{filament.name}_kmers_distribution.png")
            if not os.path.exists(path_to_scatter_kmers_distrib):
                filament.scatter_plot_kmers_distribution(path_to_scatter_kmers_distrib)
            logger.info(f"ssDNA Rad51 filament {filament.name} of size {filament.size} created")
            logger.info("N replicates : %s", n_cells)

            if n_cells_to_plot > n_cells:
                n_cells_to_plot = n_cells
            cells_to_plots = np.random.choice(n_cells, n_cells_to_plot, replace=False)

        else:
            list_datasets = []
            n_cells = 0
            cells_to_plots = []
            genome = ge.Genome.default()
            filament = fl.Filament.default()
            path_to_outdir = ""

        list_datasets = COMM.bcast(list_datasets, root=0)
        n_cells = COMM.bcast(n_cells, root=0)
        cells_to_plots = COMM.bcast(cells_to_plots, root=0)
        genome = COMM.bcast(genome, root=0)
        filament = COMM.bcast(filament, root=0)
        path_to_outdir = COMM.bcast(path_to_outdir, root=0)

        for ii_d, dataset in enumerate(list_datasets):
            # ----------------------------------------------------
            # PARALLELIZE with MPI on the number of cells
            # ----------------------------------------------------

            status = MPI.Status()
            if RANK == 0:
                # ----------------------------------------------------
                # MASTER process: responsible for distributing the work
                # ----------------------------------------------------
                task_list = list(range(n_cells))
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
                        # Send a WORK_REQUEST to the master
                        COMM.send(None, dest=0, tag=WORK_REQUEST)
                        # Receive either a WORK assignment or a TERMINATE command
                        task = COMM.recv(source=0, tag=MPI.ANY_TAG, status=status)
                        tag = status.Get_tag()

                        if tag == WORK:
                            # We received a cell index to process
                            cell = task
                            plot_cell = cell in cells_to_plots
                            my_simu: sm.Simu = sm.Simu(
                                cell_id=cell, dataset=dataset, genome=genome, filament=filament,
                                outdir=path_to_outdir, make_plot=plot_cell
                            )
                            my_simu.run()

                        elif tag == TERMINATE:
                            # The master signals that there's no more work
                            COMM.send(None, dest=0, tag=TERMINATE)
                            break

                    except Exception:
                        # Catch any other errors (MPI issues, etc.) and inform the master
                        full_trace = (
                            f"worker {RANK} crashed with traceback:"
                            f"\n{traceback.format_exc()}"
                        )

                        full_trace = traceback.format_exc()
                        COMM.send(full_trace, dest=0, tag=ERROR)
                        break

            COMM.Barrier()

