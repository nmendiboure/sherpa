"""Command line interface for the genomatch package"""

import copy
import cProfile
import hashlib
import itertools
import os
import re
import shutil
import tarfile
import traceback
from datetime import datetime

import numpy as np
import pandas as pd
from docopt import docopt
from mpi4py import MPI
from numpy.lib.npyio import NpzFile

import genomatch.aggregate as ag
import genomatch.classes.filament as fl
import genomatch.classes.genome as ge
import genomatch.classes.simulation as sm
import genomatch.common.log as log
import genomatch.kmerization as km
import yaml

logger = log.logger


# MPI
COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()

WORK_REQUEST = 1
WORK = 2
TERMINATE = 3
ERROR = 4


def compress(folder: str, rm: bool = False):
    """Compress the outputs of the simulation into tar.gz file so that it can be easily shared or archived"""

    with tarfile.open(folder + ".tar.gz", "w:gz") as ts_tar:
        ts_tar.add(folder, arcname="")

    if rm:
        shutil.rmtree(folder)

    logger.info("Simulation %s fully compressed", os.path.basename(folder))


def get_hashuid(data: dict) -> int:
    """Generate a unique identifier for the simulation"""
    data_string = "".join([str(value) for value in data.values()])
    uid = int(hashlib.sha256(data_string.encode()).hexdigest(), 16) % 10**10
    return uid


def check_if_exists(path: str) -> None:
    """Check if the file exists"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")


def create_dataset(data: dict) -> list[dict]:
    """Create a list of datasets from the YAML file"""
    list_datasets: list[dict] = []
    params = data["parameters"]
    list_params = {k: v for k, v in params.items() if isinstance(v, list)}
    fixed_params = {k: v for k, v in params.items() if not isinstance(v, list)}
    if list_params:
        # Check if the YAML file contains instruction for multiple parameters sets
        param_combinations = list(itertools.product(*list_params.values()))
        param_keys = list(list_params.keys())

        for combo in param_combinations:
            new_params = fixed_params.copy()
            new_params.update(dict(zip(param_keys, combo)))
            new_data = data.copy()
            new_data["parameters"] = new_params
            list_datasets.append(new_data)
    else:
        list_datasets.append(data)

    return list_datasets


def prepare_simulation_data(args):
    """Common setup for Profile and Run commands"""
    now = datetime.now()
    current_time = now.strftime("%Y-%m-%d-%H-%M-%S")

    path_to_yaml = args["--yaml"]
    path_to_fasta = args["--fasta"]
    path_to_kmerus = args["--kmerus"]
    path_to_outdir = args["--outdir"]

    check_if_exists(path_to_yaml)
    check_if_exists(path_to_fasta)
    check_if_exists(path_to_kmerus)

    os.makedirs(path_to_outdir, exist_ok=True)

    path_to_outdir = os.path.join(path_to_outdir, current_time)
    os.makedirs(path_to_outdir, exist_ok=True)
    shutil.copy(path_to_yaml, path_to_outdir)

    with open(path_to_yaml, encoding="utf-8") as yaml_file:
        yaml_data = yaml.safe_load(yaml_file)

    binning = yaml_data["parameters"]["binsize"]
    ksize = yaml_data["parameters"]["ksize"]

    kmerus: NpzFile = np.load(path_to_kmerus, allow_pickle=True)
    hicmap: np.array(float) = kmerus["hic"]  # type: ignore
    genome: ge.Genome = ge.Genome(path_to_fasta, binning)

    # Creating filament
    flt_conf = yaml_data["filament"]
    flt_name, flt_sequence = flt_conf["name"], flt_conf["sequence"]
    dsb_chr, dsb_pos = flt_conf["dsb_pos"].split(":")
    dsb_bin = dsb_chr + ":" + str(int(dsb_pos) // binning * binning)
    dsb_bin_idx = genome.bins_to_idx[dsb_bin]

    filament: fl.Filament = fl.Filament(
        name=flt_name, sequence=flt_sequence, ksize=ksize
    )
    filament.set_kmers(kmerus)

    filament.set_dsb(dsb_bin_idx=dsb_bin_idx, hicmat=hicmap)
    logger.info(
        "ssDNA Rad51 filament %s of size %s created", filament.name, filament.size
    )
    return yaml_data, genome, filament, path_to_outdir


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
    Usage:
        aggregate -s SIMU_DIR [-c CONVOLUTIONS...] [-f FORMAT] [-p PLOTS...] [-F]

    Arguments:
        -s SIMU_DIR, --simu SIMU_DIR                        Path to the simu directory

    Options:

        -c CONVOLUTIONS, --convolutions CONVOLUTIONS        Convolution sizes for DLC aggregated plots
                                                            [default: None]

        -f FORMAT, --format FORMAT                          Format of the plots [default: png]

        -F, --force                                         Force the overwrite of the output file [default: False]

        -p PLOTS, --plots PLOTS                             List of plots to generate [default: None]
                                                            options :
                                                                -   dlc_aggregated
                                                                -   bins_contacts_aggregated
                                                                -   bins_contacts_dloops_aggregated
    """

    def execute(self):
        if RANK == 0:
            if not os.path.exists(self.args["--simu"]):
                raise FileNotFoundError(f"Directory not found: {self.args['--simu']}")
            simu = self.args["--simu"]

            if self.args["--convolutions"] is not None:
                convolutions = [int(c) for c in self.args["--convolutions"]]
            else:
                convolutions = [0]

            if self.args["--plots"] is not None:
                plots_list = self.args["--plots"]
            else:
                plots_list = []

            format_ = self.args["--format"]
            force = self.args["--force"]
        else:
            simu, convolutions, plots_list, format_, force = [None] * 5

        simu = COMM.bcast(simu, root=0)
        convolutions = COMM.bcast(convolutions, root=0)
        plots_list = COMM.bcast(plots_list, root=0)
        format_ = COMM.bcast(format_, root=0)
        force = COMM.bcast(force, root=0)

        ag.main(
            simu_dir=simu,
            plots_list=plots_list,
            convolutions=convolutions,
            plot_format=format_,
            force=force,
        )


class Compress(AbstractCommand):
    """
    Compress the outputs of the simulation into tar.gz file so that it can be easily shared or archived

    Usage:
        compress -s SIMU_DIR [-r]

    Arguments:
        -s SIMU_DIR, --simu SIMU_DIR                        Path to the simu directory

    Options:
        -r, --remove                                        Remove the uncompressed files [default: False]
    """

    def execute(self):
        simu_dir = self.args["--simu"]
        rm = self.args["--remove"]
        if not os.path.exists(simu_dir):
            raise FileNotFoundError(f"Directory not found: {simu_dir}")
        compress(folder=simu_dir, rm=rm)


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
        logger.info("START PROFILING")
        profiler_status = cProfile.Profile()
        profiler_status.enable()

        yaml_data, genome, filament, path_to_outdir = prepare_simulation_data(
            self.args
        )
        uid = get_hashuid(data=yaml_data["parameters"])
        simulation_dir = os.path.join(path_to_outdir, f"{uid}")
        data_dirs: dict[str, str] = {
            "simu": simulation_dir,
            "records": os.path.join(simulation_dir, "records"),
            "trajs": os.path.join(simulation_dir, "records", "trajectories"),
            "stats": os.path.join(simulation_dir, "records", "statistics"),
            "occup": os.path.join(simulation_dir, "records", "occupancy"),
            "plots": os.path.join(simulation_dir, "plots")
        }

        for _, path in data_dirs.items():
            os.makedirs(path, exist_ok=True)

        my_simu: sm.Simu = sm.Simu(
            cell_id=0,
            uid=uid,
            dataset=yaml_data,
            genome=genome,
            filament=copy.deepcopy(filament),
            directories=data_dirs,
        )
        my_simu.run()

        profiler_status.disable()
        profiler_status.dump_stats(os.path.join(path_to_outdir, "profiler.stats"))
        logger.info("END PROFILING")


class Run(AbstractCommand):
    """
    Run the simulations with MPI on the number of cells.

    Usage:
        run  -f FASTA -k KMERUS -o OUTPUT -y YAML [-A] [-C] [--keep-all-traj]

    Arguments:

        -f FASTA, --fasta FASTA                 Path to the genome fasta file

        -k KMERUS, --kmerus KMERUS              Path to the kmerus file

        -o OUTDIR, --outdir OUTDIR              Path to the output directory

        -y YAML, --yaml YAML                    Path to YAML configuration input file.

    Options:
        -A, --aggregate                         Aggregate the results of the simulation [default: True]

        -C, --compress                          Compress the outputs of the simulation [default: False]

        --keep-all-traj                         Keep all individual trajectories [default: False]
                                                if False, only the aggregated trajectory will be kept
                                                and the individual trajectories that have served for
                                                individual plots will be removed (see yaml n_traj
                                                in plotting section)
    """

    def execute(self):
        if RANK == 0:
            yaml_data, genome, filament, path_to_outdir = prepare_simulation_data(
                self.args
            )

            list_datasets = create_dataset(yaml_data)
            n_datasets = len(list_datasets)
            n_cells = yaml_data["parameters"]["n_cells"]
            n_cells_to_plot = yaml_data["plotting"]["n_traj"]
            logger.info("N datasets : %s", n_datasets)
            logger.info("N replicates per dataset : %s", n_cells)
            logger.info("N individual trajectories to plot : %s", n_cells_to_plot)
            logger.info("N processes : %s", SIZE)

            path_to_scatter_kmers_distrib = os.path.join(
                path_to_outdir, f"{filament.name}_kmers_distribution.png"
            )
            if not os.path.exists(path_to_scatter_kmers_distrib):
                filament.scatter_plot_kmers_distribution(path_to_scatter_kmers_distrib)

            if n_cells_to_plot > n_cells:
                n_cells_to_plot = n_cells
            cells_to_plots = np.random.choice(n_cells, n_cells_to_plot, replace=False)

            list_hash = []
            rows = []
            for i in range(n_datasets):
                params = list_datasets[i]["parameters"]
                uid = get_hashuid(data=params)
                list_hash.append(uid)
                row = {"uid": uid, **params}
                rows.append(row)

            df_datasets: pd.DataFrame = pd.DataFrame(rows)
            df_datasets = df_datasets.sort_values(
                by="uid", ascending=True
            ).reset_index(drop=True)
            df_datasets.to_csv(
                os.path.join(path_to_outdir, "parameters-space.tsv"),
                sep="\t",
                index=False,
            )

        else:
            (
                list_datasets,
                list_hash,
                n_cells,
                cells_to_plots,
                genome,
                filament,
                path_to_outdir,
            ) = [None] * 7

        list_datasets = COMM.bcast(list_datasets, root=0)
        list_hash = COMM.bcast(list_hash, root=0)
        n_cells = COMM.bcast(n_cells, root=0)
        cells_to_plots = COMM.bcast(cells_to_plots, root=0)
        genome = COMM.bcast(genome, root=0)
        filament = COMM.bcast(filament, root=0)
        path_to_outdir = COMM.bcast(path_to_outdir, root=0)

        for dataset, uid in zip(list_datasets, list_hash):
            if RANK == 0:
                logger.info("Simulation %s started", uid)
                simulation_dir = os.path.join(path_to_outdir, f"{uid}")
                data_dirs: dict[str, str] = {
                    "simu": simulation_dir,
                    "records": os.path.join(simulation_dir, "records"),
                    "trajs": os.path.join(simulation_dir, "records", "trajectories"),
                    "stats": os.path.join(simulation_dir, "records", "statistics"),
                    "occup": os.path.join(simulation_dir, "records", "occupancy"),
                    "plots": os.path.join(simulation_dir, "plots")
                }

                for _, path in data_dirs.items():
                    os.makedirs(path, exist_ok=True)

            else:
                data_dirs = None
            
            data_dirs = COMM.bcast(data_dirs, root=0)
            simulation_dir = data_dirs["simu"]
            trajs_dir = data_dirs["trajs"]
            
            Run.run_one_dataset(
                n_cells=n_cells,
                cells_to_plots=cells_to_plots,
                dataset=dataset,
                uid=uid,
                genome=genome,
                filament=filament,
                directories=data_dirs,
            )

            if RANK == 0:
                logger.info("Simulation %s done. %s all completed", uid, n_cells)

            if self.args["--aggregate"]:
                ag.main(
                    simu_dir=simulation_dir,
                    plots_list=[
                        "bins_contacts_aggregated",
                        "bins_contacts_dloops_aggregated",
                        "dlc_aggregated",
                    ],
                    convolutions=[0, 100, 250, 500, 1000, 2500],
                    plot_format=dataset["plotting"]["plot_format"],
                    force=True,
                )

            if RANK == 0:
                logger.info("Aggregation done for %s", uid)
                if not self.args["--keep-all-traj"]:
                    logger.info("Removing individual trajectories")
                    files = [
                        f
                        for f in os.listdir(trajs_dir)
                        if int(re.search(r"(\d+)", f).group(0)) not in cells_to_plots
                    ]
                    for f in files:
                        os.remove(os.path.join(trajs_dir, f))

                if self.args["--compress"]:
                    compress(folder=simulation_dir, rm=True)

        if RANK == 0:
            if self.args["--compress"]:
                extract_script_text = """
            #!/usr/bin/env sh
            # Extract plots compressed files (.tar.gz) in each simulation directory
            r'find . -type f -name "plots.tar.gz" -execdir sh -c \'mkdir -p ./plots && tar -xzvf {} -C ./plots\' \\;'
            """
                with open(
                    os.path.join(simulation_dir, "extract-plots.sh"),
                    "w",
                    encoding="utf-8",
                ) as extract_script:
                    extract_script.write(extract_script_text)

            logger.info("[DONE] :: %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    @staticmethod
    def run_one_dataset(
        n_cells, cells_to_plots, dataset, uid, genome, filament, directories
    ):
        """Run the simulations for one dataset (one single parameter set)."""

        if SIZE == 1:
            for cell in range(n_cells):
                plot_cell = cell in cells_to_plots
                my_simu: sm.Simu = sm.Simu(
                    cell_id=cell,
                    uid=uid,
                    dataset=dataset,
                    genome=genome,
                    filament=filament,
                    directories=directories,
                    make_plot=plot_cell,
                )
                my_simu.run()
        else:
            Run.run_with_mpi(
                n_cells, cells_to_plots, dataset, uid, genome, filament, directories
            )

    @staticmethod
    def run_with_mpi(
        n_cells, cells_to_plots, dataset, uid, genome, filament, directories
    ):
        """Run the simulations with MPI on the number of cells."""
        status = MPI.Status()
        if RANK == 0:
            task_list = list(range(n_cells))
            num_workers = SIZE - 1
            closed_workers = 0

            while closed_workers < num_workers:
                data = COMM.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
                source = status.Get_source()
                tag = status.Get_tag()

                if tag == WORK_REQUEST:
                    if task_list:
                        next_task = task_list.pop(0)
                        COMM.send(next_task, dest=source, tag=WORK)
                    else:
                        COMM.send(None, dest=source, tag=TERMINATE)

                elif tag == TERMINATE:
                    closed_workers += 1

                elif tag == ERROR:
                    logger.error(
                        "[MASTER] Worker %s crashed with traceback:\n%s", source, data
                    )

        else:
            while True:
                try:
                    COMM.send(None, dest=0, tag=WORK_REQUEST)
                    task = COMM.recv(source=0, tag=MPI.ANY_TAG, status=status)
                    tag = status.Get_tag()

                    if tag == WORK:
                        cell = task
                        plot_cell = cell in cells_to_plots
                        my_simu: sm.Simu = sm.Simu(
                            cell_id=cell,
                            uid=uid,
                            dataset=dataset,
                            genome=genome,
                            filament=filament,
                            directories=directories,
                            make_plot=plot_cell,
                        )
                        my_simu.run()
                    elif tag == TERMINATE:
                        COMM.send(None, dest=0, tag=TERMINATE)
                        break

                except (RuntimeError, ValueError, TypeError):
                    full_trace = traceback.format_exc()
                    COMM.send(full_trace, dest=0, tag=ERROR)
                    break

        COMM.Barrier()
