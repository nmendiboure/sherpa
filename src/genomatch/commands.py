"""Command line interface for the genomatch package"""

import cProfile
import copy
import itertools
import os
import re
import shutil
import traceback
from datetime import datetime

import numpy as np
import pandas as pd
import yaml
import time
from docopt import docopt
from mpi4py import MPI
from numpy.lib.npyio import NpzFile
from scipy.stats import qmc

import genomatch.aggregate as ag
import genomatch.classes.donor as dn
import genomatch.classes.filament as fl
import genomatch.classes.genome as ge
import genomatch.classes.simulation as sm
import genomatch.kmerization as km
import genomatch.utils as ut
import genomatch.analysis.pipeline as pipe

# MPI
COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()

WORK_REQUEST = 1
WORK = 2
TERMINATE = 3
ERROR = 4


def sanitize_param(k, v):
    if k in ut.DF_PARAMS.index:
        if ut.DF_PARAMS.loc[k, "type"] == "int":
            return int(v)
        elif ut.DF_PARAMS.loc[k, "type"] == "float":
            return float(v)
    return v


def create_dataset(
        data: dict,
        combinatorial: bool,
        max_n_comb: int,
        df_existing_params: pd.DataFrame = None
) -> list[dict]:

    """
    Create a list of datasets (simulation parameter sets) using either:
    - Sequential mode (1-to-1 matching of lists)
    - Full factorial grid if combinations are reasonable
    - Sobol sampling + snapping to discrete grid otherwise

    Ensures no duplicates with existing simulations using parameter hash excluding known unimportant keys.

    Parameters:
    - data: YAML input as dict
    - combinatorial: whether to use full combinations or just aligned sequences
    - max_n_comb: max number of combinations to return (if sampling)
    - df_existing_params: DataFrame of already-run parameter sets

    Returns:
    - List of dicts, each with full YAML dataset to simulate
    """

    list_datasets = []
    params = data["parameters"]

    variable_params = {k: v for k, v in params.items() if isinstance(v, list)}
    fixed_params = {k: v for k, v in params.items() if not isinstance(v, list)}

    if not variable_params:
        print("[INFO] No variable parameters found. Returning single dataset.")
        return [data]

    param_keys = list(variable_params.keys())
    param_values = list(variable_params.values())
    n_full = np.prod([len(v) for v in param_values])
    ignore_keys = {
        "n_cells",
        "seed_zero",
        "capture_every",
        "force_seed",
        "ksize",
        "binning"
    }

    print(f"[INFO] Found {len(param_keys)} variable parameters")
    print(f"[INFO] Full factorial size would be: {n_full}")

    # ----------------------------------
    # Exclusion: hash existing parameter sets (without ignore_keys)
    # ----------------------------------
    set_of_uid = set()
    if df_existing_params is not None and not df_existing_params.empty:
        print("[INFO] Excluding already-run parameter sets")

        for _, row in df_existing_params.iterrows():
            uid_dict = {
                k: sanitize_param(k, row[k])
                for k in row.index if k not in ignore_keys
            }
            uid = ut.get_unique_hashuid(uid_dict, 24)
            set_of_uid.add(uid)

        print(f"[INFO] Exclusion set built with {len(set_of_uid)} entries")

    # -------------------------------
    # [MODE 1] Sequential (1-to-1)
    # -------------------------------
    if not combinatorial:
        print("[INFO] Using sequential mode (1-to-1 match across parameter lists)")
        n_datasets = len(param_values[0])
        if not all(len(v) == n_datasets for k, v in variable_params.items() if k not in ignore_keys):
            raise ValueError("All parameter lists must have same length in sequential mode.")
        for i in range(n_datasets):
            new_params = fixed_params.copy()
            new_params.update({k: variable_params[k][i] for k in param_keys})
            new_data = data.copy()
            new_data["parameters"] = new_params
            list_datasets.append(new_data)
        print(f"[INFO] {len(list_datasets)} sequential datasets retained (after exclusion)")
        return list_datasets

    # -------------------------------
    # [MODE 2] Full factorial grid
    # -------------------------------
    if n_full <= max_n_comb:
        print("[INFO] Using full factorial grid (combinations are manageable)")
        for combo in itertools.product(*param_values):
            new_params = fixed_params.copy()
            new_params.update(dict(zip(param_keys, combo)))
            new_data = data.copy()
            new_data["parameters"] = new_params
            list_datasets.append(new_data)
        print(f"[INFO] {len(list_datasets)} factorial datasets retained (after exclusion)")
        return list_datasets

    # -------------------------------
    # [MODE 3] Sobol sampling + snapping
    # -------------------------------
    print(f"[INFO] Too many combinations ({n_full}). Switching to Sobol sampling with snapping")
    oversample = int(max_n_comb * 2.5)  # oversample by 50% to ensure enough unique points
    n_oversample = 1 << (oversample - 1).bit_length()  # round up to next power of 2

    print(f"[INFO] Generating {n_oversample} Sobol points (next power of 2 rounded from {oversample})")
    seed = data["parameters"]["seed_zero"]
    sampler = qmc.Sobol(d=len(param_keys), scramble=True, seed=seed)
    sample = sampler.random(n=n_oversample)

    # Precompute grids
    grids = {k: np.asarray(variable_params[k]) for k in param_keys}

    n_valid = 0
    n_duplicates = 0
    for row in sample:
        param_set = {}
        for i, key in enumerate(param_keys):
            grid = grids[key]
            val = row[i] * (grid.max() - grid.min()) + grid.min()
            snapped = grid[np.argmin(np.abs(grid - val))]
            param_set[key] = snapped

        full_params = fixed_params.copy()
        full_params.update(param_set)
        full_params = {k: sanitize_param(k, v) for k, v in full_params.items()}

        sub_dict = {k: v for k, v in full_params.items() if k not in ignore_keys}
        sub_uid = ut.get_unique_hashuid(sub_dict, 24)

        if sub_uid in set_of_uid:
            n_duplicates += 1
            continue

        set_of_uid.add(sub_uid)
        new_data = data.copy()
        new_data["parameters"] = full_params
        list_datasets.append(new_data)
        n_valid += 1

        if n_valid >= max_n_comb:
            break

    if n_duplicates > 0:
        print(f"[INFO] {n_duplicates} combinations were skipped.")

    if n_valid < max_n_comb:
        print(f"[WARNING] Only {n_valid} unique Sobol datasets generated (target was {max_n_comb})")

    return list_datasets



def prepare_simulation_data(args):
    """Common setup for Profile and Run commands"""
    now = datetime.now()
    current_time = now.strftime("%Y-%m-%d-%H-%M-%S")

    path_to_yaml   = args["--yaml"]
    path_to_fasta  = args["--fasta"]
    path_to_kmerus = args["--kmerus"]
    path_to_outdir = args["--outdir"]
    path_to_outdir = os.path.join(path_to_outdir, current_time)

    ut.check_if_exists(path_to_yaml)
    ut.check_if_exists(path_to_fasta)
    ut.check_if_exists(path_to_kmerus)
    os.makedirs(path_to_outdir, exist_ok=True)
    shutil.copy(path_to_yaml, path_to_outdir)

    with open(path_to_yaml, encoding="utf-8") as yaml_file:
        yaml_data = yaml.safe_load(yaml_file)

    kmerus_filename = os.path.basename(path_to_kmerus)
    match = re.search(r'_k(\d+)_([0-9]+)bp', kmerus_filename)
    ksize = int(match.group(1))
    binning = int(match.group(2))
    print("K-mer size:", ksize, flush=True)
    print("Binning size:", binning, flush=True)

    kmerus: NpzFile = np.load(path_to_kmerus, allow_pickle=True)
    hicmap: np.array(float) = kmerus["hic"]
    zero_contacts_bins: list[int] = list(np.where(np.all(hicmap == 0., axis=0))[0])

    # Creating genome
    genome: ge.Genome = ge.Genome(
        fasta_path=path_to_fasta, binsize=binning, blacklist_idx=zero_contacts_bins
    )

    # Creating filament
    flt_conf = yaml_data["filament"]
    flt_name, flt_sequence = flt_conf["name"], flt_conf["sequence"]
    dsb_chr, dsb_pos = flt_conf["dsb_pos"].split(":")
    dsb_bin = dsb_chr + ":" + str(int(dsb_pos) // binning * binning)
    dsb_bin_idx = genome.bins_to_idx[dsb_bin]

    filament: fl.Filament = fl.Filament(name=flt_name, sequence=flt_sequence, ksize=ksize)
    filament.set_kmers(kmerus)
    filament.set_dsb(dsb_bin_idx=dsb_bin_idx, hicmat=hicmap)

    # Creating donor(s)
    donors: list[dn.Donor] = []
    donors_conf: list[dict] = yaml_data["donors"]
    for d in donors_conf:
        new_donor = dn.Donor.default()
        new_donor.name = d["name"]
        new_donor.chr = d["chr"]
        new_donor.strand = d["strand"]
        new_donor.start = d["start"]
        new_donor.end = d["end"]
        new_donor.set_positions(bin_size=binning, genome=genome, k_size=ksize)
        donors.append(new_donor)

    print(f"ssDNA Rad51 filament {filament.name} of size {filament.size} created", flush=True)
    return yaml_data, genome, filament, donors, ksize, binning, path_to_outdir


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


class Analyse(AbstractCommand):
    """
    Run the full analysis pipeline on an existing batch of simulations.

    Usage:
        analyse -B BATCH_DIR -Y YAML --exp-dlc PATH --exp-dle PATH -t THREADS [-O OUTDIR] [-f FORMAT]

    Arguments:
        -B BATCH_DIR, --batch BATCH_DIR         Path to the batch directory to analyse

        -Y YAML, --yaml YAML                    Path to the YAML analysis configuration file

        -t THREADS, --threads THREADS           Number of threads to use for parallel computations [default: 4]

        --exp-dlc PATH                          Path to experimental DLC file (.tsv/.csv)

        --exp-dle PATH                          Path to experimental DLE file (.tsv/.csv)


    Options:

        -O OUTDIR, --output OUTDIR              Path to the output directory (overrides YAML)

        -f FORMAT, --format FORMAT              Format of the plots [default: png]

    """

    def execute(self):
        # Parse CLI
        batch_dir = self.args["--batch"]
        cfg_path  = self.args["--yaml"]
        dlc_path  = self.args.get("--exp-dlc")
        dle_path  = self.args.get("--exp-dle")
        outdir    = self.args["--output"]

        for p in [batch_dir, cfg_path, dlc_path, dle_path]:
            ut.check_if_exists(p)

        df_dlc = pd.read_csv(dlc_path, sep="\t")
        df_dle = pd.read_csv(dle_path, sep="\t")

        if outdir is None:
            outdir = os.path.join(batch_dir, "analysis")

        # Load YAML
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        pipe.run(
            batch_dir=batch_dir,
            output_dir=outdir,
            exp_dlc_df=df_dlc,
            exp_dle_df=df_dle,
            n_threads=int(self.args["--threads"]),
            figure_format=self.args["--format"],

            do_calib_dlc=cfg["do_calib_dlc"],
            do_calib_dle=cfg["do_calib_dle"],
            do_stats=cfg["do_stats"],
            do_sobol=cfg["do_sobol"],
            do_anova=cfg["do_anova"],
            do_gam=cfg["do_gam"],
            do_ulm=cfg["do_ulm"],
            do_create_new_yaml=cfg["do_create_new_yaml"],
            do_summarize_impact=cfg["do_summarize_impact"],
            do_rf_importance=cfg["do_rf_importance"],
            rf_plot_pdp=cfg["do_rf_pdp_plots"],
            rf_plot_shap=cfg["do_rf_shap_plots"],
            rf_plot_heatmap=cfg["do_rf_heatmap_plots"],

            calib_dlc_fit_method=cfg["calib_dlc_fit_method"],
            calib_dlc_smoothing_k=cfg["calib_dlc_smoothing_k"],
            calib_dlc_time_sd=cfg["calib_dlc_time_sd"],
            calib_dlc_sd_floor=cfg["calib_dlc_sd_floor"],
            calib_dlc_n_evals=cfg["calib_dlc_n_evals"],
            calib_dlc_fit_degree=cfg["calib_dlc_fit_degree"],
            calib_dle_sd_floor=cfg["calib_dle_sd_floor"],
            rf_n_estimators=cfg["rf_n_estimators"],
            rf_max_depth=cfg["rf_max_depth"],
            rf_min_samples_leaf=cfg["rf_min_samples_leaf"],
            rf_max_features_clf=cfg["rf_max_features_clf"],
            rf_max_features_reg=cfg["rf_max_features_reg"],
            rf_importance_max_features=cfg["rf_importance_max_features"],
            rf_importance_method=cfg["rf_importance_method"],
            rf_importance_n_repeats=cfg["rf_importance_n_repeats"],
            rf_parallel_mode=cfg["rf_parallel_mode"],
            rf_perm_share=cfg["rf_perm_share"],
            rf_pdp_top_n=cfg["rf_pdp_top_n"],
            rf_shap_n_samples=cfg["rf_shap_n_samples"],

            surrogate_n_candidates=cfg["surrogate_n_candidates"],
            surrogate_n_keep=cfg["surrogate_n_keep"],
            surrogate_class_threshold_dlc=cfg["surrogate_class_threshold_dlc"],
            surrogate_class_threshold_dle=cfg["surrogate_class_threshold_dle"],
            surrogate_prob_min_dlc=cfg["surrogate_prob_min_dlc"],
            surrogate_prob_min_dle=cfg["surrogate_prob_min_dle"],
            diversity_min_dist_dlc=cfg["surrogate_diversity_min_dist_dlc"],
            diversity_min_dist_dle=cfg["surrogate_diversity_min_dist_dle"],
            exploit_ratio=cfg["surrogate_exploit_ratio"],
            jitter_std=cfg["surrogate_jitter_std"],
            pad_range=cfg["surrogate_pad_range"],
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
        ut.compress(folder=simu_dir, rm=rm)


class Kmerize(AbstractCommand):
    """
    Create an Index for each possible k-mer.
    Example 8-mer : 4**8 = 65536 possible sequences.
    For each of them, we reference where they appear in the genome,
    on both forward and reverse strands.
    We record the positions, the number of occurrences and rebin the postions
    in a fixed size bin.

    Usage:
        kmerize -b BINNING -s SPARSE -g GENOME -f FRAGS -k KSIZE -o OUTPUT [-F]  [--plot-hic]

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

        --plot-hic                                  Plot the HiC map used [default: False]

    """

    def execute(self):
        km.kmerize(
            genome_path=self.args["--genome"],
            sparse_binned_path=self.args["--sparse"],
            fragments_binned_path=self.args["--frags"],
            ksize=int(self.args["--ksize"]),
            force=self.args["--force"],
            binning=self.args["--binning"],
            plot=self.args["--plot-hic"],
            output_dir=self.args["--output"],
        )


class Merge(AbstractCommand):
    """
    Merge multiple batch of simulations into a single one to facilitate the analysis.

    Usage:
        merge -B PATH... -O PATH


    Arguments:
        -B PATH, --batch PATH                       Path to the batch directory containing the simulations to merge

        -O PATH, --output PATH                      Path to the output directory where the merged
                                                    simulations will be stored
    """

    def execute(self):
        batches_dir = self.args["--batch"]
        if len(batches_dir) < 2:
            raise ValueError("You must provide at least two batch directories to merge.")

        outdir = self.args["--output"]
        os.makedirs(outdir, exist_ok=True)

        ut.merge_simulations(
            batches_list=batches_dir,
            output_dir=outdir,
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

        yaml_data, genome, filament, donors, ksize, binning, path_to_outdir = (
            prepare_simulation_data(self.args)
        )

        uid = ut.get_unique_hashuid(data=yaml_data["parameters"])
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
            rank=RANK,
            uid=uid,
            dataset=yaml_data,
            genome=genome,
            filament=copy.deepcopy(filament),
            donors=donors,
            directories=data_dirs,
            make_plot=False
        )

        print("START PROFILING", flush=True)
        profiler = cProfile.Profile()
        profiler.enable()

        my_simu.run()

        profiler.disable()
        profiler.dump_stats(os.path.join(path_to_outdir, "profiler.stats"))
        print("END PROFILING", flush=True)


class Rename(AbstractCommand):
    """
    Rename all the simulation directories in a batch directory
    Carefully renaming the parameters_space.tsv file
    and the <uid>.yaml file in each simulation directory.

    Usage:
        rename -B PATH [--size SIZE]


    Arguments:
        -B PATH, --batch PATH           Path to the batch directory containing the simulations to rename

    Options:
        -s SIZE, --size SIZE            Size of the new uid to use for renaming [default: 9]
    """

    def execute(self):
        size = int(self.args["--size"])
        batch_dir = self.args["--batch"]

        # --- List directories and find parameters_space.tsv ---
        sim_dirs = []
        params_file = None
        for entry in os.scandir(batch_dir):
            name = entry.name
            if entry.is_dir() and name.isdigit():
                sim_dirs.append(np.int64(name))
            elif name == "parameters_space.tsv":
                params_file = entry.path

        if not params_file:
            raise FileNotFoundError(f"No parameters_space.tsv found in {batch_dir}")

        # --- Load parameter file ---
        df = pd.read_csv(params_file, sep="\t")
        df = df[df["uid"].isin(sim_dirs)]
        df.uid = df.uid.astype(np.int64)

        used_uids = set()
        old_to_new_uid = {}

        for row in df.itertuples(index=False):
            old_uid = getattr(row, "uid")
            params = row._asdict()
            del params["uid"]
            new_uid = ut.get_unique_hashuid(params, size, used_uids)
            old_to_new_uid[old_uid] = new_uid

        # --- Rename directories and yaml files ---
        for old_uid, new_uid in old_to_new_uid.items():
            old_dir = os.path.join(batch_dir, str(old_uid))
            new_dir = os.path.join(batch_dir, str(new_uid))

            if not os.path.isdir(old_dir):
                print(f"[WARNING] Missing directory: {old_dir}")
                continue

            old_yaml = os.path.join(old_dir, f"{old_uid}.yaml")
            new_yaml = os.path.join(old_dir, f"{new_uid}.yaml")

            if os.path.isfile(old_yaml):
                os.rename(old_yaml, new_yaml)
            else:
                print(f"[WARNING] Missing YAML: {old_yaml}")

            os.rename(old_dir, new_dir)

        # --- Update parameters_space.tsv in-place ---
        df["uid"] = df["uid"].map(old_to_new_uid)
        df.sort_values(by="uid", ascending=True, inplace=True)
        df.to_csv(params_file, sep="\t", index=False)

        print(f"[DONE] Renamed {len(old_to_new_uid)} simulations.")


class Run(AbstractCommand):
    """
    Run the simulations with MPI on the number of cells.

    Usage:
        run  -f FASTA -k KMERUS -o OUTPUT -y YAML [-A] [-B INT] [-C] [--combinatorial]
        [-E DATAFRAME...] [-M MANAGERS] [-S]
        [--keep-all] [--keep-all-traj] [--keep-all-stats] [--keep-all-occupancy]


    Arguments:

        -f FASTA, --fasta FASTA                 Path to the genome fasta file

        -k KMERUS, --kmerus KMERUS              Path to the kmerus file

        -o OUTDIR, --outdir OUTDIR              Path to the output directory

        -y YAML, --yaml YAML                    Path to YAML configuration input file.

    Options:
        -A, --aggregate                         Aggregate the results of the simulation

        -B, INT, --budget INT                   Budget of the max number of combinations (dataset) to run
                                                in combinatorial mode [default: 4000]

        -C, --compress                          Compress the outputs of the simulation

        --combinatorial                         Run the simulation with combinatorial parameters

        -E DATAFRAME, --existing DATAFRAME      Path to an existing simulation parameters space dataframe.
                                                In the case of huge amount of simulation, it allows to not
                                                re-run the existing simulations. At the end of the run, the new
                                                simulations will be added to the existing dataframe in a merged batch.

        -K, --keep-all                          Keep all individual files (occupancy, trajectories, statistics)
                                                By default, they are removed once aggregated, to save space.
                                                This arguments is a shortcut for the three following options:

        --keep-all-traj                         Keep all individual trajectories file (.npz)
                                                By default, they are removed once aggregated, to save space.

        --keep-all-stats                        Keep all individual statistics (.yaml)
                                                By default, they are removed once aggregated, to save space.

        --keep-all-occupancy                    Keep all individual occupancy files (.npz)
                                                By default, they are removed once aggregated, to save space.

        -M, --managers MANAGERS                 Number of managers for the MPI super run [default: 4]

        -S, --super                             Use the MPI super run
                                                MPI super run is a hierarchical MPI run: Master -> Managers -> Workers
                                                Classical MPI run is Master -> Workers
                                                When using lot of cores, the super un can be more efficient

    """

    def execute(self):
        if RANK == 0:
            yaml_data, genome, filament, donors, ksize, binning, path_to_outdir = (
                prepare_simulation_data(self.args)
            )
            combinatorial_mode = self.args["--combinatorial"]

            if combinatorial_mode:
                # Set budget
                budget = int(self.args["--budget"])

                # Load and merge existing datasets if provided
                existing_df_paths = self.args.get("--existing") or []
                existing_df_list = [pd.read_csv(p, sep="\t", index_col=0) for p in existing_df_paths]
                existing_df = pd.concat(existing_df_list, ignore_index=True) if existing_df_list else None

            else:
                budget = None
                existing_df = None

            list_datasets = create_dataset(yaml_data, combinatorial_mode, budget, existing_df)
            n_datasets = len(list_datasets)
            n_cells = yaml_data["parameters"]["n_cells"]
            n_cells_to_plot = yaml_data["plotting"]["n_traj"]

            superun = self.args["--super"] if SIZE > 1 else False
            n_managers = int(self.args["--managers"]) if superun else 0

            if n_cells_to_plot > n_cells:
                n_cells_to_plot = n_cells

            np.random.seed(42)
            cells_to_plots = np.random.choice(n_cells, n_cells_to_plot, replace=False)

            print(f"{n_datasets} datasets", flush=True)
            print(f"{n_cells} replicates per dataset", flush=True)
            print(f"{n_cells_to_plot} individual trajectories to plot : {cells_to_plots}", flush=True)
            print(f"{SIZE} available cores", flush=True)

            path_to_scatter_kmers_distrib = os.path.join(
                path_to_outdir, f"{filament.name}_kmers_distribution.png"
            )
            if not os.path.exists(path_to_scatter_kmers_distrib):
                filament.scatter_plot_kmers_distribution(path_to_scatter_kmers_distrib)

            list_hash = []
            rows = []
            used_uids = set()
            for i in range(n_datasets):
                params = list_datasets[i]["parameters"]
                uid = ut.get_unique_hashuid(data=params, size=9, used=used_uids)
                list_hash.append(uid)
                row = {"uid": uid, **params}
                rows.append(row)

            df_datasets: pd.DataFrame = pd.DataFrame(rows)
            df_datasets["ksize"]    = ksize
            df_datasets["binning"]  = binning

            df_datasets = df_datasets.sort_values(
                by="uid", ascending=True
            ).reset_index(drop=True)

            ## Save the full parameter space
            df_space_path = os.path.join(path_to_outdir, "parameters_space.tsv")
            df_datasets.to_csv(
                df_space_path,
                sep="\t",
                index=False,
            )
            print(f"Full simulation plan written to {df_space_path}", flush=True)

            ## Save the completed parameter space (empty at this point)
            df_complete_path = os.path.join(path_to_outdir, "completed_datasets.tsv")
            df_datasets.head(0).to_csv(
                df_complete_path,
                sep="\t",
                index=False
            )

        else:
            list_datasets           = None
            list_hash               = None
            n_cells                 = None
            cells_to_plots          = None
            genome                  = None
            filament                = None
            donors                  = None
            path_to_outdir          = None
            superun                 = False
            n_managers              = 0
            df_datasets             = pd.DataFrame()
            df_complete_path        = None

        list_datasets       = COMM.bcast(list_datasets, root=0)
        list_hash           = COMM.bcast(list_hash, root=0)
        n_cells             = COMM.bcast(n_cells, root=0)
        cells_to_plots      = COMM.bcast(cells_to_plots, root=0)
        genome              = COMM.bcast(genome, root=0)
        filament            = COMM.bcast(filament, root=0)
        donors              = COMM.bcast(donors, root=0)
        path_to_outdir      = COMM.bcast(path_to_outdir, root=0)
        superun             = COMM.bcast(superun, root=0)
        n_managers          = COMM.bcast(n_managers, root=0)
        df_datasets         = COMM.bcast(df_datasets, root=0)
        df_complete_path    = COMM.bcast(df_complete_path , root=0)

        for dataset, uid in zip(list_datasets, list_hash):
            if RANK == 0:
                print(f"Simulation {uid} started", flush=True)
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
                data_dirs = {}
            
            data_dirs = COMM.bcast(data_dirs, root=0)
            simulation_dir = data_dirs["simu"]
            trajs_dir = data_dirs["trajs"]
            stats_dir = data_dirs["stats"]
            occup_dir = data_dirs["occup"]
            
            Run.run_one_dataset(
                n_cells=n_cells,
                cells_to_plots=cells_to_plots,
                dataset=dataset,
                uid=uid,
                genome=genome,
                filament=filament,
                donors=donors,
                directories=data_dirs,
                superrun=superun,
                n_managers=n_managers
            )

            if RANK == 0:
                print(f"Simulation {uid} done. {n_cells} all completed", flush=True)


            if self.args["--aggregate"]:
                ag.main(
                    simu_dir=simulation_dir,
                    plots_list=[
                        "bins_contacts_aggregated",
                        "bins_contacts_dloops_aggregated",
                        "dlc_aggregated",
                        "dloops_sizes_hist",
                        "dloops_period_hist",
                        "dloops_bins_hist",
                    ],
                    convolutions=dataset["plotting"]["convolutions"],
                    plot_format=dataset["plotting"]["plot_format"],
                    force=True,
                )

            if RANK == 0:
                print(f"Aggregation done for {uid}", flush=True)

            # Define what to keep
            to_keep = {
                "--keep-all-traj": self.args["--keep-all"] or self.args["--keep-all-traj"],
                "--keep-all-stats": self.args["--keep-all"] or self.args["--keep-all-stats"],
                "--keep-all-occupancy": self.args["--keep-all"] or self.args["--keep-all-occupancy"]
            }

            # Define paths and deletion logic
            deletion_tasks = [
                ("--keep-all-traj", trajs_dir, "Removing individual trajectories", True, 24),
                ("--keep-all-stats", stats_dir, "Removing individual statistics", True, 12),
                ("--keep-all-occupancy", occup_dir, "Removing individual occupancy", False, 0)
            ]

            # Perform deletions
            if RANK == 0:
                for flag, path, message, use_parallel, max_ranks in deletion_tasks:
                    if not to_keep[flag]:
                        print(message, flush=True)
                        ut.rmtree(path)

            # If compressing, do it only on the master node
            COMM.Barrier()
            if RANK == 0 and self.args["--compress"]:
                ut.compress(folder=simulation_dir, rm=True)
                ut.write_extract_script(os.path.join(path_to_outdir, "extract.sh"))

            if RANK == 0:
                row_to_write = df_datasets[df_datasets["uid"] == uid]
                row_to_write.to_csv(
                    df_complete_path,
                    mode='a',
                    header=False,
                    sep='\t',
                    index=False
                )
                print(f"UID {uid} marked as complete in {df_complete_path}", flush=True)

            if RANK == 0:
                print(f"[DONE] :: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}")

    @staticmethod
    def run_one_dataset(
            n_cells,
            cells_to_plots,
            dataset,
            uid,
            genome,
            filament,
            donors,
            directories,
            superrun=False,
            n_managers=4,
    ):
        """Run the simulations for one dataset (one single parameter set)."""
        cell_verbose = False if superrun else True
        time_start = None
        if RANK == 0:
            time_start = time.time()
            now = datetime.now()
            dt_string = now.strftime("%Y-%m-%d-%H:%M:%S")
            print(f"[START] :: SIMU: {uid:>12} | {dt_string}", flush=True)

        if SIZE == 1:
            Run.run_single_core(
                n_cells=n_cells,
                cells_to_plots=cells_to_plots,
                dataset=dataset,
                uid=uid,
                genome=genome,
                filament=filament,
                donors=donors,
                directories=directories,
                verbose=cell_verbose
            )

        elif superrun:
            Run.run_mpi_super(
                n_cells=n_cells,
                cells_to_plots=cells_to_plots,
                dataset=dataset,
                uid=uid,
                genome=genome,
                filament=filament,
                donors=donors,
                directories=directories,
                n_managers=n_managers,
                verbose=cell_verbose
            )
        
        else:
            Run.run_mpi(
                n_cells=n_cells,
                cells_to_plots=cells_to_plots,
                dataset=dataset,
                uid=uid,
                genome=genome,
                filament=filament,
                donors=donors,
                directories=directories,
                verbose=cell_verbose
            )

        if RANK == 0:
            now = datetime.now()
            dt_string = now.strftime("%Y-%m-%d-%H:%M:%S")
            print(f"[ END ] :: SIMU: {uid:>12} | {dt_string}", flush=True)
            time_end = time.time()
            elapsed = time_end - time_start
            print(f"[TIME ] :: SIMU: {uid:>12} took {elapsed:.1f} seconds", flush=True)

    @staticmethod
    def run_single_core(
            n_cells,
            cells_to_plots,
            dataset,
            uid,
            genome,
            filament,
            donors,
            directories,
            verbose
    ):
        """Run the simulations without MPI, single core."""
        for cell in range(n_cells):
            plot_cell = cell in cells_to_plots
            my_simu: sm.Simu = sm.Simu(
                cell_id=cell,
                rank=RANK,
                uid=uid,
                dataset=dataset,
                genome=genome,
                filament=filament,
                donors=donors,
                directories=directories,
                make_plot=plot_cell,
                verbose=verbose
            )
            my_simu.run()


    @staticmethod
    def run_mpi(
            n_cells,
            cells_to_plots,
            dataset,
            uid,
            genome,
            filament,
            donors,
            directories,
            verbose,
    ):
        """Run the simulations with MPI on the number of cells."""
        status = MPI.Status()
        if RANK == 0:

            task_list = list(range(n_cells))
            num_workers = SIZE - 1
            closed_workers = 0

            print("[ MPI ] :: Master is RANK 0", flush=True)
            print(f"[ MPI ] :: Number of workers: {num_workers}", flush=True)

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
                    print(f"[ MPI ] :: Worker {source} crashed with traceback:\n {data}", flush=True)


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
                            rank=RANK,
                            uid=uid,
                            dataset=dataset,
                            genome=genome,
                            filament=filament,
                            donors=donors,
                            directories=directories,
                            make_plot=plot_cell,
                            verbose=verbose,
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


    @staticmethod
    def run_mpi_super(
            n_cells,
            cells_to_plots,
            dataset,
            uid,
            genome,
            filament,
            directories,
            donors,
            n_managers,
            verbose
    ):
        """
        Hierarchical MPI run: Master -> Managers -> Workers
        where the last manager is assigned any leftover ranks so that no rank is lost.
        """
        status = MPI.Status()

        if RANK == 0:
            # ========== SUPER MASTER ==========
            print("[ MPI ] Super-Master is RANK: 0", flush=True)

            # Decide how many managers you want (dynamically or fixed).
            n_managers = min(n_managers, SIZE - 1)
            print(f"[ MPI ] Got {n_managers} Managers", flush=True)

            # Build a list of all ranks 1..SIZE-1 (excluding master rank 0).
            all_ranks = list(range(1, SIZE))
            # The first n_managers from that list become managers.
            manager_ranks = all_ranks[:n_managers]
            # The remaining ranks become potential workers.
            workers_left = all_ranks[n_managers:]

            print(f"[ MPI ] Got {len(workers_left)} Workers", flush=True)

            # We partition the cells to simulate (0..n_cells-1) into n_managers sublists.
            tasks_per_manager = np.array_split(list(range(n_cells)), n_managers)

            # Distribute each sublist to each manager.
            for manager_idx, mgr_rank in enumerate(manager_ranks):
                manager_tasks = tasks_per_manager[manager_idx].tolist()
                COMM.send(manager_tasks, dest=mgr_rank, tag=WORK)
                print(f"[ MPI ] Sent {len(manager_tasks)} tasks to Manager {manager_idx} (RANK: {mgr_rank})", flush=True)

            # Wait for all managers to finish.
            for manager_idx, mgr_rank in enumerate(manager_ranks):
                COMM.recv(source=mgr_rank, tag=TERMINATE)

        else:
            # ========== ANY RANK != 0: AM I MANAGER OR WORKER? ==========

            # We replicate the same logic to determine which ranks are managers, which are workers.
            n_managers = min(n_managers, SIZE - 1)
            all_ranks = list(range(1, SIZE))
            manager_ranks = all_ranks[:n_managers]
            workers_left = all_ranks[n_managers:]

            # Check if I'm a manager.
            if RANK in manager_ranks:
                # ========== MANAGER ==========
                my_manager_id = manager_ranks.index(RANK)

                # We split the worker pool (workers_left) into n_managers groups.
                # The final group may get extra leftover ranks if SIZE-1 isn't a multiple of n_managers.
                workers_sublists = np.array_split(workers_left, n_managers)
                my_workers = workers_sublists[my_manager_id].tolist()

                # Receive my tasks from the super-master (rank 0).
                manager_tasks_list = COMM.recv(source=0, tag=WORK)
                print(
                    f"[ MPI ] MANAGER {my_manager_id} RANK {RANK} received {len(manager_tasks_list)} tasks for workers {my_workers}", flush=True
                )

                tasks = manager_tasks_list.copy()
                closed_workers = 0
                num_workers = len(my_workers)

                # This manager loops until all its workers have terminated (closed_workers == num_workers).
                while closed_workers < num_workers:
                    data = COMM.recv(source=MPI.ANY_SOURCE, tag=MPI.ANY_TAG, status=status)
                    source = status.Get_source()
                    tag = status.Get_tag()

                    if tag == WORK_REQUEST:
                        if tasks:
                            next_task = tasks.pop(0)
                            COMM.send(next_task, dest=source, tag=WORK)
                        else:
                            COMM.send(None, dest=source, tag=TERMINATE)

                    elif tag == TERMINATE:
                        closed_workers += 1

                    elif tag == ERROR:
                        print(
                            f"[ MPI ] MANAGER {my_manager_id}, Worker {source} crashed:\n{data}", flush=True
                        )

                # Inform the super-master that I'm done.
                COMM.send(None, dest=0, tag=TERMINATE)
                print(f"[ MPI ] MANAGER {my_manager_id} RANK: {RANK} DONE.", flush=True)

            else:
                # ========== WORKER ==========
                # Find which manager I'm assigned to. We'll again do the array_split logic.
                workers_sublists = np.array_split(workers_left, n_managers)
                my_manager_id = None
                for i, sublst in enumerate(workers_sublists):
                    if RANK in sublst:
                        my_manager_id = i
                        break

                if my_manager_id is None:
                    # If for some reason we didn't find a manager,
                    # let's just exit gracefully. (Shouldn't happen in normal usage.)
                    print(f"[ MPI ] RANK: {RANK} not assigned to any manager, skipping...", flush=True)
                    COMM.Barrier()
                    return

                my_manager_rank = manager_ranks[my_manager_id]

                # Worker loop: request tasks, run simulation, etc.
                try:
                    while True:
                        COMM.send(None, dest=my_manager_rank, tag=WORK_REQUEST)
                        task = COMM.recv(source=my_manager_rank, tag=MPI.ANY_TAG, status=status)
                        tag = status.Get_tag()

                        if tag == WORK:
                            cell = task
                            plot_cell = cell in cells_to_plots

                            my_simu = sm.Simu(
                                cell_id=cell,
                                rank=RANK,
                                uid=uid,
                                dataset=dataset,
                                genome=genome,
                                filament=filament,
                                donors=donors,
                                directories=directories,
                                make_plot=plot_cell,
                                verbose=verbose,
                            )
                            my_simu.run()

                        elif tag == TERMINATE:
                            COMM.send(None, dest=my_manager_rank, tag=TERMINATE)
                            break

                except (RuntimeError, ValueError, TypeError):
                    full_trace = traceback.format_exc()
                    COMM.send(full_trace, dest=my_manager_rank, tag=ERROR)

        # Make sure everyone reaches this point before exiting.
        COMM.Barrier()