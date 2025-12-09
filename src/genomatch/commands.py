"""Command line interface for the genomatch package"""

import cProfile
import itertools
import os
import re
import shutil
from datetime import datetime
from os.path import exists, isfile, join, isdir, basename
from typing import Any, Optional

import numpy as np
import pandas as pd
import yaml
from docopt import docopt
from mpi4py import MPI
from numpy.lib.npyio import NpzFile
from scipy.stats import qmc

import genomatch.aggregate as ag
import genomatch.analysis.sensitivity.compare as cp
import genomatch.analysis.sensitivity.pipeline as pipe
import genomatch.classes.donor as dn
import genomatch.classes.filament as fl
import genomatch.classes.genome as ge
import genomatch.classes.orchestrator as orc
import genomatch.kmerization as km
import genomatch.utils as ut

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
        mode: str = "sequential",
        max_n_comb: Optional[int] = None,
        df_existing_params: Optional[pd.DataFrame] = None,
) -> list[dict]:
    """
    Create a list of datasets (simulation parameter sets) using one of three modes:

    Modes
    -----
    - "sequential"
        1-to-1 matching of parameter lists.
        All variable parameter lists must have the same length.
        `max_n_comb` is ignored.

    - "sobol"
        If the full factorial size (product of list lengths) is <= max_n_comb,
        use the full factorial grid.
        Otherwise, use Sobol sampling with snapping to the discrete grids.

    - "factorial"
        Build the full factorial design (all combinations across all lists).
        If the full factorial size exceeds max_n_comb, raise an error.
        The user is responsible for only putting a few parameters in lists.

    In all modes, already-run parameter sets are excluded using a hash-based UID
    built from all parameters except those in `ignore_keys`.

    Parameters
    ----------
    data : dict
        YAML input as dict (already loaded).
    mode : {"sequential", "sobol", "factorial"}
        Strategy used to create the design.
    max_n_comb : int or None
        Maximum number of combinations to return.
        Required for "sobol" and "factorial".
        Ignored in "sequential" mode.
    df_existing_params : DataFrame, optional
        DataFrame of already-run parameter sets (for additivity).

    Returns
    -------
    list of dict
        Each dict is a full dataset configuration (with "parameters" filled).
    """

    if mode not in {"sequential", "sobol", "factorial"}:
        raise ValueError(
            f"Invalid mode='{mode}'. "
            "Allowed: sequential, sobol, factorial."
        )

    if mode in {"sobol", "factorial"}:
        if max_n_comb is None:
            raise ValueError(f"Mode '{mode}' requires max_n_comb to be set.")
        if max_n_comb <= 0:
            raise ValueError(f"max_n_comb must be > 0 in mode '{mode}' (got {max_n_comb}).")

    list_datasets: list[dict] = []
    params = data["parameters"]

    variable_params: dict[str, list] = {k: v for k, v in params.items() if isinstance(v, list)}
    fixed_params: dict[str, Any]     = {k: v for k, v in params.items() if not isinstance(v, list)}

    if not variable_params:
        print("[CMD] :: [INFO ] : No variable parameters found. Returning single dataset.")
        return [data]

    param_keys   = list(variable_params.keys())
    param_values = list(variable_params.values())

    n_full = int(np.prod([len(v) for v in param_values]))
    ignore_keys = {
        "n_cells",
        "seed_zero",
        "capture_every",
        "force_seed",
        "ksize",
        "binning",
    }

    print(f"[CMD] :: [INFO ] : Found {len(param_keys)} variable parameters")
    print(f"[CMD] :: [INFO ] : Full factorial size would be: {n_full}")

    # ----------------------------------
    # Exclusion: hash existing parameter sets (without ignore_keys)
    # ----------------------------------
    set_of_uid: set[int] = set()
    margin_points = 0
    if df_existing_params is not None and not df_existing_params.empty:
        margin_points = len(df_existing_params)

        # seed_zero consistency (for Sobol additivity)
        existing_seed_zero = set(df_existing_params["seed_zero"].unique())
        if len(existing_seed_zero) != 1:
            raise ValueError("Existing parameters dataframe must have a single unique seed_zero value.")

        if existing_seed_zero.pop() != fixed_params.get("seed_zero"):
            raise ValueError(
                "Existing parameters seed_zero does not match current fixed seed_zero. "
                "Cannot ensure proper exclusion of existing parameter sets and additive datasets."
            )

        print("[CMD] :: [INFO ] : Excluding already-run parameter sets")

        for _, row in df_existing_params.iterrows():
            uid_dict = {
                k: sanitize_param(k, row[k])
                for k in row.index if k not in ignore_keys
            }
            uid = ut.get_unique_hashuid(uid_dict, 24)
            set_of_uid.add(uid)

        print(f"[CMD] :: [INFO ] : Exclusion set built with {len(set_of_uid)} entries")

    # Precompute grids for combinatorial modes
    grids = {k: np.asarray(variable_params[k]) for k in param_keys}

    # ------------------------------------------------------------------
    # MODE: SEQUENTIAL (1-to-1)
    # ------------------------------------------------------------------
    if mode == "sequential":
        print("[CMD] :: [INFO ] : Using sequential mode (1-to-1 match across parameter lists)")
        n_datasets = len(param_values[0])

        if not all(len(v) == n_datasets for k, v in variable_params.items() if k not in ignore_keys):
            raise ValueError("All parameter lists must have same length in sequential mode.")

        n_added = 0
        for i in range(n_datasets):
            new_params = fixed_params.copy()
            new_params.update({k: variable_params[k][i] for k in param_keys})

            new_params = {k: sanitize_param(k, v) for k, v in new_params.items()}
            sub_dict = {k: v for k, v in new_params.items() if k not in ignore_keys}
            uid = ut.get_unique_hashuid(sub_dict, 24)

            if uid in set_of_uid:
                continue

            set_of_uid.add(uid)
            new_data = data.copy()
            new_data["parameters"] = new_params
            list_datasets.append(new_data)
            n_added += 1

        print(f"[CMD] :: [INFO ] : {n_added} sequential datasets retained (after exclusion)")
        return list_datasets

    # ------------------------------------------------------------------
    # MODE: FACTORIAL (full grid, no reduction)
    # ------------------------------------------------------------------
    if mode == "factorial":
        if n_full > max_n_comb:
            raise ValueError(
                f"Factorial mode requested but full grid size ({n_full}) exceeds max_n_comb ({max_n_comb}). "
                "Reduce the number of variable parameters or their grid sizes, "
                "or increase --budget if you know what you're doing."
            )

        print("[CMD] :: [INFO ] : Using full factorial grid (no space reduction)")
        n_added = 0
        for combo in itertools.product(*param_values):
            new_params = fixed_params.copy()
            new_params.update(dict(zip(param_keys, combo)))
            new_params = {k: sanitize_param(k, v) for k, v in new_params.items()}

            sub_dict = {k: v for k, v in new_params.items() if k not in ignore_keys}
            uid = ut.get_unique_hashuid(sub_dict, 24)

            if uid in set_of_uid:
                continue

            set_of_uid.add(uid)
            new_data = data.copy()
            new_data["parameters"] = new_params
            list_datasets.append(new_data)
            n_added += 1

        print(f"[CMD] :: [INFO ] : {n_added} factorial datasets retained (after exclusion)")
        return list_datasets

    # ------------------------------------------------------------------
    # MODE: sobol
    # ------------------------------------------------------------------
    print(f"[CMD] :: [INFO ] : Too many combinations ({n_full}). "
          "Switching to Sobol sampling with snapping")
    # in case some points are excluded, we ensure to get enough unique ones
    oversample = int((max_n_comb + margin_points) * 2.5)  # oversample by 250%
    if oversample <= 0:
        oversample = max_n_comb * 2
    n_oversample = 1 << (oversample - 1).bit_length()  # round up to next power of 2

    print(f"[CMD] :: [INFO ] : Generating {n_oversample} Sobol points "
          f"(next power of 2 rounded from {oversample})")
    seed = data["parameters"]["seed_zero"]
    sampler = qmc.Sobol(d=len(param_keys), scramble=True, seed=seed)
    sample = sampler.random(n_oversample)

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
        uid = ut.get_unique_hashuid(sub_dict, 24)

        if uid in set_of_uid:
            n_duplicates += 1
            continue

        set_of_uid.add(uid)
        new_data = data.copy()
        new_data["parameters"] = full_params
        list_datasets.append(new_data)
        n_valid += 1

        if n_valid >= max_n_comb:
            break

    if n_duplicates > 0:
        print(f"[CMD] :: [INFO ] : {n_duplicates} combinations were skipped as duplicates.")

    if n_valid < max_n_comb:
        print(f"[CMD] :: [WARN] : Only {n_valid} unique Sobol datasets generated "
              f"(target was {max_n_comb})")

    return list_datasets


def prepare_simulation_data(args):
    """Common setup for Profile and Run commands"""
    now = datetime.now()
    current_time = now.strftime("%Y-%m-%d-%H-%M-%S")

    path_to_yaml   = str(args["--yaml"])
    path_to_fasta  = str(args["--fasta"])
    path_to_kmerus = str(args["--kmerus"])
    path_to_outdir = str(args["--outdir"])
    path_to_tmpdir = args.get("--tmpdir")
    batch_name      = args.get("--name")
    if path_to_tmpdir == "None":
        path_to_tmpdir = None

    if batch_name == "None":
        batch_name = None
    if batch_name:
        path_to_batch = join(path_to_outdir, batch_name)
    else:
        path_to_batch = join(path_to_outdir, current_time)

    ut.check_if_exists(path_to_yaml)
    ut.check_if_exists(path_to_fasta)
    ut.check_if_exists(path_to_kmerus)
    os.makedirs(path_to_batch, exist_ok=True)
    shutil.copy(path_to_yaml, path_to_batch)

    with open(path_to_yaml, encoding="utf-8") as yaml_file:
        yaml_data = yaml.safe_load(yaml_file)

    kmerus_filename = basename(path_to_kmerus)
    match = re.search(r'_k(\d+)_([0-9]+)bp', kmerus_filename)
    ksize = int(match.group(1))
    binning = int(match.group(2))
    print("[CMD] :: [INFO ] : K-mer size:", ksize, flush=True)
    print("[CMD] :: [INFO ] : Binning size:", binning, flush=True)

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

    print(f"[CMD] :: [INFO ] : ssDNA Rad51 filament {filament.name} of size {filament.size} created", flush=True)
    return yaml_data, genome, filament, donors, ksize, binning, path_to_batch, path_to_tmpdir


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
        aggregate -s SIMU_DIR [-c CROSSLINKERS...] [-f FORMAT] [-p PLOTS...] [-F] [--savez]

    Arguments:
        -s SIMU_DIR, --simu SIMU_DIR                        Path to the simu directory

    Options:

        -c CROSSLINKERS, --crosslinkers CROSSLINKERS        Crosslink density scales for DLC aggregated plots
                                                            [default: None]

        -f FORMAT, --format FORMAT                          Format of the plots [default: png]

        -F, --force                                         Force the overwrite of the output file [default: False]

        -p PLOTS, --plots PLOTS                             List of plots to generate [default: None]
                                                            options :
                                                                -   dlc_aggregated
                                                                -   bins_contacts_aggregated
                                                                -   bins_contacts_dloops_aggregated

        --savez                                          Save aggregated data in .npz files [default: False]
    """

    def execute(self):
        if RANK == 0:
            if not exists(self.args["--simu"]):
                raise FileNotFoundError(f"Directory not found: {self.args['--simu']}")
            simu = self.args["--simu"]

            if self.args["--crosslinkers"] is not None:
                crosslinkers = [int(c) for c in self.args["--crosslinkers"]]
            else:
                crosslinkers = [0]

            if self.args["--plots"] is not None:
                plots_list = self.args["--plots"]
            else:
                plots_list = []

            format_ = self.args["--format"]
            force = self.args["--force"]
            savez = self.args["--savez"]
        else:
            simu, crosslinkers, plots_list, format_, force = [None] * 5

        simu = COMM.bcast(simu, root=0)
        crosslinkers = COMM.bcast(crosslinkers, root=0)
        plots_list = COMM.bcast(plots_list, root=0)
        format_ = COMM.bcast(format_, root=0)
        force = COMM.bcast(force, root=0)

        ag.main(
            simu_dir=simu,
            plots_list=plots_list,
            crosslinkers=crosslinkers,
            plot_format=format_,
            force=force
        )

        if RANK == 0:
            print(f"[CMD] :: [DONE ] : Aggregation completed.")


class Analyse(AbstractCommand):
    """
    Run the full sensitivity pipeline on an existing batch of simulations.

    Usage:
        analyse -B BATCH_DIR -Y YAML --exp-dlc PATH --exp-dle PATH -t THREADS [-O OUTDIR] [-f FORMAT] [-c CROSSLINKERS...]

    Arguments:
        -B BATCH_DIR, --batch BATCH_DIR         Path to the batch directory to analyse

        -Y YAML, --yaml YAML                    Path to the YAML sensitivity configuration file

        -t THREADS, --threads THREADS           Number of threads to use for parallel computations [default: 4]

        --exp-dlc PATH                          Path to experimental DLC file (.tsv/.csv)

        --exp-dle PATH                          Path to experimental DLE file (.tsv/.csv)


    Options:

        -c CROSSLINKERS, --crosslinkers CROSSLINKERS    Crosslink density scales for DLC aggregated plots to test
                                                        N.B. the provided items must have been computed as
                                                        1D npz/npy array in the aggregated step.

        -f FORMAT, --format FORMAT                      Format of the plots [default: png]

        -O OUTDIR, --output OUTDIR                      Path to the output directory (overrides YAML)

    """

    def execute(self):
        # Parse CLI
        batch_dir = self.args["--batch"]
        cfg_path  = self.args["--yaml"]
        dlc_path  = self.args.get("--exp-dlc")
        dle_path  = self.args.get("--exp-dle")
        outdir    = self.args["--output"]
        crosslinkers = [int(c) for c in self.args["--crosslinkers"]] if self.args["--crosslinkers"] else [250, 500, 750]

        print(f"[CMD] :: [INFO ] : Crosslinkers to test: {crosslinkers}")

        for p in [batch_dir, cfg_path, dlc_path, dle_path]:
            ut.check_if_exists(p)

        df_dlc = pd.read_csv(dlc_path, sep="\t")
        df_dle = pd.read_csv(dle_path, sep="\t")

        if outdir is None:
            outdir = join(batch_dir, "sensitivity")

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
            crosslinkers=crosslinkers,

            do_calib_dlc=cfg["do_calib_dlc"],
            do_calib_dle=cfg["do_calib_dle"],
            do_stats=cfg["do_stats"],
            do_plot_stats_pairs=cfg["do_plot_stats_pairs"],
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

            anova_n_samples=cfg["anova_n_samples"],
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
        if not exists(simu_dir):
            raise FileNotFoundError(f"Directory not found: {simu_dir}")
        ut.compress(folder=simu_dir, rm=rm)
        print(f"[CMD] :: [DONE ] : Compression completed.")


class Extract(AbstractCommand):
    """
    Given a batch directory extract (copy/paste) N simulation dirs into a new sub batch.

    Usage:
        extract -B PATH -O PATH -N size [--table PATH | -R]


    Arguments:
        -B PATH, --batch PATH                       Path to the batch directory containing all the simulations

        -N size, --size size                        Number of simulations to extract

        -O PATH, --output PATH                      Path to the output directory where the extracted
                                                    simulations will be stored

    Options:

        --table PATH                                Path to a tsv file containing the list of uid ranked by
                                                    score of sensitivity The N first uid will be extracted.

        -R, --random                                Extract N random simulations [default: False]

    """

    def execute(self):
        batch_dir = self.args["--batch"]
        outdir = self.args["--output"]
        size = int(self.args["--size"])
        table = self.args["--table"]
        random = self.args["--random"]

        ut.extract_sub_batch(
            batch_dir=batch_dir,
            outdir=outdir,
            size=size,
            table=table,
            do_random=random
        )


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
    Merge multiple batches of simulations into a single one to facilitate the sensitivity.

    Usage:
        merge -O PATH (-b BATCH_DIRS... | -B BIGPATH)

    Arguments:
        -O PATH, --output PATH                      Path to the output directory where the merged
                                                    simulations will be stored

    Options:
        -b BATCH_DIRS..., --batch BATCH_DIRS...     Explicit list of batch directories to merge.

        -B BIGPATH, --bigpath BIGPATH              Parent directory that contains multiple batch
                                                   directories (each with a parameters_space.tsv).
                                                   When provided, this option is favored over -b.
    """

    def execute(self):
        outdir = self.args["--output"]
        batch_dirs = self.args["--batch"]
        bigpath = self.args["--bigpath"]

        if not outdir:
            raise ValueError("You must provide an output directory with -O / --output.")

        os.makedirs(outdir, exist_ok=True)

        # --- Decide source of batch directories ---
        if bigpath:
            # If both are provided, bigpath wins, but we can be nice and warn.
            if batch_dirs:
                print("[INFO] --bigpath provided: ignoring explicit --batch list.")

            batches_dir = ut.discover_batch_dirs(bigpath)
            if len(batches_dir) < 2:
                raise ValueError(
                    f"Found only {len(batches_dir)} batch directory(ies) under {bigpath!r}. "
                    "Expected at least two."
                )

        else:
            # No bigpath, rely on explicit list
            if not batch_dirs:
                raise ValueError(
                    "You must provide either an explicit list of batch directories with "
                    "-b / --batch, or a parent directory with -B / --bigpath."
                )

            if len(batch_dirs) < 2:
                raise ValueError("You must provide at least two batch directories to merge.")

            # Normalize paths
            batches_dir = [os.path.abspath(b) for b in batch_dirs]

        # --- Do the merge ---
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
        (yaml_data,
         genome,
         filament,
         donors,
         ksize,
         binning,
         path_to_batch,
         path_to_tmp) = prepare_simulation_data(self.args)

        list_datasets = create_dataset(data=yaml_data, mode="sequential")
        n_cells = yaml_data["parameters"]["n_cells"]
        n_cells_to_plot = yaml_data["plots"]["n_traj"]

        if n_cells_to_plot > n_cells:
            n_cells_to_plot = n_cells

        np.random.seed(42)
        cells_to_plots = np.array([])

        params = list_datasets[0]["parameters"]
        list_hash = [ut.get_unique_hashuid(data=params)]
        rows = [{"uid": list_hash[0], **params}]

        df_datasets: pd.DataFrame = pd.DataFrame(rows)
        df_datasets["ksize"] = ksize
        df_datasets["binning"] = binning

        df_datasets = df_datasets.sort_values(
            by="uid", ascending=True
        ).reset_index(drop=True)

        ## Save the full parameter space
        df_space_path = join(path_to_batch, "parameters_space.tsv")
        df_datasets.to_csv(
            df_space_path,
            sep="\t",
            index=False,
        )
        print(f"[CMD] :: [INFO ] : Full simulation plan written to {df_space_path}", flush=True)

        ## Save the completed parameter space (empty at this point)
        df_complete_path = join(path_to_batch, "completed_datasets.tsv")
        df_datasets.head(0).to_csv(
            df_complete_path,
            sep="\t",
            index=False
        )

        print("#############################")
        print("#####  START PROFILING ######")
        print("#############################")
        profiler = cProfile.Profile()
        profiler.enable()

        orchestrator = orc.SimulationsOrchestrator(
            args=self.args,
            list_datasets=list_datasets,
            list_hash=list_hash,
            n_cells=n_cells,
            cells_to_plots=cells_to_plots,
            genome=genome,
            filament=filament,
            donors=donors,
            path_to_batch=path_to_batch,
            path_to_tmp=path_to_tmp,
            superun=False,
            n_managers=False,
            df_datasets=df_datasets,
            df_complete_path=df_complete_path,
        )

        orchestrator.run()
        profiler.disable()
        profiler.dump_stats(join(path_to_batch, "profiler.stats"))
        print("#############################")
        print("######  END PROFILING ######")
        print("#############################")
        print(f"[CMD] :: [DONE ] : Profiling completed. Stats saved to {join(path_to_batch, 'profiler.stats')}")
        print(f"[CMD] :: [TIPS ] : Use 'snakeviz or tuna {join(path_to_batch, 'profiler.stats')}' to visualize the profiling results.")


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
            old_dir = join(batch_dir, str(old_uid))
            new_dir = join(batch_dir, str(new_uid))

            if not isdir(old_dir):
                print(f"[CMD] :: [WARN] : Missing directory: {old_dir}")
                continue

            old_yaml = join(old_dir, f"{old_uid}.yaml")
            new_yaml = join(old_dir, f"{new_uid}.yaml")

            if isfile(old_yaml):
                os.rename(old_yaml, new_yaml)
            else:
                print(f"[CMD] :: [WARN] : Missing YAML: {old_yaml}")

            os.rename(old_dir, new_dir)

        # --- Update parameters_space.tsv in-place ---
        df["uid"] = df["uid"].map(old_to_new_uid)
        df.sort_values(by="uid", ascending=True, inplace=True)
        df.to_csv(params_file, sep="\t", index=False)

        print(f"[CMD] :: [DONE ] : Renamed {len(old_to_new_uid)} simulations.")


class Run(AbstractCommand):
    """
    Run the simulations with MPI on the number of cells.

    Usage:
        run  -f FASTA -k KMERUS -o OUTPUT -y YAML
        [-A] [-B INT] [-C]
        [-E DATAFRAME...] [-m MODE] [-M MANAGERS] [-N NAME] [-S] [-P ON]
        [--keep-all] [--keep-all-traj] [--keep-all-stats] [--keep-all-occupancy]
        [-T TMPDIR]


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


        -E DATAFRAME, --existing DATAFRAME      Path to an existing simulation parameters space dataframe.
                                                In the case of huge amount of simulation, it allows to not
                                                re-run the existing simulations. At the end of the run, the new
                                                simulations will be added to the existing dataframe in a merged batch.

        -K, --keep-all                          Keep all individual files (occupancy, trajectories, statistics)
                                                By default, they are removed once aggregated, to save space.
                                                These arguments is a shortcut for the three following options:

        --keep-all-traj                         Keep all individual trajectories file (.npz)
                                                By default, they are removed once aggregated, to save space.

        --keep-all-stats                        Keep all individual statistics (.yaml)
                                                By default, they are removed once aggregated, to save space.

        --keep-all-occupancy                    Keep all individual occupancy files (.npz)
                                                By default, they are removed once aggregated, to save space.

        -m MODE, --mode MODE                    Modes to run the simulations batch.
                                                Options are:
                                                "sequential" : run the simulations in sequential mode
                                                    (1-to-1 match across parameter lists). Lists must have the same length.
                                                "sobol" : run the simulations in combinatorial mode using
                                                 Sobol sampling with snapping to cover the parameter space.
                                                "factorial" : run the simulations in combinatorial with no space reduction.
                                                    All combinations across parameter lists are created. Be very careful,
                                                    as the number of combinations can explode very quickly.
                                                [default: sequential]


        -M MANAGERS, --managers MANAGERS        Number of managers for the MPI super run [default: 4]

        -N NAME, --name NAME                    Name of the batch (used for custom name, otherwise timestamp is used)
                                                [default: None]

        -P ON, --parallelize-on ON              Choose to parallelize over cells (replicate of a same dataset)
                                                or over datasets themselves.

        -S, --super                             Use the MPI super run
                                                MPI super run is a hierarchical MPI run: Master -> Managers -> Workers
                                                Classical MPI run is Master -> Workers
                                                When using a lot of cores, the super un can be more efficient

        -T TMPDIR, --tmpdir TMPDIR              TMP dir to store some simulations.
                                                This option should be considered only on cluster.
                                                This option only work with parallelization over datasets (see -P).
                                                TMPDIR is in general the SSD attached to each node, for fast IOPS.
                                                At the end of a simulation, data are moved to mandatory output dir (-o Argument). [default: None]

    """

    def execute(self):

        parallelize_on = self.args["--parallelize-on"]
        if parallelize_on not in {"cells", "datasets"} and SIZE > 1:
            raise ValueError(
                "Script executed with MPI, you must choose to parallelize either on cells or datasets. "
                "Use --parallelize-on cells|datasets or run without MPI."
            )

        mode = self.args["--mode"]  # "sequential", "sobol", "factorial"
        if mode not in {"sequential", "sobol", "factorial"}:
            raise ValueError(
                f"Unknown mode: {mode}. "
                "Allowed: sequential, sobol, factorial."
            )

        # Parse budget (relevant for combinatorial modes)
        raw_budget = self.args["--budget"]
        try:
            budget = int(raw_budget)
        except (TypeError, ValueError):
            raise ValueError(f"--budget must be an integer (got '{raw_budget}')")

        if budget <= 0:
            raise ValueError(f"--budget must be > 0 (got {budget})")

        # Parse existing parameter spaces (for additivity)
        existing_df_paths = self.args.get("--existing") or []
        existing_df_list: list[pd.DataFrame] = []
        for p in existing_df_paths:
            if not exists(p):
                raise FileNotFoundError(f"--existing file not found: {p}")
            existing_df_list.append(pd.read_csv(p, sep="\t", index_col=0))

        existing_df = pd.concat(existing_df_list, ignore_index=True) if existing_df_list else None

        # -----------------------------
        # RANK 0: prepare design & data
        # -----------------------------
        if RANK == 0:
            (yaml_data,
             genome,
             filament,
             donors,
             ksize,
             binning,
             path_to_batch,
             path_to_tmp) = prepare_simulation_data(self.args)

            # Decide max_n_comb per mode
            if mode == "sequential":
                max_n_comb = None  # ignored in sequential mode
            else:
                max_n_comb = budget

            list_datasets = create_dataset(
                data=yaml_data,
                mode=mode,
                max_n_comb=max_n_comb,
                df_existing_params=existing_df,
            )

            n_datasets = len(list_datasets)
            n_cells = yaml_data["parameters"]["n_cells"]
            n_cells_to_plot = yaml_data["plots"]["traj"]["n"]

            superun = self.args["--super"] if SIZE > 1 else False
            n_managers = int(self.args["--managers"]) if superun else 0

            if n_cells_to_plot > n_cells:
                n_cells_to_plot = n_cells

            np.random.seed(42)
            cells_to_plots = np.random.choice(n_cells, n_cells_to_plot, replace=False)

            print(f"[CMD] :: [INFO ] : {n_datasets} datasets", flush=True)
            print(f"[CMD] :: [INFO ] : {n_cells} replicates per dataset", flush=True)
            print(f"[CMD] :: [INFO ] : {n_cells_to_plot} individual trajectories to plot : {cells_to_plots}", flush=True)
            print(f"[CMD] :: [INFO ] : {SIZE} available cores", flush=True)

            path_to_scatter_kmers_distrib = join(
                path_to_batch, f"{filament.name}_kmers_distribution.pdf"
            )
            if not exists(path_to_scatter_kmers_distrib):
                filament.scatter_plot_kmers_distribution(path_to_scatter_kmers_distrib)

            list_hash: list[int] = []
            rows: list[dict[str, Any]] = []
            used_uids: set[int] = set()
            for i in range(n_datasets):
                params = list_datasets[i]["parameters"]
                uid = ut.get_unique_hashuid(data=params, used=used_uids)
                list_hash.append(uid)
                row = {"uid": uid, **params}
                rows.append(row)

            df_datasets: pd.DataFrame = pd.DataFrame(rows)
            df_datasets["ksize"]   = ksize
            df_datasets["binning"] = binning

            df_datasets = df_datasets.sort_values(
                by="uid", ascending=True
            ).reset_index(drop=True)

            # Save full parameter space
            df_space_path = join(path_to_batch, "parameters_space.tsv")
            df_datasets.to_csv(
                df_space_path,
                sep="\t",
                index=False,
            )
            print(f"[CMD] :: [INFO ] : Full simulation plan written to {df_space_path}", flush=True)

            # Save the completed parameter space (empty at this point)
            df_complete_path = join(path_to_batch, "completed_datasets.tsv")
            df_datasets.head(0).to_csv(
                df_complete_path,
                sep="\t",
                index=False
            )

        else:
            list_datasets    = None
            list_hash        = None
            n_cells          = None
            cells_to_plots   = None
            genome           = None
            filament         = None
            donors           = None
            path_to_batch    = None
            path_to_tmp      = None
            superun          = False
            n_managers       = 0
            df_datasets      = pd.DataFrame()
            df_complete_path = None

        # Broadcast as before
        list_datasets    = COMM.bcast(list_datasets, root=0)
        list_hash        = COMM.bcast(list_hash, root=0)
        n_cells          = COMM.bcast(n_cells, root=0)
        cells_to_plots   = COMM.bcast(cells_to_plots, root=0)
        genome           = COMM.bcast(genome, root=0)
        filament         = COMM.bcast(filament, root=0)
        donors           = COMM.bcast(donors, root=0)
        path_to_batch    = COMM.bcast(path_to_batch, root=0)
        path_to_tmp      = COMM.bcast(path_to_tmp, root=0)
        superun          = COMM.bcast(superun, root=0)
        n_managers       = COMM.bcast(n_managers, root=0)
        df_datasets      = COMM.bcast(df_datasets, root=0)
        df_complete_path = COMM.bcast(df_complete_path, root=0)

        orchestrator = orc.SimulationsOrchestrator(
            args=self.args,
            list_datasets=list_datasets,
            list_hash=list_hash,
            n_cells=n_cells,
            cells_to_plots=cells_to_plots,
            genome=genome,
            filament=filament,
            donors=donors,
            path_to_batch=path_to_batch,
            path_to_tmp=path_to_tmp,
            superun=superun,
            n_managers=n_managers,
            df_datasets=df_datasets,
            df_complete_path=df_complete_path,
        )

        orchestrator.run()

class Compare(AbstractCommand):
    """
    Compare the k-mer composition of different genomic variants of a filament sequence.

    Usage:
        compare -B BATCH_DIR

    Arguments:

        -B BATCH_DIR, --batch BATCH_DIR         Path to the batch directory containing all the simulations

    """

    def execute(self):
        batch_dir = self.args["--batch"]
        ut.check_if_exists(batch_dir )

        cp.run(batch_root_dir=batch_dir)

        pass
