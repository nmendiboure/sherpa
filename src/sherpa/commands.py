"""Command line interface for the sherpa package"""

import cProfile
import itertools
import json
import os
import re
import shutil
from datetime import datetime
from os.path import exists, join, basename
from typing import Any, Optional

import numpy as np
import pandas as pd
import yaml
from docopt import docopt
from mpi4py import MPI
from numpy.lib.npyio import NpzFile
from scipy.stats import qmc

import sherpa.aggregate as ag
import sherpa.classes.donor as dn
import sherpa.classes.filament as fl
import sherpa.classes.genome as ge
import sherpa.classes.kinetics as kn
import sherpa.classes.orchestrator as orc
import sherpa.kmerization as km
import sherpa.utils as ut

# MPI
COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()

WORK_REQUEST = 1
WORK = 2
TERMINATE = 3
ERROR = 4



# Keys that must not feed the simulation UID hash.
# - ``n_timepoints`` is now derived from (n_hours, dt) by TimeGrid; hashing
#   it would double-count the time-discretization choice and conflict with
#   the dataset-level merge logic. ``n_hours`` and ``dt`` remain hashed as
#   primary inputs.
_UID_IGNORE_KEYS = {
    "n_cells",
    "seed_zero",
    "capture_every",
    "capture_every_min",
    "force_seed",
    "ksize",
    "binning",
    "n_timepoints",
}


def _sanitize_param(k, v):
    if k in ut.DF_PARAMS.index:
        if ut.DF_PARAMS.loc[k, "type"] == "int":
            return int(v)
        elif ut.DF_PARAMS.loc[k, "type"] == "float":
            return float(v)
    return v


def _u_to_index(u: float, m: int) -> int:
    """Map u in [0, 1) to an index in [0, m-1] without bias."""
    # QMC sample is in [0,1), but be defensive
    if u <= 0.0:
        return 0
    if u >= 1.0:
        u = np.nextafter(1.0, 0.0)
    idx = int(u * m)
    return min(max(idx, 0), m - 1)


def _build_balanced_index_stream(m: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """
    Create a length-n index stream with near-uniform counts over 0..m-1.
    Example: if n=1000, m=10 -> each level appears ~100 times.
    """
    base = np.repeat(np.arange(m, dtype=int), n // m)
    rem = rng.permutation(np.arange(m, dtype=int))[: (n - base.size)]
    idx = np.concatenate([base, rem], axis=0)
    rng.shuffle(idx)
    return idx


def _next_pow2(n: int) -> int:
    """Smallest power of 2 >= max(n, 1)."""
    return 1 << max(0, (max(int(n), 1) - 1).bit_length())


def _qmc_grid_sampling(
    data,
    grids,
    fixed_params,
    param_keys,
    ignore_keys,
    set_of_uid,
    list_datasets,
    budget: int,
    cursor_start: int = 0,
    stride: Optional[int] = None,
    oversample_factor: float = 3.0,
):
    # MODE: qmc (scrambled Sobol). NOT a Saltelli design; cannot be used
    # to compute variance-based Sobol indices Si / STi.
    #
    # cursor_start  : where to start in the Sobol stream (fast_forward).
    # stride        : max number of Sobol points consumed in this draw.
    #                 Auto-sized from budget * oversample_factor if None.
    # set_of_uid    : pre-populated with UIDs to exclude (from --existing).
    #                 Grid-snap collisions are tracked separately.

    if stride is None:
        stride = int(budget * oversample_factor)
    stride = _next_pow2(stride)

    seed = int(data["parameters"]["seed_zero"])
    sampler = qmc.Sobol(d=len(param_keys), scramble=True, seed=seed)
    if cursor_start > 0:
        sampler.fast_forward(cursor_start)

    print(f"[CMD] :: [INFO ] : QMC draw  cursor=[{cursor_start}, {cursor_start + stride})  "
          f"target={budget} unique  d={len(param_keys)}  seed={seed}")

    sample = sampler.random(stride)

    grid_arr = {k: np.asarray(grids[k]) for k in param_keys}
    grid_len = {k: int(grid_arr[k].size) for k in param_keys}
    for k in param_keys:
        if grid_len[k] < 2:
            raise ValueError(f"[CMD] Grid for '{k}' must contain at least 2 values.")

    seen_in_draw: set = set()
    n_added = 0
    n_collisions = 0
    n_excluded = 0
    n_consumed = 0

    for row in sample:
        n_consumed += 1
        param_set = {key: grid_arr[key][_u_to_index(float(row[i]), grid_len[key])]
                     for i, key in enumerate(param_keys)}

        full_params = fixed_params.copy()
        full_params.update(param_set)
        full_params = {k: _sanitize_param(k, v) for k, v in full_params.items()}

        sub_dict = {k: v for k, v in full_params.items() if k not in ignore_keys}
        uid = ut.get_unique_hashuid(sub_dict)

        if uid in seen_in_draw:
            n_collisions += 1
            continue
        if uid in set_of_uid:
            n_excluded += 1
            continue

        seen_in_draw.add(uid)
        set_of_uid.add(uid)
        new_data = data.copy()
        new_data["parameters"] = full_params
        list_datasets.append(new_data)
        n_added += 1

        if n_added >= budget:
            break

    cursor_end = cursor_start + n_consumed

    if n_added < budget:
        raise RuntimeError(
            f"[CMD] QMC stride exhausted: produced {n_added}/{budget} unique datasets "
            f"from {n_consumed} Sobol points (cursor {cursor_start}..{cursor_end}, "
            f"collisions={n_collisions}, excluded_by_existing={n_excluded}). "
            f"Increase --stride or oversample_factor, or reduce -B/--budget."
        )

    print(f"[CMD] :: [INFO ] : QMC done  unique={n_added}  collisions={n_collisions}  "
          f"excluded={n_excluded}  consumed={n_consumed}  cursor_end={cursor_end}")

    try:
        from collections import Counter
        print("[CMD] :: [INFO ] : QMC marginal counts (per param):")
        for k in param_keys:
            vals = [d["parameters"][k] for d in list_datasets[-n_added:]]
            c = Counter(vals)
            print(f"  - {k:<18s}  n_levels={len(c):3d}  "
                  f"min={min(c.values()):4d}  max={max(c.values()):4d}  "
                  f"mean={np.mean(list(c.values())):6.2f}  "
                  f"median={np.median(list(c.values())):6.2f}  "
                  f"std={np.std(list(c.values())):6.2f}")
    except Exception:
        pass

    meta = {
        "cursor_start"     : cursor_start,
        "cursor_end"       : cursor_end,
        "stride_allocated" : stride,
        "n_unique"         : n_added,
        "n_collisions"     : n_collisions,
        "n_excluded"       : n_excluded,
    }
    return list_datasets, meta


def create_dataset(
        data: dict,
        mode: str = "sequential",
        max_n_comb: Optional[int] = None,
        df_existing_params: Optional[pd.DataFrame] = None,
        oversample_factor: Optional[float] = 3.0,
        cursor_start: int = 0,
        stride: Optional[int] = None,
) -> tuple[list[dict], Optional[dict]]:
    """
    Create a list of datasets (simulation parameter sets) using one of three modes.

    Modes
    -----
    - "sequential" : 1-to-1 matching of parameter lists.
    - "qmc"        : scrambled Sobol design snapped onto the discrete grids.
                     Extensible via cursor_start (fast_forward). NOT a Saltelli
                     design -- cannot compute variance-based Sobol indices.
    - "factorial"  : full factorial design (all combinations across all lists).

    QMC extensibility
    -----------------
    The Sobol stream is fully determined by (d, seed_zero, scramble=True).
    A run consumes the contiguous range [cursor_start, cursor_start + stride)
    of that stream and produces `max_n_comb` unique grid-snapped datasets
    (raises if the stride is too small). Use cursor_start to extend a previous
    design without re-drawing it.

    `df_existing_params` excludes UIDs from *any* origin (different yaml, other
    runs, manual grid). It is orthogonal to cursor_start.

    Returns
    -------
    (list_datasets, qmc_meta)
        qmc_meta is a dict for mode="qmc", None otherwise.
    """

    if mode not in {"sequential", "qmc", "factorial"}:
        raise ValueError(
            f"Invalid mode='{mode}'. "
            "Allowed: sequential, qmc, factorial."
        )

    if mode in {"qmc", "factorial"}:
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
        return [data], None

    param_keys   = list(variable_params.keys())
    param_values = list(variable_params.values())

    n_full = int(np.prod([len(v) for v in param_values]))
    ignore_keys = _UID_IGNORE_KEYS

    print(f"[CMD] :: [INFO ] : Found {len(param_keys)} variable parameters")
    print(f"[CMD] :: [INFO ] : Full factorial size would be: {n_full}")

    # ----------------------------------
    # Exclusion: hash existing parameter sets (without ignore_keys)
    # ----------------------------------
    set_of_uid: set[str] = set()
    margin_points = 0
    if df_existing_params is not None and not df_existing_params.empty:
        margin_points = len(df_existing_params)

        # seed_zero consistency (for QMC additivity)
        existing_seed_zero = set(df_existing_params["seed_zero"].unique())
        if len(existing_seed_zero) != 1:
            raise ValueError("Existing parameters dataframe must have a single unique seed_zero value.")

        if existing_seed_zero.pop() != fixed_params.get("seed_zero"):
            raise ValueError(
                "Existing parameters seed_zero does not match current fixed seed_zero. "
                "Cannot ensure proper exclusion of existing parameter sets and additive datasets."
            )

        print("[CMD] :: [INFO ] : Excluding already-run parameter sets")

        if "uid" in df_existing_params.columns:
            set_of_uid = set(df_existing_params["uid"].tolist())
        else:
            for _, row in df_existing_params.iterrows():
                uid_dict = {
                    k: _sanitize_param(k, row[k])
                    for k in row.index if k not in ignore_keys and k != "uid"
                }
                uid = ut.get_unique_hashuid(uid_dict)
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

            new_params = {k: _sanitize_param(k, v) for k, v in new_params.items()}
            sub_dict = {k: v for k, v in new_params.items() if k not in ignore_keys}
            uid = ut.get_unique_hashuid(sub_dict)

            if uid in set_of_uid:
                continue

            set_of_uid.add(uid)
            new_data = data.copy()
            new_data["parameters"] = new_params
            list_datasets.append(new_data)
            n_added += 1

        print(f"[CMD] :: [INFO ] : {n_added} sequential datasets retained (after exclusion)")
        return list_datasets, None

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
            new_params = {k: _sanitize_param(k, v) for k, v in new_params.items()}

            sub_dict = {k: v for k, v in new_params.items() if k not in ignore_keys}
            uid = ut.get_unique_hashuid(sub_dict)

            if uid in set_of_uid:
                continue

            set_of_uid.add(uid)
            new_data = data.copy()
            new_data["parameters"] = new_params
            list_datasets.append(new_data)
            n_added += 1

        print(f"[CMD] :: [INFO ] : {n_added} factorial datasets retained (after exclusion)")
        return list_datasets, None

    # ------------------------------------------------------------------
    # MODE: qmc
    # ------------------------------------------------------------------

    list_datasets, qmc_meta = _qmc_grid_sampling(
        data=data,
        grids=grids,
        fixed_params=fixed_params,
        param_keys=param_keys,
        ignore_keys=ignore_keys,
        set_of_uid=set_of_uid,
        list_datasets=list_datasets,
        budget=max_n_comb,
        cursor_start=cursor_start,
        stride=stride,
        oversample_factor=oversample_factor,
    )

    return list_datasets, qmc_meta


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
    hicmap: np.ndarray = kmerus["hic"]
    chr_bins: list[str] = [str(b) for b in kmerus["chr_bins"]]
    zero_contacts_bins: list[int] = list(np.where(np.all(hicmap == 0., axis=0))[0])

    # Creating genome — use cooler bins directly so indices match the kmer/hic matrices
    genome: ge.Genome = ge.Genome(
        fasta_path=path_to_fasta,
        binsize=binning,
        blacklist_idx=zero_contacts_bins,
        chr_bins=chr_bins,
    )

    # Creating filament
    flt_conf                = yaml_data["filament"]
    flt_name, flt_sequence  = flt_conf["name"], flt_conf["sequence"]
    dsb_chr, dsb_pos        = flt_conf["dsb_pos"].split(":")
    dsb_bin                 = dsb_chr + ":" + str(int(dsb_pos) // binning * binning)
    dsb_bin_idx             = genome.bins_to_idx[dsb_bin]

    params                  = yaml_data["parameters"]

    # ------------------------------------------------------------------
    # Time grid. build_time_grid resolves capture_every from either
    # capture_every_min (preferred) or capture_every (legacy steps),
    # raises if both are present and inconsistent, and snaps n_timepoints
    # to a multiple of capture_every. We echo all derived values back into
    # params so parameters_space.tsv / aggregate / plots see concrete ints.
    # ------------------------------------------------------------------
    time_grid               = kn.build_time_grid(params)
    n_timepoints            = time_grid.n_timepoints
    capture_every           = time_grid.capture_every
    params["n_timepoints"]      = n_timepoints
    params["capture_every"]     = capture_every
    params["capture_every_min"] = capture_every * time_grid.dt_minutes

    kmer_spacing            = params["kmer_spacing"]
    hic_epsilon             = params["hic_epsilon"]

    if RANK == 0:
        print(
            f"[CMD] :: [INFO ] : Time grid -> n_hours={time_grid.n_hours}"
            f" (eff={time_grid.effective_n_hours:.4f}), "
            f"dt={time_grid.dt_seconds}s ({time_grid.dt_minutes:.4f} min), "
            f"n_timepoints={n_timepoints}, "
            f"capture_every={capture_every} steps "
            f"(= {params['capture_every_min']:.2f} min)",
            flush=True,
        )

        # Calibration diagnostics: emitted once on RANK 0 (not per Simu)
        # to keep MPI logs readable. r_ext is excluded because extension
        # is deterministic in the new model -- no per-step Bernoulli, no
        # mu = r * dt / 60 to check. For Sobol sweeps where a rate is a
        # list, we diagnose the worst-case value to catch grid boundaries.
        def _worst_case(v):
            if isinstance(v, list):
                return max(float(x) for x in v) if v else 0.0
            return float(v)

        bernoulli_rates: dict[str, float] = {
            k: _worst_case(params[k])
            for k in ("r_bind", "r_unbind", "r_disrupt", "r_dloop", "r_jump", "r_recomb")
            if k in params
        }
        time_grid.diagnose_rates(bernoulli_rates)

    filament: fl.Filament = fl.Filament(
        name=flt_name,
        sequence=flt_sequence,
        ksize=ksize,
        kmer_spacing=kmer_spacing,
        n_timepoints=n_timepoints,
        capture_every=capture_every,
    )

    filament.setup_shared_data(
        kmerus=kmerus,
        hicmap=hicmap,
        dsb_bin_id=dsb_bin_idx,
        hic_epsilon=hic_epsilon
    )
    filament.freeze_shared_arrays()

    # Creating donor(s)
    donors: list[dn.Donor] = []
    donors_conf: list[dict] = yaml_data["donors"]
    for donor_idx, d in enumerate(donors_conf):
        new_donor           = dn.Donor.default()
        new_donor.id        = donor_idx
        new_donor.name      = d["name"]
        new_donor.chr       = d["chr"]
        new_donor.strand    = d["strand"]
        new_donor.start     = d["start"]
        new_donor.end       = d["end"]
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
        aggregate -s SIMU_DIR  [-f FORMAT] [--savez]

    Arguments:
        -s SIMU_DIR, --simu SIMU_DIR                        Path to the simu directory

    Options:
        -f FORMAT, --format FORMAT                          Format of the plots [default: pdf]

        --savez                                             Save aggregated data in .npz files [default: False]
    """

    def execute(self):
        if RANK == 0:
            if not exists(self.args["--simu"]):
                raise FileNotFoundError(f"Directory not found: {self.args['--simu']}")
            simu = self.args["--simu"]

            format_ = self.args["--format"]
        else:
            simu, format_, force = [None] * 5

        simu = COMM.bcast(simu, root=0)
        format_ = COMM.bcast(format_, root=0)

        ag.main(
            simu_dir=simu,
            plot_format=format_
        )

        if RANK == 0:
            print(f"[CMD] :: [DONE ] : Aggregation completed.")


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


class Kmerize(AbstractCommand):
    """
    Create an index for each possible k-mer from a genome and a multi-resolution
    Hi-C contact map stored in a .mcool file.

    Example with 8-mers: 4**8 = 65536 possible sequences.
    For each k-mer, we store:
    - its genomic occurrences on both forward and reverse strands
    - its per-bin occurrence counts across the genome
    - the Hi-C matrix at the requested resolution

    Usage:
        kmerize -b BINNING -g GENOME -k KSIZE -m MCOOL -o OUTPUT [-F] [--plot-hic] [--balanced]

    Arguments:
        -b BINNING, --binning BINNING
            Requested genomic binning. Must match one resolution present in the .mcool file.
            Examples: 1000bp, 1kb, 2kb, 5kb, 10kb, 20kb [default: 20kb]

        -g GENOME, --genome GENOME
            Path to the genome FASTA file.

        -k KSIZE, --ksize KSIZE
            Size of the k-mer [default: 8]

        -m MCOOL, --mcool MCOOL
            Path to the input .mcool file.

        -o OUTPUT, --output OUTPUT
            Path to the output directory.

    Options:
        -F, --force
            Force overwrite of the output NPZ file [default: False]

        --plot-hic
            Plot the Hi-C matrix used for k-merization [default: False]

        --balanced
            Use ICE-balanced Hi-C values from the .mcool file (requires a 'weight'
            column in the cooler bin table). If the column is missing, fall back
            to raw counts with a warning. [default: False]
    """

    def execute(self):
        km.kmerize(
            genome_path=self.args["--genome"],
            mcool_path=self.args["--mcool"],
            ksize=int(self.args["--ksize"]),
            force=self.args["--force"],
            binning=self.args["--binning"],
            plot=self.args["--plot-hic"],
            output_dir=self.args["--output"],
            use_balanced=self.args["--balanced"],
        )

class Merge(AbstractCommand):
    """
    Merge multiple batches of simulations into a single analysis-ready directory.

    Simulations are NOT relocated. A manifest.tsv records, per uid, the absolute
    sim_path of its extracted <uid>/ directory plus provenance (shard / hpc layout,
    chunk, shard). The final completed_datasets.tsv is the concatenation of every
    leaf's completed_datasets.tsv.

    Run `sherpa extract` first: the loader reads each sim from its <uid>/ directory.
    Leaf batches are auto-detected under each -b directory whatever the nesting depth
    (flat HPC run, or shard_*/ sub-directories of a sliding-cursor QMC study), so the
    same command works for both layouts.

    Usage:
        merge -o OUTPUT -b BATCH_DIRS...

    Arguments:
        -o OUTPUT, --output OUTPUT                   Output directory for the merged batch.
                                                     Will hold completed_datasets.tsv,
                                                     parameters_space.tsv, manifest.tsv,
                                                     config.yaml and an analysis/ folder.

        -b BATCH_DIRS..., --batch BATCH_DIRS...      One or more batch directories to merge
                                                     (repeatable). Pass e.g. the three
                                                     batch_qmc_* dirs; each is scanned
                                                     recursively for its leaf batches.
    """

    def execute(self):
        outdir     = self.args["--output"]
        batch_dirs = self.args["--batch"]

        if not outdir:
            raise ValueError("You must provide an output directory with -o / --output.")
        if not batch_dirs:
            raise ValueError("You must provide at least one batch directory with -b / --batch.")

        ut.merge_simulations(
            batch_roots=[os.path.abspath(b) for b in batch_dirs],
            output_dir=outdir,
        )

class Extract(AbstractCommand):
    """
    Extract <uid>.tar.gz simulation archives in place, each into a sibling <uid>/
    directory (<leaf>/<uid>/records/...), so the loader can read them straight from
    disk without going through the archive.

    Leaf batches are auto-detected under each -b directory whatever the nesting depth
    (flat HPC run, or shard_*/ sub-directories), exactly like `merge`. Extraction is
    idempotent (already-extracted sims are skipped) and parallel.

    WARNING: by default each .tar.gz is REMOVED once it has extracted successfully
    (per-archive, only on success). Pass --keep-tar to keep the archives.

    Usage:
        extract -b BATCH_DIRS... [--keep-tar] [--workers WORKERS]

    Arguments:
        -b BATCH_DIRS..., --batch BATCH_DIRS...      One or more batch directories to scan
                                                     for archives (repeatable). Pass e.g.
                                                     the three batch_qmc_* dirs.

    Options:
        --keep-tar                                   Keep each <uid>.tar.gz after extraction.
                                                     By default archives are deleted on
                                                     successful extraction. [default: False]

        --workers WORKERS                            Process-pool size for parallel extraction.
                                                     [default: None]
    """

    def execute(self):
        batch_dirs = self.args["--batch"]
        keep_tar   = bool(self.args["--keep-tar"])

        raw_workers = self.args.get("--workers")
        workers = None if raw_workers in (None, "None") else int(raw_workers)

        if not batch_dirs:
            raise ValueError("You must provide at least one batch directory with -b / --batch.")

        ut.extract_simulations(
            batch_roots=[os.path.abspath(b) for b in batch_dirs],
            keep_tar=keep_tar,
            workers=workers,
        )

class Profile(AbstractCommand):
    """
    Profile one simulation.

    Usage:
        profile -f FASTA -k KMERUS -o OUTPUT -y YAML [-A]

    Arguments:
        -f FASTA, --fasta FASTA                 Path to the genome fasta file

        -k KMERUS, --kmerus KMERUS              Path to the kmerus file

        -o OUTDIR, --outdir OUTDIR              Path to the output directory

        -y YAML, --yaml YAML                    Path to YAML configuration input file.

    Options:
        -A, --aggregate                         Aggregate the results of the simulation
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

        list_datasets, _ = create_dataset(data=yaml_data, mode="sequential")
        n_cells = yaml_data["parameters"]["n_cells"]

        np.random.seed(42)
        cells_to_plots = np.array([])

        params = list_datasets[0]["parameters"]
        sub_params = {k: v for k, v in params.items() if k not in _UID_IGNORE_KEYS}
        list_hash = [ut.get_unique_hashuid(data=sub_params)]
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

class Run(AbstractCommand):
    """
    Run the simulations with MPI on the number of cells.

    Usage:
        run  -f FASTA -k KMERUS -o OUTPUT -y YAML
        [-A] [-B INT] [-C]
        [-E DATAFRAME...] [-m MODE]
        [-N NAME] [-P ON] [--keep-traj] [-T TMPDIR]
        [-c CURSOR] [--shard-id ID] [--n-shards K] [--stride S]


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

        -K, --keep-traj                         Keep all individual files (occupancy, trajectories, statistics)
                                                By default, they are removed once aggregated, to save space.

        -m MODE, --mode MODE                    Modes to run the simulations batch.
                                                Options are:
                                                "sequential" : run the simulations in sequential mode
                                                    (1-to-1 match across parameter lists). Lists must have the same length.
                                                "qmc" : quasi-Monte-Carlo space-filling design (Sobol sequence
                                                    snapped on the discrete grids). For exploration and surrogate
                                                    training. NOT a Saltelli design for variance-based Sobol indices.
                                                "factorial" : run the simulations in combinatorial with no space reduction.
                                                    All combinations across parameter lists are created. Be very careful,
                                                    as the number of combinations can explode very quickly.
                                                [default: sequential]

        -N NAME, --name NAME                    Name of the batch (used for custom name, otherwise timestamp is used)
                                                [default: None]

        -P ON, --parallelize-on ON              Choose to parallelize over cells (replicate of a same dataset)
                                                or over datasets themselves.

        -T TMPDIR, --tmpdir TMPDIR              TMP dir to store some simulations.
                                                This option should be considered only on cluster.
                                                This option only work with parallelization over datasets (see -P).
                                                TMPDIR is in general the SSD attached to each node, for fast IOPS.
                                                At the end of a simulation, data are moved to mandatory output dir (-o Argument). [default: None]

        -c CURSOR, --cursor-start CURSOR        QMC only. Advance the Sobol stream by CURSOR points before drawing.
                                                Use this to extend a previous batch: pass the cursor_end of the
                                                previous run (see sobol_design.json). [default: 0]

        --shard-id ID                           QMC only. Index of this shard (0-based). Implies cursor-start =
                                                shard-id * stride. Mutually exclusive with --cursor-start. [default: 0]

        --n-shards K                            QMC only. Total number of shards in the study. Used together
                                                with --shard-id. [default: 1]

        --stride S                              QMC only. Number of Sobol points consumed in this draw.
                                                Defaults to next_pow2(budget * 3). All shards of a study MUST
                                                share the same stride for the union to be a clean Sobol prefix. [default: None]

    """

    def execute(self):

        parallelize_on = self.args["--parallelize-on"]
        if parallelize_on not in {"cells", "datasets"} and SIZE > 1:
            raise ValueError(
                "Script executed with MPI, you must choose to parallelize either on cells or datasets. "
                "Use --parallelize-on cells|datasets or run without MPI."
            )

        mode = self.args["--mode"]  # "sequential", "qmc", "factorial"
        if mode not in {"sequential", "qmc", "factorial"}:
            raise ValueError(
                f"Unknown mode: {mode}. "
                "Allowed: sequential, qmc, factorial."
            )

        # Parse budget (relevant for combinatorial modes)
        raw_budget = self.args["--budget"]
        try:
            budget = int(raw_budget)
        except (TypeError, ValueError):
            raise ValueError(f"--budget must be an integer (got '{raw_budget}')")

        if budget <= 0:
            raise ValueError(f"--budget must be > 0 (got {budget})")

        # Parse QMC cursor / shard options
        def _opt_int(key, default):
            raw = self.args.get(key)
            if raw is None or raw == "None":
                return default
            try:
                return int(raw)
            except (TypeError, ValueError):
                raise ValueError(f"{key} must be an integer (got '{raw}')")

        cursor_start_cli = _opt_int("--cursor-start", 0)
        shard_id         = _opt_int("--shard-id", 0)
        n_shards         = _opt_int("--n-shards", 1)
        stride_cli       = _opt_int("--stride", None)

        if n_shards < 1 or shard_id < 0 or shard_id >= n_shards:
            raise ValueError(f"Invalid shard config: --shard-id={shard_id}, --n-shards={n_shards}")

        if cursor_start_cli < 0:
            raise ValueError(f"--cursor-start must be >= 0 (got {cursor_start_cli})")

        if mode != "qmc" and (cursor_start_cli != 0 or n_shards > 1 or stride_cli is not None):
            raise ValueError("--cursor-start / --shard-id / --n-shards / --stride are only valid with -m qmc.")

        # Effective stride and cursor_start. cursor_start_cli acts as a chunk
        # offset (e.g. across successive 8-shard submissions); shard_id * stride
        # is the within-chunk offset. Both compose linearly.
        if mode == "qmc":
            stride_effective = stride_cli if stride_cli is not None else _next_pow2(int(budget * 3.0))
            cursor_start     = cursor_start_cli + shard_id * stride_effective
        else:
            stride_effective = None
            cursor_start     = 0

        # Parse existing parameter spaces (for additivity)
        existing_df_paths = self.args.get("--existing") or []
        existing_df_list: list[pd.DataFrame] = []
        for p in existing_df_paths:
            if not exists(p):
                raise FileNotFoundError(f"--existing file not found: {p}")
            existing_df_list.append(pd.read_csv(p, sep="\t", dtype={"uid": str}))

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

            list_datasets, qmc_meta = create_dataset(
                data=yaml_data,
                mode=mode,
                max_n_comb=max_n_comb,
                df_existing_params=existing_df,
                cursor_start=cursor_start,
                stride=stride_effective,
            )

            if mode == "qmc" and qmc_meta is not None:
                qmc_meta.update({
                    "seed_zero" : int(yaml_data["parameters"]["seed_zero"]),
                    "dim"       : len([k for k, v in yaml_data["parameters"].items() if isinstance(v, list)]),
                    "param_keys": [k for k, v in yaml_data["parameters"].items() if isinstance(v, list)],
                    "scramble"  : True,
                    "shard_id"  : shard_id,
                    "n_shards"  : n_shards,
                    "budget"    : budget,
                })
                sidecar = join(path_to_batch, "sobol_design.json")
                with open(sidecar, "w", encoding="utf-8") as fh:
                    json.dump(qmc_meta, fh, indent=2)
                print(f"[CMD] :: [INFO ] : Sobol design metadata written to {sidecar}", flush=True)

            n_datasets = len(list_datasets)
            n_cells = yaml_data["parameters"]["n_cells"]
            n_cells_to_plot = yaml_data["plots"]["traj"]["n"]

            if n_cells_to_plot > n_cells:
                n_cells_to_plot = n_cells

            np.random.seed(42)
            cells_to_plots = np.random.choice(n_cells, n_cells_to_plot, replace=False)

            print(f"[CMD] :: [INFO ] : {n_datasets} datasets", flush=True)
            print(f"[CMD] :: [INFO ] : {n_cells} replicates per dataset", flush=True)
            print(f"[CMD] :: [INFO ] : {n_cells_to_plot} individual trajectories to plot : {cells_to_plots}", flush=True)
            print(f"[CMD] :: [INFO ] : {SIZE} available cores", flush=True)

            list_hash: list[str] = []
            rows: list[dict[str, Any]] = []
            used_uids: set[int] = set()
            for i in range(n_datasets):
                params = list_datasets[i]["parameters"]
                sub_params = {k: v for k, v in params.items() if k not in _UID_IGNORE_KEYS}
                uid = ut.get_unique_hashuid(data=sub_params, used=used_uids)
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
            df_datasets=df_datasets,
            df_complete_path=df_complete_path,
        )

        orchestrator.run()

class Stats(AbstractCommand):
    """
    Build the per-simulation sensitivity table (parameters x ~138 scalar metrics) for
    a merged batch (with manifest.tsv) or a single extracted batch.

    Streaming: each sim is loaded and reduced to its metrics in one pass, so only the
    small per-sim records are kept -- low RAM, no pickle cache. Writes
    <batch>/analysis/statistics/stats_summary.tsv (+ _lite). Idempotent: a re-run
    reuses the existing summary unless --recompute.

    Usage:
        stats -b BATCH_DIR [-o OUTDIR] [-t THREADS] [--recompute]

    Arguments:
        -b BATCH_DIR, --batch BATCH_DIR     Merged dir (manifest.tsv) or an extracted batch dir.

    Options:
        -o OUTDIR, --output OUTDIR          Output dir for the tables. [default: None]

        -t THREADS, --threads THREADS       Number of worker processes. [default: 8]

        --recompute                         Recompute even if stats_summary.tsv already
                                            covers every sim. [default: False]
    """

    def execute(self):
        import sherpa.analysis.reduce.stats as st   # lazy: pulls matplotlib only when used

        batch = self.args["--batch"]
        ut.check_if_exists(batch)

        outdir = self.args["--output"]
        outdir = None if outdir in (None, "None") else outdir

        st.main(
            batch_dir=batch,
            output_dir=outdir,
            n_threads=int(self.args["--threads"]),
            do_heatmaps=False,
            recompute=bool(self.args["--recompute"]),
        )

class Calibrate(AbstractCommand):
    """
    Score every simulation against the experimental WT DLC + DLE curves (streaming):
    a per-sim distance-to-WT, written as per-donor score tables under
    <batch>/analysis/calibration/. Pareto + surrogate + active-learning come next.

    Usage:
        calibrate -b BATCH_DIR --dlc EXP_DLC --dle EXP_DLE [-o OUTDIR] [-t THREADS] [--recompute] [--plot] [--top-n N]

    Arguments:
        -b BATCH_DIR, --batch BATCH_DIR     Merged dir (manifest.tsv) or an extracted batch dir.

        --dlc EXP_DLC                       Experimental DLC TSV (time_hour/time_frac/mean/sd).

        --dle EXP_DLE                       Experimental DLE TSV (time_hour/time_frac/mean/sd).

    Options:
        -o OUTDIR, --output OUTDIR          Output dir. [default: None]

        -t THREADS, --threads THREADS       Number of worker processes. [default: 8]

        --recompute                         Recompute even if score tables exist. [default: False]

        --plot                              Also draw best-fit overlays (top-N simulated curves vs
                                            WT) under analysis/figures/bestfit_*.<fmt>. [default: False]

        --top-n N                           How many best fits to overlay with --plot. [default: 12]
    """

    def execute(self):
        import sherpa.analysis.reduce.distances as dist

        batch = self.args["--batch"]
        ut.check_if_exists(batch)
        ut.check_if_exists(self.args["--dlc"])
        ut.check_if_exists(self.args["--dle"])

        outdir = self.args["--output"]
        outdir = None if outdir in (None, "None") else outdir

        dist.main(
            batch_dir=batch,
            exp_dlc=self.args["--dlc"],
            exp_dle=self.args["--dle"],
            output_dir=outdir,
            n_threads=int(self.args["--threads"]),
            recompute=bool(self.args["--recompute"]),
        )

        if bool(self.args["--plot"]):
            import sherpa.analysis.figures.bestfit as bestfit
            bestfit.main(
                batch_dir=batch,
                exp_dlc=self.args["--dlc"],
                exp_dle=self.args["--dle"],
                calib_dir=outdir,
                top_n=int(self.args["--top-n"]),
            )

class Ecdf(AbstractCommand):
    """
    Quantitative ECDF analysis of the cumulative recombination/D-loop dynamics: stream
    each sim's ECDF curves (only the requested event keys are kept in RAM) and produce
    univariate (population ECDFs binned by parameter) + bivariate (t-fraction heatmaps
    over parameter pairs) figures under <batch>/analysis/ecdf/.

    Usage:
        ecdf -b BATCH_DIR [-d DONOR] [-o OUTDIR] [-t THREADS] [-f FORMAT]

    Arguments:
        -b BATCH_DIR, --batch BATCH_DIR     Merged dir (manifest.tsv) or an extracted batch dir.

    Options:
        -d DONOR, --donor DONOR             Donor name for the event keys (defaults to the
                                            first configured donor). [default: None]

        -o OUTDIR, --output OUTDIR          Output dir. [default: None]

        -t THREADS, --threads THREADS       Number of worker processes. [default: 8]

        -f FORMAT, --format FORMAT          Figure format. [default: png]
    """

    def execute(self):
        import sherpa.analysis.reduce.ecdf as ecdf

        batch = self.args["--batch"]
        ut.check_if_exists(batch)

        donor = self.args["--donor"]
        donor = None if donor in (None, "None") else donor
        outdir = self.args["--output"]
        outdir = None if outdir in (None, "None") else outdir

        ecdf.main(
            batch_dir=batch,
            output_dir=outdir,
            donor=donor,
            n_threads=int(self.args["--threads"]),
            plot_format=self.args["--format"],
        )

class Infer(AbstractCommand):
    """
    Simulation-based inference on the calibration scores: Pareto front (DLC vs DLE),
    ABC approximate posterior + per-parameter identifiability, and an active-learning
    next-batch suggestion (dual-head RF surrogate, with CV R^2 reported). Outputs under
    <batch>/analysis/inference/. Run `sherpa calibrate` first.

    Usage:
        infer -b BATCH_DIR [-o OUTDIR] [--dlc EXP_DLC] [--dle EXP_DLE] [--accept-frac FRAC] [--n-keep N] [-t THREADS]

    Arguments:
        -b BATCH_DIR, --batch BATCH_DIR     Merged dir (manifest.tsv) or an extracted batch dir.

    Options:
        -o OUTDIR, --output OUTDIR          Output dir. [default: None]

        --dlc EXP_DLC                       Experimental DLC TSV; with --dle, also draws the
                                            posterior-predictive figure. [default: None]

        --dle EXP_DLE                       Experimental DLE TSV. [default: None]

        --accept-frac FRAC                  ABC acceptance fraction (top-x of combined distance).
                                            [default: 0.05]

        --n-keep N                          Number of next-batch suggestions. [default: 50]

        -t THREADS, --threads THREADS       RF jobs (-1 = all cores). [default: -1]
    """

    def execute(self):
        import sherpa.analysis.inference.pareto as pareto
        import sherpa.analysis.inference.abc as abc
        import sherpa.analysis.inference.active as active

        batch = self.args["--batch"]
        ut.check_if_exists(batch)
        outdir = self.args["--output"]
        outdir = None if outdir in (None, "None") else outdir

        pareto.main(batch, output_dir=outdir)
        abc.main(batch, output_dir=outdir, accept_frac=float(self.args["--accept-frac"]))
        active.main(batch, output_dir=outdir, n_keep=int(self.args["--n-keep"]),
                    n_threads=int(self.args["--threads"]))

        import sherpa.analysis.sensitivity.sloppy as sloppy
        import sherpa.analysis.figures.phase_diagram as phase
        sloppy.main(batch, output_dir=outdir)
        phase.main(batch, output_dir=outdir)

        dlc, dle = self.args["--dlc"], self.args["--dle"]
        if dlc not in (None, "None") and dle not in (None, "None"):
            import sherpa.analysis.figures.predictive as ppc
            ppc.main(batch, exp_dlc=dlc, exp_dle=dle, output_dir=outdir)

class Sensitivity(AbstractCommand):
    """
    Quantitative sensitivity of the DLC+DLE calibration fit to the parameters: a CV-validated
    RF emulator -> Sobol S1/ST + 2-way interactions, Borgonovo delta and RF permutation
    importance, plus the encoded structural couplings (ratios + the D-loop-size floor).
    Outputs under <batch>/analysis/sensitivity/ (+ a sensitivity figure). Run `sherpa calibrate` first.

    Usage:
        sensitivity -b BATCH_DIR [-o OUTDIR] [--n-sobol N] [-t THREADS]

    Arguments:
        -b BATCH_DIR, --batch BATCH_DIR     Merged dir (manifest.tsv) or an extracted batch dir.

    Options:
        -o OUTDIR, --output OUTDIR          Output dir. [default: None]

        --n-sobol N                         Saltelli base sample size (power of 2). [default: 4096]

        -t THREADS, --threads THREADS       RF jobs (-1 = all cores). [default: -1]
    """

    def execute(self):
        import sherpa.analysis.sensitivity.variance as variance
        import sherpa.analysis.sensitivity.couplings as couplings
        import sherpa.analysis.sensitivity.predict as predict

        batch = self.args["--batch"]
        ut.check_if_exists(batch)
        outdir = self.args["--output"]
        outdir = None if outdir in (None, "None") else outdir
        nthr = int(self.args["--threads"])

        variance.main(batch, output_dir=outdir, n_sobol=int(self.args["--n-sobol"]), n_threads=nthr)
        couplings.main(batch, output_dir=outdir, n_threads=nthr)
        predict.main(batch, n_threads=nthr)


class Effects(AbstractCommand):
    """
    QUALITATIVE per-observable sensitivity (phase A, exploratory): model-free main-effect
    curves E[metric | parameter level] with bootstrap bands, for every (parameter, metric)
    pair, plus a clustered target-correlation map (de-redundification check). Reads ONLY
    the stats_summary table (run `sherpa stats` first) -- no calibration needed. Paper-ready
    PDF + PNG under <batch>/analysis/sensitivity/.

    Usage:
        effects -b BATCH_DIR [-o OUTDIR] [--all-metrics] [--n-boot N]

    Arguments:
        -b BATCH_DIR, --batch BATCH_DIR     Merged dir (manifest.tsv) or an extracted batch dir.

    Options:
        -o OUTDIR, --output OUTDIR          Output dir for the figures. [default: None]

        --all-metrics                       Use every metric column, not just the curated
                                            KEY_METRICS_FAMILIES targets. [default: False]

        --n-boot N                          Bootstrap resamples for the CI bands. [default: 400]
    """

    def execute(self):
        import sherpa.analysis.sensitivity.effects as effects

        batch = self.args["--batch"]
        ut.check_if_exists(batch)

        outdir = self.args["--output"]
        outdir = None if outdir in (None, "None") else outdir

        effects.main(
            batch,
            output_dir=outdir,
            all_metrics=bool(self.args["--all-metrics"]),
            n_boot=int(self.args["--n-boot"]),
        )


class Importance(AbstractCommand):
    """
    QUANTITATIVE per-observable sensitivity (phase A): signed Spearman ρ (monotone effect
    + direction) and RF permutation importance (total dependence, incl. non-monotone /
    interactions) of every parameter on every metric target, with a per-target CV R²
    trust gate. Reads ONLY the stats_summary table (run `sherpa stats` first) -- no
    calibration needed. Paper-ready 3-panel heatmap + table under <batch>/analysis/sensitivity/.

    Usage:
        importance -b BATCH_DIR [-o OUTDIR] [--all-metrics] [-t THREADS]

    Arguments:
        -b BATCH_DIR, --batch BATCH_DIR     Merged dir (manifest.tsv) or an extracted batch dir.

    Options:
        -o OUTDIR, --output OUTDIR          Output dir for the figure/table. [default: None]

        --all-metrics                       Score every metric column, not just the curated
                                            KEY_METRICS_FAMILIES targets. [default: False]

        -t THREADS, --threads THREADS       RF jobs (-1 = all cores). [default: -1]
    """

    def execute(self):
        import sherpa.analysis.sensitivity.importance as importance

        batch = self.args["--batch"]
        ut.check_if_exists(batch)

        outdir = self.args["--output"]
        outdir = None if outdir in (None, "None") else outdir

        importance.main(
            batch,
            output_dir=outdir,
            all_metrics=bool(self.args["--all-metrics"]),
            n_threads=int(self.args["--threads"]),
        )