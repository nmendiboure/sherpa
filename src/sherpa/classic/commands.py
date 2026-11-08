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

import sherpa.classic.aggregate as ag
import sherpa.classic.classes.donor as dn
import sherpa.classic.classes.filament as fl
import sherpa.classic.classes.genome as ge
import sherpa.classic.classes.kinetics as kn
import sherpa.classic.classes.orchestrator as orc
import sherpa.classic.kmerization as km
import sherpa.classic.utils as ut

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
        elif ut.DF_PARAMS.loc[k, "type"] == "bool":
            return v if isinstance(v, bool) else str(v).strip().lower() in ("true", "1")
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
        part_id: int = 0,
        n_parts: int = 1,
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

    Factorial partitioning
    ----------------------
    A full factorial grid is a fixed, finite list -- there is nothing to draw and
    no stream to advance. To spread it over several nodes it is enough to cut it
    into `n_parts` interleaved slices: part p keeps the retained points of rank
    p, p + n_parts, p + 2*n_parts, ... Each part enumerates the same grid in the
    same order, so the union of the parts is exactly the full design, with no
    overlap and no coordination between jobs. This is the factorial counterpart
    of QMC sharding, minus the stride/cursor bookkeeping.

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

    if n_parts < 1 or part_id < 0 or part_id >= n_parts:
        raise ValueError(f"Invalid part config: part_id={part_id}, n_parts={n_parts}")
    if n_parts > 1 and mode != "factorial":
        raise ValueError(f"Partitioning (n_parts > 1) is only supported in factorial mode (got '{mode}').")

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
        if n_parts > 1:
            print(f"[CMD] :: [INFO ] : Part {part_id}/{n_parts - 1} "
                  f"(round-robin slice of the retained grid)")

        n_retained = 0   # index in the full retained grid (identical in every part)
        n_added    = 0   # kept by THIS part
        for combo in itertools.product(*param_values):
            new_params = fixed_params.copy()
            new_params.update(dict(zip(param_keys, combo)))
            new_params = {k: _sanitize_param(k, v) for k, v in new_params.items()}

            sub_dict = {k: v for k, v in new_params.items() if k not in ignore_keys}
            uid = ut.get_unique_hashuid(sub_dict)

            if uid in set_of_uid:
                continue

            set_of_uid.add(uid)

            # Round-robin partition: part p keeps the retained points whose rank
            # is congruent to p mod n_parts. Every part enumerates the same grid
            # in the same order with the same exclusion set, so the parts are a
            # disjoint cover of the retained grid -- no overlap, nothing lost.
            # Interleaving (rather than contiguous blocks) keeps the parts
            # balanced in wall-time when the cost depends on a parameter that
            # varies slowly along the itertools.product order.
            keep = (n_retained % n_parts) == part_id
            n_retained += 1
            if not keep:
                continue

            new_data = data.copy()
            new_data["parameters"] = new_params
            list_datasets.append(new_data)
            n_added += 1

        if n_parts > 1:
            print(f"[CMD] :: [INFO ] : {n_added}/{n_retained} factorial datasets "
                  f"retained for part {part_id} (after exclusion)")
        else:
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
        # to keep MPI logs readable. r_elong is excluded because elongation
        # is deterministic in the new model -- no per-step Bernoulli, no
        # mu = r * dt / 60 to check. For Sobol sweeps where a rate is a
        # list, we diagnose the worst-case value to catch grid boundaries.
        def _worst_case(v):
            if isinstance(v, list):
                return max(float(x) for x in v) if v else 0.0
            return float(v)

        bernoulli_rates: dict[str, float] = {
            k: _worst_case(params[k])
            for k in ("r_on", "r_off1", "r_off2",
                      "r_dloop", "r_jump1_max", "r_jump2", "r_dext", "r_stop")
            if k in params
        }
        # kdext fires as n_dext steps of n_dext * r_dext each.
        if "r_dext" in params:
            bernoulli_rates["r_dext"] *= _worst_case(params.get("n_dext", 1))
        # koff2 is fastest on the shortest clean joint (l_min matched nt).
        if all(k in params for k in ("r_off2", "l_min", "l_half", "koff2_ref_nt")):
            def _lowest(v):
                return min(float(x) for x in v) if isinstance(v, list) else float(v)
            n_min = fl.n_triplets(int(_lowest(params["l_min"])), ksize)
            n_ref = fl.n_triplets(int(_worst_case(params["koff2_ref_nt"])), ksize)
            bernoulli_rates["koff2(l_min)"] = (
                _worst_case(params["r_off2"])
                * 2.0 ** (3.0 * (n_ref - n_min) / _lowest(params["l_half"]))
            )
        # strict_rates (YAML, default False): when True a "severe" tau-leaping
        # bias (mu >= 0.5) raises here and aborts the run at setup instead of
        # silently producing >20%-biased trajectories. Recommended for sweeps.
        strict_rates = bool(params.get("strict_rates", False))
        time_grid.diagnose_rates(bernoulli_rates, strict=strict_rates)

        # Filament onset (t_cut ~ Exp(t_cut_tau), then a resection front that
        # exposes the tract from its 3' end at r_resec) and the opening of the
        # cis confinement. A non-positive tau makes the exponential degenerate;
        # a tract still unresected at the horizon silently yields a run where
        # most of it never searches rather than an error.
        def _extremes(v):
            vals = [float(x) for x in v] if isinstance(v, list) else [float(v)]
            return min(vals), max(vals)

        cut_tau_lo, cut_tau_hi = _extremes(params["t_cut_tau"])
        resec_lo, _            = _extremes(params["r_resec"])
        tau_open_lo, _         = _extremes(params["tau_open"])
        if cut_tau_lo <= 0.0 or resec_lo <= 0.0:
            raise ValueError(
                f"t_cut_tau ({params['t_cut_tau']} min) and r_resec "
                f"({params['r_resec']} nt/min) must be > 0."
            )
        if tau_open_lo <= 0.0:
            raise ValueError(
                f"tau_open ({params['tau_open']}) must be > 0 min. It is the "
                f"Hill midpoint of the cis-confinement gate; 0 would divide by "
                f"zero at t = t_cut. To disable the gate, set it very small."
            )
        horizon_min = float(params["n_hours"]) * 60.0
        # Mean time to a fully resected tract = mean(t_cut) + size/r_resec; tau
        # IS the mean of an exponential. flt_sequence is in scope here (read
        # from the YAML above).
        resected_avg_hi = cut_tau_hi + len(flt_sequence) / resec_lo
        if resected_avg_hi >= horizon_min:
            print(
                f"[PRP] :: [WARN ] : mean full resection ({resected_avg_hi:.0f} min = "
                f"t_cut_tau {cut_tau_hi:.0f} + {len(flt_sequence)}nt / r_resec "
                f"{resec_lo:.0f}) >= the {horizon_min:.0f} min horizon: most cells "
                f"never expose the whole filament.",
                flush=True,
            )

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
        aggregate -s SIMU_DIR  [-f FORMAT] [-k KMERUS] [--savez]

    Arguments:
        -s SIMU_DIR, --simu SIMU_DIR                        Path to the simu directory

    Options:
        -f FORMAT, --format FORMAT                          Format of the plots [default: pdf]

        -k KMERUS, --kmerus KMERUS                          kmerus the simulation ran on, read for its Hi-C
                                                            by the 'position' plot only [default: None]

        --savez                                             Save aggregated data in .npz files [default: False]
    """

    def execute(self):
        if RANK == 0:
            if not exists(self.args["--simu"]):
                raise FileNotFoundError(f"Directory not found: {self.args['--simu']}")
            simu = self.args["--simu"]

            format_ = self.args["--format"]
            kmerus = self.args["--kmerus"]
            kmerus = None if kmerus in (None, "None") else kmerus
        else:
            simu, format_, kmerus = [None] * 3

        simu = COMM.bcast(simu, root=0)
        format_ = COMM.bcast(format_, root=0)
        kmerus = COMM.bcast(kmerus, root=0)

        ag.main(
            simu_dir=simu,
            plot_format=format_,
            kmerus_path=kmerus,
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
                                                     and config.yaml.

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

class Reduced(AbstractCommand):
    """
    Run the two-layer reduced model on one construction.

    usage:
        reduced -y=YAML -W=WALLS -Q=QMAP -H=HICMAP -o=OUT [-n=CELLS] [--seed=SEED] [--format=FORMAT] [--no-plots]
                [--equations] [--force] [--point=POINT] [--set=NAME_VALUE]...

    options:
        -y, --yaml=YAML         SHERPA yaml: parameters, plots
        -W, --walls=WALLS       walls cache folder
        -Q, --qmap=QMAP         qmap cache folder
        -H, --hicmap=HICMAP     hicmap cache folder
        -o, --out=OUT           folder of this run
        -n, --cells=CELLS       number of cells [default: 20000]
        --seed=SEED             random seed [default: 0]
        --format=FORMAT         format of the figures [default: png]
        --set=NAME_VALUE        NAME=VALUE, registry name, can repeat
        --no-plots              records only
        --equations             curves from the master equation: no cells, no noise, -n and --seed unused
        --force                 write over a folder that is not empty
        --point=POINT           SWEEP/UID, parameters of one point of a sweep, before any --set
    """

    def execute(self):
        from sherpa.reduced import run

        a = self.args
        argv = ["-y", a["--yaml"], "-W", a["--walls"], "-Q", a["--qmap"], "-H", a["--hicmap"], "-o", a["--out"],
                "-n", a["--cells"], "--seed", a["--seed"], "--format", a["--format"]]
        for item in a["--set"]:
            argv += ["--set", item]
        if a["--point"]:
            argv += ["--point", a["--point"]]
        run.main(argv + [flag for flag in ("--no-plots", "--equations", "--force") if a[flag]])


class Sweep(AbstractCommand):
    """
    Sweep the reduced model on one construction, by the master equation. A point solved is kept: the
    same command carries on, a bigger budget extends the plan.

    usage:
        sweep -y=YAML -W=WALLS -Q=QMAP -H=HICMAP -o=OUT -m=MODE [-B=BUDGET] [-j=JOBS] [--format=FORMAT]
              [--no-plots] [--set=NAME_VALUE]...

    options:
        -y, --yaml=YAML         SHERPA yaml: parameters, lists on what varies
        -W, --walls=WALLS       walls cache folder
        -Q, --qmap=QMAP         qmap cache folder
        -H, --hicmap=HICMAP     hicmap cache folder
        -o, --out=OUT           folder of this sweep
        -m, --mode=MODE         sequential, factorial or qmc, as in `sherpa run`
        -B, --budget=BUDGET     points of a qmc plan, most of a factorial one [default: 4000]
        -j, --jobs=JOBS         processes [default: 1]
        --format=FORMAT         format of the figure [default: png]
        --set=NAME_VALUE        NAME=VALUE[,VALUE...], registry name, can repeat; several values make it vary
        --no-plots              no figure
    """

    def execute(self):
        from sherpa.reduced import sweep

        a = self.args
        argv = ["-y", a["--yaml"], "-W", a["--walls"], "-Q", a["--qmap"], "-H", a["--hicmap"], "-o", a["--out"],
                "-m", a["--mode"], "-B", a["--budget"], "-j", a["--jobs"], "--format", a["--format"]]
        for item in a["--set"]:
            argv += ["--set", item]
        sweep.main(argv + (["--no-plots"] if a["--no-plots"] else []))


class Run(AbstractCommand):
    """
    Run the simulations with MPI on the number of cells.

    Usage:
        run  -f FASTA -k KMERUS -o OUTPUT -y YAML
        [-A] [-B INT] [-C]
        [-E DATAFRAME...] [-m MODE]
        [-N NAME] [-P ON] [--keep-traj] [-T TMPDIR]
        [-c CURSOR] [--shard-id ID] [--n-shards K] [--stride S]
        [--part-id P] [--n-parts M]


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

        --part-id P                             Factorial only. Index of this part (0-based). The full grid is cut
                                                into --n-parts interleaved slices and this job runs slice P.
                                                [default: 0]

        --n-parts M                             Factorial only. Number of parts the grid is split into (one job /
                                                node each). The union of the M parts is exactly the full factorial
                                                design: no overlap, nothing lost, no cursor to carry over.
                                                [default: 1]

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
        part_id          = _opt_int("--part-id", 0)
        n_parts          = _opt_int("--n-parts", 1)

        if n_shards < 1 or shard_id < 0 or shard_id >= n_shards:
            raise ValueError(f"Invalid shard config: --shard-id={shard_id}, --n-shards={n_shards}")

        if n_parts < 1 or part_id < 0 or part_id >= n_parts:
            raise ValueError(f"Invalid part config: --part-id={part_id}, --n-parts={n_parts}")

        if cursor_start_cli < 0:
            raise ValueError(f"--cursor-start must be >= 0 (got {cursor_start_cli})")

        if mode != "qmc" and (cursor_start_cli != 0 or n_shards > 1 or stride_cli is not None):
            raise ValueError("--cursor-start / --shard-id / --n-shards / --stride are only valid with -m qmc.")

        if mode != "factorial" and (part_id != 0 or n_parts > 1):
            raise ValueError("--part-id / --n-parts are only valid with -m factorial.")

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
                part_id=part_id,
                n_parts=n_parts,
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

class Compare(AbstractCommand):
    """
    Compare N ALREADY-CALIBRATED batches as a calibration chain.

    A calibration campaign is a sequence of batches, each drawn inside what the previous one
    taught us (yaml/X/Lys2-LY-X1 -> X2 -> X3): X2's ranges come from X1's posterior, X3's from
    X2's. Every batch's own calib-<name>/ folder says how good THAT batch is; none of them says the
    campaign is converging. This does, and nothing else here does.

    What is compared is a CALIBRATION of each batch, not the batch: pass each batch's
    calib-<name>/ folder. They must be calibrations on the same experiments (checked against each
    folder's calibration.yaml, file content included), so their chi^2 are distances to one data set.

    Independent of the pipeline: it re-streams nothing and re-scores nothing, only reading what
    `sherpa calibrate` already wrote (fit/*_scores*.tsv, posterior/accepted_*.tsv,
    run_manifest.json, calibration.yaml) plus each batch's completed_datasets.tsv. Three
    10 000-sim batches compare in seconds. Run `sherpa calibrate` on every batch first.

    It writes thirteen standalone figures into -o, flat, each at its own size and none of them
    carrying a methods note (the caption is written by hand):

        chi2_top_p_swarm              the top-p% chi^2 per observable and batch, in units of each
                                      observable's own chi^2_{95%} so the four share one axis --
                                      centre AND dispersion, shown rather than summarised
        acceptance_yield              the share of each design that is acceptable, per observable
                                      and for all of them at once
        constraint_chain              per parameter, what is left of the ORIGINAL uncertainty
                                      (X0 = the first batch's prior) at each link, splitting what
                                      the YAML narrowed from what the data pinned
        constraint_chain_top_p        the same, the second stage read at a FIXED selectivity
        joint_chi2_top_p              the same top-p%, on the summed chi^2 over all four
        chi2_distribution_full_design the whole design, not its best p%
        prior_narrowing               the ranges the YAML chain actually drew from
        constraint_by_acceptance_set  which observable carries each parameter's constraint
        pca_spectrum_chain            the same constraint read JOINTLY: what is left of the
                                      reference design's spread along each principal direction of
                                      each link. A posterior can be a thin tilted sheet -- every
                                      parameter still free, one combination pinned -- and every
                                      figure above reads it as unconstrained
        pca_spectrum_chain_prior      how much of that joint collapse the YAML had already made
        pca_free_directions           the spectrum as one number: how many directions' worth of
                                      the original freedom each link still has
        pca_loadings_chain            which parameter COMBINATION each link pinned
        pca_stiff_plane_chain         each link's best fits in one fixed plane, so the narrowing
                                      and the re-centring are separable

    plus the tables they are drawn from -- chi2_top_p.tsv, acceptance.tsv, entropy_chain.tsv,
    entropy_by_set.tsv, pca_spectrum.tsv, pca_loadings.tsv, batches.tsv -- and
    compare_manifest.json, which carries the headline numbers and the provenance of every batch
    compared.

    The PCA figures are measured on the parameters that vary in EVERY batch, the only space a
    cross-batch covariance is defined on; the ones a later batch froze are named in the log.

    Batches are compared IN THE ORDER GIVEN, which must be the chain order: the first one is X0,
    the design nothing had been learned from yet, and every entropy is read against it.

    Usage:
        compare -o OUTPUT -c CALIB_DIRS... [--p_point PCT] [--set SET] [--donor DONOR] [--labels LABELS]

    Arguments:
        -o OUTPUT, --output OUTPUT              Output directory for the tables and figures.

        -c CALIB_DIRS..., --calib CALIB_DIRS... Two or more calibration folders
                                                (<batch>/calib-<name>, repeatable), in chain
                                                order: the first is the reference design X0.

    Options:
        --p_point PCT                           Percentage of each batch's OWN ranking kept as
                                                "the best fits", per observable. A percentage and
                                                not a count, because the batches differ in size.
                                                [default: 5]

        --set SET                               Acceptance set the entropy chain reads
                                                (posterior/accepted_<SET>_<donor>.tsv). 'all' is
                                                the conjunction of every observable, the strictest
                                                the pipeline writes. [default: all]

        --donor DONOR                           Donor to compare. Default: the first donor of each
                                                batch's config.yaml. [default: None]

        --labels LABELS                         Comma-separated display names, one per -c, in the
                                                same order. Default: derived from the directory
                                                names (in2p3_batch_qmc_X2100_merged -> X2100).
                                                [default: None]
    """

    def execute(self):
        from sherpa.classic.analysis.compare.config import CompareConfig
        from sherpa.classic.analysis.compare import report

        calibs = self.args["--calib"]
        if len(calibs) < 2:
            raise ValueError("Comparing needs at least two calibrations: "
                             "-c <batch>/calib-<name> -c <batch>/calib-<name> ...")
        for c in calibs:
            ut.check_if_exists(c)

        donor = self.args["--donor"]
        donor = None if donor in (None, "None") else donor
        labels = self.args["--labels"]
        labels = None if labels in (None, "None") else [s.strip() for s in labels.split(",")]

        try:
            p_point = float(self.args["--p_point"])
        except (TypeError, ValueError):
            raise ValueError(f"--p_point must be a number (got '{self.args['--p_point']}')")
        if not 0.0 < p_point <= 100.0:
            raise ValueError(f"--p_point must lie in (0, 100] (got {p_point})")

        cfg = CompareConfig(calib_dirs=[os.path.abspath(c) for c in calibs],
                            output=self.args["--output"], labels=labels, donor=donor,
                            p_point=p_point, posterior_set=self.args["--set"])
        report.run(cfg)


class Combine(AbstractCommand):
    """
    Which theta reproduce SEVERAL constructs at once -- e.g. DLC L, DLC LY and DLC L500.

    Each construct is first calibrated on its own data, in its own batch
    (`sherpa calibrate -b Lys2_L-M -n DLC_JS --dlc ...`). This reads those calibration folders
    back, keeps the theta simulated in EVERY batch, and tells which of them every construct
    accepts: per observable, per construct, everything but one construct (which construct is the
    odd one out), and everything at once -- strict conjunction and summed chi^2. Then one ABC
    posterior per set, and per construct its own top-K theta drawn on every construct.

    Theta are matched by uid, the hash of the model parameters (n_cells and seed_zero excluded;
    the filament is not a parameter). Batches run from ONE `parameters` block -- e.g. the
    yaml/X/*_X0100.yaml family -- simulate the same theta under the same uid. A theta missing from
    one batch drops out; under --min-common common theta the combination is refused, since the
    batches were then drawn from different designs.

    Nothing is re-scored: it reads fit/, jointfit/ and calibration.yaml of each calibration, so it
    runs in seconds. Written to OUTPUT/combine-NAME/: combination.yaml (what is combined, the
    experiments by content), combined_scores.tsv (every common theta, ranked on the summed chi^2),
    acceptance.tsv, posterior/, acceptance_cascade.pdf, top_by_construct/ and
    combine_manifest.json. Re-running a NAME on other calibrations or data is refused.

    top_by_construct/ holds, per construct L, top<K>_on_<L>.tsv -- the K theta best on L alone
    (rank_on_<L>), with their chi^2, ratio to threshold and acceptance on every observable of
    every construct -- and top<K>_on_<L>_curves.pdf: those theta on L in red, the same theta
    on the other constructs in blue.

    Usage:
        combine -o OUTPUT -n NAME -c CALIB_DIRS... [--labels LABELS] [--min-common N] [--top K]

    Arguments:
        -o OUTPUT, --output OUTPUT              Root of the combinations; writes OUTPUT/combine-NAME/.

        -n NAME, --name NAME                    Name of this combination (e.g. L_LY_L500_JS).

        -c CALIB_DIRS..., --calib CALIB_DIRS... Two or more calibration folders (<batch>/calib-<name>,
                                                repeatable), one per construct.

    Options:
        --labels LABELS                         Comma-separated construct labels, one per -c, in the
                                                same order. Default: each batch's filament name
                                                (L, LY, L500, ...). [default: None]

        --min-common N                          Fewest theta that must be simulated in every batch.
                                                [default: 30]

        --top K                                 Per construct, how many of its best theta are
                                                drawn on every construct. [default: 10]
    """

    def execute(self):
        import re
        from sherpa.classic.analysis.combine import CombineConfig, run

        calibs = self.args["--calib"]
        if len(calibs) < 2:
            raise ValueError("Combining needs at least two calibrations: "
                             "-c <batch>/calib-<name> -c <batch>/calib-<name> ...")
        for c in calibs:
            ut.check_if_exists(c)
        name = str(self.args["--name"]).strip()
        if name.startswith("combine-"):
            name = name[len("combine-"):]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", name):
            raise ValueError(f"-n '{name}': use letters, digits and _ . + - only")
        labels = _opt(self.args, "--labels")
        labels = [x.strip() for x in labels.split(",")] if labels else None
        try:
            min_common, top = int(self.args["--min-common"]), int(self.args["--top"])
        except (TypeError, ValueError):
            raise ValueError("--min-common and --top must be integers")
        run(CombineConfig(calib_dirs=[os.path.abspath(c) for c in calibs], name=name,
                          output_root=os.path.abspath(self.args["--output"]), labels=labels,
                          min_common=min_common, top_n=top))


def _opt(args, key):
    """docopt hands back the string 'None' for an option left at its None default."""
    v = args[key]
    return None if v in (None, "None") else v


def _run_analysis(cfg, registry, sel, recompute):
    """Pick the stages named in -s (or all of them, in order) and run them on one analysis."""
    from sherpa.classic.analysis.pipeline.orchestrator import AnalysisOrchestrator

    classes = {c.name: c for c in registry}
    sel = (sel or "all").strip().lower()
    if sel in ("all", ""):
        chosen = list(registry)
    else:
        names = [x.strip() for x in sel.split(",") if x.strip()]
        unknown = [n for n in names if n not in classes]
        if unknown:
            raise ValueError(f"Unknown stage(s) {unknown}. Choose from {list(classes)} or 'all'.")
        chosen = [classes[n] for n in names]
    AnalysisOrchestrator(cfg, [c() for c in chosen], recompute=recompute).run()


class Importance(AbstractCommand):
    """
    What the parameters do to the MODEL: per-parameter sensitivity of the simulated observables
    (validation: trivial sanity + interactions). Uses no experimental data, so a batch has ONE
    importance analysis, whatever it is calibrated on, written to <batch>/importance/.

      importance   streams every sim once into metrics_table.tsv (cached; --recompute re-streams),
                   then fits one random forest per observable -> importance_table.tsv. --explain
                   adds SHAP beeswarm + 2-way PDP deep-dives (explain.pdf)
      figures      every importance figure, next to the tables

    Both stages always run, in that order; a stage whose outputs already exist is skipped
    unless --recompute.

    A sequential orchestrator drives the stages (no MPI); the only parallelism is the per-sim
    process pool inside the streaming stage, so `-t 1` gives a fully in-process,
    PyCharm/pydev-debuggable run. Every knob lives in analysis/pipeline/config.py.

    Usage:
        importance -b BATCH_DIR [-o OUTDIR] [-t THREADS] [--explain] [--recompute]

    Arguments:
        -b BATCH_DIR, --batch BATCH_DIR     Merged dir (manifest.tsv) or an extracted batch dir.

    Options:
        -o OUTDIR, --output OUTDIR          Root holding the analyses; writes OUTDIR/importance/
                                            (default: the batch dir). [default: None]

        -t THREADS, --threads THREADS       Worker processes; 1 = serial & debuggable. [default: 8]

        --explain                           Also write SHAP beeswarm + 2-way PDP deep-dives
                                            (explain.pdf) on the best-predicted metrics. [default: False]

        --recompute                         Re-run stages even if their outputs already exist.
                                            [default: False]
    """

    def execute(self):
        from sherpa.classic.analysis.pipeline.config import AnalysisConfig
        from sherpa.classic.analysis.pipeline import stages as st

        batch = self.args["--batch"]
        ut.check_if_exists(batch)
        cfg = AnalysisConfig(batch_dir=batch, output_root=_opt(self.args, "--output"),
                             n_threads=int(self.args["--threads"]),
                             explain=bool(self.args["--explain"]))
        _run_analysis(cfg, st.IMPORTANCE_STAGES, "all", bool(self.args["--recompute"]))


class Calibrate(AbstractCommand):
    """
    Calibrate a batch against ONE set of experiments, into its own folder <batch>/calib-<NAME>/.
    A batch can carry as many calibrations as there are data sets to fit (calib-DLC_JS,
    calib-DLC_DLE_AP-4C_AD404, ...); each is independent of the others and of importance/.

      fit          distance of each sim to every experiment given (DLC, DLE, 4C-2h, 4C-4h), each
                   scored SEPARATELY; DLC alone or DLE alone is a complete calibration
      noisefloor   how finely the best fits can be ranked (diagnostic: gates nothing)
      jointfit     which theta are acceptable, per observable and per combination
      posterior    ABC posteriors over the design parameters, one per acceptance set: per
                   parameter the most-likely value + spread + how constrained the data leaves it,
                   with its covariance PCA (sloppy spectrum)
      figures      every calibration figure, each into its stage's folder. Presentation only, so
                   `-s figures --recompute` redraws them from the cached tables in seconds

    The folder records what it was calibrated on (calibration.yaml: each experiment's path and
    sha256, and the scoring settings). Running the same NAME on other files or settings is
    refused -- pick another NAME, or pass --recompute to overwrite it. Leaving every experiment
    (and --dlc-smoothing-k) out reuses the recorded ones, so `calibrate -b B -n NAME -s figures`
    redraws a calibration without retyping its files.

    Usage:
        calibrate -b BATCH_DIR -n NAME [-s STAGES] [--dlc EXP_DLC] [--dle EXP_DLE] [--4c2h EXP_4C_2H] [--4c4h EXP_4C_4H] [--sem] [--dlc-smoothing-k K] [-o OUTDIR] [-t THREADS] [--recompute]

    Arguments:
        -b BATCH_DIR, --batch BATCH_DIR     Merged dir (manifest.tsv) or an extracted batch dir.

        -n NAME, --name NAME                Name of this calibration -> folder calib-NAME
                                            (e.g. DLC_JS, DLC_DLE_AP-4C_AD404).

    Options:
        -s STAGES, --stages STAGES          'all', or a comma list of
                                            {fit,noisefloor,jointfit,posterior,figures}.
                                            [default: all]

        --dlc EXP_DLC                       Experimental WT DLC TSV; scored on its own, with or
                                            without --dle. [default: None]

        --dle EXP_DLE                       Experimental WT DLE TSV; scored on its own, with or
                                            without --dlc. [default: None]

        --4c2h EXP_4C_2H                    Donorless 4C profile at 2 h (chr/chr_bins/.../<freq>). [default: None]

        --4c4h EXP_4C_4H                    Donorless 4C profile at 4 h (same columns). [default: None]

        --sem                               Score the WT curves with sd/sqrt(n) where the file has
                                            n > 1, instead of the SD. [default: False]

        --dlc-smoothing-k K                 Half-width of the moving average applied to each
                                            SIMULATED DLC curve before it is scored and drawn;
                                            0 = raw curve. Default: the value calib-NAME recorded,
                                            else 20. [default: None]

        -o OUTDIR, --output OUTDIR          Root holding the analyses; writes OUTDIR/calib-NAME/
                                            (default: the batch dir). [default: None]

        -t THREADS, --threads THREADS       Worker processes; 1 = serial & debuggable. [default: 8]

        --recompute                         Re-run stages even if their outputs already exist. If
                                            the experiments or settings differ from calib-NAME's
                                            record, the folder is wiped and redone from fit.
                                            [default: False]
    """

    def execute(self):
        import re
        from sherpa.classic.analysis.pipeline.config import AnalysisConfig, CALIB_PREFIX
        from sherpa.classic.analysis.pipeline import stages as st

        batch = self.args["--batch"]
        ut.check_if_exists(batch)
        name = str(self.args["--name"]).strip()
        if name.startswith(CALIB_PREFIX):          # -n calib-DLC_JS and -n DLC_JS are the same
            name = name[len(CALIB_PREFIX):]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]*", name):
            raise ValueError(f"-n '{name}': use letters, digits and _ . + - only "
                             f"(it becomes the folder name {CALIB_PREFIX}{name})")
        exps = {k: _opt(self.args, k) for k in ("--dlc", "--dle", "--4c2h", "--4c4h")}
        for f in exps.values():
            if f:
                ut.check_if_exists(f)
        k = _opt(self.args, "--dlc-smoothing-k")
        try:
            k = None if k is None else int(k)
        except ValueError:
            raise ValueError(f"--dlc-smoothing-k must be an integer, got '{k}'")
        cfg = AnalysisConfig(batch_dir=batch, calib_name=name,
                             exp_dlc=exps["--dlc"], exp_dle=exps["--dle"],
                             exp_4c_2h=exps["--4c2h"], exp_4c_4h=exps["--4c4h"],
                             use_sem=bool(self.args["--sem"]), k_smoothing=k,
                             output_root=_opt(self.args, "--output"),
                             n_threads=int(self.args["--threads"]))
        _run_analysis(cfg, st.CALIBRATION_STAGES, self.args["--stages"],
                      bool(self.args["--recompute"]))
