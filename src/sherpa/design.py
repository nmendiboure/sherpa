"""The design of a study: which parameter sets are simulated, and their identity.

A yaml gives each parameter a value or a list; create_dataset turns it into parameter sets
(sequential, factorial or a scrambled Sobol design), each named by a uid hashed from its values.
The seed of every cell derives from that uid (uid_to_seed_int). Also the parameter metadata the
analyses need: categorical levels and the parameters sampled on a log scale.
"""

from __future__ import annotations

import hashlib
import itertools
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import qmc

# ----------------------------------------------------------------------------
# Parameter dictionary
# ----------------------------------------------------------------------------
# Primary user-facing inputs:
#   n_hours            target simulated duration (h)
#   dt                 integration timestep (s)
#   capture_every_min  recording stride (min)
#
# Derived (computed by kinetics.build_time_grid, echoed back into the
# parameters dict for traceability; do NOT vary them independently in
# Sobol / factorial sweeps):
#   n_timepoints   = snap(round(n_hours * 3600 / dt), multiple_of=capture_every)
#   capture_every  = round(capture_every_min * 60 / dt)            # in steps
#
# k_* are first-order rates in 1/min; kinetics.TimeGrid
# converts them to per-step probabilities.
DF_PARAMS = (
    pd.DataFrame(
        [
            # -------- param --------        # type      # cat
            ("capture_every",                "int",      "discrete"),
            ("capture_every_min",            "float",    "continuous"),
            ("dt",                           "float",    "continuous"),
            ("hic_epsilon",                  "float",    "continuous"),
            ("kmer_spacing",                 "int",      "discrete"),
            ("koff1_adj",                    "float",    "continuous"),
            ("l_half",                       "float",    "continuous"),
            ("l_ref",                        "float",    "continuous"),
            ("l_commit",                     "int",      "discrete"),
            ("l_flap",                       "int",      "discrete"),
            ("mm_gap_rad51",                 "int",      "discrete"),
            ("s_mm",                         "float",    "continuous"),
            ("n_cells",                      "int",      "discrete"),
            ("n_hours",                      "float",    "continuous"),
            ("n_timepoints",                 "int",      "discrete"),
            ("tau_cut",                      "float",    "continuous"),
            ("v_resec",                      "float",    "continuous"),
            ("tau_open",                     "float",    "continuous"),
            ("k_on",                         "float",    "continuous"),
            ("k_off1",                       "float",    "continuous"),
            ("k_dloop",                      "float",    "continuous"),
            ("k_off2",                       "float",    "continuous"),
            ("k_dext",                       "float",    "continuous"),
            ("k_clip",                       "float",    "continuous"),
            ("k_stop",                       "float",    "continuous"),
            ("rdh54_per_kb",                 "float",    "continuous"),
            ("rdh54_blocks_elongation",      "bool",     "categorical"),
            ("k_jump1_max",                  "float",    "continuous"),
            ("k_jump2",                      "float",    "continuous"),
            ("frags_on_move",                "str",      "categorical"),
            ("dloops_on_move",               "str",      "categorical"),
            ("seed_zero",                    "int",      "categorical"),
        ],
        columns=["param", "type", "cat"],
    )
    .set_index("param")
    .sort_index()
)


# Categorical parameters: their YAML values, in the order of their numeric code. The analyses
# work on float tables (metrics, random forest, posterior, PCA), so code_categories replaces
# each value by its index here. The order is meaningful: how much of the search survives a move
# of the filament (drop < keep < anchor), so a code can be read as an ordinal variable.
CATEGORICAL_LEVELS: Dict[str, Tuple[str, ...]] = {
    # what a jump of the filament does to its D-loops: they dissociate (drop), stay on their
    # donor while the filament moves on (keep), or hold the filament in place (anchor)
    "dloops_on_move": ("drop", "keep", "anchor"),
    # what a jump does to its fragments (microhomology synapses)
    "frags_on_move": ("drop", "keep"),
}


def category_name(param: str, code: float) -> str:
    """YAML value of a categorical parameter from its numeric code (tick labels)."""
    return CATEGORICAL_LEVELS[param][int(round(float(code)))]


def code_categories(df: pd.DataFrame) -> pd.DataFrame:
    """A parameter table (parameters_space, completed_datasets) with each categorical value
    replaced by its numeric code (CATEGORICAL_LEVELS), as the float-based analyses expect."""
    cols = [c for c in CATEGORICAL_LEVELS if c in df.columns
            and not pd.api.types.is_numeric_dtype(df[c])]
    if not cols:
        return df
    df = df.copy()
    for col in cols:
        codes = {name: float(i) for i, name in enumerate(CATEGORICAL_LEVELS[col])}
        bad = sorted({str(v) for v in df[col].dropna() if str(v).strip().lower() not in codes})
        if bad:
            raise ValueError(f"{col}: unknown value(s) {bad}, expected one of {list(codes)}")
        df[col] = [codes[str(v).strip().lower()] if pd.notna(v) else np.nan for v in df[col]]
    return df


# Rate- and density-like parameters that span decades and are sampled on a log grid. Analyses that
# need a natural scale (log-axis dose-responses, the sloppiness PCA) treat these in
# log10. Keep in sync with the QMC design's log-sampled parameters.
LOG_PARAMS = frozenset({
    "k_dloop",
    "k_on",
    "k_off1",
    "k_off2",
    "k_dext",
    "k_clip",
    "k_stop",
    "k_jump1_max",
    "k_jump2",
    "rdh54_per_kb",
})


def detect_changing_params(df_params: pd.DataFrame) -> Dict[str, List[float]]:
    """
    Detect parameters that actually vary in the design.

    We ignore columns that are purely metadata / fixed:
    - uid
    - n_cells
    - capture_every
    """
    ignore_keys = ["uid", "n_cells", "capture_every", "seed_zero"]

    changing_params: Dict[str, List[float]] = {
        col: sorted(df_params[col].dropna().unique().tolist())
        for col in df_params.columns
        if df_params[col].nunique(dropna=True) > 1 and col not in ignore_keys
    }

    return changing_params


def get_unique_hashuid(data: dict, size: int = 16, used: set = None) -> str:
    """Return a hex string UID of `size` characters derived from `data`.

    `size` is the number of hex characters (default 16 = 64 bits of entropy).
    The parameter `force_seed` is excluded from the hash.
    If `used` is provided, the UID is guaranteed unique within that set.
    """
    exclude = ["force_seed"]
    data_string = "".join(sorted(f"{k}:{v}" for k, v in data.items() if k not in exclude))
    uid = hashlib.sha256(data_string.encode()).hexdigest()[:size]

    if used is not None:
        while uid in used:
            data_string += "_"
            uid = hashlib.sha256(data_string.encode()).hexdigest()[:size]
        used.add(uid)
    return uid


def uid_to_seed_int(uid: str) -> int:
    """Convert a hex UID string to a uint32 seed component.

    Takes the first 8 hex characters (32 bits) of the UID, giving a value in
    [0, 2^32 - 1] that can be combined with seed_zero and cell_id.
    """
    return int(uid[:8], 16)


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
    if k in DF_PARAMS.index:
        if DF_PARAMS.loc[k, "type"] == "int":
            return int(v)
        elif DF_PARAMS.loc[k, "type"] == "float":
            return float(v)
        elif DF_PARAMS.loc[k, "type"] == "bool":
            return v if isinstance(v, bool) else str(v).strip().lower() in ("true", "1")
        elif DF_PARAMS.loc[k, "type"] == "str":
            return str(v).strip().lower()
    return v


def _coherent(params: dict) -> bool:
    """False for a parameter set the model refuses: D-loops dropped on a jump
    while the fragments, less stable, are kept (docs/model.md, 'Moves of the filament').
    The design generators skip such points, so a grid may list every value of
    frags_on_move and dloops_on_move."""
    return not (params.get("dloops_on_move") == "drop" and params.get("frags_on_move") == "keep")


def _u_to_index(u: float, m: int) -> int:
    """Map u in [0, 1) to an index in [0, m-1] without bias."""
    # QMC sample is in [0,1), but be defensive
    if u <= 0.0:
        return 0
    if u >= 1.0:
        u = np.nextafter(1.0, 0.0)
    idx = int(u * m)
    return min(max(idx, 0), m - 1)


def _next_pow2(n: int) -> int:
    """Smallest power of 2 >= max(n, 1)."""
    return 1 << max(0, (max(int(n), 1) - 1).bit_length())


def _is_pow2(n: int) -> bool:
    return n >= 1 and n & (n - 1) == 0


def _pow2_choice(n: int) -> str:
    """The powers of 2 around n, to propose instead of n."""
    high = _next_pow2(n)
    return f"{high // 2} or {high}" if high > 1 else "1, 2, 4..."


def sobol_shard(points: int, block: int = 0, shard_id: int = 0, n_shards: int = 1
                ) -> tuple[int, int]:
    """(first Sobol point, number of points) that shard K of S reads in a scan.

    A study holds `points` Sobol points, the block [block x points, (block + 1) x points):
    block 0 is the first study, block 1 extends it. Its S shards cut it into S equal blocks of
    points / S points. `points` and S are powers of 2, so every shard reads a balanced block of
    2^m points that starts on a multiple of 2^m, and so does the whole study.
    """
    if not _is_pow2(points):
        raise ValueError(f"scan points must be a power of 2 (got {points}): Sobol points are "
                         f"balanced only in blocks of 2^m. Choose {_pow2_choice(points)}.")
    if block < 0:
        raise ValueError(f"scan block must be >= 0 (got {block})")
    if not _is_pow2(n_shards):
        raise ValueError(f"the number of shards must be a power of 2 (got {n_shards}): each "
                         f"shard reads points/shards Sobol points, a balanced block only for a "
                         f"power of 2. Choose {_pow2_choice(n_shards)} shards.")
    if n_shards > points:
        raise ValueError(f"{n_shards} shards for {points} points: at most {points} shards")
    if not 0 <= shard_id < n_shards:
        raise ValueError(f"shard {shard_id} does not exist: shards are 0 to {n_shards - 1}")
    per_shard = points // n_shards
    return block * points + shard_id * per_shard, per_shard


def check_sobol_block(n_points: int, cursor_start: int = 0) -> None:
    """A Sobol block is balanced when it holds 2^m points and starts at a multiple of 2^m:
    refuse anything else, naming the powers of 2 around a wrong n_points. sobol_shard gives
    such blocks; this guards create_dataset when it is called directly."""
    if not _is_pow2(n_points):
        raise ValueError(f"a Sobol block must hold a power of 2 of points (got {n_points}): "
                         f"Sobol points are balanced only in blocks of 2^m. "
                         f"Choose {_pow2_choice(n_points)}.")
    if cursor_start < 0 or cursor_start % n_points:
        raise ValueError(f"a Sobol block of {n_points} points must start at a multiple of "
                         f"{n_points} (got {cursor_start})")


def _qmc_grid_sampling(
    data,
    grids,
    fixed_params,
    param_keys,
    ignore_keys,
    set_of_uid,
    list_datasets,
    n_points: int,
    cursor_start: int = 0,
):
    # MODE: qmc (scrambled Sobol). NOT a Saltelli design; cannot be used
    # to compute variance-based Sobol indices Si / STi.
    #
    # Reads exactly the block [cursor_start, cursor_start + n_points) of the Sobol stream,
    # n_points a power of 2 and cursor_start a multiple of it: such a block is balanced on its
    # own, so shard K of a study reads block K. Each point is snapped onto the grids of the yaml;
    # a parameter set is kept once (grid collisions), unless incoherent or already run
    # (set_of_uid, pre-populated from --existing). On the config/scan/ grids collisions are nil, so
    # n_points points give n_points parameter sets.
    check_sobol_block(n_points, cursor_start)

    seed = int(data["parameters"]["seed_zero"])
    sampler = qmc.Sobol(d=len(param_keys), scramble=True, seed=seed)
    if cursor_start > 0:
        sampler.fast_forward(cursor_start)
    cursor_end = cursor_start + n_points

    print(f"[CMD] :: [INFO ] : Sobol block [{cursor_start}, {cursor_end})  "
          f"{n_points} points  d={len(param_keys)}  seed={seed}")

    sample = sampler.random(n_points)

    grid_arr = {k: np.asarray(grids[k]) for k in param_keys}
    grid_len = {k: int(grid_arr[k].size) for k in param_keys}
    for k in param_keys:
        if grid_len[k] < 2:
            raise ValueError(f"[CMD] Grid for '{k}' must contain at least 2 values.")

    seen_in_draw: set = set()
    n_added = 0
    n_collisions = 0
    n_excluded = 0
    n_incoherent = 0

    for row in sample:
        param_set = {key: grid_arr[key][_u_to_index(float(row[i]), grid_len[key])]
                     for i, key in enumerate(param_keys)}

        full_params = fixed_params.copy()
        full_params.update(param_set)
        full_params = {k: _sanitize_param(k, v) for k, v in full_params.items()}
        if not _coherent(full_params):
            n_incoherent += 1
            continue

        sub_dict = {k: v for k, v in full_params.items() if k not in ignore_keys}
        uid = get_unique_hashuid(sub_dict)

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

    print(f"[CMD] :: [INFO ] : {n_added} parameter sets from {n_points} points  "
          f"(grid collisions {n_collisions}, incoherent {n_incoherent}, "
          f"already run {n_excluded})  next block at {cursor_end}")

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
        "cursor_start" : cursor_start,
        "cursor_end"   : cursor_end,
        "n_points"     : n_points,
        "n_sets"       : n_added,
        "n_collisions" : n_collisions,
        "n_incoherent" : n_incoherent,
        "n_excluded"   : n_excluded,
    }
    return list_datasets, meta


def create_dataset(
        data: dict,
        mode: str = "sequential",
        n_points: Optional[int] = None,
        df_existing_params: Optional[pd.DataFrame] = None,
        cursor_start: int = 0,
        part_id: int = 0,
        n_parts: int = 1,
) -> tuple[list[dict], Optional[dict]]:
    """
    Create a list of datasets (simulation parameter sets) using one of three modes.

    Modes
    -----
    - "sequential" : 1-to-1 matching of parameter lists (`sherpa run`).
    - "qmc"        : scrambled Sobol design snapped onto the discrete grids (`sherpa scan`).
                     NOT a Saltelli design -- cannot compute variance-based Sobol indices.
    - "factorial"  : full factorial design, every combination of the lists (`sherpa grid`).

    QMC blocks
    ----------
    The Sobol stream is fully determined by (d, seed_zero, scramble=True). A draw reads the
    block [cursor_start, cursor_start + n_points), n_points a power of 2 and cursor_start a
    multiple of it, and keeps the distinct grid points of the block. Such blocks are balanced
    on their own: shard K reads block K, and a later study goes on at the next free block.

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
    of QMC sharding, minus the cursor bookkeeping. The grid has no cap: its size is printed
    first, and the user decides.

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

    if mode == "qmc":
        if n_points is None:
            raise ValueError("Mode 'qmc' requires n_points.")
        check_sobol_block(n_points, cursor_start)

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
                uid = get_unique_hashuid(uid_dict)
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
            if not _coherent(new_params):
                continue
            sub_dict = {k: v for k, v in new_params.items() if k not in ignore_keys}
            uid = get_unique_hashuid(sub_dict)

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
            if not _coherent(new_params):
                continue

            sub_dict = {k: v for k, v in new_params.items() if k not in ignore_keys}
            uid = get_unique_hashuid(sub_dict)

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
        n_points=n_points,
        cursor_start=cursor_start,
    )

    return list_datasets, qmc_meta
