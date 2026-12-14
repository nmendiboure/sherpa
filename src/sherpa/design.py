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
            ("l_mid",                        "float",    "continuous"),
            ("l_commit",                     "int",      "discrete"),
            ("l_flap",                       "int",      "discrete"),
            ("mm_gap_rad51",                 "int",      "discrete"),
            ("reject_stringency_S",          "float",    "continuous"),
            ("n_cells",                      "int",      "discrete"),
            ("n_hours",                      "float",    "continuous"),
            ("n_timepoints",                 "int",      "discrete"),
            ("tau_cut",                      "float",    "continuous"),
            ("v_resec",                      "float",    "continuous"),
            ("tau_open",                     "float",    "continuous"),
            ("k_on",                         "float",    "continuous"),
            ("k_off1",                       "float",    "continuous"),
            ("k_dloop",                      "float",    "continuous"),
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
        if not _coherent(full_params):
            n_excluded += 1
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
        budget=max_n_comb,
        cursor_start=cursor_start,
        stride=stride,
        oversample_factor=oversample_factor,
    )

    return list_datasets, qmc_meta
