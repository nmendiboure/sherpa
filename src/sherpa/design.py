"""The design of a study: its parameter sets, and the uid that names each one.

A yaml gives each parameter a value or a list. Three functions turn it into parameter sets, one
per command:

    run_sets     `sherpa run`:  the lists matched one to one
    grid_sets    `sherpa grid`: every combination of the lists
    scan_sets    `sherpa scan`: Sobol points spread over the lists

The uid of a set is a hash of its values (parameters_uid); the seed of every cell derives from it.
The analyses read here which parameters are categorical and which follow a log scale.
"""

from __future__ import annotations

import hashlib
import itertools
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import qmc

# ----------------------------------------------------------------------------
# The parameters
# ----------------------------------------------------------------------------
# Every key of `parameters:` in the yaml, all required, but COMPUTED_PARAMS: those two follow
# from n_hours, dt and capture_every_min (kinetics.build_time_grid) and are written back there.
COMPUTED_PARAMS = ("capture_every", "n_timepoints")
PARAM_TYPES: Dict[str, type] = {
    "capture_every": int,
    "capture_every_min": float,
    "dt": float,
    "hic_epsilon": float,
    "kmer_spacing": int,
    "koff1_adj": float,
    "l_half": float,
    "l_ref": float,
    "l_commit": int,
    "l_flap": int,
    "mm_gap_rad51": int,
    "s_mm": float,
    "n_cells": int,
    "n_hours": float,
    "n_timepoints": int,
    "tau_cut": float,
    "v_resec": float,
    "tau_open": float,
    "k_on": float,
    "k_off1": float,
    "k_dloop": float,
    "k_off2": float,
    "k_dext": float,
    "k_clip": float,
    "k_stop": float,
    "rdh54_per_kb": float,
    "rdh54_blocks_elongation": bool,
    "k_jump1_max": float,
    "k_jump2": float,
    "frags_on_move": str,
    "dloops_on_move": str,
    "seed_zero": int,
}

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
    """{parameter: its values} for those that vary in the design."""
    ignore_keys = ["uid", "n_cells", "capture_every", "seed_zero"]

    return {
        col: sorted(df_params[col].dropna().unique().tolist())
        for col in df_params.columns
        if df_params[col].nunique(dropna=True) > 1 and col not in ignore_keys
    }


# ----------------------------------------------------------------------------
# The uid of a parameter set
# ----------------------------------------------------------------------------
# Not in the uid: they do not change the model (n_timepoints follows from n_hours and dt).
_UID_IGNORE_KEYS = {
    "n_cells",
    "seed_zero",
    "capture_every",
    "capture_every_min",
    "ksize",
    "binning",
    "n_timepoints",
}


def get_unique_hashuid(data: dict, used: set | None = None) -> str:
    """16 hex characters (64 bits) derived from `data`, unique within `used` if it is given.
    """
    data_string = "".join(sorted(f"{k}:{v}" for k, v in data.items()))
    uid = hashlib.sha256(data_string.encode()).hexdigest()[:16]

    if used is not None:
        while uid in used:
            data_string += "_"
            uid = hashlib.sha256(data_string.encode()).hexdigest()[:16]
        used.add(uid)
    return uid


def parameters_uid(params: dict, used: set = None) -> str:
    """The uid of a parameter set: same model parameters, same uid."""
    return get_unique_hashuid({k: v for k, v in params.items() if k not in _UID_IGNORE_KEYS},
                              used=used)


def uid_to_seed_int(uid: str) -> int:
    """Convert a hex UID string to a uint32 seed component.

    Takes the first 8 hex characters (32 bits) of the UID, giving a value in
    [0, 2^32 - 1] that can be combined with seed_zero and cell_id.
    """
    return int(uid[:8], 16)


# ----------------------------------------------------------------------------
# One parameter set
# ----------------------------------------------------------------------------
def coherent(params: dict) -> bool:
    """False for a parameter set the model refuses: D-loops dropped on a jump
    while the fragments, less stable, are kept (docs/parameters.md, 'Mobility').
    The designs skip such sets, so a grid may list every value of
    frags_on_move and dloops_on_move."""
    return not (params.get("dloops_on_move") == "drop" and params.get("frags_on_move") == "keep")


def _sanitize_param(k, v):
    """The value v of parameter k, in its type."""
    kind = PARAM_TYPES.get(k)
    if kind in (int, float):
        return kind(v)
    if kind is bool:
        return v if isinstance(v, bool) else str(v).strip().lower() in ("true", "1")
    if kind is str:
        return str(v).strip().lower()
    return v


def _split_params(data: dict) -> tuple[dict, dict]:
    """The parameters of the yaml: (those with one value, those with a list)."""
    params = data["parameters"]
    lists = {k: v for k, v in params.items() if isinstance(v, list)}
    fixed = {k: v for k, v in params.items() if k not in lists}
    print(f"[CMD] :: [INFO ] : {len(lists)} parameters with a list: {', '.join(lists) or '-'}")
    return fixed, lists


class _Design:
    """The parameter sets kept so far: each one once, the incoherent ones skipped."""

    def __init__(self, data: dict, fixed: dict):
        self.data, self.fixed = data, fixed
        self.uids: set[str] = set()
        self.n_duplicates = self.n_incoherent = 0

    def make(self, values: dict) -> Optional[dict]:
        """The set with these values for the varied parameters, None if it is skipped."""
        params = {k: _sanitize_param(k, v) for k, v in {**self.fixed, **values}.items()}
        if not coherent(params):
            self.n_incoherent += 1
            return None
        uid = parameters_uid(params)
        if uid in self.uids:
            self.n_duplicates += 1
            return None
        self.uids.add(uid)
        return {**self.data, "parameters": params}


# ----------------------------------------------------------------------------
# Sobol points
# ----------------------------------------------------------------------------
def _next_pow2(n: int) -> int:
    """Smallest power of 2 >= max(n, 1)."""
    return 1 << max(0, (max(int(n), 1) - 1).bit_length())


def _is_pow2(n: int) -> bool:
    return n >= 1 and n & (n - 1) == 0


def _pow2_choice(n: int) -> str:
    """The powers of 2 around n, to propose instead of n."""
    high = _next_pow2(n)
    return f"{high // 2} or {high}" if high > 1 else "1, 2, 4..."


def sobol_job(points: int, block: int = 0, job: int = 1, n_jobs: int = 1) -> tuple[int, int]:
    """(first Sobol point, number of points) that job K of N reads in a scan, K from 1.

    A study holds `points` Sobol points, the block [block x points, (block + 1) x points):
    block 0 is the first study, block 1 extends it. Its N jobs cut it into N equal blocks.
    `points` and N are powers of 2, so every job reads a balanced block of 2^m points that
    starts on a multiple of 2^m, and so does the whole study.
    """
    if not _is_pow2(points):
        raise ValueError(f"scan points must be a power of 2 (got {points}): Sobol points are "
                         f"balanced only in blocks of 2^m. Choose {_pow2_choice(points)}.")
    if block < 0:
        raise ValueError(f"scan block must be >= 0 (got {block})")
    if not _is_pow2(n_jobs):
        raise ValueError(f"the number of jobs of a scan must be a power of 2 (got {n_jobs}): "
                         f"choose {_pow2_choice(n_jobs)} jobs")
    if n_jobs > points:
        raise ValueError(f"{n_jobs} jobs for {points} points: at most {points} jobs")
    if not 1 <= job <= n_jobs:
        raise ValueError(f"job {job} does not exist: jobs are 1 to {n_jobs}")
    per_job = points // n_jobs
    return block * points + (job - 1) * per_job, per_job


def _check_sobol_block(n_points: int, first: int = 0) -> None:
    """A Sobol block is balanced when it holds 2^m points and starts at a multiple of 2^m:
    refuse anything else, naming the powers of 2 around a wrong n_points."""
    if not _is_pow2(n_points):
        raise ValueError(f"a Sobol block must hold a power of 2 of points (got {n_points}): "
                         f"Sobol points are balanced only in blocks of 2^m. "
                         f"Choose {_pow2_choice(n_points)}.")
    if first < 0 or first % n_points:
        raise ValueError(f"a Sobol block of {n_points} points must start at a multiple of "
                         f"{n_points} (got {first})")


def _u_to_index(u: float, m: int) -> int:
    """Map u in [0, 1) to an index in [0, m-1] without bias."""
    # QMC sample is in [0,1), but be defensive
    if u <= 0.0:
        return 0
    if u >= 1.0:
        u = np.nextafter(1.0, 0.0)
    idx = int(u * m)
    return min(max(idx, 0), m - 1)


def _print_levels(sets: list[dict], keys) -> None:
    """How many sets each value of each parameter got: about the same number."""
    if not sets:
        return
    print("[CMD] :: [INFO ] : Sets per value, for each parameter:")
    for k in keys:
        counts = Counter(d["parameters"][k] for d in sets).values()
        print(f"  - {k:<18s}  {len(counts):3d} values, {min(counts):4d} to {max(counts):4d} sets each")


# ----------------------------------------------------------------------------
# The three designs
# ----------------------------------------------------------------------------
def run_sets(data: dict) -> list[dict]:
    """`sherpa run`: one set, or the lists of the yaml matched one to one."""
    fixed, lists = _split_params(data)
    if not lists:
        return [data]
    if len({len(v) for k, v in lists.items() if k not in _UID_IGNORE_KEYS}) > 1:
        raise ValueError("`sherpa run` matches the lists one to one: they must have the same length")
    design = _Design(data, fixed)
    sets = [design.make(dict(zip(lists, values))) for values in zip(*lists.values())]
    return [s for s in sets if s is not None]


def grid_sets(data: dict, job: int = 1, n_jobs: int = 1) -> list[dict]:
    """`sherpa grid`: every combination of the lists, or the share of job K of N.

    Every job goes through the same grid in the same order and keeps one combination out of N:
    the jobs share the grid without overlap, and take about the same time."""
    if not 1 <= job <= n_jobs:
        raise ValueError(f"job {job} does not exist: jobs are 1 to {n_jobs}")
    fixed, lists = _split_params(data)
    if not lists:
        return [data]
    design = _Design(data, fixed)
    sets, n_total = [], 0
    for values in itertools.product(*lists.values()):
        new = design.make(dict(zip(lists, values)))
        if new is None:
            continue
        if n_total % n_jobs == job - 1:
            sets.append(new)
        n_total += 1
    print(f"[CMD] :: [INFO ] : job {job}/{n_jobs}: {len(sets)} of the {n_total} combinations")
    return sets


def scan_sets(data: dict, n_points: int, first: int = 0) -> tuple[list[dict], Optional[dict]]:
    """`sherpa scan`: the Sobol points [first, first + n_points), each snapped onto the lists.

    The points depend only on seed_zero and the number of lists. n_points is a power of 2 and
    `first` a multiple of it: such a block is balanced on its own (see sobol_job). It is not a
    Saltelli design: variance-based Sobol indices cannot be computed from it.

    Returns the sets and what sobol_design.json says of them (None if the yaml has no list)."""
    _check_sobol_block(n_points, first)
    fixed, lists = _split_params(data)
    if not lists:
        return [data], None
    for k, v in lists.items():
        if len(v) < 2:
            raise ValueError(f"the list of {k} must hold at least 2 values")

    seed = int(data["parameters"]["seed_zero"])
    sampler = qmc.Sobol(d=len(lists), scramble=True, seed=seed)
    if first > 0:
        sampler.fast_forward(first)
    grids = {k: np.asarray(v) for k, v in lists.items()}
    design = _Design(data, fixed)
    sets = []
    for point in sampler.random(n_points):
        new = design.make({k: grid[_u_to_index(float(u), len(grid))]
                           for u, (k, grid) in zip(point, grids.items())})
        if new is not None:
            sets.append(new)

    print(f"[CMD] :: [INFO ] : Sobol points {first} to {first + n_points - 1}, seed {seed}: "
          f"{len(sets)} parameter sets ({design.n_duplicates} duplicates, "
          f"{design.n_incoherent} incoherent)")
    _print_levels(sets, lists)
    return sets, {
        "cursor_start": first,
        "cursor_end": first + n_points,
        "n_points": n_points,
        "n_sets": len(sets),
        "n_collisions": design.n_duplicates,
        "n_incoherent": design.n_incoherent,
    }
