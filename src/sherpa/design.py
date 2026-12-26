"""The design of a study: its parameter sets, and the uid that names each one.

A yaml gives each parameter a value or a list. Three functions turn it into parameter sets, one
per command:

    run_sets     `sherpa run`:  the lists matched one to one
    grid_sets    `sherpa grid`: every combination of the lists
    scan_sets    `sherpa scan`: Sobol points spread over the lists

The uid of a set is a hash of its values (parameters_uid); the seed of every cell derives from it.
The type and the limits of each parameter are in parameters.py.
"""

import hashlib
import itertools
from collections import Counter

import numpy as np
from scipy.stats import qmc

from sherpa.parameters import NOT_IN_UID, PARAMETERS, read_value, refuse_repeats


# ----------------------------------------------------------------------------
# The uid of a parameter set
# ----------------------------------------------------------------------------
def parameters_uid(params: dict) -> str:
    """16 hex characters. Same model parameters, same uid: 22 or 22.0, in any order, for any
    filament and in any command."""
    values = {k: read_value(k, v) for k, v in params.items() if k not in NOT_IN_UID}
    return hashlib.sha256("".join(sorted(f"{k}:{v}" for k, v in values.items())).encode()
                          ).hexdigest()[:16]


def uid_to_seed_int(uid: str) -> int:
    """Its first 8 characters, as a 32-bit number: a part of the seed of each cell."""
    return int(uid[:8], 16)


# ----------------------------------------------------------------------------
# One parameter set
# ----------------------------------------------------------------------------
def coherent(params: dict) -> bool:
    """False when a jump would lose the D-loops and keep the fragments, less stable. A grid or a
    scan skips such sets."""
    return not (params.get("dloops_on_move") == "drop" and params.get("frags_on_move") == "keep")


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

    def make(self, values: dict) -> dict | None:
        """The set with these values for the varied parameters, None if it is skipped."""
        params = {k: read_value(k, v) for k, v in {**self.fixed, **values}.items()}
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
# The values of a scan
# ----------------------------------------------------------------------------
SCALES = ("linear", "log")


def is_range(value) -> bool:
    """[min, max, linear] or [min, max, log]."""
    return isinstance(value, list) and len(value) == 3 and value[2] in SCALES


def range_values(low: float, high: float, scale: str, n: int, whole: bool = False) -> list:
    """n values from low to high, both included: equal steps (linear) or equal ratios (log). They
    are rounded to 3 digits, more if two of them became the same.

    whole: to whole numbers instead, each one once. A narrow range then gives fewer than n values."""
    spread = np.geomspace if scale == "log" else np.linspace
    inside = spread(low, high, n)[1:-1]
    if whole:
        return sorted({low, high, *(round(float(v)) for v in inside)})
    for digits in range(3, 16):
        values = [float(low), *(float(f"{v:.{digits}g}") for v in inside), float(high)]
        if len(set(values)) == n:
            break
    return values


def scan_values(params: dict, n: int) -> dict:
    """The parameters of a scan, each range replaced by its n values. A category (text, true or
    false) keeps its list."""
    if not isinstance(n, int) or n < 2:
        raise ValueError(f"scan: values: must be a whole number >= 2 (got {n})")
    out = dict(params)
    for key, given in params.items():
        if not isinstance(given, list) or PARAMETERS[key].type in (bool, str):
            continue
        if not is_range(given):
            raise ValueError(f"{key}: in a scan, write [min, max, linear] or [min, max, log], "
                             f"got {given}. For chosen values: `sherpa grid`.")
        low, high, scale = read_value(key, given[0]), read_value(key, given[1]), given[2]
        if not low < high or (scale == "log" and low <= 0):
            raise ValueError(f"{key}: {given}: min must be below max, and above 0 in log")
        out[key] = range_values(low, high, scale, n, whole=PARAMETERS[key].type is int)
    return out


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


def sobol_points(points: int, block: int = 0, shard: int = 1, n_shards: int = 1) -> tuple[int, int]:
    """(first Sobol point, number of points) of shard K of N in a scan, K from 1.

    The block B of a study holds the points B x points to (B + 1) x points - 1: B = 0 is the first
    study, B = 1 extends it. Its shards cut it in N equal parts.

    Sobol points are evenly spread only by groups of 2^m that start on a multiple of 2^m: `points`
    and N must be powers of 2."""
    for name, value in (("points", points), ("block", block)):
        if type(value) is not int:
            raise ValueError(f"scan: {name}: must be a whole number (got {value!r})")
    if not _is_pow2(points):
        raise ValueError(f"scan points must be a power of 2 (got {points}): Sobol points are "
                         f"balanced only in blocks of 2^m. Choose {_pow2_choice(points)}.")
    if block < 0:
        raise ValueError(f"scan block must be >= 0 (got {block})")
    if not _is_pow2(n_shards):
        raise ValueError(f"the number of shards of a scan must be a power of 2 (got {n_shards}): "
                         f"choose {_pow2_choice(n_shards)} shards")
    if n_shards > points:
        raise ValueError(f"{n_shards} shards for {points} points: at most {points} shards")
    _check_shard(shard, n_shards)
    per_shard = points // n_shards
    return block * points + (shard - 1) * per_shard, per_shard


def _check_shard(shard: int, n_shards: int) -> None:
    if not 1 <= shard <= n_shards:
        raise ValueError(f"shard {shard} does not exist: shards are 1 to {n_shards}")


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
    if len({len(v) for v in lists.values()}) > 1:
        raise ValueError("`sherpa run` matches the lists one to one: they must have the same length")
    design = _Design(data, fixed)
    sets = [design.make(dict(zip(lists, values))) for values in zip(*lists.values())]
    return [s for s in sets if s is not None]


def grid_sets(data: dict, shard: int = 1, n_shards: int = 1) -> list[dict]:
    """`sherpa grid`: every combination of the lists, or those of shard K of N.

    Every shard goes through the same grid in the same order and keeps one combination out of N:
    they share the grid without overlap, and take about the same time."""
    _check_shard(shard, n_shards)
    fixed, lists = _split_params(data)
    refuse_repeats(lists)
    design = _Design(data, fixed)
    sets, n_total = [], 0
    for values in itertools.product(*lists.values()):
        new = design.make(dict(zip(lists, values)))
        if new is None:
            continue
        if n_total % n_shards == shard - 1:
            sets.append(new)
        n_total += 1
    if n_shards > n_total:
        raise ValueError(f"{n_shards} shards for {n_total} combinations: at most {n_total} shards")
    print(f"[CMD] :: [INFO ] : shard {shard}/{n_shards}: {len(sets)} of the {n_total} combinations")
    return sets


def scan_sets(data: dict, points: int, block: int = 0, shard: int = 1,
              n_shards: int = 1) -> tuple[list[dict], dict | None]:
    """`sherpa scan`: the Sobol points of the study, or those of shard K of N, each one snapped onto
    the lists. The points depend only on seed_zero and on the number of lists.

    Returns the sets, and what sobol_design.json says of them (None if the yaml has no list)."""
    first, n_points = sobol_points(points, block, shard, n_shards)
    fixed, lists = _split_params(data)
    if not lists:
        return [data], None
    refuse_repeats(lists)
    for k, v in lists.items():
        if len(v) < 2:
            raise ValueError(f"the list of {k} must hold at least 2 values")

    seed = int(data["parameters"]["seed_zero"])
    sampler = qmc.Sobol(d=len(lists), scramble=True, seed=seed)
    if first > 0:
        sampler.fast_forward(first)
    design = _Design(data, fixed)
    sets = []
    for point in sampler.random(n_points):
        new = design.make({k: values[min(int(u * len(values)), len(values) - 1)]
                           for u, (k, values) in zip(point, lists.items())})
        if new is not None:
            sets.append(new)

    last = first + n_points - 1
    print(f"[CMD] :: [INFO ] : Sobol points {first} to {last}, seed {seed}: "
          f"{len(sets)} parameter sets ({design.n_duplicates} duplicates, "
          f"{design.n_incoherent} incoherent)")
    _print_levels(sets, lists)
    return sets, {
        "parameters": list(lists),
        "seed_zero": seed,
        "points": points,
        "block": block,
        "shard": f"{shard}/{n_shards}",
        "first_point": first,
        "last_point": last,
        "n_sets": len(sets),
        "n_duplicates": design.n_duplicates,
        "n_incoherent": design.n_incoherent,
    }
