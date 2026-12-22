"""config.yaml, the yaml of a batch: what its simulations were made from.

    <batch>/config.yaml     the yaml given to sherpa, comments kept, then a block `made_with:`

The uid only names the parameters of the model. Everything else is compared here, before
simulations are put together: when a batch is resumed, by `sherpa merge`, by `sherpa combine`.
"""

import re
from os.path import exists, join

import yaml

from sherpa.parameters import NOT_IN_UID, PARAMETERS

CONFIG = "config.yaml"

# What may change in a batch without making its simulations different: which points of the scan
# are drawn, and which figures.
POINTS = ("scan: points", "scan: block")
FREE = (*POINTS, "plots: format", "plots: traj", "plots: aggr: list")

# The parameters of the model. A merge may gather several values: the tables hold them.
MODEL = tuple(f"parameters: {k}" for k in PARAMETERS if k not in (*NOT_IN_UID, "dt", "n_hours"))

# What the constructs of `combine` do not share. Their parameters are matched by uid.
CONSTRUCT = ("filament", "donors", "parameters", "plots", *POINTS, "made_with: genome",
             "made_with: genome_sha1")

# Another numba or a comment changes it: worth a warning, not a refusal.
ENGINE = "made_with: engine"


# ----------------------------------------------------------------------
# Read and write
# ----------------------------------------------------------------------
def read_config(batch) -> dict:
    path = join(batch, CONFIG)
    if not exists(path):
        raise FileNotFoundError(f"no {CONFIG} in {batch}: not a batch, or one of an older sherpa")
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def write_config(batch: str, text: str, made_with: dict) -> None:
    """`text`: the yaml given to sherpa. The block of a former run is replaced."""
    text = re.sub(r"^made_with:.*\n(?:[ \t]+.*\n?)*", "", text, flags=re.M).rstrip()
    block = yaml.safe_dump({"made_with": made_with}, sort_keys=False)
    block = block.replace("made_with:", "made_with:   # written by sherpa", 1)
    with open(join(batch, CONFIG), "w", encoding="utf-8") as fh:
        fh.write(f"{text}\n\n{block}")


# ----------------------------------------------------------------------
# Compare
# ----------------------------------------------------------------------
def _flat(content, name: str = "") -> dict:
    """{"plots: aggr: smoothing_4c": 480, ...}"""
    if not isinstance(content, dict):
        return {name: content}
    return {k: v for key, value in content.items()
            for k, v in _flat(value, f"{name}: {key}" if name else str(key)).items()}


def _flat_config(config: dict) -> dict:
    donors = {d["name"]: {k: v for k, v in d.items() if k != "name"} for d in config["donors"]}
    return {"donors": list(donors), **_flat({**config, "donors": donors})}


def _short(value) -> str:
    text = str(value)
    return text if len(text) <= 40 else f"{text[:12]}... ({len(text)} characters)"


def differences(first: dict, second: dict, ignored: tuple = ()) -> dict[str, str]:
    """{"parameters: n_cells": "100 -> 6000"} for what differs. A name in `ignored` leaves out
    everything under it."""
    a, b = _flat_config(first), _flat_config(second)
    return {key: f"{_short(a.get(key, '-'))} -> {_short(b.get(key, '-'))}"
            for key in dict.fromkeys([*a, *b]) if a.get(key) != b.get(key)
            and not any(key == name or key.startswith(f"{name}: ") for name in ignored)}


def _refuse(found: dict[str, str], problem: str, advice: str) -> None:
    engine = found.pop(ENGINE, None)
    if found:
        lines = "".join(f"\n  - {key}: {change}" for key, change in found.items())
        raise ValueError(f"{problem}:{lines}\n{advice}")
    if engine:
        print(f"[CFG] :: [WARN ] : the code of the engine changed ({engine}), or numba or numpy did",
              flush=True)


def check_resumable(batch: str, config: dict) -> None:
    """The batch exists: this yaml must be the one it was made from."""
    _refuse(differences(read_config(batch), config, FREE),
            f"{batch} already holds other simulations",
            "Give this one another name (-N), or remove that folder.")


def check_mergeable(batches: list[str]) -> dict:
    """Refuse batches whose simulations cannot stand in one table. Returns the first config."""
    first, *others = map(read_config, batches)
    for batch, config in zip(batches[1:], others):
        _refuse(differences(first, config, FREE + MODEL),
                f"{batches[0]} and {batch} cannot be merged", "Only the model parameters may differ.")
    return first


def check_combinable(first: dict, second: dict, names: str) -> None:
    """Two constructs, simulated in the same way."""
    _refuse(differences(first, second, CONSTRUCT), f"{names} were not simulated in the same way",
            "Only the filament, the donors and the genome may differ.")
