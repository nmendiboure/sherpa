"""How a batch lies on disk.

    <batch>/                    or, for a study cut in shards, <study>/shard_1/, shard_2/...
        parameters_space.tsv    marks the folder of a batch
        <uid>/ or <uid>.tar     one per simulation
"""

import os
import re
from os.path import abspath, isdir, join

_UID_RE = re.compile(r"^[0-9a-f]+$")


def is_uid(name: str) -> bool:
    return bool(_UID_RE.match(name))


def simulation_folders(simulation: str) -> dict[str, str]:
    """The folders of one simulation, by a short name."""
    records = join(simulation, "records")
    return {
        "batches": join(records, "batches"),            # one file per batch of cells
        "trajs": join(records, "trajectories"),         # one file per cell, with -K
        "stats": join(records, "statistics"),           # the same
        "occup": join(records, "occupancy"),            # the cells drawn one by one
        "plots": join(simulation, "plots"),
    }


def find_batches(root: str) -> list[str]:
    """`root` if it is a batch, else every batch it holds at any depth."""
    root = abspath(root)
    if not isdir(root):
        raise FileNotFoundError(f"no folder {root}")
    batches = []
    for folder, subfolders, files in os.walk(root):
        if "parameters_space.tsv" in files:
            batches.append(folder)
            subfolders[:] = []                 # nothing to find in its simulations
        else:
            subfolders[:] = [d for d in subfolders if not d.startswith(".")]
    if not batches:
        raise FileNotFoundError(f"no parameters_space.tsv under {root}: not a batch")
    return sorted(batches)


def list_simulations(batch: str) -> dict[str, bool]:
    """{uid: whether its folder <uid>/ is there}. False: there is only its archive."""
    names = os.listdir(batch)
    found = {name[:-len(".tar")]: False for name in names
             if name.endswith(".tar") and is_uid(name[:-len(".tar")])}
    found |= {name: True for name in names if is_uid(name) and isdir(join(batch, name))}
    return found
