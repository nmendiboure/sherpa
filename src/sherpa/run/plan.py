"""The plan of a batch: its parameter sets with their uids, and those already simulated.

Two tables in the batch folder, one row per parameter set:

    parameters_space.tsv      the whole plan
    completed_datasets.tsv    the sets that are finished, added one by one by the orchestrator
"""

from os.path import exists, join
from typing import NamedTuple

import pandas as pd

from sherpa.design import parameters_uid


class Plan(NamedTuple):
    """What is left to run."""

    datasets: list[dict]      # the yaml of each parameter set
    uids: list[str]           # and its uid
    table: pd.DataFrame       # parameters_space.tsv
    completed_path: str       # completed_datasets.tsv


def _read(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype={"uid": str})


def write_plan(batch_dir: str, datasets: list[dict], ksize: int, binning: int) -> Plan:
    """Name the parameter sets and write the two tables. On a batch that exists, the sets already
    completed are left out, and the others are added to the tables (another block of a scan)."""
    uids = [parameters_uid(d["parameters"]) for d in datasets]
    table = pd.DataFrame([{"uid": uid, **d["parameters"], "ksize": ksize, "binning": binning}
                          for uid, d in zip(uids, datasets)])
    space_path = join(batch_dir, "parameters_space.tsv")
    completed_path = join(batch_dir, "completed_datasets.tsv")
    if exists(space_path):
        table = pd.concat([_read(space_path), table]).drop_duplicates(subset="uid")
    table = table.sort_values(by="uid").reset_index(drop=True)
    table.to_csv(space_path, sep="\t", index=False)

    done = set(uids) & set(_read(completed_path)["uid"]) if exists(completed_path) else set()
    if done:
        print(f"[CMD] :: [INFO ] : resuming {batch_dir}: {len(done)} parameter sets already "
              f"completed, {len(uids) - len(done)} to run", flush=True)
    if not exists(completed_path):
        table.head(0).to_csv(completed_path, sep="\t", index=False)
    left = [i for i, uid in enumerate(uids) if uid not in done]
    return Plan([datasets[i] for i in left], [uids[i] for i in left], table, completed_path)
