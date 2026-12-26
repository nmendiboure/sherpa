"""The plan of a batch: its parameter sets with their uids, and those already simulated.

write_plan makes the folder of the batch:

    config.yaml               the yaml, and what it was run with (records/config.py)
    parameters_space.tsv      one row per parameter set
    completed_datasets.tsv    those that are finished, added one by one by the orchestrator
"""

import os
from os.path import exists, join
from typing import NamedTuple

import pandas as pd

from sherpa.design import parameters_uid
from sherpa.records.config import write_config
from sherpa.run.prepare import RunSetup


class Plan(NamedTuple):
    """What is left to run."""

    datasets: list[dict]      # the yaml of each parameter set
    uids: list[str]           # and its uid
    table: pd.DataFrame       # parameters_space.tsv
    completed_path: str       # completed_datasets.tsv


def _read(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype={"uid": str})


def write_plan(setup: RunSetup, datasets: list[dict]) -> Plan:
    """Make the folder of the batch. If it exists, the sets already completed are left out, and
    the new ones are added to the tables (another block of a scan)."""
    batch_dir = setup.batch_dir
    os.makedirs(batch_dir, exist_ok=True)
    write_config(batch_dir, setup.yaml_text, setup.made_with)

    uids = [parameters_uid(d["parameters"]) for d in datasets]
    table = pd.DataFrame([{"uid": uid, **d["parameters"], "ksize": setup.filament.ksize,
                           "binning": setup.genome.binsize} for uid, d in zip(uids, datasets)])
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
