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


def _completed(path: str, uids: list[str]) -> set[str]:
    """The uids of the plan that a former run of the same command finished."""
    if not exists(path):
        return set()
    return set(pd.read_csv(path, sep="\t", dtype={"uid": str})["uid"]) & set(uids)


def write_plan(batch_dir: str, datasets: list[dict], ksize: int, binning: int) -> Plan:
    """Name the parameter sets and write the two tables. The same command again on the same
    batch resumes it: the sets already completed are left out of the plan."""
    used: set[str] = set()
    uids = [parameters_uid(d["parameters"], used) for d in datasets]
    table = pd.DataFrame([{"uid": uid, **d["parameters"], "ksize": ksize, "binning": binning}
                          for uid, d in zip(uids, datasets)])
    table = table.sort_values(by="uid").reset_index(drop=True)
    table.to_csv(join(batch_dir, "parameters_space.tsv"), sep="\t", index=False)

    completed_path = join(batch_dir, "completed_datasets.tsv")
    done = _completed(completed_path, uids)
    if done:
        print(f"[CMD] :: [INFO ] : resuming {batch_dir}: {len(done)} parameter sets already "
              f"completed, {len(uids) - len(done)} to run", flush=True)
    else:
        table.head(0).to_csv(completed_path, sep="\t", index=False)
    left = [i for i, uid in enumerate(uids) if uid not in done]
    return Plan([datasets[i] for i in left], [uids[i] for i in left], table, completed_path)
