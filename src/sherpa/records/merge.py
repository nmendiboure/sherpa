"""Put several batches (the jobs of a study, reruns) together for the analyses.

The simulations stay where they are. The merged folder holds:

    completed_datasets.tsv   the simulations that finished, with their parameters
    parameters_space.tsv     those that were planned
    manifest.tsv             where the folder of each one is, from the merged folder
    config.yaml              the filament, the donors, the plots
    merge_report.json        what was merged
"""

import glob
import json
import os
from os.path import abspath, basename, exists, join, relpath

import pandas as pd
import yaml

from sherpa.records.layout import find_batches, is_uid, list_simulations

# the batches must agree on these columns of parameters_space.tsv
SAME_IN_ALL = ("n_hours", "dt", "dump_every", "ksize", "binning", "seed_zero")


def _read_table(path: str) -> pd.DataFrame:
    """A table with one row per uid. A uid is a text: read as a number it would be lost."""
    table = pd.read_csv(path, sep="\t", dtype={"uid": str})
    known = table["uid"].map(is_uid).astype(bool)
    if not known.all():
        print(f"[UTL] :: [WARN ] : {path}: {int((~known).sum())} row(s) without a uid, dropped")
    return table[known]


def read_yaml(batch: str) -> dict:
    paths = sorted(glob.glob(join(batch, "*.yaml")))
    if not paths:
        raise FileNotFoundError(f"no yaml in {batch}")
    with open(paths[0], encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _check_same(configs: list[dict], plans: list[pd.DataFrame]) -> dict:
    """Refuse batches of different studies. Returns what they have in common."""
    values = {
        "filament": {c["filament"]["name"] for c in configs},
        "donors": {",".join(d["name"] for d in c["donors"]) for c in configs},
        **{key: {v for plan in plans for v in plan[key].unique().tolist()} for key in SAME_IN_ALL},
    }
    for key, found in values.items():
        if len(found) > 1:
            raise ValueError(f"these batches do not have the same {key}: {sorted(found)}")
    return {key: next(iter(found), None) for key, found in values.items()}


def _put_together(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """One table, sorted by uid. A uid found twice is the same simulation: the first is kept."""
    return (pd.concat(tables, ignore_index=True).drop_duplicates(subset="uid", keep="first")
            .sort_values(by="uid").reset_index(drop=True))


def merge(roots: list[str], output_dir: str) -> dict:
    """Merge these batches, or studies cut in jobs, into `output_dir`. Returns the report."""
    batches = [batch for root in roots for batch in find_batches(root)]
    configs = [read_yaml(batch) for batch in batches]
    plans = [_read_table(join(batch, "parameters_space.tsv")) for batch in batches]
    done = [_read_table(path) if exists(path := join(batch, "completed_datasets.tsv"))
            else plan.head(0) for batch, plan in zip(batches, plans)]
    common = _check_same(configs, plans)

    places, n_archived = [], 0
    for batch, plan, completed in zip(batches, plans, done):
        found, completed_uids = list_simulations(batch), set(completed["uid"])
        n_archived += sum(not extracted for extracted in found.values())
        places.append(pd.DataFrame({
            "uid": list(found),
            "sim_path": [relpath(join(batch, uid), output_dir) for uid in found],
            "in_completed": [uid in completed_uids for uid in found],
            "job": basename(batch),
        }))
        print(f"[UTL] :: [INFO ] : {batch}: {len(completed)} completed of "
              f"{len(plan)} planned, {len(found)} on disk")

    completed, planned, manifest = map(_put_together, (done, plans, places))
    n_missing = len(set(completed["uid"]) - set(manifest["uid"]))
    report = {
        "batches": batches,
        "output_dir": abspath(output_dir),
        "n_completed": len(completed),
        "n_planned": len(planned),
        "n_on_disk": len(manifest),
        "n_twice": sum(map(len, places)) - len(manifest),
        "n_completed_missing": n_missing,
        "n_not_extracted": n_archived,
        **common,
    }

    os.makedirs(output_dir, exist_ok=True)
    for name, table in (("completed_datasets", completed), ("parameters_space", planned),
                        ("manifest", manifest)):
        table.to_csv(join(output_dir, f"{name}.tsv"), sep="\t", index=False)
    with open(join(output_dir, "config.yaml"), "w", encoding="utf-8") as fh:
        yaml.dump({key: configs[0][key] for key in ("filament", "donors", "plots")}, fh,
                  default_flow_style=False, sort_keys=False)
    with open(join(output_dir, "merge_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(f"[UTL] :: [DONE ] : {len(batches)} batch(es), {len(completed)} simulations completed "
          f"of {len(planned)} planned -> {output_dir}")
    if n_missing:
        print(f"[UTL] :: [WARN ] : {n_missing} completed simulation(s) are not on disk")
    if n_archived:
        print(f"[UTL] :: [WARN ] : {n_archived} simulation(s) still archived: run `sherpa extract`, "
              f"the analyses read folders")
    return report
