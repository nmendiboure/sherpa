"""Call sherpa, and read what a run has written."""

import hashlib
import json

import numpy as np
import pandas as pd

import sherpa.cli as cli
import sherpa.model.kinetics as kn
from sherpa.model.rates import Rates
from sherpa.records.totals import batch_files, cells_of


def sherpa(*argv):
    """sherpa("merge", "-o", folder): the command, in this process."""
    cli.main([str(a) for a in argv])


# --- A batch -----------------------------------------------------------------------------------

def simulations(batch) -> list:
    """The folders of its simulations."""
    return sorted(path for path in batch.iterdir() if path.is_dir())


def read_table(path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype={"uid": str})


def uid_of(batch, k_on) -> str:
    """The simulation that has this k_on."""
    space = read_table(batch / "parameters_space.tsv")
    return space.loc[space["k_on"] == k_on, "uid"].item()


def completed(batch) -> list[str]:
    return sorted(read_table(batch / "completed_datasets.tsv")["uid"])


# --- A simulation ------------------------------------------------------------------------------

def cell_files(sim) -> list:
    """The curves of its cells, written with -K only."""
    return sorted((sim / "records" / "trajectories").glob("*.npz"))


def cells_in_batches(sim) -> list[int]:
    """The cells added up in the files of its batches."""
    return sorted(cell for path in batch_files(sim / "records" / "batches") for cell in cells_of(path))


def is_aggregated(sim) -> bool:
    return any((sim / "records" / "aggregated").glob("*_summary_stats.tsv.gz"))


def fingerprint(sim, folder="*") -> dict[str, str]:
    """{file: digest of its content} for its records, or those of one folder. Without its batches:
    how the cells are cut depends on the number of workers."""
    return {str(path.relative_to(sim)): _digest(path)
            for path in sorted((sim / "records").glob(f"{folder}/*"))
            if path.parent.name != "batches"}


def _digest(path) -> str:
    """Of the values, so that neither the compression nor the last decimals count."""
    h = hashlib.sha256()
    if path.suffix == ".npz":
        with np.load(path) as z:
            for key in sorted(z.files):
                a = z[key]
                if a.dtype.kind == "f":
                    a = np.round(a.astype(np.float64), 9)
                h.update(f"{key}|{a.dtype.str}|{a.shape}|".encode())
                h.update(np.ascontiguousarray(a).tobytes())
    elif path.suffix == ".json":
        h.update(json.dumps(json.loads(path.read_text()), sort_keys=True).encode())
    else:
        h.update(pd.read_csv(path, sep="\t").to_csv(float_format="%.9g").encode())
    return h.hexdigest()[:16]


# --- The rates -----------------------------------------------------------------------------------

def make_rates(parameters: dict, *, ksize: int, size: int) -> Rates:
    """The rates of a filament of `size` nt, from the parameters of a yaml."""
    names = ("k_off1", "k_dloop", "koff1_adj", "l_commit", "rdh54_per_kb",
             "rdh54_blocks_elongation", "k_off2", "k_dext", "k_clip", "l_flap", "l_ref", "l_half",
             "s_mm")
    return Rates(ksize=ksize, size=size, time_grid=kn.build_time_grid(parameters),
                 **{name: parameters[name] for name in names})
