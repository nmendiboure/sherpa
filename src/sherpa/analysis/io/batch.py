"""Read a batch: its parameter table, its yaml, and where each simulation is."""

import re
from dataclasses import dataclass
from os.path import normpath
from pathlib import Path

import pandas as pd

from sherpa.parameters import changing_params, code_categories
from sherpa.records.config import read_config


@dataclass(frozen=True)
class Batch:
    folders: dict[str, str]             # uid -> folder of the simulation
    params: pd.DataFrame                # one row per simulation: uid, parameters
    config: dict                        # its config.yaml

    @property
    def filament(self) -> str:
        return self.config["filament"]["name"]

    @property
    def donors(self) -> list[str]:
        return [d["name"] for d in self.config["donors"]]

    @property
    def n_cells(self) -> int:
        return int(self.params["n_cells"].iloc[0])

    @property
    def changing(self) -> list[str]:
        """The parameters that vary."""
        return changing_params(self.params)


def read_params(path) -> pd.DataFrame:
    return code_categories(pd.read_csv(path, sep="\t", dtype={"uid": str}))


def read_design(folder) -> pd.DataFrame:
    """The parameter table of a batch, whose simulations may still be archived."""
    folder = Path(folder)
    merged = (folder / "manifest.tsv").is_file()
    return read_params(folder / ("completed_datasets.tsv" if merged else "parameters_space.tsv"))


def read_batch(folder) -> Batch:
    """A batch made by `sherpa merge` (its manifest.tsv says where the simulations are), or the folder
    of a run."""
    folder = Path(folder).expanduser().resolve()
    if (folder / "manifest.tsv").is_file():
        folders = _merged_folders(folder)
    else:
        folders = {f.name: str(f) for f in folder.iterdir()
                   if f.is_dir() and re.fullmatch(r"[0-9a-f]+", f.name)}
    if not folders:
        raise FileNotFoundError(f"no folder of a simulation in {folder}. Still archived? `sherpa extract`.")
    return Batch(folders=folders, params=read_design(folder), config=read_config(folder))


def _merged_folders(folder: Path) -> dict[str, str]:
    """manifest.tsv gives the paths relative to it, so a merged batch and its sources can move together."""
    manifest = pd.read_csv(folder / "manifest.tsv", sep="\t", dtype={"uid": str})
    folders = {uid: normpath(folder / path) for uid, path in zip(manifest["uid"], manifest["sim_path"])}
    missing = [path for path in folders.values() if not Path(path).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of the {len(folders)} simulations of {folder} are not where manifest.tsv "
            f"says (first: {missing[0]}). Still archived? `sherpa extract`. Moved? `sherpa merge` again.")
    return folders
