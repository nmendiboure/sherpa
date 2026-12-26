"""What the mobility study reads: its grids, the row of a simulation, contacts and 4C profiles."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sherpa.analysis.sweep.archive import Grid, Simulation, build_table, first_passages, open_grid, ratio, read_files
from sherpa.records.layout import find_batches


def discover_grids(root) -> dict[str, Grid]:
    """{name: grid} for the grids of a study:

        Lys2_LY__k_jump1_max/Lys2_LY__k_jump1_max__tau_open/shard_{1,2}/
        Lys2_LY__k_jump1_max/Lys2_LY__k_jump1_max__k_jump2/shard_{1,2}/

    or the only one if `root` is a grid itself, cut in shards or not."""
    root = Path(root).expanduser().resolve()
    folders = {}
    for batch in find_batches(str(root)):
        above = [p for p in Path(batch).relative_to(root).parts if not re.match(r"shard_\d+$", p)]
        folder = root / above[0] if above else root
        folders[folder.name] = folder
    return {name: open_grid(folders[name]) for name in sorted(folders)}


def mobility_row(sim: Simulation, donor: str) -> dict[str, float]:
    """How the filament moves in a simulation, and what comes out of it. A cell ends at its first
    extension (Tracker.summarize): a fraction of time is one of the search, not of the 8 h."""
    n_cells, total = float(sim.stats.shape[1]), sim.total
    lifetime = (total("time_intra") + total("time_inter")) / 60       # min, summed over the cells
    away = lifetime - total("time_at_dsb") / 60
    # The filament starts confined and alternates out and back, so one CYCLE, a jump1 out plus
    # the jump2 back, costs two moves (a trailing unfinished one costs one).
    n_cycles = np.ceil(np.nan_to_num(sim.stat("n_moves")) / 2.0)
    cycles = float(n_cycles.sum())
    ontarget, offtarget = total("n_ontarget_dloops"), total("n_offtarget_dloops")
    return {
        # mobility: what the three knobs actually produce
        "f_away": ratio(away, lifetime),
        "inter_contact_frac": ratio(total("nt_in_contact_inter"), total("nt_in_contact")),
        "n_cycles": float(np.median(n_cycles)),
        # per hour: a cell that extends a D-loop early has no time to move much
        "moves_per_h": ratio(total("n_moves"), lifetime / 60),
        "away_min": away / n_cells,                                 # per cell, away from the DSB bin
        # below 1/k_jump2 and 1/k_jump1 + 1/k_jump2: the last excursion is cut by the first extension
        "dwell_min": ratio(away, cycles),
        "cycle_min": ratio(lifetime, cycles),
        # outcome
        "n_dloops_per_cell": total("n_dloops") / n_cells,
        "ontarget_per_cell": ontarget / n_cells,
        "offtarget_per_cell": offtarget / n_cells,
        "fidelity": ratio(ontarget, ontarget + offtarget),
        **first_passages(sim, donor),
    }


def build_study(grids: dict[str, Grid], cache: Path, n_workers: int,
                recompute: bool = False) -> dict[str, pd.DataFrame]:
    """{grid: its table}, all kept in one file, `cache`, with a column `grid`. The grids do not
    vary the same parameters: the columns of the others are empty, and dropped here."""
    if cache.is_file() and not recompute:
        study = pd.read_csv(cache, sep="\t", dtype={"uid": str, "grid": str})
        if set(study["grid"]) == set(grids):
            return {name: study[study["grid"] == name].drop(columns="grid").dropna(axis=1, how="all")
                    for name in grids}
    tables = {name: build_table(batch, mobility_row, n_workers) for name, batch in grids.items()}
    pd.concat([table.assign(grid=name) for name, table in tables.items()],
              ignore_index=True).to_csv(cache, sep="\t", index=False)
    return tables


def read_layout(sim: str, donor: str) -> dict:
    """The chromosomes along the bins of a 4C profile, and the bins of the donor."""
    meta = yaml.safe_load(*read_files(sim, "bins_meta.yaml"))
    names = meta["bins_names"]
    chroms = np.array([name.split(":")[0] for name in names])
    bounds = [0, *(np.flatnonzero(chroms[1:] != chroms[:-1]) + 1), len(chroms)]
    return {"chroms": chroms, "bounds": bounds, "order": [chroms[b] for b in bounds[:-1]],
            "mids": [(a + b) / 2 for a, b in zip(bounds, bounds[1:])], "dsb_chrom": chroms[meta["dsb_bin_id"]],
            "donor_idx": [names.index(b) for b in meta[f"donor_{donor}_bins"]]}
