"""What the mobility study reads: its grids, the row of a simulation, contacts and 4C profiles."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sherpa.analysis.sweep.archive import (Batch, Simulation, build_table, first_passages,
                                           open_batch, read_files)
from sherpa.records.layout import find_batches


def discover_grids(root) -> dict[str, Batch]:
    """{name: grid} for the grids of a study:

        Lys2_LY__k_jump1_max/Lys2_LY__k_jump1_max__tau_open/job_{1,2}/
        Lys2_LY__k_jump1_max/Lys2_LY__k_jump1_max__k_jump2/job_{1,2}/

    or the only one if `root` is a grid itself, cut in jobs or not."""
    root = Path(root).expanduser().resolve()
    folders = {}
    for batch in find_batches(str(root)):
        above_jobs = [p for p in Path(batch).relative_to(root).parts if not re.match(r"job_\d+$", p)]
        folder = root / above_jobs[0] if above_jobs else root
        folders[folder.name] = folder
    return {name: open_batch(folders[name]) for name in sorted(folders)}


def _ratio(num, den):
    return num / den if den > 0 else np.nan


def mobility_row(sim: Simulation, donor: str, step_min: float) -> dict[str, float]:
    """How the filament moves in a simulation, and what comes out of it. A cell ends at its first
    extension (Tracker.summarize): a fraction of time is one of the search, not of the 8 h."""
    def total(name):
        return np.nansum(sim.stat(name))

    n_cells = float(sim.stats.shape[1])
    lifetime = total("n_time_intra") + total("n_time_inter")       # steps, summed over the cells
    away = lifetime - total("n_time_at_dsb")
    # The filament starts confined and alternates out and back, so one CYCLE, a jump1 out plus
    # the jump2 back, costs two moves (a trailing unfinished one costs one).
    n_cycles = np.ceil(np.nan_to_num(sim.stat("n_moves")) / 2.0)
    cycles = float(n_cycles.sum())
    ontarget, offtarget = total("n_ontarget_dloops"), total("n_offtarget_dloops")
    return {
        # mobility: what the three knobs actually produce
        "f_away": _ratio(away, lifetime),
        "trans_contact_frac": _ratio(total("n_contacts_inter"), total("n_contacts")),
        "n_cycles": float(np.median(n_cycles)),
        # a RATE, not a count: a cell that extends a D-loop at 60 min cannot have made 20 jumps,
        # so the raw count reads as "less mobile" exactly where mobility worked best.
        "moves_per_h": _ratio(total("n_moves"), lifetime * step_min / 60.0),
        "away_min": (away / n_cells) * step_min,                    # per cell, away from the DSB bin
        # MEASURED mean excursion, NOT 1/kjump2: the trace stops at the first extension, so the
        # excursion in progress is truncated and the mean saturates where the nominal one
        # keeps growing -- 133 min measured against 1000 min nominal at kjump2 = 0.001.
        # Figures that mean the nominal one must compute 1/kjump2 and label it "nominal".
        "dwell_min": _ratio(away, cycles) * step_min,
        # MEASURED cycle time = 1/kjump1 + 1/kjump2, read off the trace rather than the
        # rates: kjump1 is gated by tau_open and so is not the constant the formula wants,
        # and the crop at the first extension shortens the observation window.
        "cycle_min": _ratio(lifetime * step_min, cycles),
        # outcome
        "n_dloops_per_cell": total("n_dloops") / n_cells,
        "ontarget_per_cell": ontarget / n_cells,
        "offtarget_per_cell": offtarget / n_cells,
        "fidelity": _ratio(ontarget, ontarget + offtarget),
        **first_passages(sim.ecdf, donor, step_min),
    }


def build_study(grids: dict[str, Batch], cache: Path, n_workers: int,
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


def read_layout(sim: str) -> dict:
    """The chromosomes of a simulation, from its bins_meta.yaml."""
    return chrom_layout(yaml.safe_load(*read_files(sim, "bins_meta.yaml")))


def chrom_layout(meta):
    """Chromosome boundaries / midpoints / the DSB and donor bins, from bins_meta.yaml."""
    names = [str(x) for x in meta.get("bins_names", [])]
    chroms = [n.split(":")[0] for n in names]
    bounds = [0] + [i for i in range(1, len(chroms)) if chroms[i] != chroms[i - 1]] + [len(chroms)]
    order = [chroms[bounds[k]] for k in range(len(bounds) - 1)]
    mids = [(bounds[k] + bounds[k + 1]) / 2 for k in range(len(bounds) - 1)]
    dsb_idx = int(meta.get("dsb_bin_id", -1))
    dsb_chrom = chroms[dsb_idx] if 0 <= dsb_idx < len(chroms) else None
    donor_bins = [str(b) for b in (meta.get("donor_LYS2_bins") or [])]
    donor_idx = [names.index(b) for b in donor_bins if b in names]
    return dict(names=names, chroms=np.array(chroms), bounds=bounds, order=order, mids=mids,
                dsb_idx=dsb_idx, dsb_chrom=dsb_chrom, donor_idx=donor_idx)
