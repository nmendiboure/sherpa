"""Aggregate one simulation: pool its cells, write records/aggregated/, draw its figures.

main, at the end, gives the steps: read the settings, pool the cells (totals.py), turn their sums
into Results, save them, draw them (figures.py). It runs in one process, except the figures;
`sherpa run -A` queues it on its workers once the last cell of a simulation is back.
"""

import json
import os
import re
import time
from os.path import basename, exists, join
from typing import NamedTuple

import numpy as np
import pandas as pd
import yaml

import sherpa.model.kinetics as kn
from sherpa.records.figures import draw_figures
from sherpa.records.multi_invasions import multi_invasions
from sherpa.records.totals import Totals, batch_files, cells_of
from sherpa.smoothing import points_each_side, smooth


class Results(NamedTuple):
    """What the cells of a simulation give together. Every curve has one value per dump, from 0 to
    n_hours. Nothing is smoothed here, but the 4C profiles."""

    dlc_raw: dict[str, np.ndarray]            # donor -> paired nt [cells, dumps]
    dlc: dict[str, np.ndarray]                # donor -> DLC [crosslinkers, dumps]
    frac_bp_donors: dict[str, np.ndarray]     # donor -> % of the filament paired with it [dumps]
    frac_bp_total: np.ndarray                 # % paired, anywhere [dumps]
    frac_bp_offtarget: np.ndarray             # % paired, off the donors [dumps]
    contacts: np.ndarray                      # contacts [dumps, bins]
    contacts_dloops_only: np.ndarray          # the same, D-loops only
    profiles_4c: np.ndarray                   # 4C profile [hours, bins]
    intra_ratio_4c: np.ndarray                # share on the broken chromosome [hours, cells]
    ecdf: dict[str, np.ndarray]               # event -> fraction of cells that reached it [dumps]
    stats: pd.DataFrame                       # one row per cell, times in s, exact to a step
    dloops: pd.DataFrame                      # one row per D-loop, the same


# ----------------------------------------------------------------------
# Reading: the settings, then the cells
# ----------------------------------------------------------------------
def _parse_donor_ratios(raw, donor_names: list[str]):
    """`plots: aggr: donor_ratios:`, "NUM/DENOM" or a list of them -> [(numerator, denominator)],
    in the case of the donors' names. None if there is none."""
    if not raw:
        return None
    if isinstance(raw, str):
        raw = [raw]

    lookup = {d.lower(): d for d in donor_names}
    pairs: list[tuple[str, str]] = []
    for entry in raw:
        parts = [p.strip() for p in str(entry).split("/")]
        if len(parts) != 2 or not all(parts):
            raise ValueError(
                f"Invalid donor_ratios entry {entry!r}: expected 'NUM/DENOM' "
                f"with exactly two donor names separated by '/'."
            )
        resolved = []
        for name in parts:
            canonical = lookup.get(name.lower())
            if canonical is None:
                raise ValueError(
                    f"Unknown donor {name!r} in donor_ratios entry {entry!r}. "
                    f"Available donors: {', '.join(donor_names)}."
                )
            resolved.append(canonical)
        num, den = resolved
        if num == den:
            raise ValueError(
                f"donor_ratios entry {entry!r} has identical numerator and "
                f"denominator ({num})."
            )
        pairs.append((num, den))
    return pairs


def plot_windows(aggr: dict, grid: kn.TimeGrid, bin_size: int) -> dict:
    """The windows of `plots: aggr:`, from s, bp and hours to points of the curves. Refuse those
    that fall between two points. A run calls it before its first cell, to check them."""
    hours = aggr["hours_4c"]
    late = [h for h in hours if not 0 <= h <= grid.n_hours]
    if late:
        raise ValueError(f"hours_4c: {late} not between 0 and n_hours ({grid.n_hours})")
    return {
        # points on each side
        **{key: points_each_side(aggr.get(key, 0), grid.dump_every, f"{key} (s), in dumps")
           for key in ("smoothing_dlc", "smoothing_ratio", "smoothing_4c")},
        # the same yaml serves for several sizes of bins: the whole bins in this width
        "convolution_4c": int(aggr["convolution_4c"] // bin_size),
        "hours_4c": hours,
        "dumps_4c": [kn.times_in(h * 3600, grid.dump_every, "hours_4c (in s), in dumps")
                     for h in hours],
    }


def _read_yaml(path: str) -> dict:
    if not exists(path):
        raise FileNotFoundError(f"{path} not found.")
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _load_metadata(simu_dir: str) -> dict:
    """The settings of the simulation, its bins and the files of its cells."""
    records = join(simu_dir, "records")
    trajs, stats = join(records, "trajectories"), join(records, "statistics")
    for path in (trajs, stats):
        if not exists(path):
            raise FileNotFoundError(f"{path} not found.")

    data = _read_yaml(join(simu_dir, f"{basename(simu_dir)}.yaml"))
    params, aggr, donors = data["parameters"], data["plots"]["aggr"], data["donors"]
    donor_names = [d["name"] for d in donors]
    crosslinkers, grid = aggr["crosslinkers"], kn.build_time_grid(params)

    bins = _read_yaml(join(simu_dir, "bins_meta.yaml"))
    if "intra_bins_id" not in bins:
        raise KeyError(f"{simu_dir}/bins_meta.yaml has no 'intra_bins_id': this simulation is too "
                       f"old to be aggregated. Run it again.")

    batches = batch_files(trajs)
    if batches:
        cells = [c for path in batches for c in cells_of(path)]
    else:
        cells = sorted(int(m[1]) for name in os.listdir(trajs) if (m := re.search(r"cell_(\d+)", name)))
    if len(set(cells)) != len(cells):
        raise ValueError(f"{trajs}: the same cells are in several files. Run this simulation again.")

    return {
        # the filament, the donors, the time
        "filament_name": data["filament"]["name"],
        "filament_size": len(data["filament"]["sequence"]),
        "donor_names": donor_names,
        "donors_bins": {d: bins[f"donor_{d}_bins"] for d in donor_names},
        "n_hours": grid.n_hours,
        "n_dumps": grid.n_dumps,
        "dump_every": grid.dump_every,
        # the bins
        "bins_names": bins["bins_names"],
        "n_bins": len(bins["bins_names"]),
        "bin_size": bins["bin_size"],
        "dsb_bin_id": bins["dsb_bin_id"],
        "intra_bins_ids": bins["intra_bins_id"],
        # the cells
        "cells_list": cells,
        "n_cells": len(cells),
        "batch_files": batches,
        "trajs_dir": trajs,
        "stats_dir": stats,
        "aggr_dir": join(records, "aggregated"),
        "plots_dir": join(simu_dir, "plots"),
        # `plots: aggr:` of the yaml. The density 1 is the raw DLC, kept for reference
        "plots_list": aggr.get("list") or [],
        "crosslinkers": crosslinkers if 1 in crosslinkers else [1] + crosslinkers,
        "bin_size_4c": aggr["bin_size_4c"],
        **plot_windows(aggr, grid, bins["bin_size"]),
        "donor_ratios": _parse_donor_ratios(aggr.get("donor_ratios"), donor_names),
        "position_reference": aggr.get("position_reference", None),
        "donors_measured": {d["name"]: float(d["viability"]) for d in donors if "viability" in d},
    }


def _pool_cells(meta: dict) -> Totals:
    """Every cell of the simulation, from the files of the batches or else of the cells."""
    donors, name = meta["donor_names"], meta["filament_name"]
    cells = Totals(donors, meta["n_cells"], meta["n_dumps"], meta["n_bins"],
                   meta["intra_bins_ids"])
    if meta["batch_files"]:
        for path in meta["batch_files"]:
            with np.load(path) as batch:
                cells.merge(batch)
        return cells

    for c in meta["cells_list"]:
        with open(join(meta["stats_dir"], f"{name}_stats_cell_{c}.json"), encoding="utf-8") as f:
            summary = json.load(f)["summary"]
        with np.load(join(meta["trajs_dir"], f"{name}_track_traj_cell_{c}.npz")) as traj, \
                np.load(join(meta["stats_dir"], f"{name}_dloops_cell_{c}.npz")) as dloops:
            cells.add(c, traj, summary, dloops)
    return cells


# ----------------------------------------------------------------------
# Computing
# ----------------------------------------------------------------------
def _smooth_along_genome(meta: dict, profile: np.ndarray) -> np.ndarray:
    """convolution_4c bins on each side. The window stops at the ends of the chromosome."""
    chromosomes = [name.split(":")[0] for name in meta["bins_names"]]
    ends = [i for i in range(1, len(chromosomes)) if chromosomes[i] != chromosomes[i - 1]]
    return np.concatenate([smooth(part, meta["convolution_4c"]) for part in np.split(profile, ends)])


def _4c_windows(meta: dict) -> list[slice]:
    """The dumps averaged around each hour of the 4C, smoothing_4c on each side."""
    around = meta["smoothing_4c"]
    return [slice(max(0, dump - around), dump + around + 1) for dump in meta["dumps_4c"]]


def _4c_profiles(meta: dict, contacts: np.ndarray, windows: list[slice]) -> np.ndarray:
    """The share of the contacts in each bin, around each hour. 0 where there is no contact."""
    profiles = np.zeros((len(windows), meta["n_bins"]))
    for profile, window in zip(profiles, windows):
        nt = contacts[window].sum(axis=0).astype(float)
        if nt.any():
            share = nt / nt.sum() * (meta["bin_size_4c"] / meta["bin_size"])
            profile[:] = _smooth_along_genome(meta, share)
    return profiles


def _4c_intra_ratio(totals: Totals, windows: list[slice]) -> np.ndarray:
    """In each cell, the share of its contacts on the broken chromosome. nan without contact."""
    ratio = np.full((len(windows), totals.nt.shape[0]), np.nan)
    for i, window in enumerate(windows):
        nt = totals.nt[:, window].sum(axis=1)
        np.divide(totals.nt_intra[:, window].sum(axis=1), nt, out=ratio[i], where=nt > 0)
    return ratio


def _ecdfs(meta: dict, stats: pd.DataFrame) -> dict[str, np.ndarray]:
    """Fraction of the cells that reached an event, at each dump: one curve per event, for the
    whole genome then for each donor. {donor}_t_1st_dext is the DLE: the fraction of broken
    molecules extended on this donor (Piazza 2019)."""
    dumps = np.arange(meta["n_dumps"]) * meta["dump_every"]
    events = ["t_1st_association", "t_1st_dloop", "t_1st_dext", "t_stop"]
    events += [f"{d}_{event}" for d in meta["donor_names"] for event in events[:3]]
    curves = {}
    for event in events:
        times = pd.to_numeric(stats[event], errors="coerce").to_numpy(dtype=float)
        reached = np.sort(times[np.isfinite(times)])       # missing or inf: it never did
        curves[event] = np.searchsorted(reached, dumps, side="right") / len(times)
    return curves


def _missing(times: np.ndarray) -> np.ndarray:
    """-1 (it never happened) becomes a missing value."""
    never = times == -1
    return np.where(never, np.nan, times) if never.any() else times


def _dloops_table(totals: Totals) -> pd.DataFrame:
    """One row per D-loop."""
    columns = ["cell", "donor", "bin", "size", "tail_3p", "t_microhomology", "t_creation",
               "t_clip", "t_dext", "t_disruption", "period"]
    d = {key: np.concatenate(parts) for key, parts in totals.dloops.items()} if totals.n else {}
    if not totals.n or not d["cell"].size:
        return pd.DataFrame(columns=columns)

    # "chr:bin" as a categorical: there can be tens of millions of D-loops, but only a few
    # thousand bins, so each name is written once
    keys, codes = np.unique((d["chr"].astype(np.int64) << 32) | d["bin"].astype(np.int64),
                            return_inverse=True)
    names = [f"{k >> 32}:{k & 0xFFFFFFFF}" for k in keys.tolist()]
    d.update(bin=pd.Categorical.from_codes(codes.astype(np.int32), categories=names),
             donor=d["type"].tolist(),
             **{name: _missing(d[name]) for name in ("t_clip", "t_dext", "t_disruption")})
    return pd.DataFrame({c: d[c] for c in columns})


def _compute(meta: dict, totals: Totals) -> Results:
    """From the sums over the cells to fractions, profiles and tables."""
    donors, curves = meta["donor_names"], totals.curves
    keys = list(totals.summaries[0]) if totals.summaries else []
    stats = pd.DataFrame({k: [cell.get(k, "") for cell in totals.summaries] for k in keys},
                         index=totals.cells.tolist())
    windows = _4c_windows(meta)
    percent = meta["n_cells"] * (meta["filament_size"] / 100.0)
    return Results(
        dlc_raw=totals.dlc,
        dlc={d: kn.apply_crosslinks(totals.dlc[d], meta["crosslinkers"], meta["n_cells"])
             for d in donors},
        frac_bp_donors={d: curves[f"{d}_n_bp_total"] / percent for d in donors},
        frac_bp_total=curves["n_bp_total"] / percent,
        frac_bp_offtarget=curves["n_bp_offtarget"] / percent,
        contacts=totals.contacts,
        contacts_dloops_only=totals.contacts_dloops_only,
        profiles_4c=_4c_profiles(meta, totals.contacts, windows),
        intra_ratio_4c=_4c_intra_ratio(totals, windows),
        ecdf=_ecdfs(meta, stats),
        stats=stats,
        dloops=_dloops_table(totals),
    )


# ----------------------------------------------------------------------
# Saving
# ----------------------------------------------------------------------
def _save(meta: dict, res: Results) -> None:
    """Write records/aggregated/."""
    os.makedirs(meta["aggr_dir"], exist_ok=True)
    prefix = join(meta["aggr_dir"], meta["filament_name"])
    donors = meta["donor_names"]

    # level 1: the D-loops can be hundreds of MB of text
    gz = {"method": "gzip", "compresslevel": 1}
    res.stats.transpose().to_csv(f"{prefix}_summary_stats.tsv.gz", sep="\t", compression=gz)
    res.dloops.to_csv(f"{prefix}_dloops.tsv.gz", sep="\t", index=False, compression=gz)

    dl = res.dloops
    mi = multi_invasions(dl["cell"], dl["t_creation"], dl["period"], dl["donor"] != "H",
                         meta["n_dumps"], meta["dump_every"])
    np.savez_compressed(f"{prefix}_mi_aggr.npz", n_cells=meta["n_cells"], **mi)
    for d in donors:
        np.savez_compressed(f"{prefix}_{d}_dlc_raw.npz", arr=res.dlc_raw[d])
        np.savez_compressed(f"{prefix}_{d}_dlc_crosslinked_aggr.npz",
                            **{f"arr{xc}": res.dlc[d][i] for i, xc in enumerate(meta["crosslinkers"])})
    np.savez_compressed(f"{prefix}_frac_bp_aggr.npz",
                        **{f"frac_bp_{d}": res.frac_bp_donors[d] for d in donors},
                        frac_bp_associated=res.frac_bp_total,
                        frac_bp_offtarget=res.frac_bp_offtarget)
    np.savez_compressed(f"{prefix}_bins_aggr.npz", contacts=res.contacts,
                        contacts_dloops_only=res.contacts_dloops_only)
    np.savez_compressed(f"{prefix}_4c_profiles_aggr.npz", profiles_4c=res.profiles_4c)
    np.savez_compressed(f"{prefix}_ecdf_aggr.npz", **res.ecdf)


# ----------------------------------------------------------------------
# All of it
# ----------------------------------------------------------------------
def main(simu_dir: str, plot_format: str = "png", kmerus_path: str | None = None,
         n_workers: int = 1) -> None:
    """Aggregate the simulation in `simu_dir`. Only the 'position' figures read the kmerus; the
    figures are drawn by `n_workers` processes."""
    uid, start = basename(simu_dir), time.time()
    print(f"[AGG] :: [START] : {uid} Running aggregation", flush=True)
    meta = _load_metadata(simu_dir)
    results = _compute(meta, _pool_cells(meta))
    _save(meta, results)
    draw_figures(meta, results, plot_format, kmerus_path, n_workers)
    print(f"[AGG] :: [DONE ] : {uid} Aggregation completed in {time.time() - start:.2f} s", flush=True)
