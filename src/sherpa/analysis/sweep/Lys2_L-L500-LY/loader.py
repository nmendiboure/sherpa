"""Three filaments, one variable: the length of the homology the broken end shares with the donor
LYS2. No repeats here: every D-loop extension is on LYS2. The data is three runs, not a grid: each
filament is read straight from the records/aggregated/ of its run.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# (short label, folder, colour). Order = longest -> shortest homology, so the legend
# reads LY, L, L500 and the green LY is drawn last (on top). Colours are the manuscript's length code.
FILAMENTS = [
    ("LY",   "Lys2_LY",      "#1a7d3f"),   # full homology   -- green
    ("L",    "Lys2_L",        "#d81e5b"),   # medium          -- crimson
    ("L500", "Lys2_L500", "#f28e1c"),   # 500 bp          -- orange
]


def _agg_dir(dataset_dir):
    hits = sorted(Path(dataset_dir).glob("*/records/aggregated"))
    if not hits:
        raise FileNotFoundError(f"no records/aggregated under {dataset_dir}")
    return hits[0]


def _one(agg, pattern):
    hits = sorted(Path(agg).glob(pattern))
    if not hits:
        raise FileNotFoundError(f"no file matching {pattern!r} in {agg}")
    return hits[0]


def _median_crossing(curve, n_hours):
    """Time (h) the ECDF first reaches 0.5; right-censored at n_hours if its plateau never does."""
    curve = np.asarray(curve, float).ravel()
    t = np.arange(curve.size) * (n_hours / curve.size)
    if curve[-1] < 0.5:
        return n_hours, True
    return float(t[np.searchsorted(curve, 0.5)]), False


def load_filament(dataset_dir, *, donor="LYS2", crosslinker=500, n_hours=8.0):
    """The readouts for one filament length."""
    agg = _agg_dir(dataset_dir)
    fil = _one(agg, "*_dloops.tsv*").name.split("_dloops")[0]

    # ---- DLC time course: crosslinked proportion of D-loops on the donor ----
    dlc_npz = np.load(_one(agg, "*_dlc_crosslinked_aggr.npz"))
    key = f"arr{crosslinker}" if f"arr{crosslinker}" in dlc_npz.files else \
        next((k for k in dlc_npz.files if str(crosslinker) in k), dlc_npz.files[-1])
    dlc = np.asarray(dlc_npz[key], float).ravel()

    # ---- per-D-loop table on the donor: sizes for the spectrum, mean size for the bar ----
    dloops = pd.read_csv(_one(agg, "*_dloops.tsv*"), sep="\t")
    donor_dl = dloops[dloops["donor"] == donor]
    sizes = donor_dl["size"].to_numpy(float)

    # ---- per-cell summary: D-loop load, D-loop extension yield ----
    summ = pd.read_csv(_one(agg, "*_summary_stats.tsv*"), sep="\t", index_col=0)
    n_cells = summ.shape[1]

    def row(name):
        return pd.to_numeric(summ.loc[name], errors="coerce") if name in summ.index \
            else pd.Series(np.zeros(n_cells))

    n_per_cell = float(row(f"{donor}_n_dloops").mean())
    dext_pct = 100.0 * float(row("t_1st_dext").notna().mean())

    # ---- ECDFs: cumulative fraction of cells reaching each event on the donor (plateau=yield) ----
    ecdf = np.load(_one(agg, "*_ecdf_aggr.npz"))
    dloop_curve = np.asarray(ecdf[f"{donor}_t_1st_dloop"], float).ravel()
    dext_curve = np.asarray(ecdf[f"{donor}_t_1st_dext"], float).ravel()
    median_first_h, censored = _median_crossing(dloop_curve, n_hours)

    # ---- homology length from the filament sequence (the variable of the comparison) ----
    seq_len = 0
    for y in sorted(agg.parents[1].glob("*.yaml")):
        try:
            s = (yaml.safe_load(open(y, encoding="utf-8")) or {}).get("filament", {}).get("sequence")
        except Exception:  # noqa: BLE001
            continue
        if s:
            seq_len = len(s)
            break

    return {
        "fil": fil,
        "n_cells": n_cells,
        "seq_len": seq_len,
        "dlc": dlc,
        "n_tp": dlc.size,
        "n_per_cell": n_per_cell,
        "dext_pct": dext_pct,
        "sizes": sizes,
        "size_bp": float(sizes.mean()) if sizes.size else 0.0,
        "dloop_curve": dloop_curve,
        "dext_curve": dext_curve,
        "median_first_h": median_first_h,
        "median_censored": censored,
        "dloop_ever_frac": float(dloop_curve[-1]),
        "dext_frac": float(dext_curve[-1]),
    }


def build_all(batch, *, donor="LYS2", crosslinker=500, n_hours=8.0):
    """[(label, colour, data)] for every filament folder present under `batch`, LY -> L -> L500."""
    out = []
    for label, folder, colour in FILAMENTS:
        if (Path(batch) / folder).is_dir():
            out.append((label, colour, load_filament(Path(batch) / folder, donor=donor,
                                                     crosslinker=crosslinker, n_hours=n_hours)))
        else:
            print(f"[len] {label}: no {folder}/ in {batch}, skipped")
    if not out:
        raise FileNotFoundError(f"none of the three runs in {batch}")
    return out
