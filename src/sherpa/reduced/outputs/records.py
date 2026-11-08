"""
From a run to the same records/aggregated/ folder and figures as a classic run (sherpa.common.aggr).
Cells are not written one by one, and <donor>_dlc_raw holds one column per record, not per step.

The model has no fragments, so two outputs come from the mean background of the table instead of
single molecules, and carry no cell to cell noise:
  - contacts and 4C: D-loops are exact; fragments are a filament's bp_background nt, spread over the
    bins as a kon seen from the bin of the filament (Hi-C x pairs), at their steady state
  - fractions of bp: same background, its share on a donor being q
First association has no counterpart per donor; globally it is the onset.
"""

import os
from os.path import basename, join, normpath

import numpy as np
import pandas as pd
import yaml

from sherpa.common import aggr
from sherpa.reduced.nuclear.cells import CAPTURE

DEFAULT = {"crosslinkers": [250, 500, 1000, 2000], "dlc_smoothing": 1, "step_4c_hour": [2, 4, 6, 8],
           "step_4c_smoothing": 4, "convolution_4c": 4, "bin_size_4c": 1000,
           "list": ["4c_profiles", "bins_contacts_aggregated", "bins_contacts_dloops_aggregated", "dlc_aggregated",
                    "dloops_sizes_hist", "dloops_period_hist", "dloops_bins_hist", "dloops_bins_grouped_hist", "ecdf",
                    "fraction_bp_total", "fraction_bp_genome_wide", "fraction_bp_donors", "log10_hom_het_frac_bp",
                    "inter_donors_dlc", "inter_donors_dle"]}


def kon_map(C):
    # P[v, b]: share of a kon from bin v landing in bin b
    w = np.asarray(C.qmap.bin_pairs, dtype=np.float64)
    z = np.asarray(C.qmap.z)
    return C.contacts * w / np.where(z > 0, z, 1)[:, None]


def occupancy(bins, n_bins, n_rec):
    # records x bins, cells of the population in each bin
    out = np.zeros((n_rec, n_bins))
    for k in range(n_rec):
        b = bins[:, k]
        out[k] = np.bincount(b[b >= 0], minlength=n_bins)
    return out


def dloop_table(res, C, n_t):
    # one row per D-loop, columns of the classic D-loop records. Times in steps of dt
    lg = res.log
    names = np.array([*C.donors, "H"])
    label = np.array(C.hicmap.names())
    stop = np.where(np.isfinite(res.t_stop), np.rint(res.t_stop / res.dt), n_t).astype(np.int64)
    cap = stop[lg["cell"]]
    open_ = lg["t_end"] < 0
    period = np.where(open_, np.where(cap >= n_t, n_t - lg["t_creation"], cap - lg["t_creation"] + 1),
                      lg["t_end"] - lg["t_creation"] + 1)
    bins = pd.Categorical(label[lg["bin"]])
    return pd.DataFrame({"cell": lg["cell"], "size": lg["size"], "period": period, "bin": bins,
                         "donor": names[lg["donor"]],
                         "t_creation": lg["t_creation"],
                         "t_recombination": np.where(lg["extended"] == 1, lg["t_end"], np.nan),
                         "t_microhomology": lg["t_creation"], "time_to_dloop": 0})


def dloop_contacts(res, C, period, n_rec, n_bins):
    # records x bins, bp of the D-loops held at each record, counted as the DLC curve
    lg = res.log
    a = np.ceil(lg["t_creation"] / CAPTURE).astype(np.int64)
    b = np.minimum(np.ceil((lg["t_creation"] + period - 1) / CAPTURE).astype(np.int64), n_rec)
    ok = b > a
    diff = np.zeros((n_rec + 1, n_bins))
    np.add.at(diff, (a[ok], lg["bin"][ok]), lg["size"][ok])
    np.add.at(diff, (b[ok], lg["bin"][ok]), -lg["size"][ok])
    return np.cumsum(diff, axis=0)[:-1]


def first_times(res, df, n_t, donors):
    # per cell, in steps: first D-loop and first extension, overall and per donor
    n_cells = len(res.n_ext)
    stats = {"t_cut": np.rint(res.onset / res.dt)}

    def first(mask, col):
        out = np.full(n_cells, np.inf)
        np.minimum.at(out, df["cell"].to_numpy()[mask], df[col].to_numpy(dtype=float)[mask])
        return out

    yes = np.ones(len(df), bool)
    hom = (df["donor"] != "H").to_numpy()
    done = df["t_recombination"].notna().to_numpy()
    stats["t_1st_dloop"] = first(yes, "t_creation")
    stats["t_1st_homologous_dloop"] = first(hom, "t_creation")
    stats["t_1st_heterologous_dloop"] = first(~hom, "t_creation")
    stats["t_recombination"] = first(done, "t_recombination")
    stats["t_stop"] = np.rint(res.t_stop / res.dt)
    stats["n_extensions"] = res.n_ext
    for d in donors:
        mine = (df["donor"] == d).to_numpy()
        stats[f"{d}_t_1st_dloop"] = first(mine, "t_creation")
        stats[f"{d}_t_recombination"] = first(mine & done, "t_recombination")
    return pd.DataFrame(stats)


def ecdfs(df_stats, onset, n_t, donors):
    def curve(times):
        return aggr._compute_ecdf(np.where(np.isfinite(times), times, n_t).astype(np.int64), n_t)

    out = {k: curve(df_stats[k].to_numpy()) for k in ("t_1st_dloop", "t_recombination", "t_stop")}
    out["t_1st_association"] = curve(np.rint(onset))
    for d in donors:
        out[f"{d}_t_1st_association"] = np.full(n_t, np.nan)
        out[f"{d}_t_1st_dloop"] = curve(df_stats[f"{d}_t_1st_dloop"].to_numpy())
        out[f"{d}_t_recombination"] = curve(df_stats[f"{d}_t_recombination"].to_numpy())
    return out


def totals(res, C, T, conf, name):
    # the Totals of a run made with record=True, and the meta they are saved and plotted with
    n_cells, n_t = len(res.n_ext), res.n_steps
    n_rec = n_t // CAPTURE
    n_bins = len(C.qmap)
    donors = C.donors
    size = C.n_nt
    hours = n_t * res.dt / 60
    bin_chr = np.asarray(C.hicmap.bin_chr)
    intra = np.flatnonzero(bin_chr == bin_chr[C.dsb])
    crosslinkers = [1, *conf["crosslinkers"]] if 1 not in conf["crosslinkers"] else list(conf["crosslinkers"])

    dlc = {d: np.minimum(res.dlc[i][:, :n_rec], 65535).astype(np.uint16) for i, d in enumerate(donors)}
    xl = {}
    for d in donors:
        cur = aggr.apply_crosslinks(dlc[d], crosslinkers, n_cells)
        w = conf.get("dlc_smoothing")
        if w and w > 1:
            cur = np.array([np.convolve(c, np.ones(w) / w, mode="same") for c in cur])
        xl[d] = np.repeat(cur, CAPTURE, axis=1)     # same grid as a classic curve

    df = dloop_table(res, C, n_t)
    df_stats = first_times(res, df, n_t, donors)
    ecdf = ecdfs(df_stats, res.onset / res.dt, n_t, donors)

    P = kon_map(C)
    occ = occupancy(res.bins, n_bins, n_rec)
    back = (occ @ P) * T.bp_background
    held = dloop_contacts(res, C, df["period"].to_numpy(), n_rec, n_bins)
    contacts = back + held
    hours_4c = conf["step_4c_hour"]
    marks = np.linspace(0, n_rec - 1, 9, dtype=int)[hours_4c]
    sd = conf["step_4c_smoothing"]
    spans = [np.arange(max(0, s - sd), min(n_rec, s + sd + 1)) for s in marks]
    profiles = np.zeros((len(hours_4c), n_bins))
    aggr._4c_profile(contacts, profiles, hours_4c, spans, conf["convolution_4c"], int(C.hicmap.resolution),
                     conf["bin_size_4c"])
    share = P[:, intra].sum(axis=1)
    intra_ratio = np.zeros((len(hours_4c), n_cells))
    for i, span in enumerate(spans):
        b = res.bins[:, span]
        with np.errstate(invalid="ignore"):
            on = b >= 0
            intra_ratio[i] = np.where(on, share[np.maximum(b, 0)], 0).sum(axis=1) / np.where(on.any(axis=1), on.sum(axis=1), np.nan)

    norm = n_cells * (size / 100.0)
    frac_don = {d: (occ @ C.q[:, i] * T.bp_background + dlc[d].sum(axis=0)) / norm for i, d in enumerate(donors)}
    frac_all = (occ.sum(axis=1) * T.bp_background + held.sum(axis=1)) / norm
    frac_het = np.repeat(frac_all - sum(frac_don.values()), CAPTURE)
    frac_all = np.repeat(frac_all, CAPTURE)
    frac_don = {d: np.repeat(v, CAPTURE) for d, v in frac_don.items()}

    tot = aggr.Totals(dlc, xl, frac_don, frac_all, frac_het, contacts, held, profiles, intra_ratio, df_stats,
                      df["size"].to_numpy(dtype=np.uint32), df["period"].to_numpy(dtype=np.uint32), df["bin"], df, ecdf)
    names = C.hicmap.names()
    meta = {"crosslinkers": crosslinkers, "filament_name": name, "filament_size": size, "donor_names": donors,
            "donors_bins": {d["name"]: [names[b] for b in d["bins"]] for d in C.qmap.meta["stats"]["donors"]},
            "donor_ratios": aggr._parse_donor_ratios(conf.get("donor_ratios"), donors), "bins_names": names, "timepoints": n_t, "n_hours": hours,
            "capture_every": CAPTURE, "n_cells": n_cells, "intra_bins_ids": intra.tolist(), "step_4c_hour": hours_4c}
    return tot, meta


def save(res, C, T, params, out, name, conf=None, plots=True, plot_format="png"):
    conf = dict(DEFAULT, **(conf or {}))
    tot, meta = totals(res, C, T, conf, name)
    meta.update(records_dir=join(out, "records"), plots_dir=join(out, "plots"))
    os.makedirs(join(out, "records", "aggregated"), exist_ok=True)
    aggr.save_totals(meta, tot)
    with open(join(out, f"{basename(normpath(out))}.yaml"), "w") as fh:
        yaml.safe_dump({"model": "reduced", "filament": {"name": name}, "donors": C.qmap.meta["stats"]["donors"],
                        "parameters": dict(params, n_timepoints=res.n_steps, capture_every=CAPTURE),
                        "plots": {"aggr": conf}}, fh, sort_keys=False)
    with open(join(out, "bins_meta.yaml"), "w") as fh:
        yaml.safe_dump({"bin_size": int(C.hicmap.resolution), "bins_names": meta["bins_names"], "dsb_bin_id": int(C.dsb),
                        "intra_bins_id": meta["intra_bins_ids"],
                        **{f"donor_{d}_bins": b for d, b in meta["donors_bins"].items()}}, fh)
    if plots:
        aggr.plot_totals(meta, tot, conf["list"], plot_format, verbose=False)
    return meta
