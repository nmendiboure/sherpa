"""
From the population arrays to the files and figures of a run. Classic and reduced models both end
here, so a run of either gives the same records/aggregated/ folder and the same plots. Nothing in
this module depends on how the arrays were produced.

meta: dict of the run (see plot_totals / save_totals for what they read). totals: Totals.
"""

import os
from os.path import join
from typing import NamedTuple

import numpy as np
import pandas as pd

import sherpa.common.plot as plot


class Totals(NamedTuple):
    aggr_dlc_dict: dict                     # donor -> cells x timepoints, bp engaged
    aggr_crosslinked_dlc_dict: dict         # donor -> crosslinkers x timepoints
    aggr_n_bp_homologous_dict: dict         # donor -> % of the filament over time
    aggr_n_bp_total: np.ndarray
    aggr_n_bp_genome_wide: np.ndarray
    aggr_bins_contacts: np.ndarray          # steps x bins
    aggr_bins_contacts_dloops_only: np.ndarray
    aggr_4c_profiles: np.ndarray
    aggr_4c_intra_ratio: np.ndarray
    df_stats: pd.DataFrame
    dloops_sizes: np.ndarray
    dloops_period: np.ndarray
    dloops_bins: object
    df_dloops: pd.DataFrame
    ecdf_dict: dict


def crosslink_capture(bp, xc: int):
    """Probability that a cell with `bp` nt of heteroduplex at the donor is captured by the DLC
    assay: psoralen crosslinks fall as a Poisson process of density 1/xc along the DNA, and one
    crosslink in any of the cell's joints links the two molecules, so P = 1 - exp(-bp/xc).
    xc <= 1 is the reference channel: the raw bp, no capture model."""
    bp = np.asarray(bp, dtype=np.float64)
    return bp if xc <= 1 else -np.expm1(-bp / float(xc))


def apply_crosslinks(arr2d: np.ndarray, crosslinkers, n_cells) -> np.ndarray:
    """DLC curve per crosslinker density: (len(crosslinkers), timepoints), each the mean over
    `n_cells` of crosslink_capture(bp of that cell at that time).

    arr2d is [cells x timepoints] engaged bp, almost all zeros (a few % of cells hold a joint at
    any time) and capture(0) = 0, so only the non-zero entries are visited -- once, for every
    density. No dense float copy of the matrix is ever made."""
    rows, cols = np.nonzero(arr2d)
    vals = arr2d[rows, cols]
    out = np.zeros((len(crosslinkers), arr2d.shape[1]), dtype=np.float32)
    for i, xc in enumerate(crosslinkers):
        out[i] = np.bincount(cols, weights=crosslink_capture(vals, xc), minlength=arr2d.shape[1])
    out /= n_cells
    return out


def _parse_donor_ratios(raw, donor_names: list[str]):
    """Parse the optional `plots.aggr.donor_ratios` config into ordered
    (numerator, denominator) donor-name pairs.

    Each entry is a "NUM/DENOM" string naming two donors, e.g. "CAN1/LYS2" or
    "LYS2/L200". The orientation is honoured verbatim (NUM stays on top), so the
    aggregate step no longer auto-picks the higher-mean donor as the numerator.
    Several entries may be given to emit several ratio figures. Matching is
    case-insensitive but the canonical donor_names spelling is preserved for
    labels and filenames.

    Returns None when nothing is configured, in which case callers fall back to
    the legacy behaviour (every donor pair, higher-mean donor auto-numerator).
    """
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


def _4c_profile(
    mat                 : np.ndarray,
    profiles_4c         : np.ndarray,
    step_4c_hours       : list[int],
    points              : list,
    convo               : int,
    current_bin_size    : int = 5_000,
    target_bin_size     : int = 1_000,
) -> np.ndarray:
    """
    Generate 4C-like profiles from a contact matrix.
    """

    for idx, (window, hour) in enumerate(zip(points, step_4c_hours)):
        # Average over the selected time steps
        profile = np.mean(mat[window, :], axis=0).astype(float)

        # Normalization safeguard: if the window has no contacts, keep zeros
        total = profile.sum()
        if total <= 0 or not np.isfinite(total):
            # just store zeros; nothing to normalize or convolve
            profiles_4c[idx] = 0.0
            continue

        # Normalize by the sum
        profile /= total

        # Optionnal rescaling
        if current_bin_size != target_bin_size:
            # Rescale profile to target bin size
            scale_factor = target_bin_size / current_bin_size
            profile *= scale_factor

        # Optional convolution smoothing
        if convo and convo > 1:
            kernel = np.ones(convo, dtype=float) / float(convo)
            profile = np.convolve(profile, kernel, mode="same")

        profiles_4c[idx] = profile

    return profiles_4c


def _compute_ecdf(times, timepoints, normalize=True):
    valid = times[times < timepoints]
    if valid.size == 0:
        return np.zeros(timepoints)

    counts = np.bincount(valid, minlength=timepoints)
    ecdf = np.cumsum(counts)
    if normalize:
        ecdf = ecdf / len(times)
    return ecdf


MI_CLASSES = ("hom", "het", "mixed")


def multi_invasions(cell, t_creation, period, homologous, timepoints: int) -> dict:
    """Multi-invasions (MI): cells holding >= 2 D-loops at the same time, rebuilt from the D-loop
    records alone (no hot-loop cost). A joint lives on [t_creation, t_creation + period - 1), the
    same span the DLC curve counts it. Each MI stretch is classed by what the cell holds:
    'hom' (every joint on a donor), 'het' (every joint heterologous, 'H'), 'mixed' (some of each).

    Returns, all integer and exact:
      n_mi, n_mi_hom, n_mi_het, n_mi_mixed  (timepoints,) cells in MI at each step (classes sum
                                            to n_mi)
      cells_ever_mi[_hom|_het|_mixed]       cells that spent >= 1 step in that state
      n_episodes                            entries into MI (1 -> 2 joints after >= 1 step below 2)
      mi_cell_steps                         cell-steps spent in MI
      max_concurrent                        most joints one cell held at once

    A sweep over the joints' start/end events, sorted by cell then time: O(n_dloops log n_dloops)
    and no cells x steps matrix, so it scales to the tens-of-millions-of-joints sims."""
    cell = np.asarray(cell, dtype=np.int64)
    start = np.asarray(t_creation, dtype=np.int64)
    end = np.minimum(start + np.asarray(period, dtype=np.int64) - 1, timepoints)
    hom = np.asarray(homologous, dtype=bool)
    keep = end > start
    cell, start, end, hom = cell[keep], start[keep], end[keep], hom[keep]

    zeros = np.zeros(timepoints, dtype=np.int32)
    out = {"n_mi": zeros, **{f"n_mi_{c}": zeros for c in MI_CLASSES},
           "cells_ever_mi": 0, **{f"cells_ever_mi_{c}": 0 for c in MI_CLASSES},
           "n_episodes": 0, "mi_cell_steps": 0, "max_concurrent": int(cell.size > 0)}
    if cell.size < 2:
        return out

    # +1 at each start, -1 at each end; a joint that ends at t is gone before one that starts at t
    t = np.concatenate([start, end])
    c = np.concatenate([cell, cell])
    step = np.concatenate([np.ones(cell.size, np.int64), -np.ones(cell.size, np.int64)])
    is_hom = np.concatenate([hom, hom])
    order = np.lexsort((step, t, c))
    t, c, step, is_hom = t[order], c[order], step[order], is_hom[order]
    # every cell's events net to 0, so one running sum over the cell-sorted events is per-cell
    n_hom = np.cumsum(np.where(is_hom, step, 0))
    n_het = np.cumsum(np.where(is_hom, 0, step))
    n = n_hom + n_het

    # the state after event i holds until event i+1 of the same cell; keep the non-empty stretches
    seg = (c[:-1] == c[1:]) & (t[1:] > t[:-1])
    s0, s1, sc = t[:-1][seg], t[1:][seg], c[:-1][seg]
    sn, sh, se = n[:-1][seg], n_hom[:-1][seg], n_het[:-1][seg]
    in_mi = sn >= 2
    klass = {"hom": in_mi & (se == 0), "het": in_mi & (sh == 0), "mixed": in_mi & (sh > 0) & (se > 0)}

    def occupancy(mask):
        diff = (np.bincount(s0[mask], minlength=timepoints + 1)
                - np.bincount(s1[mask], minlength=timepoints + 1))
        return np.cumsum(diff)[:timepoints].astype(np.int32)

    out["n_mi"] = occupancy(in_mi)
    for k, m in klass.items():
        out[f"n_mi_{k}"] = occupancy(m)
        out[f"cells_ever_mi_{k}"] = int(np.unique(sc[m]).size)
    out["cells_ever_mi"] = int(np.unique(sc[in_mi]).size)
    # a new episode: an MI stretch not continuing one of the same cell that ended where it starts
    cont = np.zeros(in_mi.size, dtype=bool)
    cont[1:] = in_mi[:-1] & (sc[1:] == sc[:-1]) & (s0[1:] == s1[:-1])
    out["n_episodes"] = int((in_mi & ~cont).sum())
    out["mi_cell_steps"] = int((s1 - s0)[in_mi].sum())
    out["max_concurrent"] = int(n.max())
    return out

def save_totals(meta, totals):
    # the records/aggregated/ folder
    crosslinkers = meta["crosslinkers"]
    records_dir = meta["records_dir"]
    filament_name = meta["filament_name"]
    donor_names = meta["donor_names"]
    timepoints = meta["timepoints"]
    n_cells = meta["n_cells"]
    (aggr_dlc_dict, aggr_crosslinked_dlc_dict, aggr_n_bp_homologous_dict, aggr_n_bp_total, aggr_n_bp_genome_wide,
     aggr_bins_contacts, aggr_bins_contacts_dloops_only, aggr_4c_profiles, _, df_stats, _, _, _, df_dloops,
     ecdf_dict) = totals

    aggr_dir = join(records_dir, "aggregated")
    os.makedirs(aggr_dir, exist_ok=True)

    # Save dataframes. Gzipped: these are plain text and by far the largest files
    # on disk for dloop-heavy sims (a permissive l_min/r_dloop corner can
    # produce tens of millions of D-loop rows -- hundreds of MB uncompressed).
    # compresslevel=1 keeps the extra aggregation time negligible (a few seconds
    # even on the largest observed files) while still cutting size by 2.5-3x.
    df_stats = df_stats.transpose()
    _gzip_opts = {"method": "gzip", "compresslevel": 1}
    df_stats.to_csv(
        join(aggr_dir, f"{filament_name}_summary_stats.tsv.gz"),
        sep="\t", index=True, header=True, compression=_gzip_opts,
    )
    df_dloops.to_csv(
        join(aggr_dir, f"{filament_name}_dloops.tsv.gz"),
        sep="\t", index=False, header=True, compression=_gzip_opts,
    )

    # Multi-invasions, rebuilt from the D-loop records just written (see multi_invasions)
    mi = multi_invasions(
        df_dloops["cell"].to_numpy(), df_dloops["t_creation"].to_numpy(),
        df_dloops["period"].to_numpy(), (df_dloops["donor"] != "H").to_numpy(), timepoints,
    ) if not df_dloops.empty else multi_invasions([], [], [], [], timepoints)
    np.savez_compressed(join(aggr_dir, f"{filament_name}_mi_aggr.npz"), n_cells=n_cells, **mi)

    # Save npz bundles
    for donor in donor_names:
        np.savez_compressed(
            file=join(aggr_dir, f"{filament_name}_{donor}_dlc_raw.npz"),
            arr=aggr_dlc_dict[donor]
        )

    for donor in donor_names:
        mat2d = aggr_crosslinked_dlc_dict[donor]
        np.savez_compressed(
            join(aggr_dir, f"{filament_name}_{donor}_dlc_crosslinked_aggr.npz"),
            **{f"arr{xc}": mat2d[ii_xc] for ii_xc, xc in enumerate(crosslinkers)}
        )

    np.savez_compressed(
        join(aggr_dir, f"{filament_name}_frac_bp_aggr.npz"),
        **{f"frac_bp_{d}": aggr_n_bp_homologous_dict[d] for d in donor_names},
        frac_bp_associated=aggr_n_bp_total,
        frac_bp_heterologous=aggr_n_bp_genome_wide,
    )

    np.savez_compressed(
        join(aggr_dir, f"{filament_name}_bins_aggr.npz"),
        contacts=aggr_bins_contacts,
        contacts_dloops_only=aggr_bins_contacts_dloops_only,
    )

    np.savez_compressed(
        join(aggr_dir, f"{filament_name}_4c_profiles_aggr.npz"),
        profiles_4c=aggr_4c_profiles,
    )

    np.savez_compressed(
        join(aggr_dir, f"{filament_name}_ecdf_aggr.npz"),
        **{k: np.asarray(v, dtype=np.float64) for k, v in ecdf_dict.items()},
    )


def plot_totals(meta, totals, plots_list, plot_format="png", log_scale=True, verbose=True):
    # the figures named in plots_list, into meta["plots_dir"]
    crosslinkers = meta["crosslinkers"]
    plots_dir = meta["plots_dir"]
    filament_name = meta["filament_name"]
    filament_size = meta["filament_size"]
    donors_bins = meta["donors_bins"]
    donor_names = meta["donor_names"]
    donor_ratios = meta.get("donor_ratios")
    bins_names = meta["bins_names"]
    timepoints = meta["timepoints"]
    n_hours = meta["n_hours"]
    capture_every = meta["capture_every"]
    n_cells = meta["n_cells"]
    (_, aggr_crosslinked_dlc_dict, aggr_n_bp_homologous_dict, aggr_n_bp_total, aggr_n_bp_genome_wide,
     aggr_bins_contacts, aggr_bins_contacts_dloops_only, aggr_4c_profiles, aggr_4c_intra_ratio, _,
     dloops_sizes, dloops_period, dloops_bins, _, ecdf_dict) = totals
    os.makedirs(plots_dir, exist_ok=True)

    # DLC aggregated plots
    if "dlc_aggregated" in plots_list:
        if verbose:
            print(f"[AGG] :: [INFO ] : Plotting population-level DLC", flush=True)

        for donor in donor_names:
            mat2d = aggr_crosslinked_dlc_dict[donor]
            for ii_xc, xc in enumerate(crosslinkers):
                mat1d = mat2d[ii_xc]
                plot.plot_aggregated_dlc(
                    arr             = mat1d,
                    donor           = donor,
                    filament_name   = filament_name,
                    crosslinker     = xc,
                    n_cells         = n_cells,
                    n_hours         = n_hours,
                    outdir          = plots_dir,
                    plot_format     = plot_format,
                )

    # ECDF plots: one global + one per donor
    if "ecdf" in plots_list:
        # Global events
        plot.plot_ecdf_events(
            ecdf_dict=ecdf_dict,
            filament_name=filament_name,
            outdir=plots_dir,
            donor=None,
            n_hours=n_hours,
            plot_format=plot_format,
        )

        # Per-donor events
        for donor in donor_names:
            plot.plot_ecdf_events(
                ecdf_dict=ecdf_dict,
                filament_name=filament_name,
                outdir=plots_dir,
                donor=donor,
                n_hours=n_hours,
                plot_format=plot_format,
            )

    # Inter-donor ratio curves, keys inter_donors_dlc / inter_donors_dle. When the YAML supplies
    # `plots.aggr.donor_ratios`, those NUM/DENOM pairs are honoured verbatim
    # (fixed orientation, one figure per entry -- several allowed). Without it,
    # the legacy fallback (higher-mean donor auto-placed on top) only runs for
    # two donors: over all pairs it grew as C(N, 2), 552 figures for 24 donors.
    # DLC uses the raw per-cell occupancy (crosslinker == 1); DLE uses the
    # ECDF of the first extension on each donor.
    if donor_ratios:
        ratio_pairs, auto_orient = donor_ratios, False
    elif len(donor_names) == 2:
        ratio_pairs, auto_orient = [(donor_names[0], donor_names[1])], True
    else:
        ratio_pairs, auto_orient = [], True
        if len(donor_names) > 2 and verbose:
            print("[AGG] :: [INFO ] : No donor_ratios given for "
                  f"{len(donor_names)} donors, ratio plots skipped", flush=True)

    ratio_types = [t for t, key in (("DLC", "inter_donors_dlc"), ("DLE", "inter_donors_dle")) if key in plots_list]
    if ratio_pairs and ratio_types:
        if verbose:
            mode = "auto-oriented" if auto_orient else "config-oriented"
            print(f"[AGG] :: [INFO ] : Plotting inter-donor DLC/DLE ratios "
                  f"({len(ratio_pairs)} pair(s), {mode})", flush=True)

        xc1_idx = list(crosslinkers).index(1) if 1 in list(crosslinkers) else 0
        for d1, d2 in ratio_pairs:
            ratio_sources = {
                "DLC": (aggr_crosslinked_dlc_dict[d1][xc1_idx],
                        aggr_crosslinked_dlc_dict[d2][xc1_idx]),
                "DLE": (ecdf_dict.get(f"{d1}_t_recombination"),
                        ecdf_dict.get(f"{d2}_t_recombination")),
            }
            for agg_type, (arr1, arr2) in ratio_sources.items():
                if agg_type not in ratio_types or arr1 is None or arr2 is None:
                    continue
                plot.plot_inter_donors_ratio(
                    arr1=arr1,
                    arr2=arr2,
                    donor1=d1,
                    donor2=d2,
                    agg_type=agg_type,
                    auto_orient=auto_orient,
                    filament_name=filament_name,
                    n_hours=n_hours,
                    n_cells=n_cells,
                    outdir=plots_dir,
                    plot_format=plot_format,
                )

    # Fraction of bp plots aggregated
    for d in donor_names:
        # Homologous only
        if "fraction_bp_donors" in plots_list:
            plot.plot_aggregated_frac_bp(
                mat=aggr_n_bp_homologous_dict[d], attr=f"frac_bp_{d}", filament_name=filament_name,
                filament_size=filament_size, n_hours=n_hours, outdir=plots_dir, plot_format=plot_format,
            )

        # Homologous on donor + heterologous on log scale
        if "log10_hom_het_frac_bp" in plots_list:
            plot.plot_aggr_log10_hom_het_frag_bp(
                hom_arr=aggr_n_bp_homologous_dict[d], het_arr=aggr_n_bp_genome_wide, filament_name=filament_name,
                filament_size=filament_size, donor_name=d, n_hours=n_hours, outdir=plots_dir, plot_format=plot_format,
            )

    if "fraction_bp_total" in plots_list:
        plot.plot_aggregated_frac_bp(
            mat=aggr_n_bp_total, attr="frac_bp_total", filament_name=filament_name,
            filament_size=filament_size, n_hours=n_hours, outdir=plots_dir, plot_format=plot_format,
        )

    if "fraction_bp_genome_wide" in plots_list:
        plot.plot_aggregated_frac_bp(
            mat=aggr_n_bp_genome_wide, attr="frac_bp_genome_wide", filament_name=filament_name,
            filament_size=filament_size, n_hours=n_hours, outdir=plots_dir, plot_format=plot_format,
        )


    # Heatmaps
    heatmap_pairs = [
        (aggr_bins_contacts, "bins_contacts_aggregated"),
        (aggr_bins_contacts_dloops_only, "bins_contacts_dloops_aggregated"),
    ]
    for mat, attr in heatmap_pairs:
        if attr in plots_list:
            if verbose:
                print(f"[AGG] :: [INFO ] : Plotting {attr}", flush=True)
            plot.plot_bins_heatmap(
                mat             = mat,
                attr            = attr,
                bins            = bins_names,
                filament_name   = filament_name,
                plots_dir       = plots_dir,
                capture_every   = capture_every,
                timepoints      = timepoints,
                n_hours         = n_hours,
                log_scale       = False if "dloops" in attr else log_scale,
                plot_format     = plot_format,
            )

    # 4C profiles plots
    if "4c_profiles" in plots_list:
        if verbose:
            print(f"[AGG] :: [INFO ] : Plotting 4C-like profiles", flush=True)
        plot.plot_4c_profiles(
            profiles_arr    =   aggr_4c_profiles,
            intra_ratio_arr =   aggr_4c_intra_ratio,
            hours           =   meta["step_4c_hour"],
            bins            =   bins_names,
            filament_name   =   filament_name,
            n_cells         =   n_cells,
            outdir          =   plots_dir,
            plot_format     =   plot_format,
            show_points     =   False,
        )

    # D-loops histograms
    if "dloops_period_hist" in plots_list:
        plot.plot_period_histogram(
            mat=dloops_period, unit="minutes", filament_name=filament_name, n_cells=n_cells,
            plots_dir=plots_dir, n_timepoints=timepoints, n_hours=n_hours, plot_format=plot_format
        )

    if "dloops_sizes_hist" in plots_list:
        plot.plot_size_histograms(
            sizes=dloops_sizes, bins=dloops_bins, unit="bp", filament_name=filament_name,
            donor_bins=donors_bins, donor_names=donor_names,
            n_cells=n_cells, plots_dir=plots_dir, plot_format=plot_format
        )

    if "dloops_bins_hist" in plots_list:
        plot.plot_bins_histogram(
            mat=dloops_bins, unit="bp", filament_name=filament_name,
            n_cells=n_cells, plots_dir=plots_dir, plot_format=plot_format
        )

    if "dloops_bins_grouped_hist" in plots_list:
        plot.plot_bins_grouped_histogram(
            mat=dloops_bins, unit="bp", filament_name=filament_name, n_cells=n_cells,
            donors_bins=donors_bins , plots_dir=plots_dir, plot_format=plot_format
        )
