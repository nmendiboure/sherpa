"""The figures of one simulation, those named in `plots: aggr: list:` of its yaml.

draw_figures, at the end, goes through the list; the functions before it cover one family each.
The drawing itself is in plots/simulation/.
"""

import os

import numpy as np

import sherpa.plots.simulation.contacts as contact_plots
import sherpa.plots.simulation.dloops as dloop_plots
import sherpa.plots.simulation.events as event_plots
import sherpa.plots.simulation.occupancy as occupancy_plots
import sherpa.plots.simulation.ratios as ratio_plots
import sherpa.records.position as position
from sherpa.plots.parallel import Figures
from sherpa.smoothing import smooth


def _add_dlc(figures: Figures, meta: dict, res, common: dict) -> None:
    for donor in meta["donor_names"]:
        for curve, crosslinker in zip(res.dlc[donor], meta["crosslinkers"]):
            figures.add(occupancy_plots.plot_aggregated_dlc,
                        arr=smooth(curve, meta["smoothing_dlc"]), donor=donor,
                        crosslinker=crosslinker, n_cells=meta["n_cells"], n_hours=meta["n_hours"],
                        **common)


def _add_ecdf(figures: Figures, meta: dict, res, common: dict) -> None:
    """The whole genome (None), then each donor."""
    for donor in (None, *meta["donor_names"]):
        figures.add(event_plots.plot_ecdf_events, ecdf_dict=res.ecdf, donor=donor,
                    n_hours=meta["n_hours"], **common)


def _donor_pairs(meta: dict) -> tuple[list[tuple[str, str]], bool]:
    """(donors to compare, whether the figure chooses which one goes on top): the pairs of
    `donor_ratios`, else the two donors when there are two."""
    donors = meta["donor_names"]
    if meta["donor_ratios"]:
        return meta["donor_ratios"], False
    return ([(donors[0], donors[1])] if len(donors) == 2 else []), True


def _add_ratios(figures: Figures, meta: dict, res, common: dict) -> None:
    """The DLC and the DLE of one donor over those of another. The DLC is the raw one."""
    pairs, auto_orient = _donor_pairs(meta)
    raw = list(meta["crosslinkers"]).index(1)
    curves = {"DLC": lambda d: res.dlc[d][raw], "DLE": lambda d: res.ecdf[f"{d}_t_1st_dext"]}
    for d1, d2 in pairs:
        for kind, curve in curves.items():
            if f"inter_donors_{kind.lower()}" in meta["plots_list"]:
                figures.add(ratio_plots.plot_inter_donors_ratio, arr1=curve(d1), arr2=curve(d2),
                            donor1=d1, donor2=d2, agg_type=kind, auto_orient=auto_orient,
                            each_side=meta["smoothing_ratio"], dump_every=meta["dump_every"],
                            n_hours=meta["n_hours"], n_cells=meta["n_cells"], **common)


def _add_paired_fractions(figures: Figures, meta: dict, res, common: dict) -> None:
    wanted = meta["plots_list"]
    common = {**common, "filament_size": meta["filament_size"], "n_hours": meta["n_hours"]}
    for d in meta["donor_names"]:
        if "fraction_bp_donors" in wanted:
            figures.add(occupancy_plots.plot_aggregated_frac_bp, mat=res.frac_bp_donors[d],
                        attr=f"frac_bp_{d}", **common)
        if "log10_ontarget_offtarget_frac_bp" in wanted:
            figures.add(occupancy_plots.plot_aggr_log10_ontarget_offtarget_frac_bp,
                        ontarget_arr=res.frac_bp_donors[d], offtarget_arr=res.frac_bp_offtarget,
                        donor_name=d, **common)
    if "fraction_bp_total" in wanted:
        figures.add(occupancy_plots.plot_aggregated_frac_bp, mat=res.frac_bp_total,
                    attr="frac_bp_total", **common)
    if "fraction_bp_offtarget" in wanted:
        figures.add(occupancy_plots.plot_aggregated_frac_bp, mat=res.frac_bp_offtarget,
                    attr="frac_bp_offtarget", **common)


def _add_contacts(figures: Figures, meta: dict, res, plot_format: str) -> None:
    wanted = meta["plots_list"]
    for mat, attr, log_scale in ((res.contacts, "bins_contacts_aggregated", True),
                                 (res.contacts_dloops_only, "bins_contacts_dloops_aggregated", False)):
        if attr in wanted:
            figures.add(contact_plots.plot_bins_heatmap, mat=mat, attr=attr,
                        bins=meta["bins_names"], filament_name=meta["filament_name"],
                        plots_dir=meta["plots_dir"], n_hours=meta["n_hours"],
                        log_scale=log_scale, plot_format=plot_format)
    if "4c_profiles" in wanted:
        figures.add(contact_plots.plot_4c_profiles, profiles_arr=res.profiles_4c,
                    intra_ratio_arr=res.intra_ratio_4c, hours=meta["hours_4c"],
                    bins=meta["bins_names"], filament_name=meta["filament_name"],
                    n_cells=meta["n_cells"], outdir=meta["plots_dir"], plot_format=plot_format,
                    show_points=False)


def _add_dloops(figures: Figures, meta: dict, res, plot_format: str) -> None:
    wanted = meta["plots_list"]
    bins = res.dloops["bin"]
    sizes = res.dloops["size"].to_numpy(dtype=np.uint32)
    common = dict(filament_name=meta["filament_name"], n_cells=meta["n_cells"],
                  plots_dir=meta["plots_dir"], plot_format=plot_format)
    if "dloops_period_hist" in wanted:
        figures.add(dloop_plots.plot_period_histogram, unit="minutes",
                    mat=res.dloops["period"].to_numpy(dtype=float) / 60, **common)
    if "dloops_sizes_hist" in wanted:
        figures.add(dloop_plots.plot_size_histograms, sizes=sizes, bins=bins, unit="bp",
                    donor_bins=meta["donors_bins"], donor_names=meta["donor_names"], **common)
    if "dloops_bins_hist" in wanted:
        figures.add(dloop_plots.plot_bins_histogram, mat=bins, unit="bp", **common)
    if "dloops_bins_grouped_hist" in wanted:
        figures.add(dloop_plots.plot_bins_grouped_histogram, mat=bins, unit="bp",
                    donors_bins=meta["donors_bins"], **common)


def draw_figures(meta: dict, res, plot_format: str, kmerus_path: str | None = None,
                 n_workers: int = 1) -> None:
    """Draw the figures of the list. `meta` and `res` come from aggregate.py (Results)."""
    wanted = meta["plots_list"]
    if not wanted:
        return
    os.makedirs(meta["plots_dir"], exist_ok=True)
    common = dict(filament_name=meta["filament_name"], outdir=meta["plots_dir"],
                  plot_format=plot_format)
    figures = Figures()
    if "dlc_aggregated" in wanted:
        _add_dlc(figures, meta, res, common)
    if "ecdf" in wanted:
        _add_ecdf(figures, meta, res, common)
    # effect of the donor position (Lee 2016), one key per figure
    position_plots = [k for k in wanted if k in position.PLOTS]
    if position_plots:
        figures.add(position.run, meta=meta, stats=res.stats, kmerus_path=kmerus_path,
                    aggr_dir=meta["aggr_dir"], plot_format=plot_format, plots=position_plots)
    _add_ratios(figures, meta, res, common)
    _add_paired_fractions(figures, meta, res, common)
    _add_contacts(figures, meta, res, plot_format)
    _add_dloops(figures, meta, res, plot_format)
    figures.draw(n_workers, show=n_workers > 1)       # one worker: other simulations are running
