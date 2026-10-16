from __future__ import annotations

import os
from pathlib import Path
from typing import List, Sequence

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

import sherpa.analysis.io.loader as L
from sherpa.analysis.combine.load import CalibView, log
from sherpa.analysis.figures.calibration import _exp_x
from sherpa.analysis.figures.style import C, apply_style, save, series_colours, set_label, tidy
from sherpa.analysis.io.experiment import read_exp_curve
from sherpa.analysis.pipeline import score as SC

_YLABEL = {"dlc": "Proportion of D-loop", "dle": "Extended D-loops"}
_BEST = "#C1272D"     # one hue for the ranked theta; lightness carries the rank (best = darkest)


def _panels(views: Sequence[CalibView], uids: List[str]) -> list:
    """One panel per curve observable of every construct: the WT curve and, for each of `uids`,
    that theta's simulated curve as the construct's calibration scored it (DLC smoothed and taken
    at the crosslinker its own argmin picked, DLE raw). 4C has no curve and is left to the tables."""
    panels = []
    for v in views:
        curves = [k for k in v.observables if k in ("dlc", "dle")]
        if not curves:
            continue
        settings = v.record.get("settings") or {}
        exps = v.record.get("experiments") or {}
        k_smooth = int(settings.get("k_smoothing", 0))
        xc = {}
        if "dlc" in curves:
            p = v.calib / "fit" / f"dlc_scores_{v.donor}.tsv"
            if p.is_file():
                t = pd.read_csv(p, sep="\t", dtype={"uid": str})
                xc = dict(zip(t["uid"].astype(str), t["crosslinker"].astype(int)))
        what = (["dlc"] if "dlc" in curves else []) + (["ecdf"] if "dle" in curves else [])
        sims = {}
        for u in uids:
            if u not in v.sim_dirs:
                continue
            sims[u] = L.load_simulation(uid=u, batch_dir=os.path.dirname(v.sim_dirs[u]),
                                        filament=v.filament, donors=[v.donor], what=what,
                                        strict=False)
        for k in curves:
            if k not in exps or not Path(exps[k]["path"]).is_file():
                log("WARN", v.label, f"{k}: experiment file not found, panel skipped")
                continue
            exp = read_exp_curve(exps[k]["path"], sem=bool(settings.get("use_sem", False)))
            drawn = {}
            for u, sim in sims.items():
                if k == "dlc":
                    m = (sim.dlc or {}).get(v.donor) or {}
                    if xc.get(u) in m:
                        drawn[u] = SC._smooth(np.asarray(m[xc[u]], float), k_smooth)
                else:
                    c = (sim.ecdf or {}).get(f"{v.donor}_t_recombination")
                    if c is not None:
                        drawn[u] = np.asarray(c, float)
            panels.append({"tag": v.tag(k), "obs": k, "exp": exp, "curves": drawn})
    return panels


def best_theta_curves(views: Sequence[CalibView], top: pd.DataFrame, out: Path) -> List[Path]:
    """The point of combining, drawn: the best theta (ranked on the summed chi^2 over every
    construct) each simulated on EVERY construct, against that construct's own WT curve. One
    colour per theta across all panels, darkest = best, so a theta that fits L and misses L500 is
    followed by eye. Solid: accepted on every observable (in_each_all); dashed: not."""
    if not len(top):
        return []
    uids = [str(u) for u in top["uid"]]
    panels = _panels(views, uids)
    if not panels:
        return []
    ok = dict(zip(uids, top["in_each_all"].astype(bool)))
    cols = dict(zip(uids, series_colours(_BEST, len(uids))[::-1]))

    apply_style()
    ncols = min(4, len(panels))
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.9 * ncols, 2.4 * nrows), squeeze=False,
                             layout="constrained")
    axes = [a for row in axes for a in row]
    for ax, pnl in zip(axes, panels):
        xe, xlab, xmax = _exp_x(pnl["exp"])
        for u in reversed(uids):                  # best drawn last, on top
            c = pnl["curves"].get(u)
            if c is None:
                continue
            ax.plot(np.linspace(0, xmax, c.size), c, color=cols[u], lw=1.1,
                    ls="-" if ok[u] else (0, (3, 2)), zorder=2)
        m = pnl["exp"]["mean"].to_numpy(float)
        sd = np.nan_to_num(pnl["exp"]["sd"].to_numpy(float))
        ax.errorbar(xe, m, yerr=sd, color=C["exp"], lw=1.6, marker="o", ms=3.8, capsize=2.2,
                    elinewidth=1.1, zorder=5)
        ax.set_title(set_label(pnl["tag"]), fontsize=9.5)
        ax.set_xlabel(xlab, fontsize=8.5)
        ax.set_ylabel(_YLABEL[pnl["obs"]], fontsize=8.5)
        ax.set_xlim(0, xmax * 1.03)
        ax.yaxis.set_major_locator(mticker.MaxNLocator(5))
        if float(np.nanmax(m + sd)) < 0.1:
            f = mticker.ScalarFormatter(useMathText=True)
            f.set_powerlimits((-2, 3))
            ax.yaxis.set_major_formatter(f)
        tidy(ax, grid_axis="y")
    for ax in axes[len(panels):]:
        ax.axis("off")
    handles = [plt.Line2D([], [], color=cols[uids[0]], lw=1.4, label=f"#1 {uids[0][:8]} (best)"),
               plt.Line2D([], [], color=cols[uids[-1]], lw=1.4, label=f"#{len(uids)}"),
               plt.Line2D([], [], color="0.4", lw=1.1, label="accepted on every observable"),
               plt.Line2D([], [], color="0.4", lw=1.1, ls=(0, (3, 2)), label="not accepted on all"),
               plt.Line2D([], [], color=C["exp"], marker="o", ms=3.8, lw=1.4, label="WT")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle(f"the {len(uids)} best $\\theta$ on the summed $\\chi^2$, on every construct",
                 fontsize=10)
    return [save(fig, out / "best_theta_curves.pdf")]
