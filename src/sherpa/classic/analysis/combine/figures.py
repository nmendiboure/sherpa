from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

import sherpa.classic.analysis.io.loader as L
from sherpa.classic.analysis.combine.load import CalibView, log
from sherpa.classic.analysis.figures.calibration import _exp_x
from sherpa.classic.analysis.figures.style import C, apply_style, save, series_colours, set_label, tidy
from sherpa.classic.analysis.io.experiment import read_exp_curve
from sherpa.classic.analysis.pipeline import score as SC

_YLABEL = {"dlc": "Proportion of D-loop", "dle": "Extended D-loops"}
_BEST = "#C1272D"     # the construct the theta are ranked on; lightness carries the rank (best = darkest)
_OTHER = C["dlc"]     # the same theta on every other construct (blue)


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


def _draw_panel(ax, pnl, uids, cols, ok, *, picked: bool) -> None:
    """The WT curve of one panel and, behind it, the simulated curve of each of `uids`. Solid:
    that theta is accepted on this panel's observable; dashed: it is not."""
    xe, xlab, xmax = _exp_x(pnl["exp"])
    for u in reversed(uids):                      # best drawn last, on top
        c = pnl["curves"].get(u)
        if c is None:
            continue
        ax.plot(np.linspace(0, xmax, c.size), c, color=cols[u], lw=1.1,
                ls="-" if ok.get((u, pnl["tag"]), False) else (0, (3, 2)), zorder=2)
    m = pnl["exp"]["mean"].to_numpy(float)
    sd = np.nan_to_num(pnl["exp"]["sd"].to_numpy(float))
    ax.errorbar(xe, m, yerr=sd, color=C["exp"], lw=1.6, marker="o", ms=3.8, capsize=2.2,
                elinewidth=1.1, zorder=5)
    ax.set_title(set_label(pnl["tag"]) + ("  (ranked here)" if picked else ""), fontsize=9.5,
                 fontweight="bold" if picked else "normal")
    ax.set_xlabel(xlab, fontsize=8.5)
    ax.set_ylabel(_YLABEL[pnl["obs"]], fontsize=8.5)
    ax.set_xlim(0, xmax * 1.03)
    ax.yaxis.set_major_locator(mticker.MaxNLocator(5))
    if float(np.nanmax(m + sd)) < 0.1:
        f = mticker.ScalarFormatter(useMathText=True)
        f.set_powerlimits((-2, 3))
        ax.yaxis.set_major_formatter(f)
    tidy(ax, grid_axis="y")


def top_on_construct_curves(views: Sequence[CalibView], tops: Dict[str, pd.DataFrame],
                            out: Path) -> List[Path]:
    """One figure per construct L: the top-k theta of L ALONE (ranked on L's own chi^2, red), and
    the same theta on every other construct (blue), each against that construct's WT curve.
    Ranking on the summed chi^2 only ever shows compromises; this shows what fitting L costs on
    the others -- a theta that nails L and misses L500 shows as a red fit over blue misses.

    `tops`: label -> its top-k table (uid, in_<tag> per observable), best first. Lightness carries
    the rank (darkest = #1); solid = accepted on that panel's observable, dashed = not."""
    tops = {lab: t for lab, t in tops.items() if len(t)}
    if not tops:
        return []
    union = list(dict.fromkeys(str(u) for t in tops.values() for u in t["uid"]))
    panels = _panels(views, union)                # one read per sim, for every figure at once
    if not panels:
        return []
    owner = {v.tag(k): v.label for v in views for k in v.observables}
    made = []
    apply_style()
    for lab, top in tops.items():
        uids = [str(u) for u in top["uid"]]
        ok = {(u, t): bool(r[f"in_{t}"]) for u, (_, r) in zip(uids, top.iterrows())
              for t in owner if f"in_{t}" in top.columns}
        red = dict(zip(uids, series_colours(_BEST, len(uids))[::-1]))
        blue = dict(zip(uids, series_colours(_OTHER, len(uids))[::-1]))
        ncols = min(4, len(panels))
        nrows = -(-len(panels) // ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(2.9 * ncols, 2.4 * nrows), squeeze=False,
                                 layout="constrained")
        axes = [a for row in axes for a in row]
        for ax, pnl in zip(axes, panels):
            picked = owner.get(pnl["tag"]) == lab
            _draw_panel(ax, pnl, uids, red if picked else blue, ok, picked=picked)
        for ax in axes[len(panels):]:
            ax.axis("off")
        others = [v.label for v in views if v.label != lab]
        handles = [plt.Line2D([], [], color=red[uids[0]], lw=1.4, label=f"#1 on {lab} ({uids[0][:8]})"),
                   plt.Line2D([], [], color=red[uids[-1]], lw=1.4, label=f"#{len(uids)} on {lab}"),
                   plt.Line2D([], [], color=blue[uids[0]], lw=1.4,
                              label=f"same $\\theta$ on {', '.join(others)}"),
                   plt.Line2D([], [], color="0.4", lw=1.1, label="accepted on that observable"),
                   plt.Line2D([], [], color="0.4", lw=1.1, ls=(0, (3, 2)), label="not accepted"),
                   plt.Line2D([], [], color=C["exp"], marker="o", ms=3.8, lw=1.4, label="WT")]
        fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=8, frameon=False)
        fig.suptitle(f"top {len(uids)} $\\theta$ on {lab} alone (red), the same $\\theta$ on "
                     f"{', '.join(others)} (blue)", fontsize=10)
        made.append(save(fig, out / f"top{len(uids)}_on_{lab}_curves.pdf"))
    return made
