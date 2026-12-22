"""The figures of `sherpa combine`: the best common parameter sets on the curves of each construct,
and the density of the accepted ones.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

import sherpa.analysis.io.loader as L
from sherpa.analysis.combine.load import CalibView, log
from sherpa.analysis.figures.calibration import exp_x
from sherpa.analysis.figures.style import (AXIS_PRIOR_POS, C, apply_style, param_label, save,
                                           series_colours, set_label, shade, tidy)
from sherpa.analysis.io.experiment import read_exp_curve
from sherpa.analysis.pipeline.sensitivity import to_unit_scale
from sherpa.smoothing import points_each_side, smooth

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
        each_side = points_each_side(settings["smoothing_dlc"], v.design["dump_every"].iloc[0],
                                     "smoothing_dlc (s), in dumps")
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
                        drawn[u] = smooth(m[xc[u]], each_side)
                else:
                    c = (sim.ecdf or {}).get(f"{v.donor}_t_1st_dext")
                    if c is not None:
                        drawn[u] = np.asarray(c, float)
            panels.append({"tag": v.tag(k), "obs": k, "exp": exp, "curves": drawn,
                           "construct": v.label})
    return panels


def _draw_panel(ax, pnl, uids, cols, ok, *, picked: bool) -> None:
    """The WT curve of one panel and, behind it, the simulated curve of each of `uids`. Solid:
    that theta is accepted on this panel's observable; dashed: it is not."""
    xe, xlab, xmax = exp_x(pnl["exp"])
    for u in reversed(uids):                      # best drawn last, on top
        c = pnl["curves"].get(u)
        if c is None:
            continue
        ax.plot(np.linspace(0, xmax, c.size), c, color=cols[u], lw=0.8,
                ls="-" if ok.get((u, pnl["tag"]), False) else (0, (3, 2)), zorder=2)
    m = pnl["exp"]["mean"].to_numpy(float)
    sd = np.nan_to_num(pnl["exp"]["sd"].to_numpy(float))
    ax.errorbar(xe, m, yerr=sd, color=C["exp"], lw=1.3, marker="o", ms=3.2, capsize=2.0,
                elinewidth=0.9, zorder=5)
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
                            out: Path, *, same_y: bool = False) -> List[Path]:
    """One figure per construct L: the top-k theta of L ALONE (ranked on L's own chi^2, red), and
    the same theta on every other construct (blue), each against that construct's WT curve.
    Ranking on the summed chi^2 only ever shows compromises; this shows what fitting L costs on
    the others -- a theta that nails L and misses L500 shows as a red fit over blue misses.

    `tops`: label -> its top-k table (uid, in_<tag> per observable), best first. Lightness carries
    the rank (darkest = #1); solid = accepted on that panel's observable, dashed = not.
    `same_y`: every panel of one observable row shares its y scale (combine --same-y)."""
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
        # one row per observable (all DLC on top, all DLE below, ...), one column per construct;
        # panels sized to come out near square once the axis labels and titles take their room
        constructs = list(dict.fromkeys(p["construct"] for p in panels))
        observables = [k for k in ("dlc", "dle") if any(p["obs"] == k for p in panels)]
        cell = {(p["obs"], p["construct"]): p for p in panels}
        nrows, ncols = len(observables), len(constructs)
        # same_y: one y scale per observable row, every DLC panel on one axis, every DLE on another
        fig, axes = plt.subplots(nrows, ncols, figsize=(2.75 * ncols, 2.7 * nrows + 0.75),
                                 squeeze=False, sharey="row" if same_y else False,
                                 layout="constrained")
        for i, k in enumerate(observables):
            for j, c in enumerate(constructs):
                ax = axes[i][j]
                pnl = cell.get((k, c))
                if pnl is None:
                    ax.axis("off")
                    continue
                picked = owner.get(pnl["tag"]) == lab
                _draw_panel(ax, pnl, uids, red if picked else blue, ok, picked=picked)
                if same_y and j > 0:
                    ax.set_ylabel("")
        others = [v.label for v in views if v.label != lab]
        handles = [plt.Line2D([], [], color=red[uids[0]], lw=1.4, label=f"#1 on {lab} ({uids[0][:8]})"),
                   plt.Line2D([], [], color=red[uids[-1]], lw=1.4, label=f"#{len(uids)} on {lab}"),
                   plt.Line2D([], [], color=blue[uids[0]], lw=1.4,
                              label=f"same $\\theta$ on {', '.join(others)}"),
                   plt.Line2D([], [], color="0.4", lw=1.1, label="accepted on that observable"),
                   plt.Line2D([], [], color="0.4", lw=1.1, ls=(0, (3, 2)), label="not accepted"),
                   plt.Line2D([], [], color=C["exp"], marker="o", ms=3.8, lw=1.4, label="WT")]
        fig.legend(handles=handles, loc="outside lower center", ncol=2 if ncols <= 2 else 3,
                   fontsize=7.5, frameon=False)
        fig.suptitle(f"top {len(uids)} $\\theta$ on {lab} alone (red), the same $\\theta$ on "
                     f"{', '.join(others)} (blue)", fontsize=10)
        made.append(save(fig, out / f"top{len(uids)}_on_{lab}_curves.pdf"))
    return made


# --------------------------------------------------------------------------- #
# accepted-theta density per acceptance set: how the calibrations narrow each parameter
# --------------------------------------------------------------------------- #

# A construct is a hue; DLC / DLE are line styles inside it. Hues kept off the DLC blue and DLE
# vermillion so that colour never reads as an observable here.
_CONSTRUCT_HUES = ["#7B3294", "#008837", "#E69F00", "#56B4E9", "#A6611A", "#CC79A7"]
_OBS_DASH = {"dlc": "-", "dle": (0, (2.4, 1.2)), "4c2h": (0, (0.8, 1.2)), "4c4h": (0, (3, 1, 1, 1))}
_TESTED = "#DADADA"
_GRID = np.linspace(0.0, 1.0, 201)
_BW_MIN = 0.04      # narrowest kernel on the unit (position-in-tested-range) axis


def _density(u: np.ndarray) -> np.ndarray:
    """Gaussian KDE of positions in [0, 1], reflected at both bounds so that theta piled against
    an edge of the tested range show as a density AT that edge rather than a fake drop-off.
    Kernel width by Silverman's rule, floored at _BW_MIN: a set of a few hundred theta is smoothed
    more than one of thousands, so its sampling wiggles are not read as structure.
    Integrates to 1 over [0, 1]."""
    u = np.asarray(u, float)
    u = u[np.isfinite(u)]
    if not len(u):
        return np.zeros_like(_GRID)
    bw = max(_BW_MIN, 1.06 * float(np.std(u)) * len(u) ** -0.2)
    pts = np.concatenate([u, -u, 2.0 - u])
    k = np.exp(-0.5 * ((_GRID[:, None] - pts[None, :]) / bw) ** 2).sum(axis=1)
    return k / (len(u) * bw * np.sqrt(2 * np.pi))


def _density_rows(views: Sequence[CalibView], acc: Dict, *, per_observable: bool) -> list:
    """The acceptance sets drawn in every panel, top to bottom: per construct its observables
    (outline only, if `per_observable`) then the construct joint (filled), and `all` last (black).
    A construct with a single observable has no joint: that observable stands for it."""
    rows = []
    for i, v in enumerate(views):
        hue = _CONSTRUCT_HUES[i % len(_CONSTRUCT_HUES)]
        tags = [v.tag(k) for k in v.observables]
        if per_observable or len(tags) == 1:
            for k, t in zip(v.observables, tags):
                rows.append({"tag": t, "colour": hue, "fill": len(tags) == 1,
                             "ls": _OBS_DASH.get(k, "-"), "group": v.label, "k": 1})
        if len(tags) > 1:
            rows.append({"tag": v.label, "colour": hue, "fill": True, "ls": "-", "group": v.label,
                         "k": len(tags)})
    rows.append({"tag": "all", "colour": C["exp"], "fill": True, "ls": "-", "group": "all",
                 "k": sum(len(v.observables) for v in views)})
    # an empty set keeps its row (labelled n = 0, nothing drawn): a set that vanished would read
    # as "not computed" rather than "nothing passed"
    for r in rows:
        r["n"] = int(len(acc[r["tag"]])) if acc.get(r["tag"]) is not None else 0
    return rows


def _draw_density_panel(ax, p, rows, ys, D) -> None:
    """One parameter: per set, the density of its accepted theta as a ridge on its own baseline,
    over the density of every tested theta (grey). All curves integrate to 1 and share one height
    scale inside the panel, so a set that does not constrain p draws on top of the grey."""
    acc, logp, lo, hi = D["accepted_by_set"], D["logp"], D["lo"], D["hi"]
    tested = _density(to_unit_scale(D["design"][p].to_numpy(float), p, logp, lo, hi))
    dens = [_density(to_unit_scale(acc[r["tag"]][p].to_numpy(float), p, logp, lo, hi))
            if r["n"] else None for r in rows]
    scale = 0.88 / max(float(np.max(tested)),
                       max((float(np.max(d)) for d in dens if d is not None), default=0.0), 1e-12)
    for r, y, d in zip(rows, ys, dens):
        ax.axhline(y, color="0.55", lw=0.5, zorder=2)
        if d is None:
            ax.text(0.5, y - 0.12, "none accepted", ha="center", va="bottom", fontsize=6.5,
                    color=C["neutral"], style="italic")
            continue
        ax.fill_between(_GRID, y, y - scale * tested, color=_TESTED, lw=0, zorder=1)
        if r["fill"]:
            ax.fill_between(_GRID, y, y - scale * d, color=shade(r["colour"], 0.45), lw=0,
                            zorder=2)
        ax.plot(_GRID, y - scale * d, color=r["colour"], lw=1.5 if r["fill"] else 1.2,
                ls=r["ls"], zorder=3)


def _density_legend(views, rows, *, per_observable: bool) -> list:
    h = []
    for i, v in enumerate(views):
        hue = _CONSTRUCT_HUES[i % len(_CONSTRUCT_HUES)]
        if any(r["group"] == v.label for r in rows):
            h.append(Patch(facecolor=shade(hue, 0.45), edgecolor=hue, lw=1.2, label=v.label))
    h.append(Patch(facecolor=shade(C["exp"], 0.45), edgecolor=C["exp"], lw=1.2, label="all"))
    if per_observable:
        obs = list(dict.fromkeys(k for v in views for k in v.observables))
        h += [plt.Line2D([], [], color="0.35", lw=1.2, ls=_OBS_DASH.get(k, "-"),
                         label=f"{set_label(k)} alone") for k in obs]
    h.append(Patch(color=_TESTED, lw=0, label="every tested $\\theta$"))
    return h



def _density_sheet(views, D, out, *, per_observable: bool, name: str) -> List[Path]:
    acc, ents = D.get("accepted_by_set") or {}, D.get("ents") or {}
    if D.get("design") is None:
        return []
    rows = _density_rows(views, acc, per_observable=per_observable)
    if not any(r["n"] for r in rows):
        return []
    # order as constraint_map: on `all`, else on the set combining the most observables that still
    # has a posterior (the larger one on a tie)
    have = [r for r in rows if ents.get(r["tag"]) is not None and len(ents[r["tag"]])]
    head = ents[max(have, key=lambda r: (r["k"], r["n"]))["tag"]] if have else None
    if head is not None and len(head):
        e = head.sort_values("z")
        params = list(e["param"])
        pinned = set(e.loc[e["constrained"].astype(bool), "param"])
    else:
        params, pinned = list(D["lo"]), set()
    # baselines: one row per set, a small gap between groups (constructs, all)
    ys, y, prev = [], 0.0, None
    for r in rows:
        if prev is not None and r["group"] != prev:
            y += 0.35
        y += 1.0
        ys.append(y)
        prev = r["group"]
    ncols = min(4, len(params))
    nrows = -(-len(params) // ncols)
    apply_style()
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.6 * ncols, (0.42 + 0.2 * len(rows)) * nrows),
                             squeeze=False, sharex=True, sharey=True, layout="constrained")
    axes = [a for row in axes for a in row]
    for ax, p in zip(axes, params):
        _draw_density_panel(ax, p, rows, ys, D)
        ax.set_title(param_label(p), fontsize=9,
                     color=C["exp"] if p in pinned else C["neutral"])
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_xticklabels(["0", "0.5", "1"])
        for s in ("left", "top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_ylim(ys[-1] + 0.15, 0.0)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([f"{set_label(r['tag'])}  ({r['n']})" for r in rows], fontsize=7.5)
    for ax in axes[len(params):]:
        ax.axis("off")
    fig.supxlabel(AXIS_PRIOR_POS, fontsize=9)
    fig.legend(handles=_density_legend(views, rows, per_observable=per_observable),
               loc="outside upper center", ncol=6 if per_observable else 4, fontsize=8,
               frameon=False)
    return [save(fig, out / name)]


def accepted_density_by_construct(views: Sequence[CalibView], D: Dict, out: Path) -> List[Path]:
    """One panel per parameter: where the accepted theta of each construct (its observables
    jointly) and of all constructs together lie, as a density over the tested range, drawn over the
    density of every tested theta (grey).

    A ridge that follows the grey: that set leaves the parameter free. A ridge with a bump: the
    data favour that region. `all` keeps only theta accepted by every observable, so its bump
    sits where the constructs' ridges overlap -- including in their tails. Panels ordered as
    constraint_map (z of `all`); a parameter name in black is pinned by `all`, in grey left free.
    Marginals only: a pair constrained through its ratio can look free here (sloppy_spectrum)."""
    return _density_sheet(views, D, out, per_observable=False,
                          name="accepted_density_by_construct.pdf")


def accepted_density_by_observable(views: Sequence[CalibView], D: Dict, out: Path) -> List[Path]:
    """As accepted_density_by_construct, with every observable of every construct alone as an
    outline (DLC solid, DLE dashed, in the construct's hue) above that construct's joint ridge."""
    return _density_sheet(views, D, out, per_observable=True,
                          name="accepted_density_by_observable.pdf")
