"""Named sweep studies -- the thin, opinionated layer that turns the generic drawers into a
specific biological figure set. One function per study; each just picks columns and calls
sweep.plots, then registers itself in RECIPES at the bottom.

Adding a sweep on a new parameter pair = write one `<name>_report(data, outdir, *,
top_n_dlc=0, top_n_dle=0, fmt="png") -> dict` function here and add one line to RECIPES.
Nothing in data/ or plots/ needs to change: they are already parameter-agnostic.

  kon_koff1_report  the microhomology-sampling study (r_on x r_off1). kon/koff1 form and
                    release the nascent microhomology contact, so this pair sets how the
                    filament samples microhomology. The obvious readout -- can a cell make a
                    D-loop at all (prevalence) -- SATURATES to ~1 and hides the interesting
                    regime; so the report contrasts it against the population LOAD, which
                    keeps climbing into the aberrant high-rate corner:
                      1. prevalence -- fraction of cells with >=1 D-loop (saturates: baseline)
                      2. load       -- mean D-loops PER CELL (does not saturate: how far the
                                       population over-produces D-loops at extreme kon/koff1)
                      3. recomb     -- fraction of cells that recombine (the population outcome)
                    No single point is marked: good fits form a REGION, not one θ, so a lone
                    star would mislead.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from sherpa.analysis.sweep import plots as P
from sherpa.analysis.sweep.data import SweepData


def _pick(data: SweepData, *candidates: str) -> Optional[str]:
    """First candidate metric that exists in the table (tolerates the rate/logit variants)."""
    for c in candidates:
        if c in data.df.columns:
            return c
    return None


def _topn_overlay(data: SweepData, col: str, n: int, x: str, y: str, style: dict, label: str):
    """The (x, y) of the n best-fitting sims by `col` (smallest distance) as an overlay dict,
    or None if the column is absent (calibrate for that channel hasn't run)."""
    if not n or col not in data.df.columns:
        if n:
            print(f"[sweep] top-n {col}: no scores in table (run calibrate first) — skipped")
        return None
    pts = data.df.dropna(subset=[col]).nsmallest(int(n), col)
    return {"x": pts[x].to_numpy(), "y": pts[y].to_numpy(), "label": label, **style}


def kon_koff1_report(data: SweepData, outdir, *, x: str = "r_on", y: str = "r_off1",
                     top_n_dlc: int = 0, top_n_dle: int = 0, fmt: str = "png") -> dict:
    """Population-scale figures for the microhomology-sampling pair: prevalence (saturates)
    vs load (does not) vs recombination, plus the saturation/load dose-response curves. No
    single point is marked (good fits are a region); instead `top_n_dlc`/`top_n_dle` overlay
    the N best-fitting sims (by calibrate DLC/DLE distance) on every heatmap, in two colours.
    A panel is skipped if its metric is absent. Returns {name: path}."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    data.require([x, y])

    prevalence_m = _pick(data, "global__dloop__cellpos_rate__raw__rate",
                         "global__dloop__cellpos_rate__raw__logit")
    load_m = _pick(data, "global__dloop__count__per_cell__mean")
    recomb_m = _pick(data, "global__recomb__cellpos_rate__raw__rate",
                     "global__recomb__cellpos_rate__raw__logit")

    # best-fit overlays: DLC = filled red dots, DLE = open cyan rings, so coincident points
    # both stay visible (red dot inside the ring). Same overlay on all three heatmaps.
    overlays = [ov for ov in (
        _topn_overlay(data, "d_dlc", top_n_dlc, x, y,
                      {"color": "#e6194B", "filled": True, "size": 24}, f"top-{top_n_dlc} DLC"),
        _topn_overlay(data, "d_dle", top_n_dle, x, y,
                      {"color": "#00e5ff", "filled": False, "size": 25, "lw": 1.7}, f"top-{top_n_dle} DLE"),
    ) if ov is not None] or None

    out: dict = {}

    # All heatmaps share ONE colormap; the two FRACTION maps (prevalence, recomb) also share the
    # exact 0-1 colourbar so they are directly comparable. Load is a COUNT (its own vmax), same map.
    CMAP = "viridis"

    # 1. prevalence: can a cell make a D-loop at all -> SATURATES to ~1 (the "obvious" baseline)
    if prevalence_m:
        out["prevalence"] = P.heatmap(
            data.df, x, y, prevalence_m, outdir / f"01_dloop_prevalence.{fmt}",
            cmap=CMAP, vmin=0.0, vmax=1.0, overlays=overlays,
            title="D-loop prevalence (fraction of cells with ≥1)")

    # 2. load: mean D-loops PER CELL -> the population production; does NOT saturate, so it
    #    shows the over-production when kon/koff1 are pushed into the aberrant corner.
    if load_m:
        out["load"] = P.heatmap(
            data.df, x, y, load_m, outdir / f"02_dloop_load.{fmt}", cmap=CMAP, vmin=0.0,
            overlays=overlays, title="D-loop load (mean D-loops per cell)")

    # 3. recombination: fraction of cells that recombine -> the population outcome (similar shape)
    if recomb_m:
        out["recomb"] = P.heatmap(
            data.df, x, y, recomb_m, outdir / f"03_recombination.{fmt}",
            cmap=CMAP, vmin=0.0, vmax=1.0, overlays=overlays,
            title="recombination (fraction of cells)")

    # 4. SPEED of the search: how long a cell takes to capture a homologous microhomology on
    #    the donor. The emitted metric is an event MEDIAN in SIM STEPS; to_minutes rescales it
    #    for the colourbar (t_min = t_steps * dt/60). If dt is unknown the raw-step metric is
    #    plotted (the title says so).
    mh_time_m  = _pick(data, "hom__dloop__time_microhomology__event__median",
                       "global__dloop__time_microhomology__event__median")
    if mh_time_m:
        col = data.to_minutes(mh_time_m) or mh_time_m
        unit = "min" if col != mh_time_m else "sim steps"
        out["time_microhomology"] = P.heatmap(
            data.df, x, y, col, outdir / f"04_time_to_microhomology.{fmt}", cmap=CMAP,
            overlays=overlays, title=f"time to homologous microhomology (median, {unit})")

    # 5. THE saturation view: prevalence vs kon, one line per koff1. Each line rises then
    #    FLATTENS toward 1 -- that plateau IS the saturation (all cells now make a D-loop);
    #    a higher koff1 needs a higher kon to reach it (the complementarity).
    if prevalence_m:
        out["saturation_curves"] = P.slice_1d(
            data.df, x, prevalence_m, y, outdir / f"05_saturation_vs_kon.{fmt}",
            title="saturation: D-loop prevalence vs kon (one line per koff1)")

    # 6. contrast: the LOAD vs kon keeps climbing (no plateau) -- production has no ceiling.
    if load_m:
        out["load_curves"] = P.slice_1d(
            data.df, x, load_m, y, outdir / f"06_load_vs_kon.{fmt}",
            title="load vs kon: no plateau (mean D-loops per cell keeps rising)")

    skipped = [n for n, m in [("prevalence", prevalence_m), ("load", load_m),
                              ("recomb", recomb_m), ("time_microhomology", mh_time_m)]
               if m is None]
    if skipped:
        print(f"[sweep] note: skipped panels with no matching metric: {skipped}")
    print(f"[sweep] wrote {len(out)} figures -> {outdir}")
    return out


# ---- registry: the CLI (--recipe NAME) dispatches through this ------------------------
# Add a sweep = write a *_report function above, then add one line here.
RECIPES = {
    "kon_koff1": kon_koff1_report,
}
