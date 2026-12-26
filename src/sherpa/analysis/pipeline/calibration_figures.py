"""The figures of a calibration, each in the folder of the stage it comes from. This stage gathers what
the others wrote; figures/ draws it. A figure whose data are missing is left out."""


import numpy as np
import pandas as pd

from sherpa.analysis.figures import CALIBRATION_LAYOUT, render_all
from sherpa.analysis.figures.style import set_label
from sherpa.analysis.observables import accepted_sets, combinations, score_file, threshold
from sherpa.analysis.pipeline.posterior import principal_directions
from sherpa.analysis.pipeline.stage import Context, Stage, StageResult


class CalibrationFiguresStage(Stage):
    name = "figures"

    def run(self, ctx) -> StageResult:
        donor = ctx.donors[0]
        data = {"scorer": ctx.scorer, "scale": ctx.scale,
                **_fit(ctx, donor), **_noisefloor(ctx), **_jointfit(ctx, donor), **_posterior(ctx, donor)}
        made = render_all(data, ctx.out, CALIBRATION_LAYOUT, ctx.cfg.n_workers)
        return StageResult(f"{len(made)} figures", {"n_figures": len(made)})


def _tables(ctx: Context, names: dict[str, str]) -> dict[str, pd.DataFrame]:
    """The tables that exist, among {key: path}."""
    return {key: ctx.read_table(path) for key, path in names.items() if (ctx.out / path).exists()}


# ---------------------------------------------------------------------
# fit/
# ---------------------------------------------------------------------
def _fit(ctx: Context, donor: str) -> dict:
    scores = _tables(ctx, {o: f"fit/{score_file(o, donor)}" for o in ctx.scorer.observables})
    scores = {o: t[np.isfinite(t[f"d_{o}"])] for o, t in scores.items()}
    sensitivity = _tables(ctx, {"fit_imp": f"fit/fit_sensitivity_{donor}.tsv"})
    profiles = {o: t for o, t in scores.items() if o in ctx.scorer.profiles}
    return {**sensitivity, "fits": _best_fits(ctx, scores, donor),
            "intra": {o: t[f"intra_{o}"].to_numpy() for o, t in profiles.items()},
            "fourc_joint": _best_on_both_4c(ctx, profiles)}


def _as_drawn(ctx: Context, sim, observable: str, donor: str) -> dict:
    """The curve as it is scored, and before its smoothing if it has one; or the 4C shares."""
    scorer = ctx.scorer
    if observable in scorer.profiles:
        shares, intra = scorer.shares(sim, observable)
        return {"shares": shares, "intra": intra}
    raw = scorer.raw(sim, observable, donor)
    curve = scorer.smoothed(observable, raw)
    return {"curve": curve} if curve is raw else {"curve": curve, "raw": raw}


def _best_fits(ctx: Context, scores: dict[str, pd.DataFrame], donor: str) -> dict[tuple, list[dict]]:
    """{(drawn, picker): the cfg.top_n best fits of the observable `picker`, drawn on `drawn`}. Each fit
    has its uid, its score and rank on `drawn`, and its rank for `picker`."""
    ranks = {o: {uid: i + 1 for i, uid in enumerate(t["uid"])} for o, t in scores.items()}
    values = {o: dict(zip(t["uid"], t[f"d_{o}"])) for o, t in scores.items()}
    best = {o: list(t["uid"].head(ctx.cfg.top_n)) for o, t in scores.items()}
    sims = {uid: ctx.load(uid, ctx.scorer.fields) for uid in dict.fromkeys(u for b in best.values() for u in b)}
    return {(drawn, picker): [{"uid": uid, "rank": ranks[drawn][uid], "score": values[drawn][uid],
                               "picked_rank": ranks[picker][uid], **_as_drawn(ctx, sims[uid], drawn, donor)}
                              for uid in best[picker] if uid in ranks[drawn]]
            for picker in scores for drawn in scores}


def _best_on_both_4c(ctx: Context, scores: dict[str, pd.DataFrame]) -> dict[str, dict]:
    """{4c2h, 4c4h: the one simulation with the lowest sum of the two scores}"""
    if len(scores) < 2:
        return {}
    first, second = scores.values()
    both = first.merge(second[["uid", second.columns[1]]], on="uid")
    best = both.loc[both[[f"d_{o}" for o in scores]].sum(axis=1).idxmin()]
    sim = ctx.load(best["uid"], ["fourc"])
    return {o: {"uid": best["uid"], "score": best[f"d_{o}"], **_as_drawn(ctx, sim, o, None)} for o in scores}


# ---------------------------------------------------------------------
# noisefloor/, jointfit/, posterior/
# ---------------------------------------------------------------------
def _noisefloor(ctx: Context) -> dict:
    return _tables(ctx, {"nf": "noisefloor/noise_floor.tsv"})


def _jointfit(ctx: Context, donor: str) -> dict:
    found = _tables(ctx, {"pareto": f"jointfit/pareto_{donor}.tsv"})
    if not found:
        return {}
    accepted = accepted_sets(found["pareto"])
    groups = combinations(ctx.scorer.observables)
    n = len(ctx.batch.folders)
    cascade = [(f"all {n} $\\theta$", n, None)]
    cascade += [(set_label(name) + (" alone" if name not in groups else ""), len(sets), name)
                for name, sets in accepted.items()]
    limits = {o: threshold(k, ctx.cfg.accept_quantile) for o, k in ctx.scorer.n_measures.items()}
    if {"dlc", "dle"} <= set(limits):
        limits["dlc+dle"] = threshold(ctx.scorer.n_measures["dlc"] + ctx.scorer.n_measures["dle"],
                                      ctx.cfg.accept_quantile)
    return {**found, "cascade": cascade, "limits": limits}


def _posterior(ctx: Context, donor: str) -> dict:
    """Every posterior, and the details of one of them, the strictest that has enough sets."""
    groups = combinations(ctx.scorer.observables)
    names = [*ctx.scorer.observables, *groups]
    posteriors = _tables(ctx, {name: f"posterior/posterior_{name}_{donor}.tsv" for name in names})
    posteriors = {name: table for name, table in posteriors.items() if len(table)}
    data = _tables(ctx, {"pref": f"posterior/preference_dlc_vs_dle_{donor}.tsv"})
    strictest = [n for n in ("all", *groups, *ctx.scorer.observables) if n in posteriors]
    if not strictest or not (ctx.out / f"jointfit/pareto_{donor}.tsv").exists():
        return data
    accepted = accepted_sets(ctx.read_table(f"jointfit/pareto_{donor}.tsv"))[strictest[0]]
    return {**data, **posterior_data(posteriors, strictest[0], accepted, ctx.params, ctx.changing, ctx.scale,
                                     seed=ctx.cfg.stage_seed("figures"))}


def posterior_data(posteriors: dict[str, pd.DataFrame], shown: str, accepted: pd.DataFrame,
                   design: pd.DataFrame, params: list[str], scale, *, seed: int) -> dict:
    """What figures/posterior.py draws. `shown`: the group whose `accepted` sets are detailed."""
    ent = posteriors[shown]
    return {"ents": posteriors, "ent": ent, "spec": principal_directions(accepted, design, params, scale, seed=seed),
            "pinned": {p: (design[p].to_numpy(float), accepted[p].to_numpy(float))
                       for p in ent.loc[ent["constrained"].astype(bool), "param"]}}
