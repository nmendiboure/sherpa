"""The numbers of `sherpa compare`: the best fits, what is accepted, and how much each batch narrowed the
parameters. The first batch is the reference: nothing had been learned yet when it was drawn."""

import math
from typing import Sequence

import numpy as np
import pandas as pd

from sherpa.analysis.compare.load import ALL, Scan
from sherpa.analysis.observables import log
from sherpa.analysis.pipeline.posterior import principal_directions
from sherpa.analysis.scale import UnitScale

Samples = dict[str, pd.DataFrame]       # label of a batch -> some of its parameter sets


# ---------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------
def n_best(p_percent: float, n: int) -> int:
    return max(1, math.ceil(p_percent / 100.0 * n))


def best_scores(scan: Scan, observable: str, p_percent: float) -> np.ndarray:
    """The best p % of the scores, in increasing order."""
    d = scan.scores[f"d_{observable}"].to_numpy()
    d = np.sort(d[np.isfinite(d)])             # infinite: a 4C without any contact
    return d[:n_best(p_percent, len(d))]


def best_sets(scan: Scan, p_percent: float) -> pd.DataFrame:
    """The parameter sets with the lowest sum of scores. Unlike the accepted sets, whose share grows as
    the scans improve, they are the same share of every batch."""
    table = scan.scores[["uid", f"d_{ALL}"]].merge(scan.design, on="uid")
    return table.nsmallest(n_best(p_percent, len(table)), f"d_{ALL}")


def best_scores_table(scans: Sequence[Scan], observables: Sequence[str], p_percent: float) -> pd.DataFrame:
    """Per batch and observable, how the best p % are spread. *_thr: over the acceptance threshold."""
    rows = []
    for s in scans:
        for o in observables:
            d, limit = best_scores(s, o, p_percent), s.thresholds[o]
            q10, q25, q50, q75, q90 = np.quantile(d, [0.10, 0.25, 0.50, 0.75, 0.90])
            rows.append({"batch": s.label, "channel": o, "n_sims": len(s.scores), "p_point": p_percent,
                         "n_top": len(d), "best": d[0], "mean": d.mean(), "median": q50, "q10": q10,
                         "q25": q25, "q75": q75, "q90": q90, "threshold": limit, "best_thr": d[0] / limit,
                         "mean_thr": d.mean() / limit, "median_thr": q50 / limit, "q10_thr": q10 / limit,
                         "q90_thr": q90 / limit, "frac_top_accepted": np.mean(d <= limit)})
    return pd.DataFrame(rows)


def acceptance_table(scans: Sequence[Scan], observables: Sequence[str]) -> pd.DataFrame:
    """Per batch, the parameter sets accepted by each observable, by all of them ("all"), and by the sum of
    their scores ("all (summed)"), which is more lenient."""
    rows = []
    for s in scans:
        fits = {o: s.scores[f"d_{o}"] <= s.thresholds[o] for o in observables}
        limits = {o: s.thresholds[o] for o in observables}
        if len(observables) > 1:
            fits[ALL] = np.logical_and.reduce(list(fits.values()))
            fits[f"{ALL} (summed)"] = s.scores[f"d_{ALL}"] <= s.thresholds[ALL]
            limits[f"{ALL} (summed)"] = s.thresholds[ALL]
        rows += [{"batch": s.label, "set": name, "n_sims": len(s.scores), "n_accept": int(ok.sum()),
                  "frac_accept": float(ok.mean()), "threshold": limits.get(name)} for name, ok in fits.items()]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# Each parameter alone: entropy
# ---------------------------------------------------------------------
def common_scale(scans: Sequence[Scan]) -> UnitScale:
    """Each parameter on [0, 1] over the values tested by any of the batches."""
    params = sorted({p for s in scans for p in s.changing}, key=lambda p: (p not in scans[0].changing, p))
    return UnitScale(params, *(s.design for s in scans))


def _entropy(counts: np.ndarray) -> np.ndarray:
    """Of each row [.., bin], over log(number of bins): 1 = spread over every bin, 0 = in one bin."""
    p = counts / counts.sum(axis=-1, keepdims=True)
    return -np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0).sum(axis=-1) / np.log(counts.shape[-1])


def _bins(u: np.ndarray, n_bins: int) -> np.ndarray:
    return np.minimum((u * n_bins).astype(int), n_bins - 1)


def _random_entropy(bins: np.ndarray, n: int, n_bins: int, n_null: int, rng) -> float:
    """Median entropy of n sets drawn at random among `bins`. That of a small sample is low by itself."""
    n = min(n, len(bins))
    draws = bins[rng.integers(0, len(bins), size=(n_null, n))] + n_bins * np.arange(n_null)[:, None]
    counts = np.bincount(draws.ravel(), minlength=n_null * n_bins).reshape(n_null, n_bins)
    return float(np.median(_entropy(counts.astype(float))))


def entropy_chain(scans: Sequence[Scan], kept: Samples, scale: UnitScale, cfg, *, stage: str) -> pd.DataFrame:
    """How free each parameter still is, batch after batch: in the design ("prior", what the yaml narrowed)
    then in the sets `kept` of it (`stage`, what the data add).

    remaining = entropy / that of as many sets drawn at random in the first design: 1 = as free as at the
    start, 0 = one value. u_*: quantiles of the parameter, on the common scale. With fewer than
    cfg.min_accept sets kept, there is no entropy."""
    rng = np.random.default_rng(cfg.seed)
    params = [p for p in scale.lo if scale.varies(p)]
    start = {p: _bins(scale(p, scans[0].design[p]), cfg.n_bins) for p in params}
    rows = []
    for s in scans:
        for name, sets in (("prior", s.design), (stage, kept[s.label])):
            n, enough = len(sets), name == "prior" or len(sets) >= cfg.min_accept
            for p in params:
                u = scale(p, sets[p])
                q10, q50, q90 = np.quantile(u, [0.1, 0.5, 0.9]) if n else [np.nan] * 3
                entropy = null = np.nan
                if enough:
                    entropy = float(_entropy(np.bincount(_bins(u, cfg.n_bins), minlength=cfg.n_bins).astype(float)))
                    null = _random_entropy(start[p], n, cfg.n_bins, cfg.n_null, rng)
                remaining = min(entropy / null, 1.0) if enough and null > 0 else np.nan
                rows.append({"batch": s.label, "stage": name, "param": p, "n": n, "n_levels": sets[p].nunique(),
                             "tested_lo": scale.lo[p], "tested_hi": scale.hi[p], "log": scale.log(p),
                             "u_q10": q10, "u_median": q50, "u_q90": q90, "u_span": q90 - q10,
                             "entropy": entropy, "null": null, "remaining": remaining,
                             "removed": 1.0 - remaining, "below_min_accept": not enough})
    return pd.DataFrame(rows)


def order_params(chain: pd.DataFrame, last: str) -> list[str]:
    """The most constrained at the end of the chain first."""
    at_the_end = chain[chain["batch"] == last]
    data = at_the_end[at_the_end["stage"] != "prior"]
    if data["remaining"].isna().all():
        data = at_the_end[at_the_end["stage"] == "prior"]
    return list(data.sort_values("remaining", na_position="last")["param"])


# ---------------------------------------------------------------------
# The parameters together: principal directions
# ---------------------------------------------------------------------
def frozen_at(scans: Sequence[Scan]) -> dict[str, str]:
    """{parameter that varies in the first batch: the batch from which it is fixed}"""
    first = {p: next((s.label for s in scans[1:] if p not in s.changing), None) for p in scans[0].changing}
    return {p: label for p, label in first.items() if label}


def pca_spaces(scans: Sequence[Scan]) -> dict[str, list[str]]:
    """The parameters each batch is read on. When every batch after the first varies the same ones, those,
    for all. When they are fixed little by little, each batch has its own."""
    varied = [[p for p in scans[0].changing if p in s.changing] for s in scans]
    if all(v == varied[1] for v in varied[2:]):
        return {s.label: varied[1] for s in scans}
    return {s.label: v for s, v in zip(scans, varied)}


def _random_variances(Z: np.ndarray, n: int, n_null: int, rng) -> np.ndarray:
    """Median variance along each principal direction of n rows of Z drawn at random. Those of a small
    sample are spread out by themselves."""
    n = min(n, len(Z))
    draws = [np.linalg.eigvalsh(np.cov(Z[rng.integers(0, len(Z), n)], rowvar=False)) for _ in range(n_null)]
    return np.median(draws, axis=0)


def _shape(variances: np.ndarray) -> dict:
    """eff_rank: the number of directions that the cloud really fills (all of them if it is round, 1 if it
    is a line). sloppy_slope: decades of variance lost from one direction to the next."""
    p, d = np.clip(variances / variances.sum(), 1e-12, None), len(variances)
    eff_rank = float(np.exp(-(p * np.log(p)).sum()))
    return {"eff_rank": eff_rank, "frac_eff_rank": eff_rank / d,
            "sloppy_slope": float(np.log10(p.max() / p.min())) / (d - 1)}


def pca_chain(scans: Sequence[Scan], kept: Samples, scale: UnitScale, spaces: dict[str, list[str]], cfg, *,
              stage: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The same as entropy_chain for the combinations of parameters: one can be constrained while each
    parameter looks free. Returns three tables:

      spectrum    per direction, the most constrained first. ratio: its variance over that of as many sets
                  drawn at random in the first design
      loadings    per direction and parameter, its weight. Meaningless when not `identified`
      summary     per batch. With remaining = ratio, at most 1:
                    d_free          sum of remaining: the number of directions still free
                    log10_volume    of the cloud, over that of the first design
                    frac_free, shrink_per_dim    the same per direction, whatever the number of parameters"""
    rng = np.random.default_rng(cfg.seed)
    spectrum, loadings, summary = [], [], []
    for s in scans:
        params = spaces[s.label]
        d = len(params)
        if d < 2:
            log("WARN", s.label, "fewer than two parameters vary: no principal direction")
            continue
        start = scale.matrix(scans[0].design, params)
        for name, sets in (("prior", s.design), (stage, kept[s.label])):
            found = principal_directions(sets, s.design, params, scale, seed=cfg.seed, n_boot=cfg.n_boot)
            if found is None:
                log("WARN", s.label, f"{name}: {len(sets)} sets for {d} parameters, {d + 2} needed: no "
                                     f"principal direction")
                continue
            key = {"batch": s.label, "stage": name}
            null = _random_variances(start, len(sets), cfg.n_null, rng)
            ratio = found["eigenvalues"] / null
            remaining = np.clip(ratio, 0.0, 1.0)
            volume = 0.5 * np.log10(np.clip(remaining, 1e-6, None)).sum()
            summary.append({**key, "n": len(sets), "n_params": d, "d_free": remaining.sum(),
                            "log10_volume": volume, "frac_free": remaining.mean(),
                            "shrink_per_dim": 10.0 ** (volume / d), **_shape(found["eigenvalues"])})
            for k in range(d):
                direction = {**key, "direction": k + 1}
                spectrum.append({**direction, "n_params": d, "norm_rank": k / (d - 1),
                                 "eigenvalue": found["eigenvalues"][k], "null": null[k], "ratio": ratio[k],
                                 "remaining": remaining[k], "stability": found["stability"][k],
                                 "identified": found["identified"][k]})
                loadings += [{**direction, "param": p, "loading": w, "identified": found["identified"][k]}
                             for p, w in zip(params, found["vectors"][:, k])]
    return pd.DataFrame(spectrum), pd.DataFrame(loadings), pd.DataFrame(summary)


def stiff_plane(scans: Sequence[Scan], kept: Samples, scale: UnitScale, loadings: pd.DataFrame, *,
                stage: str) -> pd.DataFrame | None:
    """The sets kept of every batch along the two most constrained directions of the last one (d1, d2),
    from the mean of the first design: shows what narrowed, and what moved."""
    last = loadings[(loadings["batch"] == scans[-1].label) & (loadings["stage"] == stage)]
    if last.empty:
        return None
    axes = last.pivot(index="param", columns="direction", values="loading")[[1, 2]]
    params = list(axes.index)
    origin = scale.matrix(scans[0].design, params).mean(axis=0)
    clouds = {s.label: (scale.matrix(kept[s.label], params) - origin) @ axes.to_numpy() for s in scans}
    return pd.concat([pd.DataFrame({"batch": label, "d1": xy[:, 0], "d2": xy[:, 1]})
                      for label, xy in clouds.items()], ignore_index=True)


# ---------------------------------------------------------------------
# What was decided, what was measured
# ---------------------------------------------------------------------
def frozen_floor(first: Scan, scale: UnitScale) -> pd.DataFrame:
    """What fixing each parameter is worth, in decades. Its range becomes 0, which has no log: it is counted
    as one step of the grid of the first design, the finest narrowing that this design could have seen."""
    rows = []
    for p in first.changing:
        u = scale(p, first.design[p])
        levels = np.unique(u)
        sd, step = float(np.std(u)), float(np.median(np.diff(levels)))
        rows.append({"param": p, "n_levels_ref": len(levels), "sd_ref": sd, "step_ref": step,
                     "log10_shrink_floor": min(0.0, math.log10(step / math.sqrt(12.0) / sd))})
    return pd.DataFrame(rows)


def _narrowed(sets: pd.DataFrame, among: pd.DataFrame, params: Sequence[str], scale: UnitScale) -> float:
    """log10 of the spread of `sets` over that of `among`, summed over the parameters; never above 0 for one."""
    total = 0.0
    for p in params:
        before, after = np.std(scale(p, among[p])), np.std(scale(p, sets[p]))
        total += min(0.0, float(np.log10(max(after, 1e-12) / before)))
    return total


def narrowing_budget(scans: Sequence[Scan], kept: Samples, scale: UnitScale, spaces: dict[str, list[str]],
                     summary: pd.DataFrame, *, stage: str) -> pd.DataFrame:
    """The volume that each batch removed from the first design, over all the parameters of that design, in
    decades, by who removed it:

      log10_decree_frozen   the parameters fixed in the yaml (frozen_floor)
      log10_decree_range    the ranges narrowed in the yaml
      log10_data            the data
      shrink_per_param      their sum as a mean narrowing per parameter: 0.5 = each range halved. It
                            compares chains that did not fix the same parameters

    The volumes come from pca_chain. The parameters that vary but are not in its space are added one by one,
    as if they were independent."""
    if summary.empty:
        return pd.DataFrame()
    first, by_stage = scans[0], summary.set_index(["batch", "stage"])
    floor = frozen_floor(first, scale).set_index("param")["log10_shrink_floor"]
    frozen_from, rows = frozen_at(scans), []
    for s in scans:
        if (s.label, stage) not in by_stage.index:
            continue
        frozen = [p for p in first.changing if p not in s.changing]
        others = [p for p in first.changing if p in s.changing and p not in spaces[s.label]]
        design, data = by_stage.loc[(s.label, "prior")], by_stage.loc[(s.label, stage)]
        by_freezing = float(floor[frozen].sum())
        by_range = design["log10_volume"] + _narrowed(s.design, first.design, others, scale)
        by_data = data["log10_volume"] - design["log10_volume"] + _narrowed(kept[s.label], s.design, others, scale)
        total = by_freezing + by_range + by_data
        rows.append({"batch": s.label, "stage": stage, "d_ref": len(first.changing),
                     "n_explored": len(spaces[s.label]), "n_frozen": len(frozen), "n_marginal": len(others),
                     "frozen_params": ",".join(frozen),
                     "frozen_here": ",".join(p for p in frozen if frozen_from[p] == s.label),
                     "log10_decree_frozen": by_freezing, "log10_decree_range": by_range, "log10_data": by_data,
                     "log10_total": total, "shrink_per_param": 10.0 ** (total / len(first.changing)),
                     "free_directions": data["d_free"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# What was compared
# ---------------------------------------------------------------------
def batches_table(scans: Sequence[Scan]) -> pd.DataFrame:
    return pd.DataFrame([{
        "batch": s.label, "path": str(s.calibration.batch), "calibration": str(s.calibration.folder),
        "donor": s.calibration.donor, "n_sims": len(s.scores), "n_cells": s.design["n_cells"].iloc[0],
        "seed_zero": s.design["seed_zero"].iloc[0], "n_varying_params": len(s.changing),
        "varying_params": ",".join(s.changing),
        **{f"threshold_{name}": limit for name, limit in s.thresholds.items()}} for s in scans])
