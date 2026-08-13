from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import sherpa.utils as utils
from sherpa.analysis.compare.load import JOINT, BatchView, log
from sherpa.analysis.pipeline.sensitivity import to_unit_scale


# --------------------------------------------------------------------------- #
# precision: the top p% of each batch's own ranking
# --------------------------------------------------------------------------- #

def top_k(p_percent: float, n: int) -> int:
    """How many sims the top p% is. At least one, so a small batch degrades to "its best fit"
    rather than to an empty slice."""
    return max(1, int(math.ceil(float(p_percent) / 100.0 * int(n))))


def top_p_values(view: BatchView, channel: str, p_percent: float) -> np.ndarray:
    """The top-p% chi^2 of one batch on one observable, ascending. Ranked within the batch --
    it's about each design's own best region, not a shared cut."""
    d = view.scores[f"d_{channel}"].to_numpy(float)
    d = d[np.isfinite(d)]
    return np.sort(d)[:top_k(p_percent, d.size)]


def top_p_table(views: Sequence[BatchView], channels: Sequence[str], p_percent: float
                ) -> pd.DataFrame:
    """One row per (batch, observable): centre and dispersion of the top-p% chi^2.

    Mean and median are both reported -- the top-p% slice is left-truncated and right-skewed, so
    they diverge and neither alone tells the story. `*_thr` columns divide by the observable's own
    acceptance threshold, so four unrelated chi^2 scales can share one axis (1.0 = the edge of
    acceptable, for all of them).
    """
    rows = []
    for v in views:
        for ch in channels:
            if f"d_{ch}" not in v.scores.columns:
                continue
            vals = top_p_values(v, ch, p_percent)
            thr = float(v.thresholds.get(ch, np.nan))
            q10, q25, q50, q75, q90 = np.quantile(vals, [0.10, 0.25, 0.50, 0.75, 0.90])
            rows.append({
                "batch": v.label, "channel": ch, "n_sims": v.n_sims,
                "p_point": float(p_percent), "n_top": int(vals.size),
                "best": float(vals[0]), "mean": float(vals.mean()), "median": float(q50),
                "q10": float(q10), "q25": float(q25), "q75": float(q75), "q90": float(q90),
                "iqr": float(q75 - q25), "span_q10_q90": float(q90 - q10),
                "mad": float(np.median(np.abs(vals - q50))), "sd": float(vals.std(ddof=1))
                if vals.size > 1 else 0.0,
                "threshold": thr,
                "best_thr": float(vals[0] / thr), "mean_thr": float(vals.mean() / thr),
                "median_thr": float(q50 / thr), "iqr_thr": float((q75 - q25) / thr),
                "q10_thr": float(q10 / thr), "q90_thr": float(q90 / thr),
                # dispersion relative to the centre -- reads across observables without dividing
                # by anything experiment-specific
                "iqr_over_median": float((q75 - q25) / q50) if q50 > 0 else np.nan,
                "frac_top_accepted": float(np.mean(vals <= thr)) if np.isfinite(thr) else np.nan,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# yield: how much of each design is acceptable
# --------------------------------------------------------------------------- #

def acceptance_table(views: Sequence[BatchView], channels: Sequence[str]) -> pd.DataFrame:
    """Per (batch, set): how many theta clear the acceptance threshold, and what share that is.

    Counted from the score tables rather than copied out of run_manifest, so the count is over the
    sims this module actually compares (the inner join across batches), matching the swarm's
    population. `all` is the strict conjunction (jointfit's in_each_all); the summed-chi^2 region
    is more permissive (4c2h/4c4h are the same assay twice, so their dof over-count) and is
    reported alongside as `all (summed)`, not instead of it.
    """
    rows = []
    for v in views:
        n = v.n_sims
        masks = {}
        for ch in channels:
            thr = float(v.thresholds.get(ch, np.nan))
            m = v.scores[f"d_{ch}"].to_numpy(float) <= thr
            masks[ch] = m
            rows.append({"batch": v.label, "set": ch, "n_sims": n, "n_accept": int(m.sum()),
                         "frac_accept": float(m.mean()), "threshold": thr})
        if len(channels) > 1:
            m = np.logical_and.reduce([masks[c] for c in channels])
            rows.append({"batch": v.label, "set": JOINT, "n_sims": n, "n_accept": int(m.sum()),
                         "frac_accept": float(m.mean()), "threshold": np.nan})
            if f"d_{JOINT}" in v.scores.columns and JOINT in v.thresholds:
                thr = float(v.thresholds[JOINT])
                ms = v.scores[f"d_{JOINT}"].to_numpy(float) <= thr
                rows.append({"batch": v.label, "set": f"{JOINT} (summed)", "n_sims": n,
                             "n_accept": int(ms.sum()), "frac_accept": float(ms.mean()),
                             "threshold": thr})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# constraint: one entropy frame shared by every batch
# --------------------------------------------------------------------------- #

def common_frame(views: Sequence[BatchView], params: Sequence[str]) -> Dict[str, dict]:
    """The shared [0,1] frame each parameter is measured on: the UNION of every batch's support,
    log10 first for the rate parameters (per utils.LOG_PARAMS).

    Union, not the first batch's range -- a later batch can widen a range as well as narrow it
    (e.g. extend r_dloop past where an earlier batch stopped), and framed on the first batch alone
    that widening would misread as "outside the axis" instead of as exploring further.
    """
    logp = set(getattr(utils, "LOG_PARAMS", set()))
    frame: Dict[str, dict] = {}
    for p in params:
        vals = np.concatenate([v.design[p].to_numpy(float) for v in views if p in v.design.columns])
        vals = vals[np.isfinite(vals)]
        if not vals.size:
            continue
        lo, hi = float(vals.min()), float(vals.max())
        if hi <= lo:
            continue          # constant in every batch: no frame to measure a shrinkage against
        frame[p] = {"lo": lo, "hi": hi, "log": bool(p in logp and lo > 0)}
    return frame


def _unit(values, param: str, frame: Dict[str, dict]) -> np.ndarray:
    f = frame[param]
    logp = {param} if f["log"] else set()
    return np.clip(to_unit_scale(np.asarray(values, float), param,
                                 logp, {param: f["lo"]}, {param: f["hi"]}), 0.0, 1.0)


def _bins(values, param: str, frame: Dict[str, dict], n_bins: int) -> np.ndarray:
    u = _unit(values, param, frame)
    return np.clip((u * n_bins).astype(int), 0, int(n_bins) - 1)


def _entropy_from_bins(b: np.ndarray, n_bins: int) -> float:
    """Plug-in Shannon entropy of a binned sample, divided by log(n_bins): 1 = spread over the
    whole common frame, 0 = every draw in one bin."""
    c = np.bincount(b, minlength=int(n_bins)).astype(float)
    c = c[c > 0]
    if c.size <= 1:
        return 0.0
    p = c / c.sum()
    return float(-(p * np.log(p)).sum() / np.log(int(n_bins)))


def _null_entropy(pool_bins: np.ndarray, n: int, n_bins: int, n_null: int, rng) -> float:
    """Median entropy of n draws from the reference design, at this n and this binning -- what an
    unconstrained parameter scores here. Everything below is divided by it: the plug-in entropy is
    biased down by roughly (n_bins-1)/2n, so a raw number alone would report sample size as
    constraint. Drawn all at once with a single offset bincount, since a python loop over
    n_null x n_params x n_batches entropies would dominate the module's runtime.
    """
    n = int(min(n, pool_bins.size))
    if n < 2:
        return float("nan")
    idx = rng.integers(0, pool_bins.size, size=(int(n_null), n))
    draws = pool_bins[idx]
    off = draws + (np.arange(int(n_null))[:, None] * int(n_bins))
    counts = np.bincount(off.ravel(), minlength=int(n_null) * int(n_bins)
                         ).reshape(int(n_null), int(n_bins)).astype(float)
    tot = counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(counts > 0, counts / tot, 1.0)
        H = -(np.where(counts > 0, p * np.log(p), 0.0)).sum(axis=1) / np.log(int(n_bins))
    return float(np.median(H))


def top_p_sample(view: BatchView, p_percent: float) -> Optional[pd.DataFrame]:
    """The batch's own top-p% theta, ranked on the summed chi^2 over every observable it scored
    (d_all) -- a constant-selectivity alternative to `view.accepted[set]`.

    `view.accepted[set]` clears a FIXED statistical bar, but the fraction of a design that clears
    a fixed bar drifts as the design itself gets better centred batch to batch. Once most of a
    design passes, "cleared the bar" stops discriminating even where the data still prefer specific
    values -- so entropy_chain's threshold-based posterior can read as "no longer learning" too
    early. Ranking every batch at the same percentage keeps selectivity constant instead: pass this
    as entropy_chain(..., posterior_sample=lambda v: top_p_sample(v, p)).
    """
    if f"d_{JOINT}" not in view.scores.columns:
        return None
    merged = view.scores[["uid", f"d_{JOINT}"]].merge(view.design, on="uid", how="inner")
    return merged.nsmallest(top_k(p_percent, len(merged)), f"d_{JOINT}")


def entropy_chain(views: Sequence[BatchView], cfg, *, params: Optional[Sequence[str]] = None,
                  posterior_sample=None, posterior_label: str = "posterior") -> pd.DataFrame:
    """The constraint chain, one row per (batch, stage, parameter).

    Two stages per batch, kept apart on purpose:

      prior      the theta the batch actually ran (completed_datasets.tsv). Between batches this
                 is what got narrowed by hand in the YAML, so `remaining` here is how much of the
                 reference design's range is still covered -- a parameter frozen in a later batch
                 lands at 0 because the chain decided it, not because the data did.
      posterior  by default, the accepted set inside that batch. `remaining` here is what the DATA
                 removed on top of the prior. Pass `posterior_sample` (see `top_p_sample`) to
                 measure this link at a constant selectivity instead of the drifting acceptance
                 threshold, and a `posterior_label` so the two aren't read as the same statistic.

    `remaining` = H(sample) / H(same n drawn from the reference design), on the shared frame. 1 =
    as free as the original design, 0 = pinned to one bin. `removed` = 1 - remaining, clipped at 0
    (a sample more spread than the null is noise, not anti-evidence).

    The reference design is `views[0]` -- the prior of the first batch on the command line (B1
    unless --labels overrides it), the fixed yardstick the chain is read against. Its own prior row
    is 1 by construction and is written out so the figure has that reference line for free.
    """
    rng = np.random.default_rng(int(cfg.seed))
    ref = views[0]
    params = list(params) if params is not None else sorted(
        {p for v in views for p in v.changing}, key=lambda p: (p not in ref.changing, p))
    params = [p for p in params if all(p in v.design.columns for v in views)]
    frame = common_frame(views, params)
    n_bins = int(cfg.n_bins)
    pool = {p: _bins(ref.design[p].to_numpy(float), p, frame, n_bins) for p in frame}

    rows = []
    for v in views:
        samples = [("prior", v.design)]
        acc = (posterior_sample(v) if posterior_sample is not None
               else v.accepted.get(cfg.posterior_set))
        if acc is None:
            log("WARN", v.label, f"no {posterior_label} sample for this batch -> that link missing")
        else:
            samples.append((posterior_label, acc))
        for stage, df in samples:
            n = int(len(df))
            for p in frame:
                if p not in df.columns:
                    continue
                row = {"batch": v.label, "stage": stage, "param": p, "n": n,
                       "n_levels": int(pd.Series(df[p]).nunique()),
                       "frame_lo": frame[p]["lo"], "frame_hi": frame[p]["hi"],
                       "frame_log": frame[p]["log"]}
                u = _unit(df[p].to_numpy(float), p, frame)
                row.update({"u_q10": float(np.quantile(u, 0.10)),
                            "u_median": float(np.quantile(u, 0.50)),
                            "u_q90": float(np.quantile(u, 0.90))})
                row["u_span"] = row["u_q90"] - row["u_q10"]
                if stage == posterior_label and n < int(cfg.min_accept):
                    row.update({"entropy": np.nan, "null": np.nan, "remaining": np.nan,
                                "removed": np.nan, "below_min_accept": True})
                else:
                    b = _bins(df[p].to_numpy(float), p, frame, n_bins)
                    H = _entropy_from_bins(b, n_bins)
                    H0 = _null_entropy(pool[p], n, n_bins, int(cfg.n_entropy_null), rng)
                    rem = float(np.clip(H / H0, 0.0, 1.0)) if (H0 and np.isfinite(H0)) else np.nan
                    row.update({"entropy": H, "null": H0, "remaining": rem,
                                "removed": (1.0 - rem) if np.isfinite(rem) else np.nan,
                                "below_min_accept": False})
                rows.append(row)
    out = pd.DataFrame(rows)
    return out


def order_params(chain: pd.DataFrame, views: Sequence[BatchView]) -> List[str]:
    """Row order for the constraint figure: most constrained at the end of the chain first, so
    the reader meets the parameters the campaign actually pinned before the ones it did not."""
    last = views[-1].label
    sub = chain[(chain["batch"] == last) & (chain["stage"] == "posterior")]
    if not len(sub) or sub["remaining"].isna().all():
        sub = chain[(chain["batch"] == last) & (chain["stage"] == "prior")]
    return list(sub.sort_values("remaining", na_position="last")["param"])


# --------------------------------------------------------------------------- #
# constraint, read jointly: the PCA of each link against the reference design
# --------------------------------------------------------------------------- #

def pca_params(views: Sequence[BatchView]) -> List[str]:
    """The parameters a cross-batch covariance may be read on: the ones that vary in EVERY batch.

    Not a convenience -- the only set the question is well posed on. A parameter frozen after the
    first batch contributes an exactly-zero row/column to every later covariance; kept in, it would
    read as nine pinned directions when what actually happened is the modeller deleted it from the
    problem in the YAML. Same prior/posterior confusion entropy_chain avoids by splitting its two
    stages, except here it can't be split cleanly: a direction mixes several parameters, so one
    frozen parameter contaminates every direction it appears in. Parameters left out are named by
    the caller in the log, not dropped silently.
    """
    return [p for p in views[0].changing if all(p in v.changing for v in views)]


def _matrix(df: pd.DataFrame, params: Sequence[str], frame: Dict[str, dict]) -> np.ndarray:
    """A sample as rows in the shared unit cube -- the same [0,1] frame, and the same log10 for the
    rate parameters, that entropy_chain bins on. One definition of parameter space per module."""
    return np.column_stack([_unit(df[p].to_numpy(float), p, frame) for p in params])


def _ordered_eigh(Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Covariance eigendecomposition, ascending: direction 1 is the stiffest (smallest variance =
    most constrained), matching sensitivity.sloppy_spectrum so both are read the same way round.

    Signs are fixed by making each eigenvector's largest-|loading| component positive -- an
    eigenvector is only defined up to sign, and without that convention the same physical direction
    would flip colour between two batches for no reason.
    """
    w, V = np.linalg.eigh(np.cov(Z, rowvar=False))
    o = np.argsort(w)
    w, V = np.clip(w[o], 0.0, None), V[:, o]
    V = V * np.where(V[np.abs(V).argmax(axis=0), np.arange(V.shape[1])] < 0, -1.0, 1.0)
    return w, V


def _null_spectrum(Zref: np.ndarray, n: int, n_null: int, rng) -> np.ndarray:
    """Median ordered eigenspectrum of n rows drawn from the reference design: what an
    unconstrained ensemble scores here, at this sample size.

    Same correction as _null_entropy, for the same reason: a covariance from n rows in d dimensions
    has its smallest eigenvalues biased down and largest biased up by roughly sqrt(d/n) even on a
    perfectly isotropic cloud (Marchenko-Pastur), so a bigger posterior would score as stiffer than
    a smaller one with nothing else different. Every eigenvalue below is divided by this null.
    """
    n = int(min(n, Zref.shape[0]))
    if n < Zref.shape[1] + 2:
        return np.full(Zref.shape[1], np.nan)
    out = np.empty((int(n_null), Zref.shape[1]))
    for k in range(int(n_null)):
        out[k] = _ordered_eigh(Zref[rng.integers(0, Zref.shape[0], n)])[0]
    return np.median(out, axis=0)


def _vector_stability(Z: np.ndarray, V: np.ndarray, n_boot: int, rng) -> Tuple[np.ndarray, float]:
    """Per direction, the 5th percentile of |cos| between the reference eigenvector and its
    bootstrap counterpart, next to the |cos| two random directions in d dimensions would average.

    Same caveat as sensitivity.sloppy_spectrum: an eigenVALUE can be measured precisely while its
    eigenVECTOR is free to rotate. Two directions with nearly tied variances span a subspace any
    rotation of which fits equally well, so their printed loadings are one arbitrary choice among
    many -- nothing downstream should draw loadings for a direction this flags unidentified.
    """
    n, d = Z.shape
    cos = np.empty((int(n_boot), d))
    for k in range(int(n_boot)):
        _, Vb = _ordered_eigh(Z[rng.integers(0, n, size=n)])
        cos[k] = np.abs(np.sum(V * Vb, axis=0))
    return np.percentile(cos, 5, axis=0), float(np.sqrt(2.0 / (np.pi * d)))


def pca_chain(views: Sequence[BatchView], cfg, *, params: Optional[Sequence[str]] = None,
              posterior_sample=None, posterior_label: str = "posterior"
              ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """The constraint chain read jointly: (spectrum, loadings), one row per (batch, stage,
    direction) and per (batch, stage, direction, parameter).

    Same two stages, reference and shared frame as entropy_chain -- meant to be read against it.
    What changes is the object measured: entropy_chain projects onto each parameter AXIS in turn,
    this one onto the principal directions of the ensemble itself. A posterior shaped like a thin
    tilted sheet -- every marginal still wide, one combination pinned -- is invisible to the first
    and is the whole point of the second.

    `ratio` = (variance along direction k) / (what n draws from the reference design score along
    their own k-th direction). 1 = as free as the original design; below 1 = the campaign removed
    spread there. `remaining` clips that to [0,1] (more spread than the reference is noise, same
    convention as entropy_chain's `removed`).

    Two per-batch scalars ride on every row so the table reads without re-deriving them:

      d_free        sum of `remaining` over directions -- how many directions' worth of the
                    reference design's freedom is left, from d (nothing learned) to 0 (a point).
                    Needs no threshold, unlike "count the directions below a cut".
      log10_volume  half the summed log10 of `remaining` = log10 ratio of ellipsoid volumes,
                    posterior to reference. Where d_free counts surviving directions, this measures
                    how much of the space survives -- halving eight directions and pinning four flat
                    give very different volumes but nearly the same d_free.

    A batch with fewer sims than d + 2 has no estimable covariance and is skipped with a warning.
    """
    rng = np.random.default_rng(int(cfg.seed))
    params = list(params) if params is not None else pca_params(views)
    frame = common_frame(views, params)
    params = [p for p in params if p in frame]
    d = len(params)
    if d < 2:
        log("WARN", "CMP", "fewer than two parameters vary in every batch -> no cross-batch PCA")
        return pd.DataFrame(), pd.DataFrame()
    Zref = _matrix(views[0].design, params, frame)

    rows, loads = [], []
    for v in views:
        samples = [("prior", v.design)]
        acc = (posterior_sample(v) if posterior_sample is not None
               else v.accepted.get(cfg.posterior_set))
        if acc is None:
            log("WARN", v.label, f"no {posterior_label} sample for this batch -> that link missing")
        else:
            samples.append((posterior_label, acc))
        for stage, df in samples:
            Z = _matrix(df, params, frame)
            n = Z.shape[0]
            if n < d + 2:
                log("WARN", v.label, f"{stage}: {n} sims for {d} parameters -> no PCA (needs "
                                     f"{d + 2}+); this link is left out of the spectrum")
                continue
            w, V = _ordered_eigh(Z)
            w0 = _null_spectrum(Zref, n, int(cfg.n_entropy_null), rng)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(w0 > 0, w / w0, np.nan)
            rem = np.clip(ratio, 0.0, 1.0)
            q05, rand_cos = _vector_stability(Z, V, int(cfg.n_pca_boot), rng)
            ident = q05 > rand_cos
            d_free = float(np.nansum(rem))
            # clipped away from 0 only as a guard: on the shared-varying set no parameter is
            # frozen, so a genuinely zero direction would be a real finding and not a divide
            log10_vol = float(0.5 * np.nansum(np.log10(np.clip(rem, 1e-6, None))))
            for k in range(d):
                rows.append({"batch": v.label, "stage": stage, "n": n, "n_params": d,
                             "direction": k + 1, "eigenvalue": float(w[k]),
                             "null": float(w0[k]), "ratio": float(ratio[k]),
                             "remaining": float(rem[k]), "removed": float(1.0 - rem[k]),
                             "vec_stability_q05": float(q05[k]), "vec_random_cos": rand_cos,
                             "identified": bool(ident[k]), "d_free": d_free,
                             "log10_volume": log10_vol})
                for pi, p in enumerate(params):
                    loads.append({"batch": v.label, "stage": stage, "direction": k + 1,
                                  "param": p, "loading": float(V[pi, k]),
                                  "identified": bool(ident[k])})
    return pd.DataFrame(rows), pd.DataFrame(loads)


def stiff_plane_table(views: Sequence[BatchView], loads: pd.DataFrame, cfg, *,
                      stage: str = "posterior", posterior_sample=None,
                      directions: Sequence[int] = (1, 2)) -> pd.DataFrame:
    """Every batch's `stage` sample projected into ONE fixed plane: the two stiffest directions of
    the LAST link, centred on the reference design's mean. One row per sim, columns batch/d1/d2.

    One basis for all batches, taken from the end of the chain, so every link is drawn against the
    combinations the campaign FINISHED by pinning (each batch in its own eigenbasis would put four
    different pairs of axes on one plot). Read back out of `loads` rather than recomputed, so the
    plane drawn is provably the one the spectrum table describes.

    Centred on the reference design, not each batch's own mean, because a campaign both narrows a
    region and moves it, and per-batch centring would subtract the move away. Here distance from
    the origin is how far a link travelled from the starting design, and spread is what's left of
    that design's freedom in this plane -- entropy_chain can't tell the two apart at all, and
    prior_narrowing only one axis at a time.
    """
    if not len(loads):
        return pd.DataFrame()
    last = views[-1].label
    sub = loads[(loads["batch"] == last) & (loads["stage"] == stage)]
    if not len(sub):
        return pd.DataFrame()
    params = list(sub[sub["direction"] == int(directions[0])]["param"])
    frame = common_frame(views, params)
    B = np.column_stack([sub[sub["direction"] == int(k)].set_index("param")
                         .loc[params, "loading"].to_numpy(float) for k in directions])
    mu = _matrix(views[0].design, params, frame).mean(axis=0)

    rows = []
    for v in views:
        df = (posterior_sample(v) if posterior_sample is not None
              else v.accepted.get(cfg.posterior_set)) if stage != "prior" else v.design
        if df is None or not len(df):
            continue
        xy = (_matrix(df, params, frame) - mu) @ B
        rows.append(pd.DataFrame({"batch": v.label, "d1": xy[:, 0], "d2": xy[:, 1]}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# --------------------------------------------------------------------------- #
# provenance
# --------------------------------------------------------------------------- #

def batches_table(views: Sequence[BatchView], channels: Sequence[str]) -> pd.DataFrame:
    """What was compared, so a figure a year old can be traced back to the directories it came
    from -- including the two things that differ between batches and could bite: n_cells (a
    second-order term in sigma) and the number of varying parameters."""
    rows = []
    for i, v in enumerate(views):
        rows.append({"order": i, "batch": v.label, "path": str(v.path), "donor": v.donor,
                     "n_sims": v.n_sims, "n_cells": v.n_cells, "seed_zero": v.seed_zero,
                     "n_varying_params": len(v.changing),
                     "varying_params": ",".join(v.changing),
                     "channels": ",".join(v.channels),
                     **{f"threshold_{c}": v.thresholds.get(c, np.nan) for c in channels}})
    return pd.DataFrame(rows)
