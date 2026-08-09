"""The cross-batch MATHS only (figures.py draws it). Three questions, three tables.

  top_p_table       PRECISION. Where do a batch's best p% of fits sit, and how spread out are
                    they? Per observable and per batch: the centre (mean AND median) and the
                    dispersion (IQR, q10-q90, MAD) of the top-p% chi^2, in raw chi^2 and in units
                    of that observable's own acceptance threshold.
  acceptance_table  YIELD. What share of each design a batch converts into acceptable theta, per
                    observable and for the conjunction of all of them. A design that has moved
                    into the right region spends fewer simulations to find one.
  entropy_chain     CONSTRAINT. How much of the ORIGINAL uncertainty -- the reference design,
                    i.e. the prior of the very first batch -- is left, per parameter, at each
                    link of the chain -- separately for what the modeller narrowed by hand
                    between batches (the prior) and what the data pinned inside a batch (the
                    posterior).
  pca_chain         CONSTRAINT, read JOINTLY. entropy_chain measures each parameter on its own
                    axis, and a posterior that is a thin TILTED sheet -- every parameter still
                    spread over most of its range, only one COMBINATION of them allowed -- scores
                    as unconstrained there. That shape is not a corner case: it is what a sloppy
                    model's posterior looks like. This asks the same question of the ensemble's
                    covariance instead: how much of the reference design's spread survives along
                    each principal direction, and how many directions' worth of freedom is left.

Everything is measured on ONE frame shared by every batch. The chi^2 already are (the score
depends on the experiment alone), which is what makes the first two tables legitimate; the
entropies and the covariances are NOT -- each batch re-grids its parameters -- so entropy_chain
and pca_chain build the shared frame explicitly instead of comparing each batch's own
normalisation.
"""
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
    """The top-p% chi^2 of one batch on one observable, ascending. Ranked within the batch: this
    is a question about each design's own best region, not about a shared cut."""
    d = view.scores[f"d_{channel}"].to_numpy(float)
    d = d[np.isfinite(d)]
    return np.sort(d)[:top_k(p_percent, d.size)]


def top_p_table(views: Sequence[BatchView], channels: Sequence[str], p_percent: float
                ) -> pd.DataFrame:
    """One row per (batch, observable): centre and dispersion of the top-p% chi^2.

    Both centres are reported and neither is preferred here. The top-p% of a chi^2 ranking is a
    left-truncated, right-skewed slice, so its mean sits above its median by construction and a
    single tail fit moves the mean and not the median; the figures read the median and the mean
    is written next to it so the difference is visible rather than hidden by the choice.

    Dispersion likewise comes in a robust form (IQR, MAD) and a plain one (sd). `*_thr` columns
    divide by that observable's own acceptance threshold, which is what lets four unrelated chi^2
    scales share one axis: 1.0 is "at the edge of acceptable" for every one of them.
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
                # dispersion RELATIVE to the centre: the one dispersion number that can be read
                # across observables without dividing by anything experiment-specific
                "iqr_over_median": float((q75 - q25) / q50) if q50 > 0 else np.nan,
                "frac_top_accepted": float(np.mean(vals <= thr)) if np.isfinite(thr) else np.nan,
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# yield: how much of each design is acceptable
# --------------------------------------------------------------------------- #

def acceptance_table(views: Sequence[BatchView], channels: Sequence[str]) -> pd.DataFrame:
    """Per (batch, set): how many theta the design produced below the acceptance threshold, and
    what share of the design that is.

    Counted here from the score tables rather than copied out of each batch's run_manifest, for
    one reason: the count must be over the sims THIS module actually compares (the inner join of
    the channels every batch scored), so the denominator of the share and the population of the
    swarm are the same set of simulations.

    `all` is the CONJUNCTION -- every observable below its own threshold -- which is the strict
    reading, the one jointfit calls in_each_all. The summed-chi^2 region is more permissive
    (4C 2h and 4C 4h are the same assay twice, so their dof over-count) and is reported beside it
    as `all (summed)` rather than instead of it.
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
    log10 first for the rate parameters (the scale they are sampled on, per utils.LOG_PARAMS).

    The union and not the first batch's range, because the chain does not only narrow: X3 extends
    r_dloop to 2.0 where X1 stopped at 1.2. Framed on X1 alone those sims would fall outside the
    axis and the batch that explored FURTHER would score as constrained.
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
    """Median entropy of n draws from the REFERENCE design, at this n and this binning: what an
    unconstrained parameter scores here. Everything below is divided by it, because the plug-in
    entropy is biased down by roughly (n_bins-1)/2n -- at n=107 an untouched parameter already
    scores ~0.93 on 12 bins, so the raw number alone would report the sample size as constraint.

    Drawn all at once and counted with a single offset bincount: 400 nulls x 15 parameters x 6
    samples is 36 000 entropies, and the loop version of that is the slow part of the module.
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
    (d_all) -- a constant-SELECTIVITY alternative to `view.accepted[set]`.

    Why this exists: `view.accepted[set]` is theta clearing a FIXED statistical bar
    (chi2_{n,0.95}). What fraction of a design clears a fixed bar is not fixed -- it drifts with
    how well-centered the design already is (1% at a first, wide batch; 30%+ once earlier batches
    have narrowed it). Once most of a design passes, "did theta clear the bar" stops discriminating
    even where the data still prefer specific values among the passers -- entropy_chain's
    threshold-based posterior can then read as "no longer learning" for a parameter the top
    fits still clearly prefer. Ranking every batch at the SAME percentage keeps the selectivity
    constant instead, so entropy_chain(..., posterior_sample=lambda v: top_p_sample(v, p)) measures
    constraint at comparable depth across batches whose acceptance rate has itself moved.
    """
    if f"d_{JOINT}" not in view.scores.columns:
        return None
    merged = view.scores[["uid", f"d_{JOINT}"]].merge(view.design, on="uid", how="inner")
    return merged.nsmallest(top_k(p_percent, len(merged)), f"d_{JOINT}")


def entropy_chain(views: Sequence[BatchView], cfg, *, params: Optional[Sequence[str]] = None,
                  posterior_sample=None, posterior_label: str = "posterior") -> pd.DataFrame:
    """The constraint chain, one row per (batch, stage, parameter).

    Two stages per batch, and keeping them apart is the point:

      prior      the theta the batch actually RAN (completed_datasets.tsv). Between batches this
                 is what the modeller narrowed by hand in the YAML, so `remaining` here is how
                 much of the reference design's range the design still covers -- a parameter
                 frozen to one value in a later batch lands at 0 because the chain decided it,
                 not because the data did.
      posterior  by default, the accepted set inside that batch (accepted_<set>_<donor>.tsv).
                 `remaining` here is what the DATA removed on top of the prior, at that link.
                 Pass `posterior_sample` (see `top_p_sample`) to measure this link at a different,
                 constant selectivity instead of the batch-drifting acceptance threshold; give it
                 a `posterior_label` so the two are not read as the same statistic.

    `remaining` = H(sample) / H(same n drawn from the reference design), on the shared frame. 1 =
    as free as the original design was at this sample size, 0 = pinned to one bin of it.
    `removed` is 1 - remaining, clipped at 0: a sample MORE spread than the null is noise, not
    anti-evidence.

    The REFERENCE DESIGN is simply `views[0]`: the prior of the FIRST batch given on the command
    line, labelled B1 unless --labels overrides it -- the design nothing had yet been learned
    from, and the fixed yardstick the whole chain is read against. Its own prior row is 1 by
    construction, and it is written out so the figure has that reference line rather than
    assuming it.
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
    """The parameters a CROSS-BATCH covariance may be read on: the ones that VARY IN EVERY batch.

    Not a convenience -- the only set on which the question is well posed. This chain freezes 9 of
    its 17 parameters after the first batch, and a frozen parameter contributes an exactly zero
    row and column to every later covariance. Kept in, those 9 would hand batches 2+ nine
    eigenvalues of exactly 0 and the spectrum would read as a campaign that pinned nine directions
    -- when what happened is that the modeller deleted them from the problem in the YAML. That is
    the same prior/posterior confusion entropy_chain keeps apart by splitting its two stages, and
    here it cannot be split: a direction is a mixture of parameters, so one frozen parameter
    contaminates every direction it appears in rather than one row of the table.

    The parameters left out are named by the caller in the log, not dropped silently.
    """
    return [p for p in views[0].changing if all(p in v.changing for v in views)]


def _matrix(df: pd.DataFrame, params: Sequence[str], frame: Dict[str, dict]) -> np.ndarray:
    """A sample as rows in the shared unit cube -- the same [0,1] frame, and the same log10 for the
    rate parameters, that entropy_chain bins on. One definition of parameter space per module."""
    return np.column_stack([_unit(df[p].to_numpy(float), p, frame) for p in params])


def _ordered_eigh(Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Covariance eigendecomposition, ASCENDING: direction 1 is the STIFFEST (smallest variance =
    most constrained), matching sensitivity.sloppy_spectrum so a cross-batch spectrum and a
    single-batch one are read the same way round.

    Signs are fixed by making each eigenvector's largest-|loading| component positive. An
    eigenvector is only defined up to sign, and without a convention the loadings of the same
    physical direction flip colour between two batches for no reason at all.
    """
    w, V = np.linalg.eigh(np.cov(Z, rowvar=False))
    o = np.argsort(w)
    w, V = np.clip(w[o], 0.0, None), V[:, o]
    V = V * np.where(V[np.abs(V).argmax(axis=0), np.arange(V.shape[1])] < 0, -1.0, 1.0)
    return w, V


def _null_spectrum(Zref: np.ndarray, n: int, n_null: int, rng) -> np.ndarray:
    """Median ordered eigenspectrum of n rows drawn from the REFERENCE design: what an
    unconstrained ensemble scores HERE, at THIS sample size.

    The same correction, and for the same reason, as _null_entropy. A covariance estimated from n
    rows in d dimensions has its smallest eigenvalues biased DOWN and its largest biased UP by
    roughly sqrt(d/n) even when the underlying cloud is perfectly isotropic (Marchenko-Pastur), so
    a posterior of 413 sims would score as stiffer than one of 4 587 with nothing else different.
    Every eigenvalue below is divided by what the same n drawn from the reference design scores.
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
    bootstrap counterpart, and the |cos| two random directions in d dimensions would average.

    Copied in spirit from sensitivity.sloppy_spectrum because the caveat is the same one: an
    eigenVALUE can be measured precisely while its eigenVECTOR is free to rotate. Two directions
    with nearly tied variances span a subspace any rotation of which fits equally well, so the
    loadings printed for them are one arbitrary choice among infinitely many. Nothing downstream
    may draw loadings for a direction this flags unidentified.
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
    """The constraint chain read JOINTLY: (spectrum, loadings), one row per (batch, stage,
    direction) and per (batch, stage, direction, parameter).

    Same two stages, same reference, same shared frame as entropy_chain -- and deliberately so,
    because the two are meant to be read against each other. What changes is the object measured:
    entropy_chain projects the ensemble onto each parameter AXIS in turn, this one onto the
    principal directions of the ensemble itself. A posterior shaped like a thin tilted sheet --
    every marginal still wide, one combination pinned -- is invisible to the first and is the
    whole finding of the second.

    `ratio` = (variance along direction k) / (what n draws from the REFERENCE DESIGN score along
    their own k-th direction, same frame, same n). 1 = that direction is as free as the original
    design was; below 1 = the campaign removed spread there. `remaining` is that ratio clipped to
    [0,1]: a direction MORE spread than the reference is noise, not anti-evidence -- exactly the
    convention entropy_chain's `removed` already uses.

    Two per-batch scalars are carried on every row of the batch, so the table is readable without
    re-deriving them:

      d_free        sum of `remaining` over directions -- how many directions' WORTH of the
                    reference design's freedom is left. It runs from d (nothing learned) down to 0
                    (a single point), and unlike "count the directions below a cut" it needs no
                    threshold to be chosen.
      log10_volume  half the summed log10 of `remaining` = the log10 ratio of ellipsoid VOLUMES,
                    posterior to reference. d_free says how many directions survive, this says how
                    much of the original parameter space does; a chain that halves eight directions
                    and one that pins four flat give very different answers here and nearly the
                    same d_free.

    A batch whose sample is smaller than d + 2 has no estimable covariance at all and is skipped
    with a warning rather than given a rank-deficient spectrum.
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
    """Every batch's `stage` sample in ONE fixed plane: the two stiffest directions of the LAST
    link, centred on the REFERENCE design's mean. One row per simulation, columns batch/d1/d2.

    One basis for all of them, taken from the END of the chain, because the question the figure
    asks is where each link sat along the combinations the campaign FINISHED by pinning; each
    batch drawn in its own eigenbasis would put four different pairs of axes on one pair of axes.
    Read back out of the `loads` table rather than recomputed, so the plane drawn is provably the
    one the spectrum table describes.

    Centred on the reference design and not on each batch's own mean, because the campaign did two
    separable things -- it NARROWED the allowed region and it MOVED it -- and a per-batch centring
    subtracts the second one away. Here distance from the origin is how far a link travelled from
    the design the campaign started with, and spread is what is left of that design's freedom in
    this plane. entropy_chain reports one number per parameter and cannot tell the two apart at
    all; prior_narrowing can, but only one axis at a time.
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
    from -- including the two things that differ between these batches and could bite:
    n_cells (a second-order term in sigma) and the number of varying parameters."""
    rows = []
    for i, v in enumerate(views):
        rows.append({"order": i, "batch": v.label, "path": str(v.path), "donor": v.donor,
                     "n_sims": v.n_sims, "n_cells": v.n_cells, "seed_zero": v.seed_zero,
                     "n_varying_params": len(v.changing),
                     "varying_params": ",".join(v.changing),
                     "channels": ",".join(v.channels),
                     **{f"threshold_{c}": v.thresholds.get(c, np.nan) for c in channels}})
    return pd.DataFrame(rows)
