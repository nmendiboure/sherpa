from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import sherpa.classic.utils as utils
from sherpa.classic.analysis.compare.load import JOINT, BatchView, log
from sherpa.classic.analysis.pipeline.sensitivity import to_unit_scale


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


def order_params(chain: pd.DataFrame, views: Sequence[BatchView], *,
                 stage: str = "posterior") -> List[str]:
    """Row order for the constraint figure: most constrained at the end of the chain first, so
    the reader meets the parameters the campaign actually pinned before the ones it did not.

    `stage` names the second link of the chain passed in -- `entropy_chain`'s `posterior_label`.
    A chain built at fixed selectivity labels it "top 5%", and looking for "posterior" there would
    silently fall through to the prior ordering rather than fail."""
    last = views[-1].label
    sub = chain[(chain["batch"] == last) & (chain["stage"] == stage)]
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


def frozen_mode(views: Sequence[BatchView]) -> str:
    """How the chain froze its parameters -- the one property of a campaign that decides how its
    joint (PCA / sloppy) figures may be drawn at all.

      none        every batch varies the same parameters. Nothing was frozen; the covariance space
                  is the same object at every link and there is nothing to adapt.
      block       every batch AFTER the reference varies the same set. The chain made one decision,
                  at its first link, and the surviving set is what every link since has explored --
                  so measuring all of them on that set loses nothing.
      staircase   the sets shrink down the chain, each nested in the one before. Now the surviving
                  set is only what the LAST link kept, and forcing every link onto it hides exactly
                  what a gentler chain was run to show: a middle link that still explored four more
                  parameters is drawn as though it had not. Each link is measured on its own set
                  instead, and the figures switch to axes that do not assume a fixed width.
      irregular   the sets change without nesting -- a parameter comes back after being frozen, or
                  two links disagree about which ones they explore. No single adaptation is right,
                  so this falls back to the intersection and says so.
    """
    sets = [set(v.changing) for v in views]
    if all(sv == sets[0] for sv in sets[1:]):
        return "none"
    if len(sets) > 2 and all(sv == sets[1] for sv in sets[2:]) and sets[1] < sets[0]:
        return "block"
    if len(sets) == 2 and sets[1] < sets[0]:
        return "block"
    if all(sets[i + 1] <= sets[i] for i in range(len(sets) - 1)):
        return "staircase"
    return "irregular"


def pca_params_by_batch(views: Sequence[BatchView]) -> Dict[str, List[str]]:
    """Per batch, the parameters IT varies that the reference design also varied -- in the
    reference's own order, so two links list their shared parameters the same way round.

    The per-link alternative to `pca_params`. A covariance still cannot be read across batches on
    a parameter one of them froze, but it does not have to be read across batches: each link's
    cloud has its own space, its own reference restricted to that space, and its own width. What
    the chain then loses is the right to compare direction 3 of one link with direction 3 of
    another -- so the figures drawn from this stop using the direction index as an axis.
    """
    ref = list(views[0].changing)
    return {v.label: [p for p in ref if p in v.changing] for v in views}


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
              params_by_batch: Optional[Dict[str, Sequence[str]]] = None,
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

    Both are sums over the d directions, so both run out of a maximum that IS d: they compare links
    of one chain and nothing else. Four per-direction companions ride alongside for the comparison
    they cannot make -- between chains that kept a different number of parameters:

      frac_free      d_free / d, the SHARE of the reference design's directions still free
      shrink_per_dim 10**(log10_volume/d): the geometric-mean linear narrowing per direction, the
                     one number to quote across chains (0.5 = as if every direction were halved)
      frac_eff_rank  effective rank / d, how round the cloud is in its own space -- the sloppiness
                     of the posterior itself, independent of the reference and of d
      sloppy_slope   decades of eigenvalue decay per DIRECTION, log10(condition)/(d-1): the
                     spacing of a sloppy spectrum, which a geometric fall leaves unchanged when d
                     does change. Not the slope on the normalised axis -- that one IS the whole
                     condition number and grows with d

    `narrowing_budget` goes one step further and prices the parameters this table cannot see at
    all -- the frozen ones -- so every link is read against the same reference space.

    `params_by_batch` (see `pca_params_by_batch`) measures each link on its OWN varying set instead
    of on one set shared by the whole chain. That is what a staircase needs and what a chain that
    froze everything at its first link does not: there the shared set already IS every link's own
    set. `n_params` then differs from row to row, so anything read off this table across links has
    to use `norm_rank`, `frac_free` and `shrink_per_dim` rather than the direction index, `d_free`
    and `log10_volume` -- the figures switch axes on exactly that condition.

    A batch with fewer sims than d + 2 has no estimable covariance and is skipped with a warning.
    """
    rng = np.random.default_rng(int(cfg.seed))
    # One space for the whole chain, or one per link. `params_by_batch` is what a staircase needs:
    # its middle links still explore parameters the last link froze, and forcing them onto the
    # chain-wide intersection draws them as if they did not. The frame is shared either way -- one
    # definition of parameter space per module -- so a direction measured in a 9-parameter link and
    # one measured in a 7-parameter link are still expressed in the same units.
    by_batch = {k: list(v) for k, v in (params_by_batch or {}).items()}
    base = list(params) if params is not None else pca_params(views)
    frame = common_frame(views, sorted({p for p in base} | {p for ps in by_batch.values()
                                                            for p in ps}))
    base = [p for p in base if p in frame]
    if by_batch:
        by_batch = {k: [p for p in ps if p in frame] for k, ps in by_batch.items()}
        if min((len(ps) for ps in by_batch.values()), default=0) < 2:
            thin = [k for k, ps in by_batch.items() if len(ps) < 2]
            log("WARN", "CMP", f"fewer than two parameters vary in {thin} -> no PCA for those")
    elif len(base) < 2:
        log("WARN", "CMP", "fewer than two parameters vary in every batch -> no cross-batch PCA")
        return pd.DataFrame(), pd.DataFrame()
    ref_design = views[0].design

    rows, loads = [], []
    for v in views:
        params_v = by_batch.get(v.label, base) if by_batch else base
        d = len(params_v)
        if d < 2:
            continue
        # The null is the reference design restricted to THIS link's space. Restricted, not
        # projected: the question each ratio answers is "how much of the freedom the reference
        # design had along this direction is left", and that freedom has to be read in the space
        # the direction lives in.
        Zref = _matrix(ref_design, params_v, frame)
        samples = [("prior", v.design)]
        acc = (posterior_sample(v) if posterior_sample is not None
               else v.accepted.get(cfg.posterior_set))
        if acc is None:
            log("WARN", v.label, f"no {posterior_label} sample for this batch -> that link missing")
        else:
            samples.append((posterior_label, acc))
        for stage, df in samples:
            if any(p not in df.columns for p in params_v):
                continue
            Z = _matrix(df, params_v, frame)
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
            # The same two scalars per DIRECTION rather than summed over them. d_free runs to d
            # and log10_volume is a sum of d terms, so both grow with how many parameters the
            # chain kept -- an eight-parameter chain and a nine-parameter one cannot be read on
            # one axis in those units, which is exactly the comparison a gentler narrowing is run
            # to support. Divided through, they can: `frac_free` is the share of the reference
            # design's directions still free, and `shrink_per_dim` the geometric-mean LINEAR
            # narrowing per direction (0.5 = every direction halved, whatever d).
            frac_free = d_free / d
            log10_vol_dim = log10_vol / d
            eff_rank, log10_cond = _spectrum_shape(w)
            for k in range(d):
                rows.append({"batch": v.label, "stage": stage, "n": n, "n_params": d,
                             "direction": k + 1,
                             # Rank rescaled to [0, 1]: (direction - 1) / (d - 1), stiffest at 0
                             # and sloppiest at 1. It pins the two ENDS of two spectra of
                             # different width to each other -- which is exactly what they have in
                             # common, the stiffest direction of a cloud and its sloppiest -- and
                             # spreads the rest evenly between them. Direction 3 of a 9-parameter
                             # link lands at 0.25 and direction 3 of a 7-parameter one at 0.33:
                             # the axis puts the two curves side by side, it does not claim they
                             # have a third direction in common. Anything read BETWEEN the ends is
                             # a shape, never a pairing.
                             "norm_rank": float(k / (d - 1)) if d > 1 else 0.0,
                             "eigenvalue": float(w[k]),
                             "null": float(w0[k]), "ratio": float(ratio[k]),
                             "remaining": float(rem[k]), "removed": float(1.0 - rem[k]),
                             "vec_stability_q05": float(q05[k]), "vec_random_cos": rand_cos,
                             "identified": bool(ident[k]), "d_free": d_free,
                             "log10_volume": log10_vol,
                             "frac_free": frac_free,
                             "log10_volume_per_dim": log10_vol_dim,
                             "shrink_per_dim": float(10.0 ** log10_vol_dim),
                             "eff_rank": eff_rank, "frac_eff_rank": eff_rank / d,
                             "log10_cond": log10_cond,
                             "sloppy_slope": float(log10_cond / (d - 1)) if d > 1 else np.nan})
                for pi, p in enumerate(params_v):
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
    # The last link's parameters. Under a chain that only ever freezes, that is the SMALLEST set
    # and every earlier link still varies all of it, so the plane is defined for every batch. A
    # chain that un-freezes a parameter would break that, and such a batch is skipped below rather
    # than projected onto an axis it has no value for.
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
        if any(p not in df.columns for p in params):
            log("WARN", v.label, f"{stage}: missing a parameter of {last}'s stiff plane -> left "
                                 f"out of that figure")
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
        rows.append({"order": i, "batch": v.label, "path": str(v.path),
                     "calibration": v.calib_name, "calib_path": str(v.calib), "donor": v.donor,
                     "n_sims": v.n_sims, "n_cells": v.n_cells, "seed_zero": v.seed_zero,
                     "n_varying_params": len(v.changing),
                     "varying_params": ",".join(v.changing),
                     "channels": ",".join(v.channels),
                     **{f"threshold_{c}": v.thresholds.get(c, np.nan) for c in channels}})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# the staircase itself: WHEN each parameter left the problem
# --------------------------------------------------------------------------- #

def frozen_ladder(views: Sequence[BatchView]) -> Dict[str, Optional[str]]:
    """For every parameter the REFERENCE design varied, the link at which it stopped varying --
    None if it varies in every batch of the chain.

    `pca_params` reports only the survivors, and two very different campaigns leave the same ones:
    a chain that freezes nine parameters in one step and a chain that freezes them three at a time
    over three steps intersect to the same eight or nine, with no trace of when the decision was
    taken. That difference IS the design of a gentler chain, so it is measured here rather than
    described in a caption -- and it is what the log and the budget below report instead of
    "frozen after the first batch", which is only true of the abrupt chain.
    """
    ref = views[0]
    ladder: Dict[str, Optional[str]] = {}
    for p in ref.changing:
        ladder[p] = next((v.label for v in views[1:] if p not in v.changing), None)
    return ladder


# --------------------------------------------------------------------------- #
# making two chains of different width comparable
# --------------------------------------------------------------------------- #

def _spectrum_shape(w: np.ndarray) -> Tuple[float, float]:
    """(effective rank, log10 condition number) of one eigenspectrum -- the two descriptors of its
    SHAPE, both free of how many directions it has.

    Everything else the spectrum table carries is a sum over directions and therefore grows with
    d: `d_free` runs to 8 in an eight-parameter chain and to 9 in a nine-parameter one, so the two
    cannot share an axis. These can. Effective rank is exp of the spectral entropy: d for a
    perfectly round cloud, 1 for a line, no threshold anywhere; divided by d it is the fraction of
    its own directions the cloud actually occupies.

    The condition number is the classical sloppiness measure, and by itself it is NOT free of d: a
    sloppy spectrum falls roughly geometrically, log10(lambda_k) ~ log10(lambda_1) - c*k, so the
    total range c*(d-1) grows with the number of directions on its own. What is intensive is c
    itself -- `sloppy_slope` = log10(condition) / (d-1), decades of decay per DIRECTION, the
    spacing sloppy-model spectra have always been compared on. On the normalised rank axis the
    same fall spans 0 to 1 whatever d, so the slope read off that axis is the total range again
    and grows with d; the axis is for laying spectra side by side, the slope for quoting them.
    """
    w = np.asarray(w, float)
    w = w[np.isfinite(w)]
    tot = float(w.sum())
    if w.size == 0 or tot <= 0:
        return float("nan"), float("nan")
    p = np.clip(w / tot, 1e-300, None)
    eff = float(np.exp(-(p * np.log(p)).sum()))
    lo = max(float(w.min()), tot * 1e-12)
    return eff, float(np.log10(float(w.max()) / lo))


def frozen_floor(views: Sequence[BatchView], *, params: Optional[Sequence[str]] = None
                 ) -> pd.DataFrame:
    """What FREEZING a parameter is worth, in the units the joint volume is measured in: per
    parameter of the reference design, log10 of the linear shrinkage the reference design could
    still have RESOLVED -- one step of its own grid out of the spread it drew from.

    A frozen parameter has zero width, so its literal volume ratio is -inf: it cannot enter a
    product with the measured terms, which is why `pca_params` drops it and why the module has so
    far been unable to say anything about the nine parameters X0 varied and X1 did not. Crediting
    it with the finest narrowing the reference design was able to SEE turns that infinity into a
    finite, stated lower bound. On a grid of L levels it comes to about -log10(L) decades, so
    freezing a 14-level parameter is worth -1.14 decades and freezing a 3-level one -0.45: the
    reader can tell a real claim from a nearly free one, which no count of frozen parameters can.

    It is a FLOOR and it is reported apart from what the data delivered, never folded into it.
    Freezing asserts an infinitely sharp posterior; this credits it only with what the campaign
    could have measured, which is the most a reviewer should be asked to grant.
    """
    ref = views[0]
    params = list(params) if params is not None else list(ref.changing)
    frame = common_frame(views, params)
    rows = []
    for p in params:
        if p not in frame or p not in ref.design.columns:
            continue
        u = _unit(ref.design[p].to_numpy(float), p, frame)
        levels = np.unique(u[np.isfinite(u)])
        if levels.size < 2:
            continue
        sd = float(np.std(u, ddof=0))
        step = float(np.median(np.diff(levels)))     # one level of the reference grid, on the frame
        if sd <= 0 or step <= 0:
            continue
        rem = float(np.clip((step ** 2 / 12.0) / (sd ** 2), 0.0, 1.0))
        rows.append({"param": p, "n_levels_ref": int(levels.size), "sd_ref": sd,
                     "step_ref": step, "remaining_floor": rem,
                     "log10_shrink_floor": float(0.5 * np.log10(max(rem, 1e-300)))})
    return pd.DataFrame(rows)


def _marginal_shrink(views: Sequence[BatchView], params: Sequence[str], cfg, *,
                     posterior_sample=None) -> Dict[str, Tuple[float, float]]:
    """Per batch, the log10 spread its design and its posterior have along `params`, relative to
    the reference design's -- summed over the parameters, one (range, data) pair per batch label.

    These are the parameters a link still varies that are nevertheless OUTSIDE the chain's shared
    subspace, because some LATER link froze them. They fall between the two terms of the budget:
    not frozen (this link still explores them) and not in the joint block either (no cross-batch
    covariance exists there). Left out, the budget would silently under-count exactly the links a
    gentle staircase exists to describe -- X1300 varies thirteen parameters and the shared block
    holds nine, so four of its narrowings would go unpriced.

    Marginal rather than joint, which on a product design is the same number: the reference's
    off-diagonal correlations are under half a percent (see `_block_residual`), so the determinant
    over these parameters is their variances multiplied.
    """
    params = [p for p in params]
    if not params:
        return {}
    frame = common_frame(views, params)
    params = [p for p in params if p in frame]
    ref = views[0]
    sd_ref = {p: float(np.std(_unit(ref.design[p].to_numpy(float), p, frame))) for p in params}
    out: Dict[str, Tuple[float, float]] = {}
    for v in views:
        acc = (posterior_sample(v) if posterior_sample is not None
               else v.accepted.get(cfg.posterior_set))
        rng_term, data_term = 0.0, 0.0
        for p in params:
            if p not in v.design.columns or not sd_ref.get(p):
                continue
            sd_pri = float(np.std(_unit(v.design[p].to_numpy(float), p, frame)))
            # Clipped at 0 for the same reason `remaining` is clipped at 1: a link whose range is
            # WIDER than the reference's explored further, it did not gain information, and
            # crediting it with negative narrowing would let one widened parameter cancel another's
            # real collapse inside the sum.
            rng_term += min(0.0, float(np.log10(max(sd_pri, 1e-12) / sd_ref[p])))
            if acc is not None and p in acc.columns and len(acc) > 1 and sd_pri > 0:
                sd_post = float(np.std(_unit(acc[p].to_numpy(float), p, frame)))
                data_term += min(0.0, float(np.log10(max(sd_post, 1e-12) / sd_pri)))
        out[v.label] = (rng_term, data_term)
    return out


def narrowing_budget(views: Sequence[BatchView], spec: pd.DataFrame, cfg, *,
                     explored: Optional[Sequence[str]] = None,
                     explored_by_batch: Optional[Dict[str, Sequence[str]]] = None,
                     posterior_sample=None, prior_stage: str = "prior",
                     data_stage: str = "posterior") -> pd.DataFrame:
    """The whole campaign priced in ONE currency: decades of log10 volume removed from the
    REFERENCE design's full parameter space, split by who removed them.

    This is the table that makes two chains of different width comparable, and it does it by
    changing the denominator rather than by rescaling anything. `pca_chain` measures a chain of
    eight parameters against an eight-dimensional reference and a chain of nine against a
    nine-dimensional one -- two different yardsticks, and `d_free` and `log10_volume` are sums over
    them, so neither number crosses between chains. Here every chain is measured against the SAME
    space: the d_ref parameters the reference design varied (17 here), whichever ones a given link
    happens to still be exploring. A parameter a link froze is not dropped, it contributes its
    `frozen_floor`; a parameter it narrowed contributes its share of the joint prior collapse; what
    the data did contributes the rest.

    That the three add up is not an assumption. A frozen parameter has an exactly zero row and
    column in the batch's covariance, so the full-space determinant factorises into the explored
    block times the frozen one, exactly; and the reference design being a near-product QMC design
    (off-diagonal correlations under 0.5% here), its own determinant factorises the same way to
    four decimals. `ref_block_residual` reports that check per row rather than asserting it.

    Every one of the d_ref parameters lands in exactly one of three groups, and the row says so:
    FROZEN here (priced at the floor), inside the chain's shared block (measured jointly), or
    still varying but outside that block because a LATER link froze it (measured marginally, which
    on a product design is the same thing -- `_marginal_shrink`). Without the third group a
    staircase chain's middle links are under-counted by exactly the parameters that make them a
    staircase, so `n_explored + n_frozen + n_marginal` is checked to be d_ref.

    Columns, per batch, at `data_stage`:

      log10_decree_frozen   the parameters this link removed from the problem, at the floor above
      log10_decree_range    what the YAML narrowed among those it kept: the joint `prior` collapse
                            over the shared block, plus the marginal one over the third group
      log10_data            what the data removed inside the batch, on top of its own prior
      log10_total           the three summed: the link's whole distance from the reference design
      log10_total_per_param and 10** of it, `shrink_per_param` -- the geometric-mean LINEAR
                            narrowing per reference parameter. Intensive, so a five-link chain of
                            eight parameters and a three-link chain of nine read on one axis. This
                            is the number to quote.
      free_directions_total `d_free` over the full reference space: the explored block's, plus zero
                            per frozen parameter. Out of d_ref, not out of d.
    """
    if not len(spec):
        return pd.DataFrame()
    ref = views[0]
    ref_params = list(ref.changing)
    explored = list(explored) if explored is not None else pca_params(views)
    by_batch = {k: list(v) for k, v in (explored_by_batch or {}).items()}
    floors = frozen_floor(views, params=ref_params).set_index("param")
    ladder = frozen_ladder(views)
    d_ref = len(ref_params)
    residual = _block_residual(views, ref_params, explored)

    rows = []
    for v in views:
        g_data = spec[(spec["batch"] == v.label) & (spec["stage"] == data_stage)]
        g_pri = spec[(spec["batch"] == v.label) & (spec["stage"] == prior_stage)]
        if not len(g_data) or not len(g_pri):
            continue
        frozen = [p for p in ref_params if p not in v.changing]
        known = [p for p in frozen if p in floors.index]
        # The third group: this link still varies it, but it is outside the block the covariance
        # was read on -- because a LATER link froze it and the block is the chain's intersection.
        # Left out, a staircase's middle links lose exactly the narrowings that make them a
        # staircase. Measured on this link's own set (`explored_by_batch`) the group is empty by
        # construction, since explored + frozen is then the whole reference set.
        block = by_batch.get(v.label, explored)
        still = [p for p in ref_params if p in v.changing and p not in set(block)]
        decree_frozen = float(floors.loc[known, "log10_shrink_floor"].sum()) if known else 0.0
        # Recomputed on this link's own still-varying subset rather than subtracted from a
        # chain-wide pass: the floor and the marginal spread are two different accountings of the
        # same parameter, and charging both would double-count what a link froze.
        rng_other, data_other = _marginal_shrink(views, still, cfg,
                                                 posterior_sample=posterior_sample
                                                 ).get(v.label, (0.0, 0.0)) if still else (0.0, 0.0)
        decree_range = float(g_pri["log10_volume"].iloc[0]) + rng_other
        # Not clipped at 0: a posterior volume ABOVE its own prior's would be a real warning (the
        # accepted set spread wider than the design it came from), and hiding it behind a clip is
        # how that goes unnoticed. It cannot happen by more than the null's own scatter.
        data = float(g_data["log10_volume"].iloc[0]) - float(g_pri["log10_volume"].iloc[0]) \
            + data_other
        total = decree_frozen + decree_range + data
        n_explored = int(g_data["n_params"].iloc[0])
        if n_explored + len(frozen) + len(still) != d_ref:
            log("WARN", v.label, f"budget covers {n_explored + len(frozen) + len(still)} of the "
                                 f"reference design's {d_ref} parameters: the split is not a "
                                 f"partition and the total is an under-estimate")
        rows.append({
            "batch": v.label, "stage": data_stage,
            "d_ref": d_ref, "n_explored": n_explored,
            "n_frozen": len(frozen), "n_frozen_priced": len(known), "n_marginal": len(still),
            "frozen_params": ",".join(frozen),
            "frozen_here": ",".join(p for p in frozen if ladder.get(p) == v.label),
            "marginal_params": ",".join(still),
            "log10_decree_frozen": decree_frozen, "log10_decree_range": decree_range,
            "log10_decree_range_marginal": rng_other, "log10_data_marginal": data_other,
            "log10_data": data, "log10_total": total,
            "log10_total_per_param": total / d_ref,
            "shrink_per_param": float(10.0 ** (total / d_ref)),
            "free_directions_total": float(g_data["d_free"].iloc[0]),
            "frac_free_total": float(g_data["d_free"].iloc[0]) / d_ref,
            "frac_free_explored": float(g_data["frac_free"].iloc[0]),
            "eff_rank": float(g_data["eff_rank"].iloc[0]),
            "frac_eff_rank": float(g_data["frac_eff_rank"].iloc[0]),
            "sloppy_slope": float(g_data["sloppy_slope"].iloc[0]),
            "ref_block_residual": residual,
        })
    return pd.DataFrame(rows)


def _block_residual(views: Sequence[BatchView], ref_params: Sequence[str],
                    explored: Sequence[str]) -> float:
    """log10 det of the reference covariance over `ref_params`, minus the same split into the
    explored block and its complement. Zero when the reference design is a product design, which
    is what lets `narrowing_budget` add its three terms; measured rather than assumed."""
    frame = common_frame(views, ref_params)
    cols = [p for p in ref_params if p in frame]
    E = [p for p in explored if p in cols]
    F = [p for p in cols if p not in set(E)]
    if not E or not F:
        return 0.0
    Z = _matrix(views[0].design, cols, frame)
    C = np.cov(Z, rowvar=False)
    idx = {p: i for i, p in enumerate(cols)}
    iE = [idx[p] for p in E]
    iF = [idx[p] for p in F]
    ld = lambda M: float(np.linalg.slogdet(M)[1] / np.log(10.0))
    return ld(C) - (ld(C[np.ix_(iE, iE)]) + ld(C[np.ix_(iF, iF)]))
