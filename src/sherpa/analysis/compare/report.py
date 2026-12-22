"""`sherpa compare`: tables, figures and compare_manifest.json. run, at the end, does it all from what
`sherpa calibrate` wrote; nothing is scored again.

The batches are compared in the order given. The first is the reference, X0: the design nothing had
been learned from yet, and every entropy is read against it.

    chi2_top_p_swarm              the best p % of each batch, per observable, in units of its threshold
    joint_chi2_top_p              the same on the sum over the four observables
    chi2_distribution_full_design the whole design, not its best p %
    acceptance_yield              share of each design that is acceptable
    constraint_chain              what is left of the uncertainty on each parameter at each link:
                                  what the yaml narrowed, what the data pinned
    constraint_chain_top_p        the same, with the best p % instead of the accepted sets
    constraint_by_acceptance_set  which observable constrains each parameter
    prior_narrowing               the ranges each yaml drew from
    narrowing_budget              how much of the narrowing was decided, how much measured
    pca_spectrum_chain            what is left along each principal direction (_prior: in the design).
                                  Every parameter can look free while a combination of them is pinned
    pca_free_directions           the same as one number per batch
    pca_loadings_chain            which combination each link pinned
    pca_stiff_plane_chain         the best fits in one plane: the narrowing and the move
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd

from sherpa.analysis.compare import figures as F
from sherpa.analysis.compare import metrics as M
from sherpa.analysis.compare.load import common_channels, load_all, log


def _write(df: pd.DataFrame, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False, float_format="%.6g")
    return path.name


def _with_set(cfg, tag: str):
    """A copy of the config pointed at another acceptance set (CompareConfig is frozen)."""
    import dataclasses
    return dataclasses.replace(cfg, posterior_set=tag)


def _accepted_set(cfg, views, channels) -> str:
    """The set asked for. A calibration on DLC alone, or on DLC and DLE, has no set `all`: it is
    `dlc`, or `dlc+dle`."""
    shared = [tag for tag in views[0].accepted if all(tag in v.accepted for v in views)]
    wanted, every_curve = cfg.posterior_set, "+".join(channels)
    if wanted == M.JOINT and wanted not in shared and every_curve in shared:
        return every_curve
    if wanted not in shared:
        raise ValueError(f"--set {wanted}: not in every calibration. They share {', '.join(shared) or 'none'}")
    return wanted


def _pca_headline(spec: pd.DataFrame, stage: str, params: List[str]) -> Dict:
    """The two cross-batch PCA scalars per batch, quotable without re-reading a TSV: how many
    directions' worth of the reference design's freedom each link still has, and how much of its
    VOLUME. The second is the one that moves when a campaign halves many directions instead of
    pinning a few, and the pair is what makes "the chain converged" a measured claim."""
    sub = spec[spec["stage"] == stage].drop_duplicates("batch")
    return {"at": f"{stage} of each design", "n_params": len(params), "params": list(params),
            "free_directions": {str(r.batch): round(float(r.d_free), 3)
                                for r in sub.itertuples(index=False)},
            "log10_volume_ratio": {str(r.batch): round(float(r.log10_volume), 3)
                                   for r in sub.itertuples(index=False)}}


def _budget_headline(budget: pd.DataFrame) -> Dict:
    """The narrowing budget as the three numbers worth quoting, per link.

    `shrink_per_param` is the one to put in a sentence: the geometric-mean linear narrowing per
    parameter of the reference design. It is intensive -- it does not grow with how many
    parameters a chain kept -- so it is the only figure here that means the same thing in a
    five-link chain of eight parameters and a three-link chain of nine. `decades_decided` and
    `decades_measured` are its two halves, and the pair is the answer to "how much of this
    convergence did you assume?"."""
    return {"at": str(budget["stage"].iloc[0]), "d_ref": int(budget["d_ref"].iloc[0]),
            "shrink_per_param": {str(r.batch): round(float(r.shrink_per_param), 3)
                                 for r in budget.itertuples(index=False)},
            "decades_decided": {str(r.batch): round(-float(r.log10_decree_frozen
                                                          + r.log10_decree_range), 3)
                                for r in budget.itertuples(index=False)},
            "decades_measured": {str(r.batch): round(-float(r.log10_data), 3)
                                 for r in budget.itertuples(index=False)},
            "n_frozen": {str(r.batch): int(r.n_frozen) for r in budget.itertuples(index=False)},
            "free_directions_of_d_ref": {str(r.batch): round(float(r.free_directions_total), 3)
                                         for r in budget.itertuples(index=False)}}


def run(cfg) -> Dict:
    """Compare the batches described by `cfg`. Returns the manifest it wrote."""
    t0 = time.time()
    out = cfg.output_dir()
    out.mkdir(parents=True, exist_ok=True)

    views = load_all(cfg)
    if len(views) < 2:
        raise ValueError("comparing needs at least two calibrations (-c <calib dir> -c <calib dir> ...)")
    channels = common_channels(views)
    cfg = _with_set(cfg, _accepted_set(cfg, views, channels))
    if len(channels) < 4:
        log("INFO", "CMP", "the figures on the summed chi^2 (joint_*, *_top_p, pca_*, narrowing_budget) need "
                           "DLC, DLE, 4C 2 h and 4C 4 h in every calibration: not drawn")
    log("INFO", "CMP", f"{len(views)} batches · observables {channels} · "
                       f"p_point={cfg.p_point:g}% · posterior set '{cfg.posterior_set}' · out={out}")

    # --- tables ---------------------------------------------------------------
    top_p = M.top_p_table(views, channels, cfg.p_point)
    acc = M.acceptance_table(views, channels)
    chain = M.entropy_chain(views, cfg)
    params = M.order_params(chain, views)
    top_joint = M.top_p_table(views, [M.JOINT], cfg.p_point) \
        if all(f"d_{M.JOINT}" in v.scores.columns for v in views) else pd.DataFrame()

    # The last batch's posterior link, read again below for the headline: how much of the
    # reference design's uncertainty is left once the chain's last data has spoken.
    last = views[-1].label
    last_post = chain[(chain["batch"] == last) & (chain["stage"] == "posterior")]

    # The SAME constraint chain, but with the second stage re-measured at FIXED selectivity (the
    # batch's own top p%) rather than the chi2_95% acceptance line. The two are not redundant: the
    # acceptance line's own selectivity drifts as a campaign narrows (1% of a first, wide batch,
    # 30%+ once earlier batches have already centred it), so late in the chain it can stop
    # discriminating a parameter the best fits still clearly prefer -- see metrics.top_p_sample.
    p_label = f"top {cfg.p_point:g}%"
    chain_top_p = (M.entropy_chain(views, cfg, params=params,
                                   posterior_sample=lambda v: M.top_p_sample(v, cfg.p_point),
                                   posterior_label=p_label)
                   if all(f"d_{M.JOINT}" in v.scores.columns for v in views) else pd.DataFrame())

    # The SAME constraint read jointly. Measured at the top p%, not at the acceptance cut, and for
    # the same reason chain_top_p exists -- more sharply here: a covariance is a shape, and reading
    # 2% of one design against 25% of another compares two different depths of the same cloud.
    #
    # WHICH parameters it is read on depends on how the chain froze them, and that is the one
    # decision this module cannot take blind (metrics.frozen_mode):
    #
    #   block      every link after the reference varies the same set. That set IS each link's own
    #              space, so one shared space costs nothing and buys a fixed direction index.
    #   staircase  the sets shrink link by link. The shared space is only what the LAST link kept,
    #              and drawing a middle link in it hides the parameters it was still exploring --
    #              in this chain, four of them for two whole links. Each link gets its own space.
    #
    # `cfg.pca_space` forces either ("shared"/"per-link"); "auto" reads the mode off the designs.
    ladder = M.frozen_ladder(views)
    mode = M.frozen_mode(views)
    per_link = (cfg.pca_space == "per-link"
                or (cfg.pca_space == "auto" and mode == "staircase"))
    pca_params = M.pca_params(views)
    by_batch = M.pca_params_by_batch(views) if per_link else None
    left_out = [p for p in views[0].changing if p not in pca_params]
    widths = ("/".join(str(len(by_batch[v.label])) for v in views) if per_link
              else str(len(pca_params)))
    log("INFO", "CMP", f"freezing is '{mode}' -> joint (PCA/sloppy) figures on "
                       f"{'each link its own' if per_link else 'one shared'} space, "
                       f"{widths} parameters")
    if left_out:
        # Named with the link that froze each one, not lumped as "frozen after the first batch":
        # that phrasing is only true of a chain that narrows in one step. The staircase itself goes
        # in the log, in the manifest, and in narrowing_budget.
        log("INFO", "CMP", "frozen at: "
                           + ", ".join(f"{p} @{ladder.get(p) or '?'}" for p in left_out))
    if mode == "irregular":
        log("WARN", "CMP", "the varying sets are not nested (a parameter varies again after being "
                           "frozen, or two links disagree): falling back to the shared space")
    pca_spec, pca_loads = (M.pca_chain(views, cfg, params=pca_params, params_by_batch=by_batch,
                                       posterior_sample=lambda v: M.top_p_sample(v, cfg.p_point),
                                       posterior_label=p_label)
                           if len(chain_top_p) else (pd.DataFrame(), pd.DataFrame()))
    plane = (M.stiff_plane_table(views, pca_loads, cfg, stage=p_label,
                                 posterior_sample=lambda v: M.top_p_sample(v, cfg.p_point))
             if len(pca_loads) else pd.DataFrame())

    # The same narrowing, priced over the REFERENCE design's whole parameter set instead of over
    # whatever subspace the covariance could be read on. Both spaces above are chosen by the
    # chain's own freezing decisions, so neither can say what freezing a parameter was worth --
    # this can, in decades of joint volume against one fixed denominator, the reference design's
    # complete parameter set (metrics.narrowing_budget).
    budget = (M.narrowing_budget(views, pca_spec, cfg, explored=pca_params,
                                 explored_by_batch=by_batch,
                                 posterior_sample=lambda v: M.top_p_sample(v, cfg.p_point),
                                 data_stage=p_label)
              if len(pca_spec) else pd.DataFrame())

    written = [_write(M.batches_table(views, channels), out / "batches.tsv"),
               _write(top_p, out / "chi2_top_p.tsv"),
               _write(acc, out / "acceptance.tsv"),
               _write(chain, out / "entropy_chain.tsv")]
    if len(top_joint):
        written.append(_write(top_joint, out / "chi2_top_p_joint.tsv"))
    if len(chain_top_p):
        written.append(_write(chain_top_p, out / "entropy_chain_top_p.tsv"))
    if len(pca_spec):
        written.append(_write(pca_spec, out / "pca_spectrum.tsv"))
        written.append(_write(pca_loads, out / "pca_loadings.tsv"))
    if len(budget):
        written.append(_write(budget, out / "narrowing_budget.tsv"))
        written.append(_write(M.frozen_floor(views), out / "frozen_floor.tsv"))

    # Every acceptance set the batches have in common -- the entropy chain re-measured per set,
    # which is what constraint_by_acceptance_set draws.
    shared_sets = set(views[0].accepted)
    for v in views[1:]:
        shared_sets &= set(v.accepted)
    by_set: Dict[str, pd.DataFrame] = {}
    for tag in [t for t in ("dlc", "dle", "4c2h", "4c4h", "dlc+dle", "all") if t in shared_sets]:
        by_set[tag] = M.entropy_chain(views, _with_set(cfg, tag), params=params)
    if by_set:
        written.append(_write(pd.concat([d.assign(set=t) for t, d in by_set.items()],
                                        ignore_index=True), out / "entropy_by_set.tsv"))

    # --- figures --------------------------------------------------------------
    # Eight standalone files in one folder, in reading order. No sheet, no panel letters: the
    # composition is done by hand, in the manuscript.
    made: List[Path] = []
    made += F.chi2_top_p_swarm(views, channels, cfg, out)
    made += F.acceptance_yield(views, channels, acc, out)
    made += F.constraint_chain(views, chain, params, out)
    made += F.joint_chi2_top_p(views, cfg, out)
    made += F.chi2_distribution_full_design(views, channels, out)
    made += F.prior_narrowing(views, chain, params, out)
    made += F.constraint_by_acceptance_set(views, by_set, params, out)
    if len(chain_top_p):
        made += F.constraint_chain(views, chain_top_p, params, out,
                                   name="constraint_chain_top_p", posterior_stage=p_label,
                                   posterior_legend=p_label)
    if len(budget):
        made += F.narrowing_budget(views, budget, out)
    if len(pca_spec):
        made += F.pca_spectrum_chain(views, pca_spec, out, stage=p_label)
        made += F.pca_free_directions(views, pca_spec, out, stage=p_label)
        # No explicit parameter list: the figure takes the union over the links, which is the
        # shared set when the chain froze in one block and the FIRST link's set when it froze
        # gradually -- there, pinning it to the shared set would delete from the figure every
        # column the early links were still measuring.
        made += F.pca_loadings_chain(views, pca_loads, out, stage=p_label)
        made += F.pca_stiff_plane_chain(views, plane, cfg, out)
        # The prior half of the same split: how much of the joint collapse the modeller had
        # already made in the YAML, before the batch produced a single simulation.
        made += F.pca_spectrum_chain(views, pca_spec, out, stage="prior",
                                     name="pca_spectrum_chain_prior")

    # The headline, next to the run that produced it: the two numbers the whole module exists to
    # give, so they can be quoted without re-reading a TSV -- how much closer to the data the
    # best p% got, and how much of the reference design's uncertainty the chain has removed by
    # its last posterior. The reference design is views[0] -- the first batch given on the
    # command line, i.e. reference_batch below.
    end = last_post
    headline = {
        "median_chi2_over_threshold": {
            ch: {v.label: float(top_p[(top_p["batch"] == v.label)
                                      & (top_p["channel"] == ch)]["median_thr"].iloc[0])
                 for v in views} for ch in channels},
        "frac_accepted_all_observables": {
            v.label: float(acc[(acc["batch"] == v.label) & (acc["set"] == M.JOINT)]
                           ["frac_accept"].iloc[0]) for v in views} if len(channels) > 1 else {},
        "uncertainty_removed_from_reference": {
            "at": f"{last} posterior ({cfg.posterior_set})",
            "mean_over_params": float(end["removed"].mean(skipna=True)) if len(end) else None,
            "per_param": {str(r.param): (None if pd.isna(r.removed) else float(r.removed))
                          for r in end.itertuples(index=False)},
        },
        # The same convergence read JOINTLY rather than parameter by parameter -- the number the
        # marginal one cannot give, because a posterior can be a thin tilted sheet and score as
        # unconstrained on every axis at once.
        "joint_freedom_left": _pca_headline(pca_spec, p_label, pca_params) if len(pca_spec) else {},
        # The same convergence again, and the only version of it that survives being quoted next
        # to ANOTHER chain: measured over the reference design's whole parameter set, so the
        # denominator no longer depends on how many parameters this particular chain chose to
        # keep, and split into what was decided and what was measured.
        "narrowing_budget": _budget_headline(budget) if len(budget) else {},
    }

    manifest = {
        "p_point": float(cfg.p_point), "posterior_set": cfg.posterior_set,
        # how the chain froze, and therefore which space the joint figures were read on -- the one
        # thing about this run a reader cannot infer from the figures themselves
        "frozen_mode": mode, "pca_space": "per-link" if per_link else "shared",
        "headline": headline,
        "n_bins": int(cfg.n_bins), "n_entropy_null": int(cfg.n_entropy_null),
        "swarm_max_points": int(cfg.swarm_max_points),   # the swarms sub-sample; no statistic does
        "seed": int(cfg.seed), "donor": views[0].donor, "channels": channels,
        "reference_batch": views[0].label,
        "reference_params": list(views[0].changing),
        # which link froze which parameter -- the staircase, so a chain that narrowed in one step
        # and one that took three are distinguishable from the manifest alone
        "frozen_at": {p: lab for p, lab in ladder.items() if lab},
        "batches": [{"label": v.label, "path": str(v.path), "calibration": v.calib_name,
                     "calib_path": str(v.calib), "n_sims": v.n_sims,
                     "n_cells": v.n_cells} for v in views],
        "tables": written,
        "figures": [str(Path(p).relative_to(out)) for p in made],
        "seconds": round(time.time() - t0, 1),
    }
    (out / "compare_manifest.json").write_text(json.dumps(manifest, indent=2))
    log("DONE", "CMP", f"{len(written)} table(s) · {len(made)} figure(s) in "
                       f"{manifest['seconds']}s -> {out}")
    return manifest
