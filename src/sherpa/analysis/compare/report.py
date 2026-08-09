"""The runner: load -> tables -> figures -> manifest. The AnalysisOrchestrator analogue for the
comparison, minus the machinery it does not need (no streaming, no stages, no dependency graph --
everything it reads is a TSV another run already produced).

It writes TABLES FIRST and figures from them, exactly like the single-batch pipeline, so no
figure can disagree with the numbers beside it and a figure can be re-drawn in seconds without
touching the batches again.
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


def run(cfg) -> Dict:
    """Compare the batches described by `cfg`. Returns the manifest it wrote."""
    t0 = time.time()
    out = cfg.output_dir()
    out.mkdir(parents=True, exist_ok=True)

    views = load_all(cfg)
    if len(views) < 2:
        raise ValueError("comparing needs at least two batches (-b <batch> -b <batch> ...)")
    channels = common_channels(views)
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
    # 2% of one design against 25% of another compares two different depths of the same cloud. The
    # parameters are those varying in EVERY batch, the only space a cross-batch covariance is
    # defined on (metrics.pca_params); the ones this leaves out are named below rather than
    # dropped silently.
    pca_params = M.pca_params(views)
    left_out = [p for p in views[0].changing if p not in pca_params]
    if left_out:
        log("INFO", "CMP", f"PCA on the {len(pca_params)} parameters varying in every batch; "
                           f"frozen after {views[0].label} and left out: {', '.join(left_out)}")
    pca_spec, pca_loads = (M.pca_chain(views, cfg, params=pca_params,
                                       posterior_sample=lambda v: M.top_p_sample(v, cfg.p_point),
                                       posterior_label=p_label)
                           if len(chain_top_p) else (pd.DataFrame(), pd.DataFrame()))
    plane = (M.stiff_plane_table(views, pca_loads, cfg, stage=p_label,
                                 posterior_sample=lambda v: M.top_p_sample(v, cfg.p_point))
             if len(pca_loads) else pd.DataFrame())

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
    if len(pca_spec):
        made += F.pca_spectrum_chain(views, pca_spec, out, stage=p_label)
        made += F.pca_free_directions(views, pca_spec, out, stage=p_label)
        made += F.pca_loadings_chain(views, pca_loads, out, stage=p_label, params=pca_params)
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
    }

    manifest = {
        "p_point": float(cfg.p_point), "posterior_set": cfg.posterior_set,
        "headline": headline,
        "n_bins": int(cfg.n_bins), "n_entropy_null": int(cfg.n_entropy_null),
        "swarm_max_points": int(cfg.swarm_max_points),   # the swarms sub-sample; no statistic does
        "seed": int(cfg.seed), "donor": views[0].donor, "channels": channels,
        "reference_batch": views[0].label,
        "batches": [{"label": v.label, "path": str(v.path), "n_sims": v.n_sims,
                     "n_cells": v.n_cells} for v in views],
        "tables": written,
        "figures": [str(Path(p).relative_to(out)) for p in made],
        "seconds": round(time.time() - t0, 1),
    }
    (out / "compare_manifest.json").write_text(json.dumps(manifest, indent=2))
    log("DONE", "CMP", f"{len(written)} table(s) · {len(made)} figure(s) in "
                       f"{manifest['seconds']}s -> {out}")
    return manifest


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


def _with_set(cfg, tag: str):
    """A copy of the config pointed at another acceptance set (CompareConfig is frozen)."""
    import dataclasses
    return dataclasses.replace(cfg, posterior_set=tag)
