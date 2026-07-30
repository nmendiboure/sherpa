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

    # The headline parameters for pinned_evolution: most constrained by the LAST batch's
    # posterior, restricted to what STILL VARIES there. Without that restriction the top of
    # `params` is whichever parameter the YAML happened to freeze -- a frozen value has zero
    # entropy and tops the ranking for a reason that has nothing to do with the data. Capped at 6:
    # enough to cover most of a typical varying set without silently drawing every one of them.
    last = views[-1].label
    last_post = chain[(chain["batch"] == last) & (chain["stage"] == "posterior")]
    headline_params = (last_post[last_post["param"].isin(views[-1].changing)]
                       .dropna(subset=["removed"])
                       .sort_values("removed", ascending=False)["param"].head(6).tolist())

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

    written = [_write(M.batches_table(views, channels), out / "batches.tsv"),
               _write(top_p, out / "chi2_top_p.tsv"),
               _write(acc, out / "acceptance.tsv"),
               _write(chain, out / "entropy_chain.tsv")]
    if len(top_joint):
        written.append(_write(top_joint, out / "chi2_top_p_joint.tsv"))
    if len(chain_top_p):
        written.append(_write(chain_top_p, out / "entropy_chain_top_p.tsv"))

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
    # Seven standalone files in one folder, in reading order. No sheet, no panel letters: the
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
    for p in headline_params:
        made += F.pinned_evolution(views, p, cfg, out)

    # The headline, next to the run that produced it: the two numbers the whole module exists to
    # give, so they can be quoted without re-reading a TSV -- how much closer to the data the
    # best p% got, and how much of X0's uncertainty the chain has removed by its last posterior.
    end = last_post
    headline = {
        "median_chi2_over_threshold": {
            ch: {v.label: float(top_p[(top_p["batch"] == v.label)
                                      & (top_p["channel"] == ch)]["median_thr"].iloc[0])
                 for v in views} for ch in channels},
        "frac_accepted_all_observables": {
            v.label: float(acc[(acc["batch"] == v.label) & (acc["set"] == M.JOINT)]
                           ["frac_accept"].iloc[0]) for v in views} if len(channels) > 1 else {},
        "uncertainty_removed_from_X0": {
            "at": f"{last} posterior ({cfg.posterior_set})",
            "mean_over_params": float(end["removed"].mean(skipna=True)) if len(end) else None,
            "per_param": {str(r.param): (None if pd.isna(r.removed) else float(r.removed))
                          for r in end.itertuples(index=False)},
        },
    }

    manifest = {
        "p_point": float(cfg.p_point), "posterior_set": cfg.posterior_set,
        "headline": headline,
        "n_bins": int(cfg.n_bins), "n_entropy_null": int(cfg.n_entropy_null),
        "swarm_max_points": int(cfg.swarm_max_points),   # the swarms sub-sample; no statistic does
        "seed": int(cfg.seed), "donor": views[0].donor, "channels": channels,
        "reference_batch_X0": views[0].label, "pinned_evolution_params": headline_params,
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


def _with_set(cfg, tag: str):
    """A copy of the config pointed at another acceptance set (CompareConfig is frozen)."""
    import dataclasses
    return dataclasses.replace(cfg, posterior_set=tag)
