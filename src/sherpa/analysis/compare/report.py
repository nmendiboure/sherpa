"""`sherpa compare`: load the calibrations, compute the tables (metrics.py), draw the figures (figures.py).

    chi2_top_p_swarm              the best p % of each batch, per experiment, over the acceptance threshold
    joint_chi2_top_p              the same on the sum of the scores
    chi2_distribution_full_design the whole batch, not only its best p %
    acceptance_yield              share of each batch that is accepted
    constraint_chain              what remains of the uncertainty on each parameter, batch after batch:
                                  after the yaml, after the data
    constraint_chain_top_p        the same with the best p % instead of the accepted sets
    constraint_by_acceptance_set  which experiment constrains each parameter
    prior_narrowing               the range of each parameter in each yaml
    narrowing_budget              how much of the narrowing was decided, how much measured
    pca_spectrum_chain            what remains along each principal direction (_prior: in the design)
    pca_free_directions           the same as one number per batch
    pca_loadings_chain            the combination of parameters that each batch constrains
    pca_stiff_plane_chain         the best fits of every batch in one plane
"""

import json
from pathlib import Path

import pandas as pd

from sherpa.analysis.compare import figures as F
from sherpa.analysis.compare import metrics as M
from sherpa.analysis.compare.load import ALL, groups_of, load_scans
from sherpa.analysis.observables import log


def followed_set(asked: str, observables: list[str]) -> str:
    """`all` is the group of every experiment: dlc+dle if there are only these two, dlc if it is alone."""
    names = list(groups_of(observables))
    if asked == ALL:
        return names[-1]
    if asked not in names:
        raise ValueError(f"--set {asked}: not in every calibration. They share {', '.join(names)}")
    return asked


def run(cfg) -> None:
    scans = load_scans(cfg)
    observables = [name for name in scans[0].thresholds if name != ALL]
    followed = followed_set(cfg.posterior_set, observables)
    out = Path(cfg.output)
    out.mkdir(parents=True, exist_ok=True)
    log("INFO", "compare", f"{len(scans)} batches · {', '.join(observables)} · accepted sets '{followed}' · "
                           f"best {cfg.p_point:g} %")

    # ---- tables ----
    scale, spaces, best_stage = M.common_scale(scans), M.pca_spaces(scans), f"top {cfg.p_point:g}%"
    accepted = {name: {s.label: s.accepted[name] for s in scans} for name in groups_of(observables)}
    best = {s.label: M.best_sets(s, cfg.p_point) for s in scans}
    acceptance = M.acceptance_table(scans, observables)
    by_set = {name: M.entropy_chain(scans, kept, scale, cfg, stage="posterior") for name, kept in accepted.items()}
    chain = by_set[followed]
    chain_best = M.entropy_chain(scans, best, scale, cfg, stage=best_stage)
    params = M.order_params(chain, scans[-1].label)
    spectrum, loadings, summary = M.pca_chain(scans, best, scale, spaces, cfg, stage=best_stage)
    budget = M.narrowing_budget(scans, best, scale, spaces, summary, stage=best_stage)
    tables = {"batches": M.batches_table(scans),
              "chi2_top_p": M.best_scores_table(scans, [*observables, ALL], cfg.p_point),
              "acceptance": acceptance,
              "entropy_chain": chain,
              "entropy_chain_top_p": chain_best,
              "entropy_by_set": pd.concat([t.assign(set=name) for name, t in by_set.items()]),
              "pca_spectrum": spectrum, "pca_loadings": loadings, "pca_summary": summary,
              "narrowing_budget": budget, "frozen_floor": M.frozen_floor(scans[0], scale)}
    for name, table in tables.items():
        if len(table):
            table.to_csv(out / f"{name}.tsv", sep="\t", index=False, float_format="%.6g")

    # ---- figures ----
    made = [F.chi2_top_p_swarm(scans, observables, cfg, out),
            F.joint_chi2_top_p(scans, cfg, out),
            F.chi2_distribution_full_design(scans, observables, out),
            F.acceptance_yield(scans, observables, acceptance, out),
            F.constraint_chain(scans, chain, params, out / "constraint_chain.pdf"),
            F.constraint_chain(scans, chain_best, params, out / "constraint_chain_top_p.pdf"),
            F.prior_narrowing(scans, chain, params, out),
            F.constraint_by_acceptance_set(scans, by_set, params, out)]
    if len(spectrum):
        made.append(F.pca_spectrum_chain(scans, spectrum, "prior", out / "pca_spectrum_chain_prior.pdf"))
    if len(budget):         # enough best fits in one batch at least
        made += [F.pca_spectrum_chain(scans, spectrum, best_stage, out / "pca_spectrum_chain.pdf"),
                 F.pca_free_directions(scans, summary, best_stage, out),
                 F.pca_loadings_chain(scans, loadings, best_stage, out),
                 F.narrowing_budget(scans, budget, out)]
        plane = M.stiff_plane(scans, best, scale, loadings, stage=best_stage)
        if plane is not None:
            made.append(F.pca_stiff_plane_chain(scans, plane, cfg, out))

    frozen = M.frozen_at(scans)
    (out / "compare_manifest.json").write_text(json.dumps({
        "calibrations": {s.label: str(s.calibration.folder) for s in scans}, "donor": scans[0].calibration.donor,
        "observables": observables, "posterior_set": followed, "p_point": cfg.p_point, "seed": cfg.seed,
        "n_bins": cfg.n_bins, "n_null": cfg.n_null, "n_boot": cfg.n_boot, "frozen_at": frozen,
        "pca_params": spaces}, indent=2))
    if frozen:
        log("INFO", "compare", "fixed from: " + ", ".join(f"{p} {label}" for p, label in frozen.items()))
    for s in scans:
        share = len(s.accepted[followed]) / len(s.scores)
        log("INFO", s.label, f"{len(s.scores)} sets · {len(s.changing)} parameters vary · {100 * share:.1f} % accepted")
    log("DONE", "compare", f"{len(made)} figures -> {out}")
