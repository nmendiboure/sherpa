"""`sherpa combine`: which parameter sets reproduce several constructs at once (L, LY, L500...).

The scores are those of the calibrations. Each experiment of each construct is an observable (L.dlc,
LY.dlc...), and they are taken together as in jointfit (in_, in_each_, in_joint_, d_joint_), by group:

    <construct>        all the experiments of one construct
    all-<construct>    all but those of one construct (from three constructs on): if `all` accepts nothing
                       and `all-L500` many sets, L500 is the one that does not agree
    all                everything

combined_scores.tsv is sorted on the sum of the scores. Its worst_ratio is the highest score over its
threshold: at most 1 when everything is accepted."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sherpa.analysis.combine import figures as F
from sherpa.analysis.combine.load import common_scores, load_constructs, tags
from sherpa.analysis.figures import calibration, posterior, render_all
from sherpa.analysis.figures.style import set_label
from sherpa.analysis.io.batch import read_batch
from sherpa.analysis.observables import accepted_sets, log
from sherpa.analysis.pipeline.calibration_figures import posterior_data
from sherpa.analysis.pipeline.config import AnalysisConfig
from sherpa.analysis.pipeline.jointfit import add_acceptance, count_accepted
from sherpa.analysis.pipeline.posterior import write_posterior
from sherpa.analysis.scale import UnitScale
from sherpa.parameters import changing_params

RECORD = "combination.yaml"         # the calibrations combined: a folder holds one combination


def run(cfg) -> None:
    constructs = load_constructs(cfg)
    batches = {c.label: read_batch(c.batch) for c in constructs}
    scores = common_scores(constructs, cfg.min_common)
    out = cfg.output
    _write_record(out, constructs)

    # ---- what is accepted ----
    thresholds = {f"{c.label}.{o}": limit for c in constructs for o, limit in c.thresholds.items()}
    n_measures = {f"{c.label}.{o}": n for c in constructs for o, n in c.n_measures.items()}
    groups, quantile = _groups(constructs), constructs[0].settings["accept_quantile"]
    joint = add_acceptance(scores, thresholds, n_measures, groups, quantile)
    ratios = scores[[f"d_{t}" for t in thresholds]].to_numpy() / list(thresholds.values())
    scores["worst_ratio"] = ratios.max(axis=1)
    scores["worst_obs"] = np.array(list(thresholds))[ratios.argmax(axis=1)]
    design = constructs[0].design
    design = design[design["uid"].isin(scores["uid"])].reset_index(drop=True)
    params = changing_params(design)
    table = scores.merge(design[["uid", *params]], on="uid").sort_values("d_joint_all", kind="stable",
                                                                         ignore_index=True)
    table.insert(1, "rank_joint", np.arange(1, len(table) + 1))
    _write(table, out / "combined_scores.tsv")
    counts = count_accepted(table, thresholds, groups)
    _write(pd.DataFrame({"set": counts.keys(), "n_accepted": counts.values(),
                         "share": [n / len(table) for n in counts.values()]}), out / "acceptance.tsv")

    # ---- their posteriors ----
    settings = AnalysisConfig(batch_dir=out, seed=cfg.seed)
    seed, scale = settings.stage_seed("combine"), UnitScale(params, design)
    accepted = accepted_sets(table)
    folder = out / "posterior"
    folder.mkdir(exist_ok=True)
    posteriors = {name: write_posterior(folder / f"posterior_{name}.tsv", sets, design, params, scale, settings,
                                        seed=seed) for name, sets in accepted.items()}
    posteriors = {name: p for name, p in posteriors.items() if p is not None}
    shown = next((name for name in ("all", *groups, *thresholds) if name in posteriors), None)

    # ---- figures ----
    cascade = [(f"all {len(table)} common $\\theta$", len(table), None)]
    cascade += [(f"{set_label(t)} alone", counts[t], t.rpartition(".")[2]) for t in thresholds]
    cascade += [(set_label(name), counts[f"each_{name}"], name) for name in groups]
    data = {"scale": scale, "cascade": cascade}
    if shown:
        data |= posterior_data(posteriors, shown, accepted[shown], design, params, scale, seed=seed)
    made = render_all(data, out, {".": [calibration.acceptance_cascade], "posterior": posterior.FIGURES})
    made += F.accepted_densities(constructs, accepted, posteriors.get(shown), design, scale, folder)
    best = {c.label: _best_on(c, table, thresholds, params, cfg.top_n) for c in constructs}
    top = out / "top_by_construct"
    top.mkdir(exist_ok=True)
    for label, sets in best.items():
        _write(sets, top / f"top{len(sets)}_on_{label}.tsv")
    made += F.top_on_construct_curves(constructs, batches, best, top, same_y=cfg.same_y)

    # ---- summary ----
    first = table.iloc[0]
    (out / "combine_manifest.json").write_text(json.dumps({
        "n_common": len(table), "accept_quantile": quantile, "thresholds": thresholds, "n_measures": n_measures,
        "thresholds_joint": joint, "n_accept": counts, "seed": cfg.seed}, indent=2))
    log("INFO", "combine", "accepted: " + " · ".join(f"{name} {n}" for name, n in counts.items()))
    log("DONE", "combine", f"best set {first['uid']}, its worst score ({set_label(first['worst_obs'])}) is "
                           f"{first['worst_ratio']:.2f} x the threshold · {len(made)} figures -> {out}")


def _write(table: pd.DataFrame, path: Path) -> None:
    table.to_csv(path, sep="\t", index=False, float_format="%.6g")


def _write_record(out: Path, constructs) -> None:
    """Refuse a folder that holds the combination of other calibrations or experiments."""
    record = [{"label": c.label, "calibration": str(c.folder), "settings": c.settings,
               "experiments": {o: e["sha256"] for o, e in c.record["experiments"].items()}} for c in constructs]
    path = out / RECORD
    if path.is_file() and yaml.safe_load(path.read_text(encoding="utf-8")) != record:
        raise ValueError(f"{out} combines other calibrations or experiments (see its {RECORD}): choose another "
                         f"-N NAME, or delete it to redo it")
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(record, sort_keys=False), encoding="utf-8")


def _groups(constructs) -> dict[str, list[str]]:
    groups = {c.label: tags(c) for c in constructs if len(c.observables) > 1}
    if len(constructs) > 2:
        groups |= {f"all-{c.label}": [t for other in constructs if other is not c for t in tags(other)]
                   for c in constructs}
    return groups | {"all": [t for c in constructs for t in tags(c)]}


def _best_on(c, table: pd.DataFrame, thresholds: dict[str, float], params: list[str], n: int) -> pd.DataFrame:
    """The n best sets on one construct alone (d_on_<construct>: the sum of its scores), and what they score
    on the others. ratio_: score over threshold."""
    rank, total = f"rank_on_{c.label}", f"d_on_{c.label}"
    t = table.assign(**{total: table[[f"d_{x}" for x in tags(c)]].sum(axis=1)},
                     **{f"ratio_{x}": table[f"d_{x}"] / limit for x, limit in thresholds.items()})
    t = t.sort_values(total, kind="stable", ignore_index=True).head(n)
    t[rank] = np.arange(1, len(t) + 1)
    each = [f"{column}_{x}" for x in thresholds for column in ("d", "ratio", "in")]
    together = ["rank_joint", "d_joint_all", "in_each_all", "in_joint_all", "worst_ratio", "worst_obs"]
    return t[[rank, "uid", total, *each, *together, *params]]
