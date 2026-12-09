from __future__ import annotations

"""Which theta reproduce SEVERAL constructs at once (L, LY, L500, Ty1LTR-LY, ...).

Every construct is calibrated on its own data first (`sherpa calibrate`, one calib-<name>/ per
batch). This reads those calibrations back, keeps the theta simulated in every batch, and asks of
each one what jointfit asks of one batch -- now across constructs:

  in_<L>.<obs>        that construct's observable alone, below its own chi2_{n,q}
  in_each_<set>       every member below its own threshold (the strict conjunction)
  in_joint_<set>      the SUMMED chi^2 below chi2_{sum n,q}
  d_joint_all         the summed chi^2 over every observable of every construct
  worst_ratio         max over observables of d / threshold: <= 1 exactly when in_each_all

The sets: each construct's own observables together (named by the construct, when it has more than
one), `all`, and with three constructs or more `all-<L>` -- everything but construct L. That last
one is the diagnostic: when `all` accepts nothing and `all-L500` accepts plenty, L500 is the
construct no shared theta reproduces.

Two constructs are separate strains and separate experiments, so their chi^2 are independent and
their sum is chi2_{n_a+n_b}. Inside one construct the calibration's own caveat holds (4c2h and 4c4h
are one assay at two times): the in_joint_* reading is then permissive, in_each_* stays strict.

Everything is re-read from the calibrations' tables: nothing is re-scored, so a combination runs
in seconds and always agrees with the calibrations it names.
"""

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml
from scipy.stats import chi2

import sherpa.utils as utils
from sherpa.analysis import figures as FIG
from sherpa.analysis.combine import figures as CF
from sherpa.analysis.combine.load import join, load_all, log
from sherpa.analysis.figures import calibration as FCAL, posterior as FPOST
from sherpa.analysis.figures.style import set_label
from sherpa.analysis.pipeline import sensitivity as S
from sherpa.analysis.pipeline.config import AnalysisConfig
from sherpa.analysis.pipeline.stages import _emit_posterior
from sherpa.utils import rename_legacy_params

COMBINE_FILE = "combination.yaml"


def _identity(cfg, views) -> dict:
    """What this combination IS: which calibrations, under which labels, on which experiments.
    Experiments are named by content (each calibration.yaml's sha256), so re-running a calibration
    on other files changes the combination's identity even if its folder name does not."""
    return {"name": cfg.name, "min_common": int(cfg.min_common),
            "calibrations": [{"label": v.label, "calib": str(v.calib), "calibration": v.name,
                              "batch": str(v.batch), "filament": v.filament, "donor": v.donor,
                              "experiments": {t: e.get("sha256") for t, e in
                                              (v.record.get("experiments") or {}).items()},
                              "settings": v.record.get("settings") or {}}
                             for v in views]}


def _check_identity(out: Path, ident: dict) -> None:
    """One folder is one combination, the same rule as a calibration folder: re-running a name on
    other calibrations or other data is refused, so a table in it cannot be from a different mix."""
    p = out / COMBINE_FILE
    if not p.is_file():
        return
    prev = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    key = lambda d: [(c["label"], c["calib"], sorted((c.get("experiments") or {}).items()),  # noqa: E731
                      sorted((c.get("settings") or {}).items(), key=str))
                     for c in d.get("calibrations", [])]
    if key(prev) != key(ident):
        raise ValueError(f"{out} combines other calibrations or other data (see its {COMBINE_FILE}): "
                         f"pick another -n NAME, or delete {out} to redo this one")


def _sets(views) -> List[tuple]:
    """(name, members) of every combination, in reading order: each construct together, then
    everything but one construct, then everything."""
    sets = []
    for v in views:
        if len(v.observables) > 1:
            sets.append((v.label, [v.tag(k) for k in v.observables]))
    if len(views) >= 3:
        for v in views:
            sets.append((f"all-{v.label}",
                         [w.tag(k) for w in views if w is not v for k in w.observables]))
    sets.append(("all", [v.tag(k) for v in views for k in v.observables]))
    return sets


def _top_by_construct(views, m: pd.DataFrame, thr: Dict[str, float], changing: List[str],
                      k: int, out: Path) -> Dict[str, pd.DataFrame]:
    """label -> the k common theta with the lowest chi^2 on that construct ALONE (summed over its
    own observables), best first, each with what it scores on every other construct. Written to
    top<k>_on_<label>.tsv: rank_on_<label>, uid, d_on_<label>; then per observable d_, ratio_ (d
    over its threshold: <= 1 is accepted) and in_; then the joint ranking and the parameters."""
    out.mkdir(parents=True, exist_ok=True)
    per_obs = [c for t in thr for c in (f"d_{t}", f"ratio_{t}", f"in_{t}")]
    joint = ["rank_joint", "d_joint_all", "in_each_all", "in_joint_all", "worst_ratio", "worst_obs"]
    tops = {}
    for v in views:
        own = [f"d_{v.tag(x)}" for x in v.observables]
        rank, d_on = f"rank_on_{v.label}", f"d_on_{v.label}"
        t = m.assign(**{d_on: m[own].sum(axis=1, min_count=len(own))},
                     **{f"ratio_{o}": m[f"d_{o}"] / thr[o] for o in thr})
        t = t.sort_values(d_on, kind="mergesort").head(int(k)).reset_index(drop=True)
        t.insert(0, rank, np.arange(1, len(t) + 1))
        t = t[[rank, "uid", d_on] + per_obs + [c for c in joint if c in t.columns] + changing]
        t.to_csv(out / f"top{len(t)}_on_{v.label}.tsv", sep="\t", index=False, float_format="%.6g")
        tops[v.label] = t
    return tops


def run(cfg) -> Dict:
    """Combine the calibrations described by `cfg`. Returns the manifest it wrote."""
    t0 = time.time()
    if len(cfg.calib_dirs) < 2:
        raise ValueError("combining needs at least two calibrations (-c <calib dir> -c <calib dir> ...)")
    views = load_all(cfg.calib_dirs, cfg.labels)
    out = cfg.output()
    ident = _identity(cfg, views)
    _check_identity(out, ident)
    out.mkdir(parents=True, exist_ok=True)
    (out / COMBINE_FILE).write_text(yaml.safe_dump(ident, sort_keys=False), encoding="utf-8")

    m, design, changing = join(views, min_common=cfg.min_common)
    q = float((views[0].record.get("settings") or {}).get("accept_quantile", 0.95))
    thr = {v.tag(k): v.thresholds[k] for v in views for k in v.observables}
    dof = {v.tag(k): v.dof[k] for v in views for k in v.observables}
    obs = list(thr)
    sets = _sets(views)

    # ---- acceptance -----------------------------------------------------------------------
    for k in obs:
        m[f"in_{k}"] = m[f"d_{k}"] <= thr[k]
    for name, members in sets:
        m[f"d_joint_{name}"] = m[[f"d_{k}" for k in members]].sum(axis=1, min_count=len(members))
        m[f"in_each_{name}"] = np.logical_and.reduce([m[f"in_{k}"].to_numpy() for k in members])
        m[f"in_joint_{name}"] = m[f"d_joint_{name}"] <= float(chi2.ppf(q, sum(dof[k] for k in members)))
    # a missing score (a sim without its 4C profile) is not a pass: it counts as infinitely far
    ratios = np.nan_to_num(np.column_stack([m[f"d_{k}"].to_numpy(float) / thr[k] for k in obs]),
                           nan=np.inf)
    m["worst_ratio"] = ratios.max(axis=1)
    m["worst_obs"] = [obs[i] for i in ratios.argmax(axis=1)]
    m = (m.merge(design[["uid"] + changing], on="uid", how="left")
          .sort_values("d_joint_all", kind="mergesort").reset_index(drop=True))
    m.insert(1, "rank_joint", np.arange(1, len(m) + 1))
    m.to_csv(out / "combined_scores.tsv", sep="\t", index=False, float_format="%.6g")

    counts = {k: int(m[f"in_{k}"].sum()) for k in obs}
    for name, _ in sets:
        counts[f"each_{name}"] = int(m[f"in_each_{name}"].sum())
        counts[f"joint_{name}"] = int(m[f"in_joint_{name}"].sum())
    pd.DataFrame([{"set": k, "n_accepted": v, "share": v / len(m)} for k, v in counts.items()]
                 ).to_csv(out / "acceptance.tsv", sep="\t", index=False, float_format="%.6g")

    # ---- posterior, one per acceptance set (singles, then the combinations) -----------------
    post = out / "posterior"
    post.mkdir(exist_ok=True)
    acfg = AnalysisConfig(batch_dir=out, seed=cfg.seed)
    pctx = SimpleNamespace(cfg=acfg, df_params=design, changing=changing)
    logp = set(getattr(utils, "LOG_PARAMS", set()))
    lo = {p: float(design[p].min()) for p in changing}
    hi = {p: float(design[p].max()) for p in changing}
    members = {**{k: [k] for k in obs}, **dict(sets)}
    tags = list(members)
    ents, n_accept, accepted = {}, {}, {}
    if changing:
        seed = acfg.stage_seed("combine")
        for tag in tags:
            mask = np.logical_and.reduce([m[f"in_{k}"].to_numpy() for k in members[tag]])
            acc = m.loc[mask, ["uid"] + changing].reset_index(drop=True)
            n_accept[tag] = int(len(acc))
            accepted[tag] = acc
            ents[tag] = _emit_posterior(pctx, post, tag, acc, logp, lo, hi, seed)
    else:
        log("WARN", "CMB", "no parameter varies among the common theta: no posterior to read")

    # ---- figures ---------------------------------------------------------------------------
    D: Dict = {"logp": logp, "lo": lo, "hi": hi, "set_order": tags,
               "ents": {t: e for t, e in ents.items() if e is not None}, "n_accept": n_accept,
               "accepted_by_set": accepted, "design": design,
               "cascade": [(f"all {len(m)} common $\\theta$", len(m), None)]
               + [(f"{set_label(k)} alone", counts[k], k.rpartition(".")[2]) for k in obs]
               + [(set_label(n), counts[f"each_{n}"], n) for n, _ in sets]}
    head = next((t for t in ["all"] + [n for n, _ in sets] + obs
                 if D["ents"].get(t) is not None), None)
    if head is not None:
        acc = rename_legacy_params(pd.read_csv(post / f"accepted_{head}.tsv", sep="\t", dtype={"uid": str}))
        ent = D["ents"][head]
        D.update({"posterior_tag": head, "ent": ent, "accepted": acc,
                  "spec": S.sloppy_spectrum(acc, changing, logp, lo, hi, prior_df=design,
                                            seed=acfg.stage_seed("combine")),
                  "pinned": [{"param": p, "prior": design[p].to_numpy(float),
                              "post": acc[p].to_numpy(float)}
                             for p in ent[ent["constrained"]]["param"].tolist()]})
    made = FIG.render_all(D, out, {".": [FCAL.acceptance_cascade], "posterior": FPOST.FIGURES})
    made += [str(Path(p).relative_to(out)) for fn in (CF.accepted_density_by_construct,
                                                      CF.accepted_density_by_observable)
             for p in fn(views, D, post)]
    top_dir = out / "top_by_construct"
    tops = _top_by_construct(views, m, thr, changing, int(cfg.top_n), top_dir)
    made += [str(Path(p).relative_to(out)) for p in
             CF.top_on_construct_curves(views, tops, top_dir, same_y=cfg.same_y)]

    # ---- manifest + summary ----------------------------------------------------------------
    best = m.iloc[0]
    manifest = {"name": cfg.name, "n_common": int(len(m)),
                "n_per_batch": {v.label: int(len(v.scores)) for v in views},
                "constructs": [v.label for v in views], "observables": obs,
                "accept_quantile": q, "thresholds": thr, "dof": dof,
                "accept_joint": {n: float(chi2.ppf(q, sum(dof[k] for k in mem))) for n, mem in sets},
                "n_accept": counts, "posterior_sets": n_accept,
                "best_joint": {"uid": str(best["uid"]), "d_joint_all": float(best["d_joint_all"]),
                               "worst_ratio": float(best["worst_ratio"]),
                               "worst_obs": str(best["worst_obs"])},
                "figures": sorted(made), "seconds": round(time.time() - t0, 1)}
    (out / "combine_manifest.json").write_text(json.dumps(manifest, indent=2))

    log("INFO", "CMB", " · ".join(f"{set_label(k)}:{counts[k]}" for k in obs))
    for name, _ in sets:
        log("INFO", "CMB", f"{set_label(name):<24} each:{counts[f'each_{name}']:>6}   "
                           f"joint:{counts[f'joint_{name}']:>6}")
    log("DONE", "CMB", f"best theta {best['uid']}: summed chi2 {best['d_joint_all']:.2f} · worst "
                       f"{set_label(best['worst_obs'])} at {best['worst_ratio']:.2f}x its threshold · "
                       f"{len(made)} figure(s) in {manifest['seconds']}s -> {out}")
    return manifest
