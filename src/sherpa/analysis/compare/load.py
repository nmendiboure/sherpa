"""Read N ALREADY-ANALYSED batches into one uniform view each. No maths, no drawing.

This module reads only what `sherpa analyse` wrote (analysis/calibrate/*_scores*.tsv,
analysis/posterior/accepted_*.tsv, analysis/run_manifest.json) plus the batch's own design
(completed_datasets.tsv). It never re-streams a simulation, so comparing three 10 000-sim
batches costs a few seconds and can be re-run while the figures are being tuned.

It is also where COMPARABILITY is enforced. Two batches' chi^2 may only be put on the same axis
because the score depends on the experiment alone (score.py) and the acceptance is analytic
(chi2_{n,0.95}); if a batch's stored thresholds disagree with the others', the two were not
scored against the same experiment and the comparison is refused rather than drawn.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import yaml

import sherpa.utils as utils

# The four observables, in the order every table and every figure uses them.
CHANNELS = ("dlc", "dle", "4c2h", "4c4h")

# The summed-chi^2 view of all four at once. Named `all` exactly as jointfit/posterior name it,
# so a column read here means the same thing as the column of that name in a single batch's
# analysis folder.
JOINT = "all"


def log(level: str, tag: str, msg: str) -> None:
    print(f"[CMP] :: [{level:<5}] :: [{tag}] : {msg}", flush=True)


def chain_labels(n: int) -> List[str]:
    """The default display names: B1, B2, ..., Bn, in chain order (the order batches are given on
    the command line). Plain and total: every batch gets one, whatever its directory is called,
    and two batches can never collide onto the same label the way guessing a code out of the
    directory name could. Pass --labels to use real names (X1, X2, ... or anything else) instead."""
    return [f"B{i}" for i in range(1, int(n) + 1)]


@dataclass
class BatchView:
    """One analysed batch, reduced to exactly what the comparison needs."""
    label: str
    path: Path
    analysis: Path
    donor: str
    design: pd.DataFrame                  # completed_datasets.tsv: the theta actually run = the prior
    scores: pd.DataFrame                  # uid + d_<channel> for every channel that was scored
    thresholds: Dict[str, float]          # chi2_{n,0.95} per channel, + `all` for the summed one
    accepted: Dict[str, pd.DataFrame]     # acceptance set tag -> its accepted design sample
    changing: List[str]                   # parameters that vary in THIS batch's design
    n_cells: int
    seed_zero: Optional[int] = None
    channels: Sequence[str] = field(default_factory=tuple)

    @property
    def n_sims(self) -> int:
        return int(len(self.scores))


def _read_manifest(analysis: Path) -> dict:
    p = analysis / "run_manifest.json"
    if not p.is_file():
        raise FileNotFoundError(f"{p}: not an analysed batch (run `sherpa analyse -b <batch>` first)")
    return json.loads(p.read_text(encoding="utf-8"))


def _thresholds(manifest: dict) -> Dict[str, float]:
    """The acceptance thresholds the jointfit stage recorded. Read back rather than recomputed:
    they are a property of the experiments the batch was scored against, and reading them is how
    a batch scored against a different curve gets caught below."""
    for st in manifest.get("stages", []):
        if st.get("name") == "jointfit":
            out = {k[len("accept_"):]: float(v) for k, v in st.items()
                   if k.startswith("accept_") and not k.startswith("accept_joint_")}
            if f"accept_joint_{JOINT}" in st:
                out[JOINT] = float(st[f"accept_joint_{JOINT}"])
            return out
    return {}


def _donor(batch_dir: Path, cfg_donor: Optional[str]) -> str:
    if cfg_donor:
        return str(cfg_donor)
    cfg_path = batch_dir / "config.yaml"
    if not cfg_path.is_file():
        cands = sorted(batch_dir.glob("*.yaml"))
        if not cands:
            raise FileNotFoundError(f"{batch_dir}: no config.yaml to read the donor from")
        cfg_path = cands[0]
    donors = yaml.safe_load(cfg_path.read_text(encoding="utf-8")).get("donors", [])
    if not donors:
        raise ValueError(f"{cfg_path}: no donors declared")
    return str(donors[0]["name"])


def _score_table(calibrate: Path, channel: str, donor: str) -> Optional[pd.DataFrame]:
    """One channel's scores, uid + distance only. DLC/DLE are per donor, 4C is filament-level
    (donor-independent) -- the file names the calibrate stage writes say so, and this follows
    them rather than guessing."""
    p = calibrate / (f"{channel}_scores_{donor}.tsv" if channel in ("dlc", "dle")
                     else f"{channel}_scores.tsv")
    if not p.is_file():
        return None
    df = pd.read_csv(p, sep="\t", dtype={"uid": str})
    return df[["uid", f"d_{channel}"]]


def load_batch(batch_dir, cfg) -> BatchView:
    """One batch -> one BatchView. Fails loudly on anything missing: a comparison silently drawn
    over two channels because the third file was absent is worse than no comparison."""
    batch_dir = Path(batch_dir).expanduser().resolve()
    analysis = batch_dir / "analysis"
    if not analysis.is_dir():
        raise FileNotFoundError(f"{analysis}: missing (run `sherpa analyse -b {batch_dir}` first)")
    manifest = _read_manifest(analysis)
    donor = _donor(batch_dir, cfg.donor)

    design = pd.read_csv(batch_dir / "completed_datasets.tsv", sep="\t", dtype={"uid": str})
    parts, channels = [], []
    for ch in CHANNELS:
        t = _score_table(analysis / "calibrate", ch, donor)
        if t is not None:
            parts.append(t)
            channels.append(ch)
    if not parts:
        raise FileNotFoundError(f"{analysis / 'calibrate'}: no *_scores*.tsv for donor {donor}")
    scores = parts[0]
    for t in parts[1:]:
        scores = scores.merge(t, on="uid", how="inner")
    if len(channels) == len(CHANNELS):
        # the summed chi^2 over all four, the same object jointfit calls d_joint_all
        scores[f"d_{JOINT}"] = scores[[f"d_{c}" for c in CHANNELS]].sum(axis=1)

    # The prior IS the set of theta actually scored, not every row of completed_datasets: a sim
    # that failed to load has a design row and no distance, and counting it in the prior while it
    # cannot appear in any posterior would put the two on different populations.
    scored = set(scores["uid"])
    dropped = len(design) - int(design["uid"].isin(scored).sum())
    if dropped:
        log("WARN", batch_dir.name, f"{dropped} design row(s) without scores -> dropped")
    design = design[design["uid"].isin(scored)].reset_index(drop=True)

    # The accepted tables carry only the parameters that VARY in their own batch, so a parameter
    # the batch froze is simply absent from them. Re-joining on the design restores it at its
    # fixed value -- which is its posterior: a frozen parameter has a posterior of one point, and
    # dropping it would silently leave the strongest constraints out of the comparison.
    accepted: Dict[str, pd.DataFrame] = {}
    for p in sorted((analysis / "posterior").glob(f"accepted_*_{donor}.tsv")):
        tag = p.name[len("accepted_"):-len(f"_{donor}.tsv")]
        acc = pd.read_csv(p, sep="\t", dtype={"uid": str})[["uid"]]
        accepted[tag] = acc.merge(design, on="uid", how="inner")

    return BatchView(
        label=batch_dir.name,                   # placeholder; load_all assigns the real B1..Bn
        path=batch_dir, analysis=analysis, donor=donor, design=design, scores=scores,
        thresholds=_thresholds(manifest), accepted=accepted,
        changing=list(utils.detect_changing_params(design)),
        n_cells=int(design["n_cells"].iloc[0]) if "n_cells" in design.columns else 0,
        seed_zero=int(design["seed_zero"].iloc[0]) if "seed_zero" in design.columns else None,
        channels=tuple(channels),
    )


def load_all(cfg) -> List[BatchView]:
    """Every batch, in the order given on the command line -- which IS the chain order (batch 1
    then batch 2 then batch 3 ...), because every figure reads left to right as "what the previous
    batch taught us".

    Labelled B1, B2, ..., Bn by that same order unless --labels overrides it: a label guessed out
    of the directory name works for as long as every directory happens to carry one and no two
    collide, and silently stops working the day a batch does not fit the pattern -- B1..Bn always
    works, for any number of batches, whatever they are called on disk."""
    views = [load_batch(b, cfg) for b in cfg.batch_dirs]
    if cfg.labels:
        if len(cfg.labels) != len(views):
            raise ValueError(f"--labels has {len(cfg.labels)} entries for {len(views)} batches")
        for v, lab in zip(views, cfg.labels):
            v.label = str(lab)
    else:
        for v, lab in zip(views, chain_labels(len(views))):
            v.label = lab
    if len({v.label for v in views}) != len(views):
        raise ValueError(f"batch labels are not unique: {[v.label for v in views]}; pass --labels")
    _check_comparable(views)
    for v in views:
        log("INFO", v.label, f"{v.n_sims} sims · donor={v.donor} · n_cells={v.n_cells} · "
                             f"channels={list(v.channels)} · {len(v.changing)} varying parameters")
    return views


def _check_comparable(views: Sequence[BatchView]) -> None:
    """Refuse to draw two batches on one axis unless they were scored against the same
    experiments, and say so when a second-order difference remains.

    HARD (raises): the acceptance thresholds. chi2_{n,0.95} depends only on the number of
    experimental timepoints (and chromosomes), so a mismatch means one batch was scored against a
    different curve -- its distances are simply not the same quantity.

    SOFT (warns): n_cells. It enters sigma through the sim's own binomial noise
    (score.sigma), so two batches run with different n_cells have slightly different chi^2
    denominators. The term is small next to the reported replicate spread, and both are clipped
    by the same weight band, so the distances stay comparable -- but the reader is told, and the
    per-batch n_cells is written into batches.tsv rather than left to be discovered.
    """
    ref = views[0]
    for v in views[1:]:
        common = set(ref.thresholds) & set(v.thresholds)
        bad = {k: (ref.thresholds[k], v.thresholds[k]) for k in sorted(common)
               if not np.isclose(ref.thresholds[k], v.thresholds[k], rtol=1e-9, atol=0.0)}
        if bad:
            raise ValueError(
                f"{v.label} and {ref.label} have different acceptance thresholds {bad}: they were "
                f"scored against different experimental curves, so their chi^2 are not comparable")
        if v.donor != ref.donor:
            raise ValueError(f"{v.label} scored donor {v.donor}, {ref.label} scored {ref.donor}")
    n_cells = {v.label: v.n_cells for v in views}
    if len(set(n_cells.values())) > 1:
        log("WARN", "CMP", f"n_cells differs across batches {n_cells}: the sim-noise term of "
                           f"sigma differs slightly, so the chi^2 scales are close but not identical")
    chans = {v.label: tuple(v.channels) for v in views}
    if len(set(chans.values())) > 1:
        log("WARN", "CMP", f"not every batch scored the same observables {chans}: only the "
                           f"observables common to all are compared")


def common_channels(views: Sequence[BatchView]) -> List[str]:
    """The observables every batch scored, in the canonical order. A channel one batch is missing
    is dropped from the comparison rather than drawn with a hole."""
    keep = set(views[0].channels)
    for v in views[1:]:
        keep &= set(v.channels)
    return [c for c in CHANNELS if c in keep]
