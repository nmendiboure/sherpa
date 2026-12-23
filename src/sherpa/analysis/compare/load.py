"""Read the calibrations to compare, and refuse those that were not scored on the same data."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import yaml

import sherpa.parameters as prm
from sherpa.parameters import code_categories
from sherpa.records.config import FREE, differences, read_config

# The four observables, in the order every table and every figure uses them.
CHANNELS = ("dlc", "dle", "4c2h", "4c4h")

# The summed-chi^2 view of all four at once. Named `all` exactly as jointfit/posterior name it,
# so a column read here means the same thing as the column of that name in a single
# calibration folder.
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
    """One calibration of one batch, reduced to exactly what the comparison needs."""
    label: str
    path: Path                            # the batch the calibration was run on
    calib: Path                           # its calibration folder, <batch>/calib-<name>
    donor: str
    design: pd.DataFrame                  # completed_datasets.tsv: the theta actually run = the prior
    scores: pd.DataFrame                  # uid + d_<channel> for every channel that was scored
    thresholds: Dict[str, float]          # chi2_{n,0.95} per channel, + `all` for the summed one
    accepted: Dict[str, pd.DataFrame]     # acceptance set tag -> its accepted design sample
    changing: List[str]                   # parameters that vary in THIS batch's design
    n_cells: int
    seed_zero: Optional[int] = None
    channels: Sequence[str] = field(default_factory=tuple)
    calib_name: str = ""
    experiments: Dict[str, str] = field(default_factory=dict)   # tag -> sha256 of the file scored
    settings: Dict[str, object] = field(default_factory=dict)   # how it was scored (calibration.yaml)

    @property
    def n_sims(self) -> int:
        return int(len(self.scores))


def _read_manifest(calib: Path) -> dict:
    p = calib / "run_manifest.json"
    if not p.is_file():
        raise FileNotFoundError(f"{p}: not a calibration folder "
                                f"(run `sherpa calibrate -b <batch> -N <name> ...` first)")
    return json.loads(p.read_text(encoding="utf-8"))


def _read_calibration(calib: Path) -> dict:
    """The calibration's own record of what it was scored on (pipeline/orchestrator.py writes it)."""
    return yaml.safe_load((calib / "calibration.yaml").read_text(encoding="utf-8"))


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
    donors = read_config(batch_dir)["donors"]
    if not donors:
        raise ValueError(f"{batch_dir}: no donors declared")
    return str(donors[0]["name"])


def _score_table(fit: Path, channel: str, donor: str) -> Optional[pd.DataFrame]:
    """One channel's scores, uid + distance only. DLC/DLE are per donor, 4C is filament-level
    (donor-independent) -- the file names the fit stage writes say so, and this follows
    them rather than guessing."""
    p = fit / (f"{channel}_scores_{donor}.tsv" if channel in ("dlc", "dle")
                     else f"{channel}_scores.tsv")
    if not p.is_file():
        return None
    df = pd.read_csv(p, sep="\t", dtype={"uid": str})
    return df[["uid", f"d_{channel}"]]


def load_batch(calib_dir, cfg) -> BatchView:
    """One calibration folder -> one BatchView. Fails loudly on anything missing: a comparison
    silently drawn over two channels because the third file was absent is worse than no comparison.

    The batch is the one calibration.yaml names (so a calibration written elsewhere with -o still
    finds its design), else the folder's parent -- <batch>/calib-<name>."""
    calib = Path(calib_dir).expanduser().resolve()
    if not calib.is_dir():
        raise FileNotFoundError(f"{calib}: missing (run `sherpa calibrate -b <batch> -N <name>` first)")
    manifest = _read_manifest(calib)
    record = _read_calibration(calib)
    batch_dir = Path(record["batch_dir"]) if record.get("batch_dir") and \
        Path(record["batch_dir"]).is_dir() else calib.parent
    donor = _donor(batch_dir, cfg.donor)

    design = code_categories(pd.read_csv(batch_dir / "completed_datasets.tsv", sep="\t", dtype={"uid": str}))
    parts, channels = [], []
    for ch in CHANNELS:
        t = _score_table(calib / "fit", ch, donor)
        if t is not None:
            parts.append(t)
            channels.append(ch)
    if not parts:
        raise FileNotFoundError(f"{calib / 'fit'}: no *_scores*.tsv for donor {donor}")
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

    # The joint table carries only the parameters that VARY in their own batch, so a parameter
    # the batch froze is simply absent from it. Joining on the design restores it at its
    # fixed value -- which is its posterior: a frozen parameter has a posterior of one point, and
    # dropping it would silently leave the strongest constraints out of the comparison.
    accepted: Dict[str, pd.DataFrame] = {}
    joint = pd.read_csv(calib / "jointfit" / f"pareto_{donor}.tsv", sep="\t", dtype={"uid": str})
    for col in joint.columns:
        if col.startswith("in_") and not col.startswith("in_joint_"):
            tag = col.removeprefix("in_").removeprefix("each_")
            accepted[tag] = joint.loc[joint[col], ["uid"]].merge(design, on="uid", how="inner")

    return BatchView(
        label=batch_dir.name,                   # placeholder; load_all assigns the real B1..Bn
        path=batch_dir, calib=calib, donor=donor, design=design, scores=scores,
        thresholds=_thresholds(manifest), accepted=accepted,
        changing=list(prm.detect_changing_params(design)),
        n_cells=int(design["n_cells"].iloc[0]) if "n_cells" in design.columns else 0,
        seed_zero=int(design["seed_zero"].iloc[0]) if "seed_zero" in design.columns else None,
        channels=tuple(channels),
        calib_name=str(record.get("name") or manifest.get("name") or calib.name),
        experiments={t: str(e.get("sha256")) for t, e in (record.get("experiments") or {}).items()},
        settings=record.get("settings") or {},
    )



def _check_comparable(views: Sequence[BatchView]) -> None:
    """Refuse to draw two batches on one axis unless they were scored against the same
    experiments, and say so when a second-order difference remains.

    HARD (raises): the experiments themselves, when both calibrations recorded them
    (calibration.yaml: sha256 of each file scored) -- two curves with the same number of timepoints
    have the same thresholds and are still not the same data. The scoring settings (--sem,
    --smoothing-dlc...): they change every chi^2. Then the acceptance thresholds,
    which catch the rest: chi2_{n,0.95} depends only on the number of experimental timepoints (and
    chromosomes), so a mismatch means one batch was scored against a different curve -- its
    distances are simply not the same quantity.

    SOFT (warns): the filament, the donors, the bins... that differ, since a comparison may be made
    to see their effect. And n_cells. It enters sigma through the sim's own binomial noise
    (score.sigma), so two batches run with different n_cells have slightly different chi^2
    denominators. The term is small next to the reported replicate spread, and both are clipped
    by the same weight band, so the distances stay comparable -- but the reader is told, and the
    per-batch n_cells is written into batches.tsv rather than left to be discovered.
    """
    ref = views[0]
    for v in views[1:]:
        diff = sorted(t for t in set(ref.experiments) & set(v.experiments)
                      if ref.experiments[t] != v.experiments[t])
        if diff:
            raise ValueError(
                f"{v.label} ({v.calib_name}) and {ref.label} ({ref.calib_name}) were calibrated on "
                f"different {', '.join(diff)} files: their chi^2 are not distances to the same data")
        scored = {k: (ref.settings[k], v.settings[k]) for k in ref.settings
                  if k != "donors" and k in v.settings and ref.settings[k] != v.settings[k]}
        if scored:
            raise ValueError(
                f"{v.label} ({v.calib_name}) and {ref.label} ({ref.calib_name}) were not scored in the "
                f"same way {scored}: their chi^2 are not comparable")
        common = set(ref.thresholds) & set(v.thresholds)
        bad = {k: (ref.thresholds[k], v.thresholds[k]) for k in sorted(common)
               if not np.isclose(ref.thresholds[k], v.thresholds[k], rtol=1e-9, atol=0.0)}
        if bad:
            raise ValueError(
                f"{v.label} and {ref.label} have different acceptance thresholds {bad}: they were "
                f"scored against different experimental curves, so their chi^2 are not comparable")
        if v.donor != ref.donor:
            raise ValueError(f"{v.label} scored donor {v.donor}, {ref.label} scored {ref.donor}")
        other = differences(read_config(ref.path), read_config(v.path), (*FREE, "parameters"))
        if other:
            log("WARN", "CMP", f"{ref.label} and {v.label} were not simulated in the same way: "
                               + "; ".join(f"{key}: {change}" for key, change in other.items()))
    n_cells = {v.label: v.n_cells for v in views}
    if len(set(n_cells.values())) > 1:
        log("WARN", "CMP", f"n_cells differs across batches {n_cells}: the sim-noise term of "
                           f"sigma differs slightly, so the chi^2 scales are close but not identical")
    chans = {v.label: tuple(v.channels) for v in views}
    if len(set(chans.values())) > 1:
        log("WARN", "CMP", f"not every batch scored the same observables {chans}: only the "
                           f"observables common to all are compared")


def load_all(cfg) -> List[BatchView]:
    """Every batch, in the order given on the command line -- which IS the chain order (batch 1
    then batch 2 then batch 3 ...), because every figure reads left to right as "what the previous
    batch taught us".

    Labelled B1, B2, ..., Bn by that same order unless --labels overrides it: a label guessed out
    of the directory name works for as long as every directory happens to carry one and no two
    collide, and silently stops working the day a batch does not fit the pattern -- B1..Bn always
    works, for any number of batches, whatever they are called on disk."""
    views = [load_batch(c, cfg) for c in cfg.calib_dirs]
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


def common_channels(views: Sequence[BatchView]) -> List[str]:
    """The observables every batch scored, in the canonical order. A channel one batch is missing
    is dropped from the comparison rather than drawn with a hole."""
    keep = set(views[0].channels)
    for v in views[1:]:
        keep &= set(v.channels)
    return [c for c in CHANNELS if c in keep]
