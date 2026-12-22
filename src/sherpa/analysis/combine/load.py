"""Read N calibration folders and put them on ONE theta axis.

Each folder is one construct (L, LY, L500, Ty1LTR-LY, ...) calibrated on its own data. What joins
them is the uid: it is the hash of the model parameters alone (design.parameters_uid leaves out
n_cells and seed_zero, and the filament and donors are not parameters), so batches run from one
`parameters` block simulate the same theta under the same uid. A theta missing from one batch (a
smaller budget, a failed sim) simply drops out; batches drawn from different designs share almost
nothing, and that is refused rather than combined on a handful of points.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

import sherpa.analysis.io.batch as io_batch
from sherpa.parameters import NOT_IN_UID, PARAMETERS
from sherpa.records.config import check_combinable, read_config

# the observables a calibration can score, in the order every table uses them
CHANNELS = ("dlc", "dle", "4c2h", "4c4h")


def log(level: str, tag: str, msg: str) -> None:
    print(f"[CMB] :: [{level:<5}] :: [{tag}] : {msg}", flush=True)


@dataclass
class CalibView:
    """One calibration folder, reduced to what the combination needs."""
    label: str                         # the construct, as it prefixes its observables (L -> L.dlc)
    calib: Path                        # <batch>/calib-<name>
    batch: Path
    name: str                          # the calibration's own name (DLC_JS, ...)
    filament: str
    donor: str
    observables: List[str]             # its own tags, canonical order: dlc, dle, 4c2h, 4c4h
    scores: pd.DataFrame               # uid + d_<obs>, exactly as its jointfit wrote them
    thresholds: Dict[str, float]       # chi2_{n,q} per observable
    dof: Dict[str, int]
    record: dict                       # its calibration.yaml
    design: pd.DataFrame               # the batch's theta table (uid + parameters)
    config: dict                       # its config.yaml: filament, donors, made_with
    sim_dirs: Dict[str, str] = field(default_factory=dict)

    def tag(self, obs: str) -> str:
        return f"{self.label}.{obs}"


def load_calibration(calib_dir) -> CalibView:
    calib = Path(calib_dir).expanduser().resolve()
    man_p, rec_p = calib / "run_manifest.json", calib / "calibration.yaml"
    if not man_p.is_file() or not rec_p.is_file():
        raise FileNotFoundError(f"{calib}: not a calibration folder (no run_manifest.json / "
                                f"calibration.yaml) -- run `sherpa calibrate -b <batch> -N <name>` first")
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    record = yaml.safe_load(rec_p.read_text(encoding="utf-8")) or {}
    jf = next((s for s in manifest.get("stages", []) if s.get("name") == "jointfit"
               and s.get("status") == "ok"), None)
    if jf is None:
        raise FileNotFoundError(f"{calib}: its jointfit stage has not run -- "
                                f"`sherpa calibrate -b <batch> -N {record.get('name', '<name>')}`")
    thresholds = {k[len("accept_"):]: float(v) for k, v in jf.items()
                  if k.startswith("accept_") and not k.startswith("accept_joint_")}
    observables = [c for c in CHANNELS if c in thresholds]
    dof = {k: int(jf[f"dof_{k}"]) for k in observables}

    batch = Path(record["batch_dir"]) if record.get("batch_dir") and \
        Path(record["batch_dir"]).is_dir() else calib.parent
    sim_dirs, design, filament, donors, _nc = io_batch.resolve_sim_dirs(batch)
    paretos = sorted((calib / "jointfit").glob("pareto_*.tsv"))
    if not paretos:
        raise FileNotFoundError(f"{calib / 'jointfit'}: no pareto_<donor>.tsv")
    if len(paretos) == 1:
        donor = paretos[0].name[len("pareto_"):-len(".tsv")]
    else:                                   # several donors scored: the batch's first, as the stages draw
        donor = donors[0]
    scores = pd.read_csv(calib / "jointfit" / f"pareto_{donor}.tsv", sep="\t", dtype={"uid": str})
    missing = [f"d_{k}" for k in observables if f"d_{k}" not in scores.columns]
    if missing:
        raise ValueError(f"{calib}: pareto_{donor}.tsv lacks {missing}; re-run its jointfit")
    return CalibView(label="", calib=calib, batch=batch, name=str(record.get("name") or calib.name),
                     filament=str(filament), donor=str(donor), observables=observables,
                     scores=scores[["uid"] + [f"d_{k}" for k in observables]],
                     thresholds={k: thresholds[k] for k in observables}, dof=dof, record=record,
                     design=design, config=read_config(batch), sim_dirs=sim_dirs)


def _assign_labels(views: List[CalibView], labels) -> None:
    """The filament names the constructs (L, LY, L500, Ty1LTR-LY): that is what differs between
    the batches of one design. Two calibrations of one construct (two labs' L curves) fall back on
    <filament>_<calibration>; anything still ambiguous needs --labels."""
    if labels:
        if len(labels) != len(views):
            raise ValueError(f"--labels has {len(labels)} entries for {len(views)} calibrations")
        names = [str(x) for x in labels]
    else:
        names = [v.filament for v in views]
        if len(set(names)) != len(names):
            names = [f"{v.filament}_{v.name}" for v in views]
    if len(set(names)) != len(names):
        raise ValueError(f"construct labels are not unique {names}: pass --labels")
    bad = [n for n in names if not n or any(ch in n for ch in "+./ ") or n == "all"
           or n.startswith("all-")]
    if bad:
        raise ValueError(f"labels {bad}: no '+', '.', '/', spaces, and not 'all' -- they name "
                         f"observables (L.dlc) and sets (all-L)")
    for v, n in zip(views, names):
        v.label = n


def load_all(calib_dirs: Sequence, labels=None) -> List[CalibView]:
    views = [load_calibration(c) for c in calib_dirs]
    _assign_labels(views, labels)
    if len({v.calib for v in views}) != len(views):
        raise ValueError("the same calibration folder is given twice")
    qs = {v.label: (v.record.get("settings") or {}).get("accept_quantile") for v in views}
    if len(set(qs.values())) > 1:
        raise ValueError(f"the calibrations use different acceptance quantiles {qs}: their "
                         f"thresholds are not the same test")
    for v in views[1:]:
        check_combinable(views[0].config, v.config, f"{views[0].label} and {v.label}")
    for v in views:
        log("INFO", v.label, f"{v.calib.parent.name}/{v.calib.name} · {len(v.scores)} theta · "
                             f"observables {v.observables} · donor {v.donor}")
    return views


def _fixed_values_that_differ(views: Sequence[CalibView]) -> str:
    """Why no uid is common: the parameters that hold one value in a batch and another elsewhere."""
    levels = {p: [sorted(v.design[p].unique()) for v in views] for p in PARAMETERS
              if p not in NOT_IN_UID and all(p in v.design for v in views)}
    return ", ".join(f"{p} ({' / '.join(', '.join(map(str, x)) for x in values)})"
                     for p, values in levels.items()
                     if any(len(x) == 1 for x in values) and any(x != values[0] for x in values))


def join(views: Sequence[CalibView], *, min_common: int
         ) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """(scores, design, changing) on the theta common to every batch.

    scores: uid + d_<label>.<obs> per observable of every calibration. design: those theta's
    parameters, the prior every posterior here is read against. changing: the parameters that vary
    among them."""
    uids = [set(v.scores["uid"]) for v in views]
    common = set.intersection(*uids)
    sizes = {v.label: len(u) for v, u in zip(views, uids)}
    if len(common) < int(min_common):
        pairs = "; ".join(f"{a.label}&{b.label}={len(ua & ub)}"
                          for i, (a, ua) in enumerate(zip(views, uids))
                          for b, ub in list(zip(views, uids))[i + 1:])
        raise ValueError(
            f"only {len(common)} theta are simulated in every batch (need >= {min_common}). "
            f"Per batch: {sizes}; pairwise: {pairs}. Fixed values that differ: "
            f"{_fixed_values_that_differ(views) or 'none, so another seed_zero or other lists'}. "
            f"Run every construct from ONE `parameters` block, so the same theta are in each")
    smallest = min(sizes.values())
    if len(common) < 0.5 * smallest:
        log("WARN", "CMB", f"{len(common)} common theta out of {sizes}: under half of the "
                           f"smallest batch -- the combination reads a fraction of each design")
    else:
        log("INFO", "CMB", f"{len(common)} theta common to every batch {sizes}")

    m = None
    for v in views:
        s = v.scores[v.scores["uid"].isin(common)].rename(
            columns={f"d_{k}": f"d_{v.tag(k)}" for k in v.observables})
        m = s if m is None else m.merge(s, on="uid", how="inner")

    ref = views[0].design
    design = ref[ref["uid"].isin(common)].drop_duplicates("uid").reset_index(drop=True)
    changing = list(io_batch.changing_params(design))
    # Same uid = same hashed parameters, so the designs must agree on every varying one. A
    # disagreement means a parameter that is not hashed -- check rather than trust.
    for v in views[1:]:
        other = v.design[v.design["uid"].isin(common)].drop_duplicates("uid").set_index("uid")
        mine = design.set_index("uid")
        for p in changing:
            if p in other.columns and not np.allclose(
                    mine[p].astype(float), other.loc[mine.index, p].astype(float), equal_nan=True):
                raise ValueError(f"{v.label}: parameter {p} differs from {views[0].label} for the "
                                 f"same uid -- the batches do not share one design")
    return m.reset_index(drop=True), design, changing
