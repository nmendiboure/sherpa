from __future__ import annotations

# Three ONE-knob batches share this loader, one variant: LYS2 broken by a Ty1LTR insertion at its
# 5' end (Ty1LTR-LY). The insertion drags in a genome-wide family of Ty/LTR repeats that share REAL
# homology tracts (up to ~100 nt) with the filament, so the target donor (LYS2, chr2) now
# competes with hundreds of off-target sites that are NOT random mismatch -- they are true, short homologies.
# Each batch sweeps one discrimination knob with the other two held at the common baseline:
#   dloop_min_size (L_min)       -- nucleation size gate,   read at the D-LOOP step (before commit)
#   joint_l_min    (L_1/2)       -- post-D-loop size gate,  read at the RECOMBINATION step (commit)
#   reject_stringency_S (S)      -- divergence rejection,   read at the RECOMBINATION step (commit)
# resolve_batch/reduce_sim/build_table are the sweep-family loader (unchanged shape); build_all and
# baseline_state stitch the three batches into one comparison and pull the baseline D-loop landscape.

import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sherpa.utils import rename_legacy_params

# the events every sim archives, unprefixed = any donor, "LYS2_" prefixed = the target donor
_EVENTS = ("t_1st_association", "t_1st_dloop", "t_recombination")

_IGNORE = ("uid", "n_cells", "dt", "seed_zero", "capture_every", "capture_every_min",
           "n_timepoints", "binning", "ksize")

# The baseline of the analysis (Fig. 6): the dotted line of each dose-response, and the reference
# the bias figure and the star are read at (nearest simulated sim, which the summary names). The
# batches themselves hold the other knobs at 18 / 80 / 1.4; --ref-* overrides per run.
BASELINE = {"dloop_min_size": 21.0, "joint_l_min": 100.0, "reject_stringency_S": 1.4}

# Presentation order: nucleation gate first, then the two post-D-loop knobs.
PARAM_ORDER = ("dloop_min_size", "joint_l_min", "reject_stringency_S")


def _thalf(c):
    # median time to the event among the cells that reach it (first index at half the plateau)
    p = float(c[-1])
    if p <= 0:
        return np.nan
    i = np.nonzero(c >= 0.5 * p)[0]
    return float(i[0]) if i.size else np.nan


def _leaves(root):
    return sorted({Path(dp) for dp, _, fn in os.walk(root) if "parameters_space.tsv" in fn})


def resolve_batch(batch_dir):
    """One batch -> (params, {uid: dir}, fil, donor, n_cells, dt). The parameters_space.tsv sits at
    the batch root, the uid dirs are its children; the batch config is the one yaml that is neither
    bins_meta nor a 16-char per-uid file."""
    root = Path(batch_dir).expanduser().resolve()
    leaves = _leaves(root)
    if not leaves:
        raise FileNotFoundError(f"no parameters_space.tsv under {root}")

    frames, uid2dir, cfg = [], {}, None
    for leaf in leaves:
        frames.append(rename_legacy_params(pd.read_csv(leaf / "parameters_space.tsv", sep="\t", dtype={"uid": str})))
        for sub in leaf.iterdir():
            if sub.is_dir() and (sub / "records" / "aggregated").is_dir():
                uid2dir[sub.name] = sub
        if cfg is None:
            ymls = [p for p in leaf.glob("*.yaml") if p.stem != "bins_meta" and len(p.stem) != 16]
            cfg = yaml.safe_load(open(ymls[0], encoding="utf-8")) if ymls else {}

    dfp = pd.concat(frames, ignore_index=True).drop_duplicates(subset="uid")
    fil = (cfg or {}).get("filament", {}).get("name", "LY")
    donor = ((cfg or {}).get("donors") or [{"name": "LYS2"}])[0]["name"]
    dt = float(dfp["dt"].iloc[0]) if "dt" in dfp.columns else 1.0
    n_cells = int(dfp["n_cells"].iloc[0]) if "n_cells" in dfp.columns else 0
    return dfp, uid2dir, fil, donor, n_cells, dt


def changing_params(dfp):
    return [c for c in dfp.columns if c not in _IGNORE and dfp[c].dropna().nunique() > 1]


def _read(uid_dir, fil):
    agg = Path(uid_dir) / "records" / "aggregated"
    z = np.load(agg / f"{fil}_ecdf_aggr.npz")
    ecdf = {k: np.asarray(z[k], float) for k in z.files}
    s = pd.read_csv(agg / f"{fil}_summary_stats.tsv.gz", sep="\t", index_col=0, compression="gzip")
    return ecdf, s


def reduce_sim(uid_dir, fil, donor, dt):
    to_min = dt / 60.0
    ecdf, s = _read(uid_dir, fil)

    def stat(k):
        return pd.to_numeric(s.loc[k], errors="coerce").to_numpy(float) if k in s.index \
            else np.zeros(s.shape[1])

    def plat(k):
        c = ecdf.get(k)
        return float(c[-1]) if c is not None else np.nan

    def th(k):
        c = ecdf.get(k)
        return _thalf(c) * to_min if c is not None else np.nan

    n = float(s.shape[1])
    ontarget, offtarget = np.nansum(stat("n_ontarget_dloops")), np.nansum(stat("n_offtarget_dloops"))
    Pd, Pd_any = plat(f"{donor}_t_1st_dloop"), plat("t_1st_dloop")
    Pr, Pr_any = plat(f"{donor}_t_recombination"), plat("t_recombination")
    Pa, Pa_any = plat(f"{donor}_t_1st_association"), plat("t_1st_association")

    return {
        # --- reached / nucleated / committed, on the ON-TARGET donor (per cell) -----------------
        "P_assoc": Pa,
        "yield_dloop": Pd,
        "yield_recomb": Pr,
        # --- the same three, on ANY donor: the denominator that exposes the leak --------------
        "P_assoc_any": Pa_any,
        "yield_dloop_any": Pd_any,
        "yield_recomb_any": Pr_any,
        # --- fidelity: share landing on the target donor. At nucleation it is event-based
        # (share of D-loops on LYS2); at commit it is the plateau ratio, exact because
        # recombination is terminal (<= 1 per cell). --------------------------------------------
        "fidelity_dloop": ontarget / (ontarget + offtarget) if ontarget + offtarget > 0 else np.nan,
        "fidelity_recomb": Pr / Pr_any if Pr_any > 0 else np.nan,
        # --- leak: cells that extended an OFF-TARGET D-loop (a repeat) ---------------------------------------------
        "leak_dloop": offtarget / n,
        "leak_recomb": (Pr_any - Pr) if np.isfinite(Pr_any) else np.nan,
        # --- given a correct D-loop, does the cell commit to it (the post-D-loop decision) ------
        "conv": Pr / Pd if Pd > 0 else np.nan,
        "ontarget_per_cell": ontarget / n,
        "offtarget_per_cell": offtarget / n,
        "n_dloops_per_cell": np.nansum(stat("n_dloops")) / n,
        "th_dloop": th(f"{donor}_t_1st_dloop"),
        "th_recomb": th(f"{donor}_t_recombination"),
        # the horizon the plateaus are read at (end of the simulated window)
        "t_end_h": len(ecdf[f"{donor}_t_recombination"]) * dt / 3600.0,
    }


def build_table(batch_dir):
    """One batch -> (df, meta). df has one row per sim: the reduced metrics + the swept parameter."""
    dfp, uid2dir, fil, donor, n_cells, dt = resolve_batch(batch_dir)
    rows, miss = [], 0
    for u in dfp["uid"]:
        if u not in uid2dir:
            miss += 1
            continue
        try:
            r = reduce_sim(uid2dir[u], fil, donor, dt)
        except Exception as e:  # noqa: BLE001
            print(f"  {u}: {type(e).__name__}: {e}")
            miss += 1
            continue
        r["uid"] = u
        rows.append(r)

    changing = changing_params(dfp)
    df = pd.DataFrame(rows).merge(dfp[["uid"] + changing], on="uid", how="left")
    meta = dict(filament=fil, donor=donor, n_cells=n_cells, dt=dt, changing=changing, missing=miss)
    return df, meta


# =======================================================================================
# multi-batch stitching -- the three one-knob batches under one parent dir
# =======================================================================================
def discover_batches(parent):
    """Immediate children of `parent` that are batch dirs (carry a parameters_space.tsv). If parent
    IS itself a single batch, return it alone."""
    parent = Path(parent).expanduser().resolve()
    subs = sorted(d for d in parent.iterdir()
                  if d.is_dir() and (d / "parameters_space.tsv").exists())
    if not subs and (parent / "parameters_space.tsv").exists():
        subs = [parent]
    if not subs:
        raise FileNotFoundError(f"no batch (parameters_space.tsv) under {parent}")
    return subs


def build_all(parent):
    """{swept_param: (df, meta)} for every batch under `parent`, ordered by PARAM_ORDER then name."""
    out = {}
    for sub in discover_batches(parent):
        df, meta = build_table(sub)
        key = meta["changing"][0] if meta["changing"] else sub.name
        out[key] = (df, meta)
    order = {p: i for i, p in enumerate(PARAM_ORDER)}
    return dict(sorted(out.items(), key=lambda kv: (order.get(kv[0], 99), kv[0])))


def load_dloops(uid_dir, fil):
    """Per-D-loop arrays from one sim: (size, is_ontarget, recombined). is_ontarget == on-target, on a named
    donor (LYS2); the rest are off-target, on repeats, labelled 'Dispersed LTRs' on the figures."""
    import csv
    import gzip
    agg = Path(uid_dir) / "records" / "aggregated"
    tsv = agg / f"{fil}_dloops.tsv.gz"
    if not tsv.exists():                                   # tolerate a pre-gzip legacy batch
        tsv = agg / f"{fil}_dloops.tsv"
    _open = gzip.open if tsv.suffix == ".gz" else open
    sizes, is_ontarget, recomb = [], [], []
    with _open(tsv, mode="rt", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            sizes.append(int(row["size"]))
            is_ontarget.append(row["donor"] != "H")
            recomb.append(row["t_recombination"] not in ("", None))
    return dict(sizes=np.asarray(sizes, float),
                is_ontarget=np.asarray(is_ontarget, bool),
                recomb=np.asarray(recomb, bool))


def baseline_state(parent, ref=None, source=None):
    """The single sim whose FULL (dloop_min_size, joint_l_min, reject_stringency_S) triplet sits
    closest to the requested reference -- the black star / bias state, read off one real sim.

    Every sim carries its whole triplet in parameters_space.tsv (the two knobs it does not sweep are
    at their held YAML values), so "closest to the three references at once" is a nearest-neighbour
    over all sims of all batches, in each knob normalised by its tested span so the three weigh
    evenly. `ref` overrides BASELINE per knob; missing keys fall back to BASELINE. `source`, if given
    (a knob key), restricts the search to that batch's sims (a hard override of the 3D pick).

    Returns (dloops, row, triplet, swept): triplet is the chosen sim's {knob: value}, swept is the
    knob its batch varied."""
    ref = {**BASELINE, **(ref or {})}
    knobs = tuple(PARAM_ORDER)

    cands, frames = [], []
    for sub in discover_batches(parent):
        dfp, uid2dir, fil, donor, _, dt = resolve_batch(sub)
        chg = changing_params(dfp)
        swept = chg[0] if chg else None
        if not all(k in dfp.columns for k in knobs):
            continue
        frames.append(dfp)
        if source is not None and swept != source:
            continue
        for _, r in dfp.iterrows():
            if r["uid"] not in uid2dir:
                continue
            trip = {k: float(r[k]) for k in knobs}
            cands.append((trip, uid2dir[r["uid"]], fil, donor, dt, swept))
    if not cands:
        raise RuntimeError(f"no sims for source={source!r}" if source else "no readable sims")

    allp = pd.concat(frames, ignore_index=True)
    scale = {k: (float(pd.to_numeric(allp[k], errors="coerce").pipe(lambda c: c.max() - c.min()))
                 or 1.0) for k in knobs}

    def dist(trip):
        return sum(((trip[k] - ref[k]) / scale[k]) ** 2 for k in knobs) ** 0.5

    trip, uid_dir, fil, donor, dt, swept = min(cands, key=lambda c: dist(c[0]))
    dl = load_dloops(uid_dir, fil)
    row = reduce_sim(uid_dir, fil, donor, dt)
    return dl, row, trip, swept


# =======================================================================================
# the assay curves -- DLC and DLE on LYS2, per level of the swept knob
# =======================================================================================
# DLC: <fil>_<donor>_dlc_crosslinked_aggr.npz, arr500 = fraction of cells whose LYS2 joint is
# captured at 1 crosslink per 500 bp (the density the pipeline scores with). Occupancy is cropped at
# extension, so it is the nascent joint only. DLE: the ECDF of the first extension on LYS2, the
# curve the pipeline scores the WT DLE against (stages.FitStage, score.score_dle).
_XC = 500


def dlc_curve(uid_dir, fil, donor, xc=_XC):
    p = Path(uid_dir) / "records" / "aggregated" / f"{fil}_{donor}_dlc_crosslinked_aggr.npz"
    with np.load(p) as z:
        return np.asarray(z[f"arr{int(xc)}"], float)


def dle_curve(uid_dir, fil, donor):
    with np.load(Path(uid_dir) / "records" / "aggregated" / f"{fil}_ecdf_aggr.npz") as z:
        return np.asarray(z[f"{donor}_t_recombination"], float)


def curves_by_level(batch_dir, param, values=None):
    """{level of `param`: (DLC curve, DLE curve)} and dt. One sim per level in these one-knob
    batches; several sims at one level are averaged."""
    dfp, uid2dir, fil, donor, _n, dt = resolve_batch(batch_dir)
    if values is None:
        values = sorted(set(dfp[param].astype(float)))
    out = {}
    for v in values:
        uids = [u for u, x in zip(dfp["uid"], dfp[param]) if float(x) == float(v) and u in uid2dir]
        if uids:
            out[float(v)] = (np.mean([dlc_curve(uid2dir[u], fil, donor) for u in uids], axis=0),
                             np.mean([dle_curve(uid2dir[u], fil, donor) for u in uids], axis=0))
    return out, float(dt)


def all_curves(parent):
    """{swept_param: ({level: (dlc, dle)}, dt)} for every batch, in PARAM_ORDER."""
    out = {}
    for sub in discover_batches(parent):
        dfp = resolve_batch(sub)[0]
        chg = changing_params(dfp)
        if chg:
            out[chg[0]] = curves_by_level(sub, chg[0])
    order = {p: i for i, p in enumerate(PARAM_ORDER)}
    return dict(sorted(out.items(), key=lambda kv: (order.get(kv[0], 99), kv[0])))


def fit_scores(curves, n_cells, exp_dlc=None, exp_dle=None):
    """{swept_param: DataFrame(level, d_dlc, d_dle)}: chi^2 of each level's curve to the WT, scored
    exactly as the pipeline does (score.chi2_curve, its default band and DLC smoothing, the sim's
    own binomial noise over n_cells). A channel without a WT curve is NaN."""
    from sherpa.analysis.pipeline import score as SC
    from sherpa.analysis.pipeline.config import DLC_SMOOTHING_K
    out = {}
    for p, (by_level, _dt) in curves.items():
        rows = []
        for v, (dlc, dle) in sorted(by_level.items()):
            rows.append({p: v,
                         "d_dlc": SC.chi2_curve(dlc, exp_dlc, k_smoothing=DLC_SMOOTHING_K,
                                                n_cells=n_cells) if exp_dlc is not None else np.nan,
                         "d_dle": SC.score_dle(dle, exp_dle, n_cells=n_cells)
                         if exp_dle is not None else np.nan})
        out[p] = pd.DataFrame(rows)
    return out
