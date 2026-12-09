from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sherpa.utils import rename_legacy_params

# The commitment stage lives on a NASCENT D-loop: kdext (extension = recombination, terminal,
# gated by joint_l_min + reject_stringency_S) races koff2 (flat spontaneous reversal). This sweep
# turns the two rates that set that race and reads what it costs -- how long a nascent D-loop
# lives, how many form and reverse before one commits, and on which donor it lands.
#
# Occupancy is cropped at recombination (Tracker._finalize), so every per-cell count below is
# over the cell's PRE-OUTCOME lifetime: n_kdloop / n_koff2 are literally "D-loops formed" and
# "D-loops reversed" BEFORE the commit, which is exactly the turnover the question asks for.
_STATS = ("n_kon", "n_koff1", "n_koff2", "n_kdloop", "n_kext", "n_recomb", "n_moves",
          "n_dloops", "n_ontarget_dloops", "n_offtarget_dloops",
          "avg_dloop_stay", "avg_dloop_size")
# recomb_donor is the string name of the donor the terminal commit landed on, or empty/NaN when
# the cell never recombined. LYS2 = the one target donor; "H" = the off-target pool.
_DONOR_COL = "recomb_donor"
_EVENTS = ("t_1st_dloop", "t_recombination")

# what a jointfit/pareto_<donor>.tsv can be ranked on, in the order the pipeline writes them
OBSERVABLES = ("dlc", "dle", "4c2h", "4c4h")


def _param_leaves(root):
    return sorted({Path(dp) for dp, _, fn in os.walk(root) if "parameters_space.tsv" in fn})


def _agg_dir(uid_dir):
    """Where one sim's aggregated records sit. This batch is stored UNARCHIVED (no per-uid tar),
    so the reduced npz/tsv live under <uid>/records/aggregated/ directly."""
    return Path(uid_dir) / "records" / "aggregated"


def _uid2dir_from_root(root):
    """{uid: records/aggregated} for every simulated uid physically stored under `root`, whatever
    the intermediate layout (a bare batch, or its part_*/shard_* leaves)."""
    out = {}
    for leaf in _param_leaves(root):
        for d in leaf.iterdir():
            if d.is_dir() and _agg_dir(d).is_dir():
                out[d.name] = str(_agg_dir(d))
    return out


def _record_roots(root):
    """Where the per-uid records live. A merged/analysis batch (the `...M` layout) keeps no records
    of its own; its merge_report.json names the source batch roots that do -- so pointing -b at the
    calibrated batch still finds the summary_stats it was merged from."""
    if _uid2dir_from_root(root):
        return [root]
    mr = root / "merge_report.json"
    if mr.is_file():
        roots = json.loads(mr.read_text()).get("batch_roots", [])
        return [Path(r).expanduser() for r in roots] or [root]
    return [root]


def _find_config(root):
    for name in ("config.yaml",):
        if (root / name).is_file():
            return root / name
    for leaf in _param_leaves(root):
        ymls = [y for y in leaf.rglob("*.yaml") if y.name not in ("bins_meta.yaml",)]
        if ymls:
            return ymls[0]
    return None


def resolve_batch(batch_dir):
    """One batch -> (params, {uid: agg_dir}, fil, donor, n_cells, dt).

    Records are plain directories (this sweep's data is unarchived): uid2dir maps each uid to its
    records/aggregated folder. -b may point either at the batch that holds the records, or at the
    merged `...M` batch whose merge_report.json points back to them; both resolve the same records."""
    root = Path(batch_dir).expanduser().resolve()
    leaves = _param_leaves(root)
    if not leaves:
        raise FileNotFoundError(f"no parameters_space.tsv under {root}")

    dfp = pd.concat([rename_legacy_params(pd.read_csv(l / "parameters_space.tsv", sep="\t", dtype={"uid": str}))
                     for l in leaves], ignore_index=True).drop_duplicates(subset="uid")

    uid2dir = {}
    for rr in _record_roots(root):
        uid2dir.update(_uid2dir_from_root(rr))

    cfg_path = _find_config(root)
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8")) if cfg_path else {}
    fil = cfg.get("filament", {}).get("name", "LY")
    donors = [d["name"] for d in cfg.get("donors", [])] or ["LYS2"]
    n_cells = int(dfp["n_cells"].iloc[0]) if "n_cells" in dfp.columns else 0
    dt_s = float(dfp["dt"].iloc[0]) if "dt" in dfp.columns else 1.0
    return dfp, uid2dir, fil, donors[0], n_cells, dt_s


def find_pareto(batch_dir, donor="LYS2"):
    """The jointfit pareto table this batch carries, if any (calib-<name>/jointfit/pareto_<donor>.tsv).
    Lets -b at a calibrated batch pick up its own fit scores without a separate --pareto path.
    A batch calibrated more than once has one table per calibration, and which one to draw is not
    a guess this function makes: it then asks for --pareto."""
    root = Path(batch_dir).expanduser().resolve()
    found = sorted(root.glob(f"calib-*/jointfit/pareto_{donor}.tsv"))
    if len(found) > 1:
        raise ValueError(f"{root} has {len(found)} calibrations "
                         f"({', '.join(p.parents[1].name for p in found)}): pick one with "
                         f"--pareto <batch>/calib-<name>/jointfit/pareto_{donor}.tsv")
    return str(found[0]) if found else None


def changing_params(dfp, ignore=("uid", "n_cells", "capture_every", "capture_every_min",
                                 "seed_zero", "n_timepoints", "binning", "ksize")):
    return [c for c in dfp.columns if c not in ignore and dfp[c].dropna().nunique() > 1]


def levels(values, n=None):
    """The simulated levels of a parameter, thinned to n spread evenly across them."""
    lv = np.asarray(sorted(set(np.asarray(values, float))), float)
    if n is None or lv.size <= n:
        return list(lv)
    return list(lv[np.unique(np.round(np.linspace(0, lv.size - 1, n)).astype(int))])


def _thalf(curve):
    """Median time to the event among eventual doers: first index at 50% of the plateau."""
    plateau = float(curve[-1])
    if plateau <= 0:
        return np.nan
    idx = np.nonzero(curve >= 0.5 * plateau)[0]
    return float(idx[0]) if idx.size else np.nan


def _read_summary(agg_dir, fil):
    """Per-cell table of one sim: rows = cells, columns = the _STATS + recomb_donor."""
    p = Path(agg_dir) / f"{fil}_summary_stats.tsv.gz"
    s = pd.read_csv(p, sep="\t", index_col=0, compression="gzip").T
    for c in _STATS:
        if c in s.columns:
            s[c] = pd.to_numeric(s[c], errors="coerce")
        else:
            s[c] = np.nan
    s[_DONOR_COL] = s[_DONOR_COL].astype("string") if _DONOR_COL in s.columns else pd.NA
    return s


def _read_ecdf(agg_dir, fil):
    with np.load(Path(agg_dir) / f"{fil}_ecdf_aggr.npz") as z:
        return {k: np.asarray(z[k], float) for k in z.files}


def _q(series, q):
    s = series.dropna()
    return float(s.quantile(q)) if len(s) else np.nan


def reduce_sim(task):
    """One grid point -> one row of per-sim metrics. Everything conditional on recombination is
    taken over the cells that actually committed ("before recombining"), never over all cells."""
    uid, agg_dir, fil, donor, dt_s = task
    to_min = float(dt_s) / 60.0
    try:
        s = _read_summary(agg_dir, fil)
        ecdf = _read_ecdf(agg_dir, fil)
    except Exception as e:  # noqa: BLE001
        return {"uid": uid, "error": f"{type(e).__name__}: {e}"}

    n = float(len(s))
    rec = s[s["n_recomb"] > 0]
    n_rec = float(len(rec))
    dv = s[_DONOR_COL]
    n_lys2 = float((dv == donor).sum())
    n_offtarget = float((dv == "H").sum())
    lys2_cells = rec[dv.loc[rec.index] == donor]

    rec_row = {
        "uid": uid,
        "error": "",
        # --- yield: how much of the pathway completes ------------------------------------
        "p_dloop": float(ecdf.get("t_1st_dloop", [np.nan])[-1]) if "t_1st_dloop" in ecdf else np.nan,
        "p_rec": n_rec / n if n else np.nan,
        "p_lys2": n_lys2 / n if n else np.nan,
        "p_offtarget": n_offtarget / n if n else np.nan,
        # commitment fidelity: the terminal event lands on the target donor almost always -- the
        # size x heteroduplex gate (held fixed here) is what rejects the off-target ones, not these rates
        "recomb_fidelity": n_lys2 / n_rec if n_rec else np.nan,
        # --- turnover BEFORE recombining (conditional on the commit) ----------------------
        # n_kdloop = nascent D-loops formed; n_koff2 = nascent D-loops reversed. Each formed
        # D-loop either reverses (koff2) or commits, so these are the "attempts" and "failures"
        # of the commitment race, counted up to the winning attempt.
        "turnover_mean": float(rec["n_kdloop"].mean()) if n_rec else np.nan,
        "turnover_med": float(rec["n_kdloop"].median()) if n_rec else np.nan,
        "turnover_p90": _q(rec["n_kdloop"], 0.90),
        "dissoc_mean": float(rec["n_koff2"].mean()) if n_rec else np.nan,
        "dissoc_med": float(rec["n_koff2"].median()) if n_rec else np.nan,
        "dissoc_p90": _q(rec["n_koff2"], 0.90),
        "moves_med": float(rec["n_moves"].median()) if n_rec else np.nan,
        # --- on-target vs off-target at the turnover level (among cells that recombined on LYS2) --------
        # a cell churns through BOTH on-target (LYS2) and off-target (H) nascent D-loops; only the
        # on-target ones can commit, so the off-target ones are pure turnover the reversal has to clear.
        "ontarget_before_mean": float(lys2_cells["n_ontarget_dloops"].mean()) if len(lys2_cells) else np.nan,
        "ontarget_before_med": float(lys2_cells["n_ontarget_dloops"].median()) if len(lys2_cells) else np.nan,
        "offtarget_churn_mean": float(lys2_cells["n_offtarget_dloops"].mean()) if len(lys2_cells) else np.nan,
        "offtarget_churn_med": float(lys2_cells["n_offtarget_dloops"].median()) if len(lys2_cells) else np.nan,
    }
    # a per-cell mean D-loop lifetime is only meaningful where a D-loop exists
    m = s["n_dloops"] > 0
    rec_row["dloop_stay_min"] = float(np.nanmean(s.loc[m, "avg_dloop_stay"])) * to_min if m.any() else np.nan
    rec_row["dloop_size"] = float(np.nanmean(s.loc[m, "avg_dloop_size"])) if m.any() else np.nan

    for ev in _EVENTS:
        c = ecdf.get(ev)
        if c is None:
            continue
        rec_row[f"P__{ev}"] = float(c[-1])
        rec_row[f"th__{ev}"] = _thalf(c) * to_min       # minutes
    # the extra wait the commitment step adds on top of reaching a first D-loop
    if "th__t_recombination" in rec_row and "th__t_1st_dloop" in rec_row:
        rec_row["lag_commit"] = rec_row["th__t_recombination"] - rec_row["th__t_1st_dloop"]
    return rec_row


def build_table(batch_dir, cache=None, *, n_threads=8, recompute=False):
    dfp, uid2dir, fil, donor, n_cells, dt_s = resolve_batch(batch_dir)
    meta = dict(filament=fil, donor=donor, n_cells=n_cells, dt_seconds=dt_s,
                changing=changing_params(dfp))
    cache = Path(cache) if cache else None
    if cache and cache.is_file() and not recompute:
        return rename_legacy_params(pd.read_csv(cache, sep="\t", dtype={"uid": str})), meta

    tasks = [(u, uid2dir[u], fil, donor, dt_s) for u in dfp["uid"] if u in uid2dir]
    if int(n_threads) <= 1:
        rows = [reduce_sim(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=int(n_threads)) as ex:
            rows = list(ex.map(reduce_sim, tasks, chunksize=4))

    df = pd.DataFrame(rows)
    bad = df[df["error"].astype(bool)]
    if len(bad):
        print(f"[dext] {len(bad)} sims failed to read, e.g. {bad['error'].iloc[0]}")
        df = df[~df["error"].astype(bool)]
    df = df.drop(columns=["error"]).merge(dfp[["uid"] + meta["changing"]], on="uid", how="left")
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, sep="\t", index=False)
    return df, meta


def _calibration_grid(pareto_path, dfp, params):
    """(uid -> params) for the batch the pareto table was scored on. Read from that batch's own
    parameters_space.tsv when it is above the file (jointfit writes into <batch>/calib-<name>/), so a
    calibration run on a grid the sweep does not share still lands at its true rates."""
    for parent in list(Path(pareto_path).resolve().parents)[:4]:
        p = parent / "parameters_space.tsv"
        if p.is_file():
            d = rename_legacy_params(pd.read_csv(p, sep="\t", dtype={"uid": str}))
            if set(params) <= set(d.columns):
                return d[["uid", *params]].drop_duplicates(subset="uid")
    return dfp[["uid", *params]].drop_duplicates(subset="uid")


def load_pareto(pareto_path, observables, dfp, params):
    """A jointfit pareto table placed on the sweep's axes: one row per theta, its summed chi^2 over
    `observables`, and the (k_dext, k_off2) it was simulated at. The distances are chi^2 statistics,
    so they add -- the same sum the jointfit stage writes as d_joint_<members>, recomputed here for
    whatever subset the user asked for."""
    p = Path(pareto_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"pareto table not found: {p}")
    m = rename_legacy_params(pd.read_csv(p, sep="\t", dtype={"uid": str}))
    if "uid" not in m.columns:
        raise ValueError(f"{p.name}: no uid column, this is not a jointfit pareto table")

    cols = [f"d_{o}" for o in observables]
    missing = [o for o, c in zip(observables, cols) if c not in m.columns]
    if missing:
        have = sorted(c[2:] for c in m.columns
                      if c.startswith("d_") and not c.startswith("d_joint"))
        raise ValueError(f"{p.name}: no score for {', '.join(missing)} "
                         f"(scored observables: {', '.join(have) or 'none'})")

    m[cols] = m[cols].apply(pd.to_numeric, errors="coerce")
    n = len(m)
    m = m.dropna(subset=cols)
    if not len(m):
        raise ValueError(f"{p.name}: every row is missing at least one of {', '.join(cols)}")
    if len(m) < n:
        print(f"[dext]   pareto: {n - len(m)}/{n} theta dropped, unscored on one observable")
    m["d_joint"] = m[cols].sum(axis=1)
    flags = [f"in_{o}" for o in observables if f"in_{o}" in m.columns]
    if len(flags) == len(observables):
        # each observable inside its own chi2_95%: the strict reading, not the summed one
        m["in_each"] = np.logical_and.reduce([m[f].to_numpy(bool) for f in flags])

    keep = ["uid", "d_joint", *cols] + [c for c in ("in_each", "is_pareto") if c in m.columns]
    m = m[keep].merge(_calibration_grid(p, dfp, params), on="uid", how="inner")
    if not len(m):
        raise ValueError(f"{p.name}: no uid in common with the sweep -- "
                         f"is it the calibration of a different batch?")
    return m
