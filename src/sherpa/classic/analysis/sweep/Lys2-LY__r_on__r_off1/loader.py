from __future__ import annotations

import io
import os
import re
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# Occupancy is cropped at recombination (Tracker._finalize), so every rate below is per unit
# of the cell's PRE-OUTCOME lifetime, not per 8 h window.
_STATS = ("n_kon", "n_koff1", "n_kext", "n_time_intra", "n_time_inter",
          "n_dloops", "n_homologous_dloops", "n_heterologous_dloops",
          "avg_dloop_size", "avg_dloop_stay",
          "LYS2_n_dloops", "LYS2_avg_dloop_size", "LYS2_n_bp_total")
_EVENTS = ("t_1st_association", "t_1st_dloop", "t_recombination")

# what a jointfit/pareto_<donor>.tsv can be ranked on, in the order the pipeline writes them
OBSERVABLES = ("dlc", "dle", "4c2h", "4c4h")

_PART_RE = re.compile(r"^(?:shard|part)[_-]?\d+$", re.IGNORECASE)


def _read_members(tar_path, suffixes):
    out = {}
    with tarfile.open(tar_path, "r:*") as tf:
        for m in tf:
            if not m.isfile():
                continue
            name = m.name.lstrip("./").lstrip("/")
            for suf in suffixes:
                if name.endswith(suf):
                    fh = tf.extractfile(m)
                    if fh is not None:
                        out[suf] = fh.read()
                    break
    return out


def _param_leaves(root):
    return sorted({Path(dp) for dp, _, fn in os.walk(root) if "parameters_space.tsv" in fn})


def resolve_batch(batch_dir):
    """Merge the part_*/ leaves of one archived batch -> (params, {uid: tar}, fil, donor, n_cells, dt)."""
    root = Path(batch_dir).expanduser().resolve()
    leaves = _param_leaves(root)
    if not leaves:
        raise FileNotFoundError(f"no parameters_space.tsv under {root}")

    frames, uid2tar, cfg_path = [], {}, None
    for leaf in leaves:
        frames.append(pd.read_csv(leaf / "parameters_space.tsv", sep="\t", dtype={"uid": str}))
        for t in leaf.glob("*.tar"):
            uid2tar[t.stem] = str(t)
        for t in leaf.glob("*.tar.gz"):
            uid2tar[t.name[:-len(".tar.gz")]] = str(t)
        if cfg_path is None:
            ymls = list(leaf.glob("*.yaml"))
            cfg_path = ymls[0] if ymls else None

    dfp = pd.concat(frames, ignore_index=True).drop_duplicates(subset="uid")
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8")) if cfg_path else {}
    fil = cfg.get("filament", {}).get("name", "LY")
    donors = [d["name"] for d in cfg.get("donors", [])] or ["LYS2"]
    n_cells = int(dfp["n_cells"].iloc[0]) if "n_cells" in dfp.columns else 0
    dt_s = float(dfp["dt"].iloc[0]) if "dt" in dfp.columns else 1.0
    return dfp, uid2tar, fil, donors[0], n_cells, dt_s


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


def reduce_sim(task):
    uid, tar_path, fil, donor, dt_s = task
    to_min = float(dt_s) / 60.0
    try:
        blobs = _read_members(tar_path, (f"{fil}_summary_stats.tsv.gz", f"{fil}_ecdf_aggr.npz"))
        s = pd.read_csv(io.BytesIO(blobs[f"{fil}_summary_stats.tsv.gz"]),
                        sep="\t", index_col=0, compression="gzip")
        with np.load(io.BytesIO(blobs[f"{fil}_ecdf_aggr.npz"])) as z:
            ecdf = {k: np.asarray(z[k], float) for k in z.files}
    except Exception as e:  # noqa: BLE001
        return {"uid": uid, "error": f"{type(e).__name__}: {e}"}

    def col(k):
        if k not in s.index:
            return np.full(s.shape[1], np.nan)
        return pd.to_numeric(s.loc[k], errors="coerce").to_numpy(float)

    v = {k: col(k) for k in _STATS}
    n_cells = float(s.shape[1])
    lifetime_h = np.nansum(v["n_time_intra"] + v["n_time_inter"]) * to_min / 60.0
    probes = np.nansum(v["n_kon"])
    hom, het = np.nansum(v["n_homologous_dloops"]), np.nansum(v["n_heterologous_dloops"])

    # a D-loop size / lifetime averaged over cells that never made one is 0, not missing:
    # the per-cell means are only meaningful where a D-loop exists.
    def among_doers(key, mask_key):
        x, m = v[key], v[mask_key] > 0
        return float(np.nanmean(x[m])) if m.any() else np.nan

    rec = {
        "uid": uid,
        "error": "",
        # --- sampling (what the two rates actually produce) --------------------
        "probes_per_h": probes / lifetime_h if lifetime_h > 0 else np.nan,
        "probes_per_cell": probes / n_cells,
        # a sample ends either by release (koff1) or by extension into a D-loop attempt
        "release_frac": np.nansum(v["n_koff1"]) / probes if probes > 0 else np.nan,
        "ext_per_probe": np.nansum(v["n_kext"]) / probes if probes > 0 else np.nan,
        # --- what came out of the sampling ------------------------------------
        "dloops_per_cell": np.nansum(v["n_dloops"]) / n_cells,
        "hom_per_cell": hom / n_cells,
        "het_per_cell": het / n_cells,
        "fidelity": hom / (hom + het) if (hom + het) > 0 else np.nan,
        "lys2_dloops_per_cell": np.nansum(v["LYS2_n_dloops"]) / n_cells,
        "dloop_size": among_doers("avg_dloop_size", "n_dloops"),
        "dloop_stay_min": among_doers("avg_dloop_stay", "n_dloops") * to_min,
        "lys2_dloop_size": among_doers("LYS2_avg_dloop_size", "LYS2_n_dloops"),
    }
    for ev in _EVENTS:
        for prefix, key in (("", f"{donor}_{ev}"), ("any_", ev)):
            c = ecdf.get(key)
            if c is None:
                continue
            rec[f"{prefix}P__{ev}"] = float(c[-1])
            rec[f"{prefix}th__{ev}"] = _thalf(c) * to_min
    return rec


def build_table(batch_dir, cache=None, *, n_threads=8, recompute=False):
    dfp, uid2tar, fil, donor, n_cells, dt_s = resolve_batch(batch_dir)
    meta = dict(filament=fil, donor=donor, n_cells=n_cells, dt_seconds=dt_s,
                changing=changing_params(dfp))
    cache = Path(cache) if cache else None
    if cache and cache.is_file() and not recompute:
        return pd.read_csv(cache, sep="\t", dtype={"uid": str}), meta

    tasks = [(u, uid2tar[u], fil, donor, dt_s) for u in dfp["uid"] if u in uid2tar]
    if int(n_threads) <= 1:
        rows = [reduce_sim(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=int(n_threads)) as ex:
            rows = list(ex.map(reduce_sim, tasks, chunksize=4))

    df = pd.DataFrame(rows)
    bad = df[df["error"].astype(bool)]
    if len(bad):
        print(f"[kon] {len(bad)} sims failed to read, e.g. {bad['error'].iloc[0]}")
        df = df[~df["error"].astype(bool)]
    df = df.drop(columns=["error"]).merge(dfp[["uid"] + meta["changing"]], on="uid", how="left")
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, sep="\t", index=False)
    return df, meta


def load_ecdf(tar_path, fil, donor, events=_EVENTS):
    """The first-passage curves of one sim, {event: cumulative fraction of cells}."""
    blobs = _read_members(tar_path, (f"{fil}_ecdf_aggr.npz",))
    with np.load(io.BytesIO(blobs[f"{fil}_ecdf_aggr.npz"])) as z:
        return {ev: np.asarray(z[f"{donor}_{ev}"], float)
                for ev in events if f"{donor}_{ev}" in z.files}


def load_dloops(tar_path, fil):
    """Per-D-loop table of one sim (size, lifetime, donor, nucleation delay)."""
    blobs = _read_members(tar_path, (f"{fil}_dloops.tsv.gz",))
    return pd.read_csv(io.BytesIO(blobs[f"{fil}_dloops.tsv.gz"]), sep="\t", compression="gzip")


def _calibration_grid(pareto_path, dfp, params):
    """(uid -> params) for the batch the pareto table was scored on. Read from that batch's own
    parameters_space.tsv when it is still above the file (jointfit writes into <batch>/calib-<name>/),
    so a calibration run on a grid the sweep does not share still lands at its true rates."""
    for parent in list(Path(pareto_path).resolve().parents)[:4]:
        p = parent / "parameters_space.tsv"
        if p.is_file():
            d = pd.read_csv(p, sep="\t", dtype={"uid": str})
            if set(params) <= set(d.columns):
                return d[["uid", *params]].drop_duplicates(subset="uid")
    return dfp[["uid", *params]].drop_duplicates(subset="uid")


def load_pareto(pareto_path, observables, dfp, params):
    """A jointfit pareto table placed on the sweep's axes: one row per theta, its summed chi^2
    over `observables`, and the (r_on, koff1) it was simulated at.

    The distances are chi^2 statistics, so they add -- this is the same sum the jointfit stage
    writes as d_joint_<members>, recomputed here for whatever subset the user asked for.
    """
    p = Path(pareto_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"pareto table not found: {p}")
    m = pd.read_csv(p, sep="\t", dtype={"uid": str})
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
        print(f"[kon]   pareto: {n - len(m)}/{n} theta dropped, unscored on one observable")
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


def uid_at(dfp, uid2tar, values):
    """{(x, y): tar path} for the grid points matching a {param: value} dict of levels."""
    sub = dfp
    for k, v in values.items():
        sub = sub[np.isclose(sub[k].astype(float), float(v))]
    if not len(sub) or sub["uid"].iloc[0] not in uid2tar:
        return None
    return uid2tar[sub["uid"].iloc[0]]
