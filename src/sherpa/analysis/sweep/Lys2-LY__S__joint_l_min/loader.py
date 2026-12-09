from __future__ import annotations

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
    """Merge the part_*/ leaves of one batch -> (params, {uid: dir}, fil, donor, n_cells, dt)."""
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
            # the batch config is the one yaml that is neither bins_meta nor a per-uid file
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

    return {
        "P_assoc": plat(f"{donor}_t_1st_association"),
        # yield = the correct-donor plateau at each step
        "yield_dloop": Pd,
        "yield_recomb": Pr,
        # fidelity at nucleation is event-based (share of D-loops on the target donor); at the
        # commit step it is the plateau ratio, and recombination is terminal so that is exact
        "fidelity_dloop": ontarget / (ontarget + offtarget) if ontarget + offtarget > 0 else np.nan,
        "fidelity_recomb": Pr / Pr_any if Pr_any > 0 else np.nan,
        "leak_dloop": offtarget / n,
        "leak_recomb": (Pr_any - Pr) if np.isfinite(Pr_any) else np.nan,
        # given a correct D-loop, does the cell commit to it (the post-D-loop decision)
        "conv": Pr / Pd if Pd > 0 else np.nan,
        "ontarget_per_cell": ontarget / n,
        "offtarget_per_cell": offtarget / n,
        "n_dloops_per_cell": np.nansum(stat("n_dloops")) / n,
        "th_dloop": th(f"{donor}_t_1st_dloop"),
        "th_recomb": th(f"{donor}_t_recombination"),
    }


def build_table(batch_dir):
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
# The DLC side of the same grid. fidelity/yield above are read at the terminal event; the DLC
# assay measures the NASCENT joint instead -- the one kdext has not extended yet. Raising
# joint_l_min slows extension on every joint, LYS2's included, so the cell keeps its nascent
# D-loops longer and the population holds more of them: a higher, later DLC peak.
#
# <fil>_<donor>_dlc_crosslinked_aggr.npz stores that curve per crosslinker density: arr500 = the
# fraction of cells whose LYS2 joint is captured at 1 crosslink per 500 bp (Oh 2009, Piazza 2019,
# and the density the pipeline scores with), arr1 = raw hybrid bp per cell. Occupancy is cropped
# at recombination (Tracker._finalize), so the curve is nascent joint only.
_XC = 500


def _smooth(y, k):
    """Centred moving average of half-width k; the window shrinks at the edges (no padding bias).
    Same estimator the pipeline scores DLC with (analysis.pipeline.score._smooth)."""
    y = np.asarray(y, float)
    k = int(k)
    if k <= 0 or y.size < 3:
        return y
    ker = np.ones(2 * k + 1)
    return np.convolve(y, ker, mode="same") / np.convolve(np.ones_like(y), ker, mode="same")


def dlc_curve(uid_dir, fil, donor, xc=_XC):
    """The DLC assay curve of one sim: fraction of cells captured, per timepoint."""
    p = Path(uid_dir) / "records" / "aggregated" / f"{fil}_{donor}_dlc_crosslinked_aggr.npz"
    with np.load(p) as z:
        return np.asarray(z[f"arr{int(xc)}"], float)


def levels(values, n=None):
    """The simulated levels of a parameter, thinned to n spread evenly across them."""
    lv = np.asarray(sorted(set(np.asarray(values, float))), float)
    if n is None or lv.size <= n:
        return list(lv)
    return list(lv[np.unique(np.round(np.linspace(0, lv.size - 1, n)).astype(int))])


def dlc_by_level(batch_dir, param, values):
    """{level of `param`: mean DLC curve over the other knob}. Averaging across the sims that
    share a level is the same marginal the dose-response panels take, and it is also 18x the
    cells -- which is what makes a per-second stochastic curve readable."""
    dfp, uid2dir, fil, donor, _n, dt = resolve_batch(batch_dir)
    out = {}
    for v in values:
        uids = [u for u, x in zip(dfp["uid"], dfp[param]) if float(x) == float(v) and u in uid2dir]
        curves = [dlc_curve(uid2dir[u], fil, donor) for u in uids]
        if curves:
            out[float(v)] = np.mean(np.vstack(curves), axis=0)
    return out, float(dt)
