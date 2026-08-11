"""Batch -> tidy mobility table, reading the ARCHIVED .tar sims in place.

The mobility batches live under HPC/archive_factors/<batch>/part_*/ as one
uncompressed <uid>.tar per sim, never extracted (391 + 529 sims would be ~4 GB
on disk for a handful of small arrays each). tarfile reads the two members we
need straight into memory, so this module is the tar-shaped counterpart of
analysis.io.loader (which only knows extracted <uid>/ dirs).

One row per sim. Everything here is a POPULATION quantity computed from the
per-cell summary stats (32 stats x n_cells) and the aggregated first-passage
ECDFs -- no per-cell table ever leaves the worker.
"""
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

# Telegraph occupancy and contacts are cropped at the recombination time (see
# Tracker._finalize), so every "fraction of time" below is a fraction of the
# cell's PRE-OUTCOME lifetime, not of the 8 h window.
_STATS = ("n_moves", "n_time_intra", "n_time_inter", "n_time_at_dsb",
          "n_contacts", "n_contacts_intra", "n_contacts_inter",
          "n_dloops", "n_homologous_dloops", "n_heterologous_dloops")
_EVENTS = ("t_1st_association", "t_1st_dloop", "t_recombination")


# ---------------------------------------------------------------------------------------
# archive plumbing
# ---------------------------------------------------------------------------------------
def _read_members(tar_path, suffixes):
    """{suffix: bytes} for the members whose name ends with one of `suffixes`."""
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


_PART_RE = re.compile(r"^(?:shard|part)[_-]?\d+$", re.IGNORECASE)


def _param_leaves(root):
    """Every directory under `root` holding a parameters_space.tsv (a runnable batch leaf)."""
    return sorted({Path(dp) for dp, _, fn in os.walk(root) if "parameters_space.tsv" in fn})


def discover_grids(root):
    """[(name, dir)] for the sweep grids under a STUDY root.

    A study groups several grids that belong to one figure set:

        Lys2-LY__jump/Lys2-LY__r_jump1__tau_open/part_{0,1}/
        Lys2-LY__jump/Lys2-LY__r_jump1__r_jump2/part_{0,1}/

    A grid is the first path component under `root` that is not a part_*/shard_* dir;
    when the leaves sit directly under `root` (a plain single batch, parts or not),
    the root itself is the one grid. So the same call handles a study and a batch.
    """
    root = Path(root).expanduser().resolve()
    leaves = _param_leaves(root)
    if not leaves:
        raise FileNotFoundError(f"no parameters_space.tsv under {root}")
    grids = {}
    for leaf in leaves:
        parts = leaf.relative_to(root).parts
        head = next((p for p in parts if not _PART_RE.match(p)), None)
        grids.setdefault(head or root.name, root / head if head else root)
    return sorted(grids.items())


def resolve_batch(batch_dir):
    """Merge the part_*/ leaves of ONE archived grid.

    Returns (df_params, {uid: tar_path}, filament, donor, n_cells, dt_seconds).
    """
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
            ymls = [p for p in leaf.glob("*.yaml")]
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
    """Parameter columns that actually vary across the batch (seed excluded on purpose)."""
    return [c for c in dfp.columns
            if c not in ignore and dfp[c].dropna().nunique() > 1]


# ---------------------------------------------------------------------------------------
# per-sim reduce (runs in a worker; must stay module level and picklable)
# ---------------------------------------------------------------------------------------
def _thalf(curve):
    """Median time-to-event AMONG eventual doers: first index at 50% of the plateau.

    Decoupled from HOW MANY get there, so it reads as a speed even when the
    plateau is 0.2. NaN when the event never happens.
    """
    plateau = float(curve[-1])
    if plateau <= 0:
        return np.nan
    idx = np.nonzero(curve >= 0.5 * plateau)[0]
    return float(idx[0]) if idx.size else np.nan


def reduce_sim(task):
    """(uid, tar, filament, donor, dt_s) -> one dict of population mobility metrics."""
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
    lifetime = np.nansum(v["n_time_intra"] + v["n_time_inter"])   # steps, summed over cells
    away = np.nansum(v["n_time_intra"] + v["n_time_inter"] - v["n_time_at_dsb"])
    contacts = np.nansum(v["n_contacts"])
    # The filament starts confined and alternates out/back, so one CYCLE -- a jump1 out
    # plus the jump2 back -- costs two moves (a trailing unfinished one costs one).
    n_cycles = np.ceil(np.nan_to_num(v["n_moves"]) / 2.0)
    cycles = float(n_cycles.sum())

    hom, het = np.nansum(v["n_homologous_dloops"]), np.nansum(v["n_heterologous_dloops"])
    n_cells = float(s.shape[1])

    rec = {
        "uid": uid,
        "error": "",
        # --- realized mobility (what the three knobs actually produce) ---------
        "f_away": (away / lifetime) if lifetime > 0 else np.nan,
        "trans_contact_frac": (np.nansum(v["n_contacts_inter"]) / contacts) if contacts > 0 else np.nan,
        "n_cycles": float(np.median(n_cycles)),
        # a RATE, not a count: a cell that recombines at 60 min cannot have made 20 jumps,
        # so the raw count reads as "less mobile" exactly where mobility worked best.
        "moves_per_h": (np.nansum(v["n_moves"]) / (lifetime * to_min / 60.0)) if lifetime > 0 else np.nan,
        "away_min": (away / n_cells) * to_min,                    # min per cell, away from the DSB bin
        "dwell_min": (away / cycles) * to_min if cycles > 0 else np.nan,   # trans time per jump
        # MEASURED cycle time = 1/kjump1 + 1/kjump2, read off the trace rather than the
        # rates: kjump1 is gated by tau_open and so is not the constant the formula wants,
        # and the crop at recombination shortens the observation window. Total time over
        # total cycles folds both in.
        "cycle_min": (lifetime * to_min / cycles) if cycles > 0 else np.nan,
        # --- outcome on the true donor (ECDF plateau = fraction that EVER get there) --
        "n_dloops_per_cell": np.nansum(v["n_dloops"]) / n_cells,
        "hom_per_cell": hom / n_cells,
        "het_per_cell": het / n_cells,
        "fidelity": (hom / (hom + het)) if (hom + het) > 0 else np.nan,
    }
    for ev in _EVENTS:
        for prefix, key in (("", f"{donor}_{ev}"), ("any_", ev)):
            c = ecdf.get(key)
            if c is None:
                continue
            rec[f"{prefix}P__{ev}"] = float(c[-1])
            rec[f"{prefix}th__{ev}"] = _thalf(c) * to_min
    return rec


def build_table(batch_dir, *, n_threads=8):
    """One tidy row per sim of ONE grid (the tar pass is ~0.1 s/sim)."""
    dfp, uid2tar, fil, donor, n_cells, dt_s = resolve_batch(batch_dir)
    meta = dict(filament=fil, donor=donor, n_cells=n_cells, dt_seconds=dt_s,
                changing=changing_params(dfp))

    uids = [u for u in dfp["uid"] if u in uid2tar]
    tasks = [(u, uid2tar[u], fil, donor, dt_s) for u in uids]
    if int(n_threads) <= 1:
        rows = [reduce_sim(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=int(n_threads)) as ex:
            rows = list(ex.map(reduce_sim, tasks, chunksize=4))

    df = pd.DataFrame(rows)
    bad = df[df["error"].astype(bool)]
    if len(bad):
        print(f"[jump] {len(bad)} sims failed to read, e.g. {bad['error'].iloc[0]}")
        df = df[~df["error"].astype(bool)]
    df = df.drop(columns=["error"]).merge(dfp[["uid"] + meta["changing"]], on="uid", how="left")
    return df, meta


def build_study(grids, cache, *, n_threads=8, recompute=False):
    """{grid: (df, meta)} for every grid of a study, behind ONE cached table.

    The grids do not vary the same parameters, so the merged table carries a `grid`
    column and a NaN wherever a column belongs to the other grid; splitting it back
    drops those all-empty columns. One file rather than one per grid, because the
    study is what the figure set is about.
    """
    cache = Path(cache)
    if cache.is_file() and not recompute:
        merged = pd.read_csv(cache, sep="\t", dtype={"uid": str, "grid": str})
        if set(merged["grid"]) == {n for n, _ in grids}:
            out = {}
            for name, gdir in grids:
                dfp, _, fil, donor, n_cells, dt_s = resolve_batch(gdir)
                sub = merged[merged["grid"] == name].drop(columns=["grid"]).dropna(axis=1, how="all")
                out[name] = (sub, dict(filament=fil, donor=donor, n_cells=n_cells,
                                       dt_seconds=dt_s, changing=changing_params(dfp)))
            return out

    out, frames = {}, []
    for name, gdir in grids:
        df, meta = build_table(gdir, n_threads=n_threads)
        out[name] = (df, meta)
        frames.append(df.assign(grid=name))
    cache.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(cache, sep="\t", index=False)
    return out


# ---------------------------------------------------------------------------------------
# time-resolved slice (heavy: bins_aggr is 240 x n_bins per sim, so only ever a slice)
# ---------------------------------------------------------------------------------------
def load_timecourse(uid, tar_path, fil):
    """(contacts[n_captures x n_bins], bins_meta) for ONE sim."""
    blobs = _read_members(tar_path, (f"{fil}_bins_aggr.npz", "bins_meta.yaml"))
    with np.load(io.BytesIO(blobs[f"{fil}_bins_aggr.npz"])) as z:
        contacts = np.asarray(z["contacts"], float)
    meta = yaml.safe_load(io.BytesIO(blobs["bins_meta.yaml"]))
    return contacts, meta


def load_bins_meta(tar_path):
    """bins_meta.yaml alone -- the chromosome layout, without touching the 5 MB arrays."""
    blobs = _read_members(tar_path, ("bins_meta.yaml",))
    return yaml.safe_load(io.BytesIO(blobs["bins_meta.yaml"]))


def load_4c(uid, tar_path, fil):
    """profiles_4c[n_steps x n_bins] for ONE sim (the population 4C at each capture hour)."""
    blobs = _read_members(tar_path, (f"{fil}_4c_profiles_aggr.npz",))
    with np.load(io.BytesIO(blobs[f"{fil}_4c_profiles_aggr.npz"])) as z:
        return np.asarray(z["profiles_4c"], float)


def chrom_layout(meta):
    """Chromosome boundaries / midpoints / the DSB and donor bins, from bins_meta.yaml."""
    names = [str(x) for x in meta.get("bins_names", [])]
    chroms = [n.split(":")[0] for n in names]
    bounds = [0] + [i for i in range(1, len(chroms)) if chroms[i] != chroms[i - 1]] + [len(chroms)]
    order = [chroms[bounds[k]] for k in range(len(bounds) - 1)]
    mids = [(bounds[k] + bounds[k + 1]) / 2 for k in range(len(bounds) - 1)]
    dsb_idx = int(meta.get("dsb_bin_id", -1))
    dsb_chrom = chroms[dsb_idx] if 0 <= dsb_idx < len(chroms) else None
    donor_bins = [str(b) for b in (meta.get("donor_LYS2_bins") or [])]
    donor_idx = [names.index(b) for b in donor_bins if b in names]
    return dict(names=names, chroms=np.array(chroms), bounds=bounds, order=order, mids=mids,
                dsb_idx=dsb_idx, dsb_chrom=dsb_chrom, donor_idx=donor_idx)
