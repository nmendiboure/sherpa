"""
Utility functions for genomic sequence analysis and simulation accessories tasks.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tarfile
import time
from os.path import isdir, isfile, join
from typing import Dict, Tuple, List, Any, Optional, Iterable

import re
import numpy as np
import pandas as pd
import yaml
from mpi4py import MPI

_UID_DIR_RE = re.compile(r'^[0-9a-f]+$')

def _is_uid_dir(name: str) -> bool:
    return bool(_UID_DIR_RE.match(name))

# ============================================================================
# MPI globals
# ============================================================================
COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()

# ----------------------------------------------------------------------------
# Parameter dictionary
# ----------------------------------------------------------------------------
# Primary user-facing inputs:
#   n_hours            target simulated duration (h)
#   dt                 integration timestep (s)
#   capture_every_min  recording stride (min)
#
# Derived (computed by kinetics.build_time_grid, echoed back into the
# parameters dict for traceability; do NOT vary them independently in
# Sobol / factorial sweeps):
#   n_timepoints   = snap(round(n_hours * 3600 / dt), multiple_of=capture_every)
#   capture_every  = round(capture_every_min * 60 / dt)            # in steps
#
# r_* are first-order rates in 1/min (nt/min for r_ext); kinetics.TimeGrid
# converts them to per-step probabilities (kon, koff1, ...).
DF_PARAMS = (
    pd.DataFrame(
        [
            # -------- param --------        # type      # cat
            ("capture_every",                "int",      "discrete"),
            ("capture_every_min",            "float",    "continuous"),
            ("dt",                           "float",    "continuous"),
            ("kmer_spacing",                 "int",      "discrete"),
            ("koff1_adj",                    "float",    "continuous"),
            ("koff1_clip_nt",                "int",      "discrete"),
            ("koff2_ref_nt",                 "int",      "discrete"),     # older batches
            ("l_half",                       "float",    "continuous"),
            ("l_mid",                        "float",    "continuous"),
            ("l_min",                        "int",      "discrete"),
            ("mm_gap_rad51",                 "int",      "discrete"),
            ("reject_stringency_S",          "float",    "continuous"),
            ("n_cells",                      "int",      "discrete"),
            ("n_hours",                      "float",    "continuous"),
            ("n_timepoints",                 "int",      "discrete"),
            ("t_cut_tau",                    "float",    "continuous"),
            ("r_resec",                      "float",    "continuous"),
            ("tau_open",                     "float",    "continuous"),
            ("r_on",                         "float",    "continuous"),
            ("r_off1",                       "float",    "continuous"),
            ("r_dloop",                      "float",    "continuous"),
            ("r_off2",                       "float",    "continuous"),   # older batches
            ("r_dext",                       "float",    "continuous"),
            ("n_dext",                       "int",      "discrete"),
            ("r_stop",                       "float",    "continuous"),
            ("r_elong",                      "float",    "continuous"),
            ("rdh54_per_kb",                 "float",    "continuous"),
            ("rdh54_blocks_elongation",      "bool",     "categorical"),
            ("r_jump1_max",                  "float",    "continuous"),
            ("r_jump2",                      "float",    "continuous"),
            ("shed_frags",                   "bool",     "categorical"),
            ("anchor_dloops",                "bool",     "categorical"),
            ("seed_zero",                    "int",      "categorical"),
        ],
        columns=["param", "type", "cat"],
    )
    .set_index("param")
    .sort_index()
)

# Rate- and density-like parameters that span decades and are sampled on a log grid. Analyses that
# need a natural scale (log-axis dose-responses, the sloppiness PCA) treat these in
# log10. Keep in sync with the QMC design's log-sampled parameters.
LOG_PARAMS = frozenset({
    "r_elong",
    "r_dloop",
    "r_on",
    "r_off1",
    "r_dext",
    "r_off2",
    "r_stop",
    "r_jump1_max",
    "r_jump2",
    "rdh54_per_kb",
})

MPL_CARLITO_FONT = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Carlito"],
    "font.cursive": ["Carlito"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Carlito",
    "mathtext.it": "Carlito:italic",
    "mathtext.bf": "Carlito:bold",

    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def crosslink_capture(bp, xc: int):
    """Probability that a cell with `bp` nt of heteroduplex at the donor is captured by the DLC
    assay: psoralen crosslinks fall as a Poisson process of density 1/xc along the DNA, and one
    crosslink in any of the cell's joints links the two molecules, so P = 1 - exp(-bp/xc).
    xc <= 1 is the reference channel: the raw bp, no capture model."""
    bp = np.asarray(bp, dtype=np.float64)
    return bp if xc <= 1 else -np.expm1(-bp / float(xc))


def apply_crosslinks(arr2d: np.ndarray, crosslinkers, n_cells) -> np.ndarray:
    """DLC curve per crosslinker density: (len(crosslinkers), timepoints), each the mean over
    `n_cells` of crosslink_capture(bp of that cell at that time).

    arr2d is [cells x timepoints] engaged bp, almost all zeros (a few % of cells hold a joint at
    any time) and capture(0) = 0, so only the non-zero entries are visited -- once, for every
    density. No dense float copy of the matrix is ever made."""
    rows, cols = np.nonzero(arr2d)
    vals = arr2d[rows, cols]
    out = np.zeros((len(crosslinkers), arr2d.shape[1]), dtype=np.float32)
    for i, xc in enumerate(crosslinkers):
        out[i] = np.bincount(cols, weights=crosslink_capture(vals, xc), minlength=arr2d.shape[1])
    out /= n_cells
    return out


def apply_crosslink(arr2d: np.ndarray, xc: int, n_cells) -> np.ndarray:
    """One density of apply_crosslinks."""
    return apply_crosslinks(arr2d, [xc], n_cells)[0]

def check_if_exists(path: str) -> None:
    """Check if the file exists"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

def cast_param_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure parameters in df using DF_PARAMS (global DataFrame with columns:
    ['type', 'min', 'max', 'step']):
      - correct dtype,
      - snapped to nearest 'step',
      - clamped within [min, max].
    """
    df = df.copy()

    for col, row in DF_PARAMS.iterrows():
        if col not in df.columns:
            continue

        typ  = row["type"]
        if typ == "bool":
            df[col] = df[col].map(lambda v: str(v).strip().lower() in ("true", "1"))
            continue
        vmin = row["min"]
        vmax = row["max"]
        step = row["step"]

        # --- parse to float first (safe, handles strings/NaN) ---
        s = pd.to_numeric(df[col], errors="coerce").astype(float)

        # --- snap to step if defined ---
        if pd.notna(step) and step > 0:
            arr  = s.to_numpy(copy=True)
            mask = ~np.isnan(arr)
            arr[mask] = np.round(arr[mask] / float(step)) * float(step)

            # float display precision consistent with step (inline)
            if isinstance(typ, str) and typ.lower() == "float":
                if step >= 1:
                    decimals = 0
                else:
                    with np.errstate(divide="ignore"):
                        # e.g., 1e-5 -> 5; capped to avoid float artifacts
                        decimals = int(max(0, min(12, -math.floor(math.log10(float(step))))))
                arr[mask] = np.round(arr[mask], decimals)

            s = pd.Series(arr, index=s.index)

        # --- final typing ---
        if isinstance(typ, str) and typ.lower() == "int":
            s = s.round().astype(int, copy=False)
        elif isinstance(typ, str) and typ.lower() == "float":
            s = s.astype(float, copy=False)

        # --- clamp to ranges if defined ---
        lo = float(vmin) if pd.notna(vmin) else None
        hi = float(vmax) if pd.notna(vmax) else None
        if lo is not None or hi is not None:
            s = s.clip(lower=lo if lo is not None else s.min(),
                       upper=hi if hi is not None else s.max())

        df[col] = s

    return df


def compress(folder: str, rm: bool = False):
    """Bundle the outputs of the simulation into an uncompressed .tar archive.

    The payload is ~96% .npz already written with savez_compressed, so gzip only
    re-scans incompressible data: measured ~9x slower for +8% size vs a plain tar.
    We therefore store (mode "w:") rather than "w:gz". Readers use "r:*"
    (auto-detect), so existing .tar.gz archives from older runs still extract.
    """
    start_time = time.time()
    with tarfile.open(folder + ".tar", "w") as ts_tar:
        ts_tar.add(folder, arcname="")

    if rm:
        shutil.rmtree(folder)

    elapsed = time.time() - start_time
    print(f"[UTL] :: [INFO ] :: [RANK{RANK}] : Simulation {os.path.basename(folder)} "
          f"archived to {folder}.tar in {elapsed:.2f} s", flush=True)


def detect_changing_params(df_params: pd.DataFrame) -> Dict[str, List[float]]:
    """
    Detect parameters that actually vary in the design.

    We ignore columns that are purely metadata / fixed:
    - uid
    - n_cells
    - capture_every
    """
    ignore_keys = ["uid", "n_cells", "capture_every", "seed_zero"]

    changing_params: Dict[str, List[float]] = {
        col: sorted(df_params[col].dropna().unique().tolist())
        for col in df_params.columns
        if df_params[col].nunique(dropna=True) > 1 and col not in ignore_keys
    }

    return changing_params

# ----------------------------------------------------------------------------
# Batch discovery & merge helpers
# ----------------------------------------------------------------------------
# Sliding-cursor QMC studies are laid out as
#   <batch_root>/shard_<k>/{parameters_space.tsv, completed_datasets.tsv, <uid>.tar.gz}
# and multi-node factorial studies (--n-parts) as
#   <batch_root>/part_<k>/{...}
# while a plain HPC run keeps everything flat in the batch root:
#   <batch_root>/{parameters_space.tsv, <uid>.tar.gz}
# The helpers below auto-detect the nesting depth so a single merge works for
# both, and record the layout (shard / hpc) as provenance.

_SHARD_RE = re.compile(r'^(?:shard|part)[_-]?\d+$', re.IGNORECASE)
_ARCHIVE_SUFFIXES = (".tar.gz", ".tgz", ".tar")


def _strip_archive_suffix(name: str) -> str:
    """``<uid>.tar.gz`` -> ``<uid>`` (a plain name is returned unchanged)."""
    for suf in _ARCHIVE_SUFFIXES:
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


def discover_sim_leaves(root: str) -> List[Tuple[str, str]]:
    """
    Walk ``root`` and return every *leaf batch* it contains, i.e. every directory
    holding a ``parameters_space.tsv`` (next to which the ``<uid>.tar.gz`` archives
    live). Layout-agnostic: it finds the leaves whatever the nesting depth, so it
    transparently handles a flat HPC run (leaf == root) and a sharded QMC study
    (``root/shard_k`` leaves), or any deeper nesting, with no special-casing.

    A leaf's subtree is pruned once found, so extracted ``<uid>/`` simulation
    directories are never mistaken for leaves.

    Returns a sorted list of ``(leaf_abspath, rel_path_from_root)``.
    """
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Batch directory does not exist: {root!r}")

    leaves: List[Tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        if "parameters_space.tsv" in filenames:
            leaves.append((dirpath, os.path.relpath(dirpath, root)))
            dirnames[:] = []  # leaf reached: do not descend into <uid>/ sim dirs
            continue
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]

    leaves.sort()
    return leaves


def _classify_provenance(root: str, rel: str) -> Dict[str, Any]:
    """
    Derive provenance for a leaf located at ``rel`` under ``root``.

    layout:
      - "hpc"    : the provided batch dir *is* the leaf (flat, no sub-nesting)
      - "shard"  : the leaf sits under a ``shard_*`` directory (sliding-cursor QMC)
      - "nested" : any other intermediate nesting (still fully recorded via src_rel)
    """
    chunk = os.path.basename(os.path.normpath(root))
    if rel in (".", ""):
        return {"layout": "hpc", "src_root": chunk, "src_rel": ".",
                "chunk": chunk, "shard": ""}

    parts = rel.split(os.sep)
    shard = next((p for p in parts if _SHARD_RE.match(p)), "")
    return {"layout": "shard" if shard else "nested", "src_root": chunk,
            "src_rel": rel, "chunk": chunk, "shard": shard}


def _find_one_yaml(leaf_dir: str) -> Optional[str]:
    """First ``*.yaml`` file directly inside ``leaf_dir`` (the run config)."""
    with os.scandir(leaf_dir) as it:
        for entry in it:
            if entry.is_file() and entry.name.endswith(".yaml"):
                return entry.path
    return None


def _scan_leaf_sims(leaf_dir: str) -> Dict[str, Dict[str, Any]]:
    """
    Enumerate the simulations physically present in ``leaf_dir``, recognising both
    compressed (``<uid>.tar.gz``) and already-extracted (``<uid>/``) forms.

    Returns ``{uid: {"archive_path", "sim_path", "extracted"}}`` where ``sim_path``
    is always ``<leaf_dir>/<uid>`` (the archive path stripped of ``.tar.gz``),
    valid whether or not the simulation is extracted yet.
    """
    sims: Dict[str, Dict[str, Any]] = {}
    with os.scandir(leaf_dir) as it:
        for entry in it:
            name = entry.name
            if entry.is_file() and name.endswith(_ARCHIVE_SUFFIXES):
                uid = _strip_archive_suffix(name)
                if not _is_uid_dir(uid):
                    continue
                rec = sims.setdefault(uid, {"archive_path": "", "sim_path": "", "extracted": False})
                rec["archive_path"] = entry.path
                rec["sim_path"] = os.path.join(leaf_dir, uid)
            elif entry.is_dir() and _is_uid_dir(name):
                rec = sims.setdefault(name, {"archive_path": "", "sim_path": "", "extracted": False})
                rec["sim_path"] = entry.path
                rec["extracted"] = True
    return sims


def _clean_uid_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Treat ``uid`` as an opaque hex string; drop rows whose uid is not hex.

    NOTE: uids are 16-char hex (e.g. ``004b5290eef07934``). They must never be
    coerced through int/float -- that silently mangles or nulls valid uids.
    """
    if "uid" not in df.columns:
        raise KeyError("Expected a 'uid' column in the parameter table.")
    df = df.copy()
    df["uid"] = df["uid"].astype(str).str.strip()
    mask = df["uid"].map(_is_uid_dir)
    n_bad = int((~mask).sum())
    if n_bad:
        print(f"[UTL] :: [WARN ] : dropping {n_bad} row(s) with a non-hex uid")
    return df[mask].reset_index(drop=True)


def _concat_dedup(parts: List[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate per-leaf frames and de-duplicate by uid (keep first), sorted."""
    parts = [p for p in parts if p is not None and not p.empty]
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(subset="uid", keep="first")
    return df.sort_values(by="uid").reset_index(drop=True)


def _first_value(df: pd.DataFrame, col: str):
    """First non-NA value of ``col``, or None if the column is absent/empty."""
    if col in df.columns and len(df) > 0:
        v = df[col].iloc[0]
        return None if pd.isna(v) else v
    return None


def get_unique_hashuid(data: dict, size: int = 16, used: set = None) -> str:
    """Return a hex string UID of `size` characters derived from `data`.

    `size` is the number of hex characters (default 16 = 64 bits of entropy).
    The parameter `force_seed` is excluded from the hash.
    If `used` is provided, the UID is guaranteed unique within that set.
    """
    exclude = ["force_seed"]
    data_string = "".join(sorted(f"{k}:{v}" for k, v in data.items() if k not in exclude))
    uid = hashlib.sha256(data_string.encode()).hexdigest()[:size]

    if used is not None:
        while uid in used:
            data_string += "_"
            uid = hashlib.sha256(data_string.encode()).hexdigest()[:size]
        used.add(uid)
    return uid


def uid_to_seed_int(uid: str) -> int:
    """Convert a hex UID string to a uint32 seed component.

    Takes the first 8 hex characters (32 bits) of the UID, giving a value in
    [0, 2^32 - 1] that can be combined with seed_zero and cell_id.
    """
    return int(uid[:8], 16)


def merge_simulations(
        batch_roots: List[str],
        output_dir: str,
) -> Dict[str, Any]:
    """
    Merge several QMC / HPC batches into a single, analysis-ready directory
    *without relocating* the simulations.

    The simulations stay where they are; a ``manifest.tsv`` records, per uid, the
    absolute ``sim_path`` of its extracted ``<uid>/`` directory (``<leaf>/<uid>``),
    plus ``in_completed`` and the provenance (layout shard/hpc, chunk, shard, source
    rel-path). Leaf batches are auto-detected under each root whatever the nesting
    depth. Run ``sherpa extract`` first -- the loader reads each sim from its dir.

    Outputs written under ``output_dir``:
      - ``completed_datasets.tsv`` : concatenation of every leaf's
        ``completed_datasets.tsv`` (uid + parameters), de-duplicated by uid --
        the ground-truth set of simulations that actually finished.
      - ``parameters_space.tsv``   : concatenation of every leaf's full plan.
      - ``manifest.tsv``           : uid -> absolute sim_path + provenance (see above).
      - ``config.yaml``            : lite config (filament / donors / plots).
      - ``merge_report.json``      : counts, provenance breakdown, anomalies.
    ``sherpa importance`` / ``sherpa calibrate`` later add ``importance/`` and
    ``calib-<name>/`` next to them.

    Parameters
    ----------
    batch_roots : explicit batch directories to merge (e.g. the three
        ``batch_qmc_*``). Each is recursively scanned for its leaf batches.

    Returns the merge report dict.
    """
    if not batch_roots:
        raise ValueError("merge_simulations requires at least one batch directory.")

    batch_roots = [os.path.abspath(b) for b in batch_roots]
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1) Discover leaf batches under every provided root (layout-agnostic)
    # ------------------------------------------------------------------
    leaves: List[Tuple[str, str, str]] = []  # (leaf_abspath, root_abspath, rel)
    for root in batch_roots:
        found = discover_sim_leaves(root)
        if not found:
            raise FileNotFoundError(
                f"No 'parameters_space.tsv' found anywhere under {root!r}."
            )
        for leaf, rel in found:
            leaves.append((leaf, root, rel))
        print(f"[UTL] :: [INFO ] : {os.path.basename(root)}: {len(found)} leaf batch(es)")

    # ------------------------------------------------------------------
    # 2) Per leaf: read tables, enumerate present sims, gather provenance
    # ------------------------------------------------------------------
    df_completed_parts: List[pd.DataFrame] = []
    df_params_parts:    List[pd.DataFrame] = []
    manifest_rows:      List[Dict[str, Any]] = []

    set_filaments, set_donors = set(), set()
    set_ntp, set_ksize, set_binning, set_seed = set(), set(), set(), set()
    list_yaml_data: List[dict] = []
    layout_counts:  Dict[str, int] = {}

    n_completed_missing = 0
    n_not_extracted     = 0

    for leaf, root, rel in leaves:
        prov = _classify_provenance(root, rel)
        layout_counts[prov["layout"]] = layout_counts.get(prov["layout"], 0) + 1

        params_file    = os.path.join(leaf, "parameters_space.tsv")
        completed_file = os.path.join(leaf, "completed_datasets.tsv")
        yaml_file      = _find_one_yaml(leaf)
        if yaml_file is None:
            raise FileNotFoundError(f"No .yaml configuration file found in {leaf}")

        df_params = _clean_uid_frame(pd.read_csv(params_file, sep="\t", dtype={"uid": str}))
        if os.path.isfile(completed_file):
            df_completed = _clean_uid_frame(pd.read_csv(completed_file, sep="\t", dtype={"uid": str}))
        else:
            df_completed = df_params.head(0)

        df_params_parts.append(df_params)
        df_completed_parts.append(df_completed)

        # consistency metadata (from the always-populated plan)
        for s, col in ((set_ntp, "n_timepoints"), (set_ksize, "ksize"),
                       (set_binning, "binning"), (set_seed, "seed_zero")):
            v = _first_value(df_params, col)
            if v is not None:
                s.add(int(v))

        with open(yaml_file, "r", encoding="utf-8") as f:
            yaml_data = yaml.safe_load(f)
        list_yaml_data.append(yaml_data)
        set_filaments.add(yaml_data["filament"]["name"])
        set_donors.add(",".join(d["name"] for d in yaml_data["donors"]))

        # discovered sims -> manifest rows (absolute <uid>/ dir kept in memory)
        present = _scan_leaf_sims(leaf)
        completed_uids = set(df_completed["uid"]) if "uid" in df_completed.columns else set()
        for uid, rec in present.items():
            manifest_rows.append({
                "uid": uid,
                "sim_path": rec["sim_path"],
                "in_completed": uid in completed_uids,
                **prov,
            })
            if not rec["extracted"]:
                n_not_extracted += 1

        present_uids = set(present.keys())
        n_completed_missing += len(completed_uids - present_uids)

        print(f"[UTL] :: [INFO ] : [{prov['src_root']}/{prov['src_rel']}] "
              f"plan={len(df_params)} completed={len(df_completed)} "
              f"present={len(present)} layout={prov['layout']}")

    # ------------------------------------------------------------------
    # 3) Cross-batch consistency checks
    # ------------------------------------------------------------------
    if len(set_filaments) > 1:
        raise ValueError(f"Mismatch in filament names across batches: {set_filaments}")
    if len(set_donors) > 1:
        raise ValueError(f"Mismatch in donors across batches: {set_donors}")
    if len(set_ntp) > 1:
        raise ValueError(f"Mismatch in n_timepoints across batches: {set_ntp}")
    if len(set_ksize) > 1:
        raise ValueError(f"Mismatch in k-mer size across batches: {set_ksize}")
    if len(set_binning) > 1:
        raise ValueError(f"Mismatch in binning across batches: {set_binning}")
    if len(set_seed) > 1:
        raise ValueError(
            f"Mismatch in seed_zero across batches: {set_seed}. "
            "QMC additivity requires a single shared seed_zero."
        )

    # ------------------------------------------------------------------
    # 4) Concatenate + de-duplicate by uid (hex-safe)
    # ------------------------------------------------------------------
    df_completed = _concat_dedup(df_completed_parts)
    df_params    = _concat_dedup(df_params_parts)

    df_manifest = pd.DataFrame(manifest_rows)
    n_dup_manifest = 0
    if not df_manifest.empty:
        dup = df_manifest.duplicated(subset="uid", keep="first")
        n_dup_manifest = int(dup.sum())
        if n_dup_manifest:
            print(f"[UTL] :: [WARN ] : {n_dup_manifest} duplicate uid(s) across leaves; "
                  "keeping first.")
        df_manifest = (df_manifest[~dup]
                       .sort_values(by="uid")
                       .reset_index(drop=True))

    # ------------------------------------------------------------------
    # 5) Write merged artifacts
    # ------------------------------------------------------------------
    os.makedirs(output_dir, exist_ok=True)
    df_completed.to_csv(os.path.join(output_dir, "completed_datasets.tsv"), sep="\t", index=False)
    df_params.to_csv(os.path.join(output_dir, "parameters_space.tsv"), sep="\t", index=False)
    df_manifest.to_csv(os.path.join(output_dir, "manifest.tsv"), sep="\t", index=False)

    base_yaml = list_yaml_data[0]
    lite_yaml = {
        "filament": base_yaml["filament"],
        "donors":   base_yaml["donors"],
        "plots":    base_yaml.get("plots", {}),
    }
    with open(os.path.join(output_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(lite_yaml, f, default_flow_style=False, sort_keys=False)

    report = {
        "batch_roots": batch_roots,
        "output_dir": output_dir,
        "n_leaves": len(leaves),
        "layout_counts": layout_counts,
        "n_completed": int(len(df_completed)),
        "n_plan": int(len(df_params)),
        "n_manifest_sims": int(len(df_manifest)),
        "n_duplicate_uids_dropped": n_dup_manifest,
        "n_completed_missing": int(n_completed_missing),
        "n_not_extracted": int(n_not_extracted),
        "filament": next(iter(set_filaments), None),
        "donors": next(iter(set_donors), None),
        "seed_zero": next(iter(set_seed), None),
        "ksize": next(iter(set_ksize), None),
        "binning": next(iter(set_binning), None),
        "n_timepoints": next(iter(set_ntp), None),
    }
    with open(os.path.join(output_dir, "merge_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("[UTL] :: [DONE ] : merge complete")
    print(f"    leaves merged      : {len(leaves)}  {layout_counts}")
    print(f"    completed (concat) : {len(df_completed)} unique uids")
    print(f"    plan (concat)      : {len(df_params)} unique uids")
    print(f"    manifest sims      : {len(df_manifest)}")
    if n_completed_missing:
        print(f"    [WARN] completed but absent on disk  : {n_completed_missing}")
    if n_not_extracted:
        print(f"    [WARN] not yet extracted ({n_not_extracted}) -- run `sherpa extract` first; "
              "the loader reads <uid>/ dirs")
    print(f"    output dir         : {output_dir}")
    return report


def _extract_archive(archive_path: str, dest_dir: str) -> None:
    """Extract ``<uid>.tar.gz`` into ``dest_dir`` (= ``<leaf>/<uid>``).

    Archives were written with ``arcname=""`` (relative members + a bare root
    entry); member names are normalised and the root entry dropped before
    extraction. Raises on any tar error so callers never delete a tar that did
    not extract cleanly.
    """
    os.makedirs(dest_dir, exist_ok=True)
    # r:* auto-detects the compression, so both new .tar and legacy .tar.gz read.
    with tarfile.open(archive_path, "r:*") as tar:
        safe = []
        for m in tar.getmembers():
            m.name = m.name.lstrip("/")
            if not m.name or m.name in (".", "./"):
                continue
            safe.append(m)
        try:
            tar.extractall(dest_dir, members=safe, filter="fully_trusted")
        except TypeError:
            tar.extractall(dest_dir, members=safe)  # Python < 3.12 (no filter kw)


def _extract_worker(task: Tuple[str, str, bool]) -> Tuple[str, bool, bool, Optional[str]]:
    """Extract one archive (idempotent) and, unless keep_tar, remove it on success."""
    archive_path, dest_dir, keep_tar = task
    try:
        already = os.path.isdir(dest_dir) and bool(os.listdir(dest_dir))
        if not already:
            _extract_archive(archive_path, dest_dir)
        ok = os.path.isdir(dest_dir) and bool(os.listdir(dest_dir))
        removed = False
        if ok and not keep_tar and os.path.isfile(archive_path):
            os.remove(archive_path)
            removed = True
        return (dest_dir, ok, removed, None)
    except Exception as e:  # noqa: BLE001
        return (dest_dir, False, False, f"{type(e).__name__}: {e}")


def extract_simulations(
        batch_roots: List[str],
        keep_tar: bool = False,
        workers: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Extract every ``<uid>.tar.gz`` found under the given batch roots into a sibling
    ``<uid>/`` directory (in place), so the loader can read ``<uid>/records/...``
    straight from disk. Layout-agnostic: leaves are auto-detected at any nesting
    depth (flat HPC or ``shard_*``), exactly like ``merge``.

    By default the archive is REMOVED after a successful extraction (set
    ``keep_tar=True`` to keep it). Removal is per-archive and only happens when that
    archive extracted without error -- a failed extraction never deletes its tar.

    Already-extracted sims are skipped (idempotent); their tar is still removed
    unless ``keep_tar``.
    """
    if not batch_roots:
        raise ValueError("extract_simulations requires at least one batch directory.")

    batch_roots = [os.path.abspath(b) for b in batch_roots]

    tasks: List[Tuple[str, str, bool]] = []
    n_no_archive = 0
    for root in batch_roots:
        leaves = discover_sim_leaves(root)
        if not leaves:
            raise FileNotFoundError(f"No 'parameters_space.tsv' found anywhere under {root!r}.")
        for leaf, _rel in leaves:
            for _uid, rec in _scan_leaf_sims(leaf).items():
                if not rec["archive_path"]:
                    n_no_archive += 1          # extracted-only sim, nothing to do
                    continue
                tasks.append((rec["archive_path"], rec["sim_path"], keep_tar))

    print(f"[UTL] :: [INFO ] : extract plan: {len(tasks)} archive(s) over "
          f"{len(batch_roots)} root(s)  keep_tar={keep_tar}  workers={workers or 'auto'}")
    if n_no_archive:
        print(f"[UTL] :: [INFO ] : {n_no_archive} sim(s) already extracted with no archive (skipped)")

    n_ok = n_fail = n_removed = 0
    if tasks:
        from concurrent.futures import ProcessPoolExecutor
        from tqdm import tqdm
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for dest, ok, removed, err in tqdm(
                    ex.map(_extract_worker, tasks), total=len(tasks),
                    desc="[EXTRACT]".ljust(18), unit="sim", ncols=120):
                if ok:
                    n_ok += 1
                    n_removed += int(removed)
                else:
                    n_fail += 1
                    print(f"[UTL] :: [ERROR] : extract failed for {dest}: {err}", flush=True)

    print("[UTL] :: [DONE ] : extraction complete")
    print(f"    extracted/ok : {n_ok}")
    print(f"    tar removed  : {n_removed}{'  (keep_tar)' if keep_tar else ''}")
    print(f"    failed       : {n_fail}")
    return {"n_tasks": len(tasks), "n_ok": n_ok, "n_failed": n_fail,
            "n_tar_removed": n_removed, "n_no_archive": n_no_archive,
            "keep_tar": bool(keep_tar)}


def rmtree(path: str):
    # Check if the path exists to avoid unnecessary errors from 'rm'.
    # os.path.lexists() is used to correctly handle broken symbolic links.
    if not os.path.lexists(path):
        print(f"[UTL] :: [INFO ] :: [RANK{RANK}] : Path does not exist, nothing to delete: {path}")
        return

    print(f"[UTL] :: [INFO ] :: [RANK{RANK}] : Deleting : {path}", flush=True)
    start_time = time.time()

    try:
        # Build the command. Using a list avoids shell injection vulnerabilities.
        command = ["rm", "-rf", path]

        # Execute the command.
        # check=True will raise a CalledProcessError if 'rm' returns a non-zero exit code.
        # This provides basic error handling.
        subprocess.run(command, check=True)

        end_time = time.time()
        duration_ms = (end_time - start_time) * 1000
        print(f"[UTL] :: [INFO ] :: [RANK{RANK}] : Successfully deleted. Took {duration_ms:.2f} ms.", flush=True)

    except subprocess.CalledProcessError as e:
        print(f"[UTL] :: [ERROR] :: [RANK{RANK}] :  Failed to delete {path}. 'rm' command failed with exit code {e.returncode}.", flush=True)
        print(f"[UTL] :: [ERROR] :: [RANK{RANK}] : Stderr: {e.stderr}", flush=True)
    except FileNotFoundError:
        # This can happen if the 'rm' command itself is not found in the system's PATH.
        print(f"[UTL] :: [ERROR] :: [RANK{RANK}] : 'rm' command not found. This function requires a Unix-like environment.", flush=True)
    except Exception as e:
        # Catch any other unexpected errors.
        print(f"[UTL] :: [ERROR] :: [RANK{RANK}] : An unexpected error occurred: {e}", flush=True)


def write_extract_script(path: str) -> None:
    """
    Write a bash script to extract all .tar / .tar.gz archives in parallel, each into its own folder.
    """
    script = """

#!/bin/bash

# Extract all .tar / .tar.gz archives in parallel, each into its own folder (named after the archive)

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 <directory_with_archives> <number_of_threads>"
  exit 1
fi

SOURCE_DIR=$1
THREADS=$2

PARALLEL_BIN=$(which parallel)

if [ -z "$PARALLEL_BIN" ]; then
  echo "Error: GNU parallel is not installed or not in PATH."
  exit 2
fi

if [ ! -d "$SOURCE_DIR" ]; then
  echo "Error: Directory '$SOURCE_DIR' does not exist."
  exit 3
fi

echo "Extracting archives from '$SOURCE_DIR' using $THREADS threads."

cd "$SOURCE_DIR" || exit 4

ls *.tar *.tar.gz 2> /dev/null | "$PARALLEL_BIN" -j "$THREADS" --eta '
  folder=$(basename {})
  folder=${folder%.tar.gz}
  folder=${folder%.tar}
  mkdir -p "$folder"
  tar -xf {} -C "$folder"
'

echo "Extraction completed."

"""

    with open(path, "w", encoding="utf-8") as f:
        f.write(script)


def rank_simulations(
    criteria: List[Tuple[str, str]],
    records: Optional[Dict[Any, Any] | List[Dict[str, Any]]] = None,
    df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Rank simulation results according to given criteria.

    Parameters
    ----------
    criteria : list of (column, order)
        Sorting instructions. Each tuple must be:
        - column name (str)
        - order: 'ascending' or 'descending'
        The list order defines sorting priority (first = highest priority).
    records : dict[id -> dict] OR list[dict], optional
        Simulation records. If a dict, values must themselves be dicts (columns).
        If provided, 'df' must be None.
    df : pd.DataFrame, optional
        Prebuilt DataFrame. If provided, 'records' must be None.

    Returns
    -------
    pd.DataFrame
        Sorted DataFrame (stable sort using mergesort).

    Raises
    ------
    ValueError
        - If both 'records' and 'df' are provided, or neither are.
        - If a sorting order is invalid.
    KeyError
        - If a column specified in 'criteria' is missing from the data.
    """
    # -- Exclusive input validation
    if (records is None and df is None) or (records is not None and df is not None):
        raise ValueError("Provide exactly one of 'records' OR 'df'.")

    # -- Build or normalize DataFrame
    if df is None:
        if isinstance(records, dict):
            if all(isinstance(v, dict) for v in records.values()):
                df = pd.DataFrame.from_dict(records, orient="index")
            else:
                raise ValueError("If 'records' is a dict, its values must be dicts (columns).")
        elif isinstance(records, list):
            if not all(isinstance(v, dict) for v in records):
                raise ValueError("If 'records' is a list, each element must be a dict (columns).")
            df = pd.DataFrame.from_records(records)
        else:
            raise ValueError("'records' must be a dict[id->dict] or a list[dict].")
    else:
        df = df.copy()  # avoid mutating caller’s DataFrame

    # -- Validate criteria and prepare sort
    if not isinstance(criteria, Iterable) or len(criteria) == 0:
        raise ValueError("'criteria' must be a non-empty list of (col, order).")

    cols: List[str] = []
    ascend: List[bool] = []
    for item in criteria:
        if not (isinstance(item, tuple) and len(item) == 2):
            raise ValueError("Each criterion must be a tuple (col, order).")
        col, order = item
        if order not in ("ascending", "descending"):
            raise ValueError(f"Invalid order '{order}' for column '{col}'. "
                             "Use 'ascending' or 'descending'.")
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found in the data.")
        cols.append(col)
        ascend.append(order == "ascending")

    # -- Stable sort
    sorted_df = df.sort_values(by=cols, ascending=ascend, kind="mergesort")
    return sorted_df