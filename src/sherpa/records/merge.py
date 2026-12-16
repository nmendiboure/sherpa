"""Gather the simulations of several batches (jobs, reruns) into one merged view.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import yaml

from sherpa.records.layout import discover_sim_leaves, is_uid_dir, scan_leaf_sims

# shard_K and part_K: the names of job_K in older batches
_JOB_RE = re.compile(r'^(?:job|shard|part)[_-]?\d+$', re.IGNORECASE)


def _classify_provenance(root: str, rel: str) -> Dict[str, Any]:
    """
    Derive provenance for a leaf located at ``rel`` under ``root``.

    layout:
      - "flat"   : the provided batch dir *is* the leaf (no sub-nesting)
      - "job"    : the leaf is one job of a grid or a scan (``job_*``)
      - "nested" : any other intermediate nesting (still fully recorded via src_rel)
    """
    chunk = os.path.basename(os.path.normpath(root))
    if rel in (".", ""):
        return {"layout": "flat", "src_root": chunk, "src_rel": ".",
                "chunk": chunk, "job": ""}

    parts = rel.split(os.sep)
    job = next((p for p in parts if _JOB_RE.match(p)), "")
    return {"layout": "job" if job else "nested", "src_root": chunk,
            "src_rel": rel, "chunk": chunk, "job": job}


def _find_one_yaml(leaf_dir: str) -> Optional[str]:
    """First ``*.yaml`` file directly inside ``leaf_dir`` (the run config)."""
    with os.scandir(leaf_dir) as it:
        for entry in it:
            if entry.is_file() and entry.name.endswith(".yaml"):
                return entry.path
    return None




def _clean_uid_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Treat ``uid`` as an opaque hex string; drop rows whose uid is not hex.

    NOTE: uids are 16-char hex (e.g. ``004b5290eef07934``). They must never be
    coerced through int/float -- that silently mangles or nulls valid uids.
    """
    if "uid" not in df.columns:
        raise KeyError("Expected a 'uid' column in the parameter table.")
    df = df.copy()
    df["uid"] = df["uid"].astype(str).str.strip()
    mask = df["uid"].map(is_uid_dir)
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


def merge_simulations(
        batch_roots: List[str],
        output_dir: str,
) -> Dict[str, Any]:
    """
    Merge several QMC / HPC batches into a single, analysis-ready directory
    *without relocating* the simulations.

    The simulations stay where they are; a ``manifest.tsv`` records, per uid, the
    absolute ``sim_path`` of its extracted ``<uid>/`` directory (``<leaf>/<uid>``),
    plus ``in_completed`` and the provenance (layout, chunk, job, source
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
        present = scan_leaf_sims(leaf)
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
