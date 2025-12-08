"""
Utility functions for genomic sequence analysis and simulation accessories tasks.
"""
from __future__ import annotations

import copy
import hashlib
import math
import os
import re
from os.path import isdir, isfile, join
import shutil
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple, List, Any, Optional, Iterable

import numpy as np
import pandas as pd
import yaml
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from mpi4py import MPI

# ============================================================================
# MPI globals
# ============================================================================
COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()

DF_PARAMS = pd.DataFrame(
    [
        # -------- name ---------------     type        min             max             step --------
        ("capture_every",                   "int",      10.0,           200.0,          10.0),
        ("cis_window",                      "int",      50_000.0,       400_000.0,      25_000.0),
        ("gamma_k",                         "int",      2.0,            4.0,            1.0),
        ("gamma_theta",                     "int",      200.0,          500.0,          50.0),
        ("kext",                            "float",    1.0e-3,         0.9,            1.0e-4),
        ("kjump",                           "float",    1.0e-4,         1.0e-1,         1.0e-5),
        ("koff1",                           "float",    1.0e-4,         1.0e-1,         1.0e-5),
        ("koff2",                           "float",    1.0e-4,         1.0e-1,         1.0e-5),
        ("kon",                             "float",    1.0e-4,         1.0e-1,         1.0e-5),
        ("kre",                             "float",    1.0e-4,         1.0e-1,         1.0e-5),
        ("mismatch_gap",                    "int",      1.0,            10.0,           1.0),
        ("n_cells",                         "int",      1.0,            10_000.0,       100.0),
        ("n_rad54",                         "int",      1.0,            40.0,           1.0),
        ("n_rdh54",                         "int",      0.0,            40.0,           1.0),
        ("n_timepoints",                    "int",      1000.0,         100_000.0,    100.0),
        ("rad54_footprint",                 "int",      1.0,            15.0,           1.0),
        ("reset_lvl",                       "int",      0.0,            2.0,            1.0),
        ("seed_zero",                       "int",      0.0,            100_000.0,      1.0),
    ],
    columns=["param", "type", "min", "max", "step"],
).set_index("param")



#  -- YAML flow style for lists --
# Register a tiny wrapper to force inline "[a, b, c]" just for our param lists
class _FlowList(list):
    pass

def _flowlist_representer(dumper, data):
    # force inline [a, b, c] style for this specific list type
    return dumper.represent_sequence('tag:yaml.org,2002:seq', data, flow_style=True)

# IMPORTANT: register on SafeDumper (since we use safe_dump)
yaml.SafeDumper.add_representer(_FlowList, _flowlist_representer)


def apply_crosslink(arr2d: np.array, xc: int, n_cells)-> np.array:
    if xc > 1:
        mat2d_prob = (arr2d / xc).astype(np.float32, copy=False)
        np.minimum(mat2d_prob, 1, out=mat2d_prob)
    else:
        mat2d_prob = arr2d.astype(np.float32, copy=False)

    mat1d = np.sum(mat2d_prob, axis=0, dtype=np.float32)
    mat1d /= n_cells

    return mat1d


def build_shuffled_df(
    stats_dict: dict[int, pd.DataFrame],
    changing_params: Iterable[str],
    df_params: pd.DataFrame,
    n_sample: int | None = None,
) -> pd.DataFrame:
    # Prepare a fast lookup of parameters per uid
    param_cols = list(changing_params)
    params_lookup = (
        df_params[["uid", *param_cols]]
        .assign(uid=lambda d: d["uid"].astype(int))
        .drop_duplicates("uid")
        .set_index("uid")
    )

    frames: list[pd.DataFrame] = []

    for uid, df in stats_dict.items():
        # Keep only rows whose index contains 'dloop'
        if df.index.dtype == object:
            mask = pd.Series(df.index, index=df.index, dtype="object").str.contains("dloop", na=False)
            sub = df.loc[mask]
        else:
            # Fallback if index is not object-like
            sub = df.loc[[i for i in df.index if isinstance(i, str) and "dloop" in i]]

        if sub.empty:
            continue

        # Clean inf to NaN (columnwise ops are fast)
        sub = sub.replace([np.inf, -np.inf, float("inf"), "inf"], np.nan)

        # Transpose once: cells become rows, metrics become columns
        sub = sub.T  # index = cell_id, columns = metrics

        # Optional cell subsampling
        if n_sample is not None and len(sub) > n_sample:
            sub = sub.sample(n=n_sample, random_state=42)

        # Add uid and cell_id as regular columns
        sub = sub.reset_index().rename(columns={"index": "cell_id"})
        sub.insert(0, "uid", int(uid))

        # Broadcast parameters to all rows of this uid
        if uid in params_lookup.index:
            # Use .reindex with a single-row DataFrame to vector-assign efficiently
            row_params = params_lookup.loc[[uid]].astype(float)
            for c in param_cols:
                sub[c] = float(row_params.at[uid, c])
        else:
            # If this uid is missing from df_params, skip gracefully
            continue

        frames.append(sub)

    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)

    # Convert any leftover object columns to numeric when possible (non-destructive)
    for c in out.columns:
        if out[c].dtype == object:
            out[c] = pd.to_numeric(out[c])

    return out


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
    """Compress the outputs of the simulation into tar.gz file so that it can be easily shared or archived"""
    start_time = time.time()
    with tarfile.open(folder + ".tar.gz", "w:gz") as ts_tar:
        ts_tar.add(folder, arcname="")

    if rm:
        shutil.rmtree(folder)

    elapsed = time.time() - start_time
    print(f"[UTL] :: [INFO ] :: [RANK{RANK}] : Simulation {os.path.basename(folder)} "
          f"compressed to {folder}.tar.gz in {elapsed:.2f} s", flush=True)


def create_next_yaml_from_surrogate(
    surrogates_list: List[str],
    yaml_template: Dict[str, Any],
    df_params: pd.DataFrame,
    output_path: str
):
    """
    Build a new YAML parameter set from multiple surrogate files without overwriting
    parameters from earlier surrogates.
    """
    full_params_keys = [c for c in df_params.columns if c in list(DF_PARAMS.index)]

    # collect values across surrogate files
    new_params_sets = defaultdict(list)

    for surrogate in surrogates_list:
        if not os.path.exists(surrogate):
            raise FileNotFoundError(f"Surrogate file not found: {surrogate}")

        df = pd.read_csv(surrogate, sep="\t")
        if df.empty:
            raise ValueError(f"Surrogate file is empty: {surrogate}")

        for col in df.columns:
            if col not in full_params_keys:
                continue

            values = df[col].tolist()
            new_params_sets[col].extend(values)

    # fill missing params from df_params[0]
    for key in full_params_keys:
        if not new_params_sets.get(key):  # missing or empty -> fallback
            base_val = df_params[key].iloc[0]
            if DF_PARAMS.loc[key, "type"] == "int":
                new_params_sets[key] = [int(base_val)]
            elif DF_PARAMS.loc[key, "type"] == "float":
                new_params_sets[key] = [float(base_val)]
            else:
                raise ValueError(f"Unsupported parameter type for {key}: {DF_PARAMS.loc[key, "type"]}")


    # build YAML without mutating the template
    new_yaml = copy.deepcopy(yaml_template)
    params_out = {}
    for k in full_params_keys:
        vals = new_params_sets[k]
        if len(vals) == 1:
            params_out[k] = int(vals[0]) if DF_PARAMS.loc[k, "type"] == "int" else float(vals[0])
        else:
            # _FlowList -> inline “[a, b, c]”
            params_out[k] = _FlowList(
                [int(v) if DF_PARAMS.loc[k, "type"]== "int" else float(v) for v in vals]
            )

    new_yaml["parameters"] = params_out

    with open(output_path, "w", encoding="utf-8") as f:
        # keep key order; ensure Unicode; do NOT force global flow style
        yaml.safe_dump(new_yaml, f, sort_keys=False, allow_unicode=True, default_flow_style=None)


def discover_batch_dirs(bigpath: str) -> List[str]:
    """
    Discover batch directories inside a parent directory.

    A directory is considered a "batch" if it:
      - is a direct subdirectory of `bigpath`, and
      - contains a file named 'parameters_space.tsv'.

    Returns a sorted list of absolute paths.
    """
    bigpath = os.path.abspath(bigpath)

    if not os.path.isdir(bigpath):
        raise FileNotFoundError(f"Bigpath directory does not exist: {bigpath!r}")

    batch_dirs: List[str] = []

    with os.scandir(bigpath) as it:
        for entry in it:
            if not entry.is_dir():
                continue

            candidate = entry.path
            params_file = os.path.join(candidate, "parameters_space.tsv")

            if os.path.isfile(params_file):
                batch_dirs.append(candidate)

    batch_dirs.sort()
    print(f"[INFO] Discovered {len(batch_dirs)} batch directory(ies) under {bigpath!r}.")
    for d in batch_dirs:
        print(f"       - {os.path.basename(d)}")

    return batch_dirs


def extract_sub_batch(
        batch_dir: str,
        outdir: str,
        size: int,
        table: Optional[str] = None,
        do_random: bool = False
):

    if not isdir(batch_dir):
        raise NotADirectoryError(f"Batch directory not found: {batch_dir}")

    original_df = pd.read_csv(join(batch_dir, "parameters_space.tsv"), sep="\t")
    original_yaml = join(batch_dir, "config.yaml")

    if table is not None:
        if not isfile(table):
            raise FileNotFoundError(f"Table file not found: {table}")
        df = pd.read_csv(table, sep="\t")
        if "uid" not in df.columns:
            raise ValueError(f"Table file must contain a 'uid' column.")
        uid_list = df["uid"].head(size).tolist()

    elif do_random:
        all_dirs = [entry.name for entry in os.scandir(batch_dir) if entry.is_dir() and entry.name.isdigit()]
        if len(all_dirs) < size:
            raise ValueError(f"Batch directory contains only {len(all_dirs)} simulations, cannot extract {size}.")
        uid_list = list(np.random.choice(all_dirs, size=size, replace=False))

    else:
        all_dirs = [entry.name for entry in os.scandir(batch_dir) if entry.is_dir() and entry.name.isdigit()]
        print(f"[UTL] :: [WARN ] : Taking the {size} first simulation directories")
        if len(all_dirs) < size:
            raise ValueError(f"Batch directory contains only {len(all_dirs)} simulations, cannot extract {size}.")
        uid_list = sorted(all_dirs)[:size]

    os.makedirs(outdir, exist_ok=True)
    n_copied = 0
    for uid in uid_list:
        src_dir = join(batch_dir, str(uid))
        dst_dir = join(outdir, str(uid))
        shutil.copytree(src_dir, dst_dir)
        n_copied += 1

    sub_df = original_df[original_df["uid"].isin([int(uid) for uid in uid_list])]
    sub_df.to_csv(join(outdir, "parameters_space.tsv"), sep="\t", index=False)
    shutil.copy(original_yaml, join(outdir, "config.yaml"))

    print(f"[UTL] :: [DONE ] : Extracted {n_copied} simulations to {outdir}")


def get_unique_hashuid(data: dict, size: int = 15, used: set = None) -> int:
    exclude = ["force_seed"]
    data_string = "".join(sorted(f"{k}:{v}" for k, v in data.items() if k not in exclude))
    hash_int = int(hashlib.sha256(data_string.encode()).hexdigest(), 16)
    uid = hash_int % 10 ** size

    if used is not None:
        while uid in used:
            # Regenerate with a small perturbation
            data_string += "_"
            hash_int = int(hashlib.sha256(data_string.encode()).hexdigest(), 16)
            uid = hash_int % 10 ** size
        used.add(uid)
    return uid


def is_debug(debug_module_name: str = "pydevd") -> bool:
    """
    Check if the script is running in debug mode by checking for a module in sys.modules.

    Parameters:
    ----------
    debug_module_name : str
        Name of the module to check for in sys.modules (default: "pydevd").

    Returns:
    -------
    bool
        True if the debug module is loaded, False otherwise.
    """
    return any(debug_module_name in module for module in sys.modules)


def mask_reverse_sequence(
    fasta_file: str,
    output_file: str,
    seq: str,
    target_chr: str = "chr2",
    replacement_char: str = "N"
) -> None:
    """
    Mask the reverse complement of a given sequence in a FASTA file with a replacement character.

    Parameters:
    ----------
    fasta_file : str
        Path to the input FASTA file.
    output_file : str
        Path to the output FASTA file.
    seq : str
        DNA sequence to search for (reverse complement will be used).
    target_chr : str
        ID of the chromosome to modify.
    replacement_char : str
        Character used to replace the matched region (default: "N").
    """

    reverse_seq = str(Seq(seq).reverse_complement())
    replacement = replacement_char * len(seq)

    if not os.path.exists(fasta_file):
        raise FileNotFoundError(f"Input FASTA file not found: {fasta_file}")

    modified_records = []
    found = False

    for record in SeqIO.parse(fasta_file, "fasta"):
        if record.id == target_chr:
            index = record.seq.find(reverse_seq)
            if index != -1:
                found = True
                print(f"Found reverse complement in {record.id} at position {index}.")
                new_seq = record.seq[:index] + Seq(replacement) + record.seq[index + len(seq):]
                modified_records.append(SeqRecord(new_seq, id=record.id, description=""))
            else:
                print(f"Reverse complement not found in {record.id}.")
                modified_records.append(record)
        else:
            modified_records.append(record)

    if not found:
        print("Warning: Reverse complement not found in any sequence.")

    with open(output_file, "w", encoding="utf-8") as out:
        SeqIO.write(modified_records, out, "fasta")
        print(f"Modified FASTA written to: {output_file}")


def merge_simulations(
        batches_list: List[str],
        output_dir: str,
        move_files: bool = False
):
    if len(batches_list) < 2:
        raise ValueError(
            f"merge_simulations expects at least two batch directories, "
            f"got {len(batches_list)}."
        )

    # Consistency checks
    set_filaments       = set()
    set_donors          = set()
    set_n_timepoints    = set()
    set_ksizes          = set()
    set_binnings        = set()
    list_yaml_data      = []

    df_merged = pd.DataFrame()
    all_simu_path = set()
    for batch in batches_list:
        if not os.path.isdir(batch):
            raise FileNotFoundError(f"Batch directory does not exist: {batch}")

        # --- One-pass scan ---
        yaml_file = None
        params_file = None
        avail_uids = set()

        with os.scandir(batch) as it:
            for entry in it:
                name = entry.name
                if entry.is_file():
                    if name.endswith(".yaml") and yaml_file is None:
                        yaml_file = entry.path
                    elif name == "parameters_space.tsv" and params_file is None:
                        params_file = entry.path
                elif entry.is_dir() and name.isdigit():
                    avail_uids.add(int(name))

        if not params_file:
            raise FileNotFoundError(f"No parameters_space.tsv found in {batch}")
        if not yaml_file:
            raise FileNotFoundError(f"No .yaml configuration file found in {batch}")

        # --- Load and clean parameter file ---
        df_params = pd.read_csv(params_file, sep='\t')
        df_params['uid'] = df_params['uid'].apply(safe_uid_conversion)
        df_params.dropna(subset=['uid'], inplace=True)
        df_params['uid'] = df_params['uid'].astype(int)

        all_uids = set(df_params['uid'])
        valid_uids = sorted(all_uids & avail_uids)

        # Track paths and timepoints
        all_simu_path.update([os.path.join(batch, str(uid)) for uid in valid_uids])
        set_n_timepoints.add(df_params['n_timepoints'].iloc[0])
        set_binnings.add(df_params['binning'].iloc[0])
        set_ksizes.add(df_params['ksize'].iloc[0])

        # Merge parameters
        df_valid = df_params[df_params['uid'].isin(valid_uids)]
        df_merged = pd.concat([df_merged, df_valid], ignore_index=True)

        print(
            f"[{os.path.basename(batch)}] Found {len(valid_uids)}/{len(all_uids)} simulations (missing {len(all_uids - avail_uids)})")

        # --- Collect genomic metadata for consistency checks ---
        with open(yaml_file, 'r', encoding='utf-8') as f:
            yaml_data = yaml.safe_load(f)
        list_yaml_data.append(yaml_data)

        set_filaments.add(yaml_data["filament"]["name"])
        donors_string = ",".join([donor["name"] for donor in yaml_data["donors"]])
        set_donors.add(str(donors_string))

    # --- Check consistency across batches ---
    if len(set_filaments) > 1:
        raise ValueError(f"Mismatch in filament names across batches: {set_filaments}")
    if len(set_donors) > 1:
        raise ValueError(f"Mismatch in donors across batches: {set_donors}")
    if len(set_n_timepoints) > 1:
        raise ValueError(f"Mismatch in number of timepoints across batches: {set_n_timepoints}")
    if len(set_ksizes) > 1:
        raise ValueError(f"Mismatch in k-mer size across batches: {set_ksizes}")
    if len(set_binnings) > 1:
        raise ValueError(f"Mismatch in binning methods across batches: {set_binnings}")


    # --- Process to the merge of directories ---
    for p_simu in all_simu_path:
        simu_name = os.path.basename(p_simu)
        dst_path = os.path.join(output_dir, simu_name)

        if os.path.exists(dst_path):
            print(f"[SKIP] {simu_name} already exists in destination.")
            continue

        if move_files:
            shutil.move(p_simu, dst_path)
        else:
            shutil.copytree(p_simu, dst_path, dirs_exist_ok=True)

    df_merged.sort_values(by="uid", inplace=True)
    df_merged.reset_index(drop=True, inplace=True)
    df_merged.to_csv(os.path.join(output_dir, "parameters_space.tsv"), sep='\t', index=False)

    # --- Write YAML configuration ---
    yaml_data = list_yaml_data[0]  # All batches should have the same configuration
    lite_yaml_data = {
        "filament"  : yaml_data["filament"],
        "donors"    : yaml_data["donors"],
        "plots"  : yaml_data["plots"],
    }
    with open(os.path.join(output_dir, "config.yaml"), 'w', encoding='utf-8') as f:
        yaml.dump(lite_yaml_data, f, default_flow_style=False, sort_keys=False)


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


def safe_uid_conversion(x):
    try:
        return int(float(str(x).replace(",", ".")))
    except Exception:
        return None


def smooth_data(data: np.ndarray | list, width: int) -> np.ndarray:
    """
    Smooth 1D data using a moving average with a given window width.

    Parameters:
    ----------
    data : np.ndarray or list
        Input data to smooth.
    width : int
        Size of the moving average window.

    Returns:
    -------
    np.ndarray
        Smoothed data.
    """
    data = np.asarray(data)
    if width <= 0:
        raise ValueError("Window width must be positive.")
    window = np.ones(width) / width
    return np.convolve(data, window, mode='same')


def write_extract_script(path: str) -> None:
    """
    Write a bash script to extract all .tar.gz files in parallel, each into its own folder.
    """
    script = """

#!/bin/bash

# Script to extract all .tar.gz files in parallel, each into its own folder (named after the archive)

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 <directory_with_tar.gz_files> <number_of_threads>"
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

ls *.tar.gz 2> /dev/null | "$PARALLEL_BIN" -j "$THREADS" --eta '
  folder=$(basename {} .tar.gz)
  mkdir -p "$folder"
  tar -xzf {} -C "$folder"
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


def summarize_top_parameters_simple(
    rf_df_or_path,
    anova_df_or_path,
    sensitivity_df_or_path,
    gam_df_or_path=None,
    ulm_df_or_path=None,
    output_path: str | None = None,
    top_n: int = 5,
    aggr_to_exclude: List[str] = None,
    overwrite: bool = False,
    n_methods_min: int = 3,
) -> bool:
    """
    Minimal consensus summary across methods.
    - RF:    importance_rel         -> 'rf'
    - ANOVA: variance_explained     -> 'anova'
    - Sobol: sobol_first_order_index-> 'sobol'
    - Delta: delta_borgonovo        -> 'delta'
    - Range: range_ratio            -> 'range'
    - GAM:   share_var or share_delta_r2 -> 'gam' (prefer share_var)
    - ULM:   r2_adj                 -> 'ulm'
    """

    def _load(obj, name):
        if obj is None:
            return None
        if isinstance(obj, pd.DataFrame):
            return obj.copy()
        p = Path(str(obj))
        if not p.exists():
            print(f"[WARN] {name} not found: {p}")
            return None
        try:
            return pd.read_csv(p, sep="\t")
        except Exception as e:
            print(f"[WARN] Could not read {name} at {p}: {e}")
            return None

    def _get_top_params(df, method_col, value_col, ascending=False):
        top_records = []
        for metric, group in df.groupby("metric"):
            sorted_group = group.sort_values(by=value_col, ascending=ascending).head(top_n)
            for _, row in sorted_group.iterrows():
                top_records.append((metric, row["param"], row[value_col]))
        return pd.DataFrame(top_records, columns=["metric", "param", method_col])

    rf   = _load(rf_df_or_path, "RF")
    anov = _load(anova_df_or_path, "ANOVA")
    sens = _load(sensitivity_df_or_path, "Sensitivity")
    gam  = _load(gam_df_or_path, "GAM")
    ulm  = _load(ulm_df_or_path, "ULM")

    # --- Extract top N by method ---
    rf_top      = _get_top_params(rf,   "rf_importance", "importance_rel")
    anova_top   = _get_top_params(anov, "anova_var_exp", "variance_explained")
    sobol_top   = _get_top_params(sens, "sobol", "sobol_first_order_index")
    delta_top   = _get_top_params(sens, "delta", "delta_borgonovo")
    range_top   = _get_top_params(sens, "range_ratio", "range_ratio")
    gam_top     = _get_top_params(gam,  "gam_var", "share_var" if "share_var" in gam.columns else "share_delta_r2")
    ulm_top     = _get_top_params(ulm,  "ulm_r2_adj", "r2_adj" if "r2_adj" in ulm.columns else "r2")

    # --- Merge all ---
    df_all = rf_top.merge(anova_top,    on=["metric", "param"], how="outer")
    df_all = df_all.merge(sobol_top,    on=["metric", "param"], how="outer")
    df_all = df_all.merge(delta_top,    on=["metric", "param"], how="outer")
    df_all = df_all.merge(range_top,    on=["metric", "param"], how="outer")
    df_all = df_all.merge(gam_top,      on=["metric", "param"], how="outer")
    df_all = df_all.merge(ulm_top,      on=["metric", "param"], how="outer")

    metrics_col = [c for c in df_all.columns if c not in ("metric", "param", "metric_normalized")]

    if aggr_to_exclude is not None and len(aggr_to_exclude) > 0:
        # Exclude unwanted aggregate metrics
        df_all = df_all[~df_all["metric"].str.contains('|'.join(aggr_to_exclude))]

    df_all["metric_normalized"] = df_all["metric"].apply(unify_metric_name)
    df_all = (
        df_all
        .groupby(["metric_normalized", "param"], as_index=False)
        .agg({
            "rf_importance":    "max",
            "anova_var_exp":    "max",
            "sobol":            "max",
            "delta":            "max",
            "range_ratio":      "max",
            "gam_var":          "max",
            "ulm_r2_adj":       "max"
        })
    )

    # Count how many methods contributed
    df_all["n_methods"] = df_all[metrics_col].notna().sum(axis=1)
    df_all = df_all[df_all["n_methods"] > n_methods_min]

    # Rename column for consistency
    df_all.rename(columns={"metric_normalized": "metric"}, inplace=True)

    # Sort by metric then by consensus rank
    df_all = df_all.sort_values(
        by=["metric", "n_methods"] + metrics_col,
        ascending=[True, False] + [False] * len(metrics_col)
    )

    # Save to file if output_path is provided
    if output_path:
        output_path = Path(output_path)
        if not output_path.parent.exists():
            output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.exists() and not overwrite:
            print(f"[INFO ] Summary already exists at {output_path} → skipping write.")
            return False
        df_all.to_csv(output_path, sep="\t", index=False)
        print(f"[INFO ] Summary written to {output_path}")

    return True


def unify_metric_name(metric: str) -> str:
    """
    Normalize metric labels so aggregated vs individual analyses align, e.g.:
      avg_LYS2_xxx  == LYS2_avg_xxx  == lys2_xxx
    Keeps the semantic core; strips aggregate tokens and normalizes casing.
    """
    m = (metric or "").strip()
    # normalize separators / whitespace
    m = re.sub(r"\s+", "", m)
    m = re.sub(r"__+", "_", m)
    # lower for matching
    m = m.lower()

    # unify common target tokens (customize as needed)
    m = re.sub(r"lys[_-]?2", "lys2", m)

    # drop leading aggregate tokens like avg_/median_/std_/mean_/var_/se_
    m = re.sub(r"^(avg|mean|median|std|var|se)_(\w+?)_(.+)$", r"\2_\3", m)
    # drop middle aggregate tokens like lys2_avg_/lys2_median_
    m = re.sub(r"^(\w+?)_(avg|mean|median|std|var|se)_(.+)$", r"\1_\3", m)

    # optional: strip common per-cell prefixes if you have them (uncomment if needed)
    # m = re.sub(r"^(cell|indiv|single)_(.+)$", r"\2", m)

    # tidy
    m = re.sub(r"__+", "_", m).strip("_")
    return m
