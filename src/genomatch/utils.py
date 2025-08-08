"""
Utility functions for genomic sequence analysis and simulation accessories tasks.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import time
import sys
import tarfile
from typing import Dict, Tuple, List

import numpy as np
import pandas as pd
import yaml
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from mpi4py import MPI


PARAM_TYPES = {
    "capture_every"     : "int",
    "cis_window"        : "int",
    "crosslink_density" : "int",
    "gamma_k"           : "int",
    "gamma_theta"       : "float",
    "kext"              : "float",
    "kjump"             : "float",
    "koff1"             : "float",
    "koff2"             : "float",
    "kon"               : "float",
    "kre"               : "float",
    "mismatch_gap"      : "int",
    "n_cells"           : "int",
    "n_rad54"           : "int",
    "n_rdh54"           : "int",
    "n_timepoints"      : "int",
    "rad54_footprint"   : "int",
    "reset_lvl"         : "int",
    "seed_zero"         : "int"
}

def check_if_exists(path: str) -> None:
    """Check if the file exists"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")


def compress(folder: str, rm: bool = False):
    """Compress the outputs of the simulation into tar.gz file so that it can be easily shared or archived"""

    with tarfile.open(folder + ".tar.gz", "w:gz") as ts_tar:
        ts_tar.add(folder, arcname="")

    if rm:
        shutil.rmtree(folder)

    print(f"Simulation {os.path.basename(folder)} compressed to {folder}.tar.gz", flush=True)


def get_unique_hashuid(data: dict, size: int = 9, used: set = None) -> int:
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

    # Consistency checks
    set_filaments = set()
    set_donors = set()
    set_n_timepoints = set()
    set_ksizes = set()
    set_binnings = set()
    list_yaml_data = []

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
        "filament": yaml_data["filament"],
        "donors": yaml_data["donors"],
    }
    with open(os.path.join(output_dir, "config.yaml"), 'w', encoding='utf-8') as f:
        yaml.dump(lite_yaml_data, f, default_flow_style=False, sort_keys=False)


def parallel_rmtree(path: str, max_ranks: int = 16):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    all_items = []
    if rank == 0:
        start = time.time()
        for root, dirs, files in os.walk(path, topdown=False):
            for name in files:
                all_items.append(os.path.join(root, name))
            for name in dirs:
                all_items.append(os.path.join(root, name))
        print(f"[INFO] {len(all_items)} items to delete using {min(max_ranks, size)} ranks")
    all_items = comm.bcast(all_items, root=0)

    # Work only if in allowed ranks
    if rank < max_ranks:
        # Active workers
        items_for_me = [f for i, f in enumerate(all_items) if i % max_ranks == rank]
        for f in items_for_me:
            try:
                os.remove(f) if os.path.isfile(f) else os.rmdir(f)
            except Exception as e:
                print(f"[RANK {rank}] Failed: {f} — {e}", flush=True)

    else:
        # Inactive ranks — do nothing
        pass

    # All ranks participate in barrier, even idle ones
    comm.Barrier()

    if rank == 0:
        try:
            os.rmdir(path)
            print(f"[INFO] Deleted root: {path}")
        except Exception as e:
            print(f"[RANK 0] Failed to delete root folder: {e}")
        end = time.time()
        print(f"[INFO] Parallel deletion completed in {(end - start) * 1_000: .4f} ms", flush=True)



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
    records: Dict[any, any],
    criteria: List[Tuple[str, str]],
) -> pd.DataFrame:
    """
    Sort a list of dict-records by given criteria.
    - criteria: in the forme list (criteria, ascending / descending)
    """
    df = pd.DataFrame(records).T

    # Sort by criteria
    cols = []
    ascend = []
    for col, order in criteria:
        if order not in ('ascending', 'descending'):
            raise ValueError(f"Invalid order '{order}' for column '{col}'. Use 'ascending' or 'descending'.")
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found in records.")
        cols.append(col)
        ascend.append(order == 'ascending')

    sorted_df = df.sort_values(by=cols, ascending=ascend, kind='mergesort')
    return sorted_df


def unify_metric_name(metric: str) -> str:
    # Handles "avg_LYS2_xxx", "median_LYS2_xxx", "std_LYS2_xxx"
    metric = re.sub(r"^(avg|median|std)_(\w+?)_(.+)", r"\2_\3", metric)
    # Handles "LYS2_avg_xxx", "LYS2_median_xxx", "LYS2_std_xxx"
    metric = re.sub(r"^(\w+?)_(avg|median|std)_(.+)", r"\1_\3", metric)
    return metric
