"""
Utility functions for genomic sequence analysis and simulation accessories tasks.
"""

import os
import re
import sys

import numpy as np
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord


def find_kmers_original(sequence: Seq | str, kmer: Seq | str) -> list[int]:
    """
    Find all starting positions of a k-mer in a sequence using regular expressions.
    This method finds overlapping occurrences.

    Parameters:
    -----------
    sequence : Seq | str
        The sequence to search in.
    kmer : Seq | str
        The k-mer to search for.

    Returns:
    --------
    list[int]
        A list of starting positions where the k-mer occurs.
    """
    pattern = r"(?=(" + re.escape(str(kmer)) + r"))"
    return [m.start() for m in re.finditer(pattern, str(sequence))]


def find_kmers_find(sequence: Seq | str, kmer: Seq | str) -> list[int]:
    """
    Find all starting positions of a k-mer in a sequence using the str.find() method.
    This method finds overlapping occurrences.

    Parameters:
    -----------
    sequence : Seq | str
        The sequence to search in.
    kmer : Seq | str
        The k-mer to search for.

    Returns:
    --------
    list[int]
        A list of starting positions where the k-mer occurs.
    """
    seq_str = str(sequence)
    kmer_str = str(kmer)
    positions: list[int] = []
    current = 0
    while current < len(seq_str):
        index = seq_str.find(kmer_str, current)
        if index == -1:
            break
        positions.append(index)
        current = index + 1
    return positions


def find_kmers_index(sequence: Seq | str, kmer: Seq | str) -> list[int]:
    """
    Find all starting positions of a k-mer in a sequence using the str.index() method.
    This method finds overlapping occurrences and relies on exception handling to exit.

    Parameters:
    -----------
    sequence : Seq | str
        The sequence to search in.
    kmer : Seq | str
        The k-mer to search for.

    Returns:
    --------
    list[int]
        A list of starting positions where the k-mer occurs.
    """
    seq_str = str(sequence)
    kmer_str = str(kmer)
    positions: list[int] = []
    current = 0
    try:
        while True:
            index = seq_str.index(kmer_str, current)
            positions.append(index)
            current = index + 1
    except ValueError:
        # k-mer not found from the current position; exit loop.
        pass
    return positions


def find_closest_lower(array: np.ndarray | list, value: int, default: int = 0) -> int:
    """
    Find the closest lower value in the array that is less than the given value.

    Parameters:
    ----------
    array : np.ndarray or list
        Input array to search in.
    value : int
        Reference value.
    default : int
        Value to return if no lower value is found (default: 0).

    Returns:
    -------
    int
        Closest lower value or default if none found.
    """
    array = np.asarray(array)
    lower = array[array < value]
    return lower.max() if lower.size > 0 else default


def find_closest_upper(array: np.ndarray | list, value: int, default: int = 100_000) -> int:
    """
    Find the closest upper value in the array that is greater than the given value.

    Parameters:
    ----------
    array : np.ndarray or list
        Input array to search in.
    value : int
        Reference value.
    default : int
        Value to return if no upper value is found (default: 100000).

    Returns:
    -------
    int
        Closest upper value or default if none found.
    """
    array = np.asarray(array)
    upper = array[array > value]
    return upper.min() if upper.size > 0 else default


def get_fixed_params_from_dict(params: dict[str, int|float]) -> dict[str, int|float]:
    """
    Returns a dictionary with fixed parameters.
    """
    fixed_params = {k: v for k, v in params.items() if not isinstance(v, list)}
    return fixed_params


def get_variable_params_from_dict(params: dict[str, int|float]) -> dict[str, list[int|float]]:
    """
    Returns a dictionary with variable parameters.
    """
    variable_params = {k: v for k, v in params.items() if isinstance(v, list)}
    return variable_params


def generate_kmers_set(sequence: Seq | str, kmer_size: int) -> set[Seq | str]:
    """
    Generate a set of k-mers of given size from the input sequence.
    Duplicates are automatically removed.

    Parameters:
    -----------
    sequence : Seq | str
        Input sequence.
    kmer_size : int
        Size of each k-mer.

    Returns:
    --------
    set[Seq | str]
        A set of k-mers.
    """
    if isinstance(sequence, str):
        return {sequence[i: i + kmer_size] for i in range(len(sequence) - kmer_size + 1)}
    elif isinstance(sequence, Seq):
        return {Seq(sequence[i: i + kmer_size]) for i in range(len(sequence) - kmer_size + 1)}
    else:
        raise TypeError("Unsupported sequence type. Expected str or Bio.Seq.Seq.")


def generate_kmers_dict(sequence: Seq | str, kmer_size: int) -> dict[int, Seq | str]:
    """
    Generate a dictionary of k-mers of given size from the input sequence.
    Keys are starting indices and values are the corresponding k-mers.
    Duplicates are kept.

    Parameters:
    -----------
    sequence : Seq | str
        Input sequence.
    kmer_size : int
        Size of each k-mer.

    Returns:
    --------
    dict[int, Seq | str]
        A dictionary mapping starting index to the k-mer.
    """
    if isinstance(sequence, str):
        return {i: sequence[i: i + kmer_size] for i in range(len(sequence) - kmer_size + 1)}
    elif isinstance(sequence, Seq):
        return {i: Seq(sequence[i: i + kmer_size]) for i in range(len(sequence) - kmer_size + 1)}
    else:
        raise TypeError("Unsupported sequence type. Expected str or Bio.Seq.Seq.")


def generate_kmers_original(sequence: Seq | str, kmer_size: int, unique: bool = True) -> list[Seq | str]:
    """
    Generate a list of k-mers from the input sequence using an alternative approach.

    Parameters:
    -----------
    sequence : Seq | str
        Input sequence.
    kmer_size : int
        Size of each k-mer.
    unique : bool, optional
        If True, only unique k-mers are kept (default: True). 
        If False, all k-mers (including duplicates) are returned.

    Returns:
    --------
    list[Seq | str]
        A list of k-mers.
    """
    kmers: list[Seq | str] = []
    start = kmer_size - 1
    for i in range(start, len(sequence)):
        if isinstance(sequence, Seq):
            current_kmer = Seq(sequence[i - start: i + 1])
        else:
            current_kmer = sequence[i - start: i + 1]
        if unique:
            if current_kmer not in kmers:
                kmers.append(current_kmer)
        else:
            kmers.append(current_kmer)
    return kmers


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


def reverse_complement(sequence: Seq | str) -> Seq:
    """
    Return the reverse complement of a given sequence.

    Parameters:
    -----------
    sequence : Seq | str
        Input sequence as a Bio.Seq.Seq object or a string.

    Returns:
    --------
    Seq
        The reverse complement of the sequence.
    """
    if isinstance(sequence, str):
        sequence = Seq(sequence)
    return sequence.reverse_complement()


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
