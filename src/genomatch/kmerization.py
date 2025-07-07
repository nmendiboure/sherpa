from __future__ import annotations

import re
from collections import defaultdict
from itertools import product
from os.path import dirname, exists, join
from typing import Dict, List

import numpy as np
import pandas as pd
import scipy.sparse as sp
from Bio.Seq import Seq
from tqdm import tqdm

import genomatch.classes.genome as gn
from genomatch.plot import plot_hic_map

# ----------------------------------------------------------------------------
# Constants & Config
# ----------------------------------------------------------------------------
EXCLUDE_CHR: List[str] = ["mitochondrion", "2_micron"]
DEFAULT_WIDTH = 1920
DEFAULT_HEIGHT = 1080
DEFAULT_CONVOLUTION = 10
DEFAULT_COLOR_SCALE = "Viridis"

# Saccharomyces cerevisiae chromosome sizes (bp)
CHR_LENGTHS: Dict[int, int] = {
    1: 230_218, 2: 813_184, 3: 316_620, 4: 1_531_933, 5: 576_874,
    6: 270_161, 7: 1_090_940, 8: 562_643, 9: 439_888, 10: 745_751,
    11: 666_816, 12: 1_078_177, 13: 924_431, 14: 784_333, 15: 1_091_291,
    16: 948_066,
}

CHR_COLORS_HEX: List[str] = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
    "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#aec7e8", "#ffbb78",
    "#98df8a", "#ff9896", "#c5b0d5", "#c49c94",
]

# ----------------------------------------------------------------------------
# Helper functions
# ----------------------------------------------------------------------------

def split_chr_in_bins(bin_size: int) -> List[str]:
    """Return chromosome/bin labels for a given bin size."""
    chr_bins: List[str] = []
    for chr_id, size in CHR_LENGTHS.items():
        nb_bins = size // bin_size + 1
        chr_bins.extend(f"{chr_id}:{bin_*bin_size}" for bin_ in range(nb_bins))
    return chr_bins


def generate_kmers(kmer_size: int, alphabet: str = "acgt") -> List[str]:
    """Generate the full lexicographic list of kmers (length = |alphabet|**kmer_size)."""
    return ["".join(kmer) for kmer in product(alphabet, repeat=kmer_size)]


def build_kmer_index(sequence: str, ksize: int) -> Dict[str, List[int]]:
    """
    Build a dictionary mapping each k-mer to its start positions in the given sequence.
    Only kmers present in the sequence are included (1-pass).
    """
    kmer_dict = defaultdict(list)
    n = len(sequence)
    for i in range(n - ksize + 1):
        kmer = sequence[i:i+ksize]
        kmer_dict[kmer].append(i)
    return kmer_dict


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

# ------------------------------ Normalisation ------------------------------

def normalize_scn(
    mat: np.ndarray,
    iterations: int = 50,
    keep_symmetry: bool = True,
    round_decimals: int | None = None,
) -> np.ndarray:
    """Sequential Component Normalisation (SCN) as in Serra et al. 2017."""

    s = np.array(mat, dtype=np.float64)
    is_square = s.shape[0] == s.shape[1]

    for _ in range(iterations):
        # normalise rows
        row_sum = s.sum(axis=1)
        mask_r = row_sum != 0
        s[mask_r] /= row_sum[mask_r, None]

        # and columns
        col_sum = s.sum(axis=0)
        mask_c = col_sum != 0
        s[:, mask_c] /= col_sum[None, mask_c]

        if is_square:
            # enforce symmetry at each iteration for stability
            s = (s + s.T) / 2.0

    if keep_symmetry and is_square:
        s = (s + s.T) / 2.0

    if round_decimals is not None:
        s = np.round(s, round_decimals)
    return s


# --------------------------- Hi‑C utilities ---------------------------------

def convert_sparse_to_dense(sparse_file_path: str) -> np.ndarray:
    """Convert a hicstuff sparse file to a dense symmetric NumPy matrix."""
    df_sparse = pd.read_csv(sparse_file_path, sep="\t", header=None, dtype=int)

    n = df_sparse.iloc[0, 0]
    row = df_sparse.iloc[1:, 0].to_numpy()
    col = df_sparse.iloc[1:, 1].to_numpy()
    data = df_sparse.iloc[1:, 2].to_numpy()

    coo = sp.coo_matrix((data, (row, col)), shape=(n, n))
    dense = coo.toarray()
    return np.maximum(dense, dense.T)  # enforce symmetry


# ---------------------------- K‑mer indexing --------------------------------

def index_genome_kmers(
    genome: "gn.Genome",
    ksize: int
) -> Dict[int, Dict[str, List[int]]]:
    """
    For each chromosome and strand, build a k-mer index mapping k-mer to positions.
    Returns: {chr_id: {"watson": kmer_dict, "crick": kmer_dict}}
    """
    chr_kmer_indices = {}
    for chr_id, chr_sequence in genome.chr_sequences.items():
        watson_seq = str(chr_sequence[1])
        crick_seq = str(chr_sequence[-1])
        chr_kmer_indices[chr_id] = {
            "watson": build_kmer_index(watson_seq, ksize),
            "crick": build_kmer_index(crick_seq, ksize)
        }
        pass
    return chr_kmer_indices


def index_kmer(
    genome_kmer_indices: Dict[str, Dict[str, Dict[str, List[int]]]],
    kmer: str,
    ksize: int,
    bin_size: int,
    genome: "gn.Genome"  # Needed only for chromosome lengths
) -> np.ndarray:
    """
    Return all occurrences of *kmer* (shape = (occ, 4)), using the pre-built index.
    """
    kmer_occurrences = []
    for chr_id, strand_dict in genome_kmer_indices.items():
        # Watson
        positions = strand_dict["watson"].get(kmer, [])
        if positions:
            watson_bins = (np.array(positions) // bin_size) * bin_size
            watson_rows = np.column_stack((
                np.full(len(positions), chr_id, dtype=np.int32),
                np.ones(len(positions), dtype=np.int32),
                np.array(positions, dtype=np.int32),
                watson_bins
            ))
            kmer_occurrences.append(watson_rows)
        # Crick
        crick_positions = strand_dict["crick"].get(kmer, [])
        if crick_positions:
            chr_len = len(genome.chr_sequences[chr_id][1])
            crick_positions_arr = np.array(crick_positions, dtype=np.int32)
            watson_pos = chr_len - crick_positions_arr - ksize
            crick_bins = (watson_pos // bin_size) * bin_size
            crick_rows = np.column_stack((
                np.full(len(crick_positions), chr_id, dtype=np.int32),
                -np.ones(len(crick_positions), dtype=np.int32),
                crick_positions_arr,
                crick_bins
            ))
            kmer_occurrences.append(crick_rows)
    if kmer_occurrences:
        return np.vstack(kmer_occurrences).astype(np.int32)
    else:
        return np.zeros((0, 4), dtype=np.int32)

def index_all_kmers(
    genome_kmer_indices: Dict[str, Dict[str, Dict[str, List[int]]]],
    kmers: List[str],
    ksize: int,
    bin_size: int,
    genome: "gn.Genome",
    show_progress: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Index every *kmer* in *kmers* using the global index (single core, ultra-fast).
    """
    kmers_occ = {}
    iterable = tqdm(kmers, desc="Indexing kmers", unit="kmer") if show_progress else kmers
    for kmer in iterable:
        kmers_occ[kmer] = index_kmer(genome_kmer_indices, kmer, ksize, bin_size, genome)
    return kmers_occ


# -------------------------- K‑mer counting per bin --------------------------

def kmer_bin_count(
    chr_bins: List[str],
    kmer_occ: np.ndarray,
) -> np.ndarray:
    """Return a 1‑D array of counts for *kmer_occ* over *chr_bins*."""
    nb_bins = len(chr_bins)
    counts = np.zeros(nb_bins, dtype=np.int32)
    for ii, cb in enumerate(chr_bins):
        chr_id_str, bin_start_str = cb.split(":")
        chr_id = int(chr_id_str)
        bin_start = int(bin_start_str)
        mask = (kmer_occ[:, 0] == chr_id) & (kmer_occ[:, 3] == bin_start)
        counts[ii] = mask.sum()
    return counts


def count_all_kmers(
    kmers_occ: Dict[str, np.ndarray],
    chr_bins: List[str],
    show_progress: bool = True,
) -> np.ndarray:
    """Build a |kmers| × |bins| matrix of k‑mer counts."""
    kmers_sorted = sorted(kmers_occ.keys())  # deterministic order
    iterable = tqdm(kmers_sorted, desc="Counting kmers per bin", unit="kmer") if show_progress else kmers_sorted

    mat_rows: List[np.ndarray] = []
    for kmer in iterable:
        mat_rows.append(kmer_bin_count(chr_bins, kmers_occ[kmer]))
    return np.stack(mat_rows, axis=0)


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------

def kmerize(
    genome_path: str,
    ksize: int,
    binning: str,
    sparse_binned_path: str,
    fragments_binned_path: str,
    output_dir: str,
    force: bool = False,
    plot: bool = False,
    progress: bool = True,
) -> None:
    """Single‑core re‑implementation of the *kmerize* pipeline."""

    print("Kmerization started (single core)")

    # ---------------------------------------------------------------------
    # Bin size from human‑friendly suffix (e.g. "50k", "1m")
    # ---------------------------------------------------------------------
    bininfo = re.match(r"(\d+)([kmb])", binning.lower())
    if bininfo is None:
        raise ValueError(f"Cannot parse binning string '{binning}'. Expected e.g. '50k', '1m'.")
    binorder = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}
    bin_size = int(bininfo.group(1)) * binorder[bininfo.group(2)]

    print(f"Genome path   : {genome_path}")
    print(f"K‑mer size    : {ksize}")
    print(f"Bin size      : {bin_size} bp")
    print()

    # ---------------------------------------------------------------------
    # Hi‑C matrix (sparse to dense conversion & optional chromosome exclusion)
    # ---------------------------------------------------------------------
    if not exists(sparse_binned_path):
        raise FileNotFoundError(
            f"Hi‑C binned matrix not found at {sparse_binned_path}\n"
            "Create it first with hicstuff rebin."
        )

    hic_mat = convert_sparse_to_dense(sparse_binned_path)
    print(f"Dense Hi‑C matrix shape: {hic_mat.shape}")

    if EXCLUDE_CHR:
        df_frags = pd.read_csv(fragments_binned_path, sep="\t")
        idx_to_remove = df_frags.loc[df_frags["chrom"].isin(EXCLUDE_CHR)].index.to_numpy()
        if idx_to_remove.size:
            keep_mask = ~np.isin(np.arange(hic_mat.shape[0]), idx_to_remove)
            hic_mat = hic_mat[keep_mask][:, keep_mask]
            print(f"Excluded chromosomes {EXCLUDE_CHR} → new Hi‑C shape {hic_mat.shape}")






    # print("Normalising Hi‑C with SCN…", end="", flush=True)
    # normed_hic_mat = normalize_scn(hic_mat, keep_symmetry=True, round_decimals=8)
    # print(" done.")
    #
    # if plot:
    #     plot_hic_map(
    #         mat=hic_mat,
    #         bins=split_chr_in_bins(bin_size),
    #         log_scale=True,
    #         title="Hi‑C Map",
    #         outpath=join(dirname(sparse_binned_path), "hic_map.pdf"),
    #         plot_format="pdf",
    #     )
    #     print("Hi‑C map saved.")




    # ---------------------------------------------------------------------
    # K‑mer list and genome import
    # ---------------------------------------------------------------------
    kmers_list = generate_kmers(ksize, "acgt")

    # kmers_list = kmers_list[:100]
    print(f"Total kmers   : 4 ** {ksize} = {len(kmers_list):,}")

    genome_name = genome_path.rsplit("/", 1)[-1].split(".")[0]
    genome = gn.Genome(fasta_path=genome_path, binsize=bin_size)

    chr_bins = split_chr_in_bins(bin_size)
    print(f"Bins per genome: {len(chr_bins)}")

    # ---------------------------------------------------------------------
    # Output preparation
    # ---------------------------------------------------------------------
    kmerus_path = join(output_dir, f"{genome_name}_kmerus_{binning}.npz")
    if exists(kmerus_path) and not force:
        print(f"Kmerus already exists at {kmerus_path}. Use --force to overwrite.")
        return

    # ---------------------------------------------------------------------
    # Indexing & counting
    # ---------------------------------------------------------------------
    # 1. Build the genome-wide k-mer index (single scan per chromosome)
    genome_kmer_indices = index_genome_kmers(genome, ksize)

    # 2. Use the new index to retrieve positions of each k-mer
    kmers_index = index_all_kmers(
        genome_kmer_indices=genome_kmer_indices,
        kmers=kmers_list,
        ksize=ksize,
        bin_size=bin_size,
        genome=genome,  # Needed for chromosome lengths for crick
        show_progress=progress
    )

    # 3. Compute the counts per bin as before
    kmers_mat = count_all_kmers(
        kmers_index,
        chr_bins,
        show_progress=progress
    )

    # kmers_index = index_all_kmers(genome, kmers_list, ksize, bin_size, show_progress=progress)
    # kmers_mat = count_all_kmers(kmers_index, chr_bins, show_progress=progress)

    normed_kmers_mat = normalize_scn(kmers_mat, keep_symmetry=False, round_decimals=8)

    # ---------------------------------------------------------------------
    # Save NPZ
    # ---------------------------------------------------------------------
    print(f"Saving results to {kmerus_path}…", end="", flush=True)
    np.savez_compressed(
        kmerus_path,
        **kmers_index,  # each key = kmer, value = (occ, 4) ndarray
        matrix=normed_kmers_mat,
        hic=normed_hic_mat,
    )
    print(" done.")
    print("Kmerization finished 🎉")

