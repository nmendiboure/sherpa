from __future__ import annotations

import re
from collections import defaultdict
from itertools import product
from os.path import dirname, exists, join
from typing import Dict, List
from typing import Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter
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
    1 : 230_218,
    2 : 813_184,
    3 : 316_620,
    4 : 1_531_933,
    5 : 576_874,
    6 : 270_161,
    7 : 1_090_940,
    8 : 562_643,
    9 : 439_888,
    10: 745_751,
    11: 666_816,
    12: 1_078_177,
    13: 924_431,
    14: 784_333,
    15: 1_091_291,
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


def map_chr_bins_indices(chr_bins: List[str]) -> Dict[tuple[int, int], int]:
    """
    Build a fast lookup: (chr_id, bin_start) --> matrix column index.
    """
    bin_lookup = {}
    for idx, cb in enumerate(chr_bins):
        chr_id_str, bin_start_str = cb.split(":")
        bin_lookup[(int(chr_id_str), int(bin_start_str))] = idx
    return bin_lookup


# --------------------------- Hi‑C utilities ---------------------------------
def align_hic_to_bins(hic_mat: np.ndarray, df_frags: pd.DataFrame, chr_bins: List[str]) -> np.ndarray:
    """
    Return a Hi-C matrix where rows/columns are reordered/padded to match chr_bins.
    Any missing bins are filled with zeros (both rows and cols).
    """

    df_frags["bin_id"] = (
            df_frags["chrom"].str.extract(r"(\d+)$")[0].astype(int).astype(str)
            + ":" +
            df_frags["start_pos"].astype(str)
    )

    if len(df_frags) == len(chr_bins):
        print("Hi-C mat have the same number of bins as reference, no need to align.")
        return hic_mat  # No need to align if sizes match


    print(f"Missing bins in Hi-C matrix: {len(chr_bins) - len(df_frags)}")
    print("Aligning Hi-C matrix to reference bins...")

    # Build bin_id mapping
    bin_id_to_idx = {bid: i for i, bid in enumerate(df_frags["bin_id"].tolist())}
    n = len(chr_bins)
    # Build indices: -1 means missing
    idxs = np.array([bin_id_to_idx.get(b, -1) for b in chr_bins], dtype=int)

    new_mat = np.zeros((n, n), dtype=hic_mat.dtype)
    # Find indices present in both
    mask = idxs != -1
    idxs_present = idxs[mask]

    # Fill submatrix using advanced indexing
    # Only for bins present in both reference and hic_mat
    new_mat[np.ix_(mask, mask)] = hic_mat[np.ix_(idxs_present, idxs_present)]
    print("Alignment complete.")
    return new_mat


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
def get_chr_block_bounds(chr_bins: list[str]) -> list[tuple[int, int, int]]:
    """
    Return chromosome block bounds as a list of:
        (chr_id, start_idx, end_idx)
    with end_idx excluded.

    Assumes chr_bins are ordered by chromosome, e.g.
    ['1:0', '1:5000', ..., '2:0', ...]
    """
    if not chr_bins:
        return []

    bounds: list[tuple[int, int, int]] = []

    start = 0
    current_chr = int(chr_bins[0].split(":")[0])

    for i in range(1, len(chr_bins)):
        chr_id = int(chr_bins[i].split(":")[0])
        if chr_id != current_chr:
            bounds.append((current_chr, start, i))
            current_chr = chr_id
            start = i

    bounds.append((current_chr, start, len(chr_bins)))
    return bounds


def smooth_hic_block_ignore_zeros(block: np.ndarray, sigma: float) -> np.ndarray:
    """
    Gaussian smoothing inside one block, while avoiding dilution by zeros.
    """
    if sigma <= 0.0 or block.size == 0:
        return block.astype(np.float32, copy=True)

    block_f = block.astype(np.float32, copy=False)
    valid = (block_f > 0).astype(np.float32)

    blurred_num = gaussian_filter(block_f, sigma=sigma, mode="constant", cval=0.0)
    blurred_den = gaussian_filter(valid,   sigma=sigma, mode="constant", cval=0.0)

    out = np.divide(
        blurred_num,
        blurred_den,
        out=np.zeros_like(blurred_num, dtype=np.float32),
        where=blurred_den > 0
    )
    return out


def smooth_hic_by_chr_blocks(
    hic_mat: np.ndarray,
    chr_bins: list[str],
    sigma: float,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """
    Smooth a Hi-C matrix block-by-block (chromosome x chromosome) using the
    same sigma for every block, while respecting chromosome boundaries.
    """
    n = hic_mat.shape[0]

    if hic_mat.shape[0] != hic_mat.shape[1]:
        raise ValueError("hic_mat must be square.")
    if len(chr_bins) != n:
        raise ValueError("len(chr_bins) must match hic_mat shape.")

    bounds = get_chr_block_bounds(chr_bins)
    out = np.zeros((n, n), dtype=dtype)

    for i, (_, a0, a1) in enumerate(bounds):
        for j in range(i, len(bounds)):
            _, b0, b1 = bounds[j]
            block = hic_mat[a0:a1, b0:b1]

            if sigma > 0.0 and np.any(block > 0):
                block_smoothed = smooth_hic_block_ignore_zeros(block, sigma=sigma)
            else:
                block_smoothed = block.astype(dtype, copy=False)

            out[a0:a1, b0:b1] = block_smoothed

            if i != j:
                out[b0:b1, a0:a1] = block_smoothed.T

    return out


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
        watson_seq = str(chr_sequence[0])
        crick_seq = str(chr_sequence[1])
        chr_kmer_indices[chr_id] = {
            "watson": build_kmer_index(watson_seq, ksize),
            "crick": build_kmer_index(crick_seq, ksize)
        }
        pass
    return chr_kmer_indices

def index_and_count_all_kmers(
    genome_kmer_indices: Dict[str, Dict[str, Dict[str, List[int]]]],
    kmers: List[str],
    ksize: int,
    bin_size: int,
    genome: "gn.Genome",
    chr_bins: List[str],
    show_progress: bool = True,
) -> (Dict[str, np.ndarray], np.ndarray):
    """
    For each kmer, directly build its binned count vector as we enumerate occurrences.
    Returns:
        - kmers_occ: {kmer: np.ndarray[(occurrences, 4)]}
        - kmers_mat: np.ndarray [n_kmers x n_bins] with binned counts
    """
    n_kmers = len(kmers)
    n_bins = len(chr_bins)
    kmers_occ = {}
    kmers_mat = np.zeros((n_kmers, n_bins), dtype=np.uint32)
    bin_lookup = map_chr_bins_indices(chr_bins)

    iterable = tqdm(enumerate(kmers), total=n_kmers, desc="Indexing", unit="kmer") if show_progress else enumerate(kmers)
    for i, kmer in iterable:
        kmer_occurrences = []
        for chr_id, strand_dict in genome_kmer_indices.items():
            # Watson
            positions = strand_dict["watson"].get(kmer, [])
            if positions:
                watson_positions = np.array(positions, dtype=np.uint32)
                watson_bins = (watson_positions // bin_size) * bin_size
                # Fill binned counts
                for pos, b_start in zip(watson_positions, watson_bins):
                    col_idx = bin_lookup.get((chr_id, b_start))
                    if col_idx is not None:
                        kmers_mat[i, col_idx] += 1
                watson_rows = np.column_stack((
                    np.full(len(positions), chr_id, dtype=np.uint32),
                    np.zeros(len(positions), dtype=np.uint32),
                    watson_positions,
                    watson_bins
                ))
                kmer_occurrences.append(watson_rows)
            # Crick
            crick_positions = strand_dict["crick"].get(kmer, [])
            if crick_positions:
                chr_len = len(genome.chr_sequences[chr_id][1])
                crick_positions_arr = np.array(crick_positions, dtype=np.uint32)
                watson_pos = chr_len - crick_positions_arr - ksize
                crick_bins = (watson_pos // bin_size) * bin_size
                for pos, b_start in zip(watson_pos, crick_bins):
                    col_idx = bin_lookup.get((chr_id, b_start))
                    if col_idx is not None:
                        kmers_mat[i, col_idx] += 1
                crick_rows = np.column_stack((
                    np.full(len(crick_positions), chr_id, dtype=np.uint32),
                    np.ones(len(crick_positions), dtype=np.uint32),
                    crick_positions_arr,
                    crick_bins
                ))
                kmer_occurrences.append(crick_rows)
        if kmer_occurrences:
            kmers_occ[kmer] = np.vstack(kmer_occurrences).astype(np.uint32)
        else:
            kmers_occ[kmer] = np.zeros((0, 4), dtype=np.uint32)

    return kmers_occ, kmers_mat


def build_hic_matrix(
    sparse_binned_path      : str,
    fragments_binned_path   : str,
    bin_size                : int,
    plot                    : bool = False,
    smooth_sigma            : float | None = 1.0,
) -> Tuple[np.ndarray, pd.DataFrame, List[str]]:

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

    df_frags = pd.read_csv(fragments_binned_path, sep="\t")
    chr_bins = split_chr_in_bins(bin_size)

    if EXCLUDE_CHR:
        idx_to_remove = df_frags.loc[df_frags["chrom"].isin(EXCLUDE_CHR)].index.to_numpy()
        if idx_to_remove.size:
            df_frags.drop(idx_to_remove, inplace=True)
            keep_mask = ~np.isin(np.arange(hic_mat.shape[0]), idx_to_remove)
            hic_mat = hic_mat[keep_mask][:, keep_mask]
            print(f"Excluded chromosomes {EXCLUDE_CHR} → new Hi‑C shape {hic_mat.shape}")

    # Align the Hi-C matrix
    hic_mat = align_hic_to_bins(hic_mat, df_frags, chr_bins)
    print(f"Hi‑C matrix aligned to {len(chr_bins)} reference bins, shape: {hic_mat.shape}")

    if smooth_sigma is not None and smooth_sigma > 0.0:
        hic_mat = smooth_hic_by_chr_blocks(
            hic_mat=hic_mat,
            chr_bins=chr_bins,
            sigma=smooth_sigma,
            dtype=np.float32,
        )
    else:
        hic_mat = hic_mat.astype(np.uint32)

    print(" done.")

    print(f"Hi‑C matrix ready with shape {hic_mat.shape} and {len(chr_bins)} bins.")
    if plot:
        print("Plotting Hi‑C map...")
        filename = f"hic_map"

        if bin_size % 1_000 == 0:
            binning_str = f"{bin_size // 1_000}kb"
        else:
            binning_str = f"{bin_size}bp"

        filename += f"_{binning_str}"
        if smooth_sigma is not None and smooth_sigma > 0.0:
            sigma_str = str(smooth_sigma).replace(".", "p")
            filename += f"_smoothing_sigma_{sigma_str}"
        else:
            filename += f"_no_smoothing"
        plot_path = join(dirname(sparse_binned_path), f"{filename}")

        plot_hic_map(
            mat=hic_mat,
            bins=chr_bins,
            log_scale=True,
            title="Hi‑C Map",
            outpath=plot_path,
            plot_format="pdf",
        )
        print("Hi‑C map saved.")

    return hic_mat, df_frags, chr_bins


def kmerize(
    genome_path             : str,
    ksize                   : int,
    binning                 : str,
    output_dir              : str,
    sparse_binned_path      : str,
    fragments_binned_path   : str,
    gaussian_blur_sigma     : float | None =  None,
    force                   : bool = False,
    plot                    : bool = False,
    progress                : bool = True,
) -> None:
    print("Kmerization started")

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

    # ----------------------------------------------------------------------
    # Genome preparation (using genomatch Genome class)
    # ----------------------------------------------------------------------
    genome_name = genome_path.rsplit("/", 1)[-1].split(".")[0]
    genome = gn.Genome(fasta_path=genome_path, binsize=bin_size)
    print(f"Genome '{genome_name}' loaded with {len(genome.chr_sequences)} chromosomes.")

    # ---------------------------------------------------------------------
    # K‑mer list
    # ---------------------------------------------------------------------
    full_kmers_list = generate_kmers(ksize, "acgt")
    full_kmers_list.sort()
    # kmers_list = kmers_list[:100]
    print(f"Total kmers   : 4 ** {ksize} = {len(full_kmers_list):,}")

    # ---------------------------------------------------------------------
    # Output preparation
    # ---------------------------------------------------------------------
    kmerus_path = join(output_dir, f"{genome_name}_kmerus_k{ksize}_{bin_size}bp.npz")
    if exists(kmerus_path) and not force:
        print(f"Kmerus already exists at {kmerus_path}. Use --force to overwrite.")
        print(" done.")
        return

    if exists(kmerus_path) and force:
        print(f"Overwriting existing kmerus at {kmerus_path}…")
    else:
        print(f"No existing kmerus found at {kmerus_path}, proceeding with kmerization…")
    # ---------------------------------------------------------------------
    # Hi‑C matrix preparation (sparse to dense conversion, alignment, normalisation)
    # ---------------------------------------------------------------------
    hic_mat_i32, df_frags, chr_bins = build_hic_matrix(
        sparse_binned_path=sparse_binned_path,
        fragments_binned_path=fragments_binned_path,
        bin_size=bin_size,
        smooth_sigma=gaussian_blur_sigma,
        plot=plot
    )
    print(f"Bins per genome: {len(chr_bins)}")


    # ---------------------------------------------------------------------
    # Indexing & counting
    # ---------------------------------------------------------------------
    # 1. Build the genome-wide k-mer index (single scan per chromosome)
    print("Indexing genome k-mers…", end="", flush=True)
    genome_kmer_index = index_genome_kmers(genome, ksize)
    print(" done.")

    # 2. Index and count in one go!
    print("Indexing and counting all k-mers for each chromosome bin…", end="", flush=True)
    kmers_index, kmers_mat_i32 = index_and_count_all_kmers(
        genome_kmer_indices=genome_kmer_index,
        kmers=full_kmers_list,
        ksize=ksize,
        bin_size=bin_size,
        genome=genome,
        chr_bins=chr_bins,
        show_progress=progress
    )
    print(" done.")


    print(f"Total kmers with occurrences: {len(kmers_index):,}")
    print(" done.")

    # ---------------------------------------------------------------------
    # Save NPZ
    # ---------------------------------------------------------------------
    print(f"Saving results to {kmerus_path}…", end="", flush=True)
    np.savez_compressed(
        kmerus_path,
        **kmers_index,  # each key = kmer, value = (occ, 4) ndarray
        matrix=kmers_mat_i32,
        hic=hic_mat_i32,
    )

    print(f"Kmerization on the {genome_name} genome finished")