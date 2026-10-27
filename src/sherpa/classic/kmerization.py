from __future__ import annotations

import os
import re
from collections import defaultdict
from itertools import product
from os.path import dirname, exists, join
from typing import Dict, List

import cooler
import h5py
import numpy as np
from tqdm import tqdm

import sherpa.classic.classes.genome as gn
from sherpa.classic.plot import plot_hic_map

EXCLUDE_CHR: List[str] = ["mitochondrion", "2_micron"]

_ROMAN_TO_INT: Dict[str, int] = {
    "I": 1, "V": 5, "X": 10, "L": 50,
    "C": 100, "D": 500, "M": 1000,
}


def _roman_to_int(roman: str) -> int | None:
    """Convert a roman numeral string to int, or return None if invalid."""
    if not roman:
        return None
    total = 0
    prev = 0
    for ch in reversed(roman.upper()):
        if ch not in _ROMAN_TO_INT:
            return None
        value = _ROMAN_TO_INT[ch]
        if value < prev:
            total -= value
        else:
            total += value
        prev = value
    return total

# Saccharomyces cerevisiae chromosome sizes (bp)
CHR_LENGTHS: Dict[int, int] = {
    1: 230_218,
    2: 813_184,
    3: 316_620,
    4: 1_531_933,
    5: 576_874,
    6: 270_161,
    7: 1_090_940,
    8: 562_643,
    9: 439_888,
    10: 745_751,
    11: 666_816,
    12: 1_078_177,
    13: 924_431,
    14: 784_333,
    15: 1_091_291,
    16: 948_066,
}


def parse_binning_to_bp(binning: str) -> int:
    """
    Parse a human-readable binning string into base pairs.

    Accepted examples:
    - 1000
    - 1000bp
    - 1kb
    - 2kb
    - 5kb
    - 1Mb
    """
    text = str(binning).strip().lower()

    if text.isdigit():
        return int(text)

    match = re.fullmatch(r"(\d+)\s*(bp|kb|mb)", text)
    if match is None:
        raise ValueError(
            f"Cannot parse binning string '{binning}'. "
            "Expected formats like '1000', '1000bp', '1kb', '5kb', '1mb'."
        )

    value = int(match.group(1))
    unit = match.group(2)

    factors = {
        "bp": 1,
        "kb": 1_000,
        "mb": 1_000_000,
    }
    return value * factors[unit]


def format_bp_label(bp: int) -> str:
    """Return a compact human-readable binning label."""
    if bp % 1_000_000 == 0:
        return f"{bp // 1_000_000}mb"
    if bp % 1_000 == 0:
        return f"{bp // 1_000}kb"
    return f"{bp}bp"


def generate_kmers(kmer_size: int, alphabet: str = "acgt") -> List[str]:
    return ["".join(kmer) for kmer in product(alphabet, repeat=kmer_size)]


def build_kmer_index(sequence: str, ksize: int) -> Dict[str, List[int]]:
    kmer_dict = defaultdict(list)
    n = len(sequence)
    for i in range(n - ksize + 1):
        kmer = sequence[i:i + ksize]
        kmer_dict[kmer].append(i)
    return kmer_dict


def map_chr_bins_indices(chr_bins: List[str]) -> Dict[tuple[int, int], int]:
    bin_lookup = {}
    for idx, cb in enumerate(chr_bins):
        chr_id_str, bin_start_str = cb.split(":")
        bin_lookup[(int(chr_id_str), int(bin_start_str))] = idx
    return bin_lookup

def normalize_chrom_name(chrom: str) -> str:
    """
    Return a normalized chromosome name for robust comparisons.

    Examples
    --------
    'chr1' -> 'chr1'
    'mitochondrion' -> 'mitochondrion'
    '2_micron' -> '2_micron'
    """
    return str(chrom).strip().lower()


def build_cooler_bin_table(
    clr: cooler.Cooler,
    excluded_chroms: List[str] | None = None,
) -> tuple[np.ndarray, List[str]]:
    """
    Build the Genomatch bin labels from the cooler bin table and return
    the row mask to keep only supported chromosomes.

    Returns
    -------
    keep_idx : np.ndarray
        Integer indices of cooler bins kept after chromosome filtering.
    chr_bins : list[str]
        Genomatch-style bin labels '<chr_id>:<start>'.

    Notes
    -----
    - Standard nuclear chromosomes are expected to end with an integer
      (e.g. 'chr1', 'chr2', ..., 'chr16').
    - Chromosomes listed in `excluded_chroms` are removed before parsing.
    - This is the right place to exclude mitochondrial DNA and 2-micron plasmid.
    """
    if excluded_chroms is None:
        excluded_chroms = []

    excluded_set = {normalize_chrom_name(c) for c in excluded_chroms}

    bins_df = clr.bins()[:][["chrom", "start"]].copy()
    bins_df["chrom_norm"] = bins_df["chrom"].astype(str).map(normalize_chrom_name)

    keep_mask = ~bins_df["chrom_norm"].isin(excluded_set)
    bins_df = bins_df.loc[keep_mask].copy()

    if bins_df.empty:
        raise ValueError(
            "No bins left after chromosome filtering. "
            f"Excluded chromosomes: {sorted(excluded_set)}"
        )

    arabic = bins_df["chrom"].astype(str).str.extract(r"(\d+)$")[0]
    roman = bins_df["chrom"].astype(str).str.extract(r"([IVXLCDM]+)$", flags=re.IGNORECASE)[0]

    chr_ids = arabic.where(arabic.notna(), roman.map(_roman_to_int, na_action="ignore"))
    if chr_ids.isna().any():
        bad = bins_df.loc[chr_ids.isna(), "chrom"].astype(str).unique().tolist()
        raise ValueError(
            "Could not extract chromosome ids from the remaining cooler bins. "
            "Only standard nuclear chromosomes ending with an integer (e.g. 'chr1') "
            "or a roman numeral (e.g. 'chrI') are supported at this stage. "
            f"Unsupported chromosome names after filtering: {bad}"
        )

    bins_df["chr_id"] = chr_ids.astype(int)
    bins_df["bin_label"] = (
        bins_df["chr_id"].astype(str)
        + ":"
        + bins_df["start"].astype(int).astype(str)
    )

    keep_idx = bins_df.index.to_numpy(dtype=np.int64)
    chr_bins = bins_df["bin_label"].tolist()

    return keep_idx, chr_bins

def list_mcool_resolutions(mcool_path: str) -> List[int]:
    """
    Return all available resolutions from a multi-resolution cooler file.
    """
    if not exists(mcool_path):
        raise FileNotFoundError(f".mcool file not found: {mcool_path}")

    with h5py.File(mcool_path, "r") as h5:
        if "resolutions" not in h5:
            raise ValueError(
                f"File '{mcool_path}' does not look like a multi-resolution cooler. "
                "Missing top-level group 'resolutions'."
            )
        resolutions = sorted(int(key) for key in h5["resolutions"].keys())
    return resolutions


def choose_hic_plot_limits(
    mat: np.ndarray,
    balanced: bool,
) -> tuple[float | None, float | None, bool]:
    """
    Pick sensible plotting parameters for Hi-C matrices.

    Raw matrices:
        - log scale works well
        - keep default full dynamic range

    Balanced matrices:
        - still use log scale, but clip the upper tail using robust percentiles
          so the matrix does not collapse visually into one flat color
        - ignore zeros / NaNs when computing limits
    """
    finite = mat[np.isfinite(mat)]
    finite = finite[finite > 0]

    if finite.size == 0:
        return None, None, True

    if not balanced:
        return None, None, True

    # Compute limits in log10 space to get a meaningful dynamic range
    log_finite = np.log10(finite)
    log_finite = log_finite[np.isfinite(log_finite)]
    if log_finite.size == 0:
        return None, None, True

    vmin = float(10 ** np.percentile(log_finite, 2))
    vmax = float(10 ** np.percentile(log_finite, 99.5))

    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin <= 0 or vmin >= vmax:
        return None, None, True

    return vmin, vmax, True


def load_hic_matrix_from_mcool(
    mcool_path: str,
    bin_size: int,
    plot: bool = False,
    use_balanced: bool = False,
) -> tuple[np.ndarray, List[str], bool]:
    """
    Load one resolution from a .mcool file, optionally apply ICE balancing,
    exclude unwanted chromosomes, and optionally plot the corresponding Hi-C map.

    Parameters
    ----------
    use_balanced : bool
        If True, request balanced (ICE-normalized) values. This requires a
        'weight' column in the cooler bin table. If the column is missing,
        the matrix is loaded raw and a warning is printed.

    Returns
    -------
    hic_mat : np.ndarray
        Dense Hi-C matrix at the requested resolution after chromosome filtering.
    chr_bins : list[str]
        Bin labels formatted as '<chr_id>:<bin_start>'.
    is_balanced : bool
        True if balanced values were actually loaded.
    """
    available_resolutions = list_mcool_resolutions(mcool_path)
    if bin_size not in available_resolutions:
        available_str = ", ".join(format_bp_label(r) for r in available_resolutions)
        raise ValueError(
            f"Requested binning '{format_bp_label(bin_size)}' ({bin_size} bp) is not "
            f"available in '{mcool_path}'. Available resolutions: {available_str}"
        )

    cooler_uri = f"{mcool_path}::/resolutions/{bin_size}"
    clr = cooler.Cooler(cooler_uri)

    bins_df = clr.bins()[:]
    has_weight = "weight" in bins_df.columns

    if use_balanced and not has_weight:
        print(
            "[KMER] :: [WARN ] : --balanced requested but no 'weight' column found "
            f"in '{mcool_path}' at resolution {format_bp_label(bin_size)}. "
            "Falling back to raw counts."
        )

    is_balanced = use_balanced and has_weight
    hic_mat = clr.matrix(balance=is_balanced, sparse=False)[:]

    hic_mat = np.asarray(hic_mat, dtype=np.float64)
    np.nan_to_num(hic_mat, nan=0.0, copy=False)

    keep_idx, chr_bins = build_cooler_bin_table(
        clr=clr,
        excluded_chroms=EXCLUDE_CHR,
    )

    hic_mat = hic_mat[np.ix_(keep_idx, keep_idx)]

    if hic_mat.shape[0] != len(chr_bins):
        raise ValueError(
            "Inconsistent cooler content after chromosome filtering: matrix size does "
            f"not match number of bins. Matrix shape = {hic_mat.shape}, "
            f"n_bins = {len(chr_bins)}"
        )

    if plot:
        print("Plotting Hi-C map...")

        vmin, vmax, use_log = choose_hic_plot_limits(hic_mat, balanced=is_balanced)

        plot_name = f"hic_map_{format_bp_label(bin_size)}"
        plot_name += "_balanced" if is_balanced else "_raw"

        plot_path = join(dirname(mcool_path), plot_name)

        plot_hic_map(
            mat=hic_mat,
            bins=chr_bins,
            log_scale=use_log,
            balanced=is_balanced,
            vmin=vmin if vmin is not None else 0.0,
            vmax=vmax,
            title=(
                f"Hi-C map ({format_bp_label(bin_size)}, "
                f"{'balanced' if is_balanced else 'raw'})"
            ),
            outpath=plot_path,
            plot_format="pdf",
        )

        print("Hi-C map saved.")

    return hic_mat, chr_bins, is_balanced


def index_genome_kmers(
    genome: "gn.Genome",
    ksize: int
) -> Dict[int, Dict[str, Dict[str, List[int]]]]:
    chr_kmer_indices = {}
    for chr_id, chr_sequence in genome.chr_sequences.items():
        watson_seq = str(chr_sequence[0])
        crick_seq = str(chr_sequence[1])
        chr_kmer_indices[chr_id] = {
            "watson": build_kmer_index(watson_seq, ksize),
            "crick": build_kmer_index(crick_seq, ksize),
        }
    return chr_kmer_indices


def index_and_count_all_kmers(
    genome_kmer_indices: Dict[int, Dict[str, Dict[str, List[int]]]],
    kmers: List[str],
    ksize: int,
    bin_size: int,
    genome: "gn.Genome",
    chr_bins: List[str],
    show_progress: bool = True,
) -> tuple[Dict[str, np.ndarray], np.ndarray]:
    n_kmers = len(kmers)
    n_bins = len(chr_bins)
    kmers_occ = {}
    kmers_mat = np.zeros((n_kmers, n_bins), dtype=np.uint32)
    bin_lookup = map_chr_bins_indices(chr_bins)

    iterable = (
        tqdm(enumerate(kmers), total=n_kmers, desc="Indexing", unit="kmer")
        if show_progress else enumerate(kmers)
    )

    for i, kmer in iterable:
        kmer_occurrences = []

        for chr_id, strand_dict in genome_kmer_indices.items():
            positions = strand_dict["watson"].get(kmer, [])
            if positions:
                watson_positions = np.array(positions, dtype=np.uint32)
                watson_bins = (watson_positions // bin_size) * bin_size

                for pos, b_start in zip(watson_positions, watson_bins):
                    col_idx = bin_lookup.get((chr_id, b_start))
                    if col_idx is not None:
                        kmers_mat[i, col_idx] += 1

                watson_rows = np.column_stack((
                    np.full(len(positions), chr_id, dtype=np.uint32),
                    np.zeros(len(positions), dtype=np.uint32),
                    watson_positions,
                    watson_bins,
                ))
                kmer_occurrences.append(watson_rows)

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
                    crick_bins,
                ))
                kmer_occurrences.append(crick_rows)

        if kmer_occurrences:
            kmers_occ[kmer] = np.vstack(kmer_occurrences).astype(np.uint32)
        else:
            kmers_occ[kmer] = np.zeros((0, 4), dtype=np.uint32)

    return kmers_occ, kmers_mat


def kmerize(
    genome_path: str,
    ksize: int,
    binning: str,
    output_dir: str,
    mcool_path: str,
    force: bool = False,
    plot: bool = False,
    progress: bool = True,
    use_balanced: bool = False,
) -> None:
    print("Kmerization started")

    bin_size = parse_binning_to_bp(binning)

    print(f"Genome path   : {genome_path}")
    print(f"Multi-cooler  : {mcool_path}")
    print(f"K-mer size    : {ksize}")
    print(f"Bin size      : {bin_size} bp")

    genome_name = genome_path.rsplit("/", 1)[-1].split(".")[0]
    genome = gn.Genome(fasta_path=genome_path, binsize=bin_size)
    print(f"Genome '{genome_name}' loaded with {len(genome.chr_sequences)} chromosomes.")

    full_kmers_list = generate_kmers(ksize, "acgt")
    full_kmers_list.sort()
    print(f"Total kmers   : 4 ** {ksize} = {len(full_kmers_list):,}")

    os.makedirs(output_dir, exist_ok=True)
    balanced_suffix = "_balanced" if use_balanced else "_raw"
    kmerus_path = join(output_dir, f"{genome_name}_kmerus_k{ksize}_{bin_size}bp{balanced_suffix}.npz")

    if exists(kmerus_path) and not force:
        print(f"Kmerus already exists at {kmerus_path}. Use --force to overwrite.")
        return

    if exists(kmerus_path) and force:
        print(f"Overwriting existing kmerus at {kmerus_path}...")
    else:
        print(f"No existing kmerus found at {kmerus_path}, proceeding...")

    hic_mat, chr_bins, is_balanced = load_hic_matrix_from_mcool(
        mcool_path=mcool_path,
        bin_size=bin_size,
        plot=plot,
        use_balanced=use_balanced,
    )
    print(
        f"Hi-C matrix ready with shape {hic_mat.shape} and {len(chr_bins)} bins "
        f"({'balanced' if is_balanced else 'raw'})"
    )

    print("Indexing genome k-mers...", end="", flush=True)
    genome_kmer_index = index_genome_kmers(genome, ksize)
    print(" done.")

    print("Indexing and counting all k-mers for each chromosome bin...", end="", flush=True)
    kmers_index, kmers_mat = index_and_count_all_kmers(
        genome_kmer_indices=genome_kmer_index,
        kmers=full_kmers_list,
        ksize=ksize,
        bin_size=bin_size,
        genome=genome,
        chr_bins=chr_bins,
        show_progress=progress,
    )
    print(" done.")

    print(f"Saving results to {kmerus_path}...", end="", flush=True)
    np.savez_compressed(
        kmerus_path,
        **kmers_index,
        matrix=kmers_mat,
        hic=hic_mat,
        chr_bins=chr_bins
    )
    print(" done.")
    print(f"Kmerization on genome '{genome_name}' finished")