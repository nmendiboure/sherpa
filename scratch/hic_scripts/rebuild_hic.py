#!/usr/bin/env python
"""Build the Hi-C map of resources/hicmap/ from the raw AD265 + AD266 contacts.

Only needed to change the map: the .mcool already holds 1 to 40 kb.

    bash bash/unpack_resources.sh --all      once: unpacks the raw contacts
    python scratch/hic_scripts/rebuild_hic.py

The raw contacts give fragment numbers, not positions. The fragment list must therefore be the one
of the genome the reads were aligned on, S288c_DSB_chr3_rDNA (DpnII + HinfI). With another list
every position is shifted without any error, hence the check on the number of fragments.

That genome carries the DSB construct on chr5 and is 1739 bp longer there. Positions are written
in S288c coordinates, those of resources/genomes/.
"""

import sys
import tempfile
from pathlib import Path

import cooler
import numpy as np
import pandas as pd
import scipy.sparse as sp

HICMAP = Path(__file__).resolve().parents[2] / "resources" / "hicmap"
CONTACTS = HICMAP / "AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20.txt"
FRAGMENTS = HICMAP / "fragments_list_S288c_DSB_chr3_rDNA_DpnIIHinfI.txt"
OUTPUT = HICMAP / "AD265_AD266_S288c_1kb.mcool"

RESOLUTIONS = [1000, 2000, 4000, 5000, 8000, 10000, 20000, 40000]
CHROMOSOMES = [f"chr{k}" for k in range(1, 17)] + ["mitochondrion", "2_micron"]

# DSB construct on chr5: 116166-116969 in S288c, 116166-118708 in the alignment genome
CONSTRUCT_END, CONSTRUCT_END_S288C = 118_708, 116_969


def to_s288c(chrom: np.ndarray, position: np.ndarray) -> np.ndarray:
    """Positions of the alignment genome, in S288c coordinates."""
    after = position - (CONSTRUCT_END - CONSTRUCT_END_S288C)
    moved = np.where(position > CONSTRUCT_END, after,
                     np.minimum(position, CONSTRUCT_END_S288C))
    return np.where(chrom == "chr5", moved, position)


def main() -> None:
    for path in (CONTACTS, FRAGMENTS):
        if not path.exists():
            sys.exit(f"Missing {path}: run bash/unpack_resources.sh --all first.")

    frags = pd.read_csv(FRAGMENTS, sep="\t")
    with open(CONTACTS) as file:
        n_expected = int(file.readline().split()[0])
    if len(frags) != n_expected:
        sys.exit(f"{FRAGMENTS.name} has {len(frags)} fragments, the contacts {n_expected}: "
                 "this is the list of another genome.")

    # Each fragment goes to the bin of its middle
    chrom = frags["chrom"].to_numpy()
    middle = to_s288c(chrom, ((frags["start_pos"] + frags["end_pos"]) // 2).to_numpy())
    sizes = pd.Series(to_s288c(chrom, frags["end_pos"].to_numpy())).groupby(chrom).max()
    bins = cooler.binnify(sizes[CHROMOSOMES], RESOLUTIONS[0])
    first = bins.reset_index().groupby("chrom", observed=True)["index"].first()
    bin_of = frags["chrom"].map(first).astype(int).to_numpy() + middle // RESOLUTIONS[0]

    contacts = pd.read_csv(CONTACTS, sep="\t", skiprows=1, header=None).to_numpy()
    i, j = np.sort(bin_of[contacts[:, :2]], axis=1).T
    matrix = sp.coo_matrix((contacts[:, 2], (i, j)), shape=(len(bins),) * 2).tocsr()
    matrix.sort_indices()
    matrix = matrix.tocoo()
    pixels = pd.DataFrame({"bin1_id": matrix.row, "bin2_id": matrix.col, "count": matrix.data})

    with tempfile.TemporaryDirectory() as tmp:
        base = f"{tmp}/base.cool"
        cooler.create_cooler(base, bins, pixels)
        cooler.zoomify_cooler(base, str(OUTPUT), RESOLUTIONS, chunksize=10_000_000)
    for resolution in RESOLUTIONS:
        cooler.balance_cooler(cooler.Cooler(f"{OUTPUT}::resolutions/{resolution}"), store=True)
    print(f"{OUTPUT}: {pixels['count'].sum()} contacts, {len(frags)} fragments")


if __name__ == "__main__":
    main()
