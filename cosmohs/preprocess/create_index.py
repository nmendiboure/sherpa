import pandas as pd
import numpy as np
from collections import defaultdict
from joblib import Parallel, delayed

import classes.genome as genome


if __name__ == '__main__':
    pickles_dir = "../../data/pickles/"
    kmer_size = 8
    bin_size = 20000

    """
    ###############
    GENOME
    ###############
    """
    s288c_can1: genome.Genome = genome.Genome(
        name="S288c_can1",
        read_format="fasta",
        description="S288c-R64-2-1-v2014 modified with 2 donor for LY : LYS2 on chr2 and CAN1 on chr5")
    s288c_can1.import_chr_sequences("../../data/inputs/genomes/S288c-CAN1/Genome_S288c_CAN1.fa")

    haystack = s288c_can1.split_sequences_into_kmers(kmer_size)

    # Importing the dataframe and creating the dictionary remain the same.
    df: pd.DataFrame = pd.read_csv("../../data/inputs/sequences.tsv", sep="\t")
    dict_seq = df.set_index("name")["sequence"].to_dict()

    # Creating the needles set remains the same.
    needles: set = set()
    for filament, seq in dict_seq.items():
        needles.update(str.lower(seq[i: i + kmer_size]) for i in range(len(seq) - kmer_size + 1))

    def process_kmer(ii_kmer, kmer):
        print(f"kmer #{ii_kmer} : {kmer}")
        local_index_dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: ([], []))))

        for chrom, strands in haystack.items():
            forward_indices = np.where(np.isin(strands[0], kmer))[0]
            reverse_indices = np.where(np.isin(strands[1], kmer))[0]

            for strand_idx, indices in enumerate([forward_indices, reverse_indices]):
                binned_quotients = indices // bin_size * bin_size
                binned_remainders = indices % bin_size

                for bin_quot, bin_rem in zip(binned_quotients, binned_remainders):
                    local_index_dict[kmer][chrom][bin_quot][strand_idx].append(bin_rem)

        return local_index_dict

    # Parallelization of the operation using joblib library.
    results = Parallel(n_jobs=-1)(delayed(process_kmer)(ii_kmer, kmer) for ii_kmer, kmer in enumerate(list(needles)[:1000]))

    # Merge the results
    index_dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: ([], []))))
    for local_index_dict in results:
        for kmer, chrom_dict in local_index_dict.items():
            for chrom, bin_dict in chrom_dict.items():
                for bin_quot, bin_vals in bin_dict.items():
                    for strand_idx, rem_list in enumerate(bin_vals):
                        index_dict[kmer][chrom][bin_quot][strand_idx].extend(rem_list)

    pass