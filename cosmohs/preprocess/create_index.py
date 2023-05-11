import pandas as pd
import numpy as np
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

    df: pd.DataFrame = pd.read_csv("../../data/inputs/sequences.tsv", sep="\t")
    dict_seq = df.set_index("name")["sequence"].to_dict()

    needles: set = set()
    for filament, seq in dict_seq.items():
        needles.update(str.lower(seq[i: i + kmer_size]) for i in range(len(seq) - kmer_size + 1))

    index_dict = {}
    for ii_kmer, kmer in enumerate(needles):
        print(f"kmer #{ii_kmer} : {kmer}")
        index_dict[kmer] = {}
        for chrom, strands in haystack.items():
            index_dict[kmer][chrom] = {}
            forward_index = np.where(np.isin(strands[0], kmer))[0]
            forward_index_binned_quotient = forward_index // bin_size * bin_size
            forward_index_binned_remainder = forward_index % bin_size

            for f_bin, f_rem in zip(forward_index_binned_quotient, forward_index_binned_remainder):
                if f_bin not in index_dict[kmer][chrom]:
                    index_dict[kmer][chrom][f_bin] = ([], [])
                index_dict[kmer][chrom][f_bin][0].append(f_rem)

            reverse_index = np.where(np.isin(strands[1], kmer))[0]
            reverse_index_binned_quotient = reverse_index // bin_size * bin_size
            reverse_index_binned_remainder = reverse_index % bin_size

            for r_bin, r_rem in zip(reverse_index_binned_quotient, reverse_index_binned_remainder):
                if r_bin not in index_dict[kmer][chrom]:
                    index_dict[kmer][chrom][r_bin] = ([], [])
                index_dict[kmer][chrom][r_bin][1].append(r_rem)

    pass