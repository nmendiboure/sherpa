import numpy as np
import re
from Bio import pairwise2
from simulation.genome import Genome
from Bio.pairwise2 import format_alignment


if __name__ == "__main__":
    # yeast_genome = Genome(name='yeast', read_format='fasta', desctiption='S288c-R64-2-1-v2014')
    # yeast_genome.import_chr_sequences('../data/yeast-genome/S288c-R64-2-1-v2014/Genome_S288c.fa')
    # seq1 = yeast_genome.chr_sequences['chr5'][:2000]
    # snp = np.random.choice(np.arange(0, len(seq1)), size=120, replace=False)
    # seq2 = seq1
    # for p in snp:
    #     seq2 = seq2[:p] + np.random.choice(['a', 't', 'g', 'c']) + seq2[p + 1:]

    alignments = pairwise2.align.globalxx('aattggccatgcatgc', 'atcggccaatgcatgc')

    for alignment in alignments:
        print(format_alignment(*alignment))

    print('DONE')