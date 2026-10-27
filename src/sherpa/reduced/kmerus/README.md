# kmerus

Where every k-mer of the genome sits, both strands. Depends on fasta and k only.

`python -m sherpa.reduced.kmerus.build -f FASTA -k 8 -o CACHES` -> `kmerus/<genome>_k<k>/`

| column | dtype | shape | |
|---|---|---|---|
| genome | uint8 | (genome_size,) | all sequences glued: chr1 watson, chr1 crick, chr2 ... (ascii) |
| seq_chrom, seq_strand | uint8 | (2 n_chr,) | chr id and strand (0 watson, 1 crick) of each sequence |
| seq_start, seq_size | int64 | (2 n_chr,) | where it starts in `genome`, its length |
| kmer_ptr | int64 | (4^k + 1,) | occurrences of code c are `occ[kmer_ptr[c]:kmer_ptr[c+1]]` |
| occ | uint32 | (n_occ,) | start in `genome` (int64 past 4 Gb) |

- Code: base 4, a=0 c=1 g=2 t=3, first letter most significant (= alphabetical order).
  k-mers with non-acgt letters are not indexed.
- Crick is the reverse complement, positions are strand-local (watson = chr_size - pos - k).
- Occurrences of a k-mer come in genome order, same rows as `kmerus[kmer][:, :3]` in the SHERPA npz.

S288c-Lys2, k=8: 116 MB, 4 s.
