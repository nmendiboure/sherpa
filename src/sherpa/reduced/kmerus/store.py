import numpy as np

from sherpa.reduced.cache import Cache

# a=0 c=1 g=2 t=3, anything else (n, ...) = 4 and kills the k-mer
CODE = np.full(256, 4, dtype=np.uint8)
for _i, _c in enumerate(b"acgt"):
    CODE[_c] = _i
    CODE[ord(chr(_c).upper())] = _i


def encode(seq, ksize: int) -> np.ndarray:
    # Base-4 code of the k-mer starting at each position, -1 if it holds a non acgt letter.
    # Code order is alphabetical order: aaaa..a = 0, tttt..t = 4**k - 1.
    if isinstance(seq, str):
        seq = seq.encode()
    b = CODE[np.frombuffer(seq, dtype=np.uint8)]
    n = len(b) - ksize + 1
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    codes = np.zeros(n, dtype=np.int64)
    bad = np.zeros(n, dtype=bool)
    for j in range(ksize):
        codes = codes * 4 + b[j:j + n]
        bad |= b[j:j + n] == 4
    codes[bad] = -1
    return codes


class Kmerus(Cache):
    BLOCK = "kmerus"
    VERSION = 1
    COLUMNS = (
        "genome",                                           # all sequences glued, uint8
        "seq_chrom", "seq_strand", "seq_start", "seq_size",  # one row per (chr, strand)
        "kmer_ptr", "occ",                                  # CSR: k-mer code -> starts in genome
    )

    def __init__(self, path: str):
        super().__init__(path)
        self.ksize = int(self.params["ksize"])

    def occurrences(self, kmer: str) -> np.ndarray:
        c = int(encode(kmer, self.ksize)[0])
        return self.occ[self.kmer_ptr[c]:self.kmer_ptr[c + 1]]

    def pairs(self, sequence: str):
        """
        Every (site, locus) where the k-mer at `site` of `sequence` sits in the genome.
        Returns site and g (start in genome), ordered by site then genome order.
        """
        codes = encode(sequence, self.ksize)
        sites = np.flatnonzero(codes >= 0)
        lo = self.kmer_ptr[codes[sites]]
        cnt = self.kmer_ptr[codes[sites] + 1] - lo

        # concatenate the ranges occ[lo:lo+cnt] without a python loop
        site = np.repeat(sites, cnt)
        first = np.cumsum(cnt) - cnt
        idx = np.repeat(lo - first, cnt) + np.arange(cnt.sum())
        return site, np.asarray(self.occ[idx], dtype=np.int64)

    def locate(self, g):
        # global index -> (row in seq_*, strand-local position)
        row = np.searchsorted(self.seq_start, g, side="right") - 1
        return row, g - self.seq_start[row]

    def sequence(self, chrom: int, strand: int) -> np.ndarray:
        r = np.flatnonzero((self.seq_chrom == chrom) & (self.seq_strand == strand))[0]
        return self.genome[self.seq_start[r]:self.seq_start[r] + self.seq_size[r]]
