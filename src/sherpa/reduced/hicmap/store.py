import numpy as np

from sherpa.reduced.cache import Cache


class HicMap(Cache):
    BLOCK = "hicmap"
    VERSION = 1
    COLUMNS = (
        "bin_chr", "bin_start",     # one row per bin, cooler order (chr1 first, by position)
        "contacts",                 # n_bins x n_bins, as read from the cooler, nan -> 0
        "chr_size",                 # chromosome sizes of the cooler, indexed by chr id
    )

    def __init__(self, path: str):
        super().__init__(path)
        self.resolution = int(self.params["resolution"])

    def __len__(self):
        return len(self.bin_chr)

    def bin_of(self, chrom, wpos) -> np.ndarray:
        # (chr id, watson position) -> bin index, -1 if the cooler has no such bin
        key = np.asarray(chrom, dtype=np.int64) << 32 | (np.asarray(wpos) // self.resolution * self.resolution)
        bkey = self.bin_chr.astype(np.int64) << 32 | self.bin_start
        order = np.argsort(bkey)
        at = np.clip(np.searchsorted(bkey[order], key), 0, len(bkey) - 1)
        return np.where(bkey[order][at] == key, order[at], -1)

    def names(self) -> list[str]:
        # "chr:start" labels, same as chr_bins in the SHERPA kmerus
        return [f"{c}:{s}" for c, s in zip(self.bin_chr.tolist(), self.bin_start.tolist())]
