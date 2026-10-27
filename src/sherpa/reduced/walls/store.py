import numpy as np

from sherpa.reduced.cache import Cache


class Walls(Cache):
    BLOCK = "walls"
    VERSION = 2
    COLUMNS = (
        "site", "chrom", "strand", "pos",                   # pair table, by site then genome order
        "w3", "stop3", "n_mm3",                             # 3' wall, every pair
        "detail_idx", "w5", "stop5", "mm_ptr", "mm_pos",    # 5' wall + mismatches, long pairs only
    )

    def __init__(self, path: str):
        super().__init__(path)
        self.ksize = int(self.meta["stats"]["ksize"])
        self.l_min_detail = int(self.params["l_min_detail"])

    def __len__(self):
        return len(self.site)

    def matched3(self) -> np.ndarray:
        # Longest matched length a fragment of each pair can reach on its own
        return self.ksize + self.w3.astype(np.int64) - self.n_mm3

    def eligible(self, l_min: int) -> np.ndarray:
        # Pairs whose fragment can become D-loop ready (matched length >= l_min)
        if l_min < self.l_min_detail:
            raise ValueError(f"cache only details pairs down to l_min={self.l_min_detail}")
        return np.flatnonzero(self.matched3() >= l_min)

    def row(self, pair: int) -> int:
        # Pair index -> row in the detail columns
        r = int(np.searchsorted(self.detail_idx, pair))
        if r == len(self.detail_idx) or self.detail_idx[r] != pair:
            raise KeyError(f"pair {pair} is not in the detail part")
        return r

    def mismatches(self, pair: int) -> np.ndarray:
        # Filament positions of the tolerated mismatches, 5' wall to 3' wall
        r = self.row(pair)
        return self.mm_pos[self.mm_ptr[r]:self.mm_ptr[r + 1]]
