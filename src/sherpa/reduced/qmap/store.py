import numpy as np

from sherpa.reduced.cache import Cache


class Qmap(Cache):
    BLOCK = "qmap"
    VERSION = 1
    COLUMNS = (
        "pair_bin",                 # bin of every walls pair, -1 if the cooler has no such bin
        "bin_pairs",                # pairs per bin
        "donor_pairs",              # n_bins x n_donors, pairs of each donor per bin
        "z",                        # Z[v] = H[v] @ bin_pairs, weight of a kon seen from bin v
        "q",                        # n_bins x n_donors, P(kon lands on donor d | filament in v)
        "landing",                  # P(jump1 lands in bin b)
    )

    def __init__(self, path: str):
        super().__init__(path)
        self.dsb_bin = int(self.meta["stats"]["dsb_bin"])
        self.donors = [d["name"] for d in self.meta["stats"]["donors"]]

    def __len__(self):
        return len(self.z)

    def homologous(self) -> np.ndarray:
        # P(kon is homologous to any donor | v)
        return np.asarray(self.q).sum(axis=1)
