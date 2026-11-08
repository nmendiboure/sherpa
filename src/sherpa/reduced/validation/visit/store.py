import numpy as np

from sherpa.reduced.cache import Cache

# Molecular state of the filament per step, summed over its sites
STATE = (
    "n_free",                   # kon trials (open nt // (k + spacing))
    "kon", "kon_hom",           # kon this step, all / on a donor
    "n_frag", "n_frag_hom", "bp_frag_hom",
    "n_ready", "n_ready_hom",   # fragments with matched length >= l_min
    "n_dloop", "n_dloop_hom", "bp_dloop_hom",
)

# One row per D-loop of the visit, off-target ones included (donor -1)
DLOOP = (
    "visit",
    "t_micro",                  # step of the kon that became this D-loop
    "t_creation",               # step of the D-loop
    "size", "n_mm",             # heteroduplex length (nt) and tolerated mismatches
    "start",                    # 5' end on the filament
    "roadblock",                # what stopped it on the 5' side, index in ROADBLOCK
    "donor",                    # donor index in the construction yaml, -1 off-target
)
ROADBLOCK = ("filament_0", "rdh54", "dloop", "donor_0", "resection", "het_block")

# One row per visit
VISIT = ("kon", "kon_hom")


class Design(Cache):
    BLOCK = "visit_design"
    VERSION = 1
    COLUMNS = (
        "theta_id",             # theta of each row, 0 = reference
        "rep",                  # seed replicate of that theta, 0 but on the check thetas
        "x",                    # rows x len(ThetaM), natural values
        "u",                    # same point in the unit cube of the prior
        "bin_label", "bin", "bin_q",
        "bin_twin",             # same q as a main bin, on another chromosome
    )

    def __init__(self, path: str):
        super().__init__(path)
        self.names = self.params["theta_m"]
        self.n_check = int(self.params["n_check"])

    def __len__(self):
        return len(self.theta_id)

    def tasks(self):
        # (row, bin index): every row in the main bins, the first seed of the check thetas
        # in the twins as well
        main, twin = np.flatnonzero(~self.bin_twin), np.flatnonzero(self.bin_twin)
        check = (self.theta_id < self.n_check) & (self.rep == 0)
        return [(int(r), int(j)) for r in range(len(self)) for j in (np.r_[main, twin] if check[r] else main)]


class Visit(Cache):
    BLOCK = "visit"
    VERSION = 1
    COLUMNS = (
        *(f"dloop_{c}" for c in DLOOP),
        *(f"visit_{c}" for c in VISIT),
        "state_mean", "state_sq",   # steps x STATE, mean and mean square over the visits
    )

    def __init__(self, path: str):
        super().__init__(path)
        self.n_visits = int(self.params["n_visits"])
        self.dt_minutes = float(self.params["n_minutes"]) / len(self.state_mean)

    def first(self, donor=None):
        # step of the first D-loop of each visit on a donor (any donor if None), n_steps if none
        n = len(self.state_mean)
        hom = self.dloop_donor >= 0 if donor is None else self.dloop_donor == donor
        t = np.full(self.n_visits, n, dtype=np.int64)
        np.minimum.at(t, self.dloop_visit[hom], self.dloop_t_creation[hom])
        return t
