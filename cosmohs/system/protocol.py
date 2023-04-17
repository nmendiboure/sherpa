class GlobalProtocol(object):
    def __init__(self):
        self.seed: int = 0
        self.timepoints: int = 0
        self.nb_cells: int = 0
        self.bins_size: int = 0
        self.crosslink_density: int = 0
        self.microhomology_size: int = 0
        self.singlecell_saver: int = 0
        self.profiler: bool = False
        self.progressbar: bool = False

    def get_params(self):
        return (
            self.seed,
            self.timepoints,
            self.nb_cells,
            self.crosslink_density,
            self.microhomology_size,
            self.singlecell_saver,
            self.profiler,
            self.progressbar
        )


class SimuProtocol(GlobalProtocol):
    """
    This allows to initialize a simulation specific protocol.
    That protocol will contain all the parameters that a simulation needs to run properly.
    """
    #   kon : float, probability of association for a micro-homology
    #   koff1 : float, probability of dissociation for a bound fragment
    #   koff2 : float, probability of disruption for a dloop / macro homology / zipped - fragment
    #          (actually all three represent the same thing)
    #   ke1 : float, probability of starting extension upon at a terminal dloop
    #   ke2 : float, probability of starting extension upon at an internal dloop
    #   nb_rad54 : int, number of rad54 to place on the filament
    #   nb_rdh54 : int, number of rdh54 to place on the filament
    #   threshold_mismatches: int,  number of maximum allowed mismatches per elongation / tethering
    #   consecutive_mismatches : int,  number of consecutive mismatches allowed per elongation / tethering
    def __init__(self):
        super().__init__()
        self.kon: float | int = 0.
        self.koff1: float | int = 0.
        self.koff2: float | int = 0.
        self.ke1: float | int = 0.
        self.ke2: float | int = 0.
        self.nb_rad54: int = 0
        self.nb_rdh54: int = 0
        self.rad54_footprint: int = 0
        self.rad54_tolerance: int = 0
        self.threshold_mismatches: int = 0
        self.consecutive_mismatches: int = 0
