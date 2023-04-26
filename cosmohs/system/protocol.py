import utils.tools as tools


class GlobalProtocol(object):
    """
    Initialize a batch protocol.

    A batch is an object that contains one or multiple simulations. Each simulation has its own
    protocol with specific parameters set. But all the simulations are sharing common parameters
    like the number of cells or timepoints to be comparable. That's why we define a batch with
    a global protocol before assigning simulations.

    Attributes
    ----------
    seed : int or None
        Seed to set for random processes.
    timepoints : int
        Number of total timepoints per cell per simulation.
    nb_cells : int
        Number of cells that run the same simulation, acts as replicates.
    bins_size : int
        Size of bins for contacts hic/sshic map (1000, 10000, 20000 ...).
    crosslink_density : int
        Density of the crosslink.
    microhomology_size : int
        Size of a microhomology.
    singlecell_saver : int
        Number of cells to save the plot individually (the first n cells).
    profiler : bool
        Turn on if you want to generate a prof file to see resources consumption.
    progressbar : bool
        Turn on if you want to make progress bar appear for the simulation.
    """

    def __init__(self):
        self.seed: int = 0
        self.timepoints: int = 0
        self.threads: int = 0
        self.nb_cells: int = 0
        self.bins_size: int = 0
        self.crosslink_density: int = 0
        self.microhomology_size: int = 0
        self.singlecell_saver: int = 0
        self.profiler: bool = False
        self.progressbar: bool = False

    def checking(self):
        if tools.is_debug() or self.threads > 1:
            self.progressbar = False
            self.profiler = False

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

    Attributes
    ----------
    kon : float
        Probability of association for a micro-homology.
    koff1 : float
        Probability of dissociation for a bound fragment.
    koff2 : float
        Probability of disruption for a dloop/macro homology/zipped-fragment.
    ke1 : float
        Probability of starting extension upon a terminal dloop.
    ke2 : float
        Probability of starting extension upon an internal dloop.
    prop_rad54 : float
        Fraction of rad54 along the NPF, e.g. 1 rad54 for 400 nt.
    prop_rdh54 : float
        Fraction of rdh54 along the NPF, e.g. 1 rdh54 for 1000 nt.
    threshold_mismatches: int
        Maximum number of allowed mismatches per elongation/tethering.
    consecutive_mismatches : int
        Number of consecutive mismatches allowed per elongation/tethering.
    """

    def __init__(self):
        super().__init__()
        self.kon: float = 0.
        self.koff1: float = 0.
        self.koff2: float = 0.
        self.ke1: float = 0.
        self.ke2: float = 0.
        self.prop_rad54: float = 0.
        self.prop_rdh54: float = 0.
        self.rad54_footprint: int = 0
        self.rad54_tolerance: int = 0
        self.threshold_mismatches: int = 0
        self.consecutive_mismatches: int = 0
