import genomatch.utils as tools


class GlobalProtocol(object):
    """Class for the global simulation protocol."""

    def __init__(self):
        self.seed: int = 0
        self.n_timepoints: int = 0
        self.timestep_capture: int = 10
        self.n_cpu: int = 0
        self.n_cells: int = 0
        self.binsize: int = 0
        self.crosslink_density: int = 500
        self.ksize: int = 8
        self.plot: bool = True
        self.profiler: bool = False
        self.progressbar: bool = False
        self.compress: bool = True
        self.n_plots: int = 0

    def build(self, **params):
        self._build(**params)

    def _build(self, **kwargs):
        for attr, value in kwargs.items():
            setattr(self, attr, value)
        self._checking()

    def _checking(self):
        """
        set the progress bars and the profiler on False if they were enable,
        and if we run simulations in parallel or if we are in debug mode
        """
        if tools.is_debug() or self.n_cpu > 1:
            self.progressbar = False
            self.profiler = False

        if self.profiler:
            self._plots = False

        if self.timestep_capture != 1:
            if self.timestep_capture <= 0:
                self.timestep_capture = 1


class SimuProtocol(GlobalProtocol):
    """Class for the simulation protocol."""

    def __init__(self):
        super().__init__()
        self.kon: float | int = 0.
        self.koff1: float | int = 0.
        self.koff2: float | int = 0.
        self.ke1: float | int = 0.
        self.ke2: float | int = 0.
        self.prop_rad54: float | int = 0.
        self.prop_rdh54: float | int = 0.
        self.rad54_footprint: int = 0
        self.rad54_alpha: int = 0
        self.n_triplet: int = 0
        self.n_contiguous: int = 0

    def _build(self, **kwargs):
        for attr, value in kwargs.items():
            setattr(self, attr, value)

    def create_uid(self):
        return (
            f"{self.kon:.1e}_"
            f"{self.koff1:.1e}_"
            f"{self.koff2:.1e}_"
            f"{self.ke1:.1e}_"
            f"{self.ke2:.1e}_"
            f"{self.prop_rad54:.1e}_"
            f"{self.prop_rdh54:.1e}_"
            f"{self.rad54_footprint}_"
            f"{self.rad54_alpha}_"
            f"{self.n_triplet}_"
            f"{self.n_contiguous}"
        )
