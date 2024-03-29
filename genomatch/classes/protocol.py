import genomatch.utils.tools as tools

class GlobalProtocol(object):
    """Class for the global simulation protocol."""

    def __init__(self):
        self.seed = 0
        self.n_timepoints = 0
        self.timestep_capture = 10
        self.n_cpu = 0
        self.n_cells = 0
        self.binsize = 0
        self.crosslink_density = 500
        self.ksize = 8
        self.plot = True
        self.profiler = False
        self.progressbar = False
        self.compress = True
        self.n_plots = 0

    def build(self, **params):
        self._build(**params)

    def _build(self, **kwargs):
        for attr, value in kwargs.items():
            setattr(self, attr, value)
        self._checking()

    def _checking(self):
        """
        Set the progress bars and the profiler on False if they were enable,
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
        self.kon = 0.
        self.koff1 = 0.
        self.koff2 = 0.
        self.ke1 = 0.
        self.ke2 = 0.
        self.prop_rad54 = 0.
        self.prop_rdh54 = 0.
        self.rad54_footprint = 0
        self.rad54_alpha = 0
        self.n_triplet = None
        self.n_contiguous = None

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
