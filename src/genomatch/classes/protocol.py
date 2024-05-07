import genomatch.common.utils as utils
import multiprocessing as mp
import genomatch.common.log as log

logger = log.logger
max_cpu = mp.cpu_count()


class GlobalProtocol(object):
    """Class for the global simulation protocol."""

    def __init__(self):
        self.seed: int = 0
        self.n_timepoints: int = 0
        self.timestep_capture: int = 10
        self.n_cpu_for_simu: int = 1
        self.n_cpu_for_cells: int = 1
        self.n_cpu: int = 1
        self.n_cells: int = 0
        self.binsize: int = 0
        self.crosslink_density: int = 500
        self.ksize: int = 8
        self.plot: bool = True
        self.profiler: bool = False
        self.progressbar: bool = False
        self.compress: bool = True
        self.n_traj: int = 0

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
        self.n_cpu = self.n_cpu_for_simu * self.n_cpu_for_cells
        if self.n_cpu < 1:
            logger.warning("Number of CPUs for simulation and cells must be at least 1.")
            self.n_cpu = 1
        elif self.n_cpu > max_cpu:
            logger.warning(f"Number of CPUs for simulation and cells must be at most {max_cpu}.")
            self.n_cpu = max_cpu
            self.n_cpu_for_simu = max_cpu / 4
            self.n_cpu_for_cells = max_cpu / self.n_cpu_for_simu

        if utils.is_debug():
            logger.warning("DEBUG MODE")
            if self.n_cpu > 1:
                self.profiler = False
                self.progressbar = False

        if self.profiler:
            logger.warning("CPROFILER MODE")
            self._plots = False

        if self.timestep_capture < 1:
            self.timestep_capture = 1


class SimuProtocol(GlobalProtocol):
    """Class for the simulation protocol."""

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
        self.rad54_alpha: int = 0
        self.n_triplet: int = 0
        self.n_contiguous: int = 0

    def _build(self, **kwargs):
        for attr, value in kwargs.items():
            setattr(self, attr, value)

    def create_uid(self) -> str:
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
