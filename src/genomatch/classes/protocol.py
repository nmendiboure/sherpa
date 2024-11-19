import hashlib
import genomatch.common.utils as utils
from mpi4py import MPI

import genomatch.common.log as log

logger = log.logger
__SIZE__ = MPI.COMM_WORLD.Get_size()


class GlobalProtocol(object):
    """Class for the global simulation protocol."""

    def __init__(self):
        self.seed: int = 0
        self.n_timepoints: int = 0
        self.exo1_speed: int = 0
        self.tot_time_hours: int = 0
        self.capture_every: int = 10
        self.n_cells: int = 0
        self.binsize: int = 0
        self.crosslink_density: int = 500
        self.ksize: int = 8
        self.plot: bool = True
        self.profiler: bool = False
        self.compress: bool = True
        self.taqaddum: bool = False
        self.n_traj: int = 0
        self.plot_format: str = "png"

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
        if utils.is_debug():
            logger.warning("DEBUG MODE")
            self.profiler = False

        if self.profiler:
            logger.warning("CPROFILER MODE")
            self._plots = False

        if __SIZE__ > 1:
            self.taqaddum = False
            self.profiler = False

        if self.capture_every < 1:
            self.capture_every = 1

        accepted_plot_formats = ["png", "pdf", "svg", "jpeg", "tiff", "eps"]
        if self.plot_format not in accepted_plot_formats:
            raise ValueError(f"Plot format {self.plot_format} not supported. ",
                             f"Accepted formats are {accepted_plot_formats}")

    def make_barcode(self):
        params_string = (
            f"{self.seed}"
            f"{self.n_timepoints}"
            f"{self.exo1_speed}"
            f"{self.tot_time_hours}"
            f"{self.capture_every}"
            f"{self.n_cells}"
            f"{self.binsize}"
            f"{self.crosslink_density}"
            f"{self.ksize}"
            f"{self.plot}"
            f"{self.profiler}"
            f"{self.compress}"
            f"{self.taqaddum}"
            f"{self.n_traj}"
        )
        hash_object = hashlib.sha256(params_string.encode())
        hash_int = int(hash_object.hexdigest(), 16)
        barcode = hash_int % 10 ** 10

        return str(barcode)


class SimuProtocol(GlobalProtocol):
    """Class for the simulation protocol."""

    def __init__(self):
        super().__init__()
        self.kon: float = 0.
        self.kon2: float = 0.
        self.koff1: float = 0.
        self.koff2: float = 0.
        self.kext: float = 0.
        self.kre1: float = 0.
        self.kre2: float = 0.
        self.distal_time: int = 0
        self.proximal_time: int = 0
        self.n_rad54: int | float = 0.
        self.n_rdh4: int | float = 0.
        self.rad54_footprint: int = 0
        self.mm_rad54: int = 0
        self.mm_rad51: int = 0

    def _build(self, **kwargs):
        for attr, value in kwargs.items():
            setattr(self, attr, value)

    def make_barcode(self) -> str:
        params_string = (
            f"{self.kon:.1e}"
            f"{self.kon2:.1e}"
            f"{self.koff1:.1e}"
            f"{self.koff2:.1e}"
            f"{self.kext:.1e}"
            f"{self.kre1:.1e}"
            f"{self.kre2:.1e}"
            f"{self.distal_time}"
            f"{self.proximal_time}"
            f"{self.n_rad54:.1e}"
            f"{self.n_rdh4:.1e}"
            f"{self.rad54_footprint}"
            f"{self.mm_rad54}"
            f"{self.mm_rad51}"
        )

        hash_object = hashlib.sha256(params_string.encode())
        hash_int = int(hash_object.hexdigest(), 16)
        barcode = hash_int % 10 ** 8

        return str(barcode)

