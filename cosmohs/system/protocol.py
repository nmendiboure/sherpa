import utils.tools as tools


class GlobalProtocol(object):
    """Class for the global simulation protocol."""

    def __init__(self):
        self._seed = 0
        self._timepoints = 0
        self._threads = 0
        self._nb_cells = 0
        self._bins_size = 0
        self._crosslink_density = 500
        self._microhomology_size = 8
        self._make_plots = True
        self._profiler = False
        self._progressbar = False

    @property
    def seed(self) -> int:
        """Gets the seed value."""
        return self._seed

    @seed.setter
    def seed(self, value: int):
        """Sets the seed value."""
        if not isinstance(value, int):
            raise TypeError("Seed must be an integer")
        if value < 0:
            raise ValueError("Seed cannot be negative")
        self._seed = value

    @property
    def timepoints(self) -> int:
        return self._timepoints

    @timepoints.setter
    def timepoints(self, value: int):
        if not isinstance(value, int):
            raise TypeError("Timepoints must be an integer")
        if value < 0:
            raise ValueError("Timepoints cannot be negative")
        self._timepoints = value

    @property
    def cpu(self) -> int:
        return self._threads

    @cpu.setter
    def cpu(self, value: int):
        if not isinstance(value, int):
            raise TypeError("CPU must be an integer")
        if value < 0:
            raise ValueError("CPU cannot be negative")
        self._threads = value

    @property
    def cells(self) -> int:
        return self._nb_cells

    @cells.setter
    def cells(self, value: int):
        if not isinstance(value, int):
            raise TypeError("Cells must be an integer")
        if value < 0:
            raise ValueError("Cells cannot be negative")
        self._nb_cells = value

    @property
    def binsize(self) -> int:
        return self._bins_size

    @binsize.setter
    def binsize(self, value: int):
        if not isinstance(value, int):
            raise TypeError("Bin size must be an integer")
        if value < 0:
            raise ValueError("Bin size cannot be negative")
        self._bins_size = value

    @property
    def crosslink_density(self) -> int:
        return self._crosslink_density

    @crosslink_density.setter
    def crosslink_density(self, value: int):
        if not isinstance(value, int):
            raise TypeError("Crosslink density must be an integer")
        if value < 0:
            raise ValueError("Crosslink density cannot be negative")
        self._crosslink_density = value

    @property
    def microsize(self) -> int:
        return self._microhomology_size

    @microsize.setter
    def microsize(self, value: int):
        if not isinstance(value, int):
            raise TypeError("Microsize must be an integer")
        if value < 0:
            raise ValueError("Microsize cannot be negative")
        self._microhomology_size = value

    @property
    def make_plots(self) -> bool:
        return self._make_plots

    @make_plots.setter
    def make_plots(self, value: bool):
        if not isinstance(value, bool):
            raise TypeError("Make_plots must be a boolean")
        self._make_plots = value

    @property
    def profiler(self) -> bool:
        return self._profiler

    @profiler.setter
    def profiler(self, value: bool):
        if not isinstance(value, bool):
            raise TypeError("Profiler must be a boolean")
        self._profiler = value

    @property
    def progressbar(self) -> bool:
        return self._progressbar

    @progressbar.setter
    def progressbar(self, value: bool):
        if not isinstance(value, bool):
            raise TypeError("Progressbar must be a boolean")
        self._progressbar = value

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
        if tools.is_debug() or self._threads > 1:
            self.progressbar = False
            self.profiler = False

        if self.profiler:
            self.make_plots = False


class SimuProtocol(GlobalProtocol):
    """Class for the simulation protocol."""

    def __init__(self):
        super().__init__()
        self._kon = 0.
        self._koff1 = 0.
        self._koff2 = 0.
        self._ke1 = 0.
        self._ke2 = 0.
        self._prop_rad54 = 0.
        self._prop_rdh54 = 0.
        self._rad54_footprint = 0
        self._rad54_tolerance = 0
        self._n_alpha = 0
        self._l_alpha = 0
        self._beta = 0
        self._n_triplet = 0
        self._n_contiguous = 0

    @property
    def kon(self) -> float:
        return self._kon

    @kon.setter
    def kon(self, value: float):
        if not isinstance(value, float):
            raise TypeError("kon must be a float")
        self._kon = value

    @property
    def koff1(self) -> float:
        return self._koff1

    @koff1.setter
    def koff1(self, value: float):
        if not isinstance(value, float):
            raise TypeError("koff1 must be a float")
        self._koff1 = value

    @property
    def koff2(self) -> float:
        return self._koff2

    @koff2.setter
    def koff2(self, value: float):
        if not isinstance(value, float):
            raise TypeError("koff2 must be a float")
        self._koff2 = value

    @property
    def ke1(self) -> float:
        return self._ke1

    @ke1.setter
    def ke1(self, value: float):
        if not isinstance(value, float):
            raise TypeError("ke1 must be a float")
        self._ke1 = value

    @property
    def ke2(self) -> float:
        return self._ke2

    @ke2.setter
    def ke2(self, value: float):
        if not isinstance(value, float):
            raise TypeError("ke2 must be a float")
        self._ke2 = value

    @property
    def prop_rad54(self) -> float:
        return self._prop_rad54

    @prop_rad54.setter
    def prop_rad54(self, value: float):
        if not isinstance(value, float):
            raise TypeError("prop_rad54 must be a float")
        self._prop_rad54 = value

    @property
    def prop_rdh54(self) -> float:
        return self._prop_rdh54

    @prop_rdh54.setter
    def prop_rdh54(self, value: float):
        if not isinstance(value, float):
            raise TypeError("prop_rdh54 must be a float")
        self._prop_rdh54 = value

    @property
    def rad54_footprint(self) -> int:
        return self._rad54_footprint

    @rad54_footprint.setter
    def rad54_footprint(self, value: int):
        if not isinstance(value, int):
            raise TypeError("rad54_footprint must be an integer")
        if value < 0:
            raise ValueError("rad54_footprint cannot be negative")
        self._rad54_footprint = value

    @property
    def rad54_tolerance(self) -> int:
        return self._rad54_tolerance

    @rad54_tolerance.setter
    def rad54_tolerance(self, value: int):
        if not isinstance(value, int):
            raise TypeError("rad54_tolerance must be an integer")
        if value < 0:
            raise ValueError("rad54_tolerance cannot be negative")
        self._rad54_tolerance = value

    @property
    def n_alpha(self) -> int:
        return self._n_alpha

    @n_alpha.setter
    def n_alpha(self, value: int):
        if not isinstance(value, int):
            raise TypeError("n_alpha must be an integer")
        if value < 0:
            raise ValueError("n_alpha cannot be negative")
        self._n_alpha = value
    
    @property
    def l_alpha(self) -> int:
        return self._l_alpha

    @l_alpha.setter
    def l_alpha(self, value: int):
        if not isinstance(value, int):
            raise TypeError("l_alpha must be an integer")
        if value < 0:
            raise ValueError("l_alpha cannot be negative")
        self._l_alpha = value
        
    @property
    def beta(self) -> float:
        return self._beta

    @beta.setter
    def beta(self, value: float):
        if not isinstance(value, float):
            raise TypeError("beta must be a float")
        if value < 0:
            raise ValueError("beta cannot be negative")
        self._beta = value

    @property
    def n_triplet(self) -> int:
        return self._n_triplet

    @n_triplet.setter
    def n_triplet(self, value: int):
        if not isinstance(value, int):
            raise TypeError("n_triplet must be an integer")
        if value < 0:
            raise ValueError("n_triplet cannot be negative")
        self._n_triplet = value

    @property
    def n_contiguous(self) -> int:
        return self._n_contiguous

    @n_contiguous.setter
    def n_contiguous(self, value: int):
        if not isinstance(value, int):
            raise TypeError("n_contiguous must be an integer")
        if value < 0:
            raise ValueError("n_contiguous cannot be negative")
        self._n_contiguous = value

    def build(self, **params):
        self._build(**params)

    def _build(self, **kwargs):
        for attr, value in kwargs.items():
            setattr(self, attr, value)
