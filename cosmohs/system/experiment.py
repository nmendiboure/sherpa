import numpy as np
import pandas as pd
from typing import List, Dict


class BindingTimeSeries(object):
    """
    A class used to represent the binding time series data.

    Attributes
    ___________

    timepoints : int
    The number of timepoints in the simulation.
    filaments : List[str]
        A list containing the identifiers of the filaments.
    bound : Dict[str, np.ndarray]
        A dictionary containing the bound status data for each filament.
    heterologies : Dict[str, np.ndarray]
        A dictionary containing the heterologies data for each filament.
    homologies : Dict[str, np.ndarray]
        A dictionary containing the homologies data for each filament.

    Methods
    -------
    to_pandas()
        Converts the binding time series data into a pandas DataFrame.
    """
    def __init__(self, timepoints: int, filaments: List[str]):
        """
        Parameters
        ----------
        timepoints : int
            The number of timepoints in the simulation.
        filaments : List[str]
            A list containing the identifiers of the filaments.
        """
        self.timepoints: int = timepoints
        self.filaments: List[str] = filaments
        self.bound: Dict[str, np.ndarray] = {fl: np.zeros(timepoints, dtype=int) for fl in filaments}
        self.heterologies: Dict[str, np.ndarray] = {fl: np.zeros(timepoints, dtype=int) for fl in filaments}
        self.homologies: Dict[str, np.ndarray] = {fl: np.zeros(timepoints, dtype=int) for fl in filaments}

    def to_pandas(self) -> pd.DataFrame:
        """
        Converts the binding time series data into a pandas DataFrame.

        Returns
        -------
        pd.DataFrame
            A pandas DataFrame containing the binding time series data.
        """

        df = pd.DataFrame(
            {
             'timepoint': np.tile(np.arange(self.timepoints, dtype=int), len(self.filaments)),
             'filament': np.repeat(self.filaments, self.timepoints),
             'bound': np.concatenate([self.bound[f] for f in self.filaments]),
             'heterologies': np.concatenate([self.heterologies[f] for f in self.filaments]),
             'homologies': np.concatenate([self.homologies[f] for f in self.filaments])
            })
        return df


class PopTimeSeries(object):
    """
    A class used to represent a population timeseries where individual cell trajectories are aggregated and compared
    with experimental data.

    Attributes
    ----------
    timepoints : int
        The number of timepoints in the simulation.
    filaments : List[str]
        A list containing the identifiers of the filaments.
    prob_detect : Dict[str, np.ndarray]
        A dictionary containing the probability to detect homology or dloop according to a given crosslink density
        for each filament.

    Methods
    -------
    to_pandas()
        Converts the population timeseries data into a pandas DataFrame.

    """
    def __init__(self, timepoints: int, filaments: List[str]):
        self.timepoints: int = timepoints
        self.filaments: List[str] = filaments
        self.prob_detect: Dict[str, np.ndarray] = {fl: np.zeros(self.timepoints) for fl in filaments}

    def to_pandas(self) -> pd.DataFrame:
        """
        Converts the population timeseries data into a pandas DataFrame.

        Returns
        -------
        pd.DataFrame
            A pandas DataFrame containing the population timeseries data.
        """
        df = pd.DataFrame(
            {
             'timepoint': np.tile(np.arange(self.timepoints, dtype=int), len(self.filaments)),
             'filament': np.repeat(self.filaments, self.timepoints),
             'prob_detect': np.concatenate([self.prob_detect[f] for f in self.filaments])
            })
        return df


class FilamentContactBins(object):
    """
    A class used to represent the filament contact bins.

    Attributes
    ----------
    timepoints : int
        The number of timepoints in the simulation.
    bins : List[str]
        A list containing the identifiers of the bins.
    filaments : List[str]
        A list containing the identifiers of the filaments.
    contacts : Dict[str, np.ndarray]
        A dictionary containing the contact data for each filament.

    Methods
    -------
    to_pandas(fragment_uid)
        Converts the contact bins data for a specific fragment_uid into a pandas DataFrame.
    """
    def __init__(
            self,
            timepoints: int,
            bins: List[str],
            filaments: List[str]
    ):
        self.timepoints: int = timepoints
        self.bins: List[str] = bins
        self.filaments: List[str] = filaments
        self.contacts: Dict[str, np.ndarray] = \
            {fl: np.zeros([self.timepoints, len(self.bins)], dtype=float) for fl in filaments}

    def to_pandas(self, fragment_uid) -> pd.DataFrame:
        """
        Converts the contact bins data for a specific fragment_uid into a pandas DataFrame.

        Parameters
        ----------
        fragment_uid : str
            The unique identifier of the fragment.

        Returns
        -------
        pd.DataFrame
            A pandas DataFrame containing the contact bins data for the specified fragment_uid.
        """
        df1 = pd.DataFrame(self.contacts[fragment_uid], columns=self.bins)
        return df1


class DloopContactBins(object):
    """
    A class used to represent the dloop contact bins.

    Attributes
    ----------
    timepoints : int
        The number of timepoints in the simulation.
    bins : List[str]
        A list containing the identifiers of the bins.
    filaments : List[str]
        A list containing the identifiers of the filaments.
    cells : int
        The number of cells in the simulation.
    dloop_counter : Dict[str, np.ndarray]
        A dictionary containing the dloop counter data for each filament.
    dloop_size : Dict[str, Dict[str, List]]
        A nested dictionary containing the dloop sizes for each filament and bin.
    contacts : Dict[str, np.ndarray]
        A dictionary containing the contact data for each filament.

    Methods
    -------
    sum_bins_contacts(fragment_uid)
        Returns the total dloop count per bin for a specific fragment_uid as a pandas DataFrame.
    get_average_dloop_size_per_bin(fragment_uid)
        Returns the average dloop size per bin for a specific fragment_uid as a pandas DataFrame.
    contacts_bins_to_pandas(fragment_uid)
        Converts the contact bins data for a specific fragment_uid into a pandas DataFrame.
    """

    def __init__(
            self,
            timepoints: int,
            bins: List[str],
            filaments: List[str],
            nb_cells: int
    ):
        """
        Parameters
        ----------
        timepoints : int
            The number of timepoints in the simulation.
        bins: List[str]
            A list containing the name of the bins, in the form "chrX_start_end".
        filaments : List[str]
            A list containing the identifiers of the filaments.
        nb_cells: int
            Total number of cells (replicates) in the simulation
        """
        self.timepoints: int = timepoints
        self.bins: List[str] = bins
        self.cells: int = nb_cells
        self.filaments: List[str] = filaments
        
        self.dloop_counter: Dict[str, np.ndarray] = \
            {fl: np.zeros((self.cells, len(self.bins)), dtype=int) for fl in filaments}
        
        self.dloop_size: Dict[str, Dict[str, List]] = \
            {fl: {b: [] for b in self.bins} for fl in filaments}
        
        self.contacts: Dict[str, np.ndarray] = \
            {fl: np.zeros([self.timepoints, len(self.bins)], dtype=float) for fl in filaments}

    def sum_bins_contacts(self, fragment_uid):
        """
        Returns the total dloop count per bin for a specific fragment_uid as a pandas DataFrame.

        Parameters
        ----------
        fragment_uid : str
            The unique identifier of the fragment.

        Returns
        -------
        pd.DataFrame
            A pandas DataFrame containing the total dloop count per bin for the specified fragment_uid.
        """
        dloop_per_bin = {}
        for ii_b, b in enumerate(self.bins):
            count = self.dloop_counter[fragment_uid][:, ii_b].sum()
            dloop_per_bin[b] = count
        df = pd.DataFrame(dloop_per_bin.items(), columns=['bins', 'count'])
        return df

    def get_average_dloop_size_per_bin(self, fragment_uid):
        """
        Returns the average dloop size per bin for a specific fragment_uid as a pandas DataFrame.

        Parameters
        ----------
        fragment_uid : str
            The unique identifier of the fragment.

        Returns
        -------
        pd.DataFrame
            A pandas DataFrame containing the average dloop size per bin for the specified fragment_uid.
        """
        average_dloop_size_per_bin = {}
        for ii_b, b in enumerate(self.bins):
            if len(self.dloop_size[fragment_uid][b]) > 0:
                average_dloop_size_per_bin[b] = np.average(self.dloop_size[fragment_uid][b])
        df = pd.DataFrame(average_dloop_size_per_bin.items(), columns=['bins', 'avg_size'])
        return df

    def contacts_bins_to_pandas(self, fragment_uid):
        """
        Converts the contact bins data for a specific fragment_uid into a pandas DataFrame.

        Parameters
        ----------
        fragment_uid : str
            The unique identifier of the fragment.

        Returns
        -------
        pd.DataFrame
            A pandas DataFrame containing the contact bins data for the specified fragment_uid.
        """
        df1 = pd.DataFrame(self.contacts[fragment_uid], columns=self.bins)
        return df1


class FilamentRecordStats(object):
    def __init__(self):

        self.first_passage_time: int = -1
        self.ten_percents_homologous_time: int = -1
        self.twentyfive_percents_homologous_time: int = -1
        self.nb_associations: int = 0
        self.nb_homologous_association: int = 0

        self.first_dloop_time: int = -1
        self.first_dloop_on_donor_time: int = -1
        self.nb_dloops: int = 0
        self.nb_dloops_on_donor: int = 0

        self.koff1_disruptions_count: int = 0
        self.koff1_disruptions_size: int = 0
        self.koff2_disruptions_count: int = 0

        self.recombination_start_time: int = -1
        self.recombination_location: int = -1
        self.recombination_invasion_size: int = 0
        self.recombination_donor_location: str = ""
        self.recombination_type: str = ""


