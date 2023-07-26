import numpy as np
import pandas as pd
import classes.donor as don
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
    def __init__(self, timepoints: int, timestep: int, filaments: List[str]):
        """
        Parameters
        ----------
        timepoints : int
            The number of timepoints in the simulation.
        filaments : List[str]
            A list containing the identifiers of the filaments.
        """
        self._timepoints: int = timepoints
        self._timestep: int = timestep
        self._filaments: List[str] = filaments
        self.bound: Dict[str, np.ndarray] = {fl: np.zeros(timepoints // timestep, dtype=int) for fl in filaments}
        self.heterologies: Dict[str, np.ndarray] = {fl: np.zeros(timepoints // timestep, dtype=int) for fl in filaments}
        self.homologies: Dict[str, np.ndarray] = {fl: np.zeros(timepoints // timestep, dtype=int) for fl in filaments}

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
             'timepoint': np.tile(np.arange(0, self._timepoints, self._timestep, dtype=int), len(self._filaments)),
             'filament': np.repeat(self._filaments, self._timepoints // self._timestep),
             'bound': np.concatenate([self.bound[f] for f in self._filaments]),
             'heterologies': np.concatenate([self.heterologies[f] for f in self._filaments]),
             'homologies': np.concatenate([self.homologies[f] for f in self._filaments])
            })
        return df


class PopTimeSeries(object):
    """
    A class used to represent a population timeseries where individual cell trajectories are aggregated and compared
    with experimental data.

    Attributes
    ----------
    _timepoints : int
        The number of timepoints in the simulation.
    _filaments : List[str]
        A list containing the identifiers of the filaments.
    prob_detect : Dict[str, np.ndarray]
        A dictionary containing the probability to detect homology or dloop according to a given crosslink density
        for each filament.

    Methods
    -------
    to_pandas()
        Converts the population timeseries data into a pandas DataFrame.

    """
    def __init__(self, timepoints: int, timestep: int, filaments: List[str], donors: List[don.Donor]):
        self._timepoints: int = timepoints
        self._timestep: int = timestep
        self._filaments: List[str] = filaments
        self.prob_detect: Dict[str, Dict[str, np.ndarray]] = \
            {donor.name: {fl: np.zeros(timepoints // timestep) for fl in filaments} for donor in donors}

    def to_pandas(self, donor: str) -> pd.DataFrame:
        """
        Converts the population timeseries data into a pandas DataFrame.

        Returns
        -------
        pd.DataFrame
            A pandas DataFrame containing the population timeseries data.
        """

        df = pd.DataFrame(
            {
                'timepoint': np.tile(np.arange(0, self._timepoints, self._timestep, dtype=int), len(self._filaments)),
                'filament': np.repeat(self._filaments, self._timepoints // self._timestep),
                'prob_detect': np.concatenate([self.prob_detect[donor][f] for f in self._filaments])
            })
        return df


class FilamentContacts(object):
    """
    A class used to represent the filament contact bins.

    Attributes
    ----------
    _timepoints : int
        The number of timepoints in the simulation.
    _bins : List[str]
        A list containing the identifiers of the bins.
    _filaments : List[str]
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
            timestep: int,
            bins: List[str],
            filaments: List[str]
    ):
        self._timepoints: int = timepoints
        self._timestep: int = timestep
        self._bins: List[str] = bins
        self._filaments: List[str] = filaments
        self.contacts: Dict[str, np.ndarray] = \
            {fl: np.zeros([timepoints // timestep, len(self._bins)], dtype=float) for fl in filaments}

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
        df = pd.DataFrame(self.contacts[fragment_uid], columns=self._bins)
        df.index = np.arange(0, self._timepoints, self._timestep)
        return df


class DloopContacts(object):
    """
    A class used to represent the dloop contact bins.

    Attributes
    ----------
    _timepoints : int
        The number of timepoints in the simulation.
    _bins : List[str]
        A list containing the identifiers of the bins.
    _filaments : List[str]
        A list containing the identifiers of the filaments.
    _cells : int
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
            timestep: int,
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
        self._timepoints: int = timepoints
        self._timestep: int = timestep
        self._bins: List[str] = bins
        self._cells: int = nb_cells
        self._filaments: List[str] = filaments
        
        self.dloop_counter: Dict[str, np.ndarray] = \
            {fl: np.zeros((self._cells, len(self._bins)), dtype=int) for fl in filaments}
        
        self.dloop_size: Dict[str, Dict[str, List]] = \
            {fl: {b: [] for b in self._bins} for fl in filaments}
        
        self.contacts: Dict[str, np.ndarray] = \
            {fl: np.zeros([timepoints // timestep, len(self._bins)], dtype=float) for fl in filaments}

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
        for ii_b, b in enumerate(self._bins):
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
        for ii_b, b in enumerate(self._bins):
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
        df = pd.DataFrame(self.contacts[fragment_uid], columns=self._bins)
        df.index = np.arange(0, self._timepoints, self._timestep)
        return df


class FilamentRecordData(object):
    def __init__(self):

        self.ten_percents_homologous_time: int = np.nan
        self.twentyfive_percents_homologous_time: int = np.nan
        self.fifty_percents_homologous_time: int = np.nan
        self.matches_count: int = 0
        self.homologous_matches_count: int = 0

        self.first_dloop_time: int = np.nan
        self.first_homologous_dloop_time: int = np.nan
        self.dloops_count: int = 0
        self.heterologous_dloops_cum_size: int = 0
        self.homologous_dloops_count: int = 0
        self.homologous_dloops_cum_size: int = 0

        self.koff1_disruptions_count: int = 0
        self.koff1_disruptions_cum_size: int = 0
        self.koff2_disruptions_count: int = 0
        self.koff2_disruptions_cum_size: int = 0

        self.recombination_start_time: int = np.nan
        self.recombination_filament_location: int = 0
        self.recombination_donor_type: str = ""
        self.recombination_type: str = ""

    def to_pandas(self):
        average_koff1_disruptions_size = np.nan
        if self.koff1_disruptions_count > 0:
            average_koff1_disruptions_size = round(self.koff1_disruptions_cum_size / self.koff1_disruptions_count, 2)

        average_koff2_disruptions_size = np.nan
        if self.koff2_disruptions_count > 0:
            average_koff2_disruptions_size = round(self.koff2_disruptions_cum_size / self.koff2_disruptions_count, 2)

        average_homologous_dloops_size = np.nan
        if self.homologous_dloops_count > 0:
            average_homologous_dloops_size = round(self.homologous_dloops_cum_size / self.homologous_dloops_count, 2)

        average_heterologous_dloops_size = np.nan
        if self.dloops_count - self.homologous_dloops_count > 0:
            average_heterologous_dloops_size = \
                round(self.heterologous_dloops_cum_size / (self.dloops_count - self.homologous_dloops_count), 2)

        if np.isnan(self.ten_percents_homologous_time):
            self.ten_percents_homologous_time = 0
        if np.isnan(self.twentyfive_percents_homologous_time):
            self.twentyfive_percents_homologous_time = 0
        if np.isnan(self.fifty_percents_homologous_time):
            self.fifty_percents_homologous_time = 0

        data = [{
            "associations_count": self.matches_count,
            "homologous_associations_count": self.homologous_matches_count,
            "ten_percents_homologous_timepoint": self.ten_percents_homologous_time,
            "twentyfive_percents_homologous_timepoint": self.twentyfive_percents_homologous_time,
            "fifty_percents_homologous_timepoint": self.fifty_percents_homologous_time,
            "dloops_count": self.dloops_count,
            "homologous_dloops_count": self.homologous_dloops_count,
            "homologous_dloops_average_size": average_homologous_dloops_size,
            "heterologous_dloops_average_size": average_heterologous_dloops_size,
            "first_dloop_formation_timepoint": self.first_dloop_time,
            "first_homologous_dloop_formation_timepoint": self.first_homologous_dloop_time,
            "koff1_disruptions_count": self.koff1_disruptions_count,
            "koff1_disruption_average_size": average_koff1_disruptions_size,
            "koff2_disruptions_count": self.koff2_disruptions_count,
            "koff2_disruption_average_size": average_koff2_disruptions_size,

            "recombination_starting_timepoint": self.recombination_start_time
            if ~np.isnan(self.recombination_start_time) else np.nan,
            "recombination_filament_location": self.recombination_filament_location
            if ~np.isnan(self.recombination_start_time) else np.nan,
            "recombination_donor_type": self.recombination_donor_type
            if ~np.isnan(self.recombination_start_time) else np.nan,
            "recombination_type": self.recombination_type
            if ~np.isnan(self.recombination_start_time) else np.nan
        }]

        return pd.DataFrame(data)
