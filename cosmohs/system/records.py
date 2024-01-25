import numpy as np
import pandas as pd

from typing import Dict


class RecordsData(object):

    @classmethod
    def default(cls):
        return cls()

    def __init__(self):
        self.__data: Dict[str, int | float | str] = {}
        self.__init_data()

    @property
    def data(self) -> Dict[str, int | float | str]:
        return self.__data

    def __init_data(self):
        self.__data["ten_percents_homologous_time"] = np.nan
        self.__data["twentyfive_percents_homologous_time"] = np.nan
        self.__data["fifty_percents_homologous_time"] = np.nan
        self.__data["matches_count"] = 0
        self.__data["homologous_matches_count"] = 0
        self.__data["first_dloop_time"] = np.nan
        self.__data["first_homologous_dloop_time"] = np.nan
        self.__data["dloops_count"] = 0
        self.__data["heterologous_dloops_cum_size"] = 0
        self.__data["homologous_dloops_count"] = 0
        self.__data["homologous_dloops_cum_size"] = 0
        self.__data["koff1_disruptions_count"] = 0
        self.__data["koff1_disruptions_cum_size"] = 0
        self.__data["koff2_disruptions_count"] = 0
        self.__data["koff2_disruptions_cum_size"] = 0
        self.__data["recombination_start_time"] = np.nan
        self.__data["recombination_filament_location"] = 0
        self.__data["recombination_donor_type"] = ""
        self.__data["recombination_type"] = ""

    # def to_pandas(self):
    #     average_koff1_disruptions_size = np.nan
    #     if self._koff1_disruptions_count > 0:
    #         average_koff1_disruptions_size = round(self._koff1_disruptions_cum_size / self._koff1_disruptions_count, 2)
    #
    #     average_koff2_disruptions_size = np.nan
    #     if self._koff2_disruptions_count > 0:
    #         average_koff2_disruptions_size = round(self._koff2_disruptions_cum_size / self._koff2_disruptions_count, 2)
    #
    #     average_homologous_dloops_size = np.nan
    #     if self._homologous_dloops_count > 0:
    #         average_homologous_dloops_size = round(self._homologous_dloops_cum_size / self._homologous_dloops_count, 2)
    #
    #     average_heterologous_dloops_size = np.nan
    #     if self._dloops_count - self._homologous_dloops_count > 0:
    #         average_heterologous_dloops_size = \
    #             round(self._heterologous_dloops_cum_size / (self._dloops_count - self._homologous_dloops_count), 2)
    #
    #     if np.isnan(self._ten_percents_homologous_time):
    #         self._ten_percents_homologous_time = 0
    #     if np.isnan(self._twentyfive_percents_homologous_time):
    #         self._twentyfive_percents_homologous_time = 0
    #     if np.isnan(self._fifty_percents_homologous_time):
    #         self._fifty_percents_homologous_time = 0
    #
    #     data = [{
    #         "associations_count": self._matches_count,
    #         "homologous_associations_count": self._homologous_matches_count,
    #         "ten_percents_homologous_timepoint": self._ten_percents_homologous_time,
    #         "twentyfive_percents_homologous_timepoint": self._twentyfive_percents_homologous_time,
    #         "fifty_percents_homologous_timepoint": self._fifty_percents_homologous_time,
    #         "dloops_count": self._dloops_count,
    #         "homologous_dloops_count": self._homologous_dloops_count,
    #         "homologous_dloops_average_size": average_homologous_dloops_size,
    #         "heterologous_dloops_average_size": average_heterologous_dloops_size,
    #         "first_dloop_formation_timepoint": self._first_dloop_time,
    #         "first_homologous_dloop_formation_timepoint": self._first_homologous_dloop_time,
    #         "koff1_disruptions_count": self._koff1_disruptions_count,
    #         "koff1_disruption_average_size": average_koff1_disruptions_size,
    #         "koff2_disruptions_count": self._koff2_disruptions_count,
    #         "koff2_disruption_average_size": average_koff2_disruptions_size,
    #
    #         "recombination_starting_timepoint": self._recombination_start_time
    #         if ~np.isnan(self._recombination_start_time) else np.nan,
    #         "recombination_filament_location": self._recombination_filament_location
    #         if ~np.isnan(self._recombination_start_time) else np.nan,
    #         "recombination_donor_type": self._recombination_donor_type
    #         if ~np.isnan(self._recombination_start_time) else np.nan,
    #         "recombination_type": self._recombination_type
    #         if ~np.isnan(self._recombination_start_time) else np.nan
    #     }]
    #
    #     return pd.DataFrame(data)
    #
    #
