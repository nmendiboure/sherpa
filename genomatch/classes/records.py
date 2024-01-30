import numpy as np
import pandas as pd

from typing import Dict


class RecordsData(object):

    @classmethod
    def default(cls):
        return cls()

    def __init__(self):
        self.data: Dict[str, int | float | str] = {}
        self.init_data()

    def init_data(self):
        self.data["ten_percents_homologous_time"] = np.nan
        self.data["twentyfive_percents_homologous_time"] = np.nan
        self.data["fifty_percents_homologous_time"] = np.nan
        self.data["matches_count"] = 0
        self.data["homologous_matches_count"] = 0
        self.data["first_dloop_time"] = np.nan
        self.data["first_homologous_dloop_time"] = np.nan
        self.data["dloops_count"] = 0
        self.data["heterologous_dloops_cum_size"] = 0
        self.data["homologous_dloops_count"] = 0
        self.data["homologous_dloops_cum_size"] = 0
        self.data["koff1_disruptions_count"] = 0
        self.data["koff1_disruptions_cum_size"] = 0
        self.data["koff2_disruptions_count"] = 0
        self.data["koff2_disruptions_cum_size"] = 0
        self.data["recombination_start_time"] = np.nan
        self.data["recombination_filament_location"] = 0
        self.data["recombination_donor_type"] = ""
        self.data["recombination_type"] = ""

    def save(self, path: str) -> None:
        average_koff1_disruptions_size = np.nan
        if self.data["koff1_disruptions_count"] > 0:
            average_koff1_disruptions_size = round(self.data["koff1_disruptions_cum_size"] / self.data["koff1_disruptions_count"], 2)

        average_koff2_disruptions_size = np.nan
        if self.data["koff2_disruptions_count"] > 0:
            average_koff2_disruptions_size = round(self.data["koff2_disruptions_cum_size"] / self.data["koff2_disruptions_count"], 2)

        average_homologous_dloops_size = np.nan
        if self.data["homologous_dloops_count"] > 0:
            average_homologous_dloops_size = round(self.data["homologous_dloops_cum_size"] / self.data["homologous_dloops_count"], 2)

        average_heterologous_dloops_size = np.nan
        if self.data["dloops_count"] - self.data["homologous_dloops_count"] > 0:
            average_heterologous_dloops_size = \
                round(self.data["heterologous_dloops_cum_size"] / (self.data["dloops_count"] - self.data["homologous_dloops_count"]), 2)

        if np.isnan(self.data["ten_percents_homologous_time"]):
            self.data["ten_percents_homologous_time"] = 0
        if np.isnan(self.data["twentyfive_percents_homologous_time"]):
            self.data["twentyfive_percents_homologous_time"] = 0
        if np.isnan(self.data["fifty_percents_homologous_time"]):
            self.data["fifty_percents_homologous_time"] = 0

        data = [{
            "associations_count": self.data["matches_count"],
            "homologous_associations_count": self.data["homologous_matches_count"],
            "ten_percents_homologous_timepoint": self.data["ten_percents_homologous_time"],
            "twentyfive_percents_homologous_timepoint": self.data["twentyfive_percents_homologous_time"],
            "fifty_percents_homologous_timepoint": self.data["fifty_percents_homologous_time"],
            "dloops_count": self.data["dloops_count"],
            "homologous_dloops_count": self.data["homologous_dloops_count"],
            "homologous_dloops_average_size": average_homologous_dloops_size,
            "heterologous_dloops_average_size": average_heterologous_dloops_size,
            "first_dloop_formation_timepoint": self.data["first_dloop_time"],
            "first_homologous_dloop_formation_timepoint": self.data["first_homologous_dloop_time"],
            "koff1_disruptions_count": self.data["koff1_disruptions_count"],
            "koff1_disruption_average_size": average_koff1_disruptions_size,
            "koff2_disruptions_count": self.data["koff2_disruptions_count"],
            "koff2_disruption_average_size": average_koff2_disruptions_size,

            "recombination_starting_timepoint": self.data["recombination_start_time"]
            if ~np.isnan(self.data["recombination_start_time"]) else np.nan,
            "recombination_filament_location": self.data["recombination_filament_location"]
            if ~np.isnan(self.data["recombination_start_time"]) else np.nan,
            "recombination_donor_type": self.data["recombination_donor_type"]
            if ~np.isnan(self.data["recombination_start_time"]) else np.nan,
            "recombination_type": self.data["recombination_type"]
            if ~np.isnan(self.data["recombination_start_time"]) else np.nan
        }]

        df: pd.DataFrame = pd.DataFrame(data)
        df.to_csv(path, index=False, sep="\t")
