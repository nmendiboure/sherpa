import numpy as np
import pandas as pd

from typing import Dict, List, Any
from os.path import join


class SimuRecordsData(object):

    def __init__(self, filaments_names: List[str], n_cells: int):
        self.data: Dict[str, pd.DataFrame] = {}
        for filament in filaments_names:
            self.data[filament] = pd.DataFrame(index=range(n_cells), columns=[
                "associations_count",
                "associations_homologous_count",
                "10%_homologous_timepoint",
                "25%_homologous_timepoint",
                "50%_homologous_timepoint",

                "dloops_count",
                "dloops_homologous_count",
                "1st_dloop_timepoint",
                "1st_dloop_homologous_timepoint",
                "dloops_heterologous_average_size",
                "dloops_homologous_average_size",

                "koff1_disruptions_count",
                "koff2_disruptions_count",
                "koff1_disruptions_average_size",
                "koff2_disruptions_average_size",

                "recombination_trigger_timepoint",
                "recombination_filament_location",
                "recombination_donor_type",
                "recombination_type",
            ])

    def update(self, filament: str, cell: int, data: Dict[str, Any]) -> None:
        for key, value in data.items():
            self.data[filament].loc[cell, key] = value

        if data["koff1_disruptions_count"] > 0:
            self.data[filament].loc[cell, "koff1_disruptions_average_size"] = (
                round(self.data[filament].loc[cell, "koff1_disruptions_total_size"] /
                      self.data[filament].loc[cell, "koff1_disruptions_count"], 3))

        if data["koff2_disruptions_count"] > 0:
            self.data[filament].loc[cell, "koff2_disruptions_average_size"] = (
                round(self.data[filament].loc[cell, "koff2_disruptions_total_size"] /
                      self.data[filament].loc[cell, "koff2_disruptions_count"], 3))

        if data["dloops_homologous_count"] > 0:
            self.data[filament].loc[cell, "dloops_homologous_average_size"] = (
                round(self.data[filament].loc[cell, "dloops_homologous_total_size"] /
                      self.data[filament].loc[cell, "dloops_homologous_count"], 3))

        if data["dloops_count"] - data["dloops_homologous_count"] > 0:
            self.data[filament].loc[cell, "dloops_heterologous_average_size"] = (
                round(self.data[filament].loc[cell, "dloops_heterologous_total_size"] /
                      (self.data[filament].loc[cell, "dloops_count"] - self.data[filament].loc[cell, "dloops_homologous_count"]), 3))

        if np.isnan(self.data[filament].loc[cell, "10%_homologous_timepoint"]):
            self.data[filament].loc[cell, "10%_homologous_timepoint"] = 0

        if np.isnan(self.data[filament].loc[cell, "25%_homologous_timepoint"]):
            self.data[filament].loc[cell, "25%_homologous_timepoint"] = 0

        if np.isnan(self.data[filament].loc[cell, "50%_homologous_timepoint"]):
            self.data[filament].loc[cell, "50%_homologous_timepoint"] = 0

    def save(self, output_dir: str) -> None:
        for filament, df in self.data.items():
            df_t = df.transpose()
            df_t.to_csv(join(output_dir, f"{filament}_records.tsv"), sep="\t", index=True, header=True)
        self.make_summary(output_dir)

    @staticmethod
    def nanstat(col: List | np.array | pd.Series, func):
        if col.notnull().any():
            return np.round(func(col), 2)
        else:
            return np.nan

    def make_summary(self, output_dir: str):
        columns1 = [
            "filament",
            "associations_count",
            "10%_homologous_timepoint",
            "25%_homologous_timepoint",
            "50%_homologous_timepoint",
            "dloops_count",
            "dloops_homologous_count",
            "1st_dloop_timepoint",
            "1st_dloop_homologous_timepoint",
            "dloops_heterologous_average_size",
            "dloops_homologous_average_size",
            "koff1_disruptions_count",
            "koff2_disruptions_count",
            "koff1_disruptions_average_size",
            "koff2_disruptions_average_size",
            "recombination_trigger_timepoint",
        ]

        columns2 = [
            "filament",
            "recombination_on_donor_percentage",
            "internal_recombination_percentage",
            "terminal_recombination_percentage"
        ]

        filaments: List[str] = list(self.data.keys())

        n_filaments = len(filaments)
        df_mean: pd.DataFrame = pd.DataFrame(index=range(n_filaments), columns=columns1)
        df_median: pd.DataFrame = pd.DataFrame(index=range(n_filaments), columns=columns1)
        df_std: pd.DataFrame = pd.DataFrame(index=range(n_filaments), columns=columns1)
        df_recombination: pd.DataFrame = pd.DataFrame(index=range(n_filaments), columns=columns2)

        for i, fil in enumerate(filaments):
            data = self.data[fil]

            df_mean.loc[i, "filament"] = fil
            df_mean.loc[i, "associations_count"] = np.round(np.mean(data.loc[:, "associations_count"]), 3)
            df_mean.loc[i, "10%_homologous_timepoint"] = self.nanstat(data.loc[:, "10%_homologous_timepoint"], np.nanmean)
            df_mean.loc[i, "25%_homologous_timepoint"] = self.nanstat(data.loc[:, "25%_homologous_timepoint"], np.nanmean)
            df_mean.loc[i, "50%_homologous_timepoint"] = self.nanstat(data.loc[:, "50%_homologous_timepoint"], np.nanmean)
            df_mean.loc[i, "dloops_count"] = np.round(np.mean(data.loc[:, "dloops_count"]), 3)
            df_mean.loc[i, "dloops_homologous_count"] = np.round(np.mean(data.loc[:, "dloops_homologous_count"]), 3)
            df_mean.loc[i, "1st_dloop_timepoint"] = self.nanstat(data.loc[:, "1st_dloop_timepoint"], np.nanmean)
            df_mean.loc[i, "1st_dloop_homologous_timepoint"] = self.nanstat(data.loc[:, "1st_dloop_homologous_timepoint"], np.nanmean)
            df_mean.loc[i, "dloops_heterologous_average_size"] = self.nanstat(data.loc[:, "dloops_heterologous_average_size"], np.nanmean)
            df_mean.loc[i, "dloops_homologous_average_size"] = self.nanstat(data.loc[:, "dloops_homologous_average_size"], np.nanmean)
            df_mean.loc[i, "koff1_disruptions_count"] = self.nanstat(data.loc[:, "koff1_disruptions_count"], np.nanmean)
            df_mean.loc[i, "koff2_disruptions_count"] = self.nanstat(data.loc[:, "koff2_disruptions_count"], np.nanmean)
            df_mean.loc[i, "koff1_disruptions_average_size"] = self.nanstat(data.loc[:, "koff1_disruptions_average_size"], np.nanmean)
            df_mean.loc[i, "koff2_disruptions_average_size"] = self.nanstat(data.loc[:, "koff2_disruptions_average_size"], np.nanmean)
            df_mean.loc[i, "recombination_trigger_timepoint"] = self.nanstat(data.loc[:, "recombination_trigger_timepoint"], np.nanmean)

            df_median.loc[i, "filament"] = fil
            df_median.loc[i, "associations_count"] = np.round(np.mean(data.loc[:, "associations_count"]), 3)
            df_median.loc[i, "10%_homologous_timepoint"] = self.nanstat(data.loc[:, "10%_homologous_timepoint"], np.nanmedian)
            df_median.loc[i, "25%_homologous_timepoint"] = self.nanstat(data.loc[:, "25%_homologous_timepoint"], np.nanmedian)
            df_median.loc[i, "50%_homologous_timepoint"] = self.nanstat(data.loc[:, "50%_homologous_timepoint"], np.nanmedian)
            df_median.loc[i, "dloops_count"] = np.round(np.mean(data.loc[:, "dloops_count"]), 3)
            df_median.loc[i, "dloops_homologous_count"] = np.round(np.mean(data.loc[:, "dloops_homologous_count"]), 3)
            df_median.loc[i, "1st_dloop_timepoint"] = self.nanstat(data.loc[:, "1st_dloop_timepoint"], np.nanmedian)
            df_median.loc[i, "1st_dloop_homologous_timepoint"] = self.nanstat(data.loc[:, "1st_dloop_homologous_timepoint"], np.nanmedian)
            df_median.loc[i, "dloops_heterologous_average_size"] = self.nanstat(data.loc[:, "dloops_heterologous_average_size"], np.nanmedian)
            df_median.loc[i, "dloops_homologous_average_size"] = self.nanstat(data.loc[:, "dloops_homologous_average_size"], np.nanmedian)
            df_median.loc[i, "koff1_disruptions_count"] = self.nanstat(data.loc[:, "koff1_disruptions_count"], np.nanmedian)
            df_median.loc[i, "koff2_disruptions_count"] = self.nanstat(data.loc[:, "koff2_disruptions_count"], np.nanmedian)
            df_median.loc[i, "koff1_disruptions_average_size"] = self.nanstat(data.loc[:, "koff1_disruptions_average_size"], np.nanmedian)
            df_median.loc[i, "koff2_disruptions_average_size"] = self.nanstat(data.loc[:, "koff2_disruptions_average_size"], np.nanmedian)
            df_median.loc[i, "recombination_trigger_timepoint"] = self.nanstat(data.loc[:, "recombination_trigger_timepoint"], np.nanmedian)

            df_std.loc[i, "filament"] = fil
            df_std.loc[i, "associations_count"] = np.round(np.mean(data.loc[:, "associations_count"]), 3)
            df_std.loc[i, "10%_homologous_timepoint"] = self.nanstat(data.loc[:, "10%_homologous_timepoint"], np.nanstd)
            df_std.loc[i, "25%_homologous_timepoint"] = self.nanstat(data.loc[:, "25%_homologous_timepoint"], np.nanstd)
            df_std.loc[i, "50%_homologous_timepoint"] = self.nanstat(data.loc[:, "50%_homologous_timepoint"], np.nanstd)
            df_std.loc[i, "dloops_count"] = np.round(np.mean(data.loc[:, "dloops_count"]), 3)
            df_std.loc[i, "dloops_homologous_count"] = np.round(np.mean(data.loc[:, "dloops_homologous_count"]), 3)
            df_std.loc[i, "1st_dloop_timepoint"] = self.nanstat(data.loc[:, "1st_dloop_timepoint"], np.nanstd)
            df_std.loc[i, "1st_dloop_homologous_timepoint"] = self.nanstat(data.loc[:, "1st_dloop_homologous_timepoint"], np.nanstd)
            df_std.loc[i, "dloops_heterologous_average_size"] = self.nanstat(data.loc[:, "dloops_heterologous_average_size"], np.nanstd)
            df_std.loc[i, "dloops_homologous_average_size"] = self.nanstat(data.loc[:, "dloops_homologous_average_size"], np.nanstd)
            df_std.loc[i, "koff1_disruptions_count"] = self.nanstat(data.loc[:, "koff1_disruptions_count"], np.nanstd)
            df_std.loc[i, "koff2_disruptions_count"] = self.nanstat(data.loc[:, "koff2_disruptions_count"], np.nanstd)
            df_std.loc[i, "koff1_disruptions_average_size"] = self.nanstat(data.loc[:, "koff1_disruptions_average_size"], np.nanstd)
            df_std.loc[i, "koff2_disruptions_average_size"] = self.nanstat(data.loc[:, "koff2_disruptions_average_size"], np.nanstd)
            df_std.loc[i, "recombination_trigger_timepoint"] = self.nanstat(data.loc[:, "recombination_trigger_timepoint"], np.nanstd)

            if pd.isna(data.loc[:, "recombination_donor_type"]).all():
                recombination = [fil, 0., 0., 0.]
            else:
                recombination = [
                    fil,
                    sum(data.loc[:, "recombination_donor_type"] == "homologous") / sum(~pd.isna(data.loc[:, "recombination_donor_type"])) * 100,
                    sum(data.loc[:, "recombination_type"] == "internal") / sum(~pd.isna(data.loc[:, "recombination_type"])) * 100,
                    sum(data.loc[:, "recombination_type"] == "terminal") / sum(~pd.isna(data.loc[:, "recombination_type"])) * 100
                ]

            df_recombination.loc[i, :] = recombination

        df_mean_t = df_mean.transpose()
        df_median_t = df_median.transpose()
        df_std_t = df_std.transpose()
        df_recombination_t = df_recombination.transpose()

        df_mean_t.to_csv(join(output_dir, "summary_mean_captures.tsv"), sep='\t', index=True, header=False)
        df_median_t.to_csv(join(output_dir, "summary_median_captures.tsv"), sep='\t', index=True, header=False)
        df_std_t.to_csv(join(output_dir, "summary_std_captures.tsv"), sep='\t', index=True, header=False)
        df_recombination_t.to_csv(join(output_dir, "summary_recombination_captures.tsv"), sep='\t', index=True, header=False)
