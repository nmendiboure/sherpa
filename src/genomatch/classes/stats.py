import numpy as np
import pandas as pd
from os.path import join


def nanstat(col, func):
    if col.notnull().any():
        return np.round(func(col), 2)
    else:
        return np.nan


class Stats(object):

    @classmethod
    def default(cls):
        return cls()
    
    def __init__(self, flt_names: list[str] = None, n_cells: int = 0):
        if flt_names is None:
            flt_names = []

        self._flt_names = flt_names
        self._flt_name_to_idx = {name: i for i, name in enumerate(flt_names)}
        self._n_cells = n_cells
        self._n_fil = len(flt_names)
        
        self.data: dict[str, np.ndarray] = {
            "associations_count": np.zeros((n_cells, self._n_fil), dtype=int),
            "associations_homologous_count": np.zeros((n_cells, self._n_fil), dtype=int),
            "10%_homologous_timepoint": np.full((n_cells, self._n_fil), -1, dtype=int),
            "25%_homologous_timepoint": np.full((n_cells, self._n_fil), -1, dtype=int),
            "50%_homologous_timepoint": np.full((n_cells, self._n_fil), -1, dtype=int),
            "dloops_count": np.zeros((n_cells, self._n_fil), dtype=int),
            "dloops_homologous_count": np.zeros((n_cells, self._n_fil), dtype=int),
            "1st_dloop_timepoint": np.full((n_cells, self._n_fil), -1, dtype=int),
            "1st_dloop_homologous_timepoint": np.full((n_cells, self._n_fil), -1, dtype=int),
            "dloops_heterologous_average_size": np.zeros((n_cells, self._n_fil), dtype=float),
            "dloops_homologous_average_size": np.zeros((n_cells, self._n_fil), dtype=float),
            "koff1_disruptions_count": np.zeros((n_cells, self._n_fil), dtype=int),
            "koff2_disruptions_count": np.zeros((n_cells, self._n_fil), dtype=int),
            "recombination_trigger_timepoint": np.full((n_cells, self._n_fil), -1, dtype=int),
            "recombination_location": np.zeros((n_cells, self._n_fil), dtype="<U12"),
            "recombination_donor": np.zeros((n_cells, self._n_fil),  dtype="<U12"),
        }

    def avg_dloops_sizes(self, f_id: int, c_id: int):
        homologous_count = self.data["dloops_homologous_count"][c_id, f_id]
        heterologous_count = self.data["dloops_count"][c_id, f_id] - homologous_count
        avg_homologous_size = self.data["dloops_homologous_average_size"][c_id, f_id]
        avg_heterologous_size = self.data["dloops_heterologous_average_size"][c_id, f_id]
        if homologous_count > 0:
            avg_homologous_size /= homologous_count
            self.data["dloops_homologous_average_size"][c_id, f_id] = round(float(avg_homologous_size), 3)

        if heterologous_count > 0:
            avg_heterologous_size = avg_heterologous_size / heterologous_count
            self.data["dloops_heterologous_average_size"][c_id, f_id] = round(float(avg_heterologous_size), 3)

    def save_one_filament(self, output_dir: str, flt: str) -> None:
        f_id = self._flt_name_to_idx[flt]
        df = pd.DataFrame(columns=list(self.data.keys()))
        for key, value in self.data.items():
            df[key] = value[:, f_id]
            if value.dtype in [int, float, np.int64, np.float64]:
                df[key] = df[key].apply(lambda x: x if x != -1 else np.nan)

        df.index = list(range(self._n_cells))
        df_t = df.transpose()
        df_t.to_csv(join(output_dir, f"{flt}_records.tsv"), sep="\t", index=True, header=True)

    def summarize_homology_search(self, output_dir: str, aggrtype="mean") -> None:
        columns = [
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
        ]

        df_summary: pd.DataFrame = pd.DataFrame(index=range(self._n_fil), columns=columns)
        for key, value in self.data.items():
            if key not in columns:
                continue
            for ii_f, flt in enumerate(self._flt_names):
                data = value[:, ii_f]

                if data.dtype in [int, float, np.int64, np.float64]:
                    n_empty = np.sum(data == -1)
                    if n_empty > 0:
                        data = data[~data == -1]

                if data.dtype in [f"<U{s}" for s in range(1, 20)]:
                    data = data[data != ""]

                if len(data) == 0:
                    continue

                func = np.mean if aggrtype == "mean" else np.median if aggrtype == "median" else np.std
                agg = round(func(data), 3)
                df_summary.loc[ii_f, key] = agg

        df_summary_t = df_summary.transpose()
        df_summary_t.to_csv(join(output_dir, f"summary_{aggrtype}_captures.tsv"), sep='\t', index=True, header=False)

    def summarize_recombination(self, output_dir: str, donors_list: list[str]) -> None:
        columns = ["trigger_timepoint_mean", "trigger_timepoint_median"]
        columns += ["homologous_percentage", "heterologous_percentage"]
        columns += [f"homologous_{don}_percentage" for don in donors_list]
        columns += [f"internal_{don}_percentage" for don in donors_list]
        columns += [f"terminal_{don}_percentage" for don in donors_list]

        df_summary: pd.DataFrame = pd.DataFrame()
        for ii_f, flt in enumerate(self._flt_names):
            recom_tp = self.data["recombination_trigger_timepoint"][:, ii_f]
            n_nan = np.sum(np.isnan(recom_tp))
            if n_nan > 0:
                recom_tp = recom_tp[~np.isnan(recom_tp)]
            if len(recom_tp) == 0:
                continue
            recom_tp_mean = round(np.nanmean(recom_tp), 3)
            recom_tp_median = round(np.nanmedian(recom_tp), 3)
            df_summary.loc[ii_f, "trigger_timepoint_mean"] = recom_tp_mean
            df_summary.loc[ii_f, "trigger_timepoint_median"] = recom_tp_median

            donor_type = self.data["recombination_donor"][:, ii_f]
            locat_type = self.data["recombination_location"][:, ii_f]

            n_homologous = np.sum(donor_type != "heterologous")
            homologous_percentage = round(n_homologous / n_homologous * 100, 3)
            heterologous_percentage = round(100 - homologous_percentage, 3)
            df_summary.loc[ii_f, "homologous_percentage"] = homologous_percentage
            df_summary.loc[ii_f, "heterologous_percentage"] = heterologous_percentage

            for dn in donors_list:
                this_donor_mask = donor_type == dn
                n_this_donor = np.sum(this_donor_mask)
                if n_this_donor == 0:
                    continue

                this_donor_percentage = n_this_donor / n_homologous * 100
                n_internal = np.sum(locat_type == "internal")
                internal_percentage = n_internal / n_this_donor * 100
                terminal_percentage = 100 - internal_percentage

                df_summary.loc[ii_f, f"homologous_{dn}_percentage"] = this_donor_percentage
                df_summary.loc[ii_f, f"internal_{dn}_percentage"] = internal_percentage
                df_summary.loc[ii_f, f"terminal_{dn}_percentage"] = terminal_percentage

        df_summary_t = df_summary.transpose()
        df_summary_t.to_csv(join(output_dir, "summary_recombination.tsv"), sep='\t', index=True, header=True)



