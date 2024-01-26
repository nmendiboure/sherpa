# from os.path import join
# import numpy as np
# import pandas as pd
# from typing import List, Dict
#
#
# def nanstat(col: List | np.array | pd.Series, func):
#     if col.notnull().any():
#         return np.round(func(col), 2)
#     else:
#         return np.nan
#
#
# def make_summary(simulation_records: Dict[str, pd.DataFrame], output_dir: str):
#     columns1 = [
#         "filament", "associations_count", "homologous_associations_count", "ten_percent_homologous_timepoint",
#         "twentyfive_percent_homologous_timepoint", "fifty_percent_homologous_timepoint", "dloops_count",
#         "homologous_dloops_count", "homologous_dloops_size", "heterologous_dloops_size",
#         "first_homologous_formation_timepoint", "first_homologous_dloop_formation_timepoint",
#         "koff1_disruptions_count", "koff1_disruption_size", "koff2_disruptions_count", "koff2_disruption_size",
#         "recombination_starting_timepoint"
#     ]
#
#     columns2 = [
#         "filament", "recombination_on_donor_percentage",
#         "internal_recombination_percentage", "terminal_recombination_percentage"
#     ]
#
#     filaments: List[str] = list(simulation_records.keys())
#
#     n_filaments = len(filaments)
#     df_mean: pd.DataFrame = pd.DataFrame(index=range(n_filaments), columns=columns1)
#     df_median: pd.DataFrame = pd.DataFrame(index=range(n_filaments), columns=columns1)
#     df_std: pd.DataFrame = pd.DataFrame(index=range(n_filaments), columns=columns1)
#     df_recombination: pd.DataFrame = pd.DataFrame(index=range(n_filaments), columns=columns2)
#
#     for i, fil in enumerate(filaments):
#         records = simulation_records[fil]
#
#         df_mean.loc[i, :] = [
#             fil,
#             np.round(np.mean(records.iloc[:, 0]), 2),  # associations count
#             np.round(np.mean(records.iloc[:, 1]), 2),  # homologous associations count
#             nanstat(records.iloc[:, 2], np.nanmean),  # 10% homologous timepoint
#             nanstat(records.iloc[:, 3], np.nanmean),  # 25% homologous timepoint
#             nanstat(records.iloc[:, 4], np.nanmean),  # 50% homologous timepoint
#             np.round(np.mean(records.iloc[:, 5]), 2),  # dloops count
#             np.round(np.mean(records.iloc[:, 6]), 2),  # homologous dloops count
#             nanstat(records.iloc[:, 7], np.nanmean),  # homologous dloops size
#             nanstat(records.iloc[:, 8], np.nanmean),  # heterologous dloops size
#             nanstat(records.iloc[:, 9], np.nanmean),  # 1st dloop timepoint
#             nanstat(records.iloc[:, 10], np.nanmean),  # 1st homologous dloop timepoint
#             nanstat(records.iloc[:, 11], np.nanmean),  # koff1 disruptions count
#             nanstat(records.iloc[:, 12], np.nanmean),  # koff1 disruption size
#             nanstat(records.iloc[:, 13], np.nanmean),  # koff2 disruptions count
#             nanstat(records.iloc[:, 14], np.nanmean),  # koff2 disruptions size
#             nanstat(records.iloc[:, 15], np.nanmean)  # recombination station timepoint
#         ]
#
#         df_median.loc[i, :] = [
#             fil,
#             np.round(np.median(records.iloc[:, 0]), 2),
#             np.round(np.median(records.iloc[:, 1]), 2),
#             nanstat(records.iloc[:, 2], np.nanmedian),
#             nanstat(records.iloc[:, 3], np.nanmedian),
#             nanstat(records.iloc[:, 4], np.nanmedian),
#             np.round(np.median(records.iloc[:, 5]), 2),
#             np.round(np.median(records.iloc[:, 6]), 2),
#             nanstat(records.iloc[:, 7], np.nanmedian),
#             nanstat(records.iloc[:, 8], np.nanmedian),
#             nanstat(records.iloc[:, 9], np.nanmedian),
#             nanstat(records.iloc[:, 10], np.nanmedian),
#             nanstat(records.iloc[:, 11], np.nanmedian),
#             nanstat(records.iloc[:, 12], np.nanmedian),
#             nanstat(records.iloc[:, 13], np.nanmedian),
#             nanstat(records.iloc[:, 14], np.nanmedian),
#             nanstat(records.iloc[:, 15], np.nanmedian)
#         ]
#
#         df_std.loc[i, :] = [
#             fil,
#             np.round(np.std(records.iloc[:, 0]), 2),
#             np.round(np.std(records.iloc[:, 1]), 2),
#             nanstat(records.iloc[:, 2], np.nanstd),
#             nanstat(records.iloc[:, 3], np.nanstd),
#             nanstat(records.iloc[:, 4], np.nanstd),
#             np.round(np.std(records.iloc[:, 5]), 2),
#             np.round(np.std(records.iloc[:, 6]), 2),
#             nanstat(records.iloc[:, 7], np.nanstd),
#             nanstat(records.iloc[:, 8], np.nanstd),
#             nanstat(records.iloc[:, 9], np.nanstd),
#             nanstat(records.iloc[:, 10], np.nanstd),
#             nanstat(records.iloc[:, 11], np.nanstd),
#             nanstat(records.iloc[:, 12], np.nanstd),
#             nanstat(records.iloc[:, 13], np.nanstd),
#             nanstat(records.iloc[:, 14], np.nanstd),
#             nanstat(records.iloc[:, 15], np.nanstd)
#         ]
#
#         if pd.isna(records.iloc[:, 17]).all():
#             recombination = [0., 0., 0., 0.]
#         else:
#             recombination = [
#                 fil,
#                 sum(records.iloc[:, 17] == "homologous") / sum(~pd.isna(records.iloc[:, 17])) * 100,
#                 sum(records.iloc[:, 18] == "internal") / sum(~pd.isna(records.iloc[:, 18])) * 100,
#                 sum(records.iloc[:, 18] == "terminal") / sum(~pd.isna(records.iloc[:, 18])) * 100
#             ]
#
#         df_recombination.loc[i, :] = recombination
#
#     df_mean.to_csv(join(output_dir, "filaments_mean_captures.tsv"), sep='\t', index=False)
#     df_median.to_csv(join(output_dir, "filaments_median_captures.tsv"), sep='\t', index=False)
#     df_std.to_csv(join(output_dir, "filaments_std_captures.tsv"), sep='\t', index=False)
#     df_recombination.to_csv(join(output_dir, "filaments_recombination_captures.tsv"), sep='\t', index=False)
