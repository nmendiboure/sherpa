import os
import pandas as pd
from typing import List, Optional
from utils.tools import detect_delimiter, sort_by_chr


def merge_contacts(
        inputs_dir: str,
        bins_size: int,
        probes_to_keep: Optional[List[str]] = None,
):
    """
    Merge and average SSHiC binned contacts.

    Parameters
    ----------
    inputs_dir : str
        Path to the directory containing the SSHiC files.
    bins_size : int
        Size of the bins for averaging.
    probes_to_keep : Optional[List[str]], default=None
        List of probes to keep in the output dataframe. If None, all probes will be used.

    Returns
    -------
    None
    """
    samples = os.listdir(inputs_dir)
    df_merged: pd.DataFrame = pd.DataFrame()
    for samp in samples:
        path = os.path.join(inputs_dir, samp)
        tmp_df: pd.DataFrame = pd.read_csv(path, sep=detect_delimiter(path))
        df_merged = pd.concat((df_merged, tmp_df))

    df_grouped: pd.DataFrame = df_merged.groupby(
        by=["chr", "chr_bins", "genome_bins"], as_index=False).mean(numeric_only=True)

    df_grouped = sort_by_chr(df_grouped, col1='chr', col2='chr_bins')
    df_freq_avg_left: pd.DataFrame = df_grouped[["chr", "chr_bins"]]
    df_freq_avg_left.rename(columns={'chr_bins': 'start_bins'}, inplace=True)
    df_freq_avg_left['end_bins'] = df_freq_avg_left['start_bins'] + bins_size
    df_freq_avg_left[['start_bins', 'end_bins']] = df_freq_avg_left[['start_bins', 'end_bins']].astype('int64')

    if probes_to_keep is not None:
        df_freq_avg_left['frequencies'] = df_grouped[probes_to_keep].sum(axis=1, numeric_only=True)
    else:
        df_freq_avg_left['frequencies'] = \
            df_grouped.loc[:, [c for c in df_grouped if c not in ['chr', 'start_bins', 'end_bins']]]

    df_freq_avg_left.to_csv(
        os.path.join(inputs_dir, f"LeftDSB_sshic_contacts_{bins_size//1000}kb.tsv"), sep='\t', index=False)


if __name__ == '__main__':
    merge_contacts(
        inputs_dir="../../data/inputs/sshic",
        bins_size=20000,
        probes_to_keep=['18605', '18611', '18614', '18589']
    )
