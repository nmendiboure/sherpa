import os
import numpy as np
import pandas as pd
from typing import List, Optional
from utils.tools import detect_delimiter, sort_by_chr, split_chr_in_bins
import classes.microhomology as mh

#   Set as None to avoid SettingWithCopyWarning
pd.options.mode.chained_assignment = None


def merge_sshic_binned_contacts(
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


def compute_micro_occurrences_per_bin(
        microhomologies_list: list,
        genome_name: str,
        bin_size: int,
        filament_name: str,
        output_dir: str
):
    """
    Compute microhomology occurrences per bin.

    Parameters
    ----------
    microhomologies_list : list
        A list of microhomology objects.
    genome_name : str
        name of the genome used as reference to search homologies
    bin_size : int
        Size of the bins.
    filament_name : str
        Name of the filament.
    output_dir : str
        Path to the output directory.

    Returns
    -------
    None
    """
    chr_bins = split_chr_in_bins(20000)

    res = {}
    sequences = []
    for ii_micro, micro in enumerate(microhomologies_list):
        res[ii_micro] = np.zeros(len(chr_bins), dtype=int)
        sequences.append(str(micro.sequence))
        for ii_b, current_bin in enumerate(chr_bins):
            chrom, start, end = current_bin.split('_')
            if chrom in micro.chr_bins_pos:
                if int(start) in micro.chr_bins_pos[chrom]:
                    res[ii_micro][ii_b] = \
                        len(micro.chr_bins_pos[chrom][int(start)][0]) + len(micro.chr_bins_pos[chrom][int(start)][1])

    df: pd.DataFrame = pd.DataFrame(res).T
    df.columns = chr_bins
    df.insert(loc=0, column='sequences', value=np.asarray(sequences))
    df.set_index('sequences')
    df.to_csv(os.path.join(output_dir, f"{filament_name}_{genome_name}_mh_occurrences_{bin_size//1000}kb.tsv"),
              sep='\t', index=False)


def contacts_bins_format(
        hic_contacts: str,
        mh_bins_occurrences: str,
        genome_name: str,
        bin_size: int,
        filament_name: str,
        output_dir: str
):
    """
    Format contacts and bins data.

    Parameters
    ----------
    hic_contacts : str
        Path to the HiC contacts file.
    mh_bins_occurrences : str
        Path to the microhomology bins occurrences file.
    genome_name : str
        name of the genome used as reference to search homologies
    bin_size : int
        Size of the bins.
    filament_name : str
        Name of the filament.
    output_dir : str
        Path to the output directory.

    Returns
    -------
    None
    """

    df1: pd.DataFrame = pd.read_csv(mh_bins_occurrences, sep='\t')
    df2: pd.DataFrame = pd.read_csv(hic_contacts, sep="\t", header=0)
    df2.insert(0, 'bins_names', df2.chr+'_'+df2.start_bins.astype(str)+'_'+df2.end_bins.astype(str))
    df2.drop(columns=['chr', 'start_bins', 'end_bins'], inplace=True)
    bins_list_1 = df1.columns[1:].values
    bins_list_2 = df2['bins_names'].values

    to_remove1 = np.where(~np.isin(bins_list_1, bins_list_2))[0]
    to_remove2 = np.where(~np.isin(bins_list_2, bins_list_1))[0]
    if len(to_remove1) > 0:
        df1 = df1.drop(columns=bins_list_1[to_remove1])
    elif len(to_remove2) > 0:
        df2 = df2.drop(to_remove2, axis=0)

    np_contacts: np.ndarray = df1.iloc[:, 1:].to_numpy() * df2['frequencies'].to_numpy()
    df3: pd.DataFrame = pd.DataFrame(np_contacts.round(decimals=6))
    df3.columns = df2['bins_names']

    df4 = df3.cumsum(axis=1)
    df3.insert(0, 'sequences', df1['sequences'])
    df4.insert(0, 'sequences', df1['sequences'])

    df3.to_csv(
        os.path.join(output_dir, f"{filament_name}_{genome_name}_mh_bins_weights_{bin_size//1000}kb.tsv"),
        sep='\t', index=False
    )

    df4.to_csv(
        os.path.join(output_dir, f"{filament_name}_{genome_name}_mh_bins_cum_weights_{bin_size//1000}kb.tsv"),
        sep='\t', index=False
    )


def main(
        data_dir: str,
        genome_name: str,
        binning: int,
        filament_name: str,
        microhomologies: Optional[List[mh.MicroHomology]] = None,
):
    """
    Main function to process HiC contacts and microhomology data.

    Parameters
    ----------
    data_dir : str
        Path to the data directory.
    genome_name : str
        name of the genome used as reference to search homologies
    binning : int
        Size of the bins for averaging.
    filament_name : str
        Name of the filament.
    microhomologies : Optional[List[mh.MicroHomology]], default=None
        List of microhomology objects. If None, default microhomologies will be used.

    Returns
    -------
    None
    """
    tables_dir = os.path.join(data_dir, 'tables')
    sshic_dir = os.path.join(data_dir, 'sshic')

    sshic_files = os.listdir(sshic_dir)
    if f"LeftDSB_sshic_contacts_{binning//1000}kb.tsv" not in sshic_files:
        merge_sshic_binned_contacts(
            inputs_dir=sshic_dir,
            bins_size=binning,
            probes_to_keep=['18605', '18611', '18614', '18589']
        )

    micro_occurrences_tables = f"{filament_name}_{genome_name}_mh_occurrences_{binning//1000}kb.tsv"
    if not os.path.exists(os.path.join(tables_dir, micro_occurrences_tables)):
        compute_micro_occurrences_per_bin(
            microhomologies_list=microhomologies,
            genome_name=genome_name,
            bin_size=binning,
            filament_name=filament_name,
            output_dir=tables_dir
        )

    contacts_bins_format(
        hic_contacts=os.path.join(sshic_dir, f"LeftDSB_sshic_contacts_{binning//1000}kb.tsv"),
        mh_bins_occurrences=os.path.join(tables_dir, micro_occurrences_tables),
        genome_name=genome_name,
        bin_size=binning,
        filament_name=filament_name,
        output_dir=tables_dir
    )
