import pandas as pd


def split_formatted_dataframe(df0: pd.DataFrame):
    """
    Take a dataframe created in contacts_formats that contains within it infomations
    about each oligo (probe's name, type, location etc ...) and the number of contacts per bins.
    This function will separate the 'info' from the contacts in the df0 into a df1 and df2.
    This allows to use dtype=str for df1 (information about oligos) and dtype=int for df2
    (containing contacts per bins).
    """
    df0_a = df0.iloc[:5, :]
    df0_b = df0.iloc[5:, :]
    df1 = df0_a[[c for c in df0_a.columns if c not in ['chr', 'chr_bins', 'genome_bins', 'positions']]].astype(str)
    df2 = pd.DataFrame()
    df2['chr'] = df0_b.iloc[:, 0].astype(str)
    df2[df0_b.columns[1:]] = df0_b.iloc[:, 1:].astype(float)

    return df1, df2


if __name__ == "__main__":
    path = './data/AD241_S288c_DSB_LY_Capture_artificial_cutsite_PCRdupkept_q30_ssHiC_frequencies_matrix.tsv'
    df_formatted = pd.read_csv(path, sep='\t', index_col=0)
    df_info, df_freq = split_formatted_dataframe(df_formatted)

    sub_df_freq = df_freq.loc[:, ['chr', 'chr_bins', '18605', '18611', '18614']]
    bin_size = int(sub_df_freq.iloc[1, 1] - sub_df_freq.iloc[0, 1])

    new_df = pd.DataFrame()
    new_df['chrom'] = sub_df_freq['chr'].astype(str)
    new_df['start_pos'] = sub_df_freq['chr_bins'].astype(int)
    new_df['end_pos'] = new_df['start_pos'] + bin_size
    new_df['frequencies'] = sub_df_freq[['18605', '18611', '18614']].mean(axis=1)

    new_df = new_df[new_df['chrom'].isin(['chr'+str(i) for i in range(1, 17)])]

    new_df.to_csv('../../../data/lys2/AD241_PCRdupkept_ssHiC_freq_20kb.tsv', sep='\t')

    print('--- DONE ---')
