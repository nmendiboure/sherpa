import pandas as pd
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
import seaborn as sns

EXCLUDE_CHR = ['mitochondrion', '2_micron']


def convert_sparse_to_dense(sparse_file_path):
    df_sparse = pd.read_csv(sparse_file_path, sep='\t', header=None)
    df_sparse = df_sparse.astype(int)

    row = df_sparse.iloc[1:, 0].astype(int).values
    col = df_sparse.iloc[1:, 1].astype(int).values
    data = df_sparse.iloc[1:, 2].astype(int).values

    N = df_sparse.iloc[0, 0]

    sparse_matrix = sp.coo_matrix((data, (row, col)), shape=(N, N))
    dense_matrix = sparse_matrix.todense()

    numpy_matrix = np.asarray(np.maximum(dense_matrix, dense_matrix.T))

    return numpy_matrix


def plot_heatmap(matrix):
    # Créer une heatmap avec seaborn
    lmat = np.log1p(matrix)
    plt.figure(figsize=(20, 6))
    sns.heatmap(lmat, cmap='viridis')
    plt.title("Hi-C Map")
    plt.xlabel("Col")
    plt.ylabel("Row")
    plt.show()


if __name__ == '__main__':
    sparse_mat_path = "/home/nicolas/Documents/data/genomatch/inputs/AD265-266/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_20kb.mat.tsv"
    frag_path = "/home/nicolas/Documents/data/genomatch/inputs/AD265-266/AD265_AD266_merged_S288c_DSB_chr3_rDNA_cutsite_q20_20kb.frags.tsv"
    df_frags = pd.read_csv(frag_path, header=0, sep='\t')
    df_frags = df_frags[~df_frags['chrom'].isin(EXCLUDE_CHR)]
    binning = 20000

    matrix = convert_sparse_to_dense(sparse_mat_path)
    plot_heatmap(matrix)
