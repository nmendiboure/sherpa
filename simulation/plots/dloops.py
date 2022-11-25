import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from typing import Optional


def barplot(data: pd.DataFrame,
            save_name: str,
            title: str,
            xlab: str,
            ylab: str,
            fig_size: tuple = (50, 22),
            sieve: Optional[int] = 0,
            dpi: int = 200,
            x_lab_rotation: int = 90):

    plt.figure(figsize=fig_size)
    if sieve is not None:
        data = data[data.iloc[:, 1] > sieve]
    ax = sns.barplot(data=data, x=xlab, y=ylab, hue='chromosomes')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=x_lab_rotation)
    plt.savefig(save_name, dpi=dpi)
    plt.close()


def plot_dloops_stats(df_count: pd.DataFrame,
                      df_size: pd.DataFrame,
                      dir_plot: str,
                      filament_uid: str):

    barplot(data=df_count,
            save_name=dir_plot + '/barplot_dloop_contacts_bins_' + str(filament_uid) + '.jpg',
            title='Number of dloops formed for each chromosome bin',
            xlab='bins',
            ylab='contacts')

    barplot(data=df_size,
            save_name=dir_plot + '/barplot_dloop_average_size_bins_' + str(filament_uid) + '.jpg',
            title='Average size of dloops formed for each chromosome bin',
            xlab='bins',
            ylab='average_size')
