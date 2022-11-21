import math
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from typing import Optional, Tuple


def simple_plot(x: np.ndarray | list,
                y: np.ndarray | list,
                labels: Optional[list],
                title: Optional[str] = None,
                x_lab: Optional[str] = None,
                y_lab: Optional[str] = None,
                x_lim: Optional[Tuple[int, int]] = None,
                y_lim: Optional[Tuple[int, int]] = None,
                fig_size: Optional[tuple] = None,
                show: Optional[bool] = False,
                export_name: Optional[str] = None
                ):

    fig = plt.figure(figsize=fig_size)
    for ll in range(y.shape[0]):
        plt.plot(x, y[ll], label=labels[ll])

    plt.title(title)
    plt.xlabel(x_lab)
    plt.ylabel(y_lab)
    plt.xlim(x_lim)
    plt.ylim(y_lim)
    plt.legend()
    if show:
        fig.show()
    if export_name is not None:
        fig.savefig(export_name + '.png')
    plt.close()


def heatmap(f_input: str,
            f_output: str,
            sieve: int | float = 0,
            log_scale: bool = True,
            dpi: int = 200,
            cmap: Optional[str | list] = 'crest',
            fig_size: Optional[tuple] = (50, 20),
            x_lab_rotation: int = 90):

    df = pd.read_csv(f_input, header=0, sep='\t')
    plt.figure(figsize=fig_size)
    df[df <= sieve] = np.nan
    # sns.color_palette("mako", as_cmap=True)
    if log_scale:
        log_norm = LogNorm(vmin=df.min().min(), vmax=df.max().max())
        cbar_ticks = [math.pow(10, i) for i in range(math.floor(math.log10(df.min().min())),
                                                     1 + math.ceil(math.log10(df.max().max())))]
        ax = sns.heatmap(df,
                         cmap=cmap,
                         norm=log_norm,
                         cbar_kws={'ticks': cbar_ticks})
    else:
        ax = sns.heatmap(df, cmap=cmap)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=x_lab_rotation)
    plt.savefig(f_output, dpi=dpi)
    plt.close()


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


if __name__ == '__main__':
    dir_plot = '../data/records/2700_50_0.8_0.3_0.0'
    heatmap(f_input=dir_plot + '/contact_bins_2000.csv',
            f_output=dir_plot + '/plots/heatmap_contact_bins_2000.jpg',
            sieve=1.05/50)
