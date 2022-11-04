import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from typing import Union, Optional


def simple_plot(x: Union[np.ndarray, list],
                y: Union[np.ndarray, list],
                labels: Optional[list],
                title: Optional[str] = None,
                xlab: Optional[str] = None,
                ylab: Optional[str] = None,
                figsize: Optional[tuple] = None,
                show: Optional[bool] = False,
                export_name: Optional[str] = None
                ):

    fig = plt.figure(figsize=figsize)
    for ll in range(y.shape[0]):
        plt.plot(x, y[ll], label=labels[ll])

    plt.title(title)
    plt.xlabel(xlab)
    plt.ylabel(ylab)
    plt.legend()
    if show:
        fig.show()
    if export_name is not None:
        fig.savefig(export_name + '.png')


def heatmap(finput: str,
            foutput: str,
            filter: int | float = 0,
            dpi: int = 300,
            cmap: Optional[Union[str, list]] = 'crest',
            figsize: Optional[tuple] = (36, 20),):

    df = pd.read_csv(finput, header=0, sep='\t')
    plt.figure(figsize=figsize)
    df[df <= filter] = np.nan
    # sns.color_palette("mako", as_cmap=True)
    sns.heatmap(df, cmap=cmap)
    plt.savefig(foutput, dpi=dpi)
    plt.close()


if __name__ == '__main__':
    dir_plot = '../data/records/600_50_0.8_0.4_0.1_4_400'
    heatmap(finput=dir_plot + '/contact_bins_2000.csv',
            foutput=dir_plot + '/plots/heatmap_contact_bins_2000.jpg',
            filter=2/50)
