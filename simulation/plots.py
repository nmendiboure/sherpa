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
            cmap: Optional[Union[str, list]]):

    df = pd.read_csv(finput, header=0, sep='\t')
    plt.figure(figsize=(30, 20))
    df[df == 0] = np.nan
    # sns.color_palette("mako", as_cmap=True)
    sns.heatmap(df, cmap=cmap)
    plt.savefig(foutput, dpi=200)
    plt.close()


if __name__ == '__main__':
    heatmap(finput='../data/records/600_10_0.8_0.4_0_4_400/contact_bins_2000.csv',
            foutput='../data/records/600_10_0.8_0.4_0_4_400/heatmap_contact_bins_2000.jpg',
            cmap='rocket_r')
