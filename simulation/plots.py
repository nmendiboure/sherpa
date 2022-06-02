import matplotlib.pyplot as plt
import numpy as np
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
    for l in range(y.shape[0]):
        plt.plot(x, y[l], label=labels[l])

    plt.title(title)
    plt.xlabel(xlab)
    plt.ylabel(ylab)
    plt.legend()
    if show:
        fig.show()
    if export_name is not None:
        fig.savefig(export_name + '.png')
