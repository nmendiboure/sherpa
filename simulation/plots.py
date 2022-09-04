import copy
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from collections import Counter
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


def heatmap(df):
    chr_vline = []
    for i, v in enumerate(df.columns[1:]):
        if (v.split("_")[1] == '1'):
            chr_vline.append(i)

    df_dict_fragment = {}
    for fragment in fragments_list:
        df_dict_fragment["df%s" % fragment] = df[df["length"] == fragment].iloc[:, 1:]
        df_dict_fragment["df%s" % fragment].index = range(num_time_steps)

        plt.figure(figsize=(30, 20))
        df_filtered = copy.deepcopy(df_dict_fragment["df%s" % fragment])
        df_filtered[df_dict_fragment["df%s" % fragment] < 3] = np.nan
        # sns.color_palette("mako", as_cmap=True)
        ax = sns.heatmap(df_filtered, cmap="rocket_r")
        # ax.vlines(chr_vline, *ax.get_xlim(), color="green", linewidth =1, linestyle="-")
        plt.savefig(path + "chromosomes_contact_heatmap_" + str(fragment) + ".jpg", dpi=200)
        plt.close()

    print(dir_path)