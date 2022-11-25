import math
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from typing import Optional


def heatmap(df: pd.DataFrame,
            save_name: str,
            sieve: int | float = 0,
            log_scale: bool = True,
            dpi: int = 200,
            cmap: Optional[str | list] = 'crest',
            fig_size: Optional[tuple] = (50, 20),
            x_lab_rotation: int = 90):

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
    plt.savefig(save_name, dpi=dpi)
    plt.close()


def plot_contacts_heatmap(df: pd.DataFrame,
                          sieve: int | float,
                          dir_plot,
                          filament_uid):

    heatmap(df=df,
            save_name=dir_plot + '/heatmap_filament_contact_bins_' + str(filament_uid) + '.jpg',
            sieve=sieve,
            dpi=200,
            log_scale=False,
            cmap='crest',
            fig_size=(44, 22))
