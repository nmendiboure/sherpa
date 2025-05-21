import math
import os
from typing import List, Tuple, Optional

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.ticker import ScalarFormatter
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import LogFormatterMathtext, FuncFormatter

def plot_dloop_specs_heatmap(
    batch_dir: str,
    filename: str,
    x_param: str,
    y_param: str,
    metrics: List[str],
    aggfunc=np.mean,
    cmap: str = 'viridis'
):
    """
    Plot one heatmap per metric, showing how it varies over (x_param, y_param).

    Parameters
    ----------
    batch_dir : str
        Folder containing the TSV file.
    filename : str
        Name of the TSV (e.g. 'dloops_specs.tsv').
    x_param, y_param : str
        Column names to put on the horizontal and vertical axes.
    metrics : list of str
        One or more column names to show as heatmaps.
    aggfunc : callable, default np.mean
        Aggregation function if multiple points share the same (x,y).
    cmap : str
        Matplotlib colormap to use.
    """
    # 1) Load data
    path = os.path.join(batch_dir, filename)
    df = pd.read_csv(path, sep='\t', index_col=0)

    # 2) Prepare grid
    x_vals = sorted(df[x_param].unique())
    y_vals = sorted(df[y_param].unique())

    # 3) Build figure
    n = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(5*n, 5), squeeze=False)
    axes = axes[0]

    for ax, metric in zip(axes, metrics):
        # 4) Pivot to grid
        pivot = df.pivot_table(
            index=y_param, columns=x_param,
            values=metric, aggfunc=aggfunc
        )
        # 5) Plot
        im = ax.imshow(
            pivot.values,
            origin='lower',
            aspect='auto',
            cmap=cmap
        )
        # 6) Axis ticks & labels
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, rotation=90)
        ax.set_yticks(np.arange(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_xlabel(x_param)
        ax.set_ylabel(y_param)
        ax.set_title(metric)
        # 7) Colorbar
        cb = fig.colorbar(im, ax=ax)
        cb.set_label(metric)

    fig.tight_layout()
    plt.show()



def plot_2D_z_score_effects(
    batch_dir: str,
    csv_name: str,
    k1: str,
    k2: str,
    k_fix: Optional[Tuple[str, float]] = None,
    criteria: List[Tuple[str, str]] = None,
    top_n: int = 10,
    log_axes: bool = False,
    log_color: bool = False
):
    """
    Scatter‐plot k1 vs k2 colored by multiple metrics, one subplot per criterion,
    highlighting the top_n simulations for each metric according to ascending/descending.
    Offers optional log-scaling of axes and color mapping, with all parameter
    values shown and colorbar labeled in log10 if requested.
    """
    # Load and filter
    df = pd.read_csv(os.path.join(batch_dir, csv_name), sep='\t', index_col=0)
    df = df[df['fit_func'].notnull()]
    if k_fix:
        df = df[df[k_fix[0]] == k_fix[1]].copy()

    # Default criteria
    if criteria is None:
        criteria = [
            ('z_calibration', 'ascending'),
            ('z_peak_time',   'ascending'),
            ('z_peak_level',  'ascending'),
            ('fit_r2',        'descending'),
        ]

    # Figure layout
    n = len(criteria)
    if n <= 3:
        ncols = n
        nrows = 1
    else:
        ncols = math.ceil(math.sqrt(n))
        nrows = math.ceil(n / ncols)

    # Axis tick values
    x_vals = sorted(df[k1].unique())
    y_vals = sorted(df[k2].unique())

    # Prepare color normalization
    norm = LogNorm() if log_color else None

    fig, axes = plt.subplots(nrows, ncols, figsize=(6*ncols, 6*nrows), sharex=True, sharey=True)
    axes = axes.flatten()

    # Global title
    title = f"{k1} vs {k2}"
    if k_fix:
        title += f"   ({k_fix[0]}={k_fix[1]})"
    fig.suptitle(title, fontsize=16)

    # Formatter for scientific notation on axes
    for ax, (col, order) in zip(axes, criteria):
        ascending = (order == 'ascending')

        # compute per‐metric colormap normalization
        vals = df[col].values
        if log_color:
            norm = LogNorm(vmin=vals.min(), vmax=vals.max())
        else:
            norm = Normalize(vmin=vals.min(), vmax=vals.max())

        sc = ax.scatter(
            df[k1], df[k2],
            c=df[col],
            cmap='viridis',
            norm=norm,
            s=80, edgecolor='k', alpha=0.8
        )

        # Highlight top_n points
        df_top = df.sort_values(by=col, ascending=ascending).head(top_n)
        ax.scatter(
            df_top[k1], df_top[k2],
            facecolors='none', edgecolors='red',
            s=140, linewidths=2,
            label=f"Top {top_n}"
        )

        # Title and labels
        note = 'lower is better' if ascending else 'higher is better'
        ax.set_title(f"{col}\n({note})")
        ax.set_xlabel(k1)
        ax.set_ylabel(k2)

        # Log-scale axes if requested
        if log_axes:
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xticks(x_vals)
            ax.set_yticks(y_vals)

            # create a ScalarFormatter that always uses scientific notation
            fmt = ScalarFormatter()
            fmt.set_scientific(True)
            fmt.set_powerlimits((-3, 3))  # only switch to 1e‐notation when abs(exp)>=3
            ax.xaxis.set_major_formatter(fmt)
            ax.yaxis.set_major_formatter(fmt)
        else:
            ax.set_xticks(x_vals)
            ax.set_yticks(y_vals)

        ax.tick_params(axis='x', rotation=90, labelsize=8)
        ax.grid(True, linestyle='--', alpha=0.3)

        # Colorbar with log formatter if requested
        cb = fig.colorbar(sc, ax=ax, shrink=0.8, format=LogFormatterMathtext() if log_color else None)
        cb.set_label(col)

        ax.legend(loc='upper right')

    # Hide unused subplots
    for ax in axes[n:]:
        ax.axis('off')

    plt.tight_layout(rect=[0,0,1,0.95])
    plt.show()

if __name__ == "__main__":
    # rad54 / rdh54
    # batch_dir = "/home/nicolas/Documents/projects-data/genomatch/IFB/2025-05-20-15-35-29"
    # csv_name = "ranking_dlc_calibration_LYS2.tsv"
    # critiria = [
    #     ('z_calibration', 'ascending'),
    #     ('z_peak_time',   'ascending'),
    #     ('z_peak_level',  'ascending'),
    # ]
    # plot_2D_z_score_effects(
    #     batch_dir, csv_name,
    #     k1="n_rad54",
    #     k2="n_rdh54",
    #     criteria=critiria,
    #     top_n=10,
    # )
    #
    # plot_dloop_specs_heatmap(
    #     batch_dir,
    #     filename="dloops_specs.tsv",
    #     x_param="n_rad54",
    #     y_param="n_rdh54",
    #     metrics=["avg_dloop_size", "n_dloops", "t_1st_dloop"],
    #     aggfunc=np.mean,
    #     cmap='viridis'
    # )

    # # kon/koff1
    batch_dir = "/home/nicolas/Documents/projects-data/genomatch/IFB/2025-05-13-10-07-32"
    csv_name = "ranking_dlc_calibration_LYS2.tsv"
    critiria = [
        ('z_calibration', 'ascending'),
        ('z_peak_time',   'ascending'),
        ('z_peak_level',  'ascending'),
    ]
    plot_2D_z_score_effects(
        batch_dir, csv_name,
        k1="kon",
        k2="koff1",
        criteria=critiria,
        k_fix= ("kext", 0.5),
        top_n=3,
        log_axes=True,
        log_color=True
    )
    #
    #
    # # kre/koff2
    # batch_dir = "/home/nicolas/Documents/projects-data/genomatch/IFB/2025-04-30-13-30-29"
    # csv_name = "ranking_dlc_calibration_LYS2.tsv"
    # critiria = [
    #     ('z_calibration', 'ascending'),
    #     ('z_peak_time',   'ascending'),
    #     ('z_peak_level',  'ascending'),
    # ]
    # plot_2D_z_score_effects(
    #     batch_dir,
    #     csv_name,
    #     k1="kre",
    #     k2="koff2",
    #     criteria=critiria,
    #     top_n=10,
    #     log_axes=True,
    #     log_color=True
    # )

