import os
import math
import pandas as pd
import matplotlib.pyplot as plt

from typing import List, Tuple, Optional

def plot_2D_z_score_effects(
    batch_dir: str,
    csv_name: str,
    k1: str,
    k2: str,
    k_fix: Optional[Tuple[str, float]] = None,
    criteria: List[Tuple[str, str]] = None,
    top_n: int = 10
):
    """
    Scatter‐plot k1 vs k2 colored by multiple metrics, one subplot per criterion,
    highlighting the top_n simulations for each metric according to ascending/descending.

    Parameters
    ----------
    batch_dir : str
        Directory containing the CSV.
    csv_name : str
        TSV/CSV file of ranked simulations (with header).
    k1, k2 : str
        Names of the two parameters to plot on the x/y axes.
    k_fix : (str, float), optional
        A parameter (name, value) to filter on before plotting.
    criteria : list of (column, order)
        Each tuple specifies a metric column and 'ascending' or 'descending' ranking.
    top_n : int
        Number of top simulations to highlight per subplot.
    """
    # 1) load and filter
    df = pd.read_csv(os.path.join(batch_dir, csv_name), sep='\t', index_col=0)
    df = df[df['fit_func'].notnull()]
    if k_fix:
        df = df[df[k_fix[0]] == k_fix[1]].copy()

    # default if no criteria passed
    if criteria is None:
        criteria = [
            ('z_calibration', 'ascending'),
            ('z_peak_time',   'ascending'),
            ('z_peak_level',  'ascending'),
            ('fit_r2',        'descending'),
        ]

    n = len(criteria)
    # determine grid layout: roughly square
    ncols = math.ceil(math.sqrt(n))
    nrows = math.ceil(n / ncols)

    # axis ticks
    xticks = sorted(df[k1].unique())
    yticks = sorted(df[k2].unique())

    fig, axes = plt.subplots(nrows, ncols, figsize=(6*ncols, 6*nrows), sharex=True, sharey=True)
    axes = axes.flatten()

    # global title
    title = f"{k1} vs {k2}"
    if k_fix:
        title += f"   ({k_fix[0]}={k_fix[1]})"
    fig.suptitle(title, fontsize=16)

    for ax, (col, order) in zip(axes, criteria):
        ascending = (order == 'ascending')

        # scatter all
        sc = ax.scatter(
            df[k1], df[k2],
            c=df[col], cmap='viridis',
            s=80, edgecolor='k', alpha=0.8
        )

        # highlight top_n
        df_top = df.sort_values(by=col, ascending=ascending).head(top_n)
        ax.scatter(
            df_top[k1], df_top[k2],
            facecolors='none', edgecolors='red',
            s=140, linewidths=2,
            label=f"Top {top_n}"
        )

        # subtitle: lower is better if ascending, else higher
        note = 'lower is better' if ascending else 'higher is better'
        ax.set_title(f"{col}\n({note})")

        ax.set_xlabel(k1)
        ax.set_ylabel(k2)
        ax.set_xticks(xticks)
        ax.set_yticks(yticks)
        ax.tick_params(axis='x', rotation=90, labelsize=8)
        ax.grid(True, linestyle='--', alpha=0.3)

        cb = fig.colorbar(sc, ax=ax, shrink=0.8)
        cb.set_label(col)

        ax.legend(loc='upper right')

    # hide any empty subplots
    for ax in axes[n:]:
        ax.axis('off')

    plt.tight_layout(rect=[0,0,1,0.95])
    plt.show()


if __name__ == "__main__":
    # Example usage
    # kon/koff1
    batch_dir = "/home/nicolas/Documents/projects-data/genomatch/IFB/2025-05-13-10-07-32"
    csv_name = "ranking_dlc_calibration_LYS2.tsv"
    critiria = [
        ('z_calibration', 'ascending'),
        ('z_peak_time',   'ascending'),
        ('z_peak_level',  'ascending'),
        ('fit_r2',        'descending'),
    ]
    plot_2D_z_score_effects(batch_dir, csv_name, "kon", "koff1", criteria=critiria, k_fix= ("kext", 0.5), top_n=6)


    # kre/koff2
    batch_dir = "/home/nicolas/Documents/projects-data/genomatch/IFB/2025-04-30-13-30-29"
    csv_name = "ranking_dlc_calibration_LYS2.tsv"
    critiria = [
        ('z_calibration', 'ascending'),
        ('z_peak_time',   'ascending'),
        ('z_peak_level',  'ascending'),
        ('fit_r2',        'descending'),
    ]
    plot_2D_z_score_effects(batch_dir, csv_name, "kre", "koff2", criteria=critiria, top_n=10)

