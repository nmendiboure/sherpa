from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({"font.sans-serif": ["Arial", "Liberation Sans"], "mathtext.fontset": "custom",
                     "pdf.fonttype": 42})


def plot_mean_with_sd_hours(
    tsv_path: str | Path,
    out_pdf: str | Path,
    *,
    title: str = "DLC signal over time",
    x_col: str = "time_hour",
    mean_col: str = "mean",
    sd_col: str = "sd",
    xlabel: str = "Time (hours)",
    ylabel: str = "Mean ± SD",
    width: float = 7.0,
    height: float = 6.0,
    dpi: int = 300,
    color: str = "blue",
) -> None:
    """
    Plot mean with SD error bars vs time (hours) and save as a clean PDF.

    Expected TSV columns by default:
      - time_hour
      - mean
      - sd
    """
    tsv_path = Path(tsv_path)
    out_pdf = Path(out_pdf)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(tsv_path, sep="\t")
    missing = [c for c in (x_col, mean_col, sd_col) if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {tsv_path.name}: {missing}")

    df = df[[x_col, mean_col, sd_col]].dropna().sort_values(x_col)

    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

    ax.errorbar(
        df[x_col].to_numpy(),
        df[mean_col].to_numpy(),
        yerr=df[sd_col].to_numpy(),
        fmt="o-",
        capsize=3,
        elinewidth=1,
        markersize=6,
        linewidth=1.5,
        color=color,
        ecolor="black",
        capthick=1,
    )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    # Clean ticks: show the provided hour points as ticks (nice for sparse timepoints)
    xt = df[x_col].to_numpy()
    ax.set_xticks(xt)
    ax.set_xticklabels([f"{int(x)}" if float(x).is_integer() else f"{x:g}" for x in xt])

    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_pdf, format="pdf")
    plt.close(fig)

if __name__ == "__main__":
    # DLC
    plot_mean_with_sd_hours(
        "resources/dlc/DLC_WT_LYS2_only_2kb(LY)_AP_SEM.tsv",
        "DLC_WT_LYS2_only_2kb(LY)_AP_SEM.pdf",
        title="DLC (mean ± SEM)",
        ylabel="Proportion of D-loop (%)",
        color="blue",
    )

    # DLE
    plot_mean_with_sd_hours(
        "resources/dle/DLE_WT_LYS2_only_2kb(LY)_AP_SEM.tsv",
        "DLE_WT_LYS2_only_2kb(LY)_AP_SEM.pdf",
        title="DLE (mean ± SEM)",
        ylabel="Extended D-loops (%)",
        color="green"
    )