import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Optional, Tuple

from src.simulation.experiment import PopTimeSeries, BindingTimeSeries


def traj_plot(x: np.ndarray,
              y: np.ndarray,
              labels: Optional[list],
              title: Optional[str] = None,
              x_lab: Optional[str] = None,
              y_lab: Optional[str] = None,
              x_lim: Optional[Tuple[int, int]] = None,
              y_lim: Optional[Tuple[int, int]] = None,
              fig_size: Optional[tuple] = None,
              show: Optional[bool] = False,
              export_name: Optional[str] = None):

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


def plot_simulation_individual_timeseries(single_cell_timeseries: BindingTimeSeries,
                                          timepoints: int,
                                          cell_id: int,
                                          dir_plot: str,
                                          labels: list | np.ndarray):

    bounds = np.asarray(list(single_cell_timeseries.bound.values()))
    heterologies = np.asarray(list(single_cell_timeseries.heterologies.values()))
    homologies = np.asarray(list(single_cell_timeseries.homologies.values()))

    #   Plot the total number of bounds on the filament over time
    traj_plot(x=np.arange(timepoints),
              y=bounds,
              x_lab='time (no. unit)',
              y_lab='bounds (nts)',
              y_lim=(0, np.max(bounds) + 10),
              labels=labels,
              fig_size=(22, 12),
              export_name=dir_plot + '/bounds_cell_#' + str(cell_id) + '.png')

    #   Plot the number of heterologies over time
    traj_plot(x=np.arange(timepoints),
              y=heterologies,
              x_lab='time (no. unit)',
              y_lab='heterologies (nts)',
              y_lim=(0, np.max(heterologies) + 10),
              labels=labels,
              fig_size=(22, 12),
              export_name=dir_plot + '/heterologies_cell_#' + str(cell_id) + '.png')

    #   Plot the number of homologies over time
    traj_plot(x=np.arange(timepoints),
              y=homologies,
              x_lab='time (no. unit)',
              y_lab='homologies (nts)',
              y_lim=(0, np.max(homologies) + 10),
              labels=labels,
              fig_size=(22, 12),
              export_name=dir_plot + '/homologies_cell_#' + str(cell_id) + '.png')


def plot_simulation_aggregated_timeseries(poptimeseries: PopTimeSeries,
                                          timepoints: int,
                                          dir_plot: str,
                                          labels: list | np.ndarray):

    traj_plot(x=np.arange(timepoints),
              y=np.asarray(list(poptimeseries.prob_detect.values())),
              labels=labels,
              title='Aggregated time series for homologies',
              x_lab='time (no. unit)',
              y_lab='Probability of detection',
              fig_size=(22, 12),
              export_name=dir_plot + '/population_timeseries' + '_homologies')

