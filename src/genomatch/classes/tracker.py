""" Tracker class """

import numpy as np
import yaml
from numpy import uint16, int16, uint8, uint32
from numpy.typing import NDArray


class Tracker(object):
    """Tracker class"""

    __slots__ = (
        "id",
        "filament_name",
        "filament_size",
        "timepoints",
        "capture_every",
        "bins",
        "donors",
        "cis_bins_id",
        "counter",
        "mobility",
        "trajectories",
        "bins_contacts",
        "dloops",
        "t_recombination",
        "recombination_donor",
        "summary",
    )

    @classmethod
    def default(cls):
        """Default constructor"""
        return cls(
            cell_id=0,
            fil_name="",
            fil_size=2000,
            tp=10000,
            capture=10,
            bins=[],
            donors=[],
            cis_bins_id=[],
        )

    def __init__(
        self,
        cell_id: int,
        fil_name: str,
        fil_size: int,
        tp: int,
        capture: int,
        bins: list[str],
        donors: list[str],
        cis_bins_id: list[int],
    ) -> None:

        self.id: int                = cell_id
        self.filament_name: str     = fil_name
        self.filament_size: int     = fil_size
        self.timepoints: int        = tp
        self.capture_every: int     = capture
        self.bins: list[str]        = bins
        self.donors: list[str]      = donors
        self.cis_bins_id: list[int] = cis_bins_id

        self.counter: dict[str, int] = {
            "n_kon": 0,
            "n_koff1": 0,
            "n_koff2": 0,
            "n_kext": 0,
        }

        for d in donors:
            self.counter[f"{d}_n_dloops"] = 0

        self.mobility: NDArray[uint16] = np.zeros(tp, dtype=uint16)

        ### TRAJECTORIES
        self.trajectories: dict[str, NDArray] = {
            "n_bp_associated"   : np.zeros(tp, dtype=int16),
            "n_bp_heterologous" : np.zeros(tp, dtype=int16),
            "n_bp_homologous"   : np.zeros(tp, dtype=int16),
            "n_fragments"       : np.zeros(tp, dtype=int16),
        }

        for d in donors:
            self.trajectories[f"{d}_n_bp_associated"] = np.zeros(tp, dtype=int16)
            self.trajectories[f"{d}_DLC"]             = np.zeros(tp, dtype=int16)

        ### CONTACTS HEATMAPS
        self.bins_contacts: dict[str, NDArray] = {
            "all"   : np.zeros((tp // capture, len(bins)), dtype=uint16),
            "dloops": np.zeros((tp // capture, len(bins)), dtype=uint16),
        }

        self.dloops: dict[int, dict[str, any]] = {}

        ### RECOMBINATION
        self.t_recombination: int       = -1
        self.recombination_donor: str   = ""
        self.summary: dict[str, any]    = {}

    def summarize(self) -> None:

        #################
        # CUMSUM OF TRAJ
        #################

        cumulative_trajs: dict[str, NDArray] = {}
        for k, v in self.trajectories.items():
            cumulative_trajs[k] = np.cumsum(v, dtype=uint16)

        #########
        # STATS #
        #########

        summary_stats: dict[str, any] = {}

        # BASIC COUNTERS
        summary_stats.update({
            "n_kon"     : int(self.counter["n_kon"]),
            "n_koff1"   : int(self.counter["n_koff1"]),
            "n_koff2"   : int(self.counter["n_koff2"]),
            "n_kext"    : int(self.counter["n_kext"]),
            "n_moves"   : int((np.diff(self.mobility) != 0).sum())
        })

        # DISPLACEMENT LOOPS (DLOOPS)
        # Initialize dloop statistics
        dloop_counts = {
            "n_dloops"              : 0,
            "n_homologous_dloops"   : 0,
            "n_heterologous_dloops" : 0,
        }
        sizes = {
            "dloops_sizes"                  : [],
            "dloops_homologous_sizes"       : [],
            "dloops_heterologous_sizes"     : [],
            "avg_dloop_size"                : 0,
            "avg_homologous_dloop_size"     : 0,
            "avg_heterologous_dloop_size"   : 0
        }

        times = {
            "t_1st_dloop"               : float("inf"),
            "t_1st_homologous_dloop"    : float("inf"),
            "t_1st_heterologous_dloop"  : float("inf"),
            "dloop_stay_time"           : [],
            "avg_dloop_stay"            : 0
        }

        if np.any(cumulative_trajs["n_bp_associated"] > 0):
            summary_stats["t_1st_association"] = int(np.flatnonzero(cumulative_trajs["n_bp_associated"])[0])
        else:
            summary_stats["t_1st_association"] = float("inf")

        recomb = {
            "t_recombination": self.t_recombination if self.t_recombination != -1 else "",
            "recomb_donor": self.recombination_donor
        }

        donors_specs = {}
        for d in self.donors:
            donors_specs[f"{d}_n_dloops"]       = 0
            donors_specs[f"{d}_avg_dloop_size"] = 0
            donors_specs[f"{d}_t_1st_dloop"]    = float("inf")

        for dloop in self.dloops.values():
            dloop_counts["n_dloops"] += 1
            size = dloop["size"]
            period = dloop["period"]
            if period == -1:
                period = self.timepoints - dloop["t_creation"]
                dloop["period"] = period

            sizes["dloops_sizes"].append(size)
            times["dloop_stay_time"].append(period)
            times["t_1st_dloop"] = min(times["t_1st_dloop"], dloop["t_creation"])

            if dloop["type"] == "H":
                dloop_counts["n_heterologous_dloops"] += 1
                sizes["dloops_heterologous_sizes"].append(size)
                times["t_1st_heterologous_dloop"] = min(
                    times["t_1st_heterologous_dloop"], dloop["t_creation"]
                )

            else:
                dloop_counts["n_homologous_dloops"] += 1
                sizes["dloops_homologous_sizes"].append(size)
                times["t_1st_homologous_dloop"] = min(
                    times["t_1st_homologous_dloop"], dloop["t_creation"]
                )
                # donor-specific dloop stats
                d = dloop["type"]
                donors_specs[f"{d}_n_dloops"] += 1
                donors_specs[f"{d}_avg_dloop_size"] += size
                donors_specs[f"{d}_t_1st_dloop"] = min(
                    donors_specs[f"{d}_t_1st_dloop"], dloop["t_creation"]
                )

        for d in self.donors:
            if donors_specs[f"{d}_n_dloops"] > 0:
                donors_specs[f"{d}_avg_dloop_size"] /= donors_specs[f"{d}_n_dloops"]
            else:
                donors_specs[f"{d}_avg_dloop_size"] = 0

        # Calculate average dloop stay time
        if dloop_counts["n_dloops"] > 0:
            times["avg_dloop_stay"] = int(np.mean(times["dloop_stay_time"]))
        times.pop("dloop_stay_time")

        # Calculate average sizes
        if sizes["dloops_sizes"]:
            sizes["avg_dloop_size"] = int(np.mean(sizes["dloops_sizes"]))
        if sizes["dloops_homologous_sizes"]:
            sizes["avg_homologous_dloop_size"] = int(np.mean(sizes["dloops_homologous_sizes"]))
        if sizes["dloops_heterologous_sizes"]:
            sizes["avg_heterologous_dloop_size"] = int(np.mean(sizes["dloops_heterologous_sizes"]))

        sizes.pop("dloops_sizes")
        sizes.pop("dloops_homologous_sizes")
        sizes.pop("dloops_heterologous_sizes")

        # Merge all stats into summary
        summary_stats.update(dloop_counts)
        summary_stats.update(sizes)
        summary_stats.update(times)
        summary_stats.update(donors_specs)
        summary_stats.update(recomb)

        # Other stats on donors not related to dloops
        for d in self.donors:
            # donor-specific stats
            cumu_associated_traj = cumulative_trajs[f"{d}_n_bp_associated"]
            associations_idx = np.where(self.trajectories[f"{d}_n_bp_associated"] > 0)[0]
            donor_associations = self.trajectories[f"{d}_n_bp_associated"][associations_idx]
            n_bp_associated = int(np.sum(donor_associations))
            summary_stats[f"{d}_n_bp_associated"] = n_bp_associated

            # ten percent homology
            ten_percent = np.where(cumu_associated_traj >= 0.1 * self.filament_size)[0]
            ten_percent = int(ten_percent[0]) if ten_percent.any() else ""
            summary_stats[f"{d}_t_10percent_homology"] = ten_percent
            
            # twenty five percent homology
            twenty_five_percent = np.where(cumu_associated_traj >= 0.25 * self.filament_size)[0]
            twenty_five_percent = int(twenty_five_percent[0]) if twenty_five_percent.any() else ""
            summary_stats[f"{d}_t_25percent_homology"] = twenty_five_percent
            
            # fifty percent homology
            fifty_percent = np.where(cumu_associated_traj >= 0.5 * self.filament_size)[0]
            fifty_percent = int(fifty_percent[0]) if fifty_percent.any() else ""
            summary_stats[f"{d}_t_50percent_homology"] = fifty_percent


        ####################
        # PROCESSING TRAJS #
        ####################

        # look if recombination happened
        t_re = self.timepoints
        if self.t_recombination > 0:
            t_re = self.t_recombination

        summary_stats["n_time_cis"] = len(np.where(np.isin(self.mobility, self.cis_bins_id))[0])
        summary_stats["n_time_trans"] = self.timepoints - summary_stats["n_time_cis"]

        all_bins_contacts = self.bins_contacts["all"].sum(axis=0)
        all_contacts = int(np.sum(all_bins_contacts))

        summary_stats["n_contacts"] = all_contacts
        summary_stats["n_contacts_cis"] = int(np.sum(all_bins_contacts[self.cis_bins_id]))
        summary_stats["n_contacts_trans"] = all_contacts - summary_stats["n_contacts_cis"]

        final_trajectories: dict[str, any] = {}
        for k, v in cumulative_trajs.items():
            if t_re > 0:
                # remove the timepoints after recombination
                v_new = np.zeros(self.timepoints, dtype=v.dtype)
                v_new[: t_re + 1] = v[: t_re + 1]
                v = v_new
            final_trajectories[k] = v

        final_trajectories["mobility"] = self.mobility[:t_re]

        self.trajectories = final_trajectories
        self.summary = summary_stats


    def save_traj(self, path: str) -> None:
        """Save the trajectories"""

        # export matrices as npz file (compressed)
        args: dict[str, NDArray] = {}
        args["bins_contacts"] = self.bins_contacts["all"]
        args["bins_contacts_dloops_only"] = self.bins_contacts["dloops"]

        args.update({k: v for k, v in self.trajectories.items()})
        np.savez_compressed(path, **args)

    def save_summary(self, path: str) -> None:
        """Save the summary statistics"""

        # export records as yaml file
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(self.summary, f, default_flow_style=False)

    def save_dloops(self, path: str) -> None:
        """Save the dloops"""

        # export records as yaml file
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(self.dloops, f, default_flow_style=False)

    def save_summary_attr(self, path: str) -> None:
        """
        Save the attribute names of the summary to re-import them in aggregation
        """

        columns: list[str] = list(self.summary.keys())
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(columns, f, default_flow_style=False)




class Occupancy(object):
    """Occupancy class of the filament"""

    @classmethod
    def default(cls):
        """Default constructor"""
        return cls(n_tp=1, capture=1, flt_size=1, flt_name="")

    def __init__(self, n_tp: int, capture: int, flt_size: int, flt_name: str):
        self._n_timepoints: int  = n_tp
        self._capture_every: int = capture
        self._filament_size: int = flt_size
        self._filament_name: str = flt_name

        self.mat: NDArray[uint8] = np.zeros((n_tp // capture, flt_size), dtype=uint8)

    def save(
        self, c_id: int, path: str, rad54mat: NDArray[uint32], rdh54mat: NDArray[uint32]
    ) -> None:
        """ " Save the occupancy matrix"""

        # save the occupancy matrix
        matrix = {
            "occupancy": self.mat,
            "rad54": rad54mat,
            "rdh54": rdh54mat,
            "filament_size": np.array([self._filament_size]),
            "filament_name": np.array([self._filament_name]),
            "cell_id": np.array([c_id]),
            "timepoints": np.array([self._n_timepoints]),
            "capture_every": np.array([self._capture_every]),
        }
        np.savez_compressed(path, **matrix)
