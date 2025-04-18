""" Tracker class """

import numpy as np
from numpy.typing import NDArray
from numpy import float32, uint16, int16, uint8
import yaml


class Tracker(object):
    """Tracker class"""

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
            dsb_bin_id=0,
            crosslink_density=250,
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
        dsb_bin_id: int,
        crosslink_density: int,
    ) -> None:

        self.id: int = cell_id
        self.filament_name: str = fil_name
        self.filament_size: int = fil_size
        self.timepoints: int = tp
        self.capture_every: int = capture
        self.bins: list[str] = bins
        self.donors: list[str] = donors
        self.dsb_bin_id: int = dsb_bin_id
        self.crosslink_density: int = crosslink_density

        self.counter: dict[str, int] = {
            "n_kon1": 0,
            "n_koff1": 0,
            "n_koff2": 0,
            "n_kext": 0,
            "n_dloops": 0,
            "n_dloops_homologous": 0,
            "n_dloops_heterologous": 0,
            "n_attempts": 0,
        }

        for d in donors:
            self.counter[f"{d}_n_dloops"] = 0

        self.mobility: NDArray[uint16] = np.zeros(tp, dtype=uint16)

        ### TRAJECTORIES
        self.trajectories: dict[str, NDArray] = {
            "n_bp_associated": np.zeros(tp, dtype=int16),
            "n_bp_heterologous": np.zeros(tp, dtype=int16),
            "n_bp_homologous": np.zeros(tp, dtype=int16),
            "n_fragments": np.zeros(tp, dtype=int16),
            "n_dloops": np.zeros(tp, dtype=int16),
            "n_heterologous_dloops": np.zeros(tp, dtype=int16),
            "n_homologous_dloops": np.zeros(tp, dtype=int16),
            "n_bp_dloops": np.zeros(tp, dtype=int16),
            "n_bp_heterologous_dloops": np.zeros(tp, dtype=int16),
            "n_bp_homologous_dloops": np.zeros(tp, dtype=int16),
            "t_1st_dloop": np.zeros(tp, dtype=int16),
            "t_1st_heterologous_dloop": np.zeros(tp, dtype=int16),
            "t_1st_homologous_dloop": np.zeros(tp, dtype=int16),
        }

        for d in donors:
            self.trajectories[f"{d}_n_bp_associated"] = np.zeros(tp, dtype=int16)
            self.trajectories[f"{d}_n_dloops"] = np.zeros(tp, dtype=int16)
            self.trajectories[f"{d}_n_bp_dloops"] = np.zeros(tp, dtype=int16)
            self.trajectories[f"{d}_DLC"] = np.zeros(tp, dtype=float32)

        ### CONTACTS HEATMAPS
        self.bins_contacts: dict[str, NDArray] = {
            "all": np.zeros((tp // capture, len(bins)), dtype=uint16),
            "dloops": np.zeros((tp // capture, len(bins)), dtype=uint16),
        }

        self.dloops: dict[int, dict[str, any]] = {}

        ### RECOMBINATION
        self.t_recombination: int = -1
        self.recombination_donor: str = ""
        self.summary: dict[str, any] = {}

    def summarize(self) -> None:

        #################
        # CUMSUM OF TRAJ
        #################

        cumulative_trajs: dict[str, NDArray] = {}
        for k, v in self.trajectories.items():
            cumulative_trajs[k] = np.cumsum(v)

        #########
        # STATS #
        #########

        summary_stats: dict[str, any] = {}
        summary_stats["n_kon1"] = int(self.counter["n_kon1"])
        summary_stats["n_koff1"] = int(self.counter["n_koff1"])
        summary_stats["n_koff2"] = int(self.counter["n_koff2"])
        summary_stats["n_kext"] = int(self.counter["n_kext"])
        summary_stats["n_attempts"] = int(self.counter["n_attempts"])
        summary_stats["n_moves"] = int(len(np.where(np.diff(self.mobility) != 0)[0]))

        n_dloops = self.counter["n_dloops"]
        n_hm_dloops = self.counter["n_dloops_homologous"]
        n_ht_dloops = self.counter["n_dloops_heterologous"]

        # Not donor specific trajectories
        if n_dloops > 0:
            # general dloop stats
            summary_stats["n_dloops"] = n_dloops
            dloops_idx = np.where(cumulative_trajs["n_dloops"] > 0)[0]
            traj_n_dloops = cumulative_trajs["n_dloops"][dloops_idx]
            traj_dloops_sizes = cumulative_trajs["n_bp_dloops"][dloops_idx]
            traj_avg_dloops_size = traj_dloops_sizes / traj_n_dloops
            avg_dloops_size = int(np.mean(np.unique(traj_avg_dloops_size)))

            t_1st_dloop = int(dloops_idx[0])
            summary_stats["t_1st_dloop"] = t_1st_dloop
            summary_stats["avg_dloop_size"] = avg_dloops_size

            if n_hm_dloops > 0:
                # homologous dloop stats
                summary_stats["n_homologous_dloops"] = n_hm_dloops
                hm_dloops_idx = np.where(cumulative_trajs["n_homologous_dloops"] > 0)[0]
                traj_n_hm_dloops = cumulative_trajs["n_homologous_dloops"][hm_dloops_idx]
                traj_hm_dloops_sizes = cumulative_trajs["n_bp_homologous_dloops"][hm_dloops_idx]
                traj_avg_hm_dloops_size = traj_hm_dloops_sizes / traj_n_hm_dloops
                avg_hm_dloops_size = int(np.mean(np.unique(traj_avg_hm_dloops_size)))
                t_1st_homologous_dloop = int(hm_dloops_idx[0])
                summary_stats["t_1st_homologous_dloop"] = t_1st_homologous_dloop
                summary_stats["avg_homologous_dloop_size"] = avg_hm_dloops_size

            else:
                summary_stats["n_homologous_dloops"] = 0
                summary_stats["t_1st_homologous_dloop"] = ""
                summary_stats["avg_homologous_dloop_size"] = ""

            if n_ht_dloops > 0:
                # heterologous dloop stats
                summary_stats["n_heterologous_dloops"] = n_ht_dloops
                ht_dloops_idx = np.where(cumulative_trajs["n_heterologous_dloops"] > 0)[0]
                traj_n_ht_dloops = cumulative_trajs["n_heterologous_dloops"][ht_dloops_idx]
                traj_ht_dloops_sizes = cumulative_trajs["n_bp_heterologous_dloops"][ht_dloops_idx]
                traj_avg_ht_dloops_size = traj_ht_dloops_sizes / traj_n_ht_dloops
                avg_ht_dloops_size = int(np.mean(np.unique(traj_avg_ht_dloops_size)))
                t_1st_heterologous_dloop = int(ht_dloops_idx[0])
                summary_stats["t_1st_heterologous_dloop"] = t_1st_heterologous_dloop
                summary_stats["avg_heterologous_dloop_size"] = avg_ht_dloops_size

            else:
                summary_stats["n_heterologous_dloops"] = 0
                summary_stats["t_1st_heterologous_dloop"] = ""
                summary_stats["avg_heterologous_dloop_size"] = ""
        else:
            summary_stats["t_1st_dloop"] = ""
            summary_stats["n_dloops"] = 0
            summary_stats["avg_dloop_size"] = ""
            summary_stats["t_1st_homologous_dloop"] = ""
            summary_stats["n_homologous_dloops"] = 0
            summary_stats["avg_homologous_dloop_size"] = ""
            summary_stats["t_1st_heterologous_dloop"] = ""
            summary_stats["n_heterologous_dloops"] = 0
            summary_stats["avg_heterologous_dloop_size"] = ""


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
            dloops_idx = np.where(cumulative_trajs[f"{d}_n_dloops"] > 0)[0]


            # homologous dloop (on donor(s)) stats
            n_dloops_associated = self.counter[f"{d}_n_dloops"]
            if n_dloops_associated:
                summary_stats[f"{d}_n_dloops"] = n_dloops_associated
                donor_dloops_idx = np.where(cumulative_trajs[f"{d}_n_dloops"] > 0)[0]
                donor_n_dloops = cumulative_trajs[f"{d}_n_dloops"][donor_dloops_idx]
                donor_dloops_sizes = cumulative_trajs[f"{d}_n_bp_dloops"][donor_dloops_idx]
                donor_dloops_avg_size = donor_dloops_sizes / donor_n_dloops
                avg_dloops_size = int(np.mean(np.unique(donor_dloops_avg_size)))
                summary_stats[f"{d}_avg_dloop_size"] = avg_dloops_size
                summary_stats[f"{d}_t_1st_dloop"] = int(dloops_idx[0])
                
            else:
                summary_stats[f"{d}_n_bp_associated"] = 0
                summary_stats[f"{d}_t_1st_dloop"] = ""
                summary_stats[f"{d}_n_dloops"] = 0
                summary_stats[f"{d}_avg_dloop_size"] = ""

        # Recombination
        summary_stats["recomb_t"] = self.t_recombination if self.t_recombination != -1 else ""
        summary_stats["recomb_donor"] = self.recombination_donor


        ####################
        # PROCESSING TRAJS #
        ####################

        # look if recombination happened
        t_re = self.timepoints
        if self.t_recombination > 0:
            t_re = self.t_recombination

        summary_stats["n_time_cis"] = int(len(np.where(self.mobility == self.dsb_bin_id)[0]))
        summary_stats["n_time_trans"] = int(len(np.where(self.mobility != self.dsb_bin_id)[0]))


        final_trajectories: dict[str, any] = {}
        for k, v in cumulative_trajs.items():
            if t_re > 0:
                # remove the timepoints after recombination
                v = np.hstack([v[: t_re + 1], [0] * (self.timepoints - t_re - 1)])
            final_trajectories[k] = v
                

        for d in self.donors:
            final_trajectories[f"{d}_DLC"] /= self.crosslink_density
            one_mask = np.where(final_trajectories[f"{d}_DLC"] > 1)[0]
            final_trajectories[f"{d}_DLC"][one_mask] = 1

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

    def save_stat(self, path: str) -> None:
        """Save the summary statistics"""

        # export records as yaml file
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(self.summary, f, default_flow_style=False)

    def save_dloops(self, path: str) -> None:
        """Save the dloops"""

        # export records as yaml file
        with open(path, "w", encoding="utf-8") as f:
            yaml.dump(self.dloops, f, default_flow_style=False)


class Occupancy(object):
    """Occupancy class of the filament"""

    @classmethod
    def default(cls):
        """Default constructor"""
        return cls(n_tp=1, capture=1, flt_size=1, flt_name="")

    def __init__(self, n_tp: int, capture: int, flt_size: int, flt_name: str):
        self._n_timepoints: int = n_tp
        self._capture_every: int = capture
        self._filament_size: int = flt_size
        self._filament_name: str = flt_name

        self.mat: NDArray[uint8] = np.zeros((n_tp // capture, flt_size), dtype=uint8)

    def save(
        self, c_id: int, path: str, rad54mat: NDArray[uint8], rdh54mat: NDArray[uint8]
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
