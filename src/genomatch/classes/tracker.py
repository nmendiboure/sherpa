""" Tracker class """

import numpy as np
import json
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
        """Compute summary statistics and finalize trajectories."""

        tp = self.timepoints
        mobility = self.mobility
        donors = self.donors
        cis_bins_id = np.asarray(self.cis_bins_id, dtype=int)

        #################
        # CUMSUM OF TRAJ
        #################

        cumulative_trajs: dict[str, NDArray] = {
            k: np.cumsum(v, dtype=uint16) for k, v in self.trajectories.items()
        }

        def first_nonzero_idx(arr: NDArray) -> float | int:
            """Return first index where arr > 0, or +inf if none."""
            nz = np.flatnonzero(arr)
            return int(nz[0]) if nz.size > 0 else float("inf")

        #########
        # STATS #
        #########

        summary_stats: dict[str, any] = {}

        # BASIC COUNTERS
        summary_stats.update(
            {
                "n_kon": int(self.counter["n_kon"]),
                "n_koff1": int(self.counter["n_koff1"]),
                "n_koff2": int(self.counter["n_koff2"]),
                "n_kext": int(self.counter["n_kext"]),
                "n_moves": int(np.count_nonzero(np.diff(mobility))),
            }
        )

        # FIRST ASSOCIATION (GLOBAL)
        summary_stats["t_1st_association"] = first_nonzero_idx(
            cumulative_trajs["n_bp_associated"]
        )

        # RECOMBINATION
        if self.t_recombination != -1:
            t_recomb        = self.t_recombination
            recomb_donor    = self.recombination_donor
        else:
            # no recombination in this cell
            t_recomb        = ""
            recomb_donor    = ""

        # Global fields
        recomb: dict[str, int | float | str] = {
            "t_recombination"   : t_recomb,
            "recomb_donor"      : recomb_donor,
        }

        # Per-donor recombination time: ALWAYS define the keys
        for d in donors:
            if self.t_recombination != -1 and d == self.recombination_donor:
                # this donor is the one that recombined in this cell
                recomb[f"{d}_t_recombination"] = self.t_recombination
            else:
                # "never recombined on this donor" for this cell
                recomb[f"{d}_t_recombination"] = float("inf")

        ########################
        # DLOOP-LEVEL STATISTICS
        ########################

        # Global dloop counters and accumulators
        n_dloops = 0
        n_homologous_dloops = 0
        n_heterologous_dloops = 0

        sum_dloop_size = 0
        sum_homologous_size = 0
        sum_heterologous_size = 0

        sum_dloop_stay = 0

        t_1st_dloop = float("inf")
        t_1st_homologous_dloop = float("inf")
        t_1st_heterologous_dloop = float("inf")

        # Donor-specific accumulators
        donors_n_dloops: dict[str, int] = {d: 0 for d in donors}
        donors_sum_size: dict[str, int] = {d: 0 for d in donors}
        donors_t_1st_dloop: dict[str, float] = {d: float("inf") for d in donors}

        for dloop in self.dloops.values():
            n_dloops += 1

            size = int(dloop["size"])
            t_creation = int(dloop["t_creation"])
            period = int(dloop["period"])

            # If still active at end, close it at last timepoint
            if period == -1:
                period = tp - t_creation
                dloop["period"] = period  # keep same behaviour as original

            # Global accumulators
            sum_dloop_size += size
            sum_dloop_stay += period
            if t_creation < t_1st_dloop:
                t_1st_dloop = t_creation

            dloop_type = dloop["type"]

            if dloop_type == "H":
                # Heterologous
                n_heterologous_dloops += 1
                sum_heterologous_size += size
                if t_creation < t_1st_heterologous_dloop:
                    t_1st_heterologous_dloop = t_creation
            else:
                # Homologous: donor name in dloop_type
                n_homologous_dloops += 1
                sum_homologous_size += size
                if t_creation < t_1st_homologous_dloop:
                    t_1st_homologous_dloop = t_creation

                d = dloop_type
                # donor-specific stats
                donors_n_dloops[d] += 1
                donors_sum_size[d] += size
                if t_creation < donors_t_1st_dloop[d]:
                    donors_t_1st_dloop[d] = t_creation

        # Aggregate global dloop counts
        summary_stats["n_dloops"] = n_dloops
        summary_stats["n_homologous_dloops"] = n_homologous_dloops
        summary_stats["n_heterologous_dloops"] = n_heterologous_dloops

        # Average stay time
        if n_dloops > 0:
            avg_dloop_stay = sum_dloop_stay // n_dloops
        else:
            avg_dloop_stay = 0

        summary_stats["t_1st_dloop"] = t_1st_dloop
        summary_stats["t_1st_homologous_dloop"] = t_1st_homologous_dloop
        summary_stats["t_1st_heterologous_dloop"] = t_1st_heterologous_dloop
        summary_stats["avg_dloop_stay"] = int(avg_dloop_stay)

        # Average sizes (global)
        if n_dloops > 0:
            summary_stats["avg_dloop_size"] = int(sum_dloop_size // n_dloops)
        else:
            summary_stats["avg_dloop_size"] = 0

        if n_homologous_dloops > 0:
            summary_stats["avg_homologous_dloop_size"] = int(
                sum_homologous_size // n_homologous_dloops
            )
        else:
            summary_stats["avg_homologous_dloop_size"] = 0

        if n_heterologous_dloops > 0:
            summary_stats["avg_heterologous_dloop_size"] = int(
                sum_heterologous_size // n_heterologous_dloops
            )
        else:
            summary_stats["avg_heterologous_dloop_size"] = 0

        # Donor-specific dloop stats
        for d in donors:
            n_d = donors_n_dloops[d]
            if n_d > 0:
                avg_size_d = donors_sum_size[d] / n_d  # float (same as original)
            else:
                avg_size_d = 0

            summary_stats[f"{d}_n_dloops"] = n_d
            summary_stats[f"{d}_avg_dloop_size"] = avg_size_d
            summary_stats[f"{d}_t_1st_dloop"] = donors_t_1st_dloop[d]

        # Merge recombination stats
        summary_stats.update(recomb)

        #############################
        # OTHER DONOR-LEVEL METRICS #
        #############################

        for d in donors:
            traj_associated = self.trajectories[f"{d}_n_bp_associated"]
            cumu_associated_traj = cumulative_trajs[f"{d}_n_bp_associated"]

            # Total associated bp: sum is identical to summing only positive entries
            n_bp_associated = int(traj_associated.sum())
            summary_stats[f"{d}_n_bp_associated"] = n_bp_associated

            # First time we associate on this donor
            summary_stats[f"{d}_t_1st_association"] = first_nonzero_idx(
                cumu_associated_traj
            )

        ####################
        # PROCESSING TRAJS #
        ####################

        # "Effective" recombination time for cropping trajectories
        t_re = tp
        if self.t_recombination > 0:
            t_re = self.t_recombination

        # Time spent in cis vs trans
        mobility_cut    = mobility[:t_re]
        is_cis          = np.isin(mobility_cut, cis_bins_id)
        is_trans        = np.logical_not(is_cis)
        n_time_cis      = int(is_cis.sum())
        n_time_trans    = int(is_trans.sum())

        summary_stats["n_time_cis"] = n_time_cis
        summary_stats["n_time_trans"] = n_time_trans

        # Contact stats
        all_bins_contacts = self.bins_contacts["all"].sum(axis=0)
        n_contacts = int(all_bins_contacts.sum())
        n_contacts_cis = int(all_bins_contacts[cis_bins_id].sum())
        n_contacts_trans = n_contacts - n_contacts_cis

        summary_stats["n_contacts"] = n_contacts
        summary_stats["n_contacts_cis"] = n_contacts_cis
        summary_stats["n_contacts_trans"] = n_contacts_trans

        # Final trajectories: zero after recombination (if it happened before the end)
        final_trajectories: dict[str, NDArray] = {}

        for k, v in cumulative_trajs.items():
            if t_re < tp:
                v_final = v.copy()
                v_final[t_re + 1 :] = 0
            else:
                v_final = v
            final_trajectories[k] = v_final

        final_trajectories["mobility"] = mobility[:t_re]

        # Update object
        self.trajectories = final_trajectories
        self.summary = summary_stats



    def save_traj_npz(self, path: str) -> None:
        """
        Save ONLY numeric trajectories / matrices to NPZ.

        Rationale:
        - NPZ is great for large numeric arrays.
        - Avoid mixing strings / ragged metadata into NPZ (costly on some CPUs).
        """
        args = {
            "bins_contacts": self.bins_contacts["all"],
            "bins_contacts_dloops_only": self.bins_contacts["dloops"],
            **self.trajectories,
        }
        np.savez_compressed(path, **args)


    def save_stats_json(self, path: str) -> None:
        """
        Save summary + dloops to JSON (human readable, fast enough, no zlib).

        - summary: already a dict with ints/floats/strings/inf/""
        - dloops : dict[int -> dict] (ragged size)
        """
        payload = {
            "summary": self.summary,
            "dloops": self.dloops,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    # def savez(self, path: str) -> None:
    #     """
    #     Save trajectories + summary + dloops in a single compressed NPZ.
    #     Variable number of dloops is stored as 1D ragged column arrays.
    #     No pickle.
    #     """
    #     args = {}
    #
    #     # ---- trajectories / matrices ----
    #     args["bins_contacts"] = self.bins_contacts["all"]
    #     args["bins_contacts_dloops_only"] = self.bins_contacts["dloops"]
    #     args.update(self.trajectories)  # already numpy arrays
    #
    #     # ---- summary: store as (keys, vals) strings (robust, fast) ----
    #     # (because you have "" and inf)
    #     s_keys = np.array(list(self.summary.keys()), dtype="U")
    #     s_vals = np.array([str(self.summary[k]) for k in self.summary.keys()], dtype="U")
    #     args["summary_keys"] = s_keys
    #     args["summary_vals"] = s_vals
    #
    #     # ---- dloops: ragged columns ----
    #     n = len(self.dloops)
    #     args["dloops_n"] = np.array([n], dtype=np.int32)
    #
    #     if n == 0:
    #         # write empty columns (consistent schema)
    #         args["d_size"]              = np.empty(0, dtype=np.uint32)
    #         args["d_period"]            = np.empty(0, dtype=np.uint32)
    #         args["d_chr"]               = np.empty(0, dtype=np.uint8)
    #         args["d_bin"]               = np.empty(0, dtype=np.uint32)
    #         args["d_t_creation"]        = np.empty(0, dtype=np.uint32)
    #         args["d_t_microhomology"]   = np.empty(0, dtype=np.uint32)
    #         args["d_time_to_dloop"]     = np.empty(0, dtype=np.uint32)
    #         args["d_t_recombination"]   = np.empty(0, dtype=np.int32)
    #         args["d_donor_id"]          = np.empty(0, dtype=np.int16)
    #         args["donors"]              = np.asarray(self.donors, dtype="U")
    #
    #     else:
    #         d_size                      = np.empty(n, dtype=np.uint32)
    #         d_period                    = np.empty(n, dtype=np.uint32)
    #         d_chr                       = np.empty(n, dtype=np.uint8)
    #         d_bin                       = np.empty(n, dtype=np.uint32)
    #         d_t0                        = np.empty(n, dtype=np.uint32)
    #
    #         d_tm                        = np.empty(n, dtype=np.uint32)
    #         d_td                        = np.empty(n, dtype=np.uint32)
    #
    #         d_tr                        = np.full(n, -1, dtype=np.int32)  # -1 = no re, otherwise t_re
    #         donor_id                    = np.full(n, -1, dtype=np.int16)  # -1 = hetero "H"
    #         donor_to_idx                = {name: i for i, name in enumerate(self.donors)}
    #
    #         # deterministic order
    #         for i, (_k, v) in enumerate(sorted(self.dloops.items(), key=lambda kv: int(kv[0]))):
    #             d_size[i]   = int(v["size"])
    #             d_period[i] = int(v["period"])
    #             d_t0[i]     = int(v["t_creation"])
    #             d_chr[i]    = int(v["chr"])
    #             d_bin[i]    = int(v["bin"])
    #
    #             d_tm[i]        = int(v["t_microhomology"])
    #             d_td[i]        = int(v["time_to_dloop"])
    #
    #             tr = v.get("t_recombination", None)
    #             if tr is not None:
    #                 tr = int(tr)
    #                 d_tr[i] = -1 if tr < 0 else tr
    #
    #             typ = v["type"]
    #             if typ != "H":
    #                 donor_id[i] = int(donor_to_idx.get(typ, -1))
    #
    #         args["d_size"]              = d_size
    #         args["d_period"]            = d_period
    #         args["d_chr"]               = d_chr
    #         args["d_bin"]               = d_bin
    #         args["d_t_creation"]        = d_t0
    #         args["d_t_recombination"]   = d_tr
    #         args["d_t_microhomology"]   = d_tm
    #         args["d_time_to_dloop"]     = d_td
    #         args["d_donor_id"]          = donor_id
    #         args["donors"]              = np.asarray(self.donors, dtype="U")
    #
    #     np.savez_compressed(path, **args)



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
