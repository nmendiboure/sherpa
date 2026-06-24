""" Tracker class """
from __future__ import annotations

import json
from typing import Any

import numpy as np
from numpy import uint16, int16
from numpy.typing import NDArray


class Tracker(object):
    """Tracker class.

    Storage layout (per-step deltas during the hot loop, signed int16):
      - n_bp_total, n_bp_genome_wide, n_bp_homologous, n_fragments : (tp,)
      - donor_n_bp_total, donor_DLC                                 : (n_donors, tp)

    After summarize() these attributes are replaced with their cumsum'd /
    cropped final form, and save_traj_npz exports them under their legacy
    string keys (n_bp_total, {donor}_n_bp_total, {donor}_DLC, ...) to keep
    downstream consumers (aggregate.py, ecdf.py, etc.) untouched.
    """

    __slots__ = (
        "id",
        "filament_name",
        "filament_size",
        "timepoints",
        "capture_every",
        "bins",
        "donors",
        "donor_to_idx",
        "cis_bins_id",
        "counter",
        "mobility",
        # Hot-path scalar trajectories (1-D, length tp).
        "n_bp_total",
        "n_bp_genome_wide",
        "n_bp_homologous",
        "n_fragments",
        # Hot-path per-donor trajectories (2-D, (n_donors, tp)).
        "donor_n_bp_total",
        "donor_DLC",
        # DLE OCCUPANCY trajectory (auxiliary; the calibration target is the
        # cumulative extension count in aggregate.py). Per-donor extended-D-loop
        # bp present: += Ln on enter-extended, -= Ln on leave (koff3/commit).
        "donor_DLE",
        # Per-capture contact heatmaps.
        "bins_contacts_all",
        "bins_contacts_dloops",
        # D-loop event records (kept dict-shaped: JSON export, sparse).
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
        # donor_to_idx is the inverse map; -1 (heterologous "H") is NOT stored
        # here on purpose — callers branch on `donor_id >= 0` instead.
        self.donor_to_idx: dict[str, int] = {d: i for i, d in enumerate(donors)}
        self.cis_bins_id: list[int] = cis_bins_id

        # Per-event counters. Each mirrors a kinetic process:
        #   n_kon    -- k-mer association            (r_on)
        #   n_koff1  -- fragment dissociation        (r_off1)
        #   n_kdloop -- nascent D-loop formation     (r_dloop)
        #   n_koff2  -- nascent D-loop reversal      (r_off2)
        #   n_kext   -- processive-elongation steps that added >= 1 nt
        #   n_dext   -- extension nascent -> extended (r_dext); 0..N per cell
        #   n_koff3  -- extended D-loop reversal  (koff3 = (1 - f_commit) branch)
        #   n_recomb -- commitment events        (krecomb = f_commit branch); 0..1 per cell
        self.counter: dict[str, int] = {
            "n_kon"    : 0,
            "n_koff1"  : 0,
            "n_kdloop" : 0,
            "n_koff2"  : 0,
            "n_kext"   : 0,
            "n_dext"   : 0,
            "n_koff3"  : 0,
            "n_recomb" : 0,
        }

        for d in donors:
            self.counter[f"{d}_n_dloops"] = 0

        self.mobility: NDArray[uint16] = np.zeros(tp, dtype=uint16)

        ### TRAJECTORIES (raw per-step deltas; replaced by cumsums in summarize)
        self.n_bp_total      : NDArray = np.zeros(tp, dtype=int16)
        self.n_bp_genome_wide: NDArray = np.zeros(tp, dtype=int16)
        self.n_bp_homologous : NDArray = np.zeros(tp, dtype=int16)
        self.n_fragments     : NDArray = np.zeros(tp, dtype=int16)

        n_donors = len(donors)
        self.donor_n_bp_total: NDArray = np.zeros((n_donors, tp), dtype=int16)
        self.donor_DLC       : NDArray = np.zeros((n_donors, tp), dtype=int16)
        self.donor_DLE       : NDArray = np.zeros((n_donors, tp), dtype=int16)

        ### CONTACTS HEATMAPS
        self.bins_contacts_all   : NDArray = np.zeros((tp // capture, len(bins)), dtype=uint16)
        self.bins_contacts_dloops: NDArray = np.zeros((tp // capture, len(bins)), dtype=uint16)

        self.dloops: dict[int, dict[str, Any]] = {}

        ### RECOMBINATION
        self.t_recombination: int       = -1
        self.recombination_donor: str   = ""
        self.summary: dict[str, Any]    = {}

    # ------------------------------------------------------------------
    # Hot-path delta helpers
    # ------------------------------------------------------------------
    # These collapse the previous 7-line "if donor != H: ..." blocks that
    # were inlined at every event call-site in Filament. Counter increments
    # are intentionally NOT folded in — the counters are bumped only when
    # the random check actually succeeds, which is event-specific logic.

    def add_fragment(self, t: int, donor_id: int, size: int) -> None:
        """Register a newly bound fragment (kon)."""
        self.n_fragments[t] += 1
        self.n_bp_total[t]  += size
        if donor_id >= 0:
            self.donor_n_bp_total[donor_id, t] += size
            self.n_bp_homologous[t]            += size
        else:
            self.n_bp_genome_wide[t]           += size

    def remove_fragment(self, t: int, donor_id: int, size: int) -> None:
        """Unregister a fragment (koff1 / reset / dloop-formation cleanup)."""
        self.n_fragments[t] -= 1
        self.n_bp_total[t]  -= size
        if donor_id >= 0:
            self.donor_n_bp_total[donor_id, t] -= size
            self.n_bp_homologous[t]            -= size
        else:
            self.n_bp_genome_wide[t]           -= size

    def add_bp(self, t: int, donor_id: int, delta: int) -> None:
        """Add `delta` bp to an existing fragment (extension)."""
        if delta <= 0:
            return
        self.n_bp_total[t] += delta
        if donor_id >= 0:
            self.donor_n_bp_total[donor_id, t] += delta
            self.n_bp_homologous[t]            += delta
        else:
            self.n_bp_genome_wide[t]           += delta

    def add_dloop(self, t: int, donor_id: int, size: int) -> None:
        """Record D-loop formation. Does NOT touch n_bp_homologous (legacy
        semantics: that field aggregates fragments only)."""
        self.n_bp_total[t] += size
        if donor_id >= 0:
            self.donor_n_bp_total[donor_id, t] += size
            self.donor_DLC[donor_id, t]        += size

    def remove_dloop(self, t: int, donor_id: int, size: int) -> None:
        """Record D-loop disruption (koff2 / reset). Symmetric to add_dloop."""
        self.n_bp_total[t] -= size
        if donor_id >= 0:
            self.donor_n_bp_total[donor_id, t] -= size
            self.donor_DLC[donor_id, t]        -= size

    def add_extended(self, t: int, donor_id: int, size: int) -> None:
        """Record a D-loop entering the EXTENDED state (kdext). DLE occupancy
        only -- DLC is untouched (the D-loop already counts there). `size` is the
        nascent hDNA length Ln so DLE and DLC share units (DLE <= DLC)."""
        if donor_id >= 0:
            self.donor_DLE[donor_id, t] += size

    def remove_extended(self, t: int, donor_id: int, size: int) -> None:
        """Record a D-loop leaving the EXTENDED state (koff3 reversal, commit,
        or reset). Symmetric to add_extended. Caller also calls remove_dloop
        when the D-loop is destroyed."""
        if donor_id >= 0:
            self.donor_DLE[donor_id, t] -= size

    def donor_name_of(self, donor_id: int) -> str:
        """Map donor_id back to its string name. Boundary helper for the
        JSON dloop records and recombination_donor field."""
        if donor_id < 0:
            return "H"
        return self.donors[donor_id]

    # ------------------------------------------------------------------
    # Summarize / I/O
    # ------------------------------------------------------------------

    def summarize(self) -> None:
        """Compute summary statistics and finalize trajectories.

        After this call, the per-step delta arrays are replaced in-place by
        their cumulative-and-cropped form, ready to be exported by
        save_traj_npz().
        """

        tp = self.timepoints
        mobility = self.mobility
        donors = self.donors
        cis_bins_id = np.asarray(self.cis_bins_id, dtype=int)

        #################
        # CUMSUM OF TRAJ
        #################

        cumu_n_bp_total       = np.cumsum(self.n_bp_total,       dtype=uint16)
        cumu_n_bp_genome_wide = np.cumsum(self.n_bp_genome_wide, dtype=uint16)
        cumu_n_bp_homologous  = np.cumsum(self.n_bp_homologous,  dtype=uint16)
        cumu_n_fragments      = np.cumsum(self.n_fragments,      dtype=uint16)

        # axis=1 cumsum per donor row
        if self.donor_n_bp_total.size > 0:
            cumu_donor_n_bp_total = np.cumsum(self.donor_n_bp_total, axis=1, dtype=uint16)
            cumu_donor_DLC        = np.cumsum(self.donor_DLC,        axis=1, dtype=uint16)
            cumu_donor_DLE        = np.cumsum(self.donor_DLE,        axis=1, dtype=uint16)
        else:
            cumu_donor_n_bp_total = self.donor_n_bp_total.astype(uint16, copy=False)
            cumu_donor_DLC        = self.donor_DLC.astype(uint16, copy=False)
            cumu_donor_DLE        = self.donor_DLE.astype(uint16, copy=False)

        def first_nonzero_idx(arr: NDArray) -> float | int:
            """Return first index where arr > 0, or +inf if none."""
            nz = np.flatnonzero(arr)
            return int(nz[0]) if nz.size > 0 else float("inf")

        #########
        # STATS #
        #########

        summary_stats: dict[str, Any] = {}

        # BASIC COUNTERS
        summary_stats.update(
            {
                "n_kon":    int(self.counter["n_kon"]),
                "n_koff1":  int(self.counter["n_koff1"]),
                "n_koff2":  int(self.counter["n_koff2"]),
                "n_kdloop": int(self.counter["n_kdloop"]),
                "n_kext":   int(self.counter["n_kext"]),
                "n_dext":   int(self.counter["n_dext"]),
                "n_koff3":  int(self.counter["n_koff3"]),
                "n_recomb": int(self.counter["n_recomb"]),
                "n_moves":   int(np.count_nonzero(np.diff(mobility))),
            }
        )

        # FIRST ASSOCIATION (GLOBAL)
        summary_stats["t_1st_association"] = first_nonzero_idx(cumu_n_bp_total)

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
        donors_t_1st_extension: dict[str, float] = {d: float("inf") for d in donors}

        # Invariant guards. dext() is the sole writer of t_extension and of the
        # terminal t_recombination: extension is 0..N per cell, recombination
        # is 0..1. Counted here in the single pass below, asserted after.
        n_ext_records = 0
        n_rec_records = 0

        # Cap for still-active D-loops: if recombination happened, close them
        # at the recombination event (the commit branch of dext() sets
        # t_recombination); otherwise close at the last timepoint.
        period_cap_t = self.t_recombination if self.t_recombination > 0 else tp

        for dloop in self.dloops.values():
            n_dloops += 1

            size = int(dloop["size"])
            t_creation = int(dloop["t_creation"])
            period = int(dloop["period"])
            t_ext = int(dloop.get("t_extension", -1))
            if t_ext >= 0:
                n_ext_records += 1
            if int(dloop.get("t_recombination", -1)) >= 0:
                n_rec_records += 1

            # If still active at end, close it at the cap timepoint.
            # Legacy semantics:
            #   - no recombination -> period = tp - t_creation
            #   - recombination at t_re -> period = t_re - t_creation + 1
            if period == -1:
                if period_cap_t == tp:
                    period = tp - t_creation
                else:
                    period = period_cap_t - t_creation + 1
                dloop["period"] = period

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
                if 0 <= t_ext < donors_t_1st_extension[d]:
                    donors_t_1st_extension[d] = t_ext

        # Invariants: extension 0..N per cell, recombination terminal (0..1).
        assert n_rec_records <= 1, (
            f"cell {self.id}: {n_rec_records} D-loops carry a recombination time"
        )
        assert n_ext_records == int(self.counter["n_dext"]), (
            f"cell {self.id}: n_dext={self.counter['n_dext']} "
            f"!= {n_ext_records} extended D-loop records"
        )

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
            summary_stats[f"{d}_t_1st_extension"] = donors_t_1st_extension[d]

        # Merge recombination stats
        summary_stats.update(recomb)

        #############################
        # OTHER DONOR-LEVEL METRICS #
        #############################

        for i, d in enumerate(donors):
            # Total associated bp on donor d: sum of raw per-step deltas.
            n_bp_total_d = int(self.donor_n_bp_total[i].sum())
            summary_stats[f"{d}_n_bp_total"] = n_bp_total_d

            # First time we associate on this donor (on the cumulative)
            summary_stats[f"{d}_t_1st_association"] = first_nonzero_idx(
                cumu_donor_n_bp_total[i]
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
        all_bins_contacts = self.bins_contacts_all.sum(axis=0)
        n_contacts = int(all_bins_contacts.sum())
        n_contacts_cis = int(all_bins_contacts[cis_bins_id].sum())
        n_contacts_trans = n_contacts - n_contacts_cis

        summary_stats["n_contacts"] = n_contacts
        summary_stats["n_contacts_cis"] = n_contacts_cis
        summary_stats["n_contacts_trans"] = n_contacts_trans

        # Final trajectories: zero after recombination (if it happened before the end).
        # Replace per-step deltas with cumulative-and-cropped form in place.
        def _finalize(cumu: NDArray) -> NDArray:
            if t_re < tp:
                v = cumu.copy()
                v[t_re + 1 :] = 0
                return v
            return cumu

        self.n_bp_total       = _finalize(cumu_n_bp_total)
        self.n_bp_genome_wide = _finalize(cumu_n_bp_genome_wide)
        self.n_bp_homologous  = _finalize(cumu_n_bp_homologous)
        self.n_fragments      = _finalize(cumu_n_fragments)

        if cumu_donor_n_bp_total.size > 0:
            if t_re < tp:
                cumu_donor_n_bp_total = cumu_donor_n_bp_total.copy()
                cumu_donor_n_bp_total[:, t_re + 1 :] = 0
                cumu_donor_DLC = cumu_donor_DLC.copy()
                cumu_donor_DLC[:, t_re + 1 :] = 0
                cumu_donor_DLE = cumu_donor_DLE.copy()
                cumu_donor_DLE[:, t_re + 1 :] = 0
        self.donor_n_bp_total = cumu_donor_n_bp_total
        self.donor_DLC        = cumu_donor_DLC
        self.donor_DLE        = cumu_donor_DLE

        self.mobility = mobility[:t_re]
        self.summary  = summary_stats

    def save_traj_npz(self, path: str) -> None:
        """
        Save ONLY numeric trajectories / matrices to NPZ under the legacy
        string-keyed layout — downstream consumers (aggregate.py, ecdf.py,
        plot helpers) rely on these exact keys.
        """
        args: dict[str, NDArray] = {
            "bins_contacts"            : self.bins_contacts_all,
            "bins_contacts_dloops_only": self.bins_contacts_dloops,
            "n_bp_total"               : self.n_bp_total,
            "n_bp_genome_wide"         : self.n_bp_genome_wide,
            "n_bp_homologous"          : self.n_bp_homologous,
            "n_fragments"              : self.n_fragments,
            "mobility"                 : self.mobility,
        }
        for i, d in enumerate(self.donors):
            args[f"{d}_n_bp_total"] = self.donor_n_bp_total[i]
            args[f"{d}_DLC"]        = self.donor_DLC[i]
            args[f"{d}_DLE"]        = self.donor_DLE[i]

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
