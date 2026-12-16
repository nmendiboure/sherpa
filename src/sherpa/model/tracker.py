"""Tracker class
"""

from __future__ import annotations

import json
import zipfile
from typing import Any

import numpy as np
from numpy import int16, uint8, uint16
from numpy.typing import NDArray


def savez_fast(path: str, **arrays) -> None:
    """np.savez_compressed at zlib level 1 instead of 6: the same .npz, read by
    np.load as before, written twice as fast for a file a quarter larger. For
    the per-cell records, written once per cell and usually deleted after
    aggregation, where level 6 cost ~5 % of a cell."""
    if not path.endswith(".npz"):
        path += ".npz"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1,
                         allowZip64=True) as zf:
        for key, value in arrays.items():
            with zf.open(key + ".npy", "w", force_zip64=True) as fh:
                np.lib.format.write_array(fh, np.asanyarray(value), allow_pickle=False)


class Tracker(object):
    """Tracker class.

    Storage layout (per-step deltas during the hot loop, plain Python lists:
    a scalar += on a list costs ~6x less than on an ndarray, and they take
    ~1e7 of them per run):
      - n_bp_total, n_bp_offtarget, n_bp_ontarget, n_fragments : [tp]
      - donor_n_bp_total, donor_DLC                                 : [n_donors][tp]

    After summarize() these attributes are replaced with their int16 deltas
    cumsum'd / cropped into uint16 ndarrays, and save_traj_npz exports them under their legacy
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
        "intra_bins_id",
        "dsb_bin_id",
        "counter",
        "mobility",
        # Hot-path scalar trajectories (1-D, length tp).
        "n_bp_total",
        "n_bp_offtarget",
        "n_bp_ontarget",
        "n_fragments",
        # Hot-path per-donor trajectories (2-D, (n_donors, tp)).
        "donor_n_bp_total",
        "donor_DLC",
        # Per-capture contact heatmaps.
        "bins_contacts_all",
        "bins_contacts_dloops",
        # D-loop event records (kept dict-shaped during the hot loop for O(1)
        # uid lookup/mutation; exported columnar by save_dloops_npz, sparse).
        "dloops",
        # First extension in the cell (yield, fidelity and the first-passage
        # times all read it), every extension as
        # (t, donor_id), and the step at which the search stopped (-1: never).
        "t_1st_dext",
        "donor_1st_dext",
        "extensions",
        "t_stop",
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
            intra_bins_id=[],
            dsb_bin_id=-1,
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
        intra_bins_id: list[int],
        dsb_bin_id: int,
    ) -> None:

        self.id: int                = cell_id
        self.filament_name: str     = fil_name
        self.filament_size: int     = fil_size
        self.timepoints: int        = tp
        self.capture_every: int     = capture
        self.bins: list[str]        = bins
        self.donors: list[str]      = donors
        # donor_to_idx is the inverse map; -1 (off-target "H") is NOT stored
        # here on purpose — callers branch on `donor_id >= 0` instead.
        self.donor_to_idx: dict[str, int] = {d: i for i, d in enumerate(donors)}
        self.intra_bins_id: list[int] = intra_bins_id
        self.dsb_bin_id: int          = dsb_bin_id

        # Per-event counters. Each mirrors a kinetic process:
        #   n_kon    -- k-mer association            (k_on)
        #   n_koff1  -- fragment dissociation        (k_off1)
        #   n_kdloop -- nascent D-loop formation     (k_dloop)
        #   n_koff2  -- nascent D-loop reversal      (k_off2, l_ref, l_half)
        #   n_kclip  -- 3' flap clipped on an internal D-loop (k_clip)
        #   n_kext   -- elongations (jumps to the wall) that added >= 1 nt
        #   n_kdext  -- D-loop extensions (kdext); several per cell until k_stop
        self.counter: dict[str, int] = {
            "n_kon"    : 0,
            "n_koff1"  : 0,
            "n_kdloop" : 0,
            "n_koff2"  : 0,
            "n_kclip"  : 0,
            "n_kext"   : 0,
            "n_kdext"  : 0,
        }

        for d in donors:
            self.counter[f"{d}_n_dloops"] = 0

        self.mobility: NDArray[uint16] = np.zeros(tp, dtype=uint16)

        ### TRAJECTORIES (raw per-step deltas; replaced by cumsums in summarize)
        self.n_bp_total      : list[int] = [0] * tp
        self.n_bp_offtarget: list[int] = [0] * tp
        self.n_bp_ontarget : list[int] = [0] * tp
        self.n_fragments     : list[int] = [0] * tp

        n_donors = len(donors)
        self.donor_n_bp_total: list[list[int]] = [[0] * tp for _ in range(n_donors)]
        self.donor_DLC       : list[list[int]] = [[0] * tp for _ in range(n_donors)]

        ### CONTACTS HEATMAPS
        self.bins_contacts_all   : NDArray = np.zeros((tp // capture, len(bins)), dtype=uint16)
        self.bins_contacts_dloops: NDArray = np.zeros((tp // capture, len(bins)), dtype=uint16)

        self.dloops: dict[int, dict[str, Any]] = {}

        ### EXTENSIONS
        self.t_1st_dext: int            = -1
        self.donor_1st_dext: str        = ""
        self.extensions: list[tuple[int, int]] = []
        self.t_stop: int                = -1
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
            self.donor_n_bp_total[donor_id][t] += size
            self.n_bp_ontarget[t]            += size
        else:
            self.n_bp_offtarget[t]           += size

    def remove_fragment(self, t: int, donor_id: int, size: int) -> None:
        """Unregister a fragment (koff1 / reset / dloop-formation cleanup)."""
        self.n_fragments[t] -= 1
        self.n_bp_total[t]  -= size
        if donor_id >= 0:
            self.donor_n_bp_total[donor_id][t] -= size
            self.n_bp_ontarget[t]            -= size
        else:
            self.n_bp_offtarget[t]           -= size

    def add_bp(self, t: int, donor_id: int, delta: int) -> None:
        """Add `delta` bp to an existing fragment (extension)."""
        if delta <= 0:
            return
        self.n_bp_total[t] += delta
        if donor_id >= 0:
            self.donor_n_bp_total[donor_id][t] += delta
            self.n_bp_ontarget[t]            += delta
        else:
            self.n_bp_offtarget[t]           += delta

    def add_dloop(self, t: int, donor_id: int, size: int) -> None:
        """Record D-loop formation. Does NOT touch n_bp_ontarget (legacy
        semantics: that field aggregates fragments only)."""
        self.n_bp_total[t] += size
        if donor_id >= 0:
            self.donor_n_bp_total[donor_id][t] += size
            self.donor_DLC[donor_id][t]        += size

    def remove_dloop(self, t: int, donor_id: int, size: int) -> None:
        """Record D-loop disruption (koff2 / reset). Symmetric to add_dloop."""
        self.n_bp_total[t] -= size
        if donor_id >= 0:
            self.donor_n_bp_total[donor_id][t] -= size
            self.donor_DLC[donor_id][t]        -= size

    def donor_name_of(self, donor_id: int) -> str:
        """Map donor_id back to its string name. Boundary helper for the
        JSON dloop records and donor_1st_dext field."""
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
        intra_bins_id = np.asarray(self.intra_bins_id, dtype=int)

        #################
        # CUMSUM OF TRAJ
        #################

        # Back to the int16 deltas of the ndarray layout: same cumsum, and an
        # out-of-range delta now raises instead of wrapping silently.
        n_donors = len(donors)
        delta_donor_n_bp_total = np.array(self.donor_n_bp_total, dtype=int16).reshape(n_donors, tp)
        delta_donor_DLC        = np.array(self.donor_DLC,        dtype=int16).reshape(n_donors, tp)

        cumu_n_bp_total       = np.cumsum(np.array(self.n_bp_total,       dtype=int16), dtype=uint16)
        cumu_n_bp_offtarget = np.cumsum(np.array(self.n_bp_offtarget, dtype=int16), dtype=uint16)
        cumu_n_bp_ontarget  = np.cumsum(np.array(self.n_bp_ontarget,  dtype=int16), dtype=uint16)
        cumu_n_fragments      = np.cumsum(np.array(self.n_fragments,      dtype=int16), dtype=uint16)

        # axis=1 cumsum per donor row
        if delta_donor_n_bp_total.size > 0:
            cumu_donor_n_bp_total = np.cumsum(delta_donor_n_bp_total, axis=1, dtype=uint16)
            cumu_donor_DLC        = np.cumsum(delta_donor_DLC,        axis=1, dtype=uint16)
        else:
            cumu_donor_n_bp_total = delta_donor_n_bp_total.astype(uint16, copy=False)
            cumu_donor_DLC        = delta_donor_DLC.astype(uint16, copy=False)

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
                "n_kclip":  int(self.counter["n_kclip"]),
                "n_kdloop": int(self.counter["n_kdloop"]),
                "n_kext":   int(self.counter["n_kext"]),
                "n_kdext":  int(self.counter["n_kdext"]),
                "n_moves":   int(np.count_nonzero(np.diff(mobility))),
            }
        )

        # FIRST ASSOCIATION (GLOBAL)
        summary_stats["t_1st_association"] = first_nonzero_idx(cumu_n_bp_total)

        # FIRST D-LOOP EXTENSION
        if self.t_1st_dext != -1:
            t_1st_dext      = self.t_1st_dext
            donor_1st_dext  = self.donor_1st_dext
        else:
            # no extension in this cell
            t_1st_dext      = ""
            donor_1st_dext  = ""

        # Global fields: first extension, and when the search stopped
        dext: dict[str, int | float | str] = {
            "t_1st_dext"        : t_1st_dext,
            "donor_1st_dext"    : donor_1st_dext,
            "t_stop"            : self.t_stop if self.t_stop != -1 else "",
        }

        # Per-donor FIRST extension on that donor, inf if none: its ECDF over
        # the cells is the DLE, the fraction of broken molecules extended on
        # the donor (Piazza 2019). ALWAYS define the keys.
        donor_n_ext = [0] * len(donors)
        donor_t_1st_ext = [float("inf")] * len(donors)
        for t_ext, donor_id in self.extensions:
            if donor_id >= 0:
                donor_n_ext[donor_id] += 1
                if t_ext < donor_t_1st_ext[donor_id]:
                    donor_t_1st_ext[donor_id] = t_ext
        for i, d in enumerate(donors):
            dext[f"{d}_t_1st_dext"] = donor_t_1st_ext[i]
            dext[f"{d}_n_kdext"]    = donor_n_ext[i]

        ########################
        # DLOOP-LEVEL STATISTICS
        ########################

        # Global dloop counters and accumulators
        n_dloops = 0
        n_ontarget_dloops = 0
        n_offtarget_dloops = 0

        sum_dloop_size = 0
        sum_ontarget_size = 0
        sum_offtarget_size = 0

        sum_dloop_stay = 0

        t_1st_dloop = float("inf")
        t_1st_ontarget_dloop = float("inf")
        t_1st_offtarget_dloop = float("inf")

        # Donor-specific accumulators
        donors_n_dloops: dict[str, int] = {d: 0 for d in donors}
        donors_sum_size: dict[str, int] = {d: 0 for d in donors}
        donors_t_1st_dloop: dict[str, float] = {d: float("inf") for d in donors}

        # Invariant guard: every extension leaves exactly one extended D-loop
        # record; dext() writes both. Counted in the single pass below.
        n_dext_records = 0

        # Cap for still-active D-loops: if the search stopped, close them at
        # the stop; otherwise close at the last timepoint.
        period_cap_t = self.t_stop if self.t_stop > 0 else tp

        for dloop in self.dloops.values():
            n_dloops += 1

            size = int(dloop["size"])
            t_creation = int(dloop["t_creation"])
            period = int(dloop["period"])
            if int(dloop.get("t_dext", -1)) >= 0:
                n_dext_records += 1

            # If still active at end, close it at the cap timepoint.
            # Legacy semantics:
            #   - search never stopped -> period = tp - t_creation
            #   - search stopped at t_re -> period = t_re - t_creation + 1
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
                # Off-target
                n_offtarget_dloops += 1
                sum_offtarget_size += size
                if t_creation < t_1st_offtarget_dloop:
                    t_1st_offtarget_dloop = t_creation
            else:
                # On-target: donor name in dloop_type
                n_ontarget_dloops += 1
                sum_ontarget_size += size
                if t_creation < t_1st_ontarget_dloop:
                    t_1st_ontarget_dloop = t_creation

                d = dloop_type
                # donor-specific stats
                donors_n_dloops[d] += 1
                donors_sum_size[d] += size
                if t_creation < donors_t_1st_dloop[d]:
                    donors_t_1st_dloop[d] = t_creation

        assert n_dext_records == len(self.extensions), (
            f"cell {self.id}: {n_dext_records} extended D-loop records for "
            f"{len(self.extensions)} extensions"
        )

        # Aggregate global dloop counts
        summary_stats["n_dloops"] = n_dloops
        summary_stats["n_ontarget_dloops"] = n_ontarget_dloops
        summary_stats["n_offtarget_dloops"] = n_offtarget_dloops

        # Average stay time
        if n_dloops > 0:
            avg_dloop_stay = sum_dloop_stay // n_dloops
        else:
            avg_dloop_stay = 0

        summary_stats["t_1st_dloop"] = t_1st_dloop
        summary_stats["t_1st_ontarget_dloop"] = t_1st_ontarget_dloop
        summary_stats["t_1st_offtarget_dloop"] = t_1st_offtarget_dloop
        summary_stats["avg_dloop_stay"] = int(avg_dloop_stay)

        # Average sizes (global)
        if n_dloops > 0:
            summary_stats["avg_dloop_size"] = int(sum_dloop_size // n_dloops)
        else:
            summary_stats["avg_dloop_size"] = 0

        if n_ontarget_dloops > 0:
            summary_stats["avg_ontarget_dloop_size"] = int(
                sum_ontarget_size // n_ontarget_dloops
            )
        else:
            summary_stats["avg_ontarget_dloop_size"] = 0

        if n_offtarget_dloops > 0:
            summary_stats["avg_offtarget_dloop_size"] = int(
                sum_offtarget_size // n_offtarget_dloops
            )
        else:
            summary_stats["avg_offtarget_dloop_size"] = 0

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

        # Merge the extension stats
        summary_stats.update(dext)

        #############################
        # OTHER DONOR-LEVEL METRICS #
        #############################

        for i, d in enumerate(donors):
            # Total associated bp on donor d: sum of raw per-step deltas.
            n_bp_total_d = int(delta_donor_n_bp_total[i].sum())
            summary_stats[f"{d}_n_bp_total"] = n_bp_total_d

            # First time we associate on this donor (on the cumulative)
            summary_stats[f"{d}_t_1st_association"] = first_nonzero_idx(
                cumu_donor_n_bp_total[i]
            )

        ####################
        # PROCESSING TRAJS #
        ####################

        # The cell ends where the search stopped: crop the trajectories there
        t_re = tp
        if self.t_stop > 0:
            t_re = self.t_stop

        # Two different splits, on purpose. n_time_at_dsb is the telegraph
        # occupancy (the confinement state); n_time_intra is chromosomal, the
        # sshic convention. The first identifies k_jump1/k_jump2, the second is
        # what the data measures.
        mobility_cut    = mobility[:t_re]
        is_intra        = np.isin(mobility_cut, intra_bins_id)
        n_time_intra    = int(is_intra.sum())
        n_time_inter    = int(is_intra.size - n_time_intra)
        n_time_at_dsb   = int((mobility_cut == self.dsb_bin_id).sum())

        summary_stats["n_time_intra"] = n_time_intra
        summary_stats["n_time_inter"] = n_time_inter
        summary_stats["n_time_at_dsb"] = n_time_at_dsb

        # Contact stats
        all_bins_contacts = self.bins_contacts_all.sum(axis=0)
        n_contacts = int(all_bins_contacts.sum())
        n_contacts_intra = int(all_bins_contacts[intra_bins_id].sum())
        n_contacts_inter = n_contacts - n_contacts_intra

        summary_stats["n_contacts"] = n_contacts
        summary_stats["n_contacts_intra"] = n_contacts_intra
        summary_stats["n_contacts_inter"] = n_contacts_inter

        # Final trajectories: zero after the search stopped (if before the end).
        # Replace per-step deltas with cumulative-and-cropped form in place.
        def _finalize(cumu: NDArray) -> NDArray:
            if t_re < tp:
                v = cumu.copy()
                v[t_re + 1 :] = 0
                return v
            return cumu

        self.n_bp_total       = _finalize(cumu_n_bp_total)
        self.n_bp_offtarget = _finalize(cumu_n_bp_offtarget)
        self.n_bp_ontarget  = _finalize(cumu_n_bp_ontarget)
        self.n_fragments      = _finalize(cumu_n_fragments)

        if cumu_donor_n_bp_total.size > 0:
            if t_re < tp:
                cumu_donor_n_bp_total = cumu_donor_n_bp_total.copy()
                cumu_donor_n_bp_total[:, t_re + 1 :] = 0
                cumu_donor_DLC = cumu_donor_DLC.copy()
                cumu_donor_DLC[:, t_re + 1 :] = 0
        self.donor_n_bp_total = cumu_donor_n_bp_total
        self.donor_DLC        = cumu_donor_DLC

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
            "n_bp_offtarget"         : self.n_bp_offtarget,
            "n_bp_ontarget"          : self.n_bp_ontarget,
            "n_fragments"              : self.n_fragments,
            "mobility"                 : self.mobility,
        }
        for i, d in enumerate(self.donors):
            args[f"{d}_n_bp_total"] = self.donor_n_bp_total[i]
            args[f"{d}_DLC"]        = self.donor_DLC[i]

        savez_fast(path, **args)


    def save_stats_json(self, path: str) -> None:
        """
        Save the summary to JSON (human readable, fast enough, no zlib).
        D-loop events are saved separately by `save_dloops_npz` -- for
        dloop-heavy cells (permissive l_commit/k_dloop corners can
        produce tens of thousands of events per cell) a dict-of-dicts JSON
        export repeats every field name per record and dwarfs the summary.

        - summary: already a dict with ints/floats/strings/inf/""
        """
        payload = {"summary": self.summary}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    # Columnar (struct-of-arrays) fields for one D-loop event record. Order is
    # arbitrary but fixed, used only to drive dloops_to_arrays()'s loop.
    _DLOOP_INT_FIELDS = (
        "t_microhomology", "t_creation", "t_disruption", "t_dext",
        "t_clip", "time_to_dloop", "period", "size", "n_mismatches", "tail_3p",
        "chr", "strand", "bin",
    )

    def dloops_to_arrays(self) -> dict[str, NDArray]:
        """Columnar view of `self.dloops` (dict[uid -> dict], written during
        the hot loop by Filament), ready for `np.savez_compressed`. Call after
        `summarize()`, which resolves the `period == -1` "still active at cell
        end" sentinel into a real value for every D-loop.

        Same fields as the legacy JSON "dloops" export, just struct-of-arrays
        instead of array-of-structs: no per-record repetition of the ~11 field
        names, and it compresses like the rest of the numeric trajectories.
        """
        n = len(self.dloops)
        arrays: dict[str, NDArray] = {
            k: np.empty(n, dtype=np.int32) for k in self._DLOOP_INT_FIELDS
        }
        types = np.empty(n, dtype="U16")
        for i, d in enumerate(self.dloops.values()):
            for k in self._DLOOP_INT_FIELDS:
                arrays[k][i] = d[k]
            types[i] = d["type"]
        arrays["type"] = types
        return arrays

    def save_dloops_npz(self, path: str) -> None:
        """Save the D-loop event table in columnar form, compressed by
        `savez_fast` -- see `dloops_to_arrays`."""
        savez_fast(path, **self.dloops_to_arrays())


class Occupancy(object):
    """Occupancy class of the filament"""

    def __init__(self, n_tp: int, capture: int, flt_size: int, flt_name: str):
        self._n_timepoints: int  = n_tp
        self._capture_every: int = capture
        self._filament_size: int = flt_size
        self._filament_name: str = flt_name

        self.mat: NDArray[uint8] = np.zeros((n_tp // capture, flt_size), dtype=uint8)

    @property
    def n_timepoints(self) -> int:
        return self._n_timepoints

    @property
    def capture_every(self) -> int:
        return self._capture_every

    def save(self, c_id: int, path: str) -> None:
        """ " Save the occupancy matrix"""

        matrix = {
            "occupancy": self.mat,
            "filament_size": np.array([self._filament_size]),
            "filament_name": np.array([self._filament_name]),
            "cell_id": np.array([c_id]),
            "timepoints": np.array([self._n_timepoints]),
            "capture_every": np.array([self._capture_every]),
        }
        savez_fast(path, **matrix)
