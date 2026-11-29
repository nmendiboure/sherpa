class Dloop(object):
    """
    A D-loop on the filament.

    `positions` and `donor_positions` are read-only properties derived from the
    stored boundary scalars (`start`/`end` and `donor_start`/`donor_end`).
    They return `range` objects, which:
      - cost O(1) time and zero memory to create,
      - support O(1) indexing (`[0]`, `[-1]`),
      - are accepted directly by numpy as fancy indices (no intermediate array).
    """

    __slots__ = (
        'uid',
        'creation_time',
        'size',
        'start',
        'end',
        'roadblock',
        'n_mismatches',
        'donor_chr',
        'donor_strand',
        'donor_start',
        'donor_end',
        'donor_bin',
        'donor_bin_idx',
        'donor_id',
        'is_homologous',
        # Per-step fate probabilities, set once by Filament._set_fate_probs:
        # u < p_off -> koff2, p_off <= u < p_any -> kdext.
        'p_off',
        'p_any',
        # Extension steps already passed (e.g. PCNA loaded), 0..n_dext-1.
        # Lost with the joint if it reverses (koff2).
        'dext_step',
    )

    def __init__(
            self,
            start: int          = 0,
            end: int            = 0,
            roadblock: str      = "",
            n_mismatches: int   = 0,
            creation_time: int  = 0,
            donor_chr: int      = 0,
            donor_strand: int   = 0,
            donor_start: int    = 0,
            donor_end: int      = 0,
            donor_bin: int      = 0,
            donor_bin_idx: int  = -1,
            donor_id: int       = -1,
    ):

        self.uid: int               = int(end) + creation_time
        self.creation_time: int     = creation_time
        self.size: int              = end - start + 1
        self.start: int             = start
        self.end: int               = end
        self.roadblock: str         = roadblock
        # Tolerated (interspersed) mismatches inside the heteroduplex span; each
        # one raises koff2 (see Filament._set_fate_probs).
        self.n_mismatches: int      = int(n_mismatches)

        self.donor_chr: int         = donor_chr
        self.donor_strand: int      = donor_strand
        self.donor_start: int       = donor_start
        self.donor_end: int         = donor_end
        self.donor_bin: int         = donor_bin
        # donor_id: -1 = heterologous "H", >= 0 = index into Tracker.donors.
        self.donor_id: int          = donor_id

        self.donor_bin_idx: int     = donor_bin_idx
        self.is_homologous: bool    = donor_id >= 0

        self.p_off: float           = 0.0
        self.p_any: float           = 0.0
        self.dext_step: int         = 0

    # ------------------------------------------------------------------
    # Computed position views — O(1), zero memory
    # ------------------------------------------------------------------

    # DEPRECATED: called nowhere, to be removed in the next version.
    @property
    def positions(self) -> range:
        """Contiguous filament positions occupied by this D-loop."""
        return range(self.start, self.end + 1)

    # DEPRECATED: called nowhere, to be removed in the next version.
    @property
    def donor_positions(self) -> range:
        """Contiguous donor-sequence positions paired with this D-loop."""
        return range(self.donor_start, self.donor_end + 1)

    # ------------------------------------------------------------------

    # DEPRECATED: called nowhere, to be removed in the next version.
    @classmethod
    def default(cls) -> 'Dloop':
        return cls()

    def __repr__(self) -> str:
        return (
            f"Dloop(uid={self.uid}, start={self.start}, end={self.end}, "
            f"size={self.size}, roadblock={self.roadblock})"
        )