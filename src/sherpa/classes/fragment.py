from enum import IntEnum


class EdgeReason(IntEnum):
    """Why a fragment's 3' extension stopped, or NONE if no stop is recorded."""
    NONE         = 0   # no recorded stop, or cleared after the obstacle moved
    OBSTACLE     = 1   # blocked by another fragment at `edge_position` (transient:
                       # the block may clear if that fragment dissociates)
    DONOR_END    = 2   # ran out of donor sequence
    FILAMENT_END = 3   # ran off the 3' end of the filament
    MISMATCH     = 4   # hit a mismatch too close to the previous one
    RDH54        = 5   # hit a Rdh54 of the cell's map (rdh54_blocks_elongation)


class Fragment:
    """
    A class representing a fragment associated on the filament with a specific genomic region
    """
    __slots__ = (
        'uid',
        'creation_time',
        'size',
        'start',
        'end',
        'edge_reason',
        'edge_position',
        'donor_chr',
        'donor_strand',
        'donor_start',
        'donor_end',
        'donor_bin',
        'donor_bin_idx',
        'donor_id',
        # Tolerated mismatches are summarised by a count + the last position only
        # (the mm_gap rule and koff1 never need the full list of positions).
        'n_mismatches',
        'last_mismatch',
        'is_homologous',
        # Processive-extension fractional nt accumulator. Updated each step
        # by Filament.extend_all_processively: nt_added = floor(acc + r_ext*dt),
        # then acc keeps the fractional remainder. Decouples mean velocity
        # from the choice of dt.
        'ext_acc',
        # Per-step fate probabilities, read from Filament._frag_fate_table at
        # each change of matched length: u < p_off -> koff1,
        # p_off <= u < p_any -> kdloop (p_any == p_off below l_min).
        'p_off',
        'p_any',
    )

    def __init__(self, uid: int = None, creation_time: int = None):

        self.uid: int               = uid if uid is not None else 0
        self.creation_time: int     = creation_time if creation_time is not None else 0
        self.size: int              = 0
        self.start: int             = 0
        self.end: int               = 0

        # edge_reason categorises why the 3' extension stopped; edge_position
        # is the filament position of the blocking fragment when reason is
        # OBSTACLE, and -1 (sentinel) otherwise.
        self.edge_reason: EdgeReason = EdgeReason.NONE
        self.edge_position: int      = -1

        self.donor_chr: int         = 0
        self.donor_strand: int      = 0
        self.donor_start: int       = 0
        self.donor_end: int         = 0
        self.donor_bin: int         = 0
        self.donor_bin_idx: int     = -1
        # donor_id: -1 = heterologous "H", >= 0 = index into Tracker.donors.
        self.donor_id: int          = -1

        self.is_homologous: bool    = False

        # Tolerated (interspersed) mismatches: count + most-recent position. The
        # count feeds koff1's matched length; last_mismatch enforces the mm_gap
        # rule during extension. last_mismatch is -1 (sentinel) while count == 0.
        self.n_mismatches: int      = 0
        self.last_mismatch: int     = -1
        # Processive extension: fractional nt carried over to the next step.
        self.ext_acc: float         = 0.0

        self.p_off: float           = 0.0
        self.p_any: float           = 0.0

    # ------------------------------------------------------------------
    # Computed position views — O(1), zero memory
    # ------------------------------------------------------------------

    # DEPRECATED: called nowhere, to be removed in the next version.
    @property
    def positions(self) -> range:
        """Contiguous filament positions occupied by this fragment."""
        return range(self.start, self.end + 1)

    # DEPRECATED: called nowhere, to be removed in the next version.
    @property
    def donor_positions(self) -> range:
        """Contiguous donor-sequence positions paired with this fragment."""
        return range(self.donor_start, self.donor_end + 1)

    # DEPRECATED: called nowhere, to be removed in the next version.
    @classmethod
    def default(cls) -> 'Fragment':
        return cls()
