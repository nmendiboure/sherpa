from enum import IntEnum


class EdgeReason(IntEnum):
    """Why a fragment's 3' extension stopped, or NONE if no stop is recorded.

    Replaces the previous `edge: str | int` union — the int variant encoded
    an obstacle position, the string variant a structural reason. They are
    now disjoint fields on Fragment (edge_reason + edge_position), so the
    type discrimination via isinstance() is gone from the hot path.
    """
    NONE         = 0   # no recorded stop, or cleared after the obstacle moved
    OBSTACLE     = 1   # blocked by another fragment at `edge_position` (transient:
                       # the block may clear if that fragment dissociates)
    RAD54        = 2   # blocked by a rad54 footprint -> ready to form a D-loop
    RDH54        = 3   # blocked by an rdh54 footprint
    DONOR_END    = 4   # ran out of donor sequence
    FILAMENT_END = 5   # ran off the 3' end of the filament
    MISMATCH     = 6   # hit a mismatch too close to the previous one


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
        'donor_bin_key',
        'mismatches',
        'is_homologous',
        # Processive-extension fractional nt accumulator. Updated each step
        # by Filament.extend_all_processively: nt_added = floor(acc + r_ext*dt),
        # then acc keeps the fractional remainder. Decouples mean velocity
        # from the choice of dt.
        'ext_acc',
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

        self.donor_bin_key: str     = "-:-"
        self.is_homologous: bool    = False

        self.mismatches: list[int]  = []
        # Processive extension: fractional nt carried over to the next step.
        self.ext_acc: float         = 0.0

    # ------------------------------------------------------------------
    # Computed position views — O(1), zero memory
    # ------------------------------------------------------------------

    @property
    def positions(self) -> range:
        """Contiguous filament positions occupied by this fragment."""
        return range(self.start, self.end + 1)

    @property
    def donor_positions(self) -> range:
        """Contiguous donor-sequence positions paired with this fragment."""
        return range(self.donor_start, self.donor_end + 1)

    @classmethod
    def default(cls) -> 'Fragment':
        return cls()
