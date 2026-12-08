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
        # Tolerated mismatches inside the fragment (feeds koff1's matched length).
        'n_mismatches',
        'is_ontarget',
        # The permanent 3' wall, fixed once by Filament._set_wall: last position
        # reachable (-1 until set), why it stops there, and the tolerated
        # mismatches up to it (ascending) so n_mismatches follows the real end.
        'wall_end',
        'wall_reason',
        'mismatch_pos',
        # Per-step fate probabilities, read from Filament._frag_fate_table at
        # each change of matched length: u < p_off -> koff1,
        # p_off <= u < p_any -> kdloop (p_any == p_off below l_commit).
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
        # donor_id: -1 = off-target "H", >= 0 = on-target, index into Tracker.donors.
        self.donor_id: int          = -1

        self.is_ontarget: bool    = False

        # Tolerated (interspersed) mismatches inside [start, end].
        self.n_mismatches: int      = 0
        self.wall_end: int          = -1
        self.wall_reason: EdgeReason = EdgeReason.NONE
        self.mismatch_pos: list[int] = []

        self.p_off: float           = 0.0
        self.p_any: float           = 0.0
