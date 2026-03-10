class Dloop(object):

    __slots__ = (
        'uid',
        'creation_time',
        'size',
        'start',
        'end',
        'roadblock',
        'donor_chr',
        'donor_strand',
        'donor_start',
        'donor_end',
        'donor_bin',
        'donor_name',
        'positions',
        'donor_positions'
    )

    def __init__(
            self,
            start: int          = 0,
            end: int            = 0,
            roadblock: str      = "",
            creation_time: int  = 0,
            donor_chr: int      = 0,
            donor_strand: int   = 0,
            donor_start: int    = 0,
            donor_end: int      = 0,
            donor_bin: int      = 0,
            donor_name: str     = "H",
    ):

        self.uid: int               = int(end) + creation_time
        self.creation_time: int     = creation_time
        self.size: int              = end - start + 1
        self.start: int             = start
        self.end: int               = end
        self.roadblock: str         = roadblock

        self.donor_chr: int         = donor_chr
        self.donor_strand: int      = donor_strand
        self.donor_start: int       = donor_start
        self.donor_end: int         = donor_end
        self.donor_bin: int         = donor_bin
        self.donor_name: str        = donor_name

        # We use range() instead of list(range()) — lazy, O(1) memory.
        # Callers that need a real list can call list(dloop.positions).
        # update_records uses this as a numpy index → numpy accepts range() directly.
        self.positions              = range(start, end + 1)
        self.donor_positions        = range(self.donor_start, self.donor_end + 1)

    @classmethod
    def default(cls) -> 'Dloop':
        return cls()

    def __repr__(self) -> str:
        return f"Dloop(uid={self.uid}, start={self.start}, end={self.end}, size={self.size}, roadblock={self.roadblock})"
