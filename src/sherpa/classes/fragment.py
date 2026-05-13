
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
        'edge',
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
    )

    def __init__(self, uid: int = None, creation_time: int = None):

        self.uid: int               = uid if uid is not None else 0
        self.creation_time: int     = creation_time if creation_time is not None else 0
        self.size: int              = 0
        self.start: int             = 0
        self.end: int               = 0

        self.edge: str | int        = ""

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
