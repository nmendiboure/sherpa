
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
        'donor_name',
        'positions',
        'mismatches',
        'donor_positions'
    )

    def __init__(self, uid: int = None, creation_time: int = None):

        self.uid: int                   = uid if uid is not None else 0
        self.creation_time: int         = creation_time if creation_time is not None else 0
        self.size: int                  = 0
        self.start: int                 = 0
        self.end: int                   = 0

        self.edge: str                  = ""

        self.donor_chr: int             = 0
        self.donor_strand: int          = 0
        self.donor_start: int           = 0
        self.donor_end: int             = 0
        self.donor_bin: int             = 0
        self.donor_name: str            = "H"

        self.positions: list[int]       = []
        self.mismatches: list[int]      = []
        self.donor_positions: list[int] = []

    @classmethod
    def default(cls) -> 'Fragment':
        return cls()
