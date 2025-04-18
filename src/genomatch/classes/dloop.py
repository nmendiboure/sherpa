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
            start: int = 0,
            end: int = 0,
            roadblock: str = "",
            creation_time: int = 0,
            d_chr: int = 0,
            d_strand: int = 0,
            d_end: int = 0,
            d_bin: int = 0,
            d_name: str = "H"
    ):

        self.uid: int = int(end) + creation_time
        self.creation_time: int = creation_time
        self.size: int = end - start + 1
        self.start: int = start
        self.end: int = end
        self.roadblock: str = roadblock

        self.donor_chr: int = d_chr
        self.donor_strand: int = d_strand
        self.donor_start: int = d_end - self.size + 1
        self.donor_end: int = d_end
        self.donor_bin: int = d_bin
        self.donor_name: str = d_name

        self.positions: list[int] = list(range(start, end + 1))
        self.donor_positions: list[int] = list(range(self.donor_start, self.donor_end + 1))

    @classmethod
    def default(cls) -> 'Dloop':
        return cls()

    def __repr__(self) -> str:
        return f"Dloop(uid={self.uid}, start={self.start}, end={self.end}, size={self.size}, roadblock={self.roadblock})"
