
class Fragment:
    def __init__(self, uid: int = None, sequence: str = "", creation_time: int = None):

        self.uid: int = uid if uid is not None else 0
        self.creation_time: int = creation_time if creation_time is not None else 0
        self.size: int = 0
        self.start: int = 0
        self.end: int = 0
        self.state: str = ""

        self.sequence: str = sequence
        self.edge5prime: str = ""
        self.edge3prime: str = ""

        self.donor_chr: int = 0
        self.donor_strand: int = 0
        self.donor_start: int = 0
        self.donor_end: int = 0
        self.donor_bin: int = 0

        self.positions: list[int] = []
        self.mismatches: set[int] = set()
        self.donor_positions: list[int] = []

    @classmethod
    def default(cls) -> 'Fragment':
        return cls()

    def add_mismatches(self, mismatch: int) -> None:
        self.mismatches.add(mismatch)
