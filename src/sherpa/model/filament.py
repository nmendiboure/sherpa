"""The filament: the resected 3' ssDNA tail, coated by Rad51."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Filament:
    """The same for every cell of a run. What happens to it in one cell is in engine/."""
    name: str
    sequence: str            # 5' -> 3', in lower case: the DSB is at the end
    ksize: int               # length of the k-mers it pairs with
    dsb_bin_id: int          # the Hi-C bin of the DSB

    @property
    def size(self) -> int:
        return len(self.sequence)
