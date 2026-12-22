"""The donors: the regions of the genome the filament is homologous to."""

from typing import NamedTuple

from sherpa.model.genome import Genome


class Donor(NamedTuple):
    """One donor: the nt [start, end] of a strand. Fixed for the whole run.

    The simulation never handles this object: every (site, locus) pair already carries the `id`
    of the donor it lies in, -1 if none (PairTable.bind_donors).
    """
    id: int                  # its rank in the yaml
    name: str
    chr: int
    strand: int
    start: int               # on its own strand
    end: int
    bins: list[int]          # start of the Hi-C bins that hold its two ends
    bins_str: list[str]      # the same bins, as "<chr>:<start>"


def make_donor(id: int, conf: dict, genome: Genome, ksize: int) -> Donor:
    """A donor from its entry in the yaml: name, chr, strand, start, end."""
    chr_, strand, start, end = conf["chr"], conf["strand"], conf["start"], conf["end"]

    # The Hi-C bins are numbered along strand 0: mirror the k-mers of strand 1.
    ends = [start, end]
    if strand == 1:
        ends = [genome.chr_sizes[chr_] - pos - ksize for pos in ends]

    # dict.fromkeys: one bin only if both ends share it, order kept
    bins = list(dict.fromkeys(pos // genome.binsize * genome.binsize for pos in ends))
    return Donor(id=id, name=conf["name"], chr=chr_, strand=strand, start=start, end=end,
                 bins=bins, bins_str=[f"{chr_}:{b}" for b in bins])
