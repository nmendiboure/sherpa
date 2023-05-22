from typing import List

import classes.genome as gnm
import utils.tools as tl


class Donor(object):
    """
    A class representing a donor sequence in the genome.

    Attributes
    ----------
    name : str
        Name of the donor.
    chr : str
        Chromosome the donor belongs to.
    strand : str
        DNA strand ('5to3' or '3to5') the donor is located on.
    positions : list of int
        List of chromosomal positions of the donor.
    bins : list of int
        List of bin numbers associated with the donor.

    """

    def __init__(
            self,
            name: str,
            genome: gnm.Genome,
            chromosome: str,
            strand: str,
            positions: list,
            bin_size: list
    ):

        self.name: str = name
        self.chr: str = chromosome
        self.strand: str = strand
        self.positions: List[int] = positions

        bins = [positions[0] // bin_size * bin_size, positions[-1] // bin_size * bin_size]
        if strand == "3to5":
            bins = [
                tl.reverse_chr_bin_and_pos(
                    genome.chr_lengths[chromosome],
                    current_bin=bins[0],
                    current_bin_pos=positions[-1] - bins[0],
                    bin_size=bin_size)[0],
                tl.reverse_chr_bin_and_pos(
                    genome.chr_lengths[chromosome],
                    current_bin=bins[0],
                    current_bin_pos=positions[0] - bins[0],
                    bin_size=bin_size)[0],
                ]

        self.bins: List[str] = list(map(lambda x: f"{chromosome}_{x}_{x+bin_size}", bins))
