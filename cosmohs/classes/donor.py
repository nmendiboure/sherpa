from typing import List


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
    sequence : str
        DNA sequence of the donor.
    description : str
        Description of the donor.
    """

    def __init__(
            self,
            name: str,
            chromosome: str,
            strand: str,
            positions: list,
            bins: list
    ):
        """
        Initialize a Donor object with the given parameters.

        Parameters
        ----------
        name : str
            Name of the donor.
        chromosome : str
            Chromosome the donor belongs to.
        strand : str
            DNA strand ('5to3' or '3to5') the donor is located on.
        positions : list of int
            List of chromosomal positions of the donor.
        bins : list of int
            List of bin numbers associated with the donor.
        """

        self.name: str = name
        self.chr: str = chromosome
        self.strand: str = strand
        self.positions: List[int] = positions
        self.bins: List[int] = bins
        self.sequence: str = ''
        self.description: str = ''
