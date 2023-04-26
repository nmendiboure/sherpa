from typing import Tuple, List
from classes.genome import Genome


class Fragment(object):
    """
    A class representing a fragment section of a filament bound to a DNA molecule in the genome.

    Attributes
    ----------
    sequence : str
        Sequence of the fragment.
    uid : int
        Unique identifier of the fragment.
    size : int
        Length of the sequence.
    positions : List[int]
        List containing all the positions of the fragment on the filament.
    span : List[int]
        List containing the first and last position of the fragment on the filament.
    mismatches_positions : List[int]
        List of positions in the fragment where the corresponding nucleotide
        is not the same on the filament as on the donor.
    donor_locations : List[str]
        List containing all the positions, strands,
        and chromosomes of the DNA molecule or donor with which the fragment is associated.
    creation_time : int
        Creation time of the fragment.
    donor_bin : str
        Chromosomal bin regions where the fragment is associated with in the genome.
    donor_type : str
        Indicates if the DNA molecule associated with the fragment is
        considered as a potential donor for recombination.
    ends_type : str
        Type of ends of the fragment.
    extendable : str
        Indicates if the fragment is extendable at both ends of its sequence ('yes', 'no', or 'nomore').
    invaded : str
        Indicates if the fragment has been zipped, i.e.,
        if a RAD54 has formed a D-loop on this filament ('yes' or 'no').

    Methods
    -------
    __init__(sequence: str, uid: int)
        Initialize a new Fragment object.
    deepcopy() -> Fragment
        Create a deep copy of the current Fragment object.
    get_donor_information(genome: Genome) -> Tuple
        Get donor information for the current fragment.
    """

    def __init__(self, sequence, uid):
        """
        Initialize a new Fragment object.

        Parameters
        ----------
        sequence : str
            Sequence of the fragment.
        uid : int
            Unique identifier of the fragment.
        """

        self.sequence = sequence
        self.uid = uid
        self.size = len(self.sequence)
        self.positions: List[int] = []
        self.span: List[int] = []
        self.mismatches_positions: List[int] = []
        self.donor_locations: List[str] = []
        self.creation_time = 0
        self.donor_bin = 'null'
        self.donor_type = 'null'
        self.ends_type = 'null'
        self.extendable = 'no'
        self.invaded = 'no'

    def deepcopy(self):
        """
        Create a deep copy of the current Fragment object.

        Returns
        -------
        Fragment
            A new Fragment object with the same attributes as the current object.
        """
        copy_object = Fragment(sequence=self.sequence, uid=self.uid)
        copy_object.size = self.size
        copy_object.positions = [pos for pos in self.positions]
        copy_object.span = [span for span in self.span]
        copy_object.mismatches_positions = [mm for mm in self.mismatches_positions]
        copy_object.donor_locations = [donor_loc for donor_loc in self.donor_locations]
        copy_object.creation_time = self.creation_time
        copy_object.donor_bin = self.donor_bin
        copy_object.donor_type = self.donor_type
        copy_object.ends_type = self.ends_type
        copy_object.extendable = self.extendable
        copy_object.invaded = self.invaded
        return copy_object

    def get_donor_information(self, genome: Genome) -> Tuple:
        """
        Get donor information for the current fragment.

        Parameters
        ----------
        genome : Genome
            Genome of the donor.

        Returns
        -------
        tuple
            Tuple containing chromosome number, chromosome DNA sequence, strand sense,
            position of match, and bin of match.

        Notes
        ______
            Allow to split a string like 'chr5_5to3_56003' into 'chr5' + '5to3' + '56003' + 'chr5_50000_60000'
            And get the sequence of the host chromosome
        """

        donor_location = self.donor_locations
        donor_bin = self.donor_bin
        donor_chr_id, donor_direction, donor_pos = donor_location[0].split('_')
        donor_pos = int(donor_pos)
        donor_chr_seq = ''
        if donor_direction == '5to3':
            donor_chr_seq = genome.chr_sequences[donor_chr_id][0]
        elif donor_direction == '3to5':
            donor_chr_seq = genome.chr_sequences[donor_chr_id][1]
        return donor_chr_id, donor_chr_seq, donor_direction, donor_pos, donor_bin
