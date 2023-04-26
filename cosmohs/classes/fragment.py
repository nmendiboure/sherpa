from typing import Tuple, List
from classes.genome import Genome


class Fragment(object):
    def __init__(self, sequence, uid):
        """
        :param sequence: str, sequence of the fragment
        :param uid: int, unique identifier of the fragment
        """
        #   A fragment is a section of the filament that has been bound to a DNA molecule, maybe a donor
        #   maybe not, somewhere in the genome.
        #   A microhomology is thus a fragment, and in fact the fragment uid will be the same as the microhomolgy uid
        #   Then a fragment is a microhomology that may have been extended / elongated (cf tethering), or not

        #   positions : list, contains all the position of the fragment on the filament
        #   span : list, contains the first and last position of the fragment on the filament
        #   mismatches_positions : list, among the position of the fragment, which ones, if there are, are
        #       heterologous, ie the corresponding nucleotide is not the same on filament than on the donor
        #   donor_locations : list, contains all the positions, strand and chromosome of the DNA molecule or donor
        #           with which the fragment is associated
        #   donor_bin : str, contains chromosomal bin regions where the fragment is associated with in the genome
        #   donor_type : str, says if the DNA molecule associated to our fragment is good enough to be considered
        #       as a potential donor, for recombination
        #   extendable : str, 'yes' or 'no' or 'nomore' generally, says if the fragment is extendable
        #       at both of its sequence (5' and 3'), cf is_extendable function in core
        #   invaded : str, 'yes' or 'no' generally, says if the fragment has been zipped, i.e., if a rad54 has formed
        #       a Dloop on this filament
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
        :param genome: Genome, genome of the donor
        :return: tuple, contains chromosome number, chromosome dna sequence, strand sense, position of match
            and bin of match
        """

        #   Allow to split a string like 'chr5_5to3_56003' into 'chr5' + '5to3' + '56003' + 'chr5_50000_60000'
        #   And get the sequence of the host chromosome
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
