import numpy as np
import copy
import utils.tools as tools
from classes.rad51 import OccupancyRAD51
from classes.rad54 import OccupancyRAD54
from classes.genome import Genome
from classes.filament import Filament
from classes.fragment import Fragment


""""
#####################################################################
#######              EXTENDABLE MICROHOMOLOGIES               #######
#####################################################################
"""


def pre_extension(
        rad51: OccupancyRAD51,
        filament: Filament,
        genome: Genome,
        mismatches_threshold: int,
        extendable_size: int
):

    """
        Check the extendability of newly bound fragments/microhomologies based on their homology with the genome.

        Parameters
        ----------
        rad51 : OccupancyRAD51 object
            Contains information about formed fragments, bound microhomologies, and NFP occupancies.
        filament : Filament object
            Contains current filament identity, length, sequence, and microhomologies.
        genome : Genome object
            Contains the yeast_genome sequences per chromosome.
        mismatches_threshold : int
            Maximum number of mismatches allowed for the extendable fragment.
        extendable_size : int
            Number of nucleotides to check homology at both sides of each bound fragment or microhomology.

        Notes
        -----
        For each fragment that is bound to the filament, this function checks if the fragment
        has already been classified as extendable or not. If a fragment is not extendable,
        it means that the fragment has too many mismatches during tethering.
        A Fragment is a part of the invading filament that shares homology with a DNA molecule somewhere in the genome
        and is bound to it. A microhomology is a type of fragment that can be extended
        or not depending on the quality of its donor.
    """

    for fragment in rad51.fragments.values():
        if fragment.extendable == 'yes' or fragment.extendable == 'nomore':
            continue
        if fragment.invaded == 'yes' or fragment.donor_type == 'potential':
            continue

        #   split fragment's attribute donor_location in multiple variables
        #   for instance : 'chr5_5to3_12123' -> 'chr5', '5to3', '12123', 'chr5_10000_20000'
        donor_chr_id, donor_chr_seq, donor_direction, donor_pos, donor_bin = \
            fragment.get_donor_information(genome=genome)

        #   Check first if the right side of the fragment is extendable
        mismatches_counter_right = 0
        fragment_pos_right = fragment.span[1]
        current_donor_pos_right = donor_pos + fragment.size
        nb_pos_counter = 0
        while True:
            fragment_pos_right += 1
            current_donor_pos_right += 1
            nb_pos_counter += 1
            #   Stop checking after reaching the wanted extendable size
            if nb_pos_counter > extendable_size:
                break
            #   Stop checking if we exceed the length of the filament (simply no more nts to check with)
            if fragment_pos_right >= filament.length:
                break
            #   Idem but for the donor, stop checking if we have exceeded the donor chromosome sequence length
            if current_donor_pos_right >= len(donor_chr_seq):
                break
            f = filament.sequence[fragment_pos_right]
            d = donor_chr_seq[current_donor_pos_right]
            if f != d:
                mismatches_counter_right += 1
                if mismatches_counter_right > mismatches_threshold:
                    break
        if mismatches_counter_right > mismatches_threshold:
            continue

        #   If the number of mismatches for the right side is below the threshold
        #   then check also the left side of the fragment
        mismatches_counter_left = 0
        fragment_pos_left = fragment.span[0]
        current_donor_pos_left = donor_pos
        nb_pos_counter = 0
        while True:
            fragment_pos_left -= 1
            current_donor_pos_left -= 1
            nb_pos_counter += 1
            if nb_pos_counter > extendable_size:
                break
            #   Stop checking if we are below the first position (generally 0) of the filament
            if fragment_pos_left == -1:
                break
            #   Idem but for the donor chromosome sequence, stop checking if we are below the first position
            if current_donor_pos_left == -1:
                break
            f = filament.sequence[fragment_pos_left]
            d = donor_chr_seq[current_donor_pos_left]
            if f != d:
                mismatches_counter_left += 1
                if mismatches_counter_left > mismatches_threshold:
                    break
        if mismatches_counter_left > mismatches_threshold:
            continue

        #   Finally if the fragment is extendable at both side, it will become 'extendable' (self attribute)
        rad51.fragments[fragment.uid].extendable = 'yes'


"""
#####################################################################
#######               MICROHOMOLOGIES TETHERING               #######
#####################################################################
"""


def zippering(
        rad51: OccupancyRAD51,
        rad54: OccupancyRAD54,
        filament: Filament,
        genome: Genome,
        cutoff_mm: int,
        consec_mm: int,
        pattern_size: int = 8
):
    """
    Extends extendable fragments in the given RAD51 object using information from
    RAD54 and the provided genome sequence. Only fragments that are not overlapped
    by another bound fragment or microhomology and are considered extendable based
    on their donor quality and number of mismatches allowed for elongation are
    considered. The extension is performed in both the 5' and 3' direction.

    Parameters
    ----------
    rad51 : OccupancyRAD51 Object
        Contains information about bound fragments, bound microhomologies,
        and NFP occupancies
    rad54 : OccupancyRAD54 Object
        Contains information about the motor RAD54 and paralogous RDH54,
        and the formed D-loops
    filament : Filament Object
        Contains object containing information about the current filament identity, length,
        sequence, and microhomologies
    genome : Genome Object
        Contains object containing the yeast genome sequences per chromosome
    cutoff_mm : int
        The maximum number of mismatches allowed for elongation/tethering of a fragment
    consec_mm : int
        The maximum number of consecutive mismatches allowed for elongation/tethering of a fragment
    pattern_size : int, optional
        The size of pattern at which the mismatches counter will be set to 0, generally equal
        to the length of microhomologies

    Returns
    -------
    None
        The function modifies the input RAD51 object in place by extending the appropriate
        fragments.

    Notes
    -----
    - The extendable fragments are determined using the `is_extendable` function.
    - A fragment is a part of the invading filament that shares homology with a DNA molecule
      somewhere in the genome and which is bound to it.
    - A microhomology is a fragment, and a fragment can be extended or not according to the quality
      of its donor.

    """

    mm_threshold = cutoff_mm
    max_consecutive_mm = consec_mm

    #   Set a list with only extendable fragment, from the is_extendable function
    extendable = [f for f in rad51.fragments.values() if f.extendable == 'yes']
    #   If no fragment are extendable, just go back to the main, return a not modified rad51 object
    if len(extendable) == 0:
        return

    #   if an extendable fragment becomes overlapped, it is basically removed from the list of fragments
    #   but cannot be removed of the extendable list because we are looping on this one.
    #   Thus, extendable list will contain the uid of fragment in extendable list that cannot not be extended anymore
    extendable_blacklist = []

    #   Get already zipped fragments list
    invaded_pos = rad54.get_invaded_nts()
    #   Set a list of all positions of rad/rdh54
    rad_and_rdh_pos_first = rad54.positions[:, 0]
    rad_and_rdh_pos_last = rad54.positions[:, -1]
    for fragment in extendable:
        #   Check if the current fragment is not blacklisted because of overlapping
        if fragment.uid in extendable_blacklist:
            continue

        #   bds for Boundaries, i.e., start and stop, or min and max positions of the fragment that will be extended
        #   the min pos will be located on 5', if is either the nearest rad4 or the nearest rdh54.
        #   It is the same for the max position, located in 3' of the candidate fragment, rad54 or rdh54
        #   To sum up, our fragment will be confined between two rad54, or two rdh54, or between a rad54 and a rdh54
        bds = [
            tools.find_nearest(array=rad_and_rdh_pos_last,
                               key=fragment.uid,
                               mode='lower'),
            tools.find_nearest(array=rad_and_rdh_pos_last,
                               key=fragment.uid,
                               mode='upper',
                               maxi=filament.length - 1)
        ]
        #   Deep copy of the current candidate fragment
        new_fragment = fragment.deepcopy()
        #   split fragment's attribute donor_location in multiple variables
        #   for instance : 'chr5_5to3_12123' -> 'chr5', '5to3', '12123', 'chr5_10000_20000'
        donor_chr_id, donor_chr_seq, donor_direction, donor_pos, donor_bin = \
            fragment.get_donor_information(genome=genome)

        #   Initialize a dict to store overlapped fragments
        #   When a fragment is going to be extended, during its elongation, it may overlap another fragment or
        #   microhomology in place. Thus, we need to store the positions and the uid of all fragment that may have
        #   been overlapped or entirely replace by others.

        """
        #####################################################################
        #######          Extend right side of the fragment            #######
        #####################################################################
        """

        if fragment.uid == 473:
            pass
        #   Extend right side of the fragment
        #   counter the number of mismatches on left side
        mismatches_counter_right = 0
        consecutive_mm_counter_right = 0
        #   start extension after the last position on 3' end of current fragment
        fragment_pos_right = fragment.span[1]
        #   set the good extension position for the donor
        current_donor_pos_right = donor_pos + fragment.size - 1
        #   Just another counter
        dummy_counter = 0
        #   the nature of the end of extension on right side of the fragment
        stop_right = ''
        while True:
            fragment_pos_right += 1
            current_donor_pos_right += 1
            dummy_counter += 1
            if fragment_pos_right > bds[1]:
                #   If that end is a rad54 or rdh54 pos, then stop extension
                if bds[1] in rad_and_rdh_pos_last:
                    if rad54.uid[bds[1]] == 'RAD54':
                        stop_right = 'rad54'
                    elif rad54.uid[bds[1]] == 'RDH54':
                        stop_right = 'rdh54'
                #   Case we are at the very end of the filament
                elif bds[1] not in rad_and_rdh_pos_last:
                    stop_right = 'filament_end'
                break
            #   Case we encounter a zipped nucleotide
            if fragment_pos_right in invaded_pos:
                stop_right = 'zip'
                break
            #   Stop extension if we have reached the end of donor's chromosome sequence
            if current_donor_pos_right >= len(donor_chr_seq):
                stop_right = 'donor_end'
                break

            if dummy_counter % pattern_size == 0:
                mismatches_counter_right = 0
            f = filament.sequence[fragment_pos_right]
            d = donor_chr_seq[current_donor_pos_right]
            #   Compare nucleotide-wise
            if f != d:
                mismatches_counter_right += 1
                consecutive_mm_counter_right += 1
                #   Break extension if too much mismatches of right side
                if mismatches_counter_right > mm_threshold:
                    stop_right = 'mm'
                    break
                elif consecutive_mm_counter_right >= max_consecutive_mm:
                    stop_right = 'mm'
                    break
                else:
                    new_fragment.mismatches_positions = np.append(new_fragment.mismatches_positions, fragment_pos_right)
            else:
                consecutive_mm_counter_right = 0
            new_fragment.sequence += f
            new_fragment.size += 1
            new_fragment.span[1] = fragment_pos_right
            new_fragment.positions = np.append(new_fragment.positions, fragment_pos_right)
            donor_locations_right = donor_chr_id + '_' + donor_direction + '_' + str(current_donor_pos_right)
            new_fragment.donor_locations = np.append(new_fragment.donor_locations, donor_locations_right)

        """
        #####################################################################
        #######          Extend left side of the fragment             #######
        #####################################################################
        """
        #   Mismatches counter for the left side
        mismatches_counter_left = 0
        consecutive_mm_counter_left = 0
        #   Start the extension from the first position of the current fragment, and go toward 5' direction
        fragment_pos_left = fragment.span[0]
        #   Initialize intermediate np.array to stored growing left extension for the fragment on the filament
        new_positions_left = np.array([], dtype=int)
        #   Set the first position of the donor
        current_donor_pos_left = donor_pos
        #   Initialize intermediate np.array to stored growing left extension but for the donor
        donor_positions_left = np.array([], dtype=int)
        #   Initialize intermediate np.array to stored mismatches for left extension
        mismatches_positions_left = np.array([], dtype=int)
        #   Just another counter
        dummy_counter = 0
        #   the nature of the end of extension on left side of the fragment
        stop_left = ''
        while True:
            fragment_pos_left -= 1
            current_donor_pos_left -= 1
            dummy_counter += 1
            if fragment_pos_left <= bds[0]:
                if bds[0] in rad_and_rdh_pos_last:
                    if rad54.uid[bds[0]] == 'RAD54':
                        stop_left = 'rad54'
                    elif rad54.uid[bds[0]] == 'RDH54':
                        stop_left = 'rdh54'
                elif bds[0] not in rad_and_rdh_pos_last:
                    stop_left = '0'
                break
            #   Stop if we exceed the pos 0 of the donor
            if current_donor_pos_left <= -1:
                stop_left = 'donor_0'
                break

            if dummy_counter % pattern_size == 0:
                mismatches_counter_left = 0
            f = filament.sequence[fragment_pos_left]
            d = donor_chr_seq[current_donor_pos_left]
            #   Comparison seq of donor with seq of filament
            if f != d:
                mismatches_counter_left += 1
                consecutive_mm_counter_left += 1
                #   Stop if too high number of mm
                if mismatches_counter_left > mm_threshold:
                    stop_left = 'mm'
                    break
                elif consecutive_mm_counter_left >= max_consecutive_mm:
                    stop_left = 'mm'
                    break
                else:
                    mismatches_positions_left = np.append(mismatches_positions_left, fragment_pos_left)
            else:
                consecutive_mm_counter_left = 0
            new_fragment.sequence = f + new_fragment.sequence
            new_fragment.size += 1
            new_fragment.span[0] = fragment_pos_left
            new_positions_left = np.append(new_positions_left, fragment_pos_left)
            donor_locations_left = donor_chr_id + '_' + donor_direction + '_' + str(current_donor_pos_left)
            donor_positions_left = np.append(donor_positions_left, donor_locations_left)

        new_fragment.positions = np.append(
            new_positions_left[::-1], new_fragment.positions)
        new_fragment.donor_locations = np.append(
            donor_positions_left[::-1], new_fragment.donor_locations)
        new_fragment.mismatches_positions = np.append(
            mismatches_positions_left[::-1], new_fragment.mismatches_positions)

        """
        #####################################################################
        #######           DEAL WITH OVERLAPPED FRAGMENTS              #######
        #####################################################################
        """

        check_overlapped_fragments(
            current_fragment=new_fragment,
            rad51=rad51,
            extendable=extendable,
            blacklist=extendable_blacklist)

        """
        #####################################################################
        #######      DETERMINE THE NATURE OF THE NEW FRAGMENT       #######
        #####################################################################
        """

        #   Now look if our extended fragment is :
        #       1) 'dispersed' : none of its extremities reach a boundaries (rad54/rdh54)
        #       2) 'partial' : the fragment succeed to be extended until at least its 3' extremity,
        #           moreover this one is a rad54. Thus, the rad54 on 3' will translocate toward the last
        #           mismatch at 5' side, so a partial dloop donor
        #       3) 'potential' : the fragment has been extended between a rad54 on 3' side and a rad54 or a rdh54 on 5'
        #                side. The donor has thus a good potential to be the unique template to mend dsb.

        potentials = ['0__rad54', 'rad54__rad54', 'rdh54__rad54']
        partials = ['mm__rad54', 'donor_0__rad54']
        discontinued = ['rad54__zip', 'mm__zip', 'rdh54__zip']
        fragment_ends = stop_left + '__' + stop_right
        if fragment_ends in potentials:
            donor_type = 'potential'
        elif fragment_ends in partials:
            donor_type = 'partial'
        else:
            donor_type = 'dispersed'

        if fragment_ends in discontinued:
            new_fragment.extendable = 'yes'
        else:
            new_fragment.extendable = 'nomore'
        new_fragment.ends_type = fragment_ends
        new_fragment.donor_type = donor_type
        rad51.fragments[fragment.uid] = new_fragment


def check_overlapped_fragments(
        current_fragment: Fragment,
        rad51: OccupancyRAD51,
        extendable: list,
        blacklist: list
):

    """
    Parameters
    ----------
    current_fragment : Fragment
        The current fragment being extended.
    rad51 : OccupancyRAD51
        Contains information about formed fragments, bound microhomologies, and NFP occupancies.
    extendable : list
        A list of fragments that are currently extendable.
    blacklist : list
        A list of UIDs of fragments that have been replaced.

    Returns
    -------
    None

    Notes
    -----
    This function checks for overlaps between the `current_fragment` and all previously formed fragments
    in `rad51.fragments`. If an overlap is detected, the relevant attributes of the overlapping fragment(s) are updated.
    Specifically, if an overlapping fragment is completely overlapped by the `current_fragment`, it is deleted from
    the `rad51.fragments` dictionary. Otherwise, the overlapping positions and mismatches are removed from the
    fragment's attributes, and the fragment's `span` and `size` attributes are updated accordingly.

    Additionally, if the overlapping fragment is in the `extendable` list, it is added to the `blacklist` list to
    prevent it from being extended in the future.

    """

    fragments_to_check_overlapping = rad51.fragments
    all_fragments_list = copy.copy(rad51.fragments)
    for fragment_to_check in fragments_to_check_overlapping.values():
        if fragment_to_check.uid == current_fragment.uid:
            continue
        overlapped_pos = list(set(current_fragment.positions).intersection(fragment_to_check.positions))
        if len(overlapped_pos) > 0:
            for f_extend in extendable:
                if f_extend.uid == fragment_to_check.uid:
                    blacklist.append(fragment_to_check.uid)

            if len(overlapped_pos) == fragment_to_check.size:
                del all_fragments_list[fragment_to_check.uid]

            else:
                pos_to_remove = np.where(np.isin(fragment_to_check.positions, overlapped_pos))[0]
                mm_to_remove = np.where(np.isin(fragment_to_check.mismatches_positions, overlapped_pos))[0]

                all_fragments_list[fragment_to_check.uid].positions = \
                    np.delete(all_fragments_list[fragment_to_check.uid].positions, pos_to_remove)

                all_fragments_list[fragment_to_check.uid].mismatches_positions = \
                    np.delete(all_fragments_list[fragment_to_check.uid].mismatches_positions, mm_to_remove)

                all_fragments_list[fragment_to_check.uid].donor_locations = \
                    np.delete(all_fragments_list[fragment_to_check.uid].donor_locations, pos_to_remove)

                all_fragments_list[fragment_to_check.uid].span = \
                    [all_fragments_list[fragment_to_check.uid].positions[0],
                     all_fragments_list[fragment_to_check.uid].positions[-1]]

                all_fragments_list[fragment_to_check.uid].size -= len(pos_to_remove)
