import numpy as np
import copy
from typing import Tuple

import src.simulation.utils.tools as tools
from simulation.classes.proteins import RAD51, RAD54
from simulation.classes.genome import Genome
from simulation.classes.filament import Filament
from src.simulation.classes.fragment import Fragment

"""
#####################################################################
#######               MICROHOMOLOGIES TETHERING               #######
#####################################################################
"""


def extension(rad51: RAD51,
              rad54: RAD54,
              filament: Filament,
              genome: Genome,
              mismatches: Tuple[int, int],
              pattern_size: int = 8) -> RAD51:
    """
    :param rad51: RAD51 object, contains information of formed fragments, bound microhomologies and NFP occupancies
    :param rad54: RAD54 object, contains information about the motor rad54 and paralogous rdh54, and formed dloops
    :param filament: Filament object, contains current filament identity, length, sequence, and microhomologies
    :param genome: Genome object, contains the yeast_genome sequences per chromosome
    :param mismatches: tuple(int, int), [0] number of maximum allowed mismatches per elongation / tethering
                            [1] number of consecutive mismatches allowed per elongation / tethering
    :param pattern_size: int, size of pattern at which the mismatches counter will be set to 0,
        generally equal the length of microhomologies
    :return: RAD51 object, with information about the newly extended fragment
    """

    mm_threshold = mismatches[0]
    max_consecutive_mm = mismatches[1]

    #   Deepcopy of rad51
    new_rad51 = rad51.deepcopy()
    #   Set a list with only extendable fragment, from the is_extendable function
    extendable = [f for f in rad51.fragments.values() if f.extendable == 'yes']
    #   if an extendable fragment becomes overlapped, it is basically removed from the list of fragments
    #   but cannot be removed of the extendable list because we are looping on this one.
    #   Thus, extendable list will contain the uid of fragment in extendable list that cannot not be extended anymore
    extendable_blacklist = []

    #   Get already zipped fragments list
    invaded_pos = rad54.get_invaded_nts()
    #   Set a list of all positions of rad/rdh54
    rad_and_rdh_pos = np.asarray(list(rad54.positions.keys()))
    #   If no fragment are extendable, just go back to the main, return a not modified rad51 object
    if len(extendable) == 0:
        return new_rad51

    for fragment in extendable:
        #   Check if the current fragment is not blacklisted because of overlapping
        if fragment.uid in extendable_blacklist:
            continue

        #   bds for Boundaries, i.e., start and stop, or min and max positions of the fragment that will be extended
        #   the min pos will be located on 5', if is either the nearest rad4 or the nearest rdh54.
        #   It is the same for the max position, located in 3' of the candidate fragment, rad54 or rdh54
        #   To sum up, our fragment will be confined between two rad54, or two rdh54, or between a rad54 and a rdh54
        bds = [
            tools.find_nearest(array=list(rad54.positions.keys()),
                               key=fragment.uid,
                               mode='lower'),
            tools.find_nearest(array=list(rad54.positions.keys()),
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
        #   Extend right side of the fragment
        #   counter the number of mismatches on left side
        mismatches_counter_right = 0
        consecutive_mm_counter_right = 0
        #   start extension after the last position on 3' end of current fragment
        fragment_pos_right = fragment.span[1]
        #   set the good extension position for the donor
        current_donor_pos_right = donor_pos + fragment.size
        #   Just another counter
        dummy_counter = 0
        #   the nature of the end of extension on right side of the fragment
        stop_right = ''
        while True:
            fragment_pos_right += 1
            current_donor_pos_right += 1
            dummy_counter += 1
            if fragment_pos_right >= bds[1]:
                #   If that end is a rad54 or rdh54 pos, then stop extension
                if bds[1] in rad_and_rdh_pos:
                    if rad54.positions[bds[1]] == 'RAD54':
                        stop_right = 'rad54'
                    elif rad54.positions[bds[1]] == 'RDH54':
                        stop_right = 'rdh54'
                #   Case we are at the very end of the filament
                elif bds[1] not in rad_and_rdh_pos:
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
                if bds[0] in rad_and_rdh_pos:
                    if rad54.positions[bds[0]] == 'RAD54':
                        stop_left = 'rad54'
                    elif rad54.positions[bds[0]] == 'RDH54':
                        stop_left = 'rdh54'
                elif bds[0] not in rad_and_rdh_pos:
                    stop_left = '0'
                break
            #   Case we encounter a zipped nucleotide
            if fragment_pos_left in invaded_pos:
                stop_left = 'zip'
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

        new_fragment.positions = np.append(new_positions_left[::-1], new_fragment.positions)
        new_fragment.donor_locations = np.append(donor_positions_left[::-1], new_fragment.donor_locations)
        new_fragment.mismatches_positions = np.append(mismatches_positions_left[::-1],
                                                      new_fragment.mismatches_positions)

        """
        #####################################################################
        #######           DEAL WITH OVERLAPPED FRAGMENTS              #######
        #####################################################################
        """

        new_rad51.fragments, extendable_blacklist = check_overlapped_fragments(current_fragment=new_fragment,
                                                                               rad51=new_rad51,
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
        discontinued = ['zip__rad54', 'rad54__zip', 'mm__zip', 'rdh54__zip']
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
        new_rad51.fragments[fragment.uid] = new_fragment

    return new_rad51


def check_overlapped_fragments(current_fragment: Fragment, 
                               rad51: RAD51,
                               extendable: list,
                               blacklist: list):

    fragments_to_check_overlapping = copy.copy(rad51.fragments)
    new_fragments_list = rad51.deepcopy().fragments
    for fragment_to_check in fragments_to_check_overlapping.values():
        if fragment_to_check.uid == current_fragment.uid:
            continue
        overlapped_pos = list(set(current_fragment.positions).intersection(fragment_to_check.positions))
        if len(overlapped_pos) > 0:
            for f_extend in extendable:
                if f_extend.uid == fragment_to_check:
                    blacklist.append(fragment_to_check.uid)

            if len(overlapped_pos) == fragment_to_check.size:
                del new_fragments_list[fragment_to_check.uid]

            else:
                pos_to_remove = np.where(np.isin(fragment_to_check.positions, overlapped_pos))[0]
                mm_to_remove = np.where(np.isin(fragment_to_check.mismatches_positions, overlapped_pos))[0]

                new_fragments_list[fragment_to_check.uid].positions = \
                    np.delete(new_fragments_list[fragment_to_check.uid].positions, pos_to_remove)

                new_fragments_list[fragment_to_check.uid].mismatches_positions = \
                    np.delete(new_fragments_list[fragment_to_check.uid].mismatches_positions, mm_to_remove)

                new_fragments_list[fragment_to_check.uid].donor_locations = \
                    np.delete(new_fragments_list[fragment_to_check.uid].donor_locations, pos_to_remove)

                new_fragments_list[fragment_to_check.uid].span = \
                    [new_fragments_list[fragment_to_check.uid].positions[0],
                     new_fragments_list[fragment_to_check.uid].positions[-1]]

                new_fragments_list[fragment_to_check.uid].size -= len(pos_to_remove)

    return new_fragments_list, blacklist
