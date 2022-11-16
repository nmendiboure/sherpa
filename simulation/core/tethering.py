import numpy as np
import pickle

from simulation.proteins import RAD51, RAD54
from simulation.genome import Filament, Genome
from utils.tools import find_nearest

"""
#####################################################################
#######               MICROHOMOLOGIES TETHERING               #######
#####################################################################
"""


def tethering(rad51: RAD51,
              rad54: RAD54,
              filament: Filament,
              genome: Genome,
              mismatches_threshold: int | float,
              pattern_size: int = 8) -> RAD51:
    """
    :param rad51: RAD51 object, contains information of formed fragments, bound microhomologies and NFP occupancies
    :param rad54: RAD54 object, contains information about the motor rad54 and paralogous rdh54, and formed dloops
    :param filament: Filament object, contains current filament identity, length, sequence, and microhomologies
    :param genome: Genome object, contains the yeast_genome sequences per chromosome
    :param mismatches_threshold: int, the maximum number of mismatches allowed for the extendable fragment
    :param pattern_size: int, size of pattern at which the mismatches counter will be set to 0,
        generally equal the length of microhomologies
    :return: RAD51 object, with information about the newly extended fragment
    """

    #   Deepcopy of rad51
    new_rad51 = pickle.loads(pickle.dumps(rad51))
    #   Set a list with only extendable fragment, from the is_extendable function
    extendable = [f for f in rad51.fragments.values() if f.extendable == 'yes']
    #   Set a list of all positions of rad/rdh54
    rad_and_rdh_pos = np.asarray(list(rad54.positions.keys()))
    #   If no fragment are extendable, just go back to the main, return a not modified rad51 object
    if len(extendable) == 0:
        return new_rad51
    #  Make a random permutation of all the fragments so that they will be extended in a random order
    if len(extendable) > 1:
        extendable = np.random.permutation(extendable)
    for fragment in extendable:
        #   bds for Boundaries, i.e., start and stop, or min and max positions of the fragment that will be extended
        #   the min pos will be located on 5', if is either the nearest rad4 or the nearest rdh54.
        #   It is the same for the max position, located in 3' of the candidate fragment, rad54 or rdh54
        #   To sum up, our fragment will be confined between two rad54, or two rdh54, or between a rad54 and a rdh54
        bds = [
            find_nearest(array=list(rad54.positions.keys()),
                         key=fragment.uid,
                         mode='lower'),
            find_nearest(array=list(rad54.positions.keys()),
                         key=fragment.uid,
                         mode='upper',
                         maxi=len(rad51.positions) - 1)
        ]
        #   Deep copy of the current candidate fragment
        new_fragment = pickle.loads(pickle.dumps(fragment))
        #   split fragment's attribute donor_location in multiple variables
        #   for instance : 'chr5_5to3_12123' -> 'chr5', '5to3', '12123', 'chr5_10000_20000'
        donor_chr_id, donor_chr_seq, donor_direction, donor_pos, donor_bin = \
            fragment.get_donor_information(genome=genome)

        #   Initialize a dict to store overlapped fragments
        #   When a fragment is going to be extended, during its elongation, it may overlap another fragment or
        #   microhomology in place. Thus, we need to store the positions and the uid of all fragment that may have
        #   been overlapped or entirely replace by others.
        overlapped_fragments = {}

        #   Extend right side of the fragment
        #   counter the number of mismatches on left side
        mismatches_counter_right = 0
        #   start extension after the last position on 3' end of current fragment
        fragment_pos_right = fragment.span[1]
        #   set the good extension position for the donor
        current_donor_pos_right = donor_pos + fragment.size
        #   Just another counter
        dummy_counter = 0
        while True:
            fragment_pos_right += 1
            current_donor_pos_right += 1
            dummy_counter += 1
            #   Case we are at the very end of the filament
            #   If that end is a rad54 pos, then stop extension
            if bds[1] == filament.length-1 and bds[1] in rad_and_rdh_pos:
                if fragment_pos_right >= bds[1]:
                    break
            #   If that end isn't a rad54/rdh54 positions, stop anyway
            elif bds[1] == filament.length-1 and bds[1] not in rad_and_rdh_pos:
                if fragment_pos_right >= filament.length:
                    break
            #   Stop extension if we have reached 3' limit, i.e., a rad54 or a rdh54
            if fragment_pos_right >= bds[1]:
                break
            #   Stop extension if we have reached the last possible of donor's chromosome sequence
            if current_donor_pos_right >= len(donor_chr_seq):
                break
            #   Stop extension the extended fragment encounters another extended fragment
            #   that is a potential or a partial donor.
            #   Otherwise, if it s a dispersed fragment or microhomology, simply overlap it
            if rad51.donor_type[fragment_pos_right] not in ['null', 'dispersed']:
                break
            if dummy_counter % pattern_size == 0:
                mismatches_counter_right = 0
            f = filament.sequence[fragment_pos_right]
            d = donor_chr_seq[current_donor_pos_right]
            #   Compare nucleotide-wise
            if f != d:
                mismatches_counter_right += 1
                #   Break extension if too much mismatches of right side
                if mismatches_counter_right > mismatches_threshold:
                    break
                else:
                    new_fragment.mismatches_positions = np.append(new_fragment.mismatches_positions, fragment_pos_right)
            new_fragment.sequence += f
            new_fragment.size += 1
            new_fragment.span[1] = fragment_pos_right
            new_fragment.positions = np.append(new_fragment.positions, fragment_pos_right)
            new_fragment.donor_locations = np.append(new_fragment.donor_locations,
                                                     donor_chr_id + '_' + donor_direction + '_' + str(
                                                         current_donor_pos_right))
            #   If latest right nucleotide extension overwrite an existing fragment nucleotide
            #   Catch the uid of fragment that have been overlapped by current one, and stored its positions
            bound_uid = new_rad51.bound_uid[fragment_pos_right]
            if bound_uid != -1:
                if bound_uid in list(overlapped_fragments.keys()):
                    overlapped_fragments[bound_uid].append(fragment_pos_right)
                else:
                    overlapped_fragments[bound_uid] = [fragment_pos_right]

        #   Extend left side of the fragment
        #   Mismatches counter for the left side
        mismatches_counter_left = 0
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
        while True:
            fragment_pos_left -= 1
            current_donor_pos_left -= 1
            dummy_counter += 1
            #   Stop extension if we exceed the limit in 5'
            if bds[0] != 0 and fragment_pos_left <= bds[0]:
                break
            #   Stop if we reached the pos 0 and that this pos is in fact a rad54/rdh54
            elif bds[0] == 0 and 0 in rad_and_rdh_pos:
                if fragment_pos_left <= bds[0]:
                    break
            #   Stop anyway if we exceed the pos 0 of the filament
            elif bds[0] == 0 and 0 not in rad_and_rdh_pos:
                if fragment_pos_left <= -1:
                    break
            #   Stop if we exceed the pos 0 of the donor
            if current_donor_pos_left <= -1:
                break
            #   Stop if the extended fragment encounters another extended fragment that is classified as potential
            #   or partial according to the donor it is bound to.
            #   Otherwise, overlap it.
            if rad51.donor_type[fragment_pos_left] not in ['null', 'dispersed']:
                break
            if dummy_counter % pattern_size == 0:
                mismatches_counter_left = 0
            f = filament.sequence[fragment_pos_left]
            d = donor_chr_seq[current_donor_pos_left]
            #   Comparison seq of donor with seq of filament
            if f != d:
                mismatches_counter_left += 1
                #   Stop if too high number of mm
                if mismatches_counter_left > mismatches_threshold:
                    break
                else:
                    mismatches_positions_left = np.append(mismatches_positions_left, fragment_pos_left)
            new_fragment.sequence = f + new_fragment.sequence
            new_fragment.size += 1
            new_fragment.span[0] = fragment_pos_left
            new_positions_left = np.append(new_positions_left, fragment_pos_left)
            donor_positions_left = np.append(donor_positions_left,
                                             donor_chr_id + '_' + donor_direction + '_' + str(current_donor_pos_left))

            #   Case of overlaps
            bound_uid = new_rad51.bound_uid[fragment_pos_left]
            if bound_uid != -1:
                if bound_uid in list(overlapped_fragments.keys()):
                    overlapped_fragments[bound_uid].append(fragment_pos_left)
                else:
                    overlapped_fragments[bound_uid] = [fragment_pos_left]

        #   If the mismatches counter in left and mismatches counter in right are above threshold,
        #   the fragment become un-extendable forever, so 'nomore'
        if mismatches_counter_left > mismatches_threshold and mismatches_counter_right > mismatches_threshold:
            new_fragment.extendable = 'nomore'

        #   Keep up to date all fragment that may hab=ve been overlapped, partially or entirely .
        for op in overlapped_fragments.keys():
            op_pos = overlapped_fragments[op]
            pos_to_remove = np.where(np.isin(new_rad51.fragments[op].positions, op_pos))[0]
            mm_to_remove = np.where(np.isin(new_rad51.fragments[op].mismatches_positions, op_pos))[0]
            #   Change fragment object attributes
            #   If entirely overlapped, just remove it from fragment list in rad51 object
            if len(pos_to_remove) == new_rad51.fragments[op].size:
                del new_rad51.fragments[op]

            else:
                #   Else remove overlapped positions, change size and span.
                #   Do the same for its donor locations
                new_rad51.fragments[op].positions = np.delete(new_rad51.fragments[op].positions, pos_to_remove)
                new_rad51.fragments[op].mismatches_positions = np.delete(new_rad51.fragments[op].mismatches_positions,
                                                                         mm_to_remove)
                new_rad51.fragments[op].donor_locations = np.delete(new_rad51.fragments[op].donor_locations,
                                                                    pos_to_remove)
                new_rad51.fragments[op].size -= len(pos_to_remove)
                new_rad51.fragments[op].span = [new_rad51.fragments[op].positions[0],
                                                new_rad51.fragments[op].positions[-1]]

        new_fragment.positions = np.append(new_positions_left[::-1], new_fragment.positions)
        new_fragment.donor_locations = np.append(donor_positions_left[::-1], new_fragment.donor_locations)
        new_fragment.mismatches_positions = np.append(mismatches_positions_left[::-1],
                                                      new_fragment.mismatches_positions)

        #   Now look if our extended fragment is :
        #       1) 'dispersed' : none of its extremities reach a boundaries (rad54/rdh54)
        #       2) 'partial' : the fragment succeed to be extended until at least its 3' extremity,
        #           moreover this one is a rad54. Thus, the rad54 on 3' will translocate toward the last
        #           mismatch at 5' side, so a partial dloop donor
        #       3) 'potential' : the fragment has been extended between a rad54 on 3' side and a rad54 or a rdh54 on 5'
        #                side. The donor has thus a good potential to be the unique template to mend dsb.
        if new_fragment.size != fragment.size:
            donor_type = 'dispersed'
            tmp0 = ''
            tmp1 = ''

            if bds[0] in rad_and_rdh_pos:
                bds[0] += 1
            if bds[1] in rad_and_rdh_pos:
                bds[1] -= 1

            if new_fragment.span[0] == bds[0]:
                if bds[0] == 0:
                    tmp0 = '0'
                elif rad54.positions[bds[0]-1] == 'RAD54':
                    tmp0 = 'rad54'
                elif rad54.positions[bds[0]-1] == 'RDH54':
                    tmp0 = 'rdh54'
            else:
                tmp0 = 'mm'

            if new_fragment.span[1] == bds[1]:
                if bds[1] == filament.length - 1:
                    if bds[1] in list(rad54.positions.keys()):
                        tmp1 = 'rad54'
                    else:
                        tmp1 = 'end'
                elif rad54.positions[bds[1]+1] == 'RAD54':
                    tmp1 = 'rad54'
                elif rad54.positions[bds[1]+1] == 'RDH54':
                    tmp1 = 'rdh54'
            else:
                tmp1 = 'mm'

            potentials = ['0rad54', 'rad54rad54', 'rdh54rad54']
            partials = ['mmrad54']

            if tmp0 + tmp1 in potentials:
                donor_type = 'potential'
                new_fragment.extendable = 'nomore'
            if tmp0 + tmp1 in partials:
                donor_type = 'partial'

            new_fragment.donor_type = donor_type
            new_rad51.fragments[fragment.uid] = new_fragment

            #   Update the rad51 object
            new_rad51.bound_status[new_fragment.positions] = 'yes'
            new_rad51.bound_uid[new_fragment.positions] = fragment.uid
            new_rad51.donor_type[new_fragment.positions] = new_fragment.donor_type
            new_rad51.donor_bin[new_fragment.positions] = new_fragment.donor_bin
            new_rad51.bound_type[new_fragment.positions] = 'homology'
            new_rad51.bound_type[new_fragment.mismatches_positions] = 'heterology'

    return new_rad51
