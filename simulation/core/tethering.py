import numpy as np
import copy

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
    new_rad51 = copy.deepcopy(rad51)
    extendable = [f for f in rad51.fragments.values() if f.extendable == 'yes']
    extendable = np.random.permutation(extendable)
    rad_and_rdh_pos = np.asarray(list(rad54.positions.keys()))
    if len(extendable) == 0:
        return new_rad51
    if len(extendable) > 1:
        extendable = np.random.permutation(extendable)
    for fragment in extendable:
        bds = [
            find_nearest(array=list(rad54.positions.keys()),
                         key=fragment.uid,
                         mode='lower'),
            find_nearest(array=list(rad54.positions.keys()),
                         key=fragment.uid,
                         mode='upper',
                         maxi=len(rad51.positions) - 1)
        ]

        # if bds[0] != 0 and rad54.positions[bds[0]] == 'RDH54':
        #     continue
        # if bds[1] != filament.length - 1 and rad54.positions[bds[1]] == 'RDH54':
        #     continue

        new_fragment = copy.deepcopy(fragment)
        donor_chr_id, donor_chr_seq, donor_direction, donor_pos, donor_bin = \
            fragment.get_donor_information(genome=genome)

        overlapped_fragments = {}

        #   Extend right side
        mismatches_counter_left = 0
        fragment_pos_right = fragment.span[1]
        current_donor_pos_right = donor_pos + fragment.size
        dummy_counter = 0
        while True:
            fragment_pos_right += 1
            current_donor_pos_right += 1
            dummy_counter += 1
            if bds[1] == filament.length-1 and bds[1] in rad_and_rdh_pos:
                if fragment_pos_right >= bds[1]:
                    break
            elif bds[1] == filament.length-1 and bds[1] not in rad_and_rdh_pos:
                if fragment_pos_right >= filament.length:
                    break
            if fragment_pos_right >= bds[1]:
                break
            if current_donor_pos_right >= len(donor_chr_seq):
                break
            if rad51.donor_type[fragment_pos_right] not in ['null', 'dispersed']:
                break
            if dummy_counter % pattern_size == 0:
                mismatches_counter_left = 0
            f = filament.sequence[fragment_pos_right]
            d = donor_chr_seq[current_donor_pos_right]
            if f != d:
                mismatches_counter_left += 1
                if mismatches_counter_left > mismatches_threshold:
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
            #   case of overlaps
            bound_uid = new_rad51.bound_uid[fragment_pos_right]
            if bound_uid != -1:
                if bound_uid in list(overlapped_fragments.keys()):
                    overlapped_fragments[bound_uid].append(fragment_pos_right)
                else:
                    overlapped_fragments[bound_uid] = [fragment_pos_right]

        #   Extend left side
        mismatches_counter_right = 0
        fragment_pos_left = fragment.span[0]
        new_positions_left = np.array([], dtype=int)
        current_donor_pos_left = donor_pos
        donor_positions_left = np.array([], dtype=int)
        mismatches_positions_left = np.array([], dtype=int)
        dummy_counter = 0
        while True:
            fragment_pos_left -= 1
            current_donor_pos_left -= 1
            dummy_counter += 1
            if bds[0] != 0 and fragment_pos_left <= bds[0]:
                break
            elif bds[0] == 0 and 0 in rad_and_rdh_pos:
                if fragment_pos_left <= bds[0]:
                    break
            elif bds[0] == 0 and 0 not in rad_and_rdh_pos:
                if fragment_pos_left <= -1:
                    break
            if current_donor_pos_left <= -1:
                break
            if rad51.donor_type[fragment_pos_left] not in ['null', 'dispersed']:
                break
            if dummy_counter % pattern_size == 0:
                mismatches_counter_right = 0
            f = filament.sequence[fragment_pos_left]
            d = donor_chr_seq[current_donor_pos_left]
            if f != d:
                mismatches_counter_right += 1
                if mismatches_counter_right > mismatches_threshold:
                    break
                else:
                    mismatches_positions_left = np.append(mismatches_positions_left, fragment_pos_left)
            new_fragment.sequence = f + new_fragment.sequence
            new_fragment.size += 1
            new_fragment.span[0] = fragment_pos_left
            new_positions_left = np.append(new_positions_left, fragment_pos_left)
            donor_positions_left = np.append(donor_positions_left,
                                             donor_chr_id + '_' + donor_direction + '_' + str(current_donor_pos_left))

            #   case of overlaps
            bound_uid = new_rad51.bound_uid[fragment_pos_left]
            if bound_uid != -1:
                if bound_uid in list(overlapped_fragments.keys()):
                    overlapped_fragments[bound_uid].append(fragment_pos_left)
                else:
                    overlapped_fragments[bound_uid] = [fragment_pos_left]

        if mismatches_counter_left > mismatches_threshold and mismatches_counter_right > mismatches_threshold:
            new_fragment.extendable = 'nomore'

        for op in overlapped_fragments.keys():
            op_pos = overlapped_fragments[op]
            pos_to_remove = np.where(np.isin(new_rad51.fragments[op].positions, op_pos))[0]
            mm_to_remove = np.where(np.isin(new_rad51.fragments[op].mismatches_positions, op_pos))[0]
            if len(pos_to_remove) == new_rad51.fragments[op].size:
                del new_rad51.fragments[op]

            else:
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

            new_rad51.bound_status[new_fragment.positions] = 'yes'
            new_rad51.bound_uid[new_fragment.positions] = fragment.uid
            new_rad51.donor_type[new_fragment.positions] = new_fragment.donor_type
            new_rad51.donor_bin[new_fragment.positions] = new_fragment.donor_bins
            new_rad51.bound_type[new_fragment.positions] = 'homology'
            new_rad51.bound_type[new_fragment.mismatches_positions] = 'heterology'

    return new_rad51
