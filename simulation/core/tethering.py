import numpy as np
import copy
from typing import Tuple, Optional

from simulation.proteins import RAD51, RAD54
from simulation.genome import Filament, Genome, Fragment
from utils.tools import is_debug


class Segment(object):
    def __init__(self, positions: list | np.ndarray,
                 sequence: str,
                 sequence_left: Optional[str] = '',
                 sequence_right: Optional[str] = ''):
        self.positions = positions
        self.sequence = sequence
        self.sequence_left = sequence_left
        self.sequence_right = sequence_right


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
              pattern_size: int = 8) -> Tuple[RAD51, RAD54]:
    new_rad51 = copy.deepcopy(rad51)
    new_rad54 = copy.deepcopy(rad54)
    extendable = [f for f in rad51.fragments.values() if f.uid in np.random.permutation(rad51.extendable)]
    if len(extendable) == 0:
        return new_rad51, new_rad54

    filament_seq = filament.sequence
    for sp in rad54.spans_status.keys():
        pos1 = sp[0]
        pos2 = sp[1]
        ranking = rad54.spans_status[sp]
        candidates = [f for f in extendable if pos1 <= np.median(f.positions) <= pos2 or pos1 <= f.uid <= pos2]
        if len(candidates) == 0:
            continue
        for fragment in candidates:
            boundaries = [sp[0], sp[1]]
            if fragment.span[0] < sp[0]:
                boundaries[0] = fragment.span[0]
            elif fragment.span[1] > sp[1]:
                boundaries[1] = fragment.span[1]
            
            new_fragment = copy.deepcopy(fragment)
            donor_chr_id, donor_chr_seq, donor_direction, donor_pos, donor_bin = \
                fragment.get_donor_information(genome=genome)
            subfilament = Segment(positions=np.arange(pos1, pos2 + 1),
                                  sequence=filament_seq[pos1:pos2 + 1],
                                  sequence_left=filament_seq[pos1:fragment.span[0]],
                                  sequence_right=filament_seq[fragment.span[1]:pos2 + 1])

            subdonor_start = donor_pos - (fragment.span[0] - pos1)
            if subdonor_start == '':
                subdonor_start = 0
            subdonor_end = donor_pos + (pos2 - fragment.span[0])
            subdonor = Segment(positions=np.arange(subdonor_start, subdonor_end + 1),
                               sequence=donor_chr_seq[subdonor_start:subdonor_end + 1],
                               sequence_left=donor_chr_seq[subdonor_start:donor_pos],
                               sequence_right=donor_chr_seq[donor_pos + pattern_size:subdonor_end + 1])

            if len(subfilament.sequence_left) != len(subdonor.sequence_left):
                if subfilament.sequence_left == '' or subdonor.sequence_left == '':
                    if subfilament.sequence_left == '':
                        if subfilament.positions[0] == 0:
                            subfilament.sequence_left = ''
                            subdonor.sequence_left = ''
                        else:
                            subfilament.sequence_left = filament.sequence[0:fragment.span[0]]
                            subdonor.sequence_left = donor_chr_seq[donor_pos - len(subfilament.sequence_left):donor_pos]

                    elif subdonor.sequence_left == '':
                        if donor_pos == 0:
                            subfilament.sequence_left = ''
                            subdonor.sequence_left = ''
                        else:
                            subdonor.sequence_left = donor_chr_seq[0:donor_pos]
                            subfilament.sequence_left = \
                                filament.sequence[fragment.span[0]-len(subdonor.sequence_left):fragment.span[0]]

                elif len(subfilament.sequence_left) < len(subdonor.sequence_left):
                    subdonor.sequence_left = donor_chr_seq[donor_pos - len(subfilament.sequence_left):donor_pos]
                elif len(subdonor.sequence_left) < len(subfilament.sequence_left):
                    subfilament.sequence_left = \
                        filament.sequence[fragment.span[0] - len(subdonor.sequence_left):fragment.span[0]]

            if len(subfilament.sequence_right) != len(subdonor.sequence_right):
                if subfilament.sequence_right == '' or subdonor.sequence_right == '':
                    if subfilament.sequence_right == '':
                        if fragment.span[1] == filament.length-1:
                            subfilament.sequence_right = ''
                            subdonor.sequence_right = ''
                        else:
                            subfilament.sequence_right = filament.sequence[fragment.span[1] + 1:filament.length]
                            subdonor.sequence_right = \
                                donor_chr_seq[donor_pos + fragment.size:
                                              donor_pos + fragment.size + len(subfilament.sequence_right)]

                    elif subdonor.sequence_right == '':
                        if donor_pos + fragment.size == len(donor_chr_seq) - 1:
                            subfilament.sequence_right = ''
                            subdonor.sequence_right = ''
                        else:
                            subdonor.sequence_right = donor_chr_seq[donor_pos + fragment.size:len(donor_chr_seq)]
                            subfilament.sequence_right = \
                                filament.sequence[fragment.span[1]:fragment.span[1] + len(subdonor.sequence_right)]

                if len(subfilament.sequence_right) < len(subdonor.sequence_right):
                    subdonor.sequence_right =\
                        donor_chr_seq[
                            donor_pos + fragment.size:donor_pos + fragment.size + len(subfilament.sequence_right)]
                elif len(subdonor.sequence_right) < len(subfilament.sequence_right):
                    subfilament.sequence_right = \
                        filament.sequence[fragment.span[1]:fragment.span[1] + len(subdonor.sequence_right)]

            new_fragment_span, new_fragment_mismatches, donor_positions = \
                extend_microhomology(subfilament=subfilament,
                                     subdonor=subdonor,
                                     fragment=fragment,
                                     donor_position=donor_pos,
                                     pattern_size=pattern_size,
                                     mismatches_threshold=mismatches_threshold)

            complete_donor_positions = \
                [donor_chr_id+'_'+donor_direction + '_'+str(donor_positions[i]) for i in range(len(donor_positions))]

            new_fragment.span = new_fragment_span
            new_fragment.positions = np.arange(np.min([new_fragment_span[0], boundaries[0]]),
                                               np.max([new_fragment_span[1], boundaries[1]]))

            new_fragment.size = len(new_fragment.positions)
            new_fragment.sequence = filament.sequence[new_fragment.span[0]:new_fragment.span[1]+1]
            new_fragment.mismatches_positions = np.append(new_fragment.mismatches_positions, new_fragment_mismatches)
            new_fragment.donor_locations = complete_donor_positions

            if new_fragment.span[0] == pos1 and new_fragment.span[1] == pos2:
                new_fragment.donor_type = 'potential'
            elif new_fragment.span[0] == pos1 or new_fragment.span[1] == pos2:
                if new_fragment.span[0] == pos1 and rad54.positions[pos1] == 'RAD54':
                    new_fragment.donor_type = 'partial'
                if new_fragment.span[1] == pos2 and rad54.positions[pos2] == 'RAD54':
                    new_fragment.donor_type = 'partial'
            else:
                new_fragment.donor_type = 'dispersed'
            new_fragment.extendable = 'no'
            ranking[new_fragment.uid] = {'fragment': new_fragment,
                                         'score': new_fragment.size,
                                         'type': new_fragment.donor_type}

        rad54.spans_status[sp] = ranking
    return new_rad51, new_rad54


""""
#####################################################################
#######                  EXTEND MICORHOMOLOGIES               #######
#####################################################################
"""


def extend_microhomology(subfilament: Segment,
                         subdonor: Segment,
                         fragment: Fragment,
                         donor_position: int,
                         pattern_size: int,
                         mismatches_threshold: int | float) -> Tuple:
    mismatches_counter = 0
    mismatches_pos_right = np.array([], dtype=int)
    growing_filament_sequence_right = ''
    growing_filament_sequence_pos_right = []
    growing_donor_sequence_right = ''
    growing_donor_pos_right = []
    for ii_r, (f, d) in enumerate(zip(subfilament.sequence_right, subdonor.sequence_right)):
        if ii_r % pattern_size == 0:
            mismatches_counter = 0
        if f != d:
            mismatches_counter += 1
            mismatches_pos_right = np.append(mismatches_pos_right, fragment.span[1] + ii_r)
            growing_filament_sequence_right += f
            growing_donor_sequence_right += d
            growing_filament_sequence_pos_right.append(fragment.span[1] + ii_r)
            growing_donor_pos_right.append(donor_position + 8 + ii_r)
            if mismatches_counter > mismatches_threshold:
                break
        else:
            growing_filament_sequence_right += f
            growing_donor_sequence_right += d
            growing_filament_sequence_pos_right.append(fragment.span[1] + ii_r)
            growing_donor_pos_right.append(donor_position + 8 + ii_r)

    mismatches_pos_left = np.array([], dtype=int)
    growing_filament_sequence_left = ''
    growing_filament_sequence_pos_left = []
    growing_donor_sequence_left = ''
    growing_donor_pos_left = []
    for ii_l, (f, d) in enumerate(zip(subfilament.sequence_left[::-1], subdonor.sequence_left[::-1])):
        if ii_l % pattern_size == 0:
            mismatches_counter = 0
        if f != d:
            mismatches_counter += 1
            mismatches_pos_left = np.append(mismatches_pos_left, fragment.span[0] - ii_l - 1)
            growing_filament_sequence_left += f
            growing_donor_sequence_left += d
            growing_filament_sequence_pos_left.append(fragment.span[0] - ii_l - 1)
            growing_donor_pos_left.append(donor_position - ii_l - 1)
            if mismatches_counter > mismatches_threshold:
                break
        else:
            growing_filament_sequence_left += f
            growing_donor_sequence_left += d
            growing_filament_sequence_pos_left.append(fragment.span[0] - ii_l - 1)
            growing_donor_pos_left.append(donor_position - ii_l - 1)

    growing_filament_sequence_left = growing_filament_sequence_left[::-1]
    growing_filament_sequence_pos_left = growing_filament_sequence_pos_left[::-1]
    growing_donor_sequence_left = growing_donor_sequence_left[::-1]
    growing_donor_pos_left = growing_donor_pos_left[::-1]
    mismatches_pos_left = mismatches_pos_left[::-1]

    if len(growing_filament_sequence_pos_left) == 0:
        fragment_start_pos = fragment.span[0]
        donor_start_pos = donor_position
    else:
        fragment_start_pos = growing_filament_sequence_pos_left[0]
        donor_start_pos = growing_donor_pos_left[0]

    if len(growing_filament_sequence_pos_right) == 0:
        fragment_end_pos = fragment.span[1]
        donor_end_pos = donor_position + pattern_size
    else:
        fragment_end_pos = growing_filament_sequence_pos_right[-1]
        donor_end_pos = growing_donor_pos_right[-1]

    fragment_positions = np.arange(fragment_start_pos, fragment_end_pos, 1)
    fragment_span = [fragment_positions[0], fragment_positions[-1]]

    fragment_mismatches = np.array([], dtype=int)
    if mismatches_threshold > 0:
        fragment_mismatches = np.concatenate([mismatches_pos_left, mismatches_pos_right], dtype=int)
    if is_debug():
        fragment_sequence = growing_filament_sequence_left + fragment.sequence + growing_filament_sequence_right
        donor_sequence = growing_donor_sequence_left + fragment_sequence + growing_donor_sequence_right

    donor_positions = np.arange(donor_start_pos, donor_end_pos, 1)
    return fragment_span, fragment_mismatches, donor_positions


""""
#####################################################################
#######                  OVERLAPPED FRAGMENTS                 #######
#####################################################################
"""


def manage_overalapped_fragment(overlapped_fragment: Fragment,
                                invading_fragment: Fragment,
                                nb_positions: int) -> Fragment:
    new_fragment = copy.deepcopy(overlapped_fragment)
    sequence = overlapped_fragment.sequence
    positions = overlapped_fragment.positions
    span = overlapped_fragment.span
    donor_locations = overlapped_fragment.donor_locations

    if overlapped_fragment.uid > invading_fragment.uid:
        sequence = overlapped_fragment.sequence[nb_positions:]
        positions = overlapped_fragment.positions[nb_positions:]
        span = [overlapped_fragment.span[0] + nb_positions, overlapped_fragment.span[1]]
        donor_locations = overlapped_fragment.donor_locations[nb_positions:]

    elif overlapped_fragment.uid < invading_fragment.uid:
        sequence = overlapped_fragment.sequence[:-nb_positions]
        positions = overlapped_fragment.positions[:-nb_positions]
        span = [overlapped_fragment.span[0], overlapped_fragment.span[1] - nb_positions]
        donor_locations = overlapped_fragment.donor_locations[:-nb_positions]

    new_fragment.sequence = sequence
    new_fragment.size = len(sequence)
    new_fragment.positions = positions
    new_fragment.span = span
    new_fragment.donor_locations = donor_locations
    new_fragment.mismatches_positions = \
        np.array([mm for mm in overlapped_fragment.mismatches_positions if span[0] <= mm <= span[1]])

    return new_fragment
