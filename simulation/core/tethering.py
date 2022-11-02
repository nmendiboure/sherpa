import numpy as np
import copy
from typing import Tuple, Optional
from collections import Counter

from simulation.proteins import RAD51, RAD54, RDH54
from simulation.genome import Filament, Genome, Fragment
from utils.tools import find_nearest, is_debug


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
              rdh54: RDH54,
              filament: Filament,
              genome: Genome,
              mismatches_threshold: int | float,
              pattern_size: int = 8) -> RAD51:
    new_rad51 = copy.deepcopy(rad51)
    candidates = [f for f in rad51.fragments.values() if f.uid in np.random.permutation(rad51.extendable)]
    if len(candidates) == 0:
        return new_rad51

    for fragment in candidates:
        new_fragment = copy.deepcopy(fragment)
        current_uid = fragment.uid
        current_positions = fragment.positions
        donor_chr_id, donor_chr_seq, donor_direction, donor_pos, donor_bin = \
            fragment.get_donor_information(genome=genome)

        boundaries = set_extension_boundaries(current_fragment=fragment,
                                              current_pos=current_positions,
                                              rad51=new_rad51,
                                              rad54=rad54,
                                              rdh54=rdh54)

        filament_seq = filament.sequence

        subfilament = Segment(positions=np.arange(boundaries[0], boundaries[1] + 1),
                              sequence=filament_seq[boundaries[0]:boundaries[1] + 1],
                              sequence_left=filament_seq[boundaries[0]:fragment.span[0]],
                              sequence_right=filament_seq[fragment.span[1]:boundaries[1] + 1])

        subdonor_start = donor_pos - (fragment.span[0] - boundaries[0])
        if subdonor_start == '':
            subdonor_start = 0
        subdonor_end = donor_pos + (boundaries[1] - fragment.span[0])
        subdonor = Segment(positions=np.arange(subdonor_start, subdonor_end + 1),
                           sequence=donor_chr_seq[subdonor_start:subdonor_end + 1],
                           sequence_left=donor_chr_seq[subdonor_start:donor_pos],
                           sequence_right=donor_chr_seq[donor_pos + pattern_size:subdonor_end + 1])
        del subdonor_start, subdonor_end

        if len(subfilament.sequence_left) != len(subdonor.sequence_left):
            if len(subfilament.sequence_left) < len(subdonor.sequence_left):
                subdonor.sequence_left = donor_chr_seq[donor_pos - len(subfilament.sequence_left):donor_pos]
            elif len(subdonor.sequence_left) < len(subfilament.sequence_left):
                subfilament.sequence_left = \
                    filament.sequence[fragment.span[0] - len(subdonor.sequence_left):fragment.span[0]]

        if len(subfilament.sequence_right) != len(subdonor.sequence_right):
            if len(subfilament.sequence_right) < len(subdonor.sequence_right):
                subdonor.sequence_right = \
                    donor_chr_seq[donor_pos + fragment.size:donor_pos + len(subfilament.sequence_right)]
            elif len(subdonor.sequence_right) < len(subfilament.sequence_right):
                subfilament.sequence_right = \
                    filament.sequence[fragment.span[1]:fragment.span[1] + len(subdonor.sequence_right)]

        new_fragment_positions, new_fragment_mismatches, donor_positions = \
            extend_microhomology(subfilament=subfilament,
                                 subdonor=subdonor,
                                 fragment=fragment,
                                 donor_position=donor_pos,
                                 pattern_size=pattern_size,
                                 mismatches_threshold=mismatches_threshold)

        complete_donor_positions = \
            [donor_chr_id + '_' + donor_direction + '_' + str(donor_positions[i]) for i in range(len(donor_positions))]

        identities = np.array(np.repeat('homology', len(new_fragment_positions)), dtype='<U12')
        heterologies = np.where(np.isin(new_fragment_positions, new_fragment_mismatches))[0]
        identities[heterologies] = 'heterology'

        donor_type = np.array(np.repeat('dispersed', len(new_fragment_positions)), dtype='<U12')
        if boundaries[0] in rad54.positions:
            if new_fragment_positions[0] == boundaries[0] and new_fragment_positions[-1] == boundaries[1]:
                donor_type = np.array(np.repeat('potential', len(new_fragment_positions)), dtype='<U12')
            elif new_fragment_positions[0] == boundaries[0] or new_fragment_positions[-1] == boundaries[1]:
                donor_type = np.array(np.repeat('partial', len(new_fragment_positions)), dtype='<U12')
        elif new_fragment_positions[-1] == boundaries[1]:
            donor_type = np.array(np.repeat('partial', len(new_fragment_positions)), dtype='<U12')

        overlapped_fragments_dict = dict(Counter(new_rad51.bound_uid[new_fragment_positions]))
        overlapped_fragments_list = np.asarray(list(overlapped_fragments_dict.keys()))
        ignore = np.where((overlapped_fragments_list == -1) | (overlapped_fragments_list == current_uid))[0]
        overlapped_fragments_list = np.delete(overlapped_fragments_list, ignore)
        if len(overlapped_fragments_list) > 0:
            for op in overlapped_fragments_list:
                new_rad51.microhomologies = \
                    np.delete(new_rad51.microhomologies, np.where(new_rad51.microhomologies == op)[0])
                new_rad51.extendable = \
                    np.delete(new_rad51.extendable, np.where(new_rad51.extendable == op)[0])

                new_overlapped_fragment = manage_overalapped_fragment(overlapped_fragment=new_rad51.fragments[op],
                                                                      invading_fragment=fragment,
                                                                      nb_positions=overlapped_fragments_dict[op])
                new_rad51.fragments[op] = new_overlapped_fragment

        new_fragment.positions = new_fragment_positions
        new_fragment.span = [new_fragment_positions[0], new_fragment_positions[-1]]
        new_fragment.size = len(new_fragment_positions)
        new_fragment.sequence = filament.sequence[new_fragment.span[0]:new_fragment.span[-1]+1]
        new_fragment.mismatches_positions = np.append(new_fragment.mismatches_positions, new_fragment_mismatches)
        new_fragment.donor_locations = complete_donor_positions
        new_fragment.donor_type = donor_type[0]
        if new_fragment.donor_type == 'potential':
            new_fragment.extendable = 'no'
        else:
            new_fragment.extendable = 'yes'
        new_rad51.fragments[current_uid] = new_fragment

        new_rad51.bound_status[new_fragment_positions] = 'yes'
        new_rad51.bound_type[new_fragment_positions] = identities
        new_rad51.bound_uid[new_fragment_positions] = current_uid
        new_rad51.donor_bin[new_fragment_positions] = donor_bin
        new_rad51.donor_type[new_fragment_positions] = donor_type

    return new_rad51


""""
#####################################################################
#######                  SET EXTENSION BOUNDARIES             #######
#####################################################################
"""


def set_extension_boundaries(current_pos: list | np.ndarray,
                             current_fragment: Fragment,
                             rad51: RAD51,
                             rad54: RAD54,
                             rdh54: RDH54) -> list[int]:
    boundaries = [
        find_nearest(array=rad54.positions,
                     key=current_pos[0],
                     mode='lower',
                     _max=len(current_fragment.positions)),
        find_nearest(array=np.concatenate([rad54.positions, rdh54.positions]),
                     key=current_pos[-1],
                     mode='upper',
                     _max=len(rad51.positions))
    ]
    if len(np.where(rad51.donor_type != 'dispersed')[0]) > 0:
        competition_donor_left = find_nearest(array=np.where(rad51.donor_type != 'dispersed')[0],
                                              key=current_pos[0],
                                              mode='lower',
                                              _max=len(rad51.positions))
        if competition_donor_left > boundaries[0]:
            boundaries[0] = competition_donor_left
    return boundaries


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
            if mismatches_counter > mismatches_threshold:
                break
            else:
                mismatches_pos_right = np.append(mismatches_pos_right, fragment.span[1] + ii_r)
                growing_filament_sequence_right += f
                growing_donor_sequence_right += d
                growing_filament_sequence_pos_right.append(fragment.span[1] + ii_r)
                growing_donor_pos_right.append(donor_position + 8 + ii_r)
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
            if mismatches_counter > mismatches_threshold:
                break
            else:
                mismatches_pos_left = np.append(mismatches_pos_left, fragment.span[0] - ii_l - 1)
                growing_filament_sequence_left += f
                growing_donor_sequence_left += d
                growing_filament_sequence_pos_left.append(fragment.span[0] - ii_l - 1)
                growing_donor_pos_left.append(donor_position - ii_l - 1)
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

    fragment_mismatches = np.array([], dtype=int)
    if mismatches_threshold > 0:
        fragment_mismatches = np.concatenate([mismatches_pos_left, mismatches_pos_right], dtype=int)
    if is_debug():
        fragment_sequence = growing_filament_sequence_left + fragment.sequence + growing_filament_sequence_right
        donor_sequence = growing_donor_sequence_left + fragment_sequence + growing_donor_sequence_right

    donor_positions = np.arange(donor_start_pos, donor_end_pos, 1)
    return fragment_positions, fragment_mismatches, donor_positions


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
