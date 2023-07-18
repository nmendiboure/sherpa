from typing import List, Optional

import numpy as np

import utils.tools as tools
from classes.genome import Genome
from classes.filament import Filament
from classes.fragment import Fragment


""""
#####################################################################
#######              EXTENDABLE MICROHOMOLOGIES               #######
#####################################################################
"""


def pre_extension(
        filament: Filament,
        genome: Genome,
        mismatches_threshold: int,
        extendable_size: int
):

    """
        Check the extendability of newly bound fragments/microhomologies based on their homology with the genome.

        Parameters
        ----------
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

    for fragment in filament.nascent_fragments.values():

        donor_chr_id = fragment.donor_chr
        donor_chr_seq = ""
        donor_direction = fragment.donor_strand
        donor_pos = fragment.donor_positions[0]
        if donor_direction == '5to3':
            donor_chr_seq = genome.chr_sequences[donor_chr_id][0]
        elif donor_direction == '3to5':
            donor_chr_seq = genome.chr_sequences[donor_chr_id][1]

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
        filament.fragments_to_extend[fragment.uid] = fragment


"""
#####################################################################
#######               MICROHOMOLOGIES TETHERING               #######
#####################################################################
"""


def zippering(
        filament: Filament,
        genome: Genome,
        n_alpha: Optional[int] = None,
        l_alpha: Optional[int] = None,
        beta: Optional[float] = None,
        n_triplet: int = 3,
        n_contiguous: int = 3
):
    """
    Extends extendable fragments in the given Filament object and the provided genome sequence.
    Only fragments that are not overlapped by another bound fragment or microhomology
    and are considered extendable based on their donor quality and number
    of mismatches allowed for elongation are considered.
    The extension is performed in both the 5' and 3' direction.

    Parameters
    ----------
    filament : Filament Object
        Contains object containing information about the current filament identity, length,
        sequence, and microhomologies
    genome : Genome Object
        Contains object containing the yeast genome sequences per chromosome
    n_alpha : int
        allows n mismatches every l bp.
    l_alpha : int
        allows n mismatches every l bp.
    beta : float
        allows beta percent of mismatches over the length of the current extending fragment
    n_triplet : int
        The maximum number of mismatches allowed per triplet (group of 3 nts)
    n_contiguous : int
        The maximum number of contiguous mismatches allowed for elongation/tethering of a fragment

    Returns
    -------
    None
        The function modifies the input Filament object in place by extending the appropriate
        fragments.

    Notes
    -----
    - The extendable fragments are determined using the `is_extendable` function.
    - A fragment is a part of the invading filament that shares homology with a DNA molecule
      somewhere in the genome and which is bound to it.
    - A microhomology is a fragment, and a fragment can be extended or not according to the quality
      of its donor.

    """

    #   Set a list with only extendable fragment, from the is_extendable function
    extendable = [f for f in filament.fragments_to_extend.values()]
    #   If no fragment are extendable, just go back to the main, return a not modified rad51 object
    if len(extendable) == 0:
        return

    #   if an extendable fragment becomes overlapped, it is basically removed from the list of fragments
    #   but cannot be removed of the extendable list because we are looping on this one.
    #   Thus, extendable list will contain the uid of fragment in extendable list that cannot not be extended anymore
    extendable_blacklist = []

    #   Get already zipped fragments list
    invaded_pos = filament.get_invaded_nts()

    #   Set a list of all positions rad54 and positions of rdh54
    #   if rad54_footprint > 1, take the last position for each one
    rad54_pos, rdh54_pos, rad_rdh54_pos = [np.array([]) for _ in range(3)]
    if len(filament.rad54_rdh54_positions[:, -1]) > 0:
        if len(filament.rad54_positions) > 0:
            rad54_pos = filament.rad54_positions[:, -1]
        if len(filament.rdh54_positions):
            rdh54_pos = filament.rdh54_positions[:, -1]
        rad_rdh54_pos = filament.rad54_rdh54_positions[:, -1]

    for fragment in extendable:
        #   Check if the current fragment is not blacklisted because of overlapping
        if fragment.uid in extendable_blacklist:
            continue

        #   nearest_boundaries: , i.e., start and stop, or min and max positions of the fragment that will be extended.
        #   the min pos will be located on 5', if is either the nearest rad4 or the nearest rdh54.
        #   It is the same for the max position, located in 3' of the candidate fragment, rad54 or rdh54
        #   To sum up, our fragment will be confined between two rad54, or two rdh54, or between a rad54 and a rdh54
        boundary_left = 0
        boundary_right = filament.length-1
        if len(rad_rdh54_pos):
            boundary_left = tools.find_nearest(array=rad_rdh54_pos, key=fragment.uid, mode='lower', mini=0)
            boundary_right = tools.find_nearest(
                array=rad_rdh54_pos, key=fragment.uid, mode='upper', maxi=filament.length-1)

        #  if left boundaries is position 0 of the filament,
        #  with the following while loop as it is,
        #  if the boundary 0 is not a rad54, then to take it into account and not stop at the pos 1
        #  we stop just before reaching the pos -1 (which does not exist)
        if boundary_left == 0 and boundary_left not in rad54_pos:
            boundary_left -= 1

        nearest_boundaries = {
            boundary_left: "rad54"
            if boundary_left in rad54_pos else "rdh54" if boundary_left in rdh54_pos else "0",
            boundary_right: "rad54"
            if boundary_right in rad54_pos else "rdh54" if boundary_right in rdh54_pos else "filament_end",
        }

        #   Deep copy of the current candidate fragment
        donor_chr_id = fragment.donor_chr
        donor_chr_seq = ""
        donor_direction = fragment.donor_strand
        donor_pos = fragment.donor_positions[0]
        if donor_direction == '5to3':
            donor_chr_seq = genome.chr_sequences[donor_chr_id][0]
        elif donor_direction == '3to5':
            donor_chr_seq = genome.chr_sequences[donor_chr_id][1]

        #   Initialize a dict to store overlapped fragments
        #   When a fragment is going to be extended, during its elongation, it may overlap another fragment or
        #   microhomology in place. Thus, we need to store the positions and the uid of all fragment that may have
        #   been overlapped or entirely replace by others.

        """
        #####################################################################
        #######          Extend right side of the fragment            #######
        #####################################################################
        """

        #   Mismatches counter for the right side
        m_triplet_r = 0
        m_contiguous_r = 0
        m_alpha_r = 0
        m_total_r = 0

        #   start extension after the last position on 3' end of current fragment
        fragment_pos_right = fragment.span[1]
        #   set the good extension position for the donor
        current_donor_pos_right = donor_pos + fragment.size - 1

        #   pattern counters
        triplet_counter = 0
        alpha_counter = 0

        while True:
            fragment_pos_right += 1
            current_donor_pos_right += 1
            triplet_counter += 1

            if fragment_pos_right > boundary_right:
                stop_right = nearest_boundaries[boundary_right]
                break
            #   Case we encounter a zipped nucleotide
            if fragment_pos_right in invaded_pos:
                stop_right = 'zip'
                break
            #   Stop extension if we have reached the end of donor's chromosome sequence
            if current_donor_pos_right >= len(donor_chr_seq):
                stop_right = 'donor_end'
                break

            if triplet_counter % 3 == 0:
                m_triplet_r = 0

            if alpha_counter % l_alpha == 0:
                m_alpha_r = 0

            f = filament.sequence[fragment_pos_right]
            d = donor_chr_seq[current_donor_pos_right]
            #   Compare nucleotide-wise
            if f != d:
                m_total_r += 1
                m_triplet_r += 1
                m_contiguous_r += 1
                m_alpha_r += 1

                m_beta_percent = m_total_r / (fragment.size + 1)
                if m_beta_percent > beta:
                    stop_right = 'mm'
                    break
                if m_alpha_r > n_alpha:
                    stop_right = 'mm'
                    break
                elif m_contiguous_r > n_contiguous:
                    stop_right = 'mm'
                    break
                elif m_triplet_r > n_triplet:
                    stop_right = 'mm'
                    break
                else:
                    fragment.mismatches_positions.append(fragment_pos_right)
            else:
                m_contiguous_r = 0

            fragment.sequence += f
            fragment.size += 1
            fragment.span[1] = fragment_pos_right
            fragment.positions.append(fragment_pos_right)
            fragment.donor_positions.append(current_donor_pos_right)

        """
        #####################################################################
        #######          Extend left side of the fragment             #######
        #####################################################################
        """
        #   Mismatches counter for the left side
        m_triplet_l = 0
        m_contiguous_l = 0
        m_alpha_l = 0
        m_total_l = 0

        #   Start the extension from the first position of the current fragment, and go toward 5' direction
        fragment_pos_left = fragment.span[0]
        #   Initialize intermediate np.array to stored growing left extension for the fragment on the filament
        new_positions_left: List[int] = []
        #   Set the first position of the donor
        current_donor_pos_left = donor_pos
        #   Initialize intermediate np.array to stored growing left extension but for the donor
        donor_positions_left: List[int] = []
        #   Initialize intermediate np.array to stored mismatches for left extension
        mismatches_positions_left: List[int] = []

        #   pattern counters
        triplet_counter = 0
        alpha_counter = 0

        while True:
            fragment_pos_left -= 1
            current_donor_pos_left -= 1
            triplet_counter += 1

            if fragment_pos_left <= boundary_left:
                stop_left = nearest_boundaries[boundary_left]
                break
            #   Stop if we exceed the pos 0 of the donor
            if current_donor_pos_left <= -1:
                stop_left = 'donor_0'
                break

            if triplet_counter % 3 == 0:
                m_triplet_l = 0

            if alpha_counter % l_alpha == 0:
                m_alpha_l = 0

            f = filament.sequence[fragment_pos_left]
            d = donor_chr_seq[current_donor_pos_left]
            #   Comparison seq of donor with seq of filament
            if f != d:
                m_total_l += 1
                m_triplet_l += 1
                m_contiguous_l += 1
                m_alpha_l += 1

                m_beta_percent = m_total_l / (fragment.size + 1)
                if m_beta_percent > beta:
                    stop_left = 'mm'
                    break
                if m_alpha_l > n_alpha:
                    stop_left = 'mm'
                    break
                elif m_contiguous_l >= n_contiguous:
                    stop_left = 'mm'
                    break
                elif m_triplet_l > n_triplet:
                    stop_left = 'mm'
                    break
                else:
                    mismatches_positions_left.append(fragment_pos_left)
            else:
                m_contiguous_l = 0

            fragment.sequence = f + fragment.sequence
            fragment.size += 1
            fragment.span[0] = fragment_pos_left
            new_positions_left.append(fragment_pos_left)
            donor_positions_left.append(current_donor_pos_left)

        fragment.positions = new_positions_left[::-1] + fragment.positions
        fragment.donor_positions = donor_positions_left[::-1] + fragment.donor_positions
        fragment.mismatches_positions = mismatches_positions_left[::-1] + fragment.mismatches_positions

        """
        #####################################################################
        #######           DEAL WITH OVERLAPPED FRAGMENTS              #######
        #####################################################################
        """

        check_overlapped_fragments(
            current_fragment=fragment,
            filament=filament,
            extendable=extendable,
            blacklist=extendable_blacklist
        )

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

        if fragment_ends not in discontinued:
            filament.fragments_to_extend.pop(fragment.uid)

        fragment.ends = [stop_left, stop_right]
        fragment.donor_type = donor_type

        if fragment.donor_type in ['potential', 'partial']:
            rad54_mask = fragment.positions[-filament.rad54_footprint:]
            rad54_inner_mismatches = [m for m in fragment.mismatches_positions if m in rad54_mask]
            if len(rad54_inner_mismatches) == 1 and filament.rad54_tolerance <= 1:
                continue
            elif any(np.diff(rad54_inner_mismatches) <= filament.rad54_tolerance):
                continue
            else:
                filament.fragments_to_zip[fragment.uid] = fragment


def check_overlapped_fragments(
        current_fragment: Fragment,
        filament: Filament,
        extendable: list,
        blacklist: list
):

    """
    Parameters
    ----------
    current_fragment : Fragment
        The current fragment being extended.
    filament : Filament Object
        A filament object containing current filament identity, length,
        sequence, and microhomologies.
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
    in `filament.fragments`. If an overlap is detected,
    the relevant attributes of the overlapping fragment(s) are updated.
    Specifically, if an overlapping fragment is completely overlapped by the `current_fragment`, it is deleted from
    the `filament.fragments` dictionary. Otherwise, the overlapping positions and mismatches are removed from the
    fragment's attributes, and the fragment's `span` and `size` attributes are updated accordingly.

    Additionally, if the overlapping fragment is in the `extendable` list, it is added to the `blacklist` list to
    prevent it from being extended in the future.

    """
    current_fragment_positions = set(current_fragment.positions)

    for fragment_to_check in list(filament.fragments.values()):
        if fragment_to_check.uid == current_fragment.uid:
            continue

        overlapped_pos = current_fragment_positions.intersection(fragment_to_check.positions)
        if overlapped_pos:
            for f_extend in extendable:
                if f_extend.uid == fragment_to_check.uid:
                    blacklist.append(fragment_to_check.uid)
                    filament.fragments_to_extend.pop(fragment_to_check.uid, None)
                    break

            if len(overlapped_pos) == fragment_to_check.size:
                filament.fragments.pop(fragment_to_check.uid)
                filament.fragments_to_zip.pop(fragment_to_check.uid, None)

            else:
                overlapped_pos_list = list(overlapped_pos)
                fragment_to_check.positions = \
                    [pos for pos in fragment_to_check.positions if pos not in overlapped_pos_list]
                fragment_to_check.mismatches_positions = \
                    [pos for pos in fragment_to_check.mismatches_positions if pos not in overlapped_pos_list]
                fragment_to_check.donor_locations = \
                    [pos for pos in fragment_to_check.donor_positions if pos not in overlapped_pos_list]
                fragment_to_check.span = [fragment_to_check.positions[0], fragment_to_check.positions[-1]]
                fragment_to_check.size -= len(overlapped_pos_list)
