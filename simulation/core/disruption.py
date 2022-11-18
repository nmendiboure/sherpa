import numpy as np
import pickle
from typing import Tuple

from simulation.proteins import RAD51, RAD54

""""
#####################################################################
#######            KOFF1 / FRAGMENT DISRUPTION                #######
#####################################################################
"""


def fragment_disruption(rad51: RAD51, rad54: RAD54, koff1: float) -> RAD51:
    """
    :param rad51: RAD51 object, contains information of formed fragments, bound microhomologies and NFP occupancies
    :param koff1: float, basal dissociation probability for microhomology and fragment
    :return: a rad51 object without fragment or mh that have been disrupted
    """

    def compute_koff1(koff: float, x: int) -> float:
        """
        :param koff: float, koff1
        :param x: int, size of current fragment
        :return: int, a weighted koff1 according to the number of homology
        """
        #   Higher is the size and the number of homology that composes the fragment
        #   Lower will be the koff1 probability
        #   According to Qi et al. Cell 2015
        match x:
            case y if y in range(0, 8):
                return 1
            case 8:
                return koff
            case y if y in range(9, 12):
                return koff / 2
            case y if y in range(12, 15):
                return koff / 4
            case y if y in range(15, 18):
                return koff / 8
            case y if y in range(18, 28):
                return koff / 16
            case y if y in range(28, 48):
                return koff / 100
            case _:
                return koff / 1000

    #   Deepcopy of rad51 object
    new_rad51 = pickle.loads(pickle.dumps(rad51))

    to_remove = []
    for fragment in rad51.fragments.values():
        if fragment.invaded == 'yes':
            continue
        this_fragment_uid = fragment.uid
        if this_fragment_uid in [dlp.fragment_uid for dlp in rad54.dloops.values()]:
            pass
        nb_homologies = fragment.size - len(fragment.mismatches_positions)
        this_fragment_koff1 = compute_koff1(koff=koff1, x=nb_homologies)

        #   Draw at random a float (yy) between [0,1[ according to a uniform low
        #   if yy is lower than koff1, then there is dissociation of the filament
        yy = np.random.choice([True, False], size=1, replace=True,
                              p=[this_fragment_koff1, 1 - this_fragment_koff1])[0]

        if yy:
            to_remove.append(this_fragment_uid)

    if len(to_remove) > 0:
        for uid in to_remove:
            positions = new_rad51.fragments[uid].positions
            new_rad51.bound_status[positions] = 'no'
            new_rad51.bound_type[positions] = 'null'
            new_rad51.bound_uid[positions] = -1
            new_rad51.donor_bin[positions] = 'null'
            new_rad51.donor_type[positions] = 'null'
            del new_rad51.fragments[uid]

    return new_rad51


""""
#####################################################################
#######               KOFF2 / DLOOP DISRUPTION                #######
#####################################################################
"""


def dloop_disruption(rad51: RAD51,
                     rad54: RAD54,
                     koff2: int | float) -> Tuple[RAD51, RAD54]:
    """
    :param rad51: RAD51 object, contains information of formed fragments, bound microhomologies and NFP occupancies
    :param rad54: RAD54 object, contains information about the motor rad54 and paralogous rdh54, and formed dloops
    :param koff2: float, basal dissociation probability for dloops
    :return: tuple of RAD51 and RAD54
    """

    #   Deepcopy
    new_rad51 = pickle.loads(pickle.dumps(rad51))
    new_rad54 = pickle.loads(pickle.dumps(rad54))

    def compute_koff2(koff, x):
        """
        :param koff: float, koff2
        :param x: int, size of the dloop
        :return: float, weighted koff2 according to the size of Dloop
        """
        #   Higher is the size of the Dloop lower will be the koff2 probability
        match x:
            case y if y <= 8:
                return 1
            case y if 8 < y <= 16:
                return koff
            case y if 16 < y <= 24:
                return koff / 2
            case y if 24 < y <= 32:
                return koff / 4
            case y if 32 < y <= 64:
                return koff / 8
            case y if y > 64:
                return koff / 16

    if len(rad54.dloops) == 0:
        return new_rad51, new_rad54

    for ii_dlp, (dlp_uid, dloop) in enumerate(list(rad54.dloops.items())):
        this_dloop_koff2 = compute_koff2(koff=koff2, x=dloop.size)
        zipped_fragment_uid = dloop.fragment_uid
        dloop_positions = np.arange(dloop.span[0], dloop.span[1] + 1)

        #   Draw at random a float between [0, 1[ with uniform low
        yy = np.random.choice([True, False], size=1, replace=True, p=[this_dloop_koff2, 1 - this_dloop_koff2])[0]
        if yy:
            new_rad51.bound_status[dloop_positions] = 'no'
            new_rad51.bound_type[dloop_positions] = 'null'
            new_rad51.bound_uid[dloop_positions] = -1
            new_rad51.donor_bin[dloop_positions] = 'null'
            new_rad51.donor_type[dloop_positions] = 'null'
            del new_rad51.fragments[zipped_fragment_uid]
            del new_rad54.dloops[dlp_uid]

    return new_rad51, new_rad54
