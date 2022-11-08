import numpy as np
import copy
from typing import Tuple

from simulation.proteins import RAD51, RAD54


""""
#####################################################################
#######            KOFF1 / FRAGMENT DISRUPTION                #######
#####################################################################
"""


def fragment_disruption(rad51: RAD51, koff1: float):
    def compute_koff1(koff: float, x: int) -> float:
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

    new_rad51 = copy.deepcopy(rad51)
    to_remove = []
    for fragment in rad51.fragments.values():
        if fragment.invaded == 'yes':
            continue
        this_fragment_uid = fragment.uid
        nb_homologies = fragment.size - len(fragment.mismatches_positions)
        this_fragment_koff1 = compute_koff1(koff=koff1, x=nb_homologies)

        yy = np.random.choice([True, False], size=1,  replace=True,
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

    new_rad51 = copy.deepcopy(rad51)
    new_rad54 = copy.deepcopy(rad54)

    def compute_koff2(koff, x):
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

    for ii_dlp, (dlp_uid, dloop) in enumerate(rad54.dloops.items()):
        this_dloop_koff2 = compute_koff2(koff=koff2, x=dloop.size)
        zipped_fragment_uid = dloop.fragment_uid
        dloop_positions = np.arange(dloop.span[0], dloop.span[1])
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
