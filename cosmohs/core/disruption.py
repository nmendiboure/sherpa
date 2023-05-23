import random
from classes.filament import Filament

""""
#####################################################################
#######            KOFF1 / FRAGMENT DISRUPTION                #######
#####################################################################
"""


def fragment_disruption(filament: Filament, koff1: float):
    """
    Remove fragments and microhomologies from a RAD51 object that have been
    disrupted based on the koff1 probability.

    Parameters
    ----------
    filament : Filament Object
        A filament object containing current filament identity, length,
        sequence, and microhomologies.
    koff1 : float
        Basal dissociation probability for microhomology and fragment.

    Returns
    -------
    None
        This function directly modifies the rad51 object in place.
    """

    def compute_koff1(koff: float, x: int) -> float:
        """
        Calculate a weighted koff1 value based on the number of homologies.

        Parameters
        ----------
        koff : float
            koff1 value.
        x : int
            Size of the current fragment.

        Returns
        -------
        float
            Weighted koff1 value according to the number of homologies.

        Notes
        ______
            Higher is the size and the number of homology that composes the fragment
            Lower will be the koff1 probability
            According to Qi et al. Cell 2015
        """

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
                return koff / 32
            case _:
                return koff / 100

    to_remove = []
    for fragment in filament.fragments.values():
        if fragment.invaded == 'yes':
            continue
        this_fragment_uid = fragment.uid
        nb_homologies = fragment.size - len(fragment.mismatches_positions)
        weighted_koff1 = compute_koff1(koff=koff1, x=nb_homologies)

        #   Draw at random a float between [0, 1[ with uniform low
        if random.random() < weighted_koff1:
            to_remove.append(this_fragment_uid)

    if len(to_remove) > 0:
        for uid in to_remove:
            filament.records.koff1_disruptions_count += 1
            filament.records.koff1_disruptions_cum_size += filament.fragments[uid].size
            del filament.fragments[uid]


""""
#####################################################################
#######               KOFF2 / DLOOP DISRUPTION                #######
#####################################################################
"""


def dloop_disruption(filament: Filament, koff2: int | float):
    """
    Disrupt dloops in RAD51 and RAD54 objects based on the koff2 probability.

    Parameters
    ----------
    filament : Filament Object
        A filament object containing current filament identity, length,
        sequence, and microhomologies.
    koff2 : int | float
        Basal dissociation probability for dloops.

    Returns
    -------
    None
        This function directly modifies the rad51 and rad54 objects in place.
    """

    def compute_koff2(koff: float, x: int) -> float:
        """
        Calculate a weighted koff1 value based on the size of the dloop.

        Parameters
        ----------
        koff : float
            koff1 value.
        x : int
            Size of the current fragment.

        Returns
        -------
        float
            Weighted koff1 value according to the number of homologies.

        Notes
        ______
            Higher is the size and the number of homology that composes the fragment
            Lower will be the koff1 probability
            According to Qi et al. Cell 2015
        """

        match x:
            case y if y in range(9, 24):
                return koff
            case y if y in range(25, 48):
                return koff / 2
            case y if y in range(49, 96):
                return koff / 4
            case y if y in range(97, 152):
                return koff / 8
            case y if y in range(153, 256):
                return koff / 16
            case y if y in range(257, 352):
                return koff / 32
            case _:
                return koff / 100

    if not filament.dloops:
        return

    for ii_dlp, (dlp_uid, dloop) in enumerate(list(filament.dloops.items())):
        zipped_fragment_uid = dloop.fragment_uid
        weighted_koff2 = compute_koff2(koff2, dloop.size)

        #   Draw at random a float between [0, 1[ with uniform low
        if random.random() < weighted_koff2:
            filament.records.koff2_disruptions_count += 1
            filament.records.koff2_disruptions_cum_size += filament.dloops[dlp_uid].size
            del filament.fragments[zipped_fragment_uid]
            del filament.dloops[dlp_uid]
