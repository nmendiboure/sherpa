import random as rnd
from classes.npf import OccupancyNPF

""""
#####################################################################
#######            KOFF1 / FRAGMENT DISRUPTION                #######
#####################################################################
"""


def fragment_disruption(npf: OccupancyNPF, koff1: float):
    """
    Remove fragments and microhomologies from a RAD51 object that have been
    disrupted based on the koff1 probability.

    Parameters
    ----------
    npf : OccupancyNPF Object
        Contains information about bound fragments, bound microhomologies, and NFP occupancies
        Contains also information about the motor RAD54, and the formed D-loops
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
                return koff / 100
            case _:
                return koff / 1000

    to_remove = []
    for fragment in npf.fragments.values():
        if fragment.invaded == 'yes':
            continue
        this_fragment_uid = fragment.uid
        nb_homologies = fragment.size - len(fragment.mismatches_positions)
        this_fragment_koff1 = compute_koff1(koff=koff1, x=nb_homologies)

        #   Draw at random a float (yy) between [0,1[ according to a uniform low
        #   if yy is lower than koff1, then there is dissociation of the filament
        yy = rnd.choices([True, False], weights=[this_fragment_koff1, 1 - this_fragment_koff1])[0]

        if yy:
            to_remove.append(this_fragment_uid)

    if len(to_remove) > 0:
        for uid in to_remove:
            npf.records.koff1_disruptions_count += 1
            npf.records.koff1_disruptions_size += npf.fragments[uid].size
            del npf.fragments[uid]


""""
#####################################################################
#######               KOFF2 / DLOOP DISRUPTION                #######
#####################################################################
"""


def dloop_disruption(npf: OccupancyNPF, koff2: int | float):
    """
    Disrupt dloops in RAD51 and RAD54 objects based on the koff2 probability.

    Parameters
    ----------
    npf : OccupancyNPF Object
        Contains information about bound fragments, bound microhomologies, and NFP occupancies
        Contains also information about the motor RAD54, and the formed D-loops
    koff2 : int | float
        Basal dissociation probability for dloops.

    Returns
    -------
    None
        This function directly modifies the rad51 and rad54 objects in place.
    """

    if len(npf.dloops) == 0:
        return

    for ii_dlp, (dlp_uid, dloop) in enumerate(list(npf.dloops.items())):
        zipped_fragment_uid = dloop.fragment_uid

        #   Draw at random a float between [0, 1[ with uniform low
        yy = rnd.choices([True, False], weights=[koff2, 1 - koff2])[0]
        if yy:
            npf.records.koff2_disruptions_count += 1
            del npf.fragments[zipped_fragment_uid]
            del npf.dloops[dlp_uid]
