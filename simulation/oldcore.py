import numpy as np
from .proteins import RAD51
from .genome import Filament
from .core import find_occupancies, choose_self_micros


"""
#########################################################################################################
#######                             OLD/FORMER CORE FUNCTIONS                                     #######
#########################################################################################################
"""

""""
#####################################################################
#######               MICROHOMOLOGIEs TETHERING               #######
#####################################################################
"""


def tethering(rad51_state: RAD51,
              current_filament: Filament,
              mode: str,
              kon: int | float,
              window: int,
              bindings_per_tethering: int) -> RAD51:
    """
    When micro-homologies are bound to the NPF, we try to bind around each of them a few number of others

    :param rad51_state: RAD51 Object that occupancies' information
    (positions of micro-homology, identities, bins etc ...)
    :param current_filament: Filament object with current filament uid, length, sequences, self-micros etc ...
    :param mode: precise if the simulation uses the experimental contact bins or not
    :param kon: probability for each binding try
    :param window: the genomic distance of the tethering effect (per side)
    :param bindings_per_tethering: bindings allowed to occur per tethering
    :return: RAD51 Object with new matches / bound obtained by tethering
    """

    new_bindings_rad51 = RAD51()
    correct_bindings = np.random.permutation(len(rad51_state.donor_invasion))

    if len(find_occupancies(rad51_state=rad51_state, current_filament=current_filament)) == 0:
        return new_bindings_rad51

    bindings = np.array([], dtype=int)
    identities = np.array([], dtype='<U12')
    bins = np.array([], dtype='<U22')

    for bindings_index in correct_bindings:
        # if all the sites are occupied once we add the binding has additional removals :
        if len(bindings) > 0:
            if len(find_occupancies(rad51_state=rad51_state,
                                    current_filament=current_filament,
                                    additional_removals=bindings)) == 0:
                break
        else:
            if len(find_occupancies(rad51_state=rad51_state,
                                    current_filament=current_filament)) == 0:
                break

        # current_ph_position : index of a lys2_microhomologie;
        current_mh_position = rad51_state.lys2_microhomology[bindings_index]
        current_identity = rad51_state.donor_invasion[bindings_index]
        current_bin = None
        if mode == 'bins':
            current_bin = rad51_state.genome_bins[bindings_index]

        if len(bindings) == 0:
            additional = None
        else:
            additional = bindings

        # We look if we have available open sites around the current MH locus, i.e. into the search windows around it;
        open_sites = find_occupancies(rad51_state=rad51_state,
                                      current_filament=current_filament,
                                      lower_window=current_mh_position - window,
                                      upper_window=current_mh_position + window,
                                      additional_removals=additional)

        if len(open_sites) == 0:
            continue
        else:
            current_bindings = np.array([], dtype=int)
            # Here we want for each tethering, bound an open site located in the search window of our current locus
            for j in range(bindings_per_tethering):
                if len(open_sites) == 1:
                    candidate = open_sites
                else:
                    candidate = np.random.choice(open_sites, replace=False, size=1)

                yy = np.random.uniform(0, 1)
                if yy <= kon:
                    current_bindings = np.append(current_bindings, candidate)
                    identities = np.append(identities, current_identity)
                    bins = np.append(bins, current_bin)

                # We have to remove the candidate from the open sites and the 7 positions upstream and downstream it ;
                if len(current_bindings) > 0 and current_bindings[-1] == candidate:
                    rm_open_sites = np.where(np.isin(open_sites, np.array(np.arange(candidate - 7, candidate + 8))))
                    open_sites = np.delete(open_sites, rm_open_sites)

                    if len(open_sites) == 0:
                        break
            bindings = np.append(bindings, current_bindings)

    donor_ids = bindings
    if len(donor_ids) > 0:
        donor_ids = choose_self_micros(donor_index=donor_ids, current_filament=current_filament)

    for ii_idt, idt in enumerate(identities):
        if idt != 'H':
            identities[ii_idt] = str(473927 - donor_ids[ii_idt])

    new_bindings_rad51.lys2_microhomology = np.append(new_bindings_rad51.lys2_microhomology, donor_ids)
    new_bindings_rad51.donor_invasion = np.append(new_bindings_rad51.donor_invasion, identities)
    new_bindings_rad51.genome_bins = np.append(new_bindings_rad51.genome_bins, bins)

    if rad51_state.state != "unbound" and len(new_bindings_rad51.donor_invasion) > 0:
        # remove MH ids that have already been counted as donor
        remove = np.where(np.isin(bindings, rad51_state.lys2_microhomology))[0]
        if len(remove) > 0:
            new_bindings_rad51.donor_invasion = np.delete(new_bindings_rad51.donor_invasion, remove)
            new_bindings_rad51.lys2_microhomology = np.delete(new_bindings_rad51.lys2_microhomology, remove)
            new_bindings_rad51.genome_bins = np.delete(new_bindings_rad51.genome_bins, remove)

    return new_bindings_rad51


if __name__ == '__main__':
    # """"
    # #####################################################################
    # #######         TETHERING / MICRO-HOMOLOGIZER     (MAIN)      #######
    # #####################################################################
    # """
    # if occupied_rad51.state != 'unbound':
    #     if len(np.where(occupied_rad51.donor_invasion != 'H')[0]) >= 1:
    #         new_bindings = tethering(rad51_state=occupied_rad51,
    #                                  current_filament=filament,
    #                                  mode=sim_protocol.mode,
    #                                  kon=sim_protocol.kon,
    #                                  window=sim_protocol.sw,
    #                                  bindings_per_tethering=sim_protocol.tethering)
    #
    #         occupied_rad51.donor_invasion = np.append(occupied_rad51.donor_invasion,
    #                                                   new_bindings.donor_invasion)
    #
    #         occupied_rad51.lys2_microhomology = np.append(occupied_rad51.lys2_microhomology,
    #                                                       new_bindings.lys2_microhomology)
    #         if sim_protocol.mode == 'bins':
    #             occupied_rad51.genome_bins = np.append(occupied_rad51.genome_bins,
    #                                                    new_bindings.genome_bins)
    pass
