# import numpy as np
# import random
# import bisect
# from typing import List, Optional
# from numba import njit
#
# import system.experiment as exp
# from classes.filament import Filament
# from classes.fragment import Fragment, Dloop
# from classes.genome import Genome
# from classes.donor import Donor
#
# """
# #########################################################################################################
# #######                                 CORE FUNCTIONS                                            #######
# #########################################################################################################
# """
#
#
# """"
# #####################################################################
# #######          GENOME WIDE SEARCH FOR HOMOLOGY              #######
# #####################################################################
# """
#
#
# @njit
# def draw_sites(
#         open_sites: np.ndarray,
#         binding_tries: int,
#         probabilities: np.ndarray,
#         kon: float,
#         n: int,
#         s: Optional[int] = None
# ) -> np.ndarray:
#
#     random.seed(s)
#     matches = np.zeros(open_sites.size, dtype=np.int32)
#     match_count = 0
#
#     # spacing = np.diff(open_sites)
#     # overlapping_sites = np.sum(spacing == 1)
#     # non_overlapping_sites = np.sum(spacing > n)
#     #
#     # if overlapping_sites == 0:
#     #     overlapping_groups = 0
#     # elif overlapping_sites <= n:
#     #     overlapping_groups = 1
#     # else:
#     #     overlapping_groups = overlapping_sites // (n + 1)
#     # binding_tries = non_overlapping_sites + overlapping_groups
#
#     kon_weights = kon * probabilities
#
#     for _ in range(binding_tries):
#         if open_sites.size == 0:
#             break
#         elif open_sites.size == 1:
#             match = open_sites[0]
#         else:
#             index = int(random.random() * open_sites.size)
#             match = open_sites[index]
#
#         if random.random() < kon_weights[match]:
#             matches[match_count] = match
#             match_count += 1
#             mask = np.abs(open_sites - match) > n
#             open_sites = open_sites[mask]
#
#     return matches[:match_count]
#
#
# def genome_wide_sei(
#         genome: Genome,
#         filament: Filament,
#         donors: List[Donor],
#         kon: float
# ):
#     """
#     Search and find microhomologies (MH) for a given filament based on
#     association probability (kon) and genomic bin contact information.
#
#     Parameters
#     ----------
#     genome:
#         reference genome with forward and reverse sequence for each chr
#     filament : Filament Object
#         A filament object containing current filament identity, length,
#         sequence, and microhomologies.
#     donors : List
#         A list of donor object(s) containing positions, name, bin information.
#     kon : float
#         Association probability for a microhomology when the filament
#         is sharing homology.
#
#     Returns
#     -------
#     None
#         The OccupancyRAD51 given as input is directly modified with new association and occupancies on the filament.
#     """
#
#     #   nascent_fragments that will be formed at this time point
#     filament.nascent_fragments = {}
#
#     #   Find on the filament the sites that have not been bound to a DNA molecule
#     #   Don't let those already occupied be chosen
#     open_sites: np.ndarray = filament.find_open_sites()
#     if open_sites.size == 0:
#         return
#
#     n = filament.microsize - 1
#     b_tries = Filament.get_binding_trials(open_sites, n)
#     matches = draw_sites(
#         open_sites=open_sites,
#         binding_tries=b_tries,
#         probabilities=filament.micro_probabilities,
#         kon=kon,
#         n=n,
#         s=int(random.random() * 1e6)
#     )
#
#     if len(matches) == 0:
#         return
#
#     #   minimum distance between two microhomologies
#     bins_to_idx_list = list(filament.contacts_bins["bins_to_idx"].keys())
#     bins_cum_weights = filament.contacts_bins["cum_weights"]
#
#     for match in matches:
#         microhomology = filament.microhomologies[match]
#         x = random.random() * bins_cum_weights[match, :][-1]
#         match_bin = bins_to_idx_list[bisect.bisect(bins_cum_weights[match, :], x)]
#
#         match_info = microhomology.set_location(genome=genome, current_bin=match_bin)
#         match_chr, match_strand, match_pos = match_info
#         match_seq = filament.microhomologies[match].sequence
#
#         new_fragment = Fragment(sequence=match_seq, uid=match)
#         new_fragment.positions = [m for m in range(match, match + filament.microsize)]
#         new_fragment.creation_time = filament.time
#         new_fragment.start = match
#         new_fragment.end = match + filament.microsize - 1
#         new_fragment.donor_positions = [match_pos + i for i in range(filament.microsize)]
#         new_fragment.donor_chr = match_chr
#         new_fragment.donor_strand = match_strand
#         new_fragment.donor_bin = match_bin
#
#         filament.fragments[match] = new_fragment
#         filament.nascent_fragments[match] = new_fragment
#
#         #   Count the associations made on the donor(s)
#         for donor in donors:
#             if donor.is_matched(new_fragment):
#                 filament.records.homologous_matches_count += 1
#                 break
#
#         #   Count the overall associations made
#         filament.records.matches_count += 1
#
#
# """"
# #####################################################################
# #######          INVASION / ZIPPING / DLOOP FORMATION         #######
# #####################################################################
# """
#
#
# def dloop_formation(filament: Filament, donors: List[Donor], dloop_mat: exp.DloopContacts):
#
#     """
#     Engage dloop formation based on the properties of Filament object.
#
#     Parameters
#     ----------
#     filament : Filament Object
#         A filament object containing current filament identity, length,
#         sequence, and microhomologies.
#     donors : List
#         A list of donor object(s) containing positions, name, bin information.
#     dloop_mat : exp.DloopContacts
#             The D-loop contact matrix of the filament.
#     Returns
#     -------
#     None
#         original filament is directly modified
#     """
#
#     #  As we can not dynamically modify a dict while iterating over it,
#     #  we create a list of the dloops to remove
#     #  and list of mega_dloops to add
#     mega_dloops = []
#     dloops_to_remove = []
#
#     zippable = list(filament.fragments_to_zip.values())
#     for fragment in zippable:
#         current_rad54 = fragment.end
#         new_dloop = Dloop(filament.time)
#         #  We create a new dloop from the fragment
#         #  Actually, we just copy the fragment attributes to the new_dloop object
#         #  Note that we can also create a new_dloop from two dloops, to give a "merged" dloop or "mega_dloop"
#         new_dloop.create_from_fragment(fragment)
#
#         for dloop in filament.dloops.values():
#             adjacent = dloop.is_adjacent(new_dloop)
#             if adjacent == 0:
#                 continue
#             else:
#                 #   if the new_dloop as adjacent with an existing, we merge them into a "mega_dloop"
#                 #   and remove the old dloop from the filament.dloops dict
#                 mega_dloop = Dloop(filament.time)
#                 if adjacent == 1:
#                     #   if the new_dloop is located just after the current existing dloop (on the 3' end)
#                     mega_dloop.create_from_dloops(dloop1=dloop, dloop2=new_dloop)
#                 elif adjacent == 2:
#                     #  if the new_dloop is located just before the current existing dloop (on the 5' end)
#                     mega_dloop.create_from_dloops(dloop1=new_dloop, dloop2=dloop)
#
#                 #   We add the new mega_dloop to the list of mega_dloops to add later
#                 #   We add the old dloop now contained in the mega_dloop to the list of dloops to remove later
#                 mega_dloops.append(mega_dloop)
#                 dloops_to_remove.append(dloop)
#
#         # if the two mega_dloops are overlapping on the position of the new_dloop object
#         # special case where the new_dloop is located just before an existing dloop (5' end)
#         #  and thus form a 1st mega_dloop. But then, the new_dloop is also adjacent to another
#         #  existing dloop (3' end) and thus form a 2nd mega_dloop. The 1st and 2nd mega_dloops
#         #  are overlapping on the position of the new_dloop
#         # in other words, the new_dloop is adjacent to two existing dloops, we have to merge them
#         if len(mega_dloops) > 1:
#             # same as for the dloops, we create a list of mega_dloops to remove if there are any
#             mega_dloops_to_remove = []
#             for i in range(len(mega_dloops)):
#                 if mega_dloops[i] not in mega_dloops_to_remove:
#                     for j in range(i + 1, len(mega_dloops)):
#                         if mega_dloops[j] not in mega_dloops_to_remove:
#                             if new_dloop in mega_dloops[i].inception and new_dloop in mega_dloops[j].inception:
#                                 merged_mega_dloop = Dloop(filament.time)
#                                 if mega_dloops[i].start <= mega_dloops[j].start <= mega_dloops[i].end:
#                                     merged_mega_dloop.create_from_dloops(dloop1=mega_dloops[i], dloop2=mega_dloops[j])
#                                 elif mega_dloops[j].start <= mega_dloops[i].start <= mega_dloops[j].end:
#                                     merged_mega_dloop.create_from_dloops(dloop1=mega_dloops[j], dloop2=mega_dloops[i])
#
#                                 #   its like a mega_dloop of mega_dloops
#                                 mega_dloops_to_remove.append(mega_dloops[i])
#                                 mega_dloops_to_remove.append(mega_dloops[j])
#                                 mega_dloops.append(merged_mega_dloop)
#             for dloop in mega_dloops_to_remove:
#                 #  it is necessary to remove 1 to the list of homologous_dloops_count when we merge two mega_dloops
#                 #  to not count the same dloop twice, and not bias the dloop average size at the end of the simulation
#                 for donor in donors:
#                     if donor.is_matched(new_dloop):
#                         filament.records.homologous_dloops_count -= 1
#                 else:
#                     filament.records.dloops_count -= 1
#                 mega_dloops.remove(dloop)
#
#         # if the list dloops_to_remove is not empty
#         # it means that the new_dloop is adjacent to at least one existing dloop
#         if len(dloops_to_remove) > 0:
#             #   we remove the dloop that have been merged into a mega_dloop
#             for dloop in dloops_to_remove:
#                 filament.dloops.pop(dloop.end)
#             filament.dloops.update({dloop.end: dloop for dloop in mega_dloops})
#
#             for donor in donors:
#                 if donor.is_matched(new_dloop):
#                     filament.records.homologous_dloops_cum_size += new_dloop.size
#         else:
#
#             #   if the new_dloop is not adjacent to any existing dloop, we add it to the filament.dloops dict
#             filament.dloops[current_rad54] = new_dloop
#             #   Count the number of overall formed dloop
#             filament.records.dloops_count += 1
#
#             #   Count the number of formed dloop on the expected donor
#             #   and record the first time a dloop is made with it
#             for donor in donors:
#                 if donor.is_matched(new_dloop):
#                     filament.records.homologous_dloops_count += 1
#                     filament.records.homologous_dloops_cum_size += new_dloop.size
#
#                 if np.isnan(filament.records.first_homologous_dloop_time):
#                     filament.records.first_homologous_dloop_time = filament.time
#                 break
#
#             # Here, the else after the for loop is executed only if the for loop ended normally
#             # without encountering a break. This is a unique and useful feature of Python that is not often used.
#             else:
#                 filament.records.heterologous_dloops_cum_size += new_dloop.size
#
#         #   and record the first time a dloop is made
#         if np.isnan(filament.records.first_dloop_time):
#             filament.records.first_dloop_time = filament.time
#
#         #  update the dloop contact matrix (count and size of dloops)
#         bins_to_idx = filament.contacts_bins['bins_to_idx']
#         for dloop in filament.dloops.values():
#             if dloop.creation_time == filament.time:
#                 dloop_bin_idx = bins_to_idx[dloop.donor_bin]
#                 dloop_mat.dloop_counter[filament.name][filament.cell, dloop_bin_idx] += 1
#                 dloop_mat.dloop_size[filament.name][dloop.donor_bin].append(dloop.size)
#
#         filament.fragments.pop(fragment.uid)
#         filament.fragments_to_zip.pop(fragment.uid)
#
#
# """"
# #####################################################################
# #######           PROBABILITY OF STARTING EXTENSION           #######
# #####################################################################
# """
#
#
# def trigger_extension(ke1: float, ke2: float, filament: Filament, donors: List[Donor]) -> bool:
#     """
#     Determine the probability of starting an extension based on the given
#     probabilities (ke1, ke2) and the properties of Filament object.
#
#     Parameters
#     ----------
#     ke1 : float
#         Probability to stop the homology search if we have a terminal dloop.
#     ke2 : float
#         Probability to stop the homology search if we have an internal dloop.
#     filament : Filament Object
#         A filament object containing current filament identity, length,
#         sequence, and microhomologies.
#     donors : List
#         A list of donor object(s) containing positions, name, bin information.
#
#     Returns
#     -------
#     bool:
#         True / False according to the simulation is triggered or not
#         and the recombination process has been engaged
#     """
#
#     dloops_keys = filament.dloops.keys()
#     # Short-circuiting
#     if not dloops_keys or (ke1 == ke2 == 0):
#         return False
#
#     #   If last rad54 (at the terminal position of filament) is making a dloop
#     #   then try ke1
#     last_rad54 = filament.rad54_positions[-1, -1]
#     if last_rad54 in dloops_keys and ke1 > 0:
#         last_dloop = filament.dloops[last_rad54]
#         yke1 = np.random.uniform(0, 1)
#         if yke1 < ke1:
#             filament.records.recombination_start_time = filament.time
#             filament.records.recombination_filament_location = last_dloop.end
#             filament.records.recombination_donor_type = "homologous" if any(
#                 last_dloop.donor_bin in don.bins for don in donors) else "heterologous"
#
#             filament.records.recombination_type = "terminal"
#             return True
#
#     #   if the terminal rad54 does not form dloop, but another internal rad54 does
#     #   then try ke2
#     if ke2 > 0:
#         chosen_rad54 = np.random.choice(list(dloops_keys))
#         chosen_dloop = filament.dloops[chosen_rad54]
#         yke2 = np.random.uniform(0, 1)
#         if yke2 < ke2:
#             filament.records.recombination_start_time = filament.time
#             filament.records.recombination_filament_location = chosen_dloop.end
#             filament.records.recombination_donor_type = "homologous" if any(
#                 chosen_dloop.donor_bin in don.bins for don in donors) else "heterologous"
#
#             filament.records.recombination_type = "internal"
#             return True
#
#     return False
